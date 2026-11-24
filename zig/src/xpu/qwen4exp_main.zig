//! qwen4_exp's S3/S4 device rungs: the hyper-connection parity, the attention shape sibling, and the
//! 2-layer logits fixture. One executable, a mode from Q4_MODE: `hc`, `attn`, `l1`.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const l1 = @import("qwen4exp_l1.zig");
const probe = @import("qwen4exp_probe.zig");
const l2plan = @import("qwen4exp_l2plan.zig");
const shard = @import("qwen4exp_shard.zig");
const packm = @import("qwen4exp_pack.zig");
const full = @import("qwen4exp_full.zig");

const gpa = std.heap.page_allocator;
const PREFIX = "model.language_model.";
const VOCAB: usize = 248320;
const T: usize = 64;

comptime {
    if (dv.ATT_IN != 13312 or dv.OD != 6144 or dv.AQ != 24 or dv.AKV != 2 or dv.QPARTS != 2) @compileError("qwen4 attention geometry");
    if (dv.WIDE != 10240 or dv.NDN != 324 or dv.LOW != 320) @compileError("qwen4 HC geometry");
}

// ---------------------------------------------------------------- rounding, as the kernels do it

pub fn bfr(v: f32) f32 {
    return ck.bf16ToF32(ck.toBf16(v));
}
pub fn h16(v: f32) f32 {
    return ck.f16ToF32(ck.f32ToF16(v));
}
pub fn bfd(v: f64) f64 {
    return @floatCast(bfr(@floatCast(v)));
}
pub fn sigd(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}
pub fn silud(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

/// x . w in f64, w a bf16 row.
pub fn dotBf(x: []const f32, w: []const u16) f64 {
    var acc: @Vector(8, f64) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const xv: @Vector(8, f32) = x[i..][0..8].*;
        var wv: @Vector(8, f64) = undefined;
        inline for (0..8) |j| wv[j] = @floatCast(ck.bf16ToF32(w[i + j]));
        acc += @as(@Vector(8, f64), @floatCast(xv)) * wv;
    }
    var s: f64 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += @as(f64, x[i]) * @as(f64, ck.bf16ToF32(w[i]));
    return s;
}

/// x . w in f64, w an fp16 row.
pub fn dotH(x: []const f32, w: []const u16) f64 {
    var acc: @Vector(8, f64) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const xv: @Vector(8, f32) = x[i..][0..8].*;
        var wv: @Vector(8, f64) = undefined;
        inline for (0..8) |j| wv[j] = @floatCast(ck.f16ToF32(w[i + j]));
        acc += @as(@Vector(8, f64), @floatCast(xv)) * wv;
    }
    var s: f64 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += @as(f64, x[i]) * @as(f64, ck.f16ToF32(w[i]));
    return s;
}

// ---------------------------------------------------------------- comparison

pub const Stat = struct { max_abs: f64 = 0, sq_err: f64 = 0, sq_ref: f64 = 0, n: usize = 0, diff: usize = 0, max_ulp: i64 = 0 };

pub fn statAdd(s: *Stat, got: f32, want: f64) void {
    const d = @as(f64, got) - want;
    s.max_abs = @max(s.max_abs, @abs(d));
    s.sq_err += d * d;
    s.sq_ref += want * want;
    s.n += 1;
}

/// A bf16-stored buffer against the fp64 reference: also the count of differing encodings and the ulp gap.
pub fn statBf(s: *Stat, got: u16, want: f64) void {
    statAdd(s, ck.bf16ToF32(got), want);
    const w = ck.toBf16(@floatCast(want));
    if (w != got) {
        s.diff += 1;
        const a: i32 = @intCast(got);
        const b: i32 = @intCast(w);
        const u: i64 = @abs(a - b);
        s.max_ulp = @max(s.max_ulp, u);
    }
}

pub fn report(label: []const u8, s: Stat) void {
    const rms_ref = std.math.sqrt(s.sq_ref / @as(f64, @floatFromInt(@max(s.n, 1))));
    const rms_err = std.math.sqrt(s.sq_err / @as(f64, @floatFromInt(@max(s.n, 1))));
    const rel = if (rms_ref > 0) s.max_abs / rms_ref else s.max_abs;
    std.debug.print("{s:<24} n {d:>7}  max-abs {e:.4}  rms(err) {e:.3}  rms(ref) {e:.4}  max/rms {e:.4}  {d} differ, max {d} ulp\n", .{ label, s.n, s.max_abs, rms_err, rms_ref, rel, s.diff, s.max_ulp });
}

// ---------------------------------------------------------------- checkpoint names and slices

pub fn nm(layer: usize, comptime suffix: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "{s}layers.{d}.{s}", .{ PREFIX, layer, suffix });
}

pub fn nmTop(comptime suffix: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "{s}{s}", .{ PREFIX, suffix });
}

pub const HcWts = struct {
    down: []u16, // [320][10240]
    up: []u16, // [10240][320]
    inject: []u16, // [4][10240] (zero when the group has none)
    norm: []f32, // [10240]
};

pub fn loadHc(c: *ck.Ck, name: []const u8, inject: bool) !HcWts {
    const d = try std.fmt.allocPrint(gpa, "{s}.input_mix_weight_down.weight", .{name});
    const u = try std.fmt.allocPrint(gpa, "{s}.input_mix_weight_up.weight", .{name});
    const nname = try std.fmt.allocPrint(gpa, "{s}.hc_norm.weight", .{name});
    const w: HcWts = .{
        .down = try c.bf16(d),
        .up = try c.bf16(u),
        .inject = try gpa.alloc(u16, 4 * dv.WIDE),
        .norm = try c.f32s(nname),
    };
    if (w.down.len != dv.LOW * dv.WIDE or w.up.len != dv.WIDE * dv.LOW or w.norm.len != dv.WIDE) return error.BadShape;
    // gamma deviation -> true gamma (1 + w), same fold as qwen4exp_l1.loadHc.
    for (w.norm) |*v| v.* += 1.0;
    if (inject) {
        const iname = try std.fmt.allocPrint(gpa, "{s}.block_inject_weight.weight", .{name});
        @memcpy(w.inject, try c.bf16(iname));
    } else @memset(w.inject, 0);
    return w;
}

fn hcStack(w: HcWts) ![]u16 {
    const out = try gpa.alloc(u16, dv.NDN * dv.WIDE);
    @memcpy(out[0 .. dv.LOW * dv.WIDE], w.down);
    @memcpy(out[dv.LOW * dv.WIDE ..], w.inject);
    return out;
}

pub fn uploadHc(d: *dv.Dev, w: HcWts) !dv.HcW {
    const stacked = try hcStack(w);
    defer gpa.free(stacked);
    return .{
        .down = try d.upload(std.mem.sliceAsBytes(stacked)),
        .up = try d.upload(std.mem.sliceAsBytes(w.up)),
        .norm = try d.upload(std.mem.sliceAsBytes(w.norm)),
    };
}

// ---------------------------------------------------------------- readbacks

/// Device f32 [n] to host f32.
pub fn readF32(d: *dv.Dev, p: *anyopaque, n: usize) ![]f32 {
    const out = try gpa.alloc(f32, n);
    try d.read(p, std.mem.sliceAsBytes(out));
    return out;
}

/// Device bf16 [n] to host u16 (the parity compares at the stored encoding too).
pub fn readBf16Raw(d: *dv.Dev, p: *anyopaque, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    try d.read(p, std.mem.sliceAsBytes(out));
    return out;
}

/// Device bf16 [n] to host f32 (the parity references read f32).
pub fn readBf16(d: *dv.Dev, p: *anyopaque, n: usize) ![]f32 {
    const tmp = try readBf16Raw(d, p, n);
    defer gpa.free(tmp);
    const out = try gpa.alloc(f32, n);
    for (tmp, 0..) |v, i| out[i] = ck.bf16ToF32(v);
    return out;
}

// ---------------------------------------------------------------- mode `hc`

var branch_buf: [T * dv.D]f32 = undefined;
pub fn syntheticBranch() []f32 {
    var state: u32 = 0x9e3779b9;
    for (&branch_buf) |*v| {
        state = state *% 1664525 +% 1013904223;
        v.* = @as(f32, @floatFromInt((state >> 8) & 0xFFFF)) / 32768.0 - 1.0;
    }
    return &branch_buf;
}

fn runHc() !void {
    var c = try ck.Ck.open(gpa, "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    defer c.deinit();
    var d = try dv.Dev.open();
    defer d.deinit();

    const wts = try loadHc(&c, try nm(0, "attn_hyper_connection"), true);
    const w = try uploadHc(&d, wts);

    // the four streams of a fresh sequence: the same 64 token rows replicated
    var ids: [T]i32 = undefined;
    for (0..T) |i| ids[i] = @intCast((i * 7919 + 13) % VOCAB);
    const h = try gpa.alloc(u16, T * dv.WIDE);
    for (0..T) |r| {
        const row = try c.bf16Rows(try nmTop("embed_tokens.weight"), @intCast(ids[r]), 1);
        defer gpa.free(row);
        for (0..dv.S) |s| @memcpy(h[(r * dv.S + s) * dv.D ..][0..dv.D], row[0..dv.D]);
    }

    const a = try dv.hcAlloc(&d, T);
    try d.copyIn(a.h, std.mem.sliceAsBytes(h));
    try d.copyIn(a.branch, std.mem.sliceAsBytes(syntheticBranch()));

    try dv.hcInit(&d, a, w, T);
    try dv.hcReadout(&d, a, w, T, true);

    // read every buffer back at its stored encoding
    const normed0u = try readBf16Raw(&d, a.normed, T * dv.WIDE);
    const normed0 = try gpa.alloc(f32, T * dv.WIDE);
    for (normed0u, 0..) |v, i| normed0[i] = ck.bf16ToF32(v);
    const part = try readF32(&d, a.part, dv.S * T * dv.NDN);
    const act = try readBf16Raw(&d, a.act, T * dv.LOW);
    const actf = try gpa.alloc(f32, T * dv.LOW);
    for (act, 0..) |v, i| actf[i] = ck.bf16ToF32(v);
    const inj = try readBf16Raw(&d, a.inj, T * dv.S);
    const xs = try readF32(&d, a.xs, T * dv.XS);
    const mixed = try readBf16Raw(&d, a.mixed, T * dv.D);
    const pss = try readF32(&d, a.pss, T * dv.NC * dv.S);
    const rinv = try readF32(&d, a.rinv, T * dv.S);

    // f64 reference of the same kernels
    var hf = try gpa.alloc(f32, T * dv.WIDE);
    for (h, 0..) |v, i| hf[i] = ck.bf16ToF32(v);
    const ref_normed = try gpa.alloc(f64, T * dv.WIDE);
    const ref_part = try gpa.alloc(f64, T * dv.NDN);
    const ref_pslice = try gpa.alloc(f64, dv.S * T * dv.NDN);
    const ref_act = try gpa.alloc(f64, T * dv.LOW);
    const ref_inj = try gpa.alloc(f64, T * dv.S);
    const ref_xs = try gpa.alloc(f64, T * dv.XS);
    const ref_mixed = try gpa.alloc(f64, T * dv.D);
    const ref_pss = try gpa.alloc(f64, T * dv.NC * dv.S);
    const ref_normed_rinv = try gpa.alloc(f64, T * dv.WIDE);

    for (0..T) |r| {
        for (0..dv.S) |s| {
            var ss: f64 = 0;
            for (0..dv.NC) |ci| {
                var sl: f64 = 0;
                for (0..256) |k| {
                    const v = @as(f64, hf[(r * dv.S + s) * dv.D + ci * 256 + k]);
                    sl += v * v;
                }
                ref_pss[(r * dv.NC + ci) * dv.S + s] = sl;
                ss += sl;
            }
            const rinv64 = 1.0 / std.math.sqrt(ss / @as(f64, dv.D) + @as(f64, dv.EPS));
            for (0..dv.D) |dd| {
                const i = (r * dv.S + s) * dv.D + dd;
                ref_normed[i] = bfd((@as(f64, hf[i]) * rinv64) * @as(f64, wts.norm[s * dv.D + dd]));
                ref_normed_rinv[i] = bfd((@as(f64, hf[i]) * @as(f64, rinv[r * dv.S + s])) * @as(f64, wts.norm[s * dv.D + dd]));
            }
        }
        for (0..dv.NDN) |j| {
            const row = if (j < dv.LOW) wts.down[j * dv.WIDE ..] else wts.inject[(j - dv.LOW) * dv.WIDE ..];
            ref_part[r * dv.NDN + j] = dotBf(normed0[r * dv.WIDE ..][0..dv.WIDE], row);
            for (0..dv.S) |sl| ref_pslice[(sl * T + r) * dv.NDN + j] =
                dotBf(normed0[r * dv.WIDE + sl * dv.D ..][0..dv.D], row[sl * dv.D ..][0..dv.D]);
        }
        for (0..dv.LOW) |j| {
            var tot: f64 = 0;
            for (0..dv.S) |sl| tot += @as(f64, part[(sl * T + r) * dv.NDN + j]);
            const v = bfd(bfd(tot) / dv.S);
            ref_act[r * dv.LOW + j] = bfd(silud(v));
        }
        for (0..dv.S) |j| {
            var tot: f64 = 0;
            for (0..dv.S) |sl| tot += @as(f64, part[(sl * T + r) * dv.NDN + dv.LOW + j]);
            const v = bfd(bfd(tot) / dv.S);
            ref_inj[r * dv.S + j] = bfd(2.0 * bfd(sigd(v)));
        }
        for (0..dv.XS) |g| {
            var ss: f64 = 0;
            for (0..32) |k| {
                const a2 = @as(f64, ck.bf16ToF32(act[r * dv.LOW + g * 32 + k]));
                ss += a2 * a2;
            }
            ref_xs[r * dv.XS + g] = ss;
        }
        for (0..dv.D) |dd| {
            var tot: f64 = 0;
            for (0..dv.S) |s| {
                const acc = dotBf(actf[r * dv.LOW ..][0..dv.LOW], wts.up[(s * dv.D + dd) * dv.LOW ..][0..dv.LOW]);
                const gated = bfd(sigd(bfd(acc)));
                tot += bfd(gated * @as(f64, normed0[(r * dv.S + s) * dv.D + dd]));
            }
            ref_mixed[r * dv.D + dd] = bfd(tot / dv.S);
        }
    }

    var s1: Stat = .{};
    for (0..T * dv.WIDE) |i| statBf(&s1, normed0u[i], ref_normed[i]);
    report("hc_norm (init)", s1);
    var s1b: Stat = .{};
    for (0..T * dv.WIDE) |i| statBf(&s1b, normed0u[i], ref_normed_rinv[i]);
    report("hc_norm (dev rinv)", s1b);
    var s2: Stat = .{};
    for (0..dv.S * T * dv.NDN) |i| statAdd(&s2, part[i], ref_pslice[i]);
    report("hc_down (4 slices)", s2);
    var s2b: Stat = .{};
    for (0..T * dv.NDN) |i| {
        var v: f64 = 0;
        for (0..dv.S) |sl| v += @as(f64, part[sl * T * dv.NDN + i]);
        statAdd(&s2b, @floatCast(v), ref_part[i]);
    }
    report("hc_down (sum)", s2b);
    var s3: Stat = .{};
    for (0..T * dv.LOW) |i| statBf(&s3, act[i], ref_act[i]);
    report("hc_reduce_act", s3);
    var s4: Stat = .{};
    for (0..T * dv.S) |i| statBf(&s4, inj[i], ref_inj[i]);
    report("hc_inject", s4);
    var s5: Stat = .{};
    for (0..T * dv.XS) |i| statAdd(&s5, xs[i], ref_xs[i]);
    report("hc_xs", s5);
    var s6: Stat = .{};
    for (0..T * dv.D) |i| statBf(&s6, mixed[i], ref_mixed[i]);
    report("hc_upmix", s6);
    var s7: Stat = .{};
    for (0..T * dv.NC * dv.S) |i| statAdd(&s7, pss[i], ref_pss[i]);
    report("hc_pss", s7);

    // writeback: the branch injected, and the next group's normed rows
    try dv.hcWriteback(&d, a, w, T);
    const h1 = try readBf16Raw(&d, a.h, T * dv.WIDE);
    const normed1 = try readBf16Raw(&d, a.normed, T * dv.WIDE);
    const br = syntheticBranch();
    const ref_h1 = try gpa.alloc(f64, T * dv.WIDE);
    const ref_normed1 = try gpa.alloc(f64, T * dv.WIDE);
    for (0..T) |r| {
        for (0..dv.S) |s| {
            var ss: f64 = 0;
            for (0..dv.D) |dd| {
                const i = (r * dv.S + s) * dv.D + dd;
                ref_h1[i] = bfd(bfd(@as(f64, br[r * dv.D + dd])) * @as(f64, ck.bf16ToF32(inj[r * dv.S + s])) + @as(f64, hf[i]));
                ss += ref_h1[i] * ref_h1[i];
            }
            const rinv64 = 1.0 / std.math.sqrt(ss / @as(f64, dv.D) + @as(f64, dv.EPS));
            for (0..dv.D) |dd| {
                const i = (r * dv.S + s) * dv.D + dd;
                ref_normed1[i] = bfd((ref_h1[i] * rinv64) * @as(f64, wts.norm[s * dv.D + dd]));
            }
        }
    }
    var s8: Stat = .{};
    for (0..T * dv.WIDE) |i| statBf(&s8, h1[i], ref_h1[i]);
    report("hc_writeback H", s8);
    var s9: Stat = .{};
    for (0..T * dv.WIDE) |i| statBf(&s9, normed1[i], ref_normed1[i]);
    report("hc_writeback NORM", s9);

    // the two down forms: one pass over 10240 vs the four stream slices summed in order, both f32
    var s10: Stat = .{};
    for (0..T) |r| {
        for (0..dv.LOW) |j| {
            const row = wts.down[j * dv.WIDE ..];
            var one: f32 = 0;
            for (0..dv.WIDE) |k| one += normed0[r * dv.WIDE + k] * ck.bf16ToF32(row[k]);
            var sl4: f32 = 0;
            for (0..dv.S) |sl| {
                var p: f32 = 0;
                for (0..dv.D) |k| p += normed0[r * dv.WIDE + sl * dv.D + k] * ck.bf16ToF32(row[sl * dv.D + k]);
                sl4 += p;
            }
            statAdd(&s10, one, @as(f64, sl4));
        }
    }
    report("down 1pass vs slices", s10);
}

// ---------------------------------------------------------------- mode `attn`

const NS: usize = 2;

fn runAttn() !void {
    var c = try ck.Ck.open(gpa, "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    defer c.deinit();
    var d = try dv.Dev.open();
    defer d.deinit();

    // the block input on the qwen4 shape: (q | gate) a head, then k, then v, fp16
    const p = try gpa.alloc(u16, T * dv.ATT_IN);
    defer gpa.free(p);
    var state: u32 = 0x1234567;
    for (p) |*v| {
        state = state *% 1664525 +% 1013904223;
        const f = @as(f32, @floatFromInt((state >> 8) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = ck.f32ToF16(f);
    }

    const qn = try c.bf16(try nm(3, "self_attn.q_norm.weight"));
    const kn = try c.bf16(try nm(3, "self_attn.k_norm.weight"));
    if (qn.len != 256 or kn.len != 256) return error.BadShape;

    var invf: [32]f32 = undefined;
    for (&invf, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(i)) / 32.0));

    const pos = try gpa.alloc(i32, T);
    defer gpa.free(pos);
    for (pos, 0..) |*v, i| v.* = @intCast(i);
    // prep only needs DEPTH: a tree row of depth t puts row t at position p0 + t
    const tree = try gpa.alloc(i32, 17 * T);
    defer gpa.free(tree);
    for (0..T) |t| {
        tree[t * 17] = @intCast(t);
        for (0..16) |d2| tree[t * 17 + 1 + d2] = @intCast(t);
    }

    const a = try dv.attnAlloc(&d, T, T, NS);
    try d.copyIn(a.p, std.mem.sliceAsBytes(p));
    try d.copyIn(a.qn, std.mem.sliceAsBytes(qn));
    try d.copyIn(a.kn, std.mem.sliceAsBytes(kn));
    try d.copyIn(a.invf, std.mem.sliceAsBytes(&invf));
    try d.copyIn(a.pos, std.mem.sliceAsBytes(pos));

    const tree_d = try d.upload(std.mem.sliceAsBytes(tree));
    try dv.attnPrep(&d, a, T, 0, tree_d);
    const q = try readBf16Raw(&d, a.q, T * dv.AQ * 256);
    const kc = try readBf16Raw(&d, a.kc, T * dv.AKV * 256);
    const vc = try readBf16Raw(&d, a.vc, T * dv.AKV * 256);

    // f64 reference of prep: per-head rms with the weight, then rope on dims j, j + 32
    const ref_q = try gpa.alloc(f64, T * dv.AQ * 256);
    const ref_k = try gpa.alloc(f64, T * dv.AKV * 256);
    for (0..T) |t| {
        for (0..dv.AQ + dv.AKV) |hh| {
            const isq = hh < dv.AQ;
            const src = t * dv.ATT_IN + if (isq) hh * 512 else dv.AQ * 512 + (hh - dv.AQ) * 256;
            var ss: f64 = 0;
            for (0..256) |i| {
                const x = @as(f64, ck.f16ToF32(p[src + i]));
                ss += x * x;
            }
            const inv = 1.0 / std.math.sqrt(ss / 256.0 + @as(f64, dv.EPS));
            var v: [256]f64 = undefined;
            for (0..256) |i| {
                const x = @as(f64, ck.f16ToF32(p[src + i]));
                v[i] = bfd((x * inv) * @as(f64, ck.bf16ToF32(if (isq) qn[i] else kn[i])));
            }
            for (0..32) |jj| {
                const ang = @as(f64, @floatFromInt(t)) * @as(f64, invf[jj]);
                const c2 = @cos(ang);
                const s2 = @sin(ang);
                const x1 = v[jj];
                const x2 = v[jj + 32];
                v[jj] = x1 * c2 - x2 * s2;
                v[jj + 32] = x2 * c2 + x1 * s2;
            }
            if (isq) {
                for (0..256) |i| ref_q[(t * dv.AQ + hh) * 256 + i] = bfd(v[i]);
            } else {
                for (0..256) |i| ref_k[(t * dv.AKV + hh - dv.AQ) * 256 + i] = bfd(v[i]);
            }
        }
    }

    var sq: Stat = .{};
    for (0..T * dv.AQ * 256) |i| statBf(&sq, q[i], ref_q[i]);
    report("attn_prep q", sq);
    var sk: Stat = .{};
    for (0..T * dv.AKV * 256) |i| statBf(&sk, kc[i], ref_k[i]);
    report("attn_prep k", sk);
    var sv: Stat = .{};
    for (0..T * dv.AKV * 256) |i| {
        const row = i / (dv.AKV * 256);
        const hk = (i / 256) % dv.AKV;
        statBf(&sv, vc[i], @as(f64, ck.f16ToF32(p[row * dv.ATT_IN + 12800 + hk * 256 + i % 256])));
    }
    report("attn_prep v", sv);

    // decode: multi-stream, one row a token, so the chain is the whole 64 rows (a tree row holds 16)
    const mt = try gpa.alloc(u64, T * 8);
    defer gpa.free(mt);
    @memset(mt, 0);
    for (0..T) |t| {
        mt[t * 8] = @intFromPtr(a.kc);
        mt[t * 8 + 1] = @intFromPtr(a.vc);
    }
    const mt_d = try d.upload(std.mem.sliceAsBytes(mt));
    try dv.attnDecode(&d, a, T, NS, mt_d);
    const y = try readBf16Raw(&d, a.y, T * dv.AQ * 256);

    const ref_y = try gpa.alloc(f64, T * dv.AQ * 256);
    const GQA = dv.AQ / dv.AKV;
    for (0..T) |t| {
        for (0..dv.AQ) |hh| {
            const hk = hh / GQA;
            var m: f64 = -std.math.inf(f64);
            var l: f64 = 0;
            var o: [256]f64 = @splat(0);
            for (0..t + 1) |jj| {
                var d2: f64 = 0;
                for (0..256) |i| d2 += ref_q[(t * dv.AQ + hh) * 256 + i] * ref_k[(jj * dv.AKV + hk) * 256 + i];
                const s2 = d2 / 16.0;
                const mn = @max(m, s2);
                const al = @exp(m - mn);
                const pw = @exp(s2 - mn);
                l = l * al + pw;
                for (0..256) |i| o[i] = o[i] * al + pw * @as(f64, ck.bf16ToF32(vc[(jj * dv.AKV + hk) * 256 + i]));
                m = mn;
            }
            for (0..256) |i| ref_y[(t * dv.AQ + hh) * 256 + i] = bfd(o[i] / l);
        }
    }
    var sy: Stat = .{};
    for (0..T * dv.AQ * 256) |i| statBf(&sy, y[i], ref_y[i]);
    report("attn decode+merge", sy);
    var slo: Stat = .{};
    var shi: Stat = .{};
    for (0..T * dv.AQ * 256) |i| {
        if (i / (dv.AQ * 256) < 32) statBf(&slo, y[i], ref_y[i]) else statBf(&shi, y[i], ref_y[i]);
    }
    report("  rows 0-31", slo);
    report("  rows 32-63", shi);

    // the same prep on the 27B shape, same q rows: rope and the norm must agree bit for bit
    const p27 = try gpa.alloc(u16, T * 14336);
    defer gpa.free(p27);
    @memset(p27, 0);
    for (0..T) |t| {
        for (0..dv.AQ) |hh| @memcpy(p27[t * 14336 + hh * 512 ..][0..512], p[t * dv.ATT_IN + hh * 512 ..][0..512]);
        for (0..4) |hk| {
            const sh: usize = if (hk == 0) 0 else 1;
            @memcpy(p27[t * 14336 + 12288 + hk * 256 ..][0..256], p[t * dv.ATT_IN + 12288 + sh * 256 ..][0..256]);
            @memcpy(p27[t * 14336 + 13312 + hk * 256 ..][0..256], p[t * dv.ATT_IN + 12800 + sh * 256 ..][0..256]);
        }
    }
    const q27 = try d.alloc(T * dv.AQ * 256 * 2);
    const kc27 = try d.alloc(T * 4 * 256 * 2);
    const vc27 = try d.alloc(T * 4 * 256 * 2);
    const pos_d = try d.upload(std.mem.sliceAsBytes(pos));
    const p27d = try d.upload(std.mem.sliceAsBytes(p27));
    const invf_d = try d.upload(std.mem.sliceAsBytes(&invf));
    const qn_d = try d.upload(std.mem.sliceAsBytes(qn));
    const kn_d = try d.upload(std.mem.sliceAsBytes(kn));
    try dv.attnPrep27(&d, p27d, q27, kc27, vc27, invf_d, qn_d, kn_d, pos_d, T, 0);
    const q27h = try readBf16Raw(&d, q27, T * dv.AQ * 256);
    var s27: Stat = .{};
    for (0..T * dv.AQ * 256) |i| statBf(&s27, q27h[i], @as(f64, ck.bf16ToF32(q[i])));
    report("rope 27B vs qwen4", s27);
}

pub fn main() !u8 {
    // Zig 0.17's main() takes no argv: the mode comes from the environment.
    const env_mode = std.c.getenv("Q4_MODE");
    const mode: []const u8 = if (env_mode) |q| std.mem.span(q) else "hc";
    std.debug.print("qwen4_exp S3/S4: mode {s}\n", .{mode});
    if (std.mem.eql(u8, mode, "hc")) {
        try runHc();
        return 0;
    }
    if (std.mem.eql(u8, mode, "attn")) {
        try runAttn();
        return 0;
    }
    if (std.mem.eql(u8, mode, "l1") or std.mem.eql(u8, mode, "l1check")) {
        try l1.run();
        return 0;
    }
    if (std.mem.eql(u8, mode, "pack")) {
        try packm.run();
        return 0;
    }
    if (std.mem.eql(u8, mode, "shard")) {
        try shard.run();
        return 0;
    }
    if (std.mem.eql(u8, mode, "ar")) {
        try arProbe();
        return 0;
    }
    if (std.mem.eql(u8, mode, "bw")) {
        try bwProbe();
        return 0;
    }
    if (std.mem.eql(u8, mode, "gen4")) {
        try @import("qwen4exp_tp4.zig").runGen4();
        return 0;
    }
    if (std.mem.eql(u8, mode, "visprep")) {
        try @import("qwen4exp_vision.zig").runPrep();
        return 0;
    }
    if (std.mem.eql(u8, mode, "vision")) {
        try @import("qwen4exp_vision.zig").run();
        return 0;
    }
    if (std.mem.eql(u8, mode, "gen")) {
        try l1.runGen();
        return 0;
    }
    if (std.mem.eql(u8, mode, "tp4moe")) {
        try full.run();
        return 0;
    }
    if (std.mem.eql(u8, mode, "l2plan")) {
        try l2plan.run();
        return 0;
    }
    if (std.mem.eql(u8, mode, "probe")) {
        try probe.run();
        return 0;
    }
    std.debug.print("mode {s} is not built yet\n", .{mode});
    return 2;
}


/// Q4_MODE=bw: card 0's read bandwidth on the GDN in_proj's MXFP8 shape (16480 x 2560 bytes) through the
/// GEMV's access pattern (bw_rows), four rows in flight (bw_rows4), and a flat 64-B-a-lane stream.
fn bwProbe() !void {
    var d = try dv.Dev.open();
    const img_ = @import("xpu_qwen4_kernels");
    const m = try d.module(img_.hc[0..]);
    const N: usize = 16480 * 36;
    const K: usize = 2560;
    const bytes = N * K;
    const w = try d.alloc(bytes);
    const out = try d.alloc(N * 4);
    const kr = try d.kernel(m, "bw_rows", 256);
    const kr4 = try d.kernel(m, "bw_rows4", 256);
    const kf = try d.kernel(m, "bw_flat", 256);
    const sc = try d.alloc(N * (K / 32));
    {
        const ones = try std.heap.page_allocator.alloc(u8, N * (K / 32));
        defer std.heap.page_allocator.free(ones);
        @memset(ones, 127);
        try d.copyIn(sc, ones);
    }
    const x = try d.alloc(8 * K * 2);
    const y = try d.alloc(8 * N * 4);
    const N1: usize = 16480; // one GDN in_proj, as a decode step launches it
    {
        // the decode step's MXFP8 shapes over 36 distinct (cold) planes, each kernel variant
        const Shape = struct { n: usize, k: usize, f16: bool, name: []const u8 };
        const shapes = [_]Shape{
            // TP4's slices (a card's share)
            .{ .n = 4120, .k = 2560, .f16 = false, .name = "tp4 in_proj" },
            .{ .n = 2560, .k = 1536, .f16 = true, .name = "tp4 out_proj" },
            .{ .n = 3072, .k = 2560, .f16 = false, .name = "tp4 attn q" },
            .{ .n = 256, .k = 2560, .f16 = false, .name = "tp4 attn k" },
            .{ .n = 640, .k = 2560, .f16 = false, .name = "indexer" },
            .{ .n = 160, .k = 2560, .f16 = false, .name = "tp4 shared g" },
            .{ .n = 2560, .k = 160, .f16 = false, .name = "tp4 shared d" },
            .{ .n = 16480, .k = 2560, .f16 = false, .name = "GDN in_proj" },
            .{ .n = 12288, .k = 2560, .f16 = false, .name = "attn q" },
            .{ .n = 640, .k = 2560, .f16 = false, .name = "shared gate" },
            .{ .n = 2560, .k = 640, .f16 = false, .name = "shared down" },
            .{ .n = 2560, .k = 6144, .f16 = true, .name = "out_proj" },
        };
        const xs = try d.alloc(8192 * 2);
        for (shapes) |sh| {
            inline for (.{ "gemv_mx", "gemv_mx_c8", "gemv_mx_c8d2", "gemv_mx_c4d4", "gemv_mx_c2d8", "gemv_mx_c1d8" }, .{ 1, 8, 8, 4, 2, 1 }) |kn, cols| {
                const kname: [:0]const u8 = if (sh.f16) kn ++ "_f16" else kn ++ "_bf16";
                const kh = try d.kernel(m, kname, 256);
                var best: f64 = 1e9;
                for (0..3) |_| {
                    try d.sync();
                    const t0 = l1.nowNs();
                    for (0..36) |i| try d.launch(kh, .{ .x = @intCast((sh.n + 16 * cols - 1) / (16 * cols)) }, .{
                        xs, @as(i32, @intCast(sh.k)), dv.off(w, i * sh.n * sh.k), dv.off(sc, i * sh.n * (sh.k / 32)), y,
                        @as(i32, 1), @as(i32, @intCast(sh.n)), @as(i32, @intCast(sh.k)), @as(i32, 0), @as(i32, @intCast(sh.n)),
                    });
                    try d.sync();
                    best = @min(best, @as(f64, @floatFromInt(l1.nowNs() - t0)) / 36e9);
                }
                std.debug.print("bw shape {s:<12} {s:<14} {d:>7.1} us = {d:>4.0} GB/s\n", .{ sh.name, kn, best * 1e6, @as(f64, @floatFromInt(sh.n * sh.k)) / best / 1e9 });
            }
        }
    }
    // the router (plain f16 weights, N 576, K 2560) through gemv_f16 and its multi-column twins, 36 cold planes
    {
        const n: usize = 576;
        const k: usize = 2560;
        const xs = try d.alloc(k * 2);
        inline for (.{ "gemv_f16", "gemv_c1d8_f16", "gemv_c2d8_f16", "gemv_c2d4_f16", "gemv_c4d4_f16" }, .{ 1, 1, 2, 2, 4 }) |kn, cols| {
            const kh = try d.kernel(m, kn, 256);
            var best: f64 = 1e9;
            for (0..3) |_| {
                try d.sync();
                const t0 = l1.nowNs();
                for (0..36) |i| try d.launch(kh, .{ .x = @intCast((n + 16 * cols - 1) / (16 * cols)) }, .{
                    xs, @as(i32, @intCast(k)), dv.off(w, i * n * k * 2), y, @as(i32, 1), @as(i32, @intCast(n)), @as(i32, @intCast(k)), @as(i32, 0), @as(i32, @intCast(n)),
                });
                try d.sync();
                best = @min(best, @as(f64, @floatFromInt(l1.nowNs() - t0)) / 36e9);
            }
            std.debug.print("bw router {s:<16} {d:>7.1} us = {d:>4.0} GB/s\n", .{ kn, best * 1e6, @as(f64, @floatFromInt(n * k * 2)) / best / 1e9 });
        }
    }
    // the out_proj shape (N 2560, K 4096, fp16 activations) through each column width
    {
        const Ko: usize = 4096;
        const xo = try d.alloc(Ko * 2);
        for (0..3) |pass| {
            for ([_][:0]const u8{ "c8", "c4", "c1" }) |which| {
                dv.gemv_force = which;
                try d.sync();
                const t0 = l1.nowNs();
                for (0..36) |i| try dv.gemmMx(&d, xo, .{ .v = dv.off(w, i * 2560 * Ko), .s = dv.off(sc, i * 2560 * (Ko / 32)) }, y, 1, 2560, Ko, 0, 2560, true);
                try d.sync();
                const dt = @as(f64, @floatFromInt(l1.nowNs() - t0)) / 36e9;
                if (pass > 0) std.debug.print("bw out_proj 2560x4096 {s}: {d:.1} us = {d:.0} GB/s\n", .{ which, dt * 1e6, 2560.0 * 4096.0 / dt / 1e9 });
            }
        }
        dv.gemv_force = "";
    }
    for (0..3) |pass| {
        inline for (.{ "gemv_mx 1 row, all 36 layers' rows in one launch", "gemv_mx 1 row, one layer's in_proj (16480x2560)" }, 0..) |name, v| {
            const n = if (v == 0) N else N1;
            try d.sync();
            const t0 = l1.nowNs();
            try dv.gemmMx(&d, x, .{ .v = w, .s = sc }, y, 1, n, K, 0, n, false);
            try d.sync();
            const dt = @as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9;
            if (pass > 0) std.debug.print("bw {s}: {d:.3} ms = {d:.0} GB/s\n", .{ name, dt * 1e3, @as(f64, @floatFromInt(n * K)) / dt / 1e9 });
        }
    }
    for (0..3) |_| {
        // 2349 near-empty launches (a decode step's count): host append cost vs GPU completion
        try d.sync();
        const t0 = l1.nowNs();
        for (0..2349) |_| try d.launch(kf, .{ .x = 1 }, .{ w, out, @as(i64, 64) });
        const t1 = l1.nowNs();
        try d.sync();
        const t2 = l1.nowNs();
        std.debug.print("bw launches: 2349 appended in {d:.2} ms ({d:.2} us each), drained {d:.2} ms later\n", .{ @as(f64, @floatFromInt(t1 - t0)) / 1e6, @as(f64, @floatFromInt(t1 - t0)) / 2349e3, @as(f64, @floatFromInt(t2 - t1)) / 1e6 });
    }
    for (0..3) |pass| {
        inline for (.{ "rows", "rows4", "flat" }, 0..) |name, v| {
            try d.sync();
            const t0 = l1.nowNs();
            switch (v) {
                0 => try d.launch(kr, .{ .x = @intCast((N + 15) / 16) }, .{ w, out, @as(i32, @intCast(N)), @as(i32, @intCast(K)) }),
                1 => try d.launch(kr4, .{ .x = @intCast((N / 4 + 15) / 16) }, .{ w, out, @as(i32, @intCast(N)), @as(i32, @intCast(K)) }),
                else => try d.launch(kf, .{ .x = 4096 }, .{ w, out, @as(i64, @intCast(bytes)) }),
            }
            try d.sync();
            const dt = @as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9;
            if (pass > 0) std.debug.print("bw {s}: {d:.1} GB in {d:.2} ms = {d:.0} GB/s\n", .{ name, @as(f64, @floatFromInt(bytes)) / 1e9, dt * 1e3, @as(f64, @floatFromInt(bytes)) / dt / 1e9 });
        }
    }
}

/// Q4_MODE=ar: the TP allreduce's latency on the 4 cards, R dependent rounds of `n` f32 a rank (a
/// decode step's hidden row is 2560). Each round: ar_step makes the partial from the last sum, the
/// exchange runs, ar_sum4 adds the four in rank order. Variants: none (local only, the kernel floor),
/// push by copy-engine memcpy, push by peer-store kernel, pull (peer loads in ar_sum4); each at
/// subdevice and host event scope. The sums are checked against the host every pass.
fn arProbe() !void {
    const ga = std.heap.page_allocator;
    var devs: [4]dv.Dev = undefined;
    try dv.Dev.openPeers(4, devs[0..]);
    var gpus: [4]ze.Gpu = undefined;
    for (0..4) |i| gpus[i] = devs[i].g;
    defer ze.Gpu.closePeers(gpus[0..]);
    const img_ = @import("xpu_qwen4_kernels");
    const R: usize = 96;
    const widths = [_]usize{ 2560, 2560 * 8 };
    var kst: [4]ze.H = undefined;
    var ksum: [4]ze.H = undefined;
    var kpush: [4]ze.H = undefined;
    for (0..4) |r| {
        const m = try devs[r].module(img_.hc[0..]);
        kst[r] = try devs[r].kernel(m, "ar_step", 256);
        ksum[r] = try devs[r].kernel(m, "ar_sum4", 256);
        kpush[r] = try devs[r].kernel(m, "ar_push3", 256);
    }
    const NMAX = widths[widths.len - 1];
    // per card: part[2] (double-buffered by round parity), slot[2][4] (rank order; own slot = part), out
    var part: [4][2]*anyopaque = undefined;
    var slot: [4][2][4]*anyopaque = undefined;
    var out: [4]*anyopaque = undefined;
    for (0..4) |r| {
        for (0..2) |b| {
            part[r][b] = try devs[r].alloc(NMAX * 4);
            for (0..4) |q| slot[r][b][q] = if (q == r) part[r][b] else try devs[r].alloc(NMAX * 4);
        }
        out[r] = try devs[r].alloc(NMAX * 4);
    }
    const zeros = try ga.alloc(u8, NMAX * 4);
    defer ga.free(zeros);
    @memset(zeros, 0);
    for (0..4) |r| try devs[r].copyIn(out[r], zeros);
    const host = try ga.alloc(f32, NMAX);
    defer ga.free(host);
    const back = try ga.alloc(f32, NMAX);
    defer ga.free(back);
    const scopes = [_]u32{ 1, 4 };
    var evs: [2][R * 4]ze.H = undefined;
    for (scopes, 0..) |sc, si| try ze.Gpu.sharedEventsScope(gpus[0..], evs[si][0..], sc);
    const names = [_][]const u8{ "local only", "push memcpy", "push kernel", "pull" };
    var queues: [4]ze.H = undefined;
    var regs: [4]ze.H = undefined;
    var imms: [4]ze.H = undefined;
    for (0..4) |r| {
        queues[r] = try devs[r].g.queue(0);
        regs[r] = try devs[r].g.regularList(0);
        imms[r] = devs[r].list;
    }
    for ([_]bool{ false, true }) |graph| for (widths) |n| {
        const ni: i32 = @intCast(n);
        const grid: ze.GroupCount = .{ .x = @intCast((n + 255) / 256) };
        for (0..4) |variant| {
            for (scopes, 0..) |sc, si| {
                if (variant == 0 and si == 1) continue;
                var best: f64 = 1e9;
                for (0..5) |pass| {
                    for (0..4) |r| try devs[r].copyIn(out[r], zeros);
                    for (evs[si]) |e| try ze.check(gpus[0].api.zeEventHostReset(e));
                    if (graph) for (0..4) |r| {
                        try ze.check(devs[r].g.api.zeCommandListReset(regs[r]));
                        devs[r].list = regs[r];
                    };
                    var t0 = l1.nowNs();
                    for (0..R) |i| {
                        const b = i & 1;
                        for (0..4) |r| {
                            const d = &devs[r];
                            try d.launch(kst[r], grid, .{ out[r], part[r][b], @as(f32, @floatFromInt(r + 1)), ni });
                            switch (variant) {
                                0 => {},
                                1 => {
                                    for (0..4) |q| if (q != r) try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, slot[q][b][r], part[r][b], n * 4, null, 0, null));
                                },
                                2 => {
                                    var dst: [3]*anyopaque = undefined;
                                    var k: usize = 0;
                                    for (0..4) |q| if (q != r) {
                                        dst[k] = slot[q][b][r];
                                        k += 1;
                                    };
                                    try d.launch(kpush[r], grid, .{ part[r][b], dst[0], dst[1], dst[2], ni });
                                },
                                else => {},
                            }
                            if (variant != 0) try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, evs[si][i * 4 + r]));
                        }
                        for (0..4) |r| {
                            const d = &devs[r];
                            if (variant != 0) {
                                var w: [3]ze.H = undefined;
                                var k: usize = 0;
                                for (0..4) |q| if (q != r) {
                                    w[k] = evs[si][i * 4 + q];
                                    k += 1;
                                };
                                try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 3, &w));
                            }
                            if (variant == 3) {
                                try d.launch(ksum[r], grid, .{ part[0][b], part[1][b], part[2][b], part[3][b], out[r], ni });
                            } else if (variant == 0) {
                                try d.launch(ksum[r], grid, .{ part[r][b], part[r][b], part[r][b], part[r][b], out[r], ni });
                            } else {
                                try d.launch(ksum[r], grid, .{ slot[r][b][0], slot[r][b][1], slot[r][b][2], slot[r][b][3], out[r], ni });
                            }
                        }
                    }
                    if (graph) {
                        for (0..4) |r| {
                            try ze.check(devs[r].g.api.zeCommandListClose(regs[r]));
                            devs[r].list = imms[r];
                        }
                        t0 = l1.nowNs();
                        for (0..4) |r| {
                            var one = [1]ze.H{regs[r]};
                            try ze.check(devs[r].g.api.zeCommandQueueExecuteCommandLists(queues[r], 1, &one, null));
                        }
                        for (0..4) |r| try ze.check(devs[r].g.api.zeCommandQueueSynchronize(queues[r], std.math.maxInt(u64)));
                    } else for (0..4) |r| try devs[r].sync();
                    const dt = @as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9;
                    if (pass > 0) best = @min(best, dt);
                    // host model of the same R rounds, f32 in the same order
                    var hv: [4][]f32 = undefined;
                    for (0..4) |r| {
                        hv[r] = try ga.alloc(f32, n);
                        @memset(hv[r], 0);
                    }
                    defer for (hv) |h| ga.free(h);
                    const tmp = try ga.alloc(f32, 4 * n);
                    defer ga.free(tmp);
                    for (0..R) |_| {
                        for (0..4) |r| for (0..n) |j| {
                            tmp[r * n + j] = hv[r][j] * 0.25 + @as(f32, @floatFromInt(r + 1));
                        };
                        for (0..4) |r| for (0..n) |j| {
                            hv[r][j] = if (variant == 0) ((tmp[r * n + j] + tmp[r * n + j]) + tmp[r * n + j]) + tmp[r * n + j] else ((tmp[j] + tmp[n + j]) + tmp[2 * n + j]) + tmp[3 * n + j];
                        };
                    }
                    var bad: usize = 0;
                    for (0..4) |r| {
                        try devs[r].read(out[r], std.mem.sliceAsBytes(back[0..n]));
                        for (0..n) |j| {
                            if (@as(u32, @bitCast(back[j])) != @as(u32, @bitCast(hv[r][j]))) bad += 1;
                        }
                    }
                    if (bad != 0) std.debug.print("ar: {s} scope {d} n {d} pass {d}: {d} values differ from the host model\n", .{ names[variant], sc, n, pass, bad });
                }
                std.debug.print("ar {s} {s:<12} scope {d} n {d:>6}: {d:>7.1} us a round ({d} rounds)\n", .{ if (graph) "graph" else "imm  ", names[variant], sc, n, best / R * 1e6, R });
            }
        }
    };
}

//! The clamped fp64 PLE reference for qwen4_exp's layer-1 block. Written from the Rung-5 spec
//! (docs/receipts/fn-family-s34/README.md) before the kernel existed.
//!
//! It runs the block one stage at a time and ADOPTS the device's plane at every boundary before
//! computing the next stage, so what each stage's number measures is that stage's arithmetic GIVEN
//! identical inputs, not the accumulation of everything upstream. The convention is the L1
//! fixture's clamped pass: within one bf16 ulp at the element's own magnitude is a pass; anything
//! beyond is a cluster. `hout` is the one named boundary (a sum of two adopted planes) and carries
//! the propagated budget instead.
//!
//! Rounding points, in the spec's order: key_raw, key, value, query, the dot's sum,
//! dot/sqrt(2560), the copysign root, sigmoid, gated, normed, the conv's fma sum, silu,
//! gated+branch, h+(...). The rms sums are f32 trees, as the kernels'.
//!
//! Two checkpoint-first resolutions are honoured: the three norms are Gemma-style (1 + w), and
//! value_proj is [2560,2560] so one value vector a token is broadcast over the four stream gates.
const std = @import("std");
const ck = @import("qwen4exp_ck.zig");
const core = @import("core");

pub const WIDE: usize = 10240;
pub const D: usize = 2560;
pub const S: usize = 4;
pub const HEADS: usize = 16;
pub const RV: usize = 160;
pub const TAPS: usize = 4;
pub const DIL: usize = 3;
pub const NT: usize = (TAPS - 1) * DIL; // 9
pub const ROW_BYTES: usize = 90;
pub const EPS: f32 = 1e-6;

// ---------------------------------------------------------------- the n-gram table geometry

pub const eos: u32 = 248044;
pub const mult = [3]u64{ 23703573157769, 20109073645365, 8052911324071 };
pub const sizes = [16]u64{ 20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171 };
pub const offsets = [16]usize{ 0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275 };
pub const total_rows: usize = 320001536; // the 16 slabs padded to the 128-way grid
pub const shard_rows: usize = 2500012;
pub const shards: usize = 128;
pub const rows_per_card: usize = total_rows / 4; // 80,000,384 = 32 shards

/// The 16 global row ids of `token` given the two preceding tokens (h1 the most recent).
/// shifted = [token, h1, h0], with h0 masked when h1 is eos; head h mixes the first 2 + h/8 of them.
pub fn idsFor(token: u32, h1: u32, h0: u32, out: *[16]usize) void {
    const sh = [3]u32{ token, h1, if (h1 == eos) eos else h0 };
    for (0..HEADS) |h| {
        var m: u64 = 0;
        const n = 2 + h / 8;
        for (0..n) |j| m ^= @as(u64, sh[j]) *% mult[j];
        const si: i64 = @bitCast(m);
        const sz: i64 = @intCast(sizes[h]);
        out[h] = offsets[h] + @as(usize, @intCast(@mod(si, sz)));
    }
}

/// The card a global row lives on, and its byte offset in that card's contiguous 90-B plane.
pub fn rowCard(row: usize) usize {
    return row / rows_per_card;
}
pub fn rowByte(row: usize) usize {
    return (row % rows_per_card) * ROW_BYTES;
}

// ---------------------------------------------------------------- NVFP4 decode

/// 160 values from a 90-B row: 80 fp4 code bytes (low nibble = even column) + 10 e4m3 scales,
/// one a 16-value group. e2m1 has 3 significand bits and e4m3 has 4, so the product is exact in
/// bf16: there is no rounding point here.
/// The table's one global NVFP4 scale (ngram_embedding.weight_scale_2), set by the loader.
pub var table_scale: f64 = 1.0;

pub fn dequantRow(codes: []const u8, scales: []const u8, out: []f64) void {
    for (0..RV) |vi| {
        const byte = codes[vi >> 1];
        const nib: u8 = if (vi & 1 == 0) byte & 0xF else byte >> 4;
        out[vi] = core.quant.nvfp4.e2m1(nib) * core.quant.fp8.e4m3(scales[vi >> 4]) * table_scale;
    }
}

/// A whole row plane: [rows][16][160] -> [rows][2560], the width key_proj and value_proj take.
pub fn dequantPlane(gpa: std.mem.Allocator, rows: usize, stage: []const u8) ![]f64 {
    if (stage.len != rows * HEADS * ROW_BYTES) return error.BadStage;
    const out = try gpa.alloc(f64, rows * D);
    var tmp: [RV]f64 = undefined;
    for (0..rows) |r| {
        for (0..HEADS) |h| {
            const at = (r * HEADS + h) * ROW_BYTES;
            dequantRow(stage[at .. at + 80], stage[at + 80 .. at + 90], &tmp);
            @memcpy(out[r * D + h * RV ..][0..RV], &tmp);
        }
    }
    return out;
}

// ---------------------------------------------------------------- rounding, as the kernels do it

pub fn bf(v: f32) f32 {
    return ck.bf16ToF32(ck.toBf16(v));
}
pub fn bfd(v: f64) f64 {
    return @floatCast(bf(@floatCast(v)));
}
pub fn ulpBf16At(v: f32) f64 {
    const mag: u32 = @as(u32, @bitCast(v)) & 0x7FFF_FFFF;
    const b: u32 = mag >> 16;
    if (b == 0) return 9.183549615799121e-41;
    if (b >= 0x7F7F) return @as(f64, @abs(v)) * 0x1p-7;
    const nxt: f32 = @bitCast((b + 1) << 16);
    return @as(f64, nxt) - @as(f64, @abs(v));
}

pub const Wts = struct {
    key: []const u16, // [10240][2560]
    val: []const u16, // [2560][2560]
    conv: []const u16, // [10240][4]
    nk: []const f32,
    nq: []const f32,
    nc: []const f32,
};

/// The device's planes, read back. Every one is adopted in turn.
pub const DevPlanes = struct {
    embed: []const u16,
    key_raw: []const u16,
    key: []const u16,
    query: []const u16,
    value: []const u16,
    gate: []const f32,
    gated: []const u16,
    normed: []const u16,
    branch: []const u16,
    hout: []const u16,
};

pub const Out = struct {
    embed: []f64, // rows*D: the token's 2560 table values
    key_raw: []f64,
    key: []f64,
    query: []f64,
    value: []f64,
    dot: []f64,
    gate: []f64,
    gated: []f64,
    normed: []f64,
    conv: []f64,
    branch: []f64,
    hout: []f64,
    tail: []u16,
};

pub fn allocOut(gpa: std.mem.Allocator, rows: usize) !Out {
    return .{
        .embed = try gpa.alloc(f64, rows * D),
        .key_raw = try gpa.alloc(f64, rows * WIDE),
        .key = try gpa.alloc(f64, rows * WIDE),
        .query = try gpa.alloc(f64, rows * WIDE),
        .value = try gpa.alloc(f64, rows * D),
        .dot = try gpa.alloc(f64, rows * S),
        .gate = try gpa.alloc(f64, rows * S),
        .gated = try gpa.alloc(f64, rows * WIDE),
        .normed = try gpa.alloc(f64, rows * WIDE),
        .conv = try gpa.alloc(f64, rows * WIDE),
        .branch = try gpa.alloc(f64, rows * WIDE),
        .hout = try gpa.alloc(f64, rows * WIDE),
        .tail = try gpa.alloc(u16, NT * WIDE),
    };
}

pub fn freeOut(gpa: std.mem.Allocator, o: *Out) void {
    gpa.free(o.embed);
    gpa.free(o.key_raw);
    gpa.free(o.key);
    gpa.free(o.query);
    gpa.free(o.value);
    gpa.free(o.dot);
    gpa.free(o.gate);
    gpa.free(o.gated);
    gpa.free(o.normed);
    gpa.free(o.conv);
    gpa.free(o.branch);
    gpa.free(o.hout);
    gpa.free(o.tail);
}

fn dotBf(x: []const f64, w: []const u16, k: usize) f64 {
    var acc: f64 = 0;
    for (0..k) |i| acc += x[i] * @as(f64, ck.bf16ToF32(w[i]));
    return acc;
}

fn rmsInvF(x: []const f64, n: usize) f32 {
    var ss: f32 = 0;
    for (0..n) |i| {
        const v: f32 = @floatCast(x[i]);
        ss = @mulAdd(f32, v, v, ss);
    }
    const fd: f32 = @floatFromInt(n);
    return 1.0 / @sqrt(ss / fd + EPS);
}

fn rmsInvBf(x: []const u16, n: usize) f32 {
    var ss: f32 = 0;
    for (0..n) |i| {
        const v = ck.bf16ToF32(x[i]);
        ss = @mulAdd(f32, v, v, ss);
    }
    const fd: f32 = @floatFromInt(n);
    return 1.0 / @sqrt(ss / fd + EPS);
}

// ---------------------------------------------------------------- the gate

pub const PlaneStat = struct {
    n: usize = 0,
    within: usize = 0,
    beyond: usize = 0,
    material: usize = 0,
    max_within: f64 = 0,
    max_beyond: f64 = 0,
    exact: usize = 0,
    gated: bool = true, // false for the named boundaries
    first: usize = 0, // the first beyond-ulp element, for the receipt
    first_dev: f64 = 0,
};

pub const Report = struct {
    embed: PlaneStat = .{},
    key_raw: PlaneStat = .{},
    value: PlaneStat = .{},
    key: PlaneStat = .{},
    query: PlaneStat = .{},
    gate: PlaneStat = .{},
    gated: PlaneStat = .{},
    normed: PlaneStat = .{},
    branch: PlaneStat = .{},
    hout: PlaneStat = .{ .gated = false },
};

/// Adopt the device's value at every element and classify: within one ulp of bf16 at the element's
/// own magnitude (plus any propagated budget in `allow`), or beyond. `exact` counts bit-identical
/// encodings, which is what the embed plane should be (the decode has no rounding point).
pub fn adoptBf(refv: []f64, dev: []const u16, allow: ?[]const f64) PlaneStat {
    var st: PlaneStat = .{};
    for (dev, 0..) |raw, i| {
        const dvf = @as(f64, ck.bf16ToF32(raw));
        const u = ulpBf16At(@floatCast(dvf)) + (if (allow) |a| a[i] else 0);
        const d = @abs(refv[i] - dvf);
        st.n += 1;
        if (ck.toBf16(@floatCast(refv[i])) == raw) st.exact += 1;
        refv[i] = dvf;
        if (d <= u) {
            st.within += 1;
            st.max_within = @max(st.max_within, d);
        } else {
            if (st.beyond == 0) {
                st.first = i;
                st.first_dev = dvf;
            }
            st.beyond += 1;
            st.max_beyond = @max(st.max_beyond, d);
            if (d > 1e-5) st.material += 1;
        }
    }
    return st;
}

pub fn report(tag: []const u8, st: PlaneStat) void {
    std.debug.print("    {s:<8} n {d:>7}  within {d:>7}  beyond {d:>5} ({d} material)  exact {d:>7}  max|d| within {e:.2} beyond {e:.2}{s}\n", .{ tag, st.n, st.within, st.beyond, st.material, st.exact, st.max_within, st.max_beyond, if (st.gated) "" else "  [named]" });
    if (st.beyond > 0) std.debug.print("      first beyond at {d}: device {e:.6}\n", .{ st.first, st.first_dev });
}

/// The whole block, clamped stage by stage. `embed` is the dequantised rows the device read (from
/// the device's own staging bytes); `h_in` the pre-PLE plane; `tail_in` the 9-row window.
pub fn runClamped(rows: usize, w: Wts, h_in: []const u16, embed: []const f64, tail_in: []const u16, dp: DevPlanes, o: *Out) !Report {
    var rep: Report = .{};
    @memcpy(o.embed, embed);

    // 1. the table gather: no rounding point, so this must be bit-identical
    rep.embed = adoptBf(o.embed, dp.embed, null);

    // 2. key_raw[j] = bf(sum_d embed[d] * key_proj[j][d]); value[d'] = bf(sum_d embed[d] * value_proj[d'][d])
    for (0..rows) |r| {
        const x = o.embed[r * D ..][0..D];
        for (0..WIDE) |j| o.key_raw[r * WIDE + j] = bfd(dotBf(x, w.key[j * D ..][0..D], D));
        for (0..D) |d| o.value[r * D + d] = bfd(dotBf(x, w.val[d * D ..][0..D], D));
    }
    rep.key_raw = adoptBf(o.key_raw, dp.key_raw, null);
    rep.value = adoptBf(o.value, dp.value, null);

    // 3. key = bf((key_raw * krinv) * (1 + norm_key)); query = bf((h * qrinv) * (1 + norm_query))
    for (0..rows) |r| {
        for (0..S) |s| {
            const kr = rmsInvF(o.key_raw[r * WIDE + s * D ..][0..D], D);
            const qr = rmsInvBf(h_in[r * WIDE + s * D ..][0..D], D);
            for (0..D) |d| {
                const i = r * WIDE + s * D + d;
                const kx: f32 = @floatCast(o.key_raw[i]);
                const hx = ck.bf16ToF32(h_in[i]);
                o.key[i] = bfd((kx * kr) * (1.0 + w.nk[s * D + d]));
                o.query[i] = bfd((hx * qr) * (1.0 + w.nq[s * D + d]));
            }
        }
    }
    rep.key = adoptBf(o.key, dp.key, null);
    rep.query = adoptBf(o.query, dp.query, null);

    // 4. dot = bf(bf(sum_d bf(key*query)) / sqrt(2560)); the copysign root; sigmoid
    const fsq: f32 = @sqrt(@as(f32, D));
    for (0..rows) |r| {
        for (0..S) |s| {
            var acc: f32 = 0;
            for (0..D) |d| {
                const i = r * WIDE + s * D + d;
                const kx: f32 = @floatCast(o.key[i]);
                const qx: f32 = @floatCast(o.query[i]);
                acc += bf(kx * qx);
            }
            o.dot[r * S + s] = bf(bf(acc) / fsq);
            var g: f32 = @floatCast(o.dot[r * S + s]);
            const mag = @sqrt(@max(@abs(g), 1e-6));
            g = bf(if (g > 0) mag else if (g < 0) -mag else 0);
            o.gate[r * S + s] = bfd(1.0 / (1.0 + @exp(-g)));
        }
    }
    {
        // the device keeps the gate as an f32 slot holding a bf16-rounded value
        const gb = try std.heap.page_allocator.alloc(u16, rows * S);
        defer std.heap.page_allocator.free(gb);
        for (0..rows * S) |i| gb[i] = ck.toBf16(dp.gate[i]);
        rep.gate = adoptBf(o.gate, gb, null);
    }

    // 5. gated = bf(gate_s * value[d]); normed = bf((gated * crinv) * (1 + norm_conv))
    for (0..rows) |r| {
        for (0..WIDE) |e| {
            const s = e / D;
            const gs: f32 = @floatCast(o.gate[r * S + s]);
            const vd: f32 = @floatCast(o.value[r * D + (e % D)]);
            o.gated[r * WIDE + e] = bfd(gs * vd);
        }
        for (0..S) |s| {
            const cr = rmsInvF(o.gated[r * WIDE + s * D ..][0..D], D);
            for (0..D) |d| {
                const i = r * WIDE + s * D + d;
                const gx: f32 = @floatCast(o.gated[i]);
                o.normed[i] = bfd((gx * cr) * (1.0 + w.nc[s * D + d]));
            }
        }
    }
    rep.gated = adoptBf(o.gated, dp.gated, null);
    rep.normed = adoptBf(o.normed, dp.normed, null);

    // 6. the 4-tap dilation-3 conv over the 9-row window then this chunk, then silu
    for (0..rows) |r| {
        for (0..WIDE) |e| {
            var acc: f32 = 0;
            inline for (0..TAPS) |t| {
                const at = r + t * DIL;
                const xv: f32 = if (at < NT) ck.bf16ToF32(tail_in[at * WIDE + e]) else @floatCast(o.normed[(at - NT) * WIDE + e]);
                acc = @mulAdd(f32, ck.bf16ToF32(w.conv[e * TAPS + t]), xv, acc);
            }
            o.conv[r * WIDE + e] = bfd(acc);
            const a: f32 = @floatCast(o.conv[r * WIDE + e]);
            o.branch[r * WIDE + e] = bfd(a / (1.0 + @exp(-a)));
        }
    }
    rep.branch = adoptBf(o.branch, dp.branch, null);

    // 7. hout = bf(h + bf(gated + branch)): the one named boundary, so it carries the budget of the
    // two planes it sums rather than being gated at one ulp of its own.
    {
        const gpa = std.heap.page_allocator;
        const allow = try gpa.alloc(f64, rows * WIDE);
        defer gpa.free(allow);
        for (0..rows * WIDE) |i| {
            const gv = ck.bf16ToF32(dp.gated[i]);
            const bv = ck.bf16ToF32(dp.branch[i]);
            allow[i] = ulpBf16At(@floatCast(bf(gv + bv))) + ulpBf16At(ck.bf16ToF32(h_in[i]));
        }
        for (0..rows) |r| {
            for (0..WIDE) |e| {
                const gx: f32 = @floatCast(o.gated[r * WIDE + e]);
                const bx: f32 = @floatCast(o.branch[r * WIDE + e]);
                o.hout[r * WIDE + e] = bfd(ck.bf16ToF32(h_in[r * WIDE + e]) + @as(f32, @floatCast(bfd(gx + bx))));
            }
        }
        rep.hout = adoptBf(o.hout, dp.hout, allow);
    }

    // the next window: seq[rows .. rows+9]
    for (0..NT) |j| {
        const at = rows + j;
        for (0..WIDE) |e| {
            o.tail[j * WIDE + e] = if (at < NT) tail_in[at * WIDE + e] else ck.toBf16(@floatCast(o.normed[(at - NT) * WIDE + e]));
        }
    }
    return rep;
}

/// The standing tolerance: a clamped pass, and no NEW beyond-ulp CLUSTER. A cluster is two or more
/// beyond-ulp elements in one plane, or any element more than 1e-5 out (material). One isolated
/// element at an f64-vs-DPAS cancellation point is not a cluster, and is printed for the receipt.
pub fn ok(rep: Report) bool {
    const planes = [_]PlaneStat{ rep.embed, rep.key_raw, rep.value, rep.key, rep.query, rep.gate, rep.gated, rep.normed, rep.branch };
    for (planes) |p| {
        if (p.material > 0 or p.beyond > 1) return false;
    }
    return true;
}

pub fn print(rep: Report, label: []const u8, rows: usize, secs: f64) void {
    std.debug.print("  PLE gate [{s}]: {d} rows, reference {d:.1} s -> {s}\n", .{ label, rows, secs, if (ok(rep)) "PASS" else "FAIL" });
    report("embed", rep.embed);
    report("key_raw", rep.key_raw);
    report("value", rep.value);
    report("key", rep.key);
    report("query", rep.query);
    report("gate", rep.gate);
    report("gated", rep.gated);
    report("normed", rep.normed);
    report("branch", rep.branch);
    report("hout", rep.hout);
}

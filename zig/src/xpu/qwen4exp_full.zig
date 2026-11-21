//! The TP4 rung's expert path: 512 routed experts packed NVFP4, 128 a rank, the real router over all
//! 512, one layer's decode round on four peer-accessible cards, and the cross-rank exchange of the
//! expert outputs.
//!
//! Placement: the round is a global counting sort over all 512 experts (the same order on every
//! rank, fn_route's determinism contract), so expert e's pairs occupy one contiguous run of ey slots
//! [off(e), off(e)+cnt(e)). A rank owns the run of its own 128 experts and writes only that run;
//! every other slot is one contiguous 2560-f32 copy out of its owner's ey plane. That is the shape
//! fn_expert_gemm's out_base expects: out_base[item] is the run's first slot and the kernel writes
//! cnt rows forward from it, so `members` and `out_base` are both indexed by the global slot.
//!
//! Mode: Q4_MODE=tp4moe [TF_TP4_LAYER=n] [TF_TP4_ROWS=64] [TF_TP4_SAMPLE=k]
//!       [TF_TP4_ONLY=gate] [TF_TP4_MAXITEMS=n]
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const csf = @import("csf");
const tile = @import("nvfp4_tile");
const kb = @import("fn_moe_kernels");

const gpa = std.heap.page_allocator;
const RANKS: usize = 4;
const NE: usize = 512; // routed experts
const NLOC: usize = NE / RANKS; // 128 a rank
const TOPK: usize = 10;
const SLOTS: usize = TOPK; // ey slots a row
const HID: usize = 2560;
const MOE: usize = 640;
const GI = 1 << 30;

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

fn envU(name: [*:0]const u8, dflt: usize) usize {
    const s = env(name) orelse return dflt;
    return std.fmt.parseInt(usize, s, 10) catch dflt;
}

fn e4m3(b: u8) f64 {
    const s: f64 = if (b & 0x80 != 0) -1 else 1;
    const e: i32 = @intCast((b >> 3) & 0xF);
    const m: u32 = b & 0x7;
    if (e == 0) return s * @as(f64, @floatFromInt(m)) / 8.0 * std.math.ldexp(@as(f64, 1.0), -6);
    return s * (1.0 + @as(f64, @floatFromInt(m)) / 8.0) * std.math.ldexp(@as(f64, 1.0), e - 7);
}

fn e2m1(nib: u8) f64 {
    const tab = [16]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    return tab[nib & 0xF];
}

// ---------------------------------------------------------------- one expert matrix, packed

const Mat = struct {
    n: usize,
    k: usize,
    codes: []u8,
    scales: []u8, // [n][k/16] e4m3
    gscale: f32,
    blocks: []u8,
    bases: []u8,
    abs_rows: []u16,
    abs_bytes: []u8,

    fn deinit(m: *Mat) void {
        gpa.free(m.codes);
        gpa.free(m.scales);
        gpa.free(m.blocks);
        gpa.free(m.bases);
        gpa.free(m.abs_rows);
        gpa.free(m.abs_bytes);
    }

    /// The weight at [row][col] as the checkpoint stores it, in f64 (the reference's view).
    fn at(m: *const Mat, row: usize, col: usize) f64 {
        const byte = m.codes[row * (m.k / 2) + col / 2];
        const nib: u8 = if (col & 1 == 0) byte & 0xF else byte >> 4;
        return e2m1(nib) * e4m3(m.scales[row * (m.k / 16) + col / 16]) * @as(f64, m.gscale);
    }
};

fn loadMat(c: *ck.Ck, layer: usize, e: usize, mat: []const u8, n: usize, k: usize) !Mat {
    var name: [192]u8 = undefined;
    const w = try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ layer, e, mat });
    const codes = try c.raw(w);
    var nb: [224]u8 = undefined;
    const fname = try std.fmt.bufPrint(&nb, "{s}_scale.nvfp4_csf_fixed", .{w});
    const fixed = try c.raw(fname);
    const ename = try std.fmt.bufPrint(&nb, "{s}_scale.nvfp4_csf_exceptions", .{w});
    const exc = try c.raw(ename);
    const gname = try std.fmt.bufPrint(&nb, "{s}_scale_2", .{w});
    const g = try c.f32s(gname);
    defer gpa.free(fixed);
    defer gpa.free(exc);
    defer gpa.free(g);
    if (codes.len != n * (k / 2) or g.len != 1) return error.BadShape;
    const plane = csf.Plane.init(n, k / 16, fixed, exc) catch return error.BadCsf;
    const scales = try gpa.alloc(u8, n * (k / 16));
    errdefer gpa.free(scales);
    try plane.decode(scales, 0, n, 0, k / 16);
    const tiles = try tile.pack(gpa, scales, codes, n, k);
    return .{
        .n = n,
        .k = k,
        .codes = codes,
        .scales = scales,
        .gscale = g[0],
        .blocks = tiles.blocks,
        .bases = tiles.bases,
        .abs_rows = tiles.absolute_rows,
        .abs_bytes = tiles.absolute_bytes,
    };
}

/// One matrix's 128 slices concatenated; slice `e` is expert `rank*128 + e`, all the same n and k.
const Packed = struct {
    w: *anyopaque,
    bases: *anyopaque,
    abs_rows: *anyopaque,
    abs_bytes: *anyopaque,
    gsc: *anyopaque, // per (slot, N16 block) weight_scale_2
    n: usize,
    k: usize,
    bytes: u64,

    fn deinit(p: *Packed, d: *dv.Dev) void {
        d.g.free(p.w);
        d.g.free(p.bases);
        d.g.free(p.abs_rows);
        d.g.free(p.abs_bytes);
        d.g.free(p.gsc);
    }
};

fn packMat(d: *dv.Dev, c: *ck.Ck, layer: usize, mat: []const u8, n: usize, k: usize, rank: usize) !Packed {
    var blocks: std.ArrayList(u8) = .empty;
    defer blocks.deinit(gpa);
    var bases: std.ArrayList(u8) = .empty;
    defer bases.deinit(gpa);
    var absr: std.ArrayList(u16) = .empty;
    defer absr.deinit(gpa);
    var absb: std.ArrayList(u8) = .empty;
    defer absb.deinit(gpa);
    const nblk = n / 16;
    const gsc = try gpa.alloc(f32, NLOC * nblk);
    defer gpa.free(gsc);
    var ord_off: u32 = 0;
    var bytes: u64 = 0;
    for (0..NLOC) |i| {
        const e = rank * NLOC + i;
        var m = try loadMat(c, layer, e, mat, n, k);
        defer m.deinit();
        try blocks.appendSlice(gpa, m.blocks);
        try bases.appendSlice(gpa, m.bases);
        for (m.abs_rows) |o| try absr.append(gpa, if (o == tile.no_absolute) o else @intCast(o + ord_off));
        try absb.appendSlice(gpa, m.abs_bytes);
        ord_off += @intCast(m.abs_bytes.len / (k / 16));
        bytes += m.blocks.len + m.bases.len + m.abs_bytes.len;
        for (0..nblk) |cb| gsc[i * nblk + cb] = m.gscale;
    }
    const zero: [1]u8 = .{0};
    return .{
        .w = try d.upload(blocks.items),
        .bases = try d.upload(bases.items),
        .abs_rows = try d.upload(std.mem.sliceAsBytes(absr.items)),
        .abs_bytes = if (absb.items.len > 0) try d.upload(absb.items) else try d.upload(&zero),
        .gsc = try d.upload(std.mem.sliceAsBytes(gsc)),
        .n = n,
        .k = k,
        .bytes = bytes,
    };
}

fn launchGemm(d: *dv.Dev, k: ze.H, p: *const Packed, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, out_base: *anyopaque, out: *anyopaque, dlut: *anyopaque, item_count: u32) !void {
    const sgw: u32 = 8;
    const wgs: u32 = @intCast((p.n / 16 + sgw - 1) / sgw);
    try d.launch(k, .{ .x = item_count * wgs }, .{
        xdev, x_stride, members, items, out_base,
        p.w, p.bases, p.abs_rows, p.abs_bytes, dlut, out,
        @as(u32, @intCast(p.n)), @as(u32, @intCast(p.k)), @as(u32, @intCast(p.k / 32)),
        wgs, @as(f32, 0), p.gsc, item_count,
    });
}

// ---------------------------------------------------------------- routing (host, f64, replicated)

const Pick = struct { e: u32, w: f32 };

fn route(gate: []const u16, x16: []const u16, rows: usize) ![]Pick {
    const out = try gpa.alloc(Pick, rows * TOPK);
    var logits = try gpa.alloc(f64, NE);
    defer gpa.free(logits);
    for (0..rows) |r| {
        @memset(logits, 0);
        for (0..HID) |j| {
            const xv = @as(f64, ck.f16ToF32(x16[r * HID + j]));
            if (xv == 0) continue;
            for (0..NE) |e| logits[e] += xv * @as(f64, ck.bf16ToF32(gate[e * HID + j]));
        }
        var best: [TOPK]f64 = @splat(-std.math.inf(f64));
        var bi: [TOPK]u32 = @splat(0);
        for (0..NE) |e| {
            var slot: usize = TOPK;
            for (0..TOPK) |i| {
                if (logits[e] > best[i]) {
                    slot = i;
                    break;
                }
            }
            if (slot < TOPK) {
                var j: usize = TOPK - 1;
                while (j > slot) : (j -= 1) {
                    best[j] = best[j - 1];
                    bi[j] = bi[j - 1];
                }
                best[slot] = logits[e];
                bi[slot] = @intCast(e);
            }
        }
        var sum: f64 = 0;
        for (0..TOPK) |i| sum += @exp(best[i] - best[0]);
        for (0..TOPK) |i| out[r * TOPK + i] = .{ .e = bi[i], .w = @floatCast(@exp(best[i] - best[0]) / sum) };
    }
    return out;
}

// ---------------------------------------------------------------- the global round layout

const Plan = struct {
    items: std.ArrayList(u32) = .empty, // per local expert: (local slot, global first, cnt)
    members: []u32 = &.{}, // plane-wide: x row per global slot
    slot_owner: []u32 = &.{}, // plane-wide: which rank writes that slot
    cnt: usize = 0,

    fn deinit(p: *Plan) void {
        p.items.deinit(gpa);
        if (p.members.len > 0) gpa.free(p.members);
        if (p.slot_owner.len > 0) gpa.free(p.slot_owner);
    }
};

/// The global counting sort: expert e's pairs are the contiguous run [off(e), off(e)+cnt(e)), in
/// (row, top-k index) order. Every rank derives the same table from the same picks, so `members` and
/// `slot_owner` are plane-wide and a rank fills only its own run.
fn planGlobal(picks: []const Pick, rank: usize, rows: usize) !Plan {
    var counts = try gpa.alloc(u32, NE);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (0..rows) |row| {
        for (0..TOPK) |j| counts[picks[row * TOPK + j].e] += 1;
    }
    var offs = try gpa.alloc(u32, NE);
    defer gpa.free(offs);
    var at: u32 = 0;
    for (0..NE) |e| {
        offs[e] = at;
        at += counts[e];
    }
    var p: Plan = .{};
    const plane = rows * SLOTS;
    p.slot_owner = try gpa.alloc(u32, plane);
    p.members = try gpa.alloc(u32, plane);
    @memset(p.members, 0);
    for (0..NE) |e| {
        const o = e / NLOC;
        for (offs[e]..offs[e] + counts[e]) |s| p.slot_owner[s] = @intCast(o);
    }
    p.cnt = 0;
    for (0..NLOC) |i| p.cnt += counts[rank * NLOC + i];
    var cursor = try gpa.alloc(u32, NE);
    defer gpa.free(cursor);
    @memcpy(cursor, offs);
    for (0..NLOC) |i| {
        const e = rank * NLOC + i;
        if (counts[e] == 0) continue;
        try p.items.appendSlice(gpa, &.{ @intCast(i), offs[e], counts[e] });
    }
    for (0..rows) |row| {
        for (0..TOPK) |j| {
            const e = picks[row * TOPK + j].e;
            if (e / NLOC != rank) continue;
            const q = cursor[e];
            p.members[q] = @intCast(row);
            cursor[e] = q + 1;
        }
    }
    return p;
}

fn lutBuild() [256]f32 {
    var t: [256]f32 = undefined;
    for (0..256) |i| t[i] = @floatCast(e4m3(@intCast(i)));
    return t;
}

pub fn run() !void {
    const layer = envU("TF_TP4_LAYER", 0);
    const rows = envU("TF_TP4_ROWS", 64);
    const sample = envU("TF_TP4_SAMPLE", 3);
    const maxitems = envU("TF_TP4_MAXITEMS", 0);
    const only_gate = if (env("TF_TP4_ONLY")) |v| std.mem.eql(u8, v, "gate") else false;
    var c = try ck.Ck.open(gpa, "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    defer c.deinit();

    var devs: [RANKS]dv.Dev = undefined;
    try dv.Dev.openPeers(RANKS, devs[0..]);
    var gpus: [RANKS]ze.Gpu = undefined;
    for (0..RANKS) |i| gpus[i] = devs[i].g;
    defer ze.Gpu.closePeers(gpus[0..]);

    var mem0: [RANKS]u64 = undefined;
    for (0..RANKS) |i| mem0[i] = (try ze.Gpu.memory(&devs[i].g)).free;
    std.debug.print("tp4moe: layer {d}, {d} rows, {d} experts a rank, NVFP4 packed\n", .{ layer, rows, NLOC });

    const plane = rows * SLOTS;
    const x16 = try gpa.alloc(u16, rows * HID);
    defer gpa.free(x16);
    var st: u32 = 0x9e3779b9;
    for (x16) |*v| {
        st = st *% 1664525 +% 1013904223;
        const f = @as(f32, @floatFromInt((st >> 8) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = ck.f32ToF16(f);
    }

    var name: [128]u8 = undefined;
    const gate = try c.bf16(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.gate.weight", .{layer}));
    defer gpa.free(gate);
    if (gate.len != NE * HID) return error.BadShape;
    const picks = try route(gate, x16, rows);
    defer gpa.free(picks);

    var packs: [RANKS][3]Packed = undefined;
    var ey_dev: [RANKS]*anyopaque = undefined;
    var dlut: [RANKS]*anyopaque = undefined;
    var bytes: u64 = 0;
    for (0..RANKS) |r| {
        const d = &devs[r];
        packs[r][0] = try packMat(d, &c, layer, "gate_proj", MOE, HID, r);
        packs[r][1] = try packMat(d, &c, layer, "up_proj", MOE, HID, r);
        packs[r][2] = try packMat(d, &c, layer, "down_proj", HID, MOE, r);
        const lut = lutBuild();
        dlut[r] = try d.upload(std.mem.sliceAsBytes(&lut));
        ey_dev[r] = try d.alloc(plane * HID * 4);
        for (packs[r]) |p| bytes += p.bytes;
        std.debug.print("  rank {d}: {d} expert slices x 3 matrices, {d:.2} MB packed\n", .{ r, NLOC, @as(f64, @floatFromInt(packs[r][0].bytes + packs[r][1].bytes + packs[r][2].bytes)) / 1e6 });
    }

    var plans: [RANKS]Plan = undefined;
    for (0..RANKS) |r| plans[r] = try planGlobal(picks, r, rows);
    defer for (&plans) |*p| p.deinit();
    var total: usize = 0;
    for (plans) |p| total += p.cnt;
    std.debug.print("  round: {d} pairs over {d} experts, {d} slots a rank\n", .{ rows * TOPK, NE, total / RANKS });

    for (0..RANKS) |r| {
        const d = &devs[r];
        // the module is device-bound: one per card, not one shared handle
        const k8 = try d_kernel(d, kb.expert8[0..], "fn_expert_gemm", 128);
        const p = &plans[r];
        const xd = try d.upload(std.mem.sliceAsBytes(x16));
        defer d.g.free(xd);
        const items = try d.upload(std.mem.sliceAsBytes(p.items.items));
        defer d.g.free(items);
        const members = try d.upload(std.mem.sliceAsBytes(p.members));
        defer d.g.free(members);
        const ob = try gpa.alloc(u32, p.items.items.len / 3);
        defer gpa.free(ob);
        for (ob, 0..) |*o, i| o.* = p.items.items[3 * i + 1]; // out_base[item] = the run's first slot
        const obd = try d.upload(std.mem.sliceAsBytes(ob));
        defer d.g.free(obd);

        var n_items: u32 = @intCast(p.items.items.len / 3);
        if (maxitems > 0 and n_items > maxitems) n_items = @intCast(maxitems);
        const gbuf = try d.alloc(plane * MOE * 4);
        defer d.g.free(gbuf);
        const ubuf = try d.alloc(plane * MOE * 4);
        defer d.g.free(ubuf);
        std.debug.print("  rank {d}: {d} items, gate grid {d}\n", .{ r, n_items, n_items * @as(u32, @intCast((MOE / 16 + 7) / 8)) });
        try launchGemm(d, k8, &packs[r][0], xd, @intCast(HID), members, items, obd, gbuf, dlut[r], n_items);
        try d.sync();
        std.debug.print("  rank {d}: gate drained\n", .{r});
        if (only_gate) continue;
        try launchGemm(d, k8, &packs[r][1], xd, @intCast(HID), members, items, obd, ubuf, dlut[r], n_items);
        try d.sync();

        // silu(g)*u in fp32 on the host, rounded once to fp16: fn_swiglu writes bf16, which the
        // bf16 fixture path consumes, but the NVFP4 kernel's DPAS A operand is fp16.
        const g = try gpa.alloc(f32, plane * MOE);
        const u = try gpa.alloc(f32, plane * MOE);
        defer gpa.free(g);
        defer gpa.free(u);
        try d.read(gbuf, std.mem.sliceAsBytes(g));
        try d.read(ubuf, std.mem.sliceAsBytes(u));
        const act = try gpa.alloc(u16, plane * MOE);
        defer gpa.free(act);
        for (act, 0..) |*a, i| {
            const gv = g[i];
            a.* = ck.f32ToF16((gv / (1.0 + @exp(-gv))) * u[i]);
        }
        const actd = try d.upload(std.mem.sliceAsBytes(act));
        defer d.g.free(actd);
        // the down projection reads the act plane, which is slot-major, so its members are slots
        const slots = try gpa.alloc(u32, plane);
        defer gpa.free(slots);
        for (slots, 0..) |*v, i| v.* = @intCast(i);
        const slotd = try d.upload(std.mem.sliceAsBytes(slots));
        defer d.g.free(slotd);
        try launchGemm(d, k8, &packs[r][2], actd, @intCast(MOE), slotd, items, obd, ey_dev[r], dlut[r], n_items);
        try d.sync();
        std.debug.print("  rank {d}: down drained\n", .{r});
    }

    // the exchange: every foreign slot is one 2560-f32 copy out of its owner's ey plane
    var moved: u64 = 0;
    for (0..RANKS) |dst| {
        const d = &devs[dst];
        for (0..plane) |s| {
            const owner = plans[dst].slot_owner[s];
            if (owner == dst) continue;
            const offb = s * HID * 4;
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dv.off(ey_dev[dst], offb), dv.off(ey_dev[owner], offb), HID * 4, null, 0, null));
            moved += HID * 4;
        }
        try d.sync();
    }
    std.debug.print("tp4moe: exchange {d:.2} MB a forward, {d:.2} MB a rank\n", .{ @as(f64, @floatFromInt(moved)) / 1e6, @as(f64, @floatFromInt(moved / RANKS)) / 1e6 });

    var used: u64 = 0;
    for (0..RANKS) |i| {
        const now = (try ze.Gpu.memory(&devs[i].g)).free;
        const took = mem0[i] - now;
        used += took;
        std.debug.print("  rank {d}: resident {d:.3} GiB, free {d:.3} GiB\n", .{ i, @as(f64, @floatFromInt(took)) / GI, @as(f64, @floatFromInt(now)) / GI });
    }
    std.debug.print("tp4moe: packed experts {d:.3} GiB over 4 cards, {d:.3} GiB resident\n", .{ @as(f64, @floatFromInt(bytes)) / GI, @as(f64, @floatFromInt(used)) / GI });

    // the reference: k experts a rank, every row they took, dequantised on the host
    const ey = try gpa.alloc(f32, plane * HID);
    defer gpa.free(ey);
    try devs[0].read(ey_dev[0], std.mem.sliceAsBytes(ey));

    var worst: f64 = 0;
    var rms_e: f64 = 0;
    var rms_r: f64 = 0;
    var n_rows: usize = 0;
    for (0..RANKS) |r| {
        const p = &plans[r];
        var shown: usize = 0;
        var i: usize = 0;
        while (i < p.items.items.len / 3 and shown < sample) : (i += 1) {
            const loc = p.items.items[3 * i];
            const first = p.items.items[3 * i + 1];
            const cnt = p.items.items[3 * i + 2];
            const e = r * NLOC + loc;
            var mg = try loadMat(&c, layer, e, "gate_proj", MOE, HID);
            defer mg.deinit();
            var mu = try loadMat(&c, layer, e, "up_proj", MOE, HID);
            defer mu.deinit();
            var md = try loadMat(&c, layer, e, "down_proj", HID, MOE);
            defer md.deinit();
            var ref = try gpa.alloc(f64, HID);
            defer gpa.free(ref);
            var actf = try gpa.alloc(f64, MOE);
            defer gpa.free(actf);
            for (0..cnt) |q| {
                const row: usize = p.members[first + q];
                const slot: usize = first + q;
                for (0..MOE) |j| {
                    var a: f64 = 0;
                    var b: f64 = 0;
                    for (0..HID) |kk| {
                        const xv = @as(f64, ck.f16ToF32(x16[row * HID + kk]));
                        a += xv * mg.at(j, kk);
                        b += xv * mu.at(j, kk);
                    }
                    const av = a / (1.0 + @exp(-a)) * b;
                    actf[j] = @as(f64, ck.f16ToF32(ck.f32ToF16(@floatCast(av))));
                }
                for (0..HID) |cc| {
                    var s: f64 = 0;
                    for (0..MOE) |j| s += actf[j] * md.at(cc, j);
                    ref[cc] = s;
                }
                var mx: f64 = 0;
                var se: f64 = 0;
                var sr: f64 = 0;
                for (0..HID) |cc| {
                    const got = @as(f64, ey[slot * HID + cc]);
                    const dd = @abs(got - ref[cc]);
                    if (dd > mx) mx = dd;
                    se += dd * dd;
                    sr += ref[cc] * ref[cc];
                }
                const rmsr = @sqrt(sr / @as(f64, @floatFromInt(HID)));
                const rel = if (rmsr > 0) mx / rmsr else mx;
                std.debug.print("  expert {d} row {d} slot {d} cnt {d}: max-abs {e:.4} max/rms {e:.3}\n", .{ e, row, slot, cnt, mx, rel });
                worst = @max(worst, rel);
                rms_e += se;
                rms_r += sr;
                n_rows += 1;
            }
            shown += 1;
        }
    }
    const rel_all = @sqrt(rms_e / @max(rms_r, 1e-30));
    std.debug.print("tp4moe: {d} sampled expert rows, worst max/rms {e:.3}, relative L2 {e:.3} -> {s}\n", .{
        n_rows, worst, rel_all, if (rel_all < 2e-2) "PASS" else "FAIL",
    });
    if (rel_all >= 2e-2) return error.ExpertMismatch;
}

fn d_kernel(d: *dv.Dev, bytes: anytype, name: [*:0]const u8, local: u32) !ze.H {
    const m = try d.module(bytes);
    return d.kernel(m, name, local);
}

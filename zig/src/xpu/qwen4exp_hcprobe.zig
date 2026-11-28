//! Q4_HC_PROBE=1 (fn-hcgemv, Nov 26): the decode HC readout's kernels on card 0 alone (no model), at 1 / 2 / 4 / 8 /
//! 16 rows over random operands, every variant against today's default path (gemm_w16_x{1,2}k32 + hc_act324 +
//! hc_upmix_x4 over hc_wb_norm's normed rows):
//!  - bits: Q4_HC_PROBE_BITS launches (12) on weight region 0, the outputs filled with 0xff before each, every
//!    output compared with today's (hc_pmk2 / hc_pmk4: their tickets must read zero after the last);
//!  - warm: Q4_HC_PROBE_REPS launches (24) on region 0 (the weights L2-resident); cold: the same over up to 20
//!    weight regions in turn (each launch's weights from memory, as in a decode step); the median of each launch's
//!    kernel time (a two-kernel form: the median of the pair's sum).
//! Families: pm the pre-mix GEMV alone (Y); pa the pre-mix with the activation (Y, ACT, INJ); pf the same from the
//! streams and the writeback's slice sums (Q4_HC_NORMF's fold: Y, ACT, INJ); um the up-mix (MIXED, X16); ux the
//! up-mix writing hc_act324's XS (MIXED, X16, XS); uf the up-mix folding (MIXED, X16, XS). Then the readout chains
//! per row count: today's four kernels after hc_wb_pss4 against each family's fastest same-bits kernels.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const img = @import("xpu_qwen4_kernels");

const gpa = std.heap.page_allocator;
const S: usize = 4;
const D: usize = 2560;
const WIDE: usize = S * D;
const LOW: usize = 320;
const NDN: usize = LOW + S;
const NC: usize = 10;
const XS: usize = 10;
const MAXR: usize = 16;
const NB: u32 = (NDN + 15) / 16; // 21 column blocks
const W_BYTES: usize = NDN * WIDE * 2; // 6.64 MB (the up plane, 10,240 x 320, is 6.55)
const STRIDE: usize = (W_BYTES + 0xffff) & ~@as(usize, 0xffff);
const NREG: usize = 20;

const Kind = enum { x, v, k, two, premix, s, up, upf, act, norm };
const Fam = enum { pm, pa, pf, um, ux, uf, t };
const NFAM = 7;
const Var = struct { fam: Fam, kind: Kind, name: []const u8, h: ze.H, h2: ze.H = null, kq: u32 = 1, act: bool = false, fold: bool = false, xs: bool = false };

const Bufs = struct {
    normed: *anyopaque,
    h: *anyopaque,
    pss: *anyopaque,
    scale: *anyopaque,
    w: *anyopaque,
    y: *anyopaque,
    act: *anyopaque,
    inj: *anyopaque,
    xs: *anyopaque,
    mix: *anyopaque,
    x16: *anyopaque,
    part: *anyopaque,
    tick: *anyopaque,
    actin: *anyopaque,
    normed2: *anyopaque,
    rinv: *anyopaque,
};

/// One run of a variant over M rows with the weights at byte offset wo of the region buffer; the launches it took.
fn go(d: *dv.Dev, b: Bufs, v: Var, M: usize, wo: usize) !usize {
    const m: i32 = @intCast(M);
    const w = dv.off(b.w, wo);
    const x: *anyopaque = if (v.fold) b.h else b.normed;
    const pss: ?*anyopaque = if (v.fold) b.pss else null;
    const one: i32 = 1;
    const ki: i32 = @intCast(WIDE);
    const ni: i32 = @intCast(NDN);
    const mr: u32 = @intCast(M);
    switch (v.kind) {
        .x => try d.launch(v.h, .{ .x = NB }, .{ b.normed, ki, w, b.y, m, ni, ki, @as(i32, 0), ni }),
        .v => try d.launch(v.h, .{ .x = NB, .y = (mr + 7) / 8 }, .{ b.normed, ki, w, b.y, m, ni, ki, @as(i32, 0), ni, @as(i32, 0) }),
        .k => try d.launch(v.h, .{ .x = NB, .y = v.kq }, .{ x, w, b.y, if (v.act) b.act else @as(?*anyopaque, null), b.inj, one, m, pss, b.scale, dv.EPS, b.part, b.tick }),
        .two => {
            try d.launch(v.h, .{ .x = NB }, .{ b.normed, ki, w, b.y, m, ni, ki, @as(i32, 0), ni });
            try d.launch(v.h2, .{ .x = mr }, .{ b.y, b.act, b.xs, b.inj, one });
            return 2;
        },
        .premix => try d.launch(v.h, .{ .x = NB }, .{ x, w, b.y, b.act, b.inj, one, m, pss, b.scale, dv.EPS }),
        .s => {
            try d.launch(v.h, .{ .x = NB, .y = v.kq }, .{ x, w, b.part, m, pss, b.scale, dv.EPS });
            try d.launch(v.h2, .{ .x = mr }, .{ b.part, b.y, b.act, b.xs, b.inj, one });
            return 2;
        },
        .up => try d.launch(v.h, .{ .x = @intCast(D / 16) }, .{ b.actin, w, b.normed, b.mix, b.x16, m }),
        .upf => try d.launch(v.h, .{ .x = @intCast(D / 16) }, .{ b.actin, w, b.normed, b.mix, b.x16, m, b.h, pss, b.scale, dv.EPS, if (v.xs) b.xs else @as(?*anyopaque, null) }),
        .act => try d.launch(v.h, .{ .x = mr }, .{ b.y, b.act, b.xs, b.inj, one }),
        .norm => try d.launch(v.h, .{ .x = mr, .y = @intCast(NC) }, .{ b.h, b.pss, b.scale, b.normed2, b.rinv, dv.EPS }),
    }
    return 1;
}

const Ref = struct { y: []u32, act: []u16, inj: []u16, xs: []u32, mix: []u16, x16: []u16 };

fn fillFF(d: *dv.Dev, p: *anyopaque, bytes: usize, ff: []const u8) !void {
    try d.copyIn(p, ff[0..bytes]);
}

/// The outputs of family f at M rows equal the reference's (after one run)
fn sameAs(d: *dv.Dev, b: Bufs, f: Fam, M: usize, ref: Ref, t: Ref) !bool {
    var ok = true;
    switch (f) {
        .pm, .pa, .pf => {
            try d.read(b.y, std.mem.sliceAsBytes(t.y[0 .. M * NDN]));
            ok = ok and std.mem.eql(u32, t.y[0 .. M * NDN], ref.y[0 .. M * NDN]);
            if (f != .pm) {
                try d.read(b.act, std.mem.sliceAsBytes(t.act[0 .. M * LOW]));
                try d.read(b.inj, std.mem.sliceAsBytes(t.inj[0 .. M * S]));
                ok = ok and std.mem.eql(u16, t.act[0 .. M * LOW], ref.act[0 .. M * LOW]) and std.mem.eql(u16, t.inj[0 .. M * S], ref.inj[0 .. M * S]);
            }
        },
        .um, .ux, .uf => {
            try d.read(b.mix, std.mem.sliceAsBytes(t.mix[0 .. M * D]));
            try d.read(b.x16, std.mem.sliceAsBytes(t.x16[0 .. M * D]));
            ok = ok and std.mem.eql(u16, t.mix[0 .. M * D], ref.mix[0 .. M * D]) and std.mem.eql(u16, t.x16[0 .. M * D], ref.x16[0 .. M * D]);
            if (f != .um) {
                try d.read(b.xs, std.mem.sliceAsBytes(t.xs[0 .. M * XS]));
                ok = ok and std.mem.eql(u32, t.xs[0 .. M * XS], ref.xs[0 .. M * XS]);
            }
        },
        .t => {},
    }
    return ok;
}

fn median(d: *dv.Dev, n: usize, per: usize) !f64 {
    var t: [64]f64 = undefined;
    for (0..n) |i| {
        var s: f64 = 0;
        for (0..per) |j| s += try dv.kprofUs(d, i * per + j);
        t[i] = s;
    }
    std.mem.sort(f64, t[0..n], {}, std.sort.asc(f64));
    return t[n / 2];
}

pub fn run() !void {
    var dev = try dv.Dev.open();
    defer dev.deinit();
    const d = &dev;
    const reps: usize = if (std.c.getenv("Q4_HC_PROBE_REPS")) |v| @min(32, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 24) else 24;
    const nbits: usize = if (std.c.getenv("Q4_HC_PROBE_BITS")) |v| @min(256, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 12) else 12;
    const m2 = try d.module(img.hc[0..]);
    const m1 = try d.module(img.hc128[0..]);
    const mods = [2]ze.H{ m2, m1 };
    const tags = [2][]const u8{ "@256", "@128" };
    // operands: weights bf16 |w| < 0.06 (NREG regions), streams bf16 of [-2, 2], norm scales of [0.25, 1.75]
    var rng = std.Random.DefaultPrng.init(11);
    const R_ = rng.random();
    const wh = try gpa.alloc(u16, NREG * STRIDE / 2);
    defer gpa.free(wh);
    for (wh) |*x| x.* = ck.toBf16((R_.float(f32) - 0.5) * 0.12);
    const hh = try gpa.alloc(u16, MAXR * WIDE);
    defer gpa.free(hh);
    for (hh) |*x| x.* = ck.toBf16((R_.float(f32) - 0.5) * 4.0);
    const sh = try gpa.alloc(f32, WIDE);
    defer gpa.free(sh);
    for (sh) |*x| x.* = 0.25 + 1.5 * R_.float(f32);
    const ff = try gpa.alloc(u8, MAXR * WIDE * 4);
    defer gpa.free(ff);
    @memset(ff, 0xff);
    const b: Bufs = .{
        .normed = try d.alloc(MAXR * WIDE * 2),
        .h = try d.upload(std.mem.sliceAsBytes(hh)),
        .pss = try d.alloc(MAXR * NC * S * 4),
        .scale = try d.upload(std.mem.sliceAsBytes(sh)),
        .w = try d.upload(std.mem.sliceAsBytes(wh)),
        .y = try d.alloc(MAXR * NDN * 4),
        .act = try d.alloc(MAXR * LOW * 2),
        .inj = try d.alloc(MAXR * S * 2),
        .xs = try d.alloc(MAXR * XS * 4),
        .mix = try d.alloc(MAXR * D * 2),
        .x16 = try d.alloc(MAXR * D * 2),
        .part = try d.alloc(32 * MAXR * NDN * 4),
        .tick = try d.upload(&(@as([128]u8, @splat(0)))),
        .actin = try d.alloc(MAXR * LOW * 2),
        .normed2 = try d.alloc(MAXR * WIDE * 2),
        .rinv = try d.alloc(MAXR * S * 4),
    };
    const dummy = try d.alloc(MAXR * D * 4);
    // the streams' slice sums (hc_wb_pss, no injection) and hc_wb_norm's normed rows: what the writeback leaves
    const kpss = try d.kernel(m2, "hc_wb_pss", 256);
    const knorm = try d.kernel(m2, "hc_wb_norm", 256);
    try d.launch(kpss, .{ .x = @intCast(MAXR), .y = @intCast(NC) }, .{ b.h, b.h, b.pss, dummy, dummy, @as(i32, 0) });
    try d.launch(knorm, .{ .x = @intCast(MAXR), .y = @intCast(NC) }, .{ b.h, b.pss, b.scale, b.normed, b.rinv, dv.EPS });
    try d.sync();
    // kernels [image]
    var kx: [2][2]ze.H = undefined; // gemm_w16_x{1,2}k32 [img][mt]
    var kpre: [2][2]ze.H = undefined; // hc_premix_x{1,2}
    var ks: [2][2]ze.H = undefined; // hc_premix_s{2,4}x{mt} (256)
    var kpmk: [2][3][2]ze.H = undefined; // hc_pmk{1,2,4}x{mt}
    var kup: [2]ze.H = undefined; // hc_upmix_x4
    var kupf: [2]ze.H = undefined; // hc_upmix_x4f
    var kupp: [2][2]ze.H = undefined; // hc_upmix_x4p{mt}
    var kupj: [2]ze.H = undefined; // hc_upmix_x4j{mt} (256)
    var kact: [2]ze.H = undefined;
    var kacts: ze.H = undefined;
    inline for (0..2) |i| {
        const mm = mods[i];
        kx[i] = .{ try d.kernel(mm, "gemm_w16_x1k32_bf16", 512), try d.kernel(mm, "gemm_w16_x2k32_bf16", 512) };
        kpre[i] = .{ try d.kernel(mm, "hc_premix_x1", 512), try d.kernel(mm, "hc_premix_x2", 512) };
        inline for (.{ "1", "2", "4" }, .{ 1, 2, 4 }, 0..) |kqs, kq, j| {
            kpmk[i][j] = .{ try d.kernel(mm, "hc_pmk" ++ kqs ++ "x1", 16 * (32 / kq)), try d.kernel(mm, "hc_pmk" ++ kqs ++ "x2", 16 * (32 / kq)) };
        }
        kup[i] = try d.kernel(mm, "hc_upmix_x4", 128);
        kupf[i] = try d.kernel(mm, "hc_upmix_x4f", 128);
        kupp[i] = .{ try d.kernel(mm, "hc_upmix_x4p1", 128), try d.kernel(mm, "hc_upmix_x4p2", 128) };
        kact[i] = try d.kernel(mm, "hc_act324", 256);
    }
    ks[0] = .{ try d.kernel(m2, "hc_premix_s2x1", 256), try d.kernel(m2, "hc_premix_s2x2", 256) };
    ks[1] = .{ try d.kernel(m2, "hc_premix_s4x1", 128), try d.kernel(m2, "hc_premix_s4x2", 128) };
    kupj = .{ try d.kernel(m2, "hc_upmix_x4j1", 64), try d.kernel(m2, "hc_upmix_x4j2", 64) };
    kacts = try d.kernel(m2, "hc_act324s", 256);
    // the existing gemm_w16_v1k32c1j1t (Q4_W16V_NARROW=v1c1j1t's pre-mix; the Dev loaded it from hc.cl's own image)
    const kv = d.k.w16v[1][2][0];

    const ref: Ref = .{ .y = try gpa.alloc(u32, MAXR * NDN), .act = try gpa.alloc(u16, MAXR * LOW), .inj = try gpa.alloc(u16, MAXR * S), .xs = try gpa.alloc(u32, MAXR * XS), .mix = try gpa.alloc(u16, MAXR * D), .x16 = try gpa.alloc(u16, MAXR * D) };
    const tmp: Ref = .{ .y = try gpa.alloc(u32, MAXR * NDN), .act = try gpa.alloc(u16, MAXR * LOW), .inj = try gpa.alloc(u16, MAXR * S), .xs = try gpa.alloc(u32, MAXR * XS), .mix = try gpa.alloc(u16, MAXR * D), .x16 = try gpa.alloc(u16, MAXR * D) };
    const tk = try gpa.alloc(i32, 32);
    defer gpa.free(tk);
    std.debug.print("hcprobe: card 0, {d} weight regions of {d:.2} MB, {d} bit runs and {d} timed launches a variant\n", .{ NREG, @as(f64, @floatFromInt(W_BYTES)) / 1e6, nbits, reps });

    for ([_]usize{ 1, 2, 4, 8, 16 }) |M| {
        const mt: usize = @intFromBool(M > 8);
        // today's default path: the reference values (Y, ACT, INJ, XS, then MIXED and X16 over that ACT)
        for ([_]*anyopaque{ b.y, b.act, b.inj, b.xs, b.mix, b.x16 }, [_]usize{ NDN * 4, LOW * 2, S * 2, XS * 4, D * 2, D * 2 }) |p, sz| try fillFF(d, p, MAXR * sz, ff);
        _ = try go(d, b, .{ .fam = .pa, .kind = .two, .name = "", .h = kx[0][mt], .h2 = kact[0] }, M, 0);
        try d.sync();
        try d.read(b.y, std.mem.sliceAsBytes(ref.y[0 .. M * NDN]));
        try d.read(b.act, std.mem.sliceAsBytes(ref.act[0 .. M * LOW]));
        try d.read(b.inj, std.mem.sliceAsBytes(ref.inj[0 .. M * S]));
        try d.read(b.xs, std.mem.sliceAsBytes(ref.xs[0 .. M * XS]));
        try d.copyIn(b.actin, std.mem.sliceAsBytes(ref.act[0 .. M * LOW]));
        _ = try go(d, b, .{ .fam = .um, .kind = .up, .name = "", .h = kup[0] }, M, 0);
        try d.sync();
        try d.read(b.mix, std.mem.sliceAsBytes(ref.mix[0 .. M * D]));
        try d.read(b.x16, std.mem.sliceAsBytes(ref.x16[0 .. M * D]));

        var vars: [64]Var = undefined;
        var nv: usize = 0;
        const add = struct {
            fn f(vs: *[64]Var, n: *usize, v: Var) void {
                vs[n.*] = v;
                n.* += 1;
            }
        }.f;
        const kqn = [3][]const u8{ "pmk1", "pmk2", "pmk4" };
        // pm: the pre-mix alone
        for (0..2) |i| add(&vars, &nv, .{ .fam = .pm, .kind = .x, .name = if (i == 0) "x_k32@256 (today)" else "x_k32@128 (Q4_HC_G128)", .h = kx[i][mt] });
        add(&vars, &nv, .{ .fam = .pm, .kind = .v, .name = "v1k32c1j1t (Q4_W16V_NARROW)", .h = kv });
        for (0..2) |i| for (0..3) |j| add(&vars, &nv, .{ .fam = .pm, .kind = .k, .name = try std.fmt.allocPrint(gpa, "{s}{s}", .{ kqn[j], tags[i] }), .h = kpmk[i][j][mt], .kq = @as(u32, 1) << @intCast(j) });
        // pa: the pre-mix with the activation
        add(&vars, &nv, .{ .fam = .pa, .kind = .two, .name = "x_k32 + act324 (today)", .h = kx[0][mt], .h2 = kact[0] });
        for (0..2) |i| add(&vars, &nv, .{ .fam = .pa, .kind = .premix, .name = if (i == 0) "premix@256 (PMX=1)" else "premix@128 (PMX=1 G128)", .h = kpre[i][mt] });
        for (0..2) |q| add(&vars, &nv, .{ .fam = .pa, .kind = .s, .name = if (q == 0) "s2 + act324s (PMX=s2)" else "s4 + act324s (PMX=s4)", .h = ks[q][mt], .h2 = kacts, .kq = if (q == 0) 2 else 4 });
        for (0..2) |i| for (0..3) |j| add(&vars, &nv, .{ .fam = .pa, .kind = .k, .name = try std.fmt.allocPrint(gpa, "{s}+act{s}", .{ kqn[j], tags[i] }), .h = kpmk[i][j][mt], .kq = @as(u32, 1) << @intCast(j), .act = true });
        // pf: the same, normalizing on the fly
        for (0..2) |i| add(&vars, &nv, .{ .fam = .pf, .kind = .premix, .name = if (i == 0) "premix fold@256 (PMX=1 NORMF)" else "premix fold@128", .h = kpre[i][mt], .fold = true });
        add(&vars, &nv, .{ .fam = .pf, .kind = .s, .name = "s4 fold + act324s (PMX=s4 NORMF)", .h = ks[1][mt], .h2 = kacts, .kq = 4, .fold = true });
        for (0..2) |i| for (0..3) |j| add(&vars, &nv, .{ .fam = .pf, .kind = .k, .name = try std.fmt.allocPrint(gpa, "{s}+act fold{s}", .{ kqn[j], tags[i] }), .h = kpmk[i][j][mt], .kq = @as(u32, 1) << @intCast(j), .act = true, .fold = true });
        // um: the up-mix
        for (0..2) |i| add(&vars, &nv, .{ .fam = .um, .kind = .up, .name = if (i == 0) "x4@256 (today)" else "x4@128 (G128)", .h = kup[i] });
        for (0..2) |i| add(&vars, &nv, .{ .fam = .um, .kind = .upf, .name = if (i == 0) "x4f@256 (PMX=u)" else "x4f@128 (PMX=u G128)", .h = kupf[i] });
        for (0..2) |i| add(&vars, &nv, .{ .fam = .um, .kind = .upf, .name = if (i == 0) "x4p@256" else "x4p@128", .h = kupp[i][mt] });
        add(&vars, &nv, .{ .fam = .um, .kind = .upf, .name = "x4j@256", .h = kupj[mt] });
        // ux: the up-mix writing XS
        for (0..2) |i| add(&vars, &nv, .{ .fam = .ux, .kind = .upf, .name = if (i == 0) "x4f+xs@256" else "x4f+xs@128", .h = kupf[i], .xs = true });
        for (0..2) |i| add(&vars, &nv, .{ .fam = .ux, .kind = .upf, .name = if (i == 0) "x4p+xs@256" else "x4p+xs@128", .h = kupp[i][mt], .xs = true });
        add(&vars, &nv, .{ .fam = .ux, .kind = .upf, .name = "x4j+xs@256", .h = kupj[mt], .xs = true });
        // uf: folding, writing XS
        for (0..2) |i| add(&vars, &nv, .{ .fam = .uf, .kind = .upf, .name = if (i == 0) "x4f fold+xs@256" else "x4f fold+xs@128", .h = kupf[i], .xs = true, .fold = true });
        for (0..2) |i| add(&vars, &nv, .{ .fam = .uf, .kind = .upf, .name = if (i == 0) "x4p fold+xs@256" else "x4p fold+xs@128", .h = kupp[i][mt], .xs = true, .fold = true });
        add(&vars, &nv, .{ .fam = .uf, .kind = .upf, .name = "x4j fold+xs@256", .h = kupj[mt], .xs = true, .fold = true });
        // timing only: the two small kernels a fold removes
        add(&vars, &nv, .{ .fam = .t, .kind = .act, .name = "hc_act324", .h = kact[0] });
        add(&vars, &nv, .{ .fam = .t, .kind = .norm, .name = "hc_wb_norm", .h = knorm });

        const Best = struct { t: f64 = 1e30, name: []const u8 = "-" };
        var best: [NFAM]Best = @splat(.{});
        var today: [NFAM]f64 = @splat(0);
        var t_act: f64 = 0;
        var t_norm: f64 = 0;
        for (vars[0..nv], 0..) |v, vi| {
            // bits: every run on region 0 against today's, the outputs 0xff before each
            var nsame: usize = 0;
            if (v.fam != .t) for (0..nbits) |_| {
                for ([_]*anyopaque{ b.y, b.act, b.inj, b.xs, b.mix, b.x16 }, [_]usize{ NDN * 4, LOW * 2, S * 2, XS * 4, D * 2, D * 2 }) |p, sz| try fillFF(d, p, MAXR * sz, ff);
                _ = try go(d, b, v, M, 0);
                try d.sync();
                nsame += @intFromBool(try sameAs(d, b, v.fam, M, ref, tmp));
            };
            var tick_ok = true;
            if (v.kind == .k and v.kq > 1) {
                try d.read(b.tick, std.mem.sliceAsBytes(tk));
                for (tk) |x| tick_ok = tick_ok and x == 0;
            }
            // warm: region 0; cold: the regions in turn
            try dv.kprofBegin(d);
            var per: usize = 1;
            for (0..reps) |_| per = try go(d, b, v, M, 0);
            try d.sync();
            const warm = try median(d, reps, per);
            try dv.kprofBegin(d);
            for (0..reps) |i| _ = try go(d, b, v, M, (i % NREG) * STRIDE);
            try d.sync();
            const cold = try median(d, reps, per);
            dv.kprofPause();
            const fam = @tagName(v.fam);
            const gbs: f64 = switch (v.fam) {
                .pm, .pa, .pf => @as(f64, @floatFromInt(W_BYTES)) / cold / 1e3,
                .um, .ux, .uf => @as(f64, @floatFromInt(WIDE * LOW * 2)) / cold / 1e3,
                .t => 0,
            };
            const same = v.fam == .t or (nsame == nbits and tick_ok);
            std.debug.print("hcprobe: {s} M {d:>2} {s:<34} {d} launch{s}: warm {d:>6.1} us  cold {d:>6.1} us ({d:>4.0} GB/s)  bits: ", .{ fam, M, v.name, per, if (per > 1) "es" else "  ", warm, cold, gbs });
            if (v.fam == .t) std.debug.print("-\n", .{}) else if (same) std.debug.print("same ({d}/{d})\n", .{ nsame, nbits }) else std.debug.print("DIFF ({d}/{d} same{s})\n", .{ nsame, nbits, if (tick_ok) "" else ", ticket not reset" });
            const fi = @intFromEnum(v.fam);
            if (v.fam == .t) {
                if (v.kind == .act) t_act = cold else t_norm = cold;
            } else {
                // today's row of each family (its first variant: the default path's kernels for pm / pa / um)
                if (vi == 0 or vars[vi - 1].fam != v.fam) today[fi] = cold;
                if (same and cold < best[fi].t) best[fi] = .{ .t = cold, .name = v.name };
            }
        }
        const fp = @intFromEnum(Fam.pm);
        const fa = @intFromEnum(Fam.pa);
        const ff_ = @intFromEnum(Fam.pf);
        const fu = @intFromEnum(Fam.um);
        const fx = @intFromEnum(Fam.ux);
        const fu2 = @intFromEnum(Fam.uf);
        const t0 = t_norm + today[fp] + t_act + today[fu];
        std.debug.print("hcprobe-summary: M {d:>2}: today (wb_norm + x_k32 + act324 + x4, 4 launches) {d:.1} us\n", .{ M, t0 });
        std.debug.print("hcprobe-summary: M {d:>2}:   GEMVs (wb_norm + {s} + act324 + {s}, 4 launches) {d:.1} us (delta {d:.1})\n", .{ M, best[fp].name, best[fu].name, t_norm + best[fp].t + t_act + best[fu].t, t_norm + best[fp].t + t_act + best[fu].t - t0 });
        std.debug.print("hcprobe-summary: M {d:>2}:   act folded (wb_norm + {s} + {s}) {d:.1} us (delta {d:.1}, one launch fewer)\n", .{ M, best[fa].name, best[fx].name, t_norm + best[fa].t + best[fx].t, t_norm + best[fa].t + best[fx].t - t0 });
        std.debug.print("hcprobe-summary: M {d:>2}:   act + norm folded ({s} + {s}) {d:.1} us (delta {d:.1}, two launches fewer)\n", .{ M, best[ff_].name, best[fu2].name, best[ff_].t + best[fu2].t, best[ff_].t + best[fu2].t - t0 });
    }
}

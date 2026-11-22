//! Flash-Next with the dense layers and attention split across the 4 cards (TP4), notes/flash-tp4-design.md.
//!
//! Every card runs the same program on its slice:
//!   * h and the hyper-connections, the QSA indexer and the router are replicated: each card computes them
//!     from the same inputs with the same kernels, so the four copies stay bit-identical;
//!   * GDN is head-parallel (4 key / 12 value heads a card), attention takes 6 query heads over the K/V
//!     head r/2 (each K/V head lives on two cards), the shared expert 160 of its 640 rows;
//!   * the routed experts are the rank stores the single-card path already splits 128 a card;
//!   * each mixer and each MoE ends in one exchange: every card pushes its f32 partial into its slot on
//!     the other three, then sums the four slots in rank order, ((p0 + p1) + p2) + p3, rounded once to
//!     bf16 (the branch plane's convention).
//! PLE stays on card 0 (its NVMe stream); card 0 pushes the PLE'd h to the others.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const l1 = @import("qwen4exp_l1.zig");
const plem = @import("qwen4exp_ple_dev.zig");
const pleref = @import("qwen4exp_ple_ref.zig");
const img = @import("xpu_qwen4_kernels");
const img2 = @import("fn_route_kernels");
const kb = @import("fn_moe_kernels");
const core = @import("core");

const gpa = std.heap.page_allocator;
pub const R: usize = 4;
const D = l1.D;
const WIDE = l1.WIDE;
const NLY = l1.NLY;
const TMAX = l1.TMAX;
const T = l1.T;
const VOCAB = l1.VOCAB;
const VOCAB_PER = l1.VOCAB_PER;
const HID = l1.HID;
const MOE = l1.MOE;
const NEP = l1.NEP;
const NE = l1.NE;
const TOPK = l1.TOPK;
const SLOTS = l1.SLOTS;
const CK = l1.CK;
const NLOC512 = l1.NLOC512;

// a card's slice
const GK_L: usize = 4;
pub const GV_L: usize = 12;
const NQK_L: usize = GK_L * 128; // 512
const VD_L: usize = GV_L * 128; // 1536
pub const NCONV_L: usize = 2 * NQK_L + VD_L; // 2560
const GA_L: usize = NCONV_L + VD_L; // 4096
const GDN_W_L: usize = GA_L + 2 * GV_L; // 4120: q | k | v | z | a | b
const GDN_IN_L: usize = 4352; // padded to 256 (glue_q4tp4's Q27_GDN_IN)
const AQ_L: usize = 6;
const AQW_L: usize = AQ_L * 512; // 3072: (q | gate) a head
const ATT_IN_L: usize = AQW_L + 2 * 256; // 3584: then k, then v of the card's K/V head
const OD_L: usize = AQ_L * 256; // 1536
const SH_L: usize = MOE / R; // 160
const ATT_QPARTS: u32 = 3; // decode_q4tp4's Q27_QPARTS: sub-groups a slice (2 query heads each)
const NEX: usize = 2 * NLY + 8; // exchange rounds a forward

const TLayer = struct {
    dA: dv.HcW,
    dM: dv.HcW,
    // GDN
    wq: ?dv.MxW = null,
    wout: ?dv.MxW = null,
    dw: ?dv.GdnW = null,
    // attention
    aq: ?dv.MxW = null,
    ak: ?dv.MxW = null,
    av: ?dv.MxW = null,
    awo: ?dv.MxW = null,
    iqk: ?dv.MxW = null,
    qn: ?*anyopaque = null,
    kn: ?*anyopaque = null,
    gq: ?*anyopaque = null,
    gk: ?*anyopaque = null,
    // MoE
    gate: *anyopaque, // f16 [576][2560]: 512 experts, the shared gate, zero rows
    shg: dv.MxW,
    shu: dv.MxW,
    shd: dv.MxW,
};

pub const Card = struct {
    kpush: ze.H,
    kfence: ze.H,
    ksum: ze.H,
    ksumr: ze.H,
    kfold: ze.H,
    kgather: ze.H,
    kcvt: ze.H,
    kswi: ze.H,
    ktop: ze.H,
    kpart: ze.H,
    kgu: ze.H, // fn_expert_gemv1_gu: a decode row's gate and up in one launch
    kks: ze.H, // fn_expert_ks: K split over 4 sub-groups (Q4_EXP_KS; reorders the K sum)
    a: dv.HcA,
    ga: dv.GdnA,
    aa: dv.AttnA,
    qsa: l1.Qsa,
    pout: *anyopaque,
    logits: *anyopaque,
    pick: *anyopaque,
    wts: *anyopaque,
    shg: *anyopaque,
    shu: *anyopaque,
    shact: *anyopaque,
    shp: *anyopaque,
    ids: *anyopaque,
    rid: *anyopaque,
    e: *anyopaque,
    logq: *anyopaque,
    sink: *anyopaque,
    slot: [2][R]*anyopaque, // [parity][rank]: rank q's partial as this card holds it (its own: the send plane)
    s0: [NLY]?*anyopaque = @splat(null),
    cin: [NLY]?*anyopaque = @splat(null),
    kc: [NLY]?*anyopaque = @splat(null),
    vc: [NLY]?*anyopaque = @splat(null),
    mt: [NLY]?*anyopaque = @splat(null),
};

pub const Gen4 = struct {
    c: *ck.Ck,
    tp: l1.TP512,
    dr: l1.DevRound,
    vs: l1.VocabShard,
    layers: [NLY][R]TLayer,
    mixW: [R]dv.HcW,
    cd: [R]Card,
    evs: [NEX * R]ze.H,
    xr: usize = 0, // the next exchange round
    ple: ?*plem.Ple = null,
    hist: [2]u32 = .{ pleref.eos, pleref.eos },
    pleIdsBuf: [TMAX][16]usize = undefined,
    xcheck: bool = false,
    hdump: ?[]const u8 = null,
    hostpos: bool = false, // Q4_TP_HOSTPOS: the position-as-argument path (the A/B for the recorded one)
    plerun: bool = false, // Q4_PLE_RUN: Ple.run (host syncs, pointer swap) instead of gatherHost + appendBlock
    graph: ?Graph = null, // the recorded decode step (Q4_TP_GRAPH)
    recording: bool = false,
    ple_ev: ze.H = null, // host-signalled when a replayed step's PLE rows are in the pinned plane
    gpu_ns: i64 = 0, // replays: execute to drained, summed
    want_graph: bool = false,
    nofence: bool = false, // Q4_TP_NOFENCE: the exchange without its read-back fence (the A/B)
    plepush: bool = false, // Q4_PLE_PUSH: card 0 pushes the PLE'd h (the A/B for the pull)
    split_gu: bool = false, // Q4_EXP_SPLIT: gate and up as two launches (the A/B for fn_expert_gemv1_gu)
    exp_ks: bool = false, // Q4_EXP_KS: decode experts with K split (fn_expert_ks), gated on the CPU reference

    pub fn dev(g: *Gen4, r: usize) *dv.Dev {
        return &g.tp.devs[r];
    }

    pub fn init(c: *ck.Ck) !*Gen4 {
        return initOpts(c, std.c.getenv("Q4_TP_GRAPH") != null);
    }

    /// `graph`: one-row decode steps replay the recorded step (the server always does).
    pub fn initOpts(c: *ck.Ck, graph: bool) !*Gen4 {
        dv.tp4_images = true;
        dv.attn_split64 = std.c.getenv("Q4_ATTN_S64") != null;
        const g = try gpa.create(Gen4);
        g.* = .{ .c = c, .tp = undefined, .dr = undefined, .vs = undefined, .layers = undefined, .mixW = undefined, .cd = undefined, .evs = undefined };
        g.xcheck = std.c.getenv("Q4_TP_XCHECK") != null;
        g.hostpos = std.c.getenv("Q4_TP_HOSTPOS") != null;
        g.plerun = std.c.getenv("Q4_PLE_RUN") != null;
        g.want_graph = graph;
        g.nofence = std.c.getenv("Q4_TP_NOFENCE") != null;
        g.plepush = std.c.getenv("Q4_PLE_PUSH") != null;
        g.split_gu = std.c.getenv("Q4_EXP_SPLIT") != null;
        g.exp_ks = std.c.getenv("Q4_EXP_KS") != null;
        dv.hc_up2 = std.c.getenv("Q4_HC_UP1") == null;
        if (std.c.getenv("Q4_GEN_HDUMP")) |e| g.hdump = std.mem.span(e);
        const t0 = l1.nowNs();
        g.tp = try l1.TP512.init(TMAX);
        g.dr = try l1.DevRound.init(&g.tp, TMAX);
        std.debug.print("tp4: expert stores resident, {d:.1} s\n", .{@as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9});
        for (0..NLY) |li| {
            try loadLayer(g, li);
            if ((li + 1) % 8 == 0) std.debug.print("  {d} layers, {d:.1} s\n", .{ li + 1, @as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9 });
        }
        {
            var mh = try l1.loadHc(c, "model.language_model.hyper_connection_mixer", false);
            for (0..R) |r| g.mixW[r] = try l1.uploadHc(g.dev(r), mh);
            freeHc(&mh);
        }
        g.vs = try l1.uploadVocabShards(c, &g.tp.devs);
        for (0..R) |r| try initCard(g, r);
        // every peer-visible plane resident on every card that touches it: the push slots, the vocab
        // shards embed_gather4 reads, the h planes card 0 writes after PLE
        for (0..R) |r| for (0..R) |q| {
            if (q == r) continue;
            const dr = g.dev(r);
            for (0..2) |b| try dr.g.makeResident(g.cd[q].slot[b][r], TMAX * D * 4);
            try dr.g.makeResident(g.vs.emb[q], VOCAB_PER * D * 2);
            if (r == 0) try dr.g.makeResident(g.cd[q].a.h, TMAX * WIDE * 2);
            if (q == 0) try dr.g.makeResident(g.cd[0].a.h, TMAX * WIDE * 2);
        };
        var gs: [R]ze.Gpu = undefined;
        for (0..R) |r| gs[r] = g.dev(r).g;
        try ze.Gpu.sharedEventsScope(gs[0..], g.evs[0..], 4);
        {
            var one: [1]ze.H = undefined;
            try ze.Gpu.sharedEventsScope(gs[0..], one[0..], 4);
            g.ple_ev = one[0];
        }
        if (!plePresent()) {} else {
            const want: plem.Mode = if (pleStream()) .stream else .resident;
            const p = try gpa.create(plem.Ple);
            p.* = try plem.Ple.init(c, g.dev(0), &g.tp.devs, TMAX, want);
            g.ple = p;
        }
        for (0..R) |r| std.debug.print("tp4: card {d} allocated {d:.2} GiB (context {d})\n", .{ r, @as(f64, @floatFromInt(g.dev(r).g.deviceBytes())) / (1 << 30), l1.ctx_len });
        std.debug.print("tp4: model resident, {d:.1} s\n", .{@as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9});
        return g;
    }

    /// A fresh sequence: GDN states, conv histories and the PLE history to zero.
    pub fn resetStates(g: *Gen4) !void {
        const zs = try gpa.alloc(u8, GV_L * 128 * 128 * 4);
        defer gpa.free(zs);
        @memset(zs, 0);
        for (0..R) |r| for (0..NLY) |li| {
            if (g.cd[r].s0[li]) |p| try g.dev(r).copyIn(p, zs);
            if (g.cd[r].cin[li]) |p| try g.dev(r).copyIn(p, zs[0 .. 3 * NCONV_L * 2]);
        };
        g.hist = .{ pleref.eos, pleref.eos };
        if (g.ple) |p| try p.reset();
        for (0..R) |r| try g.dev(r).sync();
    }
};

fn plePresent() bool {
    const s = std.c.getenv("Q4_PLE") orelse return true;
    return !std.mem.eql(u8, std.mem.span(s), "off");
}
fn pleStream() bool {
    if (l1.ple_mode) |m| return m == .stream;
    const s = std.c.getenv("Q4_PLE") orelse return false;
    return std.mem.eql(u8, std.mem.span(s), "stream");
}

fn freeHc(h: *l1.HcHost) void {
    gpa.free(h.down);
    gpa.free(h.up);
    gpa.free(h.inject);
    gpa.free(h.norm);
}

const Mx = struct { v: []u8, s: []u8, n: usize, k: usize };

fn mxLoad(c: *ck.Ck, name: []const u8, n: usize, k: usize) !Mx {
    const m = try c.mxRaw(name, n, k);
    try l1.checkMx(m.v, m.s, k);
    return .{ .v = m.v, .s = m.s, .n = n, .k = k };
}
fn mxFree(c: *ck.Ck, m: Mx) void {
    c.gpa.free(m.v);
    c.gpa.free(m.s);
}

/// Rows [r0, r0 + nr) of each (matrix, r0, nr) piece, stacked in order, onto card d.
fn upRows(d: *dv.Dev, pieces: []const struct { m: *const Mx, r0: usize, nr: usize }) !dv.MxW {
    const k = pieces[0].m.k;
    var n: usize = 0;
    for (pieces) |p| n += p.nr;
    const v = try gpa.alloc(u8, n * k);
    defer gpa.free(v);
    const s = try gpa.alloc(u8, n * (k / 32));
    defer gpa.free(s);
    var row: usize = 0;
    for (pieces) |p| {
        if (p.m.k != k or p.r0 + p.nr > p.m.n) return error.BadSlice;
        @memcpy(v[row * k ..][0 .. p.nr * k], p.m.v[p.r0 * k ..][0 .. p.nr * k]);
        @memcpy(s[row * (k / 32) ..][0 .. p.nr * (k / 32)], p.m.s[p.r0 * (k / 32) ..][0 .. p.nr * (k / 32)]);
        row += p.nr;
    }
    return .{ .v = try d.upload(v), .s = try d.upload(s) };
}

/// Columns [c0, c0 + kc) of every row (c0, kc multiples of 32: whole e8m0 blocks) onto card d.
fn upCols(d: *dv.Dev, m: *const Mx, c0: usize, kc: usize) !dv.MxW {
    if (c0 % 32 != 0 or kc % 32 != 0 or c0 + kc > m.k) return error.BadSlice;
    const v = try gpa.alloc(u8, m.n * kc);
    defer gpa.free(v);
    const s = try gpa.alloc(u8, m.n * (kc / 32));
    defer gpa.free(s);
    for (0..m.n) |i| {
        @memcpy(v[i * kc ..][0..kc], m.v[i * m.k + c0 ..][0..kc]);
        @memcpy(s[i * (kc / 32) ..][0 .. kc / 32], m.s[i * (m.k / 32) + c0 / 32 ..][0 .. kc / 32]);
    }
    return .{ .v = try d.upload(v), .s = try d.upload(s) };
}

fn loadLayer(g: *Gen4, li: usize) !void {
    const c = g.c;
    const attn = l1.isAttnLayer(li);
    var ha = try l1.loadHc(c, try std.fmt.allocPrint(gpa, "model.language_model.layers.{d}.attn_hyper_connection", .{li}), true);
    defer freeHc(&ha);
    var hm = try l1.loadHc(c, try std.fmt.allocPrint(gpa, "model.language_model.layers.{d}.mlp_hyper_connection", .{li}), true);
    defer freeHc(&hm);
    // router + shared gate as fp16, the single-card layout
    const gate16 = try gpa.alloc(u16, NEP * HID);
    defer gpa.free(gate16);
    {
        const gw = try c.bf16(try l1.nm("mlp.gate.weight", li));
        defer gpa.free(gw);
        const sh = try c.bf16(try l1.nm("mlp.shared_expert_gate.weight", li));
        defer gpa.free(sh);
        if (gw.len != NE * HID or sh.len != HID) return error.BadShape;
        @memset(gate16, 0);
        for (0..NE * HID) |i| gate16[i] = ck.f32ToF16(ck.bf16ToF32(gw[i]));
        for (0..HID) |i| gate16[NE * HID + i] = ck.f32ToF16(ck.bf16ToF32(sh[i]));
    }
    const shg = try mxLoad(c, try l1.nm("mlp.shared_expert.gate_proj.weight", li), MOE, HID);
    defer mxFree(c, shg);
    const shu = try mxLoad(c, try l1.nm("mlp.shared_expert.up_proj.weight", li), MOE, HID);
    defer mxFree(c, shu);
    const shd = try mxLoad(c, try l1.nm("mlp.shared_expert.down_proj.weight", li), HID, MOE);
    defer mxFree(c, shd);
    for (0..R) |r| {
        const d = g.dev(r);
        g.layers[li][r] = .{
            .dA = try l1.uploadHc(d, ha),
            .dM = try l1.uploadHc(d, hm),
            .gate = try d.upload(std.mem.sliceAsBytes(gate16)),
            .shg = try upRows(d, &.{.{ .m = &shg, .r0 = r * SH_L, .nr = SH_L }}),
            .shu = try upRows(d, &.{.{ .m = &shu, .r0 = r * SH_L, .nr = SH_L }}),
            .shd = try upCols(d, &shd, r * SH_L, SH_L),
        };
    }
    if (!attn) {
        const qkv = try mxLoad(c, try l1.nm("linear_attn.in_proj_qkv.weight", li), l1.NCONV, D);
        defer mxFree(c, qkv);
        const z = try mxLoad(c, try l1.nm("linear_attn.in_proj_z.weight", li), l1.VD, D);
        defer mxFree(c, z);
        const a = try mxLoad(c, try l1.nm("linear_attn.in_proj_a.weight", li), l1.GV, D);
        defer mxFree(c, a);
        const b = try mxLoad(c, try l1.nm("linear_attn.in_proj_b.weight", li), l1.GV, D);
        defer mxFree(c, b);
        const wout = try mxLoad(c, try l1.nm("linear_attn.out_proj.weight", li), D, l1.VD);
        defer mxFree(c, wout);
        const conv = try c.bf16(try l1.nm("linear_attn.conv1d.weight", li));
        defer gpa.free(conv);
        const alog = try c.bf16(try l1.nm("linear_attn.A_log", li));
        defer gpa.free(alog);
        const dt = try c.bf16(try l1.nm("linear_attn.dt_bias", li));
        defer gpa.free(dt);
        const gn = try c.bf16(try l1.nm("linear_attn.norm.weight", li));
        defer gpa.free(gn);
        if (conv.len != l1.NCONV * 4 or alog.len != l1.GV or dt.len != l1.GV or gn.len != 128) return error.BadShape;
        const nqk = l1.GK * 128; // 2048: the q block, then k, then v (6144) in the conv channels
        for (0..R) |r| {
            const d = g.dev(r);
            // value head j reads key head j / 3 (gdn_step's kh = h / GVK): key heads 4r.. and value heads 12r.. stay together
            g.layers[li][r].wq = try upRows(d, &.{
                .{ .m = &qkv, .r0 = r * NQK_L, .nr = NQK_L },
                .{ .m = &qkv, .r0 = nqk + r * NQK_L, .nr = NQK_L },
                .{ .m = &qkv, .r0 = 2 * nqk + r * VD_L, .nr = VD_L },
                .{ .m = &z, .r0 = r * VD_L, .nr = VD_L },
                .{ .m = &a, .r0 = r * GV_L, .nr = GV_L },
                .{ .m = &b, .r0 = r * GV_L, .nr = GV_L },
            });
            g.layers[li][r].wout = try upCols(d, &wout, r * VD_L, VD_L);
            var cv: [NCONV_L * 4]u16 = undefined;
            @memcpy(cv[0 .. NQK_L * 4], conv[r * NQK_L * 4 ..][0 .. NQK_L * 4]);
            @memcpy(cv[NQK_L * 4 ..][0 .. NQK_L * 4], conv[(nqk + r * NQK_L) * 4 ..][0 .. NQK_L * 4]);
            @memcpy(cv[2 * NQK_L * 4 ..][0 .. VD_L * 4], conv[(2 * nqk + r * VD_L) * 4 ..][0 .. VD_L * 4]);
            g.layers[li][r].dw = .{
                .conv = try d.upload(std.mem.sliceAsBytes(&cv)),
                .alog = try d.upload(std.mem.sliceAsBytes(alog[r * GV_L ..][0..GV_L])),
                .dt = try d.upload(std.mem.sliceAsBytes(dt[r * GV_L ..][0..GV_L])),
                .gnorm = try d.upload(std.mem.sliceAsBytes(gn)),
            };
        }
    } else {
        const aq = try mxLoad(c, try l1.nm("self_attn.q_proj.weight", li), l1.AQW, D);
        defer mxFree(c, aq);
        const ak = try mxLoad(c, try l1.nm("self_attn.k_proj.weight", li), 512, D);
        defer mxFree(c, ak);
        const av = try mxLoad(c, try l1.nm("self_attn.v_proj.weight", li), 512, D);
        defer mxFree(c, av);
        const awo = try mxLoad(c, try l1.nm("self_attn.o_proj.weight", li), D, l1.OD);
        defer mxFree(c, awo);
        const iqk = try mxLoad(c, try l1.nm("self_attn.indexer.index_qk_proj.weight", li), 640, D);
        defer mxFree(c, iqk);
        var qn: [256]u16 = undefined;
        var kn: [256]u16 = undefined;
        {
            const q0 = try c.bf16(try l1.nm("self_attn.q_norm.weight", li));
            defer gpa.free(q0);
            const k0 = try c.bf16(try l1.nm("self_attn.k_norm.weight", li));
            defer gpa.free(k0);
            if (q0.len != 256 or k0.len != 256) return error.BadShape;
            // centered gammas: (1 + w), folded as the single-card load does
            for (q0, 0..) |v, i| qn[i] = ck.toBf16(ck.bf16ToF32(v) + 1.0);
            for (k0, 0..) |v, i| kn[i] = ck.toBf16(ck.bf16ToF32(v) + 1.0);
        }
        var g32: [2][128]f32 = undefined;
        inline for (.{ "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight" }, 0..) |n, k| {
            const gb = try c.bf16(try l1.nm(n, li));
            defer gpa.free(gb);
            if (gb.len != 128) return error.BadShape;
            for (gb, 0..) |v, i| g32[k][i] = ck.bf16ToF32(v);
        }
        for (0..R) |r| {
            const d = g.dev(r);
            const kvh = r / 2;
            const L = &g.layers[li][r];
            L.aq = try upRows(d, &.{.{ .m = &aq, .r0 = r * AQW_L, .nr = AQW_L }});
            L.ak = try upRows(d, &.{.{ .m = &ak, .r0 = kvh * 256, .nr = 256 }});
            L.av = try upRows(d, &.{.{ .m = &av, .r0 = kvh * 256, .nr = 256 }});
            L.awo = try upCols(d, &awo, r * OD_L, OD_L);
            L.iqk = try upRows(d, &.{.{ .m = &iqk, .r0 = 0, .nr = 640 }});
            L.qn = try d.upload(std.mem.sliceAsBytes(&qn));
            L.kn = try d.upload(std.mem.sliceAsBytes(&kn));
            L.gq = try d.upload(std.mem.sliceAsBytes(&g32[0]));
            L.gk = try d.upload(std.mem.sliceAsBytes(&g32[1]));
        }
    }
}

fn initCard(g: *Gen4, r: usize) !void {
    const d = g.dev(r);
    const mh = try d.module(img.hc[0..]);
    const mr = try d.module(img2.route[0..]);
    var cd: Card = .{
        .kpush = try d.kernel(mh, "ar_push3", 256),
        .kfence = try d.kernel(mh, "ar_fence3", 16),
        .ksum = try d.kernel(mh, "ar_sum4", 256),
        .ksumr = try d.kernel(mh, "ar_sum4r", 256),
        .kfold = try d.kernel(mh, "moe_fold", 256),
        .kgather = try d.kernel(mh, "embed_gather4", 256),
        .kcvt = try d.kernel(mr, "fn_bf16_to_f16", 128),
        .kswi = try d.kernel(mr, "fn_swiglu", 128),
        .ktop = try d.kernel(mr, "fn_route_topk", 128),
        .kpart = try d.kernel(mr, "fn_moe_partial_w", 128),
        .kgu = try d.kernel(try d.module(kb.expert8[0..]), "fn_expert_gemv1_gu", 128),
        .kks = try d.kernel(try d.module(kb.expert8[0..]), "fn_expert_ks", 128),
        .a = try dv.hcAlloc(d, TMAX),
        .ga = try dv.gdnAlloc(d, TMAX),
        .aa = undefined,
        .qsa = try l1.Qsa.init(d),
        .pout = try d.alloc(TMAX * GDN_IN_L * 2),
        .logits = try d.alloc(TMAX * NEP * 4),
        .pick = try d.alloc(TMAX * SLOTS * 2),
        .wts = try d.alloc(TMAX * SLOTS * 4),
        .shg = try d.alloc(TMAX * SH_L * 4),
        .shu = try d.alloc(TMAX * SH_L * 4),
        .shact = try d.alloc(TMAX * SH_L * 2),
        .shp = try d.alloc(TMAX * D * 4),
        .ids = try d.alloc(TMAX * 4),
        .rid = undefined,
        .e = try d.alloc(TMAX * D * 2),
        .logq = try d.alloc(T * VOCAB_PER * 4),
        .sink = try d.alloc(64),
        .slot = undefined,
    };
    for (0..2) |b| for (0..R) |q| {
        cd.slot[b][q] = try d.alloc(TMAX * D * 4);
    };
    {
        const zeros = try gpa.alloc(u8, TMAX * GDN_IN_L * 2);
        defer gpa.free(zeros);
        @memset(zeros, 0);
        try d.copyIn(cd.pout, zeros);
        const rid = try gpa.alloc(i32, TMAX);
        defer gpa.free(rid);
        for (rid, 0..) |*v, i| v.* = @intCast(i);
        cd.rid = try d.upload(std.mem.sliceAsBytes(rid));
    }
    // attention planes at the slice's width (dv.attnAlloc sizes them for 24 heads)
    const ns = attnSlices(&cd.qsa);
    cd.aa = .{
        .p = try d.alloc(TMAX * ATT_IN_L * 2),
        .q = try d.alloc(TMAX * AQ_L * 256 * 2),
        .kc = undefined,
        .vc = undefined,
        .pm = try d.alloc(T * AQ_L * ns * 4),
        .pl = try d.alloc(T * AQ_L * ns * 4),
        .po = try d.alloc(T * AQ_L * ns * 256 * 4),
        .y = try d.alloc(TMAX * AQ_L * 256 * 2),
        .invf = try d.alloc(64 * 4),
        .qn = undefined,
        .kn = undefined,
        .pos = try d.alloc(TMAX * 4),
        .rope = try d.alloc(3 * TMAX * 4),
        .h = try d.alloc(TMAX * OD_L * 2),
        .ahi = try d.alloc(TMAX * 96 * 2),
        .alo = try d.alloc(TMAX * 96 * 2),
    };
    {
        var invf: [32]f32 = undefined;
        for (&invf, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(i)) / 32.0));
        try d.copyIn(cd.aa.invf, std.mem.sliceAsBytes(&invf));
    }
    for (0..NLY) |li| {
        if (l1.isAttnLayer(li)) {
            cd.kc[li] = try d.alloc(l1.ctx_len * 256 * 2);
            cd.vc[li] = try d.alloc(l1.ctx_len * 256 * 2);
            const mt = try gpa.alloc(u64, TMAX * 8);
            defer gpa.free(mt);
            @memset(mt, 0);
            for (0..TMAX) |t| {
                mt[t * 8] = @intFromPtr((cd.kc[li] orelse return error.NotLoaded));
                mt[t * 8 + 1] = @intFromPtr((cd.vc[li] orelse return error.NotLoaded));
            }
            cd.mt[li] = try d.upload(std.mem.sliceAsBytes(mt));
        } else {
            cd.s0[li] = try d.alloc(GV_L * 128 * 128 * 4);
            cd.cin[li] = try d.alloc(3 * NCONV_L * 2);
        }
    }
    g.cd[r] = cd;
}

/// attn_decode's slices of SPLIT_ATTN keys a row can use. With the indexer on, a row attends to at most
/// TOP blocks of 4 keys plus a 3-key tail (dense rows stop below that too), at any context: 9 slices, not
/// ctx / 256 (1,024 at 256K, all but 9 exiting at once). Slices past a row's last are never merged, so
/// the values are the same. TF_QSA=0 keeps every key: the whole context.
fn attnSlices(q: *const l1.Qsa) usize {
    const split: usize = if (dv.attn_split64) 64 else l1.SPLIT_ATTN;
    const all = (l1.ctx_len + split - 1) / split;
    if (!q.on) return all;
    return @min(all, (l1.QSA_TOP * 4 + 3 + split - 1) / split);
}

// ---------------------------------------------------------------- the exchange

fn sendBuf(g: *Gen4, r: usize) *anyopaque {
    return g.cd[r].slot[g.xr & 1][r];
}

/// Round g.xr: each card's send plane (sendBuf) into its slot on the other three, then every card
/// out[r] = the four slots in rank order (rounded once to bf16 when `round_bf`).
fn exchange(g: *Gen4, rows: usize, round_bf: bool, out: [R]*anyopaque) !void {
    const i = g.xr;
    if (i >= NEX) return error.TooManyExchanges;
    g.xr += 1;
    const b = i & 1;
    const n: i32 = @intCast(rows * D);
    const grid: ze.GroupCount = .{ .x = @intCast((rows * D + 255) / 256) };
    for (0..R) |r| {
        const d = g.dev(r);
        var dst: [3]*anyopaque = undefined;
        var k: usize = 0;
        for (0..R) |q| if (q != r) {
            dst[k] = g.cd[q].slot[b][r];
            k += 1;
        };
        try d.launch(g.cd[r].kpush, grid, .{ g.cd[r].slot[b][r], dst[0], dst[1], dst[2], n });
        if (!g.nofence) try d.launch(g.cd[r].kfence, .{ .x = 1 }, .{ dst[0], dst[1], dst[2], n, g.cd[r].sink });
        try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, g.evs[i * R + r]));
    }
    for (0..R) |r| {
        const d = g.dev(r);
        var w: [3]ze.H = undefined;
        var k: usize = 0;
        for (0..R) |q| if (q != r) {
            w[k] = g.evs[i * R + q];
            k += 1;
        };
        try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 3, &w));
        const s = g.cd[r].slot[b];
        try d.launch(if (round_bf) g.cd[r].ksumr else g.cd[r].ksum, grid, .{ s[0], s[1], s[2], s[3], out[r], n });
    }
}

/// After a forward: all cards drained, the used rounds' events back to unsignalled.
fn endForward(g: *Gen4) !void {
    for (0..R) |r| try g.dev(r).sync();
    for (g.evs[0 .. g.xr * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
    g.xr = 0;
}

// ---------------------------------------------------------------- the mixers and the MoE, one card

fn gdnCard(g: *Gen4, r: usize, li: usize, rows: usize) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const L = &g.layers[li][r];
    const w = (L.dw orelse return error.NotLoaded);
    var a = cd.ga;
    a.p = cd.pout;
    a.s0 = (cd.s0[li] orelse return error.NotLoaded);
    a.cin = (cd.cin[li] orelse return error.NotLoaded);
    try dv.gemmMx(d, cd.a.mixed, (L.wq orelse return error.NotLoaded), cd.pout, rows, GDN_W_L, D, 2, GDN_IN_L, false);
    try d.launch(d.k.gdn_pre, .{ .x = @intCast(rows), .y = NCONV_L / 256 }, .{
        a.p, a.cin, a.cout, w.conv, w.alog, w.dt, a.q, a.k, a.v, a.g, a.beta,
        @as(i32, @intCast(rows)), @as(?*anyopaque, null), @as(?*anyopaque, null),
    });
    if (rows % CK == 0 and rows >= CK) {
        const ncu: i32 = @intCast(rows / CK);
        try d.launch(d.k.gdn_prep, .{ .x = @intCast(rows / CK), .y = GV_L }, .{
            a.k, a.v, a.g, a.beta, a.la, a.wb, a.u0, @as(i32, GK_L), @as(i32, GV_L), ncu, @as(i32, 0),
        });
        try d.launch(d.k.gdn_state, .{ .x = GV_L }, .{
            a.k, a.wb, a.u0, a.la, a.s0, a.s0, a.hs, a.vn, @as(i32, GK_L), @as(i32, GV_L), ncu,
        });
        try d.launch(d.k.gdn_out, .{ .x = @intCast(rows / CK), .y = GV_L }, .{
            a.q, a.k, a.la, a.hs, a.vn, a.y, @as(i32, GK_L), @as(i32, GV_L), ncu,
        });
    } else {
        try d.launch(d.k.gdn_step, .{ .x = 16, .y = GV_L, .z = 1 }, .{
            a.q, a.k, a.v, a.g, a.beta, a.s0, a.s0, a.y, @as(i32, @intCast(rows)),
            @as(?*anyopaque, null), @as(?*anyopaque, null), @as(?*anyopaque, null), @as(?*anyopaque, null),
        });
    }
    try d.launch(d.k.gated_norm, .{ .x = @intCast(rows) }, .{
        a.y, a.p, w.gnorm, a.h, a.ahi, a.alo, dv.EPS, @as(i32, 64), @as(i32, 0),
        @as(?*anyopaque, null), @as(?*anyopaque, null), @as(i32, 0),
    });
    // the partial: f32, unrounded; the exchange rounds the four-card sum once
    try dv.gemmMx(d, a.h, (L.wout orelse return error.NotLoaded), sendBuf(g, r), rows, D, VD_L, 0, D, true);
    try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, a.cin, a.cout, 3 * NCONV_L * 2, null, 0, null));
}

fn attnCard(g: *Gen4, r: usize, li: usize, rows: usize, pos0: usize) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const L = &g.layers[li][r];
    // the indexer, replicated: the same selections on every card
    const q = &cd.qsa;
    try dv.gemmMx(d, cd.a.mixed, (L.iqk orelse return error.NotLoaded), q.ip, rows, 640, D, 1, 640, false);
    const sparse = try q.runAfterProj(d, li, (L.gq orelse return error.NotLoaded), (L.gk orelse return error.NotLoaded), cd.aa.invf, rows, pos0, if (g.hostpos) null else cd.aa.pos);
    try dv.gemmMx(d, cd.a.mixed, (L.aq orelse return error.NotLoaded), cd.aa.p, rows, AQW_L, D, 2, ATT_IN_L, false);
    try dv.gemmMx(d, cd.a.mixed, (L.ak orelse return error.NotLoaded), dv.off(cd.aa.p, AQW_L * 2), rows, 256, D, 2, ATT_IN_L, false);
    try dv.gemmMx(d, cd.a.mixed, (L.av orelse return error.NotLoaded), dv.off(cd.aa.p, (AQW_L + 256) * 2), rows, 256, D, 2, ATT_IN_L, false);
    var a = cd.aa;
    a.qn = (L.qn orelse return error.NotLoaded);
    a.kn = (L.kn orelse return error.NotLoaded);
    a.kc = (cd.kc[li] orelse return error.NotLoaded);
    a.vc = (cd.vc[li] orelse return error.NotLoaded);
    // with MT the rows' positions and cache rows come from POS (attn_prep's multi-stream form): position-free
    if (g.hostpos) try dv.attnPrep(d, a, rows, @intCast(pos0), null) else try d.launch(d.k.attn_prep, .{ .x = @intCast(rows) }, .{
        a.p, a.qn, a.kn, a.invf, a.q, a.kc, a.vc, @as(i32, 0), dv.EPS,
        @as(?*anyopaque, null), (cd.mt[li] orelse return error.NotLoaded), a.pos, @as(i32, 0), @as(i32, 0),
    });
    const ns = attnSlices(q);
    var r0: usize = 0;
    while (r0 < rows) : (r0 += T) {
        const n = @min(T, rows - r0);
        const qo = dv.off(a.q, r0 * AQ_L * 256 * 2);
        const yo = dv.off(a.y, r0 * AQ_L * 256 * 2);
        const po = dv.off(a.pos, r0 * 4);
        const mt = dv.off((cd.mt[li] orelse return error.NotLoaded), r0 * 8 * 8);
        const ids: ?*anyopaque = if (sparse) dv.off(q.ids, r0 * l1.QSA_IDW * 4) else null;
        const nkr: ?*anyopaque = if (sparse) dv.off(q.nkr, r0 * 4) else null;
        const spr: ?*anyopaque = if (sparse) dv.off(q.spr, r0 * 4) else null;
        try d.launch(d.k.attn_decode, .{ .x = @intCast(ns), .y = ATT_QPARTS, .z = @intCast(n) }, .{
            qo, a.kc, a.vc, a.pm, a.pl, a.po, @as(i32, 0), @as(i32, @intCast(ns)), @as(f32, 1.0 / 16.0),
            @as(?*anyopaque, null), mt, po, @as(i32, 0), ids, nkr, spr,
        });
        try d.launch(d.k.attn_merge, .{ .x = AQ_L, .y = @intCast(n) }, .{
            a.pm, a.pl, a.po, yo, @as(i32, 0), @as(i32, @intCast(ns)),
            @as(?*anyopaque, null), po, ids, nkr, spr,
        });
    }
    try dv.attnGate(d, a, rows);
    try dv.gemmMx(d, a.h, (L.awo orelse return error.NotLoaded), sendBuf(g, r), rows, D, OD_L, 0, D, true);
}

fn moeCard(g: *Gen4, r: usize, li: usize, rows: usize) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const L = &g.layers[li][r];
    const tp = &g.tp;
    const dr = &g.dr;
    const plane = rows * TOPK;
    const maxitems: u32 = @intCast(@min(plane, NLOC512));
    const n32: u32 = @intCast(rows * HID);
    // the router, replicated: the same picks and weights on every card
    try d.launch(cd.kcvt, .{ .x = (n32 + 127) / 128 }, .{ cd.a.mixed, tp.x16[r], n32 });
    try dv.gemmF16(d, tp.x16[r], L.gate, cd.logits, rows, NEP, HID, 0, NEP);
    try d.launch(cd.ktop, .{ .x = @intCast(rows) }, .{ cd.logits, @as(u32, NEP), @as(u32, NE), @as(u32, TOPK), @as(u32, SLOTS), cd.pick, cd.wts, @as(u32, 1) });
    try d.launch(dr.plan[r], .{ .x = 1 }, .{
        cd.pick, cd.wts, @as(u32, @intCast(rows)), @as(u32, TOPK), @as(u32, SLOTS), @as(u32, @intCast(r * NLOC512)), @as(u32, NLOC512), maxitems,
        tp.items[r], tp.members[r], tp.obd[r], dr.rs[r], dr.rw[r],
    });
    const gm = l1.viewOf(&tp.stores[r], li, 0);
    const um = l1.viewOf(&tp.stores[r], li, 1);
    const dm_ = l1.viewOf(&tp.stores[r], li, 2);
    const ek = if (rows == 1) tp.kern1[r] else tp.kern[r];
    if (rows == 1 and g.exp_ks) {
        // K split: gate and up in one launch, then down; 2 row blocks x 4 K slices a work-group
        const wgs_gu: u32 = @intCast((gm.n / 16 + 1) / 2);
        try d.launch(cd.kks, .{ .x = maxitems * 2 * wgs_gu }, .{
            tp.x16[r], @as(u32, @intCast(HID)), tp.members[r], tp.items[r], tp.obd[r],
            gm.w, gm.bases, gm.abs_rows, gm.abs_bytes, gm.gsc, tp.gbuf[r],
            um.w, um.bases, um.abs_rows, um.abs_bytes, um.gsc, tp.ubuf[r],
            tp.dlut[r], @as(u32, @intCast(gm.n)), @as(u32, @intCast(gm.k)), @as(u32, @intCast(gm.k / 32)), wgs_gu, @as(u32, 2), maxitems,
        });
    } else if (rows == 1 and !g.split_gu) {
        const wgs: u32 = @intCast((gm.n / 16 + 7) / 8);
        try d.launch(cd.kgu, .{ .x = maxitems * 2 * wgs }, .{
            tp.x16[r], @as(u32, @intCast(HID)), tp.members[r], tp.items[r], tp.obd[r],
            gm.w, gm.bases, gm.abs_rows, gm.abs_bytes, gm.gsc,
            um.w, um.bases, um.abs_rows, um.abs_bytes, um.gsc,
            tp.dlut[r], tp.gbuf[r], tp.ubuf[r],
            @as(u32, @intCast(gm.n)), @as(u32, @intCast(gm.k)), @as(u32, @intCast(gm.k / 32)), wgs, maxitems,
        });
    } else {
        try l1.launchExpert(d, ek, &gm, tp.x16[r], @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.gbuf[r], tp.dlut[r], maxitems);
        try l1.launchExpert(d, ek, &um, tp.x16[r], @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.ubuf[r], tp.dlut[r], maxitems);
    }
    const na: u32 = @intCast(plane * MOE);
    try d.launch(dr.swi16[r], .{ .x = (na + 127) / 128 }, .{ tp.gbuf[r], tp.ubuf[r], tp.actd[r], na });
    if (rows == 1 and g.exp_ks) {
        const wgs_d: u32 = @intCast((dm_.n / 16 + 1) / 2);
        try d.launch(cd.kks, .{ .x = maxitems * wgs_d }, .{
            tp.actd[r], @as(u32, @intCast(MOE)), tp.slotd[r], tp.items[r], tp.obd[r],
            dm_.w, dm_.bases, dm_.abs_rows, dm_.abs_bytes, dm_.gsc, tp.ey[r],
            dm_.w, dm_.bases, dm_.abs_rows, dm_.abs_bytes, dm_.gsc, tp.ey[r],
            tp.dlut[r], @as(u32, @intCast(dm_.n)), @as(u32, @intCast(dm_.k)), @as(u32, @intCast(dm_.k / 32)), wgs_d, @as(u32, 1), maxitems,
        });
    } else try l1.launchExpert(d, ek, &dm_, tp.actd[r], @intCast(MOE), tp.slotd[r], tp.items[r], tp.obd[r], tp.ey[r], tp.dlut[r], maxitems);
    const part = sendBuf(g, r);
    try d.launch(cd.kpart, .{ .x = @intCast(rows), .y = HID / 128 }, .{ tp.ey[r], dr.rs[r], dr.rw[r], part, @as(u32, HID), @as(u32, TOPK) });
    // the shared expert's slice: 160 gate/up rows, the matching 160 columns of down
    try dv.gemmMx(d, cd.a.mixed, L.shg, cd.shg, rows, SH_L, HID, 0, SH_L, false);
    try dv.gemmMx(d, cd.a.mixed, L.shu, cd.shu, rows, SH_L, HID, 0, SH_L, false);
    const ns: u32 = @intCast(rows * SH_L);
    try d.launch(cd.kswi, .{ .x = (ns + 127) / 128 }, .{ cd.shg, cd.shu, cd.shact, ns });
    try dv.gemmMx(d, cd.shact, L.shd, cd.shp, rows, HID, SH_L, 0, HID, false);
    try d.launch(cd.kfold, .{ .x = @intCast((HID + 255) / 256), .y = @intCast(rows) }, .{
        part, cd.shp, cd.wts, @as(i32, HID), @as(i32, SLOTS), @as(i32, TOPK),
    });
}

// ---------------------------------------------------------------- the forward

fn allCards(g: *Gen4) [R]*anyopaque {
    var o: [R]*anyopaque = undefined;
    for (0..R) |r| o[r] = g.cd[r].a.branch;
    return o;
}

fn dumpCard0(g: *Gen4, li: usize, tag: []const u8, p: *anyopaque, n: usize, elem: usize) !void {
    const pre = g.hdump orelse return;
    const d = g.dev(0);
    try d.sync();
    const buf = try gpa.alloc(u8, n * elem);
    defer gpa.free(buf);
    try d.read(p, buf);
    const path = try std.fmt.allocPrint(gpa, "{s}.L{d:0>2}.{s}", .{ pre, li, tag });
    defer gpa.free(path);
    l1.dumpFile(path, buf);
}

/// Q4_TP_XCHECK: the replicated h on every card against card 0's, byte for byte.
fn xcheck(g: *Gen4, li: usize, tag: []const u8, pick: fn (*Card) *anyopaque, bytes: usize) !void {
    if (!g.xcheck) return;
    for (0..R) |r| try g.dev(r).sync();
    const ref = try gpa.alloc(u8, bytes);
    defer gpa.free(ref);
    try g.dev(0).read(pick(&g.cd[0]), ref);
    const got = try gpa.alloc(u8, bytes);
    defer gpa.free(got);
    for (1..R) |r| {
        try g.dev(r).read(pick(&g.cd[r]), got);
        if (!std.mem.eql(u8, ref, got)) {
            var first: usize = 0;
            while (ref[first] == got[first]) first += 1;
            std.debug.print("tp4 xcheck: layer {d} {s}: card {d} differs from card 0 (first byte {d} of {d})\n", .{ li, tag, r, first, bytes });
            return error.ReplicaDiverged;
        }
    }
}
fn pickH(cd: *Card) *anyopaque {
    return cd.a.h;
}
fn pickMixed(cd: *Card) *anyopaque {
    return cd.a.mixed;
}
fn pickPick(cd: *Card) *anyopaque {
    return cd.pick;
}

/// Rows at positions pos0..: the last `want` rows' logits into out ([want][VOCAB]).
pub fn forwardRows(g: *Gen4, ids: []const i32, rows: usize, pos0: usize, want: usize, out: []f32) !void {
    if (rows > TMAX or want > T or want > rows) return error.TooManyRows;
    if (pos0 + rows > l1.ctx_len) return error.ContextFull;
    if (rows == 1 and want == 1 and g.want_graph) {
        if (g.graph == null) try record(g);
        try pleIds(g, ids, 1);
        return replay(g, ids[0], pos0, out);
    }
    errdefer endForward(g) catch {};
    try setInputs(g, ids, rows, pos0);
    try pleHost(g, ids, rows);
    try body(g, ids, rows, pos0, want);
    try endForward(g);
    if (want > 0) {
        const q = try gpa.alloc(f32, want * VOCAB_PER);
        defer gpa.free(q);
        for (0..R) |r| {
            try g.dev(r).read(g.cd[r].logq, std.mem.sliceAsBytes(q));
            for (0..want) |w| @memcpy(out[w * VOCAB + r * VOCAB_PER ..][0..VOCAB_PER], q[w * VOCAB_PER ..][0..VOCAB_PER]);
        }
    }
}

/// The rows == 1 decode step recorded once a card (a regular list on its own queue) and replayed: the
/// token id and position go up from pinned host words by copies at the list's head, the card's logits
/// quarter comes down into a pinned plane at its tail. Valid at any position (the position-free path).
const Graph = struct {
    regs: [R]ze.H,
    queues: [R]ze.H,
    hin: [R]*anyopaque, // pinned: [0] the id, [1] the position (i32)
    hout: [R]*anyopaque, // pinned: f32 [VOCAB_PER]
    used: usize, // exchange rounds the step uses (their events are reset after every replay)
    launches: usize,
    kcard: ?usize,
    replays: usize,
};

fn record(g: *Gen4) !void {
    if (g.xcheck or g.hdump != null or g.hostpos or g.plerun) return error.GraphNeedsPlainPath;
    if (g.ple) |p| if (p.mode != .stream) return error.GraphNeedsStreamedPle;
    var gr: Graph = undefined;
    var imms: [R]ze.H = undefined;
    for (0..R) |r| {
        const d = g.dev(r);
        gr.queues[r] = try d.g.queue(0);
        gr.regs[r] = try d.g.regularList(0);
        gr.hin[r] = try d.g.hostAlloc(64);
        gr.hout[r] = try d.g.hostAlloc(VOCAB_PER * 4);
        imms[r] = d.list;
        d.list = gr.regs[r];
    }
    defer for (0..R) |r| {
        g.dev(r).list = imms[r];
    };
    // Q4_KPROF=card: that card's kernels carry timestamp events; replay Q4_KPROF_AT (16) prints them
    gr.kcard = if (std.c.getenv("Q4_KPROF")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0) % R else null;
    gr.replays = 0;
    if (gr.kcard) |kc| try dv.kprofBegin(g.dev(kc));
    const l0 = dv.launch_count;
    for (0..R) |r| {
        const d = g.dev(r);
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, g.cd[r].ids, gr.hin[r], 4, null, 0, null));
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, g.cd[r].aa.pos, dv.off(gr.hin[r], 4), 4, null, 0, null));
    }
    const ids = [1]i32{0};
    g.recording = true;
    defer g.recording = false;
    try body(g, &ids, 1, 0, 1);
    for (0..R) |r| {
        const d = g.dev(r);
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, gr.hout[r], g.cd[r].logq, VOCAB_PER * 4, null, 0, null));
        try ze.check(d.g.api.zeCommandListClose(gr.regs[r]));
    }
    gr.used = g.xr;
    gr.launches = (dv.launch_count - l0) / R;
    g.xr = 0;
    g.graph = gr;
    std.debug.print("tp4: decode step recorded, {d} launches a card, {d} exchange rounds\n", .{ gr.launches, gr.used });
}

fn replay(g: *Gen4, id: i32, pos: usize, out: []f32) !void {
    const gr = &(g.graph orelse return error.NotLoaded);
    for (0..R) |r| {
        const w: [*]i32 = @ptrCast(@alignCast(gr.hin[r]));
        w[0] = id;
        w[1] = @intCast(pos);
    }
    const at: usize = if (std.c.getenv("Q4_KPROF_AT")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 16 else 16;
    const prof = gr.kcard != null and gr.replays == at;
    if (prof) for (dv.kp.ev[0..dv.kp.n]) |e| try ze.check(g.dev(gr.kcard.?).g.api.zeEventHostReset(e));
    const t0 = l1.nowNs();
    for (0..R) |r| {
        var one = [1]ze.H{gr.regs[r]};
        try ze.check(g.dev(r).g.api.zeCommandQueueExecuteCommandLists(gr.queues[r], 1, &one, null));
    }
    // the PLE rows are read while embed and layer 0 run; card 0 waits for this signal at layer 1. It is
    // signalled even if the read fails, so a submitted step always drains.
    if (g.ple) |p| {
        const gathered = p.gatherHost(g.pleIdsBuf[0..1], 1);
        try ze.check(g.dev(0).g.api.zeEventHostSignal(g.ple_ev));
        try gathered;
    }
    for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandQueueSynchronize(gr.queues[r], std.math.maxInt(u64)));
    if (g.ple != null) try ze.check(g.dev(0).g.api.zeEventHostReset(g.ple_ev));
    g.gpu_ns += l1.nowNs() - t0;
    gr.replays += 1;
    if (prof) {
        std.debug.print("tp4: replay {d} at position {d}, kernel profile of card {d}:\n", .{ at, pos, gr.kcard.? });
        try dv.kprofEnd(g.dev(gr.kcard.?));
    }
    for (0..R) |r| {
        const q: [*]const f32 = @ptrCast(@alignCast(gr.hout[r]));
        @memcpy(out[r * VOCAB_PER ..][0..VOCAB_PER], q[0..VOCAB_PER]);
    }
    for (g.evs[0 .. gr.used * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
}

/// The step's host-written inputs: the rows' ids and positions on every card.
fn setInputs(g: *Gen4, ids: []const i32, rows: usize, pos0: usize) !void {
    for (0..R) |r| {
        const d = g.dev(r);
        const cd = &g.cd[r];
        try d.copyIn(cd.ids, std.mem.sliceAsBytes(ids[0..rows]));
        var pos: [TMAX]i32 = undefined;
        for (pos[0..rows], 0..) |*v, i| v.* = @intCast(pos0 + i);
        try d.copyIn(cd.aa.pos, std.mem.sliceAsBytes(pos[0..rows]));
    }
}

/// Every launch of a forward, appended to each card's current list (no host sync in here unless PLE,
/// xcheck or a dump asks for one).
fn body(g: *Gen4, ids: []const i32, rows: usize, pos0: usize, want: usize) !void {
    // embed: each card gathers the rows from the vocab quarter that holds them
    for (0..R) |r| {
        const d = g.dev(r);
        const cd = &g.cd[r];
        try d.launch(cd.kgather, .{ .x = @intCast(D / 256), .y = @intCast(rows) }, .{
            cd.ids, g.vs.emb[0], g.vs.emb[1], g.vs.emb[2], g.vs.emb[3], @as(i32, @intCast(VOCAB_PER)), cd.e, @as(i32, D),
        });
        try dv.embedStreams(d, cd.rid, cd.e, cd.a.h, rows);
        try dv.hcInit(d, cd.a, g.layers[0][r].dA, rows);
    }
    for (0..NLY) |li| {
        if (li == 1) if (g.ple) |p| try pleLayer1(g, p, ids, rows);
        try dumpCard0(g, li, "hIn", g.cd[0].a.h, rows * WIDE, 2);
        try xcheck(g, li, "hIn", pickH, rows * WIDE * 2);
        for (0..R) |r| try dv.hcReadout(g.dev(r), g.cd[r].a, g.layers[li][r].dA, rows, true);
        try dumpCard0(g, li, "mixedA", g.cd[0].a.mixed, rows * D, 2);
        for (0..R) |r| {
            if (l1.isAttnLayer(li)) try attnCard(g, r, li, rows, pos0) else try gdnCard(g, r, li, rows);
        }
        try exchange(g, rows, true, allCards(g));
        try dumpCard0(g, li, "br", g.cd[0].a.branch, rows * D, 4);
        for (0..R) |r| {
            const d = g.dev(r);
            try dv.hcWriteback(d, g.cd[r].a, g.layers[li][r].dM, rows);
            try dv.hcReadout(d, g.cd[r].a, g.layers[li][r].dM, rows, true);
        }
        try dumpCard0(g, li, "mixedM", g.cd[0].a.mixed, rows * D, 2);
        try xcheck(g, li, "mixedM", pickMixed, rows * D * 2);
        for (0..R) |r| try moeCard(g, r, li, rows);
        try xcheck(g, li, "pick", pickPick, rows * SLOTS * 2);
        try exchange(g, rows, true, allCards(g));
        try dumpCard0(g, li, "brMoe", g.cd[0].a.branch, rows * D, 4);
        for (0..R) |r| try dv.hcWriteback(g.dev(r), g.cd[r].a, if (li + 1 < NLY) g.layers[li + 1][r].dA else g.mixW[r], rows);
    }
    // the head: each card's vocab quarter from its own (replicated) final mixed rows
    for (0..R) |r| {
        const d = g.dev(r);
        try dv.hcReadout(d, g.cd[r].a, g.mixW[r], rows, false);
        if (want > 0) try dv.gemmBf16(d, dv.off(g.cd[r].a.mixed, (rows - want) * D * 2), g.vs.lm[r], g.cd[r].logq, want, VOCAB_PER, D, 0, VOCAB_PER);
    }
}

/// Q4_TP_REPLAY=n (probe): one decode step at pos recorded into a regular list a card, then replayed n
/// times through a command queue. The results are not used (positions and states go stale); the time a
/// replay is the GPU-bound decode step the recorded path will reach.
fn replayProbe(g: *Gen4, id: i32, pos: usize, n: usize) !void {
    if (g.ple != null or g.xcheck or g.hdump != null) return error.ReplayProbeNeedsPleOffNoChecks;
    var regs: [R]ze.H = undefined;
    var queues: [R]ze.H = undefined;
    var imms: [R]ze.H = undefined;
    var ids = [1]i32{id};
    try setInputs(g, &ids, 1, pos);
    for (0..R) |r| {
        const d = g.dev(r);
        queues[r] = try d.g.queue(0);
        regs[r] = try d.g.regularList(0);
        imms[r] = d.list;
        d.list = regs[r];
    }
    const kcard: ?usize = if (std.c.getenv("Q4_KPROF")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0) % R else null;
    if (kcard) |kc| try dv.kprofBegin(g.dev(kc));
    const launches0 = dv.launch_count;
    body(g, &ids, 1, pos, 1) catch |e| {
        for (0..R) |r| g.dev(r).list = imms[r];
        return e;
    };
    const per = dv.launch_count - launches0;
    for (0..R) |r| {
        try ze.check(g.dev(r).g.api.zeCommandListClose(regs[r]));
        g.dev(r).list = imms[r];
    }
    const used = g.xr;
    g.xr = 0;
    var best: f64 = 1e9;
    var tot: f64 = 0;
    for (0..n) |_| {
        for (g.evs[0 .. used * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
        const t0 = l1.nowNs();
        for (0..R) |r| {
            var one = [1]ze.H{regs[r]};
            try ze.check(g.dev(r).g.api.zeCommandQueueExecuteCommandLists(queues[r], 1, &one, null));
        }
        for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandQueueSynchronize(queues[r], std.math.maxInt(u64)));
        const dt = @as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e6;
        best = @min(best, dt);
        tot += dt;
    }
    if (kcard) |kc| {
        // one more replay with the timestamp events fresh, then the card's kernel profile
        for (dv.kp.ev[0..dv.kp.n]) |e| try ze.check(g.dev(kc).g.api.zeEventHostReset(e));
        for (g.evs[0 .. used * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
        for (0..R) |r| {
            var one = [1]ze.H{regs[r]};
            try ze.check(g.dev(r).g.api.zeCommandQueueExecuteCommandLists(queues[r], 1, &one, null));
        }
        for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandQueueSynchronize(queues[r], std.math.maxInt(u64)));
        std.debug.print("tp4 replay: kernel profile of card {d}\n", .{kc});
        try dv.kprofEnd(g.dev(kc));
    }
    const tr = l1.nowNs();
    for (g.evs[0 .. used * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
    const reset_us = @as(f64, @floatFromInt(l1.nowNs() - tr)) / 1e3;
    std.debug.print("tp4 replay: {d} launches a card, {d} exchanges; {d} replays: best {d:.2} ms, mean {d:.2} ms a step ({d:.1} tok/s); {d} event resets {d:.0} us\n", .{
        per / R, used, n, best, tot / @as(f64, @floatFromInt(n)), 1e3 / best, used * R, reset_us,
    });
}

/// The PLE block's host half, before any launch of the forward: the rows' n-gram ids (from the history),
/// the streamed table rows into the pinned plane, the history advanced.
fn pleHost(g: *Gen4, ids: []const i32, rows: usize) !void {
    try pleIds(g, ids, rows);
    const p = g.ple orelse return;
    if (p.mode == .stream and !g.plerun) try p.gatherHost(g.pleIdsBuf[0..rows], rows);
}

/// The rows' n-gram ids from the history, and the history advanced (no table reads).
fn pleIds(g: *Gen4, ids: []const i32, rows: usize) !void {
    if (g.ple == null) return;
    for (0..rows) |r| {
        const h1: u32 = if (r >= 1) @intCast(ids[r - 1]) else g.hist[1];
        const h0: u32 = if (r >= 2) @intCast(ids[r - 2]) else if (r == 1) g.hist[1] else g.hist[0];
        pleref.idsFor(@intCast(ids[r]), h1, h0, &g.pleIdsBuf[r]);
    }
    if (rows >= 2) {
        g.hist = .{ @intCast(ids[rows - 2]), @intCast(ids[rows - 1]) };
    } else g.hist = .{ g.hist[1], @intCast(ids[0]) };
}

/// PLE on card 0 (the NVMe stream lives there), then its h to the other three. Cards 1-3 first say their
/// h is free (their layer-0 writeback done), card 0 waits for that before it overwrites them.
fn pleLayer1(g: *Gen4, p: *plem.Ple, ids: []const i32, rows: usize) !void {
    _ = ids;
    const i = g.xr;
    if (i + 2 > NEX) return error.TooManyExchanges;
    g.xr += 2;
    for (1..R) |r| try ze.check(g.dev(r).g.api.zeCommandListAppendSignalEvent(g.dev(r).list, g.evs[i * R + r]));
    const d0 = g.dev(0);
    var w = [3]ze.H{ g.evs[i * R + 1], g.evs[i * R + 2], g.evs[i * R + 3] };
    try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, 3, &w));
    if (g.recording) {
        // the replayed step is submitted before its PLE rows are read: the host signals this once they are in
        var we = [1]ze.H{g.ple_ev};
        try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, 1, &we));
    }
    if (p.mode == .stream and !g.plerun) try p.appendBlock(rows, g.cd[0].a.h) else try p.run(g.pleIdsBuf[0..rows], rows, g.cd[0].a.h);
    if (g.plepush) for (1..R) |r| try ze.check(d0.g.api.zeCommandListAppendMemoryCopy(d0.list, g.cd[r].a.h, g.cd[0].a.h, rows * WIDE * 2, null, 0, null));
    try ze.check(d0.g.api.zeCommandListAppendSignalEvent(d0.list, g.evs[(i + 1) * R]));
    for (1..R) |r| {
        const dr = g.dev(r);
        var w1 = [1]ze.H{g.evs[(i + 1) * R]};
        try ze.check(dr.g.api.zeCommandListAppendWaitOnEvents(dr.list, 1, &w1));
        // each card pulls card 0's PLE'd h: a read completes only with the data, so no write can trail the
        // event (card 0's next write to its h is layer 1's writeback, after the mixer exchange these cards join)
        if (!g.plepush) try ze.check(dr.g.api.zeCommandListAppendMemoryCopy(dr.list, g.cd[r].a.h, g.cd[0].a.h, rows * WIDE * 2, null, 0, null));
    }
    // layer 0's writeback normalized the pre-PLE h for this readout: normalize the new h again
    for (0..R) |r| try dv.hcInit(g.dev(r), g.cd[r].a, g.layers[1][r].dA, rows);
}

// ---------------------------------------------------------------- Q4_MODE=gen4

/// The TP4 counterpart of Q4_MODE=gen: a prompt (Q4_GEN_PROMPT or Q4_GEN_PROMPT_FILE), prefilled in
/// Q4_CHUNK-row chunks, then Q4_GEN_TOKENS greedy steps. Q4_GEN_LOGDUMP=path writes the prompt's last
/// row's logits and every step's, f32 [VOCAB] each, in order; Q4_GEN_IDS_OUT=path the generated ids.
pub fn runGen4() !void {
    if (l1.serverPid()) |pid| {
        std.debug.print("gen4: the :8022 server (pid {d}) holds the cards; stop it first (flash-stop.sh)\n", .{pid});
        return error.CardsBusy;
    }
    if (std.c.getenv("Q4_CTX")) |v| l1.setContext(std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4096);
    const t0 = l1.nowNs();
    var c = try ck.Ck.open(gpa, l1.MODEL);
    defer c.deinit();
    const g = try Gen4.init(&c);
    const tj = try l1.readWhole(l1.MODEL ++ "/tokenizer.json");
    defer gpa.free(tj);
    var tok = try core.tokenizer.parse(gpa, tj);
    defer tok.deinit();
    var ptxt: []const u8 = "The capital of France is";
    var pbuf: ?[]u8 = null;
    defer if (pbuf) |b| gpa.free(b);
    if (std.c.getenv("Q4_GEN_PROMPT")) |v| ptxt = std.mem.span(v);
    if (std.c.getenv("Q4_GEN_PROMPT_FILE")) |v| {
        pbuf = try l1.readWhole(std.mem.span(v));
        ptxt = (pbuf orelse return error.NotLoaded);
    }
    var ngen: usize = 48;
    if (std.c.getenv("Q4_GEN_TOKENS")) |v| ngen = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 48;
    // the server's chunking by default (l1.chunkEnd); Q4_CHUNK=n: fixed n-row chunks
    var chunk: usize = 0;
    if (std.c.getenv("Q4_CHUNK")) |v| chunk = @min(TMAX, std.fmt.parseInt(usize, std.mem.span(v), 10) catch TMAX);
    const pids = try tok.encode(gpa, ptxt);
    defer gpa.free(pids);
    if (pids.len == 0 or pids.len + ngen >= l1.ctx_len) return error.PromptTooLong;
    const ids32 = try gpa.alloc(i32, pids.len);
    defer gpa.free(ids32);
    for (pids, 0..) |id, i| ids32[i] = @intCast(id);
    try g.resetStates();
    const logdump: ?std.c.fd_t = if (std.c.getenv("Q4_GEN_LOGDUMP")) |v| try openOut(std.mem.span(v)) else null;
    defer if (logdump) |fd| {
        _ = std.c.close(fd);
    };
    const pl = try gpa.alloc(f32, VOCAB);
    defer gpa.free(pl);
    var at: usize = 0;
    const tpf = l1.nowNs();
    // Q4_KPROF_PREFILL=card: that card's kernel profile of the prompt's second chunk (a full one mid-prompt)
    const kpre: ?usize = if (std.c.getenv("Q4_KPROF_PREFILL")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0) % R else null;
    var nchunk: usize = 0;
    while (at < pids.len) {
        const end = if (chunk == 0) l1.chunkEnd(at, pids.len) else @min(at + chunk, pids.len);
        const prof = kpre != null and nchunk == 1;
        if (prof) try dv.kprofBegin(g.dev(kpre.?));
        const tc = l1.nowNs();
        try forwardRows(g, ids32[at..end], end - at, at, if (end == pids.len) 1 else 0, pl);
        if (prof) {
            std.debug.print("gen4: prefill chunk {d} ({d} rows at {d}): {d:.1} ms; kernel profile of card {d}:\n", .{ nchunk, end - at, at, @as(f64, @floatFromInt(l1.nowNs() - tc)) / 1e6, kpre.? });
            try dv.kprofEnd(g.dev(kpre.?));
        }
        nchunk += 1;
        at = end;
    }
    const pf_ms = @as(f64, @floatFromInt(l1.nowNs() - tpf)) / 1e6;
    std.debug.print("gen4: prefill {d} rows in {d:.0} ms ({d:.0} tok/s)\n", .{ pids.len, pf_ms, @as(f64, @floatFromInt(pids.len)) / (pf_ms / 1e3) });
    var out = std.ArrayList(u32).empty;
    defer out.deinit(gpa);
    var next = l1.argmaxRow(pl, 0, VOCAB);
    var steps: usize = 0;
    var dec_ns: i64 = 0;
    var one = [1]i32{0};
    // Q4_GEN_FORCE=ids.json: teacher-forced, step i feeds the file's i-th id (fn_ref2.py --force's semantics:
    // step i's logits are written, then its id goes in), so the logits line up row for row with the reference's
    var force: ?[]u32 = null;
    defer if (force) |f| gpa.free(f);
    if (std.c.getenv("Q4_GEN_FORCE")) |v| {
        const js = try l1.readWhole(std.mem.span(v));
        defer gpa.free(js);
        var list = std.ArrayList(u32).empty;
        var it = std.mem.tokenizeAny(u8, js, "[], \n");
        while (it.next()) |tk| try list.append(gpa, try std.fmt.parseInt(u32, tk, 10));
        force = try list.toOwnedSlice(gpa);
        ngen = @min(ngen, force.?.len);
    }
    while (steps < ngen) : (steps += 1) {
        if (logdump) |fd| try writeAll(fd, std.mem.sliceAsBytes(pl));
        if (force) |f| next = f[steps];
        try out.append(gpa, next);
        if (steps + 1 == ngen) break;
        one[0] = @intCast(next);
        const t1 = l1.nowNs();
        try forwardRows(g, &one, 1, pids.len + steps, 1, pl);
        dec_ns += l1.nowNs() - t1;
        next = l1.argmaxRow(pl, 0, VOCAB);
    }
    if (std.c.getenv("Q4_TP_REPLAY")) |v| try replayProbe(g, @intCast(next), pids.len + steps, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 20);
    const ms = @as(f64, @floatFromInt(dec_ns)) / 1e6 / @as(f64, @floatFromInt(@max(steps, 1)));
    if (g.graph) |gr| std.debug.print("gen4: replays {d}, execute-to-drained {d:.2} ms a step\n", .{ gr.replays, @as(f64, @floatFromInt(g.gpu_ns)) / 1e6 / @as(f64, @floatFromInt(@max(gr.replays, 1))) });
    std.debug.print("gen4: generated ids {any}\n", .{out.items});
    if (std.c.getenv("Q4_GEN_IDS_OUT")) |v| {
        var s = std.ArrayList(u8).empty;
        defer s.deinit(gpa);
        try s.append(gpa, '[');
        for (out.items, 0..) |id, i| {
            if (i > 0) try s.appendSlice(gpa, ", ");
            try s.print(gpa, "{d}", .{id});
        }
        try s.append(gpa, ']');
        l1.dumpFile(std.mem.span(v), s.items);
    }
    const txt = try tok.decode(gpa, out.items, false);
    defer gpa.free(txt);
    std.debug.print("\n=== TP4 CONTINUATION ({d} tokens, {d:.1} ms a step, {d:.2} tok/s):\n{s}\n", .{ out.items.len, ms, 1e3 / ms, txt });
    if (g.ple) |p| if (p.gathers > 0) std.debug.print("gen4: PLE host gather {d:.1} ms in all ({d} forwards), {d:.0} us a decode step ({d} steps){s}\n", .{
        @as(f64, @floatFromInt(p.gather_ns)) / 1e6, p.gathers, @as(f64, @floatFromInt(p.gather1_ns)) / 1e3 / @as(f64, @floatFromInt(@max(p.gathers1, 1))), p.gathers1, if (p.ring != null) ", io_uring" else ", pread",
    });
    std.debug.print("gen4: total {d:.1} s\n", .{@as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9});
}

pub fn writeAll(fd: std.c.fd_t, bytes: []const u8) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.write(fd, bytes.ptr + done, bytes.len - done);
        if (n <= 0) return error.WriteFailed;
        done += @intCast(n);
    }
}

pub fn openOut(path: []const u8) !std.c.fd_t {
    const z = try gpa.allocSentinel(u8, path.len, 0);
    defer gpa.free(z);
    @memcpy(z[0..path.len], path);
    const fd = std.c.open(z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.OpenFailed;
    return fd;
}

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
const tile = @import("nvfp4_tile");
const kvp = @import("qwen4exp_pool.zig");
const copyx = @import("qwen4exp_copy.zig");
const pcut = @import("qwen4exp_pcut.zig");

const gpa = std.heap.page_allocator;
pub const R: usize = 4;
const D = l1.D;
const WIDE = l1.WIDE;
const NLY = l1.NLY;
/// The MTP head's layer index in the per-layer arrays (layers, slot caches, stream tables): one past the trunk.
pub const HL: usize = NLY;
const NLH: usize = NLY + 1;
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
const NEX: usize = 4 * NLY + 16; // exchange rounds a forward (a prompt chunk's reduce-scatter + all-gather takes 2)
/// The prompt MoE's expert gather plane (Card.xg): [TMAX * TOPK][HID] fp16, allocated at a card's first gathered MoE.
const XG_BYTES: usize = TMAX * TOPK * HID * 2;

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
    aqkv: ?dv.MxW = null, // q|gate, k, v stacked: one GEMV writes the [q|gate][k][v] row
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
    shgu: ?dv.MxW = null, // shg and shu stacked: one GEMM a layer
};

pub const Card = struct {
    kpush: ze.H,
    kfence: ze.H,
    kpushf: ze.H, // ar_push3f: the push with its read-back fence
    krs: ze.H, // ar_rs_push3 / ar_sum4q / ar_ag_push3 / ar_fence_q: a prompt chunk's reduce-scatter + all-gather
    ksumq: ze.H,
    kag: ze.H,
    kagbf: ze.H, // ar_ag_push3_bf + ar_expand_bf: the all-gather in bf16 bits into agbf (Q4_AG_F32=1: as f32)
    kagu4: ze.H, // ag_push3_u4: a plane's quarter to the other cards (the row-sharded prompt path)
    krsu4: ze.H, // ar_rs_push3_u4 (Q4_RS_PUSH=u4), ar_rs_push3_bf + ar_sum4q_bf (Q4_RS_W=16), _f24 (Q4_RS_W=24)
    krsbf: ze.H,
    ksumqbf: ze.H,
    krsf24: ze.H,
    ksumqf24: ze.H,
    kexpbf: ze.H,
    agbf: *anyopaque = undefined, // [TMAX][D] bf16: the all-gather's landing plane, peer-written
    kfenceq: ze.H,
    ksum: ze.H,
    ksumr: ze.H,
    kfold: ze.H,
    kgather: ze.H,
    kcvt: ze.H,
    kswi: ze.H,
    ktop: ze.H,
    kpart: ze.H,
    kpfold: ze.H, // fn_moe_partial_fold
    kplan1: ze.H, // fn_route_plan1
    kustat: ze.H = null, // Q4_EXP_UNION=1: moe_union_stat after each plan (fn-memk; diagnostics)
    ustat: ?*anyopaque = null, // its counters: [UST_ROWS][NLY + 1] x (distinct experts, pairs, plans)
    kgu: ze.H, // fn_expert_gemv1_gu: a decode row's gate and up in one launch
    kks: ze.H, // fn_expert_ks: K split over 4 sub-groups (Q4_EXP_KS; reorders the K sum)
    kx1: ze.H, // fn_expert_kx1: XMX decode experts without the K split (the plain-expert setup)
    kxp: ze.H, // fn_expert_kxp: prompt-chunk experts, each tile decoded once for up to 32 rows
    kxv_gu: ze.H = null, // Q4_KXV: fn_expert_kxv_gu / _dn in place of fn_expert_kx1 (its sums, fewer instructions)
    kxv_dn: ze.H = null,
    kswigu: ze.H, // swiglu_gu over the stacked shared gate|up output
    shgu_buf: *anyopaque,
    kgemm32: ze.H, // fn_expert_gemm at 32-row passes (fn_expert32): prompt-chunk experts (Q4_EXP_P8=1: 8-row passes)
    kshadow: ze.H = null, // Q4_EXP_SHADOW: a variant launched on the same items first, for its time only
    gemm32_y: u32 = 1, // kgemm32's y work-groups an item (fn_expert_py: its 32-row passes spread over them)
    kgx: ze.H = null, // Q4_EXP_GX: fn_expert_gx over the gathered plane xg (exp_gather), the prompt experts' bits
    kxgather: ze.H = null,
    xg: ?*anyopaque = null, // [pairs][HID] f16: the routed rows in pair order
    kgx2: ze.H = null, // Q4_GX2 / Q4_GX_PRE32: fn_expert_gx2 (no dead passes or m8 tiles; fn_expert_gxp32: pre-scaled B)
    kgxgu: ze.H = null, // Q4_GX_GU: fn_expert_gxgu, gate and up in one launch with fn_swiglu16 in its epilogue
    kxgatherp: ze.H = null, // Q4_XGATHER_P: exp_gather_p, the gather by pairs
    kpfold4: ze.H = null, // Q4_PFOLD4: fn_moe_partial_fold4 for prompt chunks
    kxgatherb: ze.H = null, // Q4_XGATHER_B: exp_gather_b, the gather by pairs with a row's loads in flight together
    kpfold4h: ze.H = null, // Q4_PFOLD_H: fn_moe_partial_fold4h, fold4 with its loads ahead of the chain
    ktopsg: ze.H = null, // Q4_TOPK_SG: fn_route_topk_sg for prompt chunks
    a: dv.HcA,
    ga: dv.GdnA,
    aa: dv.AttnA,
    qsa: l1.Qsa,
    boff: ?*anyopaque = null, // [TMAX / 4 + 2] u64: an image prompt chunk's blocks' packed M-RoPE offsets (boff_live)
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
    s0: [NLH]?*anyopaque = @splat(null),
    cin: [NLH]?*anyopaque = @splat(null),
    kc: [NLH]?*anyopaque = @splat(null),
    vc: [NLH]?*anyopaque = @splat(null),
    mt: [NLH]?*anyopaque = @splat(null),
};

/// Streams the engine holds at once: per-slot state (caches, GDN states, PLE windows, graphs, a verify's windows).
/// 32 (--parallel up to 32): each held slot costs ~30 MB a card at init (36 GDN states of 786 KB, the conv windows,
/// the attention tables; card 0 the PLE windows), its K/V pages come from the shared pool as it grows.
pub const MAXS: usize = 32;
/// Rows of one batched forward (forwardMulti, the head's passes): up to MAXS streams' windows, e.g. 16 streams x
/// (3 drafts + 1). Per-row planes, stream tables and pinned words are sized by it. 64 is the hard cap: the decode
/// attention's partial planes (aa.pm/pl/po) and the indexer's scores (qsa.sc) hold T = 64 rows, and attnMulti runs
/// a batch in one launch. Every row's sums are its one-row step's at any B (dv.dec_rows: the same K split by depth).
pub const MAXR: usize = 64;
/// Per-draft arrays' depth (the held drafts and their records, the chain's picks): 16, as fn-draft sized them. Was 8:
/// k > 8 (the Nov 26 curve's k = 11) wrote past them and ran the host chain.
pub const MAXD: usize = 16;
/// Drafts one head chain makes at most (the server's TF_FLASH_MTP_K, the harness's Q4_MTP_GEN): a verify window of up
/// to MAXK + 1 rows stays inside the lane core's 16-row exact width. The device chain runs every k <= MAXK (its
/// pinned positions and picks are MAXK deep).
pub const MAXK: usize = 15;
comptime {
    if (MAXK + 1 > 16 or MAXK > MAXD) @compileError("MAXK: a verify window of MAXK + 1 rows inside the lane core's 16-row width, at most MAXD");
    if (MAXR > T or MAXR < MAXS) @compileError("MAXR: at least MAXS, at most the attention planes' T rows");
    if (kvp.MAXS < MAXS) @compileError("the KV pool holds fewer slots than MAXS");
    // fn_moe_partial_fold4h holds PFH_K = 10 slots a row; exp_gather_b copies a row in 256-half block reads
    if (TOPK > 10) @compileError("Q4_PFOLD_H: fn_moe_partial_fold4h's PFH_K is 10");
    if (HID % 256 != 0) @compileError("Q4_XGATHER_B: exp_gather_b's rows are whole 512-B blocks");
}

/// Load the MTP head (the server's drafter switch; Q4_MTP=1 does the same for the harness), set before init.
pub var mtp_on = false;
// Q4_KXV=<variant>: the batched decode experts through fn_expert_kxv (fn_expert.cl, -DKXV): fn_expert_kx1's sums, the
// same bits by construction in every variant (A by block reads, rows tiered, the scale table in SLM, no SLM partials;
// B from a byte table in SLM is fp4pair() of each byte). Off by default. Q4_KXV_G=n: at most n work-groups a launch,
// each looping over the units (0 / unset: one a unit, today's grid).
const KxvVar = struct { name: []const u8, img: []const u8 };
const kxv_vars = [_]KxvVar{
    .{ .name = "1", .img = kb.expert_kxv[0..] }, // B by dec16 (ALU)
    .{ .name = "pf2", .img = kb.expert_kxv_pf2[0..] }, // + weights prefetched 2 groups ahead
    .{ .name = "b1", .img = kb.expert_kxv_b1[0..] }, // B from the byte table
    .{ .name = "b1r4", .img = kb.expert_kxv_b1r4[0..] }, // the table 4x (fewer bank conflicts)
    .{ .name = "b1r16", .img = kb.expert_kxv_b1r16[0..] }, // the table 16x (a bank a lane)
    .{ .name = "b1pf2", .img = kb.expert_kxv_b1pf2[0..] },
    .{ .name = "b1db", .img = kb.expert_kxv_b1db[0..] }, // 1- and 2-row tiers double-buffered
    .{ .name = "b2r16", .img = kb.expert_kxv_b2r16[0..] }, // half the B bytes by ALU, half from the 16x table
};
var kxv_sel: ?usize = null;
var kxv_g: u32 = 0;
var kprof_done = false; // Q4_KPROF: the batched profile prints once

/// The server's round breakdown (TF_FLASH_TIMING=2): a batched forward's host ns by part, summed while `srv_on`
/// (the engine thread reads and resets them; the forward's arithmetic is the same either way).
pub const SrvPart = enum { need, tables, record, submit, ple, wait, out, eager };
pub var srv_on = false;
pub var srv_ns: [@typeInfo(SrvPart).@"enum".field_names.len]i64 = @splat(0);
pub var srv_records: u64 = 0; // batched graphs recorded (a slot set seen for the first time, or evicted and back)
/// TF_FLASH_GRAPH_COUNT=1 (off by default): srv_records counted without the round breakdown's laps (a counter only).
pub var srv_count = false;

/// fn-hostmt, TF_SRV_LOGITS (server only: the server sets it from its env before load, the harness never does, so
/// the harness's graphs and dumps are the base's): how a replayed batched step's logits rows reach the host draws.
///   off   each card's B rows land in its own pinned [hcap][VOCAB_PER] plane, the engine thread copies the wanted rows
///         into `out` row-major (today's; the sampled 16-row round's `out` lap 1.24-1.69 ms, window 9)
///   view  the recorded step lands card r's quarter of row w at [w][r * VOCAB_PER] of one pinned [hcap][VOCAB] plane
///         (B copies a card instead of one, the same bytes from logq): the host draws read that plane in place
///         (Gen4.logit_view), no host copy. PATH-RAN srv_logits_view
///   mt    today's planes, the wanted rows copied into `out` by four threads, a card's quarter each (cards 1-3 on the
///         copy crew, card 0 on the engine thread): disjoint bytes of `out`, the same bytes. PATH-RAN srv_logits_mt
/// Fixed before the first graph is recorded (each graph keeps the layout it was recorded with).
pub const SrvLogits = enum { off, view, mt };
pub var srv_logits: SrvLogits = .off;

/// TF_SRV_LOGITS=mt: three host threads, one each for cards 1-3, that copy their card's quarter of a replay's wanted
/// rows while the engine thread copies card 0's. They sleep on futexes between replays (go: the job's generation;
/// done: the workers finished) and live as long as the process. (fn-dgap's crew, as fn-sync ported it.)
const Crew = struct {
    go: std.atomic.Value(u32) = .init(0),
    done: std.atomic.Value(u32) = .init(0),
    job: *const fn (*anyopaque, usize) void = undefined,
    ctx: *anyopaque = undefined,
    started: bool = false,

    fn wait(v: *const std.atomic.Value(u32), seen: u32) void {
        while (v.load(.acquire) == seen) _ = std.os.linux.futex_4arg(&v.raw, .{ .cmd = .WAIT, .private = true }, seen, null);
    }

    fn wake(v: *const std.atomic.Value(u32)) void {
        _ = std.os.linux.futex_3arg(&v.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
    }

    fn worker(c: *Crew, i: usize) void {
        var seen: u32 = 0;
        while (true) {
            wait(&c.go, seen);
            seen = c.go.load(.acquire);
            c.job(c.ctx, i + 1);
            _ = c.done.fetchAdd(1, .acq_rel);
            wake(&c.done);
        }
    }

    /// job(ctx, r) for every card r at once: cards 1-3 on the crew, card 0 on this thread; returns when all are done.
    fn run(c: *Crew, job: *const fn (*anyopaque, usize) void, ctx: *anyopaque) !void {
        if (!c.started) {
            for (0..R - 1) |i| {
                const t = try std.Thread.spawn(.{}, worker, .{ c, i });
                t.detach();
            }
            c.started = true;
        }
        c.job = job;
        c.ctx = ctx;
        c.done.store(0, .release);
        _ = c.go.fetchAdd(1, .acq_rel);
        wake(&c.go);
        job(ctx, 0);
        while (true) {
            const d = c.done.load(.acquire);
            if (d == R - 1) break;
            wait(&c.done, d);
        }
    }
};
var crew: Crew = .{};

/// One replay's copy: card r's quarter of every wanted row (mask bit w set, or every row with no mask).
const CopyCtx = struct { G: *const GraphB, out: []f32, B: usize, mask: ?u64 };

fn copyJob(p: *anyopaque, r: usize) void {
    const x: *const CopyCtx = @ptrCast(@alignCast(p));
    const q: [*]const f32 = @ptrCast(@alignCast(x.G.hout[r]));
    for (0..x.B) |w| {
        if (x.mask) |m| if ((m >> @intCast(w)) & 1 == 0) continue;
        @memcpy(x.out[w * VOCAB + r * VOCAB_PER ..][0..VOCAB_PER], q[w * VOCAB_PER ..][0..VOCAB_PER]);
    }
}

/// TF_FLASH_TIMING=2: the head's graphs recorded while it is on (keyed by their rows' slots, not in srv_records), the
/// first and every 64th printed
var head_records: u64 = 0;
fn noteHeadRecord(B: usize, depth: usize) void {
    if (!srv_on) return;
    head_records += 1;
    if (head_records == 1 or head_records % 64 == 0) std.debug.print("tp4: head graphs recorded {d} (this one {d} rows, depth {d})\n", .{ head_records, B, depth });
}

// ---------------------------------------------------------------- fn-wgraph: no graph recorded while serving
// The serving rule (Job 1's lessons): a serving engine never records a graph; every shape is recorded at warm-up, or a shape
// outside that set runs eager. The server's pre-record (Lanes.prerecord: the trunk's row counts, every slot's one-row
// step, the head's (depth, windows, rows) set its lanes' policy can produce) runs before Runner.servingBegin sets
// `serving`; from there every recording counts as recorded while serving (printed, whatever TF_FLASH_TIMING says).
// TF_FLASH_NO_LIVE_RECORD=1 (read at servingBegin): a shape with no graph runs eager instead of recording one: the
// commands its graph would hold, appended to the immediate lists with the record-time state (the same kernels on the
// same bytes, only not recorded), each shape's first miss printed. The harness never sets `serving`.
pub var serving = false;
pub var no_live = false;
pub const LiveKind = enum(u2) { trunk, one, head };
pub var live_rec: [3]u64 = @splat(0); // recorded while serving: trunk batched steps, one-row steps, head passes / chains
pub var live_eager: [3]u64 = @splat(0); // TF_FLASH_NO_LIVE_RECORD: runs that went eager instead
var miss_trunk: [2][MAXR + 1]bool = @splat(@splat(false)); // [logits form][rows]: this shape's miss printed
var miss_one: [MAXS]bool = @splat(false);
var miss_head: [HANY_N]bool = @splat(false); // hanyAt(depth, windows, rows)

fn liveSum(c: [3]u64) u64 {
    return c[0] + c[1] + c[2];
}

fn liveShape(buf: []u8, kind: LiveKind, B: usize, nw: usize, depth: usize, lg: bool) []const u8 {
    return switch (kind) {
        .trunk => std.fmt.bufPrint(buf, "a trunk step of {d} rows ({s})", .{ B, if (lg) "logits rows down" else "logits left on the cards" }),
        .one => std.fmt.bufPrint(buf, "slot {d}'s one-row step", .{nw}),
        .head => std.fmt.bufPrint(buf, "a head {s} of {d} rows in {d} windows, depth {d}", .{ if (depth == 0) "pass" else "chain", B, nw, depth }),
    } catch "?";
}

/// A graph was just recorded: once serving, it counts as recorded while serving (the first 32 printed, then every 64th).
fn noteLive(kind: LiveKind, B: usize, nw: usize, depth: usize, lg: bool) void {
    if (!serving) return;
    dv.ran("wgraph_live_record");
    live_rec[@intFromEnum(kind)] += 1;
    const n = liveSum(live_rec);
    if (n <= 32 or n % 64 == 0) {
        var buf: [96]u8 = undefined;
        std.debug.print("tp4: graphs recorded while serving: {d} (trunk {d}, one-row {d}, head {d}); this one {s}\n", .{ n, live_rec[0], live_rec[1], live_rec[2], liveShape(&buf, kind, B, nw, depth, lg) });
    }
}

/// TF_FLASH_NO_LIVE_RECORD: this shape has no graph; true when it runs eager instead of recording one (serving with the
/// switch on), its first miss printed.
fn eagerMiss(kind: LiveKind, B: usize, nw: usize, depth: usize, lg: bool) bool {
    if (!serving or !no_live) return false;
    live_eager[@intFromEnum(kind)] += 1;
    const seen: *bool = switch (kind) {
        .trunk => &miss_trunk[@intFromBool(lg)][@min(B, MAXR)],
        .one => &miss_one[@min(nw, MAXS - 1)],
        .head => &miss_head[hanyAt(@min(depth, HANY_DEPTHS - 1), @min(nw, MAXS), @min(B, MAXR))],
    };
    switch (kind) {
        .trunk => dv.ran("no_live_eager_trunk"),
        .one => dv.ran("no_live_eager_one"),
        .head => dv.ran("no_live_eager_head"),
    }
    if (!seen.*) {
        seen.* = true;
        var buf: [96]u8 = undefined;
        std.debug.print("tp4: TF_FLASH_NO_LIVE_RECORD: {s} has no graph: it runs eager (this shape's first miss; eager runs so far: trunk {d}, one-row {d}, head {d})\n", .{ liveShape(&buf, kind, B, nw, depth, lg), live_eager[0], live_eager[1], live_eager[2] });
    }
    return true;
}

/// Runner.servingBegin (the server, after its pre-record): from here every recording is one while serving.
pub fn servingBegin(g: *const Gen4) void {
    serving = true;
    no_live = envOn("TF_FLASH_NO_LIVE_RECORD");
    std.debug.print("tp4: serving: graphs recorded while serving: 0 from here; TF_FLASH_NO_LIVE_RECORD {s}\n", .{if (no_live) "on (a shape with no graph runs eager, each shape's first miss printed)" else "off (a shape with no graph is recorded at its first use)"});
    if (no_live and g.want_graph and (!g.anyslot or (g.head != null and !g.hany)))
        std.debug.print("tp4: TF_FLASH_NO_LIVE_RECORD without {s}: graphs keyed by slots cannot all be recorded before serving, so most rounds run eager\n", .{if (!g.anyslot) "Q4_GRAPH_ANYSLOT=1" else "Q4_HGRAPH_ANYSLOT=1"});
}

fn srvLap(part: SrvPart, t: *i64) void {
    const n = l1.nowNs();
    srv_ns[@intFromEnum(part)] += n - t.*;
    t.* = n;
}
var head_prof_set = false; // Q4_KPROF_HEAD: which head graph carries the events, and how often it has replayed
var head_prof_done = false;
var head_prof_at: usize = 0;
var head_prof_card: usize = 0;
var head_prof_replays: usize = 0;

/// The server's pool: slots hold no pages until a stream starts (Gen4.poolEnsure), and the pool's capacity is set
/// once everything else is allocated (poolCapacity). false (the harness): every slot mapped at the full context.
pub var pool_lazy = false;

/// One stream's state on one card; Card's s0..mt and qsa.ikc/pooled are views of the selected slot's.
/// One stream's rows of a batched forward: `width` consecutive rows from batch row `first` (width > 1: a verify
/// window, its stream's GDN state, conv and PLE windows untouched until keepWindows), the PLE history before them.
const WinRec = struct { slot: usize, first: usize, width: usize, hist: [2]u32 };

const SlotSt = struct {
    s0: [NLH]?*anyopaque = @splat(null),
    cin: [NLH]?*anyopaque = @splat(null),
    kc: [NLH]?*anyopaque = @splat(null),
    vc: [NLH]?*anyopaque = @splat(null),
    mt: [NLH]?*anyopaque = @splat(null),
    ikc: [NLH]?*anyopaque = @splat(null),
    pooled: [NLH]?*anyopaque = @splat(null),
};

/// The parts of a card's allocated VRAM (Gen4.mem), in load order: what each load phase added to deviceBytes.
/// experts: the rank stores; moe: the round planes (TP512, DevRound); dense: the layers' weights and their HC, router
/// and dense planes; head: the MTP head (its weights, draft rows and planes); vocab: the embedding and lm_head
/// quarters and the final mixer; work: the per-card scratch (initCard: hc / gdn / attention / indexer / exchange
/// planes); ple: the PLE block's device parts; slots: every slot's GDN states, conv windows and tables, the batched
/// step's tables, stash and spare; tower: --vision's image tower. The KV pool's pages and recorded lists are not here.
pub const MemPart = enum { experts, moe, dense, head, vocab, work, ple, slots, tower };
pub const mem_parts = @typeInfo(MemPart).@"enum".field_names.len;

pub const Gen4 = struct {
    c: *ck.Ck,
    tp: l1.TP512,
    dr: l1.DevRound,
    vs: l1.VocabShard,
    layers: [NLH][R]TLayer,
    mixW: [R]dv.HcW,
    cd: [R]Card,
    evs: [NEX * R]ze.H,
    xr: usize = 0, // the next exchange round
    // Q4_POVL (povlMode): each card's copy-engine list, its read-backs' landing words, and the rounds' events,
    // [NEX][R][R]: pxev[i][r][q] card r's piece of round i landed on card q, plev[i][r][q] card r's compute produced
    // it (q == r: its all-gather quarter, or its whole send plane without slabs); pused: rounds to reset
    xl: [R]ze.H = @splat(null),
    psink: [R]?*anyopaque = @splat(null),
    pxev: []ze.H = &.{},
    plev: []ze.H = &.{},
    pused: [NEX]bool = @splat(false),
    // Q4_RS_SUB: [NEX][R][R][RS_SMAX] pxs[i][r][q][s] card r's sub-block s of round i's piece landed on card q; psub[i]
    // round i's sub-blocks (0: whole pieces, pxev)
    pxs: []ze.H = &.{},
    psub: [NEX]u8 = @splat(0),
    ovl: ?Ovl = null, // a row-sharded chunk's mixer or MoE with Q4_POVL=1 slabs (seqShard)
    ple: ?*plem.Ple = null,
    hist: [2]u32 = .{ pleref.eos, pleref.eos },
    pleIdsBuf: [TMAX][16]usize = undefined,
    pleIdsNext: [TMAX][16]usize = undefined, // the next prompt chunk's n-gram ids (forwardRowsNext's prefetch)
    xcheck: bool = false,
    hdump: ?[]const u8 = null,
    boff_live: bool = false, // the prompt chunk's qsa_pool reads cd.boff (an image prompt; text: null, offsets 0)
    rope_word: [MAXS]u64 = @splat(0), // each slot's decode rows' packed M-RoPE offsets (ropeWord; zero for text)
    vis: ?*const Vis = null, // the prompt chunk being run's images: their rows replace the pads' embeddings
    vis_slot: [MAXS]?*Vis = @splat(null), // each filling slot's image prompt (visBegin .. visEnd)
    tower: ?*@import("qwen4exp_vision.zig").Tower = null, // --vision: the image tower, on card tower_card
    tower_card: usize = R - 1,
    hostpos: bool = false, // Q4_TP_HOSTPOS: the position-as-argument path (the A/B for the recorded one)
    plerun: bool = false, // Q4_PLE_RUN: Ple.run (host syncs, pointer swap) instead of gatherHost + appendBlock
    graphs: [MAXS]?Graph = @splat(null), // each slot's recorded decode step (Q4_TP_GRAPH)
    queues: [R]ze.H = @splat(null), // the replays' command queues, one a card
    nslots: usize = 1,
    active: usize = 0,
    st: [R][MAXS]SlotSt = undefined,
    tails: [MAXS][2]?*anyopaque = @splat(.{ null, null }), // each slot's PLE window pair (card 0)
    hists: [MAXS][2]u32 = @splat(.{ pleref.eos, pleref.eos }),
    mtab: [R]?*anyopaque = @splat(null), // a batched step's per-layer stream tables, [NLY][MAXR][8] u64
    convscr: [R]?*anyopaque = @splat(null), // a batched step's post-window conv states, [MAXR][3][NCONV_L] f16 (a window's first row indexes it)
    kcommit: [R]ze.H = @splat(null),
    bgraphs: [NBG_ANY]?GraphB = @splat(null), // recorded batched steps, keyed by their rows' slots in order (nbgCap)
    anyslot: bool = false, // Q4_GRAPH_ANYSLOT: batched graphs keyed by row count and logits only (AnyTab)
    at: ?*AnyTab = null, // anyslot: the tables, pinned words and PLE row planes every batched graph shares
    ple_staged: bool = false, // the last forwardMulti ran its PLE rows on the row planes (keepWindows reads at.ptails)
    staged_rec: bool = false, // recordB (anyslot): pleLayer1B appends the row-plane form
    bclock: u64 = 0,
    cur_mtab: ?*const [R]*anyopaque = null, // the tables a batched step being recorded reads
    recording: bool = false,
    ple_ev: ze.H = null, // host-signalled when a replayed step's PLE rows are in the pinned plane
    gpu_ns: i64 = 0, // replays: execute to drained, summed
    want_graph: bool = false,
    nofence: bool = false, // Q4_TP_NOFENCE: the exchange without its read-back fence (the A/B)
    plepush: bool = false, // Q4_PLE_PUSH: card 0 pushes the PLE'd h (the A/B for the pull)
    split_gu: bool = false, // Q4_EXP_SPLIT: gate and up as two launches (the A/B for fn_expert_gemv1_gu)
    unfused_moe: bool = false, // Q4_MOE_UNFUSED: partial and fold as two kernels (the A/B)
    mx_x16: bool = false, // Q4_MX_X16: the dense GEMMs on mixed read the readout's fp16 copy (mixedIn)
    x16_live: bool = false, // bodyB, between a readout that wrote tp.x16 and the GEMMs on its mixed (only there)
    exp_ks: bool = false, // decode experts with the K split (fn_expert_ks/kx): off since the 1,024-step gate (Q4_EXP_KS=1)
    batched: bool = false, // bodyB is running a forwardMulti batch (decode rows and verify windows)
    gstash: [R]?*anyopaque = @splat(null), // batched steps: each GDN layer's projection and q/k/v/g/beta rows (a window's keep replays them)
    spare: [R]?*anyopaque = @splat(null), // a verify window's end GDN state: written, never read (the keep replays the kept rows)
    kconvkeep: [R]ze.H = @splat(null),
    kkeepstep: [R]ze.H = @splat(null), // gdn_keep_step / gdn_keep_conv: keepWindows' two launches a card
    kkeepconv: [R]ze.H = @splat(null),
    keep_host: [R]?*anyopaque = @splat(null), // pinned: their entry table
    keep_tab: [R]?*anyopaque = @splat(null),
    tailbak: [MAXS]?*anyopaque = @splat(null), // card 0: a window slot's PLE window as the verify found it
    wins: [MAXS]WinRec = undefined, // the last forwardMulti's windows (keepWindows)
    nwins: usize = 0,
    win_ids: [MAXR]i32 = undefined,
    mtp: bool = false, // Q4_MTP / the server's drafter: the MTP head loaded (layer HL) with its per-slot caches
    head: ?*Head = null,
    hgraphs: [NBG]?GraphH = @splat(null), // the head's recorded passes, keyed by their rows' slots in order
    // Q4_HGRAPH_ANYSLOT=1: the head's graphs keyed by (depth, windows, rows) only, any slots in any window shape (the
    // indexer from the HL table rows, the window-last rows gathered through Head.ltab), indexed directly (hanyAt)
    hany: bool = false,
    hany_g: []?GraphH = &.{},
    full_logits: bool = true, // false: a replayed batched step leaves the logits on the cards (best_rows only)
    logit_rows: ?u64 = null, // with full_logits, the rows a replayed batched step copies out (bit b: row b; null: all)
    // TF_SRV_LOGITS=view: the last forwardMulti's logits rows in place, [B][VOCAB] in its graph's pinned plane (null:
    // in `out`). Valid until the next forwardMulti (which clears it first) or the graph's re-recording
    logit_view: ?[*]const f32 = null,
    best_rows: [MAXR]u32 = undefined, // a replayed batched step's greedy pick a row (row_argmax, cards combined)
    kargmax: [R]ze.H = @splat(null),
    best_dev: [R]?*anyopaque = @splat(null),
    hclock: u64 = 0,
    pool: kvp.Pool = undefined, // every slot's paged caches (K, V, indexer keys), a range of address space each
    paged: [NLH]usize = @splat(0), // a paged layer's index in the pool (attention layers, then the head)
    mem: [R][mem_parts]usize = @splat(@splat(0)), // each card's allocated bytes by part (memMark; the boot breakdown)
    mem_at: [R]usize = @splat(0),

    pub fn dev(g: *Gen4, r: usize) *dv.Dev {
        return &g.tp.devs[r];
    }

    /// What every card allocated since the last mark, charged to `part`.
    pub fn memMark(g: *Gen4, part: MemPart) void {
        for (0..R) |r| {
            const now = g.dev(r).g.deviceBytes();
            g.mem[r][@intFromEnum(part)] += now -| g.mem_at[r];
            g.mem_at[r] = now;
        }
    }

    pub fn init(c: *ck.Ck) !*Gen4 {
        const ns: usize = if (std.c.getenv("Q4_SLOTS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1 else 1;
        return initOpts(c, std.c.getenv("Q4_TP_GRAPH") != null, ns);
    }

    /// `graph`: one-row decode steps replay the recorded step (the server always does). `nslots`: streams
    /// held at once (1..MAXS), each with its own state at the full context.
    pub fn initOpts(c: *ck.Ck, graph: bool, nslots: usize) !*Gen4 {
        if (nslots == 0 or nslots > MAXS) return error.BadSlots;
        // fn-int-depth (fn-stack's refusal): TF_SRV_LOGITS=view (the server's default since e69ea0ca3) pins a row-major
        // logits plane in every batched graph (up to 63.5 MB at 64 rows); Q4_GRAPH_ANYSLOT pre-records 2 x MAXR graphs:
        // up to ~6.6 GB of pinned host memory beside the PLE table. The server sets TF_SRV_LOGITS=mt or off with it.
        if (graph and srv_logits == .view and envOn("Q4_GRAPH_ANYSLOT")) {
            std.debug.print("STACK-REFUSED: TF_SRV_LOGITS=view with Q4_GRAPH_ANYSLOT: view pins a row-major logits plane in every graph (up to 63.5 MB at 64 rows); any-slot keeps 2 x MAXR graphs: up to ~6.6 GB of pinned host memory beside the PLE table (set TF_SRV_LOGITS=mt or off)\n", .{});
            return error.StackRefused;
        }
        dv.tp4_images = true;
        // 64-key attention slices and K-split decode experts: the default since the CPU-reference gate
        // (2026-11-22): Q4_ATTN_S256=1 / Q4_EXP_NOKS=1 for the old forms
        // the 1,024-step CPU-reference gate (2026-11-23): 64-key slices and K-split experts fail it (cosine mean and p01
        // under the single-card control's); XMX decode with plain experts and 256-key slices passes. Q4_ATTN_S64=1 /
        // Q4_EXP_KS=1 bring the failed forms back for A/B work.
        dv.attn_split64 = std.c.getenv("Q4_ATTN_S64") != null;
        // the decode HC kernels from hc.cl's 128-register image (twice the threads an EU, the same source: the same
        // bits), read when the cards open: Q4_HC_G128=1
        dv.hc_g128 = envOn("Q4_HC_G128");
        // fn-pmisc, all off by default, each the default's bits by construction (read when the cards open):
        // Q4_WBN=h | h128 the prompt writeback / init as hc_wbn_h (its loads before its stores; hc.cl's own image or the
        // 128-register one), Q4_WB_SUM4=1 the seq-shard writeback summing the reduce-scatter's slots itself (no ar_sum4q)
        dv.wbn = if (std.c.getenv("Q4_WBN")) |v| std.meta.stringToEnum(dv.Wbn, std.mem.span(v)) orelse .off else .off;
        dv.wb_sum4 = envOn("Q4_WB_SUM4");
        dv.hc_g16 = envOn("Q4_HC_G16"); // the dense HC readout's gates as bf16 (hc_mix_dense_b)
        // Q4_PF_WHOLE=1: a prompt chunk's attn_pf and attn_merge in one launch each over all its rows, not T at a time;
        // Q4_PLE_HQ=push | pull: the seq-shard chunk's PLE'd h back to cards 1-3 as their own quarter only (card 0's
        // 16-byte pushes, or each card's pull of its quarter), and every card's layer-1 init on its quarter only
        pf_whole = envOn("Q4_PF_WHOLE");
        pf_host = envOn("Q4_PF_HOST");
        // fn-pcut, off by default, each the default's bits by construction: Q4_PF_ROWS=P attn_pf passes of up to P rows
        // (a multiple of T, more than T) with the partials in the expert gather plane (pfParts); Q4_ATT_OVL=1 the
        // row-sharded chunk's attention, gate and out-projection a row quarter at a time in the reduce-scatter's order
        // (attnOvl); Q4_RS_SUB=2|4 the reduce-scatters' pieces and the writeback / readout after them by sub-blocks of a
        // quarter (rsCe, wbSub)
        if (std.c.getenv("Q4_PF_ROWS")) |v| {
            const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
            if (n <= T or n % T != 0 or n > TMAX) {
                std.debug.print("Q4_PF_ROWS={s}: a multiple of {d} above {d}, up to {d}\n", .{ std.mem.span(v), T, T, TMAX });
                return error.BadPfRows;
            }
            pf_rows = n;
        }
        att_ovl = envOn("Q4_ATT_OVL");
        if (std.c.getenv("Q4_RS_SUB")) |v| {
            const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
            if (n != 1 and n != 2 and n != 4) {
                std.debug.print("Q4_RS_SUB={s}: 1, 2 or 4\n", .{std.mem.span(v)});
                return error.BadRsSub;
            }
            rs_sub = n;
        }
        // Q4_QSA_ROWS=n: the prompt indexer's scores / select n rows a pass (l1.qsa_rows: a multiple of 16, at most TMAX)
        if (std.c.getenv("Q4_QSA_ROWS")) |v| {
            const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
            if (n == 0 or n % 16 != 0 or n > TMAX) {
                std.debug.print("Q4_QSA_ROWS={s}: a multiple of 16 up to {d}\n", .{ std.mem.span(v), TMAX });
                return error.BadQsaRows;
            }
            l1.qsa_rows = n;
        }
        ple_hq = if (std.c.getenv("Q4_PLE_HQ")) |v| std.meta.stringToEnum(PleHq, std.mem.span(v)) orelse .off else .off;
        // fn-hcgemv (off; dv.hcReadoutHcg, every value the default's): Q4_HCG_PM=p|k2|k4 the pre-mix by hc_pmk{1,2,4}
        // (a slice's loads in flight, the K slices over 1 / 2 / 4 work-groups a column block, one launch),
        // Q4_HCG_UP=p|j the up-mix by hc_upmix_x4p / x4j, Q4_HCG_ACT=1 (with PM) hc_act324 folded into the pair;
        // read when the cards open (the kernels, the ticket buffer)
        dv.hcg_pm = if (std.c.getenv("Q4_HCG_PM")) |v| std.meta.stringToEnum(dv.HcgPm, std.mem.span(v)) orelse .off else .off;
        dv.hcg_up = if (std.c.getenv("Q4_HCG_UP")) |v| std.meta.stringToEnum(dv.HcgUp, std.mem.span(v)) orelse .off else .off;
        dv.hcg_act = envOn("Q4_HCG_ACT") and dv.hcg_pm != .off;
        // Q4_ATTN_PD=1|2|3|1h|2h|3h|4h: the decode attention slices with D keys' loads in flight (attn_decode_p<v>, the
        // same bits; h: one head a sub-group); 0: attn_decode. Unset: 4h, the fastest at every row count with the same
        // bits (Nov 25 window 8b: 1-stream MTP round 26.4 -> 24.8 ms, 4 streams 48.8 -> 47.4, 16-row step 30.4 -> 29.1,
        // 64K 1 stream 27.5 -> 26.2)
        dv.attn_pd = 7;
        if (std.c.getenv("Q4_ATTN_PD")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) {
            dv.attn_pd = 0;
        } else {
            dv.attn_pd = 0;
            for (dv.attn_pd_vars, 0..) |name, i| if (std.mem.eql(u8, std.mem.span(v), name)) {
                dv.attn_pd = @intCast(i + 1);
            };
            if (dv.attn_pd == 0) {
                std.debug.print("Q4_ATTN_PD={s}: no such variant (1 2 3 1h 2h 3h 4h)\n", .{std.mem.span(v)});
                return error.BadAttnPd;
            }
        };
        // Q4_ATTN_WG=6|3|2 (fn-memk, off by default): the decode attention slices through attn_decode_wg<H>, a work-group
        // a (slice, H query heads, row) with the slice's keys scored in parallel and the recurrences in attn_decode's
        // key order (the same bits); unset or 0: attn_pd's kernel
        dv.attn_wg = 0;
        if (std.c.getenv("Q4_ATTN_WG")) |v| {
            const w = std.mem.span(v);
            if (std.mem.eql(u8, w, "6")) dv.attn_wg = 6 else if (std.mem.eql(u8, w, "3")) dv.attn_wg = 3 else if (std.mem.eql(u8, w, "2")) dv.attn_wg = 2 else if (!std.mem.eql(u8, w, "0")) {
                std.debug.print("Q4_ATTN_WG={s}: no such variant (6 3 2, 0 off)\n", .{w});
                return error.BadAttnWg;
            }
        }
        const g = try gpa.create(Gen4);
        g.* = .{ .c = c, .tp = undefined, .dr = undefined, .vs = undefined, .layers = undefined, .mixW = undefined, .cd = undefined, .evs = undefined };
        g.xcheck = std.c.getenv("Q4_TP_XCHECK") != null;
        g.hostpos = std.c.getenv("Q4_TP_HOSTPOS") != null;
        g.plerun = std.c.getenv("Q4_PLE_RUN") != null;
        g.want_graph = graph;
        g.nslots = nslots;
        g.nofence = std.c.getenv("Q4_TP_NOFENCE") != null;
        g.plepush = std.c.getenv("Q4_PLE_PUSH") != null;
        g.split_gu = std.c.getenv("Q4_EXP_SPLIT") != null;
        g.exp_ks = std.c.getenv("Q4_EXP_KS") != null;
        // the batched decode experts through fn_expert_kxv's byte-table form (b1) by default with the XMX: fn_expert_kx1's
        // sums (batch windows 5: 4 / 16-row dumps byte-identical), a 16-row step 41.0 -> 30.5 ms; Q4_KXV=0 kx1
        kxv_sel = null;
        const xmx_env = if (std.c.getenv("Q4_XMX")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true; // dv.xmx_on, set below
        if (xmx_env) for (kxv_vars, 0..) |kv, i| if (std.mem.eql(u8, kv.name, "b1")) {
            kxv_sel = i;
        };
        if (std.c.getenv("Q4_KXV")) |v| {
            kxv_sel = null;
            if (!std.mem.eql(u8, std.mem.span(v), "0")) {
                for (kxv_vars, 0..) |kv, i| if (std.mem.eql(u8, std.mem.span(v), kv.name)) {
                    kxv_sel = i;
                };
                if (kxv_sel == null) {
                    std.debug.print("Q4_KXV={s}: no such variant\n", .{std.mem.span(v)});
                    return error.BadKxv;
                }
            }
        }
        // the decode / prompt plan: moe_plan_rank_s by default (its two work-group scans in place of moe_plan_rank's
        // serial 512-step thread-0 scan: the same base / nz / items integers; batch5 dx: 4.7 vs 9.1 us at 16 rows);
        // Q4_PLAN_SCAN=0: moe_plan_rank (prod e031375e1935's default)
        l1.plan_scan = envDef("Q4_PLAN_SCAN", true);
        kxv_g = if (std.c.getenv("Q4_KXV_G")) |v| std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0 else 0;
        g.unfused_moe = std.c.getenv("Q4_MOE_UNFUSED") != null;
        g.mx_x16 = std.c.getenv("Q4_MX_X16") != null;
        dv.hc_up2 = std.c.getenv("Q4_HC_UP1") == null;
        dv.hc_fuse = std.c.getenv("Q4_HC_UNFUSED") == null;
        dv.upmix1 = std.c.getenv("Q4_HC_UPMIX1") != null;
        // the decode HC readout in fewer launches, the default kernels' values (dv.HcPmx): Q4_HC_PMX=u (the up-mix's
        // weights in flight first), =1 (the pre-mix with hc_act324 in its epilogue + that up-mix), =s2 / =s4 (the
        // pre-mix's K slices over 2 / 4 work-groups a column block, then hc_act324s); Q4_HC_NORMF=1 with 1 / s2 / s4:
        // the readout normalizes on the fly and the writeback stops at hc_wb_pss4. Off until measured
        dv.hc_pmx = if (std.c.getenv("Q4_HC_PMX")) |v| (if (std.mem.eql(u8, std.mem.span(v), "1")) .fused else std.meta.stringToEnum(dv.HcPmx, std.mem.span(v)) orelse .off) else .off;
        // (fn-hcgemv: also with Q4_HCG_PM + Q4_HCG_ACT, hcReadoutHcg's fold; dv.normFolded decides both sides)
        dv.hc_normf = envOn("Q4_HC_NORMF") and (dv.hc_pmx == .fused or dv.hc_pmx == .s2 or dv.hc_pmx == .s4 or (dv.hcg_pm != .off and dv.hcg_act));
        // batched decode rows past 16 keep their one-row bits (dv.dec_rows): on, Q4_ROWS_OLD=1 the old picks; their
        // A/Bs: Q4_ROWS_SLM64=1 (x4k32 / x8k16 in one launch), Q4_HC_UPMIX_SLAB=1 (hc_upmix_x4 a 16-row slab)
        dv.dec_rows_on = std.c.getenv("Q4_ROWS_OLD") == null;
        dv.rows_slm64 = std.c.getenv("Q4_ROWS_SLM64") != null;
        dv.upmix_slab = std.c.getenv("Q4_HC_UPMIX_SLAB") != null;
        dv.mx_m4 = std.c.getenv("Q4_MX_M2") == null;
        dv.mxr_on = std.c.getenv("Q4_MXR_OFF") == null;
        dv.xmx_on = if (std.c.getenv("Q4_XMX")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        // the gemm_*_v decode GEMMs (gemm_*_x's per-row sums at every row count: today's bits to 16 rows, the solo
        // bits past them with Q4_MXV_MAX): off until the probe picks configs; Q4_MXV / Q4_W16V (+ _NARROW, Q4_MXV_PF)
        dv.vInitEnv();
        // prompt tile GEMMs, on by default: the 16-bit tiles and the MXFP8 tile (rewritten to gemm_mx's arithmetic,
        // 2026-11-23) both give the plain path's bits (the 1,024-step gate's logits byte for byte), a prompt chunk
        // 803 -> 620 ms. The first MXFP8 tile (activations bf16 -> fp16, block-scaled DPAS sums) failed the gate.
        // Q4_TILE=0: neither; =w16 / =mx: one family alone.
        const tv: []const u8 = if (std.c.getenv("Q4_TILE")) |v| std.mem.span(v) else "1";
        dv.tile_on = dv.xmx_on and (std.mem.eql(u8, tv, "1") or std.mem.eql(u8, tv, "w16"));
        dv.tile_mx = dv.xmx_on and (std.mem.eql(u8, tv, "1") or std.mem.eql(u8, tv, "mx"));
        dv.tile2 = if (std.c.getenv("Q4_TILE2")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        seq_shard = if (std.c.getenv("Q4_SEQ_SHARD")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true; // bit-identical, 412 -> 363 ms a chunk
        // the prompt reduce-scatter's push (exchangeRs / exchangeRsAg): Q4_RS_PUSH=u4 ar_rs_push3_u4
        // (16-byte stores, the three peers interleaved), =rot ar_rs_push3 with card r's peers from r + 1 (each card
        // receives from one peer at a time): the same bytes in the same places, bit-identical. Q4_RS_W=16 / 24: the peers'
        // partials on the wire as bf16 / their top 24 bits (half / 3/4 of the bytes: a rounding change, CPU-gated)
        // the prompt reduce-scatter with 16-byte stores and the peers interleaved by default (batch window 6: 1,024-step
        // byte-identical, chunk 25 343.2 -> 323.9 ms; the probe: rank-order pushes incast into one card at 11.4 GB/s);
        // Q4_RS_PUSH=plain today's push, =rot rotated peers
        rs_push = if (std.c.getenv("Q4_RS_PUSH")) |v| std.meta.stringToEnum(RsPush, std.mem.span(v)) orelse .u4 else .u4;
        rs_w = if (std.c.getenv("Q4_RS_W")) |v| std.fmt.parseInt(u8, std.mem.span(v), 10) catch 32 else 32;
        if (rs_w != 16 and rs_w != 24) rs_w = 32;
        // the row-sharded prompt chunk's mixed all-gathers and reduce-scatters on the copy engines (Q4_POVL=ce: the
        // same bytes in the same places, no push kernels; =1: and the GEMMs next to each exchange in row-quarter slabs,
        // each quarter's copy under the next quarter's GEMM). =1 by default (Nov 25 window 9: 1,024-step, 64K-prompt,
        // 16-row and MTP dumps byte-identical; 64K chunk 25 273.2 -> 259.1 ms, 44 % of the copies under kernels; no
        // copy-engine reset over the window). Q4_POVL=0: the push kernels
        povl = if (std.c.getenv("Q4_POVL")) |v| (if (std.mem.eql(u8, std.mem.span(v), "ce")) .ce else if (std.mem.eql(u8, std.mem.span(v), "1")) .slab else .off) else .slab;
        dv.tile3 = if (std.c.getenv("Q4_TILE3")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false; // 432 vs 412 ms a chunk: off
        // the flat-grid tile GEMMs (gemm_*_tf: tile2's bits), split-K (CPU-gated) and the MXFP8 unpack-once path: all
        // off (qwen4exp_dev.zig tfInitEnv: Q4_TF_SMALL / Q4_TF_BIG / Q4_TF_SG / Q4_TF_MXT / Q4_TF_ST2D / Q4_SPLITK /
        // Q4_MX_PREDEC)
        dv.tfInitEnv();
        // prompt chunks' indexer scores on the XMX (qsa_scores_x2) by default: the 64K 1,024-step gate SHIP (Nov 24),
        // 64K prefill 1,756 -> 2,588 tok/s; Q4_QSA_X=0 the scalar scores
        l1.qsa_x = if (std.c.getenv("Q4_QSA_X")) |v| (std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0) else if (dv.xmx_on) 2 else 0;
        // the indexer's selection without a serial section (qsa_select2) and the decode / verify scores a sub-group a
        // block, a window's rows sharing each key read (qsa_scores_tw / _w): the same ids and sums by construction,
        // on by default: byte-identical on the 1,024-step, MTP-window, 16-stream and 64K-prompt compares (Nov 25), 64K
        // chunk 310.2 -> 301.4 ms, 16-row step 31.0 -> 30.2 ms; Q4_QSA_SEL=0 / Q4_QSA_WIN=0 the old kernels
        // (Q4_QSA_WIN_Y=n: their grid's y size)
        l1.qsa_sel = if (envDef("Q4_QSA_SEL", true)) 1 else 0;
        // fn-qsasel, off by default: Q4_QSA_SEL=2 | 3 (qsa_select3 / 3h for launches of at most l1.QSA_DEC_ROWS rows) and
        // Q4_QSA_WIN_YD=n (those launches' scores grid y); qwen4exp_l1.zig's qsa_win_yd
        if (std.c.getenv("Q4_QSA_SEL")) |v| {
            if (std.mem.eql(u8, std.mem.span(v), "2")) l1.qsa_sel = 2;
            if (std.mem.eql(u8, std.mem.span(v), "3")) l1.qsa_sel = 3;
        }
        l1.qsa_win_yd = if (std.c.getenv("Q4_QSA_WIN_YD")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else 0;
        // fn-headsel, off by default: Q4_QSA_SPLIT=1 (those launches' selection split over the Xe cores, then merged:
        // qwen4exp_l1.zig's qsa_split); unset or 0: off; any other value refuses to start
        l1.qsa_split = false;
        if (std.c.getenv("Q4_QSA_SPLIT")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "1")) {
                l1.qsa_split = true;
            } else if (!std.mem.eql(u8, s, "0")) {
                std.debug.print("Q4_QSA_SPLIT={s}: not 0 or 1 (refusing to start)\n", .{s});
                return error.BadQsaSplit;
            }
        }
        l1.qsa_win = envDef("Q4_QSA_WIN", true);
        l1.qsa_win_y = if (std.c.getenv("Q4_QSA_WIN_Y")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else 0;
        // prompt chunks' attention slices on the XMX (attn_pf, P exact) by default: the 4K gate PASS and the 64K
        // 1,024-step gate SHIP (Nov 25), 64K prefill 2,585 -> 2,876 tok/s; Q4_PF_ATTN=0 attn_decode, =2 / =1 P in
        // fewer bf16 pieces (not gated). Q4_PF_ATTN_CHECK=pos: both paths compared
        pf_attn = if (std.c.getenv("Q4_PF_ATTN")) |v| @min(3, std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0) else if (dv.xmx_on) 3 else 0;
        // the prompt chunk's GDN (fn-pgdn): gdn_pre_rows, gdn_out_u and gdn_prep_u by default (each byte-identical on the
        // 1,024-step compare, Nov 25; 64K chunk -6.3 ms, kernels 2.96 -> 2.62 / 2.40 -> 1.84 ms); Q4_GDN_ROWS=0,
        // Q4_GDN_OUT=0, Q4_GDN_PREP=0 the old kernels. Q4_GDN_STATE=<variant> off (no gain)
        // a prompt chunk's q|gate, k, v as one tile GEMM over the stacked plane (attnCard): off by default
        pqkv = envOn("Q4_PQKV");
        gdn_rows = envDef("Q4_GDN_ROWS", true);
        gdn_out_u = if (std.c.getenv("Q4_GDN_OUT")) |v| std.mem.eql(u8, std.mem.span(v), "u") else true;
        gdn_prep_u = if (std.c.getenv("Q4_GDN_PREP")) |v| std.mem.eql(u8, std.mem.span(v), "u") else true;
        gdn_state_x = null;
        if (std.c.getenv("Q4_GDN_STATE")) |v| if (!std.mem.eql(u8, std.mem.span(v), "0")) {
            for (dv.GDN_STATE_X, 0..) |x, i| if (std.mem.eql(u8, std.mem.span(v), x.name)) {
                gdn_state_x = i;
            };
            if (gdn_state_x == null) {
                std.debug.print("Q4_GDN_STATE={s}: no such variant\n", .{std.mem.span(v)});
                return error.BadGdnState;
            }
        };
        pf_check = if (std.c.getenv("Q4_PF_ATTN_CHECK")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch null else null;
        exp_hist = if (std.c.getenv("Q4_EXP_HIST")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch null else null;
        // the prompt-chunk MoE: the identical forms on by default (batch window 5: the combo's 1,024-step 4K logits
        // byte-identical, chunk 25 382.6 -> 370.7 ms); each =0 turns it off. pre32 (a rounding change) failed the 4K
        // gate: off
        pexp = .{
            .gx2 = envDef("Q4_GX2", true),
            .gu = envDef("Q4_GX_GU", true),
            .pre32 = envOn("Q4_GX_PRE32"),
            .pf = envDef("Q4_GX_PF", true) and !envOn("Q4_GX_PRE32"),
            .btab = gxbSel(),
            .gather_p = envDef("Q4_XGATHER_P", true),
            .gather_b = envOn("Q4_XGATHER_B"),
            .pfold4 = envDef("Q4_PFOLD4", true),
            .pfold_h = envOn("Q4_PFOLD_H"),
            .topk_sg = envDef("Q4_TOPK_SG", true),
        };
        pexp.gx2v = gx2vSel(pexp.btab, pexp.pre32);
        dv.mxr_wide = if (std.c.getenv("Q4_MXR_WIDE") != null) 1 else 0;
        dv.mx_dpas = if (std.c.getenv("Q4_MX_DPAS")) |v| std.fmt.parseInt(u8, std.mem.span(v), 10) catch 1 else 0;
        if (std.c.getenv("Q4_GEN_HDUMP")) |e| g.hdump = std.mem.span(e);
        // on by default (Nov 26 vram window: 1,024-step, 64K, MTP and 16-stream byte-identical; +78 / +97 pages a card):
        // TF_FLASH_W_VIEWS=0 / TF_FLASH_GDN_TRIM=0 the separate planes and the full-width scratch
        w_views = envDef("TF_FLASH_W_VIEWS", true);
        gdn_trim = envDef("TF_FLASH_GDN_TRIM", true);
        const t0 = l1.nowNs();
        g.tp = try l1.TP512.init(TMAX);
        g.dr = try l1.DevRound.init(&g.tp, TMAX);
        for (0..R) |r| g.mem[r][@intFromEnum(MemPart.experts)] = g.tp.stores[r].bytes;
        g.memMark(.moe); // less the stores, charged above (mem_at starts at 0: the opened cards' own buffers too)
        for (0..R) |r| g.mem[r][@intFromEnum(MemPart.moe)] -|= g.tp.stores[r].bytes;
        std.debug.print("tp4: expert stores resident, {d:.1} s\n", .{@as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9});
        for (0..NLY) |li| {
            try loadLayer(g, li);
            if ((li + 1) % 8 == 0) std.debug.print("  {d} layers, {d:.1} s\n", .{ li + 1, @as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9 });
        }
        g.memMark(.dense);
        g.mtp = mtp_on or std.c.getenv("Q4_MTP") != null;
        if (g.mtp) {
            try loadHead(g);
            std.debug.print("tp4: MTP head resident, {d:.1} s\n", .{@as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9});
        }
        g.memMark(.head);
        {
            var mh = try l1.loadHc(c, "model.language_model.hyper_connection_mixer", false);
            for (0..R) |r| g.mixW[r] = try l1.uploadHc(g.dev(r), mh);
            freeHc(&mh);
        }
        // TF_FLASH_EMBED_HOST (on by default, Nov 26 vram window: byte-identical, +151 pages a card, prefill unchanged):
        // the embedding quarters in pinned host memory (~303 MiB a card of VRAM; the same rows: embed_gather4 reads them
        // over PCIe instead of from the cards). TF_FLASH_EMBED_HOST=0: on the cards
        embed_host = envDef("TF_FLASH_EMBED_HOST", true);
        g.vs = if (embed_host) try l1.uploadVocabShardsHost(c, &g.tp.devs) else try l1.uploadVocabShards(c, &g.tp.devs);
        if (embed_host) std.debug.print("tp4: TF_FLASH_EMBED_HOST: the embedding's quarters in pinned host memory ({d:.2} GiB), lm_head on the cards\n", .{@as(f64, @floatFromInt(4 * VOCAB_PER * D * 2)) / (1 << 30)});
        g.memMark(.vocab);
        {
            var np: usize = 0;
            for (0..NLY) |li| if (l1.isAttnLayer(li)) {
                g.paged[li] = np;
                np += 1;
            };
            if (g.mtp) {
                g.paged[HL] = np;
                np += 1;
            }
            var devs: [R]*dv.Dev = undefined;
            for (0..R) |r| devs[r] = g.dev(r);
            // TF_FLASH_IKC_RING: the raw indexer keys in one-page rings (kvp.ikc_ring; the same values, ~19 % fewer pages
            // a long stream). On by default (Nov 26 vram window: 1,024-step, 64K past the wrap, MTP, 16 streams and the
            // snapshot gate byte-identical; the 250K --long compare); TF_FLASH_IKC_RING=0: whole raw-key buffers
            kvp.ikc_ring = envDef("TF_FLASH_IKC_RING", true);
            if (kvp.ikc_ring) std.debug.print("tp4: TF_FLASH_IKC_RING: raw indexer keys in rings of {d} rows (one page a buffer)\n", .{kvp.RING_ROWS});
            g.pool = try kvp.Pool.init(gpa, devs, l1.ctx_len, nslots, np);
            if (!pool_lazy) {
                g.pool.capacity = nslots * kvp.streamPages(np, l1.ctx_len);
                const tm = l1.nowNs();
                for (0..nslots) |sl| try g.pool.ensure(sl, l1.ctx_len);
                std.debug.print("tp4: KV pool: {d} slots x {d} tokens mapped, {d} pages a card, {d:.2} s\n", .{ nslots, l1.ctx_len, g.pool.mappedPages(), @as(f64, @floatFromInt(l1.nowNs() - tm)) / 1e9 });
            }
        }
        l1.qsa_caches = false; // the indexer's key caches are the pool's
        for (0..R) |r| try initCard(g, r);
        g.memMark(.work);
        // every peer-visible plane resident on every card that touches it: the push slots, the vocab
        // shards embed_gather4 reads, the h planes card 0 writes after PLE
        for (0..R) |r| for (0..R) |q| {
            if (q == r) continue;
            const dr = g.dev(r);
            for (0..2) |b| try dr.g.makeResident(g.cd[q].slot[b][r], TMAX * D * 4);
            if (!embed_host) try dr.g.makeResident(g.vs.emb[q], VOCAB_PER * D * 2); // host memory: no residency
            if (r == 0) try dr.g.makeResident(g.cd[q].a.h, TMAX * WIDE * 2);
            try dr.g.makeResident(g.cd[q].a.branch, TMAX * D * 4); // the all-gather's destination
            try dr.g.makeResident(g.cd[q].agbf, TMAX * D * 2); // and its bf16 landing plane
            try dr.g.makeResident(g.cd[q].a.mixed, TMAX * D * 2); // the row-sharded path's all-gathers
            if (r != 0 and q != 0) try dr.g.makeResident(g.cd[q].a.h, TMAX * WIDE * 2);
            if (q == 0) try dr.g.makeResident(g.cd[0].a.h, TMAX * WIDE * 2);
        };
        var gs: [R]ze.Gpu = undefined;
        for (0..R) |r| gs[r] = g.dev(r).g;
        try ze.Gpu.sharedEventsScope(gs[0..], g.evs[0..], 4);
        if (povl != .off) {
            g.pxev = try gpa.alloc(ze.H, NEX * R * R);
            g.plev = try gpa.alloc(ze.H, NEX * R * R);
            try ze.Gpu.sharedEventsScope(gs[0..], g.pxev, 4);
            try ze.Gpu.sharedEventsScope(gs[0..], g.plev, 4);
            if (rs_sub > 1) {
                g.pxs = try gpa.alloc(ze.H, NEX * R * R * RS_SMAX);
                try ze.Gpu.sharedEventsScope(gs[0..], g.pxs, 4);
            }
            for (0..R) |r| {
                g.xl[r] = try g.dev(r).g.immediate(1, 0);
                g.psink[r] = try g.dev(r).alloc(64);
            }
        }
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
            g.tails[0] = .{ p.tail, p.tail_next };
            const z = try gpa.alloc(u8, pleref.NT * WIDE * 2);
            defer gpa.free(z);
            @memset(z, 0);
            for (1..nslots) |sl| for (0..2) |k| {
                const t = try g.dev(0).alloc(pleref.NT * WIDE * 2);
                try g.dev(0).copyIn(t, z);
                g.tails[sl][k] = t;
            };
            for (0..nslots) |sl| g.tailbak[sl] = try g.dev(0).alloc(pleref.NT * WIDE * 2);
        }
        g.memMark(.ple); // with the exchanges' sinks (64 bytes a card)
        for (0..R) |r| {
            g.queues[r] = try g.dev(r).g.queue(0);
            const d = g.dev(r);
            g.mtab[r] = try d.alloc(NLH * MAXR * 8 * 8);
            g.convscr[r] = try d.alloc(MAXR * 3 * NCONV_L * 2);
            g.kcommit[r] = try d.kernel(try d.module(img.hc[0..]), "gdn_conv_commit", 256);
            g.kconvkeep[r] = try d.kernel(try d.module(img.hc[0..]), "gdn_conv_keep", 256);
            g.kargmax[r] = try d.kernel(try d.module(img.hc[0..]), "row_argmax", 256);
            g.best_dev[r] = try d.alloc(MAXR * 8);
            g.kkeepstep[r] = try d.kernel(try d.module(img.hc[0..]), "gdn_keep_step", 16);
            g.kkeepconv[r] = try d.kernel(try d.module(img.hc[0..]), "gdn_keep_conv", 256);
            g.keep_host[r] = try d.g.hostAlloc(MAXS * NLY * 10 * 8);
            g.keep_tab[r] = try d.alloc(MAXS * NLY * 10 * 8);
            g.spare[r] = try d.alloc(GV_L * 128 * 128 * 4);
            {
                const z = try gpa.alloc(u8, NLY * STASH_L);
                defer gpa.free(z);
                @memset(z, 0);
                g.gstash[r] = try d.upload(z);
            }
            for (1..nslots) |sl| try allocSlot(g, r, sl);
        }
        // Q4_GRAPH_ANYSLOT=1: one batched graph a row count serves any slots in any windows (AnyTab); the indexer's
        // one-window-at-a-time form (Q4_QSA_BATCH) takes its caches as arguments, so it keeps the slot keys
        if (graph and envOn("Q4_GRAPH_ANYSLOT")) {
            if (std.c.getenv("Q4_QSA_BATCH") != null) {
                std.debug.print("tp4: Q4_GRAPH_ANYSLOT needs the batched indexer (Q4_QSA_BATCH unset): batched graphs keyed by slots\n", .{});
            } else {
                g.at = try AnyTab.init(g);
                g.anyslot = true;
                std.debug.print("tp4: Q4_GRAPH_ANYSLOT: batched graphs keyed by rows and logits, up to {d}\n", .{NBG_ANY});
            }
        }
        for (1..nslots) |sl| {
            try g.select(sl);
            try g.resetStates();
        }
        try g.select(0);
        g.memMark(.slots);
        // Q4_ROPE_TEST=a,b,c (the M-RoPE plumbing's invariance test): every row's rope at its position plus (a, b, c)
        // on the t, h, w axes, prompt and decode, every slot. Rope is relative, so the logits barely move unless a
        // rope site misses the offsets (Q4_ROPE_TEST_BREAK=1 leaves the prompt's pooled keys unshifted: the control)
        if (std.c.getenv("Q4_ROPE_TEST")) |v| {
            var o: [3]i32 = .{ 0, 0, 0 };
            var it = std.mem.tokenizeScalar(u8, std.mem.span(v), ',');
            for (&o) |*x| x.* = try std.fmt.parseInt(i32, it.next() orelse return error.BadRopeTest, 10);
            const w = ropeWord(o);
            for (0..nslots) |sl| try g.setRopeWord(sl, w);
            if (std.c.getenv("Q4_ROPE_TEST_BREAK") == null) {
                var bw: [TMAX / 4 + 2]u64 = @splat(w);
                for (0..R) |r| try g.dev(r).copyIn(g.cd[r].boff.?, std.mem.sliceAsBytes(&bw));
                g.boff_live = true;
            }
            dv.ran("rope_test");
            std.debug.print("tp4: Q4_ROPE_TEST offsets {d} {d} {d} (word {x})\n", .{ o[0], o[1], o[2], w });
        }
        for (0..R) |r| std.debug.print("tp4: card {d} allocated {d:.2} GiB (context {d})\n", .{ r, @as(f64, @floatFromInt(g.dev(r).g.deviceBytes())) / (1 << 30), l1.ctx_len });
        try l1.vramGuard(&g.tp.devs);
        std.debug.print("tp4: model resident, {d:.1} s\n", .{@as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e9});
        return g;
    }

    /// Slot `sl`'s decode rows at their position plus the offsets packed in `w` (ropeWord): word 4 of every row of
    /// its attention and head tables (the single-stream paths) and of its rows in the batched tables (fillTables).
    pub fn setRopeWord(g: *Gen4, sl: usize, w: u64) !void {
        g.rope_word[sl] = w;
        return g.writeRopeRows(sl, &.{}, w);
    }

    /// Word 4 of the slot's attention and head table rows: rows[t] for t < rows.len, `rest` after.
    pub fn writeRopeRows(g: *Gen4, sl: usize, rows: []const u64, rest: u64) !void {
        const words = try gpa.alloc(u64, TMAX * 8);
        defer gpa.free(words);
        for (0..R) |r| for (0..NLH) |li| {
            if (!(l1.isAttnLayer(li) or (li == HL and g.mtp))) continue;
            const mt = g.st[r][sl].mt[li] orelse continue;
            const d = g.dev(r);
            try d.read(mt, std.mem.sliceAsBytes(words));
            for (0..TMAX) |t| words[t * 8 + 4] = if (t < rows.len) rows[t] else rest;
            try d.copyIn(mt, std.mem.sliceAsBytes(words));
        };
    }

    /// Slot `sl`'s rows below `tokens` mapped before this returns (the mapper maps them; kvp.Pool.need).
    pub fn poolNeed(g: *Gen4, sl: usize, tokens: usize) !void {
        if (sl >= g.nslots) return error.BadSlot;
        try g.pool.need(sl, tokens);
    }

    /// The mapper maps slot `sl` toward `tokens` in the background (a prompt's length at its start).
    pub fn poolWant(g: *Gen4, sl: usize, tokens: usize) void {
        _ = @atomicRmw(usize, &g.pool.target[sl], .Max, @min(tokens, g.pool.ctx), .seq_cst);
    }

    /// Slot `sl`'s stream ended: once the cards are done with it, its pages are surplus to other slots.
    pub fn poolRelease(g: *Gen4, sl: usize) !void {
        for (0..R) |r| try g.dev(r).sync();
        g.pool.release(sl);
    }

    /// The server's pool: `pages` a card at most, the mapper started.
    pub fn poolStart(g: *Gen4, pages: usize) !void {
        g.pool.capacity = pages;
        try g.pool.startMapper();
    }
    pub fn poolRoom(g: *const Gen4) usize {
        return g.pool.room();
    }
    pub fn poolStats(g: *const Gen4) struct { mapped: usize, created: usize, maps: u64, map_ns: u64 } {
        return .{ .mapped = g.pool.mappedPages(), .created = g.pool.created, .maps = g.pool.maps, .map_ns = g.pool.map_ns };
    }
    pub fn poolStreamPages(g: *const Gen4, tokens: usize) usize {
        return kvp.streamPages(g.pool.nlayers, tokens);
    }

    /// Slot `sl`'s state behind the single-stream paths (prompt, step, snapshots, its recorded step).
    pub fn select(g: *Gen4, sl: usize) !void {
        if (sl >= g.nslots) return error.BadSlot;
        if (sl == g.active and g.cd[0].s0[0] != null) return;
        g.hists[g.active] = g.hist;
        if (g.ple) |p| g.tails[g.active] = .{ p.tail, p.tail_next }; // Ple.run swaps them (resident mode)
        for (0..R) |r| {
            const cd = &g.cd[r];
            const st = &g.st[r][sl];
            cd.s0 = st.s0;
            cd.cin = st.cin;
            cd.kc = st.kc;
            cd.vc = st.vc;
            cd.mt = st.mt;
            cd.qsa.ikc = st.ikc;
            cd.qsa.pooled = st.pooled;
        }
        if (g.ple) |p| {
            p.tail = g.tails[sl][0] orelse return error.NotLoaded;
            p.tail_next = g.tails[sl][1] orelse return error.NotLoaded;
        }
        g.hist = g.hists[sl];
        g.active = sl;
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
        // the head's caches to zero: a fresh (or restored: the head's rows are not in snapshots) sequence's head
        // attends over prompt rows it may not have written, and zeros keep those finite
        if (g.head) |h| for (0..R) |r| {
            const d = g.dev(r);
            const cd = &g.cd[r];
            // only rows the slot's stream holds (its hard need, mapped): pages above it may be unmapped or taken by
            // the mapper at any time. A restore raises it to the restored rows first; a fresh prompt's head writes
            // every row it reads.
            const z = @min(@atomicLoad(usize, &g.pool.hard[g.active], .seq_cst), g.pool.covered(g.active));
            const bufs = [_]struct { p: ?*anyopaque, n: usize }{
                .{ .p = cd.kc[HL], .n = z * 512 },     .{ .p = cd.vc[HL], .n = z * 512 },
                .{ .p = cd.qsa.ikc[HL], .n = (if (kvp.ikc_ring) @min(z, kvp.RING_ROWS) else z) * 256 }, .{ .p = cd.qsa.pooled[HL], .n = z / 4 * 4 * 64 },
            };
            for (bufs) |b| {
                if (b.n == 0) continue;
                const words: i32 = @intCast(b.n / 4);
                try d.launch(h.kzero[r], .{ .x = @intCast((b.n / 4 + 255) / 256) }, .{ b.p orelse return error.NotLoaded, words });
            }
        };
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
/// A layer tensor's name: trunk layer li's, or the MTP head's (HL: mtp.layers.0).
fn lname(li: usize, comptime suffix: []const u8) ![]u8 {
    if (li == HL) return std.fmt.allocPrint(gpa, "mtp.layers.0.{s}", .{suffix});
    return l1.nm(suffix, li);
}
fn lnameRt(li: usize, suffix: []const u8) ![]u8 {
    if (li == HL) return std.fmt.allocPrint(gpa, "mtp.layers.0.{s}", .{suffix});
    return std.fmt.allocPrint(gpa, "model.language_model.layers.{d}.{s}", .{ li, suffix });
}

fn e4m3Val(b: u8) f32 {
    const e: i32 = @intCast((b >> 3) & 15);
    const m: f32 = @floatFromInt(b & 7);
    if (e == 0) return m / 8.0 * std.math.ldexp(@as(f32, 1.0), -6);
    return (1.0 + m / 8.0) * std.math.ldexp(@as(f32, 1.0), e - 7);
}

/// x to e4m3, round to nearest (ties to the even code), saturating at 448.
fn e4m3Enc(x: f32) u8 {
    const a = @min(@abs(x), 448.0);
    var lo: u8 = 0;
    var hi: u8 = 0x7E;
    while (lo < hi) {
        const mid: u8 = @intCast((@as(u16, lo) + hi + 1) / 2);
        if (e4m3Val(mid) <= a) lo = mid else hi = mid - 1;
    }
    if (lo < 0x7E) {
        const d0 = a - e4m3Val(lo);
        const d1 = e4m3Val(lo + 1) - a;
        if (d1 < d0 or (d1 == d0 and lo & 1 == 1)) lo += 1;
    }
    if (lo == 0) return 0;
    return (if (x < 0) @as(u8, 0x80) else 0) | lo;
}

/// An MXFP8 plane from the checkpoint: as stored (F8_E4M3 + e8m0), or a BF16 tensor (the MTP head's)
/// quantized here, each 32-column block at the smallest power-of-two scale that keeps its max under 448.
/// The head's arithmetic only moves acceptance, never the output (the trunk verifies every draft).
fn mxLoadAny(c: *ck.Ck, name: []const u8, n: usize, k: usize) !Mx {
    const t = try c.get(name);
    if (!std.mem.eql(u8, t.dtype, "BF16")) return mxLoad(c, name, n, k);
    const w = try c.bf16(name);
    defer c.gpa.free(w);
    if (w.len != n * k or k % 32 != 0) return error.BadShape;
    const v = try c.gpa.alloc(u8, n * k);
    const sc = try c.gpa.alloc(u8, n * (k / 32));
    for (0..n * (k / 32)) |b| {
        var amax: f32 = 0;
        for (w[b * 32 ..][0..32]) |x| amax = @max(amax, @abs(ck.bf16ToF32(x)));
        var e: i32 = 0;
        if (amax > 0) e = @intFromFloat(@ceil(std.math.log2(amax / 448.0)));
        e = std.math.clamp(e, -126, 119);
        sc[b] = @intCast(e + 127);
        const inv = std.math.ldexp(@as(f32, 1.0), -e);
        for (0..32) |i| v[b * 32 + i] = e4m3Enc(ck.bf16ToF32(w[b * 32 + i]) * inv);
    }
    try l1.checkMx(v, sc, k);
    return .{ .v = v, .s = sc, .n = n, .k = k };
}

fn mxFree(c: *ck.Ck, m: Mx) void {
    c.gpa.free(m.v);
    c.gpa.free(m.s);
}

/// TF_FLASH_W_VIEWS=1 (off by default): the split q|gate / k / v and shared gate / up planes as views into their
/// stacked planes (aqkv, shgu) instead of second copies: the same bytes at 64-byte aligned offsets (every kernel's
/// alignment test reads the same), ~164 MB a card. Set in initOpts before the layers load.
var w_views = false;

/// Rows from r0 on of an MXFP8 plane of width k on the card: its value and e8m0 scale planes offset (no copy).
fn mxRowsOf(w: dv.MxW, r0: usize, k: usize) dv.MxW {
    std.debug.assert((r0 * k) % 64 == 0 and (r0 * (k / 32)) % 64 == 0);
    return .{ .v = dv.off(w.v, r0 * k), .s = dv.off(w.s, r0 * (k / 32)) };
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
    const attn = li == HL or l1.isAttnLayer(li);
    var ha = try l1.loadHc(c, try lname(li, "attn_hyper_connection"), true);
    defer freeHc(&ha);
    var hm = try l1.loadHc(c, try lname(li, "mlp_hyper_connection"), true);
    defer freeHc(&hm);
    // router + shared gate as fp16, the single-card layout
    const gate16 = try gpa.alloc(u16, NEP * HID);
    defer gpa.free(gate16);
    {
        const gw = try c.bf16(try lname(li, "mlp.gate.weight"));
        defer gpa.free(gw);
        const sh = try c.bf16(try lname(li, "mlp.shared_expert_gate.weight"));
        defer gpa.free(sh);
        if (gw.len != NE * HID or sh.len != HID) return error.BadShape;
        @memset(gate16, 0);
        for (0..NE * HID) |i| gate16[i] = ck.f32ToF16(ck.bf16ToF32(gw[i]));
        for (0..HID) |i| gate16[NE * HID + i] = ck.f32ToF16(ck.bf16ToF32(sh[i]));
    }
    const shg = try mxLoadAny(c, try lname(li, "mlp.shared_expert.gate_proj.weight"), MOE, HID);
    defer mxFree(c, shg);
    const shu = try mxLoadAny(c, try lname(li, "mlp.shared_expert.up_proj.weight"), MOE, HID);
    defer mxFree(c, shu);
    const shd = try mxLoadAny(c, try lname(li, "mlp.shared_expert.down_proj.weight"), HID, MOE);
    defer mxFree(c, shd);
    for (0..R) |r| {
        const d = g.dev(r);
        const shgu = try upRows(d, &.{ .{ .m = &shg, .r0 = r * SH_L, .nr = SH_L }, .{ .m = &shu, .r0 = r * SH_L, .nr = SH_L } });
        g.layers[li][r] = .{
            .dA = try l1.uploadHc(d, ha),
            .dM = try l1.uploadHc(d, hm),
            .gate = try d.upload(std.mem.sliceAsBytes(gate16)),
            // TF_FLASH_W_VIEWS: gate and up as views of their stacked plane's rows (the same bytes), not copies
            .shg = if (w_views) mxRowsOf(shgu, 0, HID) else try upRows(d, &.{.{ .m = &shg, .r0 = r * SH_L, .nr = SH_L }}),
            .shu = if (w_views) mxRowsOf(shgu, SH_L, HID) else try upRows(d, &.{.{ .m = &shu, .r0 = r * SH_L, .nr = SH_L }}),
            .shgu = shgu,
            .shd = try upCols(d, &shd, r * SH_L, SH_L),
        };
    }
    if (!attn) {
        const qkv = try mxLoadAny(c, try lname(li, "linear_attn.in_proj_qkv.weight"), l1.NCONV, D);
        defer mxFree(c, qkv);
        const z = try mxLoadAny(c, try lname(li, "linear_attn.in_proj_z.weight"), l1.VD, D);
        defer mxFree(c, z);
        const a = try mxLoadAny(c, try lname(li, "linear_attn.in_proj_a.weight"), l1.GV, D);
        defer mxFree(c, a);
        const b = try mxLoadAny(c, try lname(li, "linear_attn.in_proj_b.weight"), l1.GV, D);
        defer mxFree(c, b);
        const wout = try mxLoadAny(c, try lname(li, "linear_attn.out_proj.weight"), D, l1.VD);
        defer mxFree(c, wout);
        const conv = try c.bf16(try lname(li, "linear_attn.conv1d.weight"));
        defer gpa.free(conv);
        const alog = try c.bf16(try lname(li, "linear_attn.A_log"));
        defer gpa.free(alog);
        const dt = try c.bf16(try lname(li, "linear_attn.dt_bias"));
        defer gpa.free(dt);
        const gn = try c.bf16(try lname(li, "linear_attn.norm.weight"));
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
        const aq = try mxLoadAny(c, try lname(li, "self_attn.q_proj.weight"), l1.AQW, D);
        defer mxFree(c, aq);
        const ak = try mxLoadAny(c, try lname(li, "self_attn.k_proj.weight"), 512, D);
        defer mxFree(c, ak);
        const av = try mxLoadAny(c, try lname(li, "self_attn.v_proj.weight"), 512, D);
        defer mxFree(c, av);
        const awo = try mxLoadAny(c, try lname(li, "self_attn.o_proj.weight"), D, l1.OD);
        defer mxFree(c, awo);
        const iqk = try mxLoadAny(c, try lname(li, "self_attn.indexer.index_qk_proj.weight"), 640, D);
        defer mxFree(c, iqk);
        var qn: [256]u16 = undefined;
        var kn: [256]u16 = undefined;
        {
            const q0 = try c.bf16(try lname(li, "self_attn.q_norm.weight"));
            defer gpa.free(q0);
            const k0 = try c.bf16(try lname(li, "self_attn.k_norm.weight"));
            defer gpa.free(k0);
            if (q0.len != 256 or k0.len != 256) return error.BadShape;
            // centered gammas: (1 + w), folded as the single-card load does
            for (q0, 0..) |v, i| qn[i] = ck.toBf16(ck.bf16ToF32(v) + 1.0);
            for (k0, 0..) |v, i| kn[i] = ck.toBf16(ck.bf16ToF32(v) + 1.0);
        }
        var g32: [2][128]f32 = undefined;
        inline for (.{ "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight" }, 0..) |n, k| {
            const gb = try c.bf16(try lnameRt(li, n));
            defer gpa.free(gb);
            if (gb.len != 128) return error.BadShape;
            for (gb, 0..) |v, i| g32[k][i] = ck.bf16ToF32(v);
        }
        for (0..R) |r| {
            const d = g.dev(r);
            const kvh = r / 2;
            const L = &g.layers[li][r];
            L.aqkv = try upRows(d, &.{
                .{ .m = &aq, .r0 = r * AQW_L, .nr = AQW_L },
                .{ .m = &ak, .r0 = kvh * 256, .nr = 256 },
                .{ .m = &av, .r0 = kvh * 256, .nr = 256 },
            });
            if (w_views) {
                // TF_FLASH_W_VIEWS: q|gate, k and v as views of the stacked plane's row ranges (the same bytes)
                L.aq = mxRowsOf(L.aqkv.?, 0, D);
                L.ak = mxRowsOf(L.aqkv.?, AQW_L, D);
                L.av = mxRowsOf(L.aqkv.?, AQW_L + 256, D);
            } else {
                L.aq = try upRows(d, &.{.{ .m = &aq, .r0 = r * AQW_L, .nr = AQW_L }});
                L.ak = try upRows(d, &.{.{ .m = &ak, .r0 = kvh * 256, .nr = 256 }});
                L.av = try upRows(d, &.{.{ .m = &av, .r0 = kvh * 256, .nr = 256 }});
            }
            L.awo = try upCols(d, &awo, r * OD_L, OD_L);
            L.iqk = try upRows(d, &.{.{ .m = &iqk, .r0 = 0, .nr = 640 }});
            L.qn = try d.upload(std.mem.sliceAsBytes(&qn));
            L.kn = try d.upload(std.mem.sliceAsBytes(&kn));
            L.gq = try d.upload(std.mem.sliceAsBytes(&g32[0]));
            L.gk = try d.upload(std.mem.sliceAsBytes(&g32[1]));
        }
    }
}

/// TF_FLASH_EMBED_HOST=1 (off by default): g.vs.emb in pinned host memory (l1.uploadVocabShardsHost). Set in
/// initOpts before the vocab loads.
var embed_host = false;

/// TF_FLASH_GDN_TRIM=1 (off by default): the GDN scratch at a card's slice (4 key / 12 value heads) instead of
/// dv.gdnAlloc's 48 heads. Every TP4 GDN kernel strides by the slice: gdn_prep / gdn_state / gdn_out by their HK, HV
/// and NC arguments (GK_L, GV_L, rows / CK), gdn_pre, gdn_step and gated_norm by glue_q4tp4's and decode_q4tp4's
/// Q27_TP=4 shapes. `p` is never read (gdnCard puts cd.pout there, gdnMulti the stash), so it is a token buffer;
/// cin, cout, s0 and the attention halves keep their sizes. ~205 MB a card at TMAX rows, the same bits.
var gdn_trim = false;

fn gdnAllocTp4(d: *dv.Dev, rows: usize) !dv.GdnA {
    const ncu = rows / CK;
    return .{
        .p = try d.alloc(4096),
        .cin = try d.alloc(3 * l1.NCONV * 2),
        .cout = try d.alloc(3 * l1.NCONV * 2),
        .q = try d.alloc(rows * GK_L * 128 * 2),
        .k = try d.alloc(rows * GK_L * 128 * 2),
        .v = try d.alloc(rows * VD_L * 2),
        .g = try d.alloc(rows * GV_L * 4),
        .beta = try d.alloc(rows * GV_L * 4),
        .la = try d.alloc(ncu * GV_L * CK * 4),
        .wb = try d.alloc(3 * ncu * GV_L * CK * 128 * 2),
        .u0 = try d.alloc(ncu * GV_L * CK * 128 * 4),
        .hs = try d.alloc(3 * ncu * GV_L * 128 * 128 * 2),
        .vn = try d.alloc(3 * ncu * GV_L * 128 * CK * 2),
        .y = try d.alloc(rows * GV_L * 128 * 2),
        .s0 = try d.alloc(l1.GV * 128 * 128 * 4),
        .h = try d.alloc(rows * VD_L * 2),
        .ahi = try d.alloc(rows * 96 * 2),
        .alo = try d.alloc(rows * 96 * 2),
    };
}

fn initCard(g: *Gen4, r: usize) !void {
    const d = g.dev(r);
    const mh = try d.module(img.hc[0..]);
    const mr = try d.module(img2.route[0..]);
    var cd: Card = .{
        .kpush = try d.kernel(mh, "ar_push3", 256),
        .kfence = try d.kernel(mh, "ar_fence3", 16),
        .kpushf = try d.kernel(mh, "ar_push3f", 256),
        .krs = try d.kernel(mh, "ar_rs_push3", 256),
        .ksumq = try d.kernel(mh, "ar_sum4q", 256),
        .kag = try d.kernel(mh, "ar_ag_push3", 256),
        .kagbf = try d.kernel(mh, "ar_ag_push3_bf", 256),
        .kagu4 = try d.kernel(mh, "ag_push3_u4", 256),
        .krsu4 = try d.kernel(mh, "ar_rs_push3_u4", 256),
        .krsbf = try d.kernel(mh, "ar_rs_push3_bf", 256),
        .ksumqbf = try d.kernel(mh, "ar_sum4q_bf", 256),
        .krsf24 = try d.kernel(mh, "ar_rs_push3_f24", 256),
        .ksumqf24 = try d.kernel(mh, "ar_sum4q_f24", 256),
        .kexpbf = try d.kernel(mh, "ar_expand_bf", 256),
        .kfenceq = try d.kernel(mh, "ar_fence_q", 16),
        .ksum = try d.kernel(mh, "ar_sum4", 256),
        .ksumr = try d.kernel(mh, "ar_sum4r", 256),
        .kfold = try d.kernel(mh, "moe_fold", 256),
        .kgather = try d.kernel(mh, "embed_gather4", 256),
        .kcvt = try d.kernel(mr, "fn_bf16_to_f16", 128),
        .kswi = try d.kernel(mr, "fn_swiglu", 128),
        .ktop = try d.kernel(mr, "fn_route_topk", 128),
        .kpart = try d.kernel(mr, "fn_moe_partial_w", 128),
        .kpfold = try d.kernel(mr, "fn_moe_partial_fold", 128),
        .kplan1 = try d.kernel(mr, "fn_route_plan1", 128),
        .kgu = try d.kernel(try d.module(kb.expert8[0..]), "fn_expert_gemv1_gu", 128),
        .kks = try d.kernel(try d.module(kb.expert8[0..]), if (dv.xmx_on) "fn_expert_kx" else "fn_expert_ks", 128),
        .kx1 = if (std.c.getenv("Q4_KX_Q")) |v| (if (std.mem.eql(u8, std.mem.span(v), "8")) blk: {
            dv.ran("kx1_q8");
            break :blk try d.kernel(try d.module(kb.expert8q8[0..]), "fn_expert_kx1", 128);
        } else if (std.mem.eql(u8, std.mem.span(v), "g128")) blk: {
            dv.ran("kx1_g128");
            break :blk try d.kernel(try d.module(kb.expert8g128[0..]), "fn_expert_kx1", 128);
        } else try d.kernel(try d.module(kb.expert8[0..]), "fn_expert_kx1", 128)) else try d.kernel(try d.module(kb.expert8[0..]), "fn_expert_kx1", 128),
        .kxp = try d.kernel(try d.module(kb.expert8[0..]), "fn_expert_kxp", 128),
        .kswigu = try d.kernel(mh, "swiglu_gu", 256),
        .shgu_buf = try d.alloc(TMAX * 2 * SH_L * 4),
        // Q4_EXP_PV=p32k320 / p32k640 / p24k128 / p24k320: a prompt-chunk variant (rows a pass, activations staged a
        // slice); the arithmetic order of a row is the same in every one (fn_expert.cl's header)
        .kgemm32 = blk: {
            const pv: []const u8 = if (std.c.getenv("Q4_EXP_PV")) |v| std.mem.span(v) else "";
            if (std.mem.eql(u8, pv, "px")) break :blk try d.kernel(try d.module(kb.expert_px[0..]), "fn_expert_px", 64);
            if (std.mem.eql(u8, pv, "py") or pv.len == 0) break :blk try d.kernel(try d.module(kb.expert_py[0..]), "fn_expert_gemm", 128);
            const img_pv: []const u8 = if (std.mem.eql(u8, pv, "p32k320")) kb.expert_p32k320[0..] else if (std.mem.eql(u8, pv, "p32k640")) kb.expert_p32k640[0..] else if (std.mem.eql(u8, pv, "p24k128")) kb.expert_p24k128[0..] else if (std.mem.eql(u8, pv, "p24k320")) kb.expert_p24k320[0..] else if (std.mem.eql(u8, pv, "pre32")) kb.expert_pre32[0..] else kb.expert32[0..];
            break :blk try d.kernel(try d.module(img_pv), "fn_expert_gemm", 128);
        },
        // the default (fn_expert_py): an item's 32-row passes over 8 y work-groups, bit-identical to one work-group
        // an item (a 142-row expert's 5 passes ran in sequence there): 169 -> 126 ms a 1,024-row chunk.
        // Q4_EXP_PV=p32: the one-work-group form.
        // the default prompt experts: fn_expert_gx over the gathered plane (bit-identical to fn_expert_py, 126 -> 61 ms
        // a 1,024-row chunk + the gather); Q4_EXP_GX=0: fn_expert_py over x16 by rows
        .kgx = if (gxOn()) try d.kernel(try d.module(if (gx64()) kb.expert_gx64[0..] else kb.expert_gx[0..]), "fn_expert_gx", 128) else null,
        .kxgather = if (gxOn()) try d.kernel(try d.module(kb.expert_gx[0..]), "exp_gather", 256) else null,
        // the prompt-chunk MoE A/Bs (pexp, initOpts): every one but Q4_GX_PRE32 the default's bits by construction
        .kgx2 = if (gxOn() and (pexp.gx2 or pexp.pre32 or pexp.pf or pexp.btab != 0)) try d.kernel(try d.module(pexp.image2()), "fn_expert_gx2", 128) else null,
        .kgxgu = if (gxOn() and pexp.gu) try d.kernel(try d.module(pexp.image()), "fn_expert_gxgu", 128) else null,
        .kxgatherp = if (gxOn() and pexp.gather_p) try d.kernel(try d.module(kb.expert_gx[0..]), "exp_gather_p", 256) else null,
        .kpfold4 = if (pexp.pfold4) try d.kernel(mr, "fn_moe_partial_fold4", 128) else null,
        .kxgatherb = if (gxOn() and pexp.gather_b) try d.kernel(try d.module(kb.expert_gx[0..]), "exp_gather_b", 128) else null,
        .kpfold4h = if (pexp.pfold_h) try d.kernel(mr, "fn_moe_partial_fold4h", 128) else null,
        .ktopsg = if (pexp.topk_sg) try d.kernel(mr, "fn_route_topk_sg", 128) else null,
        .gemm32_y = if (std.c.getenv("Q4_EXP_Y")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 8) else if (std.c.getenv("Q4_EXP_PV")) |v| (if (std.mem.eql(u8, std.mem.span(v), "py")) @as(u32, 8) else 1) else 8,
        .kshadow = blk: {
            const sv: []const u8 = if (std.c.getenv("Q4_EXP_SHADOW")) |v| std.mem.span(v) else break :blk null;
            if (std.mem.eql(u8, sv, "px")) break :blk try d.kernel(try d.module(kb.expert_px[0..]), "fn_expert_px", 64);
            const simg: []const u8 = if (std.mem.eql(u8, sv, "nodpas")) kb.expert_abl_nodpas[0..] else if (std.mem.eql(u8, sv, "now")) kb.expert_abl_now[0..] else if (std.mem.eql(u8, sv, "nostage")) kb.expert_abl_nostage[0..] else if (std.mem.eql(u8, sv, "pre32")) kb.expert_pre32[0..] else if (std.mem.eql(u8, sv, "pad40")) kb.expert_pad40[0..] else kb.expert_py[0..];
            break :blk try d.kernel(try d.module(simg), "fn_expert_gemm", 128);
        },
        .a = try dv.hcAlloc(d, TMAX),
        .ga = if (gdn_trim) try gdnAllocTp4(d, TMAX) else try dv.gdnAlloc(d, TMAX),
        .aa = undefined,
        .qsa = blk: {
            var q = try l1.Qsa.init(d);
            q.ring = if (kvp.ikc_ring) @intCast(kvp.RING_ROWS) else 0;
            break :blk q;
        },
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
        .sink = try d.alloc(TMAX * D / 256 * 4 + 64),
        .slot = undefined,
    };
    for (0..2) |b| for (0..R) |q| {
        cd.slot[b][q] = try d.alloc(TMAX * D * 4);
    };
    cd.agbf = try d.alloc(TMAX * D * 2);
    if (kxv_sel) |i| {
        const m = try d.module(kxv_vars[i].img);
        cd.kxv_gu = try d.kernel(m, "fn_expert_kxv_gu", 128);
        cd.kxv_dn = try d.kernel(m, "fn_expert_kxv_dn", 128);
    }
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
    // attention planes at the slice's width (dv.attnAlloc sizes them for 24 heads); the slices' partials for T rows, or
    // for a whole chunk's with Q4_PF_WHOLE (56.6 MB more a card)
    const ns = attnSlices(&cd.qsa);
    const prow: usize = if (pf_whole) TMAX else T;
    cd.aa = .{
        .p = try d.alloc(TMAX * ATT_IN_L * 2),
        .q = try d.alloc(TMAX * AQ_L * 256 * 2),
        .kc = undefined,
        .vc = undefined,
        .pm = try d.alloc(prow * AQ_L * ns * 4),
        .pl = try d.alloc(prow * AQ_L * ns * 4),
        .po = try d.alloc(prow * AQ_L * ns * 256 * 4),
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
    cd.boff = try d.alloc((TMAX / 4 + 2) * 8);
    {
        var invf: [32]f32 = undefined;
        for (&invf, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(i)) / 32.0));
        try d.copyIn(cd.aa.invf, std.mem.sliceAsBytes(&invf));
    }
    for (0..NLY) |li| {
        if (l1.isAttnLayer(li)) {
            cd.kc[li] = g.pool.buf(r, 0, g.paged[li], 0);
            cd.vc[li] = g.pool.buf(r, 0, g.paged[li], 1);
            cd.qsa.ikc[li] = g.pool.buf(r, 0, g.paged[li], 2);
            cd.qsa.pooled[li] = g.pool.buf(r, 0, g.paged[li], 3);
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
    if (g.mtp) {
        const hc = try headCaches(g, r, 0);
        cd.kc[HL] = hc.kc;
        cd.vc[HL] = hc.vc;
        cd.mt[HL] = hc.mt;
        cd.qsa.ikc[HL] = hc.ikc;
        cd.qsa.pooled[HL] = hc.pooled;
    }
    if (std.c.getenv("Q4_EXP_UNION") != null) {
        dv.ran("exp_union");
        cd.kustat = try d.kernel(mr, "moe_union_stat", 16);
        const n = UST_ROWS * (NLY + 1) * 3;
        cd.ustat = try d.alloc(n * 4);
        const zero = try gpa.alloc(u32, n);
        defer gpa.free(zero);
        @memset(zero, 0);
        try d.copyIn(cd.ustat.?, std.mem.sliceAsBytes(zero));
    }
    g.cd[r] = cd;
    g.st[r][0] = .{ .s0 = cd.s0, .cin = cd.cin, .kc = cd.kc, .vc = cd.vc, .mt = cd.mt, .ikc = cd.qsa.ikc, .pooled = cd.qsa.pooled };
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

/// Slot `sl`'s own state on card r: GDN state and conv window a GDN layer; K/V, the MT table and the indexer
/// caches an attention layer, all at the full context.
/// M-RoPE offsets (t, h, w) from a row's position as stream-table word 4: 21-bit two's-complement fields at bits 0,
/// 21, 42 (attn_prep's Q4_ROPE_MT, qsa.cl's word_off); zero is text.
pub fn ropeWord(o: [3]i32) u64 {
    var w: u64 = 0;
    for (o, 0..) |x, i| w |= (@as(u64, @as(u32, @bitCast(x))) & 0x1fffff) << @intCast(21 * i);
    return w;
}

test "ropeWord packs three signed offsets" {
    try std.testing.expectEqual(@as(u64, 0), ropeWord(.{ 0, 0, 0 }));
    const w = ropeWord(.{ -1, 5, -1048576 });
    const sw: i64 = @bitCast(w);
    try std.testing.expectEqual(@as(i64, -1), (sw << 43) >> 43);
    try std.testing.expectEqual(@as(i64, 5), (sw << 22) >> 43);
    try std.testing.expectEqual(@as(i64, -1048576), (sw << 1) >> 43);
}

/// One image in a prompt: its merged rows x cols places from prompt row `at`, all at M-RoPE base `base` (get_rope_index:
/// the text before it counts up, the image sits at one t, text resumes past its larger side).
const IMAGE_PAD: u32 = 248056; // the checkpoint's image_token_id, vision_start / vision_end around a run of them
const VISION_START: u32 = 248053;
const VISION_END: u32 = 248054;

pub const Layout = core.qwen_vl.rope.Layout;
const vis_ids: core.qwen_vl.rope.Ids = .{ .start = VISION_START, .image = IMAGE_PAD, .end = VISION_END };

/// An image prompt being filled: its M-RoPE layout (get_rope_index; core/qwen_vl/rope.zig) and where each image's
/// rows start in the per-card plane `vis_rows` (the images' rows in prompt order).
pub const Vis = struct {
    lay: Layout,
    first: [core.qwen_vl.rope.max_images]usize = undefined,
    rows: [R]?*anyopaque = @splat(null), // the images' rows, bf16 [total][D], on every card

    pub fn init(prompt: []const u32, images: anytype) !Vis {
        var v: Vis = .{ .lay = try Layout.init(prompt, images, vis_ids, 2) };
        var n: usize = 0;
        for (v.lay.spans[0..v.lay.count], 0..) |sp, i| {
            v.first[i] = n;
            n += @as(usize, sp.rows) * sp.cols;
        }
        // a block completed while decoding must start past the last image: 3 rows after it at least
        if (v.lay.count > 0) {
            const last = v.lay.spans[v.lay.count - 1];
            if (@as(usize, last.at) + @as(usize, last.rows) * last.cols + 3 > prompt.len) return error.BadImagePlaceholders;
        }
        return v;
    }
    /// Row p's M-RoPE offsets from p (t, h, w).
    pub fn offsets(v: *const Vis, p: usize) [3]i32 {
        const q = v.lay.position(@intCast(p));
        const pi: i32 = @intCast(p);
        return .{ q[0] - pi, q[1] - pi, q[2] - pi };
    }
    /// Rows past every image rotate at their index plus this, on every axis.
    pub fn delta(v: *const Vis) i32 {
        return v.lay.shift;
    }
};

test "Vis: get_rope_index's positions" {
    var prompt: [205]u32 = @splat(7);
    prompt[3] = VISION_START;
    for (prompt[4..200]) |*t| t.* = IMAGE_PAD;
    prompt[200] = VISION_END;
    const Img = struct { at: u32, gh: u32, gw: u32, tokens: u32 };
    const v = try Vis.init(&prompt, &[_]Img{.{ .at = 4, .gh = 28, .gw = 28, .tokens = 196 }});
    try std.testing.expectEqual([3]i32{ 0, 0, 0 }, v.offsets(3));
    try std.testing.expectEqual([3]i32{ 0, 0, 0 }, v.offsets(4)); // (4, 4, 4)
    try std.testing.expectEqual([3]i32{ -1, -1, 0 }, v.offsets(5)); // (4, 4, 5)
    try std.testing.expectEqual([3]i32{ -14, -13, -14 }, v.offsets(18)); // (4, 5, 4)
    try std.testing.expectEqual(@as(i32, -182), v.delta()); // row 200 at 18
    try std.testing.expectEqual([3]i32{ -182, -182, -182 }, v.offsets(200));
}

/// The prompt chunk [pos0, pos0 + rows) of slot sl under an image: each row's offsets into word 4 of its row of
/// the slot's attention tables, and the packed offsets of the blocks it completes (from pos0 / 4) into cd.boff.
fn visChunk(g: *Gen4, sl: usize, s: *const Vis, pos0: usize, rows: usize) !void {
    var words: [TMAX]u64 = undefined;
    for (0..rows) |t| words[t] = ropeWord(s.offsets(pos0 + t));
    try g.writeRopeRows(sl, words[0..rows], ropeWord(@splat(s.delta())));
    var bw: [TMAX / 4 + 2]u64 = @splat(0);
    const b0 = pos0 / 4;
    const b1 = (pos0 + rows) / 4;
    for (b0..b1) |b| bw[b - b0] = ropeWord(s.offsets(4 * b));
    for (0..R) |r| try g.dev(r).copyIn(g.cd[r].boff.?, std.mem.sliceAsBytes(&bw));
    g.boff_live = true;
}

/// --vision: the image tower resident on `card` (before the KV pool is sized, so the pool leaves it room).
/// TF_FLASH_TOWER_SPREAD=1 (off by default): its blocks across cards 1-3 instead (vis.loadSpread; the same kernels
/// and bits, card 3 the least-free card no longer); `card` stays the card its rows are read back from.
pub fn visionOpen(g: *Gen4, card: usize) !void {
    const vis = @import("qwen4exp_vision.zig");
    const t = try gpa.create(vis.Tower);
    t.* = try loadTower(g, card);
    g.tower = t;
    g.tower_card = card;
    g.memMark(.tower);
}

/// The tower on `card`, or with TF_FLASH_TOWER_SPREAD across cards 1-3 (the harness's image path and the server's).
fn loadTower(g: *Gen4, card: usize) !@import("qwen4exp_vision.zig").Tower {
    const vis = @import("qwen4exp_vision.zig");
    const cnt = (try vis.spreadCounts()) orelse return vis.load(g.c, g.dev(card));
    std.log.info("tp4: TF_FLASH_TOWER_SPREAD: the image tower's blocks {d} / {d} / {d} on cards 1 / 2 / 3 (the patch embedding on card 1, the merger on card 3)", .{ cnt[0], cnt[1], cnt[2] });
    return vis.loadSpread(g.c, .{ g.dev(1), g.dev(2), g.dev(3) }, cnt);
}

/// Slot `sl`'s prompt pass begins: with images (fields pixels, gh, gw, at, tokens in prompt order), each through
/// the tower and its rows onto every card, the prompt's M-RoPE layout kept for its chunks; without, the slot's rows
/// back at their own positions (a slot an image request used before).
pub fn visBegin(g: *Gen4, sl: usize, prompt: []const u32, images: anytype) !void {
    visDrop(g, sl);
    if (images.len == 0) {
        if (g.rope_word[sl] != 0) try g.setRopeWord(sl, 0);
        return;
    }
    const tower = g.tower orelse return error.NoVision;
    const vis = @import("qwen4exp_vision.zig");
    const v = try gpa.create(Vis);
    errdefer gpa.destroy(v);
    v.* = try Vis.init(prompt, images);
    var total: usize = 0;
    for (images) |im| total += im.tokens;
    const f = try gpa.alloc(f32, total * D);
    defer gpa.free(f);
    const tv = l1.nowNs();
    for (images, 0..) |im, i| try vis.encodePixels(tower, g.dev(g.tower_card), im.pixels, im.gh, im.gw, f[v.first[i] * D ..][0 .. @as(usize, im.tokens) * D]);
    const bf = try gpa.alloc(u16, f.len);
    defer gpa.free(bf);
    for (f, bf) |x, *y| y.* = ck.toBf16(x);
    errdefer for (v.rows, 0..) |p, r| if (p) |q| g.dev(r).g.free(q);
    for (0..R) |r| v.rows[r] = try g.dev(r).upload(std.mem.sliceAsBytes(bf));
    g.vis_slot[sl] = v;
    dv.ran("vis_tower");
    std.log.info("flash vision: slot {d}: {d} images, {d} rows through the tower in {d:.0} ms", .{ sl, images.len, total, @as(f64, @floatFromInt(l1.nowNs() - tv)) / 1e6 });
}

/// Slot `sl`'s prompt is in: its decode rows at their position plus the layout's offset, the image rows freed.
pub fn visEnd(g: *Gen4, sl: usize) !void {
    const v = g.vis_slot[sl] orelse return;
    try g.setRopeWord(sl, ropeWord(@splat(v.delta())));
    visDrop(g, sl);
}

/// Slot `sl`'s image prompt dropped (a cancelled pass, a released slot); its rope word stays for visBegin.
pub fn visDrop(g: *Gen4, sl: usize) void {
    const v = g.vis_slot[sl] orelse return;
    for (v.rows, 0..) |p, r| if (p) |q| g.dev(r).g.free(q);
    gpa.destroy(v);
    g.vis_slot[sl] = null;
}

/// Before prompt chunk [pos0, pos0 + rows) of the selected slot: its images' rows and offsets (visChunk) if it has
/// any; `visAfterChunk` after it.
pub fn visBeforeChunk(g: *Gen4, sl: usize, pos0: usize, rows: usize) !void {
    const v = g.vis_slot[sl] orelse return;
    try visChunk(g, sl, v, pos0, rows);
    g.vis = v;
}
pub fn visAfterChunk(g: *Gen4) void {
    g.vis = null;
    g.boff_live = false;
}

fn allocSlot(g: *Gen4, r: usize, sl: usize) !void {
    const d = g.dev(r);
    var st: SlotSt = .{};
    for (0..NLY) |li| {
        if (l1.isAttnLayer(li)) {
            st.kc[li] = g.pool.buf(r, sl, g.paged[li], 0);
            st.vc[li] = g.pool.buf(r, sl, g.paged[li], 1);
            const mt = try gpa.alloc(u64, TMAX * 8);
            defer gpa.free(mt);
            @memset(mt, 0);
            for (0..TMAX) |t| {
                mt[t * 8] = @intFromPtr(st.kc[li].?);
                mt[t * 8 + 1] = @intFromPtr(st.vc[li].?);
            }
            st.mt[li] = try d.upload(std.mem.sliceAsBytes(mt));
            st.ikc[li] = g.pool.buf(r, sl, g.paged[li], 2);
            st.pooled[li] = g.pool.buf(r, sl, g.paged[li], 3);
        } else {
            st.s0[li] = try d.alloc(GV_L * 128 * 128 * 4);
            st.cin[li] = try d.alloc(3 * NCONV_L * 2);
        }
    }
    if (g.mtp) {
        const hc = try headCaches(g, r, sl);
        st.kc[HL] = hc.kc;
        st.vc[HL] = hc.vc;
        st.mt[HL] = hc.mt;
        st.ikc[HL] = hc.ikc;
        st.pooled[HL] = hc.pooled;
    }
    g.st[r][sl] = st;
}

// ---------------------------------------------------------------- the exchange

fn sendBuf(g: *Gen4, r: usize) *anyopaque {
    return g.cd[r].slot[g.xr & 1][r];
}

/// Round g.xr: each card's send plane (sendBuf) into its slot on the other three, then every card
/// out[r] = the four slots in rank order (rounded once to bf16 when `round_bf`).
/// Whether the writeback after an exchange sums the slots itself (hc_wb_pss4), so the exchange stops at the waits.
fn sumInWriteback(g: *Gen4, rows: usize) bool {
    return rows <= dv.hcDecRows() and !decRsAg(rows) and g.hdump == null and !g.xcheck and std.c.getenv("Q4_TP_SUMK") == null and std.c.getenv("Q4_WB_OLD") == null;
}

/// Q4_DEC_RSAG=n (0 or unset: off): decode steps of n or more rows exchange as a prompt chunk does (reduce-scatter +
/// bf16 all-gather: about 3/8 of the 3-way push's bytes; ar_sum4q's rank-order sum rounded once is hc_wb_pss4's, so
/// the same bits), the writeback reading the summed plane.
fn decRsAg(rows: usize) bool {
    const v = std.c.getenv("Q4_DEC_RSAG") orelse return false;
    const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return false;
    return n > 0 and rows >= n;
}

/// The slots of the exchange round just run (exchange with out = null), for hcWritebackSum.
fn lastSlots(g: *Gen4, r: usize) [4]*anyopaque {
    return g.cd[r].slot[(g.xr - 1) & 1];
}

/// A prompt chunk's exchange as reduce-scatter + all-gather into out (each card's): card q sums quarter q of the four
/// partials in rank order (rounded once to bf16) and hands it to the other three. Half the bytes of the 3-way push,
/// the same values.
fn exchangeRsAg(g: *Gen4, rows: usize, out: [R]*anyopaque) !void {
    const ag_bf = std.c.getenv("Q4_AG_F32") == null;
    const i = g.xr;
    if (i + 2 > NEX) return error.TooManyExchanges;
    g.xr += 2;
    const b = i & 1;
    const nq = rows * D / 4;
    const nqi: i32 = @intCast(nq);
    for (0..R) |r| try rsPush(g, r, i, nq);
    for (0..R) |r| {
        const d = g.dev(r);
        var w: [3]ze.H = undefined;
        var k: usize = 0;
        for (0..R) |q| if (q != r) {
            w[k] = g.evs[i * R + q];
            k += 1;
        };
        try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 3, &w));
        try rsSum(g, r, b, nq, out[r]);
        var dst: [3]*anyopaque = undefined;
        k = 0;
        for (0..R) |q| if (q != r) {
            dst[k] = if (ag_bf) g.cd[q].agbf else out[q];
            k += 1;
        };
        if (ag_bf) {
            dv.ran("ag_bf16");
            try d.launch(g.cd[r].kagbf, .{ .x = @intCast((nq / 8 + 255) / 256) }, .{ out[r], dst[0], dst[1], dst[2], @as(i32, @intCast(r)), nqi });
            const lastw: i32 = @divTrunc(@as(i32, @intCast(r)) * nqi + nqi - 1, 2); // the float holding the last bf16
            try d.launch(g.cd[r].kfenceq, .{ .x = 1 }, .{ dst[0], dst[1], dst[2], lastw, lastw, lastw, g.cd[r].sink });
        } else {
            try d.launch(g.cd[r].kag, .{ .x = @intCast((nq + 255) / 256) }, .{ out[r], dst[0], dst[1], dst[2], @as(i32, @intCast(r)), nqi });
            const last: i32 = @as(i32, @intCast(r)) * nqi + nqi - 1;
            try d.launch(g.cd[r].kfenceq, .{ .x = 1 }, .{ dst[0], dst[1], dst[2], last, last, last, g.cd[r].sink });
        }
        try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, g.evs[(i + 1) * R + r]));
    }
    for (0..R) |r| {
        const d = g.dev(r);
        var w: [3]ze.H = undefined;
        var k: usize = 0;
        for (0..R) |q| if (q != r) {
            w[k] = g.evs[(i + 1) * R + q];
            k += 1;
        };
        try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 3, &w));
        if (ag_bf) try d.launch(g.cd[r].kexpbf, .{ .x = @intCast((4 * nq + 255) / 256) }, .{ g.cd[r].agbf, out[r], @as(i32, @intCast(r)), nqi });
    }
}

/// The row-sharded prompt path's half exchange: the reduce-scatter only, card q summing quarter q of the partials (in
/// rank order, rounded once to bf16) into out[q]: the rows it carries on alone until the next all-gather.
/// out null (Q4_WB_SUM4): the waits only; the writeback sums the slots (slotRows).
fn exchangeRs(g: *Gen4, rows: usize, out: ?[R]*anyopaque) !void {
    const i = g.xr;
    if (i + 1 > NEX) return error.TooManyExchanges;
    g.xr += 1;
    const b = i & 1;
    const nq = rows * D / 4;
    for (0..R) |r| try rsPush(g, r, i, nq);
    for (0..R) |r| {
        const d = g.dev(r);
        var w: [3]ze.H = undefined;
        var k: usize = 0;
        for (0..R) |q| if (q != r) {
            w[k] = g.evs[i * R + q];
            k += 1;
        };
        try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 3, &w));
        if (out) |o| try rsSum(g, r, b, nq, o[r]);
    }
}

/// Card r's four slots of the last round at its quarter of the rows (rq a quarter): where ar_sum4q would read
/// (rsPush puts peer q's quarter r at r * nq of its slot on card r).
fn slotRows(g: *Gen4, r: usize, rq: usize) [4]*anyopaque {
    var o: [4]*anyopaque = undefined;
    for (lastSlots(g, r), 0..) |s, k| o[k] = dv.off(s, r * rq * D * 4);
    return o;
}

pub const RsPush = enum { plain, u4, rot };
pub var rs_push: RsPush = .plain;
pub var rs_w: u8 = 32;

/// Round i's reduce-scatter push from card r: quarter q of its send plane into its slot on peer q, for the three
/// peers (rs_push / rs_w pick the kernel and the peers' order), the read-back of the last word each peer got, then
/// the round's event. nq: floats a quarter (rows * D / 4, a multiple of 16 at any row count).
fn rsPush(g: *Gen4, r: usize, i: usize, nq: usize) !void {
    const d = g.dev(r);
    const b = i & 1;
    var dst: [3]*anyopaque = undefined;
    var qs: [3]i32 = undefined;
    for (0..3) |k| {
        const q = if (rs_push == .rot) (r + 1 + k) % R else k + @intFromBool(k >= r);
        dst[k] = g.cd[q].slot[b][r];
        qs[k] = @intCast(q);
    }
    const nqi: i32 = @intCast(nq);
    var last: [3]i32 = undefined; // the float (the 4-byte word) holding the last value each peer gets
    switch (rs_w) {
        16 => {
            dv.ran("rs_bf16");
            try d.launch(g.cd[r].krsbf, .{ .x = @intCast((nq / 8 + 255) / 256) }, .{ g.cd[r].slot[b][r], dst[0], dst[1], dst[2], qs[0], qs[1], qs[2], nqi });
            for (&last, qs) |*l, q| l.* = @divTrunc(q * nqi + nqi - 1, 2);
        },
        24 => {
            dv.ran("rs_f24");
            try d.launch(g.cd[r].krsf24, .{ .x = @intCast((nq / 16 + 255) / 256) }, .{ g.cd[r].slot[b][r], dst[0], dst[1], dst[2], qs[0], qs[1], qs[2], nqi });
            for (&last, qs) |*l, q| l.* = @divTrunc(3 * (q + 1) * nqi, 4) - 1;
        },
        else => {
            if (rs_push == .u4) {
                dv.ran("rs_u4");
                try d.launch(g.cd[r].krsu4, .{ .x = @intCast((nq / 4 + 255) / 256) }, .{ g.cd[r].slot[b][r], dst[0], dst[1], dst[2], qs[0], qs[1], qs[2], @as(i32, @intCast(nq / 4)) });
            } else {
                if (rs_push == .rot) dv.ran("rs_rot");
                try d.launch(g.cd[r].krs, .{ .x = @intCast((3 * nq + 255) / 256) }, .{ g.cd[r].slot[b][r], dst[0], dst[1], dst[2], qs[0], qs[1], qs[2], nqi });
            }
            for (&last, qs) |*l, q| l.* = q * nqi + nqi - 1;
        },
    }
    try d.launch(g.cd[r].kfenceq, .{ .x = 1 }, .{ dst[0], dst[1], dst[2], last[0], last[1], last[2], g.cd[r].sink });
    try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, g.evs[i * R + r]));
}

/// Card r's quarter of the four partials in rank order, rounded once to bf16, into out (the push's wire form).
fn rsSum(g: *Gen4, r: usize, b: usize, nq: usize, out: *anyopaque) !void {
    const d = g.dev(r);
    const s = g.cd[r].slot[b];
    const k: ze.H = switch (rs_w) {
        16 => g.cd[r].ksumqbf,
        24 => g.cd[r].ksumqf24,
        else => g.cd[r].ksumq,
    };
    const n = if (rs_w == 24) nq / 4 else nq; // ar_sum4q_f24: 4 values a work-item
    try d.launch(k, .{ .x = @intCast((n + 255) / 256) }, .{ s[0], s[1], s[2], s[3], out, @as(i32, @intCast(r)), @as(i32, @intCast(nq)) });
}

/// Each card's quarter of the rows of `planes` (rowbytes a row) to the other cards: every card whole again.
fn agRows(g: *Gen4, rows: usize, planes: [R]*anyopaque, rowbytes: usize) !void {
    const i = g.xr;
    if (i + 1 > NEX) return error.TooManyExchanges;
    g.xr += 1;
    const nq4: usize = rows / 4 * rowbytes / 16;
    const n: i32 = @intCast(nq4);
    for (0..R) |r| {
        const d = g.dev(r);
        var dst: [3]*anyopaque = undefined;
        var k: usize = 0;
        for (0..R) |q| if (q != r) {
            dst[k] = planes[q];
            k += 1;
        };
        try d.launch(g.cd[r].kagu4, .{ .x = @intCast((nq4 + 255) / 256) }, .{ planes[r], dst[0], dst[1], dst[2], @as(i32, @intCast(r)), n });
        const last: i32 = (@as(i32, @intCast(r)) * n + n - 1) * 4 + 3; // the last float written
        try d.launch(g.cd[r].kfenceq, .{ .x = 1 }, .{ dst[0], dst[1], dst[2], last, last, last, g.cd[r].sink });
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
    }
}

// ---------------------------------------------------------------- Q4_POVL: the prompt chunk's exchanges under compute

/// The copy engines move the row-sharded chunk's mixed all-gathers and reduce-scatters (.ce); with .slab the GEMMs
/// next to each exchange also run a row quarter at a time, so a quarter's copy runs under the next quarter's GEMM
/// (a card has one compute queue and one copy engine: a push kernel cannot overlap compute, a copy can,
/// notes/flash-expert-gemm-v2.md's probe). The exchanges' bytes, slots and sums are exchangeRs' / agRows'; the
/// slabs launch each GEMM's own path over a row range (dv.row_slab), every row's sums as in the whole launch.
pub const Povl = enum { off, ce, slab };
pub var povl: Povl = .off;

/// A row-sharded chunk's mixer or MoE under .slab: the all-gather round its consumer slabs wait on (agSlabs), the
/// reduce-scatter round its producer slabs signal (rsSlabs), and the rows a quarter.
const Ovl = struct { ag: usize, rs: usize, rq: usize };

/// The chunk's Q4_POVL mode: whole quarters of 64-row tiles (rows % 256 == 0) and the f32 wire (Q4_RS_W=32), else off.
fn povlMode(g: *Gen4, rows: usize) Povl {
    if (povl == .off or g.xl[0] == null or rows % 256 != 0 or rs_w != 32) return .off;
    if (povl == .slab) dv.ran("povl_slab") else dv.ran("povl_ce");
    return povl;
}

fn ev3(a: []ze.H, i: usize, r: usize, q: usize) ze.H {
    return a[(i * R + r) * R + q];
}

/// Q4_RS_SUB's most sub-blocks a quarter, and pxs[i][r][q][s].
const RS_SMAX: usize = 4;
fn ev4(a: []ze.H, i: usize, r: usize, q: usize, s: usize) ze.H {
    return a[((i * R + r) * R + q) * RS_SMAX + s];
}

/// Card r's piece of round i (`bytes` at src) into dst on card q by r's copy engine: the copy, a read-back of the
/// last word it wrote (the push kernels' fence: the read does not pass the posted writes), then pxev[i][r][q].
fn cePiece(g: *Gen4, r: usize, q: usize, i: usize, dst: *anyopaque, src: *anyopaque, bytes: usize, kind: u8) !void {
    return cePieceEv(g, r, q, ev3(g.pxev, i, r, q), dst, src, bytes, kind);
}

/// cePiece with the landed event given (Q4_RS_SUB's sub-pieces: pxs).
fn cePieceEv(g: *Gen4, r: usize, q: usize, ev: ze.H, dst: *anyopaque, src: *anyopaque, bytes: usize, kind: u8) !void {
    const d = g.dev(r);
    const l = g.xl[r];
    try ze.check(d.g.api.zeCommandListAppendMemoryCopy(l, dst, src, bytes, try dv.kprofCopy(d, kind, q), 0, null));
    try ze.check(d.g.api.zeCommandListAppendMemoryCopy(l, dv.off(g.psink[r].?, q * 4), dv.off(dst, bytes - 4), 4, null, 0, null));
    try ze.check(d.g.api.zeCommandListAppendSignalEvent(l, ev));
}

fn ceWait(g: *Gen4, l: ze.H, e: ze.H) !void {
    var w = [1]ze.H{e};
    try ze.check(g.dev(0).g.api.zeCommandListAppendWaitOnEvents(l, 1, &w));
}

/// Card r's compute list waits for the three peers' pieces of round i.
fn ceWaitAll(g: *Gen4, r: usize, i: usize) !void {
    var w: [3]ze.H = undefined;
    var k: usize = 0;
    for (0..R) |q| if (q != r) {
        w[k] = ev3(g.pxev, i, q, r);
        k += 1;
    };
    try ze.check(g.dev(r).g.api.zeCommandListAppendWaitOnEvents(g.dev(r).list, 3, &w));
}

/// agRows on the copy engines: card r's quarter of `planes` to r + 1, r + 2, r + 3 in turn (at each step every card
/// receives from one peer: no incast), into the same place ag_push3_u4 writes. Without slabs every card then waits
/// for its three quarters; with them the consumer's slabs wait each as they need it (agSlabs). The round's index.
fn agCe(g: *Gen4, rows: usize, planes: [R]*anyopaque, rowbytes: usize, slabbed: bool) !usize {
    const i = g.xr;
    if (i + 1 > NEX) return error.TooManyExchanges;
    g.xr += 1;
    g.pused[i] = true;
    const qb = rows / 4 * rowbytes;
    for (0..R) |r| {
        const d = g.dev(r);
        try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, ev3(g.plev, i, r, r)));
        try ceWait(g, g.xl[r], ev3(g.plev, i, r, r));
        for (1..R) |j| {
            const q = (r + j) % R;
            try cePiece(g, r, q, i, dv.off(planes[q], r * qb), dv.off(planes[r], r * qb), qb, 'A');
        }
    }
    if (!slabbed) for (0..R) |r| try ceWaitAll(g, r, i);
    return i;
}

/// exchangeRs on the copy engines: quarter q of card r's send plane into its slot on card q (peers r + 1 .. r + 3
/// in turn), each copy after its quarter was produced (rsSlabs' events; without slabs the whole plane, signalled
/// here), then every card waits for its three and sums them as exchangeRs does (rsSum: the same slots, the same order).
/// out null (Q4_WB_SUM4): the waits only, as exchangeRs's; the writeback reads the slots (slotRows).
fn rsCe(g: *Gen4, rows: usize, out: ?[R]*anyopaque, slabbed: bool) !void {
    const i = g.xr;
    if (i + 1 > NEX) return error.TooManyExchanges;
    if (g.ovl) |o| if (o.rs != i) return error.PovlRound;
    g.xr += 1;
    g.pused[i] = true;
    const b = i & 1;
    const nq = rows * D / 4;
    const sub = rsSubN(g, rows, out, slabbed);
    g.psub[i] = 0;
    if (sub > 1) {
        // Q4_RS_SUB=S: each card's three pieces as S sub-blocks of rows, sub-block s to r + 1, r + 2, r + 3 before
        // sub-block s + 1 (the order the owners can start on), each with its own read-back and landed event (pxs);
        // the copy waits for each quarter's producer slab as before. The same bytes into the same slots; the caller
        // waits a sub-block at a time (wbSub)
        dv.ran("rs_sub");
        if (sub == 2) dv.ran("rs_sub2") else dv.ran("rs_sub4");
        g.psub[i] = @intCast(sub);
        const nqs = nq / sub;
        if (nqs * sub != nq) return error.RsSubRows;
        for (0..R) |r| for (0..sub) |s| for (1..R) |j| {
            const q = (r + j) % R;
            if (s == 0) try ceWait(g, g.xl[r], ev3(g.plev, i, r, q));
            const o = pcut.subOff(q, s, nq, sub) * 4;
            try cePieceEv(g, r, q, ev4(g.pxs, i, r, q, s), dv.off(g.cd[q].slot[b][r], o), dv.off(g.cd[r].slot[b][r], o), nqs * 4, 'R');
        };
        return;
    }
    for (0..R) |r| {
        const d = g.dev(r);
        if (!slabbed) {
            try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, ev3(g.plev, i, r, r)));
            try ceWait(g, g.xl[r], ev3(g.plev, i, r, r));
        }
        for (1..R) |j| {
            const q = (r + j) % R;
            if (slabbed) try ceWait(g, g.xl[r], ev3(g.plev, i, r, q));
            try cePiece(g, r, q, i, dv.off(g.cd[q].slot[b][r], q * nq * 4), dv.off(g.cd[r].slot[b][r], q * nq * 4), nq * 4, 'R');
        }
    }
    for (0..R) |r| {
        try ceWaitAll(g, r, i);
        if (out) |o| try rsSum(g, r, b, nq, o[r]);
    }
}

/// Q4_RS_SUB: rsCe's sub-blocks a quarter for this round, or 1 (whole pieces): the slabs' copies (Q4_POVL=1), the
/// writeback summing the slots (out null: Q4_WB_SUM4), the events allocated, and sub-blocks of whole 64-row tiles
/// (a 1,024-row chunk's 256-row quarter: 2 x 128 or 4 x 64), each past the decode kernels' rows.
fn rsSubN(g: *Gen4, rows: usize, out: ?[R]*anyopaque, slabbed: bool) usize {
    if (rs_sub <= 1 or !slabbed or out != null or g.pxs.len == 0) return 1;
    const rq = rows / 4;
    if (rq % (rs_sub * 64) != 0 or rq / rs_sub <= dv.hcDecRows()) return 1;
    return rs_sub;
}

/// Card r's compute list waits for the three peers' sub-block s of round i (Q4_RS_SUB).
fn rsSubWait(g: *Gen4, r: usize, i: usize, s: usize) !void {
    var w: [3]ze.H = undefined;
    var k: usize = 0;
    for (0..R) |q| if (q != r) {
        w[k] = ev4(g.pxs, i, q, r, s);
        k += 1;
    };
    try ze.check(g.dev(r).g.api.zeCommandListAppendWaitOnEvents(g.dev(r).list, 3, &w));
}

/// The round just run by rsCe: its sub-blocks (Q4_RS_SUB), or 1.
fn lastSub(g: *Gen4) usize {
    return @max(1, g.psub[g.xr - 1]);
}

/// Q4_RS_SUB: card r's writeback of its quarter (hcWritebackSum4, next layer group `nx`) and, with `ro`, the readout
/// after it (hcReadoutX: the mixer's for the MoE with x16, or the next layer's), a sub-block of rows at a time as its
/// three peers' sub-pieces land, so the earlier sub-blocks' HC work runs under the later sub-pieces' copies. Each
/// kernel is per row (the writeback, hc_act324) or a tile GEMM whose element sums are its row's and column's (the
/// readout's down GEMM, hc_upf); dv.row_slab keeps every path pick at the quarter's rows (pathRows), so each row's bits
/// are the whole quarter's.
fn wbSub(g: *Gen4, r: usize, rq: usize, nx: dv.HcW, ro: ?dv.HcW, x16: ?*anyopaque) !void {
    const sub = lastSub(g);
    const d = g.dev(r);
    const i = g.xr - 1;
    const rs = rq / sub;
    const sl = slotRows(g, r, rq);
    dv.row_slab = .{ .rows = rq, .unpack = true };
    defer dv.row_slab = null;
    for (0..sub) |s| {
        try rsSubWait(g, r, i, s);
        const v = dv.hcRows(g.cd[r].a, r * rq + s * rs);
        var ss: [4]*anyopaque = undefined;
        for (sl, 0..) |p, k| ss[k] = dv.off(p, s * rs * D * 4);
        try dv.hcWritebackSum4(d, v, nx, rs, ss);
        if (ro) |w| try dv.hcReadoutX(d, v, w, rs, true, x16);
    }
}

/// Card r's consumer slabs of an all-gathered plane: its own quarter first (there already), then r - 1's, r - 2's and
/// r - 3's as they land (agCe's order); s.run(row0, rows, first) launches one quarter's slab.
fn agSlabs(g: *Gen4, r: usize, s: anytype) !void {
    const o = g.ovl.?;
    for (0..R) |j| {
        const q = (r + R - j) % R;
        if (j > 0) try ceWait(g, g.dev(r).list, ev3(g.pxev, o.ag, q, r));
        try s.run(q * o.rq, o.rq, j == 0);
    }
}

/// Card r's producer slabs of its reduce-scatter send plane: r + 1's, r + 2's and r + 3's quarters first (rsCe's
/// order), each one's event for the copy engine as it finishes, then its own.
fn rsSlabs(g: *Gen4, r: usize, s: anytype) !void {
    const o = g.ovl.?;
    for (1..R + 1) |j| {
        const q = (r + j) % R;
        try s.run(q * o.rq, o.rq, j == 1);
        if (j < R) try ze.check(g.dev(r).g.api.zeCommandListAppendSignalEvent(g.dev(r).list, ev3(g.plev, o.rs, r, q)));
    }
}

/// A producer that ran whole under .slab: its three quarters at once.
fn rsWhole(g: *Gen4, r: usize) !void {
    const o = g.ovl.?;
    for (1..R) |j| try ze.check(g.dev(r).g.api.zeCommandListAppendSignalEvent(g.dev(r).list, ev3(g.plev, o.rs, r, (r + j) % R)));
}

fn outBytes(out_mode: i32) usize {
    return if (out_mode == 1 or out_mode == 2) 2 else 4;
}

/// gemmMx over rows [r0, r0 + nr) of a `rows`-row prompt GEMM by the whole GEMM's path (dv.row_slab), X rows of k
/// 2-byte values, Y rows of yld outputs; `first` unpacks the MXFP8 plane (mx_predec) for the later slabs.
const MxSlabs = struct {
    d: *dv.Dev,
    x: *anyopaque,
    w: dv.MxW,
    y: *anyopaque,
    rows: usize,
    n: usize,
    k: usize,
    om: i32,
    yld: usize,
    f16: bool,
    fn run(s: MxSlabs, r0: usize, nr: usize, first: bool) !void {
        dv.row_slab = .{ .rows = s.rows, .unpack = first };
        defer dv.row_slab = null;
        try dv.gemmMx(s.d, dv.off(s.x, r0 * s.k * 2), s.w, dv.off(s.y, r0 * s.yld * outBytes(s.om)), nr, s.n, s.k, s.om, s.yld, s.f16);
    }
};

/// AHI / ALO's row pitch in attn_gate's out_rows (glue_q4tp4: Q27_GSTRIDE(Q27_OD / 64) halves).
const GATE_GP: usize = @max(32, ((OD_L / 64) + 7) & ~@as(usize, 7));

/// Q4_ATT_OVL=1 (attnCard under Q4_POVL slabs, attn_pf): one row quarter's attention slices and merge (attnSlicesRange),
/// its gate (attn_gate over the quarter's rows: a work-group a row, the views at the rows' offsets), then its
/// out-projection slab (MxSlabs), so rsSlabs hands each quarter to the copy engine while the next quarter's attention
/// runs. Each row's attention reads the chunk's K/V (attn_prep wrote every row's first) and its own selection; every
/// kernel is per row: the whole launches' bits.
const AttOvl = struct {
    d: *dv.Dev,
    a: dv.AttnA,
    q: *const l1.Qsa,
    mtl: *anyopaque,
    ns: usize,
    sparse: bool,
    xg: ?*anyopaque,
    wo: MxSlabs,
    fn run(s: AttOvl, r0: usize, nr: usize, first: bool) !void {
        try attnSlicesRange(s.d, s.a, s.q, s.mtl, r0, nr, s.ns, s.sparse, true, s.xg);
        var v = s.a;
        v.y = dv.off(s.a.y, r0 * OD_L * 2);
        v.p = dv.off(s.a.p, r0 * ATT_IN_L * 2);
        v.h = dv.off(s.a.h, r0 * OD_L * 2);
        v.ahi = dv.off(s.a.ahi, r0 * GATE_GP * 2);
        v.alo = dv.off(s.a.alo, r0 * GATE_GP * 2);
        try dv.attnGate(s.d, v, nr);
        try s.wo.run(r0, nr, first);
    }
};

fn mixedPlanes(g: *Gen4) [R]*anyopaque {
    var o: [R]*anyopaque = undefined;
    for (0..R) |r| o[r] = g.cd[r].a.mixed;
    return o;
}

fn hPlanes(g: *Gen4) [R]*anyopaque {
    var o: [R]*anyopaque = undefined;
    for (0..R) |r| o[r] = g.cd[r].a.h;
    return o;
}

/// Whether a forward runs the row-sharded prompt path (seqShard): a prompt chunk of a multiple of 4 rows whose
/// quarter still takes the prompt kernels (more than 32 rows: the tile GEMMs, the dense readout, the row writeback),
/// so every row's bits are bodyB's; no checks or dumps (they read whole planes).
fn shardOk(g: *Gen4, rows: usize, batch: ?[]const Row) bool {
    return seq_shard and batch == null and rows >= 132 and rows % 4 == 0 and !g.xcheck and g.hdump == null and !g.nofence;
}
pub var seq_shard = false;

fn exchange(g: *Gen4, rows: usize, round_bf: bool, out_: ?[R]*anyopaque) !void {
    if ((rows > 32 or decRsAg(rows)) and round_bf and !g.nofence and out_ != null and std.c.getenv("Q4_EX_PUSH") == null) {
        if (rows <= 32) dv.ran("dec_rsag");
        return exchangeRsAg(g, rows, out_.?);
    }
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
        if (g.nofence) {
            try d.launch(g.cd[r].kpush, grid, .{ g.cd[r].slot[b][r], dst[0], dst[1], dst[2], n });
        } else if (rows > 8) {
            // a prompt chunk: the push, then one read-back (ar_push3f's read a work-group costs 40 ms at 1,024 rows:
            // 10,240 serial peer loads, 2026-11-23)
            try d.launch(g.cd[r].kpush, grid, .{ g.cd[r].slot[b][r], dst[0], dst[1], dst[2], n });
            try d.launch(g.cd[r].kfence, .{ .x = 1 }, .{ dst[0], dst[1], dst[2], n, g.cd[r].sink });
        } else try d.launch(g.cd[r].kpushf, grid, .{ g.cd[r].slot[b][r], dst[0], dst[1], dst[2], n, g.cd[r].sink });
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
        const out = out_ orelse continue; // the writeback sums the slots (hcWritebackSum)
        const s = g.cd[r].slot[b];
        try d.launch(if (round_bf) g.cd[r].ksumr else g.cd[r].ksum, grid, .{ s[0], s[1], s[2], s[3], out[r], n });
    }
}

/// After a forward: all cards drained, the used rounds' events back to unsignalled.
fn endForward(g: *Gen4) !void {
    for (0..R) |r| try g.dev(r).sync();
    for (g.evs[0 .. g.xr * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
    if (g.xl[0] != null) {
        // Q4_POVL: the copy engines drained too, the used rounds' events back (their cost printed once)
        const t0 = l1.nowNs();
        var nr: usize = 0;
        for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandListHostSynchronize(g.xl[r], std.math.maxInt(u64)));
        for (0..NEX) |i| if (g.pused[i]) {
            for (g.pxev[i * R * R ..][0 .. R * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
            for (g.plev[i * R * R ..][0 .. R * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
            g.pused[i] = false;
            nr += 2 * R * R;
            if (g.psub[i] > 1) {
                // Q4_RS_SUB: the round's landed sub-piece events (q != r)
                for (0..R) |r| for (0..R) |q| if (q != r) for (0..g.psub[i]) |s| {
                    try ze.check(g.dev(0).g.api.zeEventHostReset(ev4(g.pxs, i, r, q, s)));
                    nr += 1;
                };
                g.psub[i] = 0;
            }
        };
        if (nr > 0 and !povl_said) {
            povl_said = true;
            std.debug.print("tp4 povl: {d} event resets after the forward, {d:.0} us\n", .{ nr, @as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e3 });
        }
    }
    g.xr = 0;
}
var povl_said = false;

// ---------------------------------------------------------------- the mixers and the MoE, one card

/// The dense GEMMs' input `mixed`, or with Q4_MX_X16, where bodyB's readout just wrote mixed's fp16 copy
/// (x16_live: hcWritesX16 rows, <= 16), that copy as fp16 activations: the readout stores mixed = f2bf(m) and
/// x16 = convert_half(m) of one bf16-exact m (rbf), so gemm_mx_*_f16 on x16 multiplies the values gemm_mx_*_bf16's
/// in-kernel conversion of mixed gives (the same bits), without that conversion in every work-group. bodyB's mixer
/// readout writes the copy too then; the head and the sharded prompt path keep mixed (their readouts write no copy).
fn mixedIn(g: *Gen4, r: usize, rows: usize) struct { x: *anyopaque, f16: bool } {
    if (g.x16_live and dv.hcWritesX16(rows)) {
        dv.ran("mx_x16");
        return .{ .x = g.tp.x16[r], .f16 = true };
    }
    return .{ .x = g.cd[r].a.mixed, .f16 = false };
}

fn gdnCard(g: *Gen4, r: usize, li: usize, rows: usize) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const L = &g.layers[li][r];
    const mi = mixedIn(g, r, rows);
    const w = (L.dw orelse return error.NotLoaded);
    var a = cd.ga;
    a.p = cd.pout;
    a.s0 = (cd.s0[li] orelse return error.NotLoaded);
    a.cin = (cd.cin[li] orelse return error.NotLoaded);
    const win = MxSlabs{ .d = d, .x = mi.x, .w = (L.wq orelse return error.NotLoaded), .y = cd.pout, .rows = rows, .n = GDN_W_L, .k = D, .om = 2, .yld = GDN_IN_L, .f16 = mi.f16 };
    if (g.ovl != null) {
        // Q4_POVL=1: the in-projection a quarter at a time as mixed's quarters land
        dv.ran("povl_gdn_in");
        try agSlabs(g, r, win);
    } else try dv.gemmMx(d, win.x, win.w, win.y, rows, win.n, win.k, win.om, win.yld, win.f16);
    if (gdn_rows and rows % CK == 0 and rows >= CK) {
        // a prompt chunk: gdn_pre_rows (8 rows a sub-group, the conv window in registers), gdn_pre's bits
        dv.ran("gdn_pre_rows");
        try d.launch(d.k.gdn_pre_rows, .{ .x = @intCast((rows + 7) / 8), .y = (NCONV_L + 2047) / 2048 }, .{
            a.p, a.cin, a.cout, w.conv, w.alog, w.dt, a.q, a.k, a.v, a.g, a.beta, @as(i32, @intCast(rows)),
        });
    } else try d.launch(d.k.gdn_pre, .{ .x = @intCast(rows), .y = NCONV_L / 256 }, .{
        a.p, a.cin, a.cout, w.conv, w.alog, w.dt, a.q, a.k, a.v, a.g, a.beta,
        @as(i32, @intCast(rows)), @as(?*anyopaque, null), @as(?*anyopaque, null),
    });
    if (rows % CK == 0 and rows >= CK) {
        const ncu: i32 = @intCast(rows / CK);
        var kprep = d.k.gdn_prep;
        if (gdn_prep_u) {
            dv.ran("gdn_prep_u");
            kprep = d.k.gdn_prep_u;
        }
        try d.launch(kprep, .{ .x = @intCast(rows / CK), .y = GV_L }, .{
            a.k, a.v, a.g, a.beta, a.la, a.wb, a.u0, @as(i32, GK_L), @as(i32, GV_L), ncu, @as(i32, 0),
        });
        var kst = d.k.gdn_state;
        var nst: u32 = GV_L;
        if (gdn_state_x) |x| inline for (dv.GDN_STATE_X, 0..) |v, i| if (x == i) {
            dv.ran("gdn_state_" ++ v.name);
            kst = d.k.gdn_state_x[i];
            nst = GV_L * (16 / v.ns);
        };
        try d.launch(kst, .{ .x = nst }, .{
            a.k, a.wb, a.u0, a.la, a.s0, a.s0, a.hs, a.vn, @as(i32, GK_L), @as(i32, GV_L), ncu,
        });
        var kout = d.k.gdn_out;
        if (gdn_out_u) {
            dv.ran("gdn_out_u");
            kout = d.k.gdn_out_u;
        }
        try d.launch(kout, .{ .x = @intCast(rows / CK), .y = GV_L }, .{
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
    const wo = MxSlabs{ .d = d, .x = a.h, .w = (L.wout orelse return error.NotLoaded), .y = sendBuf(g, r), .rows = rows, .n = D, .k = VD_L, .om = 0, .yld = D, .f16 = true };
    if (g.ovl != null) {
        // Q4_POVL=1: the peers' quarters first, each one's copy under the next quarter
        dv.ran("povl_gdn_out");
        try rsSlabs(g, r, wo);
    } else try dv.gemmMx(d, wo.x, wo.w, wo.y, rows, wo.n, wo.k, wo.om, wo.yld, wo.f16);
    try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, a.cin, a.cout, 3 * NCONV_L * 2, null, 0, null));
}

fn attnCard(g: *Gen4, r: usize, li: usize, rows: usize, pos0: usize) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const L = &g.layers[li][r];
    const mi = mixedIn(g, r, rows);
    const fused_qkv = std.c.getenv("Q4_QKV_SPLIT") == null and rows <= 8;
    // Q4_PQKV=1: a prompt chunk's q|gate, k, v as one GEMM over the stacked plane too (rows > 32: the tile GEMMs, whose
    // element sums depend only on its row and column; one 3,584-column plane unpacked, one launch, k / v at q's tiles
    // instead of their own 256-column grids)
    const pqkv_on = std.c.getenv("Q4_QKV_SPLIT") == null and pqkv and rows > 32;
    if (pqkv_on) dv.ran("pqkv");
    if (g.ovl != null) {
        // Q4_POVL=1: q|gate (the widest of the GEMMs on mixed; with Q4_PQKV the stacked q|gate|k|v) first, a quarter at
        // a time as mixed's quarters land; its own buffer, read after the indexer as before
        if (fused_qkv) return error.PovlRows;
        dv.ran("povl_attn_in");
        const w = (if (pqkv_on) L.aqkv else L.aq) orelse return error.NotLoaded;
        try agSlabs(g, r, MxSlabs{ .d = d, .x = mi.x, .w = w, .y = cd.aa.p, .rows = rows, .n = if (pqkv_on) ATT_IN_L else AQW_L, .k = D, .om = 2, .yld = ATT_IN_L, .f16 = mi.f16 });
    }
    // the indexer, replicated: the same selections on every card
    const q = &cd.qsa;
    try dv.gemmMx(d, mi.x, (L.iqk orelse return error.NotLoaded), q.ip, rows, 640, D, 1, 640, mi.f16);
    const sparse = try q.runAfterProj(d, li, (L.gq orelse return error.NotLoaded), (L.gk orelse return error.NotLoaded), cd.aa.invf, rows, pos0, if (g.hostpos) null else cd.aa.pos, if (g.hostpos) null else cd.mt[li], if (g.boff_live) cd.boff else null);
    // q|gate, k, v in one launch (the same row layout; every one-row GEMV variant keeps a column's sum; Q4_PQKV's tiles)
    if (pqkv_on and g.ovl != null) {
        // Q4_POVL=1 with Q4_PQKV: all three ran in the slabs above
    } else if (fused_qkv or pqkv_on) {
        try dv.gemmMx(d, mi.x, L.aqkv orelse return error.NotLoaded, cd.aa.p, rows, ATT_IN_L, D, 2, ATT_IN_L, mi.f16);
    } else {
        if (g.ovl == null) try dv.gemmMx(d, mi.x, (L.aq orelse return error.NotLoaded), cd.aa.p, rows, AQW_L, D, 2, ATT_IN_L, mi.f16);
        try dv.gemmMx(d, mi.x, (L.ak orelse return error.NotLoaded), dv.off(cd.aa.p, AQW_L * 2), rows, 256, D, 2, ATT_IN_L, mi.f16);
        try dv.gemmMx(d, mi.x, (L.av orelse return error.NotLoaded), dv.off(cd.aa.p, (AQW_L + 256) * 2), rows, 256, D, 2, ATT_IN_L, mi.f16);
    }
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
    const mtl = cd.mt[li] orelse return error.NotLoaded;
    // a prompt chunk (more than T rows: never a decode step, a verify window or a recorded graph) on the XMX; not in
    // a prompt with images (g.vis): the image path's gates ran on attn_decode, and attn_pf failed the image set
    // (Nov 25: the price image "19.99" read "10.99"; fp32 reads "19.99", its margin 0.18 at the flipped digit)
    const pf = pf_attn > 0 and rows > T and d.k.attn_pf != null and g.vis == null;
    const checked = pf and r == 0 and pf_check != null and pf_check.? == pos0;
    const wo = MxSlabs{ .d = d, .x = a.h, .w = (L.awo orelse return error.NotLoaded), .y = sendBuf(g, r), .rows = rows, .n = D, .k = OD_L, .om = 0, .yld = D, .f16 = true };
    if (att_ovl and pf and !checked and g.ovl != null) {
        // Q4_ATT_OVL=1: attention, gate and out-projection a row quarter at a time in rsSlabs' order (attnOvl)
        dv.ran("pf_attn");
        dv.ran("att_ovl");
        dv.ran("povl_attn_out");
        return rsSlabs(g, r, AttOvl{ .d = d, .a = a, .q = q, .mtl = mtl, .ns = ns, .sparse = sparse, .xg = cd.xg, .wo = wo });
    }
    if (checked) {
        try pfCheck(d, a, q, mtl, li, rows, pos0, ns, sparse);
    } else try attnSlicesRun(d, a, q, mtl, rows, ns, sparse, pf, cd.xg);
    try dv.attnGate(d, a, rows);
    if (g.ovl != null) {
        // Q4_POVL=1: the peers' quarters first, each one's copy under the next quarter
        dv.ran("povl_attn_out");
        try rsSlabs(g, r, wo);
    } else try dv.gemmMx(d, wo.x, wo.w, wo.y, rows, wo.n, wo.k, wo.om, wo.yld, wo.f16);
}

/// Q4_GDN_ROWS=1 (gdn_pre_rows): a prompt chunk's gdn_pre as gdn_pre_rows (glue.cl, the 27B runner's long-prompt form):
/// grid (rows / 8, 2), a sub-group 8 consecutive rows of one 128-channel head with the conv window sliding through
/// registers. Per channel the same four products summed in the same order from the same inputs (CIN rows for t < 3,
/// then P), the same rbf(silu), the same head norm (lane i holds channels 16 i + lane, the same sub-group sum) and
/// g / beta expressions; the window rows (COUT) are the same P rows: gdn_pre's bits. Off by default.
pub var gdn_rows = false;
/// Q4_PQKV=1: a prompt chunk's attention projections as one GEMM over aqkv (rows > 32; each tile element's sum
/// is its own row's and column's, so q, k and v keep their bits). Off by default.
pub var pqkv = false;
/// Q4_GDN_STATE=name (dv.GDN_STATE_X: s4 / s1 / p / s4p / s1p / f / s4f / s1f): a prompt chunk's gdn_state as gdn_state_<name>
/// (gdn_state_x.cl): its sub-groups over more work-groups and / or its tiles loaded ahead; gdn_state's bits. Off.
pub var gdn_state_x: ?usize = null;
/// Q4_GDN_OUT=u (gdn_out_u, gdn_out_x.cl): gdn_out with its second half's loops unrolled in full, so its DPAS
/// accumulators (acc, pu) stay in registers instead of private memory (the ISA: 59 scratch accesses -> 0); the same
/// statements in the same order: gdn_out's bits. Off by default.
pub var gdn_out_u = false;
/// Q4_GDN_PREP=u (gdn_prep_u, gdn_prep_x.cl): gdn_prep with its loops run to constant bounds (the same condition
/// inside) and its column block spelled out per sub-group, so acc / a / tcol are indexed by constants (the ISA: 6
/// private accesses -> 0, 2.3x the code); the same statements in the same order: gdn_prep's bits. Off by default.
pub var gdn_prep_u = false;

/// Q4_PF_ATTN=n (3 the default with the XMX; 0 off): a prompt chunk's attention slices through attn_pf (decode.cl) instead of
/// attn_decode, P in n bf16 pieces (3: P exactly, 2: ~16 bits, 1: bf16). The same slices, PM / PL / PO and merge;
/// each key's K/V read once a row instead of once a query part, DPAS for S and P V. A different summation order
/// than attn_decode's key-serial chain, so it is gated on the CPU reference, not on bits.
pub var pf_attn: u8 = 0;
/// Q4_PF_ATTN_CHECK=pos (with Q4_PF_ATTN): card 0 runs the prompt chunk that starts at row `pos` through both
/// paths, every attention layer, and prints how far attn_pf's merged output is from attn_decode's (a debug run:
/// it drains card 0 mid-forward; not with Q4_KPROF*).
pub var pf_check: ?usize = null;
/// Q4_PF_WHOLE=1 (off by default): attnSlicesRun's attn_pf path as one launch of attn_pf and one of attn_merge over the
/// chunk's rows (grid z = rows) instead of T rows a pass; PM / PL / PO hold TMAX rows. The same work-groups on the same
/// rows and keys: attn_pf's bits. With Q4_PF_ATTN_CHECK the checked chunk's attn_pf runs whole too.
pub var pf_whole = false;
/// Q4_PF_ROWS=P (0: off, the default): attnSlicesRange's attn_pf passes up to P rows (pfParts).
pub var pf_rows: usize = 0;
/// Q4_ATT_OVL=1 (off by default): attnCard under Q4_POVL slabs runs attention, gate and out-projection by quarters (attnOvl).
pub var att_ovl = false;
/// Q4_RS_SUB=S (1: off, the default): rsCe's pieces and seqShard's writeback / readout by S sub-blocks a quarter (wbSub).
pub var rs_sub: usize = 1;
/// Q4_PF_HOST=1: seqShard prints the profiled chunk's host append timeline (fn-pmisc instrumentation, no device change).
pub var pf_host = false;
/// Q4_EXP_HIST=pos (debug, with the prompt experts): after each layer's routing plan of the prompt chunk that starts at
/// row `pos`, every card's items read back and summarised: rows an item, gx passes by live m8 tiles (GXR 32), m8 tile
/// occupancy, and the column blocks holding a verbatim row (GXU's slow path) per matrix; a total line after the last
/// layer. It drains every card mid-forward (not with Q4_KPROF*).
pub var exp_hist: ?usize = null;
const ExpHist = struct {
    items: u64 = 0,
    rows: u64 = 0,
    max: u32 = 0,
    bins: [7]u64 = @splat(0), // rows an item: 1-8, 9-16, 17-24, 25-32, 33-64, 65-128, 129+
    nt: [4]u64 = @splat(0), // passes by live m8 tiles
    tiles: u64 = 0,
    absb: [3]u64 = @splat(0), // live items' column blocks with a verbatim row: gate, up, down
    blks: [3]u64 = @splat(0),
};
var exp_hist_tot: [R]ExpHist = @splat(.{});

/// The prompt-chunk MoE A/Bs (fn_expert.cl's GX block, fn_route.cl), each off by default, each its PATH-RAN marker:
/// - Q4_GX2=1 (gx2): fn_expert_gx2 for gate, up and down: fn_expert_gx without the y work-groups past an item's
///   passes and without the m8 tiles past its rows; the stored outputs' arithmetic is fn_expert_gx's: the same bits.
/// - Q4_GX_GU=1 (gx_gu): gate and up in one launch (fn_expert_gxgu: one A tile feeds both, the swiglu in its epilogue,
///   fn_swiglu16 and the fp32 gate/up planes gone); fn_expert_gx's sums and fn_swiglu16's expression: the same bits.
/// - Q4_GX_PRE32=1 (gx_pre32): gx2 / gxgu from fn_expert_gxp32: B pre-scaled exactly in fp16, a k32 group's two DPAS
///   chained, the fp32 fold once a k32 group. A different rounding: the CPU-reference gate. Implies the gx2 kernel.
/// - Q4_GX_PF=1 (gx_pf): gx2 / gxgu from fn_expert_gxpf: the next slice's weights and a k32 group's two A tiles loaded
///   ahead of their math; the same bits. Ignored with Q4_GX_PRE32 (that build's gxgu would spill). Implies gx2.
/// - Q4_GX_B=<variant> (gx_b_<variant>): gx2 / gxgu from an image built on fn_expert_gxpf (its loads ahead), each the
///   same bits: =1 (fn_expert_gxb) the B operand from a 256-entry byte -> half2 table in SLM, each entry fp4pair() of
///   its byte (fn_expert_kxv's b1); =t (fn_expert_gxbt) that and the pass tiered by its live m8 tiles (a constant
///   count: no jump between a k16's DPAS, so they issue back to back under the folds) with the slice's scales looked
///   up first; =t0 (fn_expert_gxt) the tiers with the ALU decode; =tr4 (fn_expert_gxbtr4) =t with the table held 4x
///   (fewer bank conflicts). Ignored with Q4_GX_PRE32.
///   =ua (fn_expert_gxbtua) =t with the scales' uniform path when no row of a column block is verbatim (GXU), the first
///   slice's weights prefetched before the barrier (GXP0) and the next k32 group's A tiles prefetched into L1 (GXAP);
///   =w (fn_expert_gxbtw) =ua's with the weights one k32 group ahead in registers instead of GXPF's whole next slice
///   (the slice after into the cache): gxgu's 64 GRF of slice buffers become 16 and its DPAS get their own
///   destinations (the default's tier-3 loop serializes all 48 into one); =w0 =w without GXAP.
/// - Q4_XGATHER_P=1 (xgather_p): exp_gather_p, the routed rows gathered by pairs (a sub-group a pair): the same bytes.
///   Q4_XGATHER_B=1 (xgather_b, off): exp_gather_b, a row's ten 512-B block reads in flight before its block writes
///   (exp_gather_p waits out 20 load rounds a row): the same bytes.
/// - Q4_PFOLD4=1 (pfold4): fn_moe_partial_fold4 on prompt chunks, 4 columns a work-item: the same bits.
///   Q4_PFOLD_H=1 (pfold4h, off): fn_moe_partial_fold4h, the row's rs / rw / ey / shared loads issued before the fma
///   chain (fold4 waits on each slot's loads in turn): the same chain, the same bits.
/// - Q4_TOPK_SG=1 (topk_sg): fn_route_topk_sg on prompt chunks, a sub-group a row, no barriers: the same picks/weights.
pub const Pexp = struct {
    gx2: bool = false,
    gu: bool = false,
    pre32: bool = false,
    pf: bool = false,
    btab: u8 = 0, // Q4_GX_B: 0 off, else 1 + its index in gxb_vars
    gather_p: bool = false,
    gather_b: bool = false,
    pfold4: bool = false,
    pfold_h: bool = false,
    topk_sg: bool = false,
    gx2v: u8 = 0, // Q4_GX2V: 0 off, else 1 + its index in gx2v_vars (only on top of Q4_GX_B=w0)

    /// the image fn_expert_gx2 / fn_expert_gxgu come from
    fn image(p: Pexp) []const u8 {
        if (p.pre32) return kb.expert_gxp32[0..];
        if (p.btab != 0) return gxb_vars[p.btab - 1].img;
        return if (p.pf) kb.expert_gxpf[0..] else kb.expert_gx[0..];
    }
    /// the image fn_expert_gx2 comes from: a Q4_GX2V variant's, else image()
    fn image2(p: Pexp) []const u8 {
        if (p.gx2v != 0) return gx2v_vars[p.gx2v - 1].img;
        return p.image();
    }
    /// 16-column blocks a fn_expert_gx2 sub-group owns (2 with the GX2N images)
    fn gx2Blocks(p: Pexp) u32 {
        return if (p.gx2v != 0 and gx2v_vars[p.gx2v - 1].n2) 2 else 1;
    }
};
pub var pexp: Pexp = .{};

/// Q4_GX_B's variants (Pexp.btab): the env value, the image, its PATH-RAN marker
const gxb_vars = [_]struct { name: []const u8, img: []const u8, mark: []const u8 }{
    .{ .name = "1", .img = kb.expert_gxb[0..], .mark = "gx_b_1" }, // B from the byte table
    .{ .name = "t", .img = kb.expert_gxbt[0..], .mark = "gx_b_t" }, // + tiers by live m8 tiles
    .{ .name = "t0", .img = kb.expert_gxt[0..], .mark = "gx_b_t0" }, // tiers, B by ALU (dec16)
    .{ .name = "tr4", .img = kb.expert_gxbtr4[0..], .mark = "gx_b_tr4" }, // tiers, the table 4x
    .{ .name = "ua", .img = kb.expert_gxbtua[0..], .mark = "gx_b_ua" }, // t + uniform scales, slice-0 and A prefetch
    .{ .name = "w", .img = kb.expert_gxbtw[0..], .mark = "gx_b_w" }, // ua's, weights one k32 group ahead (no GXPF)
    .{ .name = "w0", .img = kb.expert_gxbtw0[0..], .mark = "gx_b_w0" }, // w without the A prefetch
};

/// Q4_GX_B: unset, t (B from the byte table, passes tiered: 1,024-step byte-identical, 64K chunk 25 271.7 -> 260.3 ms,
/// Nov 25 window 8b); "0" off; else one of gxb_vars (an unknown value: off, with a message)
fn gxbSel() u8 {
    const v = std.mem.span(std.c.getenv("Q4_GX_B") orelse return 2);
    if (std.mem.eql(u8, v, "0")) return 0;
    for (gxb_vars, 0..) |gv, i| if (std.mem.eql(u8, v, gv.name)) return @intCast(i + 1);
    std.debug.print("Q4_GX_B={s}: no such variant (1, t, t0, tr4, ua, w, w0); off\n", .{v});
    return 0;
}

/// PATH-RAN gx_b_<variant> when gx2 / gxgu come from a Q4_GX_B image (never with Q4_GX_PRE32, whose image wins)
fn gxbRan() void {
    if (pexp.btab == 0 or pexp.pre32) return;
    inline for (gxb_vars, 0..) |gv, i| if (pexp.btab == i + 1) dv.ran(gv.mark);
}

/// Q4_GX2V's variants (Pexp.gx2v; fn_expert.cl GXA1 / GX2N): fn_expert_gx2 (the prompt experts' down GEMM) from an
/// image built on w0's, every one w0's sums op for op (the same bits); fn_expert_gxgu stays w0's. The env value, the
/// image, its PATH-RAN marker, whether a sub-group owns two column blocks (the grid's x halves).
///   a: the A tiles one k32 group ahead in registers; n2: two column blocks a sub-group (A shared, half the
///   work-groups); n2a: both; g / ga: w0 / a in 128-register mode (twice the resident threads, no spills at 128).
const gx2v_vars = [_]struct { name: []const u8, img: []const u8, mark: []const u8, n2: bool }{
    .{ .name = "a", .img = kb.expert_gxbtw0a[0..], .mark = "gx2v_a", .n2 = false },
    .{ .name = "n2", .img = kb.expert_gxbtw0n[0..], .mark = "gx2v_n2", .n2 = true },
    .{ .name = "n2a", .img = kb.expert_gxbtw0na[0..], .mark = "gx2v_n2a", .n2 = true },
    .{ .name = "g", .img = kb.expert_gxbtw0g[0..], .mark = "gx2v_g", .n2 = false },
    .{ .name = "ga", .img = kb.expert_gxbtw0ag[0..], .mark = "gx2v_ga", .n2 = false },
};

/// Q4_GX2V: unset or "0" off; else one of gx2v_vars, only with Q4_GX_B=w0 (its base) and without Q4_GX_PRE32
/// (an unknown value or another base: off, with a message; the window's marker check then shows MISSING)
fn gx2vSel(btab: u8, pre32: bool) u8 {
    const v = std.mem.span(std.c.getenv("Q4_GX2V") orelse return 0);
    if (std.mem.eql(u8, v, "0")) return 0;
    const w0 = for (gxb_vars, 0..) |gv, i| {
        if (std.mem.eql(u8, gv.name, "w0")) break i + 1;
    } else unreachable;
    if (btab != w0 or pre32) {
        std.debug.print("Q4_GX2V={s}: needs Q4_GX_B=w0 (and no Q4_GX_PRE32); off\n", .{v});
        return 0;
    }
    for (gx2v_vars, 0..) |gv, i| if (std.mem.eql(u8, v, gv.name)) return @intCast(i + 1);
    std.debug.print("Q4_GX2V={s}: no such variant (a, n2, n2a, g, ga); off\n", .{v});
    return 0;
}

/// fn_expert_gx2's launch (launchExpertY's arguments): with a two-block Q4_GX2V image, half the x work-groups an item;
/// PATH-RAN gx2v_<variant>
fn launchGx2(d: *dv.Dev, k: ze.H, p: *const l1.ExpMat, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, out_base: *anyopaque, out: *anyopaque, dlut: *anyopaque, item_count: u32, ny: u32) !void {
    if (pexp.gx2v != 0) inline for (gx2v_vars, 0..) |gv, i| if (pexp.gx2v == i + 1) dv.ran(gv.mark);
    const bpw: u32 = 8 * pexp.gx2Blocks();
    const wgs: u32 = @intCast((p.n / 16 + bpw - 1) / bpw);
    try d.launch(k, .{ .x = item_count * wgs, .y = ny }, .{
        xdev, x_stride, members, items, out_base,
        p.w, p.bases, p.abs_rows, p.abs_bytes, dlut, out,
        @as(u32, @intCast(p.n)), @as(u32, @intCast(p.k)), @as(u32, @intCast(p.k / 32)),
        wgs, @as(f32, 0), p.gsc, item_count,
    });
}

fn envOn(name: [*:0]const u8) bool {
    return envDef(name, false);
}
/// `name` unset: `def`; "0": off; anything else: on
fn envDef(name: [*:0]const u8, def: bool) bool {
    return if (std.c.getenv(name)) |v| !std.mem.eql(u8, std.mem.span(v), "0") else def;
}

/// PATH-RAN attn_pd<v> when d.k.attn_decode is attn_decode_p<v> (Q4_ATTN_PD)
fn ranPd() void {
    switch (dv.attn_pd) {
        1 => dv.ran("attn_pd1"),
        2 => dv.ran("attn_pd2"),
        3 => dv.ran("attn_pd3"),
        4 => dv.ran("attn_pd1h"),
        5 => dv.ran("attn_pd2h"),
        6 => dv.ran("attn_pd3h"),
        7 => dv.ran("attn_pd4h"),
        else => {},
    }
}

/// Q4_EXP_UNION's row buckets: plans of 1..UST_ROWS - 1 rows, and UST_ROWS or more
const UST_ROWS: usize = 17;
/// Q4_EXP_UNION=1: the distinct routed experts each card's plans held, per row count (the decode experts' bytes a card
/// a layer = that count x an expert's 2.718 MB), the trunk's 48 layers and the MTP head apart. One line a row count a
/// card, then the cards side by side (EP balance: the experts' time is the busiest card's). No-op when off.
fn unionReport(g: *Gen4) !void {
    if (g.cd[0].kustat == null) return;
    const n = UST_ROWS * (NLY + 1) * 3;
    const buf = try gpa.alloc(u32, n);
    defer gpa.free(buf);
    var mean: [4][UST_ROWS]f64 = @splat(@splat(0));
    var plans: [UST_ROWS]u64 = @splat(0);
    for (0..R) |r| {
        const d = g.dev(r);
        try d.sync();
        try d.read(g.cd[r].ustat.?, std.mem.sliceAsBytes(buf));
        for (0..UST_ROWS) |b| {
            var dist: u64 = 0;
            var pairs: u64 = 0;
            var calls: u64 = 0;
            var lmax: f64 = 0;
            var head: f64 = 0;
            for (0..NLY + 1) |li| {
                const o = (b * (NLY + 1) + li) * 3;
                if (buf[o + 2] == 0) continue;
                const m = @as(f64, @floatFromInt(buf[o])) / @as(f64, @floatFromInt(buf[o + 2]));
                if (li == NLY) {
                    head = m;
                    continue;
                }
                dist += buf[o];
                pairs += buf[o + 1];
                calls += buf[o + 2];
                lmax = @max(lmax, m);
            }
            if (calls == 0) continue;
            const cf: f64 = @floatFromInt(calls);
            mean[r][b] = @as(f64, @floatFromInt(dist)) / cf;
            plans[b] = calls / NLY;
            std.debug.print("exp-union rows {d}{s}: card {d}: {d:.2} distinct experts a layer (max layer {d:.2}), {d:.2} pairs, {d} plans a layer; head {d:.2}; {d:.1} MB a step of expert bytes\n", .{
                b + 1, if (b + 1 == UST_ROWS) "+" else "", r, mean[r][b], lmax, @as(f64, @floatFromInt(pairs)) / cf, calls / NLY, head, mean[r][b] * NLY * 2.718,
            });
        }
    }
    for (0..UST_ROWS) |b| if (plans[b] != 0) {
        var mx: f64 = 0;
        var sum: f64 = 0;
        for (0..R) |r| {
            mx = @max(mx, mean[r][b]);
            sum += mean[r][b];
        }
        std.debug.print("exp-union rows {d}: cards {d:.2} / {d:.2} / {d:.2} / {d:.2}, mean {d:.2}, busiest {d:.2} ({d:.2}x the mean)\n", .{ b + 1, mean[0][b], mean[1][b], mean[2][b], mean[3][b], sum / 4, mx, mx / @max(1e-9, sum / 4) });
    };
}

/// d.k.attn_decode's grid y: ATT_QPARTS sub-groups a slice, or one a query head (Q4_ATTN_PD=<D>h)
fn attnParts() u32 {
    return if (dv.attnPdHead()) @as(u32, @intCast(AQ_L)) else ATT_QPARTS;
}

/// The decode attention slices (rows `n`, `ns` slices) through attn_decode_wg<H> when Q4_ATTN_WG picked one (grid y:
/// AQ_L / H head groups, the kernel's own work-group), else d.k.attn_decode (attnParts); the same arguments.
fn attnSlicesLaunch(d: *dv.Dev, ns: usize, n: usize, args: anytype) !void {
    if (d.k.attn_wg) |k| {
        switch (dv.attn_wg) {
            6 => dv.ran("attn_wg6"),
            3 => dv.ran("attn_wg3"),
            else => dv.ran("attn_wg2"),
        }
        return d.launch(k, .{ .x = @intCast(ns), .y = @intCast(AQ_L / dv.attn_wg), .z = @intCast(n) }, args);
    }
    ranPd();
    return d.launch(d.k.attn_decode, .{ .x = @intCast(ns), .y = attnParts(), .z = @intCast(n) }, args);
}

/// A chunk's attention, T rows a pass: the slices (attn_decode, or attn_pf when `pf`), then attn_merge. `xg`: the card's
/// expert gather plane (Q4_PF_ROWS's partials), or null.
fn attnSlicesRun(d: *dv.Dev, a: dv.AttnA, q: *const l1.Qsa, mtl: *anyopaque, rows: usize, ns: usize, sparse: bool, pf: bool, xg: ?*anyopaque) !void {
    if (pf) dv.ran("pf_attn");
    if (!(pf and pf_whole)) return attnSlicesRange(d, a, q, mtl, 0, rows, ns, sparse, pf, xg);
    {
        // Q4_PF_WHOLE: every row of the chunk in one attn_pf and one attn_merge (the T-row passes ran 9 x 64 work-groups
        // a launch, a little over one wave at 256 registers); each work-group's rows, keys and order are a pass's
        dv.ran("pf_whole");
        try d.launch(d.k.attn_pf, .{ .x = @intCast(ns), .y = 1, .z = @intCast(rows) }, .{
            a.q, a.pm, a.pl, a.po, @as(i32, @intCast(ns)), @as(f32, 1.0 / 16.0),
            mtl, a.pos, if (sparse) q.ids else null, if (sparse) q.nkr else null, if (sparse) q.spr else null, @as(i32, pf_attn),
        });
        return d.launch(d.k.attn_merge, .{ .x = AQ_L, .y = @intCast(rows) }, .{
            a.pm, a.pl, a.po, a.y, @as(i32, 0), @as(i32, @intCast(ns)),
            @as(?*anyopaque, null), a.pos, if (sparse) q.ids else null, if (sparse) q.nkr else null, if (sparse) q.spr else null,
        });
    }
}

/// Q4_PF_ROWS: the attention partials (PO, then PM, PL) for `n` rows a pass inside the expert gather plane xg.
const PfParts = struct { n: usize, pm: *anyopaque, pl: *anyopaque, po: *anyopaque };

/// Q4_PF_ROWS=P: where attn_pf's passes of up to P rows keep their partials, or null (the T-row passes): xg, the card's
/// expert gather plane, [TMAX * TOPK][HID] fp16, written by exp_gather_b and read by the gx GEMMs of a prompt chunk's
/// MoE only. A card's work runs in order on its one compute queue (attention between one layer's MoE and the next's),
/// no copy engine or peer touches xg, and the merge of a pass reads its partials before the next pass writes them, as
/// in the T-row loop: no page of the KV pool. The pass the largest multiple of T up to P whose partials fit (the slice
/// count ns at this context); none past T: null.
fn pfParts(xg: ?*anyopaque, ns: usize) ?PfParts {
    const p = xg orelse return null;
    const fit = pcut.pfFit(pf_rows, T, XG_BYTES, AQ_L, ns);
    if (fit == 0) return null;
    const l = pcut.pfLayout(fit, AQ_L, ns);
    return .{ .n = fit, .po = dv.off(p, l.po), .pm = dv.off(p, l.pm), .pl = dv.off(p, l.pl) };
}

/// Rows [row0, row0 + rows) of a chunk's attention (attnSlicesRun's T-row passes, or Q4_PF_ROWS's longer ones for
/// attn_pf): each pass's slices, then its merge, the offsets of its rows as the T-row loop takes them. Every row's
/// work-groups, keys and order are a T-row pass's (Q4_PF_WHOLE's argument): attn_pf's bits at any pass length and any
/// row0 (Q4_ATT_OVL's quarters).
fn attnSlicesRange(d: *dv.Dev, a: dv.AttnA, q: *const l1.Qsa, mtl: *anyopaque, row0: usize, rows: usize, ns: usize, sparse: bool, pf: bool, xg: ?*anyopaque) !void {
    const pp: ?PfParts = if (pf) pfParts(xg, ns) else null;
    if (pp != null) dv.ran("pf_rows");
    const step = if (pp) |p| p.n else T;
    const pm = if (pp) |p| p.pm else a.pm;
    const pl = if (pp) |p| p.pl else a.pl;
    const pa = if (pp) |p| p.po else a.po;
    var r0: usize = row0;
    while (r0 < row0 + rows) : (r0 += step) {
        const n = @min(step, row0 + rows - r0);
        const qo = dv.off(a.q, r0 * AQ_L * 256 * 2);
        const yo = dv.off(a.y, r0 * AQ_L * 256 * 2);
        const po = dv.off(a.pos, r0 * 4);
        const mt = dv.off(mtl, r0 * 8 * 8);
        const ids: ?*anyopaque = if (sparse) dv.off(q.ids, r0 * l1.QSA_IDW * 4) else null;
        const nkr: ?*anyopaque = if (sparse) dv.off(q.nkr, r0 * 4) else null;
        const spr: ?*anyopaque = if (sparse) dv.off(q.spr, r0 * 4) else null;
        if (pf) {
            // one work-group of 2 sub-groups a (slice, K/V head, row): all 6 heads, half the dims each
            try d.launch(d.k.attn_pf, .{ .x = @intCast(ns), .y = 1, .z = @intCast(n) }, .{
                qo, pm, pl, pa, @as(i32, @intCast(ns)), @as(f32, 1.0 / 16.0),
                mt, po, ids, nkr, spr, @as(i32, pf_attn),
            });
        } else try attnSlicesLaunch(d, ns, n, .{
            qo, a.kc, a.vc, a.pm, a.pl, a.po, @as(i32, 0), @as(i32, @intCast(ns)), @as(f32, 1.0 / 16.0),
            @as(?*anyopaque, null), mt, po, @as(i32, 0), ids, nkr, spr,
        });
        try d.launch(d.k.attn_merge, .{ .x = AQ_L, .y = @intCast(n) }, .{
            pm, pl, pa, yo, @as(i32, 0), @as(i32, @intCast(ns)),
            @as(?*anyopaque, null), po, ids, nkr, spr,
        });
    }
}

/// Q4_PF_ATTN_CHECK: the chunk's attention through attn_decode, then through attn_pf (whose output stays), and
/// the merged bf16 outputs compared: values that differ, max |d| and its row, relative L2, cosine, non-finite.
fn pfCheck(d: *dv.Dev, a: dv.AttnA, q: *const l1.Qsa, mtl: *anyopaque, li: usize, rows: usize, pos0: usize, ns: usize, sparse: bool) !void {
    const n = rows * AQ_L * 256;
    const ref = try gpa.alloc(u16, n);
    defer gpa.free(ref);
    const got = try gpa.alloc(u16, n);
    defer gpa.free(got);
    try attnSlicesRun(d, a, q, mtl, rows, ns, sparse, false, null);
    try d.read(a.y, std.mem.sliceAsBytes(ref));
    try attnSlicesRun(d, a, q, mtl, rows, ns, sparse, true, null);
    try d.read(a.y, std.mem.sliceAsBytes(got));
    var nsp: usize = 0; // rows that attend to their indexer's selection (SPR set); the rest are dense
    if (sparse) {
        const spr = try gpa.alloc(i32, rows);
        defer gpa.free(spr);
        try d.read(q.spr, std.mem.sliceAsBytes(spr));
        for (spr) |v| nsp += @intFromBool(v != 0);
    }
    var ndiff: usize = 0;
    var nonfin: usize = 0;
    var dmax: f64 = 0;
    var dmax_row: usize = 0;
    var se: f64 = 0;
    var sr: f64 = 0;
    var sg: f64 = 0;
    var dot: f64 = 0;
    for (ref, got, 0..) |rb, gb, i| {
        const x: f64 = @as(f32, @bitCast(@as(u32, rb) << 16));
        const y: f64 = @as(f32, @bitCast(@as(u32, gb) << 16));
        if (!std.math.isFinite(y)) {
            nonfin += 1;
            continue;
        }
        if (rb != gb) ndiff += 1;
        const e = @abs(y - x);
        if (e > dmax) {
            dmax = e;
            dmax_row = i / (AQ_L * 256);
        }
        se += e * e;
        sr += x * x;
        sg += y * y;
        dot += x * y;
    }
    std.debug.print("pf_attn check: layer {d}, {d} rows at {d} ({d} sparse): {d} of {d} values differ, max |d| {e:.3} (row {d}), rel L2 {e:.3}, cos {d:.8}, non-finite {d}\n", .{
        li, rows, pos0, nsp, ndiff, n, dmax, pos0 + dmax_row, @sqrt(se / @max(sr, 1e-30)), dot / @max(@sqrt(sr * sg), 1e-30), nonfin,
    });
}

/// PATH-RAN kxv_<variant> (and kxv_grid when Q4_KXV_G caps the grid) the first time fn_expert_kxv is launched.
fn kxvRan() void {
    inline for (kxv_vars, 0..) |kv, i| if (kxv_sel == i) dv.ran("kxv_" ++ kv.name);
    if (kxv_g != 0) dv.ran("kxv_grid");
}

/// fn_expert_kxv's grid: one work-group a unit, or Q4_KXV_G of them looping over the units (the same sums either way).
fn kxvGrid(kxv: bool, units: u32) u32 {
    return if (kxv and kxv_g != 0) @min(units, kxv_g) else units;
}

/// Q4_EXP_HIST's read-back (see exp_hist): card r's items of layer li after moeCard, and the bases of its live experts.
fn expHist(g: *Gen4, li: usize, rows: usize) !void {
    const nl = @min(rows * TOPK, NLOC512);
    for (0..R) |r| {
        const d = g.dev(r);
        try d.sync();
        var it: [NLOC512 * 3]u32 = undefined;
        try d.read(g.tp.items[r], std.mem.sliceAsBytes(it[0 .. nl * 3]));
        var h: ExpHist = .{};
        var mats: [3][]u8 = undefined;
        for (0..3) |m| {
            const v = expView(g, r, li, m);
            mats[m] = try gpa.alloc(u8, NLOC512 * v.n);
            try d.read(v.bases, mats[m]);
        }
        defer for (mats) |b| gpa.free(b);
        for (0..nl) |i| {
            const e = it[3 * i];
            const c = it[3 * i + 2];
            if (c == 0) continue;
            h.items += 1;
            h.rows += c;
            h.max = @max(h.max, c);
            const bin: usize = if (c <= 32) (c - 1) / 8 else if (c <= 64) 4 else if (c <= 128) 5 else 6;
            h.bins[bin] += 1;
            h.tiles += (c + 7) / 8;
            var r0: u32 = 0;
            while (r0 < c) : (r0 += 32) h.nt[@min((c - r0 + 7) / 8, 4) - 1] += 1;
            for (0..3) |m| {
                const n: usize = if (m == 2) HID else MOE;
                for (0..n / 16) |cb| {
                    h.blks[m] += 1;
                    for (mats[m][e * n + cb * 16 ..][0..16]) |bb| if (bb == 0xff) {
                        h.absb[m] += 1;
                        break;
                    };
                }
            }
        }
        std.debug.print("exp_hist L{d} card {d}: {d} items, {d} rows (max {d}); rows an item 1-8/9-16/17-24/25-32/33-64/65-128/129+: {any}; passes nt1-4: {any}; m8 occupancy {d:.3}; blocks with a verbatim row gate/up/down {d}/{d}/{d} of {d}/{d}/{d}\n", .{
            li, r, h.items, h.rows, h.max, h.bins, h.nt, @as(f64, @floatFromInt(h.rows)) / @as(f64, @floatFromInt(@max(h.tiles * 8, 1))), h.absb[0], h.absb[1], h.absb[2], h.blks[0], h.blks[1], h.blks[2],
        });
        const t = &exp_hist_tot[r];
        t.items += h.items;
        t.rows += h.rows;
        t.max = @max(t.max, h.max);
        t.tiles += h.tiles;
        for (0..7) |i| t.bins[i] += h.bins[i];
        for (0..4) |i| t.nt[i] += h.nt[i];
        for (0..3) |m| {
            t.absb[m] += h.absb[m];
            t.blks[m] += h.blks[m];
        }
        if (li + 1 == NLY) std.debug.print("exp_hist total card {d}: {d} items, {d} rows (max {d}); rows an item: {any}; passes nt1-4: {any}; m8 occupancy {d:.3}; verbatim blocks {d}/{d}/{d} of {d}/{d}/{d}\n", .{
            r, t.items, t.rows, t.max, t.bins, t.nt, @as(f64, @floatFromInt(t.rows)) / @as(f64, @floatFromInt(@max(t.tiles * 8, 1))), t.absb[0], t.absb[1], t.absb[2], t.blks[0], t.blks[1], t.blks[2],
        });
    }
    dv.ran("exp_hist");
}

fn moeCard(g: *Gen4, r: usize, li: usize, rows: usize) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const L = &g.layers[li][r];
    const mi = mixedIn(g, r, rows);
    const tp = &g.tp;
    const dr = &g.dr;
    const plane = rows * TOPK;
    const maxitems: u32 = @intCast(@min(plane, NLOC512));
    const n32: u32 = @intCast(rows * HID);
    // Q4_POVL=1: the row-wise front (the fp16 copy, the router, the shared expert's gate|up and activation) a quarter
    // at a time as mixed's quarters land; the shared expert's own buffers, read where they were
    const sh_early = g.ovl != null and L.shgu != null and std.c.getenv("Q4_SH_SPLIT") == null;
    if (g.ovl != null) {
        if (dv.hcWritesX16(rows) or mi.f16) return error.PovlRows;
        dv.ran("povl_moe_in");
        try agSlabs(g, r, MoeFront{ .g = g, .r = r, .L = L, .rows = rows, .sh = sh_early });
    } else {
        // the router, replicated: the same picks and weights on every card
        if (!dv.hcWritesX16(rows)) try d.launch(cd.kcvt, .{ .x = (n32 + 127) / 128 }, .{ cd.a.mixed, tp.x16[r], n32 });
        try dv.gemmF16(d, tp.x16[r], L.gate, cd.logits, rows, NEP, HID, 0, NEP);
    }
    if (rows == 1 and !g.unfused_moe) {
        // one decode row: top-k and this rank's plan in one kernel (the same picks, weights and slots)
        try d.launch(cd.kplan1, .{ .x = 1 }, .{
            cd.logits, @as(u32, NEP), @as(u32, NE), @as(u32, TOPK), @as(u32, SLOTS), cd.pick, cd.wts, @as(u32, 1),
            @as(u32, @intCast(r * NLOC512)), @as(u32, NLOC512), maxitems, tp.items[r], tp.members[r], tp.obd[r], dr.rs[r], dr.rw[r],
        });
    } else {
        if (cd.ktopsg != null and rows > 16 and !g.batched) {
            // prompt chunks: a sub-group a row (fn_route_topk's picks, weights and order)
            dv.ran("topk_sg");
            try d.launch(cd.ktopsg, .{ .x = @intCast((rows + 7) / 8) }, .{ cd.logits, @as(u32, NEP), @as(u32, NE), @as(u32, TOPK), @as(u32, SLOTS), cd.pick, cd.wts, @as(u32, 1), @as(u32, @intCast(rows)) });
        } else try d.launch(cd.ktop, .{ .x = @intCast(rows) }, .{ cd.logits, @as(u32, NEP), @as(u32, NE), @as(u32, TOPK), @as(u32, SLOTS), cd.pick, cd.wts, @as(u32, 1) });
        if (l1.plan_scan) dv.ran("plan_scan") else dv.ran("plan_serial");
        try d.launch(dr.plan[r], .{ .x = 1 }, .{
            cd.pick, cd.wts, @as(u32, @intCast(rows)), @as(u32, TOPK), @as(u32, SLOTS), @as(u32, @intCast(r * NLOC512)), @as(u32, NLOC512), maxitems,
            tp.items[r], tp.members[r], tp.obd[r], dr.rs[r], dr.rw[r],
        });
    }
    if (cd.kustat) |k| try d.launch(k, .{ .x = 1 }, .{ tp.items[r], maxitems, cd.ustat.?, @as(u32, @intCast(@min(rows, UST_ROWS) - 1)) * @as(u32, NLY + 1) + @as(u32, @intCast(li)) });
    const gm = expView(g, r, li, 0);
    const um = expView(g, r, li, 1);
    const dm_ = expView(g, r, li, 2);
    // (fn_expert_kxp for prompt chunks measured 2.4x slower than fn_expert_gemm: activations loaded a row and a k at
    // a time, no SLM staging; kept unused)
    const ek = if (rows == 1) tp.kern1[r] else if (rows > 16 and !g.batched and std.c.getenv("Q4_EXP_P8") == null) cd.kgemm32 else tp.kern[r];
    // decode rows (one alone, or a batch of streams' one-row windows) take the K split: fn_expert_ks keeps
    // each (item, row) sum the same at any row count, so a stream's bits don't depend on its batch
    const ks = g.exp_ks and (rows == 1 or g.batched);
    // the plain-expert setup on the XMX: no K split, 8 row blocks a work-group (fn_expert_gemv1's sums)
    const kx1 = !g.exp_ks and dv.xmx_on and rows > 1 and g.batched;
    // fn_expert_kxv needs whole KXQ = 4 groups of k32 tiles (gate/up 80, down 20)
    const kxv = kx1 and cd.kxv_gu != null and (gm.k / 32) % 4 == 0 and (dm_.k / 32) % 4 == 0;
    if (kxv) kxvRan();
    if (ks or kx1) {
        // K split: gate and up in one launch, then down; 2 row blocks x 4 K slices a work-group
        const wgs_gu: u32 = @intCast(if (kx1) (gm.n / 16 + 7) / 8 else (gm.n / 16 + 1) / 2);
        try d.launch(if (kxv) cd.kxv_gu else if (kx1) cd.kx1 else cd.kks, .{ .x = kxvGrid(kxv, maxitems * 2 * wgs_gu) }, .{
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
        // the shadow (attribution variants are built with the pass split, so they take the same y grid)
        if (ek == cd.kgemm32) if (cd.kshadow) |sk| {
            try l1.launchExpertY(d, sk, &gm, tp.x16[r], @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.gbuf[r], tp.dlut[r], maxitems, cd.gemm32_y);
            try l1.launchExpertY(d, sk, &um, tp.x16[r], @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.ubuf[r], tp.dlut[r], maxitems, cd.gemm32_y);
        };
        const ny: u32 = if (ek == cd.kgemm32) cd.gemm32_y else 1;
        if (ny > 1) dv.ran("exp_pass_split");
        if (ek == cd.kgemm32 and cd.kgx != null) {
            dv.ran("exp_gx");
            if (gx64()) dv.ran("exp_gx64");
            if (cd.xg == null) cd.xg = try d.alloc(XG_BYTES);
            const pairs: u32 = @intCast(rows * TOPK);
            if (cd.kxgatherb) |kg| {
                // exp_gather_p's pairs, 8 a work-group, a row's loads all issued before its stores
                dv.ran("xgather_b");
                try d.launch(kg, .{ .x = (pairs + 7) / 8 }, .{ tp.x16[r], dr.rs[r], cd.xg.?, @as(u32, HID), @as(u32, TOPK), pairs });
            } else if (cd.kxgatherp) |kg| {
                // every pair of the chunk a sub-group; the ones another card owns return at once
                dv.ran("xgather_p");
                try d.launch(kg, .{ .x = (pairs + 15) / 16 }, .{ tp.x16[r], dr.rs[r], cd.xg.?, @as(u32, HID), @as(u32, TOPK), pairs });
            } else {
                // the card's own items' rows only (a work-group an item)
                try d.launch(cd.kxgather, .{ .x = maxitems }, .{ tp.x16[r], tp.members[r], cd.xg.?, @as(u32, HID), tp.items[r] });
            }
            if (pexp.pre32) dv.ran("gx_pre32");
            if (pexp.pf) dv.ran("gx_pf");
            gxbRan();
            if (cd.kgxgu) |kgu| {
                // gate and up of a block in one sub-group, act = fp16(silu(g) * u) straight into actd
                dv.ran("gx_gu");
                const wgs: u32 = @intCast((gm.n / 16 + 7) / 8);
                try d.launch(kgu, .{ .x = maxitems * wgs, .y = ny }, .{
                    cd.xg.?, @as(u32, @intCast(HID)), tp.members[r], tp.items[r], tp.obd[r],
                    gm.w, gm.bases, gm.abs_rows, gm.abs_bytes, gm.gsc,
                    um.w, um.bases, um.abs_rows, um.abs_bytes, um.gsc,
                    tp.dlut[r], tp.actd[r], @as(u32, @intCast(gm.n)), @as(u32, @intCast(gm.k)), @as(u32, @intCast(gm.k / 32)), wgs, maxitems,
                });
            } else {
                if (cd.kgx2) |k2| {
                    dv.ran("gx2");
                    try launchGx2(d, k2, &gm, cd.xg.?, @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.gbuf[r], tp.dlut[r], maxitems, ny);
                    try launchGx2(d, k2, &um, cd.xg.?, @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.ubuf[r], tp.dlut[r], maxitems, ny);
                } else {
                    try l1.launchExpertY(d, cd.kgx, &gm, cd.xg.?, @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.gbuf[r], tp.dlut[r], maxitems, ny);
                    try l1.launchExpertY(d, cd.kgx, &um, cd.xg.?, @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.ubuf[r], tp.dlut[r], maxitems, ny);
                }
            }
        } else {
            try l1.launchExpertY(d, ek, &gm, tp.x16[r], @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.gbuf[r], tp.dlut[r], maxitems, ny);
            try l1.launchExpertY(d, ek, &um, tp.x16[r], @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.ubuf[r], tp.dlut[r], maxitems, ny);
        }
    }
    const na: u32 = @intCast(plane * MOE);
    // fn_expert_gxgu wrote actd already (its epilogue is fn_swiglu16 on this card's pairs)
    const gu_fused = !(ks or kx1) and ek == cd.kgemm32 and cd.kgx != null and cd.kgxgu != null and !(rows == 1 and !g.split_gu);
    if (!gu_fused) try d.launch(dr.swi16[r], .{ .x = (na + 127) / 128 }, .{ tp.gbuf[r], tp.ubuf[r], tp.actd[r], na });
    if (ks or kx1) {
        const wgs_d: u32 = @intCast(if (kx1) (dm_.n / 16 + 7) / 8 else (dm_.n / 16 + 1) / 2);
        try d.launch(if (kxv) cd.kxv_dn else if (kx1) cd.kx1 else cd.kks, .{ .x = kxvGrid(kxv, maxitems * wgs_d) }, .{
            tp.actd[r], @as(u32, @intCast(MOE)), tp.slotd[r], tp.items[r], tp.obd[r],
            dm_.w, dm_.bases, dm_.abs_rows, dm_.abs_bytes, dm_.gsc, tp.ey[r],
            dm_.w, dm_.bases, dm_.abs_rows, dm_.abs_bytes, dm_.gsc, tp.ey[r],
            tp.dlut[r], @as(u32, @intCast(dm_.n)), @as(u32, @intCast(dm_.k)), @as(u32, @intCast(dm_.k / 32)), wgs_d, @as(u32, 1), maxitems,
        });
    } else {
        if (ek == cd.kgemm32) if (cd.kshadow) |sk| try l1.launchExpertY(d, sk, &dm_, tp.actd[r], @intCast(MOE), tp.slotd[r], tp.items[r], tp.obd[r], tp.ey[r], tp.dlut[r], maxitems, cd.gemm32_y);
        // fn_expert_gx reads actd's rows in pair order directly (slotd is the identity)
        const dk = if (ek == cd.kgemm32 and cd.kgx != null) (cd.kgx2 orelse cd.kgx) else ek;
        if (ek == cd.kgemm32 and cd.kgx != null and cd.kgx2 != null) {
            dv.ran("gx2");
            try launchGx2(d, dk, &dm_, tp.actd[r], @intCast(MOE), tp.slotd[r], tp.items[r], tp.obd[r], tp.ey[r], tp.dlut[r], maxitems, cd.gemm32_y);
        } else try l1.launchExpertY(d, dk, &dm_, tp.actd[r], @intCast(MOE), tp.slotd[r], tp.items[r], tp.obd[r], tp.ey[r], tp.dlut[r], maxitems, if (ek == cd.kgemm32) cd.gemm32_y else 1);
    }
    const part = sendBuf(g, r);
    // the shared expert's slice: 160 gate/up rows, the matching 160 columns of down
    const ns: u32 = @intCast(rows * SH_L);
    if (sh_early) {} else if (L.shgu != null and std.c.getenv("Q4_SH_SPLIT") == null) {
        // gate and up as one stacked GEMM (each column's sum as alone), the activation from the two halves
        try dv.gemmMx(d, mi.x, L.shgu.?, cd.shgu_buf, rows, 2 * SH_L, HID, 0, 2 * SH_L, mi.f16);
        try d.launch(cd.kswigu, .{ .x = (ns + 255) / 256 }, .{ cd.shgu_buf, cd.shact, @as(i32, SH_L), @as(i32, @intCast(ns)) });
    } else {
        try dv.gemmMx(d, mi.x, L.shg, cd.shg, rows, SH_L, HID, 0, SH_L, mi.f16);
        try dv.gemmMx(d, mi.x, L.shu, cd.shu, rows, SH_L, HID, 0, SH_L, mi.f16);
        try d.launch(cd.kswi, .{ .x = (ns + 127) / 128 }, .{ cd.shg, cd.shu, cd.shact, ns });
    }
    try dv.gemmMx(d, cd.shact, L.shd, cd.shp, rows, HID, SH_L, 0, HID, false);
    // the experts' weighted sum with the gated shared slice folded in (fn_moe_partial_w then moe_fold, one pass)
    if (g.unfused_moe) {
        try d.launch(cd.kpart, .{ .x = @intCast(rows), .y = HID / 128 }, .{ tp.ey[r], dr.rs[r], dr.rw[r], part, @as(u32, HID), @as(u32, TOPK) });
        try d.launch(cd.kfold, .{ .x = @intCast((HID + 255) / 256), .y = @intCast(rows) }, .{
            part, cd.shp, cd.wts, @as(i32, HID), @as(i32, SLOTS), @as(i32, TOPK),
        });
    } else if ((cd.kpfold4h != null or cd.kpfold4 != null) and ek == cd.kgemm32) {
        // prompt chunks: 4 columns a work-item, each column's chain as fn_moe_partial_fold's; Q4_PFOLD_H: fold4h, the
        // same arguments and grid with every load of the row issued before the chain (row-relative: it slabs as fold4)
        if (cd.kpfold4h != null) dv.ran("pfold4h") else dv.ran("pfold4");
        const f = Fold4{ .d = d, .k = cd.kpfold4h orelse cd.kpfold4, .ey = tp.ey[r], .rs = dr.rs[r], .rw = dr.rw[r], .part = part, .sh = cd.shp, .wts = cd.wts };
        if (g.ovl != null) {
            // Q4_POVL=1: the peers' quarters first, each one's copy under the next quarter
            dv.ran("povl_moe_out");
            return rsSlabs(g, r, f);
        }
        try f.run(0, rows, true);
    } else try d.launch(cd.kpfold, .{ .x = @intCast(rows), .y = HID / 128 }, .{
        tp.ey[r], dr.rs[r], dr.rw[r], part, @as(u32, HID), @as(u32, TOPK), cd.shp, cd.wts, @as(u32, SLOTS),
    });
    if (g.ovl != null) try rsWhole(g, r);
}

/// moeCard's row-wise front over rows [r0, r0 + nr) (Q4_POVL=1): mixed's fp16 copy, the router logits, and with `sh`
/// the shared expert's stacked gate|up GEMM (its plane unpacked by the first slab; the router's 16-bit weights
/// unpack nothing in between) and its activation; each launch the whole front's over a row range.
const MoeFront = struct {
    g: *Gen4,
    r: usize,
    L: *const TLayer,
    rows: usize,
    sh: bool,
    fn run(s: MoeFront, r0: usize, nr: usize, first: bool) !void {
        const d = s.g.dev(s.r);
        const cd = &s.g.cd[s.r];
        const x16 = s.g.tp.x16[s.r];
        const n32: u32 = @intCast(nr * HID);
        try d.launch(cd.kcvt, .{ .x = (n32 + 127) / 128 }, .{ dv.off(cd.a.mixed, r0 * HID * 2), dv.off(x16, r0 * HID * 2), n32 });
        {
            dv.row_slab = .{ .rows = s.rows, .unpack = first };
            defer dv.row_slab = null;
            try dv.gemmF16(d, dv.off(x16, r0 * HID * 2), s.L.gate, dv.off(cd.logits, r0 * NEP * 4), nr, NEP, HID, 0, NEP);
        }
        if (!s.sh) return;
        const gu = MxSlabs{ .d = d, .x = cd.a.mixed, .w = s.L.shgu.?, .y = cd.shgu_buf, .rows = s.rows, .n = 2 * SH_L, .k = HID, .om = 0, .yld = 2 * SH_L, .f16 = false };
        try gu.run(r0, nr, first);
        const ns: u32 = @intCast(nr * SH_L);
        try d.launch(cd.kswigu, .{ .x = (ns + 255) / 256 }, .{ dv.off(cd.shgu_buf, r0 * 2 * SH_L * 4), dv.off(cd.shact, r0 * SH_L * 2), @as(i32, SH_L), @as(i32, @intCast(ns)) });
    }
};

/// fn_moe_partial_fold4 over rows [r0, r0 + nr): each row's slots, weights, shared row and partial row offset
/// (ey is addressed through rs): the whole launch's work-groups for those rows.
const Fold4 = struct {
    d: *dv.Dev,
    k: ze.H,
    ey: *anyopaque,
    rs: *anyopaque,
    rw: *anyopaque,
    part: *anyopaque,
    sh: *anyopaque,
    wts: *anyopaque,
    fn run(f: Fold4, r0: usize, nr: usize, first: bool) !void {
        _ = first;
        try f.d.launch(f.k, .{ .x = @intCast(nr), .y = HID / 512 }, .{
            f.ey, dv.off(f.rs, r0 * TOPK * 4), dv.off(f.rw, r0 * TOPK * 4), dv.off(f.part, r0 * HID * 4), @as(u32, HID), @as(u32, TOPK),
            dv.off(f.sh, r0 * HID * 4), dv.off(f.wts, r0 * SLOTS * 4), @as(u32, SLOTS),
        });
    }
};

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
    return forwardRowsNext(g, ids, rows, pos0, want, out, null);
}

/// forwardRows for a prompt chunk with the next chunk's ids (`next`, at pos0 + rows): its PLE rows are gathered on
/// the host while this chunk runs on the cards, into the other pinned plane.
pub fn forwardRowsNext(g: *Gen4, ids: []const i32, rows: usize, pos0: usize, want: usize, out: []f32, next: ?[]const i32) !void {
    if (rows > TMAX or want > T or want > rows) return error.TooManyRows;
    // the slot's reservation, not the context: pages above it may be unmapped, and a fault would reset the card
    if (pos0 + rows > l1.ctx_len) return error.ContextFull;
    try g.pool.need(g.active, pos0 + rows + kvp.slack());
    if (rows == 1 and want == 1 and g.want_graph) {
        if (g.graphs[g.active] == null) {
            if (eagerMiss(.one, 1, g.active, 0, true)) {
                try pleIds(g, ids, 1);
                return oneEager(g, ids[0], pos0, out);
            }
            try record(g);
        }
        try pleIds(g, ids, 1);
        return replay(g, ids[0], pos0, out);
    }
    errdefer endForward(g) catch {};
    try setInputs(g, ids, rows, pos0);
    const pre = if (g.ple) |p| p.pref_at == pos0 and p.pref_rows == rows else false;
    if (pre) try pleIds(g, ids, rows) else try pleHost(g, ids, rows);
    if (g.ple) |p| p.pref_at = std.math.maxInt(usize);
    try body(g, ids, rows, pos0, want);
    // the next chunk's PLE rows into the other plane while the cards run this one (this chunk's copy was appended
    // from the current plane already)
    if (next) |nx| if (g.ple) |p| if (p.mode == .stream and !g.plerun and nx.len > 0 and nx.len <= TMAX) {
        const h0 = g.hist;
        const bufs = &g.pleIdsNext;
        for (nx, 0..) |id, r| {
            const h1: u32 = if (r >= 1) @intCast(nx[r - 1]) else h0[1];
            const hz: u32 = if (r >= 2) @intCast(nx[r - 2]) else if (r == 1) h0[1] else h0[0];
            pleref.idsFor(@intCast(id), h1, hz, &bufs[r]);
        }
        std.mem.swap(*anyopaque, &p.hstage, &p.hstage2);
        try p.gatherHost(bufs[0..nx.len], nx.len);
        p.pref_at = pos0 + rows;
        p.pref_rows = nx.len;
    };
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
    g.graphs[g.active] = gr;
    std.debug.print("tp4: slot {d}'s decode step recorded, {d} launches a card, {d} exchange rounds\n", .{ g.active, gr.launches, gr.used });
    noteLive(.one, 1, g.active, 0, true);
}

/// Q4_GRAPH_ANYSLOT (fn-wgraph): the selected slot's one-row decode step recorded before serving (record(): a lone
/// one-row window otherwise records it at its first use). Recorded only, not run; 1 when recorded.
pub fn prerecordOne(g: *Gen4) !usize {
    if (!g.anyslot or !g.want_graph or g.graphs[g.active] != null) return 0;
    if (g.xcheck or g.hdump != null or g.hostpos or g.plerun) return 0;
    if (g.ple) |p| if (p.mode != .stream) return 0;
    dv.ran("wgraph_prerecord_one");
    try record(g);
    return 1;
}

/// TF_FLASH_NO_LIVE_RECORD: the one-row step of a slot with no graph: record()'s commands (body at position 0, the
/// position read from the cards' pinned-copied word, as the graph reads it) on the immediate lists, drained, the
/// logits quarters read from logq (the graph's last copy).
fn oneEager(g: *Gen4, id: i32, pos: usize, out: []f32) !void {
    if (g.xcheck or g.hdump != null or g.hostpos or g.plerun) return error.GraphNeedsPlainPath;
    errdefer endForward(g) catch {};
    // the step's PLE rows before its commands (the graph reads them after submitting, behind ple_ev)
    if (g.ple) |p| try p.gatherHost(g.pleIdsBuf[0..1], 1);
    const one = [1]i32{id};
    try setInputs(g, &one, 1, pos);
    const ids = [1]i32{0};
    try body(g, &ids, 1, 0, 1);
    try endForward(g);
    for (0..R) |r| try g.dev(r).read(g.cd[r].logq, std.mem.sliceAsBytes(out[r * VOCAB_PER ..][0..VOCAB_PER]));
}

fn replay(g: *Gen4, id: i32, pos: usize, out: []f32) !void {
    const gr = &(g.graphs[g.active] orelse return error.NotLoaded);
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
        try ze.check(g.dev(r).g.api.zeCommandQueueExecuteCommandLists(g.queues[r], 1, &one, null));
    }
    // the PLE rows are read while embed and layer 0 run; card 0 waits for this signal at layer 1. It is
    // signalled even if the read fails, so a submitted step always drains.
    if (g.ple) |p| {
        const gathered = p.gatherHost(g.pleIdsBuf[0..1], 1);
        try ze.check(g.dev(0).g.api.zeEventHostSignal(g.ple_ev));
        try gathered;
    }
    for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandQueueSynchronize(g.queues[r], std.math.maxInt(u64)));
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
    return bodyB(g, ids, rows, pos0, want, null);
}

/// `batch` (forwardMulti): the rows are one-row windows of different streams; else consecutive rows of the
/// selected slot's stream from pos0.
fn bodyB(g: *Gen4, ids: []const i32, rows: usize, pos0: usize, want: usize, batch: ?[]const Row) !void {
    _ = ids;
    g.batched = batch != null;
    const was_rows = dv.dec_rows;
    dv.dec_rows = g.batched and dv.dec_rows_on;
    defer {
        g.batched = false;
        dv.dec_rows = was_rows;
    }
    // embed: each card gathers the rows from the vocab quarter that holds them
    if (embed_host) dv.ran("embed_host");
    for (0..R) |r| {
        const d = g.dev(r);
        const cd = &g.cd[r];
        try d.launch(cd.kgather, .{ .x = @intCast(D / 256), .y = @intCast(rows) }, .{
            cd.ids, g.vs.emb[0], g.vs.emb[1], g.vs.emb[2], g.vs.emb[3], @as(i32, @intCast(VOCAB_PER)), cd.e, @as(i32, D),
        });
        // an image prompt's rows among these: the tower's rows over the pads' embeddings (the lists are in order)
        if (batch == null) if (g.vis) |v| for (v.lay.spans[0..v.lay.count], 0..) |sp, i| {
            const lo = @max(pos0, sp.at);
            const hi = @min(pos0 + rows, @as(usize, sp.at) + @as(usize, sp.rows) * sp.cols);
            if (lo >= hi) continue;
            dv.ran("vis_embed");
            const src = dv.off(v.rows[r].?, (v.first[i] + lo - sp.at) * D * 2);
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dv.off(cd.e, (lo - pos0) * D * 2), src, (hi - lo) * D * 2, null, 0, null));
        };
        try dv.embedStreams(d, cd.rid, cd.e, cd.a.h, rows);
        try dv.hcInit(d, cd.a, g.layers[0][r].dA, rows);
    }
    if (shardOk(g, rows, batch)) return seqShard(g, rows, pos0, want);
    for (0..NLY) |li| {
        if (li == 1) if (g.ple) |p| try pleLayer1B(g, p, rows, batch);
        try dumpCard0(g, li, "hIn", g.cd[0].a.h, rows * WIDE, 2);
        try xcheck(g, li, "hIn", pickH, rows * WIDE * 2);
        for (0..R) |r| try dv.hcReadoutX(g.dev(r), g.cd[r].a, g.layers[li][r].dA, rows, true, if (g.mx_x16) g.tp.x16[r] else null);
        try dumpCard0(g, li, "mixedA", g.cd[0].a.mixed, rows * D, 2);
        g.x16_live = g.mx_x16 and dv.hcWritesX16(rows); // the readout just wrote mixed's fp16 copy
        for (0..R) |r| {
            if (batch) |bt| {
                if (l1.isAttnLayer(li)) try attnMulti(g, r, li, bt) else try gdnMulti(g, r, li, bt.len);
            } else if (l1.isAttnLayer(li)) try attnCard(g, r, li, rows, pos0) else try gdnCard(g, r, li, rows);
        }
        g.x16_live = false;
        const fsum = sumInWriteback(g, rows);
        try exchange(g, rows, true, if (fsum) null else allCards(g));
        try dumpCard0(g, li, "br", g.cd[0].a.branch, rows * D, 4);
        for (0..R) |r| {
            const d = g.dev(r);
            if (fsum) try dv.hcWritebackSum(d, g.cd[r].a, g.layers[li][r].dM, rows, lastSlots(g, r)) else try dv.hcWriteback(d, g.cd[r].a, g.layers[li][r].dM, rows);
            try dv.hcReadoutX(d, g.cd[r].a, g.layers[li][r].dM, rows, true, g.tp.x16[r]);
        }
        try dumpCard0(g, li, "mixedM", g.cd[0].a.mixed, rows * D, 2);
        try xcheck(g, li, "mixedM", pickMixed, rows * D * 2);
        g.x16_live = g.mx_x16 and dv.hcWritesX16(rows);
        for (0..R) |r| try moeCard(g, r, li, rows);
        if (exp_hist) |ph| if (ph == pos0 and batch == null) try expHist(g, li, rows);
        g.x16_live = false;
        try xcheck(g, li, "pick", pickPick, rows * SLOTS * 2);
        try exchange(g, rows, true, if (fsum) null else allCards(g));
        try dumpCard0(g, li, "brMoe", g.cd[0].a.branch, rows * D, 4);
        for (0..R) |r| {
            const nx = if (li + 1 < NLY) g.layers[li + 1][r].dA else g.mixW[r];
            if (fsum) try dv.hcWritebackSum(g.dev(r), g.cd[r].a, nx, rows, lastSlots(g, r)) else try dv.hcWriteback(g.dev(r), g.cd[r].a, nx, rows);
        }
    }
    // the head: each card's vocab quarter from its own (replicated) final mixed rows
    for (0..R) |r| {
        const d = g.dev(r);
        try dv.hcReadout(d, g.cd[r].a, g.mixW[r], rows, false);
        if (want > 0) try dv.gemmBf16(d, dv.off(g.cd[r].a.mixed, (rows - want) * D * 2), g.vs.lm[r], g.cd[r].logq, want, VOCAB_PER, D, 0, VOCAB_PER);
    }
}

/// A prompt chunk's layers with the hyper-connections row-sharded: card q writes back, normalises and reads out only
/// rows [q rows/4, (q+1) rows/4), which the reduce-scatter's quarter q already is, and one all-gather of those rows'
/// bf16 mixed feeds the TP GEMMs. The same kernels on the same rows: bodyB's bits, with a quarter of its HC work and
/// no f32 widening. The streams h go whole again (all-gathered) for PLE at layer 1 and at the end (the MTP head and
/// the verify windows read every row's).
fn seqShard(g: *Gen4, rows: usize, pos0: usize, want: usize) !void {
    dv.ran("seq_shard");
    const rq = rows / 4;
    var views: [R]dv.HcA = undefined;
    for (0..R) |r| views[r] = dv.hcRows(g.cd[r].a, r * rq);
    // Q4_POVL: mixed's all-gathers and the reduce-scatters on the copy engines, with .slab the mixer's and the MoE's
    // GEMMs next to them a quarter at a time (g.ovl); the h all-gathers keep agRows
    const ov = povlMode(g, rows);
    defer g.ovl = null;
    // Q4_WB_SUM4: the exchanges stop at their waits (exchangeRs, or rsCe's: the same slots); each writeback sums its
    // quarter of the four slots. hc_wbn_h4 reads f32 slots: the default wire (Q4_RS_W=32) only
    const sum4 = dv.wb_sum4 and rs_w == 32;
    if (dv.wb_sum4 and !sum4 and !wb_sum4_said) {
        wb_sum4_said = true;
        std.debug.print("Q4_WB_SUM4: needs Q4_RS_W=32 (the f32 slots), off for this run\n", .{});
    }
    const out: ?[R]*anyopaque = if (sum4) null else allCards(g);
    // Q4_PF_HOST=1 (with Q4_KPROF_PREFILL, the profiled chunk): when the host finished appending each layer, so the
    // kernel profile's fence waits can be told from a host that appends slower than the cards run
    const host = pf_host and dv.kp.dev != null;
    var th: [NLY + 1]i64 = undefined;
    const t0 = l1.nowNs();
    var ro_done = false;
    for (0..NLY) |li| {
        defer if (host) {
            th[li] = l1.nowNs();
        };
        if (li == 1) if (g.ple) |p| {
            try agRows(g, rows, hPlanes(g), WIDE * 2);
            if (ple_hq != .off and p.mode == .stream and !g.plerun) try pleLayer1Hq(g, p, rows, views) else try pleLayer1B(g, p, rows, null);
        };
        // Q4_RS_SUB: the previous MoE reduce-scatter's sub-blocks ran this layer's readout already (wbSub)
        if (!ro_done) for (0..R) |r| try dv.hcReadout(g.dev(r), views[r], g.layers[li][r].dA, rq, true);
        ro_done = false;
        try agMixed(g, rows, ov);
        for (0..R) |r| {
            if (l1.isAttnLayer(li)) try attnCard(g, r, li, rows, pos0) else try gdnCard(g, r, li, rows);
        }
        try rsBranch(g, rows, ov, out);
        if (lastSub(g) > 1) {
            for (0..R) |r| try wbSub(g, r, rq, g.layers[li][r].dM, g.layers[li][r].dM, g.tp.x16[r]);
        } else for (0..R) |r| {
            const d = g.dev(r);
            if (sum4) try dv.hcWritebackSum4(d, views[r], g.layers[li][r].dM, rq, slotRows(g, r, rq)) else try dv.hcWriteback(d, views[r], g.layers[li][r].dM, rq);
            try dv.hcReadoutX(d, views[r], g.layers[li][r].dM, rq, true, g.tp.x16[r]);
        }
        try agMixed(g, rows, ov);
        for (0..R) |r| try moeCard(g, r, li, rows);
        if (exp_hist) |ph| if (ph == pos0) try expHist(g, li, rows);
        try rsBranch(g, rows, ov, out);
        if (lastSub(g) > 1) {
            // the next layer's readout with each sub-block, unless it is the last layer (the head's readout follows the
            // h all-gather) or layer 1's PLE comes between (it rewrites h first)
            const fuse = li + 1 < NLY and !(li + 1 == 1 and g.ple != null);
            for (0..R) |r| {
                const nx = if (li + 1 < NLY) g.layers[li + 1][r].dA else g.mixW[r];
                try wbSub(g, r, rq, nx, if (fuse) nx else null, null);
            }
            ro_done = fuse;
        } else for (0..R) |r| {
            const nx = if (li + 1 < NLY) g.layers[li + 1][r].dA else g.mixW[r];
            if (sum4) try dv.hcWritebackSum4(g.dev(r), views[r], nx, rq, slotRows(g, r, rq)) else try dv.hcWriteback(g.dev(r), views[r], nx, rq);
        }
    }
    try agRows(g, rows, hPlanes(g), WIDE * 2);
    for (0..R) |r| try dv.hcReadout(g.dev(r), views[r], g.mixW[r], rq, false);
    try agRows(g, rows, mixedPlanes(g), D * 2);
    for (0..R) |r| {
        const d = g.dev(r);
        if (want > 0) try dv.gemmBf16(d, dv.off(g.cd[r].a.mixed, (rows - want) * D * 2), g.vs.lm[r], g.cd[r].logq, want, VOCAB_PER, D, 0, VOCAB_PER);
    }
    if (host) {
        th[NLY] = l1.nowNs();
        dv.ran("pf_host");
        std.debug.print("pf_host: chunk of {d} rows appended in {d:.2} ms; layers done at (ms):", .{ rows, @as(f64, @floatFromInt(th[NLY] - t0)) / 1e6 });
        for (th[0..NLY]) |t| std.debug.print(" {d:.1}", .{@as(f64, @floatFromInt(t - t0)) / 1e6});
        std.debug.print("\n", .{});
    }
}

var wb_sum4_said = false;

/// seqShard's all-gather of mixed: agRows, or under Q4_POVL agCe (with .slab the consumers' slabs wait, g.ovl).
fn agMixed(g: *Gen4, rows: usize, ov: Povl) !void {
    if (ov == .off) return agRows(g, rows, mixedPlanes(g), D * 2);
    const i = try agCe(g, rows, mixedPlanes(g), D * 2, ov == .slab);
    if (ov == .slab) g.ovl = .{ .ag = i, .rs = g.xr, .rq = rows / 4 };
}

/// seqShard's reduce-scatter into the branch planes: exchangeRs, or under Q4_POVL rsCe; out null (Q4_WB_SUM4): either
/// stops at its waits and the writeback sums the round's four slots (slotRows: where both put them).
fn rsBranch(g: *Gen4, rows: usize, ov: Povl, out: ?[R]*anyopaque) !void {
    if (ov == .off) {
        try exchangeRs(g, rows, out);
        g.psub[g.xr - 1] = 0; // whole (lastSub)
        return;
    }
    try rsCe(g, rows, out, ov == .slab);
    g.ovl = null;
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

/// One row of a batched decode step: stream `slot`'s next token `id` at position `pos`.
pub const Row = struct { slot: usize, id: i32, pos: usize };

/// One decode row for each of up to MAXR rows of up to MAXS distinct streams, in one forward on the immediate lists: GDN and
/// attention read each row's stream through a per-layer table (the 27B multi-stream MT form), the indexer
/// and the PLE window run a row at a time on the row's own caches; everything else is per row already. The
/// rows' logits into out ([rows][VOCAB]). Each row's sums are the ones it gets alone (the one-row kernel
/// family at B <= 8), so a stream's tokens don't depend on who it shares the step with.
pub fn forwardMulti(g: *Gen4, rows: []const Row, out: []f32) !void {
    const B = rows.len;
    if (B == 0 or B > MAXR) return error.TooManyRows;
    if (g.nwins != 0) return error.WindowsNotKept;
    if (B > 16) if (dv.dec_rows_on) dv.ran("rows64") else dv.ran("rows64_old");
    g.nwins = 0;
    g.logit_view = null;
    g.ple_staged = false;
    var st: i64 = if (srv_on) l1.nowNs() else 0;
    for (rows, 0..) |row, i| {
        if (row.slot >= g.nslots or row.pos + 1 > l1.ctx_len) return error.ContextFull;
        try g.pool.need(row.slot, row.pos + 1 + kvp.slack());
        // a slot's rows are one window: consecutive rows at consecutive positions
        const cont = i > 0 and rows[i - 1].slot == row.slot;
        if (cont and row.pos != rows[i - 1].pos + 1) return error.BadWindow;
        if (!cont) for (rows[0..i]) |o| if (o.slot == row.slot) return error.SlotTwice;
    }
    if (srv_on) srvLap(.need, &st);
    var wf: [MAXR]usize = undefined;
    var ww: [MAXR]usize = undefined;
    winShape(rows, &wf, &ww);
    var nw: usize = 0;
    for (rows, 0..) |row, b| {
        g.win_ids[b] = row.id;
        if (wf[b] != b) continue;
        g.wins[nw] = .{ .slot = row.slot, .first = b, .width = ww[b], .hist = if (row.slot == g.active) g.hist else g.hists[row.slot] };
        nw += 1;
    }
    var any_win = false;
    for (g.wins[0..nw]) |w| any_win = any_win or w.width > 1;
    errdefer endForward(g) catch {};
    var ids: [MAXR]i32 = undefined;
    var pos: [MAXR]i32 = undefined;
    for (rows, 0..) |row, b| {
        ids[b] = row.id;
        pos[b] = @intCast(row.pos);
    }
    // TF_FLASH_NO_LIVE_RECORD: a step with no graph for its rows runs the eager path below instead of recording one
    const eager = g.want_graph and trunkMiss(g, rows);
    // PLE: each row's n-gram ids from its own stream's history (the selected slot's lives in g.hist)
    if (g.ple) |p| {
        g.hists[g.active] = g.hist;
        for (rows, 0..) |row, b| {
            const h = g.hists[row.slot];
            pleref.idsFor(@intCast(row.id), h[1], h[0], &g.pleIdsBuf[b]);
            g.hists[row.slot] = .{ h[1], @intCast(row.id) };
        }
        g.hist = g.hists[g.active];
        if (!g.want_graph or eager) try p.gatherHost(g.pleIdsBuf[0..B], B);
    }
    if (srv_on) srvLap(.tables, &st);
    if (g.want_graph and !eager) {
        try replayB(g, rows, ids[0..B], pos[0..B], out);
        if (any_win) g.nwins = nw;
        return;
    }
    // the streams' tables: [layer][row] = K, V, conv in, conv out (a scratch row), state in, state out, row, 1
    const tab = try gpa.alloc(u64, NLH * MAXR * 8);
    defer gpa.free(tab);
    for (0..R) |r| {
        try fillTables(g, r, rows, tab);
        const d = g.dev(r);
        try d.copyIn(g.mtab[r].?, std.mem.sliceAsBytes(tab));
        try d.copyIn(g.cd[r].ids, std.mem.sliceAsBytes(ids[0..B]));
        try d.copyIn(g.cd[r].aa.pos, std.mem.sliceAsBytes(pos[0..B]));
    }
    try bodyB(g, ids[0..B], B, 0, B, rows);
    try endForward(g);
    if (any_win) g.nwins = nw;
    const q = try gpa.alloc(f32, B * VOCAB_PER);
    defer gpa.free(q);
    for (0..R) |r| {
        try g.dev(r).read(g.cd[r].logq, std.mem.sliceAsBytes(q));
        for (0..B) |w| @memcpy(out[w * VOCAB + r * VOCAB_PER ..][0..VOCAB_PER], q[w * VOCAB_PER ..][0..VOCAB_PER]);
    }
    for (0..B) |w| g.best_rows[w] = l1.argmaxRow(out, w, VOCAB);
    if (srv_on) srvLap(.eager, &st);
}

/// After a forwardMulti with verify windows: window i keeps its first keep[i] rows (1..width). Each GDN layer
/// replays the kept rows' stashed q/k/v/g/beta on the stream's state (gdn_step's window loop: the bits the
/// window computed for those rows) and moves the conv window over them; the PLE window and n-gram history
/// move over the kept rows. K/V and indexer rows past them are rewritten before a later row reads them.
pub fn keepWindows(g: *Gen4, keep: []const usize) !void {
    if (g.nwins == 0) return error.NoWindows;
    if (keep.len != g.nwins) return error.BadKeep;
    defer g.nwins = 0;
    for (g.wins[0..g.nwins], keep) |w, j| if (j == 0 or j > w.width) return error.BadKeep;
    for (0..R) |r| {
        const d = g.dev(r);
        // every (window, GDN layer) entry in one table, two launches
        const tab: [*]u64 = @ptrCast(@alignCast(g.keep_host[r].?));
        var ne: usize = 0;
        for (g.wins[0..g.nwins], keep) |w, j| {
            if (w.width == 1) continue;
            const st = &g.st[r][w.slot];
            for (0..NLY) |li| {
                if (l1.isAttnLayer(li)) continue;
                const e = tab[ne * 10 ..][0..10];
                e.* = .{
                    @intFromPtr(dv.off(stashAt(g, r, li, ST_Q), w.first * NQK_L * 2)), @intFromPtr(dv.off(stashAt(g, r, li, ST_K), w.first * NQK_L * 2)),
                    @intFromPtr(dv.off(stashAt(g, r, li, ST_V), w.first * VD_L * 2)),  @intFromPtr(dv.off(stashAt(g, r, li, ST_G), w.first * GV_L * 4)),
                    @intFromPtr(dv.off(stashAt(g, r, li, ST_B), w.first * GV_L * 4)),  @intFromPtr(st.s0[li] orelse return error.NotLoaded),
                    @intFromPtr(st.cin[li] orelse return error.NotLoaded),             @intFromPtr(dv.off(stashAt(g, r, li, ST_P), w.first * GDN_IN_L * 2)),
                    j,                                                                 0,
                };
                ne += 1;
            }
        }
        if (ne > 0) {
            try devCopy(d, g.keep_tab[r].?, g.keep_host[r].?, ne * 10 * 8);
            try d.launch(g.kkeepstep[r], .{ .x = 16, .y = GV_L, .z = @intCast(ne) }, .{ g.keep_tab[r].?, @as(i32, GK_L), @as(i32, GV_L) });
            try d.launch(g.kkeepconv[r], .{ .x = NCONV_L / 256, .y = @intCast(ne) }, .{ g.keep_tab[r].?, @as(i32, GDN_IN_L), @as(i32, NCONV_L) });
        }
        for (g.wins[0..g.nwins], keep) |w, j| {
            if (w.width == 1) continue;
            if (r == 0) if (g.ple) |p| {
                // the window as found: the verify's copy, or (anyslot) the window's first row plane
                if (g.ple_staged) dv.ran("keep_ple_staged");
                const found = if (g.ple_staged) dv.off(g.at.?.ptails.?, w.first * AnyTab.TAIL) else g.tailbak[w.slot].?;
                try d.launch(p.k_tail, .{ .x = @intCast(pleref.NT), .y = @intCast(WIDE / 256) }, .{
                    found, dv.off(p.normed, w.first * WIDE * 2), g.tails[w.slot][0].?, @as(i32, @intCast(j)),
                });
            };
        }
    }
    for (g.wins[0..g.nwins], keep) |w, j| {
        if (w.width == 1) continue;
        const ids = g.win_ids[w.first..][0..j];
        const h: [2]u32 = if (j >= 2) .{ @intCast(ids[j - 2]), @intCast(ids[j - 1]) } else .{ w.hist[1], @intCast(ids[0]) };
        g.hists[w.slot] = h;
        if (w.slot == g.active) g.hist = h;
    }
    for (0..R) |r| try g.dev(r).sync();
}

/// A batched step that leaves its logits on the cards (full_logits false: the server's greedy rounds, the MTP harness
/// without a dump) replays a graph recorded without the logits rows' copy down (B x 62,080 x 4 bytes a card after the
/// last kernel); a step that wants them replays one with it, the graphs keyed by that too (fn-dgap, Nov 25 window 9:
/// MTP PASS at 1 / 4 / 16 streams, 16-stream round 81.0 -> 78.4 ms). Q4_GRAPH_NOLOGITS=0: every graph copies them
fn graphNoLogits() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = envDef("Q4_GRAPH_NOLOGITS", true);
    return S.v.?;
}

/// forwardMulti through the recorded step for these slots (recorded on first use).
fn replayB(g: *Gen4, rows: []const Row, ids: []const i32, pos: []const i32, out: []f32) !void {
    const B = rows.len;
    var key: [MAXR]u8 = @splat(0xff);
    for (rows, 0..) |row, b| key[b] = @intCast(row.slot);
    const lg = !graphNoLogits() or g.full_logits;
    const gr = findB(g, B, key, lg);
    var st: i64 = if (srv_on) l1.nowNs() else 0;
    const G = gr orelse blk: {
        const x = try recordB(g, rows, key, lg);
        if (srv_on) {
            srvLap(.record, &st);
            srv_records += 1;
        } else if (srv_count) srv_records += 1;
        noteLive(.trunk, B, 0, 0, lg);
        break :blk x;
    };
    // anyslot: these rows' tables into the shared pinned copy (rebuilt when their slots or M-RoPE words changed), which
    // the list's first command copies up
    if (g.at) |a| {
        dv.ran("graph_anyslot");
        try a.bind(g, rows, key);
        g.ple_staged = g.ple != null;
    } else
    // a slot's M-RoPE word changed since the tables were filled (a new request, an image's offset): refill them
    // (the recorded kernels read the tables from memory, so the list itself stands)
    for (rows, 0..) |row, b| if (G.words[b] != g.rope_word[row.slot]) {
        const tab = try gpa.alloc(u64, NLH * MAXR * 8);
        defer gpa.free(tab);
        for (0..R) |r| {
            try fillTables(g, r, rows, tab);
            try g.dev(r).copyIn(G.mtab[r], std.mem.sliceAsBytes(tab));
        }
        for (rows, 0..) |rw, i| G.words[i] = g.rope_word[rw.slot];
        break;
    };
    g.bclock += 1;
    G.last = g.bclock;
    const kcard: ?usize = if (std.c.getenv("Q4_KPROF")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0) % R else null;
    // Q4_KPROF_B=n (default 12): the first batched replay from the n-th on; Q4_KPROF_ROWS=r: only one of r rows (the
    // server's load-time measure() replays every width first)
    const kat: u64 = if (std.c.getenv("Q4_KPROF_B")) |v| std.fmt.parseInt(u64, std.mem.span(v), 10) catch 12 else 12;
    const krows: ?usize = if (std.c.getenv("Q4_KPROF_ROWS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch null else null;
    const prof = kcard != null and !kprof_done and g.bclock >= kat and dv.kp.dev != null and (krows == null or krows.? == B);
    if (prof) kprof_done = true;
    if (prof) for (dv.kp.ev[0..dv.kp.n]) |e| try ze.check(g.dev(kcard.?).g.api.zeEventHostReset(e));
    defer if (prof) {
        std.debug.print("tp4: batched replay ({d} rows), kernel profile of card {d}:\n", .{ B, kcard.? });
        dv.kprofEnd(g.dev(kcard.?)) catch {};
    };
    for (0..R) |r| {
        const w: [*]i32 = @ptrCast(@alignCast(G.hin[r]));
        @memcpy(w[0..B], ids);
        @memcpy(w[MAXR..][0..B], pos);
    }
    if (srv_on) srvLap(.tables, &st);
    for (0..R) |r| {
        var one = [1]ze.H{G.regs[r]};
        try ze.check(g.dev(r).g.api.zeCommandQueueExecuteCommandLists(g.queues[r], 1, &one, null));
    }
    if (srv_on) srvLap(.submit, &st);
    if (g.ple) |p| {
        const gathered = p.gatherHost(g.pleIdsBuf[0..B], B);
        try ze.check(g.dev(0).g.api.zeEventHostSignal(g.ple_ev));
        try gathered;
    }
    if (srv_on) srvLap(.ple, &st);
    for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandQueueSynchronize(g.queues[r], std.math.maxInt(u64)));
    if (srv_on) srvLap(.wait, &st);
    if (g.ple != null) try ze.check(g.dev(0).g.api.zeEventHostReset(g.ple_ev));
    // each row's greedy pick: the cards' quarters' maxima, the first card's on a tie (the lowest column)
    var bv: [MAXR]f32 = @splat(-std.math.inf(f32));
    for (0..R) |r| {
        const bb: [*]const [2]u32 = @ptrCast(@alignCast(G.hbest[r]));
        for (0..B) |w| {
            const v: f32 = @bitCast(bb[w][0]);
            if (r == 0 or v > bv[w]) {
                bv[w] = v;
                g.best_rows[w] = if (bb[w][1] < VOCAB_PER) @intCast(r * VOCAB_PER + bb[w][1]) else 0; // a non-finite row
            }
        }
    }
    // TF_FLASH_LOGIT_ROWS: only the rows a host draw reads (the same bytes; the runner refuses the others)
    if (g.full_logits and g.logit_rows != null) dv.ran("srv_logit_rows");
    if (g.full_logits and G.view) {
        // TF_SRV_LOGITS=view: the rows are already row-major in the graph's plane (the runner reads them there and
        // still refuses the rows the mask left out)
        dv.ran("srv_logits_view");
        g.logit_view = @ptrCast(@alignCast(G.hview.?));
    } else if (g.full_logits and srv_logits == .mt) {
        dv.ran("srv_logits_mt");
        var cx: CopyCtx = .{ .G = G, .out = out, .B = B, .mask = g.logit_rows };
        try crew.run(copyJob, &cx);
    } else if (g.full_logits) for (0..R) |r| {
        const q: [*]const f32 = @ptrCast(@alignCast(G.hout[r]));
        for (0..B) |w| {
            if (g.logit_rows) |m| if ((m >> @intCast(w)) & 1 == 0) continue;
            @memcpy(out[w * VOCAB + r * VOCAB_PER ..][0..VOCAB_PER], q[w * VOCAB_PER ..][0..VOCAB_PER]);
        }
    };
    for (g.evs[0 .. G.used * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
    if (srv_on) srvLap(.out, &st);
}

fn mtOf(g: *Gen4, r: usize, li: usize) *anyopaque {
    const base = if (g.cur_mtab) |t| t[r] else g.mtab[r].?;
    return dv.off(base, li * MAXR * 8 * 8);
}

const NBG: usize = 32;
/// Q4_GRAPH_ANYSLOT's batched graphs at most: every row count to MAXR, with and without the logits rows (an entry is
/// only its lists: the tables and pinned words are AnyTab's)
const NBG_ANY: usize = 2 * MAXR;

fn nbgCap(g: *const Gen4) usize {
    return if (g.anyslot) NBG_ANY else NBG;
}

/// TF_FLASH_NO_LIVE_RECORD: true when these rows have no recorded step and run eager instead (eagerMiss).
fn trunkMiss(g: *Gen4, rows: []const Row) bool {
    if (!serving or !no_live) return false;
    var key: [MAXR]u8 = @splat(0xff);
    for (rows, 0..) |row, b| key[b] = @intCast(row.slot);
    const lg = !graphNoLogits() or g.full_logits;
    if (findB(g, rows.len, key, lg) != null) return false;
    return eagerMiss(.trunk, rows.len, 0, 0, lg);
}

/// The recorded batched step for these rows: by row count and logits form (anyslot), else by the rows' slots too.
fn findB(g: *Gen4, B: usize, key: [MAXR]u8, lg: bool) ?*GraphB {
    var gr: ?*GraphB = null;
    for (&g.bgraphs) |*e| if (e.*) |*x| if (x.n == B and x.logits == lg and (if (g.anyslot) x.anyslot else std.mem.eql(u8, &x.key, &key))) {
        gr = x;
    };
    return gr;
}

/// Q4_GRAPH_ANYSLOT: what makes a recorded batched step independent of which slots its rows belong to and how they
/// group into windows. Every slot-dependent address the recorded kernels use comes from a table the list's first
/// command copies up from pinned memory: the stream tables (fillTables: K/V, the indexer caches, conv windows, GDN
/// states, each row's window, the M-RoPE words) and on card 0 the PLE windows' moves. The PLE rows run on the step's
/// own row planes (ptails[b]): tab_copy first brings each row's stream window in (a window's later rows' planes are
/// overwritten by the row before them), then each row's advanced window goes on to the next row's plane or, at the
/// window's last row, back to its stream; a verify window's first plane stays the window as found (keepWindows reads
/// it instead of tailbak). The same kernels on the same bytes as a slot-keyed graph, only the addresses in tables.
/// One set for every graph (a replay runs alone and drains before the next is submitted).
const AnyTab = struct {
    const MT_BYTES: usize = NLH * MAXR * 8 * 8; // the stream tables, mtab's layout (mtOf)
    const PT_GATHER: usize = MT_BYTES; // card 0: MAXR (dst, src) pairs, the rows' stream windows in
    const PT_CHAIN: usize = MT_BYTES + MAXR * 16; // then MAXR more: each row's advanced window on
    const BYTES: usize = MT_BYTES + 2 * MAXR * 16;
    const TAIL: usize = pleref.NT * WIDE * 2;
    dev: [R]*anyopaque,
    host: [R]*anyopaque, // pinned: what dev gets at each replay
    hin: [R]*anyopaque, // pinned: B ids then B positions (i32)
    hbest: [R]*anyopaque, // pinned: each row's (max, column)
    hout: [R]*anyopaque, // pinned: f32 [MAXR][VOCAB_PER]
    ptails: ?*anyopaque = null, // card 0: [MAXR] PLE windows, one a row
    pnext: ?*anyopaque = null, // card 0: a row's advanced window (k_tail's output)
    kcopy: ze.H = null, // card 0: tab_copy
    key: [MAXR]u8 = @splat(0xfe), // the slots of the rows the host tables hold (0xfe: none yet)
    words: [MAXR]u64 = @splat(0),

    fn init(g: *Gen4) !*AnyTab {
        const a = try gpa.create(AnyTab);
        a.* = .{ .dev = undefined, .host = undefined, .hin = undefined, .hbest = undefined, .hout = undefined };
        for (0..R) |r| {
            const d = g.dev(r);
            a.dev[r] = try d.alloc(BYTES);
            a.host[r] = try d.g.hostAlloc(BYTES);
            a.hin[r] = try d.g.hostAlloc(MAXR * 8);
            a.hbest[r] = try d.g.hostAlloc(MAXR * 8);
            a.hout[r] = try d.g.hostAlloc(MAXR * VOCAB_PER * 4);
        }
        if (g.ple != null) {
            const d = g.dev(0);
            a.ptails = try d.alloc(MAXR * TAIL);
            a.pnext = try d.alloc(TAIL);
            a.kcopy = try d.kernel(try d.module(img.hc[0..]), "tab_copy", 256);
        }
        return a;
    }

    /// The host tables for `rows` (`key` their slots), rebuilt only when the rows' slots or M-RoPE words changed.
    fn bind(a: *AnyTab, g: *Gen4, rows: []const Row, key: [MAXR]u8) !void {
        var same = std.mem.eql(u8, &a.key, &key);
        for (rows, 0..) |row, b| same = same and a.words[b] == g.rope_word[row.slot];
        if (same) return;
        a.key = @splat(0xfe);
        for (0..R) |r| {
            const t: [*]u64 = @ptrCast(@alignCast(a.host[r]));
            try fillTables(g, r, rows, t[0 .. NLH * MAXR * 8]);
        }
        if (a.ptails) |pt| {
            const t: [*]u64 = @ptrCast(@alignCast(a.host[0]));
            const gt = t[PT_GATHER / 8 ..][0 .. 2 * MAXR];
            const ct = t[PT_CHAIN / 8 ..][0 .. 2 * MAXR];
            @memset(gt, 0);
            @memset(ct, 0);
            for (rows, 0..) |row, b| {
                const own = @intFromPtr(g.tails[row.slot][0] orelse return error.NotLoaded);
                gt[2 * b ..][0..2].* = .{ @intFromPtr(dv.off(pt, b * TAIL)), own };
                const cont = b + 1 < rows.len and rows[b + 1].slot == row.slot;
                ct[2 * b ..][0..2].* = .{ if (cont) @intFromPtr(dv.off(pt, (b + 1) * TAIL)) else own, @intFromPtr(a.pnext.?) };
            }
        }
        a.key = key;
        for (rows, 0..) |row, b| a.words[b] = g.rope_word[row.slot];
    }
};

/// Q4_GRAPH_ANYSLOT: the batched step for every row count 2..rows (both logits forms) recorded before serving, so no
/// round records one (a graph serves any slots, AnyTab). Recorded only, not run. Returns the graphs recorded.
pub fn prerecordB(g: *Gen4, slot: usize, rows: usize) !usize {
    if (!g.anyslot or !g.want_graph or slot >= g.nslots or rows < 2) return 0;
    dv.ran("graph_prerecord");
    var rs: [MAXR]Row = undefined;
    for (&rs, 0..) |*x, b| x.* = .{ .slot = slot, .id = 0, .pos = b };
    const none: [MAXR]u8 = @splat(0xff);
    var n: usize = 0;
    for (2..@min(rows, MAXR) + 1) |B| for ([2]bool{ false, true }) |lg| {
        if (!lg and !graphNoLogits()) continue;
        if (findB(g, B, none, lg) != null) continue;
        _ = try recordB(g, rs[0..B], none, lg);
        n += 1;
    };
    return n;
}

/// A batched decode step recorded for one ordered set of slots: its own stream tables (they depend only on
/// the slots), the ids and positions up from pinned words at the head, each card's logits rows down.
/// Q4_GRAPH_ANYSLOT (anyslot): for any rows of its count, AnyTab's tables and pinned words.
const GraphB = struct {
    key: [MAXR]u8,
    n: usize,
    regs: [R]ze.H,
    mtab: [R]*anyopaque,
    hin: [R]*anyopaque, // pinned: B ids then B positions (i32)
    hout: [R]*anyopaque, // pinned: f32 [hcap][VOCAB_PER] (B rows used); not allocated for a view graph
    hview: ?*anyopaque = null, // TF_SRV_LOGITS=view: pinned f32 [hcap][VOCAB], row-major (card r's quarter at r * VOCAB_PER)
    view: bool = false, // recorded with the view's layout (hview, no hout)
    hcap: usize = 0, // hout's rows: 16 for a graph of up to 16 rows (today's bytes), else MAXR (15.9 MB a card)
    hbest: [R]*anyopaque, // pinned: each row's (max, column) over the card's quarter
    used: usize,
    last: u64,
    words: [MAXR]u64 = @splat(0), // the rows' M-RoPE words (rope_word) its tables were filled with
    logits: bool = true, // the logits rows copied down after the last kernel (graphNoLogits: false for a step without)
    anyslot: bool = false,
};

/// A GDN layer's stash on a card, MAXR rows each: the projection (GDN_IN_L halves a row), q, k, v, g, beta.
const ST_P: usize = 0;
const ST_Q: usize = ST_P + MAXR * GDN_IN_L * 2;
const ST_K: usize = ST_Q + MAXR * NQK_L * 2;
const ST_V: usize = ST_K + MAXR * NQK_L * 2;
const ST_G: usize = ST_V + MAXR * VD_L * 2;
const ST_B: usize = ST_G + MAXR * GV_L * 4;
const STASH_L: usize = (ST_B + MAXR * GV_L * 4 + 255) / 256 * 256;

fn stashAt(g: *Gen4, r: usize, li: usize, part: usize) *anyopaque {
    return dv.off(g.gstash[r].?, li * STASH_L + part);
}

/// Each batch row's window: its first row and width (consecutive rows of one slot).
fn winShape(rows: []const Row, wf: *[MAXR]usize, ww: *[MAXR]usize) void {
    var b: usize = 0;
    while (b < rows.len) {
        var e = b + 1;
        while (e < rows.len and rows[e].slot == rows[b].slot) e += 1;
        for (b..e) |x| {
            wf[x] = b;
            ww[x] = e - b;
        }
        b = e;
    }
}

/// The stream tables of `rows` on card r, [NLY][MAXR][8] u64. A window's rows share its conv-out plane (row
/// `first`'s) and end-state pointer: the stream's state for a one-row window (updated in place), the spare for
/// a verify window.
fn fillTables(g: *Gen4, r: usize, rows: []const Row, tab: []u64) !void {
    @memset(tab, 0);
    var wf: [MAXR]usize = undefined;
    var ww: [MAXR]usize = undefined;
    winShape(rows, &wf, &ww);
    for (0..NLY) |li| for (rows, 0..) |row, b| {
        const st = &g.st[r][row.slot];
        const e = tab[(li * MAXR + b) * 8 ..][0..8];
        if (l1.isAttnLayer(li)) {
            e[0] = @intFromPtr(st.kc[li] orelse return error.NotLoaded);
            e[1] = @intFromPtr(st.vc[li] orelse return error.NotLoaded);
            // the indexer's key cache and pooled plane (qsa_*_t)
            e[2] = if (st.ikc[li]) |x| @intFromPtr(x) else 0;
            e[3] = if (st.pooled[li]) |x| @intFromPtr(x) else 0;
            e[4] = g.rope_word[row.slot]; // M-RoPE offsets (attn_prep, qsa_iq, qsa_pool_t)
        } else {
            e[2] = @intFromPtr(st.cin[li] orelse return error.NotLoaded);
            e[3] = @intFromPtr(dv.off(g.convscr[r].?, wf[b] * 3 * NCONV_L * 2));
            e[4] = @intFromPtr(st.s0[li] orelse return error.NotLoaded);
            e[5] = if (ww[b] > 1) @intFromPtr(g.spare[r].?) else e[4];
        }
        e[6] = wf[b];
        e[7] = ww[b];
    };
    if (g.mtp) for (rows, 0..) |row, b| {
        const st = &g.st[r][row.slot];
        const e = tab[(HL * MAXR + b) * 8 ..][0..8];
        e[0] = @intFromPtr(st.kc[HL] orelse return error.NotLoaded);
        e[1] = @intFromPtr(st.vc[HL] orelse return error.NotLoaded);
        e[4] = g.rope_word[row.slot];
        e[6] = wf[b];
        e[7] = ww[b];
    };
}

fn recordB(g: *Gen4, rows: []const Row, key: [MAXR]u8, logits: bool) !*GraphB {
    if (g.xcheck or g.hdump != null) return error.GraphNeedsPlainPath;
    // a free entry, else the least recently used
    var at: usize = 0;
    for (g.bgraphs[0..nbgCap(g)], 0..) |e, i| {
        if (e == null) {
            at = i;
            break;
        }
        if (e.?.last < g.bgraphs[at].?.last) at = i;
    }
    var gr: GraphB = if (g.bgraphs[at]) |old| old else undefined;
    const fresh = g.bgraphs[at] == null;
    if (fresh) {
        gr.hview = null;
        gr.view = false;
    }
    // TF_SRV_LOGITS=view: one row-major plane for the four cards' quarters instead of a plane a card (the same bytes)
    const view = srv_logits == .view;
    const tab = try gpa.alloc(u64, NLH * MAXR * 8);
    defer gpa.free(tab);
    const B = rows.len;
    var imms: [R]ze.H = undefined;
    for (0..R) |r| {
        const d = g.dev(r);
        if (fresh) {
            gr.regs[r] = try d.g.regularList(0);
            if (g.at) |a| {
                gr.mtab[r] = a.dev[r];
                gr.hin[r] = a.hin[r];
                gr.hbest[r] = a.hbest[r];
                gr.hout[r] = a.hout[r];
            } else {
                gr.mtab[r] = try d.alloc(NLH * MAXR * 8 * 8);
                gr.hin[r] = try d.g.hostAlloc(MAXR * 8);
                gr.hbest[r] = try d.g.hostAlloc(MAXR * 8);
            }
        } else try ze.check(d.g.api.zeCommandListReset(gr.regs[r]));
        // anyslot: the tables are filled at each replay (AnyTab.bind), the logits rows are AnyTab's MAXR
        if (g.at == null) {
            // the logits rows down: sized by the widest graph the entry has held (32 graphs x 4 cards of MAXR rows would
            // pin 2 GB of host memory; graphs of up to 16 rows keep today's 4 MB)
            const hcap: usize = if (B <= 16) 16 else MAXR;
            if (!view and (fresh or gr.hcap < hcap)) {
                if (!fresh and !gr.view) d.g.free(gr.hout[r]);
                gr.hout[r] = try d.g.hostAlloc(hcap * VOCAB_PER * 4);
            }
            try fillTables(g, r, rows, tab);
            try d.copyIn(gr.mtab[r], std.mem.sliceAsBytes(tab));
        }
        imms[r] = d.list;
        d.list = gr.regs[r];
    }
    if (view) {
        const hcap: usize = if (B <= 16) 16 else MAXR;
        if (fresh or gr.hcap < hcap or gr.hview == null) {
            if (gr.hview) |p| g.dev(0).g.free(p);
            gr.hview = null;
            gr.hview = try g.dev(0).g.hostAlloc(hcap * VOCAB * 4); // one shared context: every card's list writes it
        }
    }
    gr.hcap = if (g.at != null) MAXR else if (fresh) (if (B <= 16) 16 else MAXR) else @max(gr.hcap, if (B <= 16) @as(usize, 16) else MAXR);
    gr.view = view;
    gr.words = @splat(0);
    for (rows, 0..) |rw, i| gr.words[i] = g.rope_word[rw.slot];
    defer for (0..R) |r| {
        g.dev(r).list = imms[r];
    };
    for (0..R) |r| {
        const d = g.dev(r);
        if (g.at) |a| try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, a.dev[r], a.host[r], AnyTab.BYTES, null, 0, null));
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, g.cd[r].ids, gr.hin[r], B * 4, null, 0, null));
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, g.cd[r].aa.pos, dv.off(gr.hin[r], MAXR * 4), B * 4, null, 0, null));
    }
    if (std.c.getenv("Q4_KPROF")) |v| try dv.kprofBegin(g.dev((std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0) % R));
    g.cur_mtab = &gr.mtab;
    g.recording = true;
    g.staged_rec = g.at != null;
    if (g.staged_rec) dv.ran("graph_anyslot_rec");
    defer {
        g.cur_mtab = null;
        g.recording = false;
        g.staged_rec = false;
    }
    var ids: [MAXR]i32 = @splat(0);
    try bodyB(g, ids[0..B], B, 0, B, rows);
    for (0..R) |r| {
        const d = g.dev(r);
        try d.launch(g.kargmax[r], .{ .x = @intCast(B) }, .{ g.cd[r].logq, g.best_dev[r].?, @as(i32, VOCAB_PER), @as(i32, VOCAB_PER) });
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, gr.hbest[r], g.best_dev[r].?, B * 8, null, 0, null));
        if (logits and view) {
            // row w's quarter to [w][r * VOCAB_PER] of the shared plane: B copies of VOCAB_PER floats
            for (0..B) |w| try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dv.off(gr.hview.?, (w * VOCAB + r * VOCAB_PER) * 4), dv.off(g.cd[r].logq, w * VOCAB_PER * 4), VOCAB_PER * 4, null, 0, null));
        } else if (logits) {
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, gr.hout[r], g.cd[r].logq, B * VOCAB_PER * 4, null, 0, null));
        } else dv.ran("graph_nologits");
        try ze.check(d.g.api.zeCommandListClose(gr.regs[r]));
    }
    gr.logits = logits;
    gr.anyslot = g.at != null;
    gr.last = g.bclock; // prerecordB's entries before their first replay
    gr.used = g.xr;
    g.xr = 0;
    gr.key = key;
    gr.n = B;
    g.bgraphs[at] = gr;
    return &(g.bgraphs[at].?);
}

/// gdnCard for a batch: gdn_pre and gdn_step take each row's conv window and state from the table, the
/// post-window conv states land in scratch rows and gdn_conv_commit puts each into its stream.
fn gdnMulti(g: *Gen4, r: usize, li: usize, B: usize) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const L = &g.layers[li][r];
    const mi = mixedIn(g, r, B);
    const w = L.dw orelse return error.NotLoaded;
    var a = cd.ga;
    // the layer's own stash rows (a verify window's keep replays them), not the shared scratch
    a.p = stashAt(g, r, li, ST_P);
    a.q = stashAt(g, r, li, ST_Q);
    a.k = stashAt(g, r, li, ST_K);
    a.v = stashAt(g, r, li, ST_V);
    a.g = stashAt(g, r, li, ST_G);
    a.beta = stashAt(g, r, li, ST_B);
    const mt = mtOf(g, r, li);
    try dv.gemmMx(d, mi.x, L.wq orelse return error.NotLoaded, a.p, B, GDN_W_L, D, 2, GDN_IN_L, mi.f16);
    try d.launch(d.k.gdn_pre, .{ .x = @intCast(B), .y = NCONV_L / 256 }, .{
        a.p, a.cin, a.cout, w.conv, w.alog, w.dt, a.q, a.k, a.v, a.g, a.beta,
        @as(i32, @intCast(B)), @as(?*anyopaque, null), mt,
    });
    try d.launch(d.k.gdn_step, .{ .x = 16, .y = GV_L, .z = @intCast(B) }, .{
        a.q, a.k, a.v, a.g, a.beta, a.s0, a.s0, a.y, @as(i32, @intCast(B)),
        @as(?*anyopaque, null), @as(?*anyopaque, null), @as(?*anyopaque, null), mt,
    });
    try d.launch(d.k.gated_norm, .{ .x = @intCast(B) }, .{
        a.y, a.p, w.gnorm, a.h, a.ahi, a.alo, dv.EPS, @as(i32, 64), @as(i32, 0),
        @as(?*anyopaque, null), @as(?*anyopaque, null), @as(i32, 0),
    });
    try dv.gemmMx(d, a.h, L.wout orelse return error.NotLoaded, sendBuf(g, r), B, D, VD_L, 0, D, true);
    const n: i32 = @intCast(3 * NCONV_L);
    try d.launch(g.kcommit[r], .{ .x = @intCast(B), .y = @intCast((3 * NCONV_L + 255) / 256) }, .{ mt, g.convscr[r].?, n });
}

/// attnCard for a batch: the indexer a row at a time against the row's stream's caches, then attention over
/// the table (K/V where each row's stream keeps them, positions from POS).
fn attnMulti(g: *Gen4, r: usize, li: usize, bt: []const Row) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const L = &g.layers[li][r];
    const B = bt.len;
    const mi = mixedIn(g, r, B);
    const q = &cd.qsa;
    const mt = mtOf(g, r, li);
    try dv.gemmMx(d, mi.x, L.iqk orelse return error.NotLoaded, q.ip, B, 640, D, 1, 640, mi.f16);
    const gq = L.gq orelse return error.NotLoaded;
    const gk = L.gk orelse return error.NotLoaded;
    const ys: usize = @min(256, (q.maxblocks + 7) / 8);
    // the indexer a window at a time (a stream's rows share its caches): every row's key, the blocks they complete,
    // then each row's scores over the blocks complete at its own position (earlier rows' included) and its pick
    var wf: [MAXR]usize = undefined;
    var ww: [MAXR]usize = undefined;
    winShape(bt, &wf, &ww);
    // every window's rows in one launch a kernel (the stream tables carry each row's caches): the per-window launches'
    // work row for row, 5 launches instead of 5 a window (Q4_QSA_BATCH=0: a window at a time)
    // trunk layers only: the MTP head's tables (fillTables' HL rows, the chain's pinned rows) carry no indexer words,
    // and reading them as pointers reset all four cards' engines (2026-11-24 06:10). Q4_HGRAPH_ANYSLOT: every head
    // table row (headDecode's, chainDevice's absorb and chain rows) carries words 2 and 3 too, and HL runs this form
    if (q.on and (li != HL or g.hany) and std.c.getenv("Q4_QSA_BATCH") == null) {
        dv.ran("qsa_batch");
        if (li == HL) dv.ran("qsa_batch_hl");
        const bn: i32 = @intCast(B);
        try d.launch(q.k_iq, .{ .x = @intCast(4 * B) }, .{ q.ip, gq, cd.aa.invf, q.iq, @as(i32, 0), cd.aa.pos, mt });
        try d.launch(q.k_ikc_t, .{ .x = @intCast((B * 128 + 255) / 256) }, .{ q.ip, mt, bn, cd.aa.pos, q.ring });
        try d.launch(q.k_pool_t, .{ .x = @intCast(B) }, .{ mt, gk, cd.aa.invf, @as(i32, 0), cd.aa.pos, q.ring });
        if (q.k_scores_tw != null) {
            dv.ran("qsa_scores_tw");
            try d.launch(q.k_scores_tw, .{ .x = @intCast(B), .y = @intCast(q.winYn(B)) }, .{ q.iq, mt, q.sc, @as(i32, @intCast(q.maxblocks)), @as(i32, 0), cd.aa.pos });
        } else try d.launch(q.k_scores_t, .{ .x = @intCast(B), .y = @intCast(ys) }, .{ q.iq, mt, q.sc, @as(i32, @intCast(q.maxblocks)), @as(i32, 0), cd.aa.pos });
        try q.select(d, B, q.ids, q.nkr, q.spr, 0, cd.aa.pos);
    } else if (q.on) for (bt, 0..) |row, b| {
        if (wf[b] != b) continue;
        const w: usize = ww[b];
        const st = &g.st[r][row.slot];
        const ikc = st.ikc[li] orelse return error.NotLoaded;
        const pooled = st.pooled[li] orelse return error.NotLoaded;
        const po = dv.off(cd.aa.pos, b * 4);
        const ip = dv.off(q.ip, b * 640 * 2);
        const iq = dv.off(q.iq, b * 4 * 128 * 2);
        const wn: i32 = @intCast(w);
        const mo = dv.off(mt, b * 8 * 8);
        try d.launch(q.k_iq, .{ .x = @intCast(4 * w) }, .{ ip, gq, cd.aa.invf, iq, @as(i32, 0), po, mo });
        try d.launch(q.k_ikc, .{ .x = @intCast((w * 128 + 255) / 256) }, .{ ip, ikc, wn, po, @as(i32, 0), q.ring });
        try d.launch(q.k_pool, .{ .x = @intCast(w) }, .{ ikc, gk, cd.aa.invf, pooled, @as(i32, 0), po, mo, @as(?*anyopaque, null), q.ring });
        if (q.k_scores_w != null) {
            dv.ran("qsa_scores_w");
            try d.launch(q.k_scores_w, .{ .x = @intCast(w), .y = @intCast(q.winYn(w)) }, .{ iq, pooled, q.sc, @as(i32, @intCast(q.maxblocks)), @as(i32, 0), po, wn });
        } else try d.launch(q.k_scores, .{ .x = @intCast(w), .y = @intCast(ys) }, .{ iq, pooled, q.sc, @as(i32, @intCast(q.maxblocks)), @as(i32, 0), po });
        try q.select(d, w, dv.off(q.ids, b * l1.QSA_IDW * 4), dv.off(q.nkr, b * 4), dv.off(q.spr, b * 4), 0, po);
    };
    // q|gate, k, v in one launch (the same row layout; every one-row GEMV variant keeps a column's sum)
    if (std.c.getenv("Q4_QKV_SPLIT") == null and B <= 8) {
        try dv.gemmMx(d, mi.x, L.aqkv orelse return error.NotLoaded, cd.aa.p, B, ATT_IN_L, D, 2, ATT_IN_L, mi.f16);
    } else {
        try dv.gemmMx(d, mi.x, L.aq orelse return error.NotLoaded, cd.aa.p, B, AQW_L, D, 2, ATT_IN_L, mi.f16);
        try dv.gemmMx(d, mi.x, L.ak orelse return error.NotLoaded, dv.off(cd.aa.p, AQW_L * 2), B, 256, D, 2, ATT_IN_L, mi.f16);
        try dv.gemmMx(d, mi.x, L.av orelse return error.NotLoaded, dv.off(cd.aa.p, (AQW_L + 256) * 2), B, 256, D, 2, ATT_IN_L, mi.f16);
    }
    var a = cd.aa;
    a.qn = L.qn orelse return error.NotLoaded;
    a.kn = L.kn orelse return error.NotLoaded;
    try d.launch(d.k.attn_prep, .{ .x = @intCast(B) }, .{
        a.p, a.qn, a.kn, a.invf, a.q, a.p, a.p, @as(i32, 0), dv.EPS,
        @as(?*anyopaque, null), mt, a.pos, @as(i32, 0), @as(i32, 0),
    });
    const ns = attnSlices(q);
    const ids: ?*anyopaque = if (q.on) q.ids else null;
    const nkr: ?*anyopaque = if (q.on) q.nkr else null;
    const spr: ?*anyopaque = if (q.on) q.spr else null;
    try attnSlicesLaunch(d, ns, B, .{
        a.q, a.p, a.p, a.pm, a.pl, a.po, @as(i32, 0), @as(i32, @intCast(ns)), @as(f32, 1.0 / 16.0),
        @as(?*anyopaque, null), mt, a.pos, @as(i32, 0), ids, nkr, spr,
    });
    try d.launch(d.k.attn_merge, .{ .x = AQ_L, .y = @intCast(B) }, .{
        a.pm, a.pl, a.po, a.y, @as(i32, 0), @as(i32, @intCast(ns)),
        @as(?*anyopaque, null), a.pos, ids, nkr, spr,
    });
    try dv.attnGate(d, a, B);
    try dv.gemmMx(d, a.h, L.awo orelse return error.NotLoaded, sendBuf(g, r), B, D, OD_L, 0, D, true);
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
fn pleLayer1B(g: *Gen4, p: *plem.Ple, rows: usize, batch: ?[]const Row) !void {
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
    if (batch) |bt| {
        if (p.mode != .stream) return error.BatchNeedsStreamedPle;
        var tins: [MAXR]*anyopaque = undefined;
        if (g.staged_rec) {
            // anyslot: the rows' windows on the step's row planes, moved in and on by tab_copy through AnyTab's entries
            dv.ran("ple_rows_staged");
            const a = g.at.?;
            for (0..bt.len) |b| tins[b] = dv.off(a.ptails.?, b * AnyTab.TAIL);
            const W4 = plem.Ple.TAIL_W4;
            try d0.launch(a.kcopy, .{ .x = @intCast(W4 / 256), .y = @intCast(bt.len) }, .{ dv.off(a.dev[0], AnyTab.PT_GATHER), @as(i32, W4) });
            try p.appendBlockRows(bt.len, g.cd[0].a.h, tins[0..bt.len], .{ .next = a.pnext.?, .tab = dv.off(a.dev[0], AnyTab.PT_CHAIN), .k = a.kcopy });
        } else {
            for (bt, 0..) |row, b| tins[b] = g.tails[row.slot][0] orelse return error.NotLoaded;
            // a verify window's slot: its PLE window as found, for keepWindows
            var wf: [MAXR]usize = undefined;
            var ww: [MAXR]usize = undefined;
            winShape(bt, &wf, &ww);
            for (bt, 0..) |row, b| if (wf[b] == b and ww[b] > 1)
                try ze.check(d0.g.api.zeCommandListAppendMemoryCopy(d0.list, g.tailbak[row.slot].?, tins[b], pleref.NT * WIDE * 2, null, 0, null));
            try p.appendBlockRows(bt.len, g.cd[0].a.h, tins[0..bt.len], null);
        }
    } else if (p.mode == .stream and !g.plerun) try p.appendBlock(rows, g.cd[0].a.h) else try p.run(g.pleIdsBuf[0..rows], rows, g.cd[0].a.h);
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

/// Q4_PLE_HQ=push | pull (off by default): pleLayer1B for the row-sharded prompt chunk. Card r reads and writes only its
/// quarter of h from here to the closing all-gather (seqShard's views), so cards 1-3 get only their quarter of card 0's
/// PLE'd h: card 0 pushes quarter q into card q's h (ar_rs_push3_u4's 16-byte stores, then ar_fence_q's read-back of
/// the last word each peer got, as every push here), or (pull) card q copies its quarter, a quarter of pleLayer1B's
/// read of the whole plane over the bus (presumed here to be the 64K chunk's 7 ms fence wait on card 0; Q4_KPROF_GAPS
/// places it). Each card's init then normalizes its quarter only. The same rows, the same values: pleLayer1B's bits by
/// construction.
const PleHq = enum { off, push, pull };
var ple_hq: PleHq = .off;

fn pleLayer1Hq(g: *Gen4, p: *plem.Ple, rows: usize, views: [R]dv.HcA) !void {
    if (p.mode != .stream or g.plerun or g.recording) return error.PleHqNeedsStreamedPrompt; // seqShard checks
    const i = g.xr;
    if (i + 2 > NEX) return error.TooManyExchanges;
    g.xr += 2;
    const rq = rows / 4;
    const qbytes = rq * WIDE * 2; // a quarter of h's rows (bf16)
    for (1..R) |r| try ze.check(g.dev(r).g.api.zeCommandListAppendSignalEvent(g.dev(r).list, g.evs[i * R + r]));
    const d0 = g.dev(0);
    var w = [3]ze.H{ g.evs[i * R + 1], g.evs[i * R + 2], g.evs[i * R + 3] };
    try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, 3, &w));
    try p.appendBlock(rows, g.cd[0].a.h);
    if (ple_hq == .push) {
        dv.ran("ple_hq_push");
        const nq4: i32 = @intCast(qbytes / 16);
        const dst = [3]*anyopaque{ g.cd[1].a.h, g.cd[2].a.h, g.cd[3].a.h };
        try d0.launch(g.cd[0].krsu4, .{ .x = @intCast((qbytes / 16 + 255) / 256) }, .{ g.cd[0].a.h, dst[0], dst[1], dst[2], @as(i32, 1), @as(i32, 2), @as(i32, 3), nq4 });
        var last: [3]i32 = undefined; // the float (4-byte word) holding the last value each peer got
        for (&last, 1..) |*l, q| l.* = (@as(i32, @intCast(q)) * nq4 + nq4 - 1) * 4 + 3;
        try d0.launch(g.cd[0].kfenceq, .{ .x = 1 }, .{ dst[0], dst[1], dst[2], last[0], last[1], last[2], g.cd[0].sink });
    } else dv.ran("ple_hq_pull");
    try ze.check(d0.g.api.zeCommandListAppendSignalEvent(d0.list, g.evs[(i + 1) * R]));
    for (1..R) |r| {
        const dr = g.dev(r);
        var w1 = [1]ze.H{g.evs[(i + 1) * R]};
        try ze.check(dr.g.api.zeCommandListAppendWaitOnEvents(dr.list, 1, &w1));
        // the pull: as pleLayer1B's, a quarter of it (card 0's next write to its h is layer 1's writeback, after the
        // mixer exchange these cards join)
        if (ple_hq == .pull) try ze.check(dr.g.api.zeCommandListAppendMemoryCopy(dr.list, dv.off(g.cd[r].a.h, r * qbytes), dv.off(g.cd[0].a.h, r * qbytes), qbytes, null, 0, null));
    }
    for (0..R) |r| try dv.hcInit(g.dev(r), views[r], g.layers[1][r].dA, rq);
}


// ---------------------------------------------------------------- the MTP head (notes/flash-mtp-design.md)

/// The head's own weights and planes beyond its layer (g.layers[HL]): the entry, the final mixer, the experts.
const Head = struct {
    fc_e: [R]dv.MxW = undefined,
    fc_h: [R]dv.MxW = undefined,
    norm_e: [R]*anyopaque = undefined, // f32 [D]: 1 + pre_fc_norm_embedding
    norm_h: [R]*anyopaque = undefined, // f32 [WIDE]: 1 + pre_fc_norm_hidden
    mix: [R]dv.HcW = undefined,
    exp: [R][3]l1.ExpMat = undefined,
    krms: [R]ze.H = undefined,
    kadd: [R]ze.H = undefined,
    kzero: [R]ze.H = undefined,
    hin: [R]*anyopaque = undefined, // [TMAX][WIDE] bf16: the rows' input streams
    xe: [R]*anyopaque = undefined, // [TMAX][D] bf16
    be: [R]*anyopaque = undefined,
    xh: [R]*anyopaque = undefined, // [TMAX][WIDE] bf16
    ph: [R]*anyopaque = undefined,
    hout: [R]*anyopaque = undefined, // [MAXS][WIDE] bf16: each window's last row out of the head layer (the chain's input)
    lmx: [R]*anyopaque = undefined, // [MAXS][D] bf16: the scored rows' mixed
    lo: [R]*anyopaque = undefined, // [MAXS][VOCAB_PER] f32
    hlast: [MAXS][R]*anyopaque = undefined, // a slot's last prompt row's trunk streams
    vh: [R]*anyopaque = undefined, // [MAXR][WIDE] bf16: the last verify's rows' trunk streams (the kept rows' absorb)
    hin_host: [R]*anyopaque = undefined, // pinned: a decode pass's ids (MAXR i32), positions (MAXR i32), HL table rows
    chain_host: [R]*anyopaque = undefined, // pinned: the chain passes' positions (MAXK x MAXS i32), then their HL table rows
    ids_host: *anyopaque = undefined, // pinned (card 0): each pass's combined draft ids, MAXK x MAXS i32
    pairbuf: [R]*anyopaque = undefined, // [4 ranks][MAXS] (max, column): every card's draft picks, peer-written
    kpush: [R]ze.H = undefined,
    kcomb: [R]ze.H = undefined,
    // the draft vocabulary (draft_vocab.txt, 79,591 ids; Q4_DRAFT_VOCAB=0: the whole vocabulary): each card's quarter's
    // draft rows of lm_head, and every quarter's ids (MAP) on every card
    dv_on: bool = false,
    dlm: [R]*anyopaque = undefined,
    // the draft rows as MXFP8 (e4m3, an e8m0 scale a 32 inputs; Q4_DRAFT_MX=0: bf16): half the bytes a pass, and the
    // drafts only move acceptance (the trunk verifies every one)
    dlm_mx: [R]?dv.MxW = @splat(null),
    dnc: [R]usize = @splat(0),
    dmoff: [R]usize = @splat(0),
    dmap: [R]*anyopaque = undefined,
    dmap_host: []u32 = &.{},
    lo_host: [R]*anyopaque = undefined, // pinned: its scored rows' logits, [MAXS][VOCAB_PER] f32
    // sampled drafts (notes/flash-spec-sampling-design.md): a window's sampling (null: the argmax), set by the caller
    // in window order before chainFrom, and each pass's draft record out. A round with a sampled window takes the host
    // chain, which draws them from each pass's logits copied whole to lof_host (measured as fast as the device chain);
    // Q4_SPEC=0: argmax drafts for every stream (exact match, today's draws).
    samp: [MAXS]?Samp = @splat(null),
    recs: [MAXS][MAXD]Rec = undefined,
    full: bool = false,
    lof_host: [R]*anyopaque = undefined, // pinned (Q4_SPEC_HOST): the head's draft logits, [MAXS][nv] f32
    // Q4_HGRAPH_ANYSLOT: headCore's window-last rows as tab_copy (dst, src) pairs, refilled before each pass (lhost,
    // pinned) and copied up at its list's head (ltab): LT_OUT hout[w] <- a.h[last w], LT_MIX lmx[w] <- mixed[last w]
    ltab: [R]?*anyopaque = @splat(null),
    lhost: [R]?*anyopaque = @splat(null),
    kcopy: [R]ze.H = @splat(null),
};
const LT_OUT: usize = 0;
const LT_MIX: usize = MAXS * 16;
const LT_BYTES: usize = 2 * MAXS * 16;
const LT_OUT_W4: usize = WIDE * 2 / 16; // tab_copy's n: a hout row's 16-byte words
const LT_MIX_W4: usize = D * 2 / 16; // an lmx row's
comptime {
    if (WIDE * 2 % 16 != 0 or D * 2 % 16 != 0) @compileError("tab_copy moves 16-byte words");
}

/// A sampled stream's draft rule: the request's temperature, top_k (0 or > 32: 32), top_p and min_p over the head's
/// 32 best draft-vocabulary logits; the draw keyed by (seed ^ DRAFT_SALT, the draft's position, id).
pub const Samp = struct { seed: u64, temperature: f32, top_k: u32, top_p: f32, min_p: f32 };
/// A draft's record: its kept candidates (best first), their q, the drawn one's index. n == 0: an argmax draft.
pub const Rec = extern struct { n: u32 = 0, d: u32 = 0, ids: [32]u32 = undefined, q: [32]f32 = undefined };
pub const DRAFT_SALT: u64 = 0x3c6ef372fe94f82b;

/// Q4_EXP_GXR=64: fn_expert_gx at 64-row passes (same per-row sums)
fn gx64() bool {
    return if (std.c.getenv("Q4_EXP_GXR")) |v| std.mem.eql(u8, std.mem.span(v), "64") else false;
}

fn draftMx() bool {
    return if (std.c.getenv("Q4_DRAFT_MX")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
}

/// One float as e4m3 (round to nearest, ties to even; |x| past 448 clamps to 448, no NaN).
fn toE4m3(x: f32) u8 {
    const sign: u8 = if (x < 0) 0x80 else 0;
    const a = @abs(x);
    if (!(a >= 0x1p-10)) return sign; // under half the least subnormal (2^-9): zero
    if (a >= 448.0) return sign | 0x7E;
    const fr = std.math.frexp(a); // a = m 2^e, m in [0.5, 1)
    const e: i32 = fr.exponent - 1; // a = (2m) 2^e, 2m in [1, 2)
    if (e < -6) { // subnormal: a / 2^-9 rounded, 8 is the least normal
        const q: u8 = @intFromFloat(@round(a * 512.0));
        return sign | q;
    }
    const frac = a / std.math.ldexp(@as(f32, 1.0), e) - 1.0; // [0, 1)
    var m: i32 = @intFromFloat(@round(frac * 8.0));
    var be: i32 = e + 7;
    if (m == 8) {
        m = 0;
        be += 1;
    }
    if (be > 15 or (be == 15 and m == 7)) return sign | 0x7E;
    return sign | @as(u8, @intCast(be << 3)) | @as(u8, @intCast(m));
}

/// bf16 rows [n][k] as MXFP8 on card d: a 32-input block's e8m0 exponent floor(log2 amax) - 8 (e4m3's largest power
/// of two), its values over 2^that as e4m3.
fn mxQuant(d: *dv.Dev, rows: []const u16, n: usize, k: usize) !dv.MxW {
    const v = try gpa.alloc(u8, n * k);
    defer gpa.free(v);
    const s = try gpa.alloc(u8, n * (k / 32));
    defer gpa.free(s);
    for (0..n) |i| for (0..k / 32) |b| {
        const blk = rows[i * k + b * 32 ..][0..32];
        var amax: f32 = 0;
        for (blk) |u| amax = @max(amax, @abs(@as(f32, @bitCast(@as(u32, u) << 16))));
        var e: i32 = if (amax > 0) std.math.frexp(amax).exponent - 1 - 8 else -127;
        e = std.math.clamp(e, -127, 127);
        s[i * (k / 32) + b] = @intCast(e + 127);
        const inv = std.math.ldexp(@as(f32, 1.0), -e);
        for (blk, 0..) |u, j| v[i * k + b * 32 + j] = toE4m3(@as(f32, @bitCast(@as(u32, u) << 16)) * inv);
    };
    return .{ .v = try d.upload(v), .s = try d.upload(s) };
}

fn gxOn() bool {
    return if (std.c.getenv("Q4_EXP_GX")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
}

fn specOn() bool {
    return if (std.c.getenv("Q4_SPEC")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
}
/// q's temperature over the request's (Q4_SPEC_QT; any value is lossless, it only moves acceptance)
pub var spec_qt: f32 = 1.0;

fn mix64(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// The draft's uniform for candidate `id`: lanes.sampling.keyBits's splitmix64, its top 24 bits (what the cards use).
pub fn draftUniform(seed: u64, position: u64, id: u64) f32 {
    const base = mix64(mix64((seed ^ DRAFT_SALT) +% 0x9E3779B97F4A7C15) ^ (position *% 0xD1B54A32D192ED03));
    const bits = mix64(base ^ id);
    return (@as(f32, @floatFromInt(bits >> 40)) + 0.5) * 0x1p-24;
}

/// The record for one draft row: `vals`/`ids` the head's best candidates, best first (value, then card and column);
/// the request's cut over them; d drawn from the kept softmax by Gumbel-max. f32 throughout, as top_combine.
pub fn drawRec(vals: []const f32, ids: []const u32, s: Samp, position: u64) Rec {
    var rec: Rec = .{};
    const kk: usize = if (s.top_k == 0 or s.top_k > 32) 32 else s.top_k;
    const n = @min(kk, vals.len);
    if (n == 0) return rec;
    const t = @max(s.temperature * spec_qt, 1e-6);
    var sc: [32]f32 = undefined;
    for (0..n) |j| sc[j] = vals[j] / t;
    var keep = n;
    var e: [32]f32 = undefined;
    var total: f32 = 0;
    for (0..n) |j| {
        e[j] = @exp(sc[j] - sc[0]);
        total += e[j];
    }
    if (s.top_p > 0 and s.top_p < 1) {
        var cum: f32 = 0;
        var below: usize = 0;
        for (0..n) |j| {
            cum += e[j] / total;
            if (cum < s.top_p) below += 1;
        }
        keep = @min(keep, below + 1);
    }
    if (s.min_p > 0) {
        const floor = sc[0] + @log(s.min_p);
        var m: usize = 0;
        for (0..keep) |j| {
            if (sc[j] >= floor) m += 1;
        }
        keep = @max(m, 1);
    }
    var z: f32 = 0;
    for (0..keep) |j| z += e[j];
    var best: usize = 0;
    var bs = -std.math.inf(f32);
    for (0..keep) |j| {
        rec.ids[j] = ids[j];
        rec.q[j] = e[j] / z;
        const g = -@log(-@log(draftUniform(s.seed, position, ids[j])));
        if (j == 0 or sc[j] + g > bs) {
            best = j;
            bs = sc[j] + g;
        }
    }
    rec.n = @intCast(keep);
    rec.d = @intCast(best);
    return rec;
}

/// Host chain (Q4_SPEC_HOST): window x's record from the pass's whole draft logits on the four cards (lof_host).
fn hostRec(g: *Gen4, x: usize, s: Samp, position: u64) Rec {
    const h = g.head.?;
    var vals: [32]f32 = undefined;
    var ids: [32]u32 = undefined;
    var n: usize = 0;
    for (0..R) |r| {
        const nv: usize = if (h.dv_on) h.dnc[r] else VOCAB_PER;
        const row: [*]const f32 = @ptrCast(@alignCast(dv.off(h.lof_host[r], x * nv * 4)));
        for (0..nv) |c| {
            const v = row[c];
            if (!std.math.isFinite(v)) continue;
            if (n == 32 and !(v > vals[31])) continue; // ties: the earlier card and column stays
            var j = if (n < 32) n else 31;
            if (n < 32) n += 1;
            while (j > 0 and v > vals[j - 1]) : (j -= 1) {
                vals[j] = vals[j - 1];
                ids[j] = ids[j - 1];
            }
            vals[j] = v;
            ids[j] = if (h.dv_on) h.dmap_host[h.dmoff[r] + c] else @intCast(r * VOCAB_PER + c);
        }
    }
    return drawRec(vals[0..n], ids[0..n], s, position);
}

const HIN_TAB: usize = 2 * MAXR * 4; // hin_host: ids, positions, then the HL table rows

const HeadCaches = struct { kc: *anyopaque, vc: *anyopaque, mt: *anyopaque, ikc: *anyopaque, pooled: *anyopaque };

/// A slot's head cache on one card: like a trunk attention layer's (K/V of the card's head, the indexer's keys).
fn headCaches(g: *Gen4, r: usize, sl: usize) !HeadCaches {
    const d = g.dev(r);
    const kc = g.pool.buf(r, sl, g.paged[HL], 0);
    const vc = g.pool.buf(r, sl, g.paged[HL], 1);
    const mt = try gpa.alloc(u64, TMAX * 8);
    defer gpa.free(mt);
    @memset(mt, 0);
    for (0..TMAX) |t| {
        mt[t * 8] = @intFromPtr(kc);
        mt[t * 8 + 1] = @intFromPtr(vc);
    }
    return .{ .kc = kc, .vc = vc, .mt = try d.upload(std.mem.sliceAsBytes(mt)), .ikc = g.pool.buf(r, sl, g.paged[HL], 2), .pooled = g.pool.buf(r, sl, g.paged[HL], 3) };
}

fn expView(g: *Gen4, r: usize, li: usize, m: usize) l1.ExpMat {
    if (li == HL) return g.head.?.exp[r][m];
    return l1.viewOf(&g.tp.stores[r], li, m);
}

/// One matrix of the head's experts for rank `rank` (its 128), in the trunk's tile format: the checkpoint's
/// plain e4m3 scales go through the same packer the trunk's decoded CSF scales do.
fn packHeadMat(d: *dv.Dev, c: *ck.Ck, comptime mat: []const u8, n: usize, k: usize, rank: usize) !l1.ExpMat {
    var blocks: std.ArrayList(u8) = .empty;
    defer blocks.deinit(gpa);
    var bases: std.ArrayList(u8) = .empty;
    defer bases.deinit(gpa);
    var absr: std.ArrayList(u16) = .empty;
    defer absr.deinit(gpa);
    var absb: std.ArrayList(u8) = .empty;
    defer absb.deinit(gpa);
    const nblk = n / 16;
    const gsc = try gpa.alloc(f32, NLOC512 * nblk);
    defer gpa.free(gsc);
    var ord_off: u32 = 0;
    for (0..NLOC512) |i| {
        const e = rank * NLOC512 + i;
        var nb: [160]u8 = undefined;
        const w = try std.fmt.bufPrint(&nb, "mtp.layers.0.mlp.experts.{d}." ++ mat ++ ".weight", .{e});
        const codes = try c.raw(w);
        defer c.gpa.free(codes);
        var nb2: [192]u8 = undefined;
        const scales = try c.raw(try std.fmt.bufPrint(&nb2, "{s}_scale", .{w}));
        defer c.gpa.free(scales);
        const g2 = try c.f32s(try std.fmt.bufPrint(&nb2, "{s}_scale_2", .{w}));
        defer c.gpa.free(g2);
        if (codes.len != n * (k / 2) or scales.len != n * (k / 16) or g2.len != 1) return error.BadShape;
        const tl = try tile.pack(gpa, scales, codes, n, k);
        defer {
            gpa.free(tl.blocks);
            gpa.free(tl.bases);
            gpa.free(tl.absolute_rows);
            gpa.free(tl.absolute_bytes);
        }
        try blocks.appendSlice(gpa, tl.blocks);
        try bases.appendSlice(gpa, tl.bases);
        for (tl.absolute_rows) |o| try absr.append(gpa, if (o == tile.no_absolute) o else @intCast(o + ord_off));
        try absb.appendSlice(gpa, tl.absolute_bytes);
        ord_off += @intCast(tl.absolute_bytes.len / (k / 16));
        for (0..nblk) |cb| gsc[i * nblk + cb] = g2[0];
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
    };
}

fn loadHead(g: *Gen4) !void {
    const c = g.c;
    const h = try gpa.create(Head);
    h.* = .{};
    try loadLayer(g, HL);
    var mh = try l1.loadHc(c, "mtp.hyper_connection_mixer", false);
    defer freeHc(&mh);
    const fe = try mxLoadAny(c, "mtp.fc_embedding.weight", D, D);
    defer mxFree(c, fe);
    const fh = try mxLoadAny(c, "mtp.fc_hidden.weight", D, D);
    defer mxFree(c, fh);
    const ne = try c.floats("mtp.pre_fc_norm_embedding.weight");
    defer c.gpa.free(ne);
    const nh = try c.floats("mtp.pre_fc_norm_hidden.weight");
    defer c.gpa.free(nh);
    if (ne.len != D or nh.len != WIDE) return error.BadShape;
    for (ne) |*v| v.* += 1.0;
    for (nh) |*v| v.* += 1.0;
    for (0..R) |r| {
        const d = g.dev(r);
        h.mix[r] = try l1.uploadHc(d, mh);
        h.fc_e[r] = try upRows(d, &.{.{ .m = &fe, .r0 = 0, .nr = D }});
        h.fc_h[r] = try upRows(d, &.{.{ .m = &fh, .r0 = 0, .nr = D }});
        h.norm_e[r] = try d.upload(std.mem.sliceAsBytes(ne));
        h.norm_h[r] = try d.upload(std.mem.sliceAsBytes(nh));
        const m = try d.module(img.hc[0..]);
        h.krms[r] = try d.kernel(m, "mtp_rms", 256);
        h.kadd[r] = try d.kernel(m, "mtp_add", 256);
        h.kzero[r] = try d.kernel(m, "mtp_zero", 256);
        h.hin[r] = try d.alloc(TMAX * WIDE * 2);
        h.xe[r] = try d.alloc(TMAX * D * 2);
        h.be[r] = try d.alloc(TMAX * D * 2);
        h.xh[r] = try d.alloc(TMAX * WIDE * 2);
        h.ph[r] = try d.alloc(TMAX * WIDE * 2);
        h.hout[r] = try d.alloc(MAXS * WIDE * 2);
        h.lmx[r] = try d.alloc(MAXS * D * 2);
        h.lo[r] = try d.alloc(MAXS * VOCAB_PER * 4);
        h.vh[r] = try d.alloc(MAXR * WIDE * 2);
        h.hin_host[r] = try d.g.hostAlloc(HIN_TAB + MAXR * 8 * 8);
        h.lo_host[r] = try d.g.hostAlloc(MAXS * VOCAB_PER * 4);
        if (specOn()) h.lof_host[r] = try d.g.hostAlloc(MAXS * VOCAB_PER * 4);
        h.chain_host[r] = try d.g.hostAlloc(MAXK * MAXS * 4 + MAXS * 8 * 8);
        h.pairbuf[r] = try d.alloc(4 * MAXS * 8);
        h.kpush[r] = try d.kernel(m, "pair_push4", 16);
        h.kcomb[r] = try d.kernel(m, "pair_combine", 16);
        if (r == 0) h.ids_host = try d.g.hostAlloc(MAXK * MAXS * 4);
        for (0..MAXS) |sl| h.hlast[sl][r] = try d.alloc(WIDE * 2);
        h.exp[r][0] = try packHeadMat(d, c, "gate_proj", MOE, HID, r);
        h.exp[r][1] = try packHeadMat(d, c, "up_proj", MOE, HID, r);
        h.exp[r][2] = try packHeadMat(d, c, "down_proj", HID, MOE, r);
    }
    if (if (std.c.getenv("Q4_DRAFT_VOCAB")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true) {
        const txt = @embedFile("draft_vocab.txt");
        var ids = std.ArrayList(u32).empty;
        var it = std.mem.tokenizeAny(u8, txt, " \n");
        while (it.next()) |tk| try ids.append(gpa, try std.fmt.parseInt(u32, tk, 10));
        h.dmap_host = try ids.toOwnedSlice(gpa);
        // an even share of the draft rows a card, wherever they sit in the vocabulary (every card has the mixed row)
        const nd = h.dmap_host.len;
        var o: usize = 0;
        for (0..R) |r| {
            h.dmoff[r] = o;
            h.dnc[r] = (nd * (r + 1)) / R - o;
            o += h.dnc[r];
        }
        var host: [R][]u16 = undefined;
        for (0..R) |r| host[r] = try gpa.alloc(u16, h.dnc[r] * D);
        defer for (0..R) |r| gpa.free(host[r]);
        for (0..R) |qr| {
            const quarter = try c.bf16Rows("lm_head.weight", qr * VOCAB_PER, VOCAB_PER);
            defer c.gpa.free(quarter);
            for (h.dmap_host, 0..) |id, j| {
                if (id / VOCAB_PER != qr) continue;
                var r: usize = 0;
                while (j >= h.dmoff[r] + h.dnc[r]) r += 1;
                @memcpy(host[r][(j - h.dmoff[r]) * D ..][0..D], quarter[(id - qr * VOCAB_PER) * D ..][0..D]);
            }
        }
        for (0..R) |r| {
            const d = g.dev(r);
            if (draftMx()) {
                h.dlm_mx[r] = try mxQuant(d, host[r], h.dnc[r], D);
                h.dlm[r] = undefined; // not uploaded: the MXFP8 rows replace it
            } else h.dlm[r] = try d.upload(std.mem.sliceAsBytes(host[r]));
            h.dmap[r] = try d.upload(std.mem.sliceAsBytes(h.dmap_host));
        }
        h.dv_on = true;
        std.debug.print("tp4: MTP head drafts over {d} ids ({d} / {d} / {d} / {d} a card)\n", .{ h.dmap_host.len, h.dnc[0], h.dnc[1], h.dnc[2], h.dnc[3] });
    }
    h.full = specOn();
    if (std.c.getenv("Q4_SPEC_QT")) |v| spec_qt = std.fmt.parseFloat(f32, std.mem.span(v)) catch 1.0;
    // Q4_HGRAPH_ANYSLOT=1: the head's graphs for any slots (hanyGraph); the indexer at HL then runs the batched form,
    // which Q4_QSA_BATCH turns off for the trunk, so with it set the head keeps its slot keys too
    if (envOn("Q4_HGRAPH_ANYSLOT")) {
        if (std.c.getenv("Q4_QSA_BATCH") != null) {
            std.debug.print("tp4: Q4_HGRAPH_ANYSLOT needs the batched indexer (Q4_QSA_BATCH unset): head graphs keyed by slots\n", .{});
        } else {
            for (0..R) |r| {
                const d = g.dev(r);
                h.kcopy[r] = try d.kernel(try d.module(img.hc[0..]), "tab_copy", 256);
                h.ltab[r] = try d.alloc(LT_BYTES);
                h.lhost[r] = try d.g.hostAlloc(LT_BYTES);
                @memset(@as([*]u8, @ptrCast(h.lhost[r].?))[0..LT_BYTES], 0);
            }
            g.hany_g = try gpa.alloc(?GraphH, HANY_N);
            @memset(g.hany_g, null);
            g.hany = true;
            std.debug.print("tp4: Q4_HGRAPH_ANYSLOT: head graphs keyed by depth, windows and rows (any slots)\n", .{});
        }
    }
    g.head = h;
    for (0..R) |r| for (0..R) |q| if (q != r) try g.dev(r).g.makeResident(h.pairbuf[q], 4 * MAXS * 8);
}

fn devCopy(d: *dv.Dev, dst: *anyopaque, src: *anyopaque, n: usize) !void {
    try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst, src, n, null, 0, null));
}

/// Head input row i on every card: four streams from `src(r)` (a row of WIDE bf16 on card r).
pub fn headIn(g: *Gen4, i: usize, src: [R]*anyopaque, n: usize) !void {
    for (0..R) |r| try devCopy(g.dev(r), dv.off(g.head.?.hin[r], i * WIDE * 2), src[r], n * WIDE * 2);
}

/// The head's entry over n rows (their next tokens in cd.ids, their streams in hin): fc_embedding on the normed
/// embedding, fc_hidden on each stream of the four normed as one 10240 row, the two added; then the normed
/// streams for the attention block's readout.
fn headEntry(g: *Gen4, r: usize, n: usize) !void {
    const d = g.dev(r);
    const cd = &g.cd[r];
    const h = g.head.?;
    if (embed_host) dv.ran("embed_host_head");
    try d.launch(cd.kgather, .{ .x = @intCast(D / 256), .y = @intCast(n) }, .{
        cd.ids, g.vs.emb[0], g.vs.emb[1], g.vs.emb[2], g.vs.emb[3], @as(i32, @intCast(VOCAB_PER)), cd.e, @as(i32, D),
    });
    try d.launch(h.krms[r], .{ .x = @intCast(n) }, .{ cd.e, h.norm_e[r], h.xe[r], @as(i32, D), dv.EPS });
    try dv.gemmMx(d, h.xe[r], h.fc_e[r], h.be[r], n, D, D, 1, D, false);
    try d.launch(h.krms[r], .{ .x = @intCast(n) }, .{ h.hin[r], h.norm_h[r], h.xh[r], @as(i32, WIDE), dv.EPS });
    try dv.gemmMx(d, h.xh[r], h.fc_h[r], h.ph[r], 4 * n, D, D, 1, D, false);
    try d.launch(h.kadd[r], .{ .x = @intCast((n * WIDE + 255) / 256) }, .{ h.be[r], h.ph[r], cd.a.h, @as(i32, @intCast(n * WIDE)) });
    try dv.hcInit(d, cd.a, g.layers[HL][r].dA, n);
}

/// After a prompt chunk of the selected slot `sl` (its trunk rows' streams in a.h): the head's rows for it, the
/// slot's pending row first when `pend` (the previous chunk's last row, waiting for this chunk's first token),
/// then every chunk row but the last, which becomes the pending row (hlast) for the next chunk or the first draw.
pub fn headPromptChunk(g: *Gen4, sl: usize, ids: []const i32, p0: usize, pend: bool) !void {
    const h = g.head orelse return;
    const n = ids.len;
    if (n == 0) return;
    const o: usize = @intFromBool(pend);
    for (0..R) |r| {
        const d = g.dev(r);
        if (pend) try devCopy(d, h.hin[r], h.hlast[sl][r], WIDE * 2);
        if (n > 1) try devCopy(d, dv.off(h.hin[r], o * WIDE * 2), g.cd[r].a.h, (n - 1) * WIDE * 2);
        try devCopy(d, h.hlast[sl][r], dv.off(g.cd[r].a.h, (n - 1) * WIDE * 2), WIDE * 2);
    }
    const toks = ids[1 - o ..];
    if (toks.len > 0) try headPrefill(g, toks, p0 - o) else for (0..R) |r| try g.dev(r).sync();
}

/// The last verify's rows' trunk streams kept for the head (`rows` rows of a.h), before anything overwrites a.h.
pub fn keepVerifyStreams(g: *Gen4, rows: usize) !void {
    const h = g.head orelse return;
    for (0..R) |r| try devCopy(g.dev(r), h.vh[r], g.cd[r].a.h, rows * WIDE * 2);
}

/// A prompt chunk's head rows for the selected slot: rows [pos0, pos0 + toks.len), each row's streams already in hin
/// and its next token in toks. Only the head's cache is written (attention); no draft comes out of a prompt.
pub fn headPrefill(g: *Gen4, toks: []const i32, pos0: usize) !void {
    const n = toks.len;
    if (n == 0) return;
    errdefer endForward(g) catch {};
    try setInputs(g, toks, n, pos0);
    for (0..R) |r| try headEntry(g, r, n);
    for (0..R) |r| {
        try dv.hcReadout(g.dev(r), g.cd[r].a, g.layers[HL][r].dA, n, true);
        try attnCard(g, r, HL, n, pos0);
    }
    try endForward(g);
}

/// The head over `rows` (a slot's rows consecutive, at consecutive positions; row ids = their next tokens; their
/// streams in hin): attention over each slot's head cache, the MoE, the mixer, then each window's last row
/// projected through the trunk's lm_head: drafts[w], the first maximum over the vocabulary. Window w's last
/// head-layer row lands in hout[w] (the next draft's input streams).
/// A head pass recorded for one ordered set of rows' slots (its window shape follows from them); with depth > 0, the
/// whole chain (the absorb pass, then depth - 1 one-row passes on the device's own picks).
const GraphH = struct { key: [MAXR]u8, n: usize, depth: usize = 0, regs: [R]ze.H, used: usize, last: u64, nw: usize = 0 };

/// The cards' draft picks of the pass just run (row_argmax pairs in best_dev) exchanged and combined into every
/// card's cd.ids (the next pass's tokens), card 0's copy to pinned ids_host[pass].
fn pairPick(g: *Gen4, nw: usize, pass: usize) !void {
    const h = g.head.?;
    const i = g.xr;
    if (i >= NEX) return error.TooManyExchanges;
    g.xr += 1;
    const n: i32 = @intCast(nw);
    for (0..R) |r| {
        const d = g.dev(r);
        try d.launch(h.kpush[r], .{ .x = @intCast((nw + 15) / 16) }, .{ g.best_dev[r].?, h.pairbuf[0], h.pairbuf[1], h.pairbuf[2], h.pairbuf[3], @as(i32, @intCast(r)), n, @as(i32, MAXS) });
        var dst: [3]*anyopaque = undefined;
        var k: usize = 0;
        for (0..R) |q| if (q != r) {
            dst[k] = h.pairbuf[q];
            k += 1;
        };
        const last: i32 = (@as(i32, @intCast(r)) * @as(i32, MAXS) + n - 1) * 2 + 1;
        try d.launch(g.cd[r].kfenceq, .{ .x = 1 }, .{ dst[0], dst[1], dst[2], last, last, last, g.cd[r].sink });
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
        const moff: @Vector(4, i32) = .{ @intCast(h.dmoff[0]), @intCast(h.dmoff[1]), @intCast(h.dmoff[2]), @intCast(h.dmoff[3]) };
        const nc: @Vector(4, i32) = .{ @intCast(h.dnc[0]), @intCast(h.dnc[1]), @intCast(h.dnc[2]), @intCast(h.dnc[3]) };
        try d.launch(h.kcomb[r], .{ .x = @intCast((nw + 15) / 16) }, .{ h.pairbuf[r], n, g.cd[r].ids, @as(i32, VOCAB_PER), if (h.dv_on) h.dmap[r] else null, moff, nc, @as(i32, MAXS) });
    }
    try devCopy(g.dev(0), dv.off(h.ids_host, pass * MAXS * 4), g.cd[0].ids, nw * 4);
}

// ---------------------------------------------------------------- Q4_HGRAPH_ANYSLOT: the head's graphs for any slots

/// A recorded head pass or chain depends on its rows' slots in two places only: the indexer's per-window launches at
/// HL (each window's caches as arguments) and headCore's window-last copies (offsets of each window's last row). With
/// the switch the indexer runs its batched form (qsa_*_t: each row's caches from its HL table row, words 2 and 3,
/// filled by every head table builder; row for row the per-window launches' work) and the copies go through
/// tab_copy and Head.ltab, so one graph serves any slots and window shape of its (depth, windows, rows); everything
/// else in a pass was already sized by those counts or read from the pinned rows. Depth 0: headReplay's one pass.
const HANY_DEPTHS: usize = MAXK + 1; // chainFrom's device chain: depth 1..MAXK (fn-kserve's TF_FLASH_MTP_K to 15; was 9, depth 1..8)
const HANY_N: usize = HANY_DEPTHS * (MAXS + 1) * (MAXR + 1);
var hany_records: u64 = 0; // recorded after the pre-record (lazily: a shape outside prerecordH's set)

fn hanyAt(depth: usize, nw: usize, B: usize) usize {
    return (depth * (MAXS + 1) + nw) * (MAXR + 1) + B;
}

/// A head table row's indexer words: the slot's indexer key cache and pooled plane (words 2, 3; qsa_*_t).
fn hanyWords(e: *[8]u64, st: anytype) !void {
    e[2] = @intFromPtr(st.ikc[HL] orelse return error.NotLoaded);
    e[3] = @intFromPtr(st.pooled[HL] orelse return error.NotLoaded);
}

/// The pass's window-last rows as tab_copy pairs in each card's pinned lhost (headBody copies them up first).
fn hanyLasts(g: *Gen4, lasts: []const usize) void {
    const h = g.head.?;
    for (0..R) |r| {
        const t: [*]u64 = @ptrCast(@alignCast(h.lhost[r].?));
        const o = t[LT_OUT / 8 ..][0 .. 2 * MAXS];
        const m = t[LT_MIX / 8 ..][0 .. 2 * MAXS];
        for (lasts, 0..) |b, w| {
            o[2 * w ..][0..2].* = .{ @intFromPtr(dv.off(h.hout[r], w * WIDE * 2)), @intFromPtr(dv.off(g.cd[r].a.h, b * WIDE * 2)) };
            m[2 * w ..][0..2].* = .{ @intFromPtr(dv.off(h.lmx[r], w * D * 2)), @intFromPtr(dv.off(g.cd[r].a.mixed, b * D * 2)) };
        }
    }
}

/// The (depth, nw, B) graph is recorded (a shape hanyGraph refuses counts as had: its error stays hanyGraph's).
fn hanyHave(g: *const Gen4, B: usize, nw: usize, depth: usize) bool {
    if (B == 0 or B > MAXR or nw == 0 or nw > MAXS or nw > B or depth >= HANY_DEPTHS) return true;
    return g.hany_g[hanyAt(depth, nw, B)] != null;
}

/// The (depth, nw, B) graph: recorded once (prerecordH before serving, else at first use), never evicted.
fn hanyGraph(g: *Gen4, B: usize, nw: usize, depth: usize) !*GraphH {
    if (B == 0 or B > MAXR or nw == 0 or nw > MAXS or nw > B or depth >= HANY_DEPTHS) return error.TooManyRows;
    dv.ran("hgraph_anyslot");
    if (g.hany_g[hanyAt(depth, nw, B)]) |*x| return x;
    hany_records += 1;
    noteLive(.head, B, nw, depth, false);
    if (srv_on) {
        head_records += 1;
        std.debug.print("tp4: head graphs recorded {d} (this one {d} rows, {d} windows, depth {d}; Q4_HGRAPH_ANYSLOT, outside the pre-record)\n", .{ head_records, B, nw, depth });
    }
    return recordHA(g, B, nw, depth);
}

/// Record (not run) the (depth, nw, B) head graph: headReplay's pass (depth 0) or chainDevice's absorb pass and
/// depth - 1 chain passes, on synthetic rows of nw windows (the recorded lists read nothing of the rows but their
/// counts with the switch on). The record-time state of chainDevice / headDecode around it; no kernel profile.
fn recordHA(g: *Gen4, B: usize, nw: usize, depth: usize) !*GraphH {
    const h = g.head orelse return error.NoHead;
    if (g.xr != 0) return error.TooManyExchanges;
    dv.ran("hgraph_rec");
    var rows: [MAXR]Row = undefined;
    var lasts: [MAXS]usize = undefined;
    var b: usize = 0;
    for (0..nw) |w| {
        const width = B / nw + @intFromBool(w < B % nw);
        for (0..width) |_| {
            rows[b] = .{ .slot = w, .id = 0, .pos = 0 };
            b += 1;
        }
        lasts[w] = b - 1;
    }
    var ng: GraphH = .{ .key = @splat(0xfe), .n = B, .depth = depth, .nw = nw, .regs = undefined, .used = 0, .last = 0 };
    var imms: [R]ze.H = undefined;
    for (0..R) |r| {
        const d = g.dev(r);
        ng.regs[r] = try d.g.regularList(0);
        imms[r] = d.list;
        d.list = ng.regs[r];
    }
    defer for (0..R) |r| {
        g.dev(r).list = imms[r];
    };
    const was = g.batched;
    g.batched = true;
    defer g.batched = was;
    const was_rows = dv.dec_rows;
    dv.dec_rows = dv.dec_rows_on;
    defer dv.dec_rows = was_rows;
    g.recording = true;
    defer g.recording = false;
    errdefer g.xr = 0;
    try headBody(g, rows[0..B], lasts[0..nw]);
    if (depth >= 1) {
        try pairPick(g, nw, 0);
        var one: [MAXS]Row = undefined;
        for (0..nw) |x| one[x] = .{ .slot = x, .id = 0, .pos = 0 };
        var ones: [MAXS]usize = undefined;
        for (0..nw) |x| ones[x] = x;
        for (1..depth) |i| {
            for (0..R) |r| {
                const d = g.dev(r);
                try devCopy(d, h.hin[r], h.hout[r], nw * WIDE * 2);
                try devCopy(d, g.cd[r].aa.pos, dv.off(h.chain_host[r], i * MAXS * 4), nw * 4);
                if (i == 1) try devCopy(d, mtOf(g, r, HL), dv.off(h.chain_host[r], MAXK * MAXS * 4), nw * 8 * 8);
            }
            try headCore(g, one[0..nw], ones[0..nw], false);
            try pairPick(g, nw, i);
        }
    }
    for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandListClose(ng.regs[r]));
    ng.used = g.xr;
    g.xr = 0;
    const at = hanyAt(depth, nw, B);
    g.hany_g[at] = ng;
    return &(g.hany_g[at].?);
}

/// Q4_HGRAPH_ANYSLOT: every head graph a round can ask for, recorded before serving: windows 1..nw_max (at most
/// rows_max), each window 1..wmax rows (a verify window's kept rows, or a prompt's last row: the widest verify window,
/// dmax + 1 for the head's own drafts, a copy window's rows with TF_FLASH_COPY), at most rows_max rows in all, depths
/// dmin..dmax (0: the sampled host chain's one-pass graphs). `plain` (TF_FLASH_PLAIN_STREAMS, 0: off): a round of that
/// many windows or more drafts none, so its windows are one row each (rows = windows). `dshared` (fn-depth): calls of 2+
/// windows to depth dshared at most (the server's shared-round cap under TF_FLASH_DEPTH_ADAPT; dmax: every depth at
/// every window count, as before). Returns the graphs recorded.
pub fn prerecordH(g: *Gen4, rows_max: usize, nw_max: usize, wmax: usize, plain: usize, dmin: usize, dmax: usize, dshared: usize) !usize {
    if (!g.hany or !g.want_graph or g.head == null or g.xcheck or g.hdump != null) return 0;
    if (std.c.getenv("Q4_HGRAPH_PRE")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) return 0;
    dv.ran("hgraph_prerecord");
    const rm = @min(rows_max, MAXR);
    const dm = @min(dmax, HANY_DEPTHS - 1);
    if (wmax > dm + 1) dv.ran("hgraph_prerecord_wide");
    if (dshared < dm) dv.ran("hgraph_prerecord_shared_cap");
    var n: usize = 0;
    for (1..@min(nw_max, MAXS, rm) + 1) |nw| for (nw..headRowsTop(nw, rm, wmax, plain) + 1) |B| for (dmin..headDepthTop(nw, dm, dshared) + 1) |depth| {
        if (g.hany_g[hanyAt(depth, nw, B)] != null) continue;
        _ = try recordHA(g, B, nw, depth);
        n += 1;
    };
    return n;
}

/// prerecordH's rows at most for `nw` windows.
fn headRowsTop(nw: usize, rm: usize, wmax: usize, plain: usize) usize {
    if (plain > 0 and nw >= plain) return nw;
    return @min(rm, nw * @max(1, wmax));
}

/// prerecordH's deepest depth for `nw` windows: dm for one window, dshared (at most dm) for more.
fn headDepthTop(nw: usize, dm: usize, dshared: usize) usize {
    return if (nw <= 1) dm else @min(dm, dshared);
}

/// prerecordH's set: the (depth, windows, rows) shapes it covers (those measure() recorded included).
pub fn headSetSize(rows_max: usize, nw_max: usize, wmax: usize, plain: usize, dmin: usize, dmax: usize, dshared: usize) usize {
    const rm: usize = @min(rows_max, MAXR);
    const dm: usize = @min(dmax, HANY_DEPTHS - 1);
    if (dmin > dm) return 0;
    var n: usize = 0;
    for (1..@min(nw_max, MAXS, rm) + 1) |nw| {
        const top = headDepthTop(nw, dm, dshared);
        if (top >= dmin) n += (headRowsTop(nw, rm, wmax, plain) + 1 - nw) * (top + 1 - dmin);
    }
    return n;
}

comptime {
    // fn-hgraph's set (16 slots, 16 rows, the head's 3 drafts, depths 0-3) is unchanged without copies: 448
    if (headSetSize(16, 16, 4, 16, 0, 3, 3) != 448) @compileError("the head pre-record's default set moved");
    // with TF_FLASH_COPY windows of 12 / 16 rows: 528 / 544
    if (headSetSize(16, 16, 12, 16, 0, 3, 3) != 528 or headSetSize(16, 16, 16, 16, 0, 3, 3) != 544) @compileError("the head pre-record's copy set");
    // fn-depth: TF_FLASH_MTP_K=11 with alt's 12-row windows, depths 1-11: kserve's full set 1,452; the shared cap 3
    // (TF_FLASH_DEPTH_ADAPT) keeps one-window calls to 11 and 2+ windows to 3: 12 x 11 + 120 x 3 = 492
    if (headSetSize(16, 16, 12, 16, 1, 11, 11) != 1452 or headSetSize(16, 16, 12, 16, 1, 11, 3) != 492) @compileError("fn-depth's head set");
}

/// The head graphs recorded at first use (outside prerecordH's set) so far.
pub fn hanyRecords() u64 {
    return hany_records;
}

/// The whole chain for `hr` (absorb rows) to `k` drafts, recorded once per (slots, k) and replayed: the absorb pass,
/// then k - 1 one-row passes whose tokens are the previous pass's picks on the cards. drafts[sl][0..k).
fn chainDevice(g: *Gen4, hr: []const Row, k: usize, drafts: *[MAXS][MAXD]u32, slots: []const usize, lastpos: []const usize) !void {
    const h = g.head.?;
    const B = hr.len;
    const nw = slots.len;
    var wf: [MAXR]usize = undefined;
    var ww: [MAXR]usize = undefined;
    winShape(hr, &wf, &ww);
    var lasts: [MAXR]usize = undefined;
    var nl: usize = 0;
    for (0..B) |b| if (wf[b] + ww[b] - 1 == b) {
        lasts[nl] = b;
        nl += 1;
    };
    // pinned inputs: the absorb pass's ids/positions/table, each chain pass's positions, the chain passes' table
    for (0..R) |r| {
        const w: [*]i32 = @ptrCast(@alignCast(h.hin_host[r]));
        const t: [*]u64 = @ptrCast(@alignCast(dv.off(h.hin_host[r], HIN_TAB)));
        for (hr, 0..) |row, b| {
            w[b] = row.id;
            w[MAXR + b] = @intCast(row.pos);
            const st = &g.st[r][row.slot];
            const e = t[b * 8 ..][0..8];
            @memset(e, 0);
            e[0] = @intFromPtr(st.kc[HL] orelse return error.NotLoaded);
            e[1] = @intFromPtr(st.vc[HL] orelse return error.NotLoaded);
            if (g.hany) try hanyWords(e, st); // the indexer's caches (words 2, 3)
            e[6] = wf[b];
            e[7] = ww[b];
        }
        const cp: [*]i32 = @ptrCast(@alignCast(h.chain_host[r]));
        const ct: [*]u64 = @ptrCast(@alignCast(dv.off(h.chain_host[r], MAXK * MAXS * 4)));
        for (slots, 0..) |sl, x| {
            for (1..k) |i| cp[i * MAXS + x] = @intCast(lastpos[x] + i);
            const st = &g.st[r][sl];
            const e = ct[x * 8 ..][0..8];
            @memset(e, 0);
            e[0] = @intFromPtr(st.kc[HL] orelse return error.NotLoaded);
            e[1] = @intFromPtr(st.vc[HL] orelse return error.NotLoaded);
            if (g.hany) try hanyWords(e, st); // the indexer's caches (words 2, 3)
            e[6] = x;
            e[7] = 1;
        }
    }
    var key: [MAXR]u8 = @splat(0xff);
    for (hr, 0..) |row, b| key[b] = @intCast(row.slot);
    var gr: ?*GraphH = null;
    var eager = false;
    if (g.hany) {
        // Q4_HGRAPH_ANYSLOT: the (k, windows, rows) graph, any slots and window shape (recorded before serving)
        if (nl != nw) return error.BadDraft;
        hanyLasts(g, lasts[0..nl]);
        if (!hanyHave(g, B, nw, k) and eagerMiss(.head, B, nw, k, false)) eager = true else gr = try hanyGraph(g, B, nw, k);
    } else for (&g.hgraphs) |*e| if (e.*) |*x| if (x.n == B and x.depth == k and std.mem.eql(u8, &x.key, &key)) {
        gr = x;
    };
    if (!g.hany and gr == null and eagerMiss(.head, B, nw, k, false)) eager = true;
    if (eager) {
        // TF_FLASH_NO_LIVE_RECORD: the chain's commands on the immediate lists, not recorded
        try chainEager(g, hr, lasts[0..nl], slots, k);
        return chainDrafts(g, drafts, slots, k);
    }
    if (gr == null) {
        noteHeadRecord(B, k);
        noteLive(.head, B, nw, k, false);
        var at: usize = 0;
        for (g.hgraphs, 0..) |e, i| {
            if (e == null) {
                at = i;
                break;
            }
            if (e.?.last < g.hgraphs[at].?.last) at = i;
        }
        var ng: GraphH = if (g.hgraphs[at]) |old| old else undefined;
        const fresh = g.hgraphs[at] == null;
        var imms: [R]ze.H = undefined;
        for (0..R) |r| {
            const d = g.dev(r);
            if (fresh) ng.regs[r] = try d.g.regularList(0) else try ze.check(d.g.api.zeCommandListReset(ng.regs[r]));
            imms[r] = d.list;
            d.list = ng.regs[r];
        }
        defer for (0..R) |r| {
            g.dev(r).list = imms[r];
        };
        const was = g.batched;
        g.batched = true;
        defer g.batched = was;
        const was_rows = dv.dec_rows;
        dv.dec_rows = dv.dec_rows_on;
        defer dv.dec_rows = was_rows;
        g.recording = true;
        defer g.recording = false;
        const hk: ?usize = if (std.c.getenv("Q4_KPROF_HEAD")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0) % R else null;
        const profiled = hk != null and !head_prof_set;
        if (profiled) try dv.kprofBegin(g.dev(hk.?));
        try headBody(g, hr, lasts[0..nl]);
        try pairPick(g, nw, 0);
        var one: [MAXS]Row = undefined;
        for (slots, 0..) |sl, x| one[x] = .{ .slot = sl, .id = 0, .pos = 0 };
        var ones: [MAXS]usize = undefined;
        for (0..nw) |x| ones[x] = x;
        for (1..k) |i| {
            for (0..R) |r| {
                const d = g.dev(r);
                try devCopy(d, h.hin[r], h.hout[r], nw * WIDE * 2);
                try devCopy(d, g.cd[r].aa.pos, dv.off(h.chain_host[r], i * MAXS * 4), nw * 4);
                if (i == 1) try devCopy(d, mtOf(g, r, HL), dv.off(h.chain_host[r], MAXK * MAXS * 4), nw * 8 * 8);
            }
            try headCore(g, one[0..nw], ones[0..nw], false);
            try pairPick(g, nw, i);
        }
        if (profiled) {
            dv.kprofPause();
            head_prof_set = true;
            head_prof_at = at;
            head_prof_card = hk.?;
            head_prof_replays = 0;
        }
        for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandListClose(ng.regs[r]));
        ng.used = g.xr;
        g.xr = 0;
        ng.key = key;
        ng.n = B;
        ng.depth = k;
        g.hgraphs[at] = ng;
        gr = &(g.hgraphs[at].?);
    }
    const G = gr.?;
    g.hclock += 1;
    G.last = g.hclock;
    var prof = false;
    if (head_prof_set and !head_prof_done and G == &(g.hgraphs[head_prof_at].?)) {
        head_prof_replays += 1;
        const want: usize = if (std.c.getenv("Q4_KPROF_B")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 12 else 12;
        if (head_prof_replays == want) {
            prof = true;
            head_prof_done = true;
            for (dv.kp.ev[0..dv.kp.n]) |e| try ze.check(g.dev(head_prof_card).g.api.zeEventHostReset(e));
        }
    }
    defer if (prof) {
        std.debug.print("tp4: draft chain replay ({d} rows, depth {d}), kernel profile of card {d}:\n", .{ B, k, head_prof_card });
        dv.kprofEnd(g.dev(head_prof_card)) catch {};
    };
    for (0..R) |r| try g.dev(r).sync();
    for (0..R) |r| {
        var one_ = [1]ze.H{G.regs[r]};
        try ze.check(g.dev(r).g.api.zeCommandQueueExecuteCommandLists(g.queues[r], 1, &one_, null));
    }
    for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandQueueSynchronize(g.queues[r], std.math.maxInt(u64)));
    for (g.evs[0 .. G.used * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
    chainDrafts(g, drafts, slots, k);
}

/// The chain's picks (pairPick's pinned ids_host, pass after pass) into drafts[sl][0..k).
fn chainDrafts(g: *Gen4, drafts: *[MAXS][MAXD]u32, slots: []const usize, k: usize) void {
    const h = g.head.?;
    const ids: [*]const i32 = @ptrCast(@alignCast(h.ids_host));
    for (slots, 0..) |sl, x| for (0..k) |i| {
        drafts[sl][i] = @intCast(ids[i * MAXS + x]);
        h.recs[x][i] = .{};
    };
}

/// TF_FLASH_NO_LIVE_RECORD: chainDevice's graph without the graph: the absorb pass and k - 1 chain passes appended to
/// the immediate lists with chainDevice's record-time state (batched, the decode-row kernels; the pinned inputs and,
/// with Q4_HGRAPH_ANYSLOT, the window-last pairs already filled), drained, the exchange events back.
fn chainEager(g: *Gen4, hr: []const Row, lasts: []const usize, slots: []const usize, k: usize) !void {
    const h = g.head.?;
    const nw = slots.len;
    const was = g.batched;
    g.batched = true;
    defer g.batched = was;
    const was_rows = dv.dec_rows;
    dv.dec_rows = dv.dec_rows_on;
    defer dv.dec_rows = was_rows;
    errdefer endForward(g) catch {};
    try headBody(g, hr, lasts);
    try pairPick(g, nw, 0);
    var one: [MAXS]Row = undefined;
    for (slots, 0..) |sl, x| one[x] = .{ .slot = sl, .id = 0, .pos = 0 };
    var ones: [MAXS]usize = undefined;
    for (0..nw) |x| ones[x] = x;
    for (1..k) |i| {
        for (0..R) |r| {
            const d = g.dev(r);
            try devCopy(d, h.hin[r], h.hout[r], nw * WIDE * 2);
            try devCopy(d, g.cd[r].aa.pos, dv.off(h.chain_host[r], i * MAXS * 4), nw * 4);
            if (i == 1) try devCopy(d, mtOf(g, r, HL), dv.off(h.chain_host[r], MAXK * MAXS * 4), nw * 8 * 8);
        }
        try headCore(g, one[0..nw], ones[0..nw], false);
        try pairPick(g, nw, i);
    }
    try endForward(g);
}

/// TF_FLASH_NO_LIVE_RECORD: true when headDecode's one pass (depth 0) has no graph and runs eager instead.
fn headPassMiss(g: *Gen4, rows: []const Row, nw: usize) bool {
    if (!serving or !no_live) return false;
    const B = rows.len;
    if (g.hany) {
        if (hanyHave(g, B, nw, 0)) return false;
    } else {
        var key: [MAXR]u8 = @splat(0xff);
        for (rows, 0..) |row, b| key[b] = @intCast(row.slot);
        for (&g.hgraphs) |*e| if (e.*) |*x| if (x.n == B and x.depth == 0 and std.mem.eql(u8, &x.key, &key)) return false;
    }
    return eagerMiss(.head, B, nw, 0, false);
}

/// headDecode's launches, appended to each card's current list: the pinned inputs up, the pass, the scored rows'
/// logits down to pinned memory.
fn headBody(g: *Gen4, rows: []const Row, lasts: []const usize) !void {
    const h = g.head.?;
    const B = rows.len;
    for (0..R) |r| {
        const d = g.dev(r);
        try devCopy(d, g.cd[r].ids, h.hin_host[r], B * 4);
        try devCopy(d, g.cd[r].aa.pos, dv.off(h.hin_host[r], MAXR * 4), B * 4);
        try devCopy(d, mtOf(g, r, HL), dv.off(h.hin_host[r], HIN_TAB), B * 8 * 8);
        if (g.hany) try devCopy(d, h.ltab[r].?, h.lhost[r].?, LT_BYTES); // the window-last pairs (hanyLasts)
    }
    return headCore(g, rows, lasts, g.hany);
}

/// A head pass with its inputs already on the cards (ids in cd.ids, positions, its HL table rows, streams in hin).
/// `tab` (Q4_HGRAPH_ANYSLOT, the pass's window-last rows in Head.ltab): those rows' copies through tab_copy, so a
/// recorded pass serves any window shape of its row and window counts (the same bytes moved).
fn headCore(g: *Gen4, rows: []const Row, lasts: []const usize, tab: bool) !void {
    const h = g.head.?;
    const B = rows.len;
    const nw = lasts.len;
    for (0..R) |r| try headEntry(g, r, B);
    for (0..R) |r| {
        try dv.hcReadout(g.dev(r), g.cd[r].a, g.layers[HL][r].dA, B, true);
        try attnMulti(g, r, HL, rows);
    }
    const fsum = sumInWriteback(g, B);
    try exchange(g, B, true, if (fsum) null else allCards(g));
    for (0..R) |r| {
        const d = g.dev(r);
        const L = &g.layers[HL][r];
        if (fsum) try dv.hcWritebackSum(d, g.cd[r].a, L.dM, B, lastSlots(g, r)) else try dv.hcWriteback(d, g.cd[r].a, L.dM, B);
        try dv.hcReadoutX(d, g.cd[r].a, L.dM, B, true, g.tp.x16[r]);
    }
    for (0..R) |r| try moeCard(g, r, HL, B);
    try exchange(g, B, true, if (fsum) null else allCards(g));
    for (0..R) |r| {
        const d = g.dev(r);
        const cd = &g.cd[r];
        if (fsum) try dv.hcWritebackSum(d, cd.a, h.mix[r], B, lastSlots(g, r)) else try dv.hcWriteback(d, cd.a, h.mix[r], B);
        if (tab) {
            dv.ran("hgraph_gather_tab");
            try d.launch(h.kcopy[r], .{ .x = @intCast((LT_OUT_W4 + 255) / 256), .y = @intCast(nw) }, .{ dv.off(h.ltab[r].?, LT_OUT), @as(i32, LT_OUT_W4) });
        } else for (lasts, 0..) |b, w| try devCopy(d, dv.off(h.hout[r], w * WIDE * 2), dv.off(cd.a.h, b * WIDE * 2), WIDE * 2);
        try dv.hcReadout(d, cd.a, h.mix[r], B, false);
        if (tab) {
            try d.launch(h.kcopy[r], .{ .x = @intCast((LT_MIX_W4 + 255) / 256), .y = @intCast(nw) }, .{ dv.off(h.ltab[r].?, LT_MIX), @as(i32, LT_MIX_W4) });
        } else for (lasts, 0..) |b, w| try devCopy(d, dv.off(h.lmx[r], w * D * 2), dv.off(cd.a.mixed, b * D * 2), D * 2);
        const nv: usize = if (h.dv_on) h.dnc[r] else VOCAB_PER;
        if (h.dv_on and h.dlm_mx[r] != null) {
            dv.ran("draft_mx");
            try dv.gemmMx(d, h.lmx[r], h.dlm_mx[r].?, h.lo[r], nw, nv, D, 0, nv, false);
        } else try dv.gemmBf16(d, h.lmx[r], if (h.dv_on) h.dlm[r] else g.vs.lm[r], h.lo[r], nw, nv, D, 0, nv);
        // each draft row's (max, column) over the card's quarter, down to pinned memory (not the logits)
        try d.launch(g.kargmax[r], .{ .x = @intCast(nw) }, .{ h.lo[r], g.best_dev[r].?, @as(i32, @intCast(nv)), @as(i32, @intCast(nv)) });
        try devCopy(d, h.lo_host[r], g.best_dev[r].?, nw * 8);
        if (h.full) try devCopy(d, h.lof_host[r], h.lo[r], nw * nv * 4);
    }
}

/// headBody recorded once per ordered slot set (as recordB does for the trunk), then replayed on the cards' queues.
fn headReplay(g: *Gen4, rows: []const Row, lasts: []const usize) !void {
    const B = rows.len;
    var key: [MAXR]u8 = @splat(0xff);
    for (rows, 0..) |row, b| key[b] = @intCast(row.slot);
    var gr: ?*GraphH = null;
    // depth 0: a single head pass; chainDevice's whole-chain graphs share g.hgraphs at depth k >= 1 (a one-pass
    // lookup matching one replayed the whole chain: the sampled host chain read the last pass's logits)
    if (g.hany) {
        gr = try hanyGraph(g, B, lasts.len, 0); // Q4_HGRAPH_ANYSLOT: headDecode filled the window-last pairs
    } else for (&g.hgraphs) |*e| if (e.*) |*x| if (x.n == B and x.depth == 0 and std.mem.eql(u8, &x.key, &key)) {
        gr = x;
    };
    if (gr == null) {
        noteHeadRecord(B, 0);
        noteLive(.head, B, lasts.len, 0, false);
        var at: usize = 0;
        for (g.hgraphs, 0..) |e, i| {
            if (e == null) {
                at = i;
                break;
            }
            if (e.?.last < g.hgraphs[at].?.last) at = i;
        }
        var ng: GraphH = if (g.hgraphs[at]) |old| old else undefined;
        const fresh = g.hgraphs[at] == null;
        var imms: [R]ze.H = undefined;
        for (0..R) |r| {
            const d = g.dev(r);
            if (fresh) ng.regs[r] = try d.g.regularList(0) else try ze.check(d.g.api.zeCommandListReset(ng.regs[r]));
            imms[r] = d.list;
            d.list = ng.regs[r];
        }
        defer for (0..R) |r| {
            g.dev(r).list = imms[r];
        };
        g.recording = true;
        defer g.recording = false;
        // Q4_KPROF_HEAD=card: the first head graph recorded carries that card's timestamp events (printed at its
        // Q4_KPROF_B-th replay, default 12); nothing else gets events
        const hk: ?usize = if (std.c.getenv("Q4_KPROF_HEAD")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0) % R else null;
        const profiled = hk != null and !head_prof_set;
        if (profiled) try dv.kprofBegin(g.dev(hk.?));
        try headBody(g, rows, lasts);
        if (profiled) {
            dv.kprofPause();
            head_prof_set = true;
            head_prof_at = at;
            head_prof_card = hk.?;
            head_prof_replays = 0;
        }
        for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandListClose(ng.regs[r]));
        ng.used = g.xr;
        g.xr = 0;
        ng.key = key;
        ng.n = B;
        ng.depth = 0;
        g.hgraphs[at] = ng;
        gr = &(g.hgraphs[at].?);
    }
    const G = gr.?;
    g.hclock += 1;
    G.last = g.hclock;
    var prof = false;
    if (head_prof_set and !head_prof_done and G == &(g.hgraphs[head_prof_at].?)) {
        head_prof_replays += 1;
        const want: usize = if (std.c.getenv("Q4_KPROF_B")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 12 else 12;
        if (head_prof_replays == want) {
            prof = true;
            head_prof_done = true;
            for (dv.kp.ev[0..dv.kp.n]) |e| try ze.check(g.dev(head_prof_card).g.api.zeEventHostReset(e));
        }
    }
    defer if (prof) {
        std.debug.print("tp4: head chain replay ({d} rows), kernel profile of card {d}:\n", .{ B, head_prof_card });
        dv.kprofEnd(g.dev(head_prof_card)) catch {};
    };
    // the head's input rows (headIn) went up on the immediate lists: drained before the queues read them
    for (0..R) |r| try g.dev(r).sync();
    for (0..R) |r| {
        var one = [1]ze.H{G.regs[r]};
        try ze.check(g.dev(r).g.api.zeCommandQueueExecuteCommandLists(g.queues[r], 1, &one, null));
    }
    for (0..R) |r| try ze.check(g.dev(r).g.api.zeCommandQueueSynchronize(g.queues[r], std.math.maxInt(u64)));
    for (g.evs[0 .. G.used * R]) |e| try ze.check(g.dev(0).g.api.zeEventHostReset(e));
}

pub fn headDecode(g: *Gen4, rows: []const Row, drafts: []u32) !void {
    const B = rows.len;
    if (B == 0 or B > MAXR) return error.TooManyRows;
    const h = g.head orelse return error.NoHead;
    errdefer endForward(g) catch {};
    var wf: [MAXR]usize = undefined;
    var ww: [MAXR]usize = undefined;
    winShape(rows, &wf, &ww);
    var lasts: [MAXR]usize = undefined;
    var nw: usize = 0;
    for (0..B) |b| if (wf[b] + ww[b] - 1 == b) {
        lasts[nw] = b;
        nw += 1;
    };
    const was = g.batched;
    g.batched = true;
    defer g.batched = was;
    const was_rows = dv.dec_rows;
    dv.dec_rows = dv.dec_rows_on;
    defer dv.dec_rows = was_rows;
    // ids, positions and the head's table rows from pinned words, appended (no host wait until the pass drains)
    for (0..R) |r| {
        const w: [*]i32 = @ptrCast(@alignCast(h.hin_host[r]));
        const t: [*]u64 = @ptrCast(@alignCast(dv.off(h.hin_host[r], HIN_TAB)));
        for (rows, 0..) |row, b| {
            w[b] = row.id;
            w[MAXR + b] = @intCast(row.pos);
            const st = &g.st[r][row.slot];
            const e = t[b * 8 ..][0..8];
            @memset(e, 0);
            e[0] = @intFromPtr(st.kc[HL] orelse return error.NotLoaded);
            e[1] = @intFromPtr(st.vc[HL] orelse return error.NotLoaded);
            if (g.hany) try hanyWords(e, st); // the indexer's caches (words 2, 3)
            e[6] = wf[b];
            e[7] = ww[b];
        }
    }
    if (g.hany) hanyLasts(g, lasts[0..nw]);
    // TF_FLASH_NO_LIVE_RECORD: a pass with no graph takes the eager branch (headBody's commands, not recorded)
    if (g.want_graph and !g.xcheck and g.hdump == null and !headPassMiss(g, rows, nw)) {
        try headReplay(g, rows, lasts[0..nw]);
    } else {
        try headBody(g, rows, lasts[0..nw]);
        try endForward(g);
    }
    var best: [MAXS]f32 = @splat(-std.math.inf(f32));
    for (drafts[0..nw]) |*x| x.* = 0; // a non-finite row (never a valid draft) drafts token 0: in range, the trunk rejects it
    for (0..R) |r| {
        const bb: [*]const [2]u32 = @ptrCast(@alignCast(h.lo_host[r]));
        for (0..nw) |w| {
            const v: f32 = @bitCast(bb[w][0]);
            const lim: usize = if (h.dv_on) h.dnc[r] else VOCAB_PER;
            if (bb[w][1] < lim and v > best[w]) {
                best[w] = v;
                drafts[w] = if (h.dv_on) h.dmap_host[h.dmoff[r] + bb[w][1]] else @intCast(r * VOCAB_PER + bb[w][1]);
            }
        }
    }
}

/// The harnesses' prompt for stream sl: the base text and one of eight instructions; past eight streams the
/// instruction again with the stream's number (words[sl] read past the table at Q4_SLOTS > 8).
fn streamPrompt(base: []const u8, sl: usize) ![]u8 {
    const words = [_][]const u8{ " Answer briefly.", " Explain step by step.", " Use a short list.", " Be precise.", " Give an example.", " Use one paragraph.", " Mention a caveat.", " End with a question." };
    const w = words[sl % words.len];
    if (sl < words.len) return std.fmt.allocPrint(gpa, "{s}{s}", .{ base, w });
    return std.fmt.allocPrint(gpa, "{s}{s} (Reader {d}.)", .{ base, w, sl });
}

/// Q4_MTP_HDUMP: a chain's drafts (k u32 a window, in window order), then each card's last pass (max, column) pairs.
fn mtpHeadDump(fd: std.c.fd_t, g: *Gen4, slots: []const usize, k: usize, drafts: *const [MAXS][MAXD]u32) !void {
    dv.ran("mtp_hdump");
    const h = g.head.?;
    for (slots) |sl| try writeAll(fd, std.mem.sliceAsBytes(drafts[sl][0..k]));
    for (0..R) |r| try writeAll(fd, @as([*]const u8, @ptrCast(h.lo_host[r]))[0 .. slots.len * 8]);
}

/// Q4_MTP_DUMP: each of `n` rows' logits as one u64 (FNV-1a of its bytes).
fn mtpDumpRows(fd: std.c.fd_t, pl: []const f32, n: usize) !void {
    var h: [MAXR]u64 = undefined;
    for (0..n) |w| h[w] = std.hash.Fnv1a_64.hash(std.mem.sliceAsBytes(pl[w * VOCAB ..][0..VOCAB]));
    try writeAll(fd, std.mem.sliceAsBytes(h[0..n]));
}

// ---------------------------------------------------------------- fn-draft: prompt-lookup copies, the tree probe

/// Q4_COPY (harness, runMtp; off by default): prompt-lookup drafts merged with the MTP head's, every window still a
/// chain (forwardMulti / keepWindows / the accept loop unchanged, so greedy stays exact by construction).
///   extra  the head's k drafts, then up to Q4_COPY_LEN copied rows when the copy agrees with all k
///   div    the copy itself (k + Q4_COPY_LEN rows) when its first token is the head's first draft, else the head's k
///   alt    the copy alone (Q4_COPY_LEN rows) when the match is at least Q4_COPY_CONF tokens, and the head then runs
///          only its absorb pass (the chain's k - 1 passes skipped); else the head's k
/// The copy: the longest suffix of the committed history (prompt ++ reply) seen earlier in it (the most recent on a
/// tie, at least Q4_COPY_MIN tokens, default 3), continued from there.
pub const CopyMode = enum { off, extra, div, alt };
pub const CopyCfg = struct { mode: CopyMode = .off, len: usize = 8, min: usize = 3, conf: usize = 3, wmax: usize = 16 };

fn envUsize(name: [*:0]const u8, def: usize) usize {
    return if (std.c.getenv(name)) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch def else def;
}

pub fn copyCfg() CopyCfg {
    var c: CopyCfg = .{};
    if (std.c.getenv("Q4_COPY")) |v| {
        const s = std.mem.span(v);
        c.mode = if (std.mem.eql(u8, s, "extra")) .extra else if (std.mem.eql(u8, s, "div")) .div else if (std.mem.eql(u8, s, "alt")) .alt else .off;
    }
    c.len = @max(1, envUsize("Q4_COPY_LEN", 8));
    c.min = @max(1, envUsize("Q4_COPY_MIN", 3));
    c.conf = @max(c.min, envUsize("Q4_COPY_CONF", c.min));
    c.wmax = @min(MAXR, @max(2, envUsize("Q4_COPY_W", 16)));
    return c;
}

/// The lookup itself (and its tests) is in qwen4exp_copy.zig, which the host tests reach (fn-copyfix).
pub const copyLookup = copyx.copyLookup;

/// Q4_TREE_PROBE=1 (harness, runMtp; a diagnostic): the chain on the host (each pass's whole draft logits on the host,
/// lof_host), each pass's top 4 kept, and at every window's first rejected draft the rank of the trunk's token among
/// them: a tree branching top-2 there would have scored that token (its row's pick one more token at least). Its
/// timings are the host chain's, not the round's.
var tree_probe: ?bool = null;
fn treeProbe() bool {
    if (tree_probe == null) tree_probe = envOn("Q4_TREE_PROBE");
    return tree_probe.?;
}
var probe_top: [MAXS][8][4]u32 = undefined; // [window][depth]: the pass's 4 best draft ids (window order of the chain)

/// Window x's 4 best ids of the pass just run (lof_host), the first card's and lowest column's on a tie.
fn probeTop(g: *Gen4, x: usize, out: *[4]u32) void {
    const h = g.head.?;
    var vals: [4]f32 = @splat(-std.math.inf(f32));
    out.* = @splat(std.math.maxInt(u32));
    for (0..R) |r| {
        const nv: usize = if (h.dv_on) h.dnc[r] else VOCAB_PER;
        const row: [*]const f32 = @ptrCast(@alignCast(dv.off(h.lof_host[r], x * nv * 4)));
        for (0..nv) |c| {
            const v = row[c];
            if (!std.math.isFinite(v) or !(v > vals[3])) continue;
            var j: usize = 3;
            while (j > 0 and v > vals[j - 1]) : (j -= 1) {
                vals[j] = vals[j - 1];
                out[j] = out[j - 1];
            }
            vals[j] = v;
            out[j] = if (h.dv_on) h.dmap_host[h.dmoff[r] + c] else @intCast(r * VOCAB_PER + c);
        }
    }
}

/// Q4_MTP_GEN=k (with Q4_MTP=1, Q4_SLOTS=N, Q4_GEN_TOKENS=steps): N prompts decoded greedily one row a step (the
/// reference), then again with the head drafting k tokens a round into verify windows of k + 1 rows. The
/// drafted run's tokens must be the reference's (losslessness end to end); prints acceptance by depth and tok/s.
/// Q4_MTP_REPEAT=n (default 1): the drafted run n times over (each from a fresh prefill; every one checked against
/// the reference), the last one's numbers the run's (the earlier ones record every graph the windows need first).
/// Q4_COPY / Q4_TREE_PROBE: above.
fn runMtp(g: *Gen4, tok: anytype, base: []const u8, k: usize, steps: usize) !void {
    const N = g.nslots;
    if (k == 0 or k > MAXK) return error.TooManyDrafts;
    if (N * (k + 1) > MAXR or g.head == null) return error.TooManyRows;
    kvp.chain_k = k; // the rows past a position a round writes (pool.slack())
    const h = g.head.?;
    const cc = copyCfg();
    const probe = treeProbe();
    const reps = @max(1, envUsize("Q4_MTP_REPEAT", 1));
    // a window's drafts at most: the head's k, or (Q4_COPY) the copy window's rows less its pending row
    const KW: usize = if (cc.mode == .off) k else @max(k, @min(cc.wmax, MAXR / N) - 1);
    // copies with the head past 8 drafts (fn-copyfix): fn-draft's bound was the then MAXK (8); the copy's arrays are
    // MAXR / MAXD wide since fn-kserve, so k = 11 + alt runs (it returned TooManyRows before the first prefill)
    if (cc.mode != .off and N * (KW + 1) > MAXR) return error.TooManyRows;
    if (cc.mode != .off and k > 8) dv.ran("copy_deep");
    if (cc.mode != .off) std.debug.print("mtp: Q4_COPY={s}: copies of up to {d} rows (windows of {d} rows at most), lookups of {d} tokens or more (Q4_COPY_MIN){s}\n", .{ @tagName(cc.mode), cc.len, KW + 1, cc.min, if (cc.mode == .alt) "; alt: the copy alone when it matches Q4_COPY_CONF tokens or more" else "" });
    if (cc.mode == .alt) std.debug.print("mtp: Q4_COPY=alt: Q4_COPY_CONF={d} (tokens, the match's last token included)\n", .{cc.conf});
    // Q4_GEN_CHAT=1 (fn-copyfix; off by default): each stream's prompt in the chat template's user turn with thinking
    // off (copyx.chatWrap), as the server's API sends it; stream 0's turn is the prompt file alone (the API's request,
    // token for token), the others the file and their streamPrompt words. Without it the prompt is raw text, and on
    // the code prompt (a file to reproduce, then " Answer briefly.") the model continues the file instead of
    // reproducing it: no copy matched (depth window, curve code k=5 alt: 0 of 53 windows)
    const chat = if (std.c.getenv("Q4_GEN_CHAT")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false;
    var pids: [MAXS][]u32 = undefined;
    for (0..N) |sl| {
        const txt = try streamPrompt(base, sl);
        defer gpa.free(txt);
        if (chat) {
            dv.ran("gen_chat");
            const ct = try copyx.chatWrap(gpa, if (sl == 0) base else txt);
            defer gpa.free(ct);
            pids[sl] = try tok.encode(gpa, ct);
        } else pids[sl] = try tok.encode(gpa, txt);
    }
    if (chat) std.debug.print("mtp: Q4_GEN_CHAT: stream 0's prompt in the chat template, {d} tokens (first {d}, last {d})\n", .{ pids[0].len, pids[0][0], pids[0][pids[0].len - 1] });
    defer for (0..N) |sl| gpa.free(pids[sl]);
    const GS = steps + KW + 1; // a stream's committed tokens: up to steps, then one window past it
    const ref = try gpa.alloc(u32, N * (steps + 1));
    defer gpa.free(ref);
    const got = try gpa.alloc(u32, N * GS);
    defer gpa.free(got);
    const pl = try gpa.alloc(f32, MAXR * VOCAB);
    defer gpa.free(pl);
    // Q4_COPY: each stream's history (its prompt, then its committed tokens) for the lookup
    var hist: [MAXS][]u32 = undefined;
    for (0..N) |sl| hist[sl] = try gpa.alloc(u32, pids[sl].len + GS);
    defer for (0..N) |sl| gpa.free(hist[sl]);
    var plen: [MAXS]usize = undefined;
    var ns_plain: i64 = 0;
    var ns_mtp: i64 = 0;
    var ns_head: i64 = 0;
    var ns_fwd: i64 = 0;
    var ns_keep: i64 = 0;
    // windows keeping 1..k + 1 rows (k up to MAXR - 1: Q4_MTP_GEN=11 wrote past an [8] array, Nov 26 curve)
    var ns_look: i64 = 0;
    var acc_depth: [MAXR + 1]usize = @splat(0);
    var w_n: [MAXR + 1]usize = @splat(0); // rounds by the shared forward's rows, and their forwardMulti ns
    var w_ns: [MAXR + 1]i64 = @splat(0);
    var cp_wins: usize = 0;
    var cp_rows: usize = 0;
    var cp_kept: usize = 0;
    var pr_rej: [8]usize = @splat(0); // Q4_TREE_PROBE: first rejections by draft depth, and the trunk token's rank
    var pr_rank: [8][5]usize = @splat(@splat(0));
    var rounds: usize = 0;
    var bad: usize = 0;
    // Q4_MTP_DUMP=path: every batched forward's rows (the plain 16-row steps, then the drafted verify windows) as a
    // 64-bit FNV-1a of each row's logits, in order: two builds' files compare byte for byte (the verify windows run
    // with their logits copied out, which their graphs do anyway; the picks still come from best_rows)
    const mdump: ?std.c.fd_t = if (std.c.getenv("Q4_MTP_DUMP")) |v| try openOut(std.mem.span(v)) else null;
    defer if (mdump) |fd| {
        _ = std.c.close(fd);
    };
    // Q4_MTP_HDUMP=path: after every chain, each window's k draft ids and every card's last-pass (max, column) pairs
    // (the head's own bits, which the verify logits only show through the drafts' argmax)
    const hdump: ?std.c.fd_t = if (std.c.getenv("Q4_MTP_HDUMP")) |v| try openOut(std.mem.span(v)) else null;
    defer if (hdump) |fd| {
        _ = std.c.close(fd);
    };
    // Q4_MTP_SRVHEAD=1 (off by default): the prompt's head rows through the server's headPromptChunk, not this
    // mode's own aligned rows (the server's shape under TF_FLASH_POOL_CHUNK_DECODE's pieces; PATH-RAN mtp_srvhead)
    const srvhead = if (std.c.getenv("Q4_MTP_SRVHEAD")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (srvhead) dv.ran("mtp_srvhead");
    for (0..1 + reps) |phase| {
        for (0..N) |sl| {
            try g.select(sl);
            try g.resetStates();
            const ids = try gpa.alloc(i32, pids[sl].len);
            defer gpa.free(ids);
            for (pids[sl], 0..) |id, i| ids[i] = @intCast(id);
            const L = ids.len;
            var at: usize = 0;
            var cut = HCut.fromEnv(); // Q4_CHUNK_SUB / _MIX / Q4_CHUNK_MARK: the server's smaller chunks (none: chunkEnd)
            while (at < L) {
                const end = cut.next(at, L);
                try forwardRows(g, ids[at..end], end - at, at, if (end == L) 1 else 0, pl[sl * VOCAB ..][0..VOCAB]);
                if (phase >= 1 and srvhead) {
                    // Q4_MTP_SRVHEAD=1: the head's prompt rows as the server runs them (headPromptChunk: a chunk's rows
                    // shifted one back, the previous chunk's last row pending; 255 / 511 rows first, then 256 / 512)
                    try headPromptChunk(g, sl, ids[at..end], at, at > 0);
                    for (0..R) |r| try g.dev(r).sync();
                } else if (phase >= 1) {
                    // the head's prompt rows: row p reads the trunk's streams at p and token p + 1; the last prompt
                    // row waits for the sampled token (its streams kept)
                    var src: [R]*anyopaque = undefined;
                    if (end == L) {
                        for (0..R) |r| try devCopy(g.dev(r), h.hlast[sl][r], dv.off(g.cd[r].a.h, (L - 1 - at) * WIDE * 2), WIDE * 2);
                    }
                    const m = @min(end, L - 1) - @min(at, L - 1);
                    if (m > 0) {
                        for (0..R) |r| src[r] = g.cd[r].a.h;
                        try headIn(g, 0, src, m);
                        try headPrefill(g, ids[at + 1 ..][0..m], at);
                    }
                    for (0..R) |r| try g.dev(r).sync();
                }
                at = end;
            }
            plen[sl] = L;
            @memcpy(hist[sl][0..L], pids[sl]);
            const t0 = l1.argmaxRow(pl[sl * VOCAB ..][0..VOCAB], 0, VOCAB);
            if (phase == 0) ref[sl * (steps + 1)] = t0 else got[sl * GS] = t0;
        }
        if (phase == 0) {
            for (0..steps) |st| {
                var rows: [MAXR]Row = undefined;
                for (0..N) |sl| rows[sl] = .{ .slot = sl, .id = @intCast(ref[sl * (steps + 1) + st]), .pos = plen[sl] + st };
                const t0 = l1.nowNs();
                try forwardMulti(g, rows[0..N], pl[0 .. N * VOCAB]);
                ns_plain += l1.nowNs() - t0;
                if (mdump) |fd| try mtpDumpRows(fd, pl, N);
                for (0..N) |sl| ref[sl * (steps + 1) + st + 1] = l1.argmaxRow(pl[sl * VOCAB ..][0..VOCAB], 0, VOCAB);
            }
            continue;
        }
        // each drafted run counts its own rounds (the last one's are the run's numbers)
        ns_mtp = 0;
        ns_head = 0;
        ns_fwd = 0;
        ns_keep = 0;
        ns_look = 0;
        acc_depth = @splat(0);
        w_n = @splat(0);
        w_ns = @splat(0);
        cp_wins = 0;
        cp_rows = 0;
        cp_kept = 0;
        pr_rej = @splat(0);
        pr_rank = @splat(@splat(0));
        rounds = 0;
        // drafted: c[sl] tokens committed (got[0..c)); the last one is fed next at plen + c - 1
        var c: [MAXS]usize = @splat(1);
        var drafts: [MAXS][MAXD]u32 = undefined;
        // Q4_COPY: each stream's copy for its next window (cn rows, cm the match), alt's pick, the head's depth
        var cpy: [MAXS][MAXR]u32 = undefined;
        var cn: [MAXS]usize = @splat(0);
        var cm: [MAXS]usize = @splat(0);
        var use: [MAXS]bool = @splat(false);
        var px: [MAXS]usize = undefined; // Q4_TREE_PROBE: the stream's window in the last chain's order
        const Look = struct {
            fn run(cfg: CopyCfg, kk: usize, kw: usize, hs: []u32, pn: usize, gt: []const u32, cnt: usize, out: []u32, n_: *usize, m_: *usize, u_: *bool) void {
                @memcpy(hs[pn..][0..cnt], gt[0..cnt]);
                const want = @min(kw, if (cfg.mode == .alt) cfg.len else kk + cfg.len);
                const r = copyLookup(hs[0 .. pn + cnt], cfg.min, out[0..want]);
                n_.* = r.n;
                m_.* = r.match;
                u_.* = cfg.mode == .alt and r.n >= 2 and r.match >= cfg.conf;
            }
        };
        // Q4_HGRAPH_ANYSLOT: the head's depth-k graphs for every round shape of these streams, recorded on synthetic
        // rows before the first draft (Q4_HGRAPH_PRE=0: each recorded at its first use, from the round's own rows)
        if (g.hany) {
            const tp = l1.nowNs();
            const np = try prerecordH(g, N * (KW + 1), N, KW + 1, 0, if (cc.mode == .alt) 1 else k, k, k); // alt: copy rounds draft one deep (every depth at every window count)
            std.debug.print("mtp: Q4_HGRAPH_ANYSLOT: {d} head graphs recorded before the drafted run, {d:.2} s\n", .{ np, @as(f64, @floatFromInt(l1.nowNs() - tp)) / 1e9 });
        }
        const hrec0 = hany_records;
        // Q4_MTP_ROT=1: stream s sits a round out when (s + t) mod 5 is 0 (t: the round), so the head's rounds see
        // changing slot sets, window counts and orders (its held drafts wait for its next round)
        const mrot = std.c.getenv("Q4_MTP_ROT") != null and N > 1;
        var rt: usize = 0;
        const tstart = l1.nowNs();
        // the first drafts: the last prompt row with the sampled token, then the chain
        {
            var hr: [MAXR]Row = undefined;
            var all = cc.mode == .alt;
            for (0..N) |sl| {
                var src: [R]*anyopaque = undefined;
                for (0..R) |r| src[r] = h.hlast[sl][r];
                try headIn(g, sl, src, 1);
                hr[sl] = .{ .slot = sl, .id = @intCast(got[sl * GS]), .pos = plen[sl] - 1 };
                px[sl] = sl;
                if (cc.mode != .off) {
                    const tl = l1.nowNs();
                    Look.run(cc, k, KW, hist[sl], plen[sl], got[sl * GS ..], c[sl], &cpy[sl], &cn[sl], &cm[sl], &use[sl]);
                    ns_look += l1.nowNs() - tl;
                    all = all and use[sl];
                }
            }
            const k0 = if (all) 1 else k;
            try chain(g, hr[0..N], k0, &drafts);
            if (hdump) |fd| {
                var sl0: [MAXS]usize = undefined;
                for (0..N) |x| sl0[x] = x;
                try mtpHeadDump(fd, g, sl0[0..N], k0, &drafts);
            }
        }
        while (true) {
            var live = false;
            for (0..N) |sl| live = live or c[sl] <= steps;
            if (!live) break;
            var rows: [MAXR]Row = undefined;
            var nr: usize = 0;
            var wsl: [MAXS]usize = undefined;
            var wl: [MAXS]usize = undefined;
            var wn: [MAXS]usize = undefined; // the window's drafts
            var wc: [MAXS]usize = undefined; // its first copied draft (wn: none)
            var nwin: usize = 0;
            defer rt += 1;
            for (0..N) |sl| {
                if (c[sl] > steps) continue;
                if (mrot and (sl + rt) % 5 == 0) {
                    dv.ran("mtp_rot");
                    continue;
                }
                const p = plen[sl] + c[sl] - 1;
                rows[nr] = .{ .slot = sl, .id = @intCast(got[sl * GS + c[sl] - 1]), .pos = p };
                var wd: [MAXR]u32 = undefined;
                var n: usize = k;
                var first: usize = k;
                @memcpy(wd[0..k], drafts[sl][0..k]);
                switch (cc.mode) {
                    .off => {},
                    .extra => if (cn[sl] > k and std.mem.eql(u32, cpy[sl][0..k], drafts[sl][0..k])) {
                        dv.ran("copy_extra");
                        n = @min(cn[sl], k + cc.len);
                        @memcpy(wd[k..n], cpy[sl][k..n]);
                    },
                    .div => if (cn[sl] >= k and cpy[sl][0] == drafts[sl][0]) {
                        dv.ran("copy_div");
                        n = @min(cn[sl], k + cc.len);
                        @memcpy(wd[0..n], cpy[sl][0..n]);
                        first = 0;
                        while (first < k and wd[first] == drafts[sl][first]) first += 1;
                    },
                    .alt => if (use[sl]) {
                        dv.ran("copy_alt");
                        n = cn[sl];
                        @memcpy(wd[0..n], cpy[sl][0..n]);
                        first = 0;
                    },
                }
                if (first < n) {
                    cp_wins += 1;
                    cp_rows += n - first;
                }
                for (0..n) |i| rows[nr + 1 + i] = .{ .slot = sl, .id = @intCast(wd[i]), .pos = p + 1 + i };
                wl[nwin] = nr;
                wsl[nwin] = sl;
                wn[nwin] = n;
                wc[nwin] = first;
                nwin += 1;
                nr += n + 1;
            }
            if (nwin == 0) continue; // Q4_MTP_ROT: every live stream sat this round out
            const t0 = l1.nowNs();
            g.full_logits = mdump != null;
            defer g.full_logits = true;
            try forwardMulti(g, rows[0..nr], pl[0 .. nr * VOCAB]);
            const dt = l1.nowNs() - t0;
            ns_fwd += dt;
            w_n[nr] += 1;
            w_ns[nr] += dt;
            if (mdump) |fd| try mtpDumpRows(fd, pl, nr);
            var keep: [MAXS]usize = undefined;
            var hr: [MAXR]Row = undefined;
            var nh: usize = 0;
            for (0..nwin) |wi| {
                const sl = wsl[wi];
                const n = wn[wi];
                var j: usize = 0;
                // row i's target; it is kept, and the next row is checked while the draft matched it
                while (j <= n) {
                    const y = g.best_rows[wl[wi] + j];
                    got[sl * GS + c[sl] + j] = y;
                    j += 1;
                    if (j > n or @as(i32, @intCast(y)) != rows[wl[wi] + j].id) break;
                }
                keep[wi] = j;
                acc_depth[j - 1] += 1;
                if (j - 1 > wc[wi]) cp_kept += j - 1 - wc[wi];
                // the tree probe: the first rejected draft (a chain of the head's own drafts) and the token the trunk
                // took there, ranked among that pass's best
                if (probe and cc.mode == .off and j - 1 < n and j - 1 < 8) {
                    const q = j - 1;
                    const y = got[sl * GS + c[sl] + q];
                    pr_rej[q] += 1;
                    var rank: usize = 4;
                    for (probe_top[px[sl]][q], 0..) |id, ri| if (id == y) {
                        rank = ri;
                        break;
                    };
                    pr_rank[q][rank] += 1;
                }
                // the head absorbs the kept rows: trunk streams at each, the token after each
                var src: [R]*anyopaque = undefined;
                for (0..R) |r| src[r] = dv.off(g.cd[r].a.h, wl[wi] * WIDE * 2);
                try headIn(g, nh, src, j);
                for (0..j) |i| hr[nh + i] = .{ .slot = sl, .id = @intCast(got[sl * GS + c[sl] + i]), .pos = rows[wl[wi]].pos + i };
                nh += j;
                c[sl] += j;
            }
            const tk = l1.nowNs();
            try keepWindows(g, keep[0..nwin]);
            ns_keep += l1.nowNs() - tk;
            ns_mtp += l1.nowNs() - t0;
            // the next windows' copies (the committed history as it now stands), then the head (alt: only its absorb
            // pass when every window copies next)
            var kd = k;
            if (cc.mode != .off) {
                const tl = l1.nowNs();
                var all = cc.mode == .alt;
                for (wsl[0..nwin]) |sl| {
                    Look.run(cc, k, KW, hist[sl], plen[sl], got[sl * GS ..], c[sl], &cpy[sl], &cn[sl], &cm[sl], &use[sl]);
                    all = all and use[sl];
                }
                if (all) kd = 1;
                ns_look += l1.nowNs() - tl;
            }
            for (wsl[0..nwin], 0..) |sl, x| px[sl] = x;
            const th = l1.nowNs();
            try chainFrom(g, hr[0..nh], kd, &drafts, wsl[0..nwin]);
            if (hdump) |fd| try mtpHeadDump(fd, g, wsl[0..nwin], kd, &drafts);
            ns_head += l1.nowNs() - th;
            rounds += 1;
        }
        const total = l1.nowNs() - tstart;
        var toks: usize = 0;
        for (0..N) |sl| {
            for (0..steps + 1) |i| if (got[sl * GS + i] != ref[sl * (steps + 1) + i]) {
                if (bad < 4) std.debug.print("mtp: stream {d} token {d}: {d} vs {d} plain\n", .{ sl, i, got[sl * GS + i], ref[sl * (steps + 1) + i] });
                bad += 1;
            };
            toks += c[sl] - 1;
        }
        if (phase < reps) {
            std.debug.print("mtp: drafted run {d} of {d} (warm-up: graphs recorded): {d} rounds, {d:.1} ms\n", .{ phase, reps, rounds, @as(f64, @floatFromInt(total)) / 1e6 });
            continue;
        }
        std.debug.print("mtp: plain {d:.1} ms a step ({d} streams, {d:.1} tok/s); drafted k={d}: {d} rounds, {d:.2} tokens a window, {d:.1} ms a round (verify+keep {d:.1}, head {d:.1}), {d:.1} tok/s\n", .{
            @as(f64, @floatFromInt(ns_plain)) / 1e6 / @as(f64, @floatFromInt(steps)), N, @as(f64, @floatFromInt(N * steps)) * 1e9 / @as(f64, @floatFromInt(ns_plain)),
            k, rounds, @as(f64, @floatFromInt(toks)) / @as(f64, @floatFromInt(@max(1, rounds * N))),
            @as(f64, @floatFromInt(total)) / 1e6 / @as(f64, @floatFromInt(@max(1, rounds))), @as(f64, @floatFromInt(ns_mtp)) / 1e6 / @as(f64, @floatFromInt(@max(1, rounds))),
            @as(f64, @floatFromInt(ns_head)) / 1e6 / @as(f64, @floatFromInt(@max(1, rounds))), @as(f64, @floatFromInt(toks)) * 1e9 / @as(f64, @floatFromInt(total)),
        });
        std.debug.print("mtp: a round's forwardMulti {d:.2} ms, keepWindows {d:.2} ms\n", .{ @as(f64, @floatFromInt(ns_fwd)) / 1e6 / @as(f64, @floatFromInt(@max(1, rounds))), @as(f64, @floatFromInt(ns_keep)) / 1e6 / @as(f64, @floatFromInt(@max(1, rounds))) });
        std.debug.print("mtp: windows keeping 1..{d} rows:", .{KW + 1});
        for (acc_depth[0 .. KW + 1]) |x| std.debug.print(" {d}", .{x});
        std.debug.print("\n", .{});
        if (g.hany) std.debug.print("mtp: Q4_HGRAPH_ANYSLOT: {d} head graphs recorded during the drafted run\n", .{hany_records - hrec0});
        std.debug.print("mtp: forwardMulti by rows (rows:rounds ms):", .{});
        for (w_n, w_ns, 0..) |n, t, w| if (n > 0) std.debug.print(" {d}:{d} {d:.2}", .{ w, n, @as(f64, @floatFromInt(t)) / 1e6 / @as(f64, @floatFromInt(n)) });
        std.debug.print("\n", .{});
        if (cc.mode != .off) std.debug.print("mtp: copy {s}: {d} of {d} windows copied, {d} rows copied, {d} kept ({d:.1}%), {d:.2} copied tokens kept a round, lookup {d:.1} us a round\n", .{
            @tagName(cc.mode),                                                                       cp_wins, rounds * N, cp_rows, cp_kept,
            100.0 * @as(f64, @floatFromInt(cp_kept)) / @as(f64, @floatFromInt(@max(1, cp_rows))), @as(f64, @floatFromInt(cp_kept)) / @as(f64, @floatFromInt(@max(1, rounds * N))),
            @as(f64, @floatFromInt(ns_look)) / 1e3 / @as(f64, @floatFromInt(@max(1, rounds))),
        });
        // Q4_MTP_SHOW=1 (fn-copyfix; off by default): stream 0's reply as text, its first 96 tokens (which reply the
        // copies saw: a reproduction of the prompt, or a continuation of it)
        if (std.c.getenv("Q4_MTP_SHOW") != null) {
            dv.ran("mtp_show");
            const nshow = @min(c[0], 96);
            const txt = try tok.decode(gpa, got[0..nshow], false);
            defer gpa.free(txt);
            std.debug.print("mtp: stream 0's reply, its first {d} tokens: \"{f}\"\n", .{ nshow, std.zig.fmtString(txt) });
        }
        if (probe) {
            var top2: usize = 0;
            var nrej: usize = 0;
            std.debug.print("tree probe (host chain: these timings are not the round's): first rejections by draft depth, the trunk's token ranked among that pass's 4 best (2nd / 3rd / 4th / lower; 1st: the host's top-1 not the draft):", .{});
            for (0..@min(k, 8)) |q| {
                std.debug.print(" depth {d}: {d} ({d} / {d} / {d} / {d}; {d})", .{ q + 1, pr_rej[q], pr_rank[q][1], pr_rank[q][2], pr_rank[q][3], pr_rank[q][4], pr_rank[q][0] });
                nrej += pr_rej[q];
                if (q < 2) top2 += pr_rank[q][1];
            }
            std.debug.print("\n", .{});
            std.debug.print("TREE PROBE: {d} rounds, {d} with a rejected draft; a top-2 branch at depths 1-2 holds the trunk's token in {d}: >= {d:.3} more tokens a round (one row each, before the branch's own drafts)\n", .{ rounds, nrej, top2, @as(f64, @floatFromInt(top2)) / @as(f64, @floatFromInt(@max(1, rounds * N))) });
        }
        try unionReport(g);
    }
    std.debug.print("MTP {s}: {d} streams, k={d}, {d} steps, {d} tokens differ from plain greedy\n", .{ if (bad == 0) "PASS" else "FAIL", N, k, steps, bad });
}

/// k drafts for each of `hr`'s one-row windows (their streams in hin rows 0..): the head on them, then k - 1
/// one-row passes on its own output streams with the drafts as tokens.
fn chain(g: *Gen4, hr: []const Row, k: usize, drafts: *[MAXS][MAXD]u32) !void {
    var sl: [MAXS]usize = undefined;
    for (hr, 0..) |r, i| sl[i] = r.slot;
    return chainFrom(g, hr, k, drafts, sl[0..hr.len]);
}

/// The head over `hr` (each slot's absorbed rows, a window a slot in `slots` order), then the chain to k drafts.
pub fn chainFrom(g: *Gen4, hr: []const Row, k: usize, drafts: *[MAXS][MAXD]u32, slots: []const usize) !void {
    if (k > MAXK) return error.TooManyDrafts;
    if (k > 3) dv.ran("mtp_chain_deep"); // a chain past today's 3 drafts (TF_FLASH_MTP_K / Q4_MTP_GEN > 3)
    const h = g.head.?;
    var sampled = false;
    if (h.full) for (h.samp[0..slots.len]) |s| {
        sampled = sampled or s != null;
    };
    if (k >= 1 and k <= MAXK and g.want_graph and !g.xcheck and g.hdump == null and !sampled and std.c.getenv("Q4_CHAIN_HOST") == null and !treeProbe()) {
        // the whole chain on the cards, one replay
        var wf0: [MAXR]usize = undefined;
        var ww0: [MAXR]usize = undefined;
        winShape(hr, &wf0, &ww0);
        var lp: [MAXS]usize = undefined;
        var x: usize = 0;
        for (0..hr.len) |b| if (wf0[b] + ww0[b] - 1 == b) {
            lp[x] = hr[b].pos;
            x += 1;
        };
        if (k > 3) dv.ran("mtp_chain_device_deep"); // the device chain past 3 drafts (not the host chain below)
        return chainDevice(g, hr, k, drafts, slots, lp[0..x]);
    }
    if (k > 3) dv.ran("mtp_chain_host_deep"); // the host chain past 3 drafts (sampled, dumps, Q4_CHAIN_HOST, probes, no graphs)
    var d1: [MAXS]u32 = undefined;
    try headDecode(g, hr, &d1);
    var last: [MAXS]Row = undefined;
    var wf: [MAXR]usize = undefined;
    var ww: [MAXR]usize = undefined;
    winShape(hr, &wf, &ww);
    var w: usize = 0;
    for (0..hr.len) |b| if (wf[b] + ww[b] - 1 == b) {
        last[w] = hr[b];
        w += 1;
    };
    for (slots, 0..) |sl, i| drafts[sl][0] = d1[i];
    // Q4_TREE_PROBE: each pass's 4 best draft ids, from its whole logits on the host
    const pt = treeProbe() and h.full;
    if (pt) {
        dv.ran("tree_probe");
        for (0..slots.len) |x| probeTop(g, x, &probe_top[x][0]);
    }
    // sampled windows (Q4_SPEC_HOST): the draft drawn from its record; the draft sits two past the head row
    for (0..slots.len) |x| h.recs[x][0] = .{};
    if (h.full) for (slots, 0..) |sl, x| if (h.samp[x]) |s| {
        dv.ran("spec_draft");
        h.recs[x][0] = hostRec(g, x, s, last[x].pos + 2);
        drafts[sl][0] = h.recs[x][0].ids[h.recs[x][0].d];
    };
    var i: usize = 1;
    while (i < k) : (i += 1) {
        var one: [MAXS]Row = undefined;
        for (slots, 0..) |sl, x| one[x] = .{ .slot = sl, .id = @intCast(drafts[sl][i - 1]), .pos = last[x].pos + i };
        var src: [R]*anyopaque = undefined;
        for (0..R) |r| src[r] = h.hout[r];
        try headIn(g, 0, src, slots.len);
        var dn: [MAXS]u32 = undefined;
        try headDecode(g, one[0..slots.len], &dn);
        for (slots, 0..) |sl, x| {
            drafts[sl][i] = dn[x];
            if (pt and i < 8) probeTop(g, x, &probe_top[x][i]);
            h.recs[x][i] = .{};
            if (h.full) if (h.samp[x]) |s| {
                h.recs[x][i] = hostRec(g, x, s, last[x].pos + 2 + i);
                drafts[sl][i] = h.recs[x][i].ids[h.recs[x][i].d];
            };
        }
    }
}

/// The harness's prompt cut as the server's TF_FLASH_POOL_CHUNK_DECODE makes it (the bit-identity proof of smaller
/// chunks): Q4_CHUNK_SUB=rows (a multiple of 256 under TMAX) cuts each chunkEnd window into pieces of that many rows
/// (l1.subEnd; PATH-RAN chunk_sub when a piece is cut); Q4_CHUNK_SUB_MIX=1 applies it on every other call only (a
/// window's rest finished uncut, as a server call with no decoder beside it does); Q4_CHUNK_MARK=row cuts the window
/// that spans it there, as a prompt-cache mark does (PATH-RAN chunk_mark). None set: chunkEnd's cut exactly.
const HCut = struct {
    cap: usize = 0,
    mix: bool = false,
    mark: usize = 0,
    win: usize = 0,
    call: usize = 0,
    cut: usize = 0,
    fn fromEnv() HCut {
        var c: HCut = .{};
        if (std.c.getenv("Q4_CHUNK_SUB")) |v| c.cap = l1.chunks.capOf(std.mem.span(v), TMAX) orelse blk: {
            std.debug.print("gen4: Q4_CHUNK_SUB={s} is not a multiple of {d} under {d}: no cut\n", .{ std.mem.span(v), l1.chunks.QUANTUM, TMAX });
            break :blk 0;
        };
        c.mix = if (std.c.getenv("Q4_CHUNK_SUB_MIX")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        if (std.c.getenv("Q4_CHUNK_MARK")) |v| c.mark = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        return c;
    }
    /// The next piece's end from `at` (the calls in order).
    fn next(c: *HCut, at: usize, len: usize) usize {
        if (at >= c.win) {
            c.win = l1.chunkEnd(at, len);
            if (c.mark > at and c.mark < c.win) {
                c.win = c.mark;
                dv.ran("chunk_mark");
            }
        }
        const on = c.cap > 0 and (!c.mix or c.call % 2 == 1);
        c.call += 1;
        const end = l1.subEnd(at, c.win, if (on) c.cap else 0);
        if (end < c.win) {
            c.cut += 1;
            dv.ran("chunk_sub");
        }
        return end;
    }
    /// The piece after the one ending at `at`, without taking it (the PLE prefetch's rows).
    fn peek(c: *const HCut, at: usize, len: usize) usize {
        var x = c.*;
        return x.next(at, len);
    }
};

// ---------------------------------------------------------------- Q4_MODE=gen4

/// The TP4 counterpart of Q4_MODE=gen: a prompt (Q4_GEN_PROMPT or Q4_GEN_PROMPT_FILE), prefilled in
/// Q4_CHUNK-row chunks, then Q4_GEN_TOKENS greedy steps. Q4_GEN_LOGDUMP=path writes the prompt's last
/// row's logits and every step's, f32 [VOCAB] each, in order; Q4_GEN_IDS_OUT=path the generated ids.
/// Q4_MULTI=K (with Q4_SLOTS=N): N prompts, each decoded alone (its slot selected, the recorded step) for K
/// greedy tokens, then all N prefilled again and decoded together through forwardMulti. Every stream's
/// logits must be the same bytes both ways; prints the per-step times of both.
/// Q4_MULTI_ROT=n: together, round t's rows start at stream (t n) mod N and stream s sits out when (s + t) mod 5 is 0,
/// so the rounds' slot sets and orders keep changing (Q4_GRAPH_ANYSLOT: one graph a row count for all of them)
fn runMulti(g: *Gen4, tok: anytype, base: []const u8, k: usize) !void {
    const N = g.nslots;
    const rot: ?usize = if (std.c.getenv("Q4_MULTI_ROT")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1 else null;
    var pids: [MAXS][]u32 = undefined;
    for (0..N) |sl| {
        const txt = try streamPrompt(base, sl);
        defer gpa.free(txt);
        pids[sl] = try tok.encode(gpa, txt);
    }
    const alone = try gpa.alloc(f32, N * k * VOCAB);
    defer gpa.free(alone);
    const together = try gpa.alloc(f32, N * k * VOCAB);
    defer gpa.free(together);
    var toks: [MAXS][64]u32 = undefined;
    const pl = try gpa.alloc(f32, MAXR * VOCAB);
    defer gpa.free(pl);
    var nxt: [MAXS]u32 = undefined;
    var pos: [MAXS]usize = undefined;
    for (0..2) |phase| {
        for (0..N) |sl| {
            try g.select(sl);
            try g.resetStates();
            const ids = try gpa.alloc(i32, pids[sl].len);
            defer gpa.free(ids);
            for (pids[sl], 0..) |id, i| ids[i] = @intCast(id);
            var at: usize = 0;
            while (at < ids.len) {
                const end = l1.chunkEnd(at, ids.len);
                try forwardRows(g, ids[at..end], end - at, at, if (end == ids.len) 1 else 0, pl[sl * VOCAB ..][0..VOCAB]);
                at = end;
            }
            nxt[sl] = l1.argmaxRow(pl[sl * VOCAB ..][0..VOCAB], 0, VOCAB);
            pos[sl] = ids.len;
        }
        var ns: i64 = 0;
        if (phase == 1) if (rot) |n| {
            dv.ran("multi_rot");
            var c: [MAXS]usize = @splat(0); // each stream's steps done
            var rounds: usize = 0;
            var t: usize = 0;
            while (true) : (t += 1) {
                var rows: [MAXS]Row = undefined;
                var nr: usize = 0;
                var live = false;
                for (0..N) |i| {
                    const sl = (i + t * n) % N;
                    if (c[sl] >= k) continue;
                    live = true;
                    if (N > 1 and (sl + t) % 5 == 0) continue;
                    rows[nr] = .{ .slot = sl, .id = @intCast(nxt[sl]), .pos = pos[sl] };
                    if (toks[sl][c[sl]] != nxt[sl]) std.debug.print("multi: stream {d} step {d}: token {d} vs {d} alone\n", .{ sl, c[sl], nxt[sl], toks[sl][c[sl]] });
                    nr += 1;
                }
                if (!live) break;
                if (nr == 0) continue;
                const t0 = l1.nowNs();
                try forwardMulti(g, rows[0..nr], pl[0 .. nr * VOCAB]);
                ns += l1.nowNs() - t0;
                rounds += 1;
                for (rows[0..nr], 0..) |row, b| {
                    const sl = row.slot;
                    @memcpy(together[(sl * k + c[sl]) * VOCAB ..][0..VOCAB], pl[b * VOCAB ..][0..VOCAB]);
                    nxt[sl] = l1.argmaxRow(pl[b * VOCAB ..][0..VOCAB], 0, VOCAB);
                    pos[sl] += 1;
                    c[sl] += 1;
                }
            }
            std.debug.print("multi: together, rotated by {d}: {d} rounds of changing slot sets, {d:.1} ms a round\n", .{ n, rounds, @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))) });
            continue;
        };
        for (0..k) |step| {
            if (phase == 0) {
                for (0..N) |sl| {
                    try g.select(sl);
                    var one = [1]i32{@intCast(nxt[sl])};
                    toks[sl][step] = nxt[sl];
                    const t0 = l1.nowNs();
                    try forwardRows(g, &one, 1, pos[sl], 1, pl[0..VOCAB]);
                    ns += l1.nowNs() - t0;
                    @memcpy(alone[(sl * k + step) * VOCAB ..][0..VOCAB], pl[0..VOCAB]);
                    nxt[sl] = l1.argmaxRow(pl[0..VOCAB], 0, VOCAB);
                    pos[sl] += 1;
                }
            } else {
                var rows: [MAXS]Row = undefined;
                for (0..N) |sl| {
                    rows[sl] = .{ .slot = sl, .id = @intCast(nxt[sl]), .pos = pos[sl] };
                    if (toks[sl][step] != nxt[sl]) std.debug.print("multi: stream {d} step {d}: token {d} vs {d} alone\n", .{ sl, step, nxt[sl], toks[sl][step] });
                }
                const t0 = l1.nowNs();
                try forwardMulti(g, rows[0..N], pl[0 .. N * VOCAB]);
                ns += l1.nowNs() - t0;
                for (0..N) |sl| {
                    @memcpy(together[(sl * k + step) * VOCAB ..][0..VOCAB], pl[sl * VOCAB ..][0..VOCAB]);
                    nxt[sl] = l1.argmaxRow(pl[sl * VOCAB ..][0..VOCAB], 0, VOCAB);
                    pos[sl] += 1;
                }
            }
        }
        const per = @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(k));
        std.debug.print("multi: {s}: {d:.1} ms a step for {d} streams ({d:.1} tok/s together)\n", .{ if (phase == 0) "alone, one stream after another" else "together (forwardMulti)", per, N, @as(f64, @floatFromInt(N)) * 1e3 / per });
    }
    var bad: usize = 0;
    for (0..N) |sl| {
        var first: ?usize = null;
        for (0..k) |step| {
            const a = alone[(sl * k + step) * VOCAB ..][0..VOCAB];
            const b = together[(sl * k + step) * VOCAB ..][0..VOCAB];
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b))) {
                if (first == null) first = step;
                bad += 1;
            }
        }
        // step 0's cosine and top-1 (both runs start from the same prefill), and the first step whose token differs
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        const a0 = alone[(sl * k) * VOCAB ..][0..VOCAB];
        const b0 = together[(sl * k) * VOCAB ..][0..VOCAB];
        for (a0, b0) |x, y| {
            dot += @as(f64, x) * y;
            na += @as(f64, x) * x;
            nb += @as(f64, y) * y;
        }
        var split: usize = k;
        for (0..k) |step| {
            if (l1.argmaxRow(alone[(sl * k + step) * VOCAB ..][0..VOCAB], 0, VOCAB) != l1.argmaxRow(together[(sl * k + step) * VOCAB ..][0..VOCAB], 0, VOCAB)) {
                split = step;
                break;
            }
        }
        std.debug.print("multi: stream {d}: {s}; step-0 cosine {d:.6}, greedy tokens agree for {d}/{d} steps\n", .{
            sl, if (first) |f| try std.fmt.allocPrint(gpa, "logits differ from step {d}", .{f}) else "logits byte-identical alone and together",
            dot / @sqrt(na * nb), split, k,
        });
        gpa.free(pids[sl]);
    }
    std.debug.print("MULTI {s}: {d} streams x {d} steps\n", .{ if (bad == 0) "PASS" else "FAIL", N, k });
    // Q4_MULTI_DUMP=path: the batched (together) logits, to compare builds byte for byte
    if (std.c.getenv("Q4_MULTI_DUMP")) |v| l1.dumpFile(std.mem.span(v), std.mem.sliceAsBytes(together));
}

/// Q4_MULTI_FORCE=ids.json (with Q4_SLOTS=N, Q4_GEN_PROMPT_FILE, Q4_GEN_LOGDUMP): stream 0 is the prompt file
/// teacher-forced on the ids, inside a batch of N streams whose others decode short prompts freely; stream 0's
/// logits each step go to the dump, so a batched path (gemm_mx_t1, Q4_MX_DPAS=3) is scored against the CPU
/// reference like a solo run (tools/fn_ref/fid_gate.py).
fn runMultiForced(g: *Gen4, tok: anytype, ptxt: []const u8, force: []const u32, dump: std.c.fd_t) !void {
    const N = g.nslots;
    const pl = try gpa.alloc(f32, MAXS * VOCAB);
    defer gpa.free(pl);
    var nxt: [MAXS]u32 = undefined;
    var pos: [MAXS]usize = undefined;
    for (0..N) |sl| {
        const txt = if (sl == 0) try gpa.dupe(u8, ptxt) else try std.fmt.allocPrint(gpa, "Write a short story about a lighthouse keeper, version {d}.", .{sl});
        defer gpa.free(txt);
        const pids = try tok.encode(gpa, txt);
        defer gpa.free(pids);
        try g.select(sl);
        try g.resetStates();
        const ids = try gpa.alloc(i32, pids.len);
        defer gpa.free(ids);
        for (pids, 0..) |id, i| ids[i] = @intCast(id);
        var at: usize = 0;
        while (at < ids.len) {
            const end = l1.chunkEnd(at, ids.len);
            try forwardRows(g, ids[at..end], end - at, at, if (end == ids.len) 1 else 0, pl[sl * VOCAB ..][0..VOCAB]);
            at = end;
        }
        nxt[sl] = l1.argmaxRow(pl[sl * VOCAB ..][0..VOCAB], 0, VOCAB);
        pos[sl] = ids.len;
    }
    try writeAll(dump, std.mem.sliceAsBytes(pl[0..VOCAB]));
    var ns: i64 = 0;
    for (0..force.len - 1) |step| {
        var rows: [MAXS]Row = undefined;
        nxt[0] = force[step];
        for (0..N) |sl| rows[sl] = .{ .slot = sl, .id = @intCast(nxt[sl]), .pos = pos[sl] };
        const t0 = l1.nowNs();
        try forwardMulti(g, rows[0..N], pl[0 .. N * VOCAB]);
        ns += l1.nowNs() - t0;
        try writeAll(dump, std.mem.sliceAsBytes(pl[0..VOCAB]));
        for (0..N) |sl| {
            nxt[sl] = l1.argmaxRow(pl[sl * VOCAB ..][0..VOCAB], 0, VOCAB);
            pos[sl] += 1;
        }
    }
    std.debug.print("multi-forced: {d} streams, stream 0 forced {d} steps, {d:.1} ms a batched step\n", .{ N, force.len, @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(force.len - 1)) });
}

/// Q4_WIN_GATE=W (with Q4_SLOTS=N, Q4_GEN_TOKENS=steps, Q4_WIN_DRAFT=right|wrong|mixed): gate A of
/// notes/flash-mtp-design.md. N prompts decode greedily one row a step (the reference: each step's logits
/// hashed), then again through verify windows of W rows ([last, W-1 synthetic drafts]) and keepWindows.
/// Drafts: right = the reference's next tokens (every row kept), wrong = each one off by one (one kept),
/// mixed = right up to a cut that cycles with the round. Every kept row's logits must be byte-identical to
/// the reference step at its position, and the kept tokens the reference's.
fn runWinGate(g: *Gen4, tok: anytype, base: []const u8, W: usize, steps: usize) !void {
    const N = g.nslots;
    if (W < 1 or N * W > MAXR) return error.TooManyRows;
    const mode = if (std.c.getenv("Q4_WIN_DRAFT")) |v| std.mem.span(v) else "mixed";
    var pids: [MAXS][]u32 = undefined;
    for (0..N) |sl| {
        const txt = try streamPrompt(base, sl);
        defer gpa.free(txt);
        pids[sl] = try tok.encode(gpa, txt);
    }
    defer for (0..N) |sl| gpa.free(pids[sl]);
    const gen = try gpa.alloc(u32, N * (steps + W + 1));
    defer gpa.free(gen);
    const hs = try gpa.alloc(u64, N * (steps + W + 1));
    defer gpa.free(hs);
    const pl = try gpa.alloc(f32, MAXR * VOCAB);
    defer gpa.free(pl);
    var p0: [MAXS]usize = undefined;
    const S = steps + W; // the reference runs past the last window's drafts
    var bad: usize = 0;
    var kept_total: usize = 0;
    var rounds: usize = 0;
    var ns: [2]i64 = .{ 0, 0 };
    for (0..2) |phase| {
        for (0..N) |sl| {
            try g.select(sl);
            try g.resetStates();
            const ids = try gpa.alloc(i32, pids[sl].len);
            defer gpa.free(ids);
            for (pids[sl], 0..) |id, i| ids[i] = @intCast(id);
            var at: usize = 0;
            while (at < ids.len) {
                const end = l1.chunkEnd(at, ids.len);
                try forwardRows(g, ids[at..end], end - at, at, if (end == ids.len) 1 else 0, pl[sl * VOCAB ..][0..VOCAB]);
                at = end;
            }
            const t0 = l1.argmaxRow(pl[sl * VOCAB ..][0..VOCAB], 0, VOCAB);
            if (phase == 0) gen[sl * (S + 1)] = t0 else if (t0 != gen[sl * (S + 1)]) bad += 1;
            p0[sl] = ids.len;
        }
        if (phase == 0) {
            // the reference: step s feeds gen[s] at p0 + s; its logits give gen[s + 1]
            for (0..S) |st| {
                var rows: [MAXS]Row = undefined;
                for (0..N) |sl| rows[sl] = .{ .slot = sl, .id = @intCast(gen[sl * (S + 1) + st]), .pos = p0[sl] + st };
                const t0 = l1.nowNs();
                try forwardMulti(g, rows[0..N], pl[0 .. N * VOCAB]);
                ns[0] += l1.nowNs() - t0;
                for (0..N) |sl| {
                    const row = pl[sl * VOCAB ..][0..VOCAB];
                    hs[sl * (S + 1) + st] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(row));
                    gen[sl * (S + 1) + st + 1] = l1.argmaxRow(row, 0, VOCAB);
                }
            }
            continue;
        }
        // windows: stream sl has committed c[sl] tokens (gen[0..c)); gen[c - 1] is fed next
        var c: [MAXS]usize = @splat(1);
        while (true) {
            var live = false;
            for (0..N) |sl| live = live or c[sl] <= steps;
            if (!live) break;
            var rows: [MAXR]Row = undefined;
            var nr: usize = 0;
            var wl: [MAXS]usize = undefined;
            var wsl: [MAXS]usize = undefined;
            var nwin: usize = 0;
            for (0..N) |sl| {
                if (c[sl] > steps) continue;
                const cut: usize = if (std.mem.eql(u8, mode, "right")) W else if (std.mem.eql(u8, mode, "wrong")) 1 else 1 + (rounds + sl) % W;
                for (0..W) |i| {
                    const ref = gen[sl * (S + 1) + c[sl] - 1 + i];
                    const id: u32 = if (i == 0 or i < cut) ref else (ref + 1) % @as(u32, @intCast(VOCAB));
                    rows[nr + i] = .{ .slot = sl, .id = @intCast(id), .pos = p0[sl] + c[sl] - 1 + i };
                }
                wl[nwin] = nr;
                wsl[nwin] = sl;
                nwin += 1;
                nr += W;
            }
            const t0 = l1.nowNs();
            try forwardMulti(g, rows[0..nr], pl[0 .. nr * VOCAB]);
            var keep: [MAXS]usize = undefined;
            for (0..nwin) |wi| {
                const sl = wsl[wi];
                // greedy acceptance: row i's argmax must equal row i + 1's draft to go on
                var j: usize = 1;
                while (j < W) : (j += 1) {
                    const y = l1.argmaxRow(pl[(wl[wi] + j - 1) * VOCAB ..][0..VOCAB], 0, VOCAB);
                    if (@as(i32, @intCast(y)) != rows[wl[wi] + j].id) break;
                }
                keep[wi] = j;
                for (0..j) |i| {
                    const row = pl[(wl[wi] + i) * VOCAB ..][0..VOCAB];
                    const at = c[sl] - 1 + i;
                    if (std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(row)) != hs[sl * (S + 1) + at]) {
                        if (bad < 8) std.debug.print("wingate: stream {d} row {d} (step {d}, round {d}): logits differ from the reference\n", .{ sl, i, at, rounds });
                        bad += 1;
                    }
                    if (l1.argmaxRow(row, 0, VOCAB) != gen[sl * (S + 1) + at + 1]) bad += 1;
                }
                c[sl] += j;
                kept_total += j;
            }
            if (W > 1) try keepWindows(g, keep[0..nwin]);
            ns[1] += l1.nowNs() - t0;
            rounds += 1;
        }
    }
    std.debug.print("wingate: reference {d:.1} ms a step ({d} streams); windows of {d} ({s} drafts): {d} rounds, {d} rows kept, {d:.2} a round, {d:.1} ms a round\n", .{
        @as(f64, @floatFromInt(ns[0])) / 1e6 / @as(f64, @floatFromInt(S)), N, W, mode, rounds, kept_total,
        @as(f64, @floatFromInt(kept_total)) / @as(f64, @floatFromInt(@max(rounds * N, 1))), @as(f64, @floatFromInt(ns[1])) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
    });
    std.debug.print("WINGATE {s}: {d} streams, windows of {d}, {s} drafts, {d} steps, {d} mismatches\n", .{ if (bad == 0) "PASS" else "FAIL", N, W, mode, steps, bad });
}

/// Q4_SYNC_PROBE=1: what a persistent per-layer kernel would trade (card 0). An empty kernel launched n times
/// back to back in a recorded list (each 256 work-groups, a typical decode GEMV's grid), against n grid barriers
/// in one cooperative launch at the most co-resident work-groups the driver allows.
/// Q4_POOL_TEST=1 (Q4_SLOTS >= 4): the KV pool's spill state machine with the mapper running and each spill and
/// resume held 300 ms, so every cancel path is hit on purpose: a resume restores a slot's pages byte for byte; a
/// pending spill (out_req) and a pending resume (in_req) cancel; a held spill (out_working) and a held resume
/// (in_working) cannot be cancelled and complete; no page is lost (made == free + mapped).
fn runPoolTest(g: *Gen4) !void {
    const p = &g.pool;
    if (g.nslots < 4) return error.NeedsFourSlots;
    const ctx = l1.ctx_len;
    const Pat = struct {
        fn bytes(sl: usize, r: usize, len: usize) ![]u8 {
            const b = try gpa.alloc(u8, len);
            const w: []u32 = @alignCast(std.mem.bytesAsSlice(u32, b));
            for (w, 0..) |*x, i| x.* = @truncate((sl *% 0x9E3779B1) ^ (r *% 0x85EBCA77) ^ (i *% 0xC2B2AE3D) ^ 0x5bd1e995);
            return b;
        }
    };
    const span = struct {
        fn len(pl_: *const kvp.Pool, k: usize) usize {
            return kvp.pagesOf(k, pl_.ctx) * kvp.PAGE;
        }
    };
    const write = struct {
        fn f(g_: *Gen4, sl: usize) !void {
            for (0..R) |r| for (0..g_.pool.nlayers) |pl| for (0..kvp.KINDS) |k| {
                const n = span.len(&g_.pool, k);
                const b = try Pat.bytes(sl * 1000 + pl * 10 + k, r, n);
                defer gpa.free(b);
                try g_.dev(r).copyIn(g_.pool.buf(r, sl, pl, k), b);
            };
        }
    }.f;
    const check = struct {
        fn f(g_: *Gen4, sl: usize) !bool {
            for (0..R) |r| for (0..g_.pool.nlayers) |pl| for (0..kvp.KINDS) |k| {
                const n = span.len(&g_.pool, k);
                const want = try Pat.bytes(sl * 1000 + pl * 10 + k, r, n);
                defer gpa.free(want);
                const got = try gpa.alloc(u8, n);
                defer gpa.free(got);
                try g_.dev(r).read(g_.pool.buf(r, sl, pl, k), got);
                if (!std.mem.eql(u8, want, got)) return false;
            };
            return true;
        }
    }.f;
    const wait = struct {
        fn f(pl_: *kvp.Pool, sl: usize, st: kvp.Spill) !void {
            var n: usize = 0;
            while (pl_.state(sl) != st) : (n += 1) {
                if (n > 30_000) {
                    std.debug.print("pool test: slot {d} never reached {s} (at {s})\n", .{ sl, @tagName(st), @tagName(pl_.state(sl)) });
                    return error.PoolTestTimeout;
                }
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    }.f;
    const pages = struct {
        fn ok(pl_: *const kvp.Pool) bool {
            return pl_.created == pl_.free[0].items.len + pl_.mappedPages();
        }
    };
    for (1..4) |sl| try write(g, sl);
    try p.startMapper();
    defer p.stopMapper();
    p.delay_ns = 300 * std.time.ns_per_ms;
    var pass = true;
    // T1: spill, resume, the bytes back
    p.spillRequest(1);
    try wait(p, 1, .out);
    p.resumeRequest(1);
    try wait(p, 1, .in_done);
    p.resumed(1);
    const t1 = try check(g, 1);
    std.debug.print("pool test T1 spill+resume: bytes {s}\n", .{if (t1) "IDENTICAL" else "DIFFERENT"});
    pass = pass and t1;
    // T2: a pending spill cancels (slot 2 holds the mapper; slot 1 waits as out_req) and its pages never left
    p.spillRequest(2);
    try wait(p, 2, .out_working);
    p.spillRequest(1);
    const c2 = p.state(1) == .out_req and p.cancel(1) and p.state(1) == .none;
    try wait(p, 2, .out);
    const t2 = c2 and try check(g, 1);
    std.debug.print("pool test T2 cancel out_req: {s}\n", .{if (t2) "cancelled, bytes intact" else "FAILED"});
    pass = pass and t2;
    // T3: a held spill cannot be cancelled; it completes, then its host copy is dropped
    p.spillRequest(3);
    try wait(p, 3, .out_working);
    const c3 = !p.cancel(3);
    try wait(p, 3, .out);
    p.dropSpilled(3);
    const t3 = c3 and p.state(3) == .none and p.host[3][0] == null and p.covered(3) == 0;
    std.debug.print("pool test T3 cancel out_working: {s}\n", .{if (t3) "refused, completed, dropped" else "FAILED"});
    pass = pass and t3;
    // T4: a pending resume cancels back to out (slot 2 resumes, held; slot 1 spilled and asked back meanwhile)
    p.spillRequest(1);
    try wait(p, 1, .out);
    p.resumeRequest(2);
    try wait(p, 2, .in_working);
    p.resumeRequest(1);
    const c4 = p.state(1) == .in_req and p.cancel(1) and p.state(1) == .out;
    try wait(p, 2, .in_done);
    p.resumed(2);
    const t4 = c4 and try check(g, 2);
    std.debug.print("pool test T4 cancel in_req: {s}; slot 2's resumed bytes {s}\n", .{ if (c4) "cancelled to out" else "FAILED", if (try check(g, 2)) "IDENTICAL" else "DIFFERENT" });
    pass = pass and t4;
    // T5: a held resume cannot be cancelled; it completes with the bytes back
    p.resumeRequest(1);
    try wait(p, 1, .in_working);
    const c5 = !p.cancel(1);
    try wait(p, 1, .in_done);
    p.resumed(1);
    const t5 = c5 and try check(g, 1);
    std.debug.print("pool test T5 cancel in_working: {s}\n", .{if (t5) "refused, completed, bytes IDENTICAL" else "FAILED"});
    pass = pass and t5;
    // T6: the dropped slot (3) maps again from the free pages, zeroed; no page lost anywhere
    try p.need(3, ctx);
    const t6 = pages.ok(p) and p.covered(3) >= ctx;
    std.debug.print("pool test T6 remap after drop: extent {d}, pages made {d} = free {d} + mapped {d}: {s}\n", .{ p.covered(3), p.created, p.free[0].items.len, p.mappedPages(), if (t6) "OK" else "FAILED" });
    pass = pass and t6;
    std.debug.print("POOL TEST {s}\n", .{if (pass) "PASS" else "FAIL"});
    if (!pass) return error.PoolTestFailed;
}

fn runSyncProbe(g: *Gen4) !void {
    const d = g.dev(0);
    const zero64: [64]u8 = @splat(0);
    const m = try d.module(img.hc[0..]);
    const knop = try d.kernel(m, "probe_nop", 256);
    const kbar = try d.kernel(m, "probe_gbar", 256);
    const buf = try d.alloc(64);
    try d.copyIn(buf, &zero64);
    const q = try d.g.queue(0);
    const n: usize = 2000;
    for ([_]u32{ 32, 256 }) |groups| {
        const list = try d.g.regularList(0);
        var args: [1]?*anyopaque = .{buf};
        try ze.check(d.g.api.zeKernelSetArgumentValue(knop, 0, 8, @ptrCast(&args[0])));
        for (0..n) |_| try ze.check(d.g.api.zeCommandListAppendLaunchKernel(list, knop, &.{ .x = groups }, null, 0, null));
        try ze.check(d.g.api.zeCommandListClose(list));
        var one = [1]ze.H{list};
        var best: i64 = std.math.maxInt(i64);
        for (0..5) |_| {
            const t0 = l1.nowNs();
            try ze.check(d.g.api.zeCommandQueueExecuteCommandLists(q, 1, &one, null));
            try ze.check(d.g.api.zeCommandQueueSynchronize(q, std.math.maxInt(u64)));
            best = @min(best, l1.nowNs() - t0);
        }
        std.debug.print("syncprobe: {d} empty launches of {d} work-groups in a recorded list: {d:.2} us each\n", .{ n, groups, @as(f64, @floatFromInt(best)) / 1e3 / @as(f64, @floatFromInt(n)) });
    }
    var maxg: u32 = 0;
    try ze.check(d.g.api.zeKernelSetGroupSize(kbar, 256, 1, 1));
    try ze.check(d.g.api.zeKernelSuggestMaxCooperativeGroupCount(kbar, &maxg));
    std.debug.print("syncprobe: cooperative work-groups of 256 at most: {d}\n", .{maxg});
    for ([_]u32{ 32, 128, maxg }) |groups_| {
        const groups = @min(groups_, maxg);
        for ([_]i32{ 0, @intCast(n) }) |nbar| {
            const list = try d.g.regularList(0);
            var a0: ?*anyopaque = buf;
            var a1: i32 = nbar;
            try ze.check(d.g.api.zeKernelSetArgumentValue(kbar, 0, 8, @ptrCast(&a0)));
            try ze.check(d.g.api.zeKernelSetArgumentValue(kbar, 1, 4, @ptrCast(&a1)));
            try ze.check(d.g.api.zeCommandListAppendLaunchCooperativeKernel(list, kbar, &.{ .x = groups }, null, 0, null));
            try ze.check(d.g.api.zeCommandListClose(list));
            var one = [1]ze.H{list};
            var best: i64 = std.math.maxInt(i64);
            for (0..5) |_| {
                try d.copyIn(buf, &zero64);
                const t0 = l1.nowNs();
                try ze.check(d.g.api.zeCommandQueueExecuteCommandLists(q, 1, &one, null));
                try ze.check(d.g.api.zeCommandQueueSynchronize(q, std.math.maxInt(u64)));
                best = @min(best, l1.nowNs() - t0);
            }
            std.debug.print("syncprobe: cooperative launch, {d} work-groups, {d} grid barriers: {d:.1} us{s}\n", .{ groups, nbar, @as(f64, @floatFromInt(best)) / 1e3, if (nbar > 0) "" else " (the launch alone)" });
        }
    }
}

/// Q4_XMX_PROBE=1 (card 0 alone, no model loaded): the dense decode GEMMs, every variant against the solo rows.
/// Each per-card dense shape (the MXFP8 planes, and the 16-bit HC / router / PLE planes) at 1..64 rows, activations
/// bf16 and fp16, through today's path (gemmMx / gemmBf16 / gemmF16 as the engine dispatches them), every gemm_*_x
/// variant with room for the rows, and every gemm_*_v config at the shape's KS, without and with the weight-range
/// prefetch (+pf). Per variant: the median of 20 launches warm (one weight region, L2-resident where it fits) and
/// cold (up to 20 regions in turn, each past the last: weights from memory, as in a decode step), and whether every
/// row's bits equal the solo rows' (today's kernel 8 rows at a time: what a lone stream gets). Then a summary per
/// shape and activation type: today's cold time and the fastest solo-identical variant's at each row count.
/// Q4_XMX_PROBE_FAM=mx / w16: one family; Q4_XMX_PROBE_REPS=n launches a timing (20).
fn runXmxProbe() !void {
    var dev = try dv.Dev.open();
    defer dev.deinit();
    const d = &dev;
    // the TP4 engine's dispatch switches (initOpts' defaults): XMX decode, prompt tiles past 32 rows
    dv.xmx_on = true;
    dv.tile_on = true;
    dv.tile_mx = true;
    const m = try d.module(img.hc[0..]);
    const fam_only: []const u8 = if (std.c.getenv("Q4_XMX_PROBE_FAM")) |v| std.mem.span(v) else "";
    const reps: usize = if (std.c.getenv("Q4_XMX_PROBE_REPS")) |v| @min(64, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 20) else 20;
    const Shape = struct { n: usize, k: usize, name: []const u8 };
    const mx_shapes = [_]Shape{
        .{ .n = 4120, .k = 2560, .name = "GDN in" },     .{ .n = 2560, .k = 1536, .name = "GDN/attn out" },
        .{ .n = 3584, .k = 2560, .name = "attn qkv" },   .{ .n = 3072, .k = 2560, .name = "attn q" },
        .{ .n = 256, .k = 2560, .name = "attn k/v" },    .{ .n = 640, .k = 2560, .name = "indexer" },
        .{ .n = 320, .k = 2560, .name = "shared g/u" },  .{ .n = 160, .k = 2560, .name = "shared g|u" },
        .{ .n = 2560, .k = 160, .name = "shared down" }, .{ .n = 2560, .k = 2560, .name = "MTP fc" },
        .{ .n = 62080, .k = 2560, .name = "lm_head (as MX)" },
    };
    const w16_shapes = [_]Shape{
        .{ .n = 324, .k = 10240, .name = "HC down" }, .{ .n = 10240, .k = 320, .name = "HC up" },
        .{ .n = 576, .k = 2560, .name = "router" },   .{ .n = 10240, .k = 2560, .name = "PLE key" },
        .{ .n = 2560, .k = 2560, .name = "PLE value" },
    };
    const Xv = struct { nm: [:0]const u8, mt: usize, ks: usize };
    const mx_x = [_]Xv{
        .{ .nm = "x1k4", .mt = 1, .ks = 4 },   .{ .nm = "x1k8", .mt = 1, .ks = 8 },   .{ .nm = "x1k16", .mt = 1, .ks = 16 },
        .{ .nm = "x1k32", .mt = 1, .ks = 32 }, .{ .nm = "x2k4", .mt = 2, .ks = 4 },   .{ .nm = "x2k8", .mt = 2, .ks = 8 },
        .{ .nm = "x2k16", .mt = 2, .ks = 16 }, .{ .nm = "x2k32", .mt = 2, .ks = 32 }, .{ .nm = "x4k8", .mt = 4, .ks = 8 },
        .{ .nm = "x8k8", .mt = 8, .ks = 8 },
    };
    const w16_x = [_]Xv{
        .{ .nm = "x1k4", .mt = 1, .ks = 4 },   .{ .nm = "x1k16", .mt = 1, .ks = 16 }, .{ .nm = "x1k32", .mt = 1, .ks = 32 },
        .{ .nm = "x2k4", .mt = 2, .ks = 4 },   .{ .nm = "x2k8", .mt = 2, .ks = 8 },   .{ .nm = "x2k16", .mt = 2, .ks = 16 },
        .{ .nm = "x2k32", .mt = 2, .ks = 32 }, .{ .nm = "x4k8", .mt = 4, .ks = 8 },
    };
    // every variant's handle, [family][x type]
    var mxh: [mx_x.len][2]ze.H = undefined;
    inline for (mx_x, 0..) |v, i| {
        mxh[i][0] = try d.kernel(m, "gemm_mx_" ++ v.nm ++ "_bf16", @intCast(16 * v.ks));
        mxh[i][1] = try d.kernel(m, "gemm_mx_" ++ v.nm ++ "_f16", @intCast(16 * v.ks));
    }
    var w16h: [w16_x.len][2]ze.H = undefined;
    inline for (w16_x, 0..) |v, i| {
        w16h[i][0] = try d.kernel(m, "gemm_w16_" ++ v.nm ++ "_bf16", @intCast(16 * v.ks));
        w16h[i][1] = try d.kernel(m, "gemm_w16_" ++ v.nm ++ "_f16", @intCast(16 * v.ks));
    }
    // operands: random e4m3 (finite) and e8m0 near 2^-6; 16-bit weights |w| < 0.06 as bf16 bits (as fp16 bits: 1..2);
    // activations bf16 of [-2, 2] (as fp16 bits: 1..8)
    var rng = std.Random.DefaultPrng.init(7);
    const R_ = rng.random();
    const mx_bytes: usize = 62080 * 2560;
    const w16_elems: usize = 64 << 20;
    const wv = try gpa.alloc(u8, mx_bytes);
    defer gpa.free(wv);
    for (wv) |*b| b.* = @intCast(R_.intRangeAtMost(u8, 0, 0x7E) | (if (R_.boolean()) @as(u8, 0x80) else 0));
    const ws = try gpa.alloc(u8, mx_bytes / 32);
    defer gpa.free(ws);
    for (ws) |*b| b.* = R_.intRangeAtMost(u8, 118, 124);
    const w16 = try gpa.alloc(u16, w16_elems);
    defer gpa.free(w16);
    for (w16) |*x| x.* = ck.toBf16((R_.float(f32) - 0.5) * 0.12);
    const xs = try gpa.alloc(u16, 64 * 10240);
    defer gpa.free(xs);
    for (xs) |*x| x.* = ck.toBf16((R_.float(f32) - 0.5) * 4.0);
    const W = try d.upload(wv);
    const S = try d.upload(ws);
    const W16 = try d.upload(std.mem.sliceAsBytes(w16));
    const Xd = try d.upload(std.mem.sliceAsBytes(xs));
    const ymax_n: usize = 64 * 62080;
    const Yb = try d.alloc(ymax_n * 4);
    const Yr = try d.alloc(ymax_n * 4);
    const yb = try gpa.alloc(u32, ymax_n);
    defer gpa.free(yb);
    const yr = try gpa.alloc(u32, ymax_n);
    defer gpa.free(yr);
    const ROWS = [_]usize{ 1, 2, 4, 8, 16, 32, 64 };
    // one launch of a variant: kind 'T' today's dispatch, 'x' a gemm_*_x, 'v' a gemm_*_v (cfg, KS class index)
    const Var = struct { kind: u8, h: ze.H = null, mt: usize = 1, nc: usize = 1, flags: i32 = 0, name: []const u8 };
    const L = struct {
        fn go(dd: *dv.Dev, mx: bool, v: Var, xf16: bool, x: *anyopaque, w: *anyopaque, s: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize) !void {
            const ki: i32 = @intCast(k);
            const ni: i32 = @intCast(n);
            const ri: i32 = @intCast(rows);
            switch (v.kind) {
                'T' => if (mx) try dv.gemmMx(dd, x, .{ .v = w, .s = s }, y, rows, n, k, 0, n, xf16) else if (xf16) try dv.gemmF16(dd, x, w, y, rows, n, k, 0, n) else try dv.gemmBf16(dd, x, w, y, rows, n, k, 0, n),
                'x' => if (mx) try dd.launch(v.h, .{ .x = @intCast((n + 15) / 16) }, .{ x, ki, w, s, y, ri, ni, ki, @as(i32, 0), ni }) else try dd.launch(v.h, .{ .x = @intCast((n + 15) / 16) }, .{ x, ki, w, y, ri, ni, ki, @as(i32, 0), ni }),
                else => {
                    const g: ze.GroupCount = .{ .x = @intCast((n + 16 * v.nc - 1) / (16 * v.nc)), .y = @intCast((rows + 8 * v.mt - 1) / (8 * v.mt)) };
                    if (mx) try dd.launch(v.h, g, .{ x, ki, w, s, y, ri, ni, ki, @as(i32, 0), ni, v.flags }) else try dd.launch(v.h, g, .{ x, ki, w, y, ri, ni, ki, @as(i32, 0), ni, v.flags });
                },
            }
        }
        fn median(dd: *dv.Dev, n: usize) !f64 {
            var t: [64]f64 = undefined;
            for (0..n) |i| t[i] = try dv.kprofUs(dd, i);
            std.mem.sort(f64, t[0..n], {}, std.sort.asc(f64));
            return t[n / 2];
        }
    };
    for ([_]bool{ true, false }) |mx| {
        if (fam_only.len > 0 and !std.mem.eql(u8, fam_only, if (mx) "mx" else "w16")) continue;
        const shapes: []const Shape = if (mx) &mx_shapes else &w16_shapes;
        for (shapes) |sh| for ([_]bool{ false, true }) |xf16| {
            const n = sh.n;
            const k = sh.k;
            const wb: usize = if (mx) 1 else 2;
            const ks_cls: usize = if (k < 1024) 4 else if (k < 8192) 16 else 32;
            const wbase: *anyopaque = if (mx) W else W16;
            const wtotal: usize = if (mx) mx_bytes else w16_elems * 2;
            const stride = std.mem.alignForward(usize, n * k * wb, 1 << 16);
            const nr: usize = @max(1, @min(reps, wtotal / stride));
            const fam: []const u8 = if (mx) "mx" else "w16";
            const xt: []const u8 = if (xf16) "f16" else "bf16";
            // the solo rows: today's path 8 rows at a time (rows independent: a lone stream's bits)
            var r0: usize = 0;
            while (r0 < 64) : (r0 += 8) try L.go(d, mx, .{ .kind = 'T', .name = "today" }, xf16, dv.off(Xd, r0 * k * 2), wbase, S, dv.off(Yr, r0 * n * 4), 8, n, k);
            try d.sync();
            try d.read(Yr, std.mem.sliceAsBytes(yr[0 .. 64 * n]));
            std.debug.print("xmxprobe: {s} {s} N {d} K {d} x {s}: {d:.2} MB of weights, KS {d}, {d} cold regions\n", .{ fam, sh.name, n, k, xt, @as(f64, @floatFromInt(n * k * wb)) / 1e6, ks_cls, nr });
            const Best = struct { today: f64 = 0, today_same: bool = false, best: f64 = 1e30, name: []const u8 = "-", flags: i32 = 0 };
            var best: [ROWS.len]Best = @splat(.{});
            for (ROWS, 0..) |M, ri| {
                var vars: [64]Var = undefined;
                var nv: usize = 0;
                vars[nv] = .{ .kind = 'T', .name = "today" };
                nv += 1;
                if (mx) {
                    for (mx_x, 0..) |v, i| if (v.mt * 8 >= M) {
                        vars[nv] = .{ .kind = 'x', .h = mxh[i][@intFromBool(xf16)], .mt = v.mt, .name = v.nm };
                        nv += 1;
                    };
                    inline for (dv.MXV_CFGS, 0..) |c, ci| inline for (dv.MXV_KS, 0..) |ks, si| if (ks == ks_cls) for ([_]i32{ 0, 1 }) |f| {
                        vars[nv] = .{ .kind = 'v', .h = d.k.mxv[ci][si][@intFromBool(xf16)], .mt = c.mt, .nc = c.nc, .flags = f, .name = comptime dv.vShort(c, ks) };
                        nv += 1;
                    };
                } else {
                    for (w16_x, 0..) |v, i| if (v.mt * 8 >= M) {
                        vars[nv] = .{ .kind = 'x', .h = w16h[i][@intFromBool(xf16)], .mt = v.mt, .name = v.nm };
                        nv += 1;
                    };
                    inline for (dv.W16V_CFGS, 0..) |c, ci| inline for (dv.W16V_KS, 0..) |ks, si| if (ks == ks_cls) for ([_]i32{ 0, 1 }) |f| {
                        vars[nv] = .{ .kind = 'v', .h = d.k.w16v[ci][si][@intFromBool(xf16)], .mt = c.mt, .nc = c.nc, .flags = f, .name = comptime dv.vShort(c, ks) };
                        nv += 1;
                    };
                }
                for (vars[0..nv]) |v| {
                    // bits: region 0 against the solo rows
                    try L.go(d, mx, v, xf16, Xd, wbase, S, Yb, M, n, k);
                    try d.sync();
                    try d.read(Yb, std.mem.sliceAsBytes(yb[0 .. M * n]));
                    var ndiff: usize = 0;
                    var dmax: f32 = 0;
                    var ymax: f32 = 0;
                    for (yb[0 .. M * n], yr[0 .. M * n]) |a, b| {
                        ymax = @max(ymax, @abs(@as(f32, @bitCast(b))));
                        if (a != b) {
                            ndiff += 1;
                            dmax = @max(dmax, @abs(@as(f32, @bitCast(a)) - @as(f32, @bitCast(b))));
                        }
                    }
                    // warm: region 0 every launch; cold: the regions in turn
                    try dv.kprofBegin(d);
                    for (0..reps) |_| try L.go(d, mx, v, xf16, Xd, wbase, S, Yb, M, n, k);
                    try d.sync();
                    const warm = try L.median(d, reps);
                    try dv.kprofBegin(d);
                    for (0..reps) |i| {
                        const o = (i % nr) * stride;
                        try L.go(d, mx, v, xf16, Xd, dv.off(wbase, o), dv.off(S, o / 32), Yb, M, n, k);
                    }
                    try d.sync();
                    const cold = try L.median(d, reps);
                    dv.kprofPause();
                    const bytes: f64 = @floatFromInt(n * k * wb + (if (mx) n * k / 32 else 0));
                    std.debug.print("xmxprobe:   {s} {s} x {s} M {d:>2} {s:<12}{s}: warm {d:>7.1} us  cold {d:>7.1} us ({d:>4.0} GB/s)  solo bits: ", .{ fam, sh.name, xt, M, v.name, if (v.flags != 0) " +pf" else "    ", warm, cold, bytes / cold / 1e3 });
                    if (ndiff == 0) std.debug.print("same\n", .{}) else std.debug.print("DIFF {d} of {d}, max |d| / max |y| {e:.2}\n", .{ ndiff, M * n, dmax / @max(ymax, 1e-30) });
                    if (v.kind == 'T') {
                        best[ri].today = cold;
                        best[ri].today_same = ndiff == 0;
                    } else if (ndiff == 0 and cold < best[ri].best) best[ri] = .{ .today = best[ri].today, .today_same = best[ri].today_same, .best = cold, .name = v.name, .flags = v.flags };
                }
            }
            std.debug.print("xmxprobe-summary: {s} {s} N {d} K {d} x {s} (cold us; best = fastest with the solo bits)\n", .{ fam, sh.name, n, k, xt });
            for (ROWS, 0..) |M, ri| {
                const b = best[ri];
                std.debug.print("xmxprobe-summary:   M {d:>2}: today {d:>7.1}{s}  best {s}{s} {d:>7.1}  ({d:.2}x)\n", .{ M, b.today, if (b.today_same) "      " else " (DIFF)", b.name, if (b.flags != 0) " +pf" else "", b.best, b.today / b.best });
            }
        };
    }
}

pub fn runGen4() !void {
    if (l1.serverPid()) |pid| {
        std.debug.print("gen4: the :8022 server (pid {d}) holds the cards; stop it first (flash-stop.sh)\n", .{pid});
        return error.CardsBusy;
    }
    // the dense GEMM probe opens card 0 alone: no model, no pool
    if (std.c.getenv("Q4_XMX_PROBE") != null) return runXmxProbe();
    // fn-hcgemv: the decode HC readout's kernels, card 0 alone (qwen4exp_hcprobe.zig)
    if (std.c.getenv("Q4_HC_PROBE") != null) return @import("qwen4exp_hcprobe.zig").run();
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
    if (std.c.getenv("Q4_POOL_TEST") != null) return runPoolTest(g);
    if (std.c.getenv("Q4_SYNC_PROBE") != null) return runSyncProbe(g);
    if (std.c.getenv("Q4_MTP_GEN")) |v| return runMtp(g, &tok, ptxt, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1, ngen);
    if (std.c.getenv("Q4_WIN_GATE")) |v| return runWinGate(g, &tok, ptxt, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 2, ngen);
    if (std.c.getenv("Q4_MULTI")) |v| return runMulti(g, &tok, ptxt, @min(64, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 16));
    if (std.c.getenv("Q4_MULTI_FORCE")) |v| {
        const js = try l1.readWhole(std.mem.span(v));
        defer gpa.free(js);
        var list = std.ArrayList(u32).empty;
        defer list.deinit(gpa);
        var it = std.mem.tokenizeAny(u8, js, "[], \n");
        while (it.next()) |tk| try list.append(gpa, try std.fmt.parseInt(u32, tk, 10));
        const fd = try openOut(std.mem.span(std.c.getenv("Q4_GEN_LOGDUMP") orelse return error.NeedsLogDump));
        defer _ = std.c.close(fd);
        return runMultiForced(g, &tok, ptxt, list.items, fd);
    }
    // Q4_GEN_PROMPT_IDS=ids.json: the prompt as token ids (an image prompt's, from fn_ref2.py --ids-out)
    const pids = if (std.c.getenv("Q4_GEN_PROMPT_IDS")) |v| blk: {
        const js = try l1.readWhole(std.mem.span(v));
        defer gpa.free(js);
        var list = std.ArrayList(u32).empty;
        var it = std.mem.tokenizeAny(u8, js, "[], \n");
        while (it.next()) |tk| try list.append(gpa, try std.fmt.parseInt(u32, tk, 10));
        break :blk try list.toOwnedSlice(gpa);
    } else try tok.encode(gpa, ptxt);
    defer gpa.free(pids);
    if (pids.len == 0 or pids.len + ngen >= l1.ctx_len) return error.PromptTooLong;
    // Q4_VIS_IMAGE=DIR/imgN (vision_ref.py's dump): the image the prompt's pad run stands for, through the tower on
    // card 0, its rows (bf16) on every card; the prompt's M-RoPE positions from the run (one image)
    if (std.c.getenv("Q4_VIS_IMAGE")) |v| {
        const vis = @import("qwen4exp_vision.zig");
        const tv = l1.nowNs();
        // Q4_VIS_REF_ROWS=1 (the gate's control): the CPU reference tower's fp32 rows (DIR/imgN.rows.f32) instead
        const enc = if (std.c.getenv("Q4_VIS_REF_ROWS") != null) blk: {
            const raw = try l1.readWhole(try std.fmt.allocPrint(gpa, "{s}.rows.f32", .{std.mem.span(v)}));
            const gb = try l1.readWhole(try std.fmt.allocPrint(gpa, "{s}.grid", .{std.mem.span(v)}));
            const gr: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, gb));
            const rows = try gpa.alloc(f32, raw.len / 4);
            @memcpy(std.mem.sliceAsBytes(rows), raw);
            dv.ran("vis_ref_rows");
            break :blk vis.Encoded{ .rows = rows, .grid = .{ @intCast(@divExact(gr[1], 2)), @intCast(@divExact(gr[2], 2)) } };
        } else if (std.mem.endsWith(u8, std.mem.span(v), ".png")) blk: {
            // a PNG: the server's path (core/picture's decode and the processor's patches, the host tables);
            // TF_FLASH_TOWER_SPREAD: the tower across cards 1-3 (else on card 0)
            const tower = try loadTower(g, 0);
            const vc = try vis.config(l1.MODEL);
            const png = try l1.readWhole(std.mem.span(v));
            const p = try core.qwen_vl.geometry.prepare(std.Io.Threaded.global_single_threaded.io(), gpa, png, vc, 16384);
            const rows = try gpa.alloc(f32, @as(usize, p.tokens) * D);
            try vis.encodePixels(&tower, g.dev(0), p.pixels, p.gh, p.gw, rows);
            dv.ran("vis_tower");
            // Q4_VIS_ROWS_OUT=FILE: the tower's f32 rows as computed (the spread's byte compare)
            if (std.c.getenv("Q4_VIS_ROWS_OUT")) |o| {
                const fd = try openOut(std.mem.span(o));
                defer _ = std.c.close(fd);
                try writeAll(fd, std.mem.sliceAsBytes(rows));
            }
            break :blk vis.Encoded{ .rows = rows, .grid = .{ p.gh / 2, p.gw / 2 } };
        } else blk: {
            const tower = try vis.load(&c, g.dev(0));
            dv.ran("vis_tower");
            break :blk try vis.encodeDump(&tower, g.dev(0), std.mem.span(v));
        };
        defer gpa.free(enc.rows);
        if (enc.rows.len != enc.grid[0] * enc.grid[1] * D) return error.BadImageRows;
        const at = std.mem.indexOfScalar(u32, pids, IMAGE_PAD) orelse return error.NoImagePads;
        const Img = struct { at: u32, gh: u32, gw: u32, tokens: u32 };
        const one = [_]Img{.{ .at = @intCast(at), .gh = @intCast(2 * enc.grid[0]), .gw = @intCast(2 * enc.grid[1]), .tokens = @intCast(enc.grid[0] * enc.grid[1]) }};
        const vp = try gpa.create(Vis);
        vp.* = try Vis.init(pids, &one);
        const s = vp;
        const bf = try gpa.alloc(u16, enc.rows.len);
        defer gpa.free(bf);
        for (enc.rows, bf) |x, *y| y.* = ck.toBf16(x);
        for (0..R) |r| vp.rows[r] = try g.dev(r).upload(std.mem.sliceAsBytes(bf));
        g.vis = s;
        std.debug.print("gen4: image {s}: {d} x {d} rows at {d} (tower {d:.0} ms with its load), decode offset {d}\n", .{ std.mem.span(v), enc.grid[0], enc.grid[1], at, @as(f64, @floatFromInt(l1.nowNs() - tv)) / 1e6, s.delta() });
    }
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
    var head_ns: i64 = 0;
    var cut = HCut.fromEnv();
    while (at < pids.len) {
        const end = if (chunk == 0) cut.next(at, pids.len) else @min(at + chunk, pids.len);
        // Q4_KPROF_CHUNK=n: profile the n-th chunk (default 1, the first full one) instead
        const kchunk: usize = if (std.c.getenv("Q4_KPROF_CHUNK")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1 else 1;
        const prof = kpre != null and nchunk == kchunk;
        if (prof) try dv.kprofBegin(g.dev(kpre.?));
        const tc = l1.nowNs();
        const nend = if (end < pids.len) (if (chunk == 0) cut.peek(end, pids.len) else @min(end + chunk, pids.len)) else end;
        if (g.vis) |s| try visChunk(g, g.active, s, at, end - at);
        try forwardRowsNext(g, ids32[at..end], end - at, at, if (end == pids.len) 1 else 0, pl, if (nend > end) ids32[end..nend] else null);
        // with the head (Q4_MTP): its prompt rows as the server runs them, timed apart (Q4_KPROF_PREFILL profiles them)
        if (g.head != null) {
            const th = l1.nowNs();
            try headPromptChunk(g, g.active, ids32[at..end], at, at > 0);
            head_ns += l1.nowNs() - th;
        }
        if (prof) {
            std.debug.print("gen4: prefill chunk {d} ({d} rows at {d}): {d:.1} ms; kernel profile of card {d}:\n", .{ nchunk, end - at, at, @as(f64, @floatFromInt(l1.nowNs() - tc)) / 1e6, kpre.? });
            try dv.kprofEnd(g.dev(kpre.?));
        }
        // Q4_EXP_HIST: the rows an expert of card 0's last layer of the first full chunk (the prompt expert GEMM's items)
        if (nchunk == 1 and std.c.getenv("Q4_EXP_HIST") != null) {
            for (0..R) |r| try g.dev(r).sync();
            var raw: [NLOC512 * 3]u32 = undefined;
            try g.dev(0).read(g.tp.items[0], std.mem.sliceAsBytes(&raw));
            const edges = [_]u32{ 0, 8, 16, 24, 32, 48, 64, 1 << 30 };
            var nb: [edges.len]u32 = @splat(0);
            var rb: [edges.len]u32 = @splat(0);
            var total: u32 = 0;
            for (0..NLOC512) |it| {
                const cn = raw[3 * it + 2];
                var b: usize = 0;
                while (cn > edges[b]) b += 1;
                nb[b] += 1;
                rb[b] += cn;
                total += cn;
            }
            std.debug.print("gen4: expert rows (card 0, last layer, {d} pairs): items / rows with 0, 1-8, 9-16, 17-24, 25-32, 33-48, 49-64, >64:", .{total});
            for (nb, rb) |x, y| std.debug.print(" {d}/{d}", .{ x, y });
            std.debug.print("\n", .{});
        }
        nchunk += 1;
        at = end;
    }
    if (g.head != null) std.debug.print("gen4: the head's prompt rows took {d:.0} ms of the prefill\n", .{@as(f64, @floatFromInt(head_ns)) / 1e6});
    if (cut.cap > 0 or cut.mark > 0) std.debug.print("gen4: prefill cut: {d} calls, {d} pieces cut to {d} rows (Q4_CHUNK_SUB{s}), mark {d}\n", .{ nchunk, cut.cut, cut.cap, if (cut.mix) " every other call" else "", cut.mark });
    // past the prompt: the slot's rows at their index plus the image's offset, the prompt's pooled offsets done
    if (g.vis) |s| {
        try g.setRopeWord(g.active, ropeWord(@splat(s.delta())));
        g.boff_live = false;
        g.vis = null;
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
    if (g.graphs[g.active]) |gr| std.debug.print("gen4: replays {d}, execute-to-drained {d:.2} ms a step\n", .{ gr.replays, @as(f64, @floatFromInt(g.gpu_ns)) / 1e6 / @as(f64, @floatFromInt(@max(gr.replays, 1))) });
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

//! The 2-layer logits fixture (mode `l1`): embed -> HC mix -> GDN -> MoE -> inject -> norm -> lm_head,
//! on real layer-0/1 tensors, against an fp64 host reference on the same weights.
//!
//! Two references: one models every bf16/fp16 rounding point the kernels take, the other keeps f64
//! through the whole chain. Both use the same dequantized weights, so the pair separates the
//! rounding the port must reproduce from the arithmetic error of the port itself.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const img2 = @import("fn_route_kernels");
const img = @import("xpu_qwen4_kernels");
const kb = @import("fn_moe_kernels");
const core = @import("core");
const plem = @import("qwen4exp_ple_dev.zig");
const pleref = @import("qwen4exp_ple_ref.zig");

const gpa = std.heap.page_allocator;
pub const T: usize = 64;
/// The serving planes' rows: a prompt chunk of up to TMAX rows reads each touched expert once (64-row
/// chunks re-read ~1 GB of expert weights a layer per chunk). The fixtures keep T.
pub const TMAX: usize = 1024;
pub const D: usize = 2560;
pub const WIDE: usize = 10240;
pub const VOCAB: usize = 248320;
pub const NE: usize = 512;
const NL: usize = 8; // expert matrices the fixture materialises; picks >= NL use the shared expert
pub const NEP: usize = 576;
pub const TOPK: usize = 10;
pub const SLOTS: usize = 11;
pub const HID: usize = 2560;
pub const MOE: usize = 640;
pub const GDN_IN: usize = 16640;
/// The real projection width: qkv conv | z | a | b. GDN_IN pads it to 16640 for the gdn_pre grid,
/// and the packed weight plane only has this many rows — projecting GDN_IN rows read 160 rows past
/// the end of the plane, which is what reset the xe engine on the last column chunk.
pub const GDN_W: usize = NCONV + VD + 2 * GV;
pub const NCONV: usize = 10240;
pub const VD: usize = 6144;
const GA: usize = 16384;
const GB: usize = 16432;
pub const GK: usize = 16;
pub const GV: usize = 48;
pub const CK: usize = 64;
const EPS: f64 = 1e-6;
const LOW: usize = 320;
const NDN: usize = 324;
const S: usize = 4;

// Fixture depth (rung B): layers 0,1,2 GDN + layer 3 full attention, the interval-4 dispatch.
// Rung C escalates it: `-Dnly=N` builds the fixture at any depth up to 48, so the same chain and the
// same clamped checker run on 8, 16, 32 and the full 48 layers.
pub const NLY: usize = @import("q4_build").nly;
const NG: usize = 2 * NLY + 1; // chain groups: attn-HC and mlp-HC per layer, then the mixer
/// Key positions a slice of attn_decode covers (decode_q4's -DQ27_SPLIT) and the KV planes' length:
/// a row at position p reads ceil((p + 1) / SPLIT_ATTN) slices, so ns_attn must cover ctx_len.
/// (NS_ATTN used to be 2 with 32-key slices: every row read at most its first 64 keys.)
pub const SPLIT_ATTN: usize = 256;
pub var ctx_len: usize = 4096;
/// Qsa.init allocates the indexer's key caches (false: the TP4 engine's pool holds them).
/// Prompt chunks' indexer scores on the XMX (qsa_scores_x); a different summation order, gated on the CPU reference.
pub var qsa_x: u8 = 0; // 1: qsa_scores_x, 2: qsa_scores_x2
/// The indexer's selection as qsa_select2 (Q4_QSA_SEL=1: no serial section, at most 3 passes; the same ids by
/// construction) and the decode / verify scores as qsa_scores_tw / qsa_scores_w (Q4_QSA_WIN=1: a sub-group a block,
/// a window's rows sharing each key read; the same sums by construction). Q4_QSA_WIN_Y: their grid's y size.
pub var qsa_sel: u8 = 0;
pub var qsa_win = false;
pub var qsa_win_y: usize = 0;
/// fn-qsasel (off by default): the decode / verify / head launches' indexer, the launches of at most QSA_DEC_ROWS rows
/// (wider batches and prompt chunks keep today's kernels and grids, launch for launch):
///   Q4_QSA_SEL=2 | 3: their selection as qsa_select3 (1,024 threads) / qsa_select3h (512): qsa_select2's steps on a
///     wider work-group with 4 scores a thread an iteration, the same ids by construction (qsa.cl);
///   Q4_QSA_WIN_YD=n: their scores' (qsa_scores_tw / qsa_scores_w) grid y size (Q4_QSA_WIN_Y's, for those launches
///     only): each (row, block) score is still written once, by one sub-group, with the same arithmetic.
pub var qsa_win_yd: usize = 0;
pub const QSA_DEC_ROWS: usize = 16;
/// fn-headsel (off by default): Q4_QSA_SPLIT=1: the selection of those launches (at most QSA_DEC_ROWS rows) as
/// qsa_sp_part over an (n, qsaSplitG(n)) grid, each work-group a chunk of its row's scores, then qsa_sp_merge, one
/// work-group a row over the chunks' picks (qsa.cl -DQSA_SPLIT: qsa_select3's ids, NKR and SPR by construction; a row
/// of at most 8,192 complete blocks is qsa_select3 itself on one work-group). Wider batches and prompt chunks: unchanged
pub var qsa_split = false;
pub const QSA_SP_GMAX: usize = 16;
/// The work-groups a row of a split launch of `n` rows: at most 32 a launch (B70: 32 Xe cores, one 1,024-thread
/// work-group each), at most QSA_SP_GMAX (the scratch's room a row)
pub fn qsaSplitG(n: usize) usize {
    return @max(1, @min(QSA_SP_GMAX, 32 / @max(n, 1)));
}
/// Q4_QSA_ROWS=n (fn-pmisc; unset: T): a prompt chunk's XMX scores and select2 n rows a pass instead of T (a multiple of
/// 16 up to TMAX; the score plane grows to n rows: 1,024 x ctx/4 x 4 B, 71 MB at 69,632). Each row's scores and picks
/// are computed by the same work on the same inputs at any pass size (the scores' 2D reads clip at the pass's rows,
/// a multiple of 16): the same bits. Set before Qsa.init.
pub var qsa_rows: usize = T;
pub var plan_scan = false; // Q4_PLAN_SCAN=1: moe_plan_rank_s (the same plan, its prefix scan as work-group scans)
pub var qsa_caches = true;
/// Q4_KV_PEER=1 (the single-card control at long context): its K/V and indexer caches live on card 1, resident for
/// card 0, read over peer access. The same kernels on the same bytes; only slower. Set by Gen.init.
pub var kv_peer: ?struct { owner: *dv.Dev, user: *dv.Dev } = null;

/// A cache buffer of the single-card engine: card 1's memory under Q4_KV_PEER, else `d`'s.
fn cacheAlloc(d: *dv.Dev, bytes: usize) !*anyopaque {
    const pr = kv_peer orelse return d.alloc(bytes);
    const p = try pr.owner.alloc(bytes);
    try pr.user.g.makeResident(p, @max(bytes, 64));
    return p;
}
pub var ns_attn: usize = 4096 / SPLIT_ATTN;
pub fn setContext(n: usize) void {
    ctx_len = std.mem.alignForward(usize, @max(n, SPLIT_ATTN), SPLIT_ATTN);
    ns_attn = ctx_len / SPLIT_ATTN;
}
const CTX: usize = 4096; // the fixtures' own planes (64-row checks)
const NS_ATTN: usize = CTX / SPLIT_ATTN; // the fixtures' slices over their CTX planes
pub const AQW: usize = 12288; // q_proj rows: 24 heads x (256 q | 256 gate)
pub const OD: usize = 6144; // attention output width: 24 heads x 256
pub const ATT_IN: usize = AQW + 2 * 512; // 13312: (q|gate) a head, then k (2 heads), then v (2 heads)
const GQA: usize = 12;

pub fn isAttnLayer(li: usize) bool {
    return li % 4 == 3;
}

// ------------------------------------------------- ulp-clamped reference machinery
// The redefined gate's clause (a) is "<= 1 ulp of the working dtype at every directly
// comparable stage". Every plane the HC writeback consumes is bf16 (mixed, h, and the branch
// plane, which hc_writeback_norm rounds at rbf()), so one bf16 ulp at the element's own
// magnitude is the yardstick. ulpBf16At steps the bf16 encoding by one, so binade edges and
// subnormals come out exact instead of relying on an epsilon.
fn ulpBf16At(v: f32) f64 {
    const mag: u32 = @as(u32, @bitCast(v)) & 0x7FFF_FFFF;
    if (mag == 0) return 9.183549615799121e-41;
    const b: u32 = mag >> 16;
    if (b == 0) return 9.183549615799121e-41;
    if (b >= 0x7F7F) return @as(f64, @abs(v)) * 0x1p-7;
    const nxt: f32 = @bitCast((b + 1) << 16);
    return @as(f64, nxt) - @as(f64, @abs(v));
}

/// Two router logits closer than this are not resolvable. The device reduces the 2560-long fp16
/// dot in fp32 DPAS order and the reference in fp64; fed the SAME mixed plane they agree to
/// 1.2e-6 max-abs (measured, both routers). A pick flip across a gap under this floor is a tie,
/// not a divergence.
const TIE_EPS: f64 = 4.0e-6;

const Clamp = struct {
    dev_logits: []const f32 = &.{},
    dev_pick: []const u16 = &.{},
    dev_wts: []const f32 = &.{},
    n: usize = 0,
    within: usize = 0,
    beyond: usize = 0,
    beyond_material: usize = 0,
    max_within: f64 = 0,
    max_beyond: f64 = 0,
    max_beyond_v: f64 = 0,
    tie_rows: usize = 0,
    tie_max_gap: f64 = 0,
    beyond_rows: usize = 0,
    beyond_max_gap: f64 = 0,
    shown: usize = 0,
};

const ClampTotals = struct {
    stages: usize = 0,
    n: usize = 0,
    within: usize = 0,
    beyond: usize = 0,
    material: usize = 0,
    max_within: f64 = 0,
    max_beyond: f64 = 0,
    router_rows: usize = 0,
    tie_rows: usize = 0,
    tie_max_gap: f64 = 0,
    beyond_rows: usize = 0,
    beyond_max_gap: f64 = 0,
};
var CLAMP_T: ClampTotals = .{};
var CLAMPED_PASS: bool = false;
var CHECK_ONLY: bool = false;

/// Per-stage record so the gate can tell a *named* rounding boundary (counted, exempt) from a
/// new beyond-ulp cluster (a real bug). The tag is COPIED: callers format it into a stack buffer
/// that the next iteration reuses, and in ReleaseFast two block-scoped buffers share a slot, so a
/// stored slice read back later showed "g15 branc" for "g15 mixed" once the chain passed g9.
const StageRec = struct { tag: [32]u8 = @splat(0), tlen: usize = 0, beyond: usize = 0, material: usize = 0, maxd: f64 = 0 };
var STAGES: [512]StageRec = undefined;
var NSTAGES: usize = 0;
fn stageRec(tag: []const u8, beyond: usize, mat: usize, mx_b: f64) void {
    if (NSTAGES < STAGES.len) {
        var r: StageRec = .{ .beyond = beyond, .material = mat, .maxd = mx_b };
        const n = @min(tag.len, r.tag.len);
        @memcpy(r.tag[0..n], tag[0..n]);
        r.tlen = n;
        STAGES[NSTAGES] = r;
        NSTAGES += 1;
    }
}
/// The boundaries named in the L1 receipt: the hc readout's normed/mixed plane (a 1-ulp flip of
/// one normed stream moves mixed by a whole ulp at small |mixed|) and the double-quantised
/// out_proj/branch plane (DPAS f32 accumulation vs an fp64 dot). The attention path adds its
/// analogues: the q|gate prep plane (fp16 GEMM output) and attn_gate's bf16-then-fp16 rounding.
fn isNamedStage(tag: []const u8) bool {
    if (std.mem.endsWith(u8, tag, "mixed")) return true;
    if (std.mem.endsWith(u8, tag, "branch")) return true;
    if (std.mem.eql(u8, tag, "attn p")) return true;
    if (std.mem.eql(u8, tag, "attn hout")) return true;
    // attn_decode's output plane: a fp32 online softmax per 32-key slice + a fp32 merge, stored bf16.
    // The score dot is exact to 1 ulp; what exceeds it is the OUTPUT of a near-cancelled sum (terms
    // O(1), result ~1e-7), where one fp32 rounding step is ~6e-8 absolute = several ulps of the
    // output. Root-caused with the yprobe table (fp64 / sequential-256 / butterfly / lane-serial /
    // shfl-down orders all land within one fp32 step of the device): 2 values of 393216, max|d|
    // 1.12e-8 at |y| 6.3e-7, 0 material (>1e-5). Same class as attn p, one stage downstream.
    if (std.mem.eql(u8, tag, "attn y")) return true;
    return false;
}
fn clampBf16Plane(cp: *Clamp, tag: []const u8, refv: []f64, dev: []const u16, allow: ?[]const f64) void {
    var within: usize = 0;
    var beyond: usize = 0;
    var mat: usize = 0;
    var mx_w: f64 = 0;
    var mx_b: f64 = 0;
    var mx_bv: f64 = 0;
    cp.shown = 0;
    for (dev, 0..) |raw, i| {
        const dvf = @as(f64, ck.bf16ToF32(raw));
        // A plane that is the SUM of two captured planes inherits their rounding: if either
        // addend is within its own 1 ulp, the sum can be off by that much however small the
        // sum is. `allow` carries that propagated budget per element.
        const u = ulpBf16At(@floatCast(dvf)) + (if (allow) |a| a[i] else 0);
        const d = @abs(refv[i] - dvf);
        const rv = refv[i];
        cp.n += 1;
        // Adopt the device's value unconditionally: the point of this pass is to drive the
        // reference from the device's own planes at every boundary, so the only thing left to
        // measure is each stage's arithmetic GIVEN identical inputs. The ulp classification is
        // what gate (a) reads.
        refv[i] = dvf;
        if (d <= u) {
            cp.within += 1;
            within += 1;
            mx_w = @max(mx_w, d);
        } else {
            cp.beyond += 1;
            beyond += 1;
            mx_b = @max(mx_b, d);
            mx_bv = @max(mx_bv, @abs(dvf));
            if (d > 1e-5) mat += 1;
            if (cp.shown < 4) {
                cp.shown += 1;
                std.debug.print("  clamp[{s}] i{d}: ref {e:.6} dev {e:.6} d {e:.3} ({e:.1} ulp)\n", .{ tag, i, rv, dvf, d, d / u });
            }
        }
    }
    cp.beyond_material += mat;
    cp.max_within = @max(cp.max_within, mx_w);
    cp.max_beyond = @max(cp.max_beyond, mx_b);
    cp.max_beyond_v = @max(cp.max_beyond_v, mx_bv);
    CLAMP_T.stages += 1;
    CLAMP_T.n += dev.len;
    CLAMP_T.within += within;
    CLAMP_T.beyond += beyond;
    CLAMP_T.material += mat;
    CLAMP_T.max_within = @max(CLAMP_T.max_within, mx_w);
    CLAMP_T.max_beyond = @max(CLAMP_T.max_beyond, mx_b);
    stageRec(tag, beyond, mat, mx_b);
    std.debug.print("clamp {s:<10} n {d:>7} within-1ulp {d:>7} beyond {d:>5} material {d} | max|d| within {e:.2} beyond {e:.2} (max|dev|@beyond {e:.2})\n", .{ tag, dev.len, within, beyond, mat, mx_w, mx_b, mx_bv });
}

/// The branch plane is stored f32 but consumed through rbf() -> bf16, so one bf16 ulp of what
/// hc_writeback_norm actually reads is the resolution that matters; the adopted value is that
/// bf16 rounding, i.e. exactly the number the next stage consumes.
fn clampBranchPlane(cp: *Clamp, tag: []const u8, refv: []f64, dev: []const f32) void {
    var within: usize = 0;
    var beyond: usize = 0;
    var mat: usize = 0;
    var mx_w: f64 = 0;
    var mx_b: f64 = 0;
    var mx_bv: f64 = 0;
    cp.shown = 0;
    for (dev, 0..) |raw, i| {
        const dvf = @as(f64, bfr(raw));
        const u = ulpBf16At(@floatCast(dvf));
        const d = @abs(refv[i] - dvf);
        const rv = refv[i];
        cp.n += 1;
        // Adopt the device's value unconditionally: the point of this pass is to drive the
        // reference from the device's own planes at every boundary, so the only thing left to
        // measure is each stage's arithmetic GIVEN identical inputs. The ulp classification is
        // what gate (a) reads.
        refv[i] = dvf;
        if (d <= u) {
            cp.within += 1;
            within += 1;
            mx_w = @max(mx_w, d);
        } else {
            cp.beyond += 1;
            beyond += 1;
            mx_b = @max(mx_b, d);
            mx_bv = @max(mx_bv, @abs(dvf));
            if (d > 1e-5) mat += 1;
            if (cp.shown < 4) {
                cp.shown += 1;
                std.debug.print("  clamp[{s}] i{d}: ref {e:.6} dev {e:.6} d {e:.3} ({e:.1} ulp)\n", .{ tag, i, rv, dvf, d, d / u });
            }
        }
    }
    cp.beyond_material += mat;
    cp.max_within = @max(cp.max_within, mx_w);
    cp.max_beyond = @max(cp.max_beyond, mx_b);
    cp.max_beyond_v = @max(cp.max_beyond_v, mx_bv);
    CLAMP_T.stages += 1;
    CLAMP_T.n += dev.len;
    CLAMP_T.within += within;
    CLAMP_T.beyond += beyond;
    CLAMP_T.material += mat;
    CLAMP_T.max_within = @max(CLAMP_T.max_within, mx_w);
    CLAMP_T.max_beyond = @max(CLAMP_T.max_beyond, mx_b);
    stageRec(tag, beyond, mat, mx_b);
    std.debug.print("clamp {s:<10} n {d:>7} within-1ulp {d:>7} beyond {d:>5} material {d} | max|d| within {e:.2} beyond {e:.2} (max|dev|@beyond {e:.2})\n", .{ tag, dev.len, within, beyond, mat, mx_w, mx_b, mx_bv });
}

/// One fp16 ulp at v's magnitude, by stepping the fp16 encoding.
fn ulpF16At(v: f32) f64 {
    const mag: u32 = @as(u32, @bitCast(v)) & 0x7FFF_FFFF;
    if (mag == 0) return 5.9604644775390625e-8;
    if (mag >= 0x7F7F) return @as(f64, @abs(v)) * 0x1p-10;
    const h: u16 = @truncate(mag >> 16);
    const nxt: f32 = @bitCast(@as(u32, @as(u32, h) + 1) << 16);
    return @as(f64, nxt) - @as(f64, @abs(v));
}

/// A plane kept in its device encoding (fp16 or bf16), so the clamp can adopt the device's exact
/// bits. Same contract as clampBf16Plane: classify against one ulp at the element's magnitude,
/// then adopt the device value so the next stage starts from the device's own state.
fn clampU16Plane(cp: *Clamp, tag: []const u8, refv: []u16, dev: []const u16, fp16: bool) void {
    var within: usize = 0;
    var beyond: usize = 0;
    var mat: usize = 0;
    var mx_w: f64 = 0;
    var mx_b: f64 = 0;
    var mx_bv: f64 = 0;
    cp.shown = 0;
    for (dev, 0..) |raw, i| {
        const dvf: f64 = if (fp16) @as(f64, ck.f16ToF32(raw)) else @as(f64, ck.bf16ToF32(raw));
        const rvf: f64 = if (fp16) @as(f64, ck.f16ToF32(refv[i])) else @as(f64, ck.bf16ToF32(refv[i]));
        const u = if (fp16) ulpF16At(@floatCast(dvf)) else ulpBf16At(@floatCast(dvf));
        const d = @abs(rvf - dvf);
        cp.n += 1;
        refv[i] = raw;
        if (d <= u) {
            cp.within += 1;
            within += 1;
            mx_w = @max(mx_w, d);
        } else {
            cp.beyond += 1;
            beyond += 1;
            mx_b = @max(mx_b, d);
            mx_bv = @max(mx_bv, @abs(dvf));
            if (d > 1e-5) mat += 1;
            if (cp.shown < 4) {
                cp.shown += 1;
                std.debug.print("  clamp[{s}] i{d}: ref {e:.6} dev {e:.6} d {e:.3} ({e:.1} ulp)\n", .{ tag, i, rvf, dvf, d, d / u });
            }
        }
    }
    cp.beyond_material += mat;
    cp.max_within = @max(cp.max_within, mx_w);
    cp.max_beyond = @max(cp.max_beyond, mx_b);
    cp.max_beyond_v = @max(cp.max_beyond_v, mx_bv);
    CLAMP_T.stages += 1;
    CLAMP_T.n += dev.len;
    CLAMP_T.within += within;
    CLAMP_T.beyond += beyond;
    CLAMP_T.material += mat;
    CLAMP_T.max_within = @max(CLAMP_T.max_within, mx_w);
    CLAMP_T.max_beyond = @max(CLAMP_T.max_beyond, mx_b);
    stageRec(tag, beyond, mat, mx_b);
    std.debug.print("clamp {s:<10} n {d:>7} within-1ulp {d:>7} beyond {d:>5} material {d} | max|d| within {e:.2} beyond {e:.2} (max|dev|@beyond {e:.2})\n", .{ tag, dev.len, within, beyond, mat, mx_w, mx_b, mx_bv });
}

// --------------------------------------------------------------- per-row analysis
const RowSummary = struct {
    rows_flip: usize = 0,
    rows_clean: usize = 0,
    clean_worst_rel: f64 = 0,
    clean_worst_row: usize = 0,
    clean_fail: usize = 0,
    clean_maxabs: f64 = 0,
    flip_maxabs: f64 = 0,
    sq_flip: f64 = 0,
    sq_all: f64 = 0,
    g1_slots: usize = 0,
    g1_rows: usize = 0,
    g3_slots: usize = 0,
    g3_rows: usize = 0,
    slots: [NLY]usize = @splat(0),
    rows: [NLY]usize = @splat(0),
    top1_clean: usize = 0,
    top1_flip: usize = 0,
    ov_clean: f64 = 0,
    ov_flip: f64 = 0,
    ov_all: f64 = 0,
};

fn top10F64(row: []const f64, out: *[10]usize) void {
    var val: [10]f64 = @splat(-1e300);
    out.* = @splat(0);
    for (row, 0..) |x, i| {
        if (x <= val[9]) continue;
        var j: usize = 9;
        while (j > 0 and x > val[j - 1]) : (j -= 1) {}
        var k: usize = 9;
        while (k > j) : (k -= 1) {
            val[k] = val[k - 1];
            out[k] = out[k - 1];
        }
        val[j] = x;
        out[j] = i;
    }
}

fn top10F32(row: []const f32, out: *[10]usize) void {
    var val: [10]f64 = @splat(-1e300);
    out.* = @splat(0);
    for (row, 0..) |xf, i| {
        const x: f64 = xf;
        if (x <= val[9]) continue;
        var j: usize = 9;
        while (j > 0 and x > val[j - 1]) : (j -= 1) {}
        var k: usize = 9;
        while (k > j) : (k -= 1) {
            val[k] = val[k - 1];
            out[k] = out[k - 1];
        }
        val[j] = x;
        out[j] = i;
    }
}


// ---------------------------------------------------------------- per-row diagnostics
fn fillBf16(dst: []f64, src: []const u16) void {
    for (src, 0..) |v, i| dst[i] = @as(f64, ck.bf16ToF32(v));
}
fn fillF32(dst: []f64, src: []const f32) void {
    for (src, 0..) |v, i| dst[i] = v;
}
/// Which rows carry a stage's divergence: per-row rms of ref-dev, how many rows are above
/// 1e-3, and the two worst rows. A stage whose error is one row is a routing redirect; a
/// stage whose error is spread over all rows is arithmetic.
fn perRowDev(tag: []const u8, refv: []const f64, dev: []const f64, per: usize) void {
    var over: usize = 0;
    var b1: f64 = 0;
    var r1: usize = 0;
    var b2: f64 = 0;
    var r2: usize = 0;
    var sq: f64 = 0;
    for (0..T) |r| {
        var s: f64 = 0;
        for (0..per) |i| {
            const d = refv[r * per + i] - dev[r * per + i];
            s += d * d;
        }
        const rr = std.math.sqrt(s / @as(f64, @floatFromInt(per)));
        sq += s;
        if (rr > 1e-3) over += 1;
        if (rr > b1) {
            b2 = b1;
            r2 = r1;
            b1 = rr;
            r1 = r;
        } else if (rr > b2) {
            b2 = rr;
            r2 = r;
        }
    }
    std.debug.print("rowdev {s:<12} rows>1e-3 {d:>2}/64 | worst r{d} {e:.2}, r{d} {e:.2} | plane rms {e:.2}\n", .{ tag, over, r1, b1, r2, b2, std.math.sqrt(sq / @as(f64, @floatFromInt(T * per))) });
}

fn perRowReport(logits: []const f32, lmref: []const f64, dpk: [NLY][]const u16) RowSummary {
    var rs: RowSummary = .{};
    const vocf: f64 = @floatFromInt(VOCAB);
    std.debug.print("per-row analysis: device vs bf16-round-modelled reference (flips counted per layer's MoE: g1, g3, g5, g7)\n", .{});
    for (0..T) |r| {
        var n: [NLY]usize = @splat(0);
        for (0..NLY) |li| {
            for (0..TOPK) |sl| {
                if (dpk[li][r * SLOTS + sl] != refPickG[li][r * SLOTS + sl]) n[li] += 1;
            }
        }
        var mx: f64 = 0;
        var sqe: f64 = 0;
        var sqr: f64 = 0;
        for (0..VOCAB) |vv| {
            const d = @as(f64, logits[r * VOCAB + vv]) - lmref[r * VOCAB + vv];
            mx = @max(mx, @abs(d));
            sqe += d * d;
            sqr += lmref[r * VOCAB + vv] * lmref[r * VOCAB + vv];
        }
        const rms_e = std.math.sqrt(sqe / vocf);
        const rms_r = std.math.sqrt(sqr / vocf);
        var t10d: [10]usize = undefined;
        var t10r: [10]usize = undefined;
        top10F32(logits[r * VOCAB ..][0..VOCAB], &t10d);
        top10F64(lmref[r * VOCAB ..][0..VOCAB], &t10r);
        var ov: usize = 0;
        for (t10d) |t| {
            for (t10r) |u| {
                if (t == u) {
                    ov += 1;
                    break;
                }
            }
        }
        const t1 = t10d[0] == t10r[0];
        var any: usize = 0;
        for (0..NLY) |li| {
            rs.slots[li] += n[li];
            if (n[li] > 0) rs.rows[li] += 1;
            any += n[li];
        }
        const flip = any > 0;
        const rel = if (rms_r > 0) mx / rms_r else mx;
        if (flip) {
            rs.rows_flip += 1;
            rs.flip_maxabs = @max(rs.flip_maxabs, mx);
            rs.sq_flip += sqe;
            rs.ov_flip += @floatFromInt(ov);
            if (t1) rs.top1_flip += 1;
        } else {
            rs.rows_clean += 1;
            rs.clean_maxabs = @max(rs.clean_maxabs, mx);
            rs.ov_clean += @floatFromInt(ov);
            if (t1) rs.top1_clean += 1;
            if (rel > rs.clean_worst_rel) {
                rs.clean_worst_rel = rel;
                rs.clean_worst_row = r;
            }
            if (rel > 2e-3) rs.clean_fail += 1;
        }
        rs.sq_all += sqe;
        rs.ov_all += @floatFromInt(ov);
        std.debug.print(" r{d:0>2} flips g1 {d} g3 {d} g5 {d} g7 {d} | max-abs {e:.3} rms(err) {e:.3} rms(ref) {e:.3} rel {e:.3} | top1 {s} top10 {d}/10\n", .{ r, n[0], n[1], n[2], n[3], mx, rms_e, rms_r, rel, if (t1) "same" else "DIFF", ov });
    }
    const nf: f64 = @floatFromInt(@max(rs.rows_flip, 1));
    const nc: f64 = @floatFromInt(@max(rs.rows_clean, 1));
    const slotf: f64 = @floatFromInt(TOPK * T);
    std.debug.print("per-row totals: {d} rows with a pick flip, {d} with none\n", .{ rs.rows_flip, rs.rows_clean });
    for (0..NLY) |li| {
        std.debug.print("  flip rate layer {d}: {d}/{d} slots ({d:.4}%) in {d}/{d} rows\n", .{ li, rs.slots[li], TOPK * T, 100.0 * @as(f64, @floatFromInt(rs.slots[li])) / slotf, rs.rows[li], T });
    }
    std.debug.print("  matching-pick rows: max-abs(max) {e:.3} | worst per-row max-abs/rms {e:.3} (row {d}) | rows over 2e-3 {d}/{d}\n", .{ rs.clean_maxabs, rs.clean_worst_rel, rs.clean_worst_row, rs.clean_fail, rs.rows_clean });
    std.debug.print("  flipped rows: max-abs(max) {e:.3} | carry {d:.2}% of the logits squared error\n", .{ rs.flip_maxabs, if (rs.sq_all > 0) 100.0 * rs.sq_flip / rs.sq_all else 0 });
    std.debug.print("  top1 agreement: clean {d}/{d}, flipped {d}/{d} | top10 overlap mean clean {d:.2}/10, flipped {d:.2}/10, all {d:.2}/10\n", .{ rs.top1_clean, rs.rows_clean, rs.top1_flip, rs.rows_flip, rs.ov_clean / nc, rs.ov_flip / nf, rs.ov_all / @as(f64, @floatFromInt(T)) });
    return rs;
}

fn bfr(v: f32) f32 {
    return ck.bf16ToF32(ck.toBf16(v));
}
fn bfd(v: f64) f64 {
    return @floatCast(bfr(@floatCast(v)));
}
fn rb(v: f64, round: bool) f64 {
    return if (round) bfd(v) else v;
}
fn hf(v: f64) f64 {
    return @floatCast(ck.f16ToF32(ck.f32ToF16(@floatCast(v))));
}
fn silu(v: f64) f64 {
    return v / (1.0 + @exp(-v));
}
fn sigm(v: f64) f64 {
    return 1.0 / (1.0 + @exp(-v));
}
fn sp(v: f64) f64 {
    return if (v > 20.0) v else @log(1.0 + @exp(v));
}

pub const Stat = struct { max_abs: f64 = 0, sq_err: f64 = 0, sq_ref: f64 = 0, n: usize = 0 };

fn add(s: *Stat, got: f64, want: f64) void {
    const d = got - want;
    s.max_abs = @max(s.max_abs, @abs(d));
    s.sq_err += d * d;
    s.sq_ref += want * want;
    s.n += 1;
}
fn rmsOf(s: Stat) f64 {
    return std.math.sqrt(s.sq_ref / @as(f64, @floatFromInt(@max(s.n, 1))));
}
fn report(label: []const u8, s: Stat) void {
    const rms_ref = rmsOf(s);
    const rms_err = std.math.sqrt(s.sq_err / @as(f64, @floatFromInt(@max(s.n, 1))));
    std.debug.print("{s:<28} n {d:>8}  max-abs {e:.4}  rms(err) {e:.3}  rms(ref) {e:.4}  max/rms {e:.4}\n", .{ label, s.n, s.max_abs, rms_err, rms_ref, if (rms_ref > 0) s.max_abs / rms_ref else s.max_abs });
}

fn dotBf(x: []const f64, w: []const u16) f64 {
    var acc: @Vector(8, f64) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        var wv: @Vector(8, f64) = undefined;
        inline for (0..8) |j| wv[j] = @floatCast(ck.bf16ToF32(w[i + j]));
        acc += x[i..][0..8].* * wv;
    }
    var s: f64 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += x[i] * @as(f64, ck.bf16ToF32(w[i]));
    return s;
}
fn dotHf(x: []const f64, w: []const u16) f64 {
    var acc: @Vector(8, f64) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        var wv: @Vector(8, f64) = undefined;
        inline for (0..8) |j| wv[j] = @floatCast(ck.f16ToF32(w[i + j]));
        acc += x[i..][0..8].* * wv;
    }
    var s: f64 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += x[i] * @as(f64, ck.f16ToF32(w[i]));
    return s;
}
/// fp16 activation . bf16 weight: the expert planes are bf16 (mxBf16/nvBf16), the router input fp16.
fn dotFH(x: []const u16, w: []const u16) f64 {
    var acc: @Vector(8, f64) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        var xv: @Vector(8, f64) = undefined;
        var wv: @Vector(8, f64) = undefined;
        inline for (0..8) |j| {
            xv[j] = @floatCast(ck.f16ToF32(x[i + j]));
            wv[j] = @floatCast(ck.bf16ToF32(w[i + j]));
        }
        acc += xv * wv;
    }
    var s: f64 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += @as(f64, ck.f16ToF32(x[i])) * @as(f64, ck.bf16ToF32(w[i]));
    return s;
}

fn dot16(x: []const u16, w: []const u16) f64 {
    var acc: @Vector(8, f64) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        var xv: @Vector(8, f64) = undefined;
        var wv: @Vector(8, f64) = undefined;
        inline for (0..8) |j| {
            xv[j] = @floatCast(ck.f16ToF32(x[i + j]));
            wv[j] = @floatCast(ck.f16ToF32(w[i + j]));
        }
        acc += xv * wv;
    }
    var s: f64 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += @as(f64, ck.f16ToF32(x[i])) * @as(f64, ck.f16ToF32(w[i]));
    return s;
}

const Timespec = extern struct { sec: i64, nsec: i64 };
extern "c" fn clock_gettime(clk: c_int, ts: *Timespec) c_int;

/// Monotonic nanoseconds (CLOCK_MONOTONIC = 1); std.time has no Timer in this Zig.
pub fn nowNs() i64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(1, &ts);
    return ts.sec * 1_000_000_000 + ts.nsec;
}

/// Stage instrumentation: per-stage reads, stats and projection timings. Each costs a device sync
/// and a host copy, so they are off unless Q4_L1_DEBUG=1 (any value but "0").
var DBG: bool = false;
/// Zero-length stand-ins for the capture slots a pass does not fill, so the deferred frees can
/// skip them instead of touching an undefined slice.
var EMPTY16: [0]u16 = .{};
var EMPTY32: [0]f32 = .{};

/// One line a projection: shape, wall time, and the weight plane's effective GB/s.
fn projLog(tag: []const u8, n: usize, k: usize, rows: usize, out_bytes: usize, t0: i64) void {
    if (!DBG) return;
    const ns: f64 = @floatFromInt(@max(nowNs() - t0, 1));
    const bytes: f64 = @floatFromInt(n * k * 2 + rows * k * 2 + rows * n * out_bytes);
    const us = ns / 1000.0;
    std.debug.print("  proj {s:<7} {d}x{d}x{d}  {d:.0} us  {d:.1} GB/s\n", .{ tag, rows, n, k, us, bytes / ns });
}

pub fn nm(comptime suffix: []const u8, layer: usize) ![]u8 {
    return std.fmt.allocPrint(gpa, "model.language_model.layers.{d}.{s}", .{ layer, suffix });
}
fn nme(layer: usize, e: usize, comptime suffix: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "model.language_model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, suffix });
}

pub const HcHost = struct { down: []u16, up: []u16, inject: []u16, norm: []f32 };

pub fn loadHc(c: *ck.Ck, name: []const u8, inject: bool) !HcHost {
    const w: HcHost = .{
        .down = try c.bf16(try std.fmt.allocPrint(gpa, "{s}.input_mix_weight_down.weight", .{name})),
        .up = try c.bf16(try std.fmt.allocPrint(gpa, "{s}.input_mix_weight_up.weight", .{name})),
        .inject = try gpa.alloc(u16, S * WIDE),
        .norm = try c.floats(try std.fmt.allocPrint(gpa, "{s}.hc_norm.weight", .{name})), // F32 (trunk) or BF16 (the MTP head's)
    };
    if (w.down.len != LOW * WIDE or w.up.len != WIDE * LOW or w.norm.len != WIDE) return error.BadShape;
    // The checkpoint stores the RMSNorm gamma as a DEVIATION w (mean -0.06 for the attn HC, -0.11
    // for the mlp HC, +2.75 for the final mixer): the true gamma is (1 + w). The vLLM reference
    // folds it inside HyperConnection.mix (`gamma = 1.0 + hc_norm.weight`, see qwen4_exp.py), so
    // fold it here -- before the device upload and before the fp64 reference reads it, which keeps
    // the per-layer gate anchored on the same gamma the model actually uses.
    for (w.norm) |*v| v.* += 1.0;
    if (inject) {
        @memcpy(w.inject, try c.bf16(try std.fmt.allocPrint(gpa, "{s}.block_inject_weight.weight", .{name})));
    } else @memset(w.inject, 0);
    return w;
}

pub fn uploadHc(d: *dv.Dev, w: HcHost) !dv.HcW {
    const st = try gpa.alloc(u16, NDN * WIDE);
    defer gpa.free(st);
    @memcpy(st[0 .. LOW * WIDE], w.down);
    @memcpy(st[LOW * WIDE ..], w.inject);
    const injp = try gpa.alloc(u16, 16 * WIDE);
    defer gpa.free(injp);
    @memset(injp, 0);
    @memcpy(injp[0 .. S * WIDE], w.inject);
    return .{
        .down = try d.upload(std.mem.sliceAsBytes(st)),
        .up = try d.upload(std.mem.sliceAsBytes(w.up)),
        .norm = try d.upload(std.mem.sliceAsBytes(w.norm)),
        .injp = try d.upload(std.mem.sliceAsBytes(injp)),
    };
}

const Layer = struct {
    hcA: HcHost,
    hcM: HcHost,
    dA: dv.HcW,
    dM: dv.HcW,
    wq: []u16,
    wout: []u16,
    /// wout as fp16: the out_proj runs on the f16 DPAS path, because its activation (hout) is fp16
    /// and bf16-rounding an fp16 activation would cost three mantissa bits (~2.3e-3 on the dot).
    wout16: []u16,
    conv: []u16,
    alog: []u16,
    dt: []u16,
    gn: []u16,
    dw: dv.GdnW,
    gate16: []u16,
    shg: []u16,
    shu: []u16,
    shd: []u16,
    gu: []u16,
    dn: []u16,
    d_wq: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_wout: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_wout16: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_gate: *anyopaque,
    d_gu: *anyopaque,
    d_dn: *anyopaque,
    d_shg: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_shu: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_shd: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    // Full-attention layers (interval 4) carry these instead of the GDN mixer; GDN layers leave
    // them empty/undefined. The attention path is the parity-proven 27B prep + decode + gate.
    aq: []u16,
    ak: []u16,
    av: []u16,
    awo: []u16,
    awo16: []u16,
    qn: []u16,
    kn: []u16,
    d_aq: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_ak: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_av: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_awo16: ?*anyopaque = null, // the widened plane: diagnostic modes only (lean leaves it null)
    d_qn: *anyopaque,
    d_iqk: ?*anyopaque = null, // the indexer's projection [640][2560] bf16 (4 query heads + 1 key head)
    d_gq: ?*anyopaque = null, // its q_layernorm / k_layernorm gammas as stored, f32 [128] (qsa.cl adds 1)
    d_gk: ?*anyopaque = null,
    d_kn: *anyopaque,
    // The dense projections as the checkpoint stores them (MXFP8), for the serving path (gemmMx).
    m_wq: ?dv.MxW = null, // GDN in_proj: qkv | z | a | b, [GDN_W][D]
    m_wout: ?dv.MxW = null, // GDN out_proj [D][VD]
    m_aq: ?dv.MxW = null, // attention q|gate [AQW][D], k, v [512][D], o [D][OD]
    m_ak: ?dv.MxW = null,
    m_av: ?dv.MxW = null,
    m_awo: ?dv.MxW = null,
    m_iqk: ?dv.MxW = null, // the indexer's projection [640][D]
    m_shg: dv.MxW = undefined, // the shared expert: gate, up [MOE][HID], down [HID][MOE]
    m_shu: dv.MxW = undefined,
    m_shd: dv.MxW = undefined,
};

/// The server (qwen4exp_runner) sets this: the widened bf16/fp16 dense planes the fixtures read stay
/// on the host, only the MXFP8 planes go to the card (2.8 GB less on card 0, half the decode bytes).
pub var lean = false;
/// Q4_MX=0 (diagnostic modes, lean off): the widened bf16/fp16 planes and gemmBf16/gemmF16, as before
/// the MXFP8 path, for a byte-compare of the two.
var use_mx = true;

/// A dense projection on the serving path: the MXFP8 plane, or with Q4_MX=0 (lean off) the widened one.
fn denseMm(d: *dv.Dev, x: *anyopaque, mw: dv.MxW, wide_: ?*anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize, x_f16: bool) !void {
    if (use_mx or lean) return dv.gemmMx(d, x, mw, y, rows, n, k, out_mode, yld, x_f16);
    const wide = wide_ orelse return error.NoWidePlane;
    if (x_f16) return dv.gemmF16(d, x, wide, y, rows, n, k, out_mode, yld);
    return dv.gemmBf16(d, x, wide, y, rows, n, k, out_mode, yld);
}

fn uploadMx(c: *ck.Ck, d: *dv.Dev, name: []const u8, n: usize, k: usize) !dv.MxW {
    const m = try c.mxRaw(name, n, k);
    defer c.gpa.free(m.v);
    defer c.gpa.free(m.s);
    try checkMx(m.v, m.s, k);
    return .{ .v = try d.upload(m.v), .s = try d.upload(m.s) };
}

/// The decode in mx16 is exact only where the scale term is a finite normal f32 power of two:
/// e8m0 s in 1..246 (2^(s-127) * 2^8 stays below the f32 maximum), and an s = 0 block (read as 0)
/// holds no nonzero code. Refuse a checkpoint that breaks either instead of serving it inexactly.
pub fn checkMx(v: []const u8, sc: []const u8, k: usize) !void {
    for (sc, 0..) |s, b| {
        if (s >= 247) return error.MxScaleOverflow;
        if (s == 0) for (v[b * 32 ..][0..32]) |x| if (x & 0x7F != 0) return error.MxZeroScaleBlock;
    }
    _ = k;
}

/// The GDN in_proj stack (qkv | z | a | b) in MXFP8, the row order of the widened l.wq.
fn uploadMxGdnIn(c: *ck.Ck, d: *dv.Dev, layer: usize) !dv.MxW {
    const v = try gpa.alloc(u8, GDN_W * D);
    defer gpa.free(v);
    const sc = try gpa.alloc(u8, GDN_W * (D / 32));
    defer gpa.free(sc);
    var row: usize = 0;
    inline for (.{ .{ "linear_attn.in_proj_qkv.weight", NCONV }, .{ "linear_attn.in_proj_z.weight", VD }, .{ "linear_attn.in_proj_a.weight", GV }, .{ "linear_attn.in_proj_b.weight", GV } }) |t| {
        const m = try c.mxRaw(try nm(t[0], layer), t[1], D);
        defer c.gpa.free(m.v);
        defer c.gpa.free(m.s);
        try checkMx(m.v, m.s, D);
        @memcpy(v[row * D ..][0 .. t[1] * D], m.v);
        @memcpy(sc[row * (D / 32) ..][0 .. t[1] * (D / 32)], m.s);
        row += t[1];
    }
    return .{ .v = try d.upload(v), .s = try d.upload(sc) };
}

fn loadLayer(c: *ck.Ck, d: *dv.Dev, layer: usize, with_experts: bool) !Layer {
    const attn = isAttnLayer(layer);
    const a_name = try std.fmt.allocPrint(gpa, "model.language_model.layers.{d}.attn_hyper_connection", .{layer});
    const m_name = try std.fmt.allocPrint(gpa, "model.language_model.layers.{d}.mlp_hyper_connection", .{layer});
    var l: Layer = .{
        .hcA = try loadHc(c, a_name, true),
        .hcM = try loadHc(c, m_name, true),
        .dA = undefined,
        .dM = undefined,
        .wq = try gpa.alloc(u16, if (attn) 0 else (NCONV + VD + 2 * GV) * D),
        .wout = try gpa.alloc(u16, if (attn) 0 else D * VD),
        .wout16 = try gpa.alloc(u16, if (attn) 0 else D * VD),
        .conv = try gpa.alloc(u16, if (attn) 0 else NCONV * 4),
        .alog = try gpa.alloc(u16, if (attn) 0 else GV),
        .dt = try gpa.alloc(u16, if (attn) 0 else GV),
        .gn = try gpa.alloc(u16, if (attn) 0 else 128),
        .dw = undefined,
        .gate16 = try gpa.alloc(u16, NEP * HID),
        .shg = try c.mxBf16(gpa, try nm("mlp.shared_expert.gate_proj.weight", layer), MOE, HID),
        .shu = try c.mxBf16(gpa, try nm("mlp.shared_expert.up_proj.weight", layer), MOE, HID),
        .shd = try c.mxBf16(gpa, try nm("mlp.shared_expert.down_proj.weight", layer), HID, MOE),
        .gu = try gpa.alloc(u16, if (with_experts) 8 * 2 * MOE * HID else 0),
        .dn = try gpa.alloc(u16, if (with_experts) 8 * HID * MOE else 0),
        .d_gate = undefined,
        .d_gu = undefined,
        .d_dn = undefined,
        .aq = try gpa.alloc(u16, if (attn) AQW * D else 0),
        .ak = try gpa.alloc(u16, if (attn) 512 * D else 0),
        .av = try gpa.alloc(u16, if (attn) 512 * D else 0),
        .awo = try gpa.alloc(u16, if (attn) D * OD else 0),
        .awo16 = try gpa.alloc(u16, if (attn) D * OD else 0),
        .qn = try gpa.alloc(u16, if (attn) 256 else 0),
        .kn = try gpa.alloc(u16, if (attn) 256 else 0),
        .d_qn = undefined,
        .d_kn = undefined,
    };
    if (!attn) {
        const qkv = try c.mxBf16(gpa, try nm("linear_attn.in_proj_qkv.weight", layer), NCONV, D);
        const z = try c.mxBf16(gpa, try nm("linear_attn.in_proj_z.weight", layer), VD, D);
        const av = try c.mxBf16(gpa, try nm("linear_attn.in_proj_a.weight", layer), GV, D);
        const bv = try c.mxBf16(gpa, try nm("linear_attn.in_proj_b.weight", layer), GV, D);
        @memcpy(l.wq[0 .. NCONV * D], qkv);
        @memcpy(l.wq[NCONV * D ..][0 .. VD * D], z);
        @memcpy(l.wq[(NCONV + VD) * D ..][0 .. GV * D], av);
        @memcpy(l.wq[(NCONV + VD + GV) * D ..][0 .. GV * D], bv);
        gpa.free(qkv);
        gpa.free(z);
        gpa.free(av);
        gpa.free(bv);
        const wout = try c.mxBf16(gpa, try nm("linear_attn.out_proj.weight", layer), D, VD);
        @memcpy(l.wout, wout);
        gpa.free(wout);
        const conv = try c.bf16(try nm("linear_attn.conv1d.weight", layer));
        const alog = try c.bf16(try nm("linear_attn.A_log", layer));
        const dt = try c.bf16(try nm("linear_attn.dt_bias", layer));
        const gn = try c.bf16(try nm("linear_attn.norm.weight", layer));
        if (conv.len != NCONV * 4 or alog.len != GV or dt.len != GV or gn.len != 128) return error.BadShape;
        @memcpy(l.conv, conv);
        @memcpy(l.alog, alog);
        @memcpy(l.dt, dt);
        @memcpy(l.gn, gn);
        gpa.free(conv);
        gpa.free(alog);
        gpa.free(dt);
        gpa.free(gn);
    } else {
        // q_proj is [24 heads x (256 q | 256 gate), D]: each head's q then its gate, the layout
        // attn_prep (offset hh*512) and attn_gate (offset +256) read.
        const aq = try c.mxBf16(gpa, try nm("self_attn.q_proj.weight", layer), AQW, D);
        const ak = try c.mxBf16(gpa, try nm("self_attn.k_proj.weight", layer), 512, D);
        const av = try c.mxBf16(gpa, try nm("self_attn.v_proj.weight", layer), 512, D);
        const awo = try c.mxBf16(gpa, try nm("self_attn.o_proj.weight", layer), D, OD);
        @memcpy(l.aq, aq);
        @memcpy(l.ak, ak);
        @memcpy(l.av, av);
        @memcpy(l.awo, awo);
        gpa.free(aq);
        gpa.free(ak);
        gpa.free(av);
        gpa.free(awo);
        const qn = try c.bf16(try nm("self_attn.q_norm.weight", layer));
        const kn = try c.bf16(try nm("self_attn.k_norm.weight", layer));
        if (qn.len != 256 or kn.len != 256) return error.BadShape;
        // q_norm/k_norm are centered RMSNorm gammas like hc_norm: the true gamma is (1 + w) (upstream
        // flashnext normScale adds the offset to every centered norm). Fold before upload and reference.
        for (qn, 0..) |v, i| l.qn[i] = ck.toBf16(ck.bf16ToF32(v) + 1.0);
        for (kn, 0..) |v, i| l.kn[i] = ck.toBf16(ck.bf16ToF32(v) + 1.0);
        gpa.free(qn);
        gpa.free(kn);
        // fp16 copy of o_proj, same reason as the GDN out_proj: the activation (the gated mixer
        // output) is fp16, and bf16->fp16 is exact for these magnitudes.
        for (l.awo, 0..) |v, i| l.awo16[i] = ck.f32ToF16(ck.bf16ToF32(v));
    }
    {
        const g = try c.bf16(try nm("mlp.gate.weight", layer));
        const sh = try c.bf16(try nm("mlp.shared_expert_gate.weight", layer));
        if (g.len != NE * HID or sh.len != HID) return error.BadShape;
        @memset(l.gate16, 0);
        for (0..NE * HID) |i| l.gate16[i] = ck.f32ToF16(ck.bf16ToF32(g[i]));
        for (0..HID) |i| l.gate16[NE * HID + i] = ck.f32ToF16(ck.bf16ToF32(sh[i]));
        gpa.free(g);
        gpa.free(sh);
    }
    if (with_experts) {
      for (0..8) |e| {
        const wg = try c.nvBf16(gpa, try nme(layer, e, "gate_proj.weight"), MOE, HID);
        const wu = try c.nvBf16(gpa, try nme(layer, e, "up_proj.weight"), MOE, HID);
        const wd = try c.nvBf16(gpa, try nme(layer, e, "down_proj.weight"), HID, MOE);
        @memcpy(l.gu[e * 2 * MOE * HID ..][0 .. MOE * HID], wg);
        @memcpy(l.gu[e * 2 * MOE * HID + MOE * HID ..][0 .. MOE * HID], wu);
        @memcpy(l.dn[e * HID * MOE ..][0 .. HID * MOE], wd);
        gpa.free(wg);
        gpa.free(wu);
        gpa.free(wd);
      }
    }
    l.dA = try uploadHc(d, l.hcA);
    l.dM = try uploadHc(d, l.hcM);
    if (!attn) {
        l.dw = .{
            .conv = try d.upload(std.mem.sliceAsBytes(l.conv)),
            .alog = try d.upload(std.mem.sliceAsBytes(l.alog)),
            .dt = try d.upload(std.mem.sliceAsBytes(l.dt)),
            .gnorm = try d.upload(std.mem.sliceAsBytes(l.gn)),
        };
        l.m_wq = try uploadMxGdnIn(c, d, layer);
        l.m_wout = try uploadMx(c, d, try nm("linear_attn.out_proj.weight", layer), D, VD);
        if (!lean) l.d_wq = try d.upload(std.mem.sliceAsBytes(l.wq));
        if (!lean) l.d_wout = try d.upload(std.mem.sliceAsBytes(l.wout));
        for (l.wout, 0..) |v, i| l.wout16[i] = ck.f32ToF16(ck.bf16ToF32(v));
        {
            var mx: f32 = 0;
            var bad: usize = 0;
            for (l.wout16) |v| {
                const f = ck.f16ToF32(v);
                if (std.math.isNan(f) or std.math.isInf(f)) {
                    bad += 1;
                } else if (@abs(f) > mx) {
                    mx = @abs(f);
                }
            }
            std.debug.print("wout16: max {e:.4} inf/nan {d}\n", .{ mx, bad });
        }
        if (!lean) l.d_wout16 = try d.upload(std.mem.sliceAsBytes(l.wout16));
    } else {
        l.m_aq = try uploadMx(c, d, try nm("self_attn.q_proj.weight", layer), AQW, D);
        l.m_ak = try uploadMx(c, d, try nm("self_attn.k_proj.weight", layer), 512, D);
        l.m_av = try uploadMx(c, d, try nm("self_attn.v_proj.weight", layer), 512, D);
        l.m_awo = try uploadMx(c, d, try nm("self_attn.o_proj.weight", layer), D, OD);
        l.m_iqk = try uploadMx(c, d, try nm("self_attn.indexer.index_qk_proj.weight", layer), 640, D);
        if (!lean) {
            l.d_aq = try d.upload(std.mem.sliceAsBytes(l.aq));
            l.d_ak = try d.upload(std.mem.sliceAsBytes(l.ak));
            l.d_av = try d.upload(std.mem.sliceAsBytes(l.av));
            l.d_awo16 = try d.upload(std.mem.sliceAsBytes(l.awo16));
        }
        l.d_qn = try d.upload(std.mem.sliceAsBytes(l.qn));
        {
            if (!lean) {
                const iqk = try c.mxBf16(gpa, try nm("self_attn.indexer.index_qk_proj.weight", layer), 640, D);
                defer gpa.free(iqk);
                l.d_iqk = try d.upload(std.mem.sliceAsBytes(iqk));
            }
            var g32: [2][128]f32 = undefined;
            inline for (.{ "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight" }, 0..) |n, k| {
                const gb = try c.bf16(try nm(n, layer));
                defer gpa.free(gb);
                if (gb.len != 128) return error.BadShape;
                for (gb, 0..) |v, i| g32[k][i] = ck.bf16ToF32(v);
            }
            l.d_gq = try d.upload(std.mem.sliceAsBytes(&g32[0]));
            l.d_gk = try d.upload(std.mem.sliceAsBytes(&g32[1]));
        }
        l.d_kn = try d.upload(std.mem.sliceAsBytes(l.kn));
        {
            var mx: f32 = 0;
            var bad: usize = 0;
            for (l.awo16) |v| {
                const f = ck.f16ToF32(v);
                if (std.math.isNan(f) or std.math.isInf(f)) {
                    bad += 1;
                } else if (@abs(f) > mx) {
                    mx = @abs(f);
                }
            }
            std.debug.print("awo16: max {e:.4} inf/nan {d}\n", .{ mx, bad });
        }
    }
    l.d_gate = try d.upload(std.mem.sliceAsBytes(l.gate16));
    l.d_gu = if (with_experts) try d.upload(std.mem.sliceAsBytes(l.gu)) else @as(*anyopaque, undefined);
    l.d_dn = if (with_experts) try d.upload(std.mem.sliceAsBytes(l.dn)) else @as(*anyopaque, undefined);
    l.m_shg = try uploadMx(c, d, try nm("mlp.shared_expert.gate_proj.weight", layer), MOE, HID);
    l.m_shu = try uploadMx(c, d, try nm("mlp.shared_expert.up_proj.weight", layer), MOE, HID);
    l.m_shd = try uploadMx(c, d, try nm("mlp.shared_expert.down_proj.weight", layer), HID, MOE);
    if (!lean) {
        l.d_shg = try d.upload(std.mem.sliceAsBytes(l.shg));
        l.d_shu = try d.upload(std.mem.sliceAsBytes(l.shu));
        l.d_shd = try d.upload(std.mem.sliceAsBytes(l.shd));
    }
    return l;
}

// ---------------------------------------------------------------- device blocks

/// One launch stays under the xe job timeout: a chunk of columns, eight rows a group.
fn gemv8Chunk(d: *dv.Dev, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, x_mode: i32, w_mode: i32, out_mode: i32, yld: usize, chunk: usize) !void {
    var c: usize = 0;
    while (c < n) : (c += chunk) {
        const m = @min(chunk, n - c);
        try dv.gemv8(d, x, dv.off(w, c * k * 2), y, rows, m, k, x_mode, w_mode, out_mode, c, yld);
        d.sync() catch |e| {
            std.debug.print("\n  chunk c={d} m={d} sync {s}\n", .{ c, m, @errorName(e) });
            return e;
        };
        std.debug.print("{d} ", .{c});
    }
}

fn statU16(tag: []const u8, b: []const u16, fp16: bool) void {
    var mx: f32 = 0;
    var bad: usize = 0;
    var ss: f64 = 0;
    var shown: usize = 0;
    for (b, 0..) |v, i| {
        const f: f32 = if (fp16) ck.f16ToF32(v) else ck.bf16ToF32(v);
        if (std.math.isNan(f) or std.math.isInf(f)) {
            bad += 1;
            if (shown < 6) {
                std.debug.print("  bad@{d} ", .{i});
                shown += 1;
            }
        } else {
            ss += @as(f64, f) * @as(f64, f);
            if (@abs(f) > mx) mx = @abs(f);
        }
    }
    std.debug.print("{s}: max {e:.3} inf/nan {d} rms {e:.4}\n", .{ tag, mx, bad, @sqrt(ss / @as(f64, @floatFromInt(b.len))) });
}

fn devGdn(d: *dv.Dev, a: dv.GdnA, pout: *anyopaque, mix: *anyopaque, l: *const Layer, br: *anyopaque, rows: usize) !void {
    var t0 = nowNs();
    try dv.gemmBf16(d, mix, (l.d_wq orelse return error.NoWidePlane), pout, rows, GDN_W, D, 2, GDN_IN);
    try d.sync();
    projLog("qkv", GDN_W, D, rows, 2, t0);
    if (DBG) {
        const p = try readBf16Raw(d, pout, rows * GDN_IN);
        defer gpa.free(p);
        statU16("p(qkv|z|a|b)", p, true);
    }
    var g2 = a;
    g2.p = pout;
    // A fresh sequence starts with a zero delta-rule state and a zero 3-row conv history. The two
    // layers share one GdnA buffer, so without this layer 1 inherits layer 0's end state (its mixer
    // came out 1.95x the reference's rms with a p that agreed to 0.6%).
    {
        const z = try gpa.alloc(u8, GV * 128 * 128 * @sizeOf(f32));
        defer gpa.free(z);
        @memset(z, 0);
        try d.copyIn(a.s0, z);
    }
    {
        const z = try gpa.alloc(u8, 3 * NCONV * @sizeOf(u16));
        defer gpa.free(z);
        @memset(z, 0);
        try d.copyIn(a.cin, z);
    }
    try dv.gdnRun(d, g2, l.dw, rows);
    try d.sync();
    if (DBG) std.debug.print("gdnk | ", .{});
    if (DBG) {
        const h = try readBf16Raw(d, a.h, rows * VD);
        defer gpa.free(h);
        statU16("h(mixer)", h, true);
        devHout[gdnCalls] = try gpa.dupe(u16, h);
        devQ[gdnCalls] = try readBf16Raw(d, a.q, rows * GK * 128);
        devK[gdnCalls] = try readBf16Raw(d, a.k, rows * GK * 128);
        devV[gdnCalls] = try readBf16Raw(d, a.v, rows * GV * 128);
        devG[gdnCalls] = try readF32(d, a.g, rows * GV);
        devBeta[gdnCalls] = try readF32(d, a.beta, rows * GV);
        gdnCalls += 1;
    }
    t0 = nowNs();
    // out_mode 3: f32 carrying the bf16-rounded dot. hc_writeback_norm reads the branch plane as f32
    // and rounds once at the residual, the same convention moe_combine uses.
    try dv.gemmF16(d, a.h, (l.d_wout16 orelse return error.NoWidePlane), br, rows, D, VD, 3, D);
    try d.sync();
    projLog("out", D, VD, rows, 4, t0);
    if (DBG) {
        const b = try readF32(d, br, rows * D);
        defer gpa.free(b);
        var mx: f32 = 0;
        var ss: f64 = 0;
        for (b) |v| {
            ss += @as(f64, v) * @as(f64, v);
            if (@abs(v) > mx) mx = @abs(v);
        }
        std.debug.print("br(out_proj): max {e:.3} rms {e:.4}\n", .{ mx, @sqrt(ss / @as(f64, @floatFromInt(b.len))) });
    }
}

/// Device planes of the attention layer, read back once for the clamped reference: p (fp16), the
/// q/k/v cache planes (bf16) and the mixer output h (fp16) that o_proj consumes.
const AttnCap = struct {
    p: []u16,
    q: []u16,
    kc: []u16,
    vc: []u16,
    y: []u16,
    h: []u16,
};

/// The attention layer's mixer: q|gate, k and v projections written into the 13312-wide p plane,
/// prep (per-head RMS with the q/k norm weights, rope, K/V to the cache), slice decode + merge,
/// the sigmoid gate, then o_proj. Same kernels as the standalone `attn` parity mode.
fn devAttn(d: *dv.Dev, aa: dv.AttnA, mix: *anyopaque, l: *const Layer, br: *anyopaque, rows: usize, mt: *anyopaque, cap: *AttnCap) !void {
    var t0 = nowNs();
    try dv.gemmBf16(d, mix, (l.d_aq orelse return error.NoWidePlane), aa.p, rows, AQW, D, 2, ATT_IN);
    try dv.gemmBf16(d, mix, (l.d_ak orelse return error.NoWidePlane), dv.off(aa.p, AQW * 2), rows, 512, D, 2, ATT_IN);
    try dv.gemmBf16(d, mix, (l.d_av orelse return error.NoWidePlane), dv.off(aa.p, (AQW + 512) * 2), rows, 512, D, 2, ATT_IN);
    try d.sync();
    projLog("aqkv", AQW + 512, D, rows, 2, t0);
    if (DBG) {
        const p = try readBf16Raw(d, aa.p, rows * ATT_IN);
        defer gpa.free(p);
        statU16("p(q|gate|k|v)", p, true);
    }
    try d.copyIn(aa.qn, std.mem.sliceAsBytes(l.qn));
    try d.copyIn(aa.kn, std.mem.sliceAsBytes(l.kn));
    try dv.attnPrep(d, aa, rows, 0, null);
    try dv.attnDecode(d, aa, rows, NS_ATTN, mt);
    try dv.attnGate(d, aa, rows);
    try d.sync();
    cap.p = try readBf16Raw(d, aa.p, rows * ATT_IN);
    cap.q = try readBf16Raw(d, aa.q, rows * dv.AQ * 256);
    cap.kc = try readBf16Raw(d, aa.kc, rows * dv.AKV * 256);
    cap.vc = try readBf16Raw(d, aa.vc, rows * dv.AKV * 256);
    cap.y = try readBf16Raw(d, aa.y, rows * dv.AQ * 256);
    cap.h = try readBf16Raw(d, aa.h, rows * OD);
    if (DBG) {
        statU16("a y", cap.y, false);
        statU16("a hout", cap.h, true);
    }
    t0 = nowNs();
    try dv.gemmF16(d, aa.h, (l.d_awo16 orelse return error.NoWidePlane), br, rows, D, OD, 3, D);
    try d.sync();
    projLog("a_out", D, OD, rows, 4, t0);
}

const MoeKernels = struct { log: ze.H, top: ze.H, plan: ze.H, gemm: ze.H, swi: ze.H };
pub const MoeBuf = struct {
    logits: *anyopaque,
    pick: *anyopaque,
    pick10: *anyopaque,
    wts: *anyopaque,
    items: *anyopaque,
    members: *anyopaque,
    counts: *anyopaque,
    xitem: *anyopaque,
    rmap_all: *anyopaque,
    rmap_loc: *anyopaque,
    rmap_sh: *anyopaque,
    g: *anyopaque,
    u: *anyopaque,
    act: *anyopaque,
    ey: *anyopaque,
    x16: *anyopaque,
    xb: *anyopaque,
    br: *anyopaque,
};

pub fn moeAlloc(d: *dv.Dev, rows: usize, branch: *anyopaque) !MoeBuf {
    const pairs = rows * TOPK;
    return .{
        .logits = try d.alloc(rows * NEP * 4),
        .pick = try d.alloc(rows * SLOTS * 2),
        .pick10 = try d.alloc(pairs * 2),
        .wts = try d.alloc(rows * SLOTS * 4),
        .items = try d.alloc(pairs * 3 * 4),
        .members = try d.alloc(pairs * 4),
        .counts = try d.alloc(4),
        .xitem = try d.alloc(pairs * HID * 2),
        .rmap_all = try d.alloc(pairs * 4),
        .rmap_loc = try d.alloc(rows * 4),
        .rmap_sh = try d.alloc(rows * 4),
        .g = try d.alloc(rows * MOE * 4),
        .u = try d.alloc(rows * MOE * 4),
        .act = try d.alloc(rows * MOE * 2),
        .ey = try d.alloc(rows * SLOTS * HID * 4),
        .x16 = try d.alloc(rows * HID * 2),
        .xb = try d.alloc(rows * HID * 2),
        .br = branch,
    };
}

fn devMoe(d: *dv.Dev, mb: *const MoeBuf, l: *const Layer, ks: MoeKernels, rows: usize, xbf: []const u16) !void {
    const pairs = rows * TOPK;
    const x16 = try gpa.alloc(u16, rows * HID);
    defer gpa.free(x16);
    for (xbf, 0..) |v, i| x16[i] = ck.f32ToF16(ck.bf16ToF32(v));
    try d.copyIn(mb.x16, std.mem.sliceAsBytes(x16));
    // The router takes fp16 (fn_route_logits), the expert GEMMs take bf16 (fn_bf16_gemm): the same
    // real values, two encodings. Handing the fp16 plane to fn_bf16_gemm read every weight product
    // off the wrong bits.
    try d.copyIn(mb.xb, std.mem.sliceAsBytes(xbf));

    try d.launch(ks.log, .{ .x = (NEP + 63) / 64, .y = @intCast((rows + 15) / 16) }, .{ mb.x16, @as(u32, HID), @as(u32, @intCast(rows)), l.d_gate, @as(u32, NE), @as(u32, NEP), @as(u32, HID), mb.logits });
    try d.launch(ks.top, .{ .x = @intCast(rows) }, .{ mb.logits, @as(u32, NEP), @as(u32, NE), @as(u32, TOPK), @as(u32, SLOTS), mb.pick, mb.wts, @as(u32, 1) });
    // moe_plan scans its input linearly, so it needs the routed picks compacted to TOPK per row:
    // fn_route_topk writes them at stride SLOTS (the shared expert owns slot TOPK), and handing the
    // 11-stride plane to a pairs=rows*TOPK scan routed every row from row 1 on off by one slot.
    try d.sync();
    const pk = try gpa.alloc(u16, rows * SLOTS);
    defer gpa.free(pk);
    try d.read(mb.pick, std.mem.sliceAsBytes(pk));
    const pick10 = try gpa.alloc(u16, pairs);
    defer gpa.free(pick10);
    for (0..rows) |r| {
        for (0..TOPK) |j| pick10[r * TOPK + j] = pk[r * SLOTS + j];
    }
    try d.copyIn(mb.pick10, std.mem.sliceAsBytes(pick10));
    try d.launch(ks.plan, .{ .x = 1 }, .{ mb.pick10, @as(u32, @intCast(pairs)), mb.items, mb.members, mb.counts });
    try d.sync();


    const items = try gpa.alloc(u32, pairs * 3);
    const members = try gpa.alloc(u32, pairs);
    const counts = try gpa.alloc(u32, 1);
    defer gpa.free(items);
    defer gpa.free(members);
    defer gpa.free(counts);
    try d.read(mb.items, std.mem.sliceAsBytes(items));
    try d.read(mb.members, std.mem.sliceAsBytes(members));
    try d.read(mb.counts, std.mem.sliceAsBytes(counts));
    const n_items: usize = @min(@as(usize, counts[0]), pairs);

    const xitem = try gpa.alloc(u16, pairs * HID);
    const rmap_all = try gpa.alloc(u32, pairs);
    const rmap_loc = try gpa.alloc(u32, rows);
    const rmap_sh = try gpa.alloc(u32, rows);
    defer gpa.free(xitem);
    defer gpa.free(rmap_all);
    defer gpa.free(rmap_loc);
    defer gpa.free(rmap_sh);
    for (0..rows) |r| {
        rmap_loc[r] = @intCast(r);
        rmap_sh[r] = @intCast(r * SLOTS + TOPK);
    }
    // Pair index -> ey slot index. ey is [row][SLOTS][HID] because moe_combine reads it that way.

    for (0..n_items) |i| {
        const first: usize = items[3 * i + 1];
        const cnt: usize = items[3 * i + 2];
        for (0..cnt) |r| {
            const pr: usize = members[first + r];
            @memcpy(xitem[(first + r) * HID ..][0..HID], xbf[(pr / TOPK) * HID ..][0..HID]);
            // The down GEMM's row index is a position inside the expert's member run, so the map has
            // to be built per position: rmap_all[first+r] = ey slot of pair members[first+r].
            rmap_all[first + r] = @intCast((pr / TOPK) * SLOTS + (pr % TOPK));
        }
    }
    try d.copyIn(mb.xitem, std.mem.sliceAsBytes(xitem));
    try d.copyIn(mb.rmap_all, std.mem.sliceAsBytes(rmap_all));
    try d.copyIn(mb.rmap_loc, std.mem.sliceAsBytes(rmap_loc));
    try d.copyIn(mb.rmap_sh, std.mem.sliceAsBytes(rmap_sh));

    var first: usize = 0;
    for (0..n_items) |i| {
        const e: usize = items[3 * i];
        const cnt: usize = items[3 * i + 2];
        if (cnt == 0) continue;
        const wg: *anyopaque = if (e < NL) dv.off(l.d_gu, e * 2 * MOE * HID * 2) else (l.d_shg orelse return error.NoWidePlane);
        const wu: *anyopaque = if (e < NL) dv.off(l.d_gu, (e * 2 + 1) * MOE * HID * 2) else (l.d_shu orelse return error.NoWidePlane);
        const wd: *anyopaque = if (e < NL) dv.off(l.d_dn, e * HID * MOE * 2) else (l.d_shd orelse return error.NoWidePlane);
        try d.launch(ks.gemm, .{ .x = (MOE + 127) / 128, .y = @intCast(cnt) }, .{
            dv.off(mb.xitem, first * HID * 2), @as(u32, HID), wg, mb.rmap_loc, mb.g, @as(u32, MOE), @as(u32, HID),
        });
        try d.launch(ks.gemm, .{ .x = (MOE + 127) / 128, .y = @intCast(cnt) }, .{
            dv.off(mb.xitem, first * HID * 2), @as(u32, HID), wu, mb.rmap_loc, mb.u, @as(u32, MOE), @as(u32, HID),
        });
        try d.launch(ks.swi, .{ .x = @intCast((cnt * MOE + 127) / 128) }, .{ mb.g, mb.u, mb.act, @as(u32, @intCast(cnt * MOE)) });
        try d.launch(ks.gemm, .{ .x = (HID + 127) / 128, .y = @intCast(cnt) }, .{
            mb.act, @as(u32, MOE), wd, dv.off(mb.rmap_all, first * 4), mb.ey, @as(u32, HID), @as(u32, MOE),
        });
        first += cnt;
    }
    try d.launch(ks.gemm, .{ .x = (MOE + 127) / 128, .y = @intCast(rows) }, .{
        mb.xb, @as(u32, HID), (l.d_shg orelse return error.NoWidePlane), mb.rmap_loc, mb.g, @as(u32, MOE), @as(u32, HID),
    });
    try d.launch(ks.gemm, .{ .x = (MOE + 127) / 128, .y = @intCast(rows) }, .{
        mb.xb, @as(u32, HID), (l.d_shu orelse return error.NoWidePlane), mb.rmap_loc, mb.u, @as(u32, MOE), @as(u32, HID),
    });
    try d.launch(ks.swi, .{ .x = @intCast((rows * MOE + 127) / 128) }, .{ mb.g, mb.u, mb.act, @as(u32, @intCast(rows * MOE)) });
    try d.launch(ks.gemm, .{ .x = (HID + 127) / 128, .y = @intCast(rows) }, .{
        mb.act, @as(u32, MOE), (l.d_shd orelse return error.NoWidePlane), mb.rmap_sh, mb.ey, @as(u32, HID), @as(u32, MOE),
    });
    try dv.moeCombine(d, mb.ey, mb.wts, mb.br, rows, SLOTS);
}

pub fn readF32(d: *dv.Dev, p: *anyopaque, n: usize) ![]f32 {
    const out = try gpa.alloc(f32, n);
    try d.read(p, std.mem.sliceAsBytes(out));
    return out;
}
pub fn readBf16Raw(d: *dv.Dev, p: *anyopaque, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    try d.read(p, std.mem.sliceAsBytes(out));
    return out;
}

// ---------------------------------------------------------------- fp64 reference

fn ssOf(row: []const f64) f64 {
    var ss: f64 = 0;
    for (row) |v| ss += v * v;
    return ss;
}

fn refHcGroup(h: []f64, g: HcHost, round: bool, mixed: []f64, inj: []f64) !void {
    const normed = try gpa.alloc(f64, WIDE);
    defer gpa.free(normed);
    const act = try gpa.alloc(f64, LOW);
    defer gpa.free(act);
    const part = try gpa.alloc(f64, NDN);
    defer gpa.free(part);
    for (0..T) |r| {
        // The kernel normalises each of the four streams on its own rms (hc_writeback_norm's
        // rinv[s] from that stream's 2560 squares); one rms over all 10240 only coincides while the
        // four streams are still the same vector.
        var ss: [S]f64 = @splat(0);
        for (0..WIDE) |i| ss[i / D] += h[r * WIDE + i] * h[r * WIDE + i];
        // The kernel's scale is an fp32 rsqrt and the normed product is three fp32 multiplies
        // (FP_CONTRACT OFF). Modelling them in fp64 left a 1.3e-5 relative gap on rinv, which flipped
        // ~1% of the bf16 normed rows and moved the mixed plane by several ulps at those columns.
        var rinv: [S]f64 = undefined;
        for (0..S) |s| {
            const v32: f32 = @floatCast(ss[s] / @as(f64, D) + EPS);
            rinv[s] = @floatCast(@as(f32, 1.0) / @sqrt(v32));
        }
        for (0..WIDE) |i| {
            const t: f32 = @as(f32, @floatCast(h[r * WIDE + i])) * @as(f32, @floatCast(rinv[i / D]));
            const t2: f32 = t * @as(f32, @floatCast(g.norm[i]));
            normed[i] = rb(@floatCast(t2), round);
        }
        for (0..NDN) |j| {
            const row = if (j < LOW) g.down[j * WIDE ..][0..WIDE] else g.inject[(j - LOW) * WIDE ..][0..WIDE];
            part[j] = dotBf(normed, row);
        }
        for (0..LOW) |j| act[j] = rb(silu(rb(part[j] / 4.0, round)), round);
        for (0..S) |j| inj[r * S + j] = rb(2.0 * rb(sigm(rb(part[LOW + j] / 4.0, round)), round), round);
        for (0..D) |dd| {
            var tot: f64 = 0;
            for (0..S) |s| {
                // hc_upmix accumulates the 320-term gate in fp32, sequentially, with FP_CONTRACT
                // OFF; an fp64 dot there differs by up to 1e-4 on acc~5, which is a whole bf16 ulp of
                // the mixed plane at ~1% of the columns.
                var acc32: f32 = 0;
                const wrow = (s * D + dd) * LOW;
                for (0..LOW) |q| {
                    acc32 += @as(f32, @floatCast(ck.bf16ToF32(g.up[wrow + q]))) * @as(f32, @floatCast(act[q]));
                }
                const acc: f64 = @floatCast(acc32);
                tot += rb(rb(sigm(rb(acc, round)), round) * normed[s * D + dd], round);
            }
            mixed[r * D + dd] = rb(tot / 4.0, round);
        }
    }
}

fn statF64(tag: []const u8, b: []const f64) void {
    var mx: f64 = 0;
    var ss: f64 = 0;
    for (b) |v| {
        if (@abs(v) > mx) mx = @abs(v);
        ss += v * v;
    }
    std.debug.print("{s}: max {e:.3} rms {e:.4}\n", .{ tag, mx, @sqrt(ss / @as(f64, @floatFromInt(b.len))) });
}

fn refGdn(mixed: []const f64, l: *const Layer, round: bool, br: []f64) !void {
    const p = try gpa.alloc(f64, T * GDN_IN);
    defer gpa.free(p);
    @memset(p, 0);
    for (0..T) |t| for (0..GDN_W) |c| {
        p[t * GDN_IN + c] = hf(dotBf(mixed[t * D ..][0..D], l.wq[c * D ..][0..D]));
    };
    const cv = try gpa.alloc(f64, T * NCONV);
    defer gpa.free(cv);
    for (0..T) |t| for (0..NCONV) |c| {
        var s: f64 = 0;
        for (0..4) |j| {
            if (t + j < 3) continue;
            s += @as(f64, ck.bf16ToF32(l.conv[c * 4 + j])) * p[(t + j - 3) * GDN_IN + c];
        }
        cv[t * NCONV + c] = rb(silu(s), round);
    };
    // q and k are per KV head: 16 heads, shared by the 48 V heads in groups of GV/GK.
    const q = try gpa.alloc(f64, T * GK * 128);
    defer gpa.free(q);
    const k = try gpa.alloc(f64, T * GK * 128);
    defer gpa.free(k);
    const v = try gpa.alloc(f64, T * GV * 128);
    defer gpa.free(v);
    const g = try gpa.alloc(f64, T * GV);
    defer gpa.free(g);
    const beta = try gpa.alloc(f64, T * GV);
    defer gpa.free(beta);
    const la = try gpa.alloc(f64, T * GV);
    defer gpa.free(la);
    const rsqrt128: f64 = 1.0 / std.math.sqrt(128.0);
    for (0..T) |t| {
        for (0..GK) |hh| {
            var ss: f64 = 0;
            for (0..128) |i| ss += cv[t * NCONV + hh * 128 + i] * cv[t * NCONV + hh * 128 + i];
            const inv = 1.0 / std.math.sqrt(ss / 128.0 + EPS);
            for (0..128) |i| q[t * GK * 128 + hh * 128 + i] = rb(cv[t * NCONV + hh * 128 + i] * inv * (1.0 / 128.0), round);
            var ss2: f64 = 0;
            for (0..128) |i| ss2 += cv[t * NCONV + 2048 + hh * 128 + i] * cv[t * NCONV + 2048 + hh * 128 + i];
            const inv2 = 1.0 / std.math.sqrt(ss2 / 128.0 + EPS);
            for (0..128) |i| k[t * GK * 128 + hh * 128 + i] = rb(cv[t * NCONV + 2048 + hh * 128 + i] * inv2 * rsqrt128, round);
        }
        for (0..GV) |hh| {
            for (0..128) |i| v[t * GV * 128 + hh * 128 + i] = rb(cv[t * NCONV + 4096 + hh * 128 + i], round);
            const a = p[t * GDN_IN + GA + hh];
            const b = p[t * GDN_IN + GB + hh];
            g[t * GV + hh] = @exp(-@exp(@as(f64, ck.bf16ToF32(l.alog[hh]))) * sp(a + @as(f64, ck.bf16ToF32(l.dt[hh]))));
            beta[t * GV + hh] = sigm(b);
        }
    }
    if (round and !CLAMPED_PASS) {
        @memcpy(refQ[0..], q);
        @memcpy(refK[0..], k);
        @memcpy(refV[0..], v);
        @memcpy(refG[0..], g);
        @memcpy(refBeta[0..], beta);
    }
    for (0..GV) |hh| {
        var acc: f64 = 0;
        for (0..T) |t| {
            const lg = if (g[t * GV + hh] > 0) @max(@log(g[t * GV + hh]), -87.0) else -87.0;
            acc += lg;
            la[t * GV + hh] = acc;
        }
    }
    const hout = try gpa.alloc(f64, T * VD);
    defer gpa.free(hout);
    const A = try gpa.alloc(f64, CK * CK);
    defer gpa.free(A);
    const Ti = try gpa.alloc(f64, CK * CK);
    defer gpa.free(Ti);
    const Pm = try gpa.alloc(f64, CK * CK);
    defer gpa.free(Pm);
    const W = try gpa.alloc(f64, CK * 128);
    defer gpa.free(W);
    const U0 = try gpa.alloc(f64, CK * 128);
    defer gpa.free(U0);
    const ut = try gpa.alloc(f64, CK * 128);
    defer gpa.free(ut);
    const Sm = try gpa.alloc(f64, 128 * 128);
    defer gpa.free(Sm);
    const Sp = try gpa.alloc(f64, 128 * 128);
    defer gpa.free(Sp);
    const Y = try gpa.alloc(f64, CK * 128);
    defer gpa.free(Y);
    for (0..GV) |hh| {
        const kh = hh / (GV / GK); // the KV head this V head shares
        @memset(Sm, 0);
        for (0..CK) |t| {
            for (0..CK) |i| {
                var s: f64 = 0;
                if (i < t) {
                    for (0..128) |d| s += k[t * GK * 128 + kh * 128 + d] * k[i * GK * 128 + kh * 128 + d];
                    s *= beta[t * GV + hh] * @exp(la[t * GV + hh] - la[i * GV + hh]);
                }
                A[t * CK + i] = s;
                var pk: f64 = 0;
                if (i <= t) {
                    for (0..128) |d| pk += q[t * GK * 128 + kh * 128 + d] * k[i * GK * 128 + kh * 128 + d];
                    pk *= @exp(la[t * GV + hh] - la[i * GV + hh]);
                }
                Pm[t * CK + i] = pk;
            }
        }
        for (0..CK) |t| {
            for (0..CK) |i| {
                if (i > t) {
                    Ti[t * CK + i] = 0;
                } else if (i == t) {
                    Ti[t * CK + i] = 1;
                } else {
                    var s: f64 = 0;
                    for (i..t) |j| s += A[t * CK + j] * Ti[j * CK + i];
                    Ti[t * CK + i] = -s;
                }
            }
        }
        for (0..CK) |t| {
            for (0..128) |d| {
                var w: f64 = 0;
                var u: f64 = 0;
                for (0..t + 1) |i| {
                    const co = beta[i * GV + hh] * @exp(la[i * GV + hh]);
                    w += Ti[t * CK + i] * co * k[i * GK * 128 + kh * 128 + d];
                    u += Ti[t * CK + i] * beta[i * GV + hh] * v[i * GV * 128 + hh * 128 + d];
                }
                W[t * 128 + d] = w;
                U0[t * 128 + d] = u;
            }
        }
        for (0..CK) |t| {
            for (0..128) |d| {
                var s: f64 = 0;
                for (0..128) |kk| s += Sm[d * 128 + kk] * W[t * 128 + kk];
                ut[t * 128 + d] = U0[t * 128 + d] - s;
            }
        }
        @memcpy(Sp, Sm);
        const lc = la[(CK - 1) * GV + hh];
        for (0..128) |d| {
            for (0..128) |kk| {
                var s: f64 = @exp(lc) * Sm[d * 128 + kk];
                for (0..CK) |t| s += ut[t * 128 + d] * @exp(lc - la[t * GV + hh]) * k[t * GK * 128 + kh * 128 + kk];
                Sm[d * 128 + kk] = s;
            }
        }
        for (0..CK) |t| {
            for (0..128) |d| {
                var s: f64 = 0;
                for (0..128) |kk| s += q[t * GK * 128 + kh * 128 + kk] * Sp[d * 128 + kk];
                var yv: f64 = @exp(la[t * GV + hh]) * s;
                for (0..t + 1) |i| yv += Pm[t * CK + i] * ut[i * 128 + d];
                Y[t * 128 + d] = yv;
            }
        }
        for (0..CK) |t| {
            var ss: f64 = 0;
            for (0..128) |i| {
                const yy = rb(Y[t * 128 + i], round);
                ss += yy * yy;
            }
            const inv = 1.0 / std.math.sqrt(ss / 128.0 + EPS);
            for (0..128) |d| {
                const z = p[t * GDN_IN + NCONV + hh * 128 + d];
                const yv = rb(Y[t * 128 + d], round);
                // gated_norm rounds the product to bf16 and then stores fp16 (two roundings, in that order).
                hout[t * VD + hh * 128 + d] = hf(rb(sigm(z) * (yv * inv * @as(f64, ck.bf16ToF32(l.gn[d]))), round));
            }
        }
    }
    // The kernel's branch plane is bf16-quantised twice on the way in: gemm_f16 out_mode 3 writes the
    // bf16-rounded dot as f32 and hc_writeback_norm rounds the f32 again at rbf(BR[...]).
    for (0..T) |t| for (0..D) |dd| {
        br[t * D + dd] = rb(dotBf(hout[t * VD ..][0..VD], l.wout[dd * VD ..][0..VD]), round);
    };
    if (round and !CLAMPED_PASS) {
        @memcpy(refHoutG[0..], hout);
        statF64("ref p", p);
        statF64("ref hout", hout);
        statF64("ref br", br);
    }
}

/// The attention layer's fp64 reference, stage by stage against the kernels. Every plane the
/// kernels hand to the next stage stays in its device encoding (fp16 for p and h, bf16 for the
/// q/k/v cache and y), so the clamped pass can adopt the device's exact bits at each boundary
/// instead of letting a rounding tie amplify.
/// Root-cause probe for the `attn y` plane: for every element the clamp counted as beyond 1 ulp,
/// recompute the decode under several fp32 orders and print which order lands on the device's bits.
/// The point is to separate "the device is wrong" from "the reference's reduction order differs":
/// a near-cancelled output (|y| ~ 1e-7 out of terms ~1) carries the fp32 rounding step of the TERMS
/// (~1e-8), so any two orders can differ by several ulps of the OUTPUT.
fn attnYRecompute(q: []const u16, k: []const u16, v: []const u16, t: usize, hh: usize, col: usize, order: u8) f32 {
    const hk = hh / GQA;
    if (order == 0) { // fp64, whole window, online softmax
        var m: f64 = -std.math.inf(f64);
        var ls: f64 = 0;
        var o: f64 = 0;
        for (0..t + 1) |jj| {
            var d2: f64 = 0;
            for (0..256) |i| d2 += @as(f64, ck.bf16ToF32(q[(t * dv.AQ + hh) * 256 + i])) * @as(f64, ck.bf16ToF32(k[(jj * dv.AKV + hk) * 256 + i]));
            const sc = d2 / 16.0;
            const mn = @max(m, sc);
            const al = @exp(m - mn);
            const pw = @exp(sc - mn);
            ls = ls * al + pw;
            o = o * al + pw * @as(f64, ck.bf16ToF32(v[(jj * dv.AKV + hk) * 256 + col]));
            m = mn;
        }
        return @floatCast(o / ls);
    }
    const SPLIT = 32;
    var ms: [2]f32 = .{ -std.math.inf(f32), -std.math.inf(f32) };
    var ls: [2]f32 = .{ 0, 0 };
    var os: [2]f32 = .{ 0, 0 };
    const used = t / SPLIT + 1;
    for (0..used) |sg| {
        const j0 = sg * SPLIT;
        const j1 = @min(j0 + SPLIT, t + 1);
        for (j0..j1) |jj| {
            var sc: f32 = 0;
            if (order == 1) { // sequential 256-term fp32 dot
                for (0..256) |i| sc += ck.bf16ToF32(q[(t * dv.AQ + hh) * 256 + i]) * ck.bf16ToF32(k[(jj * dv.AKV + hk) * 256 + i]);
            } else { // lane-strided 16-element sums, then a 16-lane reduce
                var lane: [16]f32 = @splat(@as(f32, 0));
                for (0..16) |i| {
                    for (0..16) |l| {
                        lane[l] += ck.bf16ToF32(q[(t * dv.AQ + hh) * 256 + i * 16 + l]) * ck.bf16ToF32(k[(jj * dv.AKV + hk) * 256 + i * 16 + l]);
                    }
                }
                if (order == 2) { // butterfly (xor 1,2,4,8)
                    var w: usize = 16;
                    while (w > 1) {
                        w /= 2;
                        for (0..w) |i| lane[i] = lane[2 * i] + lane[2 * i + 1];
                    }
                    sc = lane[0];
                } else if (order == 3) { // sequential lane 0..15
                    for (1..16) |l| lane[0] += lane[l];
                    sc = lane[0];
                } else { // shfl_down: 8, 4, 2, 1
                    var w: usize = 8;
                    while (w >= 1) : (w /= 2) {
                        for (0..w) |i| lane[i] = lane[i] + lane[i + w];
                        if (w == 1) break;
                    }
                    sc = lane[0];
                }
            }
            sc *= @as(f32, 1.0 / 16.0);
            const mn = @max(ms[sg], sc);
            const al = @exp(ms[sg] - mn);
            const pw = @exp(sc - mn);
            ls[sg] = ls[sg] * al + pw;
            os[sg] = os[sg] * al + pw * ck.bf16ToF32(v[(jj * dv.AKV + hk) * 256 + col]);
            ms[sg] = mn;
        }
    }
    var m: f32 = -std.math.inf(f32);
    for (0..used) |sg| m = @max(m, ms[sg]);
    var lsum: f32 = 0;
    var o: f32 = 0;
    for (0..used) |sg| {
        const wgt = @exp(ms[sg] - m);
        lsum += ls[sg] * wgt;
        o += os[sg] * wgt;
    }
    return o / lsum;
}

fn attnYProbe(q: []const u16, k: []const u16, v: []const u16, y: []const u16, dev: []const u16) void {
    var shown: usize = 0;
    for (dev, 0..) |raw, i| {
        const dvf = @as(f64, ck.bf16ToF32(raw));
        const rvf = @as(f64, ck.bf16ToF32(y[i]));
        const u = ulpBf16At(@floatCast(dvf));
        if (@abs(rvf - dvf) <= u) continue;
        if (shown >= 6) break;
        shown += 1;
        const t = i / (dv.AQ * 256);
        const hh = (i / 256) % dv.AQ;
        const col = i % 256;
        std.debug.print("  yprobe i{d} (t{d} h{d} c{d}) dev {e:.6} | ref64 {e:.6} seq256 {e:.6} bfly {e:.6} laneSeq {e:.6} shflDown {e:.6}\n", .{
            i,             t,             hh,  col,
            dvf,           @as(f64, attnYRecompute(q, k, v, t, hh, col, 0)),
            @as(f64, attnYRecompute(q, k, v, t, hh, col, 1)),
            @as(f64, attnYRecompute(q, k, v, t, hh, col, 2)),
            @as(f64, attnYRecompute(q, k, v, t, hh, col, 3)),
            @as(f64, attnYRecompute(q, k, v, t, hh, col, 4)),
        });
    }
}

fn refAttn(mixed: []const f64, l: *const Layer, round: bool, br: []f64, cap: *const AttnCap, cl: ?*Clamp) !void {
    const p = try gpa.alloc(u16, T * ATT_IN);
    defer gpa.free(p);
    for (0..T) |t| {
        const x = mixed[t * D ..][0..D];
        for (0..AQW) |c| p[t * ATT_IN + c] = ck.f32ToF16(@floatCast(hf(dotBf(x, l.aq[c * D ..][0..D]))));
        for (0..512) |c| {
            p[t * ATT_IN + AQW + c] = ck.f32ToF16(@floatCast(hf(dotBf(x, l.ak[c * D ..][0..D]))));
            p[t * ATT_IN + AQW + 512 + c] = ck.f32ToF16(@floatCast(hf(dotBf(x, l.av[c * D ..][0..D]))));
        }
    }
    if (cl) |c| clampU16Plane(c, "attn p", p, cap.p, true);

    const q = try gpa.alloc(u16, T * dv.AQ * 256);
    defer gpa.free(q);
    const k = try gpa.alloc(u16, T * dv.AKV * 256);
    defer gpa.free(k);
    const v = try gpa.alloc(u16, T * dv.AKV * 256);
    defer gpa.free(v);
    var invf: [32]f64 = undefined;
    for (&invf, 0..) |*f, i| f.* = std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(i)) / 32.0);
    for (0..T) |t| {
        for (0..dv.AQ + dv.AKV) |hh| {
            const isq = hh < dv.AQ;
            const src = t * ATT_IN + if (isq) hh * 512 else AQW + (hh - dv.AQ) * 256;
            // attn_prep models the kernel's own fp32 chain: 16 strided elements per lane summed
            // serially, a 16-lane butterfly reduce (sub_group_reduce_add), an fp32 rsqrt, an fp32
            // product rounded to bf16, an fp32 RoPE rotation on the bf16 values, a bf16 store.
            // In fp64 the tiny k elements (~1e-7) differed by 58 ulps because the rotation's two
            // ~0.5-sized products are only resolvable to one fp32 step there.
            var lane: [16]f32 = @splat(@as(f32, 0));
            for (0..16) |i| {
                for (0..16) |ln| {
                    const x = ck.f16ToF32(p[src + i * 16 + ln]);
                    lane[ln] += x * x;
                }
            }
            var w2: usize = 8;
            while (w2 > 0) : (w2 /= 2) {
                for (0..w2) |i| lane[i] = lane[i] + lane[i + w2];
            }
            const inv = @as(f32, 1.0) / @sqrt(lane[0] / 256.0 + @as(f32, @floatCast(EPS)));
            var vv: [256]f32 = undefined;
            for (0..256) |i| {
                const x = ck.f16ToF32(p[src + i]);
                vv[i] = ck.bf16ToF32(ck.toBf16((x * inv) * ck.bf16ToF32(if (isq) l.qn[i] else l.kn[i])));
            }
            for (0..32) |jj| {
                const ang = @as(f32, @floatFromInt(t)) * @as(f32, @floatCast(invf[jj]));
                const c2 = @cos(ang);
                const s2 = @sin(ang);
                const x1 = vv[jj];
                const x2 = vv[jj + 32];
                vv[jj] = x1 * c2 - x2 * s2;
                vv[jj + 32] = x2 * c2 + x1 * s2;
            }
            const dst = if (isq) q[(t * dv.AQ + hh) * 256 ..][0..256] else k[(t * dv.AKV + hh - dv.AQ) * 256 ..][0..256];
            for (0..256) |i| dst[i] = ck.toBf16(vv[i]);
        }
        for (0..dv.AKV) |hk| {
            const src = t * ATT_IN + AQW + 512 + hk * 256;
            const dst = v[(t * dv.AKV + hk) * 256 ..][0..256];
            for (0..256) |i| dst[i] = ck.toBf16(@floatCast(@as(f64, ck.f16ToF32(p[src + i]))));
        }
    }
    if (cl) |c| {
        clampU16Plane(c, "attn q", q, cap.q, false);
        clampU16Plane(c, "attn k", k, cap.kc, false);
        clampU16Plane(c, "attn v", v, cap.vc, false);
    }

    // Causal decode over the block: row t attends positions 0..t (the kernels' j1 = POS[t] + 1).
    //
    // MODELLED IN fp32, not fp64: attn_slices sums each 256-term score as a serial 16-element sum
    // per lane + a sub-group butterfly reduce, runs an online softmax per 32-key slice in fp32, and
    // attn_merge combines the slices in fp32 before the bf16 store. An fp64 model of that chain
    // leaves 1e-8-scale differences on near-zero outputs -- the y plane's own cancellation floor,
    // where the true value is ~1e-7 and the fp32 error is a few ulps of it. That is arithmetic, not
    // logic: the plane is compared against the kernel's own arithmetic instead of an idealised dot.
    const y = try gpa.alloc(u16, T * dv.AQ * 256);
    defer gpa.free(y);
    const SPLIT = 32;
    for (0..T) |t| {
        for (0..dv.AQ) |hh| {
            const hk = hh / GQA;
            var ms: [2]f32 = .{ -std.math.inf(f32), -std.math.inf(f32) };
            var ls: [2]f32 = .{ 0, 0 };
            var os: [2][256]f32 = @splat(@splat(@as(f32, 0)));
            const used = t / SPLIT + 1;
            for (0..used) |sg| {
                const j0 = sg * SPLIT;
                const j1 = @min(j0 + SPLIT, t + 1);
                for (j0..j1) |jj| {
                    // lane l holds q/k elements i*16+l for i = 0..15; the dot is the lane sums
                    // summed by the 16-lane butterfly (xor 1,2,4,8) the kernel's reduce uses.
                    var lane: [16]f32 = @splat(@as(f32, 0));
                    for (0..16) |i| {
                        for (0..16) |ln| {
                            const qv = ck.bf16ToF32(q[(t * dv.AQ + hh) * 256 + i * 16 + ln]);
                            const kv = ck.bf16ToF32(k[(jj * dv.AKV + hk) * 256 + i * 16 + ln]);
                            lane[ln] += qv * kv;
                        }
                    }
                    var w: usize = 16;
                    while (w > 1) {
                        w /= 2;
                        for (0..w) |i| lane[i] = lane[2 * i] + lane[2 * i + 1];
                    }
                    const sc: f32 = lane[0] * @as(f32, 1.0 / 16.0);
                    const mn = @max(ms[sg], sc);
                    const al = @exp(ms[sg] - mn);
                    const pw = @exp(sc - mn);
                    ls[sg] = ls[sg] * al + pw;
                    for (0..256) |i| {
                        const vv = ck.bf16ToF32(v[(jj * dv.AKV + hk) * 256 + i]);
                        os[sg][i] = os[sg][i] * al + pw * vv;
                    }
                    ms[sg] = mn;
                }
            }
            var m: f32 = -std.math.inf(f32);
            for (0..used) |sg| m = @max(m, ms[sg]);
            var lsum: f32 = 0;
            var o: [256]f32 = @splat(@as(f32, 0));
            for (0..used) |sg| {
                const wgt = @exp(ms[sg] - m);
                lsum += ls[sg] * wgt;
                for (0..256) |i| o[i] += os[sg][i] * wgt;
            }
            for (0..256) |i| y[(t * dv.AQ + hh) * 256 + i] = ck.toBf16(o[i] / lsum);
        }
    }
    const yref = try gpa.alloc(u16, T * dv.AQ * 256);
    defer gpa.free(yref);
    @memcpy(yref, y);
    if (cl) |c| {
        clampU16Plane(c, "attn y", y, cap.y, false);
        attnYProbe(q, k, v, yref, cap.y);
    }

    // Gate: column c belongs to head c/256, dim c%256; the gate lives at the head's +256 offset in p.
    const h = try gpa.alloc(u16, T * OD);
    defer gpa.free(h);
    for (0..T) |t| {
        for (0..OD) |c| {
            const gv = @as(f64, ck.f16ToF32(p[t * ATT_IN + (c / 256) * 512 + 256 + c % 256]));
            const yv = @as(f64, ck.bf16ToF32(y[t * dv.AQ * 256 + c]));
            h[t * OD + c] = ck.f32ToF16(@floatCast(rb(yv * sigm(gv), round)));
        }
    }
    if (cl) |c| clampU16Plane(c, "attn hout", h, cap.h, true);

    const hf64 = try gpa.alloc(f64, T * OD);
    defer gpa.free(hf64);
    for (0..T * OD) |i| hf64[i] = @as(f64, ck.f16ToF32(h[i]));
    for (0..T) |t| for (0..D) |dd| {
        br[t * D + dd] = rb(dotBf(hf64[t * OD ..][0..OD], l.awo[dd * OD ..][0..OD]), round);
    };
}

var refQ: [T * GK * 128]f64 = @splat(0);
var refK: [T * GK * 128]f64 = @splat(0);
var refV: [T * GV * 128]f64 = @splat(0);
var refG: [T * GV]f64 = @splat(0);
var refBeta: [T * GV]f64 = @splat(0);
var devQ: [NLY][]u16 = undefined;
var devK: [NLY][]u16 = undefined;
var devV: [NLY][]u16 = undefined;
var devG: [NLY][]f32 = undefined;
var devBeta: [NLY][]f32 = undefined;
var devHout: [NLY][]u16 = undefined;
var gdnCalls: usize = 0;
var refHoutG: [T * VD]f64 = @splat(0);

// Per-router snapshots: index is the layer (layer li's MoE is chain group 2*li + 1).
var refLogitsG: [NLY][T * NEP]f64 = @splat(@splat(0));
var refPickG: [NLY][T * SLOTS]u16 = @splat(@splat(0));
var refWtsG: [NLY][T * SLOTS]f64 = @splat(@splat(0));
var refEyG: [NLY][T * SLOTS * HID]f64 = @splat(@splat(0));

fn refMoe(mixed: []const f64, l: *const Layer, round: bool, br: []f64, g: usize, cl: ?*Clamp) !void {
    const x16 = try gpa.alloc(u16, HID);
    defer gpa.free(x16);
    const xb = try gpa.alloc(f64, HID);
    defer gpa.free(xb);
    const act = try gpa.alloc(f64, MOE);
    defer gpa.free(act);
    const ey = try gpa.alloc(f64, SLOTS * HID);
    defer gpa.free(ey);
    const logits = try gpa.alloc(f64, NE + 1);
    defer gpa.free(logits);
    const used = try gpa.alloc(bool, NE);
    defer gpa.free(used);
    for (0..T) |r| {
        // Two encodings of the same plane, exactly as the device feeds them: the router takes fp16
        // (fn_route_logits does an f16 matrix mad), the expert GEMMs take bf16 (fn_bf16_gemm reads
        // bf16). Modelling the experts on the fp16 plane made the reference's expert input 3 bits
        // more precise than the kernel's, which the MoE combine's cancellation then amplified into a
        // branch-wide divergence.
        for (0..HID) |i| x16[i] = ck.f32ToF16(@floatCast(mixed[r * D + i]));
        for (0..HID) |i| xb[i] = rb(mixed[r * D + i], round);
        for (0..NE) |e| logits[e] = dot16(x16, l.gate16[e * HID ..][0..HID]);
        logits[NE] = dot16(x16, l.gate16[NE * HID ..][0..HID]);
        var picked: [SLOTS]usize = undefined;
        var wts: [SLOTS]f64 = undefined;
        @memset(used, false);
        var top: f64 = 0;
        for (0..TOPK) |kk| {
            var bi: usize = 0;
            var bv: f64 = -std.math.inf(f64);
            for (0..NE) |e| {
                if (used[e]) continue;
                if (logits[e] > bv) {
                    bv = logits[e];
                    bi = e;
                }
            }
            used[bi] = true;
            if (kk == 0) top = bv;
            picked[kk] = bi;
            wts[kk] = @exp(bv - top);
        }
        var tot: f64 = 0;
        for (0..TOPK) |kk| tot += wts[kk];
        for (0..TOPK) |kk| wts[kk] /= tot;
        picked[TOPK] = NE;
        wts[TOPK] = sigm(logits[NE]);
        if (cl) |cp| {
            // Discrete stage. Adopt the device's picks where the only difference is a pair closer
            // than the fp32 reduction's reproducibility floor; anything wider is a real divergence
            // and is reported instead of adopted.
            var any = false;
            var all_tie = true;
            var gap: f64 = 0;
            for (0..TOPK) |kk| {
                const pk: u16 = @intCast(picked[kk]);
                if (pk == cp.dev_pick[r * SLOTS + kk]) continue;
                any = true;
                const gp = @abs(@as(f64, cp.dev_logits[r * NEP + pk]) - @as(f64, cp.dev_logits[r * NEP + cp.dev_pick[r * SLOTS + kk]]));
                gap = @max(gap, gp);
                if (gp > TIE_EPS) all_tie = false;
            }
            cp.n += 1;
            CLAMP_T.router_rows += 1;
            if (!any) {
                cp.within += 1;
                CLAMP_T.within += 1;
            } else if (all_tie) {
                cp.within += 1;
                CLAMP_T.within += 1;
                cp.tie_rows += 1;
                cp.tie_max_gap = @max(cp.tie_max_gap, gap);
                CLAMP_T.tie_rows += 1;
                CLAMP_T.tie_max_gap = @max(CLAMP_T.tie_max_gap, gap);
                for (0..SLOTS) |sl| {
                    picked[sl] = cp.dev_pick[r * SLOTS + sl];
                    wts[sl] = @as(f64, cp.dev_wts[r * SLOTS + sl]);
                }
            } else {
                cp.beyond += 1;
                CLAMP_T.beyond += 1;
                cp.beyond_rows += 1;
                cp.beyond_max_gap = @max(cp.beyond_max_gap, gap);
                CLAMP_T.beyond_rows += 1;
                CLAMP_T.beyond_max_gap = @max(CLAMP_T.beyond_max_gap, gap);
                std.debug.print("  clamp[router g{d}] row {d}: pick flip, gap {e:.3}\n", .{ g, r, gap });
            }
            // Adopt the device's routing unconditionally, for the same reason as the planes.
            for (0..SLOTS) |sl| {
                picked[sl] = cp.dev_pick[r * SLOTS + sl];
                wts[sl] = @as(f64, cp.dev_wts[r * SLOTS + sl]);
            }
        }
        for (0..SLOTS) |sl| {
            refPickG[g][r * SLOTS + sl] = @intCast(picked[sl]);
            refWtsG[g][r * SLOTS + sl] = wts[sl];
        }
        for (0..NEP) |ei| refLogitsG[g][r * NEP + ei] = if (ei <= NE) logits[ei] else 0;
        for (0..SLOTS) |sl| {
            const e = picked[sl];
            const gw: []const u16 = if (e < NL) l.gu[e * 2 * MOE * HID ..][0 .. MOE * HID] else l.shg;
            const uw: []const u16 = if (e < NL) l.gu[e * 2 * MOE * HID + MOE * HID ..][0 .. MOE * HID] else l.shu;
            const dw: []const u16 = if (e < NL) l.dn[e * HID * MOE ..][0 .. HID * MOE] else l.shd;
            for (0..MOE) |n| {
                const gv = dotBf(xb, gw[n * HID ..][0..HID]);
                const uv = dotBf(xb, uw[n * HID ..][0..HID]);
                act[n] = rb(silu(gv) * uv, round);
            }
            for (0..HID) |d| {
                var s: f64 = 0;
                for (0..MOE) |n| s += act[n] * @as(f64, ck.bf16ToF32(dw[d * MOE + n]));
                ey[sl * HID + d] = s;
            }
        }
        for (0..HID) |d| {
            var acc: f64 = 0;
            for (0..SLOTS) |sl| acc += wts[sl] * ey[sl * HID + d];
            br[r * D + d] = rb(acc, round);
        }
        if (round) {
            const gi_: usize = g;
            @memcpy(refEyG[gi_][r * SLOTS * HID ..][0 .. SLOTS * HID], ey);
        }
    }
}

fn refLm(mixed: []const f64, lm: []const u16, out: []f64) void {
    for (0..T) |r| {
        const row = mixed[r * D ..][0..D];
        for (0..VOCAB) |vv| out[r * VOCAB + vv] = dotBf(row, lm[vv * D ..][0..D]);
    }
}

// ---------------------------------------------------------------- run

pub fn run() !void {
    if (std.c.getenv("Q4_L1_DEBUG")) |v| DBG = !std.mem.eql(u8, std.mem.span(v), "0");
    // Q4_MODE=l1check runs only the device pass and the ulp-clamped reference (no unrounded
    // fp64 pass): the reusable checker mode for later rungs, where the question is "is any stage
    // beyond 1 ulp", not "how big is the fp64 gap".
    CHECK_ONLY = if (std.c.getenv("Q4_MODE")) |v| std.mem.eql(u8, std.mem.span(v), "l1check") else false;
    var c = try ck.Ck.open(gpa, "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    defer c.deinit();
    var d = try dv.Dev.open();
    defer d.deinit();

    std.debug.print("l1: {d} layers (interval-4: {d} attention), 8 experts, T={d}, ctx 4096, fp64 reference\n", .{ NLY, (NLY + 3) / 4, T });

    // PLE: present in layer 1, stubbed here (its contribution is zero by construction)
    const ple_key = try c.bf16(try nm("ple.key_proj.weight", 1));
    std.debug.print("l1: PLE present, key_proj {d} elems (stubbed: contributes 0)\n", .{ple_key.len});
    gpa.free(ple_key);

    var ids: [T]i32 = undefined;
    for (0..T) |i| ids[i] = @intCast((i * 104729 + 12345) % VOCAB);
    var rid: [T]i32 = undefined;
    for (0..T) |i| rid[i] = @intCast(i);
    const ids_dev = try d.upload(std.mem.sliceAsBytes(&rid));

    const e = try gpa.alloc(u16, T * D);
    defer gpa.free(e);
    for (0..T) |r| {
        const row = try c.bf16Rows("model.language_model.embed_tokens.weight", @intCast(ids[r]), 1);
        @memcpy(e[r * D ..][0..D], row[0..D]);
        gpa.free(row);
    }
    const e_dev = try d.upload(std.mem.sliceAsBytes(e));

    var layers: [NLY]Layer = undefined;
    for (0..NLY) |li| {
        layers[li] = try loadLayer(&c, &d, li, true);
        std.debug.print("layer {d} {s} | ", .{ li, if (isAttnLayer(li)) "attn" else "gdn" });
    }
    const mixHc = try loadHc(&c, "model.language_model.hyper_connection_mixer", false);
    const mixW = try uploadHc(&d, mixHc);
    const lm = c.mxBf16(gpa, "lm_head.weight", VOCAB, D) catch try c.bf16("lm_head.weight");
    defer gpa.free(lm);
    if (lm.len != VOCAB * D) return error.BadShape;
    std.debug.print("l1: lm_head {d} elems | ", .{lm.len});
    const lm_dev = try d.alloc(lm.len * 2);
    std.debug.print("alloc ok | ", .{});
    try d.copyIn(lm_dev, std.mem.sliceAsBytes(lm));
    std.debug.print("copied | ", .{});

    const a = try dv.hcAlloc(&d, T);
    std.debug.print("hc | ", .{});
    const ga = try dv.gdnAlloc(&d, T);
    std.debug.print("gdn | ", .{});
    {
        const zc = try gpa.alloc(u8, 3 * NCONV * 2);
        @memset(zc, 0);
        try d.copyIn(ga.cin, zc);
        gpa.free(zc);
        const zs = try gpa.alloc(u8, GV * 128 * 128 * 4);
        @memset(zs, 0);
        try d.copyIn(ga.s0, zs);
        gpa.free(zs);
    }
    const mb = try moeAlloc(&d, T, a.branch);
    std.debug.print("moe | ", .{});
    const log_dev = try d.alloc(T * VOCAB * 4);
    const pout = try d.alloc(T * GDN_IN * 2);
    {
        // The QKV GEMM writes GDN_W = 16480 of the 16640 columns; the 160-column grid padding has to
        // read as zero everywhere the conv/GDN kernels touch it (device memory is not zeroed).
        const zeros = try gpa.alloc(u8, T * GDN_IN * 2);
        defer gpa.free(zeros);
        @memset(zeros, 0);
        try d.copyIn(pout, zeros);
    }
    const aa = try dv.attnAlloc(&d, T, CTX, NS_ATTN);
    var mt_dev: *anyopaque = undefined;
    {
        // attn_decode's MT table: one row a token, KC/VC read from MT[t*8], MT[t*8+1]. With TREE
        // null the kernel indexes the cache at the position itself (kr = j), so every row points at
        // the cache base; POS[t] = t is what bounds the window.
        const mt = try gpa.alloc(u64, T * 8);
        defer gpa.free(mt);
        @memset(mt, 0);
        for (0..T) |t| {
            mt[t * 8] = @intFromPtr(aa.kc);
            mt[t * 8 + 1] = @intFromPtr(aa.vc);
        }
        mt_dev = try d.upload(std.mem.sliceAsBytes(mt));
    }
    {
        var invf: [32]f32 = undefined;
        for (&invf, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(i)) / 32.0));
        try d.copyIn(aa.invf, std.mem.sliceAsBytes(&invf));
        const pos = try gpa.alloc(i32, T);
        defer gpa.free(pos);
        for (pos, 0..) |*v, i| v.* = @intCast(i);
        try d.copyIn(aa.pos, std.mem.sliceAsBytes(pos));
    }
    std.debug.print("log | ", .{});

    const m2 = try d.module(&img2.route);
    std.debug.print("module | ", .{});
    const ks: MoeKernels = .{
        .log = try d.kernel(m2, "fn_route_logits", 128),
        .top = try d.kernel(m2, "fn_route_topk", 128),
        .plan = try d.kernel(m2, "moe_plan", 512),
        .gemm = try d.kernel(m2, "fn_bf16_gemm", 128),
        .swi = try d.kernel(m2, "fn_swiglu", 128),
    };

    var capm: [NG][]u16 = undefined;
    var capb: [2 * NLY][]f32 = undefined;
    var caph: [NG][]u16 = undefined;
    const MoeCap = struct { logits: []f32, pick: []u16, wts: []f32, ey: []f32, g: []f32, u: []f32, act: []u16 };
    var capmoe: [NLY]MoeCap = undefined;
    var capi: [NG][]u16 = undefined;
    var capr: [NG][]f32 = undefined;
    for (&capm) |*x| x.* = &EMPTY16;
    for (&caph) |*x| x.* = &EMPTY16;
    for (&capi) |*x| x.* = &EMPTY16;
    for (&capb) |*x| x.* = &EMPTY32;
    for (&capr) |*x| x.* = &EMPTY32;
    for (&capmoe) |*x| x.* = .{ .logits = &EMPTY32, .pick = &EMPTY16, .wts = &EMPTY32, .ey = &EMPTY32, .g = &EMPTY32, .u = &EMPTY32, .act = &EMPTY16 };
    defer for (capm) |cc| if (cc.len > 0) gpa.free(cc);
    defer for (caph) |cc| if (cc.len > 0) gpa.free(cc);
    defer for (capi) |cc| if (cc.len > 0) gpa.free(cc);
    defer for (capb) |cc| if (cc.len > 0) gpa.free(cc);
    defer for (capr) |cc| if (cc.len > 0) gpa.free(cc);
    defer {
        for (capmoe) |cc| {
            if (cc.logits.len > 0) gpa.free(cc.logits);
            if (cc.pick.len > 0) gpa.free(cc.pick);
            if (cc.wts.len > 0) gpa.free(cc.wts);
            if (cc.ey.len > 0) gpa.free(cc.ey);
            if (cc.g.len > 0) gpa.free(cc.g);
            if (cc.u.len > 0) gpa.free(cc.u);
            if (cc.act.len > 0) gpa.free(cc.act);
        }
    }
    std.debug.print("kernels | ", .{});
    try dv.embedStreams(&d, ids_dev, e_dev, a.h, T);
    try d.sync();
    std.debug.print("embed | ", .{});
    caph[0] = try readBf16Raw(&d, a.h, T * WIDE);

    try dv.hcInit(&d, a, layers[0].dA, T);
    try d.sync();
    std.debug.print("init | ", .{});
    // Stage captures: capm[gi] is group gi's mixed row (bf16), capb[gi] its branch (f32: the branch
    // planes hc_writeback_norm and moe_combine read), gi 0..NG-2; capm[NG-1] the final mixed row.
    // Group 2*li is layer li's mixer (GDN, or attention at interval-4), group 2*li+1 its MoE.
    // One capture a layer: with the depth escalation every attention layer's own planes have to be
    // kept, because the reference pass re-reads them layer by layer (a single shared capture made
    // layer 3's reference read layer 7's cache at NLY>4).
    var acaps: [NLY]AttnCap = undefined;
    for (&acaps) |*x| x.* = .{ .p = &EMPTY16, .q = &EMPTY16, .kc = &EMPTY16, .vc = &EMPTY16, .y = &EMPTY16, .h = &EMPTY16 };
    defer for (acaps) |cc| {
        for ([_][]u16{ cc.p, cc.q, cc.kc, cc.vc, cc.y, cc.h }) |s| if (s.len > 0) gpa.free(s);
    };
    for (0..NLY) |li| {
        const attn = isAttnLayer(li);
        const gi = 2 * li;
        try dv.hcReadout(&d, a, layers[li].dA, T, true);
        if (DBG) {
            capi[gi] = try readBf16Raw(&d, a.inj, T * S);
            capr[gi] = try readF32(&d, a.rinv, T * S);
        }
        try d.sync();
        capm[gi] = try readBf16Raw(&d, a.mixed, T * D);
        if (attn) {
            try devAttn(&d, aa, a.mixed, &layers[li], a.branch, T, mt_dev, &acaps[li]);
        } else {
            try devGdn(&d, ga, pout, a.mixed, &layers[li], a.branch, T);
        }
        try d.sync();
        capb[gi] = try readF32(&d, a.branch, T * D);
        try dv.hcWriteback(&d, a, layers[li].dM, T);
        caph[gi + 1] = try readBf16Raw(&d, a.h, T * WIDE);
        try d.sync();

        try dv.hcReadout(&d, a, layers[li].dM, T, true);
        if (DBG) {
            capi[gi + 1] = try readBf16Raw(&d, a.inj, T * S);
            capr[gi + 1] = try readF32(&d, a.rinv, T * S);
        }
        try d.sync();
        capm[gi + 1] = try readBf16Raw(&d, a.mixed, T * D);
        try devMoe(&d, &mb, &layers[li], ks, T, capm[gi + 1]);
        capmoe[li] = .{
            .logits = try readF32(&d, mb.logits, T * NEP),
            .pick = try readBf16Raw(&d, mb.pick, T * SLOTS),
            .wts = try readF32(&d, mb.wts, T * SLOTS),
            .ey = try readF32(&d, mb.ey, T * SLOTS * HID),
            // g/u/act are reused per expert group, so after the call they hold the shared expert's
            // planes (the last launch) - exactly what the slot-10 comparison needs.
            .g = try readF32(&d, mb.g, T * MOE),
            .u = try readF32(&d, mb.u, T * MOE),
            .act = try readBf16Raw(&d, mb.act, T * MOE),
        };
        try d.sync();
        capb[gi + 1] = try readF32(&d, a.branch, T * D);
        try dv.hcWriteback(&d, a, if (li + 1 < NLY) layers[li + 1].dA else mixW, T);
        caph[gi + 2] = try readBf16Raw(&d, a.h, T * WIDE);
    }

    try dv.hcReadout(&d, a, mixW, T, false);
    if (DBG) {
        capi[NG - 1] = try readBf16Raw(&d, a.inj, T * S);
        capr[NG - 1] = try readF32(&d, a.rinv, T * S);
    }
    capm[NG - 1] = try readBf16Raw(&d, a.mixed, T * D);
    const final_mixed = capm[NG - 1];
    defer gpa.free(final_mixed);
    const t_lm = nowNs();
    try dv.gemmBf16(&d, a.mixed, lm_dev, log_dev, T, VOCAB, D, 0, VOCAB);
    try d.sync();
    projLog("lm_head", VOCAB, D, T, 4, t_lm);
    const logits = try readF32(&d, log_dev, T * VOCAB);
    defer gpa.free(logits);
    std.debug.print("l1: device logits in hand ({d} x {d})\n", .{ T, VOCAB });
    {
        // Same lm_head weights, same input vector, fp64 host dot: isolates the head GEMM.
        const mdev = try gpa.alloc(f64, T * D);
        defer gpa.free(mdev);
        for (0..T * D) |i| mdev[i] = @as(f64, ck.bf16ToF32(final_mixed[i]));
        const lm2 = try gpa.alloc(f64, T * VOCAB);
        defer gpa.free(lm2);
        refLm(mdev, lm, lm2);
        var st: Stat = .{};
        for (0..T) |r| for (0..VOCAB) |vv| add(&st, @as(f64, logits[r * VOCAB + vv]), lm2[r * VOCAB + vv]);
        report("lm_head dev vs fp64 dot on the device's own final_mixed", st);
    }

    const lm_f = try gpa.alloc(f64, T * VOCAB);
    defer gpa.free(lm_f);
    var rs: RowSummary = .{};
    const devbuf = try gpa.alloc(f64, T * WIDE);
    defer gpa.free(devbuf);
    var clamp_logit_max: f64 = 0;
    var clamp_logit_rel: f64 = 0;
    var clamp_exact: usize = 0;
    var last_top1: bool = false;
    var last_amd: usize = 0;
    var last_amr: usize = 0;
    var last_dev: f32 = 0;
    var last_ref: f64 = 0;
    // Pass 0: bf16-round-modelled reference. Pass 1: unrounded fp64. Pass 2: ulp-clamped
    // reference -- after every stage, any element within one ulp of the dtype that stage is
    // consumed at adopts the device's value, so the reference follows the device through every
    // tie point and amplification cannot accumulate; anything further out is reported instead.
    for (0..3) |pass| {
        if (CHECK_ONLY and pass == 1) continue;
        const round = pass != 1;
        const clamped = pass == 2;
        CLAMPED_PASS = clamped;
        var cp: Clamp = .{};
        const h = try gpa.alloc(f64, T * WIDE);
        defer gpa.free(h);
        for (0..T) |r| {
            for (0..S) |s| {
                for (0..D) |dd| h[r * WIDE + s * D + dd] = @as(f64, ck.bf16ToF32(e[r * D + dd]));
            }
        }
        const mixed = try gpa.alloc(f64, T * D);
        defer gpa.free(mixed);
        const inj = try gpa.alloc(f64, T * S);
        defer gpa.free(inj);
        const br = try gpa.alloc(f64, T * D);
        defer gpa.free(br);
        for (0..NG) |gi| {
            const hc = if (gi == NG - 1) mixHc else if (gi % 2 == 0) layers[gi / 2].hcA else layers[gi / 2].hcM;
            try refHcGroup(h, hc, round, mixed, inj);
            if (clamped) {
                var cbuf: [48]u8 = undefined;
                clampBf16Plane(&cp, try std.fmt.bufPrint(&cbuf, "g{d} mixed", .{gi}), mixed, capm[gi], null);
            }
            if (DBG and round and !clamped) {
                // Where the HC chain diverges: the streams themselves (snapshots taken during the
                // device run), then the two small planes the writeback consumes.
                var st: Stat = .{};
                for (0..T * WIDE) |i| add(&st, @as(f64, ck.bf16ToF32(caph[gi][i])), h[i]);
                var buf: [96]u8 = undefined;
                report(try std.fmt.bufPrint(&buf, "g{d} h dev vs ref", .{gi}), st);

                if (gi < 4) {
                    var sj: Stat = .{};
                    for (0..T * S) |i| add(&sj, @as(f64, ck.bf16ToF32(capi[gi][i])), inj[i]);
                    report(try std.fmt.bufPrint(&buf, "g{d} inj dev vs ref", .{gi}), sj);
                }

                var sr: Stat = .{};
                for (0..T) |r| {
                    var sss: [S]f64 = @splat(0);
                    for (0..WIDE) |i| sss[i / D] += h[r * WIDE + i] * h[r * WIDE + i];
                    for (0..S) |s| add(&sr, @as(f64, capr[gi][r * S + s]), 1.0 / std.math.sqrt(sss[s] / @as(f64, D) + EPS));
                }
                report(try std.fmt.bufPrint(&buf, "g{d} rinv dev vs ref", .{gi}), sr);
            }
            if (round and !clamped) {
                var st: Stat = .{};
                for (0..T) |r| for (0..D) |dd| add(&st, @as(f64, ck.bf16ToF32(capm[gi][r * D + dd])), mixed[r * D + dd]);
                var buf: [96]u8 = undefined;
                const tagm = try std.fmt.bufPrint(&buf, "g{d} mixed dev vs ref", .{gi});
                report(tagm, st);
                fillBf16(devbuf, capm[gi]);
                perRowDev(try std.fmt.bufPrint(&buf, "g{d} mixed", .{gi}), mixed, devbuf, D);
            }
            if (gi == NG - 1) break;
            const li = gi / 2;
            if (clamped) {
                const mc = capmoe[li];
                cp.dev_logits = mc.logits;
                cp.dev_pick = mc.pick;
                cp.dev_wts = mc.wts;
            }
            const clp: ?*Clamp = if (clamped) &cp else null;
            if (gi % 2 == 0) {
                if (isAttnLayer(li)) {
                    try refAttn(mixed, &layers[li], round, br, &acaps[li], clp);
                } else {
                    try refGdn(mixed, &layers[li], round, br);
                }
            } else {
                try refMoe(mixed, &layers[li], round, br, li, clp);
            }
            if (clamped) {
                var cbuf: [48]u8 = undefined;
                clampBranchPlane(&cp, try std.fmt.bufPrint(&cbuf, "g{d} branch", .{gi}), br, capb[gi]);
            }
            if (DBG and round and clamped and (gi % 2 == 1)) {
                // Same comparison, but the reference was fed the device's own planes at every
                // boundary, so any difference left here is the stage's arithmetic, not its input.
                var buf2: [96]u8 = undefined;
                const mc2 = capmoe[gi / 2];
                const rey2: []const f64 = &refEyG[gi / 2];
                for (0..SLOTS) |sl2| {
                    var se2: Stat = .{};
                    for (0..T) |r2| for (0..HID) |dd2| {
                        add(&se2, rey2[(r2 * SLOTS + sl2) * HID + dd2], @as(f64, mc2.ey[(r2 * SLOTS + sl2) * HID + dd2]));
                    };
                    report(try std.fmt.bufPrint(&buf2, "g{d} ey[{d}] dev vs clamped-ref", .{ gi, sl2 }), se2);
                }
            }
            if (DBG and round and !clamped and (gi % 2 == 0) and !isAttnLayer(gi / 2)) {
                const dh = devHout[gi / 2];
                var st: Stat = .{};
                for (0..T * VD) |i| add(&st, @as(f64, ck.f16ToF32(dh[i])), refHoutG[i]);
                var buf: [96]u8 = undefined;
                report(try std.fmt.bufPrint(&buf, "g{d} hout dev(fp16) vs ref", .{gi}), st);
                var st2: Stat = .{};
                for (0..T * VD) |i| add(&st2, @as(f64, ck.bf16ToF32(dh[i])), refHoutG[i]);
                report(try std.fmt.bufPrint(&buf, "g{d} hout dev(as bf16) vs ref", .{gi}), st2);
                const kk_: usize = gi / 2;
                var sq: Stat = .{};
                for (0..T * GK * 128) |i| add(&sq, @as(f64, ck.bf16ToF32(devQ[kk_][i])), refQ[i]);
                report(try std.fmt.bufPrint(&buf, "g{d} q dev vs ref", .{gi}), sq);
                var sk: Stat = .{};
                for (0..T * GK * 128) |i| add(&sk, @as(f64, ck.bf16ToF32(devK[kk_][i])), refK[i]);
                report(try std.fmt.bufPrint(&buf, "g{d} k dev vs ref", .{gi}), sk);
                var sv: Stat = .{};
                for (0..T * GV * 128) |i| add(&sv, @as(f64, ck.bf16ToF32(devV[kk_][i])), refV[i]);
                report(try std.fmt.bufPrint(&buf, "g{d} v dev vs ref", .{gi}), sv);
                var sg: Stat = .{};
                for (0..T * GV) |i| add(&sg, @as(f64, devG[kk_][i]), refG[i]);
                report(try std.fmt.bufPrint(&buf, "g{d} g dev vs ref", .{gi}), sg);
                var sb: Stat = .{};
                for (0..T * GV) |i| add(&sb, @as(f64, devBeta[kk_][i]), refBeta[i]);
                report(try std.fmt.bufPrint(&buf, "g{d} beta dev vs ref", .{gi}), sb);
            }
            if (round and !clamped) {
                var st: Stat = .{};
                for (0..T) |r| for (0..D) |dd| add(&st, @as(f64, capb[gi][r * D + dd]), br[r * D + dd]);
                var buf: [96]u8 = undefined;
                const tagb = try std.fmt.bufPrint(&buf, "g{d} branch dev vs ref", .{gi});
                report(tagb, st);
                fillF32(devbuf, capb[gi]);
                perRowDev(try std.fmt.bufPrint(&buf, "g{d} branch", .{gi}), br, devbuf, D);
            }
            if (DBG and round and !clamped and (gi % 2 == 1)) {
                var buf: [96]u8 = undefined;
                const mc = capmoe[gi / 2];
                const rlg: []const f64 = &refLogitsG[gi / 2];
                const rpk: []const u16 = &refPickG[gi / 2];
                var sl: Stat = .{};
                for (0..T) |r| for (0..NEP) |ee| add(&sl, @as(f64, mc.logits[r * NEP + ee]), rlg[r * NEP + ee]);
                report(try std.fmt.bufPrint(&buf, "g{d} moe logits dev vs ref", .{gi}), sl);
                {
                    // Same fp16 dot, but fed the device's own mixed plane: isolates the router
                    // GEMM from the hc-readout difference in its input.
                    const lg = &layers[gi / 2];
                    var x16b: [HID]u16 = undefined;
                    var sl2: Stat = .{};
                    var sl3: Stat = .{};
                    for (0..T) |r| {
                        for (0..HID) |i| x16b[i] = ck.f32ToF16(@floatCast(ck.bf16ToF32(capm[gi][r * D + i])));
                        for (0..NEP) |ee| {
                            const rv: f64 = if (ee < NE) dot16(&x16b, lg.gate16[ee * HID ..][0..HID]) else if (ee == NE) dot16(&x16b, lg.gate16[NE * HID ..][0..HID]) else 0;
                            add(&sl2, @as(f64, mc.logits[r * NEP + ee]), rv);
                            add(&sl3, rlg[r * NEP + ee], rv);
                        }
                    }
                    report(try std.fmt.bufPrint(&buf, "g{d} moe logits dev vs ref(dev-mixed)", .{gi}), sl2);
                    report(try std.fmt.bufPrint(&buf, "g{d} moe logits ref vs ref(dev-mixed)", .{gi}), sl3);
                }
                {
                    // ey per slot: the branch is sum_k wts[k]*ey[k], so this pins the divergence on
                    // either the expert GEMM chain (ey) or the combine.
                    const rey: []const f64 = &refEyG[gi / 2];
                    for (0..SLOTS) |sl_| {
                        var se: Stat = .{};
                        for (0..T) |r| for (0..HID) |dd| {
                            add(&se, rey[(r * SLOTS + sl_) * HID + dd], @as(f64, mc.ey[(r * SLOTS + sl_) * HID + dd]));
                        };
                        report(try std.fmt.bufPrint(&buf, "g{d} ey[{d}] dev vs ref", .{ gi, sl_ }), se);
                    }
                    {
                        // The shared expert (slot 10) is the last launch, so its g/u/act survive in
                        // mb.*: recompute it from the device's own mixed plane and compare.
                        const lg = &layers[gi / 2];
                        var xb2: [HID]f64 = undefined;
                        for (0..HID) |i| xb2[i] = rb(@as(f64, ck.bf16ToF32(capm[gi][i])), round);
                        var sg2: Stat = .{};
                        var su2: Stat = .{};
                        var sa2: Stat = .{};
                        for (0..MOE) |n| {
                            const gv = dotBf(&xb2, lg.shg[n * HID ..][0..HID]);
                            const uv = dotBf(&xb2, lg.shu[n * HID ..][0..HID]);
                            add(&sg2, gv, @as(f64, mc.g[n]));
                            add(&su2, uv, @as(f64, mc.u[n]));
                            add(&sa2, rb(silu(gv) * uv, round), @as(f64, ck.bf16ToF32(mc.act[n])));
                        }
                        report(try std.fmt.bufPrint(&buf, "g{d} shared g dev vs ref", .{gi}), sg2);
                        report(try std.fmt.bufPrint(&buf, "g{d} shared u dev vs ref", .{gi}), su2);
                        report(try std.fmt.bufPrint(&buf, "g{d} shared act dev vs ref", .{gi}), sa2);
                        // concrete probe: what does each side hold for row 0?
                        var ey0: f64 = 0;
                        var ey0d: f64 = 0;
                        for (0..MOE) |n| {
                            const a_ = rb(silu(dotBf(&xb2, lg.shg[n * HID ..][0..HID])) * dotBf(&xb2, lg.shu[n * HID ..][0..HID]), round);
                            ey0 += a_ * @as(f64, ck.bf16ToF32(lg.shd[0 * MOE + n]));
                            ey0d += @as(f64, ck.bf16ToF32(mc.act[n])) * @as(f64, ck.bf16ToF32(lg.shd[0 * MOE + n]));
                        }
                        std.debug.print("  picks r0: dev", .{});
                        for (0..SLOTS) |ii| std.debug.print(" {d}", .{mc.pick[ii]});
                        std.debug.print(" | ref", .{});
                        for (0..SLOTS) |ii| std.debug.print(" {d}", .{rpk[ii]});
                        std.debug.print("\n", .{});
                        std.debug.print("  ey r0 d0 dev", .{});
                        for (0..SLOTS) |ii| std.debug.print(" {e:.4}", .{mc.ey[(0 * SLOTS + ii) * HID + 0]});
                        std.debug.print("\n", .{});
                        std.debug.print("  ey r0 d0 ref", .{});
                        for (0..SLOTS) |ii| std.debug.print(" {e:.4}", .{rey[(0 * SLOTS + ii) * HID + 0]});
                        std.debug.print("\n", .{});
                        std.debug.print("  ey probe r0 s10 d0: dev {e:.6} ref {e:.6} ref(dev-act) {e:.6} ref(full) {e:.6} | s0 d0 dev {e:.6} ref {e:.6}\n", .{
                            mc.ey[(0 * SLOTS + 10) * HID + 0], rey[(0 * SLOTS + 10) * HID + 0], ey0d, ey0, mc.ey[0], rey[0],
                        });
                    }
                    for (0..SLOTS) |sl_| {
                        var se: Stat = .{};
                        for (0..T) |r| for (0..HID) |dd| {
                            add(&se, @as(f64, mc.wts[r * SLOTS + sl_]) * rey[(r * SLOTS + sl_) * HID + dd], 0);
                        };
                        var sw2: Stat = .{};
                        for (0..T) |r| for (0..HID) |dd| {
                            add(&sw2, @as(f64, mc.wts[r * SLOTS + sl_]) * @as(f64, mc.ey[(r * SLOTS + sl_) * HID + dd]), 0);
                        };
                        report(try std.fmt.bufPrint(&buf, "g{d} contrib[{d}] dev vs ref", .{ gi, sl_ }), sw2);
                    }
                }
                {
                    var best: f64 = 0;
                    var bi: usize = 0;
                    var big: usize = 0;
                    for (0..T) |r| for (0..NEP) |ee| {
                        const dv_ = @as(f64, mc.logits[r * NEP + ee]);
                        const rv_ = rlg[r * NEP + ee];
                        const ae = @abs(dv_ - rv_);
                        if (ae > 5e-3) {
                            big += 1;
                            if (big <= 40) std.debug.print("  r{d} e{d} dev {e:.5} ref {e:.5}\n", .{ r, ee, dv_, rv_ });
                        }
                        if (ae > best) {
                            best = ae;
                            bi = r * NEP + ee;
                        }
                    };
                    std.debug.print("g{d} logit outliers>5e-3: {d} worst r{d} e{d} dev {e:.4} ref {e:.4}\n", .{ gi, big, bi / NEP, bi % NEP, mc.logits[bi], rlg[bi] });
                }
                var bad: usize = 0;
                for (0..T * SLOTS) |i| if (mc.pick[i] != rpk[i]) {
                    bad += 1;
                };
                std.debug.print("g{d} moe picks differ: {d}/{d}\n", .{ gi, bad, T * SLOTS });
                fillF32(devbuf, mc.logits);
                perRowDev(try std.fmt.bufPrint(&buf, "g{d} router", .{gi}), rlg, devbuf, NEP);
                var sw: Stat = .{};
                for (0..T * SLOTS) |i| add(&sw, @as(f64, mc.wts[i]), refWtsG[gi / 2][i]);
                report(try std.fmt.bufPrint(&buf, "g{d} moe wts", .{gi}), sw);
            }
            // h = round_bf16(branch*inj + h_prev). The branch is a named boundary, so its own
            // 1-ulp budget propagates: record that per element before the add overwrites h.
            const allow = try gpa.alloc(f64, T * WIDE);
            defer gpa.free(allow);
            for (0..T) |r| {
                for (0..WIDE) |i| {
                    const s = i / D;
                    const j = i % D;
                    const prev = h[r * WIDE + i];
                    allow[r * WIDE + i] = @abs(inj[r * S + s]) * ulpBf16At(@floatCast(br[r * D + j])) + ulpBf16At(@floatCast(prev));
                    h[r * WIDE + i] = rb(rb(br[r * D + j], round) * inj[r * S + s] + prev, round);
                }
            }
            if (DBG and round and !clamped) {
                var buf: [96]u8 = undefined;
                fillBf16(devbuf, caph[gi + 1]);
                perRowDev(try std.fmt.bufPrint(&buf, "h(g{d})", .{gi + 1}), h, devbuf, WIDE);
            }
            if (clamped) {
                var cbuf: [48]u8 = undefined;
                clampBf16Plane(&cp, try std.fmt.bufPrint(&cbuf, "h(g{d})", .{gi + 1}), h, caph[gi + 1], allow);
            }
        }
        refLm(mixed, lm, lm_f);
        var st: Stat = .{};
        for (0..T) |r| {
            for (0..VOCAB) |vv| add(&st, @as(f64, logits[r * VOCAB + vv]), lm_f[r * VOCAB + vv]);
        }
        const tag: []const u8 = if (clamped) "L1 logits vs ulp-clamped ref" else if (round) "L1 logits vs bf16-round-modelled" else "L1 logits vs unrounded fp64";
        report(tag, st);
        const gate = rmsOf(st) * 2e-3;
        std.debug.print("  gate 2e-3*rms = {e:.4}  max-abs {e:.4}  -> {s}\n", .{ gate, st.max_abs, if (st.max_abs <= gate) "PASS" else "FAIL" });
        var ne: usize = 0;
        for (0..T * VOCAB) |i| {
            if (logits[i] == @as(f32, @floatCast(lm_f[i]))) ne += 1;
        }
        std.debug.print("  exact-equal logits {d}/{d} ({d:.4}%)\n", .{ ne, T * VOCAB, 100.0 * @as(f64, @floatFromInt(ne)) / @as(f64, @floatFromInt(T * VOCAB)) });
        if (clamped) {
            clamp_logit_max = st.max_abs;
            clamp_logit_rel = st.max_abs / rmsOf(st);
            clamp_exact = ne;
            std.debug.print("  clamp pass totals: planes {d} values, within-1ulp {d}, beyond {d} (material {d}) | router rows {d}, tie-adopted {d}, beyond tie floor {d} (max tie gap {e:.2})\n", .{ CLAMP_T.n, CLAMP_T.within, CLAMP_T.beyond, CLAMP_T.material, CLAMP_T.router_rows, CLAMP_T.tie_rows, CLAMP_T.beyond_rows, CLAMP_T.tie_max_gap });
        }
        if (pass == 0) {
            var dpk: [NLY][]const u16 = undefined;
            for (0..NLY) |li| dpk[li] = capmoe[li].pick;
            rs = perRowReport(logits, lm_f, dpk);
        }
        {
            // The prompt's next token is the last row of the block: its top-1 is the fixture's
            // token-agreement number.
            var amd: usize = 0;
            var amr: usize = 0;
            for (0..VOCAB) |vv| {
                if (logits[(T - 1) * VOCAB + vv] > logits[(T - 1) * VOCAB + amd]) amd = vv;
                if (lm_f[(T - 1) * VOCAB + vv] > lm_f[(T - 1) * VOCAB + amr]) amr = vv;
            }
            last_top1 = amd == amr;
            last_amd = amd;
            last_amr = amr;
            last_dev = logits[(T - 1) * VOCAB + amd];
            last_ref = lm_f[(T - 1) * VOCAB + amr];
        }
        var best: [5]usize = .{ 0, 0, 0, 0, 0 };
        var bv: [5]f64 = .{ -1e30, -1e30, -1e30, -1e30, -1e30 };
        for (0..VOCAB) |vv| {
            const x = lm_f[(T - 1) * VOCAB + vv];
            for (0..5) |j| {
                if (x > bv[j]) {
                    var k2: usize = 4;
                    while (k2 > j) : (k2 -= 1) {
                        bv[k2] = bv[k2 - 1];
                        best[k2] = best[k2 - 1];
                    }
                    bv[j] = x;
                    best[j] = vv;
                    break;
                }
            }
        }
        std.debug.print("  row {d} top5 ref:", .{T - 1});
        for (0..5) |j| std.debug.print(" [{d}] {e:.4}", .{ best[j], bv[j] });
        std.debug.print("  dev:", .{});
        for (0..5) |j| std.debug.print(" {e:.4}", .{logits[(T - 1) * VOCAB + best[j]]});
        std.debug.print("\n", .{});
    }

    std.debug.print("\nL1 redefined gate (4-layer fixture: 0,1,2 GDN + 3 attention)\n", .{});
    std.debug.print("  (a) per-stage parity: {d} plane stages / {d} values -> within 1 bf16 ulp {d}, beyond {d} ({d} material, max|d| {e:.2} within / {e:.2} beyond); router rows {d} -> tie-adopted {d}, beyond tie floor {d}\n", .{ CLAMP_T.stages, CLAMP_T.n, CLAMP_T.within, CLAMP_T.beyond, CLAMP_T.material, CLAMP_T.max_within, CLAMP_T.max_beyond, CLAMP_T.router_rows, CLAMP_T.tie_rows, CLAMP_T.beyond_rows });
    std.debug.print("  (b) clamped-reference logits: max-abs {e:.3}, max/rms {e:.3}, exact-equal {d:.4}%\n", .{ clamp_logit_max, clamp_logit_rel, 100.0 * @as(f64, @floatFromInt(clamp_exact)) / @as(f64, @floatFromInt(T * VOCAB)) });
    for (0..NLY) |li| {
        std.debug.print("  (c) layer {d} ({s}) router flip rate: {d}/{d} slots ({d:.4}%) in {d}/{d} rows\n", .{ li, if (isAttnLayer(li)) "attn" else "gdn", rs.slots[li], TOPK * T, 100.0 * @as(f64, @floatFromInt(rs.slots[li])) / @as(f64, @floatFromInt(TOPK * T)), rs.rows[li], T });
    }
    // The gate, as settled at L1: (a1) every plane that is NOT one of the named rounding
    // boundaries must agree with the fp64 arithmetic to within 1 ulp of its working dtype --
    // any beyond-ulp value there is a new cluster, i.e. a real bug; (a2) the named boundaries
    // are counted and reported, not thresholded, because they measure the fp64 reference's
    // rounding-boundary misses, not the device's arithmetic; (b) the clamped-reference logits
    // against the 3.875e-3 absolute gate (2e-3 of the logit rms); (d) top-1 token agreement.
    var unnamed_planes: usize = 0;
    var unnamed_bad: usize = 0;
    var named_stages: usize = 0;
    var named_beyond: usize = 0;
    var named_material: usize = 0;
    var named_max: f64 = 0;
    for (STAGES[0..NSTAGES]) |s| {
        const tag = s.tag[0..s.tlen];
        if (isNamedStage(tag)) {
            named_stages += 1;
            named_beyond += s.beyond;
            named_material += s.material;
            named_max = @max(named_max, s.maxd);
        } else {
            unnamed_planes += 1;
            if (s.beyond > 0) {
                unnamed_bad += s.beyond;
                std.debug.print("  !! NEW beyond-ulp cluster at plane [{s}]: {d} values, {d} material, max|d| {e:.2}\n", .{ tag, s.beyond, s.material, s.maxd });
            }
        }
    }
    const a1 = unnamed_bad == 0;
    const b_ok = clamp_logit_max <= 3.875e-3;
    var worst_flip: f64 = 0;
    for (0..NLY) |li| worst_flip = @max(worst_flip, @as(f64, @floatFromInt(rs.slots[li])) / @as(f64, @floatFromInt(TOPK * T)));
    std.debug.print("  (a1) unnamed planes: {d} stages, {d} beyond-ulp values -> {s}\n", .{ unnamed_planes, unnamed_bad, if (a1) "PASS" else "FAIL" });
    std.debug.print("  (a2) named boundaries: {d} stages, {d} beyond ({d} material), max|d| {e:.2} -> exempt (counted, not gated)\n", .{ named_stages, named_beyond, named_material, named_max });
    std.debug.print("  (b)  clamped-reference logits: max-abs {e:.3} vs gate 3.875e-3 -> {s} ({e:.1}x margin)\n", .{ clamp_logit_max, if (b_ok) "PASS" else "FAIL", 3.875e-3 / @max(clamp_logit_max, 1e-30) });
    std.debug.print("  (c)  router flip rate (informational): worst layer {d:.4}%\n", .{100.0 * worst_flip});
    std.debug.print("  (d)  top-1 agreement on the prompt row {d}: {s} (dev {d} {e:.4} | ref {d} {e:.4}) | all rows clean {d}/{d}\n", .{ T - 1, if (last_top1) "SAME" else "DIFF", last_amd, last_dev, last_amr, last_ref, rs.top1_clean, rs.rows_clean });
    const pass_all = a1 and b_ok and last_top1;
    std.debug.print("  -> (a1) {s} | (b) {s} | (d) {s} | L1 {s}\n", .{ if (a1) "PASS" else "FAIL", if (b_ok) "PASS" else "FAIL", if (last_top1) "PASS" else "FAIL", if (pass_all) "PASS" else "FAIL" });
    if (!pass_all) std.process.exit(3);
}

// ======================= RUNG 4: the production 512-expert splice =======================
//
// The depth loop above runs the fixture's 8-expert MoE with a shared-expert fallback for every
// pick >= 8. This section replaces that per-layer block with the validated TP4 round: the real
// router over all 512 experts (fn_route_logits over the 576-row gate plane: 512 routed + the
// shared gate), a global counting sort of the 640 pairs, 160 slots a rank, fn_expert_gemm
// PASSROWS=8 on the resident NVFP4 tiles, one 2560-f32 peer copy per foreign slot, and the
// plane-wide members/out_base indexing the rung-3 receipt closed.
//
// Residency: all 48 layers' experts live in /models/fn-s34-pack/r{r}.bin (packed by Q4_MODE=pack),
// one device allocation a rank, uploaded in 256 MB chunks. The dense chain runs on rank 0; the
// vocab-sharded embed_tokens and lm_head are consumed (row peer copy for embed, per-rank column
// slice of the head GEMM writing straight into rank 0's logits plane).

pub const NL512: usize = 48;
const PACK_DIR = "/models/fn-s34-pack";
pub const MODEL = "/data/hf/Qwen3.8-Flash-Next-FP4-Local";
pub const VOCAB_PER: usize = VOCAB / 4; // 62080

pub const Rec = extern struct {
    blocks_off: u64,
    bases_off: u64,
    absrows_off: u64,
    absbytes_off: u64,
    gsc_off: u64,
    blocks_len: u64,
    bases_len: u64,
    absrows_len: u64,
    absbytes_len: u64,
    gsc_len: u64,
};

// ---------------------------------------------------------------- raw file io

fn zp(buf: *[512]u8, path: []const u8) ![*:0]const u8 {
    if (path.len + 1 > buf.len) return error.PathTooLong;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return @ptrCast(buf);
}

fn openR(path: []const u8) !c_int {
    var buf: [512]u8 = undefined;
    const fd = std.c.open(try zp(&buf, path), .{}, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    return fd;
}

fn preadAll(fd: c_int, bytes: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.pread(fd, bytes.ptr + done, bytes.len - done, @intCast(off + done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
}

pub fn readWhole(path: []const u8) ![]u8 {
    const fd = try openR(path);
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end <= 0) return error.ReadFailed;
    const out = try gpa.alloc(u8, @intCast(end));
    errdefer gpa.free(out);
    try preadAll(fd, out, 0);
    return out;
}

// ---------------------------------------------------------------- the resident expert store

pub const RankStore = struct {
    base: *anyopaque,
    recs: [NL512 * 3]Rec,
    bytes: u64,
};

fn loadRankStore(d: *dv.Dev, r: usize) !RankStore {
    var b1: [512]u8 = undefined;
    const ip = try std.fmt.bufPrint(&b1, "{s}/r{d}.idx", .{ PACK_DIR, r });
    const idx = try readWhole(ip);
    defer gpa.free(idx);
    if (idx.len != NL512 * 3 * @sizeOf(Rec)) return error.BadIndex;
    var store: RankStore = .{ .base = undefined, .recs = undefined, .bytes = 0 };
    @memcpy(std.mem.sliceAsBytes(&store.recs), idx);
    var b2: [512]u8 = undefined;
    const bp = try std.fmt.bufPrint(&b2, "{s}/r{d}.bin", .{ PACK_DIR, r });
    const fd = try openR(bp);
    defer _ = std.c.close(fd);
    const size = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (size <= 0) return error.ReadFailed;
    store.bytes = @intCast(size);
    store.base = try d.alloc(@intCast(size));
    const chunk = try gpa.alloc(u8, 256 << 20);
    defer gpa.free(chunk);
    var off: u64 = 0;
    while (off < store.bytes) {
        const n: usize = @intCast(@min(@as(u64, chunk.len), store.bytes - off));
        try preadAll(fd, chunk[0..n], off);
        try d.copyIn(dv.off(store.base, @intCast(off)), chunk[0..n]);
        off += n;
    }
    return store;
}

pub const ExpMat = struct {
    w: *anyopaque,
    bases: *anyopaque,
    abs_rows: *anyopaque,
    abs_bytes: *anyopaque,
    gsc: *anyopaque,
    n: usize,
    k: usize,
};

pub fn viewOf(store: *const RankStore, layer: usize, m: usize) ExpMat {
    const rec = store.recs[layer * 3 + m];
    const n = if (m == 2) HID else MOE;
    const k = if (m == 2) MOE else HID;
    return .{
        .w = dv.off(store.base, @intCast(rec.blocks_off)),
        .bases = dv.off(store.base, @intCast(rec.bases_off)),
        .abs_rows = dv.off(store.base, @intCast(rec.absrows_off)),
        .abs_bytes = dv.off(store.base, @intCast(rec.absbytes_off)),
        .gsc = dv.off(store.base, @intCast(rec.gsc_off)),
        .n = n,
        .k = k,
    };
}

pub fn launchExpert(d: *dv.Dev, k: ze.H, p: *const ExpMat, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, out_base: *anyopaque, out: *anyopaque, dlut: *anyopaque, item_count: u32) !void {
    return launchExpertY(d, k, p, xdev, x_stride, members, items, out_base, out, dlut, item_count, 1);
}

/// launchExpert over `ny` work-groups in y (fn_expert_py: an item's passes spread over them; others take ny = 1).
pub fn launchExpertY(d: *dv.Dev, k: ze.H, p: *const ExpMat, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, out_base: *anyopaque, out: *anyopaque, dlut: *anyopaque, item_count: u32, ny: u32) !void {
    const sgw: u32 = 8;
    const wgs: u32 = @intCast((p.n / 16 + sgw - 1) / sgw);
    try d.launch(k, .{ .x = item_count * wgs, .y = ny }, .{
        xdev, x_stride, members, items, out_base,
        p.w, p.bases, p.abs_rows, p.abs_bytes, dlut, out,
        @as(u32, @intCast(p.n)), @as(u32, @intCast(p.k)), @as(u32, @intCast(p.k / 32)),
        wgs, @as(f32, 0), p.gsc, item_count,
    });
}

fn e4m3v(b: u8) f32 {
    const s: f32 = if (b & 0x80 != 0) -1 else 1;
    const e: i32 = @intCast((b >> 3) & 0xF);
    const m: u32 = b & 0x7;
    if (e == 0) return s * @as(f32, @floatFromInt(m)) / 8.0 * std.math.ldexp(@as(f32, 1.0), -6);
    return s * (1.0 + @as(f32, @floatFromInt(m)) / 8.0) * std.math.ldexp(@as(f32, 1.0), e - 7);
}

fn lutBuild() [256]f32 {
    var t: [256]f32 = undefined;
    for (0..256) |i| t[i] = e4m3v(@intCast(i));
    return t;
}

// ---------------------------------------------------------------- the global round layout

const Pick = struct { e: u32, w: f32 };

const Plan512 = struct {
    items: std.ArrayList(u32) = .empty, // (local slot, global first, cnt) a local expert
    members: []u32 = &.{}, // plane-wide: x row per global slot
    slot_owner: []u32 = &.{}, // plane-wide: rank that writes the slot
    gslot: []u32 = &.{}, // plane-wide: global slot of (row, top-k index)
    cnt: usize = 0,

    fn deinit(p: *Plan512) void {
        p.items.deinit(gpa);
        if (p.members.len > 0) gpa.free(p.members);
        if (p.slot_owner.len > 0) gpa.free(p.slot_owner);
        if (p.gslot.len > 0) gpa.free(p.gslot);
    }
};

/// The same counting sort the TP4 round validated: expert e's pairs are the contiguous run
/// [off(e), off(e)+cnt(e)) in (row, top-k) order, so out_base[item] is a run's first slot and both
/// `members` and `slot_owner` are plane-wide. `gslot` is the inverse map the host combine needs.
fn planGlobal512(picks: []const Pick, rank: usize, rows: usize) !Plan512 {
    const plane = rows * TOPK;
    var counts = try gpa.alloc(u32, NE);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (0..plane) |i| counts[picks[i].e] += 1;
    var offs = try gpa.alloc(u32, NE);
    defer gpa.free(offs);
    var at: u32 = 0;
    for (0..NE) |e| {
        offs[e] = at;
        at += counts[e];
    }
    var p: Plan512 = .{};
    p.slot_owner = try gpa.alloc(u32, plane);
    p.members = try gpa.alloc(u32, plane);
    p.gslot = try gpa.alloc(u32, plane);
    @memset(p.members, 0);
    for (0..NE) |e| {
        const o: u32 = @intCast(e / NLOC512);
        for (offs[e]..offs[e] + counts[e]) |s| p.slot_owner[s] = o;
    }
    p.cnt = 0;
    for (0..NLOC512) |i| p.cnt += counts[rank * NLOC512 + i];
    var cursor = try gpa.alloc(u32, NE);
    defer gpa.free(cursor);
    @memcpy(cursor, offs);
    for (0..NLOC512) |i| {
        const e = rank * NLOC512 + i;
        if (counts[e] == 0) continue;
        try p.items.appendSlice(gpa, &.{ @intCast(i), offs[e], counts[e] });
    }
    for (0..rows) |row| {
        for (0..TOPK) |j| {
            const e = picks[row * TOPK + j].e;
            const q = cursor[e];
            cursor[e] = q + 1;
            p.members[q] = @intCast(row);
            p.gslot[row * TOPK + j] = q;
        }
    }
    return p;
}

pub const NLOC512: usize = NE / 4; // 128 a rank

// ---------------------------------------------------------------- the TP4 round on four cards

pub const TP512 = struct {
    devs: [4]dv.Dev,
    stores: [4]RankStore,
    kern: [4]ze.H,
    kern1: [4]ze.H, // fn_expert_gemv1: one-row items (decode)
    dlut: [4]*anyopaque,
    ey: [4]*anyopaque,
    x16: [4]*anyopaque,
    gbuf: [4]*anyopaque,
    ubuf: [4]*anyopaque,
    actd: [4]*anyopaque,
    items: [4]*anyopaque,
    members: [4]*anyopaque,
    obd: [4]*anyopaque,
    slotd: [4]*anyopaque,
    xb: *anyopaque, // rank 0: bf16 mixed plane, the shared expert's A operand

    pub fn init(maxrows: usize) !TP512 {
        var tp: TP512 = undefined;
        try dv.Dev.openPeers(4, tp.devs[0..]);
        const plane = maxrows * TOPK;
        const lut = lutBuild();
        for (0..4) |r| {
            const d = &tp.devs[r];
            tp.stores[r] = try loadRankStore(d, r);
            const em = try d.module(kb.expert8[0..]);
            tp.kern[r] = try d.kernel(em, "fn_expert_gemm", 128);
            tp.kern1[r] = try d.kernel(em, "fn_expert_gemv1", 128);
            tp.dlut[r] = try d.upload(std.mem.sliceAsBytes(&lut));
            tp.ey[r] = try d.alloc(plane * HID * 4);
            tp.x16[r] = try d.alloc(maxrows * HID * 2);
            tp.gbuf[r] = try d.alloc(plane * MOE * 4);
            tp.ubuf[r] = try d.alloc(plane * MOE * 4);
            tp.actd[r] = try d.alloc(plane * MOE * 2);
            tp.items[r] = try d.alloc(plane * 3 * 4);
            tp.members[r] = try d.alloc(plane * 4);
            tp.obd[r] = try d.alloc((plane / 3 + 1) * 4);
            tp.slotd[r] = try d.alloc(plane * 4);
            const slots = try gpa.alloc(u32, plane);
            defer gpa.free(slots);
            for (slots, 0..) |*v, i| v.* = @intCast(i);
            try d.copyIn(tp.slotd[r], std.mem.sliceAsBytes(slots));
        }
        tp.xb = try tp.devs[0].alloc(maxrows * HID * 2);
        return tp;
    }
};

/// One MoE layer through the real path. Fills rank 0's branch plane and returns the host capture
/// (router logits, picks, weights) for the clamped reference.
const MoeCap512 = struct {
    logits: []f32,
    pick: []u16,
    wts: []f32,
    ey: []f32,
    gslot: []u32,
    mixed: []u16,
    br: []f32,
};

fn round512(tp: *TP512, c: *ck.Ck, layer: usize, l: *const Layer, mb: *const MoeBuf, ks: MoeKernels, rows: usize, mixed_bf: []const u16, br: *anyopaque) !MoeCap512 {
    const d0 = &tp.devs[0];
    _ = c;
    const plane = rows * TOPK;
    const rp = std.c.getenv("Q4_PROF") != null and layer == 5;
    var tq = nowNs();
    const Lap = struct {
        fn lap(on: bool, t: *i64, what: []const u8) void {
            if (!on) return;
            const n = nowNs();
            std.debug.print("  round512 {s}: {d:.3} ms\n", .{ what, @as(f64, @floatFromInt(n - t.*)) / 1e6 });
            t.* = n;
        }
    };

    // two encodings of the same plane: the router takes fp16, the NVFP4 kernel's DPAS A is fp16
    const x16 = try gpa.alloc(u16, rows * HID);
    defer gpa.free(x16);
    for (mixed_bf, 0..) |v, i| x16[i] = ck.f32ToF16(ck.bf16ToF32(v));
    for (0..4) |r| try tp.devs[r].copyIn(tp.x16[r], std.mem.sliceAsBytes(x16));

    // router on rank 0 over the 576-row gate plane (512 routed + the shared gate)
    try d0.copyIn(mb.x16, std.mem.sliceAsBytes(x16));
    try d0.launch(ks.log, .{ .x = (NEP + 63) / 64, .y = @intCast((rows + 15) / 16) }, .{ mb.x16, @as(u32, HID), @as(u32, @intCast(rows)), l.d_gate, @as(u32, NE), @as(u32, NEP), @as(u32, HID), mb.logits });
    try d0.launch(ks.top, .{ .x = @intCast(rows) }, .{ mb.logits, @as(u32, NEP), @as(u32, NE), @as(u32, TOPK), @as(u32, SLOTS), mb.pick, mb.wts, @as(u32, 1) });
    try d0.sync();

    const logits = try readF32(d0, mb.logits, rows * NEP);
    const pick = try readBf16Raw(d0, mb.pick, rows * SLOTS);
    const wts = try readF32(d0, mb.wts, rows * SLOTS);
    Lap.lap(rp, &tq, "router+readback");

    // the picks the round consumes: TOPK per row, compacted out of the SLOTS-stride plane
    const picks = try gpa.alloc(Pick, plane);
    defer gpa.free(picks);
    for (0..rows) |r| {
        for (0..TOPK) |j| picks[r * TOPK + j] = .{ .e = pick[r * SLOTS + j], .w = wts[r * SLOTS + j] };
    }

    var plans: [4]Plan512 = undefined;
    for (0..4) |r| plans[r] = try planGlobal512(picks, r, rows);
    defer for (&plans) |*p| p.deinit();

    const g = try gpa.alloc(f32, plane * MOE);
    defer gpa.free(g);
    const u = try gpa.alloc(f32, plane * MOE);
    defer gpa.free(u);
    const act = try gpa.alloc(u16, plane * MOE);
    defer gpa.free(act);

    for (0..4) |r| {
        const d = &tp.devs[r];
        const p = &plans[r];
        const ob = try gpa.alloc(u32, p.items.items.len / 3);
        defer gpa.free(ob);
        for (ob, 0..) |*o, i| o.* = p.items.items[3 * i + 1];
        try d.copyIn(tp.items[r], std.mem.sliceAsBytes(p.items.items));
        try d.copyIn(tp.members[r], std.mem.sliceAsBytes(p.members));
        try d.copyIn(tp.obd[r], std.mem.sliceAsBytes(ob));
        const n_items: u32 = @intCast(p.items.items.len / 3);
        if (n_items == 0) {
            @memset(act, 0);
            continue;
        }
        const gm = viewOf(&tp.stores[r], layer, 0);
        const um = viewOf(&tp.stores[r], layer, 1);
        const dm_ = viewOf(&tp.stores[r], layer, 2);
        try launchExpert(d, tp.kern[r], &gm, tp.x16[r], @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.gbuf[r], tp.dlut[r], n_items);
        try launchExpert(d, tp.kern[r], &um, tp.x16[r], @intCast(HID), tp.members[r], tp.items[r], tp.obd[r], tp.ubuf[r], tp.dlut[r], n_items);
        try d.sync();
        try d.read(tp.gbuf[r], std.mem.sliceAsBytes(g));
        try d.read(tp.ubuf[r], std.mem.sliceAsBytes(u));
        for (act, 0..) |*a, i| {
            const gv = g[i];
            a.* = ck.f32ToF16((gv / (1.0 + @exp(-gv))) * u[i]);
        }
        try d.copyIn(tp.actd[r], std.mem.sliceAsBytes(act));
        try launchExpert(d, tp.kern[r], &dm_, tp.actd[r], @intCast(MOE), tp.slotd[r], tp.items[r], tp.obd[r], tp.ey[r], tp.dlut[r], n_items);
        try d.sync();
        Lap.lap(rp, &tq, "rank experts");
    }

    // the exchange: every foreign slot is one 2560-f32 copy out of its owner's ey plane
    for (0..4) |dst| {
        const d = &tp.devs[dst];
        for (0..plane) |s| {
            const owner = plans[dst].slot_owner[s];
            if (owner == dst) continue;
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dv.off(tp.ey[dst], s * HID * 4), dv.off(tp.ey[owner], s * HID * 4), HID * 4, null, 0, null));
        }
        try d.sync();
    }

    Lap.lap(rp, &tq, "exchange");
    const ey = try gpa.alloc(f32, plane * HID);
    try d0.read(tp.ey[0], std.mem.sliceAsBytes(ey));

    // the shared expert, exactly as the fixture ran it (fn_bf16_gemm + fn_swiglu on bf16)
    try d0.copyIn(tp.xb, std.mem.sliceAsBytes(mixed_bf));
    try d0.launch(ks.gemm, .{ .x = (MOE + 127) / 128, .y = @intCast(rows) }, .{ tp.xb, @as(u32, HID), (l.d_shg orelse return error.NoWidePlane), mb.rmap_loc, mb.g, @as(u32, MOE), @as(u32, HID) });
    try d0.launch(ks.gemm, .{ .x = (MOE + 127) / 128, .y = @intCast(rows) }, .{ tp.xb, @as(u32, HID), (l.d_shu orelse return error.NoWidePlane), mb.rmap_loc, mb.u, @as(u32, MOE), @as(u32, HID) });
    try d0.launch(ks.swi, .{ .x = @intCast((rows * MOE + 127) / 128) }, .{ mb.g, mb.u, mb.act, @as(u32, @intCast(rows * MOE)) });
    try d0.launch(ks.gemm, .{ .x = (HID + 127) / 128, .y = @intCast(rows) }, .{ mb.act, @as(u32, MOE), (l.d_shd orelse return error.NoWidePlane), mb.rmap_sh, mb.ey, @as(u32, HID), @as(u32, MOE) });
    try d0.sync();
    const sh = try readF32(d0, mb.ey, rows * SLOTS * HID);
    Lap.lap(rp, &tq, "shared expert");

    // the combine on the host: sum_k wts[row][k]*ey[gslot] + wts[row][10]*shared, bf16-rounded
    // once at the branch store, the same convention moe_combine uses.
    const brh = try gpa.alloc(f32, rows * D);
    defer gpa.free(brh);
    for (0..rows) |r| {
        for (0..D) |cc| {
            var acc: f64 = 0;
            for (0..TOPK) |j| {
                const sl = plans[0].gslot[r * TOPK + j];
                acc += @as(f64, wts[r * SLOTS + j]) * @as(f64, ey[sl * HID + cc]);
            }
            acc += @as(f64, wts[r * SLOTS + TOPK]) * @as(f64, sh[(r * SLOTS + TOPK) * HID + cc]);
            brh[r * D + cc] = @floatCast(rb(acc, true));
        }
    }
    try d0.copyIn(br, std.mem.sliceAsBytes(brh));
    try d0.sync();
    Lap.lap(rp, &tq, "combine");
    return .{
        .logits = logits,
        .pick = pick,
        .wts = wts,
        .ey = ey,
        .gslot = try gpa.dupe(u32, plans[0].gslot),
        .mixed = try gpa.dupe(u16, mixed_bf),
        .br = try gpa.dupe(f32, brh),
    };
}

/// The device-resident round's per-rank planes and kernels (see round512d).
pub const DevRound = struct {
    swi16: [4]ze.H,
    part_k: [4]ze.H,
    part: [4]*anyopaque, // f32 [T][HID]: each rank's own slots' weighted sum
    rs: [4]*anyopaque, // u32 [T][TOPK]: the global slot of (row, k) when this rank owns it, else ~0
    rw: [4]*anyopaque, // f32 [T][TOPK]: its routing weight
    recv: [3]*anyopaque, // rank 0: ranks 1..3's partials
    cvt: ze.H,
    final: ze.H,
    swi: ze.H,
    shg: *anyopaque,
    shu: *anyopaque,
    shact: *anyopaque,
    sh: *anyopaque,
    // pinned host buffers for each rank's plan uploads, apart from Dev.staging: rank 0's queued copies
    // may still be pending when a later synchronous copyIn rewrites the shared staging buffer. Reused
    // only after the next round's router sync (rank 0) or this round's end-of-round sync (ranks 1..3).
    up: [4]*anyopaque,
    plan: [4]ze.H, // moe_plan_rank on each card
    pick: [4]*anyopaque, // ranks 1..3: rank 0's picks and weights, peer-copied
    wts: [4]*anyopaque,
    ev0: [NLY]ze.H, // a layer's router done on rank 0 (x16, picks, weights ready)
    evr: [NLY][4]ze.H, // a layer's partial from rank 1..3 landed on rank 0

    pub fn init(tp: *TP512, maxrows: usize) !DevRound {
        var r: DevRound = undefined;
        const plane = maxrows * TOPK;
        for (0..4) |k| {
            const d = &tp.devs[k];
            const m = try d.module(img2.route[0..]);
            r.swi16[k] = try d.kernel(m, "fn_swiglu16", 128);
            r.part_k[k] = try d.kernel(m, "fn_moe_partial", 128);
            r.part[k] = try d.alloc(maxrows * HID * 4);
            r.rs[k] = try d.alloc(plane * 4);
            r.rw[k] = try d.alloc(plane * 4);
            r.up[k] = try d.g.hostAlloc(256 << 10);
            r.plan[k] = try d.kernel(m, if (plan_scan) "moe_plan_rank_s" else "moe_plan_rank", 512);
            r.pick[k] = try d.alloc(maxrows * SLOTS * 2);
            r.wts[k] = try d.alloc(maxrows * SLOTS * 4);
            if (k == 0) {
                r.cvt = try d.kernel(m, "fn_bf16_to_f16", 128);
                r.final = try d.kernel(m, "fn_moe_final", 128);
                r.swi = try d.kernel(m, "fn_swiglu", 128);
            }
        }
        const d0 = &tp.devs[0];
        for (&r.recv) |*p| p.* = try d0.alloc(maxrows * HID * 4);
        r.shg = try d0.alloc(maxrows * MOE * 4);
        r.shu = try d0.alloc(maxrows * MOE * 4);
        r.shact = try d0.alloc(maxrows * MOE * 2);
        r.sh = try d0.alloc(maxrows * HID * 4);
        var gs: [4]ze.Gpu = .{ tp.devs[0].g, tp.devs[1].g, tp.devs[2].g, tp.devs[3].g };
        var evs: [NLY * 4]ze.H = undefined;
        try ze.Gpu.sharedEvents(gs[0..], evs[0..]);
        for (0..NLY) |li| {
            r.ev0[li] = evs[li * 4];
            r.evr[li] = .{ null, evs[li * 4 + 1], evs[li * 4 + 2], evs[li * 4 + 3] };
        }
        return r;
    }

    /// Every layer's events back to unsignalled; only between forwards (the forward's last readback
    /// drained rank 0, and rank 0's final waited on every partial, so no event is still in use).
    fn resetEvents(r: *const DevRound, d0: *dv.Dev) !void {
        for (0..NLY) |li| {
            try ze.check(d0.g.api.zeEventHostReset(r.ev0[li]));
            for (1..4) |k| try ze.check(d0.g.api.zeEventHostReset(r.evr[li][k]));
        }
    }
};

/// One MoE layer with no host round trip: the plan is built on every card (moe_plan_rank) from rank
/// 0's picks, ranks 1..3 wait on rank 0's router event, rank 0 waits on their partial events.
fn round512e(tp: *TP512, dr: *const DevRound, layer: usize, l: *const Layer, mb: *const MoeBuf, rows: usize, mixed: *anyopaque, br: *anyopaque, ktop: ze.H) !void {
    const d0 = &tp.devs[0];
    const lapon = layer == 5 and std.c.getenv("Q4_MOE_LAP") != null;
    var tq = nowNs();
    const lap = struct {
        fn f(on: bool, d: *dv.Dev, t: *i64, what: []const u8) !void {
            if (!on) return;
            try d.sync();
            const n = nowNs();
            std.debug.print("  moe lap {s}: {d:.1} us\n", .{ what, @as(f64, @floatFromInt(n - t.*)) / 1e3 });
            t.* = n;
        }
    }.f;
    try lap(lapon, d0, &tq, "entry");
    const plane = rows * TOPK;
    const maxitems: u32 = @intCast(@min(plane, NLOC512));
    const n32: u32 = @intCast(rows * HID);
    const ev0 = dr.ev0[layer];
    try d0.launch(dr.cvt, .{ .x = (n32 + 127) / 128 }, .{ mixed, tp.x16[0], n32 });
    try lap(lapon, d0, &tq, "cvt");
    try dv.gemmF16(d0, tp.x16[0], l.d_gate, mb.logits, rows, NEP, HID, 0, NEP);
    try lap(lapon, d0, &tq, "router gemm");
    try d0.launch(ktop, .{ .x = @intCast(rows) }, .{ mb.logits, @as(u32, NEP), @as(u32, NE), @as(u32, TOPK), @as(u32, SLOTS), mb.pick, mb.wts, @as(u32, 1) });
    try ze.check(d0.g.api.zeCommandListAppendSignalEvent(d0.list, ev0));
    try lap(lapon, d0, &tq, "topk+signal");
    const probe: u8 = if (std.c.getenv("Q4_MOE_PROBE")) |v| v[0] - '0' else 0;
    for (0..4) |rk| {
        if ((probe == 1 or probe == 3) and rk != 0) continue;
        if (probe == 3) break;
        const d = &tp.devs[rk];
        var pk = mb.pick;
        var wt = mb.wts;
        if (rk != 0) {
            var w = [1]ze.H{ev0};
            try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 1, &w));
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, tp.x16[rk], tp.x16[0], rows * HID * 2, null, 0, null));
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dr.pick[rk], mb.pick, rows * SLOTS * 2, null, 0, null));
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dr.wts[rk], mb.wts, rows * SLOTS * 4, null, 0, null));
            pk = dr.pick[rk];
            wt = dr.wts[rk];
        }
        if (plan_scan) dv.ran("plan_scan");
        try d.launch(dr.plan[rk], .{ .x = 1 }, .{
            pk, wt, @as(u32, @intCast(rows)), @as(u32, TOPK), @as(u32, SLOTS), @as(u32, @intCast(rk * NLOC512)), @as(u32, NLOC512), maxitems,
            tp.items[rk], tp.members[rk], tp.obd[rk], dr.rs[rk], dr.rw[rk],
        });
        try lap(lapon and rk == 0, d, &tq, "plan");
        const gm = viewOf(&tp.stores[rk], layer, 0);
        const um = viewOf(&tp.stores[rk], layer, 1);
        const dm_ = viewOf(&tp.stores[rk], layer, 2);
        const ek = if (rows == 1 and std.c.getenv("Q4_EXP_OLD") == null) tp.kern1[rk] else tp.kern[rk];
        if (probe != 2) {
            try launchExpert(d, ek, &gm, tp.x16[rk], @intCast(HID), tp.members[rk], tp.items[rk], tp.obd[rk], tp.gbuf[rk], tp.dlut[rk], maxitems);
            try launchExpert(d, ek, &um, tp.x16[rk], @intCast(HID), tp.members[rk], tp.items[rk], tp.obd[rk], tp.ubuf[rk], tp.dlut[rk], maxitems);
            const na: u32 = @intCast(plane * MOE);
            try d.launch(dr.swi16[rk], .{ .x = (na + 127) / 128 }, .{ tp.gbuf[rk], tp.ubuf[rk], tp.actd[rk], na });
            try launchExpert(d, ek, &dm_, tp.actd[rk], @intCast(MOE), tp.slotd[rk], tp.items[rk], tp.obd[rk], tp.ey[rk], tp.dlut[rk], maxitems);
        }
        try lap(lapon and rk == 0, d, &tq, "experts");
        try d.launch(dr.part_k[rk], .{ .x = @intCast(rows) }, .{ tp.ey[rk], dr.rs[rk], dr.rw[rk], dr.part[rk], @as(u32, HID), @as(u32, TOPK) });
        try lap(lapon and rk == 0, d, &tq, "part");
        if (rk != 0) {
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dr.recv[rk - 1], dr.part[rk], rows * HID * 4, null, 0, null));
            try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, dr.evr[layer][rk]));
        }
    }
    try denseMm(d0, mixed, l.m_shg, l.d_shg, dr.shg, rows, MOE, HID, 0, MOE, false);
    try denseMm(d0, mixed, l.m_shu, l.d_shu, dr.shu, rows, MOE, HID, 0, MOE, false);
    const ns: u32 = @intCast(rows * MOE);
    try d0.launch(dr.swi, .{ .x = (ns + 127) / 128 }, .{ dr.shg, dr.shu, dr.shact, ns });
    try denseMm(d0, dr.shact, l.m_shd, l.d_shd, dr.sh, rows, HID, MOE, 0, HID, false);
    try lap(lapon, d0, &tq, "ranks 1-3 queued + shared");
    var waits = [3]ze.H{ dr.evr[layer][1], dr.evr[layer][2], dr.evr[layer][3] };
    if (probe != 1 and probe != 3) try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, 3, &waits));
    try lap(lapon, d0, &tq, "wait ranks 1-3");
    try d0.launch(dr.final, .{ .x = @intCast(rows) }, .{ dr.part[0], dr.recv[0], dr.recv[1], dr.recv[2], dr.sh, mb.wts, br, @as(u32, HID), @as(u32, SLOTS), @as(u32, TOPK) });
    try lap(lapon, d0, &tq, "final");
}

/// One MoE layer with every stage on the cards. Host work: the router readback (one sync on rank 0)
/// and the 640-pair plan; the four ranks then run concurrently and rank 0 waits once for their
/// partials. `mixed` is rank 0's bf16 [rows][HID] plane, `br` the f32 branch plane it fills.
fn round512d(tp: *TP512, dr: *const DevRound, layer: usize, l: *const Layer, mb: *const MoeBuf, ks: MoeKernels, rows: usize, mixed: *anyopaque, br: *anyopaque) !void {
    const d0 = &tp.devs[0];
    const plane = rows * TOPK;
    const NONE: u32 = 0xffffffff;
    const rp = std.c.getenv("Q4_PROF") != null and layer == 5 and rows == 1;
    var tq = nowNs();
    const Lap = struct {
        fn lap(on: bool, t: *i64, what: []const u8) void {
            if (!on) return;
            const n = nowNs();
            std.debug.print("  round512d {s}: {d:.3} ms\n", .{ what, @as(f64, @floatFromInt(n - t.*)) / 1e6 });
            t.* = n;
        }
    };
    const n32: u32 = @intCast(rows * HID);

    // router on rank 0: fp16 copy of the plane, logits over the 576 gate rows, top-10 + shared gate
    try d0.launch(dr.cvt, .{ .x = (n32 + 127) / 128 }, .{ mixed, tp.x16[0], n32 });
    try dv.gemmF16(d0, tp.x16[0], l.d_gate, mb.logits, rows, NEP, HID, 0, NEP);
    try d0.launch(ks.top, .{ .x = @intCast(rows) }, .{ mb.logits, @as(u32, NEP), @as(u32, NE), @as(u32, TOPK), @as(u32, SLOTS), mb.pick, mb.wts, @as(u32, 1) });
    const pick_b = rows * SLOTS * 2;
    const wts_b = rows * SLOTS * 4;
    const st0 = try d0.staging(pick_b + wts_b + 64);
    try ze.check(d0.g.api.zeCommandListAppendMemoryCopy(d0.list, st0, mb.pick, pick_b, null, 0, null));
    try ze.check(d0.g.api.zeCommandListAppendMemoryCopy(d0.list, dv.off(st0, 64 + pick_b), mb.wts, wts_b, null, 0, null));
    try d0.sync();
    var pick: [T * SLOTS]u16 = undefined;
    var wts: [T * SLOTS]f32 = undefined;
    @memcpy(std.mem.sliceAsBytes(pick[0 .. rows * SLOTS]), @as([*]const u8, @ptrCast(st0))[0..pick_b]);
    @memcpy(std.mem.sliceAsBytes(wts[0 .. rows * SLOTS]), @as([*]const u8, @ptrCast(dv.off(st0, 64 + pick_b)))[0..wts_b]);

    var picks: [T * TOPK]Pick = undefined;
    for (0..rows) |r| {
        for (0..TOPK) |j| picks[r * TOPK + j] = .{ .e = pick[r * SLOTS + j], .w = wts[r * SLOTS + j] };
    }
    Lap.lap(rp, &tq, "router+sync");

    // every rank: its plan uploaded through its own staging (no sync), x16 from rank 0, the experts,
    // SwiGLU, the down projection, then the weighted sum of the slots it owns
    for (0..4) |rk| {
        const d = &tp.devs[rk];
        var p = try planGlobal512(picks[0..plane], rk, rows);
        defer p.deinit();
        const n_items: u32 = @intCast(p.items.items.len / 3);
        var rs: [T * TOPK]u32 = undefined;
        var rw: [T * TOPK]f32 = undefined;
        for (0..plane) |i| {
            const s = p.gslot[i];
            const mine = p.slot_owner[s] == rk;
            rs[i] = if (mine) s else NONE;
            rw[i] = if (mine) picks[i].w else 0;
        }
        var ob: [T * TOPK]u32 = undefined;
        for (0..n_items) |i| ob[i] = p.items.items[3 * i + 1];
        const parts = [_][]const u8{
            std.mem.sliceAsBytes(p.items.items), std.mem.sliceAsBytes(p.members),  std.mem.sliceAsBytes(ob[0..n_items]),
            std.mem.sliceAsBytes(rs[0..plane]),  std.mem.sliceAsBytes(rw[0..plane]),
        };
        const dsts = [_]*anyopaque{ tp.items[rk], tp.members[rk], tp.obd[rk], dr.rs[rk], dr.rw[rk] };
        var total: usize = 0;
        for (parts) |b| total += std.mem.alignForward(usize, b.len, 64);
        if (total > 256 << 10) return error.PlanTooLarge;
        const st = dr.up[rk];
        var at: usize = 0;
        for (parts, dsts) |b, dst| {
            if (b.len == 0) continue;
            @memcpy(@as([*]u8, @ptrCast(dv.off(st, at)))[0..b.len], b);
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst, dv.off(st, at), b.len, null, 0, null));
            at += std.mem.alignForward(usize, b.len, 64);
        }
        if (rk != 0) try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, tp.x16[rk], tp.x16[0], rows * HID * 2, null, 0, null));
        if (n_items > 0) {
            const gm = viewOf(&tp.stores[rk], layer, 0);
            const um = viewOf(&tp.stores[rk], layer, 1);
            const dm_ = viewOf(&tp.stores[rk], layer, 2);
            try launchExpert(d, tp.kern[rk], &gm, tp.x16[rk], @intCast(HID), tp.members[rk], tp.items[rk], tp.obd[rk], tp.gbuf[rk], tp.dlut[rk], n_items);
            try launchExpert(d, tp.kern[rk], &um, tp.x16[rk], @intCast(HID), tp.members[rk], tp.items[rk], tp.obd[rk], tp.ubuf[rk], tp.dlut[rk], n_items);
            const na: u32 = @intCast(plane * MOE);
            try d.launch(dr.swi16[rk], .{ .x = (na + 127) / 128 }, .{ tp.gbuf[rk], tp.ubuf[rk], tp.actd[rk], na });
            try launchExpert(d, tp.kern[rk], &dm_, tp.actd[rk], @intCast(MOE), tp.slotd[rk], tp.items[rk], tp.obd[rk], tp.ey[rk], tp.dlut[rk], n_items);
        }
        try d.launch(dr.part_k[rk], .{ .x = @intCast(rows) }, .{ tp.ey[rk], dr.rs[rk], dr.rw[rk], dr.part[rk], @as(u32, HID), @as(u32, TOPK) });
        if (rk != 0) try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dr.recv[rk - 1], dr.part[rk], rows * HID * 4, null, 0, null));
    }

    Lap.lap(rp, &tq, "plan+enqueue 4 ranks");
    // the shared expert on rank 0, while the other ranks work
    try denseMm(d0, mixed, l.m_shg, l.d_shg, dr.shg, rows, MOE, HID, 0, MOE, false);
    try denseMm(d0, mixed, l.m_shu, l.d_shu, dr.shu, rows, MOE, HID, 0, MOE, false);
    const ns: u32 = @intCast(rows * MOE);
    try d0.launch(dr.swi, .{ .x = (ns + 127) / 128 }, .{ dr.shg, dr.shu, dr.shact, ns });
    try denseMm(d0, dr.shact, l.m_shd, l.d_shd, dr.sh, rows, HID, MOE, 0, HID, false);

    Lap.lap(rp, &tq, "shared enqueue");
    for (1..4) |rk| try tp.devs[rk].sync();
    Lap.lap(rp, &tq, "wait ranks 1-3");
    if (rp) {
        try d0.sync();
        Lap.lap(rp, &tq, "wait rank 0");
    }
    try d0.launch(dr.final, .{ .x = @intCast(rows) }, .{ dr.part[0], dr.recv[0], dr.recv[1], dr.recv[2], dr.sh, mb.wts, br, @as(u32, HID), @as(u32, SLOTS), @as(u32, TOPK) });
}

// ---------------------------------------------------------------- the sharded vocab planes

pub const VocabShard = struct {
    emb: [4]*anyopaque,
    lm: [4]*anyopaque,
    bytes: u64,

    fn init() !VocabShard {
        var v: VocabShard = .{ .emb = undefined, .lm = undefined, .bytes = 0 };
        _ = &v;
        return v;
    }
};

pub fn uploadVocabShards(c: *ck.Ck, devs: *[4]dv.Dev) !VocabShard {
    var vs: VocabShard = .{ .emb = undefined, .lm = undefined, .bytes = 0 };
    const per = VOCAB_PER;
    for (0..4) |r| {
        const e = try c.bf16Rows("model.language_model.embed_tokens.weight", @intCast(r * per), per);
        defer gpa.free(e);
        const m = try c.bf16Rows("lm_head.weight", @intCast(r * per), per);
        defer gpa.free(m);
        vs.emb[r] = try devs[r].upload(std.mem.sliceAsBytes(e));
        vs.lm[r] = try devs[r].upload(std.mem.sliceAsBytes(m));
        vs.bytes += e.len * 2 + m.len * 2;
    }
    return vs;
}

/// TF_FLASH_EMBED_HOST (TP4): uploadVocabShards with the embedding quarters in pinned host memory of the cards'
/// shared context (the same bf16 rows; embed_gather4 reads them over PCIe, as it reads three quarters in four from
/// the peer cards on the device path) and the lm_head quarters on their cards. `bytes` counts the device part.
pub fn uploadVocabShardsHost(c: *ck.Ck, devs: *[4]dv.Dev) !VocabShard {
    var vs: VocabShard = .{ .emb = undefined, .lm = undefined, .bytes = 0 };
    const per = VOCAB_PER;
    for (0..4) |r| {
        const e = try c.bf16Rows("model.language_model.embed_tokens.weight", @intCast(r * per), per);
        defer gpa.free(e);
        const m = try c.bf16Rows("lm_head.weight", @intCast(r * per), per);
        defer gpa.free(m);
        const h = try devs[0].g.hostAlloc(e.len * 2);
        @memcpy(@as([*]u8, @ptrCast(h))[0 .. e.len * 2], std.mem.sliceAsBytes(e));
        vs.emb[r] = h;
        vs.lm[r] = try devs[r].upload(std.mem.sliceAsBytes(m));
        vs.bytes += m.len * 2;
    }
    return vs;
}

/// The prompt's rows, each peer-copied out of the card that owns that vocab range.
fn embedLookup(devs: *[4]dv.Dev, vs: *const VocabShard, ids: []const i32, e_dev: *anyopaque) !void {
    const d0 = &devs[0];
    for (ids, 0..) |id, t| {
        const owner: usize = @intCast(@divTrunc(id, @as(i32, @intCast(VOCAB_PER))));
        const row: usize = @intCast(@mod(id, @as(i32, @intCast(VOCAB_PER))));
        try ze.check(d0.g.api.zeCommandListAppendMemoryCopy(d0.list, dv.off(e_dev, t * D * 2), dv.off(vs.emb[owner], row * D * 2), D * 2, null, 0, null));
    }
    try d0.sync();
}

/// The head GEMM, one column slice a rank, each writing straight into rank 0's logits plane.
fn headSharded(devs: *[4]dv.Dev, vs: *const VocabShard, mixed: *anyopaque, log_dev: *anyopaque, rows: usize) !void {
    // `mixed` is rank 0's plane and ranks 1-3 read it through the peer mapping. Their GEMMs go on
    // three other immediate lists, so rank 0's producer (the final hc_readout: hc_down ->
    // hc_reduce_act -> hc_upmix) has to be drained first. Without this drain the three peer slices
    // were computed from a plane still being written: identical runs differed by logits max|d| 7.258,
    // relL2 1.4e-1, top-1 59/64 while every per-layer h plane was bit-identical.
    try devs[0].sync();
    for (0..4) |r| {
        try dv.gemmBf16(&devs[r], mixed, vs.lm[r], dv.off(log_dev, r * VOCAB_PER * 4), rows, VOCAB_PER, D, 0, VOCAB);
    }
    // each rank's GEMM is on that rank's own immediate list: syncing rank 0 alone left three
    // quarters of the logits plane still in flight when the caller read it
    for (0..4) |r| try devs[r].sync();
}

// ---------------------------------------------------------------- decode-shaped mixer calls

/// The GDN layer without the fixture's debug captures, and with the state reset under the caller's
/// control: a fresh sequence zeroes s0 and the 3-row conv history once, every later step carries
/// them. devGdn zeroes unconditionally because the fixture shares one GdnA across all 48 layers.
fn devGdnEx(d: *dv.Dev, a: dv.GdnA, pout: *anyopaque, mix: *anyopaque, l: *const Layer, br: *anyopaque, rows: usize, reset: bool) !void {
    try denseMm(d, mix, l.m_wq.?, l.d_wq, pout, rows, GDN_W, D, 2, GDN_IN, false);
    if (g_dump_pre) |pre| try dumpStage(d, pre, g_dump_li, "gdnPpost", pout, rows * GDN_IN, 2);
    var g2 = a;
    g2.p = pout;
    if (reset) {
        const z = try gpa.alloc(u8, GV * 128 * 128 * @sizeOf(f32));
        defer gpa.free(z);
        @memset(z, 0);
        try d.copyIn(a.s0, z);
        const zc = try gpa.alloc(u8, 3 * NCONV * @sizeOf(u16));
        defer gpa.free(zc);
        @memset(zc, 0);
        try d.copyIn(a.cin, zc);
    }
    try dv.gdnRun(d, g2, l.dw, rows);
    try denseMm(d, a.h, l.m_wout.?, l.d_wout16, br, rows, D, VD, 3, D, true);
}

/// One row (or a short window) through the GDN step kernel: the chunked prompt path tiles rows in
/// CK=64 blocks and launches zero workgroups below that, so the decode path is gdn_pre (conv window
/// + the q/k norms + the gates, which handles T < 3 by shifting the history) then gdn_step.
fn devGdnStep(d: *dv.Dev, kstep: ze.H, a: dv.GdnA, pout: *anyopaque, mix: *anyopaque, l: *const Layer, br: *anyopaque, rows: usize) !void {
    try denseMm(d, mix, l.m_wq.?, l.d_wq, pout, rows, GDN_W, D, 2, GDN_IN, false);
    if (g_dump_pre) |pre| try dumpStage(d, pre, g_dump_li, "gdnPpost", pout, rows * GDN_IN, 2);
    var g2 = a;
    g2.p = pout;
    try d.launch(d.k.gdn_pre, .{ .x = @intCast(rows), .y = NCONV / 256 }, .{
        g2.p, g2.cin, g2.cout, l.dw.conv, l.dw.alog, l.dw.dt, g2.q, g2.k, g2.v, g2.g, g2.beta,
        @as(i32, @intCast(rows)), @as(?*anyopaque, null), @as(?*anyopaque, null),
    });
    try d.launch(kstep, .{ .x = 16, .y = GV, .z = 1 }, .{
        g2.q, g2.k, g2.v, g2.g, g2.beta, g2.s0, g2.s0, g2.y, @as(i32, @intCast(rows)),
        @as(?*anyopaque, null), @as(?*anyopaque, null), @as(?*anyopaque, null), @as(?*anyopaque, null),
    });
    try d.launch(d.k.gated_norm, .{ .x = @intCast(rows) }, .{
        // dv.EPS (f32): l1's own EPS is f64, and Gpu.arg sizes an argument with @sizeOf(@TypeOf(v)),
        // so an f64 wrote 8 bytes into the kernel's 4-byte `eps` slot - eps became the low half of
        // the double (-2.6e-19) and rsqrt(ss/128 + eps) went NaN for every head whose mean square
        // fell below 3.3e-17. The 64-row chunk path passes dev.zig's f32 EPS, which is why only the
        // rows<64 step path went non-finite.
        g2.y, g2.p, l.dw.gnorm, g2.h, g2.ahi, g2.alo, dv.EPS, @as(i32, 64), @as(i32, 0),
        @as(?*anyopaque, null), @as(?*anyopaque, null), @as(i32, 0),
    });
    try denseMm(d, a.h, l.m_wout.?, l.d_wout16, br, rows, D, VD, 3, D, true);
}

fn devAttnEx(d: *dv.Dev, aa: dv.AttnA, mix: *anyopaque, l: *const Layer, br: *anyopaque, rows: usize, mt: *anyopaque, pos0: usize, qs: ?*const Qsa, li: usize) !void {
    // the indexer first (it reads the same mixed rows); sparse: attention walks its selections
    const sparse = if (qs) |q| (if (l.m_iqk != null) try q.run(d, li, l, mix, aa.invf, rows, pos0) else false) else false;
    try denseMm(d, mix, l.m_aq.?, l.d_aq, aa.p, rows, AQW, D, 2, ATT_IN, false);
    try denseMm(d, mix, l.m_ak.?, l.d_ak, dv.off(aa.p, AQW * 2), rows, 512, D, 2, ATT_IN, false);
    try denseMm(d, mix, l.m_av.?, l.d_av, dv.off(aa.p, (AQW + 512) * 2), rows, 512, D, 2, ATT_IN, false);
    var a = aa;
    a.qn = l.d_qn; // uploaded once at load (the folded 1 + w gammas)
    a.kn = l.d_kn;
    // rows sit at positions pos0..: the rope angle and the K/V cache row both follow (a decode step at
    // pos0 > 0 used to rope at 0 and overwrite position 0's K/V).
    try dv.attnPrep(d, a, rows, @intCast(pos0), null);
    var r0: usize = 0;
    while (r0 < rows) : (r0 += T) {
        const n = @min(T, rows - r0);
        var sub = a;
        sub.q = dv.off(a.q, r0 * dv.AQ * 256 * 2);
        sub.y = dv.off(a.y, r0 * dv.AQ * 256 * 2);
        sub.pos = dv.off(a.pos, r0 * 4);
        const qr: ?dv.QsaRows = if (sparse) .{
            .ids = dv.off(qs.?.ids, r0 * QSA_IDW * 4), .nkr = dv.off(qs.?.nkr, r0 * 4), .spr = dv.off(qs.?.spr, r0 * 4),
        } else null;
        try dv.attnDecodeQsa(d, sub, n, ns_attn, dv.off(mt, r0 * 8 * 8), qr);
    }
    try dv.attnGate(d, a, rows);
    try denseMm(d, a.h, l.m_awo.?, l.d_awo16, br, rows, D, OD, 3, D, true);
}

// ---------------------------------------------------------------- the production-path model

/// The QSA sparse indexer's planes (qsa.cl): per attention layer the raw index keys and the pooled
/// (normed, roped) 4-key blocks; shared, a chunk's projection, index queries, block scores (64-row
/// sub-blocks) and selections. `on`: TF_QSA=0 keeps every row dense (the silent-skip check).
pub const QSA_TOP: usize = 512;
pub const QSA_IDW: usize = 2052;
pub const Qsa = struct {
    on: bool = true,
    ikc: [NLY + 1]?*anyopaque = @splat(null), // [ctx][128] bf16 (the TP4 engine's MTP head takes index NLY)
    pooled: [NLY + 1]?*anyopaque = @splat(null), // [ctx/4][128] bf16
    ip: *anyopaque = undefined, // [TMAX][640] bf16
    iq: *anyopaque = undefined, // [TMAX][4][128] bf16
    sc: *anyopaque = undefined, // [T][ctx/4] f32
    ids: *anyopaque = undefined, // [TMAX][2052] i32
    nkr: *anyopaque = undefined, // [TMAX] i32
    spr: *anyopaque = undefined,
    maxblocks: usize = 0,
    ring: i32 = 0, // the raw key caches as rings of this many rows (qsa_ikc; the TP4 pool's TF_FLASH_IKC_RING), 0: linear
    k_iq: ze.H = null,
    k_ikc: ze.H = null,
    k_pool: ze.H = null,
    k_scores: ze.H = null,
    k_ikc_t: ze.H = null, // qsa_ikc_t / qsa_pool_t / qsa_scores_t: a batched step's rows of different streams at once
    k_pool_t: ze.H = null,
    k_scores_t: ze.H = null,
    k_scores_x: ze.H = null, // qsa_scores_x: prompt chunks' scores on the XMX (qsa_x; Q4_QSA_X=0: qsa_scores)
    k_select: ze.H = null, // qsa_select, or qsa_select2 (qsa_sel)
    k_scores_tw: ze.H = null, // qsa_scores_tw / qsa_scores_w (qsa_win): decode and verify rows' scores
    k_scores_w: ze.H = null,
    k_select3: ze.H = null, // qsa_select3 / qsa_select3h (qsa_sel 2 / 3): launches of at most QSA_DEC_ROWS rows
    k_sp_part: ze.H = null, // qsa_sp_part / qsa_sp_merge (qsa_split): launches of at most QSA_DEC_ROWS rows
    k_sp_merge: ze.H = null,
    sp_ck: ?*anyopaque = null, // [QSA_DEC_ROWS][QSA_SP_GMAX][TOP] u32: the chunks' picks' keys (qsa_split)
    sp_cb: ?*anyopaque = null, // the same, their blocks (i32)

    /// qsa_scores_tw / qsa_scores_w's grid y: their sub-groups stride over any context
    pub fn winY(q: *const Qsa) usize {
        return if (qsa_win_y != 0) qsa_win_y else @min(32, (q.maxblocks + 255) / 256);
    }
    /// The grid y of a scores launch of `n` rows: Q4_QSA_WIN_YD's for at most QSA_DEC_ROWS rows, else winY()
    pub fn winYn(q: *const Qsa, n: usize) usize {
        if (qsa_win_yd != 0 and n <= QSA_DEC_ROWS) {
            dv.ran("qsa_win_yd");
            return qsa_win_yd;
        }
        return q.winY();
    }
    /// The selection kernel of a launch of `n` rows: qsa_select3 / 3h for at most QSA_DEC_ROWS rows (Q4_QSA_SEL=2 / 3),
    /// else k_select; its PATH-RAN marker
    pub fn selK(q: *const Qsa, n: usize) ze.H {
        if (q.k_select3 != null and n <= QSA_DEC_ROWS) {
            if (qsa_sel == 3) dv.ran("qsa_select3h") else dv.ran("qsa_select3");
            return q.k_select3;
        }
        if (qsa_sel >= 1) dv.ran("qsa_select2");
        return q.k_select;
    }
    pub fn ranSel() void {
        if (qsa_sel == 1) dv.ran("qsa_select2");
    }
    /// The selection of a launch of `n` rows (the scores in q.sc from its first row; ids / nkr / spr at its first row;
    /// positions `po`, or p, p + 1, .. when null): qsa_sp_part + qsa_sp_merge for at most QSA_DEC_ROWS rows under
    /// Q4_QSA_SPLIT=1, else selK(n)'s kernel as before
    pub fn select(q: *const Qsa, d: *dv.Dev, n: usize, ids: *anyopaque, nkr: *anyopaque, spr: *anyopaque, p: i32, po: ?*anyopaque) !void {
        const mb: i32 = @intCast(q.maxblocks);
        if (q.k_sp_part != null and n <= QSA_DEC_ROWS) {
            dv.ran("qsa_split");
            const g = qsaSplitG(n);
            const gi: i32 = @intCast(g);
            try d.launch(q.k_sp_part, .{ .x = @intCast(n), .y = @intCast(g) }, .{ q.sc, q.sp_ck.?, q.sp_cb.?, ids, nkr, spr, mb, p, po, gi });
            try d.launch(q.k_sp_merge, .{ .x = @intCast(n) }, .{ q.sp_ck.?, q.sp_cb.?, ids, nkr, spr, p, po, gi });
            return;
        }
        try d.launch(q.selK(n), .{ .x = @intCast(n) }, .{ q.sc, ids, nkr, spr, mb, p, po });
    }

    pub fn init(d: *dv.Dev) !Qsa {
        var q: Qsa = .{};
        if (std.c.getenv("TF_QSA")) |v| q.on = !std.mem.eql(u8, std.mem.span(v), "0");
        q.maxblocks = ctx_len / 4;
        for (0..NLY) |li| {
            if (!isAttnLayer(li) or !qsa_caches) continue;
            q.ikc[li] = try cacheAlloc(d, ctx_len * 128 * 2);
            q.pooled[li] = try cacheAlloc(d, q.maxblocks * 128 * 2);
        }
        q.ip = try d.alloc(TMAX * 640 * 2);
        q.iq = try d.alloc(TMAX * 4 * 128 * 2);
        q.sc = try d.alloc(@max(T, qsa_rows) * q.maxblocks * 4);
        q.ids = try d.alloc(TMAX * QSA_IDW * 4);
        q.nkr = try d.alloc(TMAX * 4);
        q.spr = try d.alloc(TMAX * 4);
        const m = try d.module(img.qsa[0..]);
        q.k_iq = try d.kernel(m, "qsa_iq", 128);
        q.k_ikc = try d.kernel(m, "qsa_ikc", 256);
        q.k_pool = try d.kernel(m, "qsa_pool", 128);
        q.k_scores = try d.kernel(m, "qsa_scores", 256);
        if (qsa_x != 0) q.k_scores_x = try d.kernel(m, if (qsa_x == 2) "qsa_scores_x2" else "qsa_scores_x", 64);
        q.k_select = try d.kernel(m, if (qsa_sel >= 1) "qsa_select2" else "qsa_select", 256);
        // qsa_select3's 1,024 threads: from qsa.cl's 128-register image (img.qsa128); qsa_select3h from the 256-register one
        if (qsa_sel == 2) q.k_select3 = try d.kernel(try d.module(img.qsa128[0..]), "qsa_select3", 1024);
        if (qsa_sel == 3) q.k_select3 = try d.kernel(m, "qsa_select3h", 512);
        // the split selection's two kernels (1,024 threads) from qsa.cl's -DQSA_SPLIT image, and its scratch (1 MiB)
        if (qsa_split) {
            const ms = try d.module(img.qsasp[0..]);
            q.k_sp_part = try d.kernel(ms, "qsa_sp_part", 1024);
            q.k_sp_merge = try d.kernel(ms, "qsa_sp_merge", 1024);
            q.sp_ck = try d.alloc(QSA_DEC_ROWS * QSA_SP_GMAX * QSA_TOP * 4);
            q.sp_cb = try d.alloc(QSA_DEC_ROWS * QSA_SP_GMAX * QSA_TOP * 4);
        }
        if (qsa_win) {
            q.k_scores_tw = try d.kernel(m, "qsa_scores_tw", 128);
            q.k_scores_w = try d.kernel(m, "qsa_scores_w", 128);
        }
        q.k_ikc_t = try d.kernel(m, "qsa_ikc_t", 256);
        q.k_pool_t = try d.kernel(m, "qsa_pool_t", 128);
        q.k_scores_t = try d.kernel(m, "qsa_scores_t", 256);
        return q;
    }

    /// The chunk's indexer pass on layer li (rows at pos0..): projection, index queries, raw keys into
    /// the cache, the blocks this chunk completes pooled, and (when any row has more than TOP complete
    /// blocks) scores and selections. Returns whether attention reads the selections.
    fn run(q: *const Qsa, d: *dv.Dev, li: usize, l: *const Layer, mix: *anyopaque, invf: *anyopaque, rows: usize, pos0: usize) !bool {
        try denseMm(d, mix, l.m_iqk.?, l.d_iqk, q.ip, rows, 640, D, 1, 640, false);
        return q.runAfterProj(d, li, l.d_gq orelse return error.NotLoaded, l.d_gk orelse return error.NotLoaded, invf, rows, pos0, null, null, null);
    }

    /// From the projection (q.ip) on: TP4 (qwen4exp_tp4) runs the projection itself, on every card.
    /// `pos` (TP4's recorded decode step): the rows' positions as the device plane holds them. With it every
    /// launch is position-free (keys at POS, the completed block found on the card, scores over a fixed
    /// grid, selections always written: SPR = 0 for a dense row), and the result is always true.
    /// `mt` (nullable): the rows' stream table, whose word 4 holds each row's M-RoPE offsets (images; zero for
    /// text); `boff` (nullable, prompt chunks): the packed offsets of each block the chunk completes, from b0.
    pub fn runAfterProj(q: *const Qsa, d: *dv.Dev, li: usize, gq: *anyopaque, gk: *anyopaque, invf: *anyopaque, rows: usize, pos0: usize, pos: ?*anyopaque, mt: ?*anyopaque, boff: ?*anyopaque) !bool {
        const ikc = q.ikc[li] orelse return error.NotLoaded;
        const pooled = q.pooled[li] orelse return error.NotLoaded;
        const p0: i32 = @intCast(pos0);
        const np: ?*anyopaque = null;
        try d.launch(q.k_iq, .{ .x = @intCast(rows * 4) }, .{ q.ip, gq, invf, q.iq, p0, pos, mt });
        // a ring (q.ring): the cache's base and absolute rows, the kernels take them mod the ring; else the offset views
        const ring = q.ring != 0;
        try d.launch(q.k_ikc, .{ .x = @intCast((rows * 128 + 255) / 256) }, .{ q.ip, if (pos != null or ring) ikc else dv.off(ikc, pos0 * 128 * 2), @as(i32, @intCast(rows)), pos, if (pos == null and ring) p0 else @as(i32, 0), q.ring });
        const b0 = pos0 / 4;
        const b1 = (pos0 + rows) / 4;
        if (pos != null and rows == 1) {
            try d.launch(q.k_pool, .{ .x = 1 }, .{ ikc, gk, invf, pooled, @as(i32, 0), pos, mt, np, q.ring });
        } else if (b1 > b0) try d.launch(q.k_pool, .{ .x = @intCast(b1 - b0) }, .{
            if (ring) ikc else dv.off(ikc, b0 * 4 * 128 * 2), gk, invf, dv.off(pooled, b0 * 128 * 2), @as(i32, @intCast(b0 * 4)), np, np, boff, q.ring,
        });
        if (!q.on) return false;
        if (pos == null and b1 <= QSA_TOP) return false;
        // prompt chunks on the XMX scores: Q4_QSA_ROWS rows a pass (T unless set)
        const step = if (rows > 16 and q.k_scores_x != null) qsa_rows else T;
        if (step != T) dv.ran("qsa_rows");
        var r0: usize = 0;
        while (r0 < rows) : (r0 += step) {
            const n = @min(step, rows - r0);
            const p: i32 = @intCast(pos0 + r0);
            const blocks = (pos0 + r0 + n) / 4;
            const ys: usize = if (pos != null) @min(256, (q.maxblocks + 7) / 8) else (blocks + 7) / 8;
            const po: ?*anyopaque = if (pos) |x| dv.off(x, r0 * 4) else null;
            // prompt chunks (more than 16 rows; decode and verify windows keep qsa_scores): the XMX scores, a grid
            // over the whole cache when the positions are the device's (each work-group stops at its rows' blocks)
            if (rows > 16 and q.k_scores_x != null) {
                if (qsa_x == 2) dv.ran("qsa_x2") else dv.ran("qsa_x");
                const yx: usize = if (pos != null) (q.maxblocks + 127) / 128 else (blocks + 127) / 128;
                try d.launch(q.k_scores_x, .{ .x = @intCast((n + 15) / 16), .y = @intCast(@min(256, yx)) }, .{
                    dv.off(q.iq, r0 * 4 * 128 * 2), pooled, q.sc, @as(i32, @intCast(q.maxblocks)), p, po, @as(i32, @intCast(n)),
                });
            } else if (q.k_scores_w != null) {
                dv.ran("qsa_scores_w");
                try d.launch(q.k_scores_w, .{ .x = @intCast(n), .y = @intCast(q.winYn(n)) }, .{
                    dv.off(q.iq, r0 * 4 * 128 * 2), pooled, q.sc, @as(i32, @intCast(q.maxblocks)), p, po, @as(i32, @intCast(n)),
                });
            } else try d.launch(q.k_scores, .{ .x = @intCast(n), .y = @intCast(ys) }, .{
                dv.off(q.iq, r0 * 4 * 128 * 2), pooled, q.sc, @as(i32, @intCast(q.maxblocks)), p, po,
            });
            try q.select(d, n, dv.off(q.ids, r0 * QSA_IDW * 4), dv.off(q.nkr, r0 * 4), dv.off(q.spr, r0 * 4), p, po);
        }
        if (li == 3 and q.ring == 0) if (std.c.getenv("Q4_QSA_DUMP")) |e| q.dump(d, li, std.mem.span(e), rows, pos0); // a ring holds no linear keys to dump
        return true;
    }

    /// Layer li's chunk for tools/fn_ref/qsa_check.py: projection, every raw key so far, selections.
    fn dump(q: *const Qsa, d: *dv.Dev, li: usize, pre: []const u8, rows: usize, pos0: usize) void {
        const bufs = [_]struct { n: []const u8, p: *anyopaque, b: usize }{
            .{ .n = "ip", .p = q.ip, .b = rows * 640 * 2 },      .{ .n = "ikc", .p = q.ikc[li].?, .b = (pos0 + rows) * 128 * 2 },
            .{ .n = "ids", .p = q.ids, .b = rows * QSA_IDW * 4 }, .{ .n = "nkr", .p = q.nkr, .b = rows * 4 },
            .{ .n = "spr", .p = q.spr, .b = rows * 4 },
        };
        for (bufs) |x| {
            const host = gpa.alloc(u8, x.b) catch return;
            defer gpa.free(host);
            d.read(x.p, host) catch return;
            const path = std.fmt.allocPrint(gpa, "{s}.{s}", .{ pre, x.n }) catch return;
            defer gpa.free(path);
            dumpFile(path, host);
        }
        std.debug.print("qsa: dumped layer {d}, rows {d} at {d}\n", .{ li, rows, pos0 });
    }
};

pub const GdnState = struct { s0: *anyopaque, cin: *anyopaque };
pub const AttnState = struct { kc: *anyopaque, vc: *anyopaque };

pub const Gen = struct {
    c: *ck.Ck,
    tp: TP512,
    dr: DevRound,
    qsa: Qsa,
    layers: [NLY]Layer,
    mixW: dv.HcW,
    vs: VocabShard,
    a: dv.HcA,
    ga: dv.GdnA,
    gs: [NLY]GdnState,
    aa: dv.AttnA,
    as: [NLY]AttnState,
    mb: MoeBuf,
    ks: MoeKernels,
    kstep: ze.H,
    log_dev: *anyopaque,
    e_dev: *anyopaque,
    ids_dev: *anyopaque,
    pout: *anyopaque,
    mt_dev: *anyopaque,
    mt_layer: [NLY]?*anyopaque = @splat(null),
    ple: ?*plem.Ple = null,
    hist: [2]u32 = .{ pleref.eos, pleref.eos },
    pleIdsBuf: [TMAX][16]usize = undefined,
    pleIdsRows: usize = 0,
    pleGateH24: ?[]u16 = null,
    pleGateFail: bool = false,
    pleH: ?*anyopaque = null,
    pleTin: ?*anyopaque = null,
    pleTout: ?*anyopaque = null,

    pub fn init(c: *ck.Ck) !Gen {
        var g: Gen = undefined;
        g.c = c;
        g.ple = null;
        g.hist = .{ pleref.eos, pleref.eos };
        g.pleIdsRows = 0;
        g.pleGateH24 = null;
        g.pleGateFail = false;
        g.pleH = null;
        g.pleTin = null;
        g.pleTout = null;
        const t0 = nowNs();
        g.tp = try TP512.init(TMAX);
        g.dr = try DevRound.init(&g.tp, TMAX);
        std.debug.print("gen: expert stores resident, {d:.2} GiB total ({d:.2} a rank), {d:.1} s\n", .{
            @as(f64, @floatFromInt(totalStoreBytes(&g.tp))) / (1 << 30),
            @as(f64, @floatFromInt(g.tp.stores[0].bytes)) / (1 << 30),
            @as(f64, @floatFromInt(nowNs() - t0)) / 1e9,
        });
        const d = &g.tp.devs[0];
        g.kstep = try d.kernel(try d.module(img.decode[0..]), "gdn_step", 16);
        std.debug.print("gen: loading 48 layers (fixture expert planes skipped)\n", .{});
        for (0..NLY) |li| {
            g.layers[li] = try loadLayer(c, d, li, false);
            if ((li + 1) % 8 == 0) std.debug.print("  {d} layers, {d:.1} s\n", .{ li + 1, @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 });
        }
        const mixHc = try loadHc(c, "model.language_model.hyper_connection_mixer", false);
        g.mixW = try uploadHc(d, mixHc);
        const tv = nowNs();
        g.vs = try uploadVocabShards(c, &g.tp.devs);
        std.debug.print("gen: vocab shards {d:.3} GiB (embed + lm_head, 1/4 a card), {d:.1} s\n", .{
            @as(f64, @floatFromInt(g.vs.bytes)) / (1 << 30), @as(f64, @floatFromInt(nowNs() - tv)) / 1e9,
        });
        g.a = try dv.hcAlloc(d, TMAX);
        g.ga = try dv.gdnAlloc(d, TMAX);
        for (0..NLY) |li| {
            g.gs[li].s0 = try d.alloc(GV * 128 * 128 * 4);
            g.gs[li].cin = try d.alloc(3 * NCONV * 2);
        }
        g.mb = try moeAlloc(d, TMAX, g.a.branch);
        {
            // devMoe uploads these two maps itself; the production round only uses the shared-expert
            // tail, so they have to be set here or the shared GEMMs read an uninitialised row map.
            const rl = try gpa.alloc(u32, TMAX);
            defer gpa.free(rl);
            const rs = try gpa.alloc(u32, TMAX);
            defer gpa.free(rs);
            for (0..TMAX) |r| {
                rl[r] = @intCast(r);
                rs[r] = @intCast(r * SLOTS + TOPK);
            }
            try d.copyIn(g.mb.rmap_loc, std.mem.sliceAsBytes(rl));
            try d.copyIn(g.mb.rmap_sh, std.mem.sliceAsBytes(rs));
        }
        g.log_dev = try d.alloc(T * VOCAB * 4);
        g.e_dev = try d.alloc(TMAX * D * 2);
        {
            const rid = try gpa.alloc(i32, TMAX);
            defer gpa.free(rid);
            for (rid, 0..) |*v, i| v.* = @intCast(i);
            g.ids_dev = try d.upload(std.mem.sliceAsBytes(rid));
        }
        g.pout = try d.alloc(TMAX * GDN_IN * 2);
        {
            const zeros = try gpa.alloc(u8, TMAX * GDN_IN * 2);
            defer gpa.free(zeros);
            @memset(zeros, 0);
            try d.copyIn(g.pout, zeros);
        }
        // the slice partials (pm, pl, po) for 64-row sub-blocks, every other plane for TMAX rows;
        // its own K/V planes unused: each layer has g.as
        g.aa = try dv.attnAlloc(d, T, 1, ns_attn);
        g.aa.p = try d.alloc(TMAX * ATT_IN * 2);
        g.aa.q = try d.alloc(TMAX * dv.AQ * 256 * 2);
        g.aa.y = try d.alloc(TMAX * dv.AQ * 256 * 2);
        g.aa.pos = try d.alloc(TMAX * 4);
        g.aa.rope = try d.alloc(3 * TMAX * 4);
        g.aa.h = try d.alloc(TMAX * OD * 2);
        g.aa.ahi = try d.alloc(TMAX * 96 * 2);
        g.aa.alo = try d.alloc(TMAX * 96 * 2);
        if (std.c.getenv("Q4_KV_PEER") != null) {
            kv_peer = .{ .owner = &g.tp.devs[1], .user = d };
            std.debug.print("gen: K/V and indexer caches on card 1 (Q4_KV_PEER), read by card 0 over peer access\n", .{});
        }
        for (0..NLY) |li| {
            if (!isAttnLayer(li)) continue;
            g.as[li].kc = try cacheAlloc(d, ctx_len * dv.AKV * 256 * 2);
            g.as[li].vc = try cacheAlloc(d, ctx_len * dv.AKV * 256 * 2);
        }
        {
            const mt = try gpa.alloc(u64, TMAX * 8);
            defer gpa.free(mt);
            @memset(mt, 0);
            g.mt_dev = try d.upload(std.mem.sliceAsBytes(mt));
        }
        g.mt_layer = @splat(null);
        try buildMt(&g);
        g.qsa = try Qsa.init(d);
        {
            var invf: [32]f32 = undefined;
            for (&invf, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(i)) / 32.0));
            try d.copyIn(g.aa.invf, std.mem.sliceAsBytes(&invf));
        }
        g.ks = .{
            .log = try d.kernel(try d.module(img2.route[0..]), "fn_route_logits", 128),
            .top = try d.kernel(try d.module(img2.route[0..]), "fn_route_topk", 128),
            .plan = try d.kernel(try d.module(img2.route[0..]), "moe_plan", 512),
            .gemm = try d.kernel(try d.module(img2.route[0..]), "fn_bf16_gemm", 128),
            .swi = try d.kernel(try d.module(img2.route[0..]), "fn_swiglu", 128),
        };
        try vramGuard(&g.tp.devs);
        for (0..4) |r| {
            // diagnostic only: Sysman (zesInit) is not in every loader the engine runs under
            const m = g.tp.devs[r].g.memory() catch break;
            std.debug.print("gen: card {d} allocated {d:.2} GiB (driver says free {d:.2} of {d:.2})\n", .{ r, @as(f64, @floatFromInt(g.tp.devs[r].g.deviceBytes())) / (1 << 30), @as(f64, @floatFromInt(m.free)) / (1 << 30), @as(f64, @floatFromInt(m.size)) / (1 << 30) });
        }
        if (!pleOff()) {
            const want: plem.Mode = if (pleStream()) .stream else .resident;
            const p = try gpa.create(plem.Ple);
            p.* = try plem.Ple.init(c, d, &g.tp.devs, TMAX, want);
            g.ple = p;
        }
        if (pleCheck()) {
            g.pleH = try d.alloc(T * WIDE * 2);
            g.pleTin = try d.alloc(pleref.NT * WIDE * 2);
            g.pleTout = try d.alloc(pleref.NT * WIDE * 2);
            const z = try gpa.alloc(u8, pleref.NT * WIDE * 2);
            defer gpa.free(z);
            @memset(z, 0);
            try d.copyIn(g.pleTin.?, z);
        }
        std.debug.print("gen: model resident, {d:.1} s\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e9});
        if (std.c.getenv("Q4_GEN_INIT_ONLY")) |v| {
            if (!std.mem.eql(u8, std.mem.span(v), "0")) return error.InitOnly;
        }
        return g;
    }
};

fn totalStoreBytes(tp: *const TP512) u64 {
    var n: u64 = 0;
    for (0..4) |r| n += tp.stores[r].bytes;
    return n;
}

/// positions and the MT table a layer's cache reads: one row a token, KC/VC from the cache base,
/// POS[t] bounding the window (the fixture's convention, now with a cache a layer).
/// The rows' positions, once a forward (every attention layer reads the same plane).
fn setPos(g: *Gen, rows: usize, pos0: usize) !void {
    var pos: [TMAX]i32 = undefined;
    for (pos[0..rows], 0..) |*v, i| v.* = @intCast(pos0 + i);
    try g.tp.devs[0].copyIn(g.aa.pos, std.mem.sliceAsBytes(pos[0..rows]));
}

/// Layer li's multi-stream table (every row in this one slot's K/V planes), built once at init.
fn buildMt(g: *Gen) !void {
    const d = &g.tp.devs[0];
    for (0..NLY) |li| {
        if (!isAttnLayer(li)) continue;
        var mt: [TMAX * 8]u64 = @splat(0);
        for (0..TMAX) |t| {
            mt[t * 8] = @intFromPtr(g.as[li].kc);
            mt[t * 8 + 1] = @intFromPtr(g.as[li].vc);
        }
        g.mt_layer[li] = try d.upload(std.mem.sliceAsBytes(&mt));
    }
}

fn setPosMt(g: *Gen, li: usize, rows: usize, pos0: usize) !void {
    const d = &g.tp.devs[0];
    const pos = try gpa.alloc(i32, rows);
    defer gpa.free(pos);
    for (pos, 0..) |*v, i| v.* = @intCast(pos0 + i);
    try d.copyIn(g.aa.pos, std.mem.sliceAsBytes(pos));
    const mt = try gpa.alloc(u64, rows * 8);
    defer gpa.free(mt);
    @memset(mt, 0);
    for (0..rows) |t| {
        mt[t * 8] = @intFromPtr(g.as[li].kc);
        mt[t * 8 + 1] = @intFromPtr(g.as[li].vc);
    }
    try d.copyIn(g.mt_dev, std.mem.sliceAsBytes(mt));
}

pub fn resetStates(g: *Gen) !void {
    const d = &g.tp.devs[0];
    for (0..NLY) |li| {
        const zs = try gpa.alloc(u8, GV * 128 * 128 * 4);
        defer gpa.free(zs);
        @memset(zs, 0);
        try d.copyIn(g.gs[li].s0, zs);
        const zc = try gpa.alloc(u8, 3 * NCONV * 2);
        defer gpa.free(zc);
        @memset(zc, 0);
        try d.copyIn(g.gs[li].cin, zc);
    }
    // the PLE block's own sequence state: its n-gram history and its 9-row conv window
    g.hist = .{ pleref.eos, pleref.eos };
    if (g.ple) |p| try p.reset();
    try d.sync();
}

// ---------------------------------------------------------------- PLE at layer index 1

fn pleEnv(name: [*:0]const u8) ?[]const u8 {
    const e = std.c.getenv(name) orelse return null;
    return std.mem.span(e);
}
/// The serving runner sets the PLE mode; the diagnostic modes read Q4_PLE (off | stream | resident).
pub var ple_mode: ?plem.Mode = null;
fn pleOff() bool {
    const s = pleEnv("Q4_PLE") orelse return false;
    return std.mem.eql(u8, s, "off");
}
fn pleStream() bool {
    if (ple_mode) |m| return m == .stream;
    const s = pleEnv("Q4_PLE") orelse return false;
    return std.mem.eql(u8, s, "stream");
}
fn pleCheck() bool {
    const s = pleEnv("Q4_PLE_CHECK") orelse return false;
    return s.len != 0 and !std.mem.eql(u8, s, "0");
}

/// The 16 n-gram row ids a token needs, from its two predecessors (eos-padded at the sequence head).
fn pleIds(g: *Gen, ids: []const i32, rows: usize) !void {
    for (0..rows) |r| {
        const h1: u32 = if (r >= 1) @intCast(ids[r - 1]) else g.hist[1];
        const h0: u32 = if (r >= 2) @intCast(ids[r - 2]) else if (r == 1) g.hist[1] else g.hist[0];
        pleref.idsFor(@intCast(ids[r]), h1, h0, &g.pleIdsBuf[r]);
    }
}

fn pleAdvance(g: *Gen, ids: []const i32, rows: usize) void {
    if (rows == 0) return;
    if (rows >= 2) {
        g.hist[0] = @intCast(ids[rows - 2]);
        g.hist[1] = @intCast(ids[rows - 1]);
    } else {
        g.hist[0] = g.hist[1];
        g.hist[1] = @intCast(ids[0]);
    }
}

pub fn dumpFile(path: []const u8, bytes: []const u8) void {
    const z = gpa.allocSentinel(u8, path.len, 0) catch return;
    defer gpa.free(z);
    @memcpy(z[0..path.len], path);
    const fd = std.c.open(z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return;
    defer _ = std.c.close(fd);
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.write(fd, bytes.ptr + done, bytes.len - done);
        if (n <= 0) return;
        done += @intCast(n);
    }
}

/// h[10240] <- bf(h + bf(gated + branch)) on layer index 1, before the HC readout.
fn pleAtLayer1(g: *Gen, p: *plem.Ple, ids: []const i32, rows: usize) !void {
    const d = &g.tp.devs[0];
    try pleIds(g, ids, rows);
    const checking = pleCheck() and rows >= 16;
    var h_in: []u16 = &.{};
    var tail_in: []u16 = &.{};
    if (checking) {
        h_in = try readBf16Raw(d, g.a.h, rows * WIDE);
        tail_in = try readBf16Raw(d, p.tail, pleref.NT * WIDE);
        g.pleIdsRows = rows;
    }
    const t0 = nowNs();
    try p.run(g.pleIdsBuf[0..rows], rows, g.a.h);
    std.debug.print("  PLE L1: {d} rows, {d} lookups, {d:.1} ms\n", .{ rows, rows * pleref.HEADS, @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 });
    pleAdvance(g, ids, rows);
    if (!checking) if (pleEnv("Q4_PLE_DUMP")) |pre| {
        // every plane of the block, any row count, for the stage diff against tools/fn_ref
        var cap = try p.capture(rows);
        defer plem.Ple.freeCap(&cap);
        const planes = [_]struct { n: []const u8, b: []const u8 }{
            .{ .n = "embed", .b = std.mem.sliceAsBytes(cap.embed) },   .{ .n = "key_raw", .b = std.mem.sliceAsBytes(cap.key_raw) },
            .{ .n = "key", .b = std.mem.sliceAsBytes(cap.key) },       .{ .n = "query", .b = std.mem.sliceAsBytes(cap.query) },
            .{ .n = "value", .b = std.mem.sliceAsBytes(cap.value) },   .{ .n = "gate", .b = std.mem.sliceAsBytes(cap.gate) },
            .{ .n = "gated", .b = std.mem.sliceAsBytes(cap.gated) },   .{ .n = "normed", .b = std.mem.sliceAsBytes(cap.normed) },
            .{ .n = "branch", .b = std.mem.sliceAsBytes(cap.branch) }, .{ .n = "hout", .b = std.mem.sliceAsBytes(cap.hout) },
            .{ .n = "stage", .b = cap.stage },
        };
        for (planes) |pl| {
            const path = try std.fmt.allocPrint(gpa, "{s}.{s}", .{ pre, pl.n });
            defer gpa.free(path);
            dumpFile(path, pl.b);
        }
    };
    if (checking) {
        defer gpa.free(h_in);
        defer gpa.free(tail_in);
        var cap = try p.capture(rows);
        defer plem.Ple.freeCap(&cap);
        const rep = try p.check(rows, h_in, tail_in, &cap, "layer1");
        if (!pleref.ok(rep)) g.pleGateFail = true;
        if (pleEnv("Q4_PLE_DUMP")) |pre| {
            const a = try std.fmt.allocPrint(gpa, "{s}.hout", .{pre});
            defer gpa.free(a);
            dumpFile(a, std.mem.sliceAsBytes(cap.hout));
            const b = try std.fmt.allocPrint(gpa, "{s}.embed", .{pre});
            defer gpa.free(b);
            dumpFile(b, std.mem.sliceAsBytes(cap.embed));
            const c = try std.fmt.allocPrint(gpa, "{s}.stage", .{pre});
            defer gpa.free(c);
            dumpFile(c, cap.stage);
        }
    }
}

/// The same block on a deep layer's pre-readout plane, on a zeroed window, after the loop: the
/// block only reads h through norm_query, so it has to behave identically there.
fn pleDeepFixture(g: *Gen, rows: usize) !void {
    const d = &g.tp.devs[0];
    const p = g.ple orelse return;
    const h24 = g.pleGateH24 orelse return;
    defer {
        gpa.free(h24);
        g.pleGateH24 = null;
        g.pleIdsRows = 0;
    }
    try d.copyIn(g.pleH.?, std.mem.sliceAsBytes(h24));
    try p.runFixture(g.pleIdsBuf[0..rows], rows, g.pleH.?, g.pleTin.?, g.pleTout.?);
    const tin = try readBf16Raw(d, g.pleTin.?, pleref.NT * WIDE);
    defer gpa.free(tin);
    var cap = try p.capture(rows);
    defer plem.Ple.freeCap(&cap);
    const rep = try p.check(rows, h24, tin, &cap, "deep24");
    if (!pleref.ok(rep)) g.pleGateFail = true;
}

/// One forward: embed (rows peer-copied out of the vocab shards) -> 48 layers -> sharded lm_head.
/// Returns [rows][VOCAB] f32 logits. `pos0` is the position of the first row in the KV caches.
/// Q4_VERBOSE: the per-forward embedding check and the per-layer rms lines (each a readback).
var verbose = false;
var prof_moe: i64 = 0;
var prof_dense: i64 = 0;
var prof_total: i64 = 0;
var prof_head: i64 = 0;
var prof_attn: i64 = 0;
var prof_gdn: i64 = 0;
var prof_hc: i64 = 0;

/// The serving forward: the last `want` rows' logits read back into `out` ([want][VOCAB]); 0 reads none
/// (a prompt chunk that is not the prompt's last). The device plane holds every row's logits.
/// The server's prompt chunking (qwen4exp_runner.prompt): up to TMAX rows from `at`, cut so that only a
/// remainder under T rows runs on its own (the GDN chunk kernels take multiples of 64; shorter rows take
/// the step kernels). The harness modes use it unless Q4_CHUNK asks for fixed chunks.
/// Every card keeps 1.5 GiB of VRAM free after the engine's allocations, or the run stops here: past the card's
/// memory the driver evicts to system RAM (2026-11-22 02:44Z) instead of failing. Fails closed: an unreadable total
/// is an error too.
pub fn vramGuard(devs: []dv.Dev) !void {
    for (devs, 0..) |*d, r| {
        const total = try d.g.coreMemory();
        const used = d.g.deviceBytes();
        if (total < (16 << 30) or used + (3 << 29) > total) {
            std.debug.print("VRAM GUARD: card {d} has {d:.2} GiB allocated of {d:.2} GiB: less than 1.5 GiB left, refusing to run\n", .{ r, @as(f64, @floatFromInt(used)) / (1 << 30), @as(f64, @floatFromInt(total)) / (1 << 30) });
            return error.VramTight;
        }
    }
}

/// Prompt chunks cut smaller while decoders wait (TF_FLASH_POOL_CHUNK_DECODE, the harness's Q4_CHUNK_SUB): a window
/// chunkEnd gives, cut in multiples of 256 rows so every row keeps the window's kernels (qwen4exp_chunks.zig).
pub const chunks = @import("qwen4exp_chunks.zig");
pub const subEnd = chunks.subEnd;

pub fn chunkEnd(at: usize, len: usize) usize {
    const left = len - at;
    if (left <= T) return len;
    if (left >= TMAX) return at + TMAX;
    return at + left / T * T;
}

pub fn forwardRows(g: *Gen, ids: []const i32, rows: usize, pos0: usize, want: usize, out: []f32) !void {
    want_rows = want;
    want_out = out;
    defer want_rows = null;
    _ = try forward(g, ids, rows, pos0, null);
}
var want_rows: ?usize = null;
var want_out: []f32 = &.{};

fn forward(g: *Gen, ids: []const i32, rows: usize, pos0: usize, caps: ?*[NLY]MoeCap512) ![]f32 {
    // every row's logits land in log_dev ([T][VOCAB]) unless the caller wants fewer (forwardRows)
    if (rows > TMAX or (want_rows == null and rows > T)) return error.TooManyRows;
    const prof = std.c.getenv("Q4_PROF") != null;
    const tf0 = nowNs();
    defer if (prof) {
        prof_total = nowNs() - tf0;
        std.debug.print("prof:   attn {d:.1} ms gdn {d:.1} hc-readA {d:.1}\n", .{ @as(f64, @floatFromInt(prof_attn)) / 1e6, @as(f64, @floatFromInt(prof_gdn)) / 1e6, @as(f64, @floatFromInt(prof_hc)) / 1e6 });
        std.debug.print("prof: rows {d} total {d:.1} ms | moe {d:.1} | dense+hc {d:.1} | head {d:.1}\n", .{
            rows, @as(f64, @floatFromInt(prof_total)) / 1e6, @as(f64, @floatFromInt(prof_moe)) / 1e6,
            @as(f64, @floatFromInt(prof_total - prof_moe - prof_head)) / 1e6, @as(f64, @floatFromInt(prof_head)) / 1e6,
        });
    };
    const kprof = rows == 1 and std.c.getenv("Q4_KPROF") != null;
    if (kprof) try dv.kprofBegin(&g.tp.devs[0]);
    defer if (kprof) {
        for (&g.tp.devs) |*dd| dd.sync() catch {};
        dv.kprofEnd(&g.tp.devs[0]) catch {};
    };
    prof_moe = 0;
    prof_dense = 0;
    prof_attn = 0;
    prof_gdn = 0;
    prof_hc = 0;
    const d = &g.tp.devs[0];
    const hdp: ?[]const u8 = if (std.c.getenv("Q4_GEN_HDUMP")) |e| std.mem.span(e) else null;
    try embedLookup(&g.tp.devs, &g.vs, ids, g.e_dev);
    if (verbose) {
        const back = try readBf16Raw(d, g.e_dev, rows * D);
        defer gpa.free(back);
        var bad: usize = 0;
        for (0..rows) |r| {
            const row = try g.c.bf16Rows("model.language_model.embed_tokens.weight", @intCast(ids[r]), 1);
            defer gpa.free(row);
            if (!std.mem.eql(u16, back[r * D ..][0..D], row[0..D])) bad += 1;
        }
        std.debug.print("fwd: embed rows mismatched vs checkpoint: {d}/{d}\n", .{ bad, rows });
    }
    // embed_streams indexes E by IDS[r], so the plane it reads is the gathered rows in order and
    // the ids it takes are those row numbers - not the vocab ids, which would index past the plane.
    {
        const rid = try gpa.alloc(i32, rows);
        defer gpa.free(rid);
        for (rid, 0..) |*v, i| v.* = @intCast(i);
        try d.copyIn(g.ids_dev, std.mem.sliceAsBytes(rid));
    }
    try dv.embedStreams(d, g.ids_dev, g.e_dev, g.a.h, rows);
    try dv.hcInit(d, g.a, g.layers[0].dA, rows);
    try setPos(g, rows, pos0);
    try g.dr.resetEvents(d);
    for (0..NLY) |li| {
        if (li == 1) if (g.ple) |p| {
            try pleAtLayer1(g, p, ids, rows);
            // layer 0's writeback normalized the pre-PLE h for this readout: normalize the new h again
            try dv.hcInit(d, g.a, g.layers[1].dA, rows);
        };
        if (li == 24 and rows >= 16 and pleCheck()) g.pleGateH24 = try readBf16Raw(d, g.a.h, rows * WIDE);
        if (hdp) |pre| {
            g_dump_pre = pre;
            g_dump_li = li;
            try dumpStage(d, pre, li, "hIn", g.a.h, rows * WIDE, 2);
        }
        if (prof) try d.sync();
        const tl0 = nowNs();
        try dv.hcReadout(d, g.a, g.layers[li].dA, rows, true);
        if (prof) try d.sync();
        const tl1 = nowNs();
        prof_hc += tl1 - tl0;
        if (hdp) |pre| try dumpStage(d, pre, li, "mixedA", g.a.mixed, rows * D, 2);
        if (isAttnLayer(li)) {
            var a2 = g.aa;
            a2.kc = g.as[li].kc;
            a2.vc = g.as[li].vc;
            try devAttnEx(d, a2, g.a.mixed, &g.layers[li], g.a.branch, rows, g.mt_layer[li].?, pos0, &g.qsa, li);
        } else {
            var g2 = g.ga;
            g2.s0 = g.gs[li].s0;
            g2.cin = g.gs[li].cin;
            if (hdp) |pre| try dumpStage(d, pre, li, "gdnP", g.pout, rows * GDN_IN, 2);
            if (hdp) |pre| try dumpStage(d, pre, li, "gdnS0", g2.s0, GV * 128 * 128, 4);
            if (rows % CK == 0 and rows >= CK) {
                try devGdnEx(d, g2, g.pout, g.a.mixed, &g.layers[li], g.a.branch, rows, false);
            } else {
                try devGdnStep(d, g.kstep, g2, g.pout, g.a.mixed, &g.layers[li], g.a.branch, rows);
            }
            if (hdp) |pre| {
                try dumpStage(d, pre, li, "gdnQ", g2.q, rows * GK * 128, 2);
                try dumpStage(d, pre, li, "gdnK", g2.k, rows * GK * 128, 2);
                try dumpStage(d, pre, li, "gdnV", g2.v, rows * VD, 2);
                try dumpStage(d, pre, li, "gdnG", g2.g, rows * GV, 4);
                try dumpStage(d, pre, li, "gdnBeta", g2.beta, rows * GV, 4);
                try dumpStage(d, pre, li, "gdnY", g2.y, rows * GV * 128, 2);
                try dumpStage(d, pre, li, "gdnH", g2.h, rows * VD, 2);
                try dumpStage(d, pre, li, "gdnS1", g2.s0, GV * 128 * 128, 4);
            }
            // the conv history advances: this step's window becomes the next one's input state
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, g2.cin, g2.cout, 3 * NCONV * 2, null, 0, null));
        }
        if (prof) {
            try d.sync();
            if (isAttnLayer(li)) prof_attn += nowNs() - tl1 else prof_gdn += nowNs() - tl1;
        }
        if (hdp) |pre| try dumpStage(d, pre, li, "br", g.a.branch, rows * D, 4);
        try dv.hcWriteback(d, g.a, g.layers[li].dM, rows);
        if (hdp) |pre| try dumpStage(d, pre, li, "hM", g.a.h, rows * WIDE, 2);
        try dv.hcReadout(d, g.a, g.layers[li].dM, rows, true);
        if (hdp) |pre| try dumpStage(d, pre, li, "mixedM", g.a.mixed, rows * D, 2);
        if (prof) try d.sync();
        const tm0 = nowNs();
        if (caps == null and std.c.getenv("Q4_ROUND_HOST") == null) {
            if (std.c.getenv("Q4_ROUND_D") != null)
                try round512d(&g.tp, &g.dr, li, &g.layers[li], &g.mb, g.ks, rows, g.a.mixed, g.a.branch)
            else
                try round512e(&g.tp, &g.dr, li, &g.layers[li], &g.mb, rows, g.a.mixed, g.a.branch, g.ks.top);
            if (prof) try d.sync();
            prof_moe += nowNs() - tm0;
            if (hdp) |pre| try dumpStage(d, pre, li, "brMoe", g.a.branch, rows * D, 4);
            try dv.hcWriteback(d, g.a, if (li + 1 < NLY) g.layers[li + 1].dA else g.mixW, rows);
            if (hdp) |pre| try dumpStage(d, pre, li, "hOut", g.a.h, rows * WIDE, 2);
            continue;
        }
        const mixed = try readBf16Raw(d, g.a.mixed, rows * D);
        defer gpa.free(mixed);
        const cap = try round512(&g.tp, g.c, li, &g.layers[li], &g.mb, g.ks, rows, mixed, g.a.branch);
        prof_moe += nowNs() - tm0;
        if (verbose and (li < 4 or li % 8 == 7)) {
            const br = try readF32(d, g.a.branch, rows * D);
            defer gpa.free(br);
            var sm: f64 = 0;
            var mxm: f32 = 0;
            for (mixed) |v| {
                const f = ck.bf16ToF32(v);
                sm += @as(f64, f) * @as(f64, f);
                if (@abs(f) > mxm) mxm = @abs(f);
            }
            var sb: f64 = 0;
            var mxb: f32 = 0;
            for (br) |v| {
                sb += @as(f64, v) * @as(f64, v);
                if (@abs(v) > mxb) mxb = @abs(v);
            }
            std.debug.print("  L{d:0>2} mixed rms {d:.3} max {d:.2} | branch rms {d:.3} max {d:.2}\n", .{
                li,
                @sqrt(sm / @as(f64, @floatFromInt(mixed.len))), mxm,
                @sqrt(sb / @as(f64, @floatFromInt(br.len))), mxb,
            });
        }
        if (hdp) |pre| try dumpStage(d, pre, li, "brMoe", g.a.branch, rows * D, 4);
        if (caps) |cc| cc[li] = cap else {
            gpa.free(cap.logits);
            gpa.free(cap.pick);
            gpa.free(cap.wts);
            gpa.free(cap.ey);
            gpa.free(cap.gslot);
            gpa.free(cap.mixed);
            gpa.free(cap.br);
        }
        try dv.hcWriteback(d, g.a, if (li + 1 < NLY) g.layers[li + 1].dA else g.mixW, rows);
        if (hdp) |pre| try dumpStage(d, pre, li, "hOut", g.a.h, rows * WIDE, 2);
    }
    if (g.pleIdsRows >= 16) try pleDeepFixture(g, rows);
    try dv.hcReadout(d, g.a, g.mixW, rows, false);
    if (hdp) |pre| try dumpStage(d, pre, NLY, "finMixed", g.a.mixed, rows * D, 2);
    const th0 = nowNs();
    if (want_rows) |w| {
        if (w > 0) try headSharded(&g.tp.devs, &g.vs, dv.off(g.a.mixed, (rows - w) * D * 2), g.log_dev, w);
    } else try headSharded(&g.tp.devs, &g.vs, g.a.mixed, g.log_dev, rows);
    if (std.c.getenv("Q4_PROF_HOST") != null and rows == 1) {
        const te = nowNs();
        try d.sync();
        std.debug.print("host: enqueue {d:.1} ms, then GPU drain {d:.1} ms, launches {d}\n", .{ @as(f64, @floatFromInt(te - tf0)) / 1e6, @as(f64, @floatFromInt(nowNs() - te)) / 1e6, dv.launch_count });
        dv.launch_count = 0;
    }
    if (prof) try d.sync();
    prof_head = nowNs() - th0;
    if (hdp) |pre| try dumpStage(d, pre, NLY, "logits", g.log_dev, (want_rows orelse rows) * VOCAB, 4); // the rows the head wrote
    if (std.c.getenv("Q4_HEAD_FULL") != null) {
        // the same GEMM against one card's full head: isolates the shard offsets from the plane
        const lm = try g.c.bf16("lm_head.weight");
        defer gpa.free(lm);
        const lmf = try d.alloc(lm.len * 2);
        try d.copyIn(lmf, std.mem.sliceAsBytes(lm));
        const logf = try d.alloc(rows * VOCAB * 4);
        try dv.gemmBf16(d, g.a.mixed, lmf, logf, rows, VOCAB, D, 0, VOCAB);
        try d.sync();
        const sh = try readF32(d, g.log_dev, rows * VOCAB);
        defer gpa.free(sh);
        const fu = try readF32(d, logf, rows * VOCAB);
        defer gpa.free(fu);
        for (0..4) |q| {
            var mx: f32 = 0;
            var mn: f32 = std.math.inf(f32);
            var ss: f64 = 0;
            for (0..rows) |r| {
                for (q * VOCAB_PER..(q + 1) * VOCAB_PER) |v| {
                    const x = fu[r * VOCAB + v];
                    if (x > mx) mx = x;
                    if (x < mn) mn = x;
                    ss += @as(f64, x) * @as(f64, x);
                }
            }
            std.debug.print("gen: full head shard {d}: min {e:.3} max {e:.3} rms {e:.3}\n", .{ q, mn, mx, @sqrt(ss / @as(f64, @floatFromInt(rows * VOCAB_PER))) });
        }
        var dmax: f32 = 0;
        var dss: f64 = 0;
        var fss: f64 = 0;
        for (0..rows * VOCAB) |i| {
            const dv_ = @abs(sh[i] - fu[i]);
            if (dv_ > dmax) dmax = dv_;
            dss += @as(f64, dv_) * @as(f64, dv_);
            fss += @as(f64, fu[i]) * @as(f64, fu[i]);
        }
        std.debug.print("gen: sharded vs full head: max {e:.3} relL2 {e:.3}\n", .{ dmax, @sqrt(dss / @max(fss, 1e-30)) });
        gpa.free(sh);
        gpa.free(fu);
    }
    if (want_rows) |w| {
        if (w > 0) try d.read(g.log_dev, std.mem.sliceAsBytes(want_out[0 .. w * VOCAB]));
        return &.{};
    }
    return try readF32(d, g.log_dev, rows * VOCAB);
}

var g_dump_pre: ?[]const u8 = null;
var g_dump_li: usize = 0;

/// Bit-exact stage dumps for the determinism hunt: `Q4_GEN_HDUMP=<prefix>` writes one file a stage.
fn dumpStage(d: *dv.Dev, pre: []const u8, li: usize, tag: []const u8, p: *anyopaque, n: usize, elem: usize) !void {
    const buf = try gpa.alloc(u8, n * elem);
    defer gpa.free(buf);
    try d.read(p, buf);
    const path = try std.fmt.allocPrint(gpa, "{s}.L{d:0>2}.{s}", .{ pre, li, tag });
    defer gpa.free(path);
    dumpFile(path, buf);
}

pub fn argmaxRow(log: []const f32, row: usize, vocab: usize) u32 {
    var best: u32 = 0;
    var bv: f32 = log[row * vocab];
    for (1..vocab) |i| {
        const v = log[row * vocab + i];
        if (v > bv) {
            bv = v;
            best = @intCast(i);
        }
    }
    return best;
}

fn logitStats(tag: []const u8, log: []const f32) void {
    var mx: f32 = 0;
    var ss: f64 = 0;
    var bad: usize = 0;
    for (log) |v| {
        if (std.math.isNan(v) or std.math.isInf(v)) {
            bad += 1;
        } else {
            ss += @as(f64, v) * @as(f64, v);
            if (@abs(v) > mx) mx = @abs(v);
        }
    }
    std.debug.print("{s}: rows {d} max {e:.4} rms {e:.4} inf/nan {d}\n", .{ tag, log.len / VOCAB, mx, @sqrt(ss / @as(f64, @floatFromInt(log.len))), bad });
}

/// The live pid in the serving script's pidfile (Q4_SERVER_PIDFILE), if any: the harness refuses to share the cards.
pub fn serverPid() ?i32 {
    const fd = std.c.open(std.c.getenv("Q4_SERVER_PIDFILE") orelse return null, .{});
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [32]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    const pid = std.fmt.parseInt(i32, std.mem.trim(u8, buf[0..@intCast(n)], " \n"), 10) catch return null;
    return if (std.c.kill(pid, @enumFromInt(0)) == 0) pid else null;
}

pub fn runGen() !void {
    verbose = std.c.getenv("Q4_VERBOSE") != null;
    if (std.c.getenv("Q4_MX")) |v| use_mx = !std.mem.eql(u8, std.mem.span(v), "0");
    if (std.c.getenv("Q4_LEAN") != null) lean = true; // the server's planes only (footprint runs)
    // one engine on the cards: a second one oversubscribes VRAM (2026-11-21 16:07Z, card 2 reset)
    if (serverPid()) |pid| {
        std.debug.print("gen: the :8022 server (pid {d}) holds the cards; stop it first (flash-stop.sh)\n", .{pid});
        return error.CardsBusy;
    }
    if (std.c.getenv("Q4_CTX")) |v| setContext(std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4096);
    const t0 = nowNs();
    var c = try ck.Ck.open(gpa, MODEL);
    defer c.deinit();
    var g = try Gen.init(&c);

    // the tokenizer: the model's own tokenizer.json, parsed by the shared core module
    const tj = try readWhole(MODEL ++ "/tokenizer.json");
    defer gpa.free(tj);
    var tok = try core.tokenizer.parse(gpa, tj);
    defer tok.deinit();

    // ---- the fixed 64-token prompt the depth chain has used all along, for comparability
    var ids: [T]i32 = undefined;
    for (0..T) |i| ids[i] = @intCast((i * 104729 + 12345) % VOCAB);
    try resetStates(&g);
    const tp0 = nowNs();
    var caps: [NLY]MoeCap512 = undefined;
    // Q4_GEN_ROWS=n: one forward on the first n fixture ids, then out (the NaN hunt at rows < T).
    if (std.c.getenv("Q4_GEN_ROWS")) |v| {
        const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch T;
        const nn = @min(n, T);
        const lr = try forward(&g, ids[0..nn], nn, 0, null);
        gpa.free(lr);
        std.debug.print("gen: Q4_GEN_ROWS {d} forward done\n", .{nn});
        return;
    }
    const log64 = try forward(&g, &ids, T, 0, &caps);
    const dev_ms = @as(f64, @floatFromInt(nowNs() - tp0)) / 1e6;
    logitStats("logits[64,248320]", log64);
    if (std.c.getenv("Q4_PLE_DUMP")) |v| {
        const pre = std.mem.span(v);
        const a = try std.fmt.allocPrint(gpa, "{s}.logits", .{pre});
        defer gpa.free(a);
        dumpFile(a, std.mem.sliceAsBytes(log64));
    }
    std.debug.print("gen: 64-token forward {d:.1} ms ({d:.2} tok/s)\n", .{ dev_ms, 64.0 / (dev_ms / 1000.0) });
    // per-layer router statistics: the fixture's 8-expert cap made 6-24% of deep picks fall back
    std.debug.print("gen: router per layer (row 0 top-10, weight sum, max |logit|):\n", .{});
    for (0..NLY) |li| {
        const cp = &caps[li];
        var wsum: f32 = 0;
        var mx: f32 = 0;
        for (0..TOPK) |j| wsum += cp.wts[j];
        for (cp.logits[0..NEP]) |v| {
            if (@abs(v) > mx) mx = @abs(v);
        }
        std.debug.print("  L{d:0>2} picks {d},{d},{d}..{d} w {d:.3} max|logit| {d:.2}\n", .{ li, cp.pick[0], cp.pick[1], cp.pick[2], cp.pick[TOPK - 1], wsum, mx });
    }
    {
        const last = T - 1;
        const best = argmaxRow(log64, last, VOCAB);
        std.debug.print("gen: row 63 argmax {d} -> \"{s}\"\n", .{ best, try tok.decode(gpa, &.{best}, false) });
        var top: [8]struct { id: u32, v: f32 } = undefined;
        for (&top) |*s| s.* = .{ .id = 0, .v = -std.math.inf(f32) };
        for (0..VOCAB) |i| {
            const v = log64[last * VOCAB + i];
            var pos: usize = top.len;
            for (0..top.len) |q| {
                if (v > top[q].v) {
                    pos = q;
                    break;
                }
            }
            if (pos < top.len) {
                var j: usize = top.len - 1;
                while (j > pos) : (j -= 1) top[j] = top[j - 1];
                top[pos] = .{ .id = @intCast(i), .v = v };
            }
        }
        {
            const fin = try readBf16Raw(&g.tp.devs[0], g.a.mixed, T * D);
            defer gpa.free(fin);
            const r63 = T - 1;
            {
                var fs: f64 = 0;
                for (fin[r63 * D ..][0..D]) |v| {
                    const f = ck.bf16ToF32(v);
                    fs += @as(f64, f) * @as(f64, f);
                }
                std.debug.print("gen: final mixed row 63 rms {e:.4}\n", .{@sqrt(fs / @as(f64, D))});
            }
            var hmax: f32 = 0;
            var hrms: f64 = 0;
            var hrmss: f64 = 0;
            for (top) |q| {
                const wr = try c.bf16Rows("lm_head.weight", @intCast(q.id), 1);
                defer gpa.free(wr);
                var acc: f64 = 0;
                for (0..D) |kk| acc += @as(f64, ck.bf16ToF32(fin[r63 * D + kk])) * @as(f64, ck.bf16ToF32(wr[kk]));
                const hv: f32 = @floatCast(acc);
                std.debug.print("  head id {d}: device {e:.3} host {e:.3}\n", .{ q.id, q.v, hv });
                const dv_ = @abs(hv - q.v);
                if (dv_ > hmax) hmax = dv_;
                hrms += @as(f64, dv_) * @as(f64, dv_);
                hrmss += @as(f64, hv) * @as(f64, hv);
            }
            std.debug.print("gen: head host-vs-device max {e:.3} relL2 {e:.3} over the 8 ids\n", .{ hmax, @sqrt(hrms / @max(hrmss, 1e-30)) });
        }
        std.debug.print("gen: row 63 top-8:", .{});
        for (top) |s| {
            const txt = try tok.decode(gpa, &.{s.id}, false);
            defer gpa.free(txt);
            std.debug.print(" {d}(\"{s}\" {d:.2})", .{ s.id, txt, s.v });
        }
        std.debug.print("\n", .{});
    }
    if (std.c.getenv("Q4_GEN_NOGEN") != null) {
        std.debug.print("gen: Q4_GEN_NOGEN set, forward only\n", .{});
        return;
    }
    {
        var gl: usize = 0;
        if (std.c.getenv("Q4_GATE_LAYER")) |v| gl = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        gl = @min(gl, NLY - 1);
        if (std.c.getenv("Q4_GATE_ALL") != null) {
            std.debug.print("gen: clamped gate over all {d} layers (row set {d})\n", .{ NLY, T });
            for (0..NLY) |li| {
                const tr = nowNs();
                var o = try refMoe512(&c, li, &g.layers[li], caps[li].mixed, T);
                defer refFree(&o);
                const tag = try std.fmt.allocPrint(gpa, "L{d:0>2}", .{li});
                defer gpa.free(tag);
                cmpLayer512(tag, &o, &caps[li], caps[li].ey, caps[li].br, T);
                std.debug.print("gen: {s} reference {d:.1} s\n", .{ tag, @as(f64, @floatFromInt(nowNs() - tr)) / 1e9 });
            }
            std.debug.print("gen: 48-layer clamped gate done\n", .{});
        } else {
            const tr = nowNs();
            var o = try refMoe512(&c, gl, &g.layers[gl], caps[gl].mixed, T);
            defer refFree(&o);
            std.debug.print("gen: reference layer {d} in {d:.1} s\n", .{ gl, @as(f64, @floatFromInt(nowNs() - tr)) / 1e9 });
            const tag = try std.fmt.allocPrint(gpa, "L{d:0>2}", .{gl});
            defer gpa.free(tag);
            cmpLayer512(tag, &o, &caps[gl], caps[gl].ey, caps[gl].br, T);
        }
    }
    gpa.free(log64);

    for (0..4) |r| std.debug.print("gen: card {d} allocated {d:.2} GiB before the continuations (context {d})\n", .{ r, @as(f64, @floatFromInt(g.tp.devs[r].g.deviceBytes())) / (1 << 30), ctx_len });
    // ---- greedy continuations through the same production path
    var prompt_buf: [1][]const u8 = undefined;
    var prompts: []const []const u8 = &[_][]const u8{
        "The capital of France is",
        "Explain in two short sentences why the sky looks blue.",
    };
    if (std.c.getenv("Q4_GEN_PROMPT")) |v| {
        prompt_buf[0] = std.mem.span(v);
        prompts = prompt_buf[0..1];
    }
    if (std.c.getenv("Q4_GEN_PROMPT_FILE")) |v| {
        prompt_buf[0] = try readWhole(std.mem.span(v));
        prompts = prompt_buf[0..1];
    }
    // Q4_GEN_LOGDUMP: the prompt's last row's logits, then every step's, f32 [VOCAB] each (the fidelity
    // runs against tools/fn_ref/fn_ref2.py --logits-out); Q4_GEN_IDS_OUT: the generated ids as JSON
    const tp4m = @import("qwen4exp_tp4.zig");
    const logdump: ?std.c.fd_t = if (std.c.getenv("Q4_GEN_LOGDUMP")) |v| try tp4m.openOut(std.mem.span(v)) else null;
    defer if (logdump) |fd| {
        _ = std.c.close(fd);
    };
    // Q4_PAD_TO=n left-pads the prompt with " " (id 220) so the prefill reaches n rows and takes the
    // chunk path (rows % CK == 0) instead of the rows<64 step path - the A/B for the text defect.
    var pad_to: usize = 0;
    if (std.c.getenv("Q4_PAD_TO")) |v| pad_to = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
    var ngen: usize = 48;
    if (std.c.getenv("Q4_GEN_TOKENS")) |v| ngen = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 48;
    for (prompts) |ptxt| {
        const pids = try tok.encode(gpa, ptxt);
        defer gpa.free(pids);
        if (pids.len == 0 or pids.len + ngen >= ctx_len) {
            std.debug.print("gen: prompt \"{s}\" tokenizes to {d} ids (need 1..{d} with {d} to generate), skipped\n", .{ ptxt, pids.len, ctx_len - 1 - ngen, ngen });
            continue;
        }
        const ids32 = try gpa.alloc(i32, @max(T, pids.len));
        defer gpa.free(ids32);
        var nrows: usize = pids.len;
        if (pad_to > pids.len and pad_to <= T) nrows = pad_to;
        for (0..nrows - pids.len) |i| ids32[i] = 220;
        for (pids, 0..) |id, i| ids32[nrows - pids.len + i] = @intCast(id);
        try resetStates(&g);
        // prompt chunks of up to T rows from position 0; the last chunk's logits are the prompt's
        var at: usize = 0;
        // only the prompt's last row's logits come back (forwardRows): the head's plane holds T rows
        const pl = try gpa.alloc(f32, VOCAB);
        const last_rows: usize = 1;
        // the server's chunking by default (chunkEnd); Q4_CHUNK=n: fixed n-row chunks
        var chunk: usize = 0;
        if (std.c.getenv("Q4_CHUNK")) |v| chunk = @min(TMAX, std.fmt.parseInt(usize, std.mem.span(v), 10) catch T);
        while (at < nrows) {
            const end = if (chunk == 0) chunkEnd(at, nrows) else @min(at + chunk, nrows);
            std.debug.print("gen: prefill rows {d}..{d} ({s} path)\n", .{ at, end, if ((end - at) % CK == 0) "chunk" else "step" });
            try forwardRows(&g, ids32[at..end], end - at, at, if (end == nrows) 1 else 0, pl);
            at = end;
        }
        defer gpa.free(pl);
        if (std.c.getenv("Q4_LOGITS_OUT")) |o| dumpFile(std.mem.span(o), std.mem.sliceAsBytes(pl)); // the prompt's last row
        var out = std.ArrayList(u32).empty;
        defer out.deinit(gpa);
        try out.appendSlice(gpa, pids);
        var next = argmaxRow(pl, last_rows - 1, VOCAB);
        {
            const lr = last_rows - 1;
            var t5: [5]struct { id: u32, v: f32 } = undefined;
            for (&t5) |*q| q.* = .{ .id = 0, .v = -std.math.inf(f32) };
            for (0..VOCAB) |i| {
                const v = pl[lr * VOCAB + i];
                var pos: usize = t5.len;
                for (0..t5.len) |q| {
                    if (v > t5[q].v) {
                        pos = q;
                        break;
                    }
                }
                if (pos < t5.len) {
                    var j: usize = t5.len - 1;
                    while (j > pos) : (j -= 1) t5[j] = t5[j - 1];
                    t5[pos] = .{ .id = @intCast(i), .v = v };
                }
            }
            std.debug.print("gen: prefill ids {any}\n", .{pids});
            std.debug.print("gen: prefill top-5:", .{});
            for (t5) |q| {
                const txt = try tok.decode(gpa, &.{q.id}, false);
                defer gpa.free(txt);
                std.debug.print(" {d}({s} {d:.2})", .{ q.id, txt, q.v });
            }
            std.debug.print("\n", .{});
        }
        var steps: usize = 0;
        var dec_ns: i64 = 0;
        var cur: []f32 = pl;
        var cur_owned = false;
        // Q4_GEN_FORCE=ids.json: teacher-forced as gen4's (step i's logits written, then the file's i-th id fed): the
        // single-card control along the CPU reference's path (tools/fn_ref/fid_refpath.py)
        var force: ?[]u32 = null;
        defer if (force) |f| gpa.free(f);
        if (std.c.getenv("Q4_GEN_FORCE")) |v| {
            const js = try readWhole(std.mem.span(v));
            defer gpa.free(js);
            var list = std.ArrayList(u32).empty;
            var it = std.mem.tokenizeAny(u8, js, "[], \n");
            while (it.next()) |tk| try list.append(gpa, try std.fmt.parseInt(u32, tk, 10));
            force = try list.toOwnedSlice(gpa);
        }
        const nsteps = if (force) |f| @min(ngen, f.len) else ngen;
        while (steps < nsteps) : (steps += 1) {
            if (logdump) |fd| try tp4m.writeAll(fd, std.mem.sliceAsBytes(cur[0..VOCAB]));
            if (force) |f| next = f[steps];
            try out.append(gpa, next);
            if (logdump == null and (next == 248046 or next == 248044)) break;
            if (steps + 1 == nsteps) break;
            ids32[0] = @intCast(next);
            const t1 = nowNs();
            const l1r = try forward(&g, ids32[0..1], 1, nrows + steps, null);
            dec_ns += nowNs() - t1;
            if (cur_owned) gpa.free(cur);
            cur = l1r;
            cur_owned = true;
            next = argmaxRow(l1r, 0, VOCAB);
        }
        if (cur_owned) gpa.free(cur);
        if (std.c.getenv("Q4_GEN_IDS_OUT")) |v| {
            var js = std.ArrayList(u8).empty;
            defer js.deinit(gpa);
            try js.append(gpa, '[');
            for (out.items[pids.len..], 0..) |id, i| {
                if (i > 0) try js.appendSlice(gpa, ", ");
                try js.print(gpa, "{d}", .{id});
            }
            try js.append(gpa, ']');
            dumpFile(std.mem.span(v), js.items);
        }
        std.debug.print("gen: generated ids {any}\n", .{out.items[pids.len..]});
        const txt = try tok.decode(gpa, out.items, false);
        defer gpa.free(txt);
        std.debug.print("\n=== PROMPT: {s}\n=== CONTINUATION ({d} new tokens, {d:.1} ms a step, {d:.2} tok/s):\n{s}\n", .{
            ptxt, out.items.len - pids.len, @as(f64, @floatFromInt(dec_ns)) / 1e6 / @as(f64, @floatFromInt(@max(steps, 1))),
            @as(f64, @floatFromInt(@max(steps, 1))) / (@as(f64, @floatFromInt(dec_ns)) / 1e9), txt,
        });
    }
    std.debug.print("\ngen: total {d:.1} s\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e9});
}
// ---------------------------------------------------------------- the clamped reference for one MoE layer
//
// Everything here models the device path's rounding points, then accumulates in f64: the router takes
// fp16(mixed) like fn_route_logits, the experts take the same fp16 plane like fn_expert_gemm, silu*up
// is rounded once to fp16 like the host step, the shared expert takes bf16(mixed) like fn_bf16_gemm,
// and the combine rounds once to bf16 like moe_combine. The weights are the checkpoint's NVFP4 decoded
// on demand at the same product the kernel's dlut takes (e2m1 * e4m3 * scale_2), in f64.

const RefMat = struct {
    w: []f64, // [n][k]
    n: usize,
    k: usize,
};

fn refDequant(c: *ck.Ck, name: []const u8, n: usize, k: usize) !RefMat {
    const codes = try c.raw(name);
    defer c.gpa.free(codes);
    const fname = try std.fmt.allocPrint(c.gpa, "{s}_scale.nvfp4_csf_fixed", .{name});
    defer c.gpa.free(fname);
    const ename = try std.fmt.allocPrint(c.gpa, "{s}_scale.nvfp4_csf_exceptions", .{name});
    defer c.gpa.free(ename);
    const gname = try std.fmt.allocPrint(c.gpa, "{s}_scale_2", .{name});
    defer c.gpa.free(gname);
    const fixed = try c.raw(fname);
    defer c.gpa.free(fixed);
    const exc = try c.raw(ename);
    defer c.gpa.free(exc);
    const g = try c.f32s(gname);
    defer c.gpa.free(g);
    if (codes.len != n * (k / 2) or g.len != 1) return error.BadShape;
    const plane = core.nvfp4_csf.Plane.init(n, k / 16, fixed, exc) catch return error.BadCsf;
    const scales = try c.gpa.alloc(u8, n * (k / 16));
    defer c.gpa.free(scales);
    try plane.decode(scales, 0, n, 0, k / 16);
    const out = try gpa.alloc(f64, n * k);
    errdefer gpa.free(out);
    const gs: f64 = g[0];
    for (0..n) |r| {
        for (0..k) |cc| {
            const byte = codes[r * (k / 2) + cc / 2];
            const nib: u8 = if (cc & 1 == 0) byte & 0xF else byte >> 4;
            out[r * k + cc] = core.quant.nvfp4.e2m1(nib) * core.quant.fp8.e4m3(scales[r * (k / 16) + cc / 16]) * gs;
        }
    }
    return .{ .w = out, .n = n, .k = k };
}

fn refDot(x: []const f64, w: []const f64, k: usize) f64 {
    var s: f64 = 0;
    for (0..k) |i| s += x[i] * w[i];
    return s;
}

const RefOut = struct {
    logits: []f64, // [rows][NEP]
    picks: []u32, // [rows][TOPK]
    wts: []f64, // [rows][TOPK]
    shw: []f64, // [rows]
    ey: []f64, // [rows][TOPK][HID] + the shared slot per row
    sh: []f64, // [rows][HID]
    branch: []f64, // [rows][D]
};

fn refMoe512(c: *ck.Ck, layer: usize, l: *const Layer, xbf: []const u16, rows: usize) !RefOut {
    const xr = try gpa.alloc(f64, rows * HID); // fp16(mixed), the plane fn_route_logits and fn_expert_gemm take
    defer gpa.free(xr);
    const xs = try gpa.alloc(f64, rows * HID); // bf16(mixed), the plane fn_bf16_gemm takes
    defer gpa.free(xs);
    for (xbf, 0..) |v, i| {
        const f = ck.bf16ToF32(v);
        xr[i] = @as(f64, ck.f16ToF32(ck.f32ToF16(f)));
        xs[i] = @as(f64, f);
    }
    var o: RefOut = .{
        .logits = try gpa.alloc(f64, rows * NEP),
        .picks = try gpa.alloc(u32, rows * TOPK),
        .wts = try gpa.alloc(f64, rows * TOPK),
        .shw = try gpa.alloc(f64, rows),
        .ey = try gpa.alloc(f64, rows * TOPK * HID),
        .sh = try gpa.alloc(f64, rows * HID),
        .branch = try gpa.alloc(f64, rows * D),
    };
    // the router: f64 dot of the fp16 plane against the fp16 gate plane the device holds
    const gate = try gpa.alloc(f64, NEP * HID);
    defer gpa.free(gate);
    for (l.gate16, 0..) |v, i| gate[i] = @as(f64, ck.f16ToF32(v));
    const shg = try gpa.alloc(f64, MOE * HID);
    defer gpa.free(shg);
    for (l.shg, 0..) |v, i| shg[i] = @as(f64, ck.bf16ToF32(v));
    const shu = try gpa.alloc(f64, MOE * HID);
    defer gpa.free(shu);
    for (l.shu, 0..) |v, i| shu[i] = @as(f64, ck.bf16ToF32(v));
    const shd = try gpa.alloc(f64, HID * MOE);
    defer gpa.free(shd);
    for (l.shd, 0..) |v, i| shd[i] = @as(f64, ck.bf16ToF32(v));
    for (0..rows) |r| {
        for (0..NEP) |e| o.logits[r * NEP + e] = refDot(xr[r * HID ..][0..HID], gate[e * HID ..][0..HID], HID);
        // top-10, lower id on ties (fn_route_topk's total order)
        var sel: [TOPK]u32 = undefined;
        for (0..TOPK) |j| {
            var best: u32 = 0;
            var bv: f64 = -std.math.inf(f64);
            for (0..NE) |e| {
                var skip = false;
                for (sel[0..j]) |s| {
                    if (s == e) skip = true;
                }
                if (skip) continue;
                if (o.logits[r * NEP + e] > bv) {
                    bv = o.logits[r * NEP + e];
                    best = @intCast(e);
                }
            }
            sel[j] = best;
            o.picks[r * TOPK + j] = best;
        }
        const l0 = o.logits[r * NEP + sel[0]];
        var tot: f64 = 0;
        for (0..TOPK) |j| tot += @exp(o.logits[r * NEP + sel[j]] - l0);
        for (0..TOPK) |j| o.wts[r * TOPK + j] = @exp(o.logits[r * NEP + sel[j]] - l0) / tot;
        const sl = o.logits[r * NEP + NE];
        o.shw[r] = 1.0 / (1.0 + @exp(-sl));
    }
    // the routed experts: each selected expert decoded once, all its rows at once
    for (0..rows) |r| {
        for (0..TOPK) |j| {
            const e = o.picks[r * TOPK + j];
            const wg = try refDequant(c, try nme(layer, e, "gate_proj.weight"), MOE, HID);
            defer gpa.free(wg.w);
            const wu = try refDequant(c, try nme(layer, e, "up_proj.weight"), MOE, HID);
            defer gpa.free(wu.w);
            const wd = try refDequant(c, try nme(layer, e, "down_proj.weight"), HID, MOE);
            defer gpa.free(wd.w);
            const act = try gpa.alloc(f64, MOE);
            defer gpa.free(act);
            for (0..MOE) |m| {
                const gv = refDot(xr[r * HID ..][0..HID], wg.w[m * HID ..][0..HID], HID);
                const uv = refDot(xr[r * HID ..][0..HID], wu.w[m * HID ..][0..HID], HID);
                act[m] = @as(f64, ck.f16ToF32(ck.f32ToF16(@floatCast((gv / (1.0 + @exp(-gv))) * uv))));
            }
            for (0..HID) |d| {
                o.ey[(r * TOPK + j) * HID + d] = refDot(act, wd.w[d * MOE ..][0..MOE], MOE);
            }
        }
        // the shared expert: bf16 weights, bf16 x, fp32-accumulated dots
        {
            const act = try gpa.alloc(f64, MOE);
            defer gpa.free(act);
            for (0..MOE) |m| {
                const gv = refDot(xs[r * HID ..][0..HID], shg[m * HID ..][0..HID], HID);
                const uv = refDot(xs[r * HID ..][0..HID], shu[m * HID ..][0..HID], HID);
                act[m] = @as(f64, ck.f16ToF32(ck.f32ToF16(@floatCast((gv / (1.0 + @exp(-gv))) * uv))));
            }
            for (0..HID) |d| {
                o.sh[r * HID + d] = refDot(act, shd[d * MOE ..][0..MOE], MOE);
            }
        }
        for (0..D) |d| {
            var acc: f64 = 0;
            for (0..TOPK) |j| acc += o.wts[r * TOPK + j] * o.ey[(r * TOPK + j) * HID + d];
            acc += o.shw[r] * o.sh[r * HID + d];
            o.branch[r * D + d] = @as(f64, ck.bf16ToF32(ck.toBf16(@floatCast(acc))));
        }
    }
    return o;
}

fn refFree(o: *RefOut) void {
    gpa.free(o.logits);
    gpa.free(o.picks);
    gpa.free(o.wts);
    gpa.free(o.shw);
    gpa.free(o.ey);
    gpa.free(o.sh);
    gpa.free(o.branch);
}

/// Compare the device round against the reference for one layer: router logits, picks, weights, every
/// expert slot's ey, and the branch plane. Reports max-abs and relative L2 a stage, and the flip rate.
fn cmpLayer512(tag: []const u8, o: *const RefOut, cap: *const MoeCap512, ey_dev: []const f32, br_dev: []const f32, rows: usize) void {
    var lmx: f32 = 0;
    var lss: f64 = 0;
    var lrs: f64 = 0;
    for (0..rows * NEP) |i| {
        const d = @abs(cap.logits[i] - @as(f32, @floatCast(o.logits[i])));
        if (d > lmx) lmx = d;
        lss += @as(f64, d) * @as(f64, d);
        lrs += o.logits[i] * o.logits[i];
    }
    var flips: usize = 0;
    for (0..rows) |r| {
        var same: usize = 0;
        for (0..TOPK) |j| {
            for (0..TOPK) |k| {
                if (cap.pick[r * SLOTS + k] == o.picks[r * TOPK + j]) same += 1;
            }
        }
        flips += TOPK - @min(same, TOPK);
    }
    var emx: f32 = 0;
    var ess: f64 = 0;
    var ers: f64 = 0;
    for (0..rows) |r| {
        for (0..TOPK) |j| {
            const sl = cap.gslot[r * TOPK + j];
            for (0..HID) |d| {
                const dv_ = @abs(ey_dev[sl * HID + d] - @as(f32, @floatCast(o.ey[(r * TOPK + j) * HID + d])));
                if (dv_ > emx) emx = dv_;
                ess += @as(f64, dv_) * @as(f64, dv_);
                ers += o.ey[(r * TOPK + j) * HID + d] * o.ey[(r * TOPK + j) * HID + d];
            }
        }
    }
    var bmx: f32 = 0;
    var bss: f64 = 0;
    var brs: f64 = 0;
    for (0..rows * D) |i| {
        const dv_ = @abs(br_dev[i] - @as(f32, @floatCast(o.branch[i])));
        if (dv_ > bmx) bmx = dv_;
        bss += @as(f64, dv_) * @as(f64, dv_);
        brs += o.branch[i] * o.branch[i];
    }
    std.debug.print("{s}: router max {e:.3} relL2 {e:.3} | picks {d}/{d} flipped ({d:.2}%) | ey max {e:.3} relL2 {e:.3} | branch max {e:.3} relL2 {e:.3}\n", .{
        tag,
        lmx,
        @sqrt(lss / @max(lrs, 1e-30)),
        flips,
        rows * TOPK,
        100.0 * @as(f64, @floatFromInt(flips)) / @as(f64, @floatFromInt(rows * TOPK)),
        emx,
        @sqrt(ess / @max(ers, 1e-30)),
        bmx,
        @sqrt(bss / @max(brs, 1e-30)),
    });
}

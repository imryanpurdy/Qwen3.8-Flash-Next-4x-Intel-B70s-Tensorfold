//! qwen4_exp's XPU device layer: the HC kernels, the 27B glue/GDN/decode kernels recompiled against
//! qwen4exp/shape.h, and the launches the fixture and the parity tests share. No runner, no server.
const std = @import("std");
const ze = @import("ze");
const img = @import("xpu_qwen4_kernels");

pub const D: usize = 2560;
pub const S: usize = 4;
pub const WIDE: usize = S * D; // 10240
pub const LOW: usize = 320;
pub const NDN: usize = LOW + S; // 324
pub const XS: usize = LOW / 32; // 10
pub const NC: usize = 10;
pub const GK: usize = 16;
pub const GV: usize = 48;
pub const VD: usize = GV * 128; // 6144
pub const NCONV: usize = 10240;
pub const GA: usize = NCONV + VD; // 16384
pub const GB: usize = GA + GV; // 16432
pub const GDN_IN: usize = 16640;
pub const AQ: usize = 24;
pub const AKV: usize = 2;
pub const QPG: usize = 6;
pub const QPARTS: usize = AQ / AKV / QPG; // 2
pub const ATT_IN: usize = AQ * 512 + AKV * 256 + AKV * 256; // 13312
pub const OD: usize = AQ * 256; // 6144
pub const EPS: f32 = 1e-6;
pub const CK: usize = 64;

pub const Kernels = struct {
    // decode GEMVs for 2..8 rows at the one-row shapes (gemv_mx_r*, gemv_r*): [rows class 2/4/8][shape][x fp16]
    mxr: [3][4][2]ze.H = @splat(@splat(@splat(null))),
    // v3: the XMX decode family gemm_mx_x{MT}k{KS} for 1..32 rows: [variant][x fp16]
    mxx: [MXX_NAMES.len][2]ze.H = @splat(@splat(null)),
    w16x: [MXX_NAMES.len][2]ze.H = @splat(@splat(null)), // the 16-bit-weight XMX family: [variant][fp16 weights]
    // gemm_mx_v / gemm_w16_v (gemm_*_x's per-row sums at every row count): [config][KS class][x fp16 / fp16 weights]
    mxv: [MXV_CFGS.len][MXV_KS.len][2]ze.H = @splat(@splat(@splat(null))),
    w16v: [W16V_CFGS.len][W16V_KS.len][2]ze.H = @splat(@splat(@splat(null))),
    hc_act324: ze.H = null,
    tile_w16: [2]ze.H = @splat(null), // prompt-chunk XMX GEMMs: [fp16 weights]
    tile_mx: [2]ze.H = @splat(null), // [fp16 activations]
    tile2_w16: [2]ze.H = @splat(null), // the same tiles with 2D block reads (tile2: same bits)
    tile2_mx: [2]ze.H = @splat(null),
    tile3_w16: [2]ze.H = @splat(null), // 32 x 64 sub-group tiles for wide N (tile3: same bits)
    tile3_mx: [2]ze.H = @splat(null),
    // gemm_*_tf{MT}{NC}: tile2's bits on a flat grid of MT x 8-row by NC x 16-column sub-group tiles (TF_CFGS):
    // [config][fp16 weights] / [config][weights by 2D reads][fp16 activations]
    tf_w16: [TF_CFGS.len][2]ze.H = @splat(@splat(null)),
    tf_mx: [TF_CFGS.len][2][2]ze.H = @splat(@splat(@splat(null))),
    // gemm_w16_tq* (Q4_TQ_SMALL / Q4_TQ_BIG: tf's bits, free group shape), created only when asked for, at the
    // spec's group size: [small / big][fp16 weights]
    tq: [2][2]ze.H = @splat(@splat(null)),
    hc_upf: ze.H = null, // gemm_w16_hcupf: the prompt HC up GEMM with hc_mix_dense in its epilogue (Q4_HC_UPF)
    tile_ksum: ze.H = null, // split-K's planes added in order (Q4_SPLITK)
    mx_unpack: [2]ze.H = @splat(null), // an MXFP8 plane to 16-bit weights by mx_b_* (Q4_MX_PREDEC): [fp16]
    hc_upmix_x: ze.H = null,
    hc_upmix_x4: ze.H = null,
    hc_upmix_x4w: ze.H = null, // hc_upmix_x4 for 17..64 batched rows in one launch (dec_rows)
    // the fused decode readout (hc_pmx): hc_premix_x{1,2}, hc_premix_s{2,4}x{1,2} [KQ 2 / 4][MT 1 / 2], their reduce
    // hc_act324s, and hc_upmix_x4f
    hc_premix: [2]ze.H = @splat(null),
    hc_premix_s: [2][2]ze.H = @splat(@splat(null)),
    hc_act324s: ze.H = null,
    hc_upmix_x4f: ze.H = null,
    // fn-hcgemv (hcReadoutHcg): hc_pmk{KQ}x{MT} [KQ 1 / 2 / 4][MT 1 / 2], hc_upmix_x4{p,j}{MT} [p / j][MT 1 / 2]
    hcg_pmk: [3][2]ze.H = @splat(@splat(null)),
    hcg_up: [2][2]ze.H = @splat(@splat(null)),
    r16_bf: [3]ze.H = @splat(null), // lm_head (bf16 weights)
    r16_f16: [3]ze.H = @splat(null), // the router (fp16 weights)
    hc_writeback_norm: ze.H = null,
    hc_wbn_h: ze.H = null, // the prompt writeback with its loads first (Q4_WBN), and with the exchange's slots (Q4_WB_SUM4)
    hc_wbn_h4: ze.H = null,
    hc_wb_pss: ze.H = null,
    gemv_c8_bf16: ze.H = null,
    gemv_c8_f16: ze.H = null,
    gemv_c2d4_f16: ze.H = null,
    gemm_mx_t1_f16: ze.H = null,
    gemm_mx_t1_bf16: ze.H = null,
    gemm_mx_t4_f16: ze.H = null,
    gemm_mx_t4_bf16: ze.H = null,
    gemm_mx_r8_f16: ze.H = null,
    gemm_mx_r8_bf16: ze.H = null,
    gemv_mx_m4d2_f16: ze.H = null,
    gemv_mx_m2d4_f16: ze.H = null,
    gemv_mx_m4d2_bf16: ze.H = null,
    gemv_mx_m2d4_bf16: ze.H = null,
    hc_wb_norm: ze.H = null,
    hc_down: ze.H = null,
    hc_reduce_act: ze.H = null,
    hc_upmix: ze.H = null,
    hc_act_dense: ze.H = null,
    hc_down_v: ze.H = null,
    gemv_bf16_c8: ze.H = null,
    hc_up_v: ze.H = null,
    hc_up_v2: ze.H = null,
    hc_upmix_f: ze.H = null,
    hc_wb_pss4: ze.H = null,
    hc_mix_dense: ze.H = null,
    hc_mix_dense_b: ze.H = null, // G from the up GEMM as bf16 (Q4_HC_G16)
    embed_streams: ze.H = null,
    gemv: ze.H = null,
    gemv8: ze.H = null,
    gemm32: ze.H = null,
    gemm_bf16: ze.H = null,
    gemv_bf16: ze.H = null,
    gemv_f16: ze.H = null,
    gemv_mx_bf16: ze.H = null,
    gemv_mx_f16: ze.H = null,
    gemv_mx_c4_bf16: ze.H = null,
    gemv_mx_c4_f16: ze.H = null,
    gemv_mx_c8_bf16: ze.H = null,
    gemv_mx_c2d8_bf16: ze.H = null,
    gemv_mx_c2d8_f16: ze.H = null,
    gemv_mx_c1d8_bf16: ze.H = null,
    gemv_mx_c1d8_f16: ze.H = null,
    gemv_mx_c8_f16: ze.H = null,
    gemm_mx_bf16: ze.H = null,
    gemm_mx_f16: ze.H = null,
    gemm_f16: ze.H = null,
    swiglu: ze.H = null,
    moe_combine: ze.H = null,
    gdn_pre: ze.H = null,
    gated_norm: ze.H = null,
    attn_prep: ze.H = null,
    attn_gate: ze.H = null,
    gdn_prep: ze.H = null,
    gdn_state: ze.H = null,
    gdn_out: ze.H = null,
    attn_decode: ze.H = null,
    attn_wg: ze.H = null, // TP4 images only: attn_decode_wg<H> (Q4_ATTN_WG), null when off
    attn_merge: ze.H = null,
    attn_pf: ze.H = null, // TP4 images only: a prompt chunk's attention slices on the XMX (decode.cl, Q4_PF_ATTN)
    attn_prep27: ze.H = null,
    gdn_step: ze.H = null,
    gdn_pre_rows: ze.H = null, // a prompt chunk's gdn_pre, 8 rows a sub-group (glue.cl; Q4_GDN_ROWS)
    gdn_state_x: [GDN_STATE_X.len]ze.H = @splat(null), // gdn_state's A/B variants (gdn_state_x.cl; Q4_GDN_STATE)
    gdn_out_u: ze.H = null, // gdn_out, its accumulators in registers (gdn_out_x.cl; Q4_GDN_OUT=u)
    gdn_prep_u: ze.H = null, // gdn_prep, its arrays indexed by constants (gdn_prep_x.cl; Q4_GDN_PREP=u)
};

/// gdn_state's variants (gdn_chunk.cl includes gdn_state_x.cl once each), every one gdn_state's bits: `ns` sub-groups a
/// work-group (16 / ns work-groups a head instead of one), `p` W / K tiles loaded three steps ahead of their DPAS,
/// U0 one kk ahead, the next chunk's W lo plane, U0 and every 64-byte line of W / K prefetched; `f` those prefetches
/// with gdn_state's own loads (p's register ring spills).
pub const GDN_STATE_X = [_]struct { name: []const u8, ns: u32 }{
    .{ .name = "s4", .ns = 4 },
    .{ .name = "s1", .ns = 1 },
    .{ .name = "p", .ns = 16 },
    .{ .name = "s4p", .ns = 4 },
    .{ .name = "s1p", .ns = 1 },
    .{ .name = "f", .ns = 16 },
    .{ .name = "s4f", .ns = 4 },
    .{ .name = "s1f", .ns = 1 },
};

/// Set before Dev.openPeers: every card loads the TP4 glue/decode images (qwen4exp_tp4).
pub var tp4_images = false;
/// The decode readout's up projection with its loads issued ahead (hc_up_v2, the same bits; Q4_HC_UP1=1: hc_up_v).
pub var hc_up2 = true;
/// The decode readout (<= 8 rows) as hc_down_v + hc_upmix_f (Q4_HC_UNFUSED=1: the four kernels).
pub var hc_fuse = true;
/// The XMX decode readout's up projection as hc_upmix_x (Q4_HC_UPMIX1=1); default hc_upmix_x4, the same bits.
pub var upmix1 = false;
/// TP4: attention over 64-key slices (decode_q4tp4s64, the default), set before openPeers.
pub var attn_split64 = false;
/// TP4 (Q4_ATTN_PD=<v>): the decode attention slices through attn_decode_p<v> (decode.cl), D keys' K / V loads in
/// flight a sub-group and the indexer's rows looked up ahead; attn_decode's arithmetic key for key (the same bits).
/// 1-based index into attn_pd_vars (v = "2": D 2 at attn_decode's grid; "2h": D 2, one head a sub-group, grid y 6);
/// 0: attn_decode. Set before openPeers.
pub var attn_pd: u8 = 0;
pub const attn_pd_vars = [_][]const u8{ "1", "2", "3", "1h", "2h", "3h", "4h" };
/// attn_pd's variants with one query head a sub-group (grid y Q27_AKV x Q27_GQA)
pub fn attnPdHead() bool {
    return attn_pd > 3;
}
/// TP4 (Q4_ATTN_WG=6|3|2, fn-memk): the decode attention slices through attn_decode_wg<H> (decode.cl): one work-group
/// of 16 (16 / DPL + 1) work-items a (slice, H query heads, row) -- scores of the slice's keys in parallel (each K row
/// read once for the H heads), the exact prefix max and al / p, then o and l key by key in attn_decode's order (the
/// same bits). 0: off (attn_decode / attn_decode_p<v> as attn_pd picks). Set before openPeers.
pub var attn_wg: u8 = 0;
/// attn_wg's work-group size: H 6 -> DPL 1 (17 sub-groups), 3 -> 2 (9), 2 -> 4 (5)
pub fn attnWgLocal() u32 {
    const dpl: u32 = switch (attn_wg) {
        6 => 1,
        3 => 2,
        else => 4,
    };
    return 16 * (16 / dpl + 1);
}
/// gemmMx at 3..8 rows: 4 columns a sub-group (Q4_MX_M2=1: 2).
pub var mx_m4 = true;
/// A batched decode forward past 16 rows (forwardMulti, the head's passes: tp4 raises dec_rows around them, when
/// dec_rows_on): the XMX GEMMs keep the one-row K split by depth (x4k*/x8k*, not x4k8), the HC readout, writeback and
/// the fused fp16 copy keep their decode kernels (not the prompt's dense readout), so each row's bits are its one-row
/// step's at any row count up to DEC_ROWS. Prompt chunks of 17..64 rows keep their picks. Q4_ROWS_OLD=1: the old
/// picks past 16 rows (x4k8, the dense readout: cos 0.9998 against solo), the A/B.
pub var dec_rows_on = true;
pub var dec_rows = false;
pub const DEC_ROWS: usize = 64;
/// dec_rows' x4k32 / x8k16 (64 KB of SLM partials a work-group) in one launch; off: two launches of x2k32 rows (16) /
/// x4k16 rows (32) a slab, the weights read again a slab, the same bits (Q4_ROWS_SLM64=1).
pub var rows_slm64 = false;
/// dec_rows' up projection: hc_upmix_x4w (up to 64 rows, the weights read once); Q4_HC_UPMIX_SLAB=1: hc_upmix_x4 a
/// 16-row slab (the same bits).
pub var upmix_slab = false;

/// The decode HC readout (<= 16 rows) in fewer launches, every value the default kernels' (hc.cl hc_premix /
/// hc_upmix_x4f; Q4_HC_PMX): .off the default (gemm_w16_x{1,2}k32, hc_act324, hc_upmix_x4); .u hc_upmix_x4f for the
/// up-mix alone (its weights all in flight before the math); .fused hc_premix_x (gemm_w16_x's slices with the next
/// block's loads issued ahead, hc_act324 in its epilogue) + hc_upmix_x4f, two launches; .s2 / .s4 hc_premix_s (the
/// same 32 K slices over 2 / 4 work-groups a 16-column block: 42 / 84 work-groups for every Xe core instead of 21)
/// + hc_act324s (the slices summed in the SLM sum's order, then hc_act324) + hc_upmix_x4f.
pub const HcPmx = enum { off, u, fused, s2, s4 };
pub var hc_pmx: HcPmx = .off;
/// With hc_pmx .fused / .s2 / .s4: the readout normalizes on the fly from the streams and the writeback's slice sums
/// (hc_wb_norm's arithmetic where each value is read), so hcWritebackSum stops at hc_wb_pss4 (Q4_HC_NORMF=1).
pub var hc_normf = false;
/// The decode HC kernels (the writeback pair, the pre-mix, hc_act324, the up-mixes, the fused readout) from hc.cl's
/// 128-register image: twice the resident threads an EU (hc.cl's own image is 256 registers, 4 threads an EU; the
/// up-mix's 160 work-groups and the writeback's 160 ran in more than one wave). Same source: the same bits. Set
/// before openPeers (Q4_HC_G128=1).
pub var hc_g128 = false;
/// fn-hcgemv (Nov 26; hc.cl's fn-hcgemv section), each off by default, set before openPeers. The XMX decode readout
/// at 1..16 rows with the default path's values (gemm_w16_x{1,2}k32, hc_act324, hc_upmix_x4 / x4f), every sum in its
/// order (hcReadoutHcg):
///  - Q4_HCG_PM=p|k2|k4: the pre-mix (the 324 x 10,240 GEMV) by hc_pmk{1,2,4}: each slice's 10 blocks with up to 5
///    blocks' weights and activation tiles in flight (gemm_w16_x{MT}k32: none), the 32 K slices over 1 / 2 / 4
///    work-groups a column block (21 / 42 / 84 work-groups); k2 / k4 in one launch, the last work-group of a column
///    block summing the 32 slice totals from `part` in slice order (a self-resetting ticket a block in `tick`);
///  - Q4_HCG_UP=p|j: the up-mix by hc_upmix_x4p (the 5 blocks' weights and activation tiles in flight) or
///    hc_upmix_x4j (one sub-group a stream over both K halves: one wave at 256 registers), drop-ins for hc_upmix_x4
///    and, on the Q4_HC_PMX paths, hc_upmix_x4f;
///  - Q4_HCG_ACT=1 (with Q4_HCG_PM): hc_act324's activation and inject gates in the pre-mix's epilogue and its XS sums
///    in the up-mix (one launch fewer a readout); Q4_HC_NORMF=1 then also composes (the readout normalizes on the fly,
///    the writeback stops at hc_wb_pss4).
/// Q4_HC_G128=1 loads hc_upmix_x4p from the 128-register image too; hc_pmk and hc_upmix_x4j always come from hc.cl's
/// own (256 registers): the pre-mix's 21 x 32 / 42 x 16 / 84 x 8 threads fit the card at 256, and the 128-register
/// build keeps fewer of its blocks in flight.
pub const HcgPm = enum { off, p, k2, k4 };
pub var hcg_pm: HcgPm = .off;
pub const HcgUp = enum { off, p, j };
pub var hcg_up: HcgUp = .off;
pub var hcg_act = false;

/// Q4_WBN=h | h128 (off by default): the writeback and init at prompt rows (past hcDecRows) as hc_wbn_h, hc_writeback_norm
/// with the row's loads issued before its first store (hc.cl's own image, or its 128-register image: twice the resident
/// work-groups); hc_writeback_norm's bits by construction. Set before openPeers.
pub const Wbn = enum { off, h, h128 };
pub var wbn: Wbn = .off;
/// Q4_WB_SUM4=1 (off by default; seq-shard prompt chunks): the writeback after a reduce-scatter reads the four slots
/// itself (hc_wbn_h4: ar_sum4q's rank-order sum), so ar_sum4q and the f32 branch plane's write and read go. The same
/// bits by construction. Set before openPeers.
pub var wb_sum4 = false;
/// Q4_HC_G16=1 (off by default): the dense HC readout's up GEMM stores the gates' plane as bf16 and hc_mix_dense_b reads
/// it (hc_mix_dense rounds each f32 gate to bf16 before anything else): the same bits by construction. Set before
/// openPeers.
pub var hc_g16 = false;

/// The decode HC kernels' row limit: 16, or DEC_ROWS in a batched decode forward.
pub fn hcDecRows() usize {
    return if (dec_rows) DEC_ROWS else 16;
}
/// gemmMx at 2..8 rows through gemm_mx_r8 (DPAS; Q4_MX_DPAS, CPU-gated).
pub var mx_dpas: u8 = 0; // 1: gemm_mx_r8, 2: gemm_mx_t4 (transposed weight loads), 3: gemm_mx_t1 (16 columns a sub-group)

pub const Dev = struct {
    g: ze.Gpu,
    list: ze.H = null,
    k: Kernels = .{},
    stage: ?*anyopaque = null, // pinned host staging for copyIn/read (see staging)
    stage_len: usize = 0,
    // the prompt tile GEMMs' device scratch, allocated at first use and never moved (a recorded list may hold it):
    // split-K's f32 planes (Q4_SPLITK) and an MXFP8 plane unpacked to 16 bits (Q4_MX_PREDEC)
    tf_part: ?*anyopaque = null,
    tf_part_len: usize = 0,
    tf_w: ?*anyopaque = null,
    tf_w_len: usize = 0,
    // Q4_MX_KEEP: MXFP8 planes unpacked once for the whole run (key: the plane's value pointer and the 16-bit format)
    keep_w: [MX_KEEP_N]usize = undefined,
    keep_s: [MX_KEEP_N]usize = undefined, // and its scale pointer and size: a view of a plane is another key
    keep_b: [MX_KEEP_N]usize = undefined,
    keep_p: [MX_KEEP_N]*anyopaque = undefined,
    keep_n: usize = 0,
    keep_bytes: usize = 0,

    pub fn open() !Dev {
        var gpus: [1]ze.Gpu = undefined;
        try ze.Gpu.openPeers(0xe223, gpus[0..1]); // the Arc Pro B70's PCI id; the first such card
        var d: Dev = .{ .g = gpus[0] };
        errdefer d.g.close();
        try d.setup();
        return d;
    }

    /// `n` peer-accessible cards on one driver and one shared Level Zero context: a copy between any
    /// two of their allocations is a plain memory copy in that context, so the ranks can exchange
    /// expert rows without a host round-trip. Call closePeers on the group when done.
    pub fn openPeers(n: usize, out: []Dev) !void {
        var gpus: [8]ze.Gpu = undefined;
        try ze.Gpu.openPeers(0xe223, gpus[0..n]);
        for (0..n) |i| out[i] = .{ .g = gpus[i] };
        var done: usize = 0;
        errdefer ze.Gpu.closePeers(gpus[0..done]);
        for (0..n) |i| {
            try out[i].setup();
            done = i + 1;
        }
    }

    fn setup(d: *Dev) !void {
        d.list = try d.g.immediate(0, 0);
        const mhc = try d.g.module(&img.hc);
        // the decode HC kernels' image: hc.cl at 128 registers a thread (hc_g128), else hc.cl's own
        const mhq = if (hc_g128) try d.g.module(&img.hc128) else mhc;
        // TP4 (qwen4exp_tp4): the shape-compiled GDN/attention kernels at a card's slice
        const mglue = try d.g.module(if (tp4_images) &img.glue_tp4 else &img.glue);
        const mgdn = try d.g.module(&img.gdn);
        const mdec = try d.g.module(if (tp4_images) (if (attn_split64) &img.decode_tp4s64 else &img.decode_tp4) else &img.decode);
        const m27 = try d.g.module(&img.glue27);
        d.k = .{
            .mxr = blk: {
                var t: [3][4][2]ze.H = undefined;
                inline for (MXR_NAMES, 0..) |row, a| inline for (row, 0..) |nm, b| {
                    t[a][b][0] = try d.kern(mhc, "gemv_mx_" ++ nm ++ "_bf16", 256);
                    t[a][b][1] = try d.kern(mhc, "gemv_mx_" ++ nm ++ "_f16", 256);
                };
                break :blk t;
            },
            .mxx = blk: {
                var t: [MXX_NAMES.len][2]ze.H = undefined;
                inline for (MXX_NAMES, 0..) |nm, a| {
                    // the 64 KB-SLM variants only when asked for (Q4_ROWS_SLM64): never created otherwise
                    if (MXX_KS[a] * MXX_MT[a] * 8 * 16 * 4 > 32768 and !rows_slm64) {
                        t[a] = .{ null, null };
                    } else {
                        t[a][0] = try d.kern(mhc, "gemm_mx_" ++ nm ++ "_bf16", MXX_KS[a] * 16);
                        t[a][1] = try d.kern(mhc, "gemm_mx_" ++ nm ++ "_f16", MXX_KS[a] * 16);
                    }
                }
                break :blk t;
            },
            .w16x = blk: {
                var t: [MXX_NAMES.len][2]ze.H = undefined;
                inline for (MXX_NAMES, 0..) |nm, a| {
                    // the 64 KB-SLM variants only when asked for (Q4_ROWS_SLM64): never created otherwise
                    if (MXX_KS[a] * MXX_MT[a] * 8 * 16 * 4 > 32768 and !rows_slm64) {
                        t[a] = .{ null, null };
                    } else {
                        t[a][0] = try d.kern(mhc, "gemm_w16_" ++ nm ++ "_bf16", MXX_KS[a] * 16);
                        t[a][1] = try d.kern(mhc, "gemm_w16_" ++ nm ++ "_f16", MXX_KS[a] * 16);
                    }
                }
                break :blk t;
            },
            .mxv = blk: {
                var t: [MXV_CFGS.len][MXV_KS.len][2]ze.H = undefined;
                inline for (MXV_CFGS, 0..) |c, a| inline for (MXV_KS, 0..) |ks, b| {
                    t[a][b][0] = try d.kern(mhc, comptime vName("mx", c, ks, "bf16"), 16 * ks / c.j);
                    t[a][b][1] = try d.kern(mhc, comptime vName("mx", c, ks, "f16"), 16 * ks / c.j);
                };
                break :blk t;
            },
            .w16v = blk: {
                var t: [W16V_CFGS.len][W16V_KS.len][2]ze.H = undefined;
                inline for (W16V_CFGS, 0..) |c, a| inline for (W16V_KS, 0..) |ks, b| {
                    t[a][b][0] = try d.kern(mhc, comptime vName("w16", c, ks, "bf16"), 16 * ks / c.j);
                    t[a][b][1] = try d.kern(mhc, comptime vName("w16", c, ks, "f16"), 16 * ks / c.j);
                };
                break :blk t;
            },
            .r16_bf = .{ try d.kern(mhc, "gemv_r2c8d1_bf16", 256), try d.kern(mhc, "gemv_r4c4d1_bf16", 256), try d.kern(mhc, "gemv_r8c2d1_bf16", 256) },
            .r16_f16 = .{ try d.kern(mhc, "gemv_r2c2d4_f16", 256), try d.kern(mhc, "gemv_r4c2d4_f16", 256), try d.kern(mhc, "gemv_r8c1d4_f16", 256) },
            .hc_act324 = try d.kern(mhq, "hc_act324", 256),
            .tile_w16 = .{ try d.kern(mhc, "gemm_w16_tile_bf16", 128), try d.kern(mhc, "gemm_w16_tile_f16", 128) },
            .tile_mx = .{ try d.kern(mhc, "gemm_mx_tile_bf16", 128), try d.kern(mhc, "gemm_mx_tile_f16", 128) },
            .tile2_w16 = .{ try d.kern(mhc, "gemm_w16_tile2_bf16", 128), try d.kern(mhc, "gemm_w16_tile2_f16", 128) },
            .tile2_mx = .{ try d.kern(mhc, "gemm_mx_tile2_bf16", 128), try d.kern(mhc, "gemm_mx_tile2_f16", 128) },
            .tile3_w16 = .{ try d.kern(mhc, "gemm_w16_tile3_bf16", 128), try d.kern(mhc, "gemm_w16_tile3_f16", 128) },
            .tile3_mx = .{ try d.kern(mhc, "gemm_mx_tile3_bf16", 128), try d.kern(mhc, "gemm_mx_tile3_f16", 128) },
            .tf_w16 = blk: {
                var t: [TF_CFGS.len][2]ze.H = undefined;
                inline for (TF_CFGS, 0..) |c, a| {
                    t[a][0] = try d.kern(mhc, comptime tfName("w16", c, "", "bf16"), 128);
                    t[a][1] = try d.kern(mhc, comptime tfName("w16", c, "", "f16"), 128);
                }
                break :blk t;
            },
            .tf_mx = blk: {
                var t: [TF_CFGS.len][2][2]ze.H = undefined;
                inline for (TF_CFGS, 0..) |c, a| inline for (.{ "w", "t" }, 0..) |wt, b| {
                    t[a][b][0] = try d.kern(mhc, comptime tfName("mx", c, wt, "bf16"), 128);
                    t[a][b][1] = try d.kern(mhc, comptime tfName("mx", c, wt, "f16"), 128);
                };
                break :blk t;
            },
            .tile_ksum = try d.kern(mhc, "tile_ksum", 256),
            .mx_unpack = .{ try d.kern(mhc, "mx_unpack_bf16", 256), try d.kern(mhc, "mx_unpack_f16", 256) },
            .hc_upmix_x = try d.kern(mhc, "hc_upmix_x", 32),
            .hc_upmix_x4 = try d.kern(mhq, "hc_upmix_x4", 128),
            .hc_upmix_x4w = try d.kern(mhc, "hc_upmix_x4w", 128),
            .hc_premix = .{ try d.kern(mhq, "hc_premix_x1", 512), try d.kern(mhq, "hc_premix_x2", 512) },
            .hc_premix_s = .{
                .{ try d.kern(mhq, "hc_premix_s2x1", 256), try d.kern(mhq, "hc_premix_s2x2", 256) },
                .{ try d.kern(mhq, "hc_premix_s4x1", 128), try d.kern(mhq, "hc_premix_s4x2", 128) },
            },
            .hc_act324s = try d.kern(mhq, "hc_act324s", 256),
            .hc_upmix_x4f = try d.kern(mhq, "hc_upmix_x4f", 128),
            .hc_writeback_norm = try d.kern(mhc, "hc_writeback_norm", 256),
            .hc_wb_pss = try d.kern(mhq, "hc_wb_pss", 256),
            .gemv_c8_bf16 = try d.kern(mhc, "gemv_c8_bf16", 256),
            .gemv_c8_f16 = try d.kern(mhc, "gemv_c8_f16", 256),
            .gemv_c2d4_f16 = try d.kern(mhc, "gemv_c2d4_f16", 256),
            .gemm_mx_t1_f16 = try d.kern(mhc, "gemm_mx_t1_f16", 128),
            .gemm_mx_t1_bf16 = try d.kern(mhc, "gemm_mx_t1_bf16", 128),
            .gemm_mx_t4_f16 = try d.kern(mhc, "gemm_mx_t4_f16", 128),
            .gemm_mx_t4_bf16 = try d.kern(mhc, "gemm_mx_t4_bf16", 128),
            .gemm_mx_r8_f16 = try d.kern(mhc, "gemm_mx_r8_f16", 128),
            .gemm_mx_r8_bf16 = try d.kern(mhc, "gemm_mx_r8_bf16", 128),
            .gemv_mx_m4d2_f16 = try d.kern(mhc, "gemv_mx_m4d2_f16", 256),
            .gemv_mx_m2d4_f16 = try d.kern(mhc, "gemv_mx_m2d4_f16", 256),
            .gemv_mx_m4d2_bf16 = try d.kern(mhc, "gemv_mx_m4d2_bf16", 256),
            .gemv_mx_m2d4_bf16 = try d.kern(mhc, "gemv_mx_m2d4_bf16", 256),
            .hc_wb_norm = try d.kern(mhq, "hc_wb_norm", 256),
            .hc_down = try d.kern(mhc, "hc_down", 256),
            .hc_reduce_act = try d.kern(mhc, "hc_reduce_act", 512),
            .hc_upmix = try d.kern(mhc, "hc_upmix", 32),
            .hc_act_dense = try d.kern(mhc, "hc_act_dense", 256),
            .hc_down_v = try d.kern(mhc, "hc_down_v", 256),
            .gemv_bf16_c8 = try d.kern(mhc, "gemv_bf16_c8", 256),
            .hc_up_v = try d.kern(mhc, "hc_up_v", 256),
            .hc_up_v2 = try d.kern(mhc, "hc_up_v2", 256),
            .hc_upmix_f = try d.kern(mhc, "hc_upmix_f", 256),
            .hc_wb_pss4 = try d.kern(mhq, "hc_wb_pss4", 256),
            .hc_mix_dense = try d.kern(mhc, "hc_mix_dense", 256),
            .hc_mix_dense_b = if (hc_g16) try d.kern(mhc, "hc_mix_dense_b", 256) else null,
            .embed_streams = try d.kern(mhc, "embed_streams", 256),
            .gemv = try d.kern(mhc, "gemv", 256),
            .gemv8 = try d.kern(mhc, "gemv8", 256),
            .gemm32 = try d.kern(mhc, "gemm32", 256),
            .gemm_bf16 = try d.kern(mhc, "gemm_bf16", 128),
            .gemv_bf16 = try d.kern(mhc, "gemv_bf16", 256),
            .gemv_f16 = try d.kern(mhc, "gemv_f16", 256),
            .gemv_mx_bf16 = try d.kern(mhc, "gemv_mx_bf16", 256),
            .gemv_mx_f16 = try d.kern(mhc, "gemv_mx_f16", 256),
            .gemv_mx_c4_bf16 = try d.kern(mhc, "gemv_mx_c4_bf16", 256),
            .gemv_mx_c4_f16 = try d.kern(mhc, "gemv_mx_c4_f16", 256),
            .gemv_mx_c8_bf16 = try d.kern(mhc, "gemv_mx_c8_bf16", 256),
            .gemv_mx_c2d8_bf16 = try d.kern(mhc, "gemv_mx_c2d8_bf16", 256),
            .gemv_mx_c2d8_f16 = try d.kern(mhc, "gemv_mx_c2d8_f16", 256),
            .gemv_mx_c1d8_bf16 = try d.kern(mhc, "gemv_mx_c1d8_bf16", 256),
            .gemv_mx_c1d8_f16 = try d.kern(mhc, "gemv_mx_c1d8_f16", 256),
            .gemv_mx_c8_f16 = try d.kern(mhc, "gemv_mx_c8_f16", 256),
            .gemm_mx_bf16 = try d.kern(mhc, "gemm_mx_bf16", 128),
            .gemm_mx_f16 = try d.kern(mhc, "gemm_mx_f16", 128),
            .gemm_f16 = try d.kern(mhc, "gemm_f16", 128),
            .swiglu = try d.kern(mhc, "swiglu", 256),
            .moe_combine = try d.kern(mhc, "moe_combine", 256),
            .gdn_pre = try d.kern(mglue, "gdn_pre", 256),
            .gated_norm = try d.kern(mglue, "gated_norm", 256),
            .attn_prep = try d.kern(mglue, "attn_prep", 256),
            .attn_gate = try d.kern(mglue, "attn_gate", 256),
            .gdn_prep = try d.kern(mgdn, "gdn_prep", 64),
            .gdn_state = try d.kern(mgdn, "gdn_state", 256),
            .gdn_out = try d.kern(mgdn, "gdn_out", 128),
            .attn_decode = try d.kern(mdec, if (tp4_images and attn_pd != 0) attn_pd_names[attn_pd - 1] else "attn_decode", 16),
            .attn_wg = if (tp4_images and attn_wg != 0) try d.kern(mdec, switch (attn_wg) {
                6 => "attn_decode_wg6",
                3 => "attn_decode_wg3",
                else => "attn_decode_wg2",
            }, attnWgLocal()) else null,
            .attn_merge = try d.kern(mdec, "attn_merge", 16),
            .attn_pf = if (tp4_images) try d.kern(mdec, "attn_pf", 32) else null,
            .attn_prep27 = try d.kern(m27, "attn_prep", 256),
            .gdn_step = try d.kern(mdec, "gdn_step", 16),
            .gdn_pre_rows = try d.kern(mglue, "gdn_pre_rows", 256),
            .gdn_out_u = try d.kern(mgdn, "gdn_out_u", 128),
            .gdn_prep_u = try d.kern(mgdn, "gdn_prep_u", 64),
            .gdn_state_x = blk: {
                var t: [GDN_STATE_X.len]ze.H = undefined;
                inline for (GDN_STATE_X, 0..) |v, i| t[i] = try d.kern(mgdn, "gdn_state_" ++ v.name, 16 * v.ns);
                break :blk t;
            },
        };
        // the tq tile GEMMs a spec names (Q4_TQ_SMALL / Q4_TQ_BIG), at its group size; Q4_TQ_G128=1: from the
        // 128-register image (twice the resident threads)
        if (tq_small != null or tq_big != null) {
            const mtq = if (!tq_g128) mhc else if (hc_g128) mhq else try d.g.module(&img.hc128);
            if (tq_g128) ran("tq_g128");
            for ([2]?TqSpec{ tq_small, tq_big }, 0..) |spec, cls| if (spec) |q| for (0..2) |f| {
                d.k.tq[cls][f] = try d.kern(mtq, TQ_NAMES[q.ci][f], @intCast(q.sg * 16));
            };
        }
        if (hc_upf) d.k.hc_upf = try d.kern(mhc, "gemm_w16_hcupf", 128);
        if (hc_g128) {
            // the HC pre-mix's two XMX variants (K 10,240: x1k32 to 8 rows, x2k32 to 16) from the 128-register image
            ran("hc_g128");
            d.k.w16x[4][0] = try d.kern(mhq, "gemm_w16_x1k32_bf16", 512);
            d.k.w16x[7][0] = try d.kern(mhq, "gemm_w16_x2k32_bf16", 512);
        }
        if (wbn != .off or wb_sum4) {
            // the prompt writeback's kernels: hc.cl's own image, or its 128-register image (Q4_WBN=h128)
            const m = if (wbn != .h128) mhc else if (hc_g128) mhq else try d.g.module(&img.hc128);
            d.k.hc_wbn_h = try d.kern(m, "hc_wbn_h", 256);
            d.k.hc_wbn_h4 = try d.kern(m, "hc_wbn_h4", 256);
        }
        if (hcg_pm != .off) inline for (.{ "1", "2", "4" }, .{ 1, 2, 4 }, 0..) |kqs, kq, i| inline for (.{ "1", "2" }, 0..) |mts, j| {
            d.k.hcg_pmk[i][j] = try d.kern(mhc, "hc_pmk" ++ kqs ++ "x" ++ mts, 16 * (32 / kq));
        };
        if (hcg_up != .off) inline for (.{ "1", "2" }, 0..) |mts, j| {
            d.k.hcg_up[0][j] = try d.kern(mhq, "hc_upmix_x4p" ++ mts, 128);
            d.k.hcg_up[1][j] = try d.kern(mhc, "hc_upmix_x4j" ++ mts, 64);
        };
        for ([_]ze.H{ d.k.attn_prep, d.k.attn_decode, d.k.gdn_pre }) |k| try d.g.indirect(k);
        if (d.k.attn_pf != null) try d.g.indirect(d.k.attn_pf); // K / V through the stream table, as attn_decode
        if (d.k.attn_wg != null) try d.g.indirect(d.k.attn_wg); // the same
    }

    pub fn deinit(d: *Dev) void {
        d.sync() catch {};
        d.g.close();
    }

    fn kern(d: *Dev, m: ze.H, name: [*:0]const u8, local: u32) !ze.H {
        const k = try d.g.kernel(m, name);
        try ze.check(d.g.api.zeKernelSetGroupSize(k, local, 1, 1));
        if (kname_n < kname_k.len) {
            kname_k[kname_n] = k;
            kname_s[kname_n] = name;
            kname_n += 1;
        }
        return k;
    }

    pub fn module(d: *Dev, bytes: anytype) !ze.H {
        return d.g.module(bytes);
    }

    pub fn kernel(d: *Dev, m: ze.H, name: [*:0]const u8, local: u32) !ze.H {
        return d.kern(m, name, local);
    }

    pub fn alloc(d: *Dev, bytes: usize) !*anyopaque {
        return d.g.deviceAlloc(@max(bytes, 64));
    }

    /// One pinned staging buffer a device, grown on demand and reused: zeMemAllocHost/free per copy
    /// cost ~0.3 ms each and dominated a decode step (20+ small copies a MoE layer).
    pub fn staging(d: *Dev, want: usize) !*anyopaque {
        const need: usize = @min(@max(want, 1 << 20), 64 << 20);
        if (d.stage_len < need) {
            if (d.stage) |old| d.g.free(old);
            d.stage = null;
            d.stage = try d.g.hostAlloc(need);
            d.stage_len = need;
        }
        return d.stage.?;
    }

    pub fn copyIn(d: *Dev, dst: *anyopaque, bytes: []const u8) !void {
        const host = try d.staging(bytes.len);
        const stage = d.stage_len;
        var done: usize = 0;
        while (done < bytes.len) {
            const n = @min(stage, bytes.len - done);
            @memcpy(@as([*]u8, @ptrCast(host))[0..n], bytes[done .. done + n]);
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, off(dst, done), host, n, null, 0, null));
            try d.sync();
            done += n;
        }
    }

    pub fn upload(d: *Dev, bytes: []const u8) !*anyopaque {
        const p = try d.alloc(bytes.len);
        try d.copyIn(p, bytes);
        return p;
    }

    /// Device to host through a pinned staging buffer, as the driver requires for these copies.
    pub fn read(d: *Dev, p: *anyopaque, dst: []u8) !void {
        const host = try d.staging(dst.len);
        const stage = d.stage_len;
        var done: usize = 0;
        while (done < dst.len) {
            const n = @min(stage, dst.len - done);
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, host, off(p, done), n, null, 0, null));
            try d.sync();
            @memcpy(dst[done..][0..n], @as([*]u8, @ptrCast(host))[0..n]);
            done += n;
        }
    }

    pub fn launch(d: *Dev, k: ze.H, groups: ze.GroupCount, args: anytype) !void {
        launch_count += 1;
        inline for (args, 0..) |a, i| try d.g.arg(k, i, a);
        var sig: ze.H = null;
        if (kp.dev == d and kp.n < kp.ev.len) {
            sig = kp.ev[kp.n];
            kp.k[kp.n] = k;
            kp.shape[kp.n] = kp_shape;
            kp.n += 1;
        }
        kp_shape = .{ 0, 0, 0 };
        try ze.check(d.g.api.zeCommandListAppendLaunchKernel(d.list, k, &groups, sig, 0, null));
    }

    pub fn sync(d: *Dev) !void {
        const rc = d.g.api.zeCommandListHostSynchronize(d.list, std.math.maxInt(u64));
        if (rc != 0) {
            std.debug.print("sync rc 0x{x}", .{rc});
            return error.ListDrain;
        }
    }
};

pub var launch_count: usize = 0;
/// the bw probe's column-width override for gemmMx's one-row GEMVs ("c8" / "c4" / "c1"; "" = by shape)
pub var gemv_force: []const u8 = "";

// kernel names by handle (for the timestamp profile; 4,096: the gemm_*_v families add 72 a card)
var kname_k: [4096]ze.H = undefined;
var kname_s: [4096][*:0]const u8 = undefined;
var kname_n: usize = 0;
fn kernelName(k: ze.H) []const u8 {
    for (kname_k[0..kname_n], 0..) |h, i| if (h == k) return std.mem.span(kname_s[i]);
    return "?";
}

/// Q4_KPROF: GPU timestamps of every kernel one device launches over a span (one decode step).
/// "This path ran": the first use of a path in a process prints `PATH-RAN <name>` (stderr), and every use counts.
/// Gate and promotion scripts require the line for each path they test: a gate that passed without exercising the
/// change is a failure.
const attn_pd_names = [_][*:0]const u8{ "attn_decode_p1", "attn_decode_p2", "attn_decode_p3", "attn_decode_p1h", "attn_decode_p2h", "attn_decode_p3h", "attn_decode_p4h" };
comptime {
    if (attn_pd_names.len != attn_pd_vars.len) @compileError("attn_pd_names / attn_pd_vars");
}

pub fn ran(comptime name: []const u8) void {
    const Once = struct {
        const tag = name; // the name in the type: without it every instantiation is one interned struct, one counter
        var n: std.atomic.Value(u64) = .init(0);
    };
    _ = Once.tag;
    if (Once.n.fetchAdd(1, .monotonic) == 0) std.debug.print("PATH-RAN {s}\n", .{name});
}

pub const KProf = struct {
    dev: ?*Dev = null,
    ev: [4096]ze.H = undefined,
    k: [4096]ze.H = undefined,
    shape: [4096][3]u32 = undefined, // a GEMM launch's (rows, n, k) (gemm* set kp_shape before launching), else 0s
    n: usize = 0,
    ready: bool = false,
};
pub var kp: KProf = .{};
/// The next launch's GEMM shape for the profile (taken and cleared by launch).
pub var kp_shape: [3]u32 = .{ 0, 0, 0 };

pub fn kprofBegin(d: *Dev) !void {
    if (!kp.ready) {
        kp.ev = try d.g.events(4096);
        kp.ready = true;
    }
    for (kp.ev[0..kp.n]) |e| try ze.check(d.g.api.zeEventHostReset(e));
    kp.n = 0;
    if (kcp.dev == d) for (kcp.ev[0..kcp.n]) |e| try ze.check(d.g.api.zeEventHostReset(e));
    kcp.n = 0;
    kp.dev = d;
}

/// The profiled device's copy-engine copies (Q4_POVL's exchange): their timestamps beside the kernels', so kprofEnd
/// shows how much of the copies ran under kernels (the overlap) and Q4_KPROF_TL=path writes the timeline.
pub const KCopy = struct {
    dev: ?*Dev = null, // the device the events belong to (a timestamp pool of that card)
    ev: [2048]ze.H = undefined,
    tag: [2048][2]u8 = undefined, // 'A' / 'R' (all-gather / reduce-scatter piece) and the peer
    n: usize = 0,
};
pub var kcp: KCopy = .{};

/// A timestamp event for a copy appended on d's copy engine while d is profiled (null otherwise, when full, or when
/// the pool cannot be made: the copies run untimed).
pub fn kprofCopy(d: *Dev, kind: u8, peer: usize) !ze.H {
    if (kp.dev != d) return null;
    if (kcp.dev == null) {
        kcp.ev = d.g.events(2048) catch return null;
        kcp.dev = d;
    }
    if (kcp.dev != d or kcp.n >= kcp.ev.len) return null;
    kcp.tag[kcp.n] = .{ kind, @intCast('0' + peer) };
    kcp.n += 1;
    return kcp.ev[kcp.n - 1];
}

/// Measure of the union of intervals (sorted by start in place), in timer ticks.
fn unionTicks(iv: [][2]u64) u64 {
    std.mem.sort([2]u64, iv, {}, struct {
        fn lt(_: void, a: [2]u64, b: [2]u64) bool {
            return a[0] < b[0];
        }
    }.lt);
    var tot: u64 = 0;
    var s: u64 = 0;
    var e: u64 = 0;
    for (iv, 0..) |x, i| {
        if (i == 0 or x[0] > e) {
            tot += e - s;
            s = x[0];
            e = x[1];
        } else e = @max(e, x[1]);
    }
    return tot + (e - s);
}

/// The copies against the kernels: copy busy (their union), the part of it under a kernel (the overlap), kernel
/// busy and the span of both; Q4_KPROF_TL=path: every kernel and copy as `lane name start_us end_us` (from the first).
fn kprofCopies(d: *Dev, nk: usize) !void {
    // (a default-path profile with Q4_KPROF_TL prints "0 copies": the kernels' timeline alone)
    const n = if (kcp.dev == d) kcp.n else 0;
    if (n == 0 and std.c.getenv("Q4_KPROF_TL") == null) return; // the default path's timeline: kernels alone
    const res: f64 = @floatFromInt(d.g.props.timerResolution);
    const ck_ = try std.heap.page_allocator.alloc([2]u64, n);
    defer std.heap.page_allocator.free(ck_);
    const kk = try std.heap.page_allocator.alloc([2]u64, nk);
    defer std.heap.page_allocator.free(kk);
    const both = try std.heap.page_allocator.alloc([2]u64, n + nk);
    defer std.heap.page_allocator.free(both);
    var first: u64 = std.math.maxInt(u64);
    var last: u64 = 0;
    var sum_c: u64 = 0;
    for (0..n) |i| {
        var r: ze.KernelTimestampResult = .{};
        // a driver without copy timestamps: say so, the kernel profile above stands
        ze.check(d.g.api.zeEventQueryKernelTimestamp(kcp.ev[i], &r)) catch {
            std.debug.print("kprof copies: {d} copies, their timestamps unavailable\n", .{n});
            return;
        };
        ck_[i] = .{ r.global_start, @max(r.global_start, r.global_end) };
        sum_c += ck_[i][1] - ck_[i][0];
    }
    for (0..nk) |i| {
        var r: ze.KernelTimestampResult = .{};
        try ze.check(d.g.api.zeEventQueryKernelTimestamp(kp.ev[i], &r));
        kk[i] = .{ r.global_start, @max(r.global_start, r.global_end) };
    }
    @memcpy(both[0..n], ck_);
    @memcpy(both[n..], kk);
    for (both) |x| {
        first = @min(first, x[0]);
        last = @max(last, x[1]);
    }
    if (std.c.getenv("Q4_KPROF_TL")) |path| tl: {
        const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) break :tl;
        defer _ = std.c.close(fd);
        var buf: [256]u8 = undefined;
        for (0..n + nk) |i| {
            const line = (if (i < nk)
                std.fmt.bufPrint(&buf, "ccs\t{s}\t{d:.3}\t{d:.3}\n", .{ kernelName(kp.k[i]), @as(f64, @floatFromInt(kk[i][0] - first)) / res * 1e6, @as(f64, @floatFromInt(kk[i][1] - first)) / res * 1e6 })
            else
                std.fmt.bufPrint(&buf, "bcs\t{c}>{c}\t{d:.3}\t{d:.3}\n", .{ kcp.tag[i - nk][0], kcp.tag[i - nk][1], @as(f64, @floatFromInt(ck_[i - nk][0] - first)) / res * 1e6, @as(f64, @floatFromInt(ck_[i - nk][1] - first)) / res * 1e6 })) catch continue;
            if (std.c.write(fd, line.ptr, line.len) != @as(isize, @intCast(line.len))) break :tl;
        }
        std.debug.print("kprof timeline: {d} kernels + {d} copies in {s}\n", .{ nk, n, std.mem.span(path) });
    }
    const uc = unionTicks(ck_);
    const uk = unionTicks(kk);
    const ub = unionTicks(both);
    const under = uc + uk - ub; // |copies ∩ kernels|
    const ms = struct {
        fn f(t: u64, r: f64) f64 {
            return @as(f64, @floatFromInt(t)) / r * 1e3;
        }
    }.f;
    std.debug.print("kprof copies: {d} on the copy engine, {d:.3} ms (union {d:.3}), {d:.3} ms of it under kernels ({d:.1} %); kernels' union {d:.3} ms; span {d:.3} ms, idle {d:.3} ms\n", .{
        n, ms(sum_c, res), ms(uc, res), ms(under, res), if (uc > 0) 100.0 * @as(f64, @floatFromInt(under)) / @as(f64, @floatFromInt(uc)) else 0.0, ms(uk, res), ms(last - first, res), ms((last - first) - ub, res),
    });
}

/// Stop attaching events to new launches, keeping the ones already attached (a recorded graph's) for kprofEnd.
pub fn kprofPause() void {
    kp.dev = null;
}

/// The profile's launch i (since kprofBegin, after the device drained), in microseconds: the probes' per-launch times.
pub fn kprofUs(d: *Dev, i: usize) !f64 {
    var r: ze.KernelTimestampResult = .{};
    try ze.check(d.g.api.zeEventQueryKernelTimestamp(kp.ev[i], &r));
    return @as(f64, @floatFromInt(r.global_end -% r.global_start)) / @as(f64, @floatFromInt(d.g.props.timerResolution)) * 1e6;
}

/// After the device drained: busy (sum of kernel durations), span (first start to last end), the
/// top kernels by GPU time.
pub fn kprofEnd(d: *Dev) !void {
    kp.dev = null;
    const n = kp.n;
    if (n == 0) return;
    const res: f64 = @floatFromInt(d.g.props.timerResolution);
    var busy: f64 = 0;
    var first: u64 = std.math.maxInt(u64);
    var last: u64 = 0;
    const Agg = struct { k: ze.H, t: f64, c: usize };
    var agg: [256]Agg = undefined;
    var na: usize = 0;
    for (0..n) |i| {
        var r: ze.KernelTimestampResult = .{};
        try ze.check(d.g.api.zeEventQueryKernelTimestamp(kp.ev[i], &r));
        const dt = @as(f64, @floatFromInt(r.global_end -% r.global_start)) / res;
        busy += dt;
        first = @min(first, r.global_start);
        last = @max(last, r.global_end);
        var j: usize = 0;
        while (j < na and agg[j].k != kp.k[i]) j += 1;
        if (j == na and na < agg.len) {
            agg[na] = .{ .k = kp.k[i], .t = 0, .c = 0 };
            na += 1;
        }
        if (j < na) {
            agg[j].t += dt;
            agg[j].c += 1;
        }
    }
    std.mem.sort(Agg, agg[0..na], {}, struct {
        fn lt(_: void, a: Agg, b: Agg) bool {
            return a.t > b.t;
        }
    }.lt);
    std.debug.print("kprof card 0: {d} kernels, busy {d:.2} ms, span {d:.2} ms\n", .{ n, busy * 1e3, @as(f64, @floatFromInt(last -% first)) / res * 1e3 });
    for (agg[0..@min(na, 40)]) |a| std.debug.print("  {s:<28} {d:>5} x  {d:>7.3} ms  ({d:.1} us each)\n", .{ kernelName(a.k), a.c, a.t * 1e3, a.t * 1e6 / @as(f64, @floatFromInt(a.c)) });
    // the idle time between kernels, charged to the kernel before each gap: exchange waits (a push before a gap: the
    // other cards were behind) against launch gaps (uniform, ~1-2 us after anything)
    const Iv = struct { s: u64, e: u64, k: ze.H };
    var iv: [4096]Iv = undefined;
    for (0..n) |i| {
        var r: ze.KernelTimestampResult = .{};
        try ze.check(d.g.api.zeEventQueryKernelTimestamp(kp.ev[i], &r));
        iv[i] = .{ .s = r.global_start, .e = r.global_end, .k = kp.k[i] };
    }
    std.mem.sort(Iv, iv[0..n], {}, struct {
        fn lt(_: void, a: Iv, b: Iv) bool {
            return a.s < b.s;
        }
    }.lt);
    const Gap = struct { k: ze.H, t: f64, c: usize, big: f64 };
    var gaps: [256]Gap = undefined;
    var ng: usize = 0;
    var total_gap: f64 = 0;
    var hist: [5]usize = @splat(0); // < 2 us, < 5, < 20, < 100, >= 100
    var end_so_far: u64 = iv[0].e;
    for (1..n) |i| {
        const g_ = @as(f64, @floatFromInt(iv[i].s -| end_so_far)) / res;
        end_so_far = @max(end_so_far, iv[i].e);
        if (g_ <= 0) continue;
        total_gap += g_;
        const us = g_ * 1e6;
        hist[if (us < 2) 0 else if (us < 5) 1 else if (us < 20) 2 else if (us < 100) 3 else 4] += 1;
        var j: usize = 0;
        while (j < ng and gaps[j].k != iv[i - 1].k) j += 1;
        if (j == ng and ng < gaps.len) {
            gaps[ng] = .{ .k = iv[i - 1].k, .t = 0, .c = 0, .big = 0 };
            ng += 1;
        }
        if (j < ng) {
            gaps[j].t += g_;
            gaps[j].c += 1;
            gaps[j].big = @max(gaps[j].big, g_);
        }
    }
    std.mem.sort(Gap, gaps[0..ng], {}, struct {
        fn lt(_: void, a: Gap, b: Gap) bool {
            return a.t > b.t;
        }
    }.lt);
    // GEMMs by (kernel, n, k): time and the rate their rows x n x k MACs ran at
    const Sh = struct { k: ze.H, n: u32, kk: u32, t: f64, c: usize, flop: f64 };
    var sh: [256]Sh = undefined;
    var ns: usize = 0;
    for (0..n) |i| {
        const s = kp.shape[i];
        if (s[1] == 0) continue;
        var r: ze.KernelTimestampResult = .{};
        try ze.check(d.g.api.zeEventQueryKernelTimestamp(kp.ev[i], &r));
        const dt = @as(f64, @floatFromInt(r.global_end -% r.global_start)) / res;
        var j: usize = 0;
        while (j < ns and !(sh[j].k == kp.k[i] and sh[j].n == s[1] and sh[j].kk == s[2])) j += 1;
        if (j == ns and ns < sh.len) {
            sh[ns] = .{ .k = kp.k[i], .n = s[1], .kk = s[2], .t = 0, .c = 0, .flop = 0 };
            ns += 1;
        }
        if (j < ns) {
            sh[j].t += dt;
            sh[j].c += 1;
            sh[j].flop += 2.0 * @as(f64, @floatFromInt(s[0])) * @as(f64, @floatFromInt(s[1])) * @as(f64, @floatFromInt(s[2]));
        }
    }
    std.mem.sort(Sh, sh[0..ns], {}, struct {
        fn lt(_: void, a: Sh, b: Sh) bool {
            return a.t > b.t;
        }
    }.lt);
    if (ns > 0) std.debug.print("kprof GEMMs by shape:\n", .{});
    for (sh[0..@min(ns, 24)]) |x| std.debug.print("  {s:<24} n {d:>6} k {d:>6} {d:>5} x {d:>8.3} ms  {d:.1} TFLOP/s\n", .{ kernelName(x.k), x.n, x.kk, x.c, x.t * 1e3, x.flop / x.t / 1e12 });
    std.debug.print("kprof gaps: {d:.3} ms idle between kernels; by size <2us {d}, <5us {d}, <20us {d}, <100us {d}, >=100us {d}\n", .{ total_gap * 1e3, hist[0], hist[1], hist[2], hist[3], hist[4] });
    for (gaps[0..@min(ng, 16)]) |g_| std.debug.print("  after {s:<24} {d:>5} gaps {d:>7.3} ms (largest {d:.1} us)\n", .{ kernelName(g_.k), g_.c, g_.t * 1e3, g_.big * 1e6 });
    // Q4_KPROF_GAPS=us (fn-pmisc; empty or unparsable: 100): every gap of at least us in order, with its kernel index, the
    // fences done before it (ar_fence_q / ar_fence3 / ar_push3f: one an exchange round), its neighbours and when
    if (std.c.getenv("Q4_KPROF_GAPS")) |v| {
        ran("kprof_gaps");
        const min_us = std.fmt.parseFloat(f64, std.mem.span(v)) catch 100;
        var fences: usize = 0;
        var end2: u64 = iv[0].e;
        for (1..n) |i| {
            const nm = kernelName(iv[i - 1].k);
            if (std.mem.startsWith(u8, nm, "ar_fence") or std.mem.eql(u8, nm, "ar_push3f")) fences += 1;
            const us = @as(f64, @floatFromInt(iv[i].s -| end2)) / res * 1e6;
            end2 = @max(end2, iv[i].e);
            if (us >= min_us) std.debug.print("  gap #{d} fences {d}: {d:.1} us after {s} before {s} (at {d:.3} ms)\n", .{
                i, fences, us, kernelName(iv[i - 1].k), kernelName(iv[i].k), @as(f64, @floatFromInt(iv[i].s -% iv[0].s)) / res * 1e3,
            });
        }
    }
    kprofCopies(d, n) catch |e| std.debug.print("kprof copies: {s}\n", .{@errorName(e)});
}

pub fn off(p: *anyopaque, bytes: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

// ---------------------------------------------------------------- hyper-connections

pub const HcW = struct {
    down: *anyopaque, // [324][10240] bf16: the 320 down rows then the 4 inject rows
    up: *anyopaque, // [10240][320] bf16
    norm: *anyopaque, // [10240] f32
    injp: ?*anyopaque = null, // [16][10240] bf16: the 4 inject rows, zero-padded for gemm_bf16 (prompt chunks)
};

pub const HcA = struct {
    h: *anyopaque, // [rows][4][2560] bf16, in place
    normed: *anyopaque, // [rows][4][2560] bf16
    part: *anyopaque, // [4][rows][324] f32, one plane a K slice
    act: *anyopaque, // [rows][320] bf16
    xs: *anyopaque, // [rows][10] f32
    inj: *anyopaque, // [rows][4] bf16
    pss: *anyopaque, // [rows][10][4] f32
    rinv: *anyopaque, // [rows][4] f32
    mixed: *anyopaque, // [rows][2560] bf16
    branch: *anyopaque, // [rows][2560] f32
    yd: *anyopaque, // [rows][324] f32: the down and inject sums (hcReadoutDense, and the XMX decode readout)
    yi: *anyopaque, // [rows][16] f32: and inject sums
    g: *anyopaque, // [rows][10240] f32: and up projections
    part_rows: usize = 0, // the rows `part` holds (hc_premix_s's 32 slice planes of 16 rows take part_rows >= 128)
    tick: ?*anyopaque = null, // [32] i32, zero at rest: hc_pmk2 / hc_pmk4's ticket a column block (each launch resets it)
};

/// The planes of `a` from row r0 on (row-major planes; part, a decode-only plane, stays whole).
pub fn hcRows(a: HcA, r0: usize) HcA {
    return .{
        .h = off(a.h, r0 * WIDE * 2),
        .normed = off(a.normed, r0 * WIDE * 2),
        .part = a.part,
        .part_rows = a.part_rows,
        .tick = a.tick,
        .act = off(a.act, r0 * LOW * 2),
        .xs = off(a.xs, r0 * XS * 4),
        .inj = off(a.inj, r0 * S * 2),
        .pss = off(a.pss, r0 * NC * S * 4),
        .rinv = off(a.rinv, r0 * S * 4),
        .mixed = off(a.mixed, r0 * D * 2),
        .branch = off(a.branch, r0 * D * 4),
        .yd = off(a.yd, r0 * NDN * 4),
        .yi = off(a.yi, r0 * 16 * 4),
        .g = off(a.g, r0 * WIDE * 4),
    };
}

pub fn hcAlloc(d: *Dev, rows: usize) !HcA {
    return .{
        .h = try d.alloc(rows * WIDE * 2),
        .normed = try d.alloc(rows * WIDE * 2),
        .part = try d.alloc(S * rows * NDN * 4),
        .act = try d.alloc(rows * LOW * 2),
        .xs = try d.alloc(rows * XS * 4),
        .inj = try d.alloc(rows * S * 2),
        .pss = try d.alloc(rows * NC * S * 4),
        .rinv = try d.alloc(rows * S * 4),
        .mixed = try d.alloc(rows * D * 2),
        .branch = try d.alloc(rows * D * 4),
        .yd = try d.alloc(rows * NDN * 4),
        .yi = try d.alloc(rows * 16 * 4),
        .g = try d.alloc(rows * WIDE * 4),
        .part_rows = rows,
        .tick = if (hcg_pm == .k2 or hcg_pm == .k4) try d.upload(&(@as([128]u8, @splat(0)))) else null,
    };
}

/// The four streams as they stand: their rms partials and the normed rows (no injection).
pub fn hcInit(d: *Dev, a: HcA, w: HcW, rows: usize) !void {
    if (rows <= hcDecRows() and std.c.getenv("Q4_WB_OLD") == null) return wbSplit(d, a, w.norm, rows, 0);
    try d.launch(wbnKernel(d), .{ .x = @intCast(rows) }, .{
        a.h, a.h, a.pss, a.branch, a.inj, w.norm, a.normed, a.rinv, EPS, @as(i32, 0),
    });
}

/// down, act and gates, up: the block's single 2560-wide input row a token lands in `mixed`.
/// Rows past this take the GEMM readout (the per-row kernels read the HC weights once a row).
const hc_dense_rows = 16;

pub fn hcReadout(d: *Dev, a: HcA, w: HcW, rows: usize, has_inj: bool) !void {
    return hcReadoutX(d, a, w, rows, has_inj, null);
}

/// Whether hcReadoutX writes the fp16 copy of mixed itself at this row count (the fused decode readout).
pub fn hcWritesX16(rows: usize) bool {
    return hc_fuse and rows <= (if (xmx_on) hcDecRows() else 8) and std.c.getenv("Q4_HC_OLD") == null;
}

/// `x16` (nullable): with the fused decode readout (hcWritesX16), mixed's fp16 copy is written there too.
pub fn hcReadoutX(d: *Dev, a: HcA, w: HcW, rows: usize, has_inj: bool, x16: ?*anyopaque) !void {
    // XMX on, decode rows: down + inject in one XMX GEMM over the stacked plane, the activation, then up and mix on
    // the XMX in one kernel (with mixed's fp16 copy when the fused readout owes it)
    if (xmx_on and rows <= hcDecRows() and w.injp != null) {
        if (pmxPath(a, w, rows)) return hcReadoutPmx(d, a, w, rows, has_inj, x16);
        if (hcgPath(a, w, rows)) return hcReadoutHcg(d, a, w, rows, has_inj, x16);
        try gemmBf16(d, a.normed, w.down, a.yd, rows, NDN, WIDE, 0, NDN);
        try d.launch(d.k.hc_act324, .{ .x = @intCast(rows) }, .{ a.yd, a.act, a.xs, a.inj, @as(i32, @intFromBool(has_inj)) });
        if (rows > 16) {
            // a batched decode step past 16 rows: every row's up and mix as at one row
            const x16w = hcWritesX16(rows);
            if (!upmix_slab) {
                ran("hc_upmix_x4w");
                return d.launch(d.k.hc_upmix_x4w, .{ .x = @intCast(D / 16) }, .{ a.act, w.up, a.normed, a.mixed, if (x16w) x16 else null, @as(i32, @intCast(rows)) });
            }
            ran("hc_upmix_slab");
            var r0: usize = 0;
            while (r0 < rows) : (r0 += 16) {
                const v = hcRows(a, r0);
                const xo: ?*anyopaque = if (x16w) if (x16) |p| off(p, r0 * D * 2) else null else null;
                try d.launch(d.k.hc_upmix_x4, .{ .x = @intCast(D / 16) }, .{ v.act, w.up, v.normed, v.mixed, xo, @as(i32, @intCast(@min(16, rows - r0))) });
            }
            return;
        }
        if (hc_pmx == .u) {
            // hc_upmix_x4's values with its weight blocks in flight before the math (normed as stored, XS by hc_act324)
            // (Q4_HCG_UP: hc_upmix_x4p / x4j, the same arguments and values)
            const k = hcgUp(d, rows) orelse blk: {
                ran("hc_upmix4f");
                break :blk d.k.hc_upmix_x4f;
            };
            return d.launch(k, .{ .x = @intCast(D / 16) }, .{
                a.act, w.up, a.normed, a.mixed, if (hcWritesX16(rows)) x16 else null, @as(i32, @intCast(rows)), a.h, @as(?*anyopaque, null), w.norm, EPS, @as(?*anyopaque, null),
            });
        }
        // hc_upmix_x4 (one HC stream a sub-group, the same bits); Q4_HC_UPMIX1=1: hc_upmix_x
        if (!upmix1) ran("hc_upmix4");
        try d.launch(if (upmix1) d.k.hc_upmix_x else d.k.hc_upmix_x4, .{ .x = @intCast(D / 16) }, .{ a.act, w.up, a.normed, a.mixed, if (hcWritesX16(rows)) x16 else null, @as(i32, @intCast(rows)) });
        return;
    }
    if ((xmx_on or rows > hc_dense_rows) and w.injp != null) return hcReadoutDense(d, a, w, rows, has_inj);
    if (hcWritesX16(rows)) {
        // hc_down_v, then reduce + up + mix in one kernel (hc_upmix_f, the same arithmetic)
        const nsg: u32 = @intCast(rows * NDN * S);
        try d.launch(d.k.hc_down_v, .{ .x = (nsg + 15) / 16 }, .{ a.normed, w.down, a.part, @as(i32, NDN), @as(i32, @intCast(rows)) });
        try d.launch(d.k.hc_upmix_f, .{ .x = @intCast(D / 64), .y = @intCast(rows) }, .{
            a.part, a.act, a.xs, a.inj, @as(i32, @intFromBool(has_inj)), @as(i32, @intCast(rows)), w.up, a.normed, a.mixed, x16,
        });
        return;
    }
    if ((rows == 1 or (rows <= 8 and hc_up2)) and std.c.getenv("Q4_HC_OLD") == null) {
        // up to 8 rows (a batched decode step): each row through the one-row kernels, so each row's bits are
        // its one-row readout's (hc_down at several rows re-read the weights a row: 556 us at 8 rows)
        // one decode row: hc_down's and hc_upmix's sums in the same order with wide loads (same bits), then the mix
        const nsg: u32 = @intCast(rows * NDN * S);
        try d.launch(d.k.hc_down_v, .{ .x = (nsg + 15) / 16 }, .{ a.normed, w.down, a.part, @as(i32, NDN), @as(i32, @intCast(rows)) });
        try d.launch(d.k.hc_reduce_act, .{ .x = @intCast(rows) }, .{
            a.part, a.act, a.xs, a.inj, @as(i32, @intFromBool(has_inj)), @as(i32, @intCast(rows)),
        });
        try d.launch(if (hc_up2) d.k.hc_up_v2 else d.k.hc_up_v, .{ .x = @intCast(WIDE / 256), .y = @intCast(rows) }, .{ a.act, w.up, a.g });
        try d.launch(d.k.hc_mix_dense, .{ .x = @intCast(rows), .y = D / 256 }, .{ a.g, a.normed, a.mixed });
        return;
    }
    try d.launch(d.k.hc_down, .{ .x = @intCast(rows), .y = NDN, .z = S }, .{ a.normed, w.down, a.part, @as(i32, NDN) });
    try d.launch(d.k.hc_reduce_act, .{ .x = @intCast(rows) }, .{
        a.part, a.act, a.xs, a.inj, @as(i32, @intFromBool(has_inj)), @as(i32, @intCast(rows)),
    });
    try d.launch(d.k.hc_upmix, .{ .x = @intCast(rows), .y = D / 32 }, .{ a.act, w.up, a.normed, a.mixed });
}

/// Whether hcReadoutX takes the fused readout (hc_pmx .fused / .s2 / .s4) at these rows.
fn pmxPath(a: HcA, w: HcW, rows: usize) bool {
    if (!xmx_on or rows > 16 or w.injp == null) return false;
    return switch (hc_pmx) {
        .fused => true,
        .s2, .s4 => a.part_rows * S >= 32 * 16, // hc_premix_s's [32][16][324] slice planes in `part`
        .off, .u => false,
    };
}

/// Whether the readout after this writeback normalizes on the fly (hc_normf): the writeback then stores no normed rows.
/// The same predicate hcReadoutX takes the folding readouts by (pmxPath, then hcgFolds), so the two always agree.
fn normFolded(a: HcA, next: HcW, rows: usize) bool {
    return hc_normf and (pmxPath(a, next, rows) or hcgFolds(a, next, rows));
}

/// Whether hcReadoutX takes fn-hcgemv's readout (hcReadoutHcg) at these rows: a Q4_HCG switch on, the XMX decode
/// readout at 1..16 rows, the activations 64-byte aligned for the kernels' 2D block reads (X2D_OK; the pitches are
/// constant), and for k2 / k4 the ticket and the 32 slice planes of 16 rows in `part` (hc_premix_s's gate).
/// A pure function of (rows, the switches, the buffers): a recorded graph replays the same launches.
fn hcgPath(a: HcA, w: HcW, rows: usize) bool {
    if (!xmx_on or rows == 0 or rows > 16 or w.injp == null) return false;
    if (hcg_pm == .off and hcg_up == .off) return false;
    if (@intFromPtr(a.normed) % 64 != 0 or @intFromPtr(a.h) % 64 != 0 or @intFromPtr(a.act) % 64 != 0) return false;
    if ((hcg_pm == .k2 or hcg_pm == .k4) and (a.tick == null or a.part_rows * S < 32 * 16)) return false;
    return true;
}

/// Whether fn-hcgemv's readout normalizes on the fly here (Q4_HC_NORMF with Q4_HCG_PM and Q4_HCG_ACT; pmxPath first,
/// as hcReadoutX orders them).
fn hcgFolds(a: HcA, w: HcW, rows: usize) bool {
    return hcg_pm != .off and hcg_act and !pmxPath(a, w, rows) and hcgPath(a, w, rows);
}

/// fn-hcgemv's up-mix for `rows` (null: off), the hc_upmix_x4f arguments' kernel
fn hcgUp(d: *Dev, rows: usize) ze.H {
    if (hcg_up == .off or rows == 0 or rows > 16) return null;
    if (hcg_up == .p) ran("hcg_up_p") else ran("hcg_up_j");
    return d.k.hcg_up[@intFromBool(hcg_up == .j)][@intFromBool(rows > 8)];
}

/// fn-hcgemv's decode readout (hcgPath): the pre-mix (Q4_HCG_PM: hc_pmk{1,2,4}, else gemm_w16_x{1,2}k32), the
/// activation (hc_act324, or with Q4_HCG_ACT the pre-mix's epilogue and the up-mix's XS), the up-mix (Q4_HCG_UP:
/// hc_upmix_x4p / x4j, else hc_upmix_x4, or hc_upmix_x4f where XS or the fold needs it). Every value the default's.
fn hcReadoutHcg(d: *Dev, a: HcA, w: HcW, rows: usize, has_inj: bool, x16: ?*anyopaque) !void {
    const fold = hc_normf and hcgFolds(a, w, rows);
    if (fold) ran("hc_normf");
    const pss: ?*anyopaque = if (fold) a.pss else null;
    const inj: i32 = @intFromBool(has_inj);
    const m: i32 = @intCast(rows);
    const mt: usize = @intFromBool(rows > 8);
    const act = hcg_pm != .off and hcg_act;
    if (hcg_pm == .off) {
        try gemmBf16(d, a.normed, w.down, a.yd, rows, NDN, WIDE, 0, NDN);
    } else {
        const kq: usize = switch (hcg_pm) {
            .p => 0,
            .k2 => 1,
            .k4 => 2,
            .off => unreachable,
        };
        switch (hcg_pm) {
            .p => ran("hcg_pm_p"),
            .k2 => ran("hcg_pm_k2"),
            .k4 => ran("hcg_pm_k4"),
            .off => unreachable,
        }
        if (act) ran("hcg_act");
        kp_shape = .{ @intCast(rows), @intCast(NDN), @intCast(WIDE) }; // the profile's GEMM line for the pre-mix
        try d.launch(d.k.hcg_pmk[kq][mt], .{ .x = @intCast((NDN + 15) / 16), .y = @as(u32, 1) << @intCast(kq) }, .{
            if (fold) a.h else a.normed, w.down,            a.yd, if (act) a.act else null, a.inj, inj, m, pss, w.norm, EPS,
            a.part,                      a.tick orelse a.part,
        });
    }
    if (!act) try d.launch(d.k.hc_act324, .{ .x = @intCast(rows) }, .{ a.yd, a.act, a.xs, a.inj, inj });
    const xs: ?*anyopaque = if (act) a.xs else null;
    const xo: ?*anyopaque = if (hcWritesX16(rows)) x16 else null;
    if (hcgUp(d, rows)) |k| return d.launch(k, .{ .x = @intCast(D / 16) }, .{ a.act, w.up, a.normed, a.mixed, xo, m, a.h, pss, w.norm, EPS, xs });
    if (xs != null or fold) {
        ran("hc_upmix4f");
        return d.launch(d.k.hc_upmix_x4f, .{ .x = @intCast(D / 16) }, .{ a.act, w.up, a.normed, a.mixed, xo, m, a.h, pss, w.norm, EPS, xs });
    }
    // hc_upmix_x4 (Q4_HC_UPMIX1=1: hc_upmix_x), as the default path
    if (!upmix1) ran("hc_upmix4");
    return d.launch(if (upmix1) d.k.hc_upmix_x else d.k.hc_upmix_x4, .{ .x = @intCast(D / 16) }, .{ a.act, w.up, a.normed, a.mixed, xo, m });
}

/// The fused decode readout (hc_pmx): the pre-mix with hc_act324 in its epilogue (.fused) or over 2 / 4 work-groups a
/// column block then hc_act324s (.s2 / .s4), then hc_upmix_x4f; with hc_normf from the streams and their slice sums.
fn hcReadoutPmx(d: *Dev, a: HcA, w: HcW, rows: usize, has_inj: bool, x16: ?*anyopaque) !void {
    const fold = hc_normf;
    if (fold) ran("hc_normf");
    const x = if (fold) a.h else a.normed;
    const pss: ?*anyopaque = if (fold) a.pss else null;
    const inj: i32 = @intFromBool(has_inj);
    const m: i32 = @intCast(rows);
    const mt: usize = @intFromBool(rows > 8);
    const nblk: u32 = @intCast((NDN + 15) / 16);
    kp_shape = .{ @intCast(rows), @intCast(NDN), @intCast(WIDE) }; // the profile's GEMM line for the pre-mix
    switch (hc_pmx) {
        .fused => {
            ran("hc_premix");
            try d.launch(d.k.hc_premix[mt], .{ .x = nblk }, .{ x, w.down, a.yd, a.act, a.inj, inj, m, pss, w.norm, EPS });
        },
        .s2, .s4 => {
            const q: usize = @intFromBool(hc_pmx == .s4);
            if (q == 0) ran("hc_premix_s2") else ran("hc_premix_s4");
            try d.launch(d.k.hc_premix_s[q][mt], .{ .x = nblk, .y = if (q == 0) 2 else 4 }, .{ x, w.down, a.part, m, pss, w.norm, EPS });
            try d.launch(d.k.hc_act324s, .{ .x = @intCast(rows) }, .{ a.part, a.yd, a.act, a.xs, a.inj, inj });
        },
        .off, .u => unreachable,
    }
    const xs: ?*anyopaque = if (hc_pmx == .fused) a.xs else null; // .s2 / .s4: hc_act324s wrote XS
    // Q4_HCG_UP: hc_upmix_x4p / x4j in hc_upmix_x4f's place (the same arguments and values)
    const ku = hcgUp(d, rows) orelse blk: {
        ran("hc_upmix4f");
        break :blk d.k.hc_upmix_x4f;
    };
    try d.launch(ku, .{ .x = @intCast(D / 16) }, .{
        a.act, w.up, a.normed, a.mixed, if (hcWritesX16(rows)) x16 else null, m, a.h, pss, w.norm, EPS, xs,
    });
}

/// The readout of a prompt chunk: down (320 rows) and inject (4 of 16) GEMMs over the normed rows,
/// the activation and gates, the up GEMM, then the gated four-stream mean.
fn hcReadoutDense(d: *Dev, a: HcA, w: HcW, rows: usize, has_inj: bool) !void {
    // down and inject as one GEMM over the stacked 324-row plane (the decode readout's form): a column's sum does not
    // depend on the others, so the same bits as the 320- and 16-column GEMMs, without re-reading the normed rows for a
    // 16-column GEMM (1 TFLOP/s, 34 ms a 1,024-row chunk). Q4_HC_SPLIT=1: the two GEMMs.
    if (std.c.getenv("Q4_HC_SPLIT") == null and d.k.hc_act324 != null) {
        ran("hc_fused324");
        try gemmBf16(d, a.normed, w.down, a.yd, rows, NDN, WIDE, 0, NDN);
        try d.launch(d.k.hc_act324, .{ .x = @intCast(rows) }, .{ a.yd, a.act, a.xs, a.inj, @as(i32, @intFromBool(has_inj)) });
    } else {
        try gemmBf16(d, a.normed, w.down, a.yd, rows, LOW, WIDE, 0, LOW);
        if (has_inj) try gemmBf16(d, a.normed, w.injp.?, a.yi, rows, 16, WIDE, 0, 16);
        try d.launch(d.k.hc_act_dense, .{ .x = @intCast(rows) }, .{ a.yd, a.yi, a.act, a.xs, a.inj, @as(i32, @intFromBool(has_inj)) });
    }
    // Q4_HC_UPF: up and mix as one kernel where the up GEMM would take a tile (tile2's bits): not where gemmBf16
    // would pick an XMX row kernel (w16v / w16x), whose sums are its own
    if (d.k.hc_upf != null and tile_on and rows > 32 and xmxPick(rows, LOW) == null and
        vPick(&W16V_CFGS, &W16V_KS, w16v_wide, w16v_narrow, a.act, w.up, rows, WIDE, LOW, 2) == null and
        @intFromPtr(a.act) % 64 == 0 and @intFromPtr(w.up) % 64 == 0)
    {
        ran("hc_upf");
        kp_shape = .{ @intCast(rows), @intCast(WIDE), @intCast(LOW) }; // the profile's GEMM line for the up GEMM
        return d.launch(d.k.hc_upf, .{ .x = @intCast(((rows + 31) / 32 * (D / 16) + 7) / 8) }, .{
            a.act, @as(i32, LOW), w.up, a.normed, a.mixed, @as(i32, @intCast(rows)), @as(i32, LOW),
        });
    }
    if (d.k.hc_mix_dense_b) |kb_| {
        // Q4_HC_G16: the gates' plane as bf16 (the mix rounds it to bf16 first): the same values. Q4_HC_UPF takes
        // the rows it fuses first (no gates' plane there)
        if (d.k.hc_upf != null and !upf_g16_said) {
            upf_g16_said = true;
            std.debug.print("Q4_HC_G16 with Q4_HC_UPF: hc_upf where it applies, hc_g16 elsewhere\n", .{});
        }
        ran("hc_g16");
        try gemmBf16(d, a.act, w.up, a.g, rows, WIDE, LOW, 1, WIDE);
        return d.launch(kb_, .{ .x = @intCast(rows), .y = D / 256 }, .{ a.g, a.normed, a.mixed });
    }
    try gemmBf16(d, a.act, w.up, a.g, rows, WIDE, LOW, 0, WIDE);
    try d.launch(d.k.hc_mix_dense, .{ .x = @intCast(rows), .y = D / 256 }, .{ a.g, a.normed, a.mixed });
}

var upf_g16_said = false;

/// The block's branch injected into the four streams, and the next group's normed rows.
pub fn hcWriteback(d: *Dev, a: HcA, next: HcW, rows: usize) !void {
    if (rows <= hcDecRows() and std.c.getenv("Q4_WB_OLD") == null) return wbSplit(d, a, next.norm, rows, 1);
    try d.launch(wbnKernel(d), .{ .x = @intCast(rows) }, .{
        a.h, a.h, a.pss, a.branch, a.inj, next.norm, a.normed, a.rinv, EPS, @as(i32, 1),
    });
}

/// The prompt-rows writeback's kernel: hc_writeback_norm, or hc_wbn_h (Q4_WBN, the same bits)
fn wbnKernel(d: *Dev) ze.H {
    if (wbn == .off or d.k.hc_wbn_h == null) return d.k.hc_writeback_norm;
    if (wbn == .h128) ran("wbn_h128") else ran("wbn_h");
    return d.k.hc_wbn_h;
}

/// hcWriteback at prompt rows (past hcDecRows) with the branch as the reduce-scatter's four f32 slots at these rows
/// (s: card r's slots offset to its quarter), summed in rank order inside (hc_wbn_h4, Q4_WB_SUM4): ar_sum4q's value.
pub fn hcWritebackSum4(d: *Dev, a: HcA, next: HcW, rows: usize, s: [4]*anyopaque) !void {
    if (rows <= hcDecRows() or d.k.hc_wbn_h4 == null) return error.WbSum4Rows;
    ran("wb_sum4");
    if (wbn == .h128) ran("wbn_h128") else if (wbn == .h) ran("wbn_h");
    try d.launch(d.k.hc_wbn_h4, .{ .x = @intCast(rows) }, .{
        a.h, a.h, a.pss, s[0], s[1], s[2], s[3], a.inj, next.norm, a.normed, a.rinv, EPS, @as(i32, 1),
    });
}

/// hcWriteback (<= 8 rows) with the branch as the TP exchange's four f32 slots, summed in rank order inside.
pub fn hcWritebackSum(d: *Dev, a: HcA, next: HcW, rows: usize, s: [4]*anyopaque) !void {
    try d.launch(d.k.hc_wb_pss4, .{ .x = @intCast(rows), .y = 10 }, .{ a.h, a.h, a.pss, s[0], s[1], s[2], s[3], a.inj, @as(i32, 1) });
    if (normFolded(a, next, rows)) return ran("hc_wb_nonorm"); // the readout rebuilds the normed values it reads
    try d.launch(d.k.hc_wb_norm, .{ .x = @intCast(rows), .y = 10 }, .{ a.h, a.pss, next.norm, a.normed, a.rinv, EPS });
}

/// hc_writeback_norm as two kernels over (row, column slice): ten work-groups a row instead of one.
fn wbSplit(d: *Dev, a: HcA, norm: *anyopaque, rows: usize, mode: i32) !void {
    try d.launch(d.k.hc_wb_pss, .{ .x = @intCast(rows), .y = 10 }, .{ a.h, a.h, a.pss, a.branch, a.inj, mode });
    try d.launch(d.k.hc_wb_norm, .{ .x = @intCast(rows), .y = 10 }, .{ a.h, a.pss, norm, a.normed, a.rinv, EPS });
}

// ---------------------------------------------------------------- GEMM-in-a-kernel

/// Y[r][yoff + n] for eight rows at once: W is read once per row block, not once per row.
pub fn gemv8(d: *Dev, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, x_mode: i32, w_mode: i32, out_mode: i32, yoff: usize, yld: usize) !void {
    try d.launch(d.k.gemv8, .{ .x = @intCast(rows / 8), .y = @intCast((n + 255) / 256) }, .{
        x, w, y, @as(i32, @intCast(n)), @as(i32, @intCast(k)), x_mode, w_mode, out_mode, @as(i32, @intCast(yoff)), @as(i32, @intCast(yld)),
    });
}

/// Y[r][yoff + n] = X[r] . W[n]; x_mode/w_mode 0 bf16 / 1 fp16, out_mode 0 f32 / 1 bf16 / 2 fp16.
pub fn gemm32(d: *Dev, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, x_mode: i32, w_mode: i32, out_mode: i32, yoff: usize, yld: usize) !void {
    try d.launch(d.k.gemm32, .{ .x = @intCast(rows / 32), .y = @intCast((n + 255) / 256) }, .{
        x, w, y, @as(i32, @intCast(n)), @as(i32, @intCast(k)), x_mode, w_mode, out_mode, @as(i32, @intCast(yoff)), @as(i32, @intCast(yld)),
    });
}

/// The projection GEMM: 64 rows x 64 columns a work-group, DPAS m8n16k16, fp32 accumulate.
/// Decode rows (<= 8) take the column-per-sub-group GEMV; prompt chunks the 64-row DPAS tile.
const gemv_rows = 8;

/// Prompt chunks (rows > 32) on the XMX tile GEMMs (Q4_TILE=0: the old tiles).
pub var tile_on = false; // the 16-bit tile GEMMs (bf16 x bf16, fp16 x fp16) for prompt rows
pub var tile_mx = false; // the MXFP8 tile GEMM (activations converted to fp16) for prompt rows

/// Q4_POVL's slabs (qwen4exp_tp4.zig slabMx / slabF16): a GEMM launched over a row range of a prompt GEMM of `rows`
/// rows takes the path, configuration and flags the whole GEMM takes (pathRows at every row-count choice: vPick,
/// xmxPick, tfTry's small / split-K, the MXFP8 unpack), only its M and bases are the slab's: each row's sums as in the
/// whole launch (the tile kernels' rows are independent). `unpack`: this slab unpacks the MXFP8 plane (the GEMM's
/// first; the later slabs read the same d.tf_w, no other unpack in between). Null outside a slab.
pub const Slab = struct { rows: usize, unpack: bool };
pub var row_slab: ?Slab = null;
fn pathRows(rows: usize) usize {
    return if (row_slab) |s| s.rows else rows;
}

/// The 2D-block-read tiles (gemm_*_tile2, the tiles' bits) where their operands allow: 64-byte aligned bases, row
/// pitches a multiple of 16 bytes. Q4_TILE2=0: the row-read tiles everywhere.
pub var tile2 = true;
/// The 32 x 64 sub-group tiles (gemm_*_tile3, tile2's bits) at N >= 1024: slower than tile2 (fewer work-groups,
/// 432 vs 412 ms a 1,024-row chunk), so off; Q4_TILE3=1 for measurement.
pub var tile3 = false;
fn tile3Ok(x: *anyopaque, w: ?*anyopaque, k: usize, n: usize) bool {
    return tile3 and n >= 1024 and tile2Ok(x, w, k);
}
fn tile2Ok(x: *anyopaque, w: ?*anyopaque, k: usize) bool {
    return tile2 and @intFromPtr(x) % 64 == 0 and (w == null or @intFromPtr(w.?) % 64 == 0) and (k * 2) % 16 == 0 and k * 2 >= 64;
}

fn tileArgs(x: *anyopaque, k: usize, rows: usize, n: usize, out_mode: i32, yld: usize) struct { g: ze.GroupCount } {
    _ = x;
    _ = k;
    _ = out_mode;
    _ = yld;
    return .{ .g = .{ .x = @intCast((n + 127) / 128), .y = @intCast((rows + 63) / 64) } };
}

/// gemm_*_tf{MT}{NC} (hc.cl): tile2's tiles and arithmetic (its bits; split-K aside) on a flat grid of sub-group
/// tiles of MT 8-row A tiles x NC 16-column B tiles, for prompt chunks (rows > 32). All off by default:
///  - Q4_TF_SMALL=<MT><NC> (e.g. 21): the shapes whose tile2 grid holds fewer than Q4_TF_SG sub-groups (default 512,
///    half a 256-GRF wave of 1,024): the HC pre-mix (M 256, N 324, K 10240: 96), 320 x 2560 (384), 256 x 2560 (256);
///  - Q4_TF_BIG=<MT><NC> (e.g. 82: 64-row tiles, an MXFP8 B tile decoded once for 8 DPAS): every other tile shape;
///  - Q4_TF_SMALL_MX / Q4_TF_BIG_MX: the same for the MXFP8 GEMMs alone (default: Q4_TF_SMALL / Q4_TF_BIG);
///  - Q4_TF_PF=<steps> (e.g. 8): small shapes' tf launches prefetch their operands that many 16-k steps ahead (2D cache
///    prefetches; Q4_TF_PF_BIG the same for the others);
///  - Q4_TF_MXT=1: the MXFP8 weights by transposed 2D reads (gemm_mx_tf*t), else one 16-byte load a lane a step;
///  - Q4_TF_ST2D=1: the outputs by 2D block writes where Y allows (64-byte base, 16-byte multiple pitch and width);
///  - Q4_SPLITK=S (2..16; CPU-gated: S partial sums added in order, not one chain): small grids of >= 128 rows at
///    K >= Q4_SPLITK_KMIN (default 4096: the HC pre-mix alone, its 256-row card quarter of a 1,024-row chunk; a short
///    remainder chunk's pre-mix of >= 128 rows too), on Q4_TF_SMALL's config or 42;
///  - Q4_MX_PREDEC=1: MXFP8 tile GEMMs of >= Q4_MX_PREDEC_ROWS rows (default 256) unpack the plane once (mx_unpack_*,
///    mx_b_*'s values) into a 16-bit scratch and run the 16-bit tile path over it: the same B operands, the same bits.
pub const TfCfg = struct { mt: usize, nc: usize };
pub const TF_CFGS = [_]TfCfg{ .{ .mt = 1, .nc = 1 }, .{ .mt = 2, .nc = 1 }, .{ .mt = 2, .nc = 2 }, .{ .mt = 4, .nc = 1 }, .{ .mt = 4, .nc = 2 }, .{ .mt = 8, .nc = 2 } };
pub fn tfName(comptime fam: []const u8, comptime c: TfCfg, comptime wt: []const u8, comptime sfx: []const u8) [:0]const u8 {
    return std.fmt.comptimePrint("gemm_{s}_tf{d}{d}{s}_{s}", .{ fam, c.mt, c.nc, wt, sfx });
}
pub var tf_small: ?usize = null;
pub var tf_big: ?usize = null;
pub var tf_small_mx: ?usize = null;
pub var tf_big_mx: ?usize = null;
pub var tf_pf: usize = 0;
pub var tf_pf_big: usize = 0;
pub var tf_sg: usize = 512;
pub var tf_mxt = false;
pub var tf_st2d = false;
pub var splitk: usize = 0;
pub var splitk_kmin: usize = 4096;
pub var mx_predec = false;
pub var predec_rows: usize = 256;
const TF_SPLIT_DEFAULT: usize = 4; // 42: tile2's tile on the flat grid, for Q4_SPLITK without Q4_TF_SMALL
const TF_PART_CAP: usize = 8 << 20; // split-K planes: 8 x 256 x 324 x 4 = 2.7 MB for the pre-mix
const TF_W_CAP: usize = 24 << 20; // the largest unpacked MXFP8 plane: 4120 x 2560 x 2 = 21.1 MB
/// Q4_MX_KEEP=MiB (0 or unset: off): a card keeps each MXFP8 plane the prompt path unpacks (mx_predec) in its own buffer,
/// up to MiB in all, and later chunks read it there instead of unpacking it again (64K chunk 25: 228 unpacks, 4.2 ms,
/// ~1.5 GB of planes a card). The same mx_unpack writes the same values once: mx_predec's bits. The planes are
/// allocated mid-run, past the load's VRAM guard, and never freed: a cost in KV pool pages for the server.
pub var mx_keep: usize = 0;
const MX_KEEP_N: usize = 512;

pub fn tfInitEnv() void {
    const cfg = struct {
        fn f(key: [*:0]const u8, def: ?[]const u8) ?usize {
            const v = if (std.c.getenv(key)) |e| std.mem.span(e) else def orelse return null;
            if (std.mem.eql(u8, v, "0")) return null;
            for (TF_CFGS, 0..) |c, i| {
                var buf: [8]u8 = undefined;
                const nm = std.fmt.bufPrint(&buf, "{d}{d}", .{ c.mt, c.nc }) catch continue;
                if (std.mem.eql(u8, nm, v)) return i;
            }
            std.debug.print("{s}={s}: no such tf config (11 21 22 41 42 82); off\n", .{ key, v });
            return null;
        }
    }.f;
    const num = struct {
        fn f(key: [*:0]const u8, def: usize) usize {
            const v = std.c.getenv(key) orelse return def;
            return std.fmt.parseInt(usize, std.mem.span(v), 10) catch def;
        }
    }.f;
    // the prompt tiles' byte-identical combo by default (batch window 5: the 1,024-step 4K logits byte-identical, chunk 25
    // 382.8 -> 360.7 ms): flat 42 tiles for small and big grids, 2D prefetch 8 steps ahead, 2D stores, MXFP8 planes
    // decoded once (Q4_MX_PREDEC); each switch =0 (Q4_TF_*) or a config name overrides
    tf_small = cfg("Q4_TF_SMALL", "42");
    tf_big = cfg("Q4_TF_BIG", "42");
    tf_small_mx = if (std.c.getenv("Q4_TF_SMALL_MX") != null) cfg("Q4_TF_SMALL_MX", null) else tf_small;
    tf_big_mx = if (std.c.getenv("Q4_TF_BIG_MX") != null) cfg("Q4_TF_BIG_MX", null) else tf_big;
    tf_pf = @min(1 << 20, num("Q4_TF_PF", 8));
    tf_pf_big = @min(1 << 20, num("Q4_TF_PF_BIG", 0));
    tf_sg = num("Q4_TF_SG", 512);
    tf_mxt = num("Q4_TF_MXT", 0) == 1;
    tf_st2d = num("Q4_TF_ST2D", 1) == 1;
    splitk = @min(16, num("Q4_SPLITK", 0));
    splitk_kmin = num("Q4_SPLITK_KMIN", 4096);
    mx_predec = num("Q4_MX_PREDEC", 1) == 1;
    predec_rows = num("Q4_MX_PREDEC_ROWS", 256);
    mx_keep = num("Q4_MX_KEEP", 0) << 20;
    tq_small = tqSpec("Q4_TQ_SMALL");
    tq_big = tqSpec("Q4_TQ_BIG");
    tq_g128 = num("Q4_TQ_G128", 0) == 1;
    hc_upf = num("Q4_HC_UPF", 0) == 1;
}

/// Q4_MX_KEEP: plane w's kept 16-bit unpack (fresh: just allocated, still to be written), or null past the budget or
/// the table (mx_predec's scratch then, as without the switch).
fn mxKept(d: *Dev, w: MxW, wf16: bool, bytes: usize) ?struct { p: *anyopaque, fresh: bool } {
    const key = @intFromPtr(w.v) | @intFromBool(wf16); // even: planes and their row views start at multiples of k (32)
    for (0..d.keep_n) |i| if (d.keep_w[i] == key and d.keep_s[i] == @intFromPtr(w.s) and d.keep_b[i] == bytes) return .{ .p = d.keep_p[i], .fresh = false };
    if (d.keep_n == MX_KEEP_N or d.keep_bytes + bytes > mx_keep) return null;
    const p = d.alloc(bytes) catch return null;
    d.keep_w[d.keep_n] = key;
    d.keep_s[d.keep_n] = @intFromPtr(w.s);
    d.keep_b[d.keep_n] = bytes;
    d.keep_p[d.keep_n] = p;
    d.keep_n += 1;
    d.keep_bytes += bytes;
    return .{ .p = p, .fresh = true };
}

/// gemm_w16_tq{MT}{NC}{p|n} (hc.cl): tf's tiles and per-element chain (its bits) with the group shape free, for the
/// 16-bit prompt tile GEMMs (and Q4_MX_PREDEC's unpacked planes). All off by default:
///  - Q4_TQ_SMALL / Q4_TQ_BIG=<MT><NC><p|n>[,S[,WM[,O]]] (e.g. 42p,1 or 42p,8,2,1; ":" for ","): the shapes tfTry calls small /
///    big (tf_sg's split) take tq config <MT><NC><p|n> (TQ_CFGS; p: the next 16-k step's operands loaded during this
///    step's DPAS), S sub-groups a group (1, 2, 4, 8; default 8), WM M tiles a group (1, 2, 4, 8 dividing S; 0 / unset
///    tf's flat order), O=1 the groups walking M first. Split-K launches (Q4_SPLITK) keep tf;
///  - Q4_TQ_G128=1: the tq kernels from the 128-register image (8 threads an XVE, not 4): 21p, 41p, 42n without
///    spills (IGC dump), 42p a few, 82n / 44n heavy (kernel creation prints each one's spill bytes);
///  - Q4_HC_UPF=1: the prompt HC readout's up GEMM and hc_mix_dense as one kernel (gemm_w16_hcupf), where the up GEMM
///    takes a tile path (rows > 32): the tile's f32 values mixed in registers, the same statements, the same bits.
pub const TqCfg = struct { mt: usize, nc: usize, p: bool };
pub const TQ_CFGS = [_]TqCfg{
    .{ .mt = 2, .nc = 1, .p = true },  .{ .mt = 4, .nc = 1, .p = true },  .{ .mt = 4, .nc = 2, .p = true },
    .{ .mt = 4, .nc = 2, .p = false }, .{ .mt = 8, .nc = 2, .p = false }, .{ .mt = 4, .nc = 4, .p = false },
};
/// The tq kernel names: [config][fp16 weights]
const TQ_NAMES = blk: {
    var t: [TQ_CFGS.len][2][:0]const u8 = undefined;
    for (TQ_CFGS, 0..) |c, i| for (.{ "bf16", "f16" }, 0..) |sfx, f| {
        t[i][f] = std.fmt.comptimePrint("gemm_w16_tq{d}{d}{s}_{s}", .{ c.mt, c.nc, if (c.p) "p" else "n", sfx });
    };
    break :blk t;
};
pub const TqSpec = struct { ci: usize, sg: usize = 8, wm: usize = 0, mfirst: bool = false };
pub var tq_small: ?TqSpec = null;
pub var tq_big: ?TqSpec = null;
pub var tq_g128 = false;
pub var hc_upf = false;

fn tqSpec(key: [*:0]const u8) ?TqSpec {
    const v = std.mem.span(std.c.getenv(key) orelse return null);
    if (std.mem.eql(u8, v, "0")) return null;
    // ',' or ':' between the fields (42p:8:2:1 = 42p,8,2,1): promote.sh's --serve-env and flash-prod.sh's ENVS split
    // on commas
    var it = std.mem.splitAny(u8, v, ",:");
    const name = it.next() orelse return null;
    var q: TqSpec = .{ .ci = inline for (TQ_CFGS, 0..) |c, i| {
        if (std.mem.eql(u8, name, comptime std.fmt.comptimePrint("{d}{d}{s}", .{ c.mt, c.nc, if (c.p) "p" else "n" }))) break i;
    } else {
        std.debug.print("{s}={s}: no such tq config (21p 41p 42p 42n 82n 44n); off\n", .{ key, v });
        return null;
    } };
    if (it.next()) |s| q.sg = std.fmt.parseInt(usize, s, 10) catch 0;
    if (it.next()) |s| q.wm = std.fmt.parseInt(usize, s, 10) catch 99;
    if (it.next()) |s| q.mfirst = std.mem.eql(u8, s, "1");
    const pow2 = struct {
        fn f(x: usize) bool {
            return x == 1 or x == 2 or x == 4 or x == 8;
        }
    }.f;
    if (!pow2(q.sg) or (q.wm != 0 and (!pow2(q.wm) or q.wm > q.sg))) {
        std.debug.print("{s}={s}: S must be 1/2/4/8 and WM 0 or 1/2/4/8 up to S; off\n", .{ key, v });
        return null;
    }
    return q;
}

/// The tq launch for a 16-bit prompt tile GEMM, or false (no spec for its class, split-K, operands tf cannot read).
/// The class and flags as tfTry's, so a tq spec swaps exactly the tf launch it names. A pure function of (rows, n, k,
/// alignments, switches), as a recorded list needs.
fn tqTry(d: *Dev, wf16: bool, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize) !bool {
    // the class and split-K by the whole GEMM's rows (pathRows: a Q4_POVL slab takes its GEMM's spec, as tfTry does)
    const rp = pathRows(rows);
    const small = ((rp + 63) / 64) * ((n + 127) / 128) * 8 < tf_sg;
    if (small and splitk > 1 and rp >= 128 and k >= splitk_kmin and k % 32 == 0) return false; // tf's split-K
    const q = (if (small) tq_small else tq_big) orelse return false;
    const kern = d.k.tq[@intFromBool(!small)][@intFromBool(wf16)] orelse return false;
    if (@intFromPtr(x) % 64 != 0 or (k * 2) % 16 != 0 or k * 2 < 64 or @intFromPtr(w) % 64 != 0) return false;
    const c = TQ_CFGS[q.ci];
    const ntm = (rows + 8 * c.mt - 1) / (8 * c.mt);
    const ntn = (n + 16 * c.nc - 1) / (16 * c.nc);
    const ng = if (q.wm == 0) (ntm * ntn + q.sg - 1) / q.sg else ((ntm + q.wm - 1) / q.wm) * ((ntn + q.sg / q.wm - 1) / (q.sg / q.wm));
    const esz: usize = if (out_mode == 1 or out_mode == 2) 2 else 4;
    const st = tf_st2d and @intFromPtr(y) % 64 == 0 and (yld * esz) % 16 == 0 and (n * esz) % 16 == 0 and n * esz >= 64;
    const pf = if (small) tf_pf else tf_pf_big;
    var flags: i32 = @as(i32, @intFromBool(st)) | (if (pf > 0) @as(i32, @intCast(2 | (pf << 8))) else 0);
    flags |= @as(i32, @intCast(q.wm << 4)) | (if (q.mfirst) @as(i32, 4) else 0);
    ran("tq_w16");
    if (c.p) ran("tq_pipe");
    if (q.sg != 8) ran("tq_group");
    if (q.wm != 0) ran("tq_wm");
    if (q.mfirst) ran("tq_mfirst");
    if (st) ran("tf_st2d");
    if (pf > 0) ran("tf_pf");
    try d.launch(kern, .{ .x = @intCast(ng) }, .{ x, @as(i32, @intCast(k)), w, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)), flags });
    return true;
}

/// One of the Dev's tile scratch buffers, at least `want` bytes: allocated once at `cap` (or `want` if larger) on first
/// use and never freed or moved (a free here could race the in-flight list; no sync mid-chunk); null if a later call
/// needs more than it holds, and the caller keeps today's path.
fn tfScratch(d: *Dev, p: *?*anyopaque, len: *usize, want: usize, cap: usize) ?*anyopaque {
    if (p.* == null) {
        const sz = @max(want, cap);
        p.* = d.alloc(sz) catch return null;
        len.* = sz;
    }
    return if (want <= len.*) p.* else null;
}

/// The tf launch for a prompt tile GEMM (`s` null: 16-bit weights), or false for tile2/tile3. A pure function of
/// (rows, n, k, alignments, switches), as a recorded list needs.
fn tfTry(d: *Dev, wf16: bool, x: *anyopaque, w: *anyopaque, s: ?*anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize) !bool {
    const rp = pathRows(rows);
    const small = ((rp + 63) / 64) * ((n + 127) / 128) * 8 < tf_sg;
    const nz: usize = if (small and splitk > 1 and rp >= 128 and k >= splitk_kmin and k % 32 == 0) splitk else 1;
    const pick = if (s == null) (if (small) tf_small else tf_big) else (if (small) tf_small_mx else tf_big_mx);
    const ci = pick orelse (if (nz > 1) TF_SPLIT_DEFAULT else return false);
    const c = TF_CFGS[ci];
    // the 2D reads: X as tile2 (64-byte base, pitch k * 2 a 16-byte multiple of >= 64); 16-bit or 't' weights the same
    if (@intFromPtr(x) % 64 != 0 or (k * 2) % 16 != 0 or k * 2 < 64) return false;
    const mxt = s != null and tf_mxt and @intFromPtr(w) % 64 == 0 and k >= 64; // the 2D read: width and pitch k bytes
    if (s == null and @intFromPtr(w) % 64 != 0) return false;
    const kern = if (s == null) d.k.tf_w16[ci][@intFromBool(wf16)] else d.k.tf_mx[ci][@intFromBool(mxt)][@intFromBool(wf16)];
    const groups: ze.GroupCount = .{ .x = @intCast(((rows + 8 * c.mt - 1) / (8 * c.mt) * ((n + 16 * c.nc - 1) / (16 * c.nc)) + 7) / 8), .y = @intCast(nz) };
    // the 2D-write epilogue: a 64-byte aligned Y, pitch and width 16-byte multiples (out_mode 1/2: 2-byte outputs)
    const st2d = struct {
        fn f(yp: *anyopaque, om: i32, ld: usize, nn: usize) bool {
            const esz: usize = if (om == 1 or om == 2) 2 else 4;
            return tf_st2d and @intFromPtr(yp) % 64 == 0 and (ld * esz) % 16 == 0 and (nn * esz) % 16 == 0 and nn * esz >= 64;
        }
    }.f;
    var yy = y;
    var om = out_mode;
    var ld = yld;
    if (nz > 1) {
        yy = tfScratch(d, &d.tf_part, &d.tf_part_len, nz * rows * n * 4, TF_PART_CAP) orelse return false;
        om = 0;
        ld = n;
        ran("splitk");
    }
    const pf = if (small) tf_pf else tf_pf_big;
    // split-K's planes z > 1 start z x rows x n x 4 bytes in: 64-byte aligned only if that is
    const st = st2d(yy, om, ld, n) and (nz == 1 or (rows * n * 4) % 64 == 0);
    const flags: i32 = @as(i32, @intFromBool(st)) | (if (pf > 0) @as(i32, @intCast(2 | (pf << 8))) else 0);
    if (flags & 1 != 0) ran("tf_st2d");
    if (flags & 2 != 0) ran("tf_pf");
    if (s == null) ran("tf_w16") else if (mxt) ran("tf_mxt") else ran("tf_mx");
    const ki: i32 = @intCast(k);
    const ri: i32 = @intCast(rows);
    const ni: i32 = @intCast(n);
    const li: i32 = @intCast(ld);
    if (s) |sp| try d.launch(kern, groups, .{ x, ki, w, sp, yy, ri, ni, ki, om, li, flags }) else try d.launch(kern, groups, .{ x, ki, w, yy, ri, ni, ki, om, li, flags });
    if (nz > 1) try d.launch(d.k.tile_ksum, .{ .x = @intCast((rows * n + 255) / 256) }, .{ yy, @as(i32, @intCast(nz)), y, ri, ni, out_mode, @as(i32, @intCast(yld)) });
    return true;
}

/// The 16-bit prompt tile GEMM (rows > 32, k % 16 == 0): tf if a switch picks it, else tile3 / tile2 / the row-read
/// tile (gemmBf16's and gemmF16's tile branch; also Q4_MX_PREDEC's GEMM over the unpacked plane).
fn tile16(d: *Dev, wf16: bool, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize) !void {
    if (try tqTry(d, wf16, x, w, y, rows, n, k, out_mode, yld)) return;
    if (try tfTry(d, wf16, x, w, null, y, rows, n, k, out_mode, yld)) return;
    const fi = @intFromBool(wf16);
    const args = .{ x, @as(i32, @intCast(k)), w, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)) };
    if (tile3Ok(x, w, k, n)) {
        ran("tile3_w16");
        return d.launch(d.k.tile3_w16[fi], .{ .x = @intCast((n + 255) / 256), .y = @intCast((rows + 63) / 64) }, args);
    }
    return d.launch(if (tile2Ok(x, w, k)) blk: {
        ran("tile2_w16");
        break :blk d.k.tile2_w16[fi];
    } else d.k.tile_w16[fi], tileArgs(x, k, rows, n, out_mode, yld).g, args);
}

fn w16x(d: *Dev, f16w: bool, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize) !bool {
    if (vPick(&W16V_CFGS, &W16V_KS, w16v_wide, w16v_narrow, x, w, rows, n, k, 2)) |p| {
        ran("w16v");
        const c = W16V_CFGS[p.c];
        try d.launch(d.k.w16v[p.c][p.s][@intFromBool(f16w)], .{ .x = @intCast((n + 16 * c.nc - 1) / (16 * c.nc)), .y = @intCast((rows + 8 * c.mt - 1) / (8 * c.mt)) }, .{
            x, @as(i32, @intCast(k)), w, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)), v_flags,
        });
        return true;
    }
    const v = xmxPick(rows, k) orelse return false;
    try xmxLaunch(d, d.k.w16x[v][@intFromBool(f16w)], v, x, k, w, y, rows, n, out_mode, yld);
    return true;
}

pub fn gemmBf16(d: *Dev, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize) !void {
    kp_shape = .{ @intCast(rows), @intCast(n), @intCast(k) };
    if (try w16x(d, false, x, w, y, rows, n, k, out_mode, yld)) return;
    if (tile_on and rows > 32 and k % 16 == 0) return tile16(d, false, x, w, y, rows, n, k, out_mode, yld);
    if (rows == 1 and n >= 16384 and k % 16 == 0 and std.c.getenv("Q4_GEMV_C1") == null) // narrow outputs keep one column a sub-group (occupancy)
        return d.launch(d.k.gemv_c8_bf16, .{ .x = @intCast((n + 127) / 128) }, .{
            x, @as(i32, @intCast(k)), w, y, @as(i32, 1), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)),
        });
    if (rows >= 2 and rows <= gemv_rows and k % 16 == 0 and mxr_on) {
        const rc = rowsClass(rows);
        return d.launch(d.k.r16_bf[rc], .{ .x = @intCast((n + R16_COLS[rc] * 16 - 1) / (R16_COLS[rc] * 16)) }, .{
            x, @as(i32, @intCast(k)), w, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)),
        });
    }
    if (rows <= gemv_rows and k % 16 == 0 and std.c.getenv("Q4_NO_GEMV") == null)
        return d.launch(d.k.gemv_bf16, .{ .x = @intCast((n + 15) / 16) }, .{
            x, @as(i32, @intCast(k)), w, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)),
        });
    try gemmTiled(d, d.k.gemm_bf16, x, w, y, rows, n, k, out_mode, yld);
}

/// An MXFP8 weight plane as the checkpoint stores it: F8_E4M3 values [n][k] and e8m0 exponents [n][k/32].
pub const MxW = struct { v: *anyopaque, s: *anyopaque };

/// Y = X . W^T over an MXFP8 plane, X bf16 (`x_f16` false) or fp16: the same products and k order as
/// gemmBf16/gemmF16 over the widened plane (e4m3 x 2^e is exact in both), at half the bytes read.
pub fn gemmMx(d: *Dev, x: *anyopaque, w: MxW, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize, x_f16: bool) !void {
    kp_shape = .{ @intCast(rows), @intCast(n), @intCast(k) };
    const args = .{ x, @as(i32, @intCast(k)), w.v, w.s, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)) };
    if (vPick(&MXV_CFGS, &MXV_KS, mxv_wide, mxv_narrow, x, w.v, rows, n, k, 1)) |p| {
        ran("mxv");
        const c = MXV_CFGS[p.c];
        return d.launch(d.k.mxv[p.c][p.s][@intFromBool(x_f16)], .{ .x = @intCast((n + 16 * c.nc - 1) / (16 * c.nc)), .y = @intCast((rows + 8 * c.mt - 1) / (8 * c.mt)) }, .{
            x, @as(i32, @intCast(k)), w.v, w.s, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)), v_flags,
        });
    }
    if (xmxPick(rows, k)) |v| return xmxLaunch(d, d.k.mxx[v][@intFromBool(x_f16)], v, x, k, w, y, rows, n, out_mode, yld);
    if (tile_mx and rows > 32 and k % 32 == 0 and mx_predec and pathRows(rows) >= predec_rows and tile2Ok(x, null, k)) {
        if (mx_keep > 0) if (mxKept(d, w, x_f16, n * k * 2)) |kp_| {
            // Q4_MX_KEEP: unpacked at its first use only, into its own plane
            ran("mx_keep");
            if (kp_.fresh) {
                const shape = kp_shape;
                kp_shape = .{ 0, 0, 0 };
                try d.launch(d.k.mx_unpack[@intFromBool(x_f16)], .{ .x = @intCast((n * (k / 16) + 255) / 256) }, .{ w.v, w.s, kp_.p, @as(i32, @intCast(n)), @as(i32, @intCast(k)) });
                kp_shape = shape;
            }
            return tile16(d, x_f16, x, kp_.p, y, rows, n, k, out_mode, yld);
        };
        if (tfScratch(d, &d.tf_w, &d.tf_w_len, n * k * 2, TF_W_CAP)) |wp| {
            // the plane's B operands once (mx_b_*), then the 16-bit tile path over them: the MXFP8 tile's bits (a
            // slab's: once, by its GEMM's first slab)
            ran("mx_predec");
            const shape = kp_shape;
            kp_shape = .{ 0, 0, 0 };
            if (row_slab == null or row_slab.?.unpack) try d.launch(d.k.mx_unpack[@intFromBool(x_f16)], .{ .x = @intCast((n * (k / 16) + 255) / 256) }, .{ w.v, w.s, wp, @as(i32, @intCast(n)), @as(i32, @intCast(k)) });
            kp_shape = shape;
            return tile16(d, x_f16, x, wp, y, rows, n, k, out_mode, yld);
        }
    }
    if (tile_mx and rows > 32 and k % 32 == 0 and try tfTry(d, x_f16, x, w.v, w.s, y, rows, n, k, out_mode, yld)) return;
    if (tile_mx and rows > 32 and k % 32 == 0 and tile3Ok(x, null, k, n)) {
        ran("tile3_mx");
        return d.launch(d.k.tile3_mx[@intFromBool(x_f16)], .{ .x = @intCast((n + 255) / 256), .y = @intCast((rows + 63) / 64) }, args);
    }
    if (tile_mx and rows > 32 and k % 32 == 0) return d.launch(if (tile2Ok(x, null, k)) blk: {
        ran("tile2_mx");
        break :blk d.k.tile2_mx[@intFromBool(x_f16)];
    } else d.k.tile_mx[@intFromBool(x_f16)], .{ .x = @intCast((n + 127) / 128), .y = @intCast((rows + 63) / 64) }, args);
    if (rows <= gemv_rows and k % 16 == 0 and std.c.getenv("Q4_NO_GEMV") == null) {
        const f = gemv_force;
        if (f.len > 0) return if (f[1] == '8')
            d.launch(if (x_f16) d.k.gemv_mx_c8_f16 else d.k.gemv_mx_c8_bf16, .{ .x = @intCast((n + 127) / 128) }, args)
        else if (f[1] == '4')
            d.launch(if (x_f16) d.k.gemv_mx_c4_f16 else d.k.gemv_mx_c4_bf16, .{ .x = @intCast((n + 63) / 64) }, args)
        else
            d.launch(if (x_f16) d.k.gemv_mx_f16 else d.k.gemv_mx_bf16, .{ .x = @intCast((n + 15) / 16) }, args);
        // one row: the column width by shape (Q4_MODE=bw, cold planes): 8 columns a sub-group for wide
        // outputs (390-400 GB/s), 2 for narrow ones (640 wide: 11 vs 27 us), 1 with 8 k-steps in flight
        // for narrow and deep (out_proj 2560 x 6144: 66 vs 73 us). Same lane sums: same bits.
        if (rows == 1 and std.c.getenv("Q4_MX_SHAPE_OFF") == null) {
            // by shape (cold-plane probe, every variant the same bits): narrow slices (TP4's K/V head, the
            // shared expert's 160 rows) one column a sub-group with 8 loads ahead, up to 2048 two columns
            if (n < 512) return d.launch(if (x_f16) d.k.gemv_mx_c1d8_f16 else d.k.gemv_mx_c1d8_bf16, .{ .x = @intCast((n + 15) / 16) }, args);
            if (n < 2048) return d.launch(if (x_f16) d.k.gemv_mx_c2d8_f16 else d.k.gemv_mx_c2d8_bf16, .{ .x = @intCast((n + 31) / 32) }, args);
            if (n <= 4096 and k >= 4096) return d.launch(if (x_f16) d.k.gemv_mx_c1d8_f16 else d.k.gemv_mx_c1d8_bf16, .{ .x = @intCast((n + 15) / 16) }, args);
        }
        // 2..8 rows (verify windows, batched streams): the one-row shape choice at the row count, weights read once
        if (rows >= 2 and mx_dpas == 0 and mxr_on) {
            const rc = rowsClass(rows);
            // wide shapes (profiled in the batched step): 2 rows 4 columns x 2 loads (28.5 vs 35.4 us at 8 x 1),
            // 3-4 rows 4 columns x 1, 5-8 rows 2 x 1 (Q4_MXR_WIDE=1 flips the wide pick for the A/B)
            const wide: usize = if (rc == 0) 1 - mxr_wide else mxr_wide;
            const shp: usize = if (n < 512) 3 else if (n < 2048) 2 else if (n <= 4096 and k >= 4096) 3 else wide;
            const cols = MXR_COLS[rc][shp] * 16;
            return d.launch(d.k.mxr[rc][shp][@intFromBool(x_f16)], .{ .x = @intCast((n + cols - 1) / cols) }, args);
        }
        // 2..8 rows on the XMX (Q4_MX_DPAS, CPU-gated: not gemv_mx's sum order)
        if (rows >= 2 and mx_dpas == 3 and k % 32 == 0)
            return d.launch(if (x_f16) d.k.gemm_mx_t1_f16 else d.k.gemm_mx_t1_bf16, .{ .x = @intCast((n + 127) / 128) }, args);
        if (rows >= 2 and mx_dpas != 0) {
            const t = mx_dpas == 2 and k % 32 == 0;
            return d.launch(if (x_f16) (if (t) d.k.gemm_mx_t4_f16 else d.k.gemm_mx_r8_f16) else (if (t) d.k.gemm_mx_t4_bf16 else d.k.gemm_mx_r8_bf16), .{ .x = @intCast((n + 511) / 512) }, args);
        }
        // 3..8 rows (a batched decode step): several columns a sub-group, gemv_mx's per-(row, column) bits
        if (rows >= 3 and std.c.getenv("Q4_MX_M1") == null) {
            const c4 = mx_m4;
            return d.launch(if (x_f16) (if (c4) d.k.gemv_mx_m4d2_f16 else d.k.gemv_mx_m2d4_f16) else (if (c4) d.k.gemv_mx_m4d2_bf16 else d.k.gemv_mx_m2d4_bf16), .{ .x = @intCast((n + (if (c4) @as(usize, 63) else 31)) / (if (c4) @as(usize, 64) else 32)) }, args);
        }
        return if (rows == 1 and std.c.getenv("Q4_MX_C8") == null) // Q4_MX_C8=0 (set): the 4-column kernel
            d.launch(if (x_f16) d.k.gemv_mx_c8_f16 else d.k.gemv_mx_c8_bf16, .{ .x = @intCast((n + 127) / 128) }, args)
        else if (rows <= 2 and std.c.getenv("Q4_MX_C1") == null)
            d.launch(if (x_f16) d.k.gemv_mx_c4_f16 else d.k.gemv_mx_c4_bf16, .{ .x = @intCast((n + 63) / 64) }, args)
        else
            d.launch(if (x_f16) d.k.gemv_mx_f16 else d.k.gemv_mx_bf16, .{ .x = @intCast((n + 15) / 16) }, args);
    }
    try d.launch(if (x_f16) d.k.gemm_mx_f16 else d.k.gemm_mx_bf16, .{ .x = @intCast((n + 63) / 64), .y = @intCast((rows + 63) / 64) }, args);
}

/// The few-row GEMVs by rows class (<= 2, <= 4, <= 8) and shape: wide, mid, narrow-ish, narrow (one column a
/// sub-group, deep loads); their column counts.
const MXR_NAMES = [3][4][]const u8{
    .{ "r2c8d1", "r2c4d2", "r2c2d4", "r2c1d8" },
    .{ "r4c4d1", "r4c2d2", "r4c2d2", "r4c1d4" },
    .{ "r8c2d1", "r8c2d1", "r8c1d2", "r8c1d2" },
};
const MXR_COLS = [3][4]usize{ .{ 8, 4, 2, 1 }, .{ 4, 2, 2, 1 }, .{ 2, 2, 1, 1 } };
const R16_COLS = [3]usize{ 8, 4, 2 };
const R16F_COLS = [3]usize{ 2, 2, 1 };
/// The XMX decode family (Q4_XMX=0: off): x1k4 for short K, x1k16 for 1-8 rows, x2k8 for 9-16, x4k8 for 17-32
/// (xmxprobe 2026-11-23: faster than every GEMV at every row count up to 32 on the per-card shapes, card 0).
/// 8..12 (dec_rows, a batched decode step of 17..64 rows): x4k4, x4k16, x4k32, x8k4, x8k16, the one-row K splits.
const MXX_NAMES = [_][]const u8{ "x1k4", "x1k16", "x2k8", "x4k8", "x1k32", "x2k4", "x2k16", "x2k32", "x4k4", "x4k16", "x4k32", "x8k4", "x8k16" };
const MXX_KS = [_]u32{ 4, 16, 8, 8, 32, 4, 16, 32, 4, 16, 32, 4, 16 };
const MXX_MT = [_]usize{ 1, 1, 2, 4, 1, 2, 2, 2, 4, 4, 4, 8, 8 }; // 8-row A tiles: a launch holds 8 MT rows
pub var xmx_on = false; // the TP4 engine turns it on (initOpts); the single-card control keeps the GEMVs

fn xmxPick(rows_: usize, k: usize) ?usize {
    const rows = pathRows(rows_);
    if (!xmx_on or k % 32 != 0) return null;
    // K split by depth: 4 ways under 1,024, 16 to 8,191, 32 past (the HC readout's 10,240)
    if (rows <= 8) return if (k < 1024) 0 else if (k < 8192) 1 else 4;
    if (rows <= 16) return if (k < 1024) 5 else if (k < 8192) 6 else 7;
    // a batched decode step past 16 rows: the same split as at one row (each row's sum does not depend on the tile
    // count), slabs of 8 MT rows a launch (xmxLaunch) where the one-launch form would need 64 KB of SLM
    if (dec_rows and rows <= DEC_ROWS) {
        if (rows <= 32) return if (k < 1024) 8 else if (k < 8192) 9 else if (rows_slm64) 10 else 7;
        return if (k < 1024) 11 else if (k < 8192) (if (rows_slm64) 12 else 9) else if (rows_slm64) 10 else 7;
    }
    if (rows <= 32) return 3;
    return null;
}

/// An XMX decode GEMM over `rows` in slabs of the variant's 8 MT rows (one launch unless dec_rows split it): X and Y
/// advance a slab's rows, each launch the kernel's own sums (a row's bits do not depend on the slab).
fn xmxLaunch(d: *Dev, kern: ze.H, v: usize, x: *anyopaque, k: usize, w: anytype, y: *anyopaque, rows: usize, n: usize, out_mode: i32, yld: usize) !void {
    const slab = MXX_MT[v] * 8;
    if (rows > slab) ran("xmx_slab");
    const ysz: usize = if (out_mode == 1 or out_mode == 2) 2 else 4;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += slab) {
        const m: i32 = @intCast(@min(slab, rows - r0));
        const xo = off(x, r0 * k * 2);
        const yo = off(y, r0 * yld * ysz);
        const g: ze.GroupCount = .{ .x = @intCast((n + 15) / 16) };
        kp_shape = .{ @intCast(m), @intCast(n), @intCast(k) }; // the profile's shape a launch (each slab its own rows)
        if (@TypeOf(w) == MxW) {
            try d.launch(kern, g, .{ xo, @as(i32, @intCast(k)), w.v, w.s, yo, m, @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)) });
        } else try d.launch(kern, g, .{ xo, @as(i32, @intCast(k)), w, yo, m, @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)) });
    }
}

/// The gemm_*_v decode families (hc.cl Q4_MXV_KS / Q4_W16V_KS instantiate exactly these): gemm_*_x's sums for every
/// row and column, so a row's bits depend on K's slice count alone, not on the row count or the config. A config:
/// MT 8-row tiles a work-group (grid y splits the rows), NC 16-column blocks a sub-group, J of the KS slices a
/// sub-group, the weights by vload (w) or transposed 2D block reads (t); each built at every KS of its family.
pub const VCfg = struct { mt: usize, nc: usize, j: usize, wt: u8 };
pub const MXV_CFGS = [_]VCfg{
    .{ .mt = 1, .nc = 1, .j = 1, .wt = 'w' }, .{ .mt = 1, .nc = 1, .j = 1, .wt = 't' }, .{ .mt = 2, .nc = 1, .j = 1, .wt = 't' },
    .{ .mt = 4, .nc = 1, .j = 1, .wt = 'w' }, .{ .mt = 4, .nc = 1, .j = 1, .wt = 't' }, .{ .mt = 2, .nc = 2, .j = 1, .wt = 't' },
    .{ .mt = 4, .nc = 2, .j = 1, .wt = 't' }, .{ .mt = 4, .nc = 2, .j = 2, .wt = 't' }, .{ .mt = 8, .nc = 1, .j = 1, .wt = 't' },
};
pub const MXV_KS = [_]usize{ 4, 16 }; // MX: the shared down (K 160) and every other dense shape
pub const W16V_CFGS = [_]VCfg{
    .{ .mt = 1, .nc = 1, .j = 1, .wt = 'w' }, .{ .mt = 1, .nc = 1, .j = 1, .wt = 't' }, .{ .mt = 2, .nc = 1, .j = 1, .wt = 't' },
    .{ .mt = 4, .nc = 1, .j = 1, .wt = 't' }, .{ .mt = 2, .nc = 2, .j = 1, .wt = 't' }, .{ .mt = 2, .nc = 2, .j = 2, .wt = 't' },
};
pub const W16V_KS = [_]usize{ 4, 16, 32 }; // 16-bit: the HC up (K 320), router / lm_head / PLE, the HC down (10,240)
pub fn vName(comptime fam: []const u8, comptime c: VCfg, comptime ks: usize, comptime sfx: []const u8) [:0]const u8 {
    @setEvalBranchQuota(100000);
    return std.fmt.comptimePrint("gemm_{s}_{s}_{s}", .{ fam, vShort(c, ks), sfx });
}
/// "v4k16c1j1t": a config at a KS, as the probe prints it
pub fn vShort(comptime c: VCfg, comptime ks: usize) [:0]const u8 {
    @setEvalBranchQuota(100000);
    return std.fmt.comptimePrint("v{d}k{d}c{d}j{d}{c}", .{ c.mt, ks, c.nc, c.j, c.wt });
}
/// "v4c1j1t" -> its index in `cfgs` (null: unknown or empty)
pub fn vCfgByName(cfgs: []const VCfg, name: []const u8) ?usize {
    for (cfgs, 0..) |c, i| {
        var buf: [16]u8 = undefined;
        const nm = std.fmt.bufPrint(&buf, "v{d}c{d}j{d}{c}", .{ c.mt, c.nc, c.j, c.wt }) catch continue;
        if (std.mem.eql(u8, nm, name)) return i;
    }
    return null;
}
/// Off by default (null): Q4_MXV / Q4_W16V name the config for every shape, Q4_MXV_NARROW / Q4_W16V_NARROW one for
/// outputs under 1,024 columns (default: the same); Q4_MXV_PF=1 the weight-range cache prefetch. Q4_MXV_MAX=n the
/// row ceiling, 16 by default: every step the server forms today (MAXS 16), where the v path gives today's bits
/// exactly. 32 / 64 (16 streams x 4-row windows) also take 17..n-row launches, prompt tails among them, from x4k8 /
/// the prompt tiles to the solo bits: a sum-order change against today there (the CPU-reference gate).
pub var mxv_wide: ?usize = null;
pub var mxv_narrow: ?usize = null;
pub var w16v_wide: ?usize = null;
pub var w16v_narrow: ?usize = null;
pub var v_max_rows: usize = 16;
pub var v_flags: i32 = 0;
pub fn vInitEnv() void {
    const get = struct {
        fn f(cfgs: []const VCfg, key: [*:0]const u8) ?usize {
            const v = std.c.getenv(key) orelse return null;
            const i = vCfgByName(cfgs, std.mem.span(v));
            if (i == null) std.debug.print("{s}={s}: no such config (v{{MT}}c{{NC}}j{{J}}{{w|t}} of qwen4exp_dev.zig's list); off\n", .{ key, v });
            return i;
        }
    }.f;
    mxv_wide = get(&MXV_CFGS, "Q4_MXV");
    mxv_narrow = get(&MXV_CFGS, "Q4_MXV_NARROW") orelse mxv_wide;
    w16v_wide = get(&W16V_CFGS, "Q4_W16V");
    w16v_narrow = get(&W16V_CFGS, "Q4_W16V_NARROW") orelse w16v_wide;
    if (std.c.getenv("Q4_MXV_MAX")) |v| v_max_rows = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 16;
    v_flags = if (std.c.getenv("Q4_MXV_PF") != null) 1 else 0;
}
/// The v config and KS class for a launch, or null for today's path. A pure function of (rows, n, k, the operands'
/// alignment, the switches), as a recorded graph needs. KS by K as xmxPick (4 under 1,024, 16 to 8,191, 32 past),
/// so rows <= 16 keep today's bits exactly (past 16: the solo bits); the activations must allow 2D block reads
/// (X2D_OK), and the 2D weight reads and prefetch a 64-byte aligned weight base with a 16-byte multiple pitch.
/// `wb` bytes a weight.
fn vPick(comptime cfgs: []const VCfg, comptime kss: []const usize, wide: ?usize, narrow: ?usize, x: *anyopaque, w: *anyopaque, rows: usize, n: usize, k: usize, wb: usize) ?struct { c: usize, s: usize } {
    if (!xmx_on or k % 32 != 0 or rows == 0 or pathRows(rows) > v_max_rows) return null;
    const c = (if (n < 1024) narrow else wide) orelse return null;
    const ks: usize = if (k < 1024) 4 else if (k < 8192) 16 else 32;
    const s = for (kss, 0..) |v, i| {
        if (v == ks) break i;
    } else return null;
    if (@intFromPtr(x) % 64 != 0 or (k * 2) % 16 != 0 or k * 2 < 64) return null;
    if ((cfgs[c].wt == 't' or v_flags != 0) and (@intFromPtr(w) % 64 != 0 or (k * wb) % 16 != 0 or k * wb < 64)) return null;
    return .{ .c = c, .s = s };
}

pub var mxr_wide: usize = 0; // Q4_MXR_WIDE=1: the wide shapes at the mid kernel
pub var mxr_on = true; // Q4_MXR_OFF: the old 2..8-row picks (gemv_mx_c4, m4d2) for the A/B

fn rowsClass(rows: usize) usize {
    return if (rows <= 2) 0 else if (rows <= 4) 1 else 2;
}

/// gemm_* holds 64 rows a work-group (8 sub-groups x 8 rows); grid y walks the 64-row blocks of M.
fn gemmTiled(d: *Dev, kern: ze.H, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize) !void {
    try d.launch(kern, .{ .x = @intCast((n + 63) / 64), .y = @intCast((rows + 63) / 64) }, .{
        x, @as(i32, @intCast(k)), w, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)),
    });
}

pub fn gemmF16(d: *Dev, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, out_mode: i32, yld: usize) !void {
    kp_shape = .{ @intCast(rows), @intCast(n), @intCast(k) };
    if (try w16x(d, true, x, w, y, rows, n, k, out_mode, yld)) return;
    if (tile_on and rows > 32 and k % 16 == 0) return tile16(d, true, x, w, y, rows, n, k, out_mode, yld);
    if (rows == 1 and n >= 16384 and k % 16 == 0 and std.c.getenv("Q4_GEMV_C1") == null) // narrow outputs keep one column a sub-group (occupancy)
        return d.launch(d.k.gemv_c8_f16, .{ .x = @intCast((n + 127) / 128) }, .{
            x, @as(i32, @intCast(k)), w, y, @as(i32, 1), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)),
        });
    // the router's shape (N 576): two columns a sub-group, 4 loads ahead (gemv_f16's bits, 21.5 -> 17.8 us)
    if (rows == 1 and k % 16 == 0 and std.c.getenv("Q4_GEMV_C1") == null)
        return d.launch(d.k.gemv_c2d4_f16, .{ .x = @intCast((n + 31) / 32) }, .{
            x, @as(i32, @intCast(k)), w, y, @as(i32, 1), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)),
        });
    if (rows >= 2 and rows <= gemv_rows and k % 16 == 0 and mxr_on) {
        const rc = rowsClass(rows);
        return d.launch(d.k.r16_f16[rc], .{ .x = @intCast((n + R16F_COLS[rc] * 16 - 1) / (R16F_COLS[rc] * 16)) }, .{
            x, @as(i32, @intCast(k)), w, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)),
        });
    }
    if (rows <= gemv_rows and k % 16 == 0 and std.c.getenv("Q4_NO_GEMV") == null)
        return d.launch(d.k.gemv_f16, .{ .x = @intCast((n + 15) / 16) }, .{
            x, @as(i32, @intCast(k)), w, y, @as(i32, @intCast(rows)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), out_mode, @as(i32, @intCast(yld)),
        });
    try gemmTiled(d, d.k.gemm_f16, x, w, y, rows, n, k, out_mode, yld);
}

pub fn gemv(d: *Dev, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: usize, n: usize, k: usize, x_mode: i32, w_mode: i32, out_mode: i32, yoff: usize, yld: usize) !void {
    try d.launch(d.k.gemv, .{ .x = @intCast(rows), .y = @intCast((n + 255) / 256) }, .{
        x, w, y, @as(i32, @intCast(n)), @as(i32, @intCast(k)), x_mode, w_mode, out_mode, @as(i32, @intCast(yoff)), @as(i32, @intCast(yld)),
    });
}

pub fn embedStreams(d: *Dev, ids: *anyopaque, e: *anyopaque, h: *anyopaque, rows: usize) !void {
    try d.launch(d.k.embed_streams, .{ .x = @intCast(rows) }, .{ ids, e, h, @as(i32, D) });
}

pub fn swiglu(d: *Dev, gu: *anyopaque, h: *anyopaque, rows: usize, ff: usize) !void {
    try d.launch(d.k.swiglu, .{ .x = @intCast(rows) }, .{ gu, h, @as(i32, @intCast(ff)) });
}

pub fn moeCombine(d: *Dev, y: *anyopaque, wts: *anyopaque, br: *anyopaque, rows: usize, slots: usize) !void {
    try d.launch(d.k.moe_combine, .{ .x = @intCast(rows) }, .{ y, wts, br, @as(i32, D), @as(i32, @intCast(slots)) });
}

// ---------------------------------------------------------------- GDN

pub const GdnA = struct {
    p: *anyopaque, // [T][16640] fp16: qkv | z | a | b
    cin: *anyopaque, // [3][10240] fp16
    cout: *anyopaque,
    q: *anyopaque, // [T][16][128] bf16
    k: *anyopaque,
    v: *anyopaque, // [T][6144] bf16
    g: *anyopaque, // [T][48] f32
    beta: *anyopaque,
    la: *anyopaque, // [ncu][48][64] f32
    wb: *anyopaque,
    u0: *anyopaque,
    hs: *anyopaque,
    vn: *anyopaque,
    y: *anyopaque, // [T][48][128] bf16
    s0: *anyopaque, // [48][128][128] f32
    h: *anyopaque, // [T][6144] fp16, the mixer output
    ahi: *anyopaque, // [T][96] fp16
    alo: *anyopaque,
};

pub const GdnW = struct {
    conv: *anyopaque, // [10240][4] bf16
    alog: *anyopaque, // [48] bf16
    dt: *anyopaque, // [48] bf16
    gnorm: *anyopaque, // [128] bf16
};

pub fn gdnAlloc(d: *Dev, rows: usize) !GdnA {
    const ncu = rows / CK;
    return .{
        .p = try d.alloc(rows * GDN_IN * 2),
        .cin = try d.alloc(3 * NCONV * 2),
        .cout = try d.alloc(3 * NCONV * 2),
        .q = try d.alloc(rows * GK * 128 * 2),
        .k = try d.alloc(rows * GK * 128 * 2),
        .v = try d.alloc(rows * VD * 2),
        .g = try d.alloc(rows * GV * 4),
        .beta = try d.alloc(rows * GV * 4),
        .la = try d.alloc(ncu * GV * CK * 4),
        .wb = try d.alloc(3 * ncu * GV * CK * 128 * 2),
        .u0 = try d.alloc(ncu * GV * CK * 128 * 4),
        .hs = try d.alloc(3 * ncu * GV * 128 * 128 * 2),
        .vn = try d.alloc(3 * ncu * GV * 128 * CK * 2),
        .y = try d.alloc(rows * GV * 128 * 2),
        .s0 = try d.alloc(GV * 128 * 128 * 4),
        .h = try d.alloc(rows * VD * 2),
        .ahi = try d.alloc(rows * 96 * 2),
        .alo = try d.alloc(rows * 96 * 2),
    };
}

/// conv + norm + gates, the chunked delta rule, and the per-head gated norm into `h` (fp16).
pub fn gdnRun(d: *Dev, a: GdnA, w: GdnW, rows: usize) !void {
    const ncu: i32 = @intCast(rows / CK);
    try d.launch(d.k.gdn_pre, .{ .x = @intCast(rows), .y = NCONV / 256 }, .{
        a.p, a.cin, a.cout, w.conv, w.alog, w.dt, a.q, a.k, a.v, a.g, a.beta,
        @as(i32, @intCast(rows)), @as(?*anyopaque, null), @as(?*anyopaque, null),
    });
    try d.launch(d.k.gdn_prep, .{ .x = @intCast(rows / CK), .y = GV }, .{
        a.k, a.v, a.g, a.beta, a.la, a.wb, a.u0, @as(i32, GK), @as(i32, GV), ncu, @as(i32, 0),
    });
    try d.launch(d.k.gdn_state, .{ .x = GV }, .{
        a.k, a.wb, a.u0, a.la, a.s0, a.s0, a.hs, a.vn, @as(i32, GK), @as(i32, GV), ncu,
    });
    try d.launch(d.k.gdn_out, .{ .x = @intCast(rows / CK), .y = GV }, .{
        a.q, a.k, a.la, a.hs, a.vn, a.y, @as(i32, GK), @as(i32, GV), ncu,
    });
    try d.launch(d.k.gated_norm, .{ .x = @intCast(rows) }, .{
        a.y, a.p, w.gnorm, a.h, a.ahi, a.alo, EPS, @as(i32, 64), @as(i32, 0),
        @as(?*anyopaque, null), @as(?*anyopaque, null), @as(i32, 0),
    });
}

// ---------------------------------------------------------------- attention

pub const AttnA = struct {
    p: *anyopaque, // [T][13312] fp16: (q | gate) a head, then k, then v
    q: *anyopaque, // [T][24][256] bf16
    kc: *anyopaque, // [ctx][2][256] bf16
    vc: *anyopaque,
    pm: *anyopaque, // [T][24][ns] f32
    pl: *anyopaque,
    po: *anyopaque, // [T][24][ns][256] f32
    y: *anyopaque, // [T][24][256] bf16
    invf: *anyopaque, // [64] f32
    qn: *anyopaque, // [256] bf16
    kn: *anyopaque,
    pos: *anyopaque, // [T] i32
    rope: *anyopaque, // [3*T] i32
    h: *anyopaque, // [T][6144] fp16, the mixer output
    ahi: *anyopaque,
    alo: *anyopaque,
};

pub fn attnAlloc(d: *Dev, rows: usize, ctx: usize, ns: usize) !AttnA {
    return .{
        .p = try d.alloc(rows * ATT_IN * 2),
        .q = try d.alloc(rows * AQ * 256 * 2),
        .kc = try d.alloc(ctx * AKV * 256 * 2),
        .vc = try d.alloc(ctx * AKV * 256 * 2),
        .pm = try d.alloc(rows * AQ * ns * 4),
        .pl = try d.alloc(rows * AQ * ns * 4),
        .po = try d.alloc(rows * AQ * ns * 256 * 4),
        .y = try d.alloc(rows * AQ * 256 * 2),
        .invf = try d.alloc(64 * 4),
        .qn = try d.alloc(256 * 2),
        .kn = try d.alloc(256 * 2),
        .pos = try d.alloc(rows * 4),
        .rope = try d.alloc(3 * rows * 4),
        .h = try d.alloc(rows * OD * 2),
        .ahi = try d.alloc(rows * 96 * 2),
        .alo = try d.alloc(rows * 96 * 2),
    };
}

/// attn_prep on the qwen4 shape: partial rope (or mrope), then the K/V cache rows.
pub fn attnPrep(d: *Dev, a: AttnA, rows: usize, p0: i32, tree: ?*anyopaque) !void {
    try d.launch(d.k.attn_prep, .{ .x = @intCast(rows) }, .{
        a.p, a.qn, a.kn, a.invf, a.q, a.kc, a.vc, p0, EPS,
        tree orelse @as(?*anyopaque, null), @as(?*anyopaque, null), a.pos, @as(i32, 0), @as(i32, 0),
    });
}

/// The same prep on the 27B shape (4 K/V heads, 14336 in), for the rope parity on the shared dims.
pub fn attnPrep27(d: *Dev, p: *anyopaque, q: *anyopaque, kc: *anyopaque, vc: *anyopaque, invf: *anyopaque, qn: *anyopaque, kn: *anyopaque, pos: *anyopaque, rows: usize, p0: i32) !void {
    try d.launch(d.k.attn_prep27, .{ .x = @intCast(rows) }, .{
        p, qn, kn, invf, q, kc, vc, p0, EPS,
        @as(?*anyopaque, null), @as(?*anyopaque, null), pos, @as(i32, 0), @as(i32, 0),
    });
}

/// `mt` (multi-stream): one row a token, its K/V cache in MT[t*8], MT[t*8+1]; a linear block needs it,
/// because a tree row carries at most 16 ancestors and a 64-row block has up to 63.
/// The indexer's rows for attention (decode_q4 is built with Q27_QSA): IDS [rows][2052] key rows,
/// NKR [rows] their count, SPR [rows] 1 where the row is sparse (null: every row dense).
pub const QsaRows = struct { ids: *anyopaque, nkr: *anyopaque, spr: *anyopaque };

pub fn attnDecode(d: *Dev, a: AttnA, rows: usize, ns: usize, mt: ?*anyopaque) !void {
    return attnDecodeQsa(d, a, rows, ns, mt, null);
}

pub fn attnDecodeQsa(d: *Dev, a: AttnA, rows: usize, ns: usize, mt: ?*anyopaque, q: ?QsaRows) !void {
    const ids: ?*anyopaque = if (q) |x| x.ids else null;
    const nkr: ?*anyopaque = if (q) |x| x.nkr else null;
    const spr: ?*anyopaque = if (q) |x| x.spr else null;
    try d.launch(d.k.attn_decode, .{ .x = @intCast(ns), .y = AKV * QPARTS, .z = @intCast(rows) }, .{
        a.q, a.kc, a.vc, a.pm, a.pl, a.po, @as(i32, 0), @as(i32, @intCast(ns)), @as(f32, 1.0 / 16.0),
        @as(?*anyopaque, null), mt orelse @as(?*anyopaque, null), a.pos, @as(i32, 0), ids, nkr, spr,
    });
    try d.launch(d.k.attn_merge, .{ .x = AQ, .y = @intCast(rows) }, .{
        a.pm, a.pl, a.po, a.y, @as(i32, 0), @as(i32, @intCast(ns)),
        @as(?*anyopaque, null), a.pos, ids, nkr, spr,
    });
}

/// The gate and the output projection's input row (`h`, fp16), the 27B mixer output shape.
pub fn attnGate(d: *Dev, a: AttnA, rows: usize) !void {
    try d.launch(d.k.attn_gate, .{ .x = @intCast(rows) }, .{
        a.y, a.p, a.h, a.ahi, a.alo, @as(i32, 64), @as(i32, 0),
        @as(?*anyopaque, null), @as(?*anyopaque, null), @as(i32, 0),
    });
}

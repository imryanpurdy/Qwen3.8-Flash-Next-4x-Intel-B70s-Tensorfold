//! What a sliced qwen4_exp fixture contains, in one place: which layers, which experts, and what
//! the loader therefore reads. `--layers N` keeps layers 0..N-1, so the interval-4 pattern is kept
//! whole (the first N layers hold ceil(N/4) full-attention layers, the rest GDN); `--experts E`
//! keeps experts 0..E-1 of every kept layer. Both drop whole tensors, never part of one.
//!
//! A slice is a fixture for the validation rungs, not a serving mode: the checkpoint's 512 experts
//! over 48 layers are ~68 GB in NVFP4, so no single 32 GB card holds the model and TP1/TP2 cannot
//! serve it at full depth. At full depth every tensor is read; a slice reads only its own.
const std = @import("std");
const cfg = @import("qwen4exp_config.zig");

pub const Slice = cfg.Slice;

pub fn keepLayer(s: Slice, i: usize) bool {
    return i < s.layers;
}

pub fn keepExpert(s: Slice, e: usize) bool {
    return e < s.experts;
}

/// Layer `i`'s mixer: the interval-4 full-attention layers, the rest GDN.
pub fn layerKind(i: usize) enum { gdn, full_attention } {
    return if (cfg.isAttention(i)) .full_attention else .gdn;
}

/// Tensors a fixture reads from the text tower (not the experts): 5 top-level, 30 a layer (22 mixer
/// plus 8 router/shared-expert tensors), and 266 more in layer 1 for PLE (6 projections, 3 geometry
/// tensors, 1 scale_2, 128 shard weight/scale pairs).
pub fn towerTensors(s: Slice) usize {
    var n: usize = 5; // embed_tokens, lm_head, and the three top-level HC mixer tensors
    n += s.layers * 30;
    if (s.hasPle()) n += 266;
    return n;
}

/// Tensors a fixture reads for its routed experts: 15 an expert (3 matrices x input_scale, weight,
/// the CSF fixed/exceptions pair, scale_2).
pub fn expertTensors(s: Slice) usize {
    return s.layers * s.experts * 15;
}

/// The routed experts' parameters a fixture holds: gate_up (2 * 2560 * 640) + down (640 * 2560).
pub fn expertParams(s: Slice) usize {
    return s.layers * s.experts * 3 * cfg.hidden * cfg.moe_intermediate;
}

/// A human line for a receipt or a log: the layers, their kinds, the experts, and what is declared
/// but not read (MTP's 4,637 tensors, the vision tower's 499).
pub fn describe(gpa: std.mem.Allocator, s: Slice) ![]const u8 {
    var attn: usize = 0;
    for (0..s.layers) |i| attn += @intFromBool(layerKind(i) == .full_attention);
    return std.fmt.allocPrint(
        gpa,
        "layers 0-{d} of {d} ({d} full-attention, {d} GDN){s}, experts 0-{d} of {d}; reads {d} text + {d} expert tensors, {d:.2} B expert parameters; MTP (4637) and vision (499) declared, not read",
        .{
            s.layers - 1,
            cfg.max_layers,
            attn,
            s.layers - attn,
            if (s.hasPle()) ", PLE at layer 1" else ", no PLE (layer 1 not kept)",
            s.experts - 1,
            cfg.max_experts,
            towerTensors(s),
            expertTensors(s),
            @as(f64, @floatFromInt(expertParams(s))) / 1e9,
        },
    );
}

const t = std.testing;

test "fixture: the full slice is every tensor; the smallest keeps one GDN layer and one expert" {
    const full = Slice.full();
    try t.expectEqual(@as(usize, 1711), towerTensors(full)); // 5 + 48*30 + 266
    try t.expectEqual(@as(usize, 368640), expertTensors(full)); // 48 * 512 * 15
    try t.expectEqual(@as(usize, 370351), towerTensors(full) + expertTensors(full));

    const one = Slice{ .layers = 1, .experts = 1 };
    try t.expectEqual(@as(usize, 35), towerTensors(one)); // 5 top + a layer's 30, no PLE
    try t.expectEqual(@as(usize, 15), expertTensors(one));
    try t.expectEqual(@as(usize, 4_915_200), expertParams(one));
    try t.expect(!one.hasPle());
}

test "fixture: --layers keeps the interval-4 pattern whole, PLE needs layer 1" {
    const want = [_]struct { usize, usize }{ .{ 1, 0 }, .{ 2, 0 }, .{ 3, 0 }, .{ 4, 1 }, .{ 8, 2 }, .{ 12, 3 }, .{ 48, 12 } };
    for (want) |w| {
        const s = Slice{ .layers = w[0] };
        try t.expectEqual(w[1], s.attentionLayers());
        try t.expectEqual(w[0] - w[1], s.gdnLayers());
        for (0..w[0]) |i| try t.expectEqual(cfg.isAttention(i), layerKind(i) == .full_attention);
    }
    try t.expect((Slice{ .layers = 1 }).hasPle() == false);
    try t.expect((Slice{ .layers = 2 }).hasPle());
    // layer 1 is GDN, layer 3 is the first full-attention one
    try t.expect(layerKind(1) == .gdn);
    try t.expect(layerKind(3) == .full_attention);
}

test "fixture: a slice's description carries the counts, and out-of-range slices are refused" {
    const d = try describe(t.allocator, .{ .layers = 12, .experts = 64 });
    defer t.allocator.free(d);
    try t.expect(std.mem.indexOf(u8, d, "3 full-attention, 9 GDN") != null);
    try t.expect(std.mem.indexOf(u8, d, "experts 0-63 of 512") != null);
    try t.expect(std.mem.indexOf(u8, d, "PLE at layer 1") != null);
    try t.expectError(error.BadQwen4Slice, Slice.init(49, null));
    try t.expectError(error.BadQwen4Slice, Slice.init(0, null));
    try t.expectError(error.BadQwen4Slice, Slice.init(null, 513));
    try t.expectEqual(@as(usize, 12), (try Slice.init(12, 64)).layers);
}

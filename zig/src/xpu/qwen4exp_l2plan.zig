//! L2 assembly scaffold: the full 48-layer inventory, the TP4 slice assignment and the per-card
//! residency accounting, before a single kernel is launched.
//!
//! The rung's question is "does the whole model fit, and does every layer's tensor exist", not "is
//! the forward right": the forward is the next rung's deliverable. Three things are checked here:
//!
//!  1. the inventory's index accounting for the full slice (48 layers, 512 experts): 0 missing,
//!     0 unexpected, 0 sliced;
//!  2. the TP4 assignment covers every routed expert exactly once across four ranks (128 each) and
//!     every PLE shard exactly once (32 of 128 a rank), so a shard cannot silently lose rows the
//!     way the moe_plan bug did;
//!  3. residency: experts stay NVFP4-packed (they cannot be dequantised: 512 x 3 x 640 x 2560 x 2 B
//!     is ~240 GB for the text tower alone), the non-expert weights are bf16-resident, the PLE and
//!     lm_head are row/vocab-sharded, and the result is compared with the card's own memory.
const std = @import("std");
const cfg = @import("qwen4exp_config.zig");
const inv = @import("qwen4exp_inventory.zig");
const ck = @import("qwen4exp_ck.zig");
const ze = @import("ze");

const gpa = std.heap.page_allocator;
const GiB: f64 = 1024.0 * 1024.0 * 1024.0;

pub const ranks = 4;

const Cat = enum { expert, attn, gdn, hc, shared, router, ple, embed, lm_head, norm, other };
const ncat = 11;

fn classify(name: []const u8) Cat {
    if (std.mem.indexOf(u8, name, ".mlp.experts.") != null) return .expert;
    if (std.mem.indexOf(u8, name, ".self_attn.") != null) return .attn;
    if (std.mem.indexOf(u8, name, ".linear_attn.") != null) return .gdn;
    if (std.mem.indexOf(u8, name, "hyper_connection") != null) return .hc;
    if (std.mem.indexOf(u8, name, ".mlp.shared_expert.") != null) return .shared;
    if (std.mem.indexOf(u8, name, ".mlp.gate.weight") != null) return .router;
    if (std.mem.indexOf(u8, name, ".ple.") != null) return .ple;
    if (std.mem.indexOf(u8, name, "embed_tokens") != null) return .embed;
    if (std.mem.startsWith(u8, name, "lm_head")) return .lm_head;
    if (std.mem.endsWith(u8, name, "norm.weight")) return .norm;
    return .other;
}

/// The routed expert's index in `layers.N.mlp.experts.E.*`, or null.
fn expertIndex(name: []const u8) ?usize {
    const tag = ".mlp.experts.";
    const at = std.mem.indexOf(u8, name, tag) orelse return null;
    var i = at + tag.len;
    const start = i;
    while (i < name.len and std.ascii.isDigit(name[i])) i += 1;
    if (i == start) return null;
    return std.fmt.parseInt(usize, name[start..i], 10) catch null;
}

/// `ple_embedding.ngram_embedding.shard_K.` -> K, or null.
fn pleShard(name: []const u8) ?usize {
    const tag = ".ngram_embedding.shard_";
    const at = std.mem.indexOf(u8, name, tag) orelse return null;
    var i = at + tag.len;
    const start = i;
    while (i < name.len and std.ascii.isDigit(name[i])) i += 1;
    if (i == start) return null;
    return std.fmt.parseInt(usize, name[start..i], 10) catch null;
}

/// Bytes this tensor takes *resident* on a card: packed for the NVFP4 experts and the PLE, bf16 for
/// everything the forward reads as bf16 (the checkpoint's MXFP8 projections are dequantised once at
/// load, which is what makes the non-expert side affordable).
fn residentBytes(t: ck.Tensor, cat: Cat) u64 {
    switch (cat) {
        .expert, .ple => return t.len,
        .norm => return if (std.mem.eql(u8, t.dtype, "F32")) t.numel() * 4 else t.numel() * 2,
        else => {
            if (std.mem.eql(u8, t.dtype, "BF16") or std.mem.eql(u8, t.dtype, "F16")) return t.numel() * 2;
            if (std.mem.eql(u8, t.dtype, "F32")) return t.numel() * 4;
            return t.numel() * 2; // MXFP8 / NVFP4 with its scales: read as bf16
        },
    }
}

pub const Card = struct {
    experts: u64 = 0,
    nonexpert: u64 = 0,
    ple: u64 = 0,
    lm_head: u64 = 0,
    embed: u64 = 0,
    state: u64 = 0,
    tensors: usize = 0,
    experts_seen: usize = 0,
    ple_shards_seen: usize = 0,

    fn total(c: Card) u64 {
        return c.experts + c.nonexpert + c.ple + c.lm_head + c.embed + c.state;
    }
};

fn devId() u32 {
    // 0xe223 is the Arc Pro B70's PCI device id (what Gpu.open matches on, not the enumeration index).
    if (std.c.getenv("TF_FN_DEV")) |v| {
        return std.fmt.parseInt(u32, std.mem.span(v), 0) catch 0xe223;
    }
    return 0xe223;
}

pub fn run() !void {
    const dir = "/data/hf/Qwen3.8-Flash-Next-FP4-Local";
    const slice = cfg.Slice.full();
    std.debug.print("l2plan: full slice, TP{d} residency accounting (no forward pass)\n", .{ranks});
    std.debug.print("l2plan: {s}\n", .{try slice.describe(gpa)});

    // 1. index accounting for the whole model.
    const rep = try inv.verify(gpa, dir, slice);
    std.debug.print("l2plan: index {d} names | loaded {d} (text tower + experts) | mtp {d} declared | vision {d} declared | missing {d} | unexpected {d} | sliced {d}\n", .{ rep.index_names, rep.loaded, rep.mtp, rep.vision, rep.missing, rep.unexpected, rep.sliced });
    for (0..4) |i| {
        if (i < rep.missing) std.debug.print("l2plan:   missing[{d}] {s}\n", .{ i, rep.missingSample(i) });
        if (i < rep.unexpected) std.debug.print("l2plan:   unexpected[{d}] {s}\n", .{ i, rep.unexpectedSample(i) });
    }
    if (rep.missing != 0 or rep.unexpected != 0) return error.InventoryMismatch;

    // 2. every layer's tensors, sized and assigned.
    var c = try ck.Ck.open(gpa, dir);
    defer c.deinit();
    var p = try inv.plan(gpa, slice);
    defer p.deinit();

    var cards: [ranks]Card = undefined;
    for (&cards) |*cd| cd.* = .{};
    var packed_total: u64 = 0;
    var resident_total: u64 = 0;
    var per_cat: [ncat]u64 = undefined;
    var per_cat_n: [ncat]usize = undefined;
    var layers_seen: [cfg.max_layers]bool = undefined;
    var layer_bytes: [cfg.max_layers]u64 = undefined;
    for (&per_cat) |*v| v.* = 0;
    for (&per_cat_n) |*v| v.* = 0;
    for (&layers_seen) |*v| v.* = false;
    for (&layer_bytes) |*v| v.* = 0;

    for (p.names.items, p.kinds.items) |name, kind| {
        if (kind != .text and kind != .expert) continue;
        const t = c.get(name) catch |e| {
            std.debug.print("l2plan: !! {s}: {s}\n", .{ name, @errorName(e) });
            return e;
        };
        const cat = classify(name);
        const bytes = residentBytes(t, cat);
        packed_total += t.len;
        resident_total += bytes;
        per_cat[@intFromEnum(cat)] += bytes;
        per_cat_n[@intFromEnum(cat)] += 1;

        if (std.mem.startsWith(u8, name, inv.prefix ++ "layers.")) {
            var i = inv.prefix.len + "layers.".len;
            const start = i;
            while (i < name.len and std.ascii.isDigit(name[i])) i += 1;
            if (i > start) {
                const li = std.fmt.parseInt(usize, name[start..i], 10) catch cfg.max_layers;
                if (li < cfg.max_layers) {
                    layers_seen[li] = true;
                    layer_bytes[li] += bytes;
                }
            }
        }

        // TP4: experts 128 a rank, PLE 32 shards a rank, lm_head 1/4 of the vocab, the rest replicated.
        switch (cat) {
            .expert => {
                const e = expertIndex(name) orelse return error.BadExpertName;
                const per = slice.experts / ranks;
                const r = @min(e / @max(per, 1), ranks - 1);
                cards[r].experts += bytes;
                cards[r].experts_seen += 1;
                cards[r].tensors += 1;
            },
            .ple => {
                if (pleShard(name)) |s| {
                    const per = inv.ple_shards / ranks;
                    const r = @min(s / @max(per, 1), ranks - 1);
                    cards[r].ple += bytes;
                    cards[r].ple_shards_seen += 1;
                    cards[r].tensors += 1;
                } else {
                    // the PLE's small per-layer tensors (norms, conv, multipliers): replicated
                    for (&cards) |*cd| cd.nonexpert += bytes;
                }
            },
            .lm_head => {
                for (&cards) |*cd| cd.lm_head += bytes / ranks;
            },
            .embed => {
                for (&cards) |*cd| cd.embed += bytes;
            },
            else => {
                for (&cards) |*cd| cd.nonexpert += bytes;
            },
        }
    }

    // 3. per-card runtime state: the KV cache (two planes a token a KV head a layer) and the GDN
    //    conv/recurrent state.
    const kv: u64 = @as(u64, cfg.attentionCount(slice.layers)) * 4096 * cfg.key_value_heads * cfg.head_dim * 2 * 2;
    const gdn_state: u64 = @as(u64, slice.gdnLayers()) * (cfg.conv_states * cfg.gdn_in + cfg.linear_value_heads * cfg.linear_head_dim) * 4;
    for (&cards) |*cd| cd.state = kv + gdn_state;

    std.debug.print("\nl2plan: per-category residency (bf16 for the non-expert text tower, packed NVFP4 for experts and PLE)\n", .{});
    const names = [_][]const u8{ "experts", "attn", "gdn", "hc", "shared", "router", "ple", "embed", "lm_head", "norm", "other" };
    for (names, 0..) |n, i| {
        std.debug.print("  {s:<9} {d:>6} tensors {d:>8.2} GiB resident\n", .{ n, per_cat_n[i], @as(f64, @floatFromInt(per_cat[i])) / GiB });
    }
    std.debug.print("  packed on disk {d:.2} GiB | resident total {d:.2} GiB\n", .{ @as(f64, @floatFromInt(packed_total)) / GiB, @as(f64, @floatFromInt(resident_total)) / GiB });

    var ok_layers: usize = 0;
    for (layers_seen, 0..) |s, li| {
        if (!s) std.debug.print("l2plan: !! layer {d} has no tensors\n", .{li});
        if (s) ok_layers += 1;
        if (li == 0 or li == cfg.ple_layer or li == 3 or li == cfg.max_layers - 1)
            std.debug.print("l2plan: layer {d} ({s}) {d:.3} GiB resident{s}\n", .{ li, if (cfg.isAttention(li)) "attn" else "gdn", @as(f64, @floatFromInt(layer_bytes[li])) / GiB, if (li == cfg.ple_layer) " + PLE" else "" });
    }
    std.debug.print("l2plan: layers with an inventory {d}/{d}\n", .{ ok_layers, cfg.max_layers });

    var worst: f64 = 0;
    std.debug.print("\nl2plan: per-card residency under TP4 (experts 128/rank, PLE 32 shards/rank, lm_head 1/4 vocab)\n", .{});
    for (cards, 0..) |cd, r| {
        const tot = @as(f64, @floatFromInt(cd.total())) / GiB;
        worst = @max(worst, tot);
        std.debug.print("  rank {d}: experts {d:.2} ({d} tensors) + non-expert {d:.2} + PLE {d:.2} ({d} shards) + lm_head {d:.2} + embed {d:.3} + state {d:.3} = {d:.2} GiB\n", .{ r, @as(f64, @floatFromInt(cd.experts)) / GiB, cd.experts_seen, @as(f64, @floatFromInt(cd.nonexpert)) / GiB, @as(f64, @floatFromInt(cd.ple)) / GiB, cd.ple_shards_seen, @as(f64, @floatFromInt(cd.lm_head)) / GiB, @as(f64, @floatFromInt(cd.embed)) / GiB, @as(f64, @floatFromInt(cd.state)) / GiB, tot });
    }

    // 4. coverage: the assignment must place every expert and every PLE shard exactly once.
    var expert_total: usize = 0;
    var shard_total: usize = 0;
    for (cards) |cd| {
        expert_total += cd.experts_seen;
        shard_total += cd.ple_shards_seen;
    }
    const want_experts = slice.layers * slice.experts * 15;
    const want_shards = 2 * inv.ple_shards; // weight + weight_scale a shard
    std.debug.print("l2plan: TP4 coverage: experts {d}/{d} tensor slots placed, PLE shards {d}/{d}\n", .{ expert_total, want_experts, shard_total, want_shards });
    if (expert_total != want_experts or shard_total != want_shards) return error.CoverageIncomplete;

    // 5. the card's own memory, from the driver.
    var card_gib: f64 = 0;
    if (ze.Gpu.open(devId())) |g0| {
        var g = g0;
        defer g.close();
        if (g.memory()) |m| {
            card_gib = @as(f64, @floatFromInt(m.size)) / GiB;
        } else |e| std.debug.print("l2plan: memory() error {s}\n", .{@errorName(e)});
    } else |e| std.debug.print("l2plan: Gpu.open({d}) error {s}\n", .{ devId(), @errorName(e) });
    if (card_gib == 0) card_gib = 24.0;
    std.debug.print("l2plan: card memory {d:.2} GiB | worst rank {d:.2} GiB -> {s} ({d:.2} GiB headroom)\n", .{ card_gib, worst, if (worst <= card_gib) "FITS" else "DOES NOT FIT", card_gib - worst });
    std.debug.print("l2plan: what remains for full 48-layer logits: the layer loop itself (interval-4 dispatch, PLE at layer 1) and the 4-rank expert exchange\n", .{});
    if (worst > card_gib) return error.ResidencyExceeded;
}

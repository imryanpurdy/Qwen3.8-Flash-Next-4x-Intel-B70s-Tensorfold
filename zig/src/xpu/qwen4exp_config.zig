//! qwen4_exp_text (Qwen3.8-Flash-Next) on XPU: the geometry its kernels are built for, the config.json
//! gate admission runs, and the fixture slice (`--layers`, `--experts`) every rung below L4 runs.
//!
//! The geometry is fixed at compile time, as the 27B sibling's is (qwen27_config.zig): the kernels take
//! their shapes from `kernels/xpu/qwen4exp/shape.h`. Depth and routed-expert count are the two numbers a
//! fixture may shrink, because 68 GB of experts cannot sit on one 32 GB card (design §0.3).
const std = @import("std");
const layer_pattern = @import("qwen35_layers");

pub const model_type = "qwen4_exp_text";

// --- §0.1, verified against /data/awq-snapshot-trial/config.json's text_config ---
pub const hidden = 2560;
pub const vocab = 248320;
pub const max_position = 262144;

pub const attention_heads = 24;
pub const key_value_heads = 2;
pub const head_dim = 256;
pub const full_attention_interval = 4;
pub const rotary_dim = head_dim / 4; // partial_rotary_factor 0.25: 64 of 256 dims
pub const partial_rotary_factor = 0.25;
pub const rope_theta = 1e7;
pub const mrope_section = [3]usize{ 11, 11, 10 };
pub const rms_norm_eps = 1e-6;

pub const linear_key_heads = 16;
pub const linear_value_heads = 48;
pub const linear_head_dim = 128;
pub const conv_kernel = 4;
pub const conv_states = 3;
/// GDN's packed input: qkv 10240 | z 6144 | a 48 | b 48, padded to 256 (identical to the 27B's).
pub const gdn_in = 16640;
pub const gdn_out = 6144;
/// (q 256 | gate 256) * 24 heads + k 512 + v 512.
pub const att_in = 13312;

pub const experts = 512;
pub const experts_per_tok = 10;
pub const moe_intermediate = 640;
pub const shared_intermediate = 640;

pub const hc_count = 4;
pub const hc_lowrank = 320;
pub const hc_dim = hc_count * hidden; // 10240

pub const ngram = 3;
pub const heads_per_ngram = 8;
pub const ngram_heads = (ngram - 1) * heads_per_ngram; // 16
pub const ngram_vocab_base = 20_000_000;
pub const ngram_divisor = 128;
/// ple_layer_ids [2] is 1-based: the PLE tensors ride layer index 1, which stays a normal GDN+MoE layer.
pub const ple_layer = 1;
pub const ple_dim = 2560;
pub const ple_conv = 4;
/// One head's row in the n-gram table: 2560 / 16 = 160 values (bf16 320 B, int8 164 B, NVFP4 90 B).
pub const ple_row_values = ple_dim / ngram_heads;

pub const indexer_heads = 4;
pub const indexer_kv_heads = 1;
pub const indexer_head_dim = 128;
pub const indexer_budget = 2048;
pub const indexer_compress = 4;

pub const mtp_layers = 1;

// The checkpoint is ModelOpt mixed precision: every routed expert is NVFP4 with CSF-encoded block
// scales (group 16); the projections around them are MXFP8. The CSF decode belongs to the loader's
// NVFP4 path, not to S1, which only checks that the checkpoint declares it.
pub const quant_method = "modelopt";
pub const quant_algo = "MIXED_PRECISION";
pub const expert_quant_algo = "NVFP4";
pub const expert_group = 16;
pub const weight_scale_encoding = "csf";
pub const ple_embedding_dtype = "nvfp4";

pub const max_layers = 48;
pub const max_experts = 512;
pub const prefix = "model.language_model.";

pub const Error = error{
    BadQwen4Config,
    UnsupportedQwen4Shape,
    UnsupportedQwen4Quant,
    UnsupportedLayerPattern,
    BadQwen4Slice,
};

/// Whether layer `i` is full attention: every fourth, as the 27B's (i % 4 == 3 -> 12 of 48).
pub fn isAttention(i: usize) bool {
    return layer_pattern.every(full_attention_interval, i);
}

pub fn attentionCount(n: usize) usize {
    var c: usize = 0;
    for (0..n) |i| c += @intFromBool(isAttention(i));
    return c;
}

/// A fixture's depth and routed-expert count. Full is 48 layers and 512 experts; every rung below L4
/// shrinks both because TP1 and TP2 cannot hold the experts (design §0.3).
pub const Slice = struct {
    layers: usize = max_layers,
    experts: usize = max_experts,

    pub fn full() Slice {
        return .{};
    }

    /// `--layers N` and `--experts E`; null keeps the checkpoint's own count.
    pub fn init(layers_arg: ?u32, experts_arg: ?u32) Error!Slice {
        const s: Slice = .{
            .layers = if (layers_arg) |n| @intCast(n) else max_layers,
            .experts = if (experts_arg) |n| @intCast(n) else max_experts,
        };
        try s.validate();
        return s;
    }

    pub fn validate(self: Slice) Error!void {
        if (self.layers == 0 or self.layers > max_layers) return error.BadQwen4Slice;
        if (self.experts == 0 or self.experts > max_experts) return error.BadQwen4Slice;
    }

    pub fn isFull(self: Slice) bool {
        return self.layers == max_layers and self.experts == max_experts;
    }

    /// Full-attention layers among the kept ones: the first N layers keep every i % 4 == 3.
    pub fn attentionLayers(self: Slice) usize {
        return attentionCount(self.layers);
    }

    pub fn gdnLayers(self: Slice) usize {
        return self.layers - self.attentionLayers();
    }

    /// The PLE tensors live in layer 1, so a slice of one layer has no PLE block at all.
    pub fn hasPle(self: Slice) bool {
        return self.layers > ple_layer;
    }

    pub fn hasMtp(_: Slice) bool {
        return true; // MTP is a side head: its tensors are the checkpoint's, not a layer's
    }

    /// One line for a receipt: "layers 2/48 (2 GDN, 0 attn), experts 8/512, PLE in layer 1".
    pub fn describe(self: Slice, gpa: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(gpa, "layers {d}/{d} ({d} GDN, {d} attn), experts {d}/{d}, PLE {s}", .{
            self.layers,        max_layers,
            self.gdnLayers(),   self.attentionLayers(),
            self.experts,       max_experts,
            if (self.hasPle()) "in layer 1" else "absent (one-layer slice)",
        });
    }
};

fn needInt(o: std.json.ObjectMap, key: []const u8) Error!i64 {
    const v = o.get(key) orelse return error.BadQwen4Config;
    if (v != .integer) return error.BadQwen4Config;
    return v.integer;
}

fn sameInt(o: std.json.ObjectMap, key: []const u8, want: i64) Error!void {
    const v = o.get(key) orelse return error.BadQwen4Config;
    if (v != .integer) return error.BadQwen4Config;
    if (v.integer != want) return error.UnsupportedQwen4Shape;
}

fn sameFloat(o: std.json.ObjectMap, key: []const u8, want: f64) Error!void {
    const v = o.get(key) orelse return error.BadQwen4Config;
    const x: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return error.BadQwen4Config,
    };
    if (!std.math.isFinite(x) or @abs(x - want) > @abs(want) * 1e-9) return error.UnsupportedQwen4Shape;
}

fn sameBool(o: std.json.ObjectMap, key: []const u8, want: bool) Error!void {
    const v = o.get(key) orelse return error.BadQwen4Config;
    if (v != .bool) return error.BadQwen4Config;
    if (v.bool != want) return error.UnsupportedQwen4Shape;
}

fn sameString(o: std.json.ObjectMap, key: []const u8, want: []const u8) Error!void {
    const v = o.get(key) orelse return error.BadQwen4Config;
    if (v != .string) return error.BadQwen4Config;
    if (!std.mem.eql(u8, v.string, want)) return error.UnsupportedQwen4Shape;
}

fn sameIntArray(o: std.json.ObjectMap, key: []const u8, want: []const i64) Error!void {
    const v = o.get(key) orelse return error.BadQwen4Config;
    if (v != .array or v.array.items.len != want.len) return error.UnsupportedQwen4Shape;
    for (v.array.items, want) |item, w| {
        if (item != .integer) return error.BadQwen4Config;
        if (item.integer != w) return error.UnsupportedQwen4Shape;
    }
}

fn sameStringArray(o: std.json.ObjectMap, key: []const u8, want: []const []const u8) Error!void {
    const v = o.get(key) orelse return error.BadQwen4Config;
    if (v != .array or v.array.items.len != want.len) return error.UnsupportedQwen4Shape;
    for (v.array.items, want) |item, w| {
        if (item != .string) return error.BadQwen4Config;
        if (!std.mem.eql(u8, item.string, w)) return error.UnsupportedQwen4Shape;
    }
}

fn needObject(o: std.json.ObjectMap, key: []const u8) Error!std.json.ObjectMap {
    const v = o.get(key) orelse return error.BadQwen4Config;
    if (v != .object) return error.BadQwen4Config;
    return v.object;
}

/// The config.json gate: the checkpoint's text tower must be this geometry at `slice`'s depth and
/// expert count, on the every-fourth schedule, with the quantisation the S1 loader reads.
pub fn check(gpa: std.mem.Allocator, json: []const u8) !void {
    return checkSliced(gpa, json, .{});
}

pub fn checkSliced(gpa: std.mem.Allocator, json: []const u8, slice: Slice) !void {
    try slice.validate();
    const doc = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch return error.BadQwen4Config;
    defer doc.deinit();
    if (doc.value != .object) return error.BadQwen4Config;
    const root = doc.value.object;
    const nested = root.get("text_config");
    const tower = if (nested != null and nested.? == .object) nested.?.object else root;

    // The config may be the checkpoint's own (48 layers, 512 experts) or a fixture's (its own depth
    // and expert count); the slice must fit inside it, and the declared schedule must be every fourth.
    const declared_layers: usize = @intCast(try needInt(tower, "num_hidden_layers"));
    if (declared_layers < slice.layers or declared_layers > max_layers) return error.BadQwen4Slice;
    var full: [max_layers]bool = undefined;
    try layer_pattern.read(full[0..declared_layers], tower);
    for (full[0..declared_layers], 0..) |f, i| if (f != isAttention(i)) return error.UnsupportedLayerPattern;

    try sameInt(tower, "hidden_size", hidden);
    try sameInt(tower, "vocab_size", vocab);
    try sameInt(tower, "num_attention_heads", attention_heads);
    try sameInt(tower, "num_key_value_heads", key_value_heads);
    try sameInt(tower, "head_dim", head_dim);
    try sameInt(tower, "full_attention_interval", full_attention_interval);
    try sameInt(tower, "linear_num_key_heads", linear_key_heads);
    try sameInt(tower, "linear_num_value_heads", linear_value_heads);
    try sameInt(tower, "linear_key_head_dim", linear_head_dim);
    try sameInt(tower, "linear_value_head_dim", linear_head_dim);
    try sameInt(tower, "linear_conv_kernel_dim", conv_kernel); // conv states are conv_kernel - 1; the checkpoint does not declare them

    const declared_experts: usize = @intCast(try needInt(tower, "num_experts"));
    if (declared_experts < slice.experts or declared_experts > max_experts) return error.BadQwen4Slice;
    try sameInt(tower, "num_experts_per_tok", experts_per_tok);
    try sameInt(tower, "moe_intermediate_size", moe_intermediate);
    try sameInt(tower, "shared_expert_intermediate_size", shared_intermediate);
    try sameBool(tower, "output_router_logits", false);
    try sameString(tower, "hidden_act", "silu");
    try sameString(tower, "output_gate_type", "sigmoid");

    try sameInt(tower, "hc_count", hc_count);
    try sameInt(tower, "hc_lowrank", hc_lowrank);

    try sameInt(tower, "ngram_size", ngram);
    try sameInt(tower, "heads_per_ngram", heads_per_ngram);
    try sameInt(tower, "ngram_vocab_size_base", ngram_vocab_base);
    try sameInt(tower, "split_ngram_parts", ngram_divisor);
    try sameInt(tower, "make_ngram_vocab_size_divisible_by", ngram_divisor);
    try sameInt(tower, "ple_embed_dim", ple_dim);
    try sameInt(tower, "ple_conv_kernel_size", ple_conv);
    try sameIntArray(tower, "ple_layer_ids", &.{2}); // 1-based: layer index 1
    try sameString(tower, "ple_embedding_dtype", ple_embedding_dtype);

    try sameInt(tower, "max_position_embeddings", max_position);
    try sameFloat(tower, "partial_rotary_factor", partial_rotary_factor);
    try sameFloat(tower, "rms_norm_eps", rms_norm_eps); // rope_theta is inside rope_parameters, checked below

    try sameInt(tower, "indexer_n_heads", indexer_heads);
    try sameInt(tower, "indexer_kv_heads", indexer_kv_heads);
    try sameInt(tower, "indexer_head_dim", indexer_head_dim);
    try sameInt(tower, "indexer_budget", indexer_budget);
    try sameInt(tower, "indexer_compress_ratio", indexer_compress);

    try sameInt(tower, "mtp_num_hidden_layers", mtp_layers);
    try sameBool(tower, "mtp_use_dedicated_embeddings", false);

    const rope = try needObject(tower, "rope_parameters");
    try sameBool(rope, "mrope_interleaved", true);
    try sameIntArray(rope, "mrope_section", &.{ 11, 11, 10 });
    try sameFloat(rope, "rope_theta", rope_theta);
    try sameFloat(rope, "partial_rotary_factor", partial_rotary_factor);

    const mtp = try needObject(tower, "mtp");
    try sameBool(mtp, "hybrid", true);
    try sameInt(mtp, "num_hidden_layers", mtp_layers);
    try sameStringArray(mtp, "layer_types", &.{"full_attention"});
    try sameFloat(mtp, "rope_theta", rope_theta);

    try sameBool(root, "tie_word_embeddings", false);

    // The quantisation the S1 loader reads: ModelOpt mixed precision, every routed expert NVFP4 with
    // CSF-encoded block scales at group 16. The CSF decode itself is the loader's NVFP4 path's.
    const q = try needObject(root, "quantization_config");
    try sameString(q, "quant_method", quant_method);
    try sameString(q, "quant_algo", quant_algo);
    // quantized_layers names every quantized projection of both towers; S1 reads the routed experts'
    // entries, one a layer, and requires them all (the rest are MXFP8, checked by the loader).
    const ql = try needObject(q, "quantized_layers");
    var seen: [max_layers]bool = @splat(false);
    var it = ql.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (!std.mem.startsWith(u8, key, prefix ++ "layers.")) continue;
        if (!std.mem.endsWith(u8, key, ".mlp.experts")) continue;
        const rest = key[prefix.len + "layers.".len ..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.UnsupportedQwen4Shape;
        const layer = std.fmt.parseInt(usize, rest[0..dot], 10) catch return error.UnsupportedQwen4Shape;
        if (layer >= declared_layers) return error.UnsupportedQwen4Shape;
        seen[layer] = true;
        if (e.value_ptr.* != .object) return error.BadQwen4Config;
        const eo = e.value_ptr.object;
        try sameString(eo, "quant_algo", expert_quant_algo);
        try sameInt(eo, "group_size", expert_group);
        try sameString(eo, "weight_scale_encoding", weight_scale_encoding);
    }
    for (seen[0..declared_layers]) |s| if (!s) return error.UnsupportedQwen4Shape;
}

/// `checkSliced` of `dir`/config.json, read whole (at most 16 MiB); a folder without one keeps the
/// fixed schedule unchecked, as the 27B sibling's `admit` does.
pub fn admit(gpa: std.mem.Allocator, dir: []const u8, slice: ?Slice) !void {
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/config.json", .{dir}, 0);
    defer gpa.free(path);
    const fd = std.c.open(path.ptr, .{});
    if (fd < 0) return if (std.c.errno(fd) == .NOENT) {} else error.ReadFailed;
    defer _ = std.c.close(fd);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    var chunk: [1 << 16]u8 = undefined;
    while (true) {
        const got = std.c.read(fd, &chunk, chunk.len);
        if (got < 0) return error.ReadFailed;
        if (got == 0) break;
        if (bytes.items.len + @as(usize, @intCast(got)) > 16 << 20) return error.BadQwen4Config;
        try bytes.appendSlice(gpa, chunk[0..@intCast(got)]);
    }
    return checkSliced(gpa, bytes.items, slice orelse .{});
}

fn add(out: *std.ArrayList(u8), gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
    const s = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(s);
    try out.appendSlice(gpa, s);
}

/// A config.json for a slice of this geometry: the real checkpoint's fields, at `slice`'s depth and
/// expert count, on the every-fourth schedule. Fixtures are written with it, and `checkSliced` reads it.
pub fn configText(gpa: std.mem.Allocator, slice: Slice) ![]u8 {
    try slice.validate();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"model_type\":\"qwen4_exp\",\"architectures\":[\"Qwen4ExpForConditionalGeneration\"],");
    try out.appendSlice(gpa, "\"tie_word_embeddings\":false,\"dtype\":\"bfloat16\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"kv_cache_quant_algo\":null,\"quantized_layers\":{");
    for (0..slice.layers) |i| {
        if (i > 0) try out.appendSlice(gpa, ",");
        try add(&out, gpa, "\"model.language_model.layers.{d}.mlp.experts\":{{\"quant_algo\":\"NVFP4\",\"group_size\":16,\"weight_scale_encoding\":\"csf\"}}", .{i});
    }
    try out.appendSlice(gpa, "}},\"text_config\":{");
    try add(&out, gpa, "\"model_type\":\"qwen4_exp_text\",\"num_hidden_layers\":{d},\"hidden_size\":{d},\"vocab_size\":{d},", .{ slice.layers, hidden, vocab });
    try add(&out, gpa, "\"num_attention_heads\":{d},\"num_key_value_heads\":{d},\"head_dim\":{d},\"full_attention_interval\":{d},", .{ attention_heads, key_value_heads, head_dim, full_attention_interval });
    try add(&out, gpa, "\"linear_num_key_heads\":{d},\"linear_num_value_heads\":{d},\"linear_key_head_dim\":{d},\"linear_value_head_dim\":{d},", .{ linear_key_heads, linear_value_heads, linear_head_dim, linear_head_dim });
    try add(&out, gpa, "\"linear_conv_kernel_dim\":{d},", .{conv_kernel});
    try add(&out, gpa, "\"num_experts\":{d},\"num_experts_per_tok\":{d},\"moe_intermediate_size\":{d},\"shared_expert_intermediate_size\":{d},", .{ slice.experts, experts_per_tok, moe_intermediate, shared_intermediate });
    try out.appendSlice(gpa, "\"output_router_logits\":false,\"hidden_act\":\"silu\",\"output_gate_type\":\"sigmoid\",");
    try add(&out, gpa, "\"hc_count\":{d},\"hc_lowrank\":{d},", .{ hc_count, hc_lowrank });
    try add(&out, gpa, "\"ngram_size\":{d},\"heads_per_ngram\":{d},\"ngram_vocab_size_base\":{d},\"split_ngram_parts\":{d},\"make_ngram_vocab_size_divisible_by\":{d},", .{ ngram, heads_per_ngram, ngram_vocab_base, ngram_divisor, ngram_divisor });
    try add(&out, gpa, "\"ple_layer_ids\":[2],\"ple_embed_dim\":{d},\"ple_conv_kernel_size\":{d},\"ple_embedding_dtype\":\"nvfp4\",", .{ ple_dim, ple_conv });
    try add(&out, gpa, "\"max_position_embeddings\":{d},\"partial_rotary_factor\":0.25,\"rope_theta\":10000000,\"rms_norm_eps\":1e-06,", .{max_position});
    try add(&out, gpa, "\"indexer_n_heads\":{d},\"indexer_kv_heads\":{d},\"indexer_head_dim\":{d},\"indexer_budget\":{d},\"indexer_compress_ratio\":{d},", .{ indexer_heads, indexer_kv_heads, indexer_head_dim, indexer_budget, indexer_compress });
    try add(&out, gpa, "\"mtp_num_hidden_layers\":{d},\"mtp_use_dedicated_embeddings\":false,", .{mtp_layers});
    try out.appendSlice(gpa, "\"rope_parameters\":{\"mrope_interleaved\":true,\"mrope_section\":[11,11,10],\"partial_rotary_factor\":0.25,\"rope_theta\":10000000,\"rope_type\":\"default\"},");
    try out.appendSlice(gpa, "\"mtp\":{\"hybrid\":true,\"layer_types\":[\"full_attention\"],\"mtp_use_hidden_state_from_layer\":null,\"num_hidden_layers\":1,\"rope_theta\":10000000},");
    try out.appendSlice(gpa, "\"layer_types\":[");
    for (0..slice.layers) |i| {
        if (i > 0) try out.appendSlice(gpa, ",");
        try out.appendSlice(gpa, if (isAttention(i)) "\"full_attention\"" else "\"linear_attention\"");
    }
    try out.appendSlice(gpa, "]}}");
    return out.toOwnedSlice(gpa);
}

const t = std.testing;

test "the slice: depth and expert count shrink, the schedule keeps every fourth layer" {
    try t.expectEqual(@as(usize, 48), Slice.full().layers);
    try t.expectEqual(@as(usize, 12), Slice.full().attentionLayers());
    try t.expectEqual(@as(usize, 36), Slice.full().gdnLayers());
    const one = try Slice.init(1, 8);
    try t.expectEqual(@as(usize, 1), one.layers);
    try t.expectEqual(@as(usize, 0), one.attentionLayers());
    try t.expect(!one.hasPle());
    const two = try Slice.init(2, 8);
    try t.expect(two.hasPle());
    try t.expectEqual(@as(usize, 2), two.gdnLayers());
    const four = try Slice.init(4, 8);
    try t.expectEqual(@as(usize, 1), four.attentionLayers());
    try t.expectEqual(@as(usize, 3), four.gdnLayers());
    const twelve = try Slice.init(12, 64);
    try t.expectEqual(@as(usize, 3), twelve.attentionLayers());
    try t.expectEqual(@as(usize, 9), twelve.gdnLayers());
    for ([_]struct { ?u32, ?u32 }{ .{ 0, 8 }, .{ 49, 8 }, .{ 2, 0 }, .{ 2, 513 } }) |bad| {
        try t.expectError(error.BadQwen4Slice, Slice.init(bad[0], bad[1]));
    }
    const text = try four.describe(t.allocator);
    defer t.allocator.free(text);
    try t.expectEqualStrings("layers 4/48 (3 GDN, 1 attn), experts 8/512, PLE in layer 1", text);
}

test "a generated config.json is the slice's own: checkSliced admits it, another slice refuses it" {
    for ([_]Slice{ .{}, .{ .layers = 1, .experts = 2 }, .{ .layers = 2, .experts = 8 }, .{ .layers = 4, .experts = 8 }, .{ .layers = 12, .experts = 64 } }) |slice| {
        const text = try configText(t.allocator, slice);
        defer t.allocator.free(text);
        try checkSliced(t.allocator, text, slice);
        if (!slice.isFull()) {
            // a fixture's own depth cannot hold the full slice
            try t.expectError(error.BadQwen4Slice, check(t.allocator, text));
        }
    }
}

test "another shape, quantisation or schedule is refused by its own name" {
    const base = try configText(t.allocator, .{});
    defer t.allocator.free(base);
    const cases = [_]struct { []const u8, []const u8, anyerror }{
        .{ "\"hidden_size\":2560", "\"hidden_size\":5120", error.UnsupportedQwen4Shape },
        .{ "\"num_experts\":512", "\"num_experts\":256", error.BadQwen4Slice },
        .{ "\"num_hidden_layers\":48", "\"num_hidden_layers\":64", error.BadQwen4Slice },
        .{ "\"head_dim\":256", "\"head_dim\":128", error.UnsupportedQwen4Shape },
        .{ "\"hc_lowrank\":320", "\"hc_lowrank\":160", error.UnsupportedQwen4Shape },
        .{ "\"ngram_vocab_size_base\":20000000", "\"ngram_vocab_size_base\":10000000", error.UnsupportedQwen4Shape },
        .{ "\"ple_layer_ids\":[2]", "\"ple_layer_ids\":[1]", error.UnsupportedQwen4Shape },
        .{ "\"mrope_section\":[11,11,10]", "\"mrope_section\":[16,16,8]", error.UnsupportedQwen4Shape },
        .{ "\"partial_rotary_factor\":0.25", "\"partial_rotary_factor\":0.5", error.UnsupportedQwen4Shape },
        .{ "\"rope_theta\":10000000,\"rope_type\"", "\"rope_theta\":500000,\"rope_type\"", error.UnsupportedQwen4Shape },
        .{ "\"indexer_budget\":2048", "\"indexer_budget\":1024", error.UnsupportedQwen4Shape },
        .{ "\"quant_algo\":\"NVFP4\",\"group_size\":16", "\"quant_algo\":\"NVFP4\",\"group_size\":32", error.UnsupportedQwen4Shape },
        .{ "\"weight_scale_encoding\":\"csf\"", "\"weight_scale_encoding\":\"nv\"", error.UnsupportedQwen4Shape },
        .{ "\"quant_method\":\"modelopt\"", "\"quant_method\":\"compressed-tensors\"", error.UnsupportedQwen4Shape },
        .{ "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"", "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"linear_attention\"", error.LayerTypesContradictFullAttentionInterval },
        .{ "\"full_attention_interval\":4", "\"full_attention_interval\":8", error.LayerTypesContradictFullAttentionInterval },
        .{ "\"tie_word_embeddings\":false", "\"tie_word_embeddings\":true", error.UnsupportedQwen4Shape },
        .{ "\"num_key_value_heads\":2", "\"num_key_value_heads\":4", error.UnsupportedQwen4Shape },
    };
    for (cases) |case| {
        const at = std.mem.indexOf(u8, base, case[0]) orelse @panic("the generated config carries every field");
        const text = try std.mem.concat(t.allocator, u8, &.{ base[0..at], case[1], base[at + case[0].len ..] });
        defer t.allocator.free(text);
        try t.expectError(case[2], check(t.allocator, text));
    }
    try t.expectError(error.BadQwen4Config, check(t.allocator, "[]"));
    try t.expectError(error.BadQwen4Config, check(t.allocator, "{\"text_config\":{\"hidden_size\":2560}}"));
}

test "admit: the FP4 checkpoint's config.json is admitted at full depth and at every L0 slice" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const dir = std.c.getenv("TF_QWEN4_CONFIG_DIR") orelse "/data/hf/Qwen3.8-Flash-Next-FP4-Local";
    try admit(t.allocator, std.mem.span(dir), null);
    try admit(t.allocator, std.mem.span(dir), .{});
    for ([_]Slice{ .{ .layers = 1, .experts = 2 }, .{ .layers = 2, .experts = 8 }, .{ .layers = 4, .experts = 8 }, .{ .layers = 6, .experts = 8 }, .{ .layers = 12, .experts = 64 }, .{ .layers = 48, .experts = 512 } }) |slice| {
        try admit(t.allocator, std.mem.span(dir), slice);
    }
    // a slice deeper than the checkpoint is a caller error, not a load error
    try t.expectError(error.BadQwen4Slice, admit(t.allocator, std.mem.span(dir), .{ .layers = 49, .experts = 8 }));
}

test "admit: a folder without config.json keeps the fixed schedule unchecked, as the 27B's does" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try tmp.dir.realPath(t.io, &path)];
    try admit(t.allocator, dir, null);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    try t.expectError(error.BadQwen4Config, admit(t.allocator, dir, null));
}

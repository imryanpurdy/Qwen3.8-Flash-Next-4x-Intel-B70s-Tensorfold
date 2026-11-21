//! The qwen4_exp loader's inventory: every tensor name a slice loads, and the checkpoint's index
//! checked against it (0 missing, 0 unexpected). Slicing drops whole layers and whole experts; the
//! names it drops are counted apart, never as unexpected.
//!
//! The names are the NVFP4/MXFP8 checkpoint's own: a routed expert is five tensors a projection
//! (weight, input_scale, the CSF fixed table, the CSF exceptions, and the block scale-2), an
//! attention or GDN projection is a weight plus a scale, the PLE is 128 shards a head slab pair plus
//! one scale-2, and both towers are prefixed `model.language_model.` / `model.visual.`.
const std = @import("std");
const cfg = @import("qwen4exp_config.zig");
const st = @import("core").safetensors;

pub const prefix = "model.language_model.";

pub const Kind = enum { text, expert, mtp, vision };

pub const Plan = struct {
    gpa: std.mem.Allocator,
    slice: cfg.Slice,
    names: std.ArrayList([]const u8) = .empty,
    kinds: std.ArrayList(Kind) = .empty,
    text: usize = 0,
    expert: usize = 0,
    mtp_names: usize = 0,
    vision: usize = 0,

    pub fn deinit(p: *Plan) void {
        for (p.names.items) |n| p.gpa.free(n);
        p.names.deinit(p.gpa);
        p.kinds.deinit(p.gpa);
    }

    pub fn total(p: *const Plan) usize {
        return p.names.items.len;
    }

    fn add(p: *Plan, comptime fmt: []const u8, args: anytype, kind: Kind) !void {
        const name = try std.fmt.allocPrint(p.gpa, fmt, args);
        errdefer p.gpa.free(name);
        try p.names.append(p.gpa, name);
        try p.kinds.append(p.gpa, kind);
        switch (kind) {
            .text => p.text += 1,
            .expert => p.expert += 1,
            .mtp => p.mtp_names += 1,
            .vision => p.vision += 1,
        }
    }
};

/// Every name the loader reads for `slice`: the text tower's own and the routed experts', plus the
/// MTP head's and the vision tower's, which S1 declares rather than loads (S7 owns MTP; the vision
/// tower is out of text-only scope). Enumerating all four is what makes the index accounting exact.
pub fn plan(gpa: std.mem.Allocator, slice: cfg.Slice) !Plan {
    try slice.validate();
    var p: Plan = .{ .gpa = gpa, .slice = slice };
    errdefer p.deinit();

    try p.add("{s}embed_tokens.weight", .{prefix}, .text);
    try p.add("lm_head.weight", .{}, .text);
    for ([_][]const u8{ "hc_norm", "input_mix_weight_down", "input_mix_weight_up" }) |n|
        try p.add("{s}hyper_connection_mixer.{s}.weight", .{ prefix, n }, .text);

    for (0..slice.layers) |i| {
        for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }) |hc|
            for ([_][]const u8{ "block_inject_weight", "hc_norm", "input_mix_weight_down", "input_mix_weight_up" }) |n|
                try p.add("{s}layers.{d}.{s}.{s}.weight", .{ prefix, i, hc, n }, .text);
        try p.add("{s}layers.{d}.mlp.gate.weight", .{ prefix, i }, .text);
        for ([_][]const u8{ "down_proj", "gate_proj", "up_proj" }) |n|
            for ([_][]const u8{ "weight", "weight_scale" }) |part|
                try p.add("{s}layers.{d}.mlp.shared_expert.{s}.{s}", .{ prefix, i, n, part }, .text);
        try p.add("{s}layers.{d}.mlp.shared_expert_gate.weight", .{ prefix, i }, .text);

        if (cfg.isAttention(i)) {
            for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "o_proj" }) |proj|
                for ([_][]const u8{ "weight", "weight_scale" }) |part|
                    try p.add("{s}layers.{d}.self_attn.{s}.{s}", .{ prefix, i, proj, part }, .text);
            for ([_][]const u8{ "q_norm", "k_norm" }) |n|
                try p.add("{s}layers.{d}.self_attn.{s}.weight", .{ prefix, i, n }, .text);
            try p.add("{s}layers.{d}.self_attn.indexer.index_qk_proj.weight", .{ prefix, i }, .text);
            try p.add("{s}layers.{d}.self_attn.indexer.index_qk_proj.weight_scale", .{ prefix, i }, .text);
            for ([_][]const u8{ "q_layernorm", "k_layernorm" }) |n|
                try p.add("{s}layers.{d}.self_attn.indexer.{s}.weight", .{ prefix, i, n }, .text);
        } else {
            for ([_][]const u8{ "A_log", "dt_bias" }) |n|
                try p.add("{s}layers.{d}.linear_attn.{s}", .{ prefix, i, n }, .text);
            try p.add("{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, i }, .text);
            for ([_][]const u8{ "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z", "out_proj" }) |proj|
                for ([_][]const u8{ "weight", "weight_scale" }) |part|
                    try p.add("{s}layers.{d}.linear_attn.{s}.{s}", .{ prefix, i, proj, part }, .text);
            try p.add("{s}layers.{d}.linear_attn.norm.weight", .{ prefix, i }, .text);
        }

        if (i == cfg.ple_layer) {
            for ([_][]const u8{ "conv1d", "norm_conv", "norm_key", "norm_query", "key_proj", "value_proj" }) |n|
                try p.add("{s}layers.{d}.ple.{s}.weight", .{ prefix, i, n }, .text);
            for ([_][]const u8{ "layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes" }) |n|
                try p.add("{s}layers.{d}.ple.ple_embedding.{s}", .{ prefix, i, n }, .text);
            // the table is 16 head slabs packed into 128 shards of a row a row, each with its scales
            for (0..ple_shards) |s| {
                try p.add("{s}layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ prefix, i, s }, .text);
                try p.add("{s}layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight_scale", .{ prefix, i, s }, .text);
            }
            try p.add("{s}layers.{d}.ple.ple_embedding.ngram_embedding.weight_scale_2", .{ prefix, i }, .text);
        }

        for (0..slice.experts) |e|
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj|
                for ([_][]const u8{ "input_scale", "weight", "weight_scale.nvfp4_csf_fixed", "weight_scale.nvfp4_csf_exceptions", "weight_scale_2" }) |part|
                    try p.add("{s}layers.{d}.mlp.experts.{d}.{s}.{s}", .{ prefix, i, e, proj, part }, .expert);
    }

    // the MTP head: one layer, its own hyper-connections, and 512 stacked experts
    for ([_][]const u8{ "fc_embedding", "fc_hidden", "pre_fc_norm_embedding", "pre_fc_norm_hidden" }) |n|
        try p.add("mtp.{s}.weight", .{n}, .mtp);
    for ([_][]const u8{ "hc_norm", "input_mix_weight_down", "input_mix_weight_up" }) |n|
        try p.add("mtp.hyper_connection_mixer.{s}.weight", .{n}, .mtp);
    for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }) |hc|
        for ([_][]const u8{ "block_inject_weight", "hc_norm", "input_mix_weight_down", "input_mix_weight_up" }) |n|
            try p.add("mtp.layers.0.{s}.{s}.weight", .{ hc, n }, .mtp);
    for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "o_proj" }) |n|
        try p.add("mtp.layers.0.self_attn.{s}.weight", .{n}, .mtp);
    for ([_][]const u8{ "q_norm", "k_norm" }) |n|
        try p.add("mtp.layers.0.self_attn.{s}.weight", .{n}, .mtp);
    try p.add("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", .{}, .mtp);
    for ([_][]const u8{ "q_layernorm", "k_layernorm" }) |n|
        try p.add("mtp.layers.0.self_attn.indexer.{s}.weight", .{n}, .mtp);
    try p.add("mtp.layers.0.mlp.gate.weight", .{}, .mtp);
    for ([_][]const u8{ "down_proj", "gate_proj", "up_proj" }) |n|
        try p.add("mtp.layers.0.mlp.shared_expert.{s}.weight", .{n}, .mtp);
    try p.add("mtp.layers.0.mlp.shared_expert_gate.weight", .{}, .mtp);
    for (0..mtp_experts) |e|
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj|
            for ([_][]const u8{ "weight", "weight_scale", "weight_scale_2" }) |part|
                try p.add("mtp.layers.0.mlp.experts.{d}.{s}.{s}", .{ e, proj, part }, .mtp);

    // the vision tower: text-only scope, declared so the inventory accounts for every index name
    for (0..vision_blocks) |i| {
        for ([_][]const u8{ "attn.proj.bias", "attn.proj.weight", "attn.proj.weight_scale", "attn.qkv.bias", "attn.qkv.weight", "attn.qkv.weight_scale" }) |n|
            try p.add("model.visual.blocks.{d}.{s}", .{ i, n }, .vision);
        for ([_][]const u8{ "linear_fc1", "linear_fc2" }) |fc|
            for ([_][]const u8{ "bias", "weight", "weight_scale", "weight_scale_2" }) |part|
                try p.add("model.visual.blocks.{d}.mlp.{s}.{s}", .{ i, fc, part }, .vision);
        for ([_][]const u8{ "norm1", "norm2" }) |nrm|
            for ([_][]const u8{ "bias", "weight" }) |part|
                try p.add("model.visual.blocks.{d}.{s}.{s}", .{ i, nrm, part }, .vision);
    }
    for ([_][]const u8{ "linear_fc1", "linear_fc2" }) |fc|
        for ([_][]const u8{ "bias", "weight", "weight_scale", "weight_scale_2" }) |part|
            try p.add("model.visual.merger.{s}.{s}", .{ fc, part }, .vision);
    for ([_][]const u8{ "norm.bias", "norm.weight" }) |n|
        try p.add("model.visual.merger.{s}", .{n}, .vision);
    for ([_][]const u8{ "patch_embed.proj.bias", "patch_embed.proj.weight", "pos_embed.weight" }) |n|
        try p.add("model.visual.{s}", .{n}, .vision);
    return p;
}

pub const ple_shards = 128;
pub const mtp_experts = 512;
pub const vision_blocks = 27;

const zero128: [128]u8 = @splat(0);

pub const Report = struct {
    index_names: usize = 0,
    loaded: usize = 0, // text tower + routed experts
    mtp: usize = 0,
    vision: usize = 0,
    sliced: usize = 0, // in the checkpoint, dropped by --layers / --experts
    missing: usize = 0, // in the plan, absent from the index
    unexpected: usize = 0, // in the index, in no bucket
    missing_sample: [4][128]u8 = @splat(zero128),
    missing_len: [4]u8 = .{ 0, 0, 0, 0 },
    unexpected_sample: [4][128]u8 = @splat(zero128),
    unexpected_len: [4]u8 = .{ 0, 0, 0, 0 },

    /// The first `n` names the report kept, copied: the index's own strings die with its parse.
    pub fn missingSample(r: *const Report, i: usize) []const u8 {
        return r.missing_sample[i][0..r.missing_len[i]];
    }

    pub fn unexpectedSample(r: *const Report, i: usize) []const u8 {
        return r.unexpected_sample[i][0..r.unexpected_len[i]];
    }

    fn keep(buf: *[128]u8, len: *u8, name: []const u8) void {
        const n = @min(name.len, buf.len);
        @memcpy(buf[0..n], name[0..n]);
        len.* = @intCast(n);
    }
};

/// `name`'s layer and expert, when it is a text-tower layer tensor.
fn layerExpert(name: []const u8) ?struct { layer: usize, expert: ?usize } {
    if (!std.mem.startsWith(u8, name, prefix ++ "layers.")) return null;
    var i = prefix.len + "layers.".len;
    const start = i;
    while (i < name.len and std.ascii.isDigit(name[i])) i += 1;
    if (i == start or i >= name.len or name[i] != '.') return null;
    const layer = std.fmt.parseInt(usize, name[start..i], 10) catch return null;
    const rest = name[i + 1 ..];
    if (!std.mem.startsWith(u8, rest, "mlp.experts.")) return .{ .layer = layer, .expert = null };
    const es = "mlp.experts.".len;
    var j = es;
    while (j < rest.len and std.ascii.isDigit(rest[j])) j += 1;
    if (j == es) return .{ .layer = layer, .expert = null };
    return .{ .layer = layer, .expert = std.fmt.parseInt(usize, rest[es..j], 10) catch null };
}

/// A name the slice deliberately leaves out: its layer is past the kept depth, or its expert past
/// the kept count.
pub fn slicedOut(name: []const u8, slice: cfg.Slice) bool {
    const le = layerExpert(name) orelse return false;
    if (le.layer >= slice.layers) return true;
    if (le.expert) |e| if (e >= slice.experts) return true;
    return false;
}

/// The checkpoint's `weight_map` against `p`: every plan name seen, every index name classified.
pub fn compare(gpa: std.mem.Allocator, p: *const Plan, index_json: []const u8) !Report {
    const doc = std.json.parseFromSlice(std.json.Value, gpa, index_json, .{}) catch return error.BadIndex;
    defer doc.deinit();
    if (doc.value != .object) return error.BadIndex;
    const wm = doc.value.object.get("weight_map") orelse return error.BadIndex;
    if (wm != .object) return error.BadIndex;

    var want: std.StringHashMapUnmanaged(Kind) = .empty;
    defer want.deinit(gpa);
    try want.ensureTotalCapacity(gpa, @intCast(p.names.items.len));
    for (p.names.items, p.kinds.items) |n, k| want.putAssumeCapacity(n, k);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);
    try seen.ensureTotalCapacity(gpa, @intCast(p.names.items.len));

    var r: Report = .{};
    var it = wm.object.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        r.index_names += 1;
        if (want.get(name)) |k| {
            switch (k) {
                .text, .expert => r.loaded += 1,
                .mtp => r.mtp += 1,
                .vision => r.vision += 1,
            }
            seen.putAssumeCapacity(name, {});
        } else if (slicedOut(name, p.slice)) {
            r.sliced += 1;
        } else {
            r.unexpected += 1;
            if (r.unexpected <= r.unexpected_sample.len) Report.keep(&r.unexpected_sample[r.unexpected - 1], &r.unexpected_len[r.unexpected - 1], name);
        }
    }
    for (p.names.items) |n| if (!seen.contains(n)) {
        r.missing += 1;
        if (r.missing <= r.missing_sample.len) Report.keep(&r.missing_sample[r.missing - 1], &r.missing_len[r.missing - 1], n);
    };
    return r;
}

/// The check admission runs: the checkpoint's index, the plan for `slice`, the accounting.
pub fn verify(gpa: std.mem.Allocator, dir: []const u8, slice: cfg.Slice) !Report {
    const index = try readFile(gpa, dir, "model.safetensors.index.json");
    defer gpa.free(index);
    var p = try plan(gpa, slice);
    defer p.deinit();
    return compare(gpa, &p, index);
}

/// A whole small file (the index) into memory, as the loader's own reader does.
pub fn readFile(gpa: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, name }, 0);
    defer gpa.free(path);
    const fd = std.c.open(path.ptr, .{});
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 0) return error.ReadFailed;
    _ = std.c.lseek(fd, 0, std.c.SEEK.SET);
    const size: usize = @intCast(end);
    const out = try gpa.alloc(u8, size);
    errdefer gpa.free(out);
    var done: usize = 0;
    while (done < size) {
        const n = std.c.pread(fd, out.ptr + done, size - done, @intCast(done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
    return out;
}

/// The header's own spelling of a core dtype ("BF16", "U8", "F8_E4M3").
fn dtypeName(d: st.DType) []const u8 {
    return switch (d) {
        inline else => |tag| comptime blk: {
            const s = @tagName(tag);
            var b: [s.len]u8 = undefined;
            for (s, 0..) |ch, i| b[i] = std.ascii.toUpper(ch);
            const out = b;
            break :blk &out;
        },
    };
}

pub const ShapeCase = struct { name: []const u8, dtype: []const u8, shape: []const usize };

/// The shapes the S1 loader must read, taken from the checkpoint's headers during this session.
pub const shape_cases = [_]ShapeCase{
    .{ .name = "model.language_model.embed_tokens.weight", .dtype = "BF16", .shape = &.{ 248320, 2560 } },
    .{ .name = "lm_head.weight", .dtype = "BF16", .shape = &.{ 248320, 2560 } },
    .{ .name = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", .dtype = "BF16", .shape = &.{ 320, 10240 } },
    .{ .name = "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", .dtype = "BF16", .shape = &.{ 10240, 320 } },
    .{ .name = "model.language_model.hyper_connection_mixer.hc_norm.weight", .dtype = "F32", .shape = &.{10240} },
    .{ .name = "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", .dtype = "BF16", .shape = &.{ 4, 10240 } },
    .{ .name = "model.language_model.layers.0.mlp.gate.weight", .dtype = "BF16", .shape = &.{ 512, 2560 } },
    .{ .name = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 2560, 640 } },
    .{ .name = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight_scale", .dtype = "U8", .shape = &.{ 2560, 20 } },
    .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight", .dtype = "U8", .shape = &.{ 640, 1280 } },
    .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale.nvfp4_csf_fixed", .dtype = "U8", .shape = &.{ 40, 1296 } },
    .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale.nvfp4_csf_exceptions", .dtype = "U32", .shape = &.{1045} },
    .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", .dtype = "F32", .shape = &.{} },
    .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale", .dtype = "F32", .shape = &.{} },
    .{ .name = "model.language_model.layers.0.mlp.experts.0.down_proj.weight", .dtype = "U8", .shape = &.{ 2560, 320 } },
    .{ .name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", .dtype = "F8_E4M3", .shape = &.{ 10240, 2560 } },
    .{ .name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale", .dtype = "U8", .shape = &.{ 10240, 80 } },
    .{ .name = "model.language_model.layers.0.linear_attn.conv1d.weight", .dtype = "BF16", .shape = &.{ 10240, 1, 4 } },
    .{ .name = "model.language_model.layers.0.linear_attn.out_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 2560, 6144 } },
    .{ .name = "model.language_model.layers.0.linear_attn.A_log", .dtype = "BF16", .shape = &.{48} },
    .{ .name = "model.language_model.layers.3.self_attn.q_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 12288, 2560 } },
    .{ .name = "model.language_model.layers.3.self_attn.q_proj.weight_scale", .dtype = "U8", .shape = &.{ 12288, 80 } },
    .{ .name = "model.language_model.layers.3.self_attn.q_norm.weight", .dtype = "BF16", .shape = &.{256} },
    .{ .name = "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 640, 2560 } },
    .{ .name = "model.language_model.layers.1.ple.conv1d.weight", .dtype = "BF16", .shape = &.{ 10240, 1, 4 } },
    .{ .name = "model.language_model.layers.1.ple.key_proj.weight", .dtype = "BF16", .shape = &.{ 10240, 2560 } },
    .{ .name = "model.language_model.layers.1.ple.value_proj.weight", .dtype = "BF16", .shape = &.{ 2560, 2560 } },
    .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", .dtype = "I64", .shape = &.{16} },
    .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", .dtype = "I64", .shape = &.{16} },
    .{ .name = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers", .dtype = "I64", .shape = &.{3} },
    .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", .dtype = "U8", .shape = &.{ 2500012, 80 } },
    .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 2500012, 10 } },
    .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2", .dtype = "F32", .shape = &.{1} },
    .{ .name = "mtp.fc_embedding.weight", .dtype = "BF16", .shape = &.{ 2560, 2560 } },
    .{ .name = "mtp.layers.0.mlp.experts.0.gate_proj.weight", .dtype = "U8", .shape = &.{ 640, 1280 } },
    .{ .name = "mtp.layers.0.mlp.shared_expert.down_proj.weight", .dtype = "BF16", .shape = &.{ 2560, 640 } },
    .{ .name = "model.visual.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 1152, 3, 2, 16, 16 } },
    .{ .name = "model.visual.blocks.0.attn.qkv.weight", .dtype = "F8_E4M3", .shape = &.{ 3456, 1152 } },
};

pub const Shapes = struct { checked: usize = 0, failed: usize = 0, first_bad: []const u8 = "" };

/// Every `shape_cases` entry against the shard header that holds it: dtype and shape, as the loader
/// will read them.
pub fn checkShapes(gpa: std.mem.Allocator, dir: []const u8, index_json: []const u8) !Shapes {
    const doc = std.json.parseFromSlice(std.json.Value, gpa, index_json, .{}) catch return error.BadIndex;
    defer doc.deinit();
    const wm = doc.value.object.get("weight_map") orelse return error.BadIndex;
    if (wm != .object) return error.BadIndex;
    var r: Shapes = .{};
    for (shape_cases) |case| {
        const shard_v = wm.object.get(case.name) orelse {
            r.failed += 1;
            if (r.first_bad.len == 0) r.first_bad = case.name;
            continue;
        };
        if (shard_v != .string) return error.BadIndex;
        const got = shardEntry(gpa, dir, shard_v.string, case.name) catch {
            r.failed += 1;
            if (r.first_bad.len == 0) r.first_bad = case.name;
            continue;
        };
        r.checked += 1;
        if (!std.mem.eql(u8, got.dtype, case.dtype) or got.rank != case.shape.len) {
            r.failed += 1;
            if (r.first_bad.len == 0) r.first_bad = case.name;
            continue;
        }
        for (case.shape, 0..) |want, i| if (got.shape[i] != want) {
            r.failed += 1;
            if (r.first_bad.len == 0) r.first_bad = case.name;
            break;
        };
    }
    return r;
}

const Entry = struct { dtype: []const u8, rank: usize, shape: [5]usize };

fn shardEntry(gpa: std.mem.Allocator, dir: []const u8, shard: []const u8, name: []const u8) !Entry {
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, shard }, 0);
    defer gpa.free(path);
    const fd = std.c.open(path.ptr, .{});
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 8) return error.BadSafetensors;
    var n8: [8]u8 = undefined;
    if (std.c.pread(fd, &n8, 8, 0) != 8) return error.ReadFailed;
    const size: u64 = @intCast(end);
    const hlen = try st.headerSize(std.mem.readInt(u64, &n8, .little), size);
    const hdr = try gpa.alloc(u8, hlen);
    defer gpa.free(hdr);
    var done: usize = 0;
    while (done < hlen) {
        const n = std.c.pread(fd, hdr.ptr + done, hlen - done, @intCast(8 + done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const data_len = std.math.cast(usize, size - 8 - hlen) orelse return error.BadSafetensors;
    const header = try st.parseHeaderOptions(arena.allocator(), hdr, data_len, .{ .unsupported = .omit });
    const e = header.get(name) orelse return error.MissingTensor;
    var out: Entry = .{ .dtype = dtypeName(e.dtype), .rank = e.rank, .shape = @splat(1) };
    for (e.shape[0..e.rank], out.shape[0..e.rank]) |d, *s| s.* = d;
    return out;
}

const t = std.testing;

/// An index.json whose weight_map is exactly `names`, all in one shard.
fn syntheticIndex(gpa: std.mem.Allocator, names: []const []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"metadata\":{\"total_size\":0},\"weight_map\":{");
    for (names, 0..) |n, i| {
        if (i > 0) try out.appendSlice(gpa, ",");
        const part = try std.fmt.allocPrint(gpa, "\"{s}\":\"model.safetensors\"", .{n});
        defer gpa.free(part);
        try out.appendSlice(gpa, part);
    }
    try out.appendSlice(gpa, "}}");
    return out.toOwnedSlice(gpa);
}

test "inventory: the full plan is 370,351 text, 368,640 expert, 4,637 MTP and 499 vision names" {
    var p = try plan(t.allocator, .{});
    defer p.deinit();
    try t.expectEqual(@as(usize, 1_711), p.text); // 5 top + 48*30 + 266 PLE
    try t.expectEqual(@as(usize, 368_640), p.expert); // 48 layers * 512 experts * 15
    try t.expectEqual(@as(usize, 4_637), p.mtp_names); // 29 own + 512 * 9
    try t.expectEqual(@as(usize, 499), p.vision); // 27 * 18 + 10 + 3
    try t.expectEqual(@as(usize, 375_487), p.total());

    var two = try plan(t.allocator, .{ .layers = 2, .experts = 8 });
    defer two.deinit();
    try t.expectEqual(@as(usize, 331), two.text); // 5 top + 2*30 + 266 PLE
    try t.expectEqual(@as(usize, 240), two.expert); // 2 layers * 8 experts * 15
    try t.expectEqual(@as(usize, 5_707), two.total());
    var one = try plan(t.allocator, .{ .layers = 1, .experts = 2 });
    defer one.deinit();
    try t.expectEqual(@as(usize, 35), one.text); // no PLE block in a one-layer slice
    try t.expectEqual(@as(usize, 30), one.expert);
    try t.expectEqual(@as(usize, 5_201), one.total());
}

test "inventory: a synthetic index of the plan's own names matches with nothing missing or unexpected" {
    for ([_]cfg.Slice{ .{}, .{ .layers = 2, .experts = 8 }, .{ .layers = 4, .experts = 2 } }) |slice| {
        var p = try plan(t.allocator, slice);
        defer p.deinit();
        const index = try syntheticIndex(t.allocator, p.names.items);
        defer t.allocator.free(index);
        const r = try compare(t.allocator, &p, index);
        try t.expectEqual(p.total(), r.index_names);
        try t.expectEqual(p.text + p.expert, r.loaded);
        try t.expectEqual(p.mtp_names, r.mtp);
        try t.expectEqual(p.vision, r.vision);
        try t.expectEqual(@as(usize, 0), r.missing);
        try t.expectEqual(@as(usize, 0), r.unexpected);
        try t.expectEqual(@as(usize, 0), r.sliced);
    }
}

test "inventory: a sliced index drops whole layers and experts, and an alien name is unexpected" {
    var p = try plan(t.allocator, .{});
    defer p.deinit();
    const index = try syntheticIndex(t.allocator, p.names.items);
    defer t.allocator.free(index);
    const r = try compare(t.allocator, &p, index);
    try t.expectEqual(@as(usize, 0), r.unexpected);

    // the same checkpoint against a 2-layer, 8-expert slice: everything else is sliced out
    var small = try plan(t.allocator, .{ .layers = 2, .experts = 8 });
    defer small.deinit();
    const rs = try compare(t.allocator, &small, index);
    try t.expectEqual(p.total(), rs.index_names);
    try t.expectEqual(small.text + small.expert, rs.loaded);
    try t.expectEqual(p.total() - small.total(), rs.sliced);
    try t.expectEqual(@as(usize, 0), rs.missing);
    try t.expectEqual(@as(usize, 0), rs.unexpected);
    try t.expect(slicedOut("model.language_model.layers.47.mlp.experts.511.gate_proj.weight", small.slice));
    try t.expect(!slicedOut("model.language_model.layers.1.mlp.experts.7.gate_proj.weight", small.slice));
    try t.expect(!slicedOut("lm_head.weight", small.slice));
    try t.expect(!slicedOut("model.visual.blocks.3.attn.qkv.weight", small.slice));

    // an unknown name is reported, not silently dropped
    const alien = try std.mem.concat(t.allocator, u8, &.{ index[0 .. index.len - 2], ",\"layers.0.bogus\":\"model.safetensors\"}}" });
    defer t.allocator.free(alien);
    const ra = try compare(t.allocator, &small, alien);
    try t.expectEqual(@as(usize, 1), ra.unexpected);
    try t.expectEqualStrings("layers.0.bogus", ra.unexpectedSample(0));
}

test "inventory: the checkpoint's index accounts for every name, full depth and sliced" {
    const dir = std.mem.span(std.c.getenv("TF_QWEN4_DIR") orelse "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    const index = readFile(t.allocator, dir, "model.safetensors.index.json") catch return error.SkipZigTest;
    defer t.allocator.free(index);

    var p = try plan(t.allocator, .{});
    defer p.deinit();
    const r = try compare(t.allocator, &p, index);
    std.debug.print("\nfull: {d} index names, {d} loaded, {d} MTP, {d} vision, {d} sliced, {d} missing, {d} unexpected\n", .{ r.index_names, r.loaded, r.mtp, r.vision, r.sliced, r.missing, r.unexpected });
    try t.expectEqual(@as(usize, 375_487), r.index_names);
    try t.expectEqual(@as(usize, 370_351), r.loaded);
    try t.expectEqual(@as(usize, 4_637), r.mtp);
    try t.expectEqual(@as(usize, 499), r.vision);
    try t.expectEqual(@as(usize, 0), r.missing);
    try t.expectEqual(@as(usize, 0), r.unexpected);
    try t.expectEqual(@as(usize, 0), r.sliced);

    for ([_]cfg.Slice{ .{ .layers = 1, .experts = 2 }, .{ .layers = 2, .experts = 8 }, .{ .layers = 4, .experts = 8 }, .{ .layers = 12, .experts = 64 } }) |slice| {
        var s = try plan(t.allocator, slice);
        defer s.deinit();
        const rs = try compare(t.allocator, &s, index);
        std.debug.print("slice {d}/{d}: {d} loaded, {d} sliced, {d} missing, {d} unexpected\n", .{ slice.layers, slice.experts, rs.loaded, rs.sliced, rs.missing, rs.unexpected });
        try t.expectEqual(@as(usize, 375_487), rs.index_names);
        try t.expectEqual(s.text + s.expert, rs.loaded);
        try t.expectEqual(@as(usize, 0), rs.missing);
        try t.expectEqual(@as(usize, 0), rs.unexpected);
        try t.expectEqual(@as(usize, 375_487 - rs.loaded - rs.mtp - rs.vision), rs.sliced);
    }
}

test "inventory: the representative tensors' headers are the shapes the loader expects" {
    const dir = std.mem.span(std.c.getenv("TF_QWEN4_DIR") orelse "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    const index = readFile(t.allocator, dir, "model.safetensors.index.json") catch return error.SkipZigTest;
    defer t.allocator.free(index);
    const r = try checkShapes(t.allocator, dir, index);
    std.debug.print("headers: {d} checked, {d} failed\n", .{ r.checked, r.failed });
    try t.expectEqual(shape_cases.len, r.checked);
    try t.expectEqual(@as(usize, 0), r.failed);
}

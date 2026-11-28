//! qwen4_exp's L0 host tests (design §6): config gate and admission on the real config.json, the
//! n-gram ids, PLE spans/read, the loader inventory, HC math and the TP allreduce — all without a
//! device. Each module carries its own tests; this root pulls them in and adds admission.
const std = @import("std");
const cfg = @import("qwen4exp_config.zig");
const inv = @import("qwen4exp_inventory.zig");
const fixture = @import("qwen4exp_fixture.zig");
const family = @import("qwen4exp_family.zig");

test {
    _ = @import("qwen4exp_config.zig");
    _ = @import("qwen4exp_inventory.zig");
    _ = @import("qwen4exp_ngram.zig");
    _ = @import("qwen4exp_ple.zig");
    _ = @import("qwen4exp_hc.zig");
    _ = @import("qwen4exp_tp.zig");
    _ = @import("qwen4exp_fixture.zig");
    _ = @import("qwen4exp_family.zig");
    _ = @import("qwen4exp_copy.zig"); // fn-copyfix: the harness's copy lookup and chat form
    _ = @import("qwen4exp_absorb.zig");
    _ = @import("qwen4exp_pcut.zig"); // fn-pcut: Q4_PF_ROWS / Q4_RS_SUB layouts
}

const t = std.testing;

fn readWhole(gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    const z = try std.fmt.allocPrintSentinel(gpa, "{s}", .{path}, 0);
    defer gpa.free(z);
    const fd = std.c.open(z.ptr, .{});
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end <= 0 or end > 16 << 20) return error.BadQwenConfig;
    const buf = try gpa.alloc(u8, @intCast(end));
    errdefer gpa.free(buf);
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
    return buf;
}

test "admission: the FP4 checkpoint's config.json passes whole and sliced, and a wrong shape is refused" {
    const dir = std.mem.span(std.c.getenv("TF_QWEN4_DIR") orelse "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    const path = try std.fmt.allocPrint(t.allocator, "{s}/config.json", .{dir});
    defer t.allocator.free(path);
    const json = readWhole(t.allocator, path) catch return error.SkipZigTest;
    defer t.allocator.free(json);

    try cfg.check(t.allocator, json);
    for ([_]cfg.Slice{ .{}, .{ .layers = 1, .experts = 1 }, .{ .layers = 2, .experts = 8 }, .{ .layers = 6, .experts = 8 }, .{ .layers = 12, .experts = 64 } }) |s| {
        try cfg.checkSliced(t.allocator, json, s);
    }
    try cfg.admit(t.allocator, dir, null);
    try cfg.admit(t.allocator, dir, .{ .layers = 4, .experts = 8 });

    // a tampered geometry is refused by name, on a config the gate otherwise accepts
    const base = try cfg.configText(t.allocator, .{});
    defer t.allocator.free(base);
    const wrong = try std.mem.replaceOwned(u8, t.allocator, base, "\"hidden_size\":2560", "\"hidden_size\":5120");
    defer t.allocator.free(wrong);
    try t.expectError(error.UnsupportedQwen4Shape, cfg.check(t.allocator, wrong));
    // a slice deeper than the checkpoint is a caller error, not a load error
    try t.expectError(error.BadQwen4Slice, cfg.admit(t.allocator, dir, .{ .layers = 49 }));
}

test "admission: the family gate names qwen4_exp_text and its NVFP4/MXFP8 format" {
    try t.expect(family.accepts(cfg.model_type));
    try t.expectEqualStrings("nvfp4-mxfp8-modelopt", family.formats[0]);
    const d = try fixture.describe(t.allocator, .{ .layers = 2, .experts = 8 });
    defer t.allocator.free(d);
    try t.expect(std.mem.indexOf(u8, d, "331 text + 240 expert tensors") != null);
}

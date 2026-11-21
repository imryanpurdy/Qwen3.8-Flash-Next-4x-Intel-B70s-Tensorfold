//! qwen4_exp's PLE n-gram table on the XPU host: the row layout of the three stored formats, the
//! two spans a row occupies, and the positional read into 160 bf16 values. The table itself is a
//! side file (not a shard): one head's row is 160 values, 16 rows a token.
//!
//! NVFP4's spans are here (geometry only); its decode belongs to the CSF/NVFP4 session's loader, so
//! `read` refuses that layout rather than carrying a second copy of the dequantiser.
const std = @import("std");
const core = @import("core");
const cfg = @import("qwen4exp_config.zig");

pub const row_values = cfg.ple_row_values; // 160 = ple_embed_dim 2560 / 16 heads

pub const Layout = enum {
    bf16, // the .pt source: 160 bf16 = 320 B
    int8_rowscale, // the proven artifact: 160 int8 + one fp32 row scale = 164 B
    nvfp4, // 160 fp4 = 80 B + 10 e4m3 block scales = 90 B
};

pub fn rowBytes(l: Layout) usize {
    return switch (l) {
        .bf16 => 320,
        .int8_rowscale => 164,
        .nvfp4 => 90,
    };
}

/// A row's bytes in the file: its codes, then its scales (empty for bf16).
pub const Span = struct { at: u64, len: u64 };

/// `base` is the file offset of row 0: 0 for a raw table, else the safetensors data offset.
pub fn spans(l: Layout, base: u64, row: usize) [2]Span {
    const r: u64 = @intCast(row);
    return switch (l) {
        .bf16 => .{ .{ .at = base + r * 320, .len = 320 }, .{ .at = 0, .len = 0 } },
        .int8_rowscale => .{ .{ .at = base + r * 164, .len = 160 }, .{ .at = base + r * 164 + 160, .len = 4 } },
        .nvfp4 => .{ .{ .at = base + r * 90, .len = 80 }, .{ .at = base + r * 90 + 80, .len = 10 } },
    };
}

/// The row count a file of `bytes` holds at `base`.
pub fn rowsIn(l: Layout, base: u64, bytes: u64) usize {
    if (bytes <= base) return 0;
    return @intCast((bytes - base) / rowBytes(l));
}

pub const Reader = struct {
    fd: c_int,
    layout: Layout,
    rows: usize,
    base: u64,

    /// `path` opened for positional reads; `base` 0 unless the table is a safetensors tensor.
    pub fn open(gpa: std.mem.Allocator, path: []const u8, layout: Layout, base: u64) !Reader {
        const z = try std.fmt.allocPrintSentinel(gpa, "{s}", .{path}, 0);
        defer gpa.free(z);
        const fd = std.c.open(z.ptr, .{});
        if (fd < 0) return error.OpenFailed;
        errdefer _ = std.c.close(fd);
        const end = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (end < 0) return error.ReadFailed;
        return .{ .fd = fd, .layout = layout, .rows = rowsIn(layout, base, @intCast(end)), .base = base };
    }

    pub fn close(r: Reader) void {
        _ = std.c.close(r.fd);
    }

    /// `row` into `out` (160 bf16 values). bf16 copies; int8 multiplies by the row's fp32 scale.
    pub fn read(r: Reader, gpa: std.mem.Allocator, row: usize, out: []u16) !void {
        if (row >= r.rows or out.len != row_values) return error.BadPleRow;
        const at = spans(r.layout, r.base, row);
        switch (r.layout) {
            .bf16 => {
                try readExact(r.fd, std.mem.sliceAsBytes(out), at[0].at);
            },
            .int8_rowscale => {
                var buf: [164]u8 = undefined;
                try readExact(r.fd, &buf, at[0].at);
                const scale: f32 = @bitCast(std.mem.readInt(u32, buf[160..164], .little));
                for (out, 0..) |*o, i| {
                    const q: f32 = @floatFromInt(@as(i8, @bitCast(buf[i])));
                    o.* = core.bf16_round.bits(q * scale);
                }
            },
            .nvfp4 => return error.Nvfp4DecodeNotInS1, // the CSF/NVFP4 session's loader owns this decode
        }
        _ = gpa;
    }
};

fn readExact(fd: c_int, buf: []u8, at: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(at + done));
        if (n <= 0) return error.PleShortRead;
        done += @intCast(n);
    }
}

/// A safetensors file's data offset and one tensor's entry, read without mapping the file.
pub fn tensorEntry(gpa: std.mem.Allocator, path: []const u8, name: []const u8) !struct { base: u64, begin: u64, dtype: core.safetensors.DType, rank: usize, shape: [5]usize, bytes: u64 } {
    const z = try std.fmt.allocPrintSentinel(gpa, "{s}", .{path}, 0);
    defer gpa.free(z);
    const fd = std.c.open(z.ptr, .{});
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 8) return error.BadSafetensors;
    var n8: [8]u8 = undefined;
    if (std.c.pread(fd, &n8, 8, 0) != 8) return error.ReadFailed;
    const size: u64 = @intCast(end);
    const hlen = try core.safetensors.headerSize(std.mem.readInt(u64, &n8, .little), size);
    const hdr = try gpa.alloc(u8, hlen);
    defer gpa.free(hdr);
    try readExact(fd, hdr, 8);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const data_len = std.math.cast(usize, size - 8 - hlen) orelse return error.BadSafetensors;
    const header = try core.safetensors.parseHeaderOptions(arena.allocator(), hdr, data_len, .{ .unsupported = .omit });
    const e = header.get(name) orelse return error.MissingTensor;
    return .{ .base = 8 + hlen, .begin = @intCast(e.begin), .dtype = e.dtype, .rank = @intCast(e.rank), .shape = e.shape, .bytes = @intCast(e.end - e.begin) };
}

const t = std.testing;

/// A row's 160 values as bf16 bits, from a deterministic little sequence.
fn rowBits(row: usize) [row_values]u16 {
    var out: [row_values]u16 = undefined;
    for (&out, 0..) |*o, i| o.* = @intCast((row * 160 + i) & 0x7FFF);
    return out;
}

fn writeTmp(tmp: *std.testing.TmpDir, name: []const u8, data: []const u8) ![]u8 {
    try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = data });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try tmp.dir.realPath(t.io, &path)];
    return std.fmt.allocPrint(t.allocator, "{s}/{s}", .{ dir, name });
}

test "PLE geometry: 16 heads x 160 values, 320,001,536 rows, 164 B an INT8 row" {
    const rows = try @import("qwen4exp_ngram.zig").rows();
    try t.expectEqual(@as(usize, 320001536), rows);
    try t.expectEqual(@as(usize, 160), row_values);
    try t.expectEqual(@as(usize, 320), rowBytes(.bf16));
    try t.expectEqual(@as(usize, 164), rowBytes(.int8_rowscale));
    try t.expectEqual(@as(usize, 90), rowBytes(.nvfp4));
    try t.expectEqual(@as(u64, 52480251904), @as(u64, rows) * 164);
    // a 262,144-token prompt touches at most 4.19M distinct rows of the 320M-row table
    try t.expect(rows > 262144 * 16);
}

test "PLE spans: each layout's two spans are a row's codes and its scales" {
    const a = spans(.bf16, 0, 2);
    try t.expectEqualSlices(Span, &.{ .{ .at = 640, .len = 320 }, .{ .at = 0, .len = 0 } }, &a);
    const b = spans(.int8_rowscale, 7, 3);
    try t.expectEqualSlices(Span, &.{ .{ .at = 7 + 3 * 164, .len = 160 }, .{ .at = 7 + 3 * 164 + 160, .len = 4 } }, &b);
    const c = spans(.nvfp4, 11, 5);
    try t.expectEqualSlices(Span, &.{ .{ .at = 11 + 5 * 90, .len = 80 }, .{ .at = 11 + 5 * 90 + 80, .len = 10 } }, &c);
    try t.expectEqual(@as(usize, 4), rowsIn(.bf16, 0, 4 * 320 + 100));
    try t.expectEqual(@as(usize, 0), rowsIn(.bf16, 8, 8));
}

test "PLE read: a bf16 fixture's rows come back bit-exact, every row, in order" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var data: [6 * 320]u8 = undefined;
    for (0..6) |row| {
        const bits = rowBits(row);
        @memcpy(data[row * 320 ..][0..320], std.mem.sliceAsBytes(&bits));
    }
    const file = try writeTmp(&tmp, "table.bin", &data);
    defer t.allocator.free(file);
    const r = try Reader.open(t.allocator, file, .bf16, 0);
    defer r.close();
    try t.expectEqual(@as(usize, 6), r.rows);
    var out: [row_values]u16 = undefined;
    for (0..6) |row| {
        try r.read(t.allocator, row, &out);
        const want = rowBits(row);
        try t.expectEqualSlices(u16, &want, &out);
    }
    try t.expectError(error.BadPleRow, r.read(t.allocator, 6, &out));
    try t.expectError(error.BadPleRow, r.read(t.allocator, 0, out[0..159]));
}

test "PLE read: an INT8 row dequantises as q * row scale, and NVFP4 is the other session's" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var data: [4 * 164]u8 = undefined;
    const scales = [4]f32{ 0.5, -1.25, 0.0, 2.0 };
    for (0..4) |row| {
        for (0..160) |i| data[row * 164 + i] = @bitCast(@as(i8, @intCast(@mod(@as(i32, @intCast(row * 37 + i)), 61) - 30)));
        std.mem.writeInt(u32, data[row * 164 + 160 ..][0..4], @bitCast(scales[row]), .little);
    }
    const file = try writeTmp(&tmp, "int8.bin", &data);
    defer t.allocator.free(file);
    const r = try Reader.open(t.allocator, file, .int8_rowscale, 0);
    defer r.close();
    try t.expectEqual(@as(usize, 4), r.rows);
    var out: [row_values]u16 = undefined;
    for (0..4) |row| {
        try r.read(t.allocator, row, &out);
        for (out, 0..) |got, i| {
            const q: f32 = @floatFromInt(@as(i8, @bitCast(data[row * 164 + i])));
            try t.expectEqual(core.bf16_round.bits(q * scales[row]), got);
        }
    }
    const n = try Reader.open(t.allocator, file, .nvfp4, 0);
    defer n.close();
    try t.expectError(error.Nvfp4DecodeNotInS1, n.read(t.allocator, 0, &out));
}

test "PLE: the proven INT8 artifact is 320,001,536 rows of 164 B, its n-gram tensors agree" {
    const path = std.mem.span(std.c.getenv("TF_QWEN4_PLE") orelse "/data/int8-ple/ple_ngram_int8_rowscale.safetensors");
    const e = tensorEntry(t.allocator, path, "table") catch return error.SkipZigTest;
    try t.expectEqual(core.safetensors.DType.u8, e.dtype);
    try t.expectEqual(@as(usize, 2), e.rank);
    try t.expectEqual(@as(usize, 320001536), e.shape[0]);
    try t.expectEqual(@as(usize, 164), e.shape[1]);
    try t.expectEqual(@as(u64, 52480251904), e.bytes);
    try t.expectEqual(@as(usize, 320001536), rowsIn(.int8_rowscale, e.base, e.base + e.bytes));

    const p = try @import("qwen4exp_ngram.zig").init(t.allocator);
    defer p.deinit();
    const off = try tensorEntry(t.allocator, path, "ngram_heads_offsets");
    const sz = try tensorEntry(t.allocator, path, "ngram_heads_vocab_sizes");
    try t.expectEqual(@as(u64, 128), off.bytes);
    try t.expectEqual(@as(u64, 128), sz.bytes);

    var got: [16]i64 = undefined;
    try readAt(path, e.base + off.begin, std.mem.sliceAsBytes(&got));
    for (got, p.offsets) |g, w| try t.expectEqual(@as(i64, @intCast(w)), g);
    try readAt(path, e.base + sz.begin, std.mem.sliceAsBytes(&got));
    for (got, p.sizes) |g, w| try t.expectEqual(@as(i64, @intCast(w)), g);
}

fn readAt(path: []const u8, at: u64, buf: []u8) !void {
    const z = try std.fmt.allocPrintSentinel(t.allocator, "{s}", .{path}, 0);
    defer t.allocator.free(z);
    const fd = std.c.open(z.ptr, .{});
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    try readExact(fd, buf, at);
}


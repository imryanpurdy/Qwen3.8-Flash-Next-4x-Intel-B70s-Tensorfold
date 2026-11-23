//! Rungs 1 and 2 of the S0 ladder (§5): the CSF scale decode checked byte-for-byte
//! against the Python reference, and the §1.2 tile packer's round-trip.
//!
//! The fixture (the file FN_TILE_FIXTURE names; it is model data, kept out of the repository) is written by
//! `tools/fn-moe-s0/csf_decode.py` from the real
//! checkpoint: 2 layers (0, 47) x 3 experts (0, 1, 2) x 3 matrices, with each matrix's
//! two CSF streams, its decoded E4M3 scale plane (the reference output) and, when the
//! full fixture is selected, its stored FP4 codes.

const std = @import("std");
const tile = @import("nvfp4_tile.zig");
const csf = @import("csf");

const gpa = std.testing.allocator;
const magic = "FNS0R1\x00\x00";

const Record = struct {
    layer: u32,
    expert: u32,
    matrix: u8,
    rows: usize,
    cols: usize,
    fixed: []const u8,
    exceptions: []const u8,
    codes: []const u8,
    decoded: []const u8,
};

fn parseFixture(bytes: []const u8) ![]Record {
    if (bytes.len < 12 or !std.mem.eql(u8, bytes[0..8], magic)) return error.BadFixture;
    const count = std.mem.readInt(u32, bytes[8..12], .little);
    const records = try gpa.alloc(Record, count);
    errdefer gpa.free(records);
    var off: usize = 12;
    for (records) |*rec| {
        if (off + 29 > bytes.len) return error.BadFixture;
        rec.layer = std.mem.readInt(u32, bytes[off..][0..4], .little);
        rec.expert = std.mem.readInt(u32, bytes[off + 4 ..][0..4], .little);
        rec.matrix = bytes[off + 8];
        rec.rows = std.mem.readInt(u32, bytes[off + 9 ..][0..4], .little);
        rec.cols = std.mem.readInt(u32, bytes[off + 13 ..][0..4], .little);
        const nfixed = std.mem.readInt(u32, bytes[off + 17 ..][0..4], .little);
        const nexc = std.mem.readInt(u32, bytes[off + 21 ..][0..4], .little);
        const ncodes = std.mem.readInt(u32, bytes[off + 25 ..][0..4], .little);
        off += 29;
        const need = nfixed + 4 * nexc + ncodes + rec.rows * rec.cols;
        if (off + need > bytes.len) return error.BadFixture;
        rec.fixed = bytes[off..][0..nfixed];
        off += nfixed;
        rec.exceptions = bytes[off..][0 .. 4 * nexc];
        off += 4 * nexc;
        rec.codes = bytes[off..][0..ncodes];
        off += ncodes;
        rec.decoded = bytes[off..][0 .. rec.rows * rec.cols];
        off += rec.rows * rec.cols;
    }
    return records;
}

fn decode(rec: Record, scales: []u8) !void {
    const plane = try csf.Plane.init(rec.rows, rec.cols, rec.fixed, rec.exceptions);
    try plane.decode(scales, 0, rec.rows, 0, rec.cols);
}

/// The 18 checkpoint matrices the rung tests compare (model data, kept out of the repository): the file named by
/// FN_TILE_FIXTURE, or the tests skip.
fn fixtureBytes() ![]const u8 {
    const path = std.c.getenv("FN_TILE_FIXTURE") orelse return error.SkipZigTest;
    const fd = std.c.open(path, .{});
    if (fd < 0) return error.FixtureMissing;
    defer _ = std.c.close(fd);
    var out: std.ArrayList(u8) = .empty;
    var buf: [1 << 16]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &buf, buf.len);
        if (n < 0) return error.FixtureRead;
        if (n == 0) break;
        try out.appendSlice(std.heap.page_allocator, buf[0..@intCast(n)]);
    }
    return out.items;
}

fn differing(a: []const u8, b: []const u8) usize {
    var count: usize = 0;
    for (a, b) |x, y| if (x != y) {
        count += 1;
    };
    return count;
}

test "rung 1: CSF decode matches the Python reference on 18 checkpoint matrices" {
    const records = try parseFixture(try fixtureBytes());
    defer gpa.free(records);

    var compared: usize = 0;
    var differing_values: usize = 0;
    var exceptions: usize = 0;
    var exceptions_mismatched: usize = 0;
    var exceptions_out_of_order: usize = 0;
    var max_base: u8 = 0;
    var matrices: usize = 0;

    for (records) |rec| {
        const scales = try gpa.alloc(u8, rec.rows * rec.cols);
        defer gpa.free(scales);
        try decode(rec, scales);
        compared += scales.len;
        differing_values += differing(scales, rec.decoded);
        matrices += 1;

        const stride = 16 + 8 * rec.cols;
        for (0..rec.rows) |row| {
            const base = rec.fixed[row / 16 * stride + row % 16];
            max_base = @max(max_base, base);
        }

        var previous: ?u32 = null;
        var i: usize = 0;
        while (i < rec.exceptions.len) : (i += 4) {
            const entry = std.mem.readInt(u32, rec.exceptions[i..][0..4], .little);
            const position = entry & 0xffffff;
            const value: u8 = @intCast(entry >> 24);
            exceptions += 1;
            if (previous) |p| if (position <= p) {
                exceptions_out_of_order += 1;
            };
            previous = position;
            if (scales[position] != value) exceptions_mismatched += 1;
        }
    }

    std.debug.print(
        "rung1: {d} matrices, {d} values compared, {d} differing, {d} exceptions " ++
            "({d} mismatched, {d} out of order), max base {d}\n",
        .{ matrices, compared, differing_values, exceptions, exceptions_mismatched,
           exceptions_out_of_order, max_base },
    );
    try std.testing.expectEqual(@as(usize, 18), matrices);
    try std.testing.expectEqual(@as(usize, 0), differing_values);
    try std.testing.expectEqual(@as(usize, 0), exceptions_mismatched);
    try std.testing.expectEqual(@as(usize, 0), exceptions_out_of_order);
    try std.testing.expect(max_base <= 240);
}

/// Deterministic code bytes per matrix: the packer only permutes them, so a fixed
/// pattern proves the shuffle on a build that does not carry 14.7 MB of checkpoint codes.
fn syntheticCodes(codes: []u8, rec: Record) void {
    var prng = std.Random.DefaultPrng.init(@as(u64, rec.layer) * 100_003 +
        @as(u64, rec.expert) * 101 + rec.matrix);
    prng.random().bytes(codes);
}

test "rung 2: pack and unpack are bit-identical to the rung-1 scale plane" {
    const records = try parseFixture(try fixtureBytes());
    defer gpa.free(records);

    var matrices: usize = 0;
    var scale_values: usize = 0;
    var code_bytes: usize = 0;
    var differing_scales: usize = 0;
    var differing_codes: usize = 0;
    var absolute_rows: usize = 0;
    var total_rows: usize = 0;
    var packed_bytes: usize = 0;

    for (records) |rec| {
        const k = rec.cols * 16;
        const scales = try gpa.alloc(u8, rec.rows * rec.cols);
        defer gpa.free(scales);
        try decode(rec, scales);

        const codes = try gpa.alloc(u8, rec.rows * (k / 2));
        defer gpa.free(codes);
        syntheticCodes(codes, rec);

        var tiles = try tile.pack(gpa, scales, codes, rec.rows, k);
        defer tiles.deinit(gpa);

        // The §1.2 byte assertion: 272 B per block plus the base plane.
        try std.testing.expectEqual(tile.bytes_per_block * (rec.rows / 16) * (k / 32) + rec.rows,
            tiles.packedBytes());
        try std.testing.expectEqual(tile.tileBytes(rec.rows, k), tiles.packedBytes());
        packed_bytes += tiles.packedBytes();

        const back_scales = try gpa.alloc(u8, rec.rows * rec.cols);
        defer gpa.free(back_scales);
        const back_codes = try gpa.alloc(u8, rec.rows * (k / 2));
        defer gpa.free(back_codes);
        try tile.unpack(tiles, back_scales, back_codes);

        differing_scales += differing(back_scales, scales);
        differing_codes += differing(back_codes, codes);
        scale_values += scales.len;
        code_bytes += codes.len;
        matrices += 1;
        total_rows += rec.rows;
        for (tiles.bases) |base| if (base == tile.absolute_base) {
            absolute_rows += 1;
        };
    }

    std.debug.print(
        "rung2: {d} matrices, {d} scale values and {d} code bytes round-tripped " ++
            "({d} differing scales, {d} differing codes), {d} absolute rows of {d}, {d} packed bytes\n",
        .{ matrices, scale_values, code_bytes, differing_scales, differing_codes,
           absolute_rows, total_rows, packed_bytes },
    );
    try std.testing.expectEqual(@as(usize, 18), matrices);
    try std.testing.expectEqual(@as(usize, 0), differing_scales);
    try std.testing.expectEqual(@as(usize, 0), differing_codes);
}

test "rung 2: the checkpoint's real FP4 codes survive the permutation" {
    const path = if (std.c.getenv("TF_MOE_S0_FULL_FIXTURE")) |v| std.mem.span(v) else return error.SkipZigTest;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, gpa, .limited(256 << 20));
    defer gpa.free(bytes);
    const records = try parseFixture(bytes);
    defer gpa.free(records);

    var matrices: usize = 0;
    var differing_scales: usize = 0;
    var differing_codes: usize = 0;
    var code_bytes: usize = 0;

    for (records) |rec| {
        if (rec.codes.len == 0) return error.BadFixture;
        const k = rec.cols * 16;
        const scales = try gpa.alloc(u8, rec.rows * rec.cols);
        defer gpa.free(scales);
        try decode(rec, scales);
        try std.testing.expectEqual(@as(usize, 0), differing(scales, rec.decoded));

        var tiles = try tile.fromCsf(gpa, rec.fixed, rec.exceptions, rec.codes, rec.rows, k);
        defer tiles.deinit(gpa);
        try std.testing.expectEqual(tile.tileBytes(rec.rows, k), tiles.packedBytes());

        const back_scales = try gpa.alloc(u8, rec.rows * rec.cols);
        defer gpa.free(back_scales);
        const back_codes = try gpa.alloc(u8, rec.rows * (k / 2));
        defer gpa.free(back_codes);
        try tile.unpack(tiles, back_scales, back_codes);
        differing_scales += differing(back_scales, scales);
        differing_codes += differing(back_codes, rec.codes);
        code_bytes += rec.codes.len;
        matrices += 1;
    }

    std.debug.print(
        "rung2 real codes: {d} matrices, {d} code bytes, {d} differing scales, {d} differing codes\n",
        .{ matrices, code_bytes, differing_scales, differing_codes },
    );
    try std.testing.expectEqual(@as(usize, 18), matrices);
    try std.testing.expectEqual(@as(usize, 0), differing_scales);
    try std.testing.expectEqual(@as(usize, 0), differing_codes);
}

test "rung 2: a TP4 column slice packs to the card's per-expert bytes" {
    const records = try parseFixture(try fixtureBytes());
    defer gpa.free(records);

    // gate and up keep all K and take 160 of 640 rows; down keeps all K and takes 640 of 2560.
    try std.testing.expectEqual(@as(usize, 217_760), tile.tileBytes(160, 2560));
    try std.testing.expectEqual(@as(usize, 218_240), tile.tileBytes(640, 640));

    var slices: usize = 0;
    var packed_bytes: usize = 0;
    var differing_scales: usize = 0;
    var differing_codes: usize = 0;
    for (records) |rec| {
        const k = rec.cols * 16;
        const n: usize = if (rec.matrix == 2) 640 else 160;
        const r0: usize = if (rec.matrix == 2) 0 else 160; // card 1's rows, to exercise a non-zero offset
        const scales = try gpa.alloc(u8, rec.rows * rec.cols);
        defer gpa.free(scales);
        try decode(rec, scales);
        const codes = try gpa.alloc(u8, rec.rows * (k / 2));
        defer gpa.free(codes);
        syntheticCodes(codes, rec);

        var tiles = try tile.pack(gpa, scales[r0 * rec.cols ..][0 .. n * rec.cols],
            codes[r0 * (k / 2) ..][0 .. n * (k / 2)], n, k);
        defer tiles.deinit(gpa);
        try std.testing.expectEqual(tile.tileBytes(n, k), tiles.packedBytes());
        packed_bytes += tiles.packedBytes();

        const back_scales = try gpa.alloc(u8, n * rec.cols);
        defer gpa.free(back_scales);
        const back_codes = try gpa.alloc(u8, n * (k / 2));
        defer gpa.free(back_codes);
        try tile.unpack(tiles, back_scales, back_codes);
        differing_scales += differing(back_scales, scales[r0 * rec.cols ..][0 .. n * rec.cols]);
        differing_codes += differing(back_codes, codes[r0 * (k / 2) ..][0 .. n * (k / 2)]);
        slices += 1;
    }
    std.debug.print("rung2 TP4 slices: {d} slices, {d} packed bytes, {d} differing scales, {d} differing codes\n",
        .{ slices, packed_bytes, differing_scales, differing_codes });
    try std.testing.expectEqual(@as(usize, 18), slices);
    try std.testing.expectEqual(@as(usize, 0), differing_scales);
    try std.testing.expectEqual(@as(usize, 0), differing_codes);
}

test "block layout: lane j holds row j's 32 codes and its two nibbles" {
    const n = 16;
    const k = 64;
    const cols = k / 16;
    var scales: [n * cols]u8 = undefined;
    var codes: [n * (k / 2)]u8 = undefined;
    for (0..n) |row| {
        for (0..cols) |c| scales[row * cols + c] = @intCast(40 + row * 3 + c);
        for (0..k / 2) |i| codes[row * (k / 2) + i] = @truncate(row * 16 + i);
    }
    var tiles = try tile.pack(gpa, &scales, &codes, n, k);
    defer tiles.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2 * tile.bytes_per_block + n), tiles.packedBytes());
    // group 1, block 1: codes are row-major 16-byte runs at offset 16 in each row.
    const block = tiles.blocks[1 * tile.bytes_per_block ..][0..tile.bytes_per_block];
    for (0..16) |lane| {
        for (0..16) |i| try std.testing.expectEqual(codes[lane * (k / 2) + 16 + i], block[lane * 16 + i]);
        const base = scales[lane * cols];
        const nibble = block[tile.code_bytes_per_block + lane];
        try std.testing.expectEqual(scales[lane * cols + 2], base + (nibble & 15));
        try std.testing.expectEqual(scales[lane * cols + 3], base + (nibble >> 4));
    }
}

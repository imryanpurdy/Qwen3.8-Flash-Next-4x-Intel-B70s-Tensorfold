//! Flash-Next NVFP4 routed-expert weights in the decode tile layout of §1.2: one
//! N16 x k32 block is 272 B — 16 lanes of 16 code bytes (lane j = row j's 32 nibbles
//! for that k32 group) followed by 16 lanes of one nibble byte (16-blocks 2g, 2g+1,
//! low nibble first) — over a separate plane of one base byte per output row.
//!
//! The packer is a permutation, not an expansion: it takes the already-decoded
//! E4M3 scale plane `[n, k/16]` and the stored code plane `[n, k/2]`, so the CSF
//! stream is decoded once at load (`csf.Plane.decode`) and never again. Rows whose
//! scale span does not fit the 4-bit window (base + 0..15) are marked in the base
//! plane with `absolute_base` and kept verbatim in a sidecar, exactly as §3.2's
//! absolute plane describes; the tile buffer itself is always
//! `272 * (n/16) * (k/32) + n` bytes.
//!
//! Host-only: no device, no OpenCL, no Level Zero.

const std = @import("std");
const csf = @import("csf");

pub const Error = error{ BadGeometry, BadScales, BadCodes, BadSidecar };

/// Base-plane marker for a row kept verbatim in the absolute sidecar. Real bases are
/// constrained to 0..240 by the CSF contract, so 255 is free.
pub const absolute_base: u8 = 0xff;
pub const no_absolute: u16 = std.math.maxInt(u16);

pub const bytes_per_block: usize = 272;
pub const code_bytes_per_block: usize = 256;

/// The tile buffer's exact size: 272 B per (N16, k32) block plus the base plane.
pub fn tileBytes(n: usize, k: usize) usize {
    return bytes_per_block * (n / 16) * (k / 32) + n;
}

pub fn blockBytes(n: usize, k: usize) usize {
    return bytes_per_block * (n / 16) * (k / 32);
}

/// One matrix's packed weight: blocks in `[cb][g]` order, the base plane, and the
/// rows that could not be expressed as base + 4-bit offset.
pub const Tiles = struct {
    n: usize,
    k: usize,
    /// `272 * (n/16) * (k/32)`: `[cb][g]` blocks of 256 code bytes then 16 nibble bytes.
    blocks: []u8,
    /// `n` base bytes; `absolute_base` marks a row held in `absolute_bytes`.
    bases: []u8,
    /// `n` ordinals into `absolute_bytes`, or `no_absolute`.
    absolute_rows: []u16,
    /// `count * (k/16)` verbatim scale bytes, ordinal-major.
    absolute_bytes: []u8,

    pub fn deinit(self: *Tiles, gpa: std.mem.Allocator) void {
        gpa.free(self.blocks);
        gpa.free(self.bases);
        gpa.free(self.absolute_rows);
        gpa.free(self.absolute_bytes);
        self.* = undefined;
    }

    /// Bytes the tile buffer occupies; asserted against `tileBytes` by `pack`.
    pub fn packedBytes(self: Tiles) usize {
        return self.blocks.len + self.bases.len;
    }
};

fn check(n: usize, k: usize, scales_len: usize, codes_len: usize) !usize {
    if (n == 0 or k == 0 or n % 16 != 0 or k % 32 != 0) return error.BadGeometry;
    const cols = k / 16;
    if (scales_len != n * cols) return error.BadScales;
    if (codes_len != n * (k / 2)) return error.BadCodes;
    return cols;
}

/// Permute a decoded scale plane and the stored codes into the tile layout.
pub fn pack(gpa: std.mem.Allocator, scales: []const u8, codes: []const u8, n: usize, k: usize) !Tiles {
    const cols = try check(n, k, scales.len, codes.len);
    const groups = k / 32;

    const blocks = try gpa.alloc(u8, blockBytes(n, k));
    errdefer gpa.free(blocks);
    const bases = try gpa.alloc(u8, n);
    errdefer gpa.free(bases);
    const absolute_rows = try gpa.alloc(u16, n);
    errdefer gpa.free(absolute_rows);

    var absolute_count: usize = 0;
    for (0..n) |row| {
        const src = scales[row * cols ..][0..cols];
        var lo: u8 = 255;
        var hi: u8 = 0;
        for (src) |v| {
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        // base + 0..15 must stay inside the E4M3 byte space and inside 240 (the CSF
        // base constraint the CUDA loader relies on), or the row goes verbatim.
        if (hi - lo <= 15 and hi <= 240) {
            bases[row] = lo;
            absolute_rows[row] = no_absolute;
        } else {
            bases[row] = absolute_base;
            absolute_rows[row] = @intCast(absolute_count);
            absolute_count += 1;
        }
    }

    const absolute_bytes = try gpa.alloc(u8, absolute_count * cols);
    errdefer gpa.free(absolute_bytes);
    for (0..n) |row| {
        if (absolute_rows[row] != no_absolute)
            @memcpy(absolute_bytes[absolute_rows[row] * cols ..][0..cols], scales[row * cols ..][0..cols]);
    }

    for (0..n / 16) |cb| {
        for (0..groups) |g| {
            const block = blocks[(cb * groups + g) * bytes_per_block ..][0..bytes_per_block];
            for (0..16) |lane| {
                const row = cb * 16 + lane;
                @memcpy(block[lane * 16 ..][0..16], codes[row * (k / 2) + g * 16 ..][0..16]);
                if (absolute_rows[row] != no_absolute) {
                    block[code_bytes_per_block + lane] = 0;
                } else {
                    const base = bases[row];
                    const even = scales[row * cols + 2 * g] - base;
                    const odd = scales[row * cols + 2 * g + 1] - base;
                    block[code_bytes_per_block + lane] = even | (odd << 4);
                }
            }
        }
    }

    const tiles: Tiles = .{ .n = n, .k = k, .blocks = blocks, .bases = bases,
        .absolute_rows = absolute_rows, .absolute_bytes = absolute_bytes };
    std.debug.assert(tiles.packedBytes() == tileBytes(n, k));
    return tiles;
}

/// Inverse of `pack`: rebuild the `[n, k/16]` scale plane and the `[n, k/2]` codes.
pub fn unpack(tiles: Tiles, scales: []u8, codes: []u8) !void {
    const cols = tiles.k / 16;
    if (scales.len != tiles.n * cols) return error.BadScales;
    if (codes.len != tiles.n * (tiles.k / 2)) return error.BadCodes;
    const groups = tiles.k / 32;
    for (0..tiles.n / 16) |cb| {
        for (0..groups) |g| {
            const block = tiles.blocks[(cb * groups + g) * bytes_per_block ..][0..bytes_per_block];
            for (0..16) |lane| {
                const row = cb * 16 + lane;
                @memcpy(codes[row * (tiles.k / 2) + g * 16 ..][0..16], block[lane * 16 ..][0..16]);
                const base = tiles.bases[row];
                if (base != absolute_base) {
                    const nibble = block[code_bytes_per_block + lane];
                    scales[row * cols + 2 * g] = base + (nibble & 15);
                    scales[row * cols + 2 * g + 1] = base + (nibble >> 4);
                }
            }
        }
    }
    for (0..tiles.n) |row| {
        if (tiles.bases[row] == absolute_base) {
            const ordinal = tiles.absolute_rows[row];
            if (ordinal == no_absolute or (ordinal + 1) * cols > tiles.absolute_bytes.len) return error.BadSidecar;
            @memcpy(scales[row * cols ..][0..cols], tiles.absolute_bytes[ordinal * cols ..][0..cols]);
        }
    }
}

/// Decode a CSF scale plane and pack it in one call — the load-path entry point.
/// `fixed` and `exceptions` are the checkpoint's two streams; `codes` is `[n, k/2]`.
pub fn fromCsf(
    gpa: std.mem.Allocator,
    fixed: []const u8,
    exceptions: []const u8,
    codes: []const u8,
    n: usize,
    k: usize,
) !Tiles {
    const cols = try check(n, k, n * (k / 16), codes.len);
    const plane = try csf.Plane.init(n, cols, fixed, exceptions);
    const scales = try gpa.alloc(u8, n * cols);
    defer gpa.free(scales);
    try plane.decode(scales, 0, n, 0, cols);
    return pack(gpa, scales, codes, n, k);
}

/// Count the rows a pack would send to the absolute sidecar, without allocating.
pub fn absoluteRowCount(scales: []const u8, n: usize, k: usize) usize {
    const cols = k / 16;
    var count: usize = 0;
    for (0..n) |row| {
        const src = scales[row * cols ..][0..cols];
        var lo: u8 = 255;
        var hi: u8 = 0;
        for (src) |v| {
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        if (!(hi - lo <= 15 and hi <= 240)) count += 1;
    }
    return count;
}

test {
    _ = @import("nvfp4_tile_test.zig");
}

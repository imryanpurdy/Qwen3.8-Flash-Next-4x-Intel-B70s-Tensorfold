//! Prompt chunks cut smaller while decoders wait (TF_FLASH_POOL_CHUNK_DECODE; the harness's Q4_CHUNK_SUB), built so
//! the smaller chunks run every row through the kernels the whole chunk would have.
//!
//! The engine's chunk (l1.chunkEnd, cut further at a request's chunks and the cache's marks) is a window [at, end).
//! subEnd cuts a window only when its length is a multiple of 256 and longer than the cap, at `cap` rows (itself a
//! multiple of 256), so every piece is a multiple of 256 rows, as a full 1,024-row window is. Each row-count rule the
//! prompt forward has keeps the window's branch: the tile GEMMs (rows > 32), the XMX prompt attention (rows > T), the
//! GDN chunk kernels (rows % 64 == 0), the copy-engine exchanges and their GEMM slabs (rows % 256 == 0), the decoded
//! MXFP8 planes (rows >= 256), the row-sharded hyper-connections (64 rows a card at least, the dense readout), the
//! indexer's 64-row score groups and the GDN's 64-row blocks from the window's start. A window of any other length
//! (a prompt's last rows, a cut at a cache mark) runs whole, as it does today.
//!
//! Callers keep the window's end across the pieces (a piece's call without the cap finishes the window, not a new
//! 1,024 rows from mid-window), so the rows meet the same windows whichever calls had decoders beside them.

/// The cut is in multiples of this many rows (TP4's quarter rows of the exchanges' 64-row slabs).
pub const QUANTUM: usize = 256;

/// The end of the next piece of window [at, end): at + cap when the window is cut (its length a multiple of QUANTUM
/// and over cap), else `end`. `cap` 0: no cut.
pub fn subEnd(at: usize, end: usize, cap: usize) usize {
    if (cap == 0 or end <= at) return end;
    const w = end - at;
    if (w % QUANTUM != 0 or w <= cap) return end;
    return at + cap;
}

/// A cap from its text: a multiple of QUANTUM under `tmax`; anything else is null (the caller logs and keeps 0).
pub fn capOf(text: []const u8, tmax: usize) ?usize {
    const std = @import("std");
    const t = std.mem.trim(u8, text, " \t");
    const n = std.fmt.parseInt(usize, t, 10) catch return null;
    if (n == 0 or n % QUANTUM != 0 or n >= tmax) return null;
    return n;
}

const testing = @import("std").testing;

/// l1.chunkEnd's rule with T = 64, TMAX = 1024 (the cut the windows come from).
fn chunkEnd(at: usize, len: usize) usize {
    const left = len - at;
    if (left <= 64) return len;
    if (left >= 1024) return at + 1024;
    return at + left / 64 * 64;
}

/// The pieces a prompt of `len` rows from `at0` runs as, with the cap applied on the calls `on` picks (by call index),
/// and `mark` (0: none) cutting a window as a cache mark does; written to `out`, their count returned.
fn pieces(at0: usize, len: usize, cap: usize, mark: usize, on: *const fn (usize) bool, out: []usize) usize {
    var at = at0;
    var win: usize = at0;
    var n: usize = 0;
    var call: usize = 0;
    while (at < len) : (call += 1) {
        if (at >= win) {
            win = chunkEnd(at, len);
            if (mark > at and mark < win) win = mark;
        }
        const end = subEnd(at, win, if (on(call)) cap else 0);
        out[n] = end - at;
        n += 1;
        at = end;
    }
    return n;
}

fn always(_: usize) bool {
    return true;
}
fn never(_: usize) bool {
    return false;
}
fn odd(c: usize) bool {
    return c % 2 == 1;
}

/// Every piece lies inside one window of the uncut pass, and either the piece is that whole window or the window's
/// length and the piece's are multiples of QUANTUM.
fn checkRefines(at0: usize, len: usize, cap: usize, mark: usize, on: *const fn (usize) bool) !void {
    var ref: [512]usize = undefined;
    var got: [2048]usize = undefined;
    const nr = pieces(at0, len, 0, mark, never, &ref);
    const ng = pieces(at0, len, cap, mark, on, &got);
    var gi: usize = 0;
    var sum: usize = 0;
    for (ref[0..nr]) |w| {
        var in: usize = 0;
        while (in < w) : (gi += 1) {
            try testing.expect(gi < ng);
            const p = got[gi];
            try testing.expect(p > 0 and in + p <= w);
            if (p != w) {
                try testing.expect(w % QUANTUM == 0 and p % QUANTUM == 0);
                try testing.expect(p <= cap or in + p == w);
            }
            in += p;
        }
        sum += w;
    }
    try testing.expectEqual(ng, gi);
    try testing.expectEqual(len - at0, sum);
}

test "chunks: a capped pass refines the uncut pass's windows into multiples of 256 rows" {
    for ([_]usize{ 256, 512, 768 }) |cap| {
        for ([_]usize{ 1, 63, 64, 100, 255, 256, 300, 576, 640, 1023, 1024, 1025, 1100, 2048, 4123, 65536, 125_017, 250_000 }) |len| {
            for ([_]usize{ 0, 1027, 12_345 }) |at0| {
                if (at0 >= len) continue;
                for ([_]usize{ 0, 1500, 3001 }) |mark| {
                    try checkRefines(at0, len, cap, mark, always);
                    try checkRefines(at0, len, cap, mark, odd);
                }
            }
        }
    }
}

test "chunks: no cap is today's cut; a window not a multiple of 256 or within the cap runs whole" {
    try testing.expectEqual(@as(usize, 1024), subEnd(0, 1024, 0));
    try testing.expectEqual(@as(usize, 512), subEnd(0, 1024, 512));
    try testing.expectEqual(@as(usize, 1024), subEnd(512, 1024, 512)); // the rest within the cap: whole
    try testing.expectEqual(@as(usize, 256), subEnd(0, 768, 256));
    try testing.expectEqual(@as(usize, 640), subEnd(0, 640, 256)); // 640: not a multiple of 256
    try testing.expectEqual(@as(usize, 3), subEnd(0, 3, 256));
    try testing.expectEqual(@as(usize, 1027 + 512), subEnd(1027, 1027 + 1024, 512)); // an unaligned window start
    var buf: [64]usize = undefined;
    const n = pieces(0, 4123, 512, 0, always, &buf);
    try testing.expectEqualSlices(usize, &.{ 512, 512, 512, 512, 512, 512, 512, 512, 27 }, buf[0..n]);
    const m = pieces(0, 4123, 256, 0, odd, &buf); // calls 1, 3, ... capped: a window's rest after a capped piece
    try testing.expectEqualSlices(usize, &.{ 1024, 256, 768, 256, 768, 256, 768, 27 }, buf[0..m]);
}

test "chunks: capOf takes multiples of 256 under TMAX only" {
    try testing.expectEqual(@as(?usize, 512), capOf("512", 1024));
    try testing.expectEqual(@as(?usize, 256), capOf(" 256 ", 1024));
    try testing.expectEqual(@as(?usize, null), capOf("1024", 1024));
    try testing.expectEqual(@as(?usize, null), capOf("384", 1024));
    try testing.expectEqual(@as(?usize, null), capOf("0", 1024));
    try testing.expectEqual(@as(?usize, null), capOf("x", 1024));
}

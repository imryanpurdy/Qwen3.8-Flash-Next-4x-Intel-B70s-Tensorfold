//! fn-grid1024: the flash-next-xpu store's planned grid is the prompt pass's own TMAX (1,024 rows), so every mark and
//! every resume sits on the cold pass's chunk grid and a resumed pass runs the cold pass's chunks (Nov 27 restorefix:
//! at a 64-row grid a restore's remainder restarts 1,024-row chunks at its mark, off the no-cache pass's grid, and a
//! near-tie can round the other way). The store here is the server's: planned, the grid alone, lookahead 0 and the
//! default min_prompt / min_gap (xpu_flash.zig), on the Nov 26 hostkeep session's prompt lengths.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const fresh = @import("prompt_cache_test.zig").fresh;

// qwen4exp_l1.T / TMAX and l1.chunkEnd, copied so the core suite runs without the engine's modules (the runner
// exports both; xpu_flash.zig takes the grid from runner.TMAX)
const T: u32 = 64;
const TMAX: u32 = 1024;
fn chunkEnd(at: u32, len: u32) u32 {
    const left = len - at;
    if (left <= T) return len;
    if (left >= TMAX) return at + TMAX;
    return at + left / T * T;
}

/// xpu_flash_lanes.chunkSlot's chunk starts from `from`: chunkEnd, cut at the first of `cuts` inside the chunk.
fn starts(a: std.mem.Allocator, from: u32, len: u32, cuts: []const u32) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    var at = from;
    while (at < len) {
        try out.append(a, at);
        var end = chunkEnd(at, len);
        for (cuts) |c| if (c > at and c < end) {
            end = c;
        };
        at = end;
    }
    return out.toOwnedSlice(a);
}

/// The cold pass's chunk starts at or after `from` (a resumed pass must run exactly these).
fn coldFrom(a: std.mem.Allocator, from: u32, len: u32) ![]u32 {
    const all = try starts(a, 0, len, &.{});
    var i: usize = 0;
    while (i < all.len and all[i] < from) i += 1;
    return all[i..];
}

// The Nov 26 hostkeep session (hostkeep_gate.py): turn i's prompt tokens, its reply 64 tokens and the template
const LENS = [_]u32{ 29041, 58124, 87258, 116340, 145444, 174550 };

const Turn = struct { from: u32, marks: []const u32 };

/// The session's six turns as the Nov 26 servers ran them: after each turn 4 x 80K fills push its states out of the
/// store to the host tier, so each turn plans against an empty store (a fresh one here) and resumes at the deepest
/// earlier mark below its end (hostTake / the write-through tier, deepest first). Turn i's prompt is the
/// conversation's first LENS[i] tokens; history the prompt but its 3-token generation suffix, the user message ending
/// 5 before the prompt does and starting (rewind) after the previous turn's prompt and reply (+66), or after the
/// template's 3 opening tokens. Every pass equals a fresh one (the fake family's running sum).
fn session(a: std.mem.Allocator, grid: u32, out: []Turn) !void {
    const gpa = std.testing.allocator;
    const conv = try a.alloc(u32, LENS[LENS.len - 1]);
    for (conv, 0..) |*t, i| t.* = @intCast((i * 7919) % 65521 + 1);
    var kept: std.ArrayList(u32) = .empty;
    for (LENS, 0..) |len, i| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), .{ .planned = true, .grid = grid }, 1 << 40);
        defer s.deinit();
        const p = conv[0..len];
        const rewind: u32 = if (i == 0) 3 else LENS[i - 1] + 66;
        const plan = try s.beginUser(a, p, len - 3, rewind, len - 5, &.{}, &.{}, null, &.{});
        try std.testing.expectEqual(fresh(p), f.pass(&s, p, plan));
        var from: u32 = 0;
        for (kept.items) |m| if (m < len) {
            from = @max(from, m);
        };
        var marks: std.ArrayList(u32) = .empty; // the pass from `from` cuts only at marks past it
        for (plan.marks) |m| if (m > from) try marks.append(a, m);
        out[i] = .{ .from = from, .marks = marks.items };
        try kept.appendSlice(a, marks.items);
    }
}

test "grid 64 plans the Nov 26 session's marks as its write-through logs name them (the model is the server's)" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var t: [LENS.len]Turn = undefined;
    try session(arena.allocator(), 64, &t);
    // wtall's "N tokens kept by write-through" lines, turns 0-2 (hostkeep-20261126/wtall/srv/serve.log)
    try std.testing.expectEqualSlices(u32, &.{ 26944, 28992 }, t[0].marks);
    try std.testing.expectEqual(@as(u32, 28992), t[1].from);
    try std.testing.expectEqualSlices(u32, &.{ 29056, 56064, 58112 }, t[1].marks);
    try std.testing.expectEqual(@as(u32, 58112), t[2].from);
    try std.testing.expectEqualSlices(u32, &.{ 58176, 85184, 87232 }, t[2].marks);
}

test "grid 64: the turn-2 pass restored at 58112 runs a chunk grid that is not the cold pass's" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var t: [LENS.len]Turn = undefined;
    try session(a, 64, &t);
    const len = LENS[2];
    const resumed = try starts(a, t[2].from, len, t[2].marks);
    try std.testing.expect(!std.mem.eql(u32, resumed, try coldFrom(a, t[2].from, len)));
    try std.testing.expect(std.mem.indexOfScalar(u32, try starts(a, 0, len, &.{}), 58112) == null); // 58112 is no cold cut
}

test "grid TMAX: every mark and resume of the session is a cold cut, and every resumed pass runs the cold pass's chunks" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var t: [LENS.len]Turn = undefined;
    try session(a, TMAX, &t);
    var all: std.ArrayList(u32) = .empty; // every mark kept so far: the cuts that built each restored state
    for (LENS, t, 0..) |len, turn, i| {
        const cold = try starts(a, 0, len, &.{});
        try std.testing.expect(turn.from % TMAX == 0);
        if (i > 0) try std.testing.expect(turn.from > 0); // each later turn resumed
        for (turn.marks) |m| {
            try std.testing.expect(m % TMAX == 0 and m < len);
            try std.testing.expect(std.mem.indexOfScalar(u32, cold, m) != null);
        }
        try all.appendSlice(a, turn.marks);
        // the remainder from the resume, cut at this pass's marks, is the cold pass's tail
        try std.testing.expectEqualSlices(u32, try coldFrom(a, turn.from, len), try starts(a, turn.from, len, turn.marks));
        // and the whole history of cuts (every earlier pass's marks below this prompt's end) leaves the cold grid as is
        var below: std.ArrayList(u32) = .empty;
        for (all.items) |m| if (m < len) try below.append(a, m);
        try std.testing.expectEqualSlices(u32, cold, try starts(a, 0, len, below.items));
    }
    // the first turns as the window's grid1024 session will see them (floor1024 of the 64-grid marks)
    try std.testing.expectEqualSlices(u32, &.{ 26624, 28672 }, t[0].marks);
    try std.testing.expectEqual(@as(u32, 28672), t[1].from);
    try std.testing.expectEqual(@as(u32, 57344), t[2].from);
}

test "any mark on the TMAX grid is a cold cut and leaves the cold chunks unchanged; a 64-row mark off it does not" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var len: u32 = 1;
    while (len < 300_000) : (len += 997) {
        const cold = try starts(a, 0, len, &.{});
        var m: u32 = TMAX;
        while (m < len) : (m += TMAX) {
            try std.testing.expect(std.mem.indexOfScalar(u32, cold, m) != null);
            try std.testing.expectEqualSlices(u32, try coldFrom(a, m, len), try starts(a, m, len, &.{}));
        }
        // a mark 64 rows past a cold cut, more than a chunk before the end: the remainder's grid moves
        if (len > 3 * TMAX) try std.testing.expect(!std.mem.eql(u32, try coldFrom(a, TMAX + 64, len), try starts(a, TMAX + 64, len, &.{})));
    }
}

test "grid TMAX keeps no state at a prompt's full length: an exact multiple of 1,024 marks below its end" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .planned = true, .grid = TMAX }, 1 << 40);
    defer s.deinit();
    const p = try a.alloc(u32, 32 * TMAX);
    for (p, 0..) |*x, i| x.* = @intCast(i % 65521 + 1);
    for ([_]u32{ 32 * TMAX - 3, 32 * TMAX }) |history| { // a chat's history, and one with no generation suffix
        const plan = try s.beginUser(a, p, @min(history, @as(u32, @intCast(p.len)) - 1), 0, 0, &.{}, &.{}, null, &.{});
        for (plan.marks) |m| try std.testing.expect(m % TMAX == 0 and m < p.len);
        try std.testing.expectEqual(fresh(p), f.pass(&s, p, plan));
    }
    // the same prompt again resumes below its end (31 x 1,024): the pass still runs a chunk and reads its last token
    const again = try s.beginUser(a, p, @intCast(p.len - 3), 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 31 * TMAX), again.from);
    try std.testing.expectEqual(fresh(p), f.pass(&s, p, again));
}

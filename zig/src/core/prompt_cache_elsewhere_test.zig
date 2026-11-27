//! A family that keeps some states in a tier of its own (Flash's TF_FLASH_SNAP_DIRECT_HOST: states past the device
//! tier go straight to pinned host and are found again by prefix): the store plans their marks, counts them kept, holds
//! no entry for them and evicts nothing for them.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Store = pc.Store;
const Saved = pc.Saved;

const Elsewhere = struct {
    gpa: std.mem.Allocator,
    limit: u64, // the device tier: a state of more bytes goes elsewhere
    charge: bool = true, // false: today's family, every state charged its bytes
    per_row: u64 = 100,
    host: [16]u32 = undefined, // positions the family kept elsewhere
    nhost: usize = 0,
    live: usize = 0,

    fn of(p: *anyopaque) *Elsewhere {
        return @ptrCast(@alignCast(p));
    }
    fn elsewhere(f: *const Elsewhere, at: u32) bool {
        return f.charge and at * f.per_row > f.limit;
    }
    fn bytesFn(p: *anyopaque, at: u32) u64 {
        const f = of(p);
        return if (f.elsewhere(at)) 1 else at * f.per_row;
    }
    fn saveFn(p: *anyopaque, _: ?*anyopaque, at: u32) anyerror!Saved {
        const f = of(p);
        if (f.elsewhere(at)) {
            f.host[f.nhost] = at;
            f.nhost += 1;
            return error.KeptElsewhere;
        }
        const x = try f.gpa.create(u32);
        x.* = at;
        f.live += 1;
        return @ptrCast(x);
    }
    fn restoreFn(_: *anyopaque, _: ?*anyopaque, _: Saved) anyerror!void {}
    fn dropFn(p: *anyopaque, saved: Saved) void {
        const f = of(p);
        f.gpa.destroy(@as(*u32, @ptrCast(@alignCast(saved))));
        f.live -= 1;
    }
    fn snapshots(f: *Elsewhere) pc.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytesFn, .save = saveFn, .restore = restoreFn, .drop = dropFn } };
    }
};

fn words(comptime n: usize, base: u32) [n]u32 {
    var w: [n]u32 = undefined;
    for (&w, 0..) |*x, i| x.* = base + @as(u32, @intCast(i));
    return w;
}

test "prompt_cache elsewhere: a state kept in the family's own tier is kept, holds no entry or bytes, evicts nothing" {
    const gpa = std.testing.allocator;
    var f: Elsewhere = .{ .gpa = gpa, .limit = 1000 };
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer s.deinit();
    const small = words(9, 100);
    const long = words(30, 500);
    try std.testing.expect(s.keep(&small, 4, null, &.{}, &.{})); // 400 bytes: the device tier
    try std.testing.expect(s.keep(&long, 20, null, &.{}, &.{})); // 2,000 bytes: past it, kept elsewhere
    try std.testing.expectEqual(@as(u64, 2), s.counts.kept);
    try std.testing.expectEqual(@as(u64, 0), s.counts.failed);
    try std.testing.expectEqual(@as(u64, 0), s.counts.refused);
    try std.testing.expectEqual(@as(u64, 0), s.counts.evicted); // the device state stays
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
    try std.testing.expectEqual(@as(u64, 400), s.held);
    try std.testing.expectEqual(@as(usize, 1), f.live);
    try std.testing.expectEqualSlices(u32, &.{20}, f.host[0..f.nhost]);
}

test "prompt_cache elsewhere: without the family's tier the same state is refused past the budget, as before" {
    const gpa = std.testing.allocator;
    var f: Elsewhere = .{ .gpa = gpa, .limit = 1000, .charge = false };
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer s.deinit();
    const long = words(30, 500);
    try std.testing.expect(!s.keep(&long, 20, null, &.{}, &.{}));
    try std.testing.expectEqual(@as(u64, 1), s.counts.refused);
    try std.testing.expectEqual(@as(usize, 0), f.nhost);
    try std.testing.expectEqual(@as(usize, 0), s.entries.items.len);
}

test "prompt_cache elsewhere: a lookup plans the history's mark past the device budget only when that state goes elsewhere" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const long = words(30, 500);
    for ([_]bool{ true, false }) |charge| {
        var f: Elsewhere = .{ .gpa = gpa, .limit = 1000, .charge = charge };
        var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0 }, 1000);
        defer s.deinit();
        const l = try s.lookup(a, &long, 25, &.{}, &.{}, &.{});
        try std.testing.expect(l.entry == null);
        if (charge) {
            try std.testing.expect(std.mem.indexOfScalar(u32, l.marks, 25) != null);
        } else try std.testing.expect(std.mem.indexOfScalar(u32, l.marks, 25) == null);
    }
}

test "prompt_cache elsewhere: device states still evict each other within the budget beside states kept elsewhere" {
    const gpa = std.testing.allocator;
    var f: Elsewhere = .{ .gpa = gpa, .limit = 1000 };
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer s.deinit();
    const a1 = words(9, 100);
    const a2 = words(9, 200);
    const long = words(30, 500);
    try std.testing.expect(s.keep(&a1, 6, null, &.{}, &.{})); // 600
    for (0..3) |_| try std.testing.expect(s.keep(&long, 20, null, &.{}, &.{}));
    try std.testing.expect(s.keep(&a2, 7, null, &.{}, &.{})); // 700: a1 goes
    try std.testing.expectEqual(@as(u64, 1), s.counts.evicted);
    try std.testing.expectEqual(@as(u64, 700), s.held);
    try std.testing.expectEqual(@as(usize, 1), f.live);
    try std.testing.expectEqual(@as(usize, 3), f.nhost); // the family dedups its own tier (Flash: by prefix hash)
}

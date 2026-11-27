//! Per-stream draft caps (Rule.sampled_most / shared_most / pin_most, Model.sampled_depth / shared_depth / pin_depth):
//! a family that sets none keeps most_drafts; a sampled stream under a deeper most_drafts picks what it picked at
//! its cap; a shared round's budgets stay inside shared_most; pin drafts the most for a lone greedy stream only.
const std = @import("std");
const d = @import("depth.zig");
const Rule = d.Rule;
const State = d.State;
const Who = d.Who;
const Table = @import("table.zig").Table;

fn costs(gpa: std.mem.Allocator, t: *Table) !void {
    for (1..17) |w| try t.put(gpa, @intCast(w), 14.0 + 1.1 * @as(f64, @floatFromInt(w)));
}

test "caps: a sampled stream at most_drafts 11 and sampled_most 3 decides as at most_drafts 3" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    const prior = [_]f64{ 0.85, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };
    var today: Rule = .{ .gpa = gpa, .prior = &prior, .most_drafts = 3, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.7, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
    defer today.deinit();
    var deep: Rule = .{ .gpa = gpa, .prior = &prior, .most_drafts = 11, .sampled_most = 3, .shared_most = 3, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.7, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
    defer deep.deinit();
    var s1: ?State = null;
    defer if (s1) |*s| s.deinit(gpa);
    var s2: ?State = null;
    defer if (s2) |*s| s.deinit(gpa);
    var prng = std.Random.DefaultPrng.init(7);
    for (0..400) |_| {
        const a: Who = .{ .state = &s1, .draft_room = 200, .finished = false, .forced = false, .sampled = true };
        const b: Who = .{ .state = &s2, .draft_room = 200, .finished = false, .forced = false, .sampled = true };
        const x = try today.depth(a);
        const y = try deep.depth(b);
        try std.testing.expectEqual(x, y);
        const acc: i64 = @intCast(prng.random().uintLessThan(u32, @intCast(x + 1)));
        try today.observeDepth(a, x, acc);
        try deep.observeDepth(b, y, acc);
    }
}

test "caps: none set keeps most_drafts; a greedy stream goes past the sampled cap; pin drafts the most" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    const prior: [11]f64 = @splat(0.95);
    var rule: Rule = .{ .gpa = gpa, .prior = &prior, .most_drafts = 11, .sampled_most = 3, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.1, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
    defer rule.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const g: Who = .{ .state = &st, .draft_room = 200, .finished = false, .forced = false };
    try std.testing.expectEqual(@as(u32, 11), rule.mostFor(g, false));
    try std.testing.expectEqual(@as(u32, 11), rule.mostFor(g, true));
    try std.testing.expect(try rule.depth(g) > 3);
    const sw: Who = .{ .state = &st, .draft_room = 200, .finished = false, .forced = false, .sampled = true };
    try std.testing.expectEqual(@as(u32, 3), rule.mostFor(sw, false));
    rule.shared_most = 2;
    try std.testing.expectEqual(@as(u32, 2), rule.mostFor(g, true));
    try std.testing.expectEqual(@as(u32, 11), rule.mostFor(g, false));
    // pinned: a lone greedy stream drafts the most whatever its rates say; a sampled one keeps the rule
    var low: ?State = null;
    defer if (low) |*s| s.deinit(gpa);
    const poor: [11]f64 = @splat(0.05);
    var pinned: Rule = .{ .gpa = gpa, .prior = &poor, .most_drafts = 7, .pin_most = true, .sampled_most = 3, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.7, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
    defer pinned.deinit();
    try std.testing.expectEqual(@as(i64, 7), try pinned.depth(.{ .state = &low, .draft_room = 200, .finished = false, .forced = false }));
    try std.testing.expectEqual(@as(i64, 4), try pinned.depth(.{ .state = &low, .draft_room = 5, .finished = false, .forced = false }));
    try std.testing.expect(try pinned.depth(.{ .state = &low, .draft_room = 200, .finished = false, .forced = false, .sampled = true }) <= 3);
}

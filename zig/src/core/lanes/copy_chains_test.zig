//! copy_chains / greedy_copies (fn-draft, Nov 26): a chains-only backend's context copy extends a held chain only
//! where the copy agrees with all of it, and a sampled stream proposes no copy when copies are greedy-only.
const std = @import("std");
const lanes = @import("lanes.zig");
const win = @import("windows.zig");

fn costs() [8]lanes.config.Cost {
    var c: [8]lanes.config.Cost = undefined;
    for (&c, 1..) |*x, w| x.* = .{ .width = @intCast(w), .ms = 10 + 0.1 * @as(f64, @floatFromInt(w)) };
    return c;
}

fn planWith(chains: bool, copy: []const u32) !struct { tokens: []const u32, parents: ?[]const i32, context: bool } {
    const a = std.testing.allocator;
    const cs = costs();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .batch_rows = 8, .drafts = 3, .mtp = true, .speculate = true, .context_copies = true, .copy_chains = chains, .window_costs = &cs }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    e.alone = true;
    var stream = try lanes.Stream.init(a, .{ .id = "chains", .prompt = &.{ 1, 2 }, .max_new = 32 });
    defer stream.deinit(a);
    stream.next = .{ .count = 3, .tokens = try a.dupe(u32, &.{ 10, 11, 12 }), .parents = try a.dupe(i32, &.{ -1, 0, 1 }) };
    const p = try win.plan(&e, &stream, .{ .tokens = copy });
    // the plan's slices live in the engine's arena: copied out before it goes
    const t = try std.testing.allocator.dupe(u32, p.tokens);
    const q: ?[]const i32 = if (p.parents) |x| try std.testing.allocator.dupe(i32, x) else null;
    return .{ .tokens = t, .parents = q, .context = p.context_copy };
}

test "copy_chains: a diverging copy leaves the held chain as it is; an agreeing one extends it as a chain" {
    const a = std.testing.allocator;
    // without copy_chains the diverging copy branches off row 1 (a tree)
    const tree = try planWith(false, &.{ 10, 20, 21 });
    defer a.free(tree.tokens);
    defer if (tree.parents) |x| a.free(x);
    try std.testing.expect(tree.context);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, 0, 3 }, tree.parents.?);
    const kept = try planWith(true, &.{ 10, 20, 21 });
    defer a.free(kept.tokens);
    defer if (kept.parents) |x| a.free(x);
    try std.testing.expect(!kept.context);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12 }, kept.tokens);
    const ext = try planWith(true, &.{ 10, 11, 12, 13, 14 });
    defer a.free(ext.tokens);
    defer if (ext.parents) |x| a.free(x);
    try std.testing.expect(ext.context);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12, 13, 14 }, ext.tokens);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, 2, 3 }, ext.parents.?);
}

test "greedy_copies: a sampled stream proposes no copy; a greedy one still does" {
    const a = std.testing.allocator;
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .batch_rows = 8, .drafts = 3, .mtp = true, .speculate = true, .greedy_copies = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var look = try lanes.SuffixLookup.init(a, .{ .ngram = 2, .min_match = 2 });
    defer look.deinit();
    cfg.enter_match = 2;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 1, 2, 3 };
    var greedy = try lanes.Stream.init(a, .{ .id = "g", .prompt = &prompt, .max_new = 32, .drafts = true, .proposer = look.proposer() });
    defer greedy.deinit(a);
    try std.testing.expect((try win.copyProposal(&e, &greedy)).tokens.len > 0);
    var sampled = try lanes.Stream.init(a, .{ .id = "s", .prompt = &prompt, .max_new = 32, .drafts = true, .proposer = look.proposer(), .sampling = .{ .temperature = 1.0, .seed = 7 } });
    defer sampled.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), (try win.copyProposal(&e, &sampled)).tokens.len);
}

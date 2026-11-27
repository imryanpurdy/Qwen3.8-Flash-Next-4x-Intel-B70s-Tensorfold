//! Rule.adapt (fn-depth, Model.depth_adapt): a lone greedy stream's depth from its own fast acceptance estimate and the
//! measured round costs; sampled streams and the shared allocator's rates (`p`) exactly as without it.
const std = @import("std");
const d = @import("depth.zig");
const Rule = d.Rule;
const State = d.State;
const Who = d.Who;
const Table = @import("table.zig").Table;
const config = @import("config.zig");

const prior = config.default_prior;

/// The load-time window costs (the curve's shape: ~14 ms plus ~1.1 ms a row) and a round's true ms at `drafts`.
fn costs(gpa: std.mem.Allocator, t: *Table) !void {
    for (1..17) |w| try t.put(gpa, @intCast(w), 14.0 + 1.1 * @as(f64, @floatFromInt(w)));
}
fn trueMs(drafts: i64) f64 {
    return trueVerify(drafts) + trueHead(drafts);
}
/// A round's true ms split as engine.familyRound times it: up to its head call (verify), and the head call.
fn trueVerify(drafts: i64) f64 {
    return 14.0 + 1.1 * @as(f64, @floatFromInt(drafts + 1)) + 1.5;
}
fn trueHead(drafts: i64) f64 {
    return 0.7 * @as(f64, @floatFromInt(drafts));
}

fn rule(gpa: std.mem.Allocator, fc: *const Table, shared: *const Table, most: u32, adapt: bool) Rule {
    return .{ .gpa = gpa, .prior = &prior, .most_drafts = most, .sampled_most = 3, .shared_most = 3, .adapt = adapt, .family_costs = fc, .shared_costs = shared, .mtp_step_ms = 0.7, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
}

/// Drafts kept from `depth` drafted, each landing with its conditional rate while the ones before it landed.
fn kept(rng: std.Random, rates: []const f64, depth: i64) i64 {
    var k: i64 = 0;
    while (k < depth) : (k += 1) {
        const at: usize = @intCast(@min(k, @as(i64, @intCast(rates.len - 1))));
        if (rng.float(f64) >= rates[at]) break;
    }
    return k;
}

test "adapt: a sampled stream decides as without it, and every stream's p moves as without it" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    var off = rule(gpa, &fc, &shared, 11, false);
    defer off.deinit();
    var on = rule(gpa, &fc, &shared, 11, true);
    defer on.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const rates = [_]f64{ 0.9, 0.85, 0.8, 0.75, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7 };
    // sampled: the same depths, the same rates and costs, round after round
    {
        var s1: ?State = null;
        defer if (s1) |*s| s.deinit(gpa);
        var s2: ?State = null;
        defer if (s2) |*s| s.deinit(gpa);
        for (0..400) |_| {
            const a: Who = .{ .state = &s1, .draft_room = 200, .finished = false, .forced = false, .sampled = true };
            const b: Who = .{ .state = &s2, .draft_room = 200, .finished = false, .forced = false, .sampled = true };
            const x = try off.depth(a);
            const y = try on.depth(b);
            try std.testing.expectEqual(x, y);
            try std.testing.expect(x <= 3);
            const k = kept(prng.random(), &rates, x);
            try off.observeDepth(a, x, k);
            try on.observeDepth(b, y, k);
            try off.observeCost(x, trueMs(x), false, a);
            try on.observeCost(y, trueMs(y), false, b);
            try std.testing.expectEqualSlices(f64, s1.?.p, s2.?.p);
            try std.testing.expectEqual(@as(usize, 0), s2.?.q.len); // no fast estimate for a sampled stream
        }
    }
    // greedy: whatever depths the two rules pick, the same observations leave the same p (the shared allocator's)
    {
        var s1: ?State = null;
        defer if (s1) |*s| s.deinit(gpa);
        var s2: ?State = null;
        defer if (s2) |*s| s.deinit(gpa);
        for (0..400) |_| {
            const a: Who = .{ .state = &s1, .draft_room = 200, .finished = false, .forced = false };
            const b: Who = .{ .state = &s2, .draft_room = 200, .finished = false, .forced = false };
            const x = try on.depth(b);
            const k = kept(prng.random(), &rates, x);
            try off.observeDepth(a, x, k);
            try on.observeDepth(b, x, k);
            try std.testing.expectEqualSlices(f64, s1.?.p, s2.?.p);
        }
        try std.testing.expect(s2.?.q.len == s2.?.p.len);
    }
    // shared budgets read p only: a greedy stream under the adaptive rule gets the shared cap's depths
    try std.testing.expectEqual(@as(u32, 3), on.mostFor(.{ .state = undefined, .draft_room = 200, .finished = false, .forced = false }, true));
}

/// Mean depth a lone greedy stream drafts over `rounds` rounds of a reply whose drafts land at `rates`, from a fresh
/// state (a new request), with measured costs fed back as the engine does.
fn meanDepth(r: *Rule, rates: []const f64, rounds: usize, seed: u64, first: ?*i64) !f64 {
    var st: ?State = null;
    defer if (st) |*s| s.deinit(r.gpa);
    var prng = std.Random.DefaultPrng.init(seed);
    var sum: i64 = 0;
    for (0..rounds) |i| {
        const w: Who = .{ .state = &st, .draft_room = 4000, .finished = false, .forced = false };
        const x = try r.depth(w);
        if (i == 7) if (first) |f| {
            f.* = x;
        };
        sum += x;
        try r.observeDepth(w, x, kept(prng.random(), rates, x));
        try r.observeCost(x, trueMs(x), i == 0, w);
        // the split ledger: this round's verify of x drafts, and the head call that drafted them (at x)
        try r.observeAdaptCost(x, trueVerify(x), x, trueHead(x), i == 0, .{});
    }
    return @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(rounds));
}

test "adapt: deeper on code-like acceptance, shallower on prose-like, fast from a reply's start" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    const code = [_]f64{ 0.92, 0.97, 0.95, 0.95, 0.93, 0.93, 0.92, 0.92, 0.9, 0.9, 0.9 };
    const prose = [_]f64{ 0.85, 0.7, 0.5, 0.4, 0.35, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3 };
    var on = rule(gpa, &fc, &shared, 11, true);
    defer on.deinit();
    var at8: i64 = 0;
    const dc = try meanDepth(&on, &code, 120, 3, &at8);
    // a fresh request (new state, the engine's cost table kept, as on a server)
    const dp = try meanDepth(&on, &prose, 120, 5, null);
    try std.testing.expect(dc > 6.0);
    try std.testing.expect(dp < 3.5);
    try std.testing.expect(at8 >= 5); // eight rounds into a code reply it is already well past today's 3
    // today's rule at the same cap climbs far slower on the same code reply (rate 0.15, probes every 8 rounds)
    var off = rule(gpa, &fc, &shared, 11, false);
    defer off.deinit();
    var off8: i64 = 0;
    _ = try meanDepth(&off, &code, 120, 3, &off8);
    try std.testing.expect(at8 > off8);
}

test "adapt: an untried depth is priced from the window costs plus the nearest measured depth's excess" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    var on = rule(gpa, &fc, &shared, 11, true);
    defer on.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const w: Who = .{ .state = &st, .draft_room = 200, .finished = false, .forced = false };
    // nothing measured: the model alone
    try std.testing.expectApproxEqAbs(14.0 + 1.1 * 6.0 + 0.7 * 5.0, (try on.adaptCost(5, w)).?, 1e-9);
    try on.observeAdaptCost(3, trueVerify(3), 3, trueHead(3), false, .{}); // verify 1.5 ms past its model, head on it
    try on.observeAdaptCost(8, trueVerify(8) + 2.0, 8, trueHead(8) + 0.4, false, .{}); // 3.5 / 0.4 ms past them
    try std.testing.expectApproxEqAbs(trueMs(3), (try on.adaptCost(3, w)).?, 1e-9); // measured
    try std.testing.expectApproxEqAbs(trueMs(5), (try on.adaptCost(5, w)).?, 1e-9); // nearest: 3
    try std.testing.expectApproxEqAbs(trueMs(7) + 2.0 + 0.4, (try on.adaptCost(7, w)).?, 1e-9); // nearest: 8
    try std.testing.expect((try on.adaptCost(16, w)) == null); // no window cost past 16 rows
    // the first round (the prefill-to-decode switch) and an off rule keep nothing
    try on.observeAdaptCost(5, 99.0, 5, 99.0, true, .{});
    try std.testing.expectApproxEqAbs(trueMs(5), (try on.adaptCost(5, w)).?, 1e-9);
}

test "adapt: Model.depth_adapt reaches the engine's rule; off by default" {
    const gpa = std.testing.allocator;
    var c0 = try config.Config.init(gpa, .{ .exact_width = 12, .mtp = true, .speculate = true, .drafts = 11 }, 16, 15);
    defer c0.deinit(gpa);
    try std.testing.expect(!c0.depth_adapt);
    var c1 = try config.Config.init(gpa, .{ .exact_width = 12, .mtp = true, .speculate = true, .drafts = 11, .depth_adapt = true }, 16, 15);
    defer c1.deinit(gpa);
    try std.testing.expect(c1.depth_adapt);
    try std.testing.expectEqual(@as(u32, 11), c1.most_drafts);
}

test "adapt: pin and the draft room still bind" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    var on = rule(gpa, &fc, &shared, 11, true);
    defer on.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    for (0..50) |_| {
        const w: Who = .{ .state = &st, .draft_room = 5, .finished = false, .forced = false };
        const x = try on.depth(w);
        try std.testing.expect(x >= 1 and x <= 4);
        try on.observeDepth(w, x, x);
    }
    on.pin_most = true;
    try std.testing.expectEqual(@as(i64, 11), try on.depth(.{ .state = &st, .draft_room = 200, .finished = false, .forced = false }));
}

test "adapt: a depth's cost is its own verify plus its own head chain, whatever depth the next round drafts" {
    // engine.familyRound times a round's verify of d drafts and then the head call that drafts the NEXT round's d'.
    // Timed as one, depth d would be charged head(d'): under the +1 step (d' = d + 1) a deeper head, after a miss a
    // shallower one. The split ledger keys each part by its own depth.
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    var on = rule(gpa, &fc, &shared, 11, true);
    defer on.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const w: Who = .{ .state = &st, .draft_room = 200, .finished = false, .forced = false };
    // a steep head (5 ms a draft): the bias the review saw is big here
    const head = struct {
        fn ms(n: i64) f64 {
            return 5.0 * @as(f64, @floatFromInt(n));
        }
    };
    const picks = [_]i64{ 4, 5, 6, 7, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 9, 10, 11, 4, 5, 6 };
    var biased: Table = .{};
    defer biased.deinit(gpa);
    for (picks[0 .. picks.len - 1], picks[1..]) |dd, next| {
        try on.observeAdaptCost(dd, trueVerify(dd), next, head.ms(next), false, .{});
        const b = biased.get(dd);
        try biased.put(gpa, dd, if (b) |x| x + on.k.cost_rate * (trueVerify(dd) + head.ms(next) - x) else trueVerify(dd) + head.ms(next));
    }
    // every depth that both verified and drafted: exactly verify(d) + head(d)
    for ([_]i64{ 3, 4, 5, 6, 7 }) |dd| {
        try std.testing.expectApproxEqAbs(trueVerify(dd) + head.ms(dd), (try on.adaptCost(dd, w)).?, 1e-9);
        // the one-piece ledger charged the following round's head instead
        try std.testing.expect(@abs(biased.get(dd).? - (trueVerify(dd) + head.ms(dd))) > 1.0);
    }
    // the same rounds in another order: the same prices
    var on2 = rule(gpa, &fc, &shared, 11, true);
    defer on2.deinit();
    var i: usize = picks.len - 1;
    while (i > 0) : (i -= 1) try on2.observeAdaptCost(picks[i], trueVerify(picks[i]), picks[i - 1], head.ms(picks[i - 1]), false, .{});
    for ([_]i64{ 3, 4, 5, 6, 7 }) |dd| try std.testing.expectApproxEqAbs((try on.adaptCost(dd, w)).?, (try on2.adaptCost(dd, w)).?, 1e-9);
}

test "adapt: the full-accept step builds on the depth a round tried, not the rule's last pick" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    var on = rule(gpa, &fc, &shared, 11, true);
    defer on.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const w: Who = .{ .state = &st, .draft_room = 200, .finished = false, .forced = false };
    // a code-like reply climbs deep
    const code = [_]f64{ 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97 };
    var prng = std.Random.DefaultPrng.init(9);
    var x: i64 = 0;
    for (0..40) |_| {
        x = try on.depth(w);
        try on.observeDepth(w, x, kept(prng.random(), &code, x));
        try on.observeAdaptCost(x, trueVerify(x), x, trueHead(x), false, .{});
    }
    try std.testing.expect(st.?.last >= 6);
    // then a round drafted only 2 (a shared round's budget, a copy override) and kept both, and the acceptance
    // estimate is low: the next pick is at most 3 (2 + 1) or the rule's own, never last + 1
    for (st.?.q) |*q| q.* = 0.3;
    const last = st.?.last;
    try on.observeDepth(w, 2, 2);
    try std.testing.expect(st.?.full);
    try std.testing.expectEqual(@as(i64, 2), st.?.drafted);
    const next = try on.depth(w);
    try std.testing.expect(next != last + 1);
    try std.testing.expect(next <= 3);
}

var marks_seen: [std.enums.values(d.AdaptMark).len]u32 = @splat(0);
fn countMark(m: d.AdaptMark) void {
    marks_seen[@intFromEnum(m)] += 1;
}

test "adapt: PATH-RAN hook: adaptDepth's picks and the fallback are reported; nothing without adapt" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    try costs(gpa, &fc);
    const shared: Table = .{};
    marks_seen = @splat(0);
    d.adapt_ran = &countMark;
    defer d.adapt_ran = null;
    var off = rule(gpa, &fc, &shared, 11, false);
    defer off.deinit();
    var s0: ?State = null;
    defer if (s0) |*s| s.deinit(gpa);
    for (0..20) |_| _ = try off.depth(.{ .state = &s0, .draft_room = 200, .finished = false, .forced = false });
    const none: [marks_seen.len]u32 = @splat(0);
    try std.testing.expectEqualSlices(u32, &none, &marks_seen);
    var on = rule(gpa, &fc, &shared, 11, true);
    defer on.deinit();
    var s1: ?State = null;
    defer if (s1) |*s| s.deinit(gpa);
    const w: Who = .{ .state = &s1, .draft_room = 200, .finished = false, .forced = false };
    const code = [_]f64{ 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
    var prng = std.Random.DefaultPrng.init(4);
    for (0..30) |_| {
        const x = try on.depth(w);
        try on.observeDepth(w, x, kept(prng.random(), &code, x));
        try on.observeAdaptCost(x, trueVerify(x), x, trueHead(x), false, .{});
    }
    try std.testing.expect(marks_seen[@intFromEnum(d.AdaptMark.pick)] == 30);
    try std.testing.expect(marks_seen[@intFromEnum(d.AdaptMark.deep)] > 0);
    try std.testing.expect(marks_seen[@intFromEnum(d.AdaptMark.full_deeper)] > 0);
    try std.testing.expectEqual(@as(u32, 0), marks_seen[@intFromEnum(d.AdaptMark.fallback)]);
    // fn-adapt3: every round went into the ledger (none unsteady)
    try std.testing.expectEqual(@as(u32, 30), marks_seen[@intFromEnum(d.AdaptMark.ledger_kept)]);
    try std.testing.expectEqual(@as(u32, 0), marks_seen[@intFromEnum(d.AdaptMark.ledger_left)]);
    // a sampled stream under adapt: no adapt marks
    const before = marks_seen;
    var s2: ?State = null;
    defer if (s2) |*s| s.deinit(gpa);
    for (0..10) |_| _ = try on.depth(.{ .state = &s2, .draft_room = 200, .finished = false, .forced = false, .sampled = true });
    try std.testing.expectEqualSlices(u32, &before, &marks_seen);
    // adapt on but plain_guard decides: the fallback
    on.plain_guard = true;
    var s3: ?State = null;
    defer if (s3) |*s| s.deinit(gpa);
    _ = try on.depth(.{ .state = &s3, .draft_room = 200, .finished = false, .forced = false });
    try std.testing.expect(marks_seen[@intFromEnum(d.AdaptMark.fallback)] == 1);
}

/// A round's wall time as the XPU backend spends it: the verify (by the window's rows), then, once the round's head
/// call has run, its chain (5 ms a draft: steep, so a misattributed head shows).
const SplitClock = struct {
    target: *const @import("fake.zig").Fake,
    calls_at_start: usize = 0,
    const be = @import("backend.zig");
    fn start(ptr: *anyopaque) void {
        const c: *@This() = @ptrCast(@alignCast(ptr));
        c.calls_at_start = c.target.drafts_calls;
    }
    fn elapsed(ptr: *anyopaque, _: be.Mark) f64 {
        const c: *@This() = @ptrCast(@alignCast(ptr));
        var ms = 14.0 + 1.1 * @as(f64, @floatFromInt(c.target.last_rows));
        if (c.target.drafts_calls > c.calls_at_start) ms += 5.0 * @as(f64, @floatFromInt(c.target.last_depth));
        return ms;
    }
    fn clock(c: *@This()) be.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }
};

test "adapt: engine.familyRound's ledger keys a lone greedy round's verify by its drafts and its head call by the depth it drafted" {
    const gpa = std.testing.allocator;
    const fake = @import("fake.zig");
    const Engine = @import("engine.zig").Engine;
    const Stream = @import("stream.zig").Stream;
    var wc: [16]config.Cost = undefined;
    for (&wc, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 14.0 + 1.1 * @as(f64, @floatFromInt(w)) };
    var cfg = try config.Config.init(gpa, .{ .exact_width = 12, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 11, .depth_adapt = true, .mtp_step_ms = 5.0, .window_costs = &wc, .batch_rows = 16 }, 16, 15);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .head_accepts = 9 };
    defer target.deinit();
    var clock: SplitClock = .{ .target = &target };
    var e = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    try std.testing.expect(e.rule.adapt);
    var s = try Stream.init(gpa, .{ .id = "ledger", .prompt = &.{ 3, 1, 4, 1, 5 }, .max_new = 200 });
    defer s.deinit(gpa);
    try e.addStream(&s);
    var steps: usize = 0;
    while (e.activeCount() > 0 and steps < 4096) : (steps += 1) try e.step();
    try std.testing.expectEqual(@as(usize, 0), e.activeCount());
    // several depths ran, and each part is exactly its own: verify(d) = the d + 1 row window, head(d) = 5 ms a draft
    var verified: usize = 0;
    for (e.rule.adapt_verify.slots, 0..) |slot, dd| if (slot) |ms| {
        try std.testing.expectApproxEqAbs(14.0 + 1.1 * @as(f64, @floatFromInt(dd + 1)), ms, 1e-9);
        verified += 1;
    };
    var headed: usize = 0;
    for (e.rule.adapt_head.slots, 0..) |slot, dd| if (slot) |ms| {
        try std.testing.expectApproxEqAbs(5.0 * @as(f64, @floatFromInt(dd)), ms, 1e-9);
        headed += 1;
    };
    try std.testing.expect(verified >= 2);
    try std.testing.expect(headed >= 2);
}

/// fn-adapt3: SplitClock's rounds on a backend that records a graph at each shape's first use, as the XPU server does
/// without pre-recorded graphs: a verify of rows not seen before and a head call at a depth not seen before each take
/// 40 ms more and move the backend's unsteady count (Backend.unsteadyRuns).
const RecordingClock = struct {
    target: *const @import("fake.zig").Fake,
    calls_at_start: usize = 0,
    rounds_seen: usize = 0,
    calls_seen: usize = 0,
    rows_at: [64]?usize = @splat(null), // the verify (fake rounds) that first ran these rows
    depth_at: [64]?usize = @splat(null), // the draft call that first drafted this depth
    count: u64 = 0,
    const be = @import("backend.zig");
    fn update(c: *@This()) void {
        if (c.target.rounds != c.rounds_seen) {
            c.rounds_seen = c.target.rounds;
            if (c.rows_at[c.target.last_rows] == null) {
                c.rows_at[c.target.last_rows] = c.target.rounds;
                c.count += 1;
            }
        }
        if (c.target.drafts_calls != c.calls_seen) {
            c.calls_seen = c.target.drafts_calls;
            if (c.target.last_depth > 0 and c.depth_at[c.target.last_depth] == null) {
                c.depth_at[c.target.last_depth] = c.target.drafts_calls;
                c.count += 1;
            }
        }
    }
    fn start(ptr: *anyopaque) void {
        const c: *@This() = @ptrCast(@alignCast(ptr));
        c.update();
        c.calls_at_start = c.target.drafts_calls;
    }
    fn elapsed(ptr: *anyopaque, _: be.Mark) f64 {
        const c: *@This() = @ptrCast(@alignCast(ptr));
        c.update();
        var ms = 14.0 + 1.1 * @as(f64, @floatFromInt(c.target.last_rows));
        if (c.rows_at[c.target.last_rows] == c.target.rounds) ms += 40.0;
        if (c.target.drafts_calls > c.calls_at_start) {
            ms += 5.0 * @as(f64, @floatFromInt(c.target.last_depth));
            if (c.target.last_depth > 0 and c.depth_at[c.target.last_depth] == c.target.drafts_calls) ms += 40.0;
        }
        return ms;
    }
    fn clock(c: *@This()) be.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }
    var on: ?*@This() = null; // the backend's unsteady count reads the clock's bookkeeping
    fn unsteady(_: *anyopaque) u64 {
        const c = on.?;
        c.update();
        return c.count;
    }
};

test "adapt3: engine.familyRound leaves a part that recorded a graph out of the ledger; without the count the recordings land in it" {
    const gpa = std.testing.allocator;
    const fake = @import("fake.zig");
    const Engine = @import("engine.zig").Engine;
    const Stream = @import("stream.zig").Stream;
    var wc: [16]config.Cost = undefined;
    for (&wc, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 14.0 + 1.1 * @as(f64, @floatFromInt(w)) };
    var cfg = try config.Config.init(gpa, .{ .exact_width = 12, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 11, .depth_adapt = true, .mtp_step_ms = 5.0, .window_costs = &wc, .batch_rows = 16 }, 16, 15);
    defer cfg.deinit(gpa);
    for ([_]bool{ true, false }) |counted| {
        var target: fake.Fake = .{ .gpa = gpa, .head_accepts = 9 };
        defer target.deinit();
        var clock: RecordingClock = .{ .target = &target };
        RecordingClock.on = &clock;
        defer RecordingClock.on = null;
        var b = target.backend();
        var vt = b.vtable.*;
        if (counted) vt.unsteady_runs = RecordingClock.unsteady;
        b.vtable = &vt;
        var e = Engine.init(gpa, &cfg, b, clock.clock());
        defer e.deinit();
        var s = try Stream.init(gpa, .{ .id = "rec", .prompt = &.{ 3, 1, 4, 1, 5 }, .max_new = 200 });
        defer s.deinit(gpa);
        try e.addStream(&s);
        var steps: usize = 0;
        while (e.activeCount() > 0 and steps < 4096) : (steps += 1) try e.step();
        try std.testing.expectEqual(@as(usize, 0), e.activeCount());
        try std.testing.expect(clock.count >= 4); // several shapes recorded while it ran
        // each ledger entry exactly its clean cost (counted), or some carry the recordings' 40 ms (not counted)
        var off_by: f64 = 0;
        var entries: usize = 0;
        for (e.rule.adapt_verify.slots, 0..) |slot, dd| if (slot) |ms| {
            off_by = @max(off_by, @abs(ms - (14.0 + 1.1 * @as(f64, @floatFromInt(dd + 1)))));
            entries += 1;
        };
        for (e.rule.adapt_head.slots, 0..) |slot, dd| if (slot) |ms| {
            off_by = @max(off_by, @abs(ms - 5.0 * @as(f64, @floatFromInt(dd))));
            entries += 1;
        };
        if (std.c.getenv("ADAPT2_REPLAY_PRINT") != null) std.debug.print("\n[engine, unsteady count {s}] recordings {d}, ledger rounds kept {d}, left out {d} (verify {d}, head {d}), entries {d}, largest error {d:.2} ms\n", .{ if (counted) "on" else "off", clock.count, e.rule.adapt_kept_rounds, e.rule.adapt_left_rounds, e.rule.adapt_left_verify, e.rule.adapt_left_head, entries, off_by });
        try std.testing.expect(entries >= 2);
        if (counted) {
            try std.testing.expect(off_by < 1e-9);
            try std.testing.expect(e.rule.adapt_left_rounds > 0);
            try std.testing.expect(e.rule.adapt_left_verify + e.rule.adapt_left_head >= e.rule.adapt_left_rounds);
            try std.testing.expect(e.rule.adapt_kept_rounds > e.rule.adapt_left_rounds);
        } else {
            try std.testing.expect(off_by > 5.0);
            try std.testing.expectEqual(@as(u64, 0), e.rule.adapt_left_rounds);
        }
    }
}

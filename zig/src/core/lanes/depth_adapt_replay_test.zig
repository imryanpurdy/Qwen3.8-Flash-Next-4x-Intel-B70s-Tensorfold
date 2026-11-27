//! fn-adapt2: a CPU replay of Rule.adapt on the depth window's replies (Nov 26; its gates.txt / window2.log MEASURE
//! lines and the per-reply seconds in srv/*/greedy.json, code_g.json, tool_g.json). The window wrote no trail lines, so
//! each reply is modelled: its drafts land with one rate for drafts 1-3 (from the depth-3 arm's tokens a round) and
//! another for drafts 4 and past (from the deep arms' tokens a round under their own depth histograms: with rounds
//! independent, a round's tokens depend on its depth alone, whatever rule chose it). Every rule replays the same text
//! (the reply's runs of landing drafts are drawn once per position: greedy replies are identical under every rule).
//! Round costs: the window's verify+keep curve with 0.62 ms a head draft, and the round ms regressed from the replies'
//! seconds (prose: by depth; code and tool: a line). The rule runs as engine.familyRound drives it: observeDepth after
//! each verify, the head call's pick, the split ledger (verify by the drafts verified, head by the depth drafted).
const std = @import("std");
const d = @import("depth.zig");
const Rule = d.Rule;
const State = d.State;
const Who = d.Who;
const Table = @import("table.zig").Table;
const config = @import("config.zig");

const prior = config.default_prior;
const most_drafts = 11;

/// A reply: drafts 1-3 land at `a` (while the ones before them landed), drafts 4 and past at `b`; `n` tokens past the
/// first (the prefill's).
const Reply = struct { a: f64, b: f64, n: usize };

/// The window's 12 API prose topics (api_greedy, 256 tokens), in its order.
const prose = [_]Reply{
    .{ .a = 0.8420, .b = 0.6133, .n = 255 }, // hash maps
    .{ .a = 0.7732, .b = 0.4587, .n = 255 }, // the French Revolution
    .{ .a = 0.6850, .b = 0.7710, .n = 255 }, // sourdough bread
    .{ .a = 0.7953, .b = 0.5836, .n = 255 }, // TCP congestion control
    .{ .a = 0.8925, .b = 0.6957, .n = 255 }, // photosynthesis
    .{ .a = 0.6724, .b = 0.6278, .n = 255 }, // the Roman aqueducts
    .{ .a = 0.7176, .b = 0.6051, .n = 255 }, // B-trees
    .{ .a = 0.7243, .b = 0.5679, .n = 255 }, // how vaccines work
    .{ .a = 0.7805, .b = 0.5904, .n = 255 }, // the water cycle
    .{ .a = 0.7879, .b = 0.5319, .n = 255 }, // public-key cryptography
    .{ .a = 0.7953, .b = 0.5286, .n = 255 }, // plate tectonics
    .{ .a = 0.7660, .b = 0.3684, .n = 255 }, // how a compiler works
};
const code = [_]Reply{.{ .a = 0.9884, .b = 0.8484, .n = 511 }}; // pcode.txt, 512 tokens
const tool = [_]Reply{.{ .a = 1.0, .b = 0.9838, .n = 767 }}; // ptool.txt, 768 tokens

const Class = enum { prose, code, tool };
const World = enum { curve, served };

/// The depth window's verify+keep ms by rows (rows 1: the 14.3 ms plain step), linear between.
fn curveVerify(rows: i64) f64 {
    const xs = [_]f64{ 1, 4, 6, 8, 12, 16 };
    const ys = [_]f64{ 14.3, 16.3, 18.7, 23.4, 22.8, 25.4 };
    const x: f64 = @floatFromInt(rows);
    for (xs[0 .. xs.len - 1], xs[1..], ys[0 .. ys.len - 1], ys[1..]) |x0, x1, y0, y1| {
        if (x >= x0 and x <= x1) return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
    }
    unreachable;
}

/// A round at `depth` drafts: the head chain's ms (it drafts them) and the verify's (their window, then keep).
fn headMs(w: World, depth: i64) f64 {
    return @as(f64, if (w == .curve) 0.62 else 0.60) * @as(f64, @floatFromInt(depth));
}
fn verifyMs(w: World, c: Class, depth: i64) f64 {
    if (w == .curve) return curveVerify(depth + 1);
    const served = [_]f64{ 13.79, 15.52, 16.83, 18.32, 19.83, 22.68, 24.63 }; // prose, depths 1-7
    const round: f64 = switch (c) {
        // depth 0 (the load table's one-row window): the line through the prose replies, 12.29 + 1.60 a draft
        .prose => if (depth == 0) 12.29 else if (depth <= 7) served[@intCast(depth - 1)] else served[6] + 1.6 * @as(f64, @floatFromInt(depth - 7)),
        .code => 13.52 + 1.622 * @as(f64, @floatFromInt(depth)),
        .tool => 13.885 + 1.521 * @as(f64, @floatFromInt(depth)),
    };
    return round - headMs(w, depth);
}

/// fn-adapt3: graphs recorded on first use, as a server without pre-recorded graphs serves (fn-adapt2's window). A
/// verify at a depth first seen (its trunk step's rows) costs `verify_ms` more, a head call at a depth first seen (or,
/// `head_rows`, a (depth, rows absorbed) first seen: the head's graphs key on both) `head_ms` more, once per rule (the
/// server's graphs outlive a reply, as its ledger does). `flag`: the round tells the ledger which parts recorded
/// (fn-adapt3's Unsteady); else the recording time is fed to it (fn-adapt2).
const Rec = struct {
    verify_ms: f64 = 0,
    head_ms: f64 = 0,
    head_rows: bool = false,
    flag: bool = false,
    seen_v: [most_drafts + 1]bool = @splat(false),
    seen_h: [most_drafts + 1][most_drafts + 2]bool = @splat(@splat(false)),
    fn verify(r: *Rec, depth: i64) bool {
        if (r.verify_ms == 0) return false;
        const at: usize = @intCast(depth);
        defer r.seen_v[at] = true;
        return !r.seen_v[at];
    }
    fn head(r: *Rec, depth: i64, rows: i64) bool {
        if (r.head_ms == 0 or depth <= 0) return false;
        const row: usize = if (r.head_rows) @intCast(rows) else 0;
        const at: usize = @intCast(depth);
        defer r.seen_h[at][row] = true;
        return !r.seen_h[at][row];
    }
};

const Result = struct {
    tokens: f64 = 0,
    ms: f64 = 0,
    hist: [most_drafts + 1]u64 = @splat(0),
    recorded: u64 = 0, // ledger rounds (past a reply's first) with a part that recorded
    left: u64 = 0, // the rule's adapt_left_rounds, summed over seeds
    rec_ms: f64 = 0, // the recording time paid (in `ms`): once a server, so one reply of code pays every depth's
    fn steady(r: Result) f64 { // tokens a ms past the recordings: the rate the ledger's picks give once recorded
        return r.tokens / (r.ms - r.rec_ms);
    }
    fn rate(r: Result) f64 {
        return r.tokens / r.ms;
    }
    fn share(r: Result, depth: usize) f64 {
        var n: u64 = 0;
        for (r.hist) |h| n += h;
        return @as(f64, @floatFromInt(r.hist[depth])) / @as(f64, @floatFromInt(n));
    }
    fn mean(r: Result) f64 {
        var n: u64 = 0;
        var s: u64 = 0;
        for (r.hist, 0..) |h, k| {
            n += h;
            s += h * k;
        }
        return @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(n));
    }
};

/// One reply under `r` (a fresh stream on the engine's rule: the cost ledger carries over, as on a server), or at a
/// fixed depth (r null).
fn reply(r: ?*Rule, w: World, c: Class, rep: Reply, runs: []const u8, fixed: i64, rec: *Rec, out: *Result) !void {
    var st: ?State = null;
    defer if (st) |*s| s.deinit(r.?.gpa);
    var left: i64 = @intCast(rep.n);
    var pos: usize = 0;
    const S = struct {
        fn pick(rr: ?*Rule, state: *?State, room: i64, fx: i64) !i64 {
            if (rr) |rule| return rule.depth(.{ .state = state, .draft_room = room, .finished = false, .forced = false });
            return @min(fx, @max(1, room - 1));
        }
    };
    var depth = try S.pick(r, &st, left, fixed);
    out.ms += headMs(w, depth); // the opening's head call (not a ledger round)
    if (rec.head(depth, 1)) {
        out.ms += rec.head_ms;
        out.rec_ms += rec.head_ms;
    }
    var first = true;
    while (left > 0) {
        const kept: i64 = @min(@as(i64, runs[pos]), depth);
        pos += @intCast(kept + 1);
        left -= @min(kept + 1, left);
        out.hist[@intCast(depth)] += 1;
        var unsteady: d.Unsteady = .{};
        var v = verifyMs(w, c, depth);
        if (rec.verify(depth)) {
            v += rec.verify_ms;
            out.rec_ms += rec.verify_ms;
            unsteady.verify = true;
        }
        out.ms += v;
        const who: Who = .{ .state = &st, .draft_room = left, .finished = false, .forced = false };
        if (r) |rule| try rule.observeDepth(who, depth, kept);
        if (left <= 0) break;
        const next = try S.pick(r, &st, left, fixed);
        var h = headMs(w, next);
        if (rec.head(next, kept + 1)) {
            h += rec.head_ms;
            out.rec_ms += rec.head_ms;
            unsteady.head = true;
        }
        out.ms += h;
        if (!first and (unsteady.verify or unsteady.head)) out.recorded += 1;
        if (r) |rule| try rule.observeAdaptCost(depth, v, next, h, first, if (rec.flag) unsteady else .{});
        first = false;
        depth = next;
    }
    out.tokens += @floatFromInt(rep.n);
}

/// Every reply of a class, `seeds` times over, under one rule (null: fixed depth 3), each seed's rule fresh.
fn replay(gpa: std.mem.Allocator, k: ?d.Constants, w: World, c: Class, seeds: u64) !Result {
    return replayRec(gpa, k, w, c, seeds, .{});
}

/// replay in a recording world (`world`'s costs and flag; its seen sets fresh for each seed's rule).
fn replayRec(gpa: std.mem.Allocator, k: ?d.Constants, w: World, c: Class, seeds: u64, world: Rec) !Result {
    const reps: []const Reply = switch (c) {
        .prose => &prose,
        .code => &code,
        .tool => &tool,
    };
    var fc: Table = .{};
    defer fc.deinit(gpa);
    // the load-time window costs: each width's verify, best of three (a little under the served rounds)
    for (1..13) |rows| try fc.put(gpa, @intCast(rows), verifyMs(w, c, @as(i64, @intCast(rows)) - 1) - 0.3);
    const shared: Table = .{};
    var out: Result = .{};
    var runs: [800]u8 = undefined;
    for (0..seeds) |seed| {
        var rule: Rule = .{ .gpa = gpa, .prior = &prior, .most_drafts = most_drafts, .sampled_most = 3, .shared_most = 3, .adapt = true, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.60, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
        if (k) |kk| rule.k = kk;
        defer rule.deinit();
        var rec = world;
        for (reps, 0..) |rep, i| {
            // the reply's text as the head sees it: from each position, the drafts that land (the same for every rule)
            var prng = std.Random.DefaultPrng.init(seed * 1000 + i + 7);
            const rng = prng.random();
            for (runs[0 .. rep.n + 1]) |*l| {
                var n: u8 = 0;
                while (n < most_drafts and rng.float(f64) < (if (n < 3) rep.a else rep.b)) n += 1;
                l.* = n;
            }
            try reply(if (k != null) &rule else null, w, c, rep, runs[0 .. rep.n + 1], 3, &rec, &out);
        }
        out.left += rule.adapt_left_rounds;
    }
    return out;
}

/// fn-depth's rule (8281b079b): a strict argmax, the unpriced full-accept step, the ~5-round estimate.
const fn_depth: d.Constants = .{ .adapt_rate = 0.2, .adapt_margin = 0.0, .adapt_priced_step = false, .adapt_home_every = 0 };

test "adapt2 replay: prose keeps fixed depth 3's tokens a ms where fn-depth's rule lost; code and tool keep fn-depth's depth" {
    const gpa = std.testing.allocator;
    const seeds = 24;
    for ([_]World{ .curve, .served }) |w| {
        const p3 = try replay(gpa, null, w, .prose, seeds);
        const p_old = try replay(gpa, fn_depth, w, .prose, seeds);
        const p_new = try replay(gpa, .{}, w, .prose, seeds);
        const c3 = try replay(gpa, null, w, .code, seeds);
        const c_old = try replay(gpa, fn_depth, w, .code, seeds);
        const c_new = try replay(gpa, .{}, w, .code, seeds);
        const t3 = try replay(gpa, null, w, .tool, seeds);
        const t_old = try replay(gpa, fn_depth, w, .tool, seeds);
        const t_new = try replay(gpa, .{}, w, .tool, seeds);
        if (std.c.getenv("ADAPT2_REPLAY_PRINT") != null) {
            std.debug.print("\n[{s}] prose: fixed 3 {d:.2} tok/s; fn-depth {d:.2} ({d:.2}%, depth {d:.2}, at 3 {d:.0}%); adapt2 {d:.2} ({d:.2}%, depth {d:.2}, at 3 {d:.0}%)\n", .{ @tagName(w), p3.rate() * 1e3, p_old.rate() * 1e3, (p_old.rate() / p3.rate() - 1) * 100, p_old.mean(), p_old.share(3) * 100, p_new.rate() * 1e3, (p_new.rate() / p3.rate() - 1) * 100, p_new.mean(), p_new.share(3) * 100 });
            std.debug.print("[{s}] code: fixed 3 {d:.2}; fn-depth {d:.2} (depth {d:.2}); adapt2 {d:.2} (depth {d:.2}, {d:.2}% vs fn-depth)\n", .{ @tagName(w), c3.rate() * 1e3, c_old.rate() * 1e3, c_old.mean(), c_new.rate() * 1e3, c_new.mean(), (c_new.rate() / c_old.rate() - 1) * 100 });
            std.debug.print("[{s}] tool: fixed 3 {d:.2}; fn-depth {d:.2} (depth {d:.2}); adapt2 {d:.2} (depth {d:.2}, {d:.2}% vs fn-depth)\n", .{ @tagName(w), t3.rate() * 1e3, t_old.rate() * 1e3, t_old.mean(), t_new.rate() * 1e3, t_new.mean(), (t_new.rate() / t_old.rate() - 1) * 100 });
            std.debug.print("[{s}] prose depths fn-depth", .{@tagName(w)});
            for (p_old.hist, 0..) |h, k| if (h > 0) std.debug.print(" {d}:{d:.0}%", .{ k, p_old.share(k) * 100 });
            std.debug.print(" | adapt2", .{});
            for (p_new.hist, 0..) |h, k| if (h > 0) std.debug.print(" {d}:{d:.0}%", .{ k, p_new.share(k) * 100 });
            std.debug.print("\n", .{});
        }
        // the window's failure, reproduced: fn-depth's rule drafts ~3.7 deep on prose and loses to depth 3
        try std.testing.expect(p_old.mean() > 3.5);
        try std.testing.expect(p_old.rate() < p3.rate() * 0.995);
        // the fix: depth 3 most rounds, and within the replay's noise of fixed 3 (served: at or above it)
        try std.testing.expect(p_new.share(3) > 0.6);
        try std.testing.expect(p_new.rate() > p_old.rate() * 1.007);
        try std.testing.expect(p_new.rate() >= p3.rate() * @as(f64, if (w == .served) 1.0 else 0.996));
        // code and tool: still deep, within 1.5 % of fn-depth's rule, far past depth 3
        try std.testing.expect(c_new.mean() > 6.0 and t_new.mean() > 9.5);
        try std.testing.expect(c_new.rate() >= c_old.rate() * 0.985);
        try std.testing.expect(t_new.rate() >= t_old.rate() * 0.985);
        try std.testing.expect(c_new.rate() > c3.rate() * 1.12 and t_new.rate() > t3.rate() * 1.5);
    }
}

/// fn-depth 8281b079b's adaptDepth, read-only on a stream's state (its round count before this pick).
fn fnDepthPick(r: *Rule, st: *const State, who: Who, most: i64) !i64 {
    var best: i64 = 1;
    var best_rate: f64 = -1.0;
    var expected: f64 = 1.0;
    var run: f64 = 1.0;
    var dd: i64 = 1;
    while (dd <= most) : (dd += 1) {
        const cost = (try r.adaptCost(dd, who)) orelse break;
        const at: usize = @intCast(dd - 1);
        run *= if (at < st.q.len) st.q[at] else st.q[st.q.len - 1];
        expected += run;
        if (cost > 0 and expected / cost > best_rate) {
            best = dd;
            best_rate = expected / cost;
        }
    }
    if (st.full and st.drafted >= best and st.drafted < most) return st.drafted + 1;
    if (best < most and (st.rounds + 1) % r.k.depth_probe_every == 0) best += 1;
    return best;
}

test "adapt2: margin 0, an unpriced step and adapt_rate 0.2 are fn-depth's rule, pick for pick" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    for (1..13) |rows| try fc.put(gpa, @intCast(rows), verifyMs(.curve, .prose, @as(i64, @intCast(rows)) - 1) - 0.3);
    const shared: Table = .{};
    var rule: Rule = .{ .gpa = gpa, .k = fn_depth, .prior = &prior, .most_drafts = most_drafts, .sampled_most = 3, .shared_most = 3, .adapt = true, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.60, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
    defer rule.deinit();
    var prng = std.Random.DefaultPrng.init(21);
    const rng = prng.random();
    var picks: [most_drafts + 1]u32 = @splat(0);
    for ([_]Reply{ prose[0], prose[11], code[0], tool[0] }) |rep| {
        var st: ?State = null;
        defer if (st) |*s| s.deinit(gpa);
        var prev: i64 = 0;
        for (0..300) |i| {
            const who: Who = .{ .state = &st, .draft_room = 4000, .finished = false, .forced = false };
            const want: ?i64 = if (st) |*s| try fnDepthPick(&rule, s, who, most_drafts) else null;
            const x = try rule.depth(who);
            if (want) |wv| try std.testing.expectEqual(wv, x);
            picks[@intCast(x)] += 1;
            var kept: i64 = 0;
            while (kept < x and rng.float(f64) < (if (kept < 3) rep.a else rep.b)) kept += 1;
            try rule.observeDepth(who, x, kept);
            if (i > 0) try rule.observeAdaptCost(prev, verifyMs(.curve, .prose, prev) + 0.2 * rng.float(f64), x, headMs(.curve, x), false, .{});
            prev = x;
        }
    }
    var depths: u32 = 0; // the sequence went through many depths: the comparison covered the step and the probe
    for (picks) |n| depths += @intFromBool(n > 0);
    try std.testing.expect(depths >= 6);
}

test "adapt2: a depth other than home must beat home's rate by the margin; a full accept steps only when the step pays" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    for (1..13) |rows| try fc.put(gpa, @intCast(rows), verifyMs(.curve, .prose, @as(i64, @intCast(rows)) - 1) - 0.3);
    const shared: Table = .{};
    var rule: Rule = .{ .gpa = gpa, .prior = &prior, .most_drafts = most_drafts, .sampled_most = 3, .shared_most = 3, .adapt = true, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.60, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
    defer rule.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const who: Who = .{ .state = &st, .draft_room = 4000, .finished = false, .forced = false };
    _ = try rule.depth(who); // makes the state (round 1)
    const q = st.?.q;
    // a flat prose surface: every draft at 0.75. The strict argmax is 4 by under the margin: 3 is held
    @memset(q, 0.75);
    var off = rule;
    off.k = fn_depth;
    try std.testing.expectEqual(@as(i64, 4), try fnDepthPick(&off, &st.?, who, most_drafts));
    try std.testing.expectEqual(@as(i64, 3), try rule.depth(who));
    // ... and after a round that kept all 3, depth 4 does not beat 3 by the margin: no step (fn-depth: 4)
    st.?.full = true;
    st.?.drafted = 3;
    try std.testing.expectEqual(@as(i64, 4), try fnDepthPick(&off, &st.?, who, most_drafts));
    try std.testing.expectEqual(@as(i64, 3), try rule.depth(who));
    // code: drafts land at 0.97: deeper pays far past the margin, and a full accept steps one past the pick
    @memset(q, 0.97);
    const deep = try rule.depth(who);
    try std.testing.expect(deep > 6);
    st.?.full = true;
    st.?.drafted = deep;
    if (deep < most_drafts) try std.testing.expectEqual(deep + 1, try rule.depth(who));
    // a shallower depth must beat home by the margin too: draft 3 at 0.23 tips the argmax to 2, by under the margin
    @memset(q, 0.8);
    q[2] = 0.23;
    q[3] = 0.3;
    try std.testing.expectEqual(@as(i64, 2), try fnDepthPick(&off, &st.?, who, most_drafts));
    try std.testing.expectEqual(@as(i64, 3), try rule.depth(who));
}

/// fn-adapt2's rule as its window ran it: no home refresh (fn-adapt3's adapt_home_every off).
const adapt2: d.Constants = .{ .adapt_home_every = 0 };

fn printArm(name: []const u8, x: Result, base: Result) void {
    std.debug.print("  {s}: {d:.2} tok/s ({d:.2}% vs fixed 3; past the recordings {d:.2}%), depth {d:.2}, at 3 {d:.0}%, recorded rounds {d}, left out {d} |", .{ name, x.rate() * 1e3, (x.rate() / base.rate() - 1) * 100, (x.steady() / base.steady() - 1) * 100, x.mean(), x.share(3) * 100, x.recorded, x.left });
    for (x.hist, 0..) |h, k| if (h > 0) std.debug.print(" {d}:{d:.0}%", .{ k, x.share(k) * 100 });
    std.debug.print("\n", .{});
}

test "adapt3 replay: the first round at each depth +40 ms (a graph recorded): fed to the ledger prose goes deep; left out, prose stays home and code / tool stay deep" {
    const gpa = std.testing.allocator;
    const seeds = 24;
    // the task's world: the first verify and the first head call at each depth record (+40 ms each), once a rule
    const fed: Rec = .{ .verify_ms = 40, .head_ms = 40 };
    const flagged: Rec = .{ .verify_ms = 40, .head_ms = 40, .flag = true };
    // fn-adapt2's window as served: a trunk step ~15 ms, a head chain ~4 ms, head graphs keyed by depth and rows
    const served_fed: Rec = .{ .verify_ms = 15, .head_ms = 4, .head_rows = true };
    const served_flagged: Rec = .{ .verify_ms = 15, .head_ms = 4, .head_rows = true, .flag = true };
    for ([_]World{ .curve, .served }) |w| {
        for ([_][2]Rec{ .{ fed, flagged }, .{ served_fed, served_flagged } }, 0..) |pair, wi| {
            const p3 = try replayRec(gpa, null, w, .prose, seeds, pair[0]); // fixed depth 3 pays its own recordings
            const p_a2 = try replayRec(gpa, adapt2, w, .prose, seeds, pair[0]);
            const p_new = try replayRec(gpa, .{}, w, .prose, seeds, pair[1]);
            const p_flag = try replayRec(gpa, adapt2, w, .prose, seeds, pair[1]);
            const p_probe = try replayRec(gpa, .{}, w, .prose, seeds, pair[0]);
            const c3 = try replayRec(gpa, null, w, .code, seeds, pair[0]);
            const c_a2 = try replayRec(gpa, adapt2, w, .code, seeds, pair[0]);
            const c_clean = try replay(gpa, .{}, w, .code, seeds); // no recordings at all
            const c_new = try replayRec(gpa, .{}, w, .code, seeds, pair[1]);
            const t3 = try replayRec(gpa, null, w, .tool, seeds, pair[0]);
            const t_a2 = try replayRec(gpa, adapt2, w, .tool, seeds, pair[0]);
            const t_clean = try replay(gpa, .{}, w, .tool, seeds);
            const t_new = try replayRec(gpa, .{}, w, .tool, seeds, pair[1]);
            if (std.c.getenv("ADAPT2_REPLAY_PRINT") != null) {
                std.debug.print("\n[{s}, {s}] prose:\n", .{ @tagName(w), if (wi == 0) "+40 ms a depth" else "served: +15 trunk, +4 head by rows" });
                printArm("fixed 3   ", p3, p3);
                printArm("adapt2 fed", p_a2, p3);
                printArm("adapt3    ", p_new, p3);
                printArm("flag only ", p_flag, p3);
                printArm("probe only", p_probe, p3);
                std.debug.print("  code (past the recordings): fixed 3 {d:.2}; adapt2 fed {d:.2} (depth {d:.2}); adapt3 {d:.2} (depth {d:.2}); adapt3 with no recordings {d:.2} (depth {d:.2})\n", .{ c3.steady() * 1e3, c_a2.steady() * 1e3, c_a2.mean(), c_new.steady() * 1e3, c_new.mean(), c_clean.rate() * 1e3, c_clean.mean() });
                std.debug.print("  tool (past the recordings): fixed 3 {d:.2}; adapt2 fed {d:.2} (depth {d:.2}); adapt3 {d:.2} (depth {d:.2}); adapt3 with no recordings {d:.2} (depth {d:.2})\n", .{ t3.steady() * 1e3, t_a2.steady() * 1e3, t_a2.mean(), t_new.steady() * 1e3, t_new.mean(), t_clean.rate() * 1e3, t_clean.mean() });
            }
            // the window's failure, reproduced where the costs are the served ones: recording time fed to the ledger
            // (a depth's first observation is its cost outright, kept until it runs again) holds prose off home depth 3
            if (w == .served) {
                try std.testing.expect(p_a2.share(3) < 0.75);
                try std.testing.expect(p_a2.rate() < p3.rate() * 0.99);
            }
            try std.testing.expectEqual(@as(u64, 0), p_a2.left);
            // the fix: every round that recorded stays out of the ledger (and only those); prose at home most rounds,
            // at or above adapt2's rate (the curve world never left home: within the exploration's recording time)
            try std.testing.expectEqual(p_new.recorded, p_new.left);
            try std.testing.expectEqual(p_flag.recorded, p_flag.left);
            try std.testing.expect(p_new.share(3) > 0.7 and p_flag.share(3) > 0.7);
            try std.testing.expect(p_new.rate() >= p_a2.rate() * @as(f64, if (w == .served) 1.005 else 0.995));
            // the home refresh alone (recordings fed): it re-measures the home cost the lock-in kept
            if (w == .served) try std.testing.expect(p_probe.rate() > p_a2.rate() and p_probe.share(3) > p_a2.share(3));
            // code and tool: still deep, the depth they reach with no recordings, at least adapt2's steady rate in this
            // world (fed, adapt2 holds code near 3: the recordings price every deeper depth high)
            try std.testing.expect(c_new.mean() > 6.0 and t_new.mean() > 9.5);
            try std.testing.expect(@abs(c_new.mean() - c_clean.mean()) < 0.3 and @abs(t_new.mean() - t_clean.mean()) < 0.3);
            try std.testing.expect(c_new.steady() >= c_a2.steady() * 0.985 and t_new.steady() >= t_a2.steady() * 0.985);
            try std.testing.expect(c_new.steady() >= c_clean.rate() * 0.985 and t_new.steady() >= t_clean.rate() * 0.985);
            try std.testing.expect(c_clean.rate() > c3.rate() * 1.12 and t_clean.rate() > t3.rate() * 1.5);
        }
    }
}

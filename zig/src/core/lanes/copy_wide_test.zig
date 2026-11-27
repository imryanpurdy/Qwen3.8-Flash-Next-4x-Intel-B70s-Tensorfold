//! fn-copywide: TF_FLASH_COPY=alt's lane facts (root copies, greedy only, plain_streams 16) on the fake target. A
//! 16-stream batch looks no copy up in its rounds, asks no copy absorb and drafts exactly as with copies off; a lone
//! code-like stream still copies (its trace pinned from fn-adapt3 25a47058e, before the change).
const std = @import("std");
const cfg = @import("config.zig");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const be = @import("backend.zig");
const fake = @import("fake.zig");
const Suffix = @import("proposer.zig").SuffixLookup;
const Proposer = @import("proposer.zig").Proposer;
const a = std.testing.allocator;

/// The server's facts (xpu_flash_lanes.zig facts()) with the MTP head, copies alt (on) or off; 16 slots.
fn model(copies: bool, costs: []const cfg.Cost) cfg.Model {
    var m: cfg.Model = .{ .exact_width = 4, .copy_drafts = false, .plain_share = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 3, .sampled_depth = 3, .shared_depth = 3, .mtp_step_ms = 0.5, .draft_streams = true, .plain_streams = 16, .window_costs = costs, .hidden_rows = true, .streams_exact = true, .batch_rows = 16, .max_streams = 16, .lone_copies = false };
    if (copies) {
        m.exact_width = 12;
        m.copy_drafts = true;
        m.lone_copies = true;
        m.root_copies = true;
        m.copy_match = 8;
        m.greedy_copies = true;
        m.copy_chains = true;
    }
    return m;
}

/// What the engine asked the target, in order: every verify's window rows and every draft request.
const Trace = struct {
    windows: std.ArrayList(u32) = .empty, // per verify: its window count, then each window's rows
    asks: std.ArrayList(u32) = .empty, // per draft call: its request count, then each request's depth
    copied: usize = 0, // draft requests flagged copied
    copied_in_rounds: usize = 0, // of those, past the streams' admission
    lookups: usize = 0, // proposer calls (propose, propose_after) past admission
    lookups_open: usize = 0, // at admission (each stream's first draft)
    widest_call: usize = 0,
    fn deinit(t: *Trace) void {
        t.windows.deinit(a);
        t.asks.deinit(a);
    }
};

const Watch = struct {
    var inner_verify: *const fn (*anyopaque, []const be.Window, []be.Verified) anyerror!void = undefined;
    var inner_draft: *const fn (*anyopaque, []const be.DraftRequest) anyerror!void = undefined;
    var trace: *Trace = undefined;
    var rounds = false; // admission done: rounds from here
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        try trace.windows.append(a, @intCast(windows.len));
        for (windows) |w| try trace.windows.append(a, @intCast(w.rows()));
        try inner_verify(ptr, windows, out);
    }
    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        if (rounds) {
            try trace.asks.append(a, @intCast(requests.len));
            for (requests) |r| try trace.asks.append(a, r.depth);
            trace.widest_call = @max(trace.widest_call, requests.len);
        }
        for (requests) |r| if (r.copied) {
            if (r.depth != 0) return error.CopiedWithDrafts;
            trace.copied += 1;
            if (rounds) trace.copied_in_rounds += 1;
        };
        try inner_draft(ptr, requests);
    }
};

/// A SuffixLookup whose calls are counted (the copy path's host lookups).
const Counted = struct {
    inner: Suffix,
    fn proposer(c: *Counted) Proposer {
        return .{ .ptr = c, .vtable = &vtable };
    }
    const vtable: Proposer.VTable = .{ .propose = propose, .propose_after = after, .last_match = lastMatch, .last_end = lastEnd, .observe = observe };
    fn self(p: *anyopaque) *Counted {
        return @ptrCast(@alignCast(p));
    }
    fn count() void {
        if (Watch.rounds) Watch.trace.lookups += 1 else Watch.trace.lookups_open += 1;
    }
    fn propose(p: *anyopaque, context: []const u32, most: i64) anyerror![]const u32 {
        count();
        return self(p).inner.propose(context, most);
    }
    fn after(p: *anyopaque, history: []const u32, tail: []const u32, most: i64) anyerror![]const u32 {
        count();
        return self(p).inner.proposeAfter(history, tail, most);
    }
    fn lastMatch(p: *anyopaque) i64 {
        return self(p).inner.last_match;
    }
    fn lastEnd(p: *anyopaque) usize {
        return self(p).inner.last_end;
    }
    fn observe(p: *anyopaque, proposed: i64, accepted: i64) void {
        self(p).inner.observe(proposed, accepted) catch {};
    }
};

const Run = struct { n: usize, copies: bool, sampled: bool = false, repeats: bool, max_new: u32 = 96, min_match: i64 = 3 };
const Out = struct { trace: Trace, tokens: [16][]u32, n: usize };

fn freeOut(o: *Out) void {
    o.trace.deinit();
    for (o.tokens[0..o.n]) |t| a.free(t);
}

/// `repeats`: a code-like prompt (a 3-token cycle) the target goes on repeating, which the lookup matches; otherwise
/// no context repeats an 8-token run.
fn run(r: Run) !Out {
    var costs: [16]cfg.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 4 + 0.1 * @as(f64, @floatFromInt(w)) };
    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = if (r.repeats) @intCast(11 + i % 3) else @intCast((i * 7919 + 101) % 997 + 1000);
    var target: fake.Fake = .{ .gpa = a, .probe_prompt = prompt.len, .cycle_after = if (r.repeats) 0 else null };
    defer target.deinit();
    var backend = target.backend();
    var hooks = backend.vtable.*;
    Watch.inner_verify = hooks.verify;
    Watch.inner_draft = hooks.draft;
    hooks.verify = Watch.verify;
    hooks.draft = Watch.draft;
    backend.vtable = &hooks;
    var out: Out = .{ .trace = .{}, .tokens = undefined, .n = r.n };
    errdefer out.trace.deinit();
    Watch.trace = &out.trace;
    Watch.rounds = false;
    var conf = try cfg.Config.init(a, model(r.copies, &costs), 16, 15);
    defer conf.deinit(a);
    var clock: fake.FixedClock = .{};
    var e = Engine.init(a, &conf, backend, clock.clock());
    defer e.deinit();
    var props: [16]Counted = undefined;
    var streams: [16]Stream = undefined;
    for (props[0..r.n], streams[0..r.n], 0..) |*p, *s, i| {
        p.* = .{ .inner = try Suffix.init(a, .{ .min_match = r.min_match }) };
        s.* = try Stream.init(a, .{ .id = "wide", .prompt = &prompt, .max_new = r.max_new, .proposer = p.proposer(), .sampling = if (r.sampled) .{ .seed = 1000 + i, .temperature = 0.7, .top_k = 20, .top_p = 0.95 } else null });
    }
    defer for (props[0..r.n], streams[0..r.n]) |*p, *s| {
        s.deinit(a);
        p.inner.deinit();
    };
    for (streams[0..r.n]) |*s| try e.addStream(s);
    Watch.rounds = true;
    var steps: usize = 0;
    while (e.activeCount() > 0) : (steps += 1) {
        if (steps > 4096) return error.RoundLoopDidNotFinish;
        try e.step();
    }
    var made: usize = 0;
    errdefer for (out.tokens[0..made]) |t| a.free(t);
    for (streams[0..r.n], 0..) |*s, i| {
        out.tokens[i] = try a.dupe(u32, s.emitted());
        made += 1;
    }
    return out;
}

test "root copy: a 16-stream batch with copies alt looks none up in its rounds, asks no copy absorb, and drafts as with copies off" {
    for ([_]bool{ false, true }) |sampled| for ([_]bool{ false, true }) |repeats| {
        var on = try run(.{ .n = 16, .copies = true, .sampled = sampled, .repeats = repeats });
        defer freeOut(&on);
        // every round's draft call takes all 16 streams, at depth 0 (plain_streams), none of them a copy's
        try std.testing.expectEqual(@as(usize, 16), on.trace.widest_call);
        try std.testing.expectEqual(@as(usize, 0), on.trace.lookups);
        try std.testing.expectEqual(@as(usize, 0), on.trace.copied_in_rounds);
        var i: usize = 0;
        while (i < on.trace.asks.items.len) {
            const n = on.trace.asks.items[i];
            for (on.trace.asks.items[i + 1 ..][0..n]) |d| try std.testing.expectEqual(@as(u32, 0), d);
            i += 1 + n;
        }
        // one-row windows only, and the same calls, windows and replies as copies off
        var off = try run(.{ .n = 16, .copies = false, .sampled = sampled, .repeats = repeats });
        defer freeOut(&off);
        try std.testing.expectEqualSlices(u32, off.trace.windows.items, on.trace.windows.items);
        try std.testing.expectEqualSlices(u32, off.trace.asks.items, on.trace.asks.items);
        for (off.tokens[0..16], on.tokens[0..16]) |x, y| try std.testing.expectEqualSlices(u32, x, y);
        i = 0;
        while (i < on.trace.windows.items.len) {
            const n = on.trace.windows.items[i];
            for (on.trace.windows.items[i + 1 ..][0..n]) |w| try std.testing.expectEqual(@as(u32, 1), w);
            i += 1 + n;
        }
        // sampled streams never look a copy up (greedy copies only), not even at admission
        if (sampled) try std.testing.expectEqual(@as(usize, 0), on.trace.lookups_open + on.trace.copied);
        // without a repeated run at admission either, no request is ever a copy's
        if (!repeats) try std.testing.expectEqual(@as(usize, 0), on.trace.copied);
    };
}

test "root copy: a few greedy streams with no copy match draft as with copies off" {
    for ([_]usize{ 2, 4, 8 }) |n| {
        // the lookups run (a match could come up) but none is backed by enough matching tokens
        var on = try run(.{ .n = n, .copies = true, .repeats = false, .min_match = 48, .max_new = 40 });
        defer freeOut(&on);
        try std.testing.expect(on.trace.lookups > 0);
        var off = try run(.{ .n = n, .copies = false, .repeats = false, .min_match = 48, .max_new = 40 });
        defer freeOut(&off);
        try std.testing.expectEqual(@as(usize, 0), on.trace.copied);
        try std.testing.expectEqualSlices(u32, off.trace.windows.items, on.trace.windows.items);
        try std.testing.expectEqualSlices(u32, off.trace.asks.items, on.trace.asks.items);
        for (off.tokens[0..n], on.tokens[0..n]) |x, y| try std.testing.expectEqualSlices(u32, x, y);
    }
}

test "root copy: a lone code-like stream still copies (windows and absorbs as fn-adapt3 ran them)" {
    var on = try run(.{ .n = 1, .copies = true, .repeats = true, .max_new = 160 });
    defer freeOut(&on);
    var off = try run(.{ .n = 1, .copies = false, .repeats = true, .max_new = 160 });
    defer freeOut(&off);
    var rows: std.ArrayList(u32) = .empty;
    defer rows.deinit(a);
    var i: usize = 0;
    while (i < on.trace.windows.items.len) : (i += 2) try rows.append(a, on.trace.windows.items[i + 1]);
    std.debug.print("copywide lone: {d} rounds (copies off {d}), {d} copied asks, {d} lookups; window rows {any}; asks {any}\n", .{ rows.items.len, off.trace.windows.items.len / 2, on.trace.copied_in_rounds, on.trace.lookups, rows.items, on.trace.asks.items });
    try std.testing.expectEqualSlices(u32, off.tokens[0], on.tokens[0]);
    // copy windows wider than the head's 4 rows, their rounds' requests flagged copied (the runner absorbs those)
    var wide: usize = 0;
    for (rows.items) |r| wide += @intFromBool(r > 4);
    try std.testing.expect(wide > 0);
    try std.testing.expect(on.trace.copied_in_rounds > 0);
    try std.testing.expect(rows.items.len < off.trace.windows.items.len / 2);
    // the same windows, draft depths and lookups as before the change
    try std.testing.expectEqualSlices(u32, &lone_rows, rows.items);
    try std.testing.expectEqualSlices(u32, &lone_asks, on.trace.asks.items);
    try std.testing.expectEqual(lone_lookups, on.trace.lookups);
}

/// fn-adapt3 25a47058e's lone trace on this fixture, recorded before the change: each verify's window rows, each draft
/// call (its request count, then each depth), the lookups past admission.
const lone_rows = [_]u32{ 4, 4, 4, 11, 3, 12, 3, 12, 2, 12, 3, 12, 4, 12, 4, 12, 4, 12, 3, 12, 3, 12, 3, 12, 4, 12, 4, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3 };
const lone_asks = [_]u32{ 1, 3, 1, 3, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 1, 1, 0, 1, 2, 1, 0, 1, 3, 1, 0, 1, 3, 1, 0, 1, 3, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 3, 1, 0, 1, 3, 1, 0, 1, 3, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0 };
const lone_lookups: usize = 79;

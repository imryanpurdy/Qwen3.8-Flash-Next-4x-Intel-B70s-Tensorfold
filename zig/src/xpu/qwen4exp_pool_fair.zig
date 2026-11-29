//! The KV pool's fair policy (TF_FLASH_POOL_FAIR=1; off by default: unset or =0 is the policy before it). A long prefill never
//! spills a decoding stream: running decoders hold a reserve (their position plus a growth margin, what the mapper
//! maps them toward), a long prompt starts only when its whole prompt's reserve fits beside theirs and the other
//! fills', each of its chunks runs only while the pool can map it beside them, and it waits otherwise (the lane host
//! keeps the rounds going and asks again). When the hard needs (the next 256 tokens of every running stream) still
//! do not fit, a long fill goes to the host tier before any decoding stream.
//!
//! Head-of-line (TF_FLASH_POOL_HOL, on by default): a long prompt that could not start is a waiter, its whole reserve
//! promised to it (Waiters). Every request asking after it (a new long one, or a short one once the waiter has waited
//! TF_FLASH_POOL_HOL_SHORT_S) starts only in pages beyond that promise, or queues; waiters count only the ones that
//! waited before them. The Nov 25 fair soak's 125K prompts waited up to 216 s while newer 105K / 115K ones took the
//! room as it freed. Waiters are FCFS by first refusal, which is their admission order only while the lane host polls
//! long fills oldest first (lane_host_fill's `pool` order, which the flash server sets); without it the promise still
//! holds the room, but which waiter gets it first follows the poll order.
//!
//! Serial (TF_FLASH_POOL_SERIAL, on by default; =0: the whole-prompt reserve and head of line above): no whole-prompt
//! promise. One long prefill at a time, oldest first (Waiters is the long prompts' queue, its head the one that runs);
//! it starts and grows chunk by chunk while its next chunk fits beside what every other slot holds (decoders their
//! reserve, a fill its mapped rows, a spill what it takes back) and a floor of SHORT_FLOOR short streams' reserves,
//! so a short request (a tool-call turn) starts at once against the hard needs and never queues behind a long prompt.
//! When even the hard needs do not fit, a long fill between chunks goes to the host tier (victim), never a decoding
//! stream while one could. The Nov 25 head-of-line run cost short requests ~90 s and thinned decoders to 2 (the model
//! below); interleaving three long prefills costs each of them the others' time.
//!
//! Pure arithmetic over a view of the slots (xpu_flash_lanes.zig builds it between rounds), so the CPU tests drive it
//! with the soak's numbers. Pages are a card's, as everywhere in the pool.
const std = @import("std");
const kvp = @import("qwen4exp_pool.zig");

/// Tokens a decoder's reserve holds past its position: its next 256 tokens and the verify slack (its hard need), and
/// the mapper's AHEAD on top, so every target the mapper maps toward is inside the reserves.
pub fn grow() usize {
    return 256 + kvp.slack() + kvp.AHEAD;
}
/// Short streams' reserves the serial head leaves free beside it (TF_FLASH_POOL_SHORT_FLOOR).
pub const SHORT_FLOOR: usize = 4;
/// Decoders a pool too small for the head beside every running decoder keeps (level 3: new short requests queue
/// while this many run, until the head is through) (TF_FLASH_POOL_MIN_DECODERS).
pub const MIN_DECODERS: usize = 8;
/// Seconds the serial head waits for its chunk before it takes the decoders' margin (then the floor at twice it)
/// (TF_FLASH_POOL_HEAD_WAIT_S).
pub const HEAD_WAIT_S: f64 = 10;
/// The lane host's short prompt (lane_host_fill Share.short_rows): it re-picks one in a loop with no round between, so
/// a short prompt is never told to wait (it would spin the engine thread) and is never spilled mid-pass.
pub const SHORT_ROWS: usize = 512;

pub const Kind = enum { free, decoding, filling, spilled, finished };

pub const Slot = struct {
    kind: Kind = .free,
    pos: usize = 0, // rows the slot holds (a fill: rows done)
    prompt: usize = 0, // a fill: its whole prompt
    short: bool = false, // a fill the lane host calls short (prompt_len - cached <= SHORT_ROWS)
    admitted: u64 = 0, // admission order
    served: u64 = 0, // the shared round it last ran in
    recent: bool = false, // back from the host tier within 32 rounds
    pages: usize = 0, // spilled: the pages it holds on the cards, or takes back when it resumes
};

pub const View = struct {
    slots: []const Slot,
    capacity: usize,
    layers: usize,
    ctx: usize,
    /// fn-final (review, Nov 29): pages the serial head's chunk leaves free beside everything held, for the pool's first
    /// waiting return (its returnMargin: the spilled stream's own pages are counted in `slots`). 0: none waits.
    margin: usize = 0,

    /// The pages a stream at `tokens` holds with the growth margin.
    pub fn reserve(v: View, tokens: usize) usize {
        return kvp.streamPages(v.layers, @min(tokens + grow(), v.ctx));
    }

    /// The pages a stream at `tokens` must have for its next 256 tokens (Lanes.needPages).
    pub fn hard(v: View, tokens: usize) usize {
        return kvp.streamPages(v.layers, @min(tokens + 256 + kvp.slack(), v.ctx));
    }

    /// Pages promised to slot `i`: a decoder its reserve, a fill its whole prompt's, a spill what it holds.
    fn promise(v: View, i: usize) usize {
        const s = v.slots[i];
        return switch (s.kind) {
            .free => 0,
            .decoding, .finished => v.reserve(s.pos),
            .filling => v.reserve(@max(s.pos, s.prompt)),
            .spilled => s.pages,
        };
    }

    /// Pages promised over every slot.
    pub fn promised(v: View) usize {
        var n: usize = 0;
        for (0..v.slots.len) |i| n += v.promise(i);
        return n;
    }

    /// Pages promised to decoders (and streams that just ended, until released), and to fills.
    pub fn split(v: View) struct { decoders: usize, fills: usize, spills: usize } {
        var d: usize = 0;
        var f: usize = 0;
        var sp: usize = 0;
        for (v.slots, 0..) |s, i| switch (s.kind) {
            .decoding, .finished => d += v.promise(i),
            .filling => f += v.promise(i),
            .spilled => sp += v.promise(i),
            .free => {},
        };
        return .{ .decoders = d, .fills = f, .spills = sp };
    }

    /// Whether a prompt of `prompt` tokens may start: its whole reserve beside every promise, nobody spilled for it.
    pub fn admits(v: View, prompt: usize) bool {
        return v.admitsBehind(0, prompt);
    }

    /// admits, behind `ahead` pages promised to waiters before it (Waiters.ahead).
    pub fn admitsBehind(v: View, ahead: usize, prompt: usize) bool {
        return v.promised() + ahead + v.reserve(prompt) <= v.capacity;
    }

    /// Whether fill `i`'s next chunk (rows to `end`) may run: the pages its forward maps toward (`end` + SLACK +
    /// AHEAD, Pool.need) beside the decoders' reserves, the fills admitted before it at their whole prompts (they go
    /// first) and the ones after it at what they hold. The oldest fill so sees only pages other fills hold, so two
    /// fills never wait on each other's promises.
    pub fn chunkFits(v: View, i: usize, end: usize) bool {
        var n: usize = kvp.streamPages(v.layers, @min(end + kvp.slack() + kvp.AHEAD, v.ctx));
        for (v.slots, 0..) |s, j| {
            if (j == i) continue;
            n += if (s.kind == .filling and s.admitted > v.slots[i].admitted) v.hard(s.pos) else v.promise(j);
        }
        return n <= v.capacity;
    }

    /// Pages slot `i` holds or maps toward now (serial): a decoder its reserve, a fill its rows and the mapper's
    /// AHEAD past them (Pool.need's target), a spill what it holds or takes back.
    pub fn holds(v: View, i: usize) usize {
        return v.holdsAt(i, false);
    }

    /// holds; `tight`: a decoder at its hard need (the head that has waited long takes the decoders' margin).
    pub fn holdsAt(v: View, i: usize, tight: bool) usize {
        const s = v.slots[i];
        return switch (s.kind) {
            .free => 0,
            .decoding, .finished => if (tight) v.hard(s.pos) else v.reserve(s.pos),
            .filling => kvp.streamPages(v.layers, @min(s.pos + kvp.slack() + kvp.AHEAD, v.ctx)),
            .spilled => s.pages,
        };
    }

    /// holds over every slot but `skip`.
    pub fn held(v: View, skip: ?usize) usize {
        return v.heldAt(skip, false);
    }

    pub fn heldAt(v: View, skip: ?usize, tight: bool) usize {
        var n: usize = 0;
        for (0..v.slots.len) |i| if (skip == null or skip.? != i) {
            n += v.holdsAt(i, tight);
        };
        return n;
    }

    /// Pages `n` short streams' reserves take.
    pub fn floorPages(v: View, n: usize) usize {
        return n * v.reserve(SHORT_ROWS);
    }

    /// Serial: whether the head's chunk to `end` may run (slot `i`; null: it has none yet), leaving `floor` short
    /// streams' reserves free beside everything else held (`tight`: decoders at their hard needs).
    pub fn serialFits(v: View, i: ?usize, end: usize, floor: usize, tight: bool) bool {
        return kvp.streamPages(v.layers, @min(end + kvp.slack() + kvp.AHEAD, v.ctx)) + v.heldAt(i, tight) + v.floorPages(floor) + v.margin <= v.capacity;
    }

    /// fn-final: whether the head's chunk to `end` and `floor` short streams' reserves fit in the pool at all (nothing
    /// else held). When they do not (a pool smaller than the floor: fn-watchdog's 230-page starvecheck, where the floor
    /// alone is 312 pages), levels 0 and 1 can never pass and their waits are dead time: the head starts at level 2.
    pub fn floorFits(v: View, end: usize, floor: usize) bool {
        return kvp.streamPages(v.layers, @min(end + kvp.slack() + kvp.AHEAD, v.ctx)) + v.floorPages(floor) <= v.capacity;
    }

    /// The serial head's rule at `level`: 0, the floor beside the decoders' reserves; 1 (it waited HEAD_WAIT_S at 0),
    /// the decoders at their hard needs; 2 (another HEAD_WAIT_S), no floor; 3 (another), as 2, and new short requests
    /// queue while MIN_DECODERS run (the pool cannot hold the head beside every decoder: they thin to the floor as
    /// their replies end, never by a spill). The level stays with the head until its prefill is through (else a prompt
    /// bigger than the pool less the running decoders' reserves would wait at every chunk, or never finish while they
    /// keep coming back).
    pub fn serialFitsAt(v: View, i: ?usize, end: usize, floor: usize, level: u2) bool {
        return switch (level) {
            0 => v.serialFits(i, end, floor, false),
            1 => v.serialFits(i, end, floor, true),
            else => v.serialFits(i, end, 0, true),
        };
    }

    /// Why a stream is the next to spill.
    pub const Why = enum {
        /// a long prompt mid-pass: it waits on the host tier instead of a decoding stream
        prefill_waits,
        /// no long fill holds pages: the coldest decoding stream (least recently served, then youngest)
        coldest_decoder,
    };

    /// The stream to spill when the hard needs do not fit: a long fill first (the youngest; the oldest is the one the
    /// chunk rule lets go on), then today's coldest decoder (one back within 32 rounds only if no other). Never `keep`,
    /// a short fill, a stream that already ended, or one already spilled. Null: none.
    pub fn victim(v: View, keep: ?usize) ?struct { slot: usize, why: Why } {
        var fill: ?usize = null;
        for (v.slots, 0..) |s, i| {
            if (s.kind != .filling or s.short or (keep != null and keep.? == i)) continue;
            if (fill == null or s.admitted > v.slots[fill.?].admitted) fill = i;
        }
        if (fill) |i| return .{ .slot = i, .why = .prefill_waits };
        var best: ?usize = null;
        var best_key: [3]u64 = undefined;
        for (v.slots, 0..) |s, i| {
            if (s.kind != .decoding or (keep != null and keep.? == i)) continue;
            const key = [3]u64{ @intFromBool(s.recent), s.served, std.math.maxInt(u64) - s.admitted };
            if (best == null or std.mem.order(u64, &key, &best_key) == .lt) {
                best = i;
                best_key = key;
            }
        }
        return if (best) |i| .{ .slot = i, .why = .coldest_decoder } else null;
    }
};

/// Long prompts that could not start, in the order they were first refused (FCFS). Keyed by the request's stream
/// (two requests of one length are two waiters).
pub const Waiters = struct {
    pub const MAX = 32;
    pub const Entry = struct { key: usize = 0, prompt: usize = 0, since: f64 = 0, seen: f64 = 0, logged: f64 = 0, seq: u64 = 0 };
    list: [MAX]Entry = @splat(.{}),
    seq: u64 = 0,

    pub fn find(w: *Waiters, key: usize) ?*Entry {
        for (&w.list) |*e| if (e.key == key) return e;
        return null;
    }

    /// `key` waits (again) at `now`: its entry, kept in place once made. Null: the list is full (it waits unpromised).
    pub fn wait(w: *Waiters, key: usize, prompt: usize, now: f64) ?*Entry {
        if (w.find(key)) |e| {
            e.seen = now;
            return e;
        }
        for (&w.list) |*e| if (e.key == 0) {
            w.seq += 1;
            e.* = .{ .key = key, .prompt = prompt, .since = now, .seen = now, .seq = w.seq };
            return e;
        };
        return null;
    }

    /// `key` started or went away: its promise ends. Its entry as it was (null: it never waited).
    pub fn remove(w: *Waiters, key: usize) ?Entry {
        const e = w.find(key) orelse return null;
        const was = e.*;
        e.* = .{};
        return was;
    }

    /// Pages promised to the waiters before `key` (every waiter when `key` is not one), and the oldest of them.
    /// `since_before`: only waiters that have waited since before that time (the short-prompt threshold).
    pub fn ahead(w: *const Waiters, v: View, key: usize, since_before: f64) struct { pages: usize, oldest: ?Entry } {
        var mine: u64 = std.math.maxInt(u64);
        for (w.list) |e| if (e.key == key and key != 0) {
            mine = e.seq;
        };
        var n: usize = 0;
        var oldest: ?Entry = null;
        for (w.list) |e| {
            if (e.key == 0 or e.seq >= mine or e.since > since_before) continue;
            n += v.reserve(e.prompt);
            if (oldest == null or e.seq < oldest.?.seq) oldest = e;
        }
        return .{ .pages = n, .oldest = oldest };
    }

    /// The oldest entry (serial: the long prompt whose turn it is).
    pub fn head(w: *const Waiters) ?Entry {
        var h: ?Entry = null;
        for (w.list) |e| if (e.key != 0 and (h == null or e.seq < h.?.seq)) {
            h = e;
        };
        return h;
    }

    pub fn count(w: *const Waiters) usize {
        var n: usize = 0;
        for (w.list) |e| n += @intFromBool(e.key != 0);
        return n;
    }
};

// ------------------------------------------------------------------ CPU tests

const expect = std.testing.expect;
const LAYERS = 13; // 12 attention layers and the MTP head
const CTX: usize = 262144;
const CAP: usize = 3072; // the Nov 25 soak's pool: 6.0 GiB a card

fn view(slots: []const Slot) View {
    return .{ .slots = slots, .capacity = CAP, .layers = LAYERS, .ctx = CTX };
}

test "the soak's numbers: two long prompts start beside 12 decoders, the third waits, nobody is spilled for it" {
    var s: [16]Slot = @splat(.{});
    for (0..12) |i| s[i] = .{ .kind = .decoding, .pos = 400, .admitted = i + 1, .served = 100 };
    const v = view(&s);
    try expect(v.reserve(400) == 78); // 6 pages a layer: what the soak's small streams spilled
    try expect(v.split().decoders == 936);
    try expect(v.admits(105_000));
    s[12] = .{ .kind = .filling, .pos = 0, .prompt = 105_000, .admitted = 13 };
    try expect(v.admits(115_000));
    s[13] = .{ .kind = .filling, .pos = 0, .prompt = 115_000, .admitted = 14 };
    try expect(!v.admits(125_000)); // 936 + 936 + 1,027 + 1,092 > 3,072: it waits
    try expect(v.chunkFits(12, 1024) and v.chunkFits(13, 1024));
    // the second goes to the host tier mid-pass: its whole prompt stays promised (the adapter's pages), so the
    // third still waits for it instead of taking the room it comes back to
    s[13] = .{ .kind = .spilled, .pages = v.reserve(115_000) };
    try expect(!v.admits(125_000));
    s[13] = .{ .kind = .filling, .pos = 0, .prompt = 115_000, .admitted = 14 };
    // the first is through and its reply ended: the third starts
    s[12] = .{};
    try expect(v.admits(125_000));
}

test "a fill's chunk runs only while the decoders keep their reserve; the oldest fill counts younger ones as held" {
    var s: [16]Slot = @splat(.{});
    for (0..12) |i| s[i] = .{ .kind = .decoding, .pos = 400, .admitted = i + 1 };
    s[12] = .{ .kind = .filling, .pos = 60_000, .prompt = 125_000, .admitted = 13 };
    s[13] = .{ .kind = .filling, .pos = 30_000, .prompt = 125_000, .admitted = 14 };
    const v = view(&s);
    // the older fill sees the younger one's held rows only: it goes on to its end
    try expect(v.chunkFits(12, 124_999));
    // the younger sees the older one's whole prompt: room for its chunk now, not for its end
    try expect(v.chunkFits(13, 31_024));
    try expect(!v.chunkFits(13, 124_999));
    // the decoders grow past the margin the older fill left them: it waits instead of taking their pages
    for (0..12) |i| s[i].pos = 40_000;
    try expect(!v.chunkFits(12, 61_024));
}

test "the victim is a long fill, the youngest first; then the coldest decoder; never a short fill or `keep`" {
    var s: [16]Slot = @splat(.{});
    for (0..4) |i| s[i] = .{ .kind = .decoding, .pos = 400, .admitted = i + 1, .served = 50 + i };
    s[4] = .{ .kind = .filling, .pos = 9_000, .prompt = 100_000, .admitted = 5 };
    s[5] = .{ .kind = .filling, .pos = 2_000, .prompt = 100_000, .admitted = 6 };
    s[6] = .{ .kind = .filling, .pos = 0, .prompt = 300, .short = true, .admitted = 7 };
    s[7] = .{ .kind = .finished, .pos = 900, .admitted = 0 };
    const v = view(&s);
    var w = v.victim(null).?;
    try expect(w.slot == 5 and w.why == .prefill_waits);
    w = v.victim(5).?;
    try expect(w.slot == 4 and w.why == .prefill_waits);
    s[4] = .{};
    s[5] = .{ .kind = .spilled, .pages = 63 };
    w = v.victim(null).?;
    try expect(w.slot == 0 and w.why == .coldest_decoder); // served longest ago
    s[0].recent = true; // back within 32 rounds: only if no other
    try expect(v.victim(null).?.slot == 1);
    for (0..4) |i| s[i] = .{};
    try expect(v.victim(null) == null); // a short fill and an ended stream are never victims
}

test "head-of-line: a short or a long request arriving while a long prompt waits does not take its pages" {
    var s: [16]Slot = @splat(.{});
    for (0..12) |i| s[i] = .{ .kind = .decoding, .pos = 400, .admitted = i + 1 };
    s[12] = .{ .kind = .filling, .pos = 50_000, .prompt = 105_000, .admitted = 13 };
    s[13] = .{ .kind = .filling, .pos = 10_000, .prompt = 115_000, .admitted = 14 };
    const v = view(&s);
    try expect(v.promised() == 2899); // 936 + 936 + 1,027
    try expect(!v.admits(125_000)); // the 125K waits
    var w: Waiters = .{};
    const long: usize = 0x1000;
    _ = w.wait(long, 125_000, 10.0).?;
    // without the promise a short (78 pages) fits in the 173 left; behind it, it queues
    try expect(v.admits(23));
    const ahead = w.ahead(v, 0, std.math.inf(f64));
    try expect(ahead.pages == 1092 and ahead.oldest.?.key == long);
    try expect(!v.admitsBehind(ahead.pages, 23));
    try expect(!v.admitsBehind(ahead.pages, 105_000)); // a new long one likewise
    // the short threshold: a waiter that has not waited past it holds no room against shorts yet
    try expect(w.ahead(v, 0, 9.0).pages == 0);
    // a waiter counts only the waiters before it
    const later: usize = 0x2000;
    _ = w.wait(later, 105_000, 11.0).?;
    try expect(w.ahead(v, long, std.math.inf(f64)).pages == 0);
    try expect(w.ahead(v, later, std.math.inf(f64)).pages == 1092);
    // the 105K ends: the 125K starts (its own check counts nobody ahead), and its promise is now a fill's
    s[12] = .{};
    try expect(v.admitsBehind(w.ahead(v, long, std.math.inf(f64)).pages, 125_000));
    try expect(w.remove(long).?.since == 10.0);
    try expect(w.count() == 1 and w.find(long) == null);
}

/// The soak in rounds: 12 decode workers looping 384-token replies on 23-token prompts and three long workers looping
/// 105K / 115K / 125K prompts with a 64-token reply. A round is one decode step for every decoder and one 1,024-row
/// chunk for one fill (the lane host's one long step a visit). `fair`: the head-of-line promise and the lane host's
/// `pool` order (the oldest fill that can run takes the chunk; waiters before it are polled); else the fair soak's
/// policy as it ran on Nov 25 (no waiter promise; the least-remaining fill first, the longest-skipped after 8 skips;
/// an unbegun prompt picked while it does not fit wastes the round). The hard rule must never need a decoder spilled.
const SimStats = struct { long_done: usize = 0, max_wait: u64 = 0, max_ttft125: u64 = 0, min_decoders: usize = 99, max_short_wait: u64 = 0 };

fn simSoak(fair: bool, short_after: u64, rounds: u64) !SimStats {
    const Long = struct { size: usize = 0, arrived: u64 = 0, slot: ?usize = null, key: usize = 0, skips: u32 = 0, queued: bool = false, next: usize = 0, seq: u64 = 0 };
    var s: [16]Slot = @splat(.{});
    var left: [16]usize = @splat(0);
    var long_of: [16]?usize = @splat(null);
    var w: Waiters = .{};
    var longs: [3]Long = undefined;
    const sizes = [_]usize{ 105_000, 115_000, 125_000 };
    var short_since: [12]?u64 = @splat(null); // a decode worker's short request waiting since
    var short_seq: [12]u64 = @splat(0);
    var seq: u64 = 0;
    var st: SimStats = .{};
    for (&longs, 0..) |*l, i| l.* = .{ .size = sizes[i], .next = i + 1, .key = 0x100 * (i + 1), .queued = true };
    for (0..12) |i| short_since[i] = 0;
    const freeSlot = struct {
        fn f(sl: *[16]Slot) ?usize {
            for (sl, 0..) |x, i| if (x.kind == .free) return i;
            return null;
        }
    }.f;
    var round: u64 = 0;
    while (round < rounds) : (round += 1) {
        const now: f64 = @floatFromInt(round);
        // requests in arrival order: a long one starts or waits (fair: behind the waiters before it), a short one
        // starts behind every waiter that has waited `short_after` rounds (fair), else beside the promises alone
        var queue: [15]struct { long: bool, i: usize, seq: u64 } = undefined;
        var nq: usize = 0;
        for (&longs, 0..) |*l, li| if (l.queued) {
            queue[nq] = .{ .long = true, .i = li, .seq = l.seq };
            nq += 1;
        };
        for (short_seq, 0..) |q, d| if (short_since[d] != null) {
            queue[nq] = .{ .long = false, .i = d, .seq = q };
            nq += 1;
        };
        std.mem.sort(@TypeOf(queue[0]), queue[0..nq], {}, struct {
            fn lt(_: void, a: @TypeOf(queue[0]), b: @TypeOf(queue[0])) bool {
                return a.seq < b.seq;
            }
        }.lt);
        for (queue[0..nq]) |q| if (q.long) {
            if (!fair) continue; // the Nov 25 order begins a prompt only when the fill pick reaches it
            const l = &longs[q.i];
            if (view(&s).admitsBehind(w.ahead(view(&s), l.key, std.math.inf(f64)).pages, l.size)) {
                _ = w.remove(l.key);
                const sl = freeSlot(&s).?;
                seq += 1;
                s[sl] = .{ .kind = .filling, .prompt = l.size, .admitted = seq };
                l.slot = sl;
                l.queued = false;
                long_of[sl] = q.i;
                st.max_wait = @max(st.max_wait, round - l.arrived);
            } else _ = w.wait(l.key, l.size, now).?;
        } else {
            const vv = view(&s);
            const ok = if (fair) vv.admitsBehind(w.ahead(vv, 0, now - @as(f64, @floatFromInt(short_after))).pages, 23) else vv.admits(23);
            if (!ok) continue;
            const sl = freeSlot(&s).?;
            seq += 1;
            s[sl] = .{ .kind = .decoding, .pos = 23, .admitted = seq };
            left[sl] = 384;
            long_of[sl] = null;
            st.max_short_wait = @max(st.max_short_wait, round - short_since[q.i].?);
            short_since[q.i] = null;
        };
        // one chunk
        const v = view(&s);
        var pick: ?usize = null; // a long worker
        if (fair) {
            var best: u64 = std.math.maxInt(u64);
            for (&longs, 0..) |*l, li| if (l.slot) |sl| if (s[sl].kind == .filling and s[sl].admitted < best and v.chunkFits(sl, @min(s[sl].pos + 1024, s[sl].prompt))) {
                best = s[sl].admitted;
                pick = li;
            };
        } else {
            // SRPT with aging over the admitted prompts, begun or not (the lane host's default pick)
            var aged: ?usize = null;
            for (&longs, 0..) |*l, li| if (l.slot != null or l.queued) {
                if (l.slot) |sl| if (s[sl].kind != .filling) continue;
                if (l.skips >= 8 and (aged == null or l.skips > longs[aged.?].skips)) aged = li;
                const rem = if (l.slot) |sl| s[sl].prompt - s[sl].pos else l.size;
                const brem = if (pick) |b| (if (longs[b].slot) |bs| s[bs].prompt - s[bs].pos else longs[b].size) else std.math.maxInt(usize);
                if (rem < brem) pick = li;
            };
            if (aged) |a| pick = a;
            for (&longs, 0..) |*l, li| if (l.slot != null or l.queued) {
                l.skips = if (pick != null and pick.? == li) 0 else l.skips + 1;
            };
            if (pick) |li| if (longs[li].queued) { // its begin: whole reserve beside the begun ones, else a wasted round
                const l = &longs[li];
                if (v.admits(l.size)) {
                    const sl = freeSlot(&s).?;
                    seq += 1;
                    s[sl] = .{ .kind = .filling, .prompt = l.size, .admitted = seq };
                    l.slot = sl;
                    l.queued = false;
                    long_of[sl] = li;
                    st.max_wait = @max(st.max_wait, round - l.arrived);
                } else pick = null;
            };
            if (pick) |li| if (!v.chunkFits(longs[li].slot.?, @min(s[longs[li].slot.?].pos + 1024, s[longs[li].slot.?].prompt))) {
                pick = null;
            };
        }
        if (pick) |li| {
            const sl = longs[li].slot.?;
            s[sl].pos = @min(s[sl].pos + 1024, s[sl].prompt);
            if (s[sl].pos == s[sl].prompt) {
                s[sl].kind = .decoding;
                left[sl] = 64;
                if (longs[li].size == 125_000) st.max_ttft125 = @max(st.max_ttft125, round - longs[li].arrived);
            }
        }
        // a decode round
        var decoders: usize = 0;
        for (0..16) |i| if (s[i].kind == .decoding) {
            decoders += 1;
            s[i].pos += 1;
            left[i] -= 1;
            if (left[i] > 0) continue;
            if (long_of[i]) |li| {
                st.long_done += 1;
                const l = &longs[li];
                seq += 1;
                l.* = .{ .size = sizes[l.next % 3], .next = l.next + 1, .key = l.key, .arrived = round + 1, .queued = true, .seq = seq };
            } else for (&short_since, 0..) |*x, d| if (x.* == null) {
                x.* = round + 1;
                seq += 1;
                short_seq[d] = seq;
                break;
            };
            s[i] = .{};
            long_of[i] = null;
        };
        if (round > 2000) st.min_decoders = @min(st.min_decoders, decoders);
        // the hard rule: no decoder is ever spilled
        var need: usize = 0;
        for (s) |x| need += switch (x.kind) {
            .decoding, .filling, .finished => view(&s).hard(x.pos),
            .spilled => x.pages,
            .free => 0,
        };
        if (need > CAP) return error.HardShort;
    }
    return st;
}

// Measured (20,000 rounds; one 125K prefill and its reply = 187 rounds): pool order and head-of-line: 176 long requests,
// longest wait to start 123 rounds, longest 125K TTFT 338, longest short wait 166, 2 decoders at the thinnest; the Nov 25
// order: 137 long requests, 314, 679, 0 and 12.
test "the soak in rounds: a waiting long prompt starts within one other long request; no decoder spilled, no deadlock" {
    const fair = try simSoak(true, 0, 20_000);
    const old = try simSoak(false, 0, 20_000);
    // one 125K prefill and its reply, in rounds: the most a waiter may wait to start
    const one: u64 = 123 + 64;
    try expect(fair.long_done > 100); // the workers keep cycling: no deadlock between fills or waiters
    try expect(fair.max_wait <= one);
    try expect(old.max_wait > fair.max_wait); // starvation under the Nov 25 order
    try expect(fair.max_ttft125 <= 2 * old.max_ttft125 / 3); // 338 against 679 rounds
    // the cost: with three long workers on a pool that holds two long prompts, short requests wait for room the
    // longs are promised (up to ~one long prefill), and the decoders thin out meanwhile
    try expect(fair.max_short_wait <= one);
}

// ------------------------------------------------------------------ the serial policy at prod's pool size

const PROD: usize = 3081; // the soak's measured pool, a card

/// The serial policy in seconds, at a pool of `cap` pages: one engine thread that either runs a decode round (every
/// running decoder gains 2 tokens, 0.08 s) or the head's next 1,024-row chunk (0.20 s plus 0.16 s per 125K of depth:
/// a 125K prompt in ~34 s raw, ~3,700 tok/s). Bursts: chunks follow one another while every decoder's last token stays
/// under `age` s through the next chunk and the burst under `burst` s; else one chunk owing the decoders its time
/// (the 0.5 share) and decode rounds until it is paid. Shorts start at once when their hard need fits, else the long
/// fill goes to the host tier first (1.8 ms a page each way). The hard rule spills a long fill, never a decoder.
const Model = struct {
    cap: usize = PROD,
    floor: usize = SHORT_FLOOR,
    head_wait: f64 = HEAD_WAIT_S,
    age: f64 = 2.0,
    burst: f64 = 1.5,
    decode_after: f64 = 0.2, // the decoders' share after a burst: it owes them burst x d / (1 - d)
    seconds: f64 = 1800,
    decode_workers: usize = 12, // looping 384-token replies on 23-token prompts
    long_sizes: []const usize = &.{ 105_000, 115_000, 125_000 }, // each long worker loops them from its offset
    long_workers: usize = 3,
    once: ?struct { size: usize, at: f64 } = null, // one more long request at `at` s
    extra: usize = 0, // short requests arriving together every `every` s (64-token replies, then gone)
    every: f64 = 20,
};

const Out = struct {
    long_done: usize = 0,
    long_wait_max: f64 = 0, // arrival to first chunk
    ttft: [3][256]f64 = undefined, // by size index of long_sizes (125K: the last)
    nt: [3]usize = @splat(0),
    once_ttft: ?f64 = null,
    short_ttft: [16384]f64 = undefined,
    ns: usize = 0,
    max_gap: f64 = 0,
    min_decoders: usize = 99,
    fill_spills: usize = 0,
    decoder_spills: usize = 0,
    level3: usize = 0, // steps the head spent at level 3 (shorts queued)
    tok_per_s: f64 = 0, // a decoder's tokens a second, averaged over the run

    fn pct(xs: []f64, p: usize) f64 {
        if (xs.len == 0) return 0;
        std.mem.sort(f64, xs, {}, std.sort.asc(f64));
        return xs[@min(xs.len - 1, xs.len * p / 100)];
    }
};

fn chunkS(pos: usize) f64 {
    return 0.20 + 0.16 * @as(f64, @floatFromInt(pos)) / 125_000.0;
}

fn simulate(m: Model) !Out {
    const Req = struct { extra: bool = false, long: bool = false, size: usize = 0, arrived: f64 = 0, started: f64 = -1, slot: ?usize = null, seq: u64 = 0, worker: usize = 0, next: usize = 0, live: bool = false, left: usize = 0, last: f64 = 0, waited: f64 = 0, is_once: bool = false };
    var s: [16]Slot = @splat(.{});
    var req_of: [16]?usize = @splat(null);
    var reqs: [32]Req = @splat(.{});
    var nreq: usize = 0;
    var back_at: [16]f64 = @splat(0); // a spilled fill's copy-out done
    var held_of: [16]usize = @splat(0);
    var o: Out = .{};
    var seq: u64 = 0;
    var t: f64 = 0;
    var tokens: f64 = 0;
    const V = struct {
        var c: usize = 0;
        fn of(sl: *const [16]Slot) View {
            return .{ .slots = sl, .capacity = c, .layers = LAYERS, .ctx = CTX };
        }
        fn hardAll(sl: *const [16]Slot) usize {
            var n: usize = 0;
            for (sl) |x| n += switch (x.kind) {
                .decoding, .filling, .finished => of(sl).hard(x.pos),
                .spilled => x.pages,
                .free => 0,
            };
            return n;
        }
        fn free(sl: *const [16]Slot) ?usize {
            for (sl, 0..) |x, i| if (x.kind == .free) return i;
            return null;
        }
    };
    V.c = m.cap;
    for (0..m.decode_workers) |w| {
        seq += 1;
        reqs[nreq] = .{ .arrived = 0, .seq = seq, .worker = w };
        nreq += 1;
    }
    for (0..m.long_workers) |w| {
        seq += 1;
        reqs[nreq] = .{ .long = true, .size = m.long_sizes[w % m.long_sizes.len], .arrived = 0, .seq = seq, .worker = w, .next = w + 1 };
        nreq += 1;
    }
    var once_added = false;

    var next_extra: f64 = m.every;
    var burst: f64 = 0;
    var debt: f64 = 0;
    var stalled_since: ?f64 = null;
    var level: u2 = 0;
    var level_head: u64 = 0;
    while (t < m.seconds) {
        if (m.once) |x| if (!once_added and t >= x.at) {
            once_added = true;
            seq += 1;
            reqs[nreq] = .{ .long = true, .size = x.size, .arrived = t, .seq = seq, .is_once = true, .worker = 99 };
            nreq += 1;
        };
        if (m.extra > 0 and t >= next_extra) {
            next_extra += m.every;
            for (0..m.extra) |_| for (reqs[0..], 0..) |*r, ri| if (ri >= nreq or (r.extra and !r.live and r.slot == null and r.arrived == std.math.inf(f64))) {
                seq += 1;
                r.* = .{ .extra = true, .arrived = t, .seq = seq };
                if (ri >= nreq) nreq = ri + 1;
                break;
            };
        }
        // spills that copied out; a spilled fill back once it fits with the floor
        for (0..16) |i| if (s[i].kind == .spilled and t >= back_at[i]) {
            s[i].pages = 0;
            var probe = s;
            probe[i] = .{ .kind = .filling, .pos = held_of[i] };
            if (V.of(&probe).held(null) + V.of(&s).floorPages(m.floor) <= m.cap) {
                const r = &reqs[req_of[i].?];
                s[i] = .{ .kind = .filling, .pos = held_of[i], .prompt = r.size, .admitted = r.seq };
                // its copies back run on the mapper's lists beside the rounds
            }
        };
        // short requests start at once while their hard need fits; else the long fill between chunks goes out. At
        // level 3 they queue while MIN_DECODERS run
        var shorts_live: usize = 0;
        for (reqs[0..nreq]) |*r| shorts_live += @intFromBool(!r.long and r.live);
        for (reqs[0..nreq], 0..) |*r, ri| if (!r.long and r.slot == null and r.arrived <= t) {
            if (level == 3 and shorts_live >= MIN_DECODERS) break;
            shorts_live += 1;
            var probe = s;
            const sl = V.free(&probe) orelse break; // --parallel 16: a lane frees first
            probe[sl] = .{ .kind = .decoding, .pos = 23 };
            if (V.hardAll(&probe) > m.cap) {
                if (level == 3) continue; // the head is never sent out for a short at level 3: the short waits
                for (0..16) |i| if (s[i].kind == .filling and !s[i].short) {
                    held_of[i] = s[i].pos;
                    s[i] = .{ .kind = .spilled, .pages = V.of(&s).holds(i) };
                    back_at[i] = t + 0.0018 * @as(f64, @floatFromInt(s[i].pages));
                    o.fill_spills += 1;
                };
                continue;
            }
            seq += 1;
            s[sl] = .{ .kind = .decoding, .pos = 23, .admitted = seq };
            r.slot = sl;
            r.started = t;
            r.left = if (r.extra) 64 else 384;
            r.last = t;
            r.live = true;
            req_of[sl] = ri;
        };
        // the head: the oldest long request not through its prefill
        var head: ?usize = null;
        for (reqs[0..nreq], 0..) |*r, ri| if (r.long and r.arrived <= t and !(r.slot != null and s[r.slot.?].kind == .decoding)) {
            if (head == null or r.seq < reqs[head.?].seq) head = ri;
        };
        var chunk: ?struct { r: usize, end: usize, c: f64 } = null;
        if (head) |ri| {
            const r = &reqs[ri];
            const at: usize = if (r.slot) |sl| s[sl].pos else 0;
            const spilled = if (r.slot) |sl| s[sl].kind == .spilled else false;
            const end = @min(at + 1024, r.size);
            if (level_head != r.seq) {
                level_head = r.seq;
                level = 0;
                stalled_since = null;
            }
            if (!spilled and V.of(&s).serialFitsAt(r.slot, end, m.floor, level)) {
                chunk = .{ .r = ri, .end = end, .c = chunkS(at) };
                stalled_since = null;
            } else if (stalled_since) |x| {
                if (t - x >= m.head_wait and level < 3) {
                    level += 1;
                    stalled_since = t;
                }
            } else stalled_since = t;
        }
        // decoders' ages
        var max_age: f64 = 0;
        var decoders: usize = 0;
        for (reqs[0..nreq]) |*r| if (r.live and r.slot != null and s[r.slot.?].kind == .decoding) {
            max_age = @max(max_age, t - r.last);
            decoders += 1;
        };
        if (t > 60) o.min_decoders = @min(o.min_decoders, decoders);
        if (level == 3) o.level3 += 1;
        const fresh = max_age + (if (chunk) |c| c.c else 0) < m.age and burst + (if (chunk) |c| c.c else 0) <= m.burst;
        const run_chunk = chunk != null and debt <= 0 and (decoders == 0 or fresh or burst == 0);
        if (!run_chunk and burst > 0 and decoders > 0) debt += burst * m.decode_after / (1 - m.decode_after); // the burst ends
        if (run_chunk) {
            const c = chunk.?;
            const r = &reqs[c.r];
            if (r.slot == null) {
                const sl = V.free(&s) orelse return error.NoSlot;
                s[sl] = .{ .kind = .filling, .prompt = r.size, .admitted = r.seq };
                r.slot = sl;
                req_of[sl] = c.r;
                r.started = t;
                o.long_wait_max = @max(o.long_wait_max, t - r.arrived);
            }
            const sl = r.slot.?;
            s[sl].pos = c.end;
            t += c.c;
            if (decoders > 0 and !fresh) debt += c.c else burst += c.c;
            if (c.end == r.size) { // through: its first token at the next round
                s[sl].kind = .decoding;
                r.left = 64;
                r.live = true;
                r.last = t;
                const ttft = t + 0.08 - r.arrived;
                if (r.is_once) o.once_ttft = ttft else for (m.long_sizes, 0..) |sz, k| if (sz == r.size and o.nt[k] < 256) {
                    o.ttft[k][o.nt[k]] = ttft;
                    o.nt[k] += 1;
                };
            }
        } else {
            // a decode round
            t += 0.08;
            debt -= 0.08;
            burst = 0;
            for (reqs[0..nreq]) |*r| if (r.live and r.slot != null and s[r.slot.?].kind == .decoding) {
                const sl = r.slot.?;
                o.max_gap = @max(o.max_gap, t - r.last);
                if ((r.left == 384 or (r.extra and r.left == 64)) and !r.long) if (o.ns < o.short_ttft.len) {
                    o.short_ttft[o.ns] = t - r.arrived;

                    o.ns += 1;
                };
                r.last = t;
                s[sl].pos += 2;
                tokens += 2;
                r.left -|= 2;
                if (r.left > 0) continue;
                s[sl] = .{};
                req_of[sl] = null;
                r.live = false;
                r.slot = null;
                if (r.long) {
                    o.long_done += 1;
                    if (r.is_once) {
                        r.* = .{ .long = true, .size = 0, .arrived = std.math.inf(f64) };
                        continue;
                    }
                    seq += 1;
                    r.* = .{ .long = true, .size = m.long_sizes[r.next % m.long_sizes.len], .arrived = t, .seq = seq, .worker = r.worker, .next = r.next + 1 };
                } else if (r.extra) {
                    r.* = .{ .extra = true, .arrived = std.math.inf(f64) };
                } else {
                    seq += 1;
                    r.* = .{ .arrived = t, .seq = seq, .worker = r.worker };
                }
            };
        }
        // the hard rule: a long fill first, never a decoder while one exists
        while (V.hardAll(&s) > m.cap) {
            var victim: ?usize = null;
            for (0..16) |i| if (s[i].kind == .filling) {
                victim = i;
            };
            const i = victim orelse {
                o.decoder_spills += 1;
                return error.DecoderSpilled;
            };
            held_of[i] = s[i].pos;
            s[i] = .{ .kind = .spilled, .pages = V.of(&s).hard(s[i].pos) };
            back_at[i] = t + 0.0018 * @as(f64, @floatFromInt(s[i].pages));
            o.fill_spills += 1;
        }
    }
    o.tok_per_s = tokens / (@as(f64, @floatFromInt(m.decode_workers)) * m.seconds);
    return o;
}

fn show(name: []const u8, o: *Out) void {
    std.debug.print("\n  {s}: 125K TTFT p50 {d:.0} p90 {d:.0} max {d:.0} s (n {d}); long wait max {d:.0} s; short TTFT p99 {d:.2} max {d:.2} s; max gap {d:.2} s; min decoders {d}; {d:.1} tok/s a decoder; fill spills {d}", .{ name, Out.pct(o.ttft[2][0..o.nt[2]], 50), Out.pct(o.ttft[2][0..o.nt[2]], 90), Out.pct(o.ttft[2][0..o.nt[2]], 100), o.nt[2], o.long_wait_max, Out.pct(o.short_ttft[0..o.ns], 99), Out.pct(o.short_ttft[0..o.ns], 100), o.max_gap, o.min_decoders, o.tok_per_s, o.fill_spills });
    if (o.once_ttft) |x| std.debug.print("; the one-off prompt's TTFT {d:.0} s", .{x});
}

// Modelled (30 min; the default rules): 125K TTFT p50 108 / p90 112 / max 116 s; long wait to its first chunk at most 73 s
// (one prefill running and one queued ahead); short TTFT p99 1.6 s; max token gap 1.6 s; all 12 decoders throughout, 5.1
// tok/s each while long prefills run back to back (12.6 without bursts, where the 125K p90 is 195 s; 2.3 with no
// decode share after a burst, p90 85 s); no spill. The 250K beside a looping 100K worker: TTFT 150 s, no spill.
test "serial at prod's pool: 125K TTFT p90 < 120 s and max < 180 s, short p99 < 5 s, gaps < 5 s, decoders kept" {
    var o = try simulate(.{});
    const p90 = Out.pct(o.ttft[2][0..o.nt[2]], 90);
    const max = Out.pct(o.ttft[2][0..o.nt[2]], 100);
    try expect(o.nt[2] >= 10 and p90 < 120 and max < 180);
    try expect(Out.pct(o.short_ttft[0..o.ns], 99) < 5 and o.max_gap < 5);
    try expect(o.long_wait_max < 90); // one 125K prefill here is ~45 s: the running one and one queued ahead
    try expect(o.min_decoders >= 8 and o.decoder_spills == 0);
    // without bursts the order alone: what the bursts buy
    var n = try simulate(.{ .burst = 0 });
    try expect(Out.pct(n.ttft[2][0..n.nt[2]], 90) > p90 + 50);
}

test "serial: a 250K prompt beside 12 decoders and a looping 100K worker completes, decoders kept, no decoder spilled" {
    // 2,158 pages at its end beside 12 decoders' 936 and the floor's 312 is more than 3,081: it takes the decoders'
    // margin (hard 624) after HEAD_WAIT_S and the floor after twice that; the decoders and shorts go on
    var o = try simulate(.{ .long_workers = 1, .long_sizes = &.{100_000}, .once = .{ .size = 250_000, .at = 300 } });
    try expect(o.once_ttft != null and o.once_ttft.? < 300);
    try expect(Out.pct(o.short_ttft[0..o.ns], 99) < 5 and o.max_gap < 5);
    try expect(o.min_decoders >= 8 and o.decoder_spills == 0);
}

// Modelled (20 min, one extra short every 15 s): 2,400 / 2,000 / 1,800 pages: 30 / 22 / 20 long requests, no spill,
// short p99 1.5 s, all 12 decoders. 1,600 (a 125K prompt does not fit beside 12 decoders' hard needs): level 3 thins
// the decoders to 8 as their replies end, the shorts' long fill goes out and back 3 times, short p99 4.4 s, 3 long
// requests: slow, never stuck, no decoder spilled.
test "serial on smaller pools: spilled long fills come back and finish; decoders kept at the floor; never stuck" {
    for ([_]usize{ 2400, 2000, 1800, 1600 }) |cap| {
        var o = try simulate(.{ .cap = cap, .seconds = 1200, .extra = 1, .every = 15 });
        try expect(o.long_done >= 3); // no deadlock
        try expect(o.min_decoders >= MIN_DECODERS and o.decoder_spills == 0);
        try expect(Out.pct(o.short_ttft[0..o.ns], 99) < 5 and o.max_gap < 5);
        if (cap == 1600) try expect(o.fill_spills > 0 and o.level3 > 0);
    }
}

test "serial: the head leaves the floor for shorts beside the decoders' reserves; a short fits at once" {
    var s: [16]Slot = @splat(.{});
    for (0..12) |i| s[i] = .{ .kind = .decoding, .pos = 400, .admitted = i + 1 };
    s[12] = .{ .kind = .decoding, .pos = 105_100, .admitted = 13 }; // a long reply
    const v: View = .{ .slots = &s, .capacity = PROD, .layers = LAYERS, .ctx = CTX };
    // the 125K head grows to what leaves 4 short reserves beside 936 + 936
    var end: usize = 1024;
    while (v.serialFitsAt(14, end, SHORT_FLOOR, 0)) : (end += 1024) {
        s[14] = .{ .kind = .filling, .pos = end, .prompt = 125_000, .admitted = 14 };
    }
    try expect(end < 125_000); // it waits (level 0) for the long reply to end
    try expect(v.held(null) + v.floorPages(SHORT_FLOOR) <= PROD);
    s[15] = .{ .kind = .decoding, .pos = 23 }; // a short: its hard need and its reserve are there
    try expect(v.held(null) <= PROD);
    // at level 2 the head takes the decoders' margin and the floor; only their hard needs stay
    try expect(v.serialFitsAt(14, end, SHORT_FLOOR, 2));
}

test "serial model printout (TF_POOL_MODEL=1 prints every variant)" {
    if (std.c.getenv("TF_POOL_MODEL") == null) return;
    const variants = [_]struct { name: []const u8, m: Model }{
        .{ .name = "default", .m = .{} },
        .{ .name = "no decode share after a burst", .m = .{ .decode_after = 0 } },
        .{ .name = "decode share 0.3 after a burst", .m = .{ .decode_after = 0.3 } },
        .{ .name = "no bursts", .m = .{ .burst = 0 } },
        .{ .name = "250K beside a looping 100K worker", .m = .{ .long_workers = 1, .long_sizes = &.{100_000}, .once = .{ .size = 250_000, .at = 300 } } },
    };
    for (variants) |x| {
        var o = try simulate(x.m);
        show(x.name, &o);
    }
}

test "fn-final: a pool smaller than the short floor never passes levels 0 and 1; prod's pool always can" {
    const empty: [4]Slot = @splat(.{});
    const tight: View = .{ .slots = &empty, .capacity = 230, .layers = LAYERS, .ctx = CTX };
    try expect(!tight.floorFits(4096, SHORT_FLOOR)); // the floor's reserves alone pass 230 pages
    try expect(!tight.serialFitsAt(null, 4096, SHORT_FLOOR, 0) and !tight.serialFitsAt(null, 4096, SHORT_FLOOR, 1));
    try expect(tight.floorFits(4096, 0));
    const roomy: View = .{ .slots = &empty, .capacity = PROD, .layers = LAYERS, .ctx = CTX };
    try expect(roomy.floorFits(4096, SHORT_FLOOR) and roomy.floorFits(250000, SHORT_FLOOR));
}

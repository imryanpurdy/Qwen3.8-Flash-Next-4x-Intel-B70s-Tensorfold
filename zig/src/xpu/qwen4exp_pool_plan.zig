//! The flash lanes' KV pool decisions (xpu_flash_lanes.zig), kept pure so the CPU tests pin them. Built with the
//! progress watchdog (fn-watchdog3); on whether or not it is since fn-watchdog4 (Nov 28: a streaming request dying
//! because the pool filled is an engine correctness bug, so TF_FLASH_PROGRESS_S=0 never turns its fix off).
//! fn-watchdog3's tight-pool window (Nov 27, 230 pages a card) failed on each:
//!   - a spilled stream asked back needs 64 pages of margin over its own: a 23K-token stream (182 pages) needs 246 of
//!     230, so it could never come back through the rounds (poolBetween), only through the lone 60 s wait when nothing
//!     ran (wakeOne), which then failed ("did not come back from the host tier in 60 s", 4 times, the host loop blocked
//!     63.6 s a time: the cap went unchecked past 300 s and the engine sat still, so global-stall ends followed);
//!   - each rescue of a stream on the host tier replaced the one before as "comes back first", so the first rescued
//!     (the 23K stream) lost its place to every small decoder rescued after it;
//!   - a prompt pass whose pages did not come within 2 s ended its request with PoolFull mid-stream.
//! Every decision here runs the same with the watchdog off (TF_FLASH_PROGRESS_S=0); firstRescued orders only what the
//! watchdog's rescues numbered (none when it is off: every rescue number 0, so null).
//! fn-watchdog4c (Nov 28): fn-watchdog4b's tightoff arm (watchdog off, 230 pages) starved three ways, none of them a
//! PoolFull death: a prompt pass retried its chunk 152 times (the mapper had mapped ahead for a stream it had brought
//! back that the lanes had not taken back yet: pages no one could steal or count); a spilled 156-page stream never came
//! back beside sustained decoder admissions (its return needs 220 of 230 pages and nothing reserved them with the
//! watchdog off); a 23K-token prompt never began (each visit's spills were refilled by returns and admissions before
//! the next). The pool's own progress guarantee, on whatever the watchdog: firstWaiter / admitStops (the oldest stream on
//! the host tier past wait_bound_ns is reserved and no new pass begins until it is back), returnPages (a return counted
//! at no more than the whole pool), land_wait_ms (a pass's spills land before it is priced).
//! fn-watchdog4d (Nov 29, the review's words): the guarantee is progress, not a fixed time. Once the first return has
//! waited wait_bound_ns, admissions stop and its pages are reserved; poolPressure spills colder streams until the pool's
//! count (the reservation in it) fits, but the return also asks its margin (returnMargin) and the last running stream is
//! never spilled. So it comes back within wait_bound_ns + the remaining output of the streams that stay on the cards
//! (the last running one, and those inside the margin's band) + one resume. No deadlock: with admissions stopped the
//! cards only drain. In the tight window that remainder is a 256-token decoder (bigdec stops at about 60 tokens); in
//! prod a long reply on the cards delays the return by that reply's remaining output. The landing wait is bounded by
//! the clock. What shows a pool that never fills runs the same paths and bits is the window's cand arm (snap identity
//! against the base, the replay's TTFT), not the CPU model (its fix paths all sit behind a spill).
//! The final candidate (fn-final-wd-fair2, the D1 ruling, Nov 29): no time-based pause. Admission is page-budget
//! based: the pool's first waiter (the watchdog's first rescued; else the oldest stream on the host tier, or a prompt
//! pass whose start was refused, whichever waited first: firstWaiting, by the lanes' one sequence) has its pages
//! reserved from the moment it waits (a return: returnPages plus its returnMargin; a refused start: its pass). A new
//! prompt pass, short or long, is admitted when its pages fit in what is free less that reservation (reserves), and held
//! only when they do not; nothing waits on a clock. A waiter never reserves against one that waited before it (a stream
//! spilled for a pass that is starting is younger than that pass: its own victims never block it), and the streams on
//! the cards are never spilled for a reservation (growth is measured on the cards alone): the first comes back as the
//! cards drain, which admissions can no longer prevent. wait_bound_ns, firstWaiter and admitStops are gone; the two
//! clock-bounded waits (land_wait_ms, the whole pass's 4 s start wait) stay only as backstops
//! (TF_FLASH_POOL_BACKSTOP=0, test only, turns both off).
const std = @import("std");

/// Pages of margin a return asks over everything the running streams need soon (poolBetween's 64).
pub const margin_pages: usize = 64;

/// The margin a `want`-page return asks in a `capacity`-page pool: 64, less when the stream alone would leave fewer,
/// so a stream the pool held before can always come back when nothing else holds pages.
pub fn returnMargin(capacity: usize, want: usize) usize {
    return @min(margin_pages, capacity -| want);
}

/// Whether a `want`-page return fits beside `used` pages (everything else held or promised).
pub fn returnFits(capacity: usize, used: usize, want: usize) bool {
    return used + want + returnMargin(capacity, want) <= capacity;
}

/// The rescued streams' order: the slot with the smallest nonzero rescue number among `eligible` (spilled, on the host
/// tier, still owned) comes back first; null: none rescued. A later rescue never takes an earlier one's place.
pub fn firstRescued(seqs: []const u64, eligible: []const bool) ?usize {
    var best: ?usize = null;
    for (seqs, eligible, 0..) |s, e, i| {
        if (!e or s == 0) continue;
        if (best == null or s < seqs[best.?]) best = i;
    }
    return best;
}

/// The pool's first waiter among the streams on the host tier and a refused prompt pass (fn-final, D1): the eligible
/// slot (owned and paused by the pool) with the smallest sequence number (`seqs`: the lanes' one counter, stamped when
/// it was paused), if it waited before the pending start's claim (`claim_seq`; maxInt: none); null: the claim waited
/// first, or nothing waits. Oldest first: a later spill never takes its place, and no clock decides it.
pub fn firstWaiting(seqs: []const u64, eligible: []const bool, claim_seq: u64) ?usize {
    var best: ?usize = null;
    for (seqs, eligible, 0..) |s, e, i| {
        if (!e) continue;
        if (best == null or s < seqs[best.?]) best = i;
    }
    const b = best orelse return null;
    return if (seqs[b] < claim_seq) b else null;
}

/// Whether the first waiter's reservation binds an asker (page-budget admission): a new request always (`asker`
/// maxInt), a prompt pass about to begin only when the first waited before it was first seen (`first` < `asker`). A
/// stream spilled for a starting pass is younger than it, so a pass is never held by its own victims.
pub fn reserves(first: u64, asker: u64) bool {
    return first < asker;
}

/// Pages a spilled stream's return is counted at: what it held, or its next 256 tokens' need if more, but never past
/// the whole pool: it held its pages on the cards before, so it can always come back alone (a return asked for more
/// than the pool would wait forever, and with admissions stopped for it nothing else would begin either); at the pool's
/// end the reply then ends as length (poolShortAlone).
pub fn returnPages(capacity: usize, held: usize, need: usize) usize {
    return @max(held, @min(need, capacity));
}

/// A prompt about to begin (or a chunk retried) waits this long at most (by the clock), inside its visit, for the spills
/// it asked to land before it is priced (startShort): between visits the rounds' returns and new admissions would take the
/// pages those spills free, and the pass would never begin (fn-watchdog4b's tightoff spill23k: 2,285 spills, no row).
/// fn-final: a backstop only. A refused start claims its pages (the pool's first waiter once it waited first), so the
/// room its spills free is reserved to it between visits by pages, not by this wait (TF_FLASH_POOL_BACKSTOP=0: off).
pub const land_wait_ms: u64 = 2000;

/// A prompt pass's chunk whose pages did not come (the pool's 2 s wait, qwen4exp_pool.need): retried at the next visit
/// after colder streams go to the host tier, instead of ending the request mid-stream. Nothing ran for the chunk: the
/// wait is the forward's first step (qwen4exp_tp4.forwardRowsNext), before any row is written.
pub fn poolRetry(e: anyerror) bool {
    return e == error.PoolFull or e == error.PoolStalled;
}

/// A prompt pass begins only when its whole pass is priced: its pages fit beside everything else the pool holds or
/// promised (`others`, the slot's own stale charge left out). Short (spills still in flight, marked streams still
/// mapped): it does not begin, and waits (the lane host asks again; the watchdog rescues and caps it); never a pass
/// that begins over-committed and dies mid-stream with PoolFull (fn-watchdog3's tight arm, cases 0 and 3).
pub fn startFits(capacity: usize, others: usize, pages: usize) bool {
    return others + pages <= capacity;
}

/// A colder stream the pool takes room from: to the host tier, or, when the host spill budget is full, held on the
/// cards (paused, its pages kept, no growth) so the streams that run get the pages it would have grown into.
pub const Victim = enum { spill, hold };
pub fn victimAction(budget_ok: bool) Victim {
    return if (budget_ok) .spill else .hold;
}

/// A running decoder whose next round's rows (`next` pages: its position, a window of up to 64 rows and the slack) do
/// not fit beside what everything else holds, once no colder stream is left to spill or hold: at the KV pool's end
/// (its next rows past the whole pool, nothing else on it could make room) it ends as `length`, one reply's context
/// limit; otherwise it waits on the cards (hold) until pages free. Never PoolFull mid-stream.
pub const Short = enum { hold, end };
pub fn shortStream(capacity: usize, next: usize) Short {
    return if (next > capacity) .end else .hold;
}

/// The hold's measure and its release use one count (`on_cards`: what the streams on the cards hold or need, a rescued
/// return's reservation and work in flight left out): held when its next pages do not fit beside it, back as soon as
/// they do. Measured apart, a held stream could wait on a reservation for a return that waits on it: a deadlock.
pub fn holdNow(capacity: usize, on_cards: usize, next: usize) bool {
    return on_cards + next > capacity;
}
pub fn holdEnds(capacity: usize, on_cards: usize, need: usize) bool {
    return on_cards + need <= capacity;
}

test "a return's margin: 64 pages, less when the stream alone leaves fewer; the window's 182-page stream in 230 pages" {
    try std.testing.expectEqual(@as(usize, 64), returnMargin(230, 52));
    try std.testing.expectEqual(@as(usize, 64), returnMargin(230, 166));
    try std.testing.expectEqual(@as(usize, 48), returnMargin(230, 182));
    try std.testing.expectEqual(@as(usize, 0), returnMargin(230, 230));
    try std.testing.expectEqual(@as(usize, 0), returnMargin(230, 240)); // never underflows
    // the failure: spill23k's stream (182 pages, 184 with its next 256 tokens) asked 64 pages over its own: never fits
    try std.testing.expect(184 + margin_pages > 230);
    // now: back when nothing else holds pages, not beside one small decoder (52 pages)
    try std.testing.expect(returnFits(230, 0, 184));
    try std.testing.expect(!returnFits(230, 52, 184));
    // small streams keep the 64 pages they always had
    try std.testing.expect(returnFits(230, 114, 52));
    try std.testing.expect(!returnFits(230, 115, 52));
}

test "the rescued order: the first rescued comes back first; a later small rescue never takes its place" {
    // the window's order: slot 7 (the 23K stream) rescued first, then slots 0, 6, 9, 5 (small decoders)
    var seqs: [16]u64 = @splat(0);
    var elig: [16]bool = @splat(true);
    seqs[7] = 1;
    seqs[0] = 2;
    seqs[6] = 3;
    seqs[9] = 4;
    seqs[5] = 5;
    try std.testing.expectEqual(@as(?usize, 7), firstRescued(&seqs, &elig));
    // the old single `rescue_slot` was the last one written: slot 5
    elig[7] = false; // slot 7 back on the cards (or ended)
    try std.testing.expectEqual(@as(?usize, 0), firstRescued(&seqs, &elig));
    seqs = @splat(0);
    try std.testing.expectEqual(@as(?usize, null), firstRescued(&seqs, &elig));
}

test "a prompt chunk's PoolFull / PoolStalled is retried; any other error still ends the request" {
    try std.testing.expect(poolRetry(error.PoolFull));
    try std.testing.expect(poolRetry(error.PoolStalled));
    try std.testing.expect(!poolRetry(error.Cancelled));
    try std.testing.expect(!poolRetry(error.OutOfMemory));
    try std.testing.expect(!poolRetry(error.ContextFull));
}

test "pricing at the start: a prompt begins only when its whole pass fits; the window's spill19k beside a 52-page resume" {
    // spill19k: ~19.3K prompt tokens + slack + 256, ~182 pages in a 230-page pool
    try std.testing.expect(startFits(230, 48, 182));
    try std.testing.expect(!startFits(230, 52, 182)); // the failure: it began with 52 pages still held and starved
    try std.testing.expect(startFits(230, 0, 230));
}

test "a long reply's growth under a full pool: colder streams spill, or wait on the cards when the host budget is full; only the pool's end ends it, as length" {
    try std.testing.expectEqual(Victim.spill, victimAction(true));
    try std.testing.expectEqual(Victim.hold, victimAction(false));
    try std.testing.expectEqual(Short.hold, shortStream(230, 208)); // bigdec at ~20K tokens: waits for pages, never PoolFull
    try std.testing.expectEqual(Short.hold, shortStream(230, 230));
    try std.testing.expectEqual(Short.end, shortStream(230, 231)); // the whole pool cannot hold its next rows: length
}

test "a hold and its release use one measure: a big stream held while a spill was in flight runs again once it lands, a reserved small return pending" {
    // the tight arm's shape: bigdec at 208 pages, one decoder's spill in flight (52), a rescued decoder's return
    // reserved (52); the in-flight spill is not a reason to hold (poolShortAlone returns while the mapper is busy)
    const bigdec_next: usize = 208;
    try std.testing.expect(!holdNow(230, 0, bigdec_next)); // measured on the cards, the reservation left out
    try std.testing.expect(holdEnds(230, 0, bigdec_next)); // and if held, released by the same count
    // measured with the reservation, the release would wait for the return, and the return for the release
    try std.testing.expect(!holdEnds(230, 52, bigdec_next));
    try std.testing.expect(!returnFits(230, bigdec_next, 52));
}

test "the pool's first waiter (fn-final, D1): the oldest on the host tier or the refused start, by sequence; no clock" {
    var seqs: [16]u64 = @splat(0);
    var elig: [16]bool = @splat(false);
    const none = std.math.maxInt(u64);
    try std.testing.expectEqual(@as(?usize, null), firstWaiting(&seqs, &elig, none)); // nothing waits
    // tightoff's shape: spill19k (slot 0) paused first (seq 10), decoders paused after it (11..17)
    seqs[0] = 10;
    elig[0] = true;
    for (1..8) |i| {
        seqs[i] = 10 + i;
        elig[i] = true;
    }
    try std.testing.expectEqual(@as(?usize, 0), firstWaiting(&seqs, &elig, none)); // at once: no bound to wait out
    elig[0] = false; // back on the cards (or ended): the next oldest at once
    try std.testing.expectEqual(@as(?usize, 1), firstWaiting(&seqs, &elig, none));
    // a refused start first seen at seq 9 waited before every one of them: it is the first waiter (null here)
    try std.testing.expectEqual(@as(?usize, null), firstWaiting(&seqs, &elig, 9));
    // one first seen at seq 13: slot 1 (seq 11) waited before it
    try std.testing.expectEqual(@as(?usize, 1), firstWaiting(&seqs, &elig, 13));
}

test "a reservation binds every new request and the passes first seen after it; never a pass its own victims were spilled for; a return is counted within the pool" {
    const new_request = std.math.maxInt(u64);
    try std.testing.expect(reserves(5, new_request));
    try std.testing.expect(reserves(5, 9)); // a pass first seen at 9, after the stream paused at 5
    try std.testing.expect(!reserves(12, 9)); // a decoder spilled at 12 for the pass first seen at 9: not against it
    try std.testing.expect(!reserves(9, 9)); // its own claim
    // spill19k's return: 156 pages held, its next 256 tokens 156: 156; a stream at the pool's end: never past 230
    try std.testing.expectEqual(@as(usize, 156), returnPages(230, 156, 156));
    try std.testing.expectEqual(@as(usize, 182), returnPages(230, 156, 182));
    try std.testing.expectEqual(@as(usize, 230), returnPages(230, 229, 234));
    try std.testing.expect(returnFits(230, 0, returnPages(230, 229, 234))); // alone it always comes back
    try std.testing.expect(!returnFits(230, 0, 234)); // counted at its need it never would
    // page-budget admission in the window's pool: with spill19k's return reserved (156 pages and its 64-page margin)
    // a 22-token decoder (52 pages) is held; once spill19k is back on the cards (156 held, nothing reserved) the same
    // decoder fits beside it: admitted after its return, never in front of it
    try std.testing.expect(52 + 156 + returnMargin(230, 156) > 230);
    try std.testing.expect(156 + 52 <= 230);
}

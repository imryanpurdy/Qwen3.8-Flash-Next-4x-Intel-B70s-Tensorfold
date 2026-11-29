//! The progress watchdog (a family opts in by setting `Watch.after_ns`; the XPU engine's TF_FLASH_PROGRESS_S, T), v3
//! (Nov 27: a request queued behind work that progresses is never failed; the agents' replay TTFT p99 is 63.7 s, so a
//! per-request 60 s fail would error real requests). It knows no policy: it reads only what the lane host keeps per
//! job, so it holds under every family policy (prod's spill-to-admit, fair2's serial head, START_NEED on or off).
//!
//! Progress, read once a lane-host loop on the engine thread:
//!   a job's own: a prompt pass ran a chunk (Stream.steps_ran, the family's count; fill_at / cached where it reports
//!     them) or ended (it decodes); a reply delivered a token (Job.delivered); a queued request was admitted;
//!   the engine's (global): any job's own progress, an admission (LaneHost.admissions), or a reply that completed
//!     (stop / length; LaneHost.finish -> `ended`). Nothing else: a spill or a resume between the cards and the host
//!     tier is not progress (a pool that only moves streams back and forth is the livelock this catches), a cancel is
//!     not, and an end the watchdog made is not.
//! The rules (T = after_ns, N = cap_mult; a job is watched while it holds a lane or waits for pool room):
//!   rescue:   a job with no progress of its own for T is rescued, whatever it waits on (others progressing or not):
//!             a prompt first in the lane host's fill order, a request queued for pool room first in the queue (no
//!             later request passes it), the family's hook (XPU: a stream on the host tier comes back first, colder
//!             streams spilled for it). It is rescued again every further T while it gets closer: the family's
//!             `short` (pages it is short of admission or of its return) fell since its last rescue, or is 0.
//!   stall:    the ENGINE made no progress on anything for 2T (a true livelock): the youngest stalled job ends ("no
//!             forward progress: the engine made no progress on any request ..."; the server's 503, code
//!             engine_stalled), one at a time: the engine's clock starts again at each such end, so a further end
//!             needs another 2T with no progress on anything (a stall one end resolves ends no more, even when the
//!             freed room takes a while to show as a token). Admitted jobs end before queued ones (an end frees what
//!             an admitted job holds; a queued one holds nothing).
//!   cap:      N x T of no progress of its own, whatever it waits on (others moving included): it ends the same way
//!             (words.capped). The absolute cap: "never sit an hour" is a guarantee. N = 10 (300 s at T = 30 s,
//!             TF_FLASH_PROGRESS_CAP): over twice the longest legitimate such wait (a paused reply or a pool-room
//!             request behind one 250K prefill at decode share 0.5, ~125 s) and over four times the agents' replay
//!             TTFT p99 (63.7 s, itself chunks of progress).
//!   never:    a request the family says can never fit (Admit.never: the KV pool could not hold its prompt with
//!             nothing else running) ends at once, before it waits for anything: words a 400 context_length_exceeded
//!             is built from (never_prefix), naming the largest prompt the pool holds.
//!   A host loop that blocked in one call longer than `gap_ns` charges the engine nothing for that call (the cap's own
//!   clock counts it). The cap is checked between host-loop calls, so a family must never block the engine thread
//!   (XPU: no 60 s wait for a return; Watch.upkeep's tick moves the pool while no stream runs).
//! Every end (LaneHost.finish) whose longest stretch without progress of its own reached T / 2 logs it (`ended`).
//! Not watched: a request queued for a lane (engine_busy), a cut or a disk read (it holds nothing; its wait ends when
//! a lane holder ends, and every lane holder is watched and capped), and a lone driver's job.
//! Reply bits never depend on it: it reads counters the host already keeps, and acts only on a job that has shown no
//! progress of its own for T (a rescue reorders the order prompts and resumes are taken in, never a row's values). The
//! one change without a threshold is lane_host_fill's `refused` break (a refused short prompt ends a visit's short
//! prompts), on while the watchdog is or the family counts its steps (Watch.steps).
//! Not the watchdog's (fn-watchdog4, Nov 28: a streaming request dying because the KV pool filled is an engine
//! correctness bug, so its fix is on whether or not the watchdog is): `Watch.upkeep` (the family's pool tick, every
//! check, TF_FLASH_PROGRESS_S=0 included) and `Watch.steps` (the refused break). after_ns 0 turns off only the
//! watchdog's own acts: rescues, ends, the never-fit refusal and the test stall.
//! TF_FLASH_PROGRESS_TEST_STALL (`Watch.test_stall`, off by default; the positive control): long prompts are held
//! before their first chunk (the lane host never asks the family for them) so the watchdog must act; `rescue`: each
//! hold ends at its rescue (the prompt then runs and completes); `fail`: no hold ends; `alt`: the 1st, 3rd, ... long
//! prompt released at its rescue, the 2nd, 4th, ... held for good. A held-for-good prompt is rescued every T while
//! other work progresses and ends at the cap (N x T); alone (nothing else in the engine), the engine makes no progress
//! at all: a true global stall, ended at 2T. The gate sends both shapes.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const Wait = @import("wait_reason.zig").Wait;

pub const Kind = enum { queued, prompt, decode };

/// What a family's rescue did for a stalled stream.
pub const Action = enum {
    /// nothing it could do (the lane host still puts a prompt first, and a queued request first in the queue)
    none,
    /// colder streams go to the host tier so this one (on the host tier) comes back first
    spill,
    /// it goes first at the family's next chance (a prompt that has not started, a queued request)
    priority,
};

pub const Rescue = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, s: *lanes.Stream, kind: Kind) Action,
    /// Pages `s` is short of what it waits for (admission for a queued request or a prompt that has not begun, its
    /// return for a stream on the host tier; `prompt` its prompt's length); 0: none (it could go now); null hook:
    /// always 0. The repeat rule's "closer" (the rescue's log line names it too).
    short: ?*const fn (ctx: *anyopaque, s: *lanes.Stream, kind: Kind, prompt: u32) u64 = null,
};

/// The family's pool upkeep (fn-watchdog4): `tick` once every check, before anything is read (engine thread, between
/// rounds), whether or not the watchdog is on: the family's own bookkeeping that no round reaches while none runs
/// (XPU: every stream paused by the KV pool: marked ones to the mapper, held ones run again once they fit, the next
/// return asked back, without waiting). It must never block: the cap is checked only between host-loop calls.
pub const Upkeep = struct {
    ctx: *anyopaque,
    tick: *const fn (ctx: *anyopaque) void,
};

/// The positive control's forced stall (TF_FLASH_PROGRESS_TEST_STALL; off by default).
pub const TestStall = enum { off, rescue, fail, alt };

/// A job's forced stall (TestStall): not decided yet, none, held until its rescue, held for good.
pub const Hold = enum { unset, none, until_rescue, forever };

/// No `short` reading yet (a job's first rescue).
const unread: u64 = std.math.maxInt(u64);

pub const Watch = struct {
    /// No progress of its own this long: rescue; the engine's none for twice it: the youngest stalled job ends. 0: the
    /// watchdog is off (the default for every family).
    after_ns: u64 = 0,
    /// The absolute cap, in multiples of after_ns: no progress of its own this long, charged or not, and a job ends.
    cap_mult: u32 = default_cap_mult,
    rescue: ?Rescue = null,
    /// The family's pool tick, every check, the watchdog on or off (fn-watchdog4); null: none.
    upkeep: ?Upkeep = null,
    /// The family counts Stream.steps_ran (a step that ran nothing told its prompt to wait): lane_host_fill's refused
    /// break is on with it, the watchdog on or off (fn-watchdog4; XPU: always). The watchdog on turns the break on too.
    steps: bool = false,
    test_stall: TestStall = .off,
    test_seq: u64 = 0, // long prompts the test stall has decided on (alt: odd ones released at their rescue)
    /// A loop gap longer than this (one blocking call) is no one's stall.
    gap_ns: u64 = 5 * std.time.ns_per_s,
    /// Tests: the clock (null: the host's awake clock).
    now: ?*const fn (ctx: *anyopaque) i96 = null,
    now_ctx: *anyopaque = undefined,
    last: i96 = 0,
    /// The engine's last progress (any job's, an admission, a completion); 0: nothing watched yet.
    still_since: i96 = 0,
    seen_admissions: u64 = 0,
    completed: u64 = 0, // replies that ended stop / length (`ended`): the engine's progress too
    seen_completed: u64 = 0,
    ending: bool = false, // an end the watchdog makes is in flight: `ended` counts it as no one's progress
    rescued: u64 = 0,
    failed: u64 = 0,
    capped: u64 = 0, // of `failed`, those the absolute cap ended
    stalls: u64 = 0, // of `failed`, those a global stall (2T) ended
    never: u64 = 0, // requests that could never fit, ended at once (not in `failed`)

    pub const default_cap_mult: u32 = 10;
    pub const min_cap_mult: u32 = 2; // the cap never comes before the global stall's end
    pub const max_cap_mult: u32 = 120;

    pub fn cap_ns(w: *const Watch) i96 {
        return @as(i96, w.after_ns) * w.cap_mult;
    }
};

/// A job's watch: what it showed at its last progress, and since when.
pub const JobWatch = struct {
    start: i96 = 0, // when it was first watched in its current kind; 0: not watched yet (the next check starts it)
    own: i96 = 0, // its last progress of its own (the rescue's and the absolute cap's clock: no excuse moves it)
    kind: Kind = .queued,
    delivered: usize = 0,
    steps: u64 = 0,
    fill: u32 = 0,
    cached: u32 = 0,
    last_rescue: i96 = 0, // its last rescue in this stretch; 0: none
    short: u64 = unread, // the family's `short` at its last rescue
    front: bool = false, // a queued request the watchdog rescued: first in the queue, no later request passes it
    hold: Hold = .unset, // TF_FLASH_PROGRESS_TEST_STALL's decision for it (lane_host_fill asks testHeld)
    worst: i96 = 0, // its longest stretch without progress of its own so far (its end line, `ended`)
    requeued: bool = false, // back in the queue after its admission (LaneMemory): its next admission is not progress
};

/// The words a stalled request ends with: each starts with api.progress_prefix (the server's 503).
pub const words = struct {
    pub const stalled = api.progress_prefix ++ " the engine made no progress on any request (no prompt chunk, no token, no admission, no completed reply) for twice TF_FLASH_PROGRESS_S, a livelock; this request ended to break it instead of waiting without bound: retry shortly";
    pub const capped = api.progress_prefix ++ " this request made no progress of its own (no prompt chunk, no token, no admission) for TF_FLASH_PROGRESS_S x TF_FLASH_PROGRESS_CAP, waits on other requests included (the absolute cap); it ended instead of waiting without bound: retry shortly";
};

/// The words a request that can never fit ends with (the server's 400 context_length_exceeded is the text after the
/// prefix: it starts with the wording clients match to compact).
pub fn neverWords(buf: []u8, prompt: usize, limit: u32) []const u8 {
    return std.fmt.bufPrint(buf, "{s}This server's maximum context length is {d} tokens for one request (all of its KV pool, with nothing else running), but the prompt has {d} tokens: it can never fit, so it ended at once instead of waiting. Compact or shorten the conversation.", .{ api.never_fits_prefix, limit, prompt }) catch api.never_fits_prefix ++ "the prompt can never fit this server's KV pool. Compact or shorten the conversation.";
}

fn clock(h: *const LaneHost) i96 {
    const w = &h.progress;
    if (w.now) |f| return f(w.now_ctx);
    return std.Io.Clock.awake.now(h.io).toNanoseconds();
}

fn filling(h: *const LaneHost, job: *const Job) bool {
    for (h.filling.items) |j| if (j == job) return true;
    return false;
}

/// The kind a job is watched as now; null: not watched (a lone driver's, ended, or between lists).
fn kindOf(h: *const LaneHost, job: *const Job) ?Kind {
    if (h.lone_job == job) return null;
    if (filling(h, job)) return .prompt;
    if (!job.started or job.stream.finished or job.prefilled == null) return null;
    return .decode;
}

/// Its own progress since the last check (a first sighting or a new kind counts: an admission or a pass's end).
fn moved(w: *const JobWatch, kind: Kind, job: *const Job) bool {
    if (w.start == 0) return true;
    if (w.kind != kind) return !w.requeued; // a requeued job admitted again: not progress of its own (rekind)
    return switch (kind) {
        .prompt => job.stream.steps_ran != w.steps or job.stream.fill_at.load(.monotonic) != w.fill or job.stream.cached != w.cached,
        .decode => job.delivered != w.delivered,
        .queued => false,
    };
}

/// A requeued job admitted again: watched in its new kind from now, its own clock kept (no progress of its own).
fn rekind(w: *JobWatch, kind: Kind, job: *const Job, now: i96) void {
    const own = w.own;
    mark(w, kind, job, now);
    w.own = own;
}

fn mark(w: *JobWatch, kind: Kind, job: *const Job, now: i96) void {
    const hold = w.hold; // read before the literal writes through `w`
    const worst = if (w.own != 0) @max(w.worst, now - w.own) else w.worst;
    w.* = .{ .start = now, .own = now, .kind = kind, .delivered = job.delivered, .steps = job.stream.steps_ran, .fill = job.stream.fill_at.load(.monotonic), .cached = job.stream.cached, .hold = hold, .worst = worst };
}

/// Whether a queued job's wait is the pool's (watched) and not a lane's, a cut's or a read's.
fn poolWait(r: Wait) bool {
    return r == .pool_room or r == .kv_pool or r == .ledger_bytes;
}

/// A stalled job the engine's clock may end: the youngest so far (admitted: the latest admission; queued: the latest
/// submit), admitted before queued.
const Pick = struct {
    job: ?*Job = null,
    queued: bool = false,
    key: i96 = 0,

    fn offer(p: *Pick, job: *Job, queued_: bool, key: i96) void {
        if (p.job != null and p.queued != queued_) {
            if (queued_) return; // an admitted one is already picked
        } else if (p.job != null and key <= p.key) return;
        p.* = .{ .job = job, .queued = queued_, .key = key };
    }
};

/// Once a lane-host loop (engine thread): every watched job's progress, its rescues, the absolute cap, and the end of
/// the youngest stalled job when the engine made no progress for twice the threshold.
pub fn check(h: *LaneHost) void {
    const w = &h.progress;
    // the family's pool tick (never blocks): what no round reaches while none runs; the watchdog on or off (fn-watchdog4)
    if (w.upkeep) |u| u.tick(u.ctx);
    if (w.after_ns == 0) return;
    const now = clock(h);
    const gap: i96 = if (w.last != 0) now - w.last else 0;
    w.last = now;
    const blocked = gap > w.gap_ns;
    if (blocked) std.log.info("lane host: progress watchdog: the host loop spent {d:.1} s in one call; no request is charged for it", .{@as(f64, @floatFromInt(gap)) / 1e9});
    if (blocked and w.still_since != 0) w.still_since += gap; // the engine's clock only: the cap counts it
    const after: i96 = w.after_ns;
    // the engine's progress since the last check: any watched job's own, an admission, a completed reply
    var moves: [64]bool = undefined;
    const n = @min(h.admitted.items.len, moves.len);
    var any = h.admissions != w.seen_admissions or w.completed != w.seen_completed;
    w.seen_admissions = h.admissions;
    w.seen_completed = w.completed;
    var watched: usize = 0;
    for (h.admitted.items[0..n], 0..) |job, i| {
        const kind = kindOf(h, job) orelse {
            moves[i] = false;
            continue;
        };
        watched += 1;
        moves[i] = moved(&job.watch, kind, job);
        if (moves[i]) any = true;
    }
    watched += queuedWatched(h);
    if (any or watched == 0 or w.still_since == 0) w.still_since = now;
    const still = now - w.still_since; // the engine's time without progress on anything
    var fail: [64]?*Job = @splat(null);
    var nf: usize = 0;
    var pick: Pick = .{};
    var due_rescue: [64]bool = @splat(false);
    for (h.admitted.items[0..n], 0..) |job, i| {
        const kind = kindOf(h, job) orelse {
            const hold = job.watch.hold;
            const worst = job.watch.worst;
            job.watch = .{ .hold = hold, .worst = worst };
            continue;
        };
        if (moves[i]) {
            mark(&job.watch, kind, job, now);
            continue;
        }
        if (job.watch.kind != kind) rekind(&job.watch, kind, job, now);
        const own = now - job.watch.own;
        // the absolute cap first: no excuse resets `own`
        if (own >= w.cap_ns()) {
            fail[nf] = job;
            nf += 1;
            continue;
        }
        if (still >= 2 * after and now - @max(w.still_since, job.watch.start) >= 2 * after) pick.offer(job, false, @intCast(job.seq));
        due_rescue[i] = own >= after;
    }
    // rescues after the pick: the job a global stall ends in this check is not rescued first
    for (h.admitted.items[0..n], 0..) |job, i| if (due_rescue[i] and job != pick.job) rescue(h, job, job.watch.kind, now - job.watch.own, now);
    for (fail[0..nf]) |x| end(h, x.?, x.?.watch.kind, now - x.?.watch.own, .cap);
    queued(h, now, still, &pick);
    // a true livelock: the youngest stalled job ends. The engine's clock starts again at the end: another end needs
    // another 2T with no progress on anything (fn-watchdog3's window: without it, an end whose freed room takes a moment
    // to show as a token would be followed by the next stalled job's end at the very next check, ms later, with no new
    // stretch of stillness to charge it to)
    if (pick.job) |job| {
        if (pick.queued) endQueued(h, job, now, .stall) else end(h, job, job.watch.kind, now - job.watch.own, .stall);
        w.still_since = clock(h);
    }
}

const Why = enum { cap, stall };

/// The family's pages short for `job` (0 without a hook).
fn shortOf(h: *LaneHost, job: *Job, kind: Kind) u64 {
    const r = h.progress.rescue orelse return 0;
    const f = r.short orelse return 0;
    return f(r.ctx, &job.stream, kind, @intCast(job.request.prompt.len));
}

/// Whether `job` (no progress of its own for `own` >= the threshold) is rescued now: its first rescue in this stretch,
/// or a further one a threshold after its last while it gets closer (fewer pages short, or none).
fn due(h: *LaneHost, job: *Job, kind: Kind, now: i96) ?u64 {
    const w = &job.watch;
    if (w.last_rescue != 0 and now - w.last_rescue < h.progress.after_ns) return null;
    const short = shortOf(h, job, kind);
    if (w.last_rescue != 0 and short != 0 and short >= w.short) return null; // no closer: it waits (the cap bounds it)
    return short;
}

/// At the threshold (and again every threshold while it gets closer): the prompt first in the lane host's order, the
/// family's rescue, one line.
fn rescue(h: *LaneHost, job: *Job, kind: Kind, own: i96, now: i96) void {
    const short = due(h, job, kind, now) orelse return;
    const again = job.watch.last_rescue != 0;
    job.watch.last_rescue = now;
    job.watch.short = short;
    h.progress.rescued += 1;
    if (kind == .prompt) job.fill_wait = std.math.maxInt(usize) / 2; // aged past every other fill: picked first
    if (job.watch.hold == .until_rescue) {
        job.watch.hold = .none; // the positive control's stall ends at its rescue: its prompt runs from the next visit
        std.log.warn("lane host: progress watchdog: TF_FLASH_PROGRESS_TEST_STALL: request {d}'s held prompt is released by its rescue", .{job.id});
    }
    const action: Action = if (h.progress.rescue) |r| r.call(r.ctx, &job.stream, kind) else .none;
    std.log.warn("lane host: progress watchdog: request {d} ({s}, a {d}-token prompt, {d} tokens out) made no progress of its own for {d:.1} s: rescue{s}: {s}{s}, {d} pages short", .{ job.id, @tagName(kind), job.request.prompt.len, job.delivered, @as(f64, @floatFromInt(own)) / 1e9, if (again) " again (closer)" else "", @tagName(action), if (kind == .prompt) ", its prompt first" else "", short });
}

/// At the absolute cap, or (the youngest stalled job) at a global stall of twice the threshold: the job ends failed
/// with words that say why (a retryable 503 at the server).
fn end(h: *LaneHost, job: *Job, kind: Kind, own: i96, why: Why) void {
    const w = &h.progress;
    w.failed += 1;
    switch (why) {
        .cap => w.capped += 1,
        .stall => w.stalls += 1,
    }
    std.log.warn("lane host: progress watchdog: request {d} ({s}, a {d}-token prompt, {d} tokens out) made no progress of its own for {d:.1} s, the engine none for {d:.1} s{s}: it ends with an error", .{ job.id, @tagName(kind), job.request.prompt.len, job.delivered, @as(f64, @floatFromInt(own)) / 1e9, @as(f64, @floatFromInt(clock(h) - w.still_since)) / 1e9, switch (why) {
        .cap => " (the absolute cap)",
        .stall => " (a global stall: twice the threshold)",
    } });
    w.ending = true;
    defer w.ending = false;
    _ = h.drop(job, if (why == .cap) words.capped else words.stalled);
}

/// LaneHost.finish (every end, completed or failed): a completed reply is the engine's progress; a job whose longest
/// stretch without progress of its own reached half the threshold says so in one line (the gate's server-side check
/// that none came near the cap unnoticed). Off: nothing.
pub fn ended(h: *LaneHost, job: *const Job, reason: api.Reason) void {
    const w = &h.progress;
    if (w.after_ns == 0) return;
    if (!w.ending and (reason == .stop or reason == .length)) w.completed += 1;
    const now = clock(h);
    const last = if (job.watch.own != 0) now - job.watch.own else 0;
    const worst = @max(job.watch.worst, last);
    if (worst * 2 < w.after_ns) return;
    std.log.info("lane host: progress watchdog: request {d} ended ({s}): its longest stretch without progress of its own {d:.1} s (the cap {d:.0} s)", .{ job.id, @tagName(reason), @as(f64, @floatFromInt(worst)) / 1e9, @as(f64, @floatFromInt(w.cap_ns())) / 1e9 });
}

/// TF_FLASH_PROGRESS_TEST_STALL (the positive control; lane_host_fill.step asks before each prompt call): whether
/// `job`'s prompt is held now. A long prompt is decided on at its first ask, before any chunk; a short one never is.
/// Off (or the watchdog off): never, and nothing is read or written.
pub fn testHeld(h: *LaneHost, job: *Job, long: bool) bool {
    const w = &h.progress;
    if (w.test_stall == .off or w.after_ns == 0) return false;
    if (job.watch.hold == .unset) {
        if (!long or job.fill_began) {
            job.watch.hold = .none;
            return false;
        }
        w.test_seq += 1;
        job.watch.hold = switch (w.test_stall) {
            .off => .none,
            .rescue => .until_rescue,
            .fail => .forever,
            .alt => if (w.test_seq % 2 == 1) .until_rescue else .forever,
        };
        std.log.warn("lane host: progress watchdog: TF_FLASH_PROGRESS_TEST_STALL={s}: request {d}'s {d}-token prompt is held before its first chunk ({s})", .{ @tagName(w.test_stall), job.id, job.request.prompt.len, if (job.watch.hold == .until_rescue) "until its rescue" else "for good: rescued while others progress, ended at the cap, or at twice the threshold if nothing else moves" });
    }
    const held = job.watch.hold == .until_rescue or job.watch.hold == .forever;
    // fair2's `pool` order (lane_host_fill.oldestRuns): a test-held long prompt is a wait, not a pass that ran, so the
    // fills behind it are still polled (without this, TF_FLASH_PROGRESS_TEST_STALL=fail under the `pool` order is a
    // global stall the test itself causes)
    if (held) job.stream.fill_waits = true;
    return held;
}

/// Queued requests that wait for pool room (the watched ones); the lock is taken here.
fn queuedWatched(h: *LaneHost) usize {
    h.lock();
    defer h.unlock();
    var k: usize = 0;
    for (h.queued.items) |job| k += @intFromBool(poolWait(job.wait_reason));
    return k;
}

/// Queued requests that wait for pool room: rescued (first in the queue) at the threshold of no admission, again while
/// they get closer, ended at the absolute cap; a stalled one offered to the global stall's end.
fn queued(h: *LaneHost, now: i96, still: i96, pick: *Pick) void {
    const w = &h.progress;
    const after: i96 = w.after_ns;
    var out: [64]?*Job = @splat(null);
    var no: usize = 0;
    h.lock();
    var i: usize = 0;
    while (i < h.queued.items.len) {
        const job = h.queued.items[i];
        // a job the lane host requeued (an admitted one whose memory did not come: LaneMemory) keeps its clock: going
        // back to the queue is not progress of its own (the cap counts from its last chunk, token or admission)
        const requeued = job.watch.own != 0 and (job.watch.kind != .queued or job.watch.requeued);
        const kept_own = job.watch.own; // read before the literals below write through job.watch
        if (!poolWait(job.wait_reason)) {
            const worst = job.watch.worst;
            const first = job.watch.front;
            job.watch = if (requeued) .{ .start = now, .own = kept_own, .kind = .queued, .worst = worst, .front = first, .requeued = true } else .{ .worst = worst, .front = first };
            i += 1;
            continue;
        }
        if (job.watch.start == 0 or job.watch.kind != .queued) {
            const worst = job.watch.worst;
            const first = job.watch.front;
            job.watch = .{ .start = now, .own = if (requeued) kept_own else now, .kind = .queued, .worst = worst, .front = first, .requeued = requeued };
            i += 1;
            continue;
        }
        const own = now - job.watch.own;
        if (own >= w.cap_ns() and no < out.len) {
            out[no] = h.queued.orderedRemove(i);
            no += 1;
            continue;
        }
        if (still >= 2 * after and now - @max(w.still_since, job.watch.start) >= 2 * after) pick.offer(job, true, job.submitted);
        if (own >= after) if (due(h, job, .queued, now)) |short| {
            const again = job.watch.last_rescue != 0;
            job.watch.last_rescue = now;
            job.watch.short = short;
            job.watch.front = true;
            w.rescued += 1;
            const to = front(h, i);
            const action: Action = if (w.rescue) |r| r.call(r.ctx, &job.stream, .queued) else .none;
            std.log.warn("lane host: progress watchdog: queued request {d} (a {d}-token prompt) waited {d:.1} s for pool room: rescue{s}: {s}, first in the queue (from {d} to {d}), {d} pages short", .{ job.id, job.request.prompt.len, @as(f64, @floatFromInt(own)) / 1e9, if (again) " again (closer)" else "", @tagName(action), i, to, short });
        };
        i += 1;
    }
    h.unlock();
    for (out[0..no]) |x| {
        const job = x.?;
        w.failed += 1;
        w.capped += 1;
        std.log.warn("lane host: progress watchdog: queued request {d} (a {d}-token prompt) waited {d:.1} s for pool room (the absolute cap): it ends with an error", .{ job.id, job.request.prompt.len, @as(f64, @floatFromInt(now - job.watch.own)) / 1e9 });
        w.ending = true;
        h.finish(job, .failed, words.capped);
        w.ending = false;
    }
}

/// A queued job the global stall picked: off the queue, ended with the stall's words.
fn endQueued(h: *LaneHost, job: *Job, now: i96, why: Why) void {
    const w = &h.progress;
    h.lock();
    const found = for (h.queued.items, 0..) |j, i| {
        if (j == job) {
            _ = h.queued.orderedRemove(i);
            break true;
        }
    } else false;
    h.unlock();
    if (!found) return;
    w.failed += 1;
    w.stalls += 1;
    std.log.warn("lane host: progress watchdog: queued request {d} (a {d}-token prompt) waited {d:.1} s for pool room, the engine none for {d:.1} s (a global stall: twice the threshold): it ends with an error", .{ job.id, job.request.prompt.len, @as(f64, @floatFromInt(now - job.watch.own)) / 1e9, @as(f64, @floatFromInt(now - w.still_since)) / 1e9 });
    w.ending = true;
    h.finish(job, .failed, if (why == .cap) words.capped else words.stalled);
    w.ending = false;
}

/// Moves queued job `at` to the front of its class (foreground or background), behind the ones rescued before it;
/// its new index. The caller holds the lock.
fn front(h: *LaneHost, at: usize) usize {
    const job = h.queued.items[at];
    var to: usize = 0;
    while (to < at) : (to += 1) {
        const j = h.queued.items[to];
        if (j.request.background != job.request.background) continue;
        if (!j.watch.front) break;
    }
    if (to >= at) return at;
    std.mem.copyBackwards(*Job, h.queued.items[to + 1 .. at + 1], h.queued.items[to..at]);
    h.queued.items[to] = job;
    return to;
}

/// The queued request that can never fit (the family's Admit.never), if any, and the largest prompt the pool holds;
/// LaneHost.takeJob ends it at once, before any wait. The caller holds the lock. No hook: none. fn-final (review,
/// Nov 29): the watchdog on or off (off, such a prompt sat queued with no status for good: admits never passes it)
pub fn never(h: *LaneHost) ?struct { at: usize, limit: u32 } {
    const a = h.info_.admit orelse return null;
    const f = a.never orelse return null;
    for (h.queued.items, 0..) |job, i| {
        if (f(a.ctx, @intCast(job.request.prompt.len), job.request.max_tokens)) |limit| return .{ .at = i, .limit = limit };
    }
    return null;
}

/// LaneHost.takeJob's end of a request that can never fit (taken off the queue, the lock released): one line, its words.
pub fn endNever(h: *LaneHost, job: *Job, limit: u32) void {
    h.progress.never += 1;
    std.log.warn("lane host: {s}request {d} (a {d}-token prompt) can never fit the KV pool (at most {d} tokens a request): it ends at once (context_length_exceeded)", .{ if (h.progress.after_ns > 0) "progress watchdog: " else "the watchdog off: ", job.id, job.request.prompt.len, limit });
    var buf: [512]u8 = undefined;
    h.finish(job, .failed, neverWords(&buf, job.request.prompt.len, limit));
}

/// TF_FLASH_PROGRESS_S's text: seconds (0: off); null when it is not a number in [0, 3600] (the start is refused).
pub fn parseSeconds(text: []const u8) ?u64 {
    const t = std.mem.trim(u8, text, " \t");
    const s = std.fmt.parseFloat(f64, t) catch return null;
    if (!(s >= 0 and s <= 3600)) return null;
    if (s > 0 and s < 1) return null; // under a second would end ordinary chunk-to-chunk gaps
    return @intFromFloat(s * std.time.ns_per_s);
}

/// TF_FLASH_PROGRESS_CAP's text: whole multiples of TF_FLASH_PROGRESS_S in [min_cap_mult, max_cap_mult]; null
/// otherwise (the start is refused).
pub fn parseCap(text: []const u8) ?u32 {
    const t = std.mem.trim(u8, text, " \t");
    const n = std.fmt.parseInt(u32, t, 10) catch return null;
    if (n < Watch.min_cap_mult or n > Watch.max_cap_mult) return null;
    return n;
}

/// TF_FLASH_PROGRESS_TEST_STALL's text: unset, empty or 0 is off; rescue, fail or alt; null otherwise (refused).
pub fn parseTestStall(text: []const u8) ?TestStall {
    const t = std.mem.trim(u8, text, " \t");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.mem.eql(u8, t, "off")) return .off;
    inline for (.{ TestStall.rescue, TestStall.fail, TestStall.alt }) |m| if (std.mem.eql(u8, t, @tagName(m))) return m;
    return null;
}

test "TF_FLASH_PROGRESS_CAP: whole multiples 2..120; TF_FLASH_PROGRESS_TEST_STALL: off / rescue / fail / alt" {
    try std.testing.expectEqual(@as(?u32, 4), parseCap("4"));
    try std.testing.expectEqual(@as(u32, 10), Watch.default_cap_mult);
    try std.testing.expectEqual(@as(?u32, 2), parseCap(" 2 "));
    try std.testing.expectEqual(@as(?u32, 120), parseCap("120"));
    for ([_][]const u8{ "", "1", "0", "121", "2.5", "x", "-4" }) |t| try std.testing.expectEqual(@as(?u32, null), parseCap(t));
    try std.testing.expectEqual(@as(?TestStall, .off), parseTestStall(""));
    try std.testing.expectEqual(@as(?TestStall, .off), parseTestStall("0"));
    try std.testing.expectEqual(@as(?TestStall, .alt), parseTestStall("alt"));
    try std.testing.expectEqual(@as(?TestStall, .rescue), parseTestStall("rescue"));
    try std.testing.expectEqual(@as(?TestStall, .fail), parseTestStall(" fail"));
    for ([_][]const u8{ "1", "on", "yes", "alternate" }) |t| try std.testing.expectEqual(@as(?TestStall, null), parseTestStall(t));
}

test "TF_FLASH_PROGRESS_S: seconds; 0 is off; a non-number, a negative, under 1 s or past an hour is refused" {
    try std.testing.expectEqual(@as(?u64, 30 * std.time.ns_per_s), parseSeconds("30"));
    try std.testing.expectEqual(@as(?u64, 0), parseSeconds("0"));
    try std.testing.expectEqual(@as(?u64, 2_500_000_000), parseSeconds(" 2.5 "));
    for ([_][]const u8{ "", "x", "-1", "0.5", "3601", "nan", "inf" }) |t| try std.testing.expectEqual(@as(?u64, null), parseSeconds(t));
}

test "never-fit words: the text after the prefix starts with the wording clients compact on, and names both sizes" {
    var buf: [512]u8 = undefined;
    const s = neverWords(&buf, 40123, 24321);
    try std.testing.expect(std.mem.startsWith(u8, s, api.never_fits_prefix));
    try std.testing.expect(std.mem.startsWith(u8, s[api.never_fits_prefix.len..], "This server's maximum context length is 24321 tokens"));
    try std.testing.expect(std.mem.indexOf(u8, s, "40123 tokens") != null);
}

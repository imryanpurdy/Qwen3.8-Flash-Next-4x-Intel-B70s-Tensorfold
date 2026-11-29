//! The progress watchdog v3 on the real lane host over the fake target (lane_host_progress.zig): a request with no
//! progress of its own is rescued at the threshold, and again every threshold while it gets closer, whatever it waits
//! on; it ends only when the ENGINE makes no progress on anything for twice the threshold (the youngest stalled job,
//! one a check, words.stalled) or at the absolute cap (N x T of no progress of its own, words.capped); a request the
//! family says can never fit ends at once. Normal traffic is never touched (the same events with the watchdog on and
//! off); a wait behind work that moves (an older prompt, a decoder, a long prompt) is never ended before the cap; a
//! blocked host loop charges the engine nothing; the positive control's forced stall (TF_FLASH_PROGRESS_TEST_STALL)
//! is released by its rescue, capped beside work that moves, and ended at twice the threshold alone.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const progress = @import("lane_host_progress.zig");
const fill = @import("lane_host_fill.zig");
const ends = @import("lane_host_end.zig");
const t = std.testing;

const S: i96 = std.time.ns_per_s;
const after: u64 = 30 * std.time.ns_per_s;
const max_jobs = 8;
const stuck_mark: u32 = 77; // a prompt starting with it gets no chunk while `Rig.stuck` holds
const memory_mark: u32 = 78; // a prompt starting with it is sent back to the queue (LaneMemory) while `Rig.memory` holds
const spin_limit: usize = 1000; // refusals of one prompt in one loop past which the host loop is spinning on it

const Out = struct {
    tokens: [256]u32 = undefined,
    len: usize = 0,
    reason: ?api.Reason = null,
    message: [512]u8 = undefined,
    message_len: usize = 0,
    fn words(o: *const Out) []const u8 {
        return o.message[0..o.message_len];
    }
};

/// One lane host on the fake target, driven a loop at a time by hand with a clock the test moves.
const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    vt: lanes.backend.Backend.VTable,
    fixed: lanes.fake.FixedClock = .{},
    core: lanes.Engine,
    host: LaneHost,
    now: i96 = 1000 * S,
    stuck: bool = true,
    outs: [max_jobs + 1]Out = @splat(.{}),
    rescues: [max_jobs + 1]usize = @splat(0),
    rescue_action: progress.Action = .none,
    unstick_on_rescue: bool = false, // the rescue resolves the stall (the stuck prompt gets its chunks)
    force_pool_room: bool = false, // queued jobs held for pool room at each check (as a family's pool would)
    short_val: u64 = 0, // the family's pages short (Rescue.short) for every job
    shorts: usize = 0, // its reads
    fit_rows: ?u32 = null, // Admit: prompts longer than this never fit (null: no Admit hook)
    room_rows: u32 = std.math.maxInt(u32), // Admit.fits: prompts up to this fit now (and up to fit_rows some day)
    memory: bool = false, // memory_mark prompts get LaneMemory (the family's memory is not there: the lane host requeues)
    /// The pre-fn-watchdog4 family (5a8b45a5a988 with the watchdog off: `!b.progress_on or !poolRetry(e)) return e`, and a
    /// whole pass's PoolFull out of prefillSlot): a stuck chunk or a memory_mark pass gets error.PoolFull, not a wait or
    /// LaneMemory. The control of the pool upkeep tests' chunk / whole-pass shapes: the Nov 27 death they must see.
    pool_error: bool = false,
    tick_on: bool = false, // Watch.upkeep's tick brings one paused stream back when none runs (as the XPU pool's tick does)
    ticks: usize = 0, // its calls
    refused_now: usize = 0, // stuck steps refused in this loop (the spin guard: a regression fails, never hangs)
    spun: bool = false, // a loop asked a refused prompt more than spin_limit times: the guard unstuck it

    var current: *Rig = undefined; // the step wrapper's rig (tests run one at a time)

    fn init(r: *Rig, lanes_n: u32, watch: bool) !void {
        return r.initWith(lanes_n, watch, watch);
    }

    /// `watch`: the watchdog on (after_ns, the rescue hooks); `pool`: the family's pool upkeep (Watch.upkeep's tick and
    /// Watch.steps), as the XPU engine sets them whether or not the watchdog is on (fn-watchdog4).
    fn initWith(r: *Rig, lanes_n: u32, watch: bool, pool: bool) !void {
        const gpa = t.allocator;
        r.* = .{ .cfg = undefined, .target = .{ .gpa = gpa, .prefill_chunks = 4 }, .vt = undefined, .core = undefined, .host = undefined };
        r.cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.vt = r.target.stepped().vtable.*;
        r.vt.reports_fill = false; // as the XPU engine: progress shows in steps_ran, not fill_at
        r.vt.prefill_step = step;
        r.core = lanes.Engine.init(gpa, &r.cfg, .{ .ptr = &r.target, .vtable = &r.vt }, r.fixed.clock());
        r.host = LaneHost.init(gpa, t.io, &r.core, .{ .lanes = lanes_n });
        r.host.prefix = .{ .ns = 0 };
        if (pool) {
            r.host.progress.upkeep = .{ .ctx = r, .tick = tick };
            r.host.progress.steps = true;
        }
        if (watch) {
            r.host.progress.after_ns = after;
            r.host.progress.rescue = .{ .ctx = r, .call = rescue, .short = shortHook };
        }
        r.host.progress.now = clockNow;
        r.host.progress.now_ctx = r;
        current = r;
    }

    fn deinit(r: *Rig) void {
        ends.closeAll(&r.host);
        r.host.stop();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(t.allocator);
    }

    fn clockNow(ctx: *anyopaque) i96 {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        return r.now;
    }

    /// The fake's step, as the XPU engine reports it (steps_ran, fill_at untouched); a stuck prompt gets no chunk.
    fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) anyerror!bool {
        const r = current;
        if (r.stuck and s.prompt().len > 0 and s.prompt()[0] == stuck_mark) {
            if (r.pool_error) return error.PoolFull;
            r.refused_now += 1;
            if (r.refused_now <= spin_limit) return false;
            r.spun = true; // asked again and again within one loop: the guard lets it through so the test ends
            r.stuck = false;
        }
        if (r.memory and s.prompt().len > 0 and s.prompt()[0] == memory_mark) return if (r.pool_error) error.PoolFull else error.LaneMemory;
        const before = s.fill_at.load(.monotonic);
        const done = try r.target.stepped().vtable.prefill_step.?(ptr, s, max_rows);
        s.fill_at.store(before, .monotonic);
        s.steps_ran += 1;
        return done;
    }

    fn rescue(ctx: *anyopaque, s: *lanes.Stream, _: progress.Kind) progress.Action {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        for (r.host.admitted.items) |j| if (&j.stream == s) {
            r.rescues[@intCast(j.id)] += 1;
        };
        for (r.host.queued.items) |j| if (&j.stream == s) {
            r.rescues[@intCast(j.id)] += 1;
        };
        if (r.unstick_on_rescue) r.stuck = false;
        return r.rescue_action;
    }

    /// The family's tick (Watch.upkeep), as the XPU pool's: with no stream running (every one paused by the pool), one
    /// paused stream comes back, at once and without waiting; one running: nothing (its rounds do it).
    fn tick(ctx: *anyopaque) void {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        r.ticks += 1;
        if (!r.tick_on) return;
        for (r.host.admitted.items) |j| if (j.started and !j.stream.finished and !j.stream.paused) return;
        for (r.host.admitted.items) |j| if (j.stream.paused and !j.stream.finished) {
            j.stream.paused = false;
            return;
        };
    }

    fn shortHook(ctx: *anyopaque, _: *lanes.Stream, _: progress.Kind, _: u32) u64 {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        r.shorts += 1;
        return r.short_val;
    }

    /// A family's admission (Info.admit) with a never-fit limit of `rows` prompt tokens.
    fn admitWith(r: *Rig, rows: u32) void {
        r.fit_rows = rows;
        r.host.info_.admit = .{ .ctx = r, .fits = fits, .never = never };
    }

    fn fits(ctx: *anyopaque, prompt: u32, _: u32) bool {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        return prompt <= @min(r.fit_rows.?, r.room_rows);
    }

    fn never(ctx: *anyopaque, prompt: u32, _: u32) ?u32 {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        return if (prompt > r.fit_rows.?) r.fit_rows.? else null;
    }

    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        const o = &r.outs[@intCast(id)];
        switch (e.*) {
            .tokens => |ts| for (ts) |x| {
                if (o.len < o.tokens.len) o.tokens[o.len] = x;
                o.len += 1;
            },
            .finished => |f| {
                o.reason = f.reason;
                const n = @min(f.message.len, o.message.len);
                @memcpy(o.message[0..n], f.message[0..n]);
                o.message_len = n;
            },
            else => {},
        }
    }

    fn submit(r: *Rig, id: api.Id, request: *const api.Request) !void {
        try r.host.engine().submit(id, request, .{ .ctx = r, .event = event });
    }

    /// One pass of the host loop (LaneHost.run's body without its waits), then the watchdog at `now`.
    fn loop(r: *Rig) !void {
        const h = &r.host;
        r.refused_now = 0;
        ends.takeCancels(h);
        while (h.admitOne()) {}
        fill.run(h);
        try h.core.sweep();
        ends.deliverPending(h);
        if (r.force_pool_room) {
            h.lock();
            for (h.queued.items) |q| q.wait_reason = .pool_room;
            h.unlock();
        }
        progress.check(h);
        if (h.core.activeCount() > 0) {
            try h.core.step();
            ends.deliverPending(h);
        }
    }

    /// Loops `n` times, the clock `dt` further before each.
    fn run(r: *Rig, n: usize, dt: i96) !void {
        for (0..n) |_| {
            r.now += dt;
            try r.loop();
        }
    }

    fn jobOf(r: *Rig, id: api.Id) ?*LaneHost.Job {
        for (r.host.admitted.items) |j| if (j.id == id) return j;
        return null;
    }

    fn queuedAt(r: *Rig, id: api.Id) ?usize {
        for (r.host.queued.items, 0..) |j, i| if (j.id == id) return i;
        return null;
    }

    fn rescuedQueued(r: *Rig, id: api.Id) bool {
        for (r.host.queued.items) |j| if (j.id == id) return j.watch.front;
        return false;
    }
};

const decoder_prompt = [_]u32{ 3, 1, 4, 1 };

/// Loops one second each until request `id` ends (or `limit` loops); the loops it took.
fn until(r: *Rig, id: usize, limit: usize) !usize {
    var n: usize = 0;
    while (r.outs[id].reason == null and n < limit) : (n += 1) try r.run(1, S);
    return n;
}

test "progress watchdog: a stalled prompt beside a decoder that progresses is rescued at T and every T after, never ended before the cap, and ended at the cap; the decoder untouched" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    var long: [2048]u32 = @splat(5);
    long[0] = stuck_mark;
    const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 1000, .drafts = false };
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    try r.submit(1, &dec);
    try r.run(4, S); // the decoder is in and decoding
    try r.submit(2, &req);
    try r.run(28, S);
    try t.expectEqual(@as(usize, 0), r.rescues[2]); // no rescue before 30 s of no progress of its own
    try r.run(3, S);
    try t.expectEqual(@as(usize, 1), r.rescues[2]); // once, at the threshold
    try t.expect(r.jobOf(2).?.fill_wait >= fill.preference_rounds); // its prompt first in the host's order
    try r.run(40, S); // past twice the threshold: the decoder progresses, so it is not ended (v2 ended it at 60 s)
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    try t.expectEqual(@as(usize, 2), r.rescues[2]); // rescued again at 60 s (no pages short: closer by the rule)
    try t.expectEqual(@as(u64, 0), r.host.progress.failed);
    // the absolute cap: N x T of no progress of its own, the decoder's progress no excuse
    const cap: usize = @intCast(@divExact(r.host.progress.cap_ns(), S));
    const left = try until(&r, 2, cap);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqualStrings(progress.words.capped, r.outs[2].words());
    try t.expect(std.mem.startsWith(u8, r.outs[2].words(), api.progress_prefix));
    try t.expect(71 + left >= cap and 71 + left <= cap + 2);
    try t.expectEqual(@as(usize, cap / 30 - 1), r.rescues[2]); // every threshold until the cap (the cap comes first at 300 s)
    try t.expectEqual(@as(u64, 1), r.host.progress.capped);
    try t.expectEqual(@as(u64, 0), r.host.progress.stalls);
    try t.expectEqual(@as(usize, 0), r.rescues[1]);
    _ = try until(&r, 1, 2000);
    try t.expectEqual(@as(?api.Reason, .length), r.outs[1].reason);
    try t.expectEqual(@as(usize, 1000), r.outs[1].len);
}

test "progress watchdog: alone (the engine makes no progress at all), a stalled prompt is rescued at T and ends at 2T, a global stall" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    var long: [2048]u32 = @splat(5);
    long[0] = stuck_mark;
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    try r.submit(2, &req);
    try r.run(31, S);
    try t.expectEqual(@as(usize, 1), r.rescues[2]);
    try r.run(28, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    try r.run(3, S); // past 60 s
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqualStrings(progress.words.stalled, r.outs[2].words());
    try t.expect(std.mem.startsWith(u8, r.outs[2].words(), api.progress_prefix));
    try t.expectEqual(@as(u64, 1), r.host.progress.stalls);
    try t.expectEqual(@as(u64, 0), r.host.progress.capped);
}

test "progress watchdog: the bound holds at coarse checks too (25 s loops alone: rescue by 50 s, the end by 75 s)" {
    var r: Rig = undefined;
    try r.init(2, true);
    defer r.deinit();
    r.host.progress.gap_ns = 60 * std.time.ns_per_s; // 25 s loops are loops here, not one blocked call
    var long: [1024]u32 = @splat(6);
    long[0] = stuck_mark;
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    try r.submit(1, &req);
    try r.run(1, S); // admitted: its clock starts
    try r.run(2, 25 * S);
    try t.expectEqual(@as(usize, 1), r.rescues[1]);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    try r.run(1, 25 * S);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[1].reason);
}

/// Normal traffic: three decoders and two long prompts that progress, with the watchdog on or off, the clock 5 s a
/// loop (a 1/6 of the threshold a round; served, loops are milliseconds apart): the events must be the same and
/// nothing rescued or failed.
fn normal(watch: bool, outs: *[max_jobs + 1]Out) !u64 {
    var r: Rig = undefined;
    try r.init(4, watch);
    defer r.deinit();
    r.stuck = false;
    r.host.progress.gap_ns = std.math.maxInt(u64); // every 5 s loop counts (none is credited as a blocked call)
    var long_a: [3000]u32 = @splat(7);
    var long_b: [2600]u32 = @splat(8);
    long_a[0] = stuck_mark; // marked, but nothing is stuck: progress is normal
    long_b[1] = 2;
    const reqs = [_]api.Request{
        .{ .prompt = &decoder_prompt, .max_tokens = 64, .drafts = false },
        .{ .prompt = &.{ 2, 7, 1, 8 }, .max_tokens = 48, .drafts = false },
        .{ .prompt = &long_a, .max_tokens = 24, .drafts = false },
        .{ .prompt = &.{ 9, 9, 8 }, .max_tokens = 80, .drafts = false },
        .{ .prompt = &long_b, .max_tokens = 16, .drafts = false },
    };
    for (&reqs, 1..) |*q, id| {
        try r.submit(@intCast(id), q);
        try r.run(2, 5 * S);
    }
    try r.run(600, 5 * S);
    outs.* = r.outs;
    for (r.rescues) |n| try t.expectEqual(@as(usize, 0), n);
    return r.host.progress.rescued + r.host.progress.failed;
}

test "progress watchdog: normal traffic is never touched; the same events on and off, 5 s between loops" {
    var on: [max_jobs + 1]Out = undefined;
    var off: [max_jobs + 1]Out = undefined;
    try t.expectEqual(@as(u64, 0), try normal(true, &on));
    try t.expectEqual(@as(u64, 0), try normal(false, &off));
    for (1..6) |id| {
        try t.expect(on[id].reason != null);
        try t.expect(on[id].reason.? != .failed);
        try t.expectEqual(off[id].reason, on[id].reason);
        try t.expectEqual(off[id].len, on[id].len);
        try t.expectEqualSlices(u32, off[id].tokens[0..@min(off[id].len, 256)], on[id].tokens[0..@min(on[id].len, 256)]);
    }
}

test "progress watchdog: a prompt waiting while an older prompt moves is rescued, never ended; once that one is through and nothing moves, the global stall ends it at 2T" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    r.host.progress.cap_mult = 120; // the excuse alone here (the absolute cap's own tests are below)
    r.target.prefill_chunks = 40; // the older prompt moves a chunk every few loops for a few hundred seconds
    var older: [4096]u32 = @splat(4);
    var waiting: [2048]u32 = @splat(5);
    waiting[0] = stuck_mark;
    const a: api.Request = .{ .prompt = &older, .max_tokens = 4, .drafts = false };
    const b: api.Request = .{ .prompt = &waiting, .max_tokens = 4, .drafts = false };
    try r.submit(1, &a);
    try r.run(1, S);
    try r.submit(2, &b);
    const loops = try until(&r, 1, 5000);
    try t.expect(loops > 120); // it waited far past twice the threshold behind the older one's moves
    try t.expect(r.outs[1].reason.? != .failed);
    try t.expect(r.rescues[2] >= 2); // rescued, and again while it waited (no pages short)
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    // the older one is through (its completion is the engine's progress) and nothing moves: 2T later, it ends
    try r.run(58, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    try r.run(4, S);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqualStrings(progress.words.stalled, r.outs[2].words());
}

test "progress watchdog: a paused reply beside a decoder that progresses is rescued (spill) every T while it gets closer, never ended; with nothing moving at all, the global stall ends it" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    r.stuck = false;
    r.host.progress.cap_mult = 120;
    const paused: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 4000, .drafts = false };
    const dec: api.Request = .{ .prompt = &.{ 2, 7, 1, 8 }, .max_tokens = 400, .drafts = false };
    try r.submit(1, &paused);
    try r.submit(2, &dec);
    try r.run(4, S);
    const j = r.jobOf(1).?;
    try t.expect(j.delivered > 0);
    j.stream.paused = true; // on the host tier, as the XPU pool pauses it
    r.rescue_action = .spill;
    r.short_val = 900; // pages short of its return
    try r.run(31, S);
    try t.expectEqual(@as(usize, 1), r.rescues[1]);
    try r.run(30, S); // no closer (900 again): no new rescue
    try t.expectEqual(@as(usize, 1), r.rescues[1]);
    r.short_val = 400; // closer: rescued again at its next check
    try r.run(1, S);
    try t.expectEqual(@as(usize, 2), r.rescues[1]);
    r.short_val = 100;
    try r.run(31, S);
    try t.expectEqual(@as(usize, 3), r.rescues[1]);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason); // ~93 s paused beside the decoder: not ended
    try t.expect(r.shorts > 0);
    // the decoder finishes; nothing moves from there: 2T after its completion, the paused reply ends
    _ = try until(&r, 2, 1000);
    try t.expectEqual(@as(?api.Reason, .length), r.outs[2].reason);
    try r.run(58, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    try r.run(4, S);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[1].reason);
    try t.expectEqualStrings(progress.words.stalled, r.outs[1].words());
}

test "progress watchdog: a stall the rescue resolves completes normally, never ended" {
    var r: Rig = undefined;
    try r.init(2, true);
    defer r.deinit();
    r.unstick_on_rescue = true;
    r.rescue_action = .priority;
    var long: [2048]u32 = @splat(5);
    long[0] = stuck_mark;
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    try r.submit(1, &req);
    try r.run(31, S);
    try t.expectEqual(@as(usize, 1), r.rescues[1]);
    try r.run(60, S);
    try t.expectEqual(@as(?api.Reason, .length), r.outs[1].reason);
    try t.expectEqual(@as(usize, 8), r.outs[1].len);
    try t.expectEqual(@as(u64, 0), r.host.progress.failed);
}

test "progress watchdog: a paused reply that comes back after its rescue is not ended" {
    var r: Rig = undefined;
    try r.init(2, true);
    defer r.deinit();
    r.stuck = false;
    const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 3000, .drafts = false };
    try r.submit(1, &dec);
    try r.run(4, S);
    const j = r.jobOf(1).?;
    j.stream.paused = true;
    try r.run(31, S);
    try t.expectEqual(@as(usize, 1), r.rescues[1]);
    j.stream.paused = false; // the rescue brought it back: tokens again
    try r.run(100, S);
    try t.expectEqual(@as(usize, 1), r.rescues[1]);
    try t.expect(r.outs[1].reason == null or r.outs[1].reason.? != .failed);
}

test "progress watchdog: a request queued for a lane is never touched; one queued for pool room beside a decoder is rescued first in the queue, not ended at 2T, and ended at the cap" {
    var r: Rig = undefined;
    try r.init(1, true);
    defer r.deinit();
    r.stuck = false;
    const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 2000, .drafts = false };
    const next: api.Request = .{ .prompt = &.{ 2, 7, 1, 8 }, .max_tokens = 4, .drafts = false };
    const later: api.Request = .{ .prompt = &.{ 2, 7, 1, 9 }, .max_tokens = 4, .drafts = false };
    try r.submit(1, &dec);
    try r.run(2, S);
    try r.submit(3, &later); // one lane: both queue behind the decoder (engine_busy)
    try r.submit(2, &next);
    try r.run(120, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    try t.expectEqual(@as(u64, 0), r.host.progress.rescued);
    try t.expectEqual(@as(?usize, 1), r.queuedAt(2));
    // held for pool room instead (as a family's pool holds them): watched; the decoder progresses
    r.force_pool_room = true;
    try r.run(29, S);
    try t.expectEqual(@as(?usize, 1), r.queuedAt(2)); // not yet: request 3 came first and waited as long
    try r.run(2, S);
    try t.expectEqual(@as(usize, 1), r.rescues[3]); // both rescued at T: 3 first in the queue, 2 behind it
    try t.expectEqual(@as(usize, 1), r.rescues[2]);
    try t.expect(r.rescuedQueued(2) and r.rescuedQueued(3));
    try t.expectEqual(@as(?usize, 0), r.queuedAt(3));
    try r.run(60, S); // past 2T: the decoder progresses, so neither ends
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    try t.expectEqual(@as(?api.Reason, null), r.outs[3].reason);
    try t.expect(r.rescues[2] >= 2); // again every T (no pages short)
    const cap: usize = @intCast(@divExact(r.host.progress.cap_ns(), S));
    _ = try until(&r, 2, cap);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqualStrings(progress.words.capped, r.outs[2].words());
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[3].reason);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason); // the decoder is untouched
    try t.expectEqual(@as(usize, 0), r.rescues[1]);
}

test "progress watchdog: a rescued queued request is first in the queue and no later request passes it, as a fitting one did before" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    r.stuck = false;
    r.admitWith(100000);
    const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 2000, .drafts = false };
    var big: [3000]u32 = @splat(4);
    const wants: api.Request = .{ .prompt = &big, .max_tokens = 4, .drafts = false };
    const small: api.Request = .{ .prompt = &.{ 2, 7, 1, 8 }, .max_tokens = 4, .drafts = false };
    try r.submit(1, &dec);
    try r.run(3, S);
    r.room_rows = 0; // nothing more fits now: the big one waits at the head for pool room
    try r.submit(2, &wants);
    try r.run(2, S);
    try t.expectEqual(@as(?usize, 0), r.queuedAt(2));
    try t.expectEqual(@import("wait_reason.zig").Wait.pool_room, r.host.queued.items[0].wait_reason);
    try r.run(30, S);
    try t.expectEqual(@as(usize, 1), r.rescues[2]);
    try t.expect(r.rescuedQueued(2));
    // a later request that fits (room for small ones again) does not pass the rescued head
    r.room_rows = 100;
    try r.submit(3, &small);
    try r.run(5, S);
    try t.expectEqual(@as(?usize, 0), r.queuedAt(2));
    try t.expect(r.queuedAt(3) != null); // still queued behind it
    try t.expectEqual(@as(?api.Reason, null), r.outs[3].reason);
}

test "progress watchdog: a host loop blocked in one call charges the engine nothing (no end for it), its own clock counts it" {
    var r: Rig = undefined;
    try r.init(2, true);
    defer r.deinit();
    var long: [1024]u32 = @splat(6);
    long[0] = stuck_mark;
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    try r.submit(1, &req);
    try r.run(2, S);
    try r.run(1, 70 * S); // one 70 s call: not the engine's stall
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    try t.expectEqual(@as(usize, 1), r.rescues[1]); // 72 s with no progress of its own: rescued
    try r.run(57, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    try r.run(4, S); // 2T of the engine's own clock since the call
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[1].reason);
    try t.expectEqualStrings(progress.words.stalled, r.outs[1].words());
}

test "progress watchdog: off (after_ns 0) never acts, however long a prompt sits" {
    var r: Rig = undefined;
    try r.init(2, false);
    defer r.deinit();
    var long: [1024]u32 = @splat(6);
    long[0] = stuck_mark;
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    try r.submit(1, &req);
    try r.run(500, S);
    try t.expectEqual(@as(usize, 0), r.rescues[1]);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
}

test "progress watchdog: a short prompt the family refuses does not spin the host loop; beside a decoder it is not ended, alone after it the global stall ends it" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    var short: [64]u32 = @splat(5);
    short[0] = stuck_mark; // a short prompt whose every step is refused (a full spill budget, as the XPU pool says)
    const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 150, .drafts = false };
    const req: api.Request = .{ .prompt = &short, .max_tokens = 8, .drafts = false };
    try r.submit(1, &dec);
    try r.run(4, S);
    try r.submit(2, &req);
    const before = r.outs[1].len;
    try r.run(20, S); // without the break, fill.run would ask the short prompt again forever: this would never return
    try t.expect(r.outs[1].len > before); // the decoder's rounds ran
    try r.run(45, S);
    try t.expect(r.rescues[2] >= 1);
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason); // the decoder progresses: not ended at 2T
    _ = try until(&r, 1, 400);
    try t.expectEqual(@as(?api.Reason, .length), r.outs[1].reason);
    _ = try until(&r, 2, 70);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqualStrings(progress.words.stalled, r.outs[2].words());
}

test "progress watchdog: the absolute cap ends a prompt behind an older prompt that keeps moving, at N x T of no progress of its own" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    try t.expectEqual(@as(u32, progress.Watch.default_cap_mult), r.host.progress.cap_mult);
    r.target.prefill_chunks = 400; // the older prompt moves for far longer than the cap
    var older: [4096]u32 = @splat(4);
    var waiting: [2048]u32 = @splat(5);
    waiting[0] = stuck_mark;
    const a: api.Request = .{ .prompt = &older, .max_tokens = 4, .drafts = false };
    const b: api.Request = .{ .prompt = &waiting, .max_tokens = 4, .drafts = false };
    try r.submit(1, &a);
    try r.run(1, S);
    try r.submit(2, &b);
    const cap: usize = @intCast(@divExact(r.host.progress.cap_ns(), S)); // 300 s at T = 30 s, N = 10
    try r.run(cap - 3, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason); // not ended before the cap
    try t.expect(r.rescues[2] >= 2);
    try r.run(5, S); // one loop past the cap at most
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqualStrings(progress.words.capped, r.outs[2].words());
    try t.expectEqual(@as(u64, 1), r.host.progress.capped);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason); // the older one moves on, untouched
}

test "progress watchdog: the global stall ends the youngest stalled job, one a check: an end that frees the engine ends no more" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    var a: [1024]u32 = @splat(6);
    var b: [1024]u32 = @splat(7);
    a[0] = stuck_mark;
    b[0] = stuck_mark;
    const qa: api.Request = .{ .prompt = &a, .max_tokens = 8, .drafts = false };
    const qb: api.Request = .{ .prompt = &b, .max_tokens = 8, .drafts = false };
    try r.submit(1, &qa);
    try r.run(1, S);
    try r.submit(2, &qb);
    try r.run(1, S);
    try r.run(59, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    // 60 s of the engine's stillness (since request 2's admission): the youngest, 2, ends; this rig's end unsticks the
    // other (as freeing its pages would), so 1 runs on and completes
    r.unstick_on_rescue = false;
    r.stuck = true;
    try r.run(1, S);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    r.stuck = false;
    _ = try until(&r, 1, 60);
    try t.expectEqual(@as(?api.Reason, .length), r.outs[1].reason);
    try t.expectEqual(@as(u64, 1), r.host.progress.stalls);
}

test "progress watchdog: a request that can never fit ends at once with the never-fit words, alone and beside a decoder; the watchdog off too (fn-final)" {
    for ([_]bool{ false, true }) |beside| {
        var r: Rig = undefined;
        try r.init(4, true);
        defer r.deinit();
        r.stuck = false;
        r.admitWith(1000);
        const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 500, .drafts = false };
        var big: [3000]u32 = @splat(4);
        const huge: api.Request = .{ .prompt = &big, .max_tokens = 4, .drafts = false };
        if (beside) {
            try r.submit(1, &dec);
            try r.run(3, S);
        }
        try r.submit(2, &huge);
        try r.run(1, S); // the next loop: ended before any wait
        try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
        const w = r.outs[2].words();
        try t.expect(std.mem.startsWith(u8, w, api.never_fits_prefix));
        try t.expect(std.mem.startsWith(u8, w[api.never_fits_prefix.len..], "This server's maximum context length is 1000 tokens"));
        try t.expectEqual(@as(u64, 1), r.host.progress.never);
        try t.expectEqual(@as(u64, 0), r.host.progress.failed);
        if (beside) {
            try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
            _ = try until(&r, 1, 1000);
            try t.expectEqual(@as(?api.Reason, .length), r.outs[1].reason);
        }
    }
    var off: Rig = undefined;
    try off.init(4, false);
    defer off.deinit();
    off.stuck = false;
    off.admitWith(1000);
    try off.submit(1, &.{ .prompt = &decoder_prompt, .max_tokens = 50, .drafts = false });
    try off.run(3, S);
    var big: [3000]u32 = @splat(4);
    try off.submit(2, &.{ .prompt = &big, .max_tokens = 4, .drafts = false });
    try off.run(1, S); // fn-final (review, Nov 29): off, it is refused at once as well, never left queued with no status
    try t.expectEqual(@as(?api.Reason, .failed), off.outs[2].reason);
    try t.expect(std.mem.startsWith(u8, off.outs[2].words(), api.never_fits_prefix));
    try t.expectEqual(@as(u64, 1), off.host.progress.never);
    try t.expectEqual(@as(?api.Reason, null), off.outs[1].reason); // the decoder beside it untouched
}

/// The positive control on the fake target: three long prompts one after another beside a decoder, the forced stall
/// in `mode`, then (`alone`) a fourth after the decoder is done; each prompt's outcome and when it came (seconds
/// after its submit).
fn control(mode: progress.TestStall, alone: bool, outs: *[max_jobs + 1]Out, when: *[max_jobs + 1]usize, rescues: *[max_jobs + 1]usize) !void {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    r.stuck = false;
    r.host.progress.cap_mult = 4; // the cap at 120 s here (the default's own tests are above)
    r.host.progress.test_stall = mode;
    const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 600, .drafts = false };
    try r.submit(1, &dec);
    try r.run(4, S);
    var longs: [4][3000]u32 = undefined;
    var reqs: [4]api.Request = undefined;
    const count: usize = if (alone) 4 else 3;
    for (longs[0..count], reqs[0..count], 0..) |*l, *q, i| {
        if (i == 3) {
            _ = try until(&r, 1, 2000); // the decoder done: nothing else in the engine
            try t.expectEqual(@as(?api.Reason, .length), r.outs[1].reason);
        }
        l.* = @splat(@intCast(10 + i));
        q.* = .{ .prompt = l, .max_tokens = 12, .drafts = false };
        const id: usize = 2 + i;
        try r.submit(@intCast(id), q);
        when[id] = try until(&r, id, 300);
    }
    outs.* = r.outs;
    rescues.* = r.rescues;
    try t.expectEqual(@as(usize, 0), r.rescues[1]); // the decoder beside them is never touched
    try t.expect(r.outs[1].reason == null or r.outs[1].reason.? != .failed);
}

test "progress watchdog: TF_FLASH_PROGRESS_TEST_STALL=alt: the 1st and 3rd held prompts are released by their rescue and complete as unheld; the 2nd, beside a decoder, is rescued every T and ended at the cap; the 4th, alone, ends at 2T (a global stall)" {
    var off: [max_jobs + 1]Out = undefined;
    var off_when: [max_jobs + 1]usize = undefined;
    var off_rescues: [max_jobs + 1]usize = undefined;
    try control(.off, false, &off, &off_when, &off_rescues);
    var alt: [max_jobs + 1]Out = undefined;
    var when: [max_jobs + 1]usize = undefined;
    var rescues: [max_jobs + 1]usize = undefined;
    try control(.alt, true, &alt, &when, &rescues);
    for (2..5) |id| {
        try t.expectEqual(@as(usize, 0), off_rescues[id]); // off: nothing held, nothing rescued
        try t.expectEqual(@as(?api.Reason, .length), off[id].reason);
        try t.expect(off_when[id] < 30);
    }
    for ([_]usize{ 2, 4 }) |id| { // released at the rescue: the same tokens as never held, within T + a few loops
        try t.expectEqual(@as(usize, 1), rescues[id]);
        try t.expectEqual(@as(?api.Reason, .length), alt[id].reason);
        try t.expectEqualSlices(u32, off[id].tokens[0..off[id].len], alt[id].tokens[0..alt[id].len]);
        try t.expect(when[id] >= 30 and when[id] < 30 + 30);
    }
    // held for good beside the decoder: rescued at 30, 60, 90 s, never ended at 2T, ended at the cap (120 s)
    try t.expectEqual(@as(?api.Reason, .failed), alt[3].reason);
    try t.expectEqualStrings(progress.words.capped, alt[3].words());
    try t.expect(when[3] >= 120 and when[3] <= 122);
    try t.expectEqual(@as(usize, 3), rescues[3]);
    // held for good alone: the engine made no progress at all: ended at 2T
    try t.expectEqual(@as(?api.Reason, .failed), alt[5].reason);
    try t.expectEqualStrings(progress.words.stalled, alt[5].words());
    try t.expect(when[5] >= 60 and when[5] <= 62);
    try t.expectEqual(@as(usize, 1), rescues[5]);
}

test "progress watchdog: TF_FLASH_PROGRESS_TEST_STALL=fail caps every held prompt beside a decoder; =rescue completes every one" {
    var outs: [max_jobs + 1]Out = undefined;
    var when: [max_jobs + 1]usize = undefined;
    var rescues: [max_jobs + 1]usize = undefined;
    try control(.fail, false, &outs, &when, &rescues);
    for (2..5) |id| {
        try t.expectEqual(@as(?api.Reason, .failed), outs[id].reason);
        try t.expectEqualStrings(progress.words.capped, outs[id].words());
        try t.expect(when[id] >= 120 and when[id] <= 122);
    }
    try control(.rescue, false, &outs, &when, &rescues);
    for (2..5) |id| {
        try t.expectEqual(@as(?api.Reason, .length), outs[id].reason);
        try t.expectEqual(@as(usize, 1), rescues[id]);
    }
}

test "progress watchdog: TF_FLASH_PROGRESS_TEST_STALL holds nothing with the watchdog off, and never a short prompt" {
    var r: Rig = undefined;
    try r.init(4, false);
    defer r.deinit();
    r.stuck = false;
    r.host.progress.test_stall = .fail; // the XPU engine refuses this at start; the lane host ignores it too
    var long: [3000]u32 = @splat(9);
    const q: api.Request = .{ .prompt = &long, .max_tokens = 4, .drafts = false };
    try r.submit(1, &q);
    try r.run(40, S);
    try t.expectEqual(@as(?api.Reason, .length), r.outs[1].reason);
    var w: Rig = undefined;
    try w.init(4, true);
    defer w.deinit();
    w.stuck = false;
    w.host.progress.test_stall = .fail;
    try w.submit(1, &.{ .prompt = &decoder_prompt, .max_tokens = 4, .drafts = false });
    try w.run(20, S);
    try t.expectEqual(@as(?api.Reason, .length), w.outs[1].reason);
}

/// Loops one second each until every request in `ids` ended (or `limit` loops); the loops it took.
fn untilAll(r: *Rig, ids: []const usize, limit: usize) !usize {
    var n: usize = 0;
    while (n < limit) : (n += 1) {
        const open = for (ids) |id| {
            if (r.outs[id].reason == null) break true;
        } else false;
        if (!open) break;
        try r.run(1, S);
    }
    return n;
}

test "progress watchdog: every stream paused by the pool with none running: the family's tick brings one back at the next check, without waiting, and all complete with no end; without a tick it is a global stall (fn-watchdog3's tight window)" {
    for ([_]bool{ true, false }) |ticking| {
        var r: Rig = undefined;
        try r.init(4, true);
        defer r.deinit();
        r.stuck = false;
        r.tick_on = ticking;
        const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 60, .drafts = false };
        try r.submit(1, &dec);
        try r.submit(2, &dec);
        try r.submit(3, &dec);
        try r.run(3, S); // all three in and decoding
        for (r.outs[1..4]) |o| try t.expect(o.len > 0 and o.reason == null);
        // the KV pool pauses every one (the window: all 15 decoders and the 23K stream on the host tier, marked ones
        // still holding their pages): no round runs, so no round can bring one back
        for (r.host.admitted.items) |j| j.stream.paused = true;
        const ticks = r.ticks;
        try r.run(1, S);
        try t.expect(r.ticks > ticks); // the tick runs once a check, with the watchdog on
        if (ticking) {
            // back at the next check, one at a time; each completes, then the next comes back: no end, no wait
            _ = try untilAll(&r, &.{ 1, 2, 3 }, 400);
            for (1..4) |id| {
                try t.expectEqual(@as(?api.Reason, .length), r.outs[id].reason);
                try t.expectEqual(@as(usize, 60), r.outs[id].len);
            }
            try t.expectEqual(@as(u64, 0), r.host.progress.failed);
            try t.expectEqual(@as(u64, 0), r.host.progress.stalls);
        } else {
            // the failure: nothing brings them back (the 60 s waits blocked the loop on top): the engine never moves,
            // so the global stall ends the youngest at 2T
            try r.run(57, S);
            try t.expectEqual(@as(?api.Reason, null), r.outs[3].reason);
            try r.run(4, S);
            try t.expectEqual(@as(?api.Reason, .failed), r.outs[3].reason);
            try t.expectEqualStrings(progress.words.stalled, r.outs[3].words());
            try t.expectEqual(@as(u64, 1), r.host.progress.stalls);
        }
    }
}

test "progress watchdog: a global-stall end starts the engine's clock again: a second stalled job ends only after another 2T of no progress, never at the next check" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    var a: [1024]u32 = @splat(6);
    var b: [1024]u32 = @splat(7);
    a[0] = stuck_mark;
    b[0] = stuck_mark;
    try r.submit(1, &.{ .prompt = &a, .max_tokens = 8, .drafts = false });
    try r.run(1, S);
    try r.submit(2, &.{ .prompt = &b, .max_tokens = 8, .drafts = false });
    _ = try until(&r, 2, 70); // the youngest ends at 2T of the engine's stillness
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqualStrings(progress.words.stalled, r.outs[2].words());
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    // nothing frees (request 1 stays stuck): v3 as first built ended request 1 at the next check, 1 s later (the
    // engine's clock still read 2T); the window's ends came 63.6 s apart only because the host loop blocked between them
    try r.run(1, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    try r.run(57, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
    const left = try until(&r, 1, 5);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[1].reason);
    try t.expectEqualStrings(progress.words.stalled, r.outs[1].words());
    try t.expect(58 + left >= 60 and 58 + left <= 61);
    try t.expectEqual(@as(u64, 2), r.host.progress.stalls);
    try t.expectEqual(@as(u64, 0), r.host.progress.capped);
}

test "progress watchdog: a prompt chunk the family retries (the XPU pool's PoolFull: no chunk ran) stays filling beside a decoder, is rescued at T, and completes as unstalled once its pages come; never ended mid-stream" {
    var ref: Rig = undefined;
    try ref.init(4, true);
    defer ref.deinit();
    ref.stuck = false;
    var long: [2048]u32 = @splat(5);
    long[0] = stuck_mark;
    const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 1000, .drafts = false };
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    try ref.submit(1, &dec);
    try ref.run(4, S);
    try ref.submit(2, &req);
    _ = try until(&ref, 2, 100);
    try t.expectEqual(@as(?api.Reason, .length), ref.outs[2].reason);
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    r.rescue_action = .spill; // the XPU rescue of a filling prompt: room made (marked streams out, colder ones spilled)
    try r.submit(1, &dec);
    try r.run(4, S);
    try r.submit(2, &req);
    try r.run(45, S); // every visit's chunk refused (no pages): no progress of its own
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    try t.expectEqual(@as(usize, 1), r.rescues[2]);
    r.stuck = false; // its pages came: the same chunk runs again
    _ = try until(&r, 2, 100);
    try t.expectEqual(@as(?api.Reason, .length), r.outs[2].reason);
    try t.expectEqualSlices(u32, ref.outs[2].tokens[0..ref.outs[2].len], r.outs[2].tokens[0..r.outs[2].len]);
    try t.expectEqual(@as(u64, 0), r.host.progress.failed);
}

test "progress watchdog: the absolute cap ends a request at the first check past it, also after a long call (as the cap's words, not a stall's), beside a decoder that progresses" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    var long: [2048]u32 = @splat(5);
    long[0] = stuck_mark;
    try r.submit(1, &.{ .prompt = &decoder_prompt, .max_tokens = 4000, .drafts = false });
    try r.run(4, S);
    try r.submit(2, &.{ .prompt = &long, .max_tokens = 8, .drafts = false });
    try r.run(290, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
    try r.run(1, 63 * S); // one 63 s call (the window's wait for a return): the cap passes inside it
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason); // ended at that check, not one later
    try t.expectEqualStrings(progress.words.capped, r.outs[2].words());
    try t.expectEqual(@as(u64, 1), r.host.progress.capped);
    try t.expectEqual(@as(u64, 0), r.host.progress.stalls);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason); // the decoder untouched
}

test "progress watchdog: a prompt the family sends back to the queue (LaneMemory: its pages not there) is never ended mid-stream; its re-admissions are not progress of its own, so the cap ends it at N x T beside a decoder that progresses" {
    var r: Rig = undefined;
    try r.init(4, true);
    defer r.deinit();
    r.stuck = false;
    r.memory = true;
    r.force_pool_room = true;
    var long: [2048]u32 = @splat(5);
    long[0] = memory_mark;
    try r.submit(1, &.{ .prompt = &decoder_prompt, .max_tokens = 4000, .drafts = false });
    try r.run(4, S);
    try r.submit(2, &.{ .prompt = &long, .max_tokens = 8, .drafts = false });
    const cap: usize = @intCast(@divExact(r.host.progress.cap_ns(), S));
    try r.run(cap - 3, S);
    try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason); // requeued, waiting: not ended (no "out of memory")
    const left = try until(&r, 2, 6);
    try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
    try t.expectEqualStrings(progress.words.capped, r.outs[2].words());
    try t.expect(cap - 3 + left >= cap - 1 and cap - 3 + left <= cap + 2);
    try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
}

// fn-watchdog4 (Nov 28): a streaming request dying because the KV pool filled is an engine correctness bug, so the
// pool's side of its fix runs whether or not the watchdog is on. The XPU engine sets Watch.upkeep (its pool tick) and
// Watch.steps (it counts Stream.steps_ran) always and the watchdog's hooks only with TF_FLASH_PROGRESS_S > 0; these run
// each PoolFull shape the family answers by waiting (a refused start, a chunk retried, a whole pass requeued, every
// stream paused by the pool) with the watchdog OFF and ON: never ended, never an error, the reply identical to an
// unstalled run once the pages come. Each has a control that shows the test sees the failure: the first two (every
// stream paused, a refused short start) without the upkeep (the lane host's pre-fn-watchdog4 wiring with the watchdog
// off: no tick, no refused-short break); the last two (a chunk retried, a whole pass requeued: the family's side, which
// the lane host answers the same with or without the upkeep) with the pre-fn-watchdog4 family's answer (Rig.pool_error:
// PoolFull returned, as 5a8b45a5a988 did with the watchdog off), which ends the request failed mid-stream. That the XPU
// family keeps these paths on with the watchdog off is checked from its source (native/xpu_flash_decouple_test.zig).

/// The reply `req` gets beside a 1,000-token decoder on an unstalled rig: the reference.
fn reference(req: *const api.Request, out: *Out) !void {
    var ref: Rig = undefined;
    try ref.initWith(4, false, true);
    defer ref.deinit();
    ref.stuck = false;
    try ref.submit(1, &.{ .prompt = &decoder_prompt, .max_tokens = 1000, .drafts = false });
    try ref.run(4, S);
    try ref.submit(2, req);
    _ = try until(&ref, 2, 400);
    out.* = ref.outs[2];
}

test "pool upkeep (fn-watchdog4): every stream paused by the pool with none running: the tick brings each back and all complete, the watchdog OFF as ON; without the upkeep (watchdog off) they sit" {
    for ([_]bool{ false, true }) |watch| for ([_]bool{ true, false }) |pool| {
        if (watch and !pool) continue; // the engine never runs the watchdog without its pool upkeep
        var r: Rig = undefined;
        try r.initWith(4, watch, pool);
        defer r.deinit();
        r.stuck = false;
        r.tick_on = true;
        const dec: api.Request = .{ .prompt = &decoder_prompt, .max_tokens = 60, .drafts = false };
        try r.submit(1, &dec);
        try r.submit(2, &dec);
        try r.submit(3, &dec);
        try r.run(3, S);
        for (r.outs[1..4]) |o| try t.expect(o.len > 0 and o.reason == null);
        for (r.host.admitted.items) |j| j.stream.paused = true; // the KV pool pauses every one: no round runs
        const ticks = r.ticks;
        try r.run(1, S);
        if (pool) {
            try t.expect(r.ticks > ticks); // the tick runs once a check, the watchdog off too
            _ = try untilAll(&r, &.{ 1, 2, 3 }, 400);
            for (1..4) |id| {
                try t.expectEqual(@as(?api.Reason, .length), r.outs[id].reason);
                try t.expectEqual(@as(usize, 60), r.outs[id].len);
            }
            try t.expectEqual(@as(u64, 0), r.host.progress.failed);
        } else {
            // the control: no upkeep and the watchdog off (check() returned before the tick): nothing brings them back
            try t.expectEqual(ticks, r.ticks);
            try r.run(200, S);
            for (r.outs[1..4]) |o| try t.expectEqual(@as(?api.Reason, null), o.reason);
        }
    };
}

test "pool upkeep (fn-watchdog4): a short prompt the pool refuses to start (its pages not there) ends the visit, the watchdog OFF as ON: no spin, the decoder's rounds run, never ended, identical once its pages come; without Watch.steps (watchdog off) the visit spins on it" {
    var short: [64]u32 = @splat(5);
    short[0] = stuck_mark;
    const req: api.Request = .{ .prompt = &short, .max_tokens = 8, .drafts = false };
    var want: Out = .{};
    try reference(&req, &want);
    try t.expectEqual(@as(?api.Reason, .length), want.reason);
    for ([_]bool{ false, true }) |watch| for ([_]bool{ true, false }) |pool| {
        if (watch and !pool) continue;
        var r: Rig = undefined;
        try r.initWith(4, watch, pool);
        defer r.deinit();
        try r.submit(1, &.{ .prompt = &decoder_prompt, .max_tokens = 1000, .drafts = false });
        try r.run(4, S);
        try r.submit(2, &req);
        const before = r.outs[1].len;
        try r.run(20, S); // refused at every visit (the pool's start pricing: not begun)
        if (!pool) {
            try t.expect(r.spun); // the control: fill.run asked it again at once, with no round between, past the guard
            continue;
        }
        try t.expect(!r.spun);
        try t.expect(r.outs[1].len > before); // the decoder's rounds ran
        try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
        try r.run(25, S); // 45 s: the watchdog (on) rescues it; off, it waits
        try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
        try t.expectEqual(@as(usize, if (watch) 1 else 0), r.rescues[2]);
        r.stuck = false; // its pages came
        _ = try until(&r, 2, 100);
        try t.expectEqual(@as(?api.Reason, .length), r.outs[2].reason);
        try t.expectEqualSlices(u32, want.tokens[0..want.len], r.outs[2].tokens[0..r.outs[2].len]);
        try t.expectEqual(@as(u64, 0), r.host.progress.failed);
        try t.expect(!r.spun);
    };
}

test "pool upkeep (fn-watchdog4): a long prompt's chunk the pool retries (PoolFull: no chunk ran) stays filling beside a decoder, the watchdog OFF as ON: never ended mid-stream, identical once its pages come; the pre-fix family (watchdog off: PoolFull returned) ends it failed" {
    var long: [2048]u32 = @splat(5);
    long[0] = stuck_mark;
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    var want: Out = .{};
    try reference(&req, &want);
    try t.expectEqual(@as(?api.Reason, .length), want.reason);
    // (watchdog, pre_fix): OFF and ON with the fix's answer (the chunk waits), then the control: OFF with the pre-fix answer
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true } }) |c| {
        const watch = c[0];
        var r: Rig = undefined;
        try r.initWith(4, watch, true);
        defer r.deinit();
        r.rescue_action = .spill;
        r.pool_error = c[1];
        try r.submit(1, &.{ .prompt = &decoder_prompt, .max_tokens = 1000, .drafts = false });
        try r.run(4, S);
        try r.submit(2, &req);
        const before = r.outs[1].len;
        try r.run(45, S); // every visit's chunk refused (no pages): no progress of its own
        try t.expect(r.outs[1].len > before);
        if (c[1]) {
            // the control: the chunk's PoolFull is the stream's error (reason=error (PoolFull), Nov 27): the assertion
            // below (never ended) is what this sees; the decoder beside it untouched
            try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
            try t.expect(std.mem.indexOf(u8, r.outs[2].words(), "PoolFull") != null);
            try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
            continue;
        }
        try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
        try t.expectEqual(@as(usize, if (watch) 1 else 0), r.rescues[2]);
        r.stuck = false;
        _ = try until(&r, 2, 100);
        try t.expectEqual(@as(?api.Reason, .length), r.outs[2].reason);
        try t.expectEqualSlices(u32, want.tokens[0..want.len], r.outs[2].tokens[0..r.outs[2].len]);
        try t.expectEqual(@as(u64, 0), r.host.progress.failed);
        try t.expect(!r.spun);
    }
}

test "pool upkeep (fn-watchdog4): a whole pass the pool sends back to the queue (LaneMemory: its pages not there) is never ended, the watchdog OFF as ON (inside the cap); identical once its pages come; the pre-fix family (watchdog off: PoolFull returned) ends it failed" {
    var long: [2048]u32 = @splat(5);
    long[0] = memory_mark;
    const req: api.Request = .{ .prompt = &long, .max_tokens = 8, .drafts = false };
    var want: Out = .{};
    try reference(&req, &want);
    try t.expectEqual(@as(?api.Reason, .length), want.reason);
    // (watchdog, pre_fix): OFF and ON with the fix's answer (LaneMemory: requeued), then the control: OFF, PoolFull
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true } }) |c| {
        const watch = c[0];
        var r: Rig = undefined;
        try r.initWith(4, watch, true);
        defer r.deinit();
        r.stuck = false;
        r.memory = true;
        r.force_pool_room = true;
        r.pool_error = c[1];
        try r.submit(1, &.{ .prompt = &decoder_prompt, .max_tokens = 4000, .drafts = false }); // it outlasts the wait (the engine progresses)
        try r.submit(3, &.{ .prompt = &decoder_prompt, .max_tokens = 4000, .drafts = false }); // its end frees the pages
        try r.run(4, S);
        try r.submit(2, &req);
        try r.run(100, S); // requeued at every admission, under the 300 s cap
        if (c[1]) {
            // the control: the whole pass's PoolFull is the request's error (the pre-fix prefillFn): what the assertion
            // below (never ended) sees; the decoders beside it untouched
            try t.expectEqual(@as(?api.Reason, .failed), r.outs[2].reason);
            try t.expect(std.mem.indexOf(u8, r.outs[2].words(), "PoolFull") != null);
            try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason);
            try t.expectEqual(@as(?api.Reason, null), r.outs[3].reason);
            continue;
        }
        try t.expectEqual(@as(?api.Reason, null), r.outs[2].reason);
        // its pages came: a stream ended (the lane host asks the backend for memory again only after a job ends)
        r.memory = false;
        r.force_pool_room = false;
        r.host.engine().cancel(3);
        _ = try until(&r, 2, 400);
        try t.expectEqual(@as(?api.Reason, .length), r.outs[2].reason);
        try t.expectEqualSlices(u32, want.tokens[0..want.len], r.outs[2].tokens[0..r.outs[2].len]);
        try t.expectEqual(@as(u64, 0), r.host.progress.failed);
        try t.expectEqual(@as(?api.Reason, null), r.outs[1].reason); // the decoder untouched
    }
}

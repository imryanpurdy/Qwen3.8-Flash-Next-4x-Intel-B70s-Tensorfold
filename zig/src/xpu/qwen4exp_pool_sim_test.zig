//! fn-watchdog4c's progress guarantee for streams that wait on the KV pool, on the CPU. FlashLanes cannot be built on
//! the CPU (its runner is the TP4 engine on the cards), so its pool loop is transcribed here over a page-count model of
//! the pool, function for function (xpu_flash_lanes.zig: admits, prefillStepFn's start, roomFor, takeBack, startShort,
//! poolUsedAs, needPages / heldPages / returnPages, poolFirst / waitFirst / poolStops, poolBetween, poolPressure, victim,
//! poolShortAlone, tickFn, rescueFn), with every decision FlashLanes takes from qwen4exp_pool_plan.zig called as it calls
//! it, and the lane host's admission order (lane_host_admit.choose: a head that waits for room lets later requests that
//! fit pass only while a request admitted before its wait still runs). xpu_flash_guard_test.zig pins, from the sources,
//! that FlashLanes runs each of the new paths unconditionally where this model runs it.
//!
//! The shape is fn-watchdog4b's tightoff arm (Nov 28): 230 pages a card, 13 paged layers, 15 greedy decoders (22-token
//! prompts, 256 tokens out, each client sending its next request as soon as one ends: admissions never stop) and one
//! long case beside them: spill19k (19,343 prompt tokens, 156 pages) on the host tier, or spill23k (23,185 tokens, 182
//! pages) arriving as a prompt. `pre` runs the loop as fn-watchdog4b had it (21e26f66690d: no first return without the
//! watchdog, no admission stop, no landing wait, returns counted past the pool): the negative control, which starves
//! as the window did. The model's mapper is the pool's own order (spills before resumes, one at a time, 100 ms each; a
//! resume waits until its pages are free) and the cards hold what the lanes count: qwen4exp_pool_test.zig pins that the
//! real pool maps a returned slot no further than that (fn-watchdog4c's resume target).
//!
//! What this model cannot show (fn-watchdog4d, the review): its mapper counts exactly what the lanes count, so the
//! tightoff stall where the real pool mapped a returned slot 4,096 tokens ahead (152 chunk retries) is covered only by
//! qwen4exp_pool_test.zig (the real pool over fake cards); and the lanes' bits on a pool that never fills are the
//! window's cand arm's to show (snap identity against the base), not this model's. The bound it checks is progress,
//! not a fixed time: a reserved return waits for the remaining output of what stays on the cards (the last running
//! stream is never spilled; the bigdec test sizes that).
//!
//! fn-final (the D1 ruling, Nov 29): the 40 s admission stop is gone. The model runs page-budget admission as
//! FlashLanes does (firstWaiter / poolUsedFor's askers / claimStart, pool_plan.firstWaiting / reserves): the pool's first
//! waiter (the oldest stream on the host tier, or the oldest refused start, or under the serial policy its head's next
//! chunk) has its pages reserved from the moment it waits; a new prompt pass is admitted only into what is free beside
//! that reservation; the streams on the cards are never spilled for it. With `fair` it also runs fair2's serial policy
//! as FlashLanes runs it under TF_FLASH_POOL_FAIR=1 TF_FLASH_POOL_START_NEED=1 TF_FLASH_POOL_CHUNK_DECODE=512 (serialAdmits,
//! serialBegins / headFits and their levels, startPages' ask / fit, fairVictim, the serial short floor on a return),
//! its decisions taken from qwen4exp_pool_fair.zig's View as FlashLanes takes them. `backstop` false is
//! TF_FLASH_POOL_BACKSTOP=0: roomFor's landing wait off (the progress rests on page-budget admission alone).
const std = @import("std");
const plan = @import("qwen4exp_pool_plan.zig");
const fairp = @import("qwen4exp_pool_fair.zig");
const kvp = @import("qwen4exp_pool.zig");

const PAGE: usize = 2 << 20;
const LAYERS: usize = 13;
const MTP_K: usize = 11;
const SLACK: usize = 279; // xq.pool.slack() at TF_FLASH_MTP_K=11: 2k + 1 + 256
const CTX: usize = 262144;
const NSLOTS: usize = 16;
const DT: u64 = 20 * std.time.ns_per_ms; // one round on the cards
const MOVE: u64 = 100 * std.time.ns_per_ms; // one spill or resume in the mapper
const ROWS_A_SEC: u64 = 5000; // prompt rows a second (spill19k's solo pass: ~4 s)
const TOKENS_A_ROUND: usize = 3; // a greedy stream's tokens a round (MTP + copies; the window's ~2.8)
const S: u64 = std.time.ns_per_s;
const WINDOW: usize = 4096; // a prompt chunk's window (chunkEnd's TMAX)
const CHUNK_DECODE: usize = 512; // TF_FLASH_POOL_CHUNK_DECODE in the served config

/// Pages a stream of `tokens` maps a card over the 13 paged layers: K, V, the raw-key ring (one page), pooled keys.
fn streamPages(tokens: usize) usize {
    if (tokens == 0) return 0;
    const kv = (tokens * 512 + PAGE - 1) / PAGE;
    const pooled = (tokens * 64 + PAGE - 1) / PAGE;
    return (2 * kv + 1 + pooled) * LAYERS;
}

/// The pool's globals as the served config sets them, so fair.View prices pages as this model does (TF_FLASH_IKC_RING=1,
/// TF_FLASH_MTP_K=11).
fn servedPool() Saved {
    const was: Saved = .{ .ring = kvp.ikc_ring, .k = kvp.chain_k };
    kvp.ikc_ring = true;
    kvp.chain_k = MTP_K;
    return was;
}
/// The pool's globals as they were (fair2's own tests in this binary price pages at the defaults).
const Saved = struct {
    ring: bool,
    k: usize,
    fn restore(s: Saved) void {
        kvp.ikc_ring = s.ring;
        kvp.chain_k = s.k;
    }
};

const Spill = enum { none, out_req, out_working, out, in_req, in_working, in_done };

const Req = struct {
    prompt: usize,
    out: usize, // tokens it generates, then it ends (stop / length)
    sent: u64,
    made: usize = 0,
    slot: ?usize = null,
    state: enum { queued, admitted, active, done } = .queued,
    paused: bool = false,
    served: u64 = 0, // the last round that served it (victim: least recently served)
    last_progress: u64 = 0, // its last token or chunk (the watchdog's own clock)
    last_rescue: u64 = 0,
    waits_since: ?u64 = null, // lane_host_admit: the admission count when it first waited for room as the head
    seq: u64 = 0, // admission order
    pool_seq: u64 = 0, // Stream.pool_seq: its first start attempt (the pool's waiters' order)
    first_tok: ?u64 = null,
    done_at: ?u64 = null,
    host_since: ?u64 = null, // on the host tier since (its stints)
    longest_host: u64 = 0,
    last_tok: ?u64 = null, // its last token (the gap measure)
    max_gap: u64 = 0, // its longest wait between two tokens
    long: bool = false,
};

const Slot = struct {
    owner: ?usize = null, // a Req index
    pos: usize = 0,
    spilled: bool = false,
    mark: bool = false,
    held: bool = false,
    fill_at: ?usize = null,
    st: Spill = .none,
    spill_pages: usize = 0,
    spill_seq: u64 = 0,
    spill_ns: u64 = 0,
    rescue_seq: u64 = 0,
    resumed_at: u64 = 0,
    admitted: u64 = 0,
};

const MAXR = 40000;

/// Who measures the pool (FlashLanes.Asker).
const Asker = union(enum) { cards, new, start: u64, first };
const Waiter = struct { slot: ?usize, seq: u64, pages: usize, margin: usize };

const Sim = struct {
    pre: bool, // fn-watchdog4b's loop (the negative control)
    watchdog: bool, // TF_FLASH_PROGRESS_S=30's rescues (rescueFn) on
    fair: bool = false, // TF_FLASH_POOL_FAIR=1 with START_NEED and CHUNK_DECODE=512 (serial)
    backstop: bool = true, // TF_FLASH_POOL_BACKSTOP=0: false
    cap: usize = 230,
    now: u64 = 0,
    slots: [NSLOTS]Slot = @splat(.{}),
    reqs: []Req,
    nreq: usize = 0,
    queue: [MAXR]usize = undefined, // queued Req indices, in order
    qn: usize = 0,
    admitted_n: u64 = 0, // the lane host's admissions count
    seq: u64 = 0,
    vrounds: u64 = 0,
    rescues: u64 = 0,
    job: ?struct { slot: usize, done: u64, out: bool } = null, // the mapper's move in flight
    claim: ?struct { r: usize, pages: usize, seq: u64, head: bool = false } = null, // FlashLanes.claim
    waiters: fairp.Waiters = .{}, // fair2's serial queue (keys: Req index + 1)
    head: struct { key: usize = 0, level: u2 = 0, stall: f64 = 0, since: f64 = 0 } = .{},
    // counts
    spills: u64 = 0,
    resumes: u64 = 0,
    reserve_holds: u64 = 0, // admissions held for the first waiter's reservation (pool_wait_reserve)
    start_holds: u64 = 0, // starts that spilled nothing for an older waiter (pool_start_hold)
    claims: u64 = 0, // refused starts / serial heads that claimed their pages (pool_start_claim)
    first_backs: u64 = 0, // the first waiter's return taken back (pool_first_back)
    lands: u64 = 0, // roomFor's landing waits that waited
    room_backs: u64 = 0, // roomFor took back a landed return
    start_waits: u64 = 0,
    head_margins: u64 = 0, // head chunks priced beside the first waiting return's margin (pool_head_margin)
    big: ?usize = null, // the bigdec request (Opts.bigdec_at)

    fn submit(m: *Sim, prompt: usize, out: usize, long: bool) usize {
        const r = m.nreq;
        m.reqs[r] = .{ .prompt = prompt, .out = out, .sent = m.now, .last_progress = m.now, .long = long };
        m.nreq += 1;
        m.queue[m.qn] = r;
        m.qn += 1;
        return r;
    }
    fn secs(m: *const Sim) f64 {
        return @as(f64, @floatFromInt(m.now)) / 1e9;
    }

    // ------------------------------------------------------------------ the lanes' pool counts (FlashLanes)

    fn needPages(m: *const Sim, i: usize) usize {
        var at = m.slots[i].pos;
        if (m.slots[i].fill_at) |fill| if (m.slots[i].owner) |o| {
            at = if (m.fair) @max(at, fill) else @max(at, m.reqs[o].prompt);
        };
        return streamPages(@min(at + 256 + SLACK, CTX));
    }
    fn heldPages(m: *const Sim, i: usize) usize {
        return streamPages(@min(m.slots[i].pos + SLACK, CTX));
    }
    fn returnPages(m: *const Sim, i: usize) usize {
        if (m.pre) return @max(m.slots[i].spill_pages, m.needPages(i));
        return plan.returnPages(m.cap, m.slots[i].spill_pages, m.needPages(i));
    }
    fn rescueFirst(m: *const Sim) ?usize {
        var seqs: [NSLOTS]u64 = undefined;
        var elig: [NSLOTS]bool = undefined;
        for (&m.slots, 0..) |*s, i| {
            seqs[i] = s.rescue_seq;
            elig[i] = s.owner != null and s.spilled;
        }
        return plan.firstRescued(&seqs, &elig);
    }
    fn waitFirst(m: *const Sim) ?usize {
        var seqs: [NSLOTS]u64 = undefined;
        var elig: [NSLOTS]bool = undefined;
        var any = false;
        for (&m.slots, 0..) |*s, i| {
            seqs[i] = s.spill_seq;
            elig[i] = s.owner != null and s.spilled;
            any = any or elig[i];
        }
        if (!any) return null;
        return plan.firstWaiting(&seqs, &elig, if (m.claim) |c| (if (c.head) std.math.maxInt(u64) else c.seq) else std.math.maxInt(u64));
    }
    fn poolFirst(m: *const Sim) ?usize {
        if (m.pre) return m.rescueFirst();
        return m.rescueFirst() orelse m.waitFirst();
    }
    fn firstWaiter(m: *const Sim) ?Waiter {
        if (m.poolFirst()) |f| {
            const s = &m.slots[f];
            const out = s.st == .out;
            const pages = if (out) m.returnPages(f) else 0;
            if (m.pre) return .{ .slot = f, .seq = 0, .pages = pages, .margin = 0 }; // fn-watchdog4b: the rescued return, no margin
            return .{ .slot = f, .seq = if (s.rescue_seq != 0) 0 else s.spill_seq, .pages = pages, .margin = if (out) plan.returnMargin(m.cap, pages) else 0 };
        }
        if (m.claim) |c| return .{ .slot = null, .seq = c.seq, .pages = c.pages, .margin = 0 };
        return null;
    }
    fn reservesFor(m: *const Sim, asker: Asker) bool {
        const f = m.firstWaiter() orelse return false;
        return switch (asker) {
            .cards => false,
            .new, .first => true,
            .start => |seq| plan.reserves(f.seq, seq),
        };
    }
    fn poolUsedFor(m: *const Sim, extra: usize, asker: Asker) usize {
        var used: usize = extra;
        for (&m.slots, 0..) |*s, i| {
            if (s.owner == null) continue;
            if (!s.spilled) used += if (s.held) m.heldPages(i) else m.needPages(i) else switch (s.st) {
                .out_req, .out_working, .in_req, .in_working, .in_done => used += @max(s.spill_pages, m.needPages(i)),
                .none => used += m.needPages(i),
                .out => {},
            }
        }
        if (!m.reservesFor(asker)) return used;
        const f = m.firstWaiter().?;
        used += f.pages;
        if (asker != .first) used += f.margin;
        return used;
    }
    fn poolUsed(m: *const Sim, extra: usize) usize {
        return m.poolUsedFor(extra, .new);
    }
    fn poolShortFor(m: *const Sim, extra: usize, asker: Asker) bool {
        return m.poolUsedFor(extra, asker) > m.cap;
    }
    fn busy(m: *const Sim) bool {
        if (m.job != null) return true;
        for (&m.slots) |*s| if (s.st == .out_req) return true;
        return false;
    }

    fn admitsAs(m: *Sim, prompt: usize, asker: Asker) bool {
        const want = streamPages(@min(prompt + SLACK + 256, CTX));
        if (want > m.cap) return false;
        if (m.fair) return m.serialAdmits(prompt);
        const used = m.poolUsedFor(want, asker);
        if (used <= m.cap) return true;
        if (!m.pre and m.reservesFor(asker)) {
            m.reserve_holds += 1;
            return false;
        }
        const short = used - m.cap;
        var spillable: usize = 0;
        for (&m.slots, 0..) |*s, i| if (s.owner != null and !s.spilled and !s.held and s.fill_at == null) {
            spillable += m.needPages(i);
        };
        return short <= spillable;
    }
    fn admits(m: *Sim, prompt: usize) bool {
        return m.admitsAs(prompt, .new);
    }
    fn decoding(m: *const Sim) usize {
        var n: usize = 0;
        for (&m.slots) |*s| n += @intFromBool(s.owner != null and !s.spilled and s.fill_at == null);
        return n;
    }
    /// FlashLanes.serialAdmits.
    fn serialAdmits(m: *Sim, prompt: usize) bool {
        if (prompt > fairp.SHORT_ROWS) return true;
        if (m.head.level == 3 and m.decoding() >= fairp.MIN_DECODERS) return false;
        const want = streamPages(@min(prompt + SLACK + 256, CTX));
        const used = m.poolUsed(want);
        if (used <= m.cap) return true;
        if (m.reservesFor(.new)) {
            m.reserve_holds += 1;
            return false;
        }
        var fills: usize = 0;
        for (&m.slots, 0..) |*s, i| if (s.owner != null and !s.spilled and s.fill_at != null) {
            fills += m.needPages(i);
        };
        return used - m.cap <= fills;
    }
    fn startAsker(m: *const Sim, i: usize) Asker {
        const o = m.slots[i].owner orelse return .new;
        return if (m.reqs[o].pool_seq != 0) .{ .start = m.reqs[o].pool_seq } else .new;
    }
    fn startShort(m: *const Sim, i: usize, pages: usize) bool {
        const others = m.poolUsedFor(0, if (m.pre) .new else m.startAsker(i)) -| m.needPages(i);
        return !plan.startFits(m.cap, others, pages);
    }
    fn claimStart(m: *Sim, r: usize, pages: usize) void {
        m.claimAs(r, pages, false);
    }
    fn claimAs(m: *Sim, r: usize, pages: usize, head: bool) void {
        if (m.claim) |c| if (c.r != r and c.seq <= m.reqs[r].pool_seq) return;
        if (m.claim == null or m.claim.?.r != r) m.claims += 1;
        m.claim = .{ .r = r, .pages = pages, .seq = m.reqs[r].pool_seq, .head = head };
    }
    fn claimEnd(m: *Sim, r: usize) void {
        if (m.claim) |c| if (c.r == r) {
            m.claim = null;
        };
    }

    fn victim(m: *const Sim, keep: ?usize) ?usize {
        var best: ?usize = null;
        var best_key: [3]u64 = undefined;
        for (&m.slots, 0..) |*s, i| {
            const o = s.owner orelse continue;
            if (s.spilled or s.held or s.fill_at != null or (keep != null and keep.? == i)) continue;
            const recent: u64 = @intFromBool(s.resumed_at != 0 and m.vrounds - s.resumed_at < 32);
            const key = [3]u64{ recent, m.reqs[o].served, std.math.maxInt(u64) - s.admitted };
            if (best == null or std.mem.order(u64, &key, &best_key) == .lt) {
                best = i;
                best_key = key;
            }
        }
        return best;
    }
    /// FlashLanes.fairView.
    fn fairView(m: *const Sim, buf: *[NSLOTS]fairp.Slot) fairp.View {
        for (&m.slots, 0..) |*s, i| {
            const o = s.owner orelse {
                buf[i] = .{};
                continue;
            };
            const q = &m.reqs[o];
            buf[i] = if (s.spilled) .{ .kind = .spilled, .pages = if (s.st == .none) m.needPages(i) else @max(s.spill_pages, m.needPages(i)) } else if (s.fill_at) |fill| .{
                .kind = .filling,
                .pos = @max(s.pos, fill),
                .prompt = q.prompt,
                .short = q.prompt <= fairp.SHORT_ROWS,
                .admitted = s.admitted,
            } else .{
                .kind = .decoding,
                .pos = s.pos,
                .admitted = s.admitted,
                .served = q.served,
                .recent = s.resumed_at != 0 and m.vrounds - s.resumed_at < 32,
            };
        }
        return .{ .slots = buf[0..NSLOTS], .capacity = m.cap, .layers = LAYERS, .ctx = CTX };
    }
    fn fairVictim(m: *const Sim, keep: ?usize) ?usize {
        var buf: [NSLOTS]fairp.Slot = undefined;
        const v = m.fairView(&buf);
        const w = v.victim(keep) orelse return null;
        if (m.slots[w.slot].held) return m.victim(keep);
        return w.slot;
    }
    fn outgoing(m: *const Sim) usize {
        var n: usize = 0;
        for (&m.slots, 0..) |*s, i| if (s.owner != null and s.spilled) switch (s.st) {
            .none => n += m.needPages(i),
            .out_req, .out_working => n += @max(s.spill_pages, m.needPages(i)),
            else => {},
        };
        return n;
    }
    fn pauseForHost(m: *Sim, v: usize, now_req: bool) void {
        const s = &m.slots[v];
        m.claimEnd(s.owner.?);
        m.reqs[s.owner.?].paused = true;
        s.spilled = true;
        m.seq += 1;
        s.spill_seq = m.seq;
        s.spill_ns = m.now;
        if (now_req) m.spillRequest(v) else s.mark = true;
    }
    fn spillRequest(m: *Sim, v: usize) void {
        m.slots[v].st = .out_req;
        m.slots[v].mark = false;
    }
    fn running(m: *const Sim) usize {
        var n: usize = 0;
        for (&m.slots) |*s| n += @intFromBool(s.owner != null and !s.spilled and !s.held);
        return n;
    }
    fn poolPressure(m: *Sim, starting: ?struct { slot: usize, pages: usize }) void {
        const extra: usize = if (starting) |st| st.pages else 0;
        var going: usize = if (m.fair) m.outgoing() else 0;
        // fn-watchdog4b (pre) measured growth with the rescued reservation; fn-final: growth on the cards alone
        const asker: Asker = if (m.pre) .new else if (starting) |st| m.startAsker(st.slot) else .cards;
        while (m.poolUsedFor(extra, asker) -| going > m.cap) {
            if (m.running() <= 1 and starting == null) return m.poolShortAlone();
            if (!m.pre and starting != null and m.reservesFor(asker)) {
                m.start_holds += 1;
                return;
            }
            const keep: ?usize = if (starting) |st| st.slot else null;
            const v = (if (m.fair) m.fairVictim(keep) else m.victim(keep)) orelse {
                if (starting == null) m.poolShortAlone();
                return;
            };
            if (m.fair and m.head.level == 3 and starting != null and m.slots[v].fill_at != null) return;
            if (m.fair) going += if (starting != null) @max(m.slots[v].spill_pages, m.needPages(v)) else m.needPages(v);
            m.pauseForHost(v, starting != null);
        }
    }
    fn poolShortAlone(m: *Sim) void {
        if (m.busy()) return;
        const first = m.poolFirst();
        for (&m.slots, 0..) |*s, i| if (s.spilled and first != i and s.st == .in_req) {
            s.st = .out;
        };
        for (&m.slots, 0..) |*s, i| {
            if (s.owner == null or s.spilled or s.held or s.fill_at != null) continue;
            const next = streamPages(@min(s.pos + 64 + SLACK, CTX));
            const others = m.poolUsedFor(0, .cards) -| m.needPages(i);
            if (!plan.holdNow(m.cap, others, next)) continue;
            switch (plan.shortStream(m.cap, next)) {
                .hold => {
                    s.held = true;
                    m.reqs[s.owner.?].paused = true;
                },
                .end => unreachable, // the model's streams never reach the pool's end
            }
        }
    }
    fn handOver(m: *Sim) void {
        for (&m.slots, 0..) |*s, i| if (s.mark) m.spillRequest(i);
    }
    fn takeBack(m: *Sim, i: usize) bool {
        const s = &m.slots[i];
        if (s.st != .in_done) return false;
        if (m.poolFirst() == i) m.first_backs += 1;
        s.st = .none;
        s.spilled = false;
        s.resumed_at = m.vrounds;
        s.rescue_seq = 0;
        if (s.owner) |o| {
            const r = &m.reqs[o];
            r.paused = false;
            if (r.host_since) |h| r.longest_host = @max(r.longest_host, m.now - h);
            r.host_since = null;
        }
        return true;
    }
    fn poolBetween(m: *Sim) void {
        m.handOver();
        for (&m.slots, 0..) |*s, i| if (s.held) {
            if (plan.holdEnds(m.cap, m.poolUsedFor(0, .cards) -| m.heldPages(i), m.needPages(i))) {
                s.held = false;
                m.reqs[s.owner.?].paused = false;
            }
        };
        var oldest: ?usize = null;
        for (&m.slots, 0..) |*s, i| {
            if (!s.spilled) continue;
            if (s.st == .out) {
                if (oldest == null or s.spill_seq < m.slots[oldest.?].spill_seq) oldest = i;
            } else _ = m.takeBack(i);
        }
        const first = m.poolFirst();
        if (first) |r| oldest = if (m.slots[r].st == .out) r else null;
        if (oldest) |i| {
            var mv = false;
            for (&m.slots) |*s| mv = mv or (s.spilled and (s.st == .in_req or s.st == .in_working));
            const extra = if (first == i)
                plan.returnMargin(m.cap, m.returnPages(i))
            else
                m.slots[i].spill_pages + plan.returnMargin(m.cap, m.slots[i].spill_pages);
            const floor: usize = if (first != i and m.fair and m.slots[i].fill_at != null and m.head.level < 2) fairp.SHORT_FLOOR * streamPages(fairp.SHORT_ROWS + fairp.grow()) else 0;
            if (!mv and !m.poolShortFor(extra + floor, if (m.pre or first != i) .new else .first)) m.slots[i].st = .in_req;
        }
    }
    fn roomFor(m: *Sim, i: usize, pages: usize) void {
        m.handOver();
        if (!m.pre) for (&m.slots, 0..) |*s, j| if (s.spilled and m.takeBack(j)) {
            m.room_backs += 1;
        };
        const first = m.poolFirst();
        for (&m.slots, 0..) |*s, j| if (s.spilled and first != j and s.st == .in_req) {
            s.st = .out;
        };
        m.poolPressure(.{ .slot = i, .pages = pages });
        if (m.pre or !m.backstop) return;
        // the landing wait (a backstop): the engine thread waits while the mapper works (time passes; nothing else runs)
        var waited: u64 = 0;
        while (m.busy() and waited < plan.land_wait_ms * std.time.ns_per_ms) {
            const step: u64 = std.time.ns_per_ms;
            m.now += step;
            waited += step;
            m.mapper();
        }
        if (waited > 0) m.lands += 1;
    }

    // ------------------------------------------------------------------ fair2's serial policy (FlashLanes)

    /// FlashLanes.headMargin (fn-final, review Nov 29): the first waiting return's margin, when it binds the head's pass.
    fn headMargin(m: *const Sim, r: usize, slot: ?usize) usize {
        const f = m.firstWaiter() orelse return 0;
        const fs = f.slot orelse return 0;
        if (slot) |sl| if (sl == fs) return 0;
        if (!m.reservesFor(.{ .start = m.reqs[r].pool_seq })) return 0;
        return f.margin;
    }
    fn headFits(m: *Sim, key: usize, slot: ?usize, end: usize) bool {
        var buf: [NSLOTS]fairp.Slot = undefined;
        var v = m.fairView(&buf);
        v.margin = m.headMargin(key - 1, slot);
        m.head_margins += @intFromBool(v.margin > 0);
        const now = m.secs();
        if (m.head.key != key) m.head = .{ .key = key, .since = now };
        if (m.head.level < 2 and !v.floorFits(end, fairp.SHORT_FLOOR)) {
            m.head.level = 2;
            m.head.stall = 0;
        }
        if (v.serialFitsAt(slot, end, fairp.SHORT_FLOOR, m.head.level)) {
            m.head.stall = 0;
            return true;
        }
        if (m.head.stall == 0) {
            m.head.stall = now;
        } else if (now - m.head.stall >= fairp.HEAD_WAIT_S and m.head.level < 3) {
            m.head.level += 1;
            m.head.stall = now;
        }
        return false;
    }
    fn headClaim(m: *Sim, r: usize, slot: ?usize, end: usize) void {
        const h = m.waiters.head() orelse return;
        if (h.key != r + 1) return;
        const target = streamPages(@min(end + SLACK + kvp.AHEAD, CTX));
        m.claimAs(r, target -| (if (slot) |sl| m.needPages(sl) else 0), true);
    }
    fn serialBegins(m: *Sim, r: usize) bool {
        const q = &m.reqs[r];
        _ = m.waiters.wait(r + 1, q.prompt, m.secs()) orelse return false;
        const h = m.waiters.head().?;
        if (h.key != r + 1) return false;
        const end = @min(q.prompt, WINDOW);
        if (m.headFits(r + 1, null, end)) return true;
        m.headClaim(r, null, end);
        return false;
    }
    fn serialDone(m: *Sim, r: usize) void {
        _ = m.waiters.remove(r + 1);
        if (m.head.key == r + 1) m.head = .{};
    }
    fn chunkCap(m: *const Sim, short: bool, slot: usize) usize {
        if (!m.fair or short) return 0;
        for (&m.slots, 0..) |*s, i| if (s.owner) |o| {
            if (i != slot and !s.spilled and s.fill_at == null and !m.reqs[o].paused) return CHUNK_DECODE;
        };
        return 0;
    }
    /// The chunk from `at`: its window (WINDOW rows), cut to `cap` rows (xq.subEnd) while a decoder runs beside it.
    fn chunkEndOf(prompt: usize, at: usize, cap: usize) usize {
        const win = @min(prompt, (at / WINDOW + 1) * WINDOW);
        if (cap == 0 or win - at <= cap) return win;
        return at + cap;
    }

    // ------------------------------------------------------------------ the mapper (qwen4exp_pool.step's order)

    fn onCards(m: *const Sim) usize {
        var n: usize = 0;
        for (&m.slots, 0..) |*s, i| {
            if (s.owner == null) continue;
            if (!s.spilled) n += if (s.held) m.heldPages(i) else m.needPages(i) else switch (s.st) {
                .none, .out_req, .out_working, .in_working, .in_done => n += @max(s.spill_pages, m.needPages(i)),
                .out, .in_req => {},
            }
        }
        return n;
    }
    fn mapper(m: *Sim) void {
        if (m.job) |j| {
            if (m.now < j.done) return;
            const s = &m.slots[j.slot];
            if (j.out) {
                s.st = .out;
                m.spills += 1;
            } else {
                s.st = .in_done;
                m.resumes += 1;
            }
            m.job = null;
        }
        for (&m.slots, 0..) |*s, i| if (s.st == .out_req) {
            s.st = .out_working;
            s.spill_pages = m.heldPages(i);
            m.job = .{ .slot = i, .done = m.now + MOVE, .out = true };
            if (s.owner) |o| m.reqs[o].host_since = m.now;
            return;
        };
        for (&m.slots, 0..) |*s, i| if (s.st == .in_req) {
            if (m.onCards() + s.spill_pages > m.cap) continue; // short: it stays pending, its host copy whole
            s.st = .in_working;
            m.job = .{ .slot = i, .done = m.now + MOVE, .out = false };
            return;
        };
    }

    // ------------------------------------------------------------------ the lane host and the engine loop

    fn freeSlot(m: *const Sim) ?usize {
        for (&m.slots, 0..) |*s, i| if (s.owner == null) return i;
        return null;
    }
    fn lanesTaken(m: *const Sim) usize {
        var n: usize = 0;
        for (m.reqs[0..m.nreq]) |*r| n += @intFromBool(r.state == .admitted or r.state == .active);
        return n;
    }
    fn admitOne(m: *Sim) bool {
        if (m.qn == 0 or m.lanesTaken() >= NSLOTS) return false;
        var at: ?usize = null;
        const head = &m.reqs[m.queue[0]];
        if (m.admits(head.prompt)) at = 0 else {
            if (head.waits_since == null) head.waits_since = m.admitted_n;
            var older_runs = false;
            for (m.reqs[0..m.nreq]) |*r| older_runs = older_runs or ((r.state == .admitted or r.state == .active) and r.seq < head.waits_since.?);
            if (older_runs) for (1..m.qn) |k| if (m.admits(m.reqs[m.queue[k]].prompt)) {
                at = k;
                break;
            };
        }
        const k = at orelse return false;
        const r = m.queue[k];
        std.mem.copyForwards(usize, m.queue[k .. m.qn - 1], m.queue[k + 1 .. m.qn]);
        m.qn -= 1;
        m.admitted_n += 1;
        m.reqs[r].state = .admitted;
        m.reqs[r].seq = m.admitted_n;
        return true;
    }
    /// prefillStepFn: a pass not begun is priced (admits, roomFor, startShort) and begins or waits (claiming its pages
    /// when refused); a begun one runs a chunk (its time on the engine thread). Fair: the serial head's turn and chunk
    /// rule, START_NEED's first-chunk pricing, CHUNK_DECODE's 512-row pieces beside a decoder.
    fn fillStep(m: *Sim, r: usize) void {
        if (m.fair) m.poolBetween(); // fair2: the pool's hand-offs and resumes at every visit too
        const q = &m.reqs[r];
        const short = q.prompt <= fairp.SHORT_ROWS;
        const i = q.slot orelse blk: {
            if (q.pool_seq == 0) {
                m.seq += 1;
                q.pool_seq = m.seq;
            }
            const whole = streamPages(@min(q.prompt + SLACK + 256, CTX));
            if (m.fair) {
                if (!short and !m.serialBegins(r)) return;
            } else if (m.pre) {
                if (!m.admits(q.prompt)) return;
            } else if (!m.admitsAs(q.prompt, .{ .start = q.pool_seq })) {
                m.claimStart(r, whole);
                return;
            }
            const sl = m.freeSlot() orelse return;
            m.slots[sl] = .{ .owner = r, .admitted = m.seq + 1 };
            m.seq += 1;
            // startPages: fair (START_NEED, serial) a long prompt's first chunk only (ask: beyond its slot's charge)
            var ask = whole;
            var fit = whole;
            if (m.fair and !short) {
                const first = streamPages(@min(chunkEndOf(q.prompt, 0, m.chunkCap(false, sl)) + SLACK + 256, CTX));
                ask = @min(whole, first -| m.needPages(sl));
                fit = @min(whole, first);
            }
            m.roomFor(sl, ask);
            if (m.startShort(sl, fit)) {
                m.slots[sl] = .{};
                m.start_waits += 1;
                if (!m.pre) m.claimStart(r, fit);
                return;
            }
            m.claimEnd(r);
            m.slots[sl].fill_at = 0;
            q.slot = sl;
            q.state = .active;
            q.last_progress = m.now;
            break :blk sl;
        };
        const s = &m.slots[i];
        const at = s.fill_at orelse return;
        if (m.fair and s.spilled) return; // its pages on the host tier: it waits
        const end = chunkEndOf(q.prompt, at, m.chunkCap(short, i));
        if (m.fair and !short and !m.headFits(r + 1, i, end)) {
            m.headClaim(r, i, end);
            return;
        }
        m.now += (end - at) * S / ROWS_A_SEC;
        s.fill_at = end;
        s.pos = end;
        q.last_progress = m.now;
        m.claimEnd(r);
        if (end >= q.prompt) {
            s.fill_at = null; // its first token comes with the next round
            if (m.fair and !short) m.serialDone(r);
        }
    }
    fn release(m: *Sim, r: usize) void {
        const q = &m.reqs[r];
        m.claimEnd(r);
        if (m.fair) m.serialDone(r);
        m.slots[q.slot.?] = .{};
        q.slot = null;
        q.state = .done;
        q.done_at = m.now;
    }
    /// A verify round: poolBetween, every running stream's tokens, releases, poolPressure.
    fn round(m: *Sim) void {
        m.poolBetween();
        m.now += DT;
        for (&m.slots) |*s| {
            const o = s.owner orelse continue;
            const q = &m.reqs[o];
            if (s.spilled or s.held or s.fill_at != null or q.paused) continue;
            const n = @min(TOKENS_A_ROUND, q.out - q.made);
            q.made += n;
            s.pos += n;
            q.served = m.vrounds + 1;
            q.last_progress = m.now;
            if (q.first_tok == null) q.first_tok = m.now;
            if (q.last_tok) |lt| q.max_gap = @max(q.max_gap, m.now - lt);
            q.last_tok = m.now;
        }
        for (&m.slots) |*s| if (s.owner) |o| if (m.reqs[o].made >= m.reqs[o].out) m.release(o);
        m.vrounds += 1;
        m.poolPressure(null);
    }
    fn anyRunning(m: *const Sim) bool {
        for (&m.slots) |*s| if (s.owner) |o| if (!s.spilled and !s.held and s.fill_at == null and !m.reqs[o].paused) return true;
        return false;
    }
    /// tickFn: nothing running or filling on the cards, something owned: poolBetween.
    fn tick(m: *Sim) void {
        var owned = false;
        for (&m.slots) |*s| if (s.owner) |o| {
            if (!s.spilled and !m.reqs[o].paused) return;
            owned = true;
        };
        if (owned) m.poolBetween();
    }
    /// rescueFn's host-tier branch (TF_FLASH_PROGRESS_S=30: no progress of its own for T, again every T).
    fn watch(m: *Sim) void {
        const T = 30 * S;
        for (&m.slots, 0..) |*s, i| {
            const o = s.owner orelse continue;
            const q = &m.reqs[o];
            if (!s.spilled or m.now - @max(q.last_progress, q.last_rescue) < T) continue;
            q.last_rescue = m.now;
            if (s.rescue_seq == 0) {
                m.rescues += 1;
                s.rescue_seq = m.rescues;
            }
            if (m.rescueFirst() != i) continue;
            const want = plan.returnMargin(m.cap, m.returnPages(i));
            var going: usize = 0;
            while (m.poolUsedFor(want, if (m.pre) .new else .first) -| going > m.cap) {
                const v = m.victim(i) orelse break;
                going += m.needPages(v);
                m.pauseForHost(v, false);
            }
        }
    }
    fn loop(m: *Sim) void {
        while (m.admitOne()) {}
        // fills, oldest admitted first (the lane host's order)
        var order: [NSLOTS * 4]usize = undefined;
        var n: usize = 0;
        for (m.reqs[0..m.nreq], 0..) |*r, k| if ((r.state == .admitted or (r.state == .active and r.slot != null and m.slots[r.slot.?].fill_at != null)) and n < order.len) {
            order[n] = k;
            n += 1;
        };
        std.mem.sort(usize, order[0..n], m, struct {
            fn lt(mm: *Sim, a: usize, b: usize) bool {
                return mm.reqs[a].seq < mm.reqs[b].seq;
            }
        }.lt);
        for (order[0..n]) |r| m.fillStep(r);
        if (m.anyRunning()) m.round() else {
            m.now += DT;
            m.tick();
        }
        m.mapper();
        if (m.watchdog) m.watch();
    }
};

const Run = struct { sim: Sim, long: usize };

const Opts = struct {
    pre: bool,
    watchdog: bool,
    fair: bool = false,
    backstop: bool = true,
    host: bool, // spill19k on the host tier (else spill23k sent as a prompt at 10 s)
    secs: u64,
    drain: u64,
    older: usize = 0, // decoders already on the host tier, paused before spill19k (slots 12..; the window's 13/14/15)
    bigdec_at: ?u64 = null, // a bigdec (19,000-token prompt, 2,048 out) sent at this time, beside the decoders
};

/// The clock at the sim's start: spill19k paused for the host tier then (older decoders up to `older` s before it).
const T0: u64 = 10 * S;

/// 15 decoder clients for `secs` s (each sends its next request when one ends) and one long case: `host` true:
/// spill19k already on the host tier (paused at T0, 156 pages), its 104 tokens left after; false: spill23k sent at
/// 10 s as a prompt. Then no new requests, and the loop runs until everything ends (or `drain` s more).
fn run(gpa: std.mem.Allocator, o: Opts) !Run {
    const reqs = try gpa.alloc(Req, MAXR);
    var m: Sim = .{ .pre = o.pre, .watchdog = o.watchdog, .fair = o.fair, .backstop = o.backstop, .reqs = reqs, .now = T0 };
    var dec: [15]usize = undefined;
    for (&dec) |*d| d.* = m.submit(22, 256, false);
    var long: usize = undefined;
    // older spills (fn-watchdog4d, the review: spill19k was not the oldest on the host tier in the window): decoder
    // clients 0.. already in slots 12.., 100 tokens out, paused for the host tier 1 s apart before spill19k
    for (0..o.older) |k| {
        const r = dec[k];
        m.qn -= 1;
        std.mem.copyForwards(usize, m.queue[0..m.qn], m.queue[1 .. m.qn + 1]);
        const q = &m.reqs[r];
        const sl = 12 + k;
        const at = T0 - (o.older - k) * S;
        q.state = .active;
        q.slot = sl;
        q.made = 100;
        q.first_tok = at;
        q.last_tok = at;
        q.paused = true;
        q.host_since = at;
        m.admitted_n += 1;
        q.seq = m.admitted_n;
        m.seq += 1;
        m.slots[sl] = .{ .owner = r, .pos = 122, .spilled = true, .st = .out, .spill_pages = streamPages(122 + SLACK), .spill_seq = m.seq, .spill_ns = at, .admitted = m.seq };
    }
    if (o.host) {
        long = m.submit(19343, 104, true);
        m.qn -= 1; // not queued: already in slot 15, its pass done and 4 tokens out, paused for the host tier at T0
        const q = &m.reqs[long];
        q.state = .active;
        q.slot = 15;
        q.made = 4;
        q.first_tok = T0;
        q.last_tok = T0;
        q.paused = true;
        q.host_since = T0;
        q.seq = 0;
        m.seq += 1;
        m.slots[15] = .{ .owner = long, .pos = 19347, .spilled = true, .st = .out, .spill_pages = streamPages(19347 + SLACK), .spill_seq = m.seq, .spill_ns = T0, .admitted = m.seq };
    }
    var sent_long = o.host;
    var sent_big = o.bigdec_at == null;
    const secs = o.secs;
    const drain = o.drain;
    while (m.now < T0 + (secs + drain) * S) {
        if (m.now < T0 + secs * S) {
            for (&dec) |*d| if (m.reqs[d.*].state == .done) {
                d.* = m.submit(22, 256, false);
            };
            if (!sent_long and m.now >= T0 + 10 * S) {
                long = m.submit(23185, 104, true);
                sent_long = true;
            }
            if (!sent_big and m.now >= T0 + o.bigdec_at.?) {
                m.big = m.submit(19000, 2048, false);
                sent_big = true;
            }
        } else {
            var all = true;
            for (m.reqs[0..m.nreq]) |*r| all = all and r.state == .done;
            if (all) break;
        }
        m.loop();
        if (m.nreq + 16 >= MAXR) return error.TooManyRequests;
    }
    return .{ .sim = m, .long = long };
}

fn secsOf(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

/// Seconds since the sim's start (T0).
fn rel(ns: ?u64) ?f64 {
    return if (ns) |t| secsOf(t -| T0) else null;
}

fn report(label: []const u8, r: *const Run) void {
    const m = &r.sim;
    const q = &m.reqs[r.long];
    var done: usize = 0;
    var gap: u64 = 0;
    for (m.reqs[0..m.nreq]) |*x| {
        done += @intFromBool(x.state == .done);
        gap = @max(gap, x.max_gap);
    }
    std.debug.print("{s}: long case done {?d:.1} s, first token {?d:.1} s, longest stint on the host tier {d:.1} s; {d} of {d} requests done; max gap {d:.2} s; spills {d}, resumes {d}, reserve holds {d}, start holds {d}, claims {d}, first backs {d}, landing waits {d}, room backs {d}, start waits {d}, rescues {d}\n", .{
        label,
        rel(q.done_at),
        rel(q.first_tok),
        secsOf(@max(q.longest_host, if (q.host_since) |h| m.now - h else 0)),
        done,
        m.nreq,
        secsOf(gap),
        m.spills,
        m.resumes,
        m.reserve_holds,
        m.start_holds,
        m.claims,
        m.first_backs,
        m.lands,
        m.room_backs,
        m.start_waits,
        m.rescues,
    });
}

/// The guarantee's bound for a stream on the host tier in the window's shape (fn-final: no wait bound): from the moment
/// it waits its return is reserved, so it comes back once the streams on the cards drain to fit it (they are never
/// spilled for it and no new pass takes its pages): these decoders stop at 256 tokens (~2 s here), a long pass beside
/// it runs its prompt (~5 s here) and its 104 tokens, then a resume. It holds because what stays on the cards ends: the
/// bound is the remaining output of what is on the cards, not a fixed time (the bigdec test below).
const host_bound: u64 = 15 * S;
/// The first-token bound for the 19K-23K cases (max(64 s, prefill x 1.5 + 10 s); prod's longdecode record: 64 s).
const first_bound: u64 = 64 * S;

fn allDone(m: *const Sim) !void {
    for (m.reqs[0..m.nreq]) |*x| try std.testing.expect(x.state == .done); // no deadlock: every request ended
}

/// After everything ended: nothing owned, nothing on the host tier, no claim, no serial waiter, no move in flight, and
/// the pool's count (every asker's) back to 0 (the model's part of the leak check: what the lanes count drains).
fn idle(m: *const Sim) !void {
    for (&m.slots) |*s| try std.testing.expect(s.owner == null and !s.spilled and !s.held and s.st == .none);
    try std.testing.expect(m.claim == null and m.job == null and m.waiters.count() == 0);
    try std.testing.expectEqual(@as(usize, 0), m.poolUsedFor(0, .new));
    try std.testing.expectEqual(@as(usize, 0), m.onCards());
}

const Arm = struct { fair: bool, wd: bool, backstop: bool };
const arms = [_]Arm{
    .{ .fair = false, .wd = false, .backstop = true },
    .{ .fair = false, .wd = true, .backstop = true },
    .{ .fair = false, .wd = false, .backstop = false },
    .{ .fair = true, .wd = false, .backstop = true },
    .{ .fair = true, .wd = true, .backstop = true },
    .{ .fair = true, .wd = false, .backstop = false },
};
fn armName(buf: []u8, what: []const u8, a: Arm) []const u8 {
    return std.fmt.bufPrint(buf, "{s}, fair {s}, watchdog {s}, backstops {s}", .{ what, if (a.fair) "ON" else "off", if (a.wd) "on" else "off", if (a.backstop) "on" else "OFF" }) catch what;
}

test "sustained admissions: spill19k on the host tier comes back within the bound and completes; fair ON and off, the watchdog OFF and ON, the backstops on and OFF; fn-watchdog4b's loop (watchdog off) starves it past the gap bound" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    for (arms) |a| {
        var r = try run(gpa, .{ .pre = false, .watchdog = a.wd, .fair = a.fair, .backstop = a.backstop, .host = true, .secs = 600, .drain = 120 });
        defer gpa.free(r.sim.reqs);
        var nb: [96]u8 = undefined;
        report(armName(&nb, "spill19k", a), &r);
        const q = &r.sim.reqs[r.long];
        try std.testing.expect(q.done_at != null);
        try std.testing.expect(q.longest_host <= host_bound);
        try std.testing.expect(q.done_at.? - T0 <= 2 * host_bound);
        try std.testing.expect(r.sim.first_backs > 0); // its return came back as the pool's first waiter
        try allDone(&r.sim);
        try idle(&r.sim);
    }
    // the negative control: the pre-fix loop with the watchdog off keeps it on the host tier for the whole 600 s of
    // admissions (the window: 310 s with no progress, then the client cut it)
    var r = try run(gpa, .{ .pre = true, .watchdog = false, .host = true, .secs = 600, .drain = 0 });
    defer gpa.free(r.sim.reqs);
    report("pre-fix (21e26f66690d), watchdog off", &r);
    const q = &r.sim.reqs[r.long];
    try std.testing.expect(q.done_at == null);
    try std.testing.expect(r.sim.now - q.host_since.? > 310 * S);
}

test "sustained admissions: spill23k sent as a prompt begins within the first-token bound and completes; fair ON and off, the watchdog OFF and ON, the backstops on and OFF; fn-watchdog4b's loop (watchdog off) never begins it" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    for (arms) |a| {
        var r = try run(gpa, .{ .pre = false, .watchdog = a.wd, .fair = a.fair, .backstop = a.backstop, .host = false, .secs = 600, .drain = 120 });
        defer gpa.free(r.sim.reqs);
        var nb: [96]u8 = undefined;
        report(armName(&nb, "spill23k", a), &r);
        const q = &r.sim.reqs[r.long];
        try std.testing.expect(q.first_tok != null and q.first_tok.? - q.sent <= first_bound);
        try std.testing.expect(q.done_at != null and q.done_at.? - q.sent <= first_bound + host_bound);
        try std.testing.expect(r.sim.spills > 0); // the tight pool's state was reached (>= 1 spill)
        // every decoder that went to the host tier came back (its stint bounded by what stayed on the cards)
        for (r.sim.reqs[0..r.sim.nreq]) |*x| try std.testing.expect(x.longest_host <= first_bound);
        if (!a.backstop and !a.fair) try std.testing.expect(r.sim.claims > 0); // the refused start claimed its pages
        try allDone(&r.sim);
        try idle(&r.sim);
    }
    // the negative control (fn-watchdog4d: asserted, not only printed): the pre-fix loop never begins its pass in the
    // 590 s it is queued beside the decoders (the window: first None, the client cut it at 389 s)
    var r = try run(gpa, .{ .pre = true, .watchdog = false, .host = false, .secs = 600, .drain = 0 });
    defer gpa.free(r.sim.reqs);
    report("spill23k pre-fix (21e26f66690d), watchdog off", &r);
    const q = &r.sim.reqs[r.long];
    try std.testing.expect(q.first_tok == null and q.done_at == null);
    try std.testing.expect(r.sim.start_waits > 0);
    try std.testing.expect(r.sim.now - q.sent > 310 * S);
}

test "a pool that never fills: the fix paths never act (no spill, reservation hold, claim, landing wait or take-back), fair off and ON, and the fixed and pre-fix loops run the same events (the lanes' own bits are the window's cand arm's to show)" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    var outs: [3]Run = undefined;
    for ([_]struct { pre: bool, fair: bool }{ .{ .pre = true, .fair = false }, .{ .pre = false, .fair = false }, .{ .pre = false, .fair = true } }, 0..) |c, k| {
        const reqs = try gpa.alloc(Req, MAXR);
        var m: Sim = .{ .pre = c.pre, .watchdog = false, .fair = c.fair, .reqs = reqs, .cap = 4000 };
        var dec: [15]usize = undefined;
        for (&dec) |*d| d.* = m.submit(22, 256, false);
        const long = m.submit(19343, 104, true);
        while (m.now < 120 * S) {
            for (&dec) |*d| if (m.reqs[d.*].state == .done and m.now < 100 * S) {
                d.* = m.submit(22, 256, false);
            };
            m.loop();
        }
        outs[k] = .{ .sim = m, .long = long };
    }
    defer for (&outs) |*o| gpa.free(o.sim.reqs);
    const a = &outs[0].sim;
    const b = &outs[1].sim;
    for (&outs) |*o| {
        const m = &o.sim;
        try std.testing.expect(m.spills == 0 and m.reserve_holds == 0 and m.start_holds == 0 and m.claims == 0 and m.lands == 0 and m.room_backs == 0);
        try allDone(m);
        try idle(m);
    }
    try std.testing.expectEqual(a.nreq, b.nreq);
    try std.testing.expectEqual(a.now, b.now);
    for (a.reqs[0..a.nreq], b.reqs[0..b.nreq]) |*x, *y| {
        try std.testing.expectEqual(x.done_at, y.done_at);
        try std.testing.expectEqual(x.first_tok, y.first_tok);
    }
}

/// bigdec's time on the engine in the model: its 19,000-row prompt pass and its 2,048 tokens at the model's rate.
const big_pass: u64 = 19000 * S / ROWS_A_SEC;
const big_decode: u64 = (2048 + TOKENS_A_ROUND - 1) / TOKENS_A_ROUND * DT;

test "the bound is progress, not a fixed time: beside a bigdec that cannot share the cards with it, spill19k comes back within bigdec's pass and output + a resume; fair ON and off, the watchdog OFF and ON, the backstops on and OFF; nothing deadlocks" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    for (arms) |a| {
        // bigdec sent 35 s after spill19k's pause, after spill19k came back: 156 + 156 pages > 230, so the two never fit
        // together; whichever is on the host tier waits for the other's output
        var r = try run(gpa, .{ .pre = false, .watchdog = a.wd, .fair = a.fair, .backstop = a.backstop, .host = true, .secs = 300, .drain = 120, .bigdec_at = 35 * S });
        defer gpa.free(r.sim.reqs);
        var nb: [96]u8 = undefined;
        report(armName(&nb, "bigdec", a), &r);
        const q = &r.sim.reqs[r.long];
        const bq = &r.sim.reqs[r.sim.big.?];
        std.debug.print("    bigdec: sent {?d:.1} s, first token {?d:.1} s, done {?d:.1} s; the bound {d:.1} s (pass {d:.1} + output {d:.1} + 5)\n", .{ rel(bq.sent), rel(bq.first_tok), rel(bq.done_at), secsOf(big_pass + big_decode + 5 * S), secsOf(big_pass), secsOf(big_decode) });
        try std.testing.expect(bq.done_at != null and q.done_at != null);
        try std.testing.expect(q.longest_host <= big_pass + big_decode + 5 * S);
        try allDone(&r.sim);
        try idle(&r.sim);
    }
}

test "older spills first: three decoders paused before spill19k come back first and it still comes back within the bound; fair ON and off, the watchdog OFF and ON, the backstops on and OFF" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    for (arms) |a| {
        var r = try run(gpa, .{ .pre = false, .watchdog = a.wd, .fair = a.fair, .backstop = a.backstop, .host = true, .secs = 600, .drain = 120, .older = 3 });
        defer gpa.free(r.sim.reqs);
        var nb: [96]u8 = undefined;
        report(armName(&nb, "older spills", a), &r);
        const q = &r.sim.reqs[r.long];
        try std.testing.expect(q.done_at != null);
        try std.testing.expect(q.longest_host <= host_bound);
        try std.testing.expect(q.done_at.? - T0 <= 2 * host_bound);
        try allDone(&r.sim);
        try idle(&r.sim);
    }
}

test "a return lands while only prompt passes run (roomFor's take-back with the watchdog OFF): the next pass to begin takes it back, and everything ends" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    for ([_]bool{ false, true }) |pre| {
        const reqs = try gpa.alloc(Req, MAXR);
        defer gpa.free(reqs);
        var m: Sim = .{ .pre = pre, .watchdog = false, .reqs = reqs };
        // slot 7: a decoder on its way back from the host tier (the mapper's resume running, 50 ms left), as in the
        // window's line 455 (`kv pool: slot 7 resumed, 52 pages a card` while slot 0's prompt pass ran)
        const d = m.submit(22, 256, false);
        m.qn -= 1;
        m.admitted_n += 1;
        m.reqs[d] = .{ .prompt = 22, .out = 256, .sent = 0, .made = 100, .slot = 7, .state = .active, .paused = true, .first_tok = 0, .host_since = 0, .seq = m.admitted_n };
        m.seq += 1;
        m.slots[7] = .{ .owner = d, .pos = 122, .spilled = true, .st = .in_working, .spill_pages = streamPages(122 + SLACK), .spill_seq = m.seq, .admitted = m.seq };
        m.job = .{ .slot = 7, .done = 50 * std.time.ns_per_ms, .out = false };
        // two prompts, nothing decoding: a 10K-token pass (104 pages) and a 22-token one beside it
        _ = m.submit(10000, 16, false);
        _ = m.submit(22, 16, false);
        while (m.now < 60 * S) {
            var all = true;
            for (m.reqs[0..m.nreq]) |*x| all = all and x.state == .done;
            if (all) break;
            m.loop();
        }
        std.debug.print("return beside prompt passes, {s}: returns taken back by roomFor {d}, landing waits {d}, {d} requests, at {d:.1} s\n", .{ if (pre) "pre-fix (21e26f66690d)" else "fixed", m.room_backs, m.lands, m.nreq, secsOf(m.now) });
        try allDone(&m);
        // the fixed loop's take-back ran (pool_room_back's site); the pre-fix loop has none (the counter's control)
        if (pre) try std.testing.expectEqual(@as(u64, 0), m.room_backs) else try std.testing.expect(m.room_backs > 0);
    }
}

/// A hand-built state for the page-budget rule: `held` pages on the cards in slot 0 (a decoder), and a stream of
/// `out_pages` on the host tier in slot 1 (the pool's first waiter), 230 pages.
fn reserveState(reqs: []Req, held_tokens: usize, out_tokens: usize) Sim {
    var m: Sim = .{ .pre = false, .watchdog = false, .reqs = reqs, .now = 10 * S };
    const a = m.submit(22, 256, false);
    const b = m.submit(19343, 104, true);
    m.qn = 0;
    m.seq = 2;
    m.reqs[a].state = .active;
    m.reqs[a].slot = 0;
    m.reqs[b].state = .active;
    m.reqs[b].slot = 1;
    m.reqs[b].paused = true;
    m.slots[0] = .{ .owner = a, .pos = held_tokens, .admitted = 1 };
    m.slots[1] = .{ .owner = b, .pos = out_tokens, .spilled = true, .st = .out, .spill_pages = streamPages(out_tokens + SLACK), .spill_seq = 2, .admitted = 2 };
    return m;
}

test "page-budget admission (D1): with a return reserved, a short request is admitted when it fits in what is free beside the reservation and its margin, held when it does not; nothing is spilled for it and no clock decides" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    const reqs = try gpa.alloc(Req, MAXR);
    defer gpa.free(reqs);
    // a small return (a 122-token decoder on the host tier: 52 pages, margin 64) beside one decoder (52): 52 + 52 + 64
    // = 168 of 230: a 22-token request (52 pages) fits beside the reservation (220 <= 230), and is admitted at once
    var m = reserveState(reqs, 122, 122);
    try std.testing.expect(m.firstWaiter() != null and m.firstWaiter().?.slot.? == 1);
    try std.testing.expect(m.admits(22));
    try std.testing.expectEqual(@as(u64, 0), m.reserve_holds);
    // spill19k's return (156 pages, margin 64 = 220) beside one decoder (52): a 22-token request is held, not admitted
    // by spilling the decoder (fn-watchdog4c's spill rule would have), and the reservation's clock never matters
    m = reserveState(reqs, 122, 19347);
    try std.testing.expect(!m.admits(22));
    try std.testing.expectEqual(@as(u64, 1), m.reserve_holds);
    m.now += 3600 * S; // an hour later: still held by pages, not released by time
    try std.testing.expect(!m.admits(22));
    // the return itself measures beside its own pages (no double margin): it comes back once the decoder ends
    try std.testing.expect(m.poolShortFor(plan.returnMargin(m.cap, m.returnPages(1)), .first)); // 52 + 156 + 64 > 230
    m.slots[0] = .{};
    m.reqs[0].state = .done;
    try std.testing.expect(!m.poolShortFor(plan.returnMargin(m.cap, m.returnPages(1)), .first));
    // a pass first seen before the return was paused is not held by it (its own victims never block it)
    m = reserveState(reqs, 122, 19347);
    m.slots[1].spill_seq = 9;
    try std.testing.expect(!m.reservesFor(.{ .start = 5 }));
    try std.testing.expect(m.reservesFor(.{ .start = 10 }));
    try std.testing.expect(m.reservesFor(.new));
    try std.testing.expect(!m.reservesFor(.cards)); // growth never spills for it
}

test "fn-final (review, Nov 29): the serial head's chunk leaves the first waiting return's margin free: a decoder on the host tier comes back before the prefill ends; a return spilled for the head itself never holds it" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    const reqs = try gpa.alloc(Req, MAXR);
    defer gpa.free(reqs);
    // 230 pages: a decoder at 122 tokens in slot 0 (52 pages), a 122-token decoder on the host tier in slot 1 (52 pages,
    // margin 64; spill_seq 2), the serial head (a 19,343-token prompt, first seen at pool_seq 5) filling in slot 2 at row
    // 1,024, level 2 (the 230-page pool's floor never fits: pool_head_nofloor). Its chunk to 2,048 maps toward 78 pages:
    // 78 + 52 + 52 = 182 fits the pool, but 182 + 64 = 246 does not leave the return its margin
    var m = reserveState(reqs, 122, 122);
    m.fair = true;
    const c = m.submit(19343, 16, true);
    m.qn = 0;
    m.reqs[c].state = .active;
    m.reqs[c].slot = 2;
    m.reqs[c].pool_seq = 5;
    m.slots[2] = .{ .owner = c, .pos = 1024, .fill_at = 1024, .admitted = 3 };
    m.head = .{ .key = c + 1, .level = 2 };
    try std.testing.expectEqual(@as(usize, 1), m.firstWaiter().?.slot.?);
    try std.testing.expectEqual(@as(usize, 64), m.headMargin(c, 2));
    try std.testing.expect(!m.headFits(c + 1, 2, 2048)); // held: the chunk would take the return's margin
    try std.testing.expectEqual(@as(u64, 1), m.head_margins);
    // the return fits now beside the head's rows so far (52 + 52 + 52 + 64 = 220): it comes back first
    try std.testing.expect(!m.poolShortFor(plan.returnMargin(m.cap, m.returnPages(1)), .first));
    // without the margin (fair2 as it was) the chunk would run: 182 <= 230, then the return (52 + 78 + 52 + 64 = 246)
    // could not come back until the prefill ended
    var buf: [NSLOTS]fairp.Slot = undefined;
    try std.testing.expect(m.fairView(&buf).serialFitsAt(2, 2048, fairp.SHORT_FLOOR, 2));
    // a return spilled for the head (after it was first seen) never holds it: no margin, the chunk runs
    m.slots[1].spill_seq = 9;
    try std.testing.expectEqual(@as(usize, 0), m.headMargin(c, 2));
    try std.testing.expect(m.headFits(c + 1, 2, 2048));
    // nothing on the host tier: no margin
    m.slots[1].spill_seq = 2;
    m.slots[1] = .{};
    try std.testing.expectEqual(@as(usize, 0), m.headMargin(c, 2));
    try std.testing.expect(m.headFits(c + 1, 2, 2048));
}

test "page-budget admission (D1), end to end: sustained short requests beside a reserved return: they keep being admitted while they fit, are held while they do not, the return comes back, and nothing deadlocks; fair ON and off, the watchdog OFF and ON" {
    const gpa = std.testing.allocator;
    const saved = servedPool();
    defer saved.restore();
    for (arms) |a| {
        if (!a.backstop) continue;
        var r = try run(gpa, .{ .pre = false, .watchdog = a.wd, .fair = a.fair, .host = true, .secs = 120, .drain = 60 });
        defer gpa.free(r.sim.reqs);
        var nb: [96]u8 = undefined;
        report(armName(&nb, "reserve e2e", a), &r);
        try std.testing.expect(r.sim.reserve_holds > 0); // some were held for the reservation
        var done_while: usize = 0; // decoders that finished while spill19k was on the cards or done: admitted beside it
        for (r.sim.reqs[0..r.sim.nreq]) |*x| done_while += @intFromBool(!x.long and x.done_at != null);
        try std.testing.expect(done_while > 15);
        try allDone(&r.sim);
        try idle(&r.sim);
    }
}

test "the model prices pages as the pool does (fair.View's numbers are this model's)" {
    const saved = servedPool();
    defer saved.restore();
    try std.testing.expectEqual(SLACK, kvp.slack());
    for ([_]usize{ 1, 22, 535, 4096, 4097, 19347, 23185, 27560, 262144 }) |n| try std.testing.expectEqual(streamPages(n), kvp.streamPages(LAYERS, n));
}

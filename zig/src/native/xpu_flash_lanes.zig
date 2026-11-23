//! Qwen3.8-Flash-Next on the lane host: native/xpu_lanes.zig over the Flash runner (xpu_flash), its MTP head drafting
//! into verify windows when loaded (notes/flash-mtp-design.md).
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const xq = @import("xpu_flash");
const snap_host = @import("xpu_qwen27").snap_host; // the host tier's bookkeeping, shared with the 27B
const be = lanes.backend;
const Drafter = xq.drafter.Drafter;
const Allocator = std.mem.Allocator;

const ring = 64;
const TAP_ROW = 5 * xq.D * 2; // bf16 [5 D]

/// A kept prompt state (prompt cache): the slot's states after `at` tokens and its DFlash2 context. `id` names it in
/// the host tier's ledger and `key` is the hash of the prompt prefix it stands after, so a demoted state is found again
/// by the exact prefix (never another prompt's rows).
pub const Kept = struct { snap: xq.Runner.Snap, ctx: ?*anyopaque = null, range: [2]u32 = .{ 0, 0 }, id: u32 = 0, key: u64 = 0 };

/// The shared round width from which the head drafts nothing (TF_FLASH_PLAIN_STREAMS, 0: never; default 3).
fn plainStreams() u32 {
    const v = std.c.getenv("TF_FLASH_PLAIN_STREAMS") orelse return 3;
    return std.fmt.parseInt(u32, std.mem.span(v), 10) catch 3;
}

pub const Lanes = struct {
    gpa: Allocator,
    runner: *xq.Runner,
    drafter: ?*Drafter,
    pick: *const fn (ctx: *anyopaque, row: []const f32, position: u64, s: api.Sampling) anyerror!u32,
    pick_ctx: *anyopaque,
    slots: u32,
    block: u32 = 8,
    nodes: u32 = 15,
    owners: [xq.MAX_SLOTS]?*lanes.Stream = @splat(null),
    first_logits: [xq.MAX_SLOTS]?[]f32 = @splat(null), // a sampled or structured stream's prompt-row logits, for `first`
    mask_rows: [16]u32 = undefined, // a verify's greedy structured rows (argmaxMasked on the device)
    mask_bits: ?[]u32 = null, // and their grammar bits, gathered
    masked_vals: ?[]f64 = null, // a structured sampled row's allowed candidates
    masked_ids: ?[]u64 = null,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    ids: [16]u32 = undefined, // the last verify's rows, window after window
    widths: [16]u32 = undefined, // and each window's rows
    count: usize = 0,
    wslots: [16]u32 = undefined, // and each window's slot
    wfirst: [16]u32 = undefined, // and its first row
    tapped: usize = 0, // the last verify's windows whose taps acts.taps still holds (features)
    tail: ?Tail = null, // the prompt chunk whose taps acts.taps still holds (features)
    sink: ?struct { s: *lanes.Stream, take: be.FeatureSink } = null, // a drafting prompt pass hands chunks here
    direct: bool = false, // the lone driver's prompt pass: taps straight into the slot's drafter context
    wrap: ?*lanes.drafted.Drafted = null, // the drafter in front of this backend for lane rounds
    prompt_skip: u32 = 0, // a prefill's first rows the drafter never reads (further than WIN from the prompt's end)
    costs: [16]lanes.config.Cost = undefined, // a window's ms by rows (verify and keep), timed by measure()
    /// --prompt-cache-host-gib: the pinned-host-RAM tier's bookkeeping. 0: off, an evicted state is freed as before.
    ledger: snap_host.Ledger = .init(0),
    host_kept: [snap_host.MAX_ENTRIES]?*Kept = @splat(null), // the states it holds (the ledger owns their ids)
    next_kept: u32 = 0,
    closing: bool = false, // the lane host is closing: offer() frees instead of demoting
    timed: usize = 0,
    head_ms: f64 = 1.5, // one chained MTP head pass (timed by measure())
    // TF_FLASH_TIMING: a shared round's time inside verify and between verifies (the lane core, keep, draft), by rows
    tv: [17]f64 = @splat(0),
    tg: [17]f64 = @splat(0),
    tn: [17]u64 = @splat(0),
    tlast: f64 = 0,
    trounds: u64 = 0,

    pub const max_slots = xq.MAX_SLOTS;
    pub const tap_row = TAP_ROW;
    pub const draft_step_ms = 0.6; // a DFlash2 draft pass's ms, as the round loop prices it
    pub const tap_layers = blk: {
        var t: [xq.TAP_LAYERS.len]u32 = undefined;
        for (xq.TAP_LAYERS, &t) |l, *x| x.* = l;
        break :blk t;
    };
    /// Rows [start, start + rows) of a prompt pass in `slot`, their taps in acts.taps.
    pub const Tail = struct { slot: u32, start: u64, rows: u32 };

    fn self(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn backend(b: *Lanes) be.Backend {
        return .{ .ptr = b, .vtable = &.{ .prefill = prefillFn, .prefill_features = prefillFeaturesFn, .features = featuresFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn } };
    }

    /// What the round loop reads: chains of up to 16 rows, all streams' windows in one shared forward, DFlash2 drafts
    pub fn facts(b: *const Lanes) lanes.Model {
        const head = b.drafter != null;
        // the MTP head: verify windows of up to MTP_DRAFTS + 1 rows, each row's bits a one-row step's (gate A,
        // Q4_WIN_GATE), a shared forward of at most 8 rows; drafts stop at 3 streams (2026-11-23, 4 x 64K: 104.8
        // tok/s drafted vs 121.4 plain, rows cost near-linearly); without it one row a stream a round, no copy drafts
        if (b.runner.hasHead()) return .{ .exact_width = xq.MTP_DRAFTS + 1, .copy_drafts = false, .plain_share = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = xq.MTP_DRAFTS, .mtp_step_ms = b.head_ms, .draft_streams = true, .plain_streams = plainStreams(), .window_costs = b.costs[0..b.timed], .hidden_rows = true, .streams_exact = true, .batch_rows = xq.MAX_SLOTS, .max_streams = b.slots, .lone_copies = false };
        return .{ .exact_width = 1, .copy_drafts = false, .plain_share = true, .mtp = head, .speculate = head, .speculate_early = false, .drafts = if (head) b.block - 1 else 0, .mtp_step_ms = if (head) draft_step_ms else 0, .draft_streams = head, .window_costs = b.costs[0..b.timed], .hidden_rows = true, .streams_exact = true, .batch_rows = 16, .max_streams = b.slots, .lone_copies = false };
    }

    /// Each window width's cost on a scratch context in the last slot, for the round loop's depth rule
    pub fn measure(b: *Lanes) !void {
        const r = b.runner;
        const slot = b.slots - 1;
        try r.poolEnsure(slot, 1024); // 128 prompt rows and windows of up to 16: well inside
        defer r.poolRelease(slot);
        try r.select(slot);
        try r.reset();
        var ids: [128]u32 = undefined;
        for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % xq.VOCAB);
        try r.prompt(&ids, false);
        const one = [_]u32{0};
        const time = struct {
            fn f(rr: *xq.Runner, sl: u32, row: []const u32, k: []const u32) !f64 {
                const t0 = xq.now();
                try rr.verifyMulti(&.{.{ .slot = sl, .ids = row }});
                try rr.keepPaths(&.{k});
                try rr.d.sync();
                return xq.now() - t0;
            }
        }.f;
        const widest: usize = if (r.hasHead()) xq.MAX_SLOTS else b.costs.len;
        for (0..3) |_| _ = try time(r, slot, ids[0..widest], &one); // the widest first, while the clocks ramp up
        for (b.costs[0..widest], 1..) |*c, w| {
            var best: f64 = 1e9;
            for (0..3) |_| best = @min(best, try time(r, slot, ids[0..w], &one));
            c.* = .{ .width = @intCast(w), .ms = best * 1e3 };
        }
        b.timed = widest;
        if (r.hasHead()) {
            // a chained head pass: the prompt's last row drafted one deep, its best of three
            var best: f64 = 1e9;
            for (0..3) |_| {
                const t0 = xq.now();
                try r.drafts(&.{.{ .slot = slot, .kept = null, .follow = &.{}, .first = 0, .start = 0, .depth = 1 }});
                best = @min(best, xq.now() - t0);
            }
            b.head_ms = best * 1e3;
        }
        b.tapped = 0;
        b.tail = null;
        try r.reset();
    }

    /// Every forward's taps reach the drafter context of the slot it ran (with a drafter attached).
    pub fn initDrafts(b: *Lanes) void {
        b.runner.on_taps = .{ .ctx = b, .f = onTaps };
    }

    fn onTaps(ctx: *anyopaque, taps: *anyopaque, n: u32) anyerror!void {
        const b = self(ctx);
        if (b.sink) |k| { // a prompt chunk, its first row at the runner's position (prompt() moves it after)
            b.tail = .{ .slot = b.runner.slot, .start = b.runner.pos, .rows = n };
            return k.take.take(k.take.ptr, k.s, rowsAt(taps, 0, n), b.runner.pos);
        }
        if (!b.direct) return;
        const d = b.drafter.?;
        try d.use(b.runner.slot);
        const k = @min(n, b.prompt_skip);
        b.prompt_skip -= k;
        d.skip(k);
        if (k < n) try d.addTaps(xq.off(taps, @as(usize, k) * TAP_ROW), n - k);
    }

    /// `n` tapped rows from row `row` of `taps`, as a drafter reads them.
    fn rowsAt(taps: *anyopaque, row: u64, n: u32) be.Features {
        return .{ .buffer = @intFromPtr(taps), .offset = row * TAP_ROW, .rows = n, .row_bytes = TAP_ROW, .space = .device, .dtype = .bf16 };
    }

    /// A stream's rows in acts.taps: the last verify's window (a drafter absorbs its kept rows), else its prompt chunk.
    fn featuresFn(ptr: *anyopaque, s: *lanes.Stream, _: []const u32, start: u64, count: u32) anyerror!be.Features {
        const b = self(ptr);
        const slot = b.slotOf(s) orelse return error.UnknownStream;
        if (std.mem.indexOfScalar(u32, b.wslots[0..b.tapped], slot)) |i| {
            if (count > b.widths[i]) return error.FeaturesGone;
            return rowsAt(b.runner.acts.taps, b.wfirst[i], count);
        }
        const t = b.tail orelse return error.FeaturesGone;
        if (t.slot != slot or start < t.start or start + count > t.start + t.rows) return error.FeaturesGone;
        return rowsAt(b.runner.acts.taps, start - t.start, count);
    }

    /// The prompt chunk in acts.taps if `slot` ran it last (the drafter takes the prompt's last row with its chunk).
    pub fn promptTail(b: *const Lanes, slot: u32) ?Tail {
        const t = b.tail orelse return null;
        return if (t.slot == slot) t else null;
    }

    /// Keeps the root path `paths[i]` of the last verify's window i.
    fn keepRows(b: *Lanes, paths: []const []const u32) !void {
        try b.runner.keepPaths(paths);
    }

    /// A verify whose rows all stayed: the core calls keep only to drop rows, so the next call keeps them all first.
    fn settle(b: *Lanes) !void {
        if (b.count == 0) return;
        const n = b.count;
        b.count = 0;
        const all = [16]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        var paths: [16][]const u32 = undefined;
        for (paths[0..n], b.widths[0..n]) |*p, w| p.* = all[0..w];
        try b.keepRows(paths[0..n]);
    }

    pub fn slotOf(b: *const Lanes, s: *const lanes.Stream) ?u32 {
        for (b.owners[0..b.slots], 0..) |o, i| if (o == s) return @intCast(i);
        return null;
    }

    fn push(b: *Lanes, token: u32) u64 {
        b.drawn[b.next % ring] = token;
        b.next += 1;
        return b.next - 1;
    }

    fn value(b: *const Lanes, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| if (h < b.next and b.next - h <= ring) b.drawn[h % ring] else error.NoSuchToken,
        };
    }

    /// `slot`'s next greedy token (the runner keeps it per slot).
    fn lastOf(b: *const Lanes, slot: u32) u32 {
        const r = b.runner;
        return if (r.slot == slot) r.last else r.seqs[slot].last;
    }

    /// A stream's prompt into its slot (a free one, slot 0 last); its last row's logits are kept when it samples.
    fn prefillSlot(b: *Lanes, s: *lanes.Stream, slot: u32) !void {
        const ids = s.prompt();
        if (ids.len == 0 or ids.len + s.max_new + 17 > b.runner.context) return error.PromptTooLong;
        const r = b.runner;
        // the pages the ledger promised this request (the same reserveTokens), mapped before any restore or pass
        try r.poolEnsure(slot, xq.pool.reserveTokens(ids.len, s.max_new, b.runner.context));
        try r.select(slot);
        try r.reset();
        b.tapped = 0;
        b.tail = null;
        if (b.drafter) |d| {
            try d.use(slot);
            d.reset();
            r.taps_on = true;
            b.prompt_skip = @intCast(ids.len -| xq.drafter.WIN);
        }
        defer {
            r.taps_on = false;
            b.prompt_skip = 0;
        }
        s.cached = 0;
        var at: usize = 0;
        if (s.reuse.saved) |saved| { // a kept state of this prompt's prefix: the pass starts there
            const k: *const Kept = @ptrCast(@alignCast(saved));
            if (k.snap.at < ids.len) {
                if (b.restoreKept(slot, k)) {
                    at = k.snap.at;
                    s.cached = k.snap.at;
                } else |_| {
                    s.reuse_failed = true;
                    try r.select(slot);
                    try r.reset();
                    if (b.drafter) |d| {
                        try d.use(slot);
                        d.reset();
                    }
                }
            } else s.reuse_failed = true;
        } else if (b.hostTake(slot, ids)) |at_host| { // no VRAM state: a demoted one, promoted back
            at = at_host;
            s.cached = at_host;
        }
        if (b.drafter != null) b.prompt_skip = @intCast((ids.len -| xq.drafter.WIN) -| at);
        // chunks cut where the request's chunks and the cache's marks are, as a fresh pass cuts them
        while (at < ids.len) {
            if (s.isCancelled()) return error.Cancelled;
            var end = xq.chunkEnd(at, ids.len);
            for (s.chunks) |cut| if (cut > at and cut < end) {
                end = cut;
            };
            for (s.reuse.marks) |mark| if (mark > at and mark < end) {
                end = mark;
            };
            try r.prompt(ids[at..end], end == ids.len);
            at = end;
            if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(at)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(at));
        }
        if (s.sampling != null or s.grammar != null) {
            const row = try r.logits();
            const keep = b.first_logits[slot] orelse try b.gpa.alloc(f32, row.len);
            @memcpy(keep, row);
            b.first_logits[slot] = keep;
        }
    }

    /// The bytes keepSave takes at `at` tokens.
    pub fn keepBytes(b: *const Lanes, at: u32) u64 {
        return b.runner.snapBytes(at) + if (b.drafter != null) Drafter.ctxBytes() else 0;
    }

    /// `s`'s slot standing at `at` prompt tokens, copied (its DFlash2 context too).
    pub fn keepSave(b: *Lanes, s: *const lanes.Stream, at: u32) !*Kept {
        const slot = b.slotOf(s) orelse return error.UnknownStream;
        const k = try b.gpa.create(Kept);
        errdefer b.gpa.destroy(k);
        k.* = .{ .snap = try b.runner.saveSlot(slot, at) };
        errdefer b.runner.dropSnap(k.snap);
        k.id = b.next_kept;
        b.next_kept +%= 1;
        k.key = snap_host.prefixHash(s.prompt(), at);
        b.ledger.add(k.id, k.key, at, b.keptBytes(k)) catch {}; // full: the state stays VRAM-only, freed on drop
        if (b.drafter) |d| {
            const buf = try b.runner.d.alloc_(Drafter.ctxBytes());
            errdefer xq.freeAfterQueue(&b.runner.d, buf); // saveCtx's copies may be queued
            k.range = try d.saveCtx(slot, buf);
            k.ctx = buf;
        }
        return k;
    }

    /// An evicted kept state: demoted to the host tier when --prompt-cache-host-gib leaves room (the tier owns it
    /// then), else freed. A refusal drops it: the store's LRU already chose what goes.
    pub fn keepDrop(b: *Lanes, k: *Kept) void {
        if (b.hostOffer(k)) return;
        b.keepFree(k);
    }

    fn keepFree(b: *Lanes, k: *Kept) void {
        b.runner.dropSnap(k.snap);
        if (k.ctx) |x| xq.freeAfterQueue(&b.runner.d, x);
        b.gpa.destroy(k);
    }

    /// The bytes a kept state takes on every rank together: the prompt cache's charge for it.
    fn keptBytes(b: *Lanes, k: *const Kept) u64 {
        const ctx: u64 = if (b.drafter != null) Drafter.ctxBytes() * b.runner.tp else 0;
        return b.runner.snapTotalBytes(k.snap.at) + ctx;
    }

    /// VRAM -> pinned host, if the host budget takes it. False: the caller frees the state.
    fn hostOffer(b: *Lanes, k: *Kept) bool {
        if (b.closing or !b.ledger.enabled()) return false;
        switch (b.ledger.demote(k.id)) {
            .demoted, .demoted_after_dropping => {},
            else => {
                b.ledger.remove(k.id);
                return false;
            },
        }
        b.runner.demoteSnap(&k.snap) catch {
            b.ledger.remove(k.id); // the copies failed: the bytes are still the device's, free them
            return false;
        };
        b.host_kept[k.id % snap_host.MAX_ENTRIES] = k;
        return true;
    }

    /// A host-tier state standing after a prefix of `ids`, promoted and restored into `slot`: the prefill goes on from
    /// its `at`. Null: no host state matches (or the promotion failed and the caller prefills from 0).
    fn hostTake(b: *Lanes, slot: u32, ids: []const u32) ?u32 {
        if (b.closing or !b.ledger.enabled()) return null;
        var marks: [snap_host.MAX_ENTRIES]u32 = undefined;
        var n: usize = 0;
        for (b.ledger.entries[0..b.ledger.len]) |e| {
            if (!e.host or e.at == 0 or e.at > ids.len) continue;
            marks[n] = e.at;
            n += 1;
        }
        std.mem.sort(u32, marks[0..n], {}, std.sort.asc(u32));
        // one pass over the ids: the hash after each candidate depth, deepest last
        var h = std.hash.Wyhash.init(0);
        var done: u32 = 0;
        for (marks[0..n]) |m| {
            h.update(std.mem.sliceAsBytes(ids[done..m]));
            done = m;
            var probe = h;
            probe.update(std.mem.asBytes(&m));
            const e = b.ledger.findHost(probe.final()) orelse continue;
            const k = b.host_kept[e.id % snap_host.MAX_ENTRIES] orelse continue;
            if (k.id != e.id) continue;
            if (b.ledger.promote(e.id) != .promoted) continue;
            b.runner.promoteSnap(&k.snap) catch {
                b.ledger.remove(e.id);
                return null;
            };
            b.restoreKept(slot, k) catch {
                b.ledger.remove(e.id);
                b.keepFree(k);
                return null;
            };
            b.ledger.remove(e.id); // restored: the promoted buffers and the host bytes are done
            b.host_kept[e.id % snap_host.MAX_ENTRIES] = null;
            b.keepFree(k);
            return m;
        }
        return null;
    }

    /// Frees every host-tier state (the lane host is closing: nothing is demoted, the pinned RAM goes back).
    pub fn hostTierFree(b: *Lanes) void {
        b.closing = true;
        for (&b.host_kept) |*slot_k| if (slot_k.*) |k| {
            b.keepFree(k);
            slot_k.* = null;
        };
        b.ledger.clear();
    }

    fn restoreKept(b: *Lanes, slot: u32, k: *const Kept) !void {
        try b.runner.restoreSlot(slot, @constCast(&k.snap));
        if (b.drafter) |d| try d.restoreCtx(slot, k.ctx orelse return error.NoContext, k.range);
    }

    fn freeSlot(b: *const Lanes) ?u32 {
        var k: u32 = b.slots;
        while (k > 0) {
            k -= 1;
            if (b.owners[k] == null) return k;
        }
        return null;
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const b = self(ptr);
        try b.settle();
        const slot = b.slotOf(s) orelse (b.freeSlot() orelse return error.NoFreeSlot);
        b.owners[slot] = s;
        errdefer {
            b.owners[slot] = null;
            b.runner.poolRelease(slot);
        }
        try b.prefillSlot(s, slot);
    }

    /// A drafting stream's prompt pass (Drafted in front): each chunk's taps to `sink` while acts.taps holds them.
    fn prefillFeaturesFn(ptr: *anyopaque, s: *lanes.Stream, _: []const u32, sink: be.FeatureSink) anyerror!void {
        const b = self(ptr);
        b.sink = .{ .s = s, .take = sink };
        defer b.sink = null;
        return prefillFn(ptr, s);
    }

    fn draw(b: *Lanes, s: *const lanes.Stream, slot: u32, row: ?[]const f32, position: u64) !u32 {
        const sp = s.sampling orelse return b.lastOf(slot);
        return b.pick(b.pick_ctx, row orelse return error.NoLogits, position, sp);
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const b = self(ptr);
        const slot = b.slotOf(s) orelse return error.UnknownStream;
        return b.push(try b.draw(s, slot, b.first_logits[slot], position));
    }

    /// Structured output: the stream's draw among the tokens `mask` allows, greedy (first argmax) or sampled (keyed)
    fn drawMasked(b: *Lanes, s: *const lanes.Stream, row: []const f32, position: u64, mask: []const u32) !u32 {
        if (s.sampling) |sp| if (sp.temperature > 0) {
            const vals = b.masked_vals orelse try b.gpa.alloc(f64, row.len);
            b.masked_vals = vals;
            const ids = b.masked_ids orelse try b.gpa.alloc(u64, row.len);
            b.masked_ids = ids;
            const k: usize = if (sp.top_k == 0) row.len else sp.top_k;
            var n: usize = 0;
            for (row, 0..) |v32, i| {
                if (!lanes.grammar.allows(mask, i)) continue;
                const v: f64 = v32;
                if (!std.math.isFinite(v)) return error.NonfiniteLogits;
                if (n == k and !(v > vals[k - 1])) continue; // equal values keep the lower id
                var j = if (n < k) n else k - 1;
                if (n < k) n += 1;
                if (k < row.len) while (j > 0 and v > vals[j - 1]) : (j -= 1) {
                    vals[j] = vals[j - 1];
                    ids[j] = ids[j - 1];
                };
                vals[j] = v;
                ids[j] = i;
            }
            if (n == 0) return error.NoAllowedToken;
            return @intCast(try lanes.sampling.choose(b.gpa, vals[0..n], ids[0..n], position, sp));
        };
        var best: ?usize = null;
        for (row, 0..) |v, id| if (lanes.grammar.allows(mask, id) and (best == null or v > row[best.?])) {
            best = id;
        };
        return @intCast(best orelse return error.NoAllowedToken);
    }

    fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
        const b = self(ptr);
        const slot = b.slotOf(s) orelse return error.UnknownStream;
        return b.push(try b.drawMasked(s, b.first_logits[slot] orelse return error.NoLogits, position, mask));
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const b = self(ptr);
        const slot = b.slotOf(s) orelse return error.UnknownStream;
        try b.settle();
        const r = b.runner;
        try r.select(slot);
        r.taps_on = b.drafter != null;
        defer r.taps_on = false;
        b.tapped = 0;
        b.tail = null;
        try r.step(try b.value(feed));
        return b.push(try b.draw(s, slot, if (s.sampling != null) try r.logits() else null, position));
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self(ptr).value(.{ .handle = handle });
    }

    /// Every stream's window (pending token, then its copied drafts as a chain) in one forward, drawn with its sampling
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const b = self(ptr);
        if (windows.len == 0 or windows.len > 16 or windows.len != out.len) return error.BadWindows;
        try b.settle();
        var wins: [16]xq.Runner.Win = undefined;
        var total: usize = 0;
        for (windows, 0..) |w, i| {
            const rows = w.rows();
            if (total + rows > 16) return error.WindowTooWide;
            const slot = b.slotOf(w.stream) orelse return error.UnknownStream;
            const ids = b.ids[total..][0..rows];
            ids[0] = w.pending;
            // the head's held drafts first (drafts()), then any the host knows
            if (w.held > b.runner.nheld[slot]) return error.HeldDrafts;
            @memcpy(ids[1..][0..w.held], b.runner.held[slot][0..w.held]);
            @memcpy(ids[1 + w.held ..], w.tokens);
            wins[i] = .{ .slot = slot, .ids = ids, .parents = w.parents };
            b.wslots[i] = wins[i].slot;
            b.wfirst[i] = @intCast(total);
            b.widths[i] = @intCast(rows);
            total += rows;
        }
        const r = b.runner;
        r.taps_on = b.drafter != null;
        defer r.taps_on = false;
        b.tapped = 0;
        b.tail = null;
        // greedy streams take the device's picks; only a sampled or structured one brings the logits up
        r.want_logits = false;
        for (windows) |w| r.want_logits = r.want_logits or w.stream.sampling != null or w.masks.len > 0;
        defer r.want_logits = true;
        const t0 = xq.now();
        try r.verifyMulti(wins[0..windows.len]);
        if (r.timing) {
            const t1 = xq.now();
            const k = @min(total, 16);
            b.tv[k] += t1 - t0;
            if (b.tlast > 0 and t0 - b.tlast < 1.0) b.tg[k] += t0 - b.tlast;
            b.tn[k] += 1;
            b.tlast = t1;
            b.trounds += 1;
            if (b.trounds % 512 == 0) for (1..17) |n| if (b.tn[n] > 0)
                std.log.info("flash: rounds of {d} rows: {d}, verify {d:.2} ms, between {d:.2} ms", .{ n, b.tn[n], b.tv[n] * 1e3 / @as(f64, @floatFromInt(b.tn[n])), b.tg[n] * 1e3 / @as(f64, @floatFromInt(b.tn[n])) });
        }
        b.tapped = windows.len;
        // structured greedy rows: their tokens among their grammars' on the device, all in one pass
        var nm: usize = 0;
        var mwords: usize = 0;
        for (windows, 0..) |w, i| if (w.masks.len > 0 and w.stream.sampling == null) {
            const words = w.masks.len / b.widths[i];
            if (mwords != 0 and words != mwords) return error.BadMasks;
            mwords = words;
            const bits = b.mask_bits orelse try b.gpa.alloc(u32, 16 * xq.MASK_WORDS);
            b.mask_bits = bits;
            if (words > xq.MASK_WORDS) return error.BadMasks;
            for (0..b.widths[i]) |j| {
                b.mask_rows[nm] = b.wfirst[i] + @as(u32, @intCast(j));
                @memcpy(bits[nm * words ..][0..words], w.masks[j * words ..][0..words]);
                nm += 1;
            }
        };
        var mtok: [16]u32 = undefined;
        if (nm > 0) try r.argmaxMasked(b.mask_rows[0..nm], b.mask_bits.?[0 .. nm * mwords], mwords, &mtok);
        var mi: usize = 0;
        var row: u32 = 0;
        for (windows, out, 0..) |w, o, i| {
            const words = if (w.masks.len > 0) w.masks.len / b.widths[i] else 0;
            for (0..b.widths[i]) |j| {
                if (words > 0 and w.stream.sampling == null) {
                    o.sampled[j] = mtok[mi];
                    mi += 1;
                    row += 1;
                    continue;
                }
                if (words > 0) { // structured output, sampled: the row's grammar bits on the host
                    o.sampled[j] = try b.drawMasked(w.stream, try r.rowLogits(row), w.positions[j], w.masks[j * words ..][0..words]);
                    row += 1;
                    continue;
                }
                const logits = if (w.stream.sampling != null) try r.rowLogits(row) else null;
                o.sampled[j] = if (w.stream.sampling) |sp| try b.pick(b.pick_ctx, logits.?, w.positions[j], sp) else r.block[row];
                row += 1;
            }
            const n = b.widths[i] - 1; // the drafts the forward verified: held, then host tokens
            @memcpy(o.drafts[0..n], b.ids[b.wfirst[i] + 1 ..][0..n]);
        }
        b.count = windows.len;
    }

    /// Each window keeps a root path (a prefix of its chain, or a path down its tree).
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const b = self(ptr);
        if (windows.len != b.count or paths.len != b.count) return error.NothingToKeep;
        for (paths) |p| if (p.len == 0) return error.NothingToKeep;
        b.count = 0;
        try b.keepRows(paths);
    }

    /// The MTP head: every request's kept rows (or its prompt's last row) absorbed in one pass, then each holds its
    /// drafts for the next round. Without the head: an attached drafter drafts through lanes.drafted.Drafted.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const b = self(ptr);
        if (!b.runner.hasHead()) {
            for (requests) |q| if (q.depth > 0) return error.DraftNotAttached;
            return;
        }
        // no settle: the core may keep after drafting; the head reads the verify's rows and positions as they stand
        var reqs: [xq.MAX_SLOTS]xq.Runner.DraftReq = undefined;
        if (requests.len > reqs.len) return error.TooManyStreams;
        for (requests, 0..) |q, i| {
            if (q.lanes != null) return error.TreesNotBuilt;
            const slot = b.slotOf(q.stream) orelse return error.UnknownStream;
            var kept: ?u32 = null;
            var first: u32 = 0;
            if (q.rows) |rows| {
                for (rows, 0..) |row, j| if (row != j) return error.TreesNotBuilt;
                kept = @intCast(rows.len);
            } else first = try b.value(q.first orelse return error.NoFirstToken);
            reqs[i] = .{ .slot = slot, .kept = kept, .follow = q.follow, .first = first, .start = q.start, .depth = q.depth };
        }
        try b.runner.drafts(reqs[0..requests.len]);
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const b = self(ptr);
        b.settle() catch {};
        const slot = b.slotOf(s) orelse return;
        b.owners[slot] = null;
        b.runner.poolRelease(slot);
    }

    /// A stream the lone driver ended: out of its slot, and out of Drafted's streams if it came from the lanes.
    fn forget(b: *Lanes, s: *lanes.Stream) void {
        if (b.wrap) |w| return w.backend().release(s); // its release reaches releaseFn
        if (b.slotOf(s)) |slot| {
            b.owners[slot] = null;
            b.runner.poolRelease(slot);
        }
    }

    /// A lone drafted stream in slot 0 on DFlash2 trees until it ends (false) or another stream arrives (true).
    pub fn lone(ctx: *anyopaque, s: *lanes.Stream, hooks: api.LoneHooks) anyerror!bool {
        if (hooks.resumed) return resumeLone(ctx, s, hooks);
        const b = self(ctx);
        if (b.drafter == null) return error.DraftNotAttached;
        try b.settle();
        if (b.owners[0] != null) return error.StreamBusy;
        b.owners[0] = s;
        var handed = false;
        defer if (!handed) b.forget(s);
        b.direct = true;
        defer b.direct = false;
        try b.prefillSlot(s, 0);
        const pending = try b.draw(s, 0, b.first_logits[0], s.prompt_len);
        _ = try s.commit(b.gpa, &.{pending}, &.{});
        hooks.committed(hooks.ctx);
        handed = try b.alone(s, 0, pending, hooks);
        return handed;
    }

    /// The stream the lane core was left with, alone again in its slot, on DFlash2 trees as `lone`.
    fn resumeLone(ctx: *anyopaque, s: *lanes.Stream, hooks: api.LoneHooks) anyerror!bool {
        const b = self(ctx);
        const d = b.drafter orelse return error.DraftNotAttached;
        try b.settle();
        const slot = b.slotOf(s) orelse return error.UnknownStream;
        const r = b.runner;
        try r.select(slot);
        var handed = false;
        defer if (!handed) b.forget(s);
        b.direct = true;
        defer b.direct = false;
        try d.use(slot);
        if (d.end() != r.pos) d.restart(r.pos); // its context should end there: a cold one otherwise
        handed = try b.alone(s, slot, s.pending orelse return error.NoPending, hooks);
        return handed;
    }

    /// DFlash2 trees for `s` in `slot` from `pending` until it ends (false) or another stream arrives (true)
    fn alone(b: *Lanes, s: *lanes.Stream, slot: u32, pending0: u32, hooks: api.LoneHooks) !bool {
        const d = b.drafter.?;
        const r = b.runner;
        try d.use(slot);
        var pending = pending0;
        var out: [16]u32 = undefined;
        while (!s.finished) {
            if (hooks.yield(hooks.ctx)) {
                s.cache_len = r.pos;
                s.pending = pending;
                if (b.wrap) |w| try w.adopt(s); // the lane core drafts for it from its slot's context
                return true;
            }
            if (s.isCancelled()) return error.Cancelled;
            r.taps_on = true;
            defer r.taps_on = false;
            var sampled: Sampled = .{ .b = b, .s = s.sampling orelse .{ .seed = 0 } };
            const drawer: ?xq.drafter.Draw = if (s.sampling) |sp| .{ .ctx = &sampled, .row = Sampled.row, .gumbel = Sampled.gumbel, .temperature = sp.temperature } else null;
            const round = try xq.drafter.treeRound(d, pending, b.block - 1, b.nodes, drawer, &out);
            s.rounds += 1;
            s.drafted += round.drafted;
            s.accepted += round.accepted;
            var landed: [17]u32 = undefined;
            const n = round.tokens.len - 1;
            @memcpy(landed[0..n], round.tokens[1..]);
            landed[n] = round.terminal;
            _ = try s.commit(b.gpa, landed[0 .. n + 1], &.{});
            pending = round.terminal;
            hooks.committed(hooks.ctx);
        }
        return false;
    }

    const Sampled = struct {
        b: *Lanes,
        s: api.Sampling,
        fn row(c_: *anyopaque, row_: u32, position: u64) !u32 {
            const c: *@This() = @ptrCast(@alignCast(c_));
            return c.b.pick(c.b.pick_ctx, try c.b.runner.rowLogits(row_), position, c.s);
        }
        fn gumbel(c_: *anyopaque, position: u64, id: u64) f64 {
            const c: *@This() = @ptrCast(@alignCast(c_));
            return -@log(-@log(lanes.sampling.uniform(c.s.seed, position, id)));
        }
    };
};

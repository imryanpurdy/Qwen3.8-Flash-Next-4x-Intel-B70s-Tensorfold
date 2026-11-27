//! Qwen3.8-Flash-Next on the lane host: native/xpu_lanes.zig over the Flash runner (xpu_flash), its MTP head drafting
//! into verify windows when loaded (notes/flash-mtp-design.md).
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const xq = @import("xpu_flash");
const snap_host = @import("xpu_qwen27").snap_host; // the host tier's bookkeeping, shared with the 27B
const be = lanes.backend;
const spec = @import("xpu_flash_spec.zig");
const timing = @import("xpu_flash_timing.zig");
const topk = @import("xpu_flash_topk.zig");
const Drafter = xq.drafter.Drafter;
const Allocator = std.mem.Allocator;

const ring = 64;
/// The wider rounds measure() times past 16 rows when TF_FLASH_BATCH_ROWS allows them (MTP head only).
const WIDE_COSTS = [_]usize{ 24, 32, 48, 64 };
const TAP_ROW = 5 * xq.D * 2; // bf16 [5 D]

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// The prompt as the host tier's keys name it: the stream's cache key (each image's rows by its image), else its
/// prompt; two images of one grid never share a key.
fn keyOf(s: *const lanes.Stream) []const u32 {
    return if (s.key.len == s.prompt().len and s.key.len > 0) s.key else s.prompt();
}

/// A kept prompt state (prompt cache): the slot's states after `at` tokens and its DFlash2 context. `id` names it in
/// the host tier's ledger and `key` is the hash of the prompt prefix it stands after, so a demoted state is found again
/// by the exact prefix (never another prompt's rows).
pub const Kept = struct { snap: xq.Runner.Snap, ctx: ?*anyopaque = null, range: [2]u32 = .{ 0, 0 }, id: u32 = 0, key: u64 = 0, st: ?*Arena.State = null };

const Arena = xq.snap_arena;
const Wt = xq.wt.Wt;

/// A prompt pass's write-through (TF_FLASH_SNAP_DIRECT_HOST): its session, and whether the pass is over (its last
/// copies may still be in flight: wtPoll ends it once they land).
const Sess = struct { s: Arena.Session, draining: bool = false };
/// A device state moved to the arena: its device buffers go once the copies out of them land.
const Deferred = struct { snap: xq.Runner.Snap, tickets: [4]u64 };

/// The shared round width from which the head drafts nothing (TF_FLASH_PLAIN_STREAMS, 0: never; default 16: drafts
/// at every stream count up to 16 streams' rows). Was 3 (Nov 23, when rows cost near-linearly); Nov 25 a 16-row verify
/// is 38.5 ms against 20 ms for 4, and drafting raised 4 / 8 streams 176 -> 204 / 238 -> 279 tok/s (replies identical
/// to solo). A number, not MAX_SLOTS: a wider engine (more streams, MAX_ROWS rows) leaves the default round as it was.
const PLAIN_DEFAULT: u32 = 16;
fn plainStreams() u32 {
    const v = std.c.getenv("TF_FLASH_PLAIN_STREAMS") orelse return PLAIN_DEFAULT;
    return std.fmt.parseInt(u32, std.mem.span(v), 10) catch PLAIN_DEFAULT;
}

/// A shared forward's rows at most with the MTP head (TF_FLASH_BATCH_ROWS, 1..MAX_ROWS; default 16, the round as it
/// was, or the slot count past 16 so --parallel 17..32 streams share one forward). 64 lets 16 streams verify 4-row
/// windows in one forward (with TF_FLASH_PLAIN_STREAMS=0 or 17+ so they draft); rows past 16 keep their one-row
/// step's bits (tp4.MAXR, dv.dec_rows), so replies stay solo's.
const BATCH_DEFAULT: u32 = 16;
fn batchRows(slots: u32) u32 {
    const dflt = @min(@max(BATCH_DEFAULT, slots), xq.MAX_ROWS);
    const v = std.c.getenv("TF_FLASH_BATCH_ROWS") orelse return dflt;
    const n = std.fmt.parseInt(u32, std.mem.span(v), 10) catch return dflt;
    return @max(1, @min(n, xq.MAX_ROWS));
}

/// TF_FLASH_PICK_THREADS's pool and a verify's draws (preDraw): each row's result where the loop reads it.
const Picker = struct {
    const MAX = 16;
    threaded: std.Io.Threaded,
    list: [xq.MAX_ROWS]Item = undefined,
    have: [xq.MAX_ROWS]bool = @splat(false),
    got: [xq.MAX_ROWS]anyerror!u32 = undefined,
    const Item = struct { row: u32, position: u64, sp: api.Sampling };

    fn run(p: *Picker, b: *Lanes, items: []const Item) void {
        for (items) |it| {
            p.got[it.row] = if (b.runner.rowLogits(it.row)) |logits| b.pick(b.pick_ctx_mt.?, logits, it.position, it.sp) else |e| e;
            p.have[it.row] = true;
        }
    }
};

/// TF_SRV_DRAW_PAR (fn-srvs1): preDrawAll's rows. A row the rejection rule decides (a held draft with a record) is
/// scanned once on a pool thread: its target (spec.scan then spec.finish, which is spec.target) into dists, and, when
/// `pick` is pickRow, its keyed draw from the same scan (pickRow's top-k branch: the scan, then sampling.choose)
/// into the picker's got for the loop's draw after a rejection. Every other row: `pick` as preDraw draws it. Each
/// value is the one the loop computes in row order (pure functions of the row's logits, its position and its
/// sampling; the allocator is the thread-safe one), its error kept until the loop reaches the row.
const Wide = struct {
    list: [xq.MAX_ROWS]Item = undefined,
    dists: [xq.MAX_ROWS]spec.Dist = undefined,
    dres: [xq.MAX_ROWS]anyerror!void = undefined,
    dhave: [xq.MAX_ROWS]bool = @splat(false),
    const Item = struct { row: u32, position: u64, sp: api.Sampling, rec: bool };

    fn run(x: *Wide, b: *Lanes, items: []const Item) void {
        const p = b.picker.?;
        for (items) |it| {
            if (!it.rec) {
                p.got[it.row] = if (b.runner.rowLogits(it.row)) |logits| b.pick(b.pick_ctx_mt.?, logits, it.position, it.sp) else |e| e;
                p.have[it.row] = true;
                continue;
            }
            x.dhave[it.row] = true;
            const logits = b.runner.rowLogits(it.row) catch |e| {
                x.dres[it.row] = e;
                if (b.pick_row) {
                    p.got[it.row] = e; // `pick` would fail on the same read
                    p.have[it.row] = true;
                }
                continue;
            };
            // pickRow scans with k = top_k, spec.scan with min(top_k, row length): the same when the row holds top_k
            const same_scan = b.pick_row and logits.len >= it.sp.top_k;
            const d = &x.dists[it.row];
            var vals: [256]f64 = undefined;
            const n = spec.scan(logits, it.sp, &vals, d) catch |e| {
                x.dres[it.row] = e;
                if (same_scan) {
                    p.got[it.row] = e; // pickRow's scan fails the same way
                    p.have[it.row] = true;
                }
                continue;
            };
            x.dres[it.row] = spec.finish(&vals, n, it.sp, d);
            if (same_scan) {
                var ids: [256]u64 = undefined;
                for (ids[0..n], d.ids[0..n]) |*o, v| o.* = v;
                const gpa: *const Allocator = @ptrCast(@alignCast(b.pick_ctx_mt.?));
                p.got[it.row] = if (lanes.sampling.choose(gpa.*, vals[0..n], ids[0..n], it.position, it.sp)) |t| @intCast(t) else |e| e;
                p.have[it.row] = true;
            }
        }
    }
};

/// fn-adapt3: Rule.adapt's cost ledger rounds since boot, [kept, left out, home refreshes] (Lanes.adaptRan's marks; the
/// lane core runs on one thread)
var adapt_ledger: [3]u64 = @splat(0);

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
    mask_rows: [xq.MAX_ROWS]u32 = undefined, // a verify's greedy structured rows (argmaxMasked on the device)
    mask_bits: ?[]u32 = null, // and their grammar bits, gathered
    masked_vals: ?[]f64 = null, // a structured sampled row's allowed candidates
    masked_ids: ?[]u64 = null,
    dist: spec.Dist = .{}, // a sampled verify row's target, for the rejection rule
    spec_rows: u64 = 0, // sampled draft rows decided by the rejection rule, and those kept
    spec_kept: u64 = 0,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    ids: [xq.MAX_ROWS]u32 = undefined, // the last verify's rows, window after window
    widths: [xq.MAX_SLOTS]u32 = undefined, // and each window's rows
    count: usize = 0,
    wslots: [xq.MAX_SLOTS]u32 = undefined, // and each window's slot
    wfirst: [xq.MAX_SLOTS]u32 = undefined, // and its first row
    tapped: usize = 0, // the last verify's windows whose taps acts.taps still holds (features)
    tail: ?Tail = null, // the prompt chunk whose taps acts.taps still holds (features)
    sink: ?struct { s: *lanes.Stream, take: be.FeatureSink } = null, // a drafting prompt pass hands chunks here
    direct: bool = false, // the lone driver's prompt pass: taps straight into the slot's drafter context
    wrap: ?*lanes.drafted.Drafted = null, // the drafter in front of this backend for lane rounds
    prompt_skip: u32 = 0, // a prefill's first rows the drafter never reads (further than WIN from the prompt's end)
    costs: [16 + WIDE_COSTS.len]lanes.config.Cost = undefined, // a window's ms by rows (verify and keep), timed by measure()
    /// --prompt-cache-host-gib: the pinned-host-RAM tier's bookkeeping. 0: off, an evicted state is freed as before.
    ledger: snap_host.Ledger = .init(0),
    host_kept: [snap_host.MAX_ROWS]?*Kept = @splat(null), // the states it holds at ledger.row(id) (the ledger owns their ids)
    next_kept: u32 = 0,
    closing: bool = false, // the lane host is closing: offer() frees instead of demoting
    /// TF_FLASH_SNAP_DIRECT_HOST (snap_host.Direct): states past the device tier's budget (`over`), or every state
    /// (`all`), are copied from the slot's pages straight into the host tier; host states restore H2D in place.
    snap_direct: snap_host.Direct = .off,
    device_budget: u64 = 0, // the device tier's budget a card (--prompt-cache-gib after the clamp), for `over`
    /// TF_FLASH_HOST_KEEP=1 (Nov 26): a host-tier state serves every restore (its host copy stays; the slot gets
    /// a copy, H2D, never a promotion) and leaves the tier only by LRU under its budget: the ledger's table grows to
    /// snap_host.MAX_ROWS (the budget binds first), a new state takes a free row (a fresh id; a resident state never
    /// evicts a host state for one), an evicted device state whose prefix the tier holds is not kept twice, a restore
    /// that fails before its copies keeps the state, and the legacy tier's restore takes the deepest state of the host
    /// tier and the store. 0: as before.
    host_keep: bool = false,
    /// TF_FLASH_HOST_SHALLOW=1 (fn-hostdeep's A/B): hostTake tries the shallowest match first, the old order. 0 or
    /// unset: the deepest first. Read once at open (xpu_flash.zig), anything else refuses the start.
    host_shallow: bool = false,
    sess: [xq.MAX_SLOTS]?Sess = @splat(null), // each prompt pass's write-through
    deferred: std.ArrayList(Deferred) = .empty,
    wt_aborts: u64 = 0, // passes whose write-through stopped (the arena full of states still being written)
    timed: usize = 0,
    head_ms: f64 = 1.5, // one chained MTP head pass (timed by measure())
    // TF_FLASH_TIMING: a shared round's time inside verify and between verifies (the lane core, keep, draft), by rows
    tv: [xq.MAX_ROWS + 1]f64 = @splat(0),
    tg: [xq.MAX_ROWS + 1]f64 = @splat(0),
    tn: [xq.MAX_ROWS + 1]u64 = @splat(0),
    tlast: f64 = 0,
    trounds: u64 = 0,
    tple: [xq.MAX_ROWS + 1]f64 = @splat(0), // the PLE gather inside verify, ms summed, and its largest
    tple_max: [xq.MAX_ROWS + 1]f64 = @splat(0),
    // the KV pool's spills (notes/flash-pool-design.md §3): a stream paused by the pool is spilled to host and back
    spill_mark: [xq.MAX_SLOTS]bool = @splat(false), // paused this round: handed to the mapper at the next verify
    spilled: [xq.MAX_SLOTS]bool = @splat(false), // paused by the pool (marked, out, or coming back)
    spill_seq: [xq.MAX_SLOTS]u64 = @splat(0), // spill order (resumes oldest first)
    resumed_at: [xq.MAX_SLOTS]u64 = @splat(0), // the verify round it came back (not a victim for 32 rounds)
    admitted: [xq.MAX_SLOTS]u64 = @splat(0), // admission order (the youngest goes first among equals)
    seq: u64 = 0,
    vrounds: u64 = 0,
    fill_at: [xq.MAX_SLOTS]?usize = @splat(null), // a prompt pass in steps (prefillStepFn): the next row it runs
    dead: [xq.MAX_SLOTS]bool = @splat(false), // the mapper never let go of it: never handed out again (fail closed)
    /// Pinned host the spills may hold, bytes over all four cards (--kv-spill-gib; TF_FLASH_SPILL_GIB).
    spill_budget: u64 = 40 << 30,
    /// Prompts in steps between decode rounds (prefillStepFn); TF_FLASH_STEPS=0: whole prompts, as before.
    steps: bool = true,
    /// TF_FLASH_TIMING=2: the round breakdown's clock (xpu_flash_timing.zig); null: no laps.
    clock: ?*timing.Clock = null,
    /// TF_FLASH_LOGIT_ROWS=1: a verify copies only the logits rows a host draw reads (sampled or structured windows).
    logit_sel: bool = false,
    /// TF_FLASH_PICK_THREADS=n (2..16): a verify's host draws on n threads (`pick` with `pick_ctx_mt`, a thread-safe
    /// allocator's); 0: in row order on the engine thread, as before.
    pick_threads: u32 = 0,
    pick_ctx_mt: ?*anyopaque = null,
    picker: ?*Picker = null,
    /// TF_FLASH_MTP_K's caps (xpu_flash.zig mtpK): a sampled stream's drafts a round, a shared round's a stream, and
    /// lone greedy rounds pinned at k (no depth rule). 3 / 3 / off: today's.
    mtp_sampled: u32 = xq.MTP_DRAFTS_DEFAULT,
    mtp_shared: u32 = xq.MTP_DRAFTS_DEFAULT,
    mtp_pin: bool = false,
    // TF_FLASH_TIMING: each slot's verify rounds since its stream started, the tokens they kept and their rows
    // (printed when the stream ends: tokens a round)
    st_rounds: [xq.MAX_SLOTS]u64 = @splat(0),
    st_kept: [xq.MAX_SLOTS]u64 = @splat(0),
    st_rows: [xq.MAX_SLOTS]u64 = @splat(0),
    st_deep: [xq.MAX_SLOTS]u64 = @splat(0), // rounds whose window was wider than today's 4 rows
    // TF_FLASH_COPY (fn-copyfix): each slot's rounds whose window carried a copy (host tokens past the held drafts),
    // and the tokens those rounds kept (the "flash: copy stream" line at release: copy rounds, tokens a copy round)
    st_copy: [xq.MAX_SLOTS]u64 = @splat(0),
    st_copy_kept: [xq.MAX_SLOTS]u64 = @splat(0),
    wcopy: [xq.MAX_SLOTS]bool = @splat(false), // the last verify's window i carried a copy
    st_depth: [xq.MAX_SLOTS][xq.MAXD]u32 = @splat(@splat(0)), // the head drafts each request asked, by depth (0..15)
    /// TF_FLASH_DEPTH_ADAPT=1 (fn-depth; off by default): a lone greedy stream's draft depth (1..TF_FLASH_MTP_K) from the
    /// lane core's Rule.adaptDepth, its own fast acceptance estimate by depth over the measured round costs; sampled
    /// streams and shared rounds decide exactly as without it (their caps, today's rates). With TF_FLASH_COPY=alt a
    /// copy backed by TF_FLASH_COPY_MATCH tokens takes the window, the head at the adaptive depth otherwise. Its head
    /// pre-record records depths past TF_FLASH_MTP_K_SHARED for one-window calls only (adaptOptions).
    depth_adapt: bool = false,
    /// TF_FLASH_COPY (fn-draft; off by default): prompt-lookup copies (the lane core's SuffixLookup on each stream's
    /// prompt and reply) beside the MTP head's drafts, every window a chain (greedy stays exact: the trunk verifies):
    ///   alt    a copy backed by TF_FLASH_COPY_MATCH tokens (default 8) takes the window alone, the head absorbing only
    ///          (root_copies: no chain for a round a copy takes); otherwise the head's drafts as today
    ///   extra  the head's drafts, then the copy's rows past them when the copy agrees with every held draft
    ///          (context_copies, lone streams; the held drafts read back to the host)
    /// TF_FLASH_COPY_WIDTH (default 12, 5..16): a copy window's rows at most (the depth rule prices each width from
    /// measure()); TF_FLASH_COPY_SAMPLED=1: sampled streams copy too (keyed draws by exact match: the target's
    /// distribution exactly, but not today's bytes, whose head drafts use the rejection rule); default: greedy only
    copy: enum { off, alt, extra } = .off,
    copy_width: u32 = 12,
    copy_match: i64 = 8,
    copy_sampled: bool = false,
    /// fn-srvs1: `pick` is xpu_flash's pickRow (set by its lane host), so a row's keyed draw may come from the scan
    /// its target already ran (TF_SRV_DRAW_PAR)
    pick_row: bool = false,
    /// TF_SRV_DRAW_PAR=1 (with the pick threads): the rejection rule's rows scanned on the pool too (preDrawAll)
    draw_par: bool = false,
    wide: ?*Wide = null,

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

    /// fn-adapt3 (Backend.VTable.unsteady_runs): graphs recorded while serving plus shapes run eager (TF_FLASH_NO_LIVE_RECORD),
    /// every kind (trunk steps, one-row steps, head passes and chains). Both count from Runner.servingBegin; a lane round
    /// whose part moved it ran at a recording's cost (~15 ms a trunk step, ~3-5 ms a head chain in fn-adapt2's window), so
    /// Rule.adapt's ledger leaves that part out.
    fn unsteadyRunsFn(_: *anyopaque) u64 {
        const c = xq.Runner.liveCounts();
        var n: u64 = 0;
        for (c.recorded) |x| n += x;
        for (c.eager) |x| n += x;
        return n;
    }

    pub fn backend(b: *Lanes) be.Backend {
        const stepped = comptime &be.Backend.VTable{ .prefill = prefillFn, .prefill_step = prefillStepFn, .prefill_features = prefillFeaturesFn, .features = featuresFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .unsteady_runs = unsteadyRunsFn };
        const whole = comptime &be.Backend.VTable{ .prefill = prefillFn, .prefill_features = prefillFeaturesFn, .features = featuresFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .unsteady_runs = unsteadyRunsFn };
        // TF_FLASH_COPY=extra: the same, and the held drafts readable on the host (the copy's extension reads them)
        const stepped_held = comptime &be.Backend.VTable{ .prefill = prefillFn, .prefill_step = prefillStepFn, .prefill_features = prefillFeaturesFn, .features = featuresFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .held = heldFn, .unsteady_runs = unsteadyRunsFn };
        const whole_held = comptime &be.Backend.VTable{ .prefill = prefillFn, .prefill_features = prefillFeaturesFn, .features = featuresFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .held = heldFn, .unsteady_runs = unsteadyRunsFn };
        if (b.copy == .extra and b.runner.hasHead()) return .{ .ptr = b, .vtable = if (b.steps) stepped_held else whole_held };
        return .{ .ptr = b, .vtable = if (b.steps) stepped else whole };
    }

    /// TF_FLASH_COPY=extra: the stream's held drafts (the head's, from drafts()) as host tokens in window order.
    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
        const b = self(ptr);
        const slot = b.slotOf(s) orelse return error.UnknownStream;
        if (out.len > b.runner.nheld[slot]) return error.HeldDrafts;
        xq.pathRan("srv_copy_held");
        @memcpy(out, b.runner.held[slot][0..out.len]);
    }

    /// What the round loop reads: chains of up to 16 rows, all streams' windows in one shared forward, DFlash2 drafts
    pub fn facts(b: *const Lanes) lanes.Model {
        const head = b.drafter != null;
        // the MTP head: verify windows of up to mtp_drafts + 1 rows (TF_FLASH_MTP_K), each row's bits a one-row step's (gate A,
        // Q4_WIN_GATE), a shared forward of at most batchRows() rows (MAX_ROWS at most), drafts at every stream count
        // that leaves room
        // (plainStreams); without it one row a stream a round, no copy drafts
        // TF_FLASH_COPY: copies on, windows to copy_width rows (the head still drafts TF_FLASH_MTP_K at most; fn-stack:
        // the exact width covers both)
        if (b.runner.hasHead() and b.copy != .off) return .{ .exact_width = @max(b.copy_width, xq.mtp_drafts + 1), .copy_drafts = true, .lone_copies = true, .root_copies = b.copy == .alt, .context_copies = b.copy == .extra, .copy_match = b.copy_match, .greedy_copies = !b.copy_sampled, .copy_chains = true, .plain_share = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = xq.mtp_drafts, .sampled_depth = b.mtp_sampled, .shared_depth = b.mtp_shared, .pin_depth = b.mtp_pin, .depth_adapt = b.depth_adapt, .mtp_step_ms = b.head_ms, .draft_streams = true, .plain_streams = plainStreams(), .window_costs = b.costs[0..b.timed], .hidden_rows = true, .streams_exact = true, .batch_rows = batchRows(b.slots), .max_streams = b.slots };
        if (b.runner.hasHead()) return .{ .exact_width = xq.mtp_drafts + 1, .copy_drafts = false, .plain_share = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = xq.mtp_drafts, .sampled_depth = b.mtp_sampled, .shared_depth = b.mtp_shared, .pin_depth = b.mtp_pin, .depth_adapt = b.depth_adapt, .mtp_step_ms = b.head_ms, .draft_streams = true, .plain_streams = plainStreams(), .window_costs = b.costs[0..b.timed], .hidden_rows = true, .streams_exact = true, .batch_rows = batchRows(b.slots), .max_streams = b.slots, .lone_copies = false };
        return .{ .exact_width = 1, .copy_drafts = false, .plain_share = true, .mtp = head, .speculate = head, .speculate_early = false, .drafts = if (head) b.block - 1 else 0, .mtp_step_ms = if (head) draft_step_ms else 0, .draft_streams = head, .window_costs = b.costs[0..b.timed], .hidden_rows = true, .streams_exact = true, .batch_rows = 16, .max_streams = b.slots, .lone_copies = false };
    }

    /// Each window width's cost on a scratch context in the last slot, for the round loop's depth rule
    pub fn measure(b: *Lanes) !void {
        const r = b.runner;
        const slot = b.slots - 1;
        try r.poolNeed(slot, 1024); // 128 prompt rows and windows of up to 64: well inside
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
        // every width to 16, then (a head round of more rows: TF_FLASH_BATCH_ROWS) a few wider ones, which extendCosts
        // interpolates between (past the widest it scales linearly, which overprices a 64-row round ~1.4x)
        const widest: usize = 16;
        var wide_n: usize = 0;
        if (r.hasHead()) for (WIDE_COSTS) |w| {
            if (w <= batchRows(b.slots)) wide_n += 1;
        };
        const top: usize = if (wide_n > 0) WIDE_COSTS[wide_n - 1] else widest;
        for (0..3) |_| _ = try time(r, slot, ids[0..top], &one); // the widest first, while the clocks ramp up
        for (b.costs[0..widest], 1..) |*c, w| {
            var best: f64 = 1e9;
            for (0..3) |_| best = @min(best, try time(r, slot, ids[0..w], &one));
            c.* = .{ .width = @intCast(w), .ms = best * 1e3 };
        }
        for (WIDE_COSTS[0..wide_n], b.costs[widest..][0..wide_n]) |w, *c| {
            var best: f64 = 1e9;
            for (0..3) |_| best = @min(best, try time(r, slot, ids[0..w], &one));
            c.* = .{ .width = @intCast(w), .ms = best * 1e3 };
        }
        b.timed = widest + wide_n;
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

    /// TF_FLASH_COPY and its options (fn-draft), read before the pre-record (its head set follows the copy windows'
    /// width) and before initOptions.
    pub fn copyOptions(b: *Lanes) void {
        if (std.c.getenv("TF_FLASH_COPY")) |v| {
            const m = std.mem.span(v);
            b.copy = if (std.mem.eql(u8, m, "alt") or std.mem.eql(u8, m, "1")) .alt else if (std.mem.eql(u8, m, "extra")) .extra else .off;
        }
        if (b.copy != .off and b.runner.hasHead()) {
            if (std.c.getenv("TF_FLASH_COPY_WIDTH")) |v| b.copy_width = std.math.clamp(std.fmt.parseInt(u32, std.mem.span(v), 10) catch 12, @min(xq.mtp_drafts + 2, 16), 16);
            if (std.c.getenv("TF_FLASH_COPY_MATCH")) |v| b.copy_match = @max(1, std.fmt.parseInt(i64, std.mem.span(v), 10) catch 8);
            b.copy_sampled = if (std.c.getenv("TF_FLASH_COPY_SAMPLED")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
            // alt's copy rounds request no drafts: the head still absorbs their kept rows (TF_FLASH_COPY_ABSORB=0: skips
            // them, as an absorb-only round past plain_streams does)
            b.runner.absorb_copies = b.copy == .alt and if (std.c.getenv("TF_FLASH_COPY_ABSORB")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
            if (b.copy == .alt) xq.pathRan("srv_copy_alt") else xq.pathRan("srv_copy_extra");
            std.log.info("flash: TF_FLASH_COPY={s}: prompt-lookup copies beside the MTP head, windows to {d} rows, copies backed by {d} matching tokens, {s}, head absorb on copy rounds {} (a copy's own requests only, fn-copywide)", .{ @tagName(b.copy), b.copy_width, b.copy_match, if (b.copy_sampled) "sampled streams too (distribution-exact, not today's bytes)" else "greedy streams only", b.runner.absorb_copies });
        } else b.copy = .off;
    }

    /// TF_FLASH_DEPTH_ADAPT (fn-depth), read after copyOptions and before the pre-record. Refuses TF_FLASH_COPY=extra:
    /// extra's copy rows ride a head round's window, so the lane core would log that round's time under a depth it did
    /// not draft (the cost table adaptDepth prices from); alt's copy rounds are copy plans, timed apart.
    pub fn adaptOptions(b: *Lanes) !void {
        b.depth_adapt = if (std.c.getenv("TF_FLASH_DEPTH_ADAPT")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false;
        if (!b.depth_adapt) return;
        if (!b.runner.hasHead()) {
            b.depth_adapt = false;
            return;
        }
        if (b.copy == .extra) {
            std.log.err("flash: TF_FLASH_DEPTH_ADAPT=1 with TF_FLASH_COPY=extra: refused (extra's copy rows would be timed as head depth; use TF_FLASH_COPY=alt)", .{});
            return error.DepthAdaptWithCopyExtra;
        }
        xq.pathRan("srv_depth_adapt");
        lanes.depth.adapt_ran = &adaptRan; // the lane core's own markers: the rule's picks, not only the boot line
    }

    /// TF_FLASH_DEPTH_ADAPT's boot line, from the engine's own rule (`k`: Engine.rule.k, after Engine.init; fn-adapt2's
    /// line printed a default Constants{} beside the rule, which matched only while config.zig set no adapt field).
    pub fn adaptLine(b: *const Lanes, k: lanes.depth.Constants) void {
        if (!b.depth_adapt) return;
        std.log.info("flash: TF_FLASH_DEPTH_ADAPT=1: a lone greedy stream's depth 1-{d} from its own acceptance (fast estimate, measured round costs; held at {d} unless a depth beats home's tokens a ms by {d:.0}%, the full-accept step {s}, estimate weight {d:.2} at least, cost weight {d:.2}, home's cost refreshed after {d} picks without it{s}; rounds that record a graph or run a shape eager left out of the cost ledger); sampled streams at most {d}, shared rounds at most {d} a stream, as without it; copies {s}; head pre-record: one-window calls to depth {d}, calls of 2+ windows to depth {d}", .{ xq.mtp_drafts, k.adapt_home, k.adapt_margin * 100.0, if (k.adapt_priced_step) "priced" else "unpriced", k.adapt_rate, k.cost_rate, k.adapt_home_every, if (k.adapt_home_every == 0) " (never)" else "", b.mtp_sampled, b.mtp_shared, @tagName(b.copy), xq.mtp_drafts, b.headSharedDepth() });
    }

    /// Rule.adapt's PATH-RAN markers (lanes.depth.AdaptMark), set by adaptOptions: lanes_adapt_pick (adaptDepth chose
    /// a lone greedy stream's depth), _deep (past 3), _full_deeper (the full-accept step), _copy_override (a copy ahead
    /// replaced the pick), _fallback (adapt on but another rule decided), _home_held (fn-adapt2: another depth's rate
    /// did not beat the home depth's by the margin), _full_unpaid (fn-adapt2: a full accept whose next depth did not).
    fn adaptRan(m: lanes.depth.AdaptMark) void {
        switch (m) {
            .pick => xq.pathRan("lanes_adapt_pick"),
            .deep => xq.pathRan("lanes_adapt_deep"),
            .full_deeper => xq.pathRan("lanes_adapt_full_deeper"),
            .copy_override => xq.pathRan("lanes_adapt_copy_override"),
            .fallback => xq.pathRan("lanes_adapt_fallback"),
            .home_held => xq.pathRan("lanes_adapt_home_held"),
            .full_unpaid => xq.pathRan("lanes_adapt_full_unpaid"),
            .home_probe => {
                adapt_ledger[2] += 1;
                xq.pathRan("lanes_adapt_home_probe");
            },
            .ledger_kept => adapt_ledger[0] += 1,
            .ledger_left => {
                adapt_ledger[1] += 1;
                xq.pathRan("lanes_adapt_ledger_left");
            },
        }
    }

    /// The deepest head call of 2+ windows the lanes can make. A call with several windows comes only from the lane
    /// core's shared round (shared_round.run: every drafting stream's request in one draftIn), whose depths are
    /// budgetsFor's, at most Rule.mostFor(who, shared = true) <= TF_FLASH_MTP_K_SHARED. Every other draftIn is one
    /// request: a lone round's draftLate / its late flush, a stream's first drafts (open), root copies (depth 0). So with
    /// TF_FLASH_DEPTH_ADAPT the pre-record leaves out deeper multi-window shapes (a miss would run eager under
    /// TF_FLASH_NO_LIVE_RECORD, and count); without it, kserve's full set (every depth at every window count).
    fn headSharedDepth(b: *const Lanes) usize {
        return if (b.depth_adapt) @min(b.mtp_shared, xq.mtp_drafts) else xq.mtp_drafts;
    }

    /// The widest verify window the lanes plan (the head's absorb rows a window at most): a copy window's rows with
    /// TF_FLASH_COPY, else the head's drafts and the pending row.
    fn widestWindow(b: *const Lanes) usize {
        if (b.copy != .off and b.runner.hasHead()) return @max(b.copy_width, xq.mtp_drafts + 1);
        return xq.mtp_drafts + 1;
    }

    /// Q4_GRAPH_ANYSLOT: every row count's batched graph recorded before serving (each serves any slots and windows), and
    /// (fn-wgraph) every slot's one-row step, so no round records one; Q4_HGRAPH_ANYSLOT: the head's graphs for every
    /// round shape the lanes' policy produces (windows to the slots, each to the widest verify window, rows to the batch
    /// rows; one-row windows from TF_FLASH_PLAIN_STREAMS streams). With the switches off nothing is recorded. The boot
    /// line: the counts, the seconds, each card's Sysman free VRAM before and after (the graphs' memory, out of the
    /// pool's headroom: the KV pool is sized before this).
    pub fn prerecord(b: *Lanes) !void {
        const r = b.runner;
        var free0: [4]?u64 = @splat(null);
        for (&free0, 0..) |*f, k| f.* = if (r.vramNow(k)) |v| (if (v.sys) |x| x.free else null) else |_| null;
        const l0 = xq.Runner.launchCount();
        const t0 = xq.now();
        const rows: usize = if (r.hasHead()) batchRows(b.slots) else @min(16, b.slots);
        const n = try r.prerecordGraphs(rows);
        if (n > 0) std.log.info("flash: Q4_GRAPH_ANYSLOT: {d} batched graphs recorded before serving, {d:.2} s", .{ n, xq.now() - t0 });
        const t1 = xq.now();
        const n1 = try r.prerecordOneRows();
        if (n1 > 0) std.log.info("flash: Q4_GRAPH_ANYSLOT: {d} slots' one-row steps recorded before serving, {d:.2} s", .{ n1, xq.now() - t1 });
        var hp: xq.Runner.HeadPre = .{};
        const wmax = b.widestWindow();
        const plain = plainStreams();
        if (r.hasHead()) {
            const t2 = xq.now();
            hp = try r.prerecordHeadGraphs(batchRows(b.slots), b.slots, wmax, plain, b.headSharedDepth());
            if (hp.recorded > 0) std.log.info("flash: Q4_HGRAPH_ANYSLOT: {d} head graphs recorded before serving, {d:.2} s", .{ hp.recorded, xq.now() - t2 });
        }
        const total = n + n1 + hp.recorded;
        if (total == 0) return;
        xq.pathRan("wgraph_boot_line");
        const secs = xq.now() - t0;
        const launches = (xq.Runner.launchCount() - l0) / 4;
        var buf: [1024]u8 = undefined; // 1024 (was 640): the pre-record line at deeper k
        var w = std.Io.Writer.fixed(&buf);
        w.print("flash: pre-record before serving: {d} graphs in {d:.2} s (trunk {d} batched to {d} rows + {d} one-row; head {d} of a {d}-shape set: windows 1-{d}, {d} rows a window at most, {d} rows at most, depths {d}-{d} ({d}-{d} at 2+ windows), one-row windows from {d} streams); {d} launches a card ({d} a graph); free VRAM", .{
            total, secs, n, rows, n1, hp.recorded, hp.shapes, b.slots, wmax, batchRows(b.slots), hp.dmin, hp.dmax, hp.dmin, @min(hp.dmax, b.headSharedDepth()), plain, launches, launches / total,
        }) catch {};
        for (free0, 0..) |f0, k| {
            const f1: ?u64 = if (r.vramNow(k)) |v| (if (v.sys) |x| x.free else null) else |_| null;
            if (f0 != null and f1 != null) {
                const used: f64 = @as(f64, @floatFromInt(f0.?)) - @as(f64, @floatFromInt(f1.?));
                w.print(" card {d} {d:.3} -> {d:.3} GiB ({d:.1} MiB, {d:.0} KiB a graph);", .{ k, @as(f64, @floatFromInt(f0.?)) / (1 << 30), @as(f64, @floatFromInt(f1.?)) / (1 << 30), used / (1 << 20), used / 1024 / @as(f64, @floatFromInt(total)) }) catch {};
            } else w.print(" card {d} unreadable;", .{k}) catch {};
        }
        std.log.info("{s}", .{w.buffered()});
    }

    /// The env switches above, read once before the lane host starts.
    pub fn initOptions(b: *Lanes) !void {
        if (std.c.getenv("TF_FLASH_TIMING")) |v| {
            const level = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 1;
            if (level >= 2) {
                const c = try b.gpa.create(timing.Clock);
                c.init(level >= 3);
                b.clock = c;
                std.log.info("flash: TF_FLASH_TIMING={d}: the round breakdown every 256 rounds{s}", .{ level, if (level >= 3) " (the cards drained after draft and keep)" else "" });
            }
        }
        // on by default: logits rows only as read and host draws on 8 threads (Nov 25 window 9: greedy and seeded
        // sampled replies identical to off; 16 sampled streams 420.7 -> 440.3 tok/s, the round's host draws 3.07 ->
        // 0.86 ms). TF_FLASH_LOGIT_ROWS=0 / TF_FLASH_PICK_THREADS=0: off
        b.logit_sel = if (std.c.getenv("TF_FLASH_LOGIT_ROWS")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        {
            const n = if (std.c.getenv("TF_FLASH_PICK_THREADS")) |v| std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0 else 8;
            b.pick_threads = if (n >= 2 and b.pick_ctx_mt != null) @min(n, Picker.MAX) else 0;
        }
        if (b.logit_sel or b.pick_threads > 0) std.log.info("flash: logits rows only as read {}, host draws on {d} threads", .{ b.logit_sel, b.pick_threads });
        // fn-srvs1 (on by default since the Nov 26 hostmt window: sampled 148.5 -> 156.9 with the view; =0 off):
        // TF_SRV_SCAN_VEC the host draws' top-k scan prefiltered (xpu_flash_topk); TF_SRV_DRAW_PAR the rejection
        // rule's rows scanned on the pick threads (needs TF_FLASH_PICK_THREADS >= 2)
        const on = struct {
            fn f(name: [*:0]const u8) bool {
                const v = std.c.getenv(name) orelse return true;
                return !std.mem.eql(u8, std.mem.span(v), "0");
            }
        }.f;
        topk.vec = on("TF_SRV_SCAN_VEC");
        b.draw_par = on("TF_SRV_DRAW_PAR") and b.pick_threads > 0;
        if (topk.vec or on("TF_SRV_DRAW_PAR")) std.log.info("flash: fn-srvs1: TF_SRV_SCAN_VEC {}, TF_SRV_DRAW_PAR {}{s}", .{ topk.vec, b.draw_par, if (on("TF_SRV_DRAW_PAR") and !b.draw_par) " (no pick threads: off)" else "" });
    }

    fn lapIn(b: *Lanes, l: lanes.laps.Lap) lanes.laps.Lap {
        return if (b.clock) |c| c.enter(l) else .other;
    }
    fn lapOut(b: *Lanes, p: lanes.laps.Lap) void {
        if (b.clock) |c| c.leave(p);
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
        if (b.runner.timing) for (paths, 0..) |p, i| {
            const sl = b.wslots[i];
            b.st_rounds[sl] += 1;
            b.st_kept[sl] += p.len;
            b.st_rows[sl] += b.widths[i];
            b.st_deep[sl] += @intFromBool(b.widths[i] > xq.MTP_DRAFTS_DEFAULT + 1);
            if (b.wcopy[i]) {
                b.st_copy[sl] += 1;
                b.st_copy_kept[sl] += p.len;
            }
        };
    }

    /// A verify whose rows all stayed: the core calls keep only to drop rows, so the next call keeps them all first.
    fn settle(b: *Lanes) !void {
        if (b.count == 0) return;
        const n = b.count;
        b.count = 0;
        const lap = b.lapIn(.keep);
        defer b.lapOut(lap);
        if (b.clock) |c| {
            var t: u64 = 0;
            for (b.widths[0..n]) |w| t += w;
            c.kept(t);
        }
        const all = comptime blk: {
            var a: [xq.MAX_ROWS]u32 = undefined;
            for (&a, 0..) |*x, i| x.* = i;
            break :blk a;
        };
        var paths: [xq.MAX_SLOTS][]const u32 = undefined;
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
        var at = try b.beginSlot(s, slot);
        const ids = s.prompt();
        while (at < ids.len) at = try b.chunkSlot(s, slot, at);
        try b.finishSlot(s, slot);
    }

    /// A prompt pass in steps between decode rounds (the lane host's fills): the first call takes a slot and sets
    /// the pass up, each call runs one chunk, true once the prompt is in. Chunks are cut exactly as prefillSlot
    /// cuts them (a whole pass and a stepped one give the same bits), so `max_rows` is not used to cut further.
    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) anyerror!bool {
        _ = max_rows;
        const b = self(ptr);
        const lap = b.lapIn(.fill);
        defer b.lapOut(lap);
        if (b.clock) |c| c.chunk();
        try b.settle();
        const slot = if (b.slotOf(s)) |sl| sl else blk: {
            // not yet begun: a prompt the pool cannot hold now, even by spilling decoding streams, waits (the lane
            // host keeps the rounds going and asks again) instead of starving mid-pass
            // one larger than the whole pool can never fit: refused, never deferred forever (fail closed)
            if (b.runner.kvPool()) |p| if (b.runner.poolStreamPages(@min(s.prompt().len + xq.pool.slack() + 256, b.runner.context)) > p.capacity) {
                std.log.err("flash: a {d}-token prompt needs more pages than the whole KV pool ({d} a card): refused", .{ s.prompt().len, p.capacity });
                return error.PromptTooLong;
            };
            if (!b.admits(@intCast(s.prompt().len))) return false;
            const sl = b.freeSlot() orelse return error.NoFreeSlot;
            b.owners[sl] = s;
            errdefer {
                b.owners[sl] = null;
                b.runner.poolRelease(sl);
            }
            b.seq += 1;
            b.admitted[sl] = b.seq;
            b.poolPressure(.{ .slot = sl, .pages = b.runner.poolStreamPages(@min(s.prompt().len + xq.pool.slack() + 256, b.runner.context)) });
            b.fill_at[sl] = try b.beginSlot(s, sl);
            break :blk sl;
        };
        errdefer b.fill_at[slot] = null;
        const ids = s.prompt();
        var at = b.fill_at[slot] orelse return error.NotFilling;
        if (at < ids.len) {
            try b.runner.select(slot);
            at = try b.chunkSlot(s, slot, at);
            b.fill_at[slot] = at;
        }
        if (at < ids.len) return false;
        b.fill_at[slot] = null;
        try b.finishSlot(s, slot);
        return true;
    }

    /// prefillSlot's start: the slot reset, a kept state restored; the row the pass goes on from.
    fn beginSlot(b: *Lanes, s: *lanes.Stream, slot: u32) !usize {
        const ids = s.prompt();
        if (ids.len == 0 or ids.len + s.max_new + 17 > b.runner.context) return error.PromptTooLong;
        const r = b.runner;
        // the mapper maps the slot toward the prompt's end while the pass runs; each chunk (and a restore) waits only
        // for its own rows
        r.poolWant(slot, ids.len + xq.pool.slack());
        b.wtEnd(slot); // an earlier pass's copies out of this slot land before the reset writes it
        try r.select(slot);
        try r.reset();
        b.tapped = 0;
        b.tail = null;
        if (b.drafter) |d| {
            try d.use(slot);
            d.reset();
            b.prompt_skip = @intCast(ids.len -| xq.drafter.WIN);
        }
        s.cached = 0;
        var at: usize = 0;
        var host_tried = false;
        var source: ?*const Kept = null; // the write-through state this pass resumes (its slabs shared)
        b.wtPoll();
        if (b.snap_direct != .off) if (b.hostBest(keyOf(s))) |e| {
            // TF_FLASH_SNAP_DIRECT_HOST: a host state deeper than the store's (the store never holds the states
            // stored straight to host) is restored in place; the store's lookup is then released, not failed
            const store_at: u32 = if (s.reuse.saved) |saved| @as(*const Kept, @ptrCast(@alignCast(saved))).snap.at else 0;
            if (e.at > store_at) {
                host_tried = true;
                if (b.hostRestore(slot, e)) |k| {
                    at = e.at;
                    s.cached = e.at;
                    source = k;
                } else |_| {
                    try r.select(slot);
                    try r.reset();
                }
            } else if (b.host_keep) xq.pathRan("host_keep_store_wins");
        };
        if (b.host_keep and b.snap_direct == .off) if (b.hostKeepBest(keyOf(s))) |e| {
            // TF_FLASH_HOST_KEEP: the legacy tier's state when it is deeper than the store's, its host copy kept
            const store_at: u32 = if (s.reuse.saved) |saved| @as(*const Kept, @ptrCast(@alignCast(saved))).snap.at else 0;
            if (e.at > store_at) {
                host_tried = true;
                if (b.hostKeepRestore(slot, e, keyOf(s).len)) {
                    at = e.at;
                    s.cached = e.at;
                } else |_| {
                    try r.select(slot);
                    try r.reset();
                    if (b.drafter) |d| {
                        try d.use(slot);
                        d.reset();
                    }
                }
            } else xq.pathRan("host_keep_store_wins"); // the store's state is as deep: it resumes (the host copy stays)
        };
        if (host_tried and at > 0) {
            // restored from the host tier
        } else if (s.reuse.saved) |saved| { // a kept state of this prompt's prefix: the pass starts there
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
        } else if (b.snap_direct == .off and !b.host_keep) if (b.hostTake(slot, keyOf(s))) |at_host| { // no VRAM state: a demoted one, promoted back
            at = at_host;
            s.cached = at_host;
        };
        if (b.drafter != null) b.prompt_skip = @intCast((ids.len -| xq.drafter.WIN) -| at);
        b.wtBegin(s, slot, @intCast(at), source);
        // the stream's images through the tower and its M-RoPE layout for the chunks (none: text positions)
        try r.select(slot);
        try r.visBegin(ids, s.images);
        return at;
    }

    /// One chunk of slot `slot`'s prompt pass from row `at` (the slot selected); the row after it. Chunks are cut
    /// where the request's chunks and the cache's marks are, as a fresh pass cuts them.
    fn chunkSlot(b: *Lanes, s: *lanes.Stream, slot: u32, at: usize) !usize {
        const ids = s.prompt();
        const r = b.runner;
        if (s.isCancelled()) return error.Cancelled;
        r.taps_on = b.drafter != null;
        defer r.taps_on = false;
        if (b.drafter) |d| try d.use(slot);
        var end = xq.chunkEnd(at, ids.len);
        for (s.chunks) |cut| if (cut > at and cut < end) {
            end = cut;
        };
        for (s.reuse.marks) |mark| if (mark > at and mark < end) {
            end = mark;
        };
        try r.prompt(ids[at..end], end == ids.len);
        b.wtChunk(slot, @intCast(end)); // the chunk's settled rows to the host tier, on the copy engine behind it
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(end));
        return end;
    }

    /// prefillSlot's end: a sampled or structured stream's first-row logits kept.
    fn finishSlot(b: *Lanes, s: *lanes.Stream, slot: u32) !void {
        const r = b.runner;
        b.prompt_skip = 0;
        if (b.sess[slot]) |*x| x.draining = true; // its last copies land in the background (wtPoll)
        b.wtPoll();
        try r.select(slot);
        try r.visEnd(); // an image prompt's decode rows past its images: their position offset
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

    /// What the prompt cache store charges the device tier for a state at `at`: keepBytes, or HOST_CHARGE for a state
    /// TF_FLASH_SNAP_DIRECT_HOST stores straight to the host tier (it takes no VRAM).
    pub fn storeBytes(b: *const Lanes, at: u32) u64 {
        return snap_host.storeCharge(b.snap_direct, b.device_budget, b.keepBytes(at));
    }

    /// Whether keepSave stores a state at `at` straight to the host tier (the store's charge says the same).
    fn goesHost(b: *const Lanes, at: u32) bool {
        return snap_host.goesDirect(b.snap_direct, b.device_budget, b.keepBytes(at));
    }

    /// `s`'s slot standing at `at` prompt tokens, copied (its DFlash2 context too).
    pub fn keepSave(b: *Lanes, s: *const lanes.Stream, at: u32) !*Kept {
        const lap = b.lapIn(.cache);
        defer b.lapOut(lap);
        const slot = b.slotOf(s) orelse return error.UnknownStream;
        if (b.spilled[slot]) return error.StreamSpilled; // its pages are on the host tier: no state to copy (fail closed)
        if (b.goesHost(at)) {
            // in the write-through tier: the store keeps no entry (it charged HOST_CHARGE); a later prompt with this
            // prefix finds it in beginSlot by its prefix hash
            try b.wtKeep(s, slot, at);
            return error.KeptElsewhere;
        }
        const k = try b.gpa.create(Kept);
        errdefer b.gpa.destroy(k);
        k.* = .{ .snap = try b.runner.saveSlot(slot, at) };
        errdefer b.runner.dropSnap(k.snap);
        k.id = b.newId(false);
        k.key = snap_host.prefixHash(keyOf(s), at);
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
        if (k.st) |st| {
            const w = b.runner.wtier.?;
            if (!w.isDone(st.tickets)) w.wait(st.tickets) catch {}; // never free slabs a copy still writes
            st.deinit(&w.a, w.gpa);
            w.gpa.destroy(st);
            b.gpa.destroy(k);
            return;
        }
        b.runner.dropSnap(k.snap);
        if (k.ctx) |x| xq.freeAfterQueue(&b.runner.d, x);
        b.gpa.destroy(k);
    }

    /// The bytes a kept state takes on every rank together: the prompt cache's charge for it.
    fn keptBytes(b: *Lanes, k: *const Kept) u64 {
        const ctx: u64 = if (b.drafter != null) Drafter.ctxBytes() * b.runner.tp else 0;
        return b.runner.snapTotalBytes(k.snap.at) + ctx;
    }

    /// A new kept state's id; `host`: a state stored straight to the host tier (wtKeep), else a resident one
    /// (keepSave). TF_FLASH_HOST_KEEP: an id on a row no entry and no held state uses, so a new state never displaces a
    /// kept one on host_kept[ledger.row(id)]. The table's rows (snap_host.MAX_ROWS under the switch, Nov 26 review): a
    /// resident state never evicts a host state for a row (no free row: the next id, ledger.add refuses it and it
    /// stays VRAM-only, PATH-RAN host_keep_no_row); a host state at a full table takes the least recently used host
    /// state's row (makeRow, PATH-RAN host_keep_row_evict), the LRU among host states as insertHost's own rule. At
    /// 1,024 rows and a 32 GiB tier the byte budget binds first for any state above ~1,100 tokens a card. Off: the next
    /// id, as before.
    fn newId(b: *Lanes, host: bool) u32 {
        if (b.host_keep and b.ledger.enabled()) {
            if (host) {
                const before = b.ledger.ndropped;
                if (b.ledger.makeRow() and b.ledger.ndropped > before) {
                    xq.pathRan("host_keep_row_evict");
                    std.log.warn("flash: prompt cache host tier: the ledger's {d} rows are full: the least recently used host state gives its row to a new one", .{b.ledger.cap});
                }
                b.freeDropped();
            }
            var held: [snap_host.MAX_ROWS]bool = undefined;
            const cap = b.ledger.cap;
            for (b.host_kept[0..cap], held[0..cap]) |x, *h| h.* = x != null;
            if (b.ledger.freshId(b.next_kept, held[0..cap])) |id| {
                b.next_kept = id +% 1;
                return id;
            }
            if (!host) {
                xq.pathRan("host_keep_no_row");
                std.log.warn("flash: prompt cache host tier: no free ledger row ({d} rows): a new device state is kept VRAM-only (no host state is evicted for it)", .{cap});
            }
        }
        const id = b.next_kept;
        b.next_kept +%= 1;
        return id;
    }

    /// The host states the ledger dropped for room: their pinned buffers go back (before a new state's are made).
    fn freeDropped(b: *Lanes) void {
        for (b.ledger.takeDropped()) |gone| {
            const at = &b.host_kept[b.ledger.row(gone)];
            if (at.*) |old| if (old.id == gone) {
                if (b.host_keep) xq.pathRan("host_keep_lru_free"); // the budget's (or a full table's) LRU: the only way out
                b.keepFree(old);
                at.* = null;
            };
        }
    }

    /// The host tier's budget line (after each demotion and each write-through state).
    fn hostLine(b: *const Lanes) void {
        var held: usize = 0;
        for (b.host_kept) |x| held += @intFromBool(x != null);
        const st = b.ledger.stats;
        if (b.runner.wtier) |w| {
            const al = w.arenaLine();
            std.log.info("flash: prompt cache host tier: {d} states, arena {d} MiB of {d} MiB in slabs (kept by write-through {d}, demoted {d}, dropped and freed {d}, restored in place {d}, write-through stopped {d})", .{ held, al.used_mib, al.total_mib, st.stored, st.demotions, st.host_evictions, st.restores, b.wt_aborts });
            return;
        }
        std.log.info("flash: prompt cache host tier: {d} states, {d} MiB of {d} MiB (demoted {d}, dropped and freed {d})", .{ held, st.host_bytes >> 20, b.ledger.host_budget >> 20, st.demotions, st.host_evictions });
    }

    /// Room in the arena: the least recently used ready host state dropped and freed. False: none to drop.
    fn wtRoom(b: *Lanes) bool {
        return b.wtRoomBut(null);
    }

    /// wtRoom, never the state `keep` (a pass shares its slabs while it starts).
    fn wtRoomBut(b: *Lanes, keep: ?u32) bool {
        _ = b.ledger.dropOldestBut(keep) orelse return false;
        b.freeDropped();
        return true;
    }

    /// Landed copies: pending states become ready, finished passes let go of their chains, demoted device states
    /// free their buffers. Never waits.
    fn wtPoll(b: *Lanes) void {
        const w = b.runner.wtier orelse return;
        w.poll();
        for (b.host_kept) |x| if (x) |k| if (k.st) |st| if (b.ledger.find(k.id)) |e| if (!e.ready and w.isDone(st.tickets)) b.ledger.setReady(k.id);
        for (&b.sess, 0..) |*x, slot| if (x.*) |*ss| if (ss.draining and w.isDone(&w.slot_last[slot])) {
            ss.s.deinit(&w.a, w.gpa);
            x.* = null;
        };
        var i: usize = 0;
        while (i < b.deferred.items.len) {
            const d = b.deferred.items[i];
            if (w.isDone(&d.tickets)) {
                b.runner.dropSnap(d.snap);
                _ = b.deferred.swapRemove(i);
            } else i += 1;
        }
    }

    /// Slot `slot`'s pass is over for good (a new pass, a release): its copies fenced, its chains let go.
    fn wtEnd(b: *Lanes, slot: u32) void {
        const w = b.runner.wtier orelse return;
        if (b.sess[slot]) |*ss| {
            b.runner.wtFenceSlot(slot);
            ss.s.deinit(&w.a, w.gpa);
            b.sess[slot] = null;
        }
    }

    /// The pass's write-through stops (no room): what it kept stays; its copies land before its chains go.
    fn wtAbort(b: *Lanes, slot: u32, why: []const u8) void {
        b.wt_aborts += 1;
        std.log.warn("flash: prompt cache: slot {d}'s write-through stopped ({s}); its later marks are not kept", .{ slot, why });
        b.wtEnd(slot);
    }

    /// TF_FLASH_SNAP_DIRECT_HOST: a pass that will keep a host state (one of its planned marks goes to host) writes
    /// through from `at`: a restored host state's slabs shared (`source`), else the restored rows copied from the
    /// slot first (on the copy engine, behind the restore).
    fn wtBegin(b: *Lanes, s: *const lanes.Stream, slot: u32, at: u32, source: ?*const Kept) void {
        const w = b.runner.wtier orelse return;
        if (b.closing or b.snap_direct == .off) return;
        const wants = for (s.reuse.marks) |m| {
            if (m > at and b.goesHost(m)) break true;
        } else false;
        if (!wants) return;
        var plan: Arena.Plan = .init(w.gpa); // grown and freed by the arena's allocator (never b.gpa: Nov 26 panic)
        defer plan.deinit();
        // a demoted state (exact): its rows copied from the slot instead
        const src: ?*const Arena.State = if (source) |k| (if (k.st) |x| (if (x.exact) null else x) else null) else null;
        const keep: ?u32 = if (src != null) source.?.id else null;
        const sess = while (true) {
            break plan.begin(&w.a, &w.layout, at, src) catch |err| {
                if (err == error.ArenaFull and b.wtRoomBut(keep)) continue;
                b.wt_aborts += 1;
                std.log.warn("flash: prompt cache: slot {d}'s write-through did not start ({s})", .{ slot, @errorName(err) });
                return;
            };
        };
        var t: [4]u64 = undefined;
        const order: Wt.Order = if (src != null) .free_standing else .after_chunk;
        w.issue(.{ .slot = slot }, order, plan.items(), slot, &t) catch |err| {
            b.runner.wtFenceSlot(slot);
            var x = sess;
            x.deinit(&w.a, w.gpa);
            b.wt_aborts += 1;
            std.log.warn("flash: prompt cache: slot {d}'s write-through did not start ({s})", .{ slot, @errorName(err) });
            return;
        };
        b.sess[slot] = .{ .s = sess };
    }

    /// After a chunk: its settled rows, copied by the write-through list once an event behind the chunk's kernels
    /// fires. Nothing here waits.
    fn wtChunk(b: *Lanes, slot: u32, end: u32) void {
        const w = b.runner.wtier orelse return;
        const ss = &(b.sess[slot] orelse return);
        if (ss.draining) return;
        var plan: Arena.Plan = .init(w.gpa); // grown and freed by the arena's allocator (never b.gpa: Nov 26 panic)
        defer plan.deinit();
        while (true) {
            plan.chunk(&ss.s, &w.a, end) catch |err| {
                if (err == error.ArenaFull and b.wtRoom()) continue;
                return b.wtAbort(slot, @errorName(err));
            };
            break;
        }
        var t: [4]u64 = undefined;
        w.issue(.{ .slot = slot }, .after_chunk, plan.items(), slot, &t) catch |err| return b.wtAbort(slot, @errorName(err));
        b.wtPoll();
    }

    /// A host-bound state at the pass's mark `at`: the chains' settled prefix shared, the small parts copied on the
    /// compute list in the slot's order; a pending ledger entry until its copies land.
    fn wtKeep(b: *Lanes, s: *const lanes.Stream, slot: u32, at: u32) !void {
        if (b.closing) return error.Closing;
        if (b.drafter != null) return error.DirectHostWithDrafter; // a drafter's context lives on the device
        const w = b.runner.wtier orelse return error.NoWriteThrough;
        const key = snap_host.prefixHash(keyOf(s), at);
        if (b.ledger.findKey(key)) |e| {
            b.ledger.touch(e.id); // kept already (ready or landing)
            return;
        }
        const ss = &(b.sess[slot] orelse return error.NotWrittenThrough);
        if (ss.draining or ss.s.done != at) return error.NotWrittenThrough;
        const info = try b.runner.wtMarkInfo(slot);
        const fixed = w.fixedItems(info.ple, info.hpend);
        var plan: Arena.Plan = .init(w.gpa); // grown and freed by the arena's allocator (never b.gpa: Nov 26 panic)
        defer plan.deinit();
        const st = try w.gpa.create(Arena.State);
        errdefer w.gpa.destroy(st);
        st.* = while (true) {
            break plan.mark(&ss.s, &w.a, &fixed) catch |err| {
                if (err == error.ArenaFull and b.wtRoom()) continue;
                return err;
            };
        };
        st.hist = info.hist;
        st.hpend = info.hpend;
        w.issue(.{ .slot = slot }, .on_compute, plan.items(), slot, st.tickets) catch |err| {
            b.runner.wtFenceSlot(slot);
            st.deinit(&w.a, w.gpa);
            return err;
        };
        const id = b.newId(true);
        const outcome = b.ledger.addPending(id, key, at, st.bytes(&w.a));
        b.freeDropped();
        switch (outcome) {
            .demoted, .demoted_after_dropping => {},
            else => {
                w.wait(st.tickets) catch {};
                st.deinit(&w.a, w.gpa);
                return error.HostTierFull;
            },
        }
        const k = b.gpa.create(Kept) catch |err| {
            b.ledger.remove(id);
            w.wait(st.tickets) catch {};
            st.deinit(&w.a, w.gpa);
            return err;
        };
        k.* = .{ .snap = .{ .at = at, .bytes = 0, .tier = .host }, .id = id, .key = key, .st = st };
        const row = &b.host_kept[b.ledger.row(id)];
        if (row.*) |old| { // an older host state on the same row (ids 64 apart): out of the tier, not leaked
            b.ledger.remove(old.id);
            b.keepFree(old);
        }
        row.* = k;
        std.log.info("flash: prompt cache: {d} tokens kept by write-through ({d} MiB of slabs referenced; lands with the chunk's copies)", .{ at, st.bytes(&w.a) >> 20 });
        b.hostLine();
    }

    /// TF_FLASH_SNAP_DIRECT_HOST: the deepest ready host state standing after a prefix of `ids` (leaving a row to
    /// prefill), if it is held.
    fn hostBest(b: *const Lanes, ids: []const u32) ?snap_host.Entry {
        if (b.closing or !b.ledger.enabled()) return null;
        const e = b.ledger.deepestHost(ids) orelse return null;
        const k = b.host_kept[b.ledger.row(e.id)] orelse return null;
        if (k.id != e.id or k.st == null) return null;
        return e;
    }

    /// A host state copied H2D straight into `slot`'s pages; it stays in the tier for the next restore (and the
    /// pass's write-through shares its slabs). A failed restore frees it (the caller resets the slot and prefills);
    /// TF_FLASH_HOST_KEEP: only a failure in its copies does, one before them (the slot, its pages) keeps it.
    fn hostRestore(b: *Lanes, slot: u32, e: snap_host.Entry) !*const Kept {
        const row = &b.host_kept[b.ledger.row(e.id)];
        const k = row.* orelse return error.NotHeld;
        const st = k.st orelse return error.NotHeld;
        const t0 = nowNs();
        b.runner.wtRestorePrep(slot, st) catch |err| if (b.host_keep) {
            xq.pathRan("host_keep_restore_kept");
            std.log.warn("flash: prompt cache: restoring {d} tokens from the host tier failed before its copies ({s}); the state stays in the tier and the prompt prefills", .{ e.at, @errorName(err) });
            return err;
        } else {
            b.ledger.remove(e.id);
            row.* = null;
            b.keepFree(k);
            std.log.warn("flash: prompt cache: restoring {d} tokens from the host tier failed ({s}); the state is freed and the prompt prefills", .{ e.at, @errorName(err) });
            return err;
        };
        b.runner.wtRestoreCopy(slot, st) catch |err| {
            if (b.host_keep) xq.pathRan("host_keep_restore_freed");
            b.ledger.remove(e.id);
            row.* = null;
            b.keepFree(k);
            std.log.warn("flash: prompt cache: restoring {d} tokens from the host tier failed ({s}); the state is freed and the prompt prefills", .{ e.at, @errorName(err) });
            return err;
        };
        b.ledger.served(e.id);
        if (b.host_keep) xq.pathRan("host_keep_wt_restore");
        const ns = nowNs() - t0;
        const card = b.runner.snapBytes(e.at);
        std.log.info("flash: prompt cache: {d} tokens restored from the host tier in place, {d} MiB a card at most in {d:.0} ms ({d:.1} GB/s a card)", .{ e.at, card >> 20, @as(f64, @floatFromInt(ns)) / 1e6, @as(f64, @floatFromInt(card)) / @as(f64, @floatFromInt(@max(ns, 1))) });
        return k;
    }

    /// Under the switch, an evicted device state moves to the arena: its buffers copied out on the write-through
    /// list (no wait), freed once the copies land. False: no room (it is freed).
    fn wtOffer(b: *Lanes, k: *Kept) bool {
        const w = b.runner.wtier orelse return false;
        // every refusal takes the state out of the ledger (the caller frees it): a resident entry left behind kept its
        // row and its resident bytes for good (Nov 26 review), and enough of them fill the table so ledger.add and
        // addPending refuse every new state without a word
        if (k.ctx != null) return b.wtRefuse(k);
        if (b.keptAlready(k)) return false;
        const sref = xq.Runner.wtSnapRef(&k.snap);
        const fixed = w.fixedItems(k.snap.ple != null, k.snap.hlast[0] != null);
        var plan: Arena.Plan = .init(w.gpa); // grown and freed by the arena's allocator (never b.gpa: Nov 26 panic)
        defer plan.deinit();
        const st = w.gpa.create(Arena.State) catch return b.wtRefuse(k);
        st.* = while (true) {
            break plan.demotedState(&w.a, &w.layout, k.snap.at, &fixed) catch |err| {
                if (err == error.ArenaFull and b.wtRoom()) continue;
                w.gpa.destroy(st);
                return b.wtRefuse(k);
            };
        };
        st.hist = k.snap.hist;
        st.hpend = k.snap.hlast[0] != null;
        w.issue(.{ .snap = &sref }, .free_standing, plan.items(), null, st.tickets) catch {
            w.wait(st.tickets) catch {};
            st.deinit(&w.a, w.gpa);
            w.gpa.destroy(st);
            return b.wtRefuse(k);
        };
        switch (b.ledger.movePending(k.id, st.bytes(&w.a))) {
            .demoted => {},
            else => {
                w.wait(st.tickets) catch {};
                st.deinit(&w.a, w.gpa);
                w.gpa.destroy(st);
                return b.wtRefuse(k);
            },
        }
        var d: Deferred = .{ .snap = k.snap, .tickets = undefined };
        @memcpy(&d.tickets, st.tickets[0..4]);
        b.deferred.append(b.gpa, d) catch {
            w.wait(st.tickets) catch {};
            b.runner.dropSnap(k.snap);
        };
        k.snap = .{ .at = k.snap.at, .bytes = 0, .tier = .host };
        k.st = st;
        const row = &b.host_kept[b.ledger.row(k.id)];
        if (row.*) |old| {
            b.ledger.remove(old.id);
            b.keepFree(old);
        }
        row.* = k;
        b.hostLine();
        return true;
    }

    /// wtOffer's refusal: the state out of the ledger (its resident entry and bytes), false (keepDrop frees it).
    fn wtRefuse(b: *Lanes, k: *const Kept) bool {
        b.ledger.remove(k.id);
        return false;
    }

    /// VRAM -> pinned host, if the host budget takes it. False: the caller frees the state.
    fn hostOffer(b: *Lanes, k: *Kept) bool {
        if (b.closing or !b.ledger.enabled()) return false;
        if (b.runner.wtier != null) return b.wtOffer(k);
        if (b.keptAlready(k)) return false;
        const outcome = b.ledger.demote(k.id);
        // the older host states it dropped for room: their pinned buffers go back before this one's are made
        b.freeDropped();
        switch (outcome) {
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
        const at = &b.host_kept[b.ledger.row(k.id)];
        if (at.*) |old| { // an older host state on the same entry (ids 64 apart): out of the tier, not leaked
            b.ledger.remove(old.id);
            b.keepFree(old);
        }
        at.* = k;
        b.hostLine();
        return true;
    }

    /// TF_FLASH_HOST_KEEP: an evicted device state whose prefix the host tier already holds (a kept state a session
    /// restored and then kept again on the device): the tier's copy becomes the most recently used and this one is
    /// freed by the caller (out of the ledger here), so one prefix never takes two copies of host RAM.
    fn keptAlready(b: *Lanes, k: *const Kept) bool {
        if (!b.host_keep) return false;
        const e = b.ledger.findKey(k.key) orelse return false;
        if (e.id == k.id) return false;
        b.ledger.touch(e.id);
        b.ledger.remove(k.id);
        xq.pathRan("host_keep_dedup");
        return true;
    }

    /// TF_FLASH_HOST_KEEP, the legacy tier (no write-through): the deepest ready host state standing after a prefix of
    /// `ids` that leaves a row to prefill, if it is held as a host-tier snapshot.
    fn hostKeepBest(b: *const Lanes, ids: []const u32) ?snap_host.Entry {
        if (b.closing or !b.ledger.enabled()) return null;
        const e = b.ledger.deepestHost(ids) orelse return null;
        const k = b.host_kept[b.ledger.row(e.id)] orelse return null;
        if (k.id != e.id or k.st != null or k.snap.tier != .host) return null;
        return e;
    }

    /// TF_FLASH_HOST_KEEP: a legacy host-tier state copied H2D straight into `slot`'s pages, no promotion: its host
    /// copy stays for the next restore (the most recently used). A restore that fails before its copies (the slot, its
    /// pages: nothing read, nothing the state's fault) keeps the state, untouched, so LRU stays the only eviction; one
    /// whose copies failed, or a state with no drafter context to restore, frees it (Nov 26 review). Either way the
    /// caller resets the slot and goes on from the store's state or prefills.
    fn hostKeepRestore(b: *Lanes, slot: u32, e: snap_host.Entry, len: usize) !void {
        const row = &b.host_kept[b.ledger.row(e.id)];
        const k = row.* orelse return error.NotHeld;
        if (k.id != e.id) return error.NotHeld;
        const t0 = nowNs();
        b.runner.restoreSlotKeptPrep(slot, &k.snap) catch |err| {
            xq.pathRan("host_keep_restore_kept");
            std.log.warn("flash: prompt cache host tier: restoring the state at {d} tokens failed before its copies ({s}); it stays in the tier and the prompt goes on without it", .{ e.at, @errorName(err) });
            return err;
        };
        b.runner.restoreSlotKeptCopy(&k.snap) catch |err| {
            xq.pathRan("host_keep_restore_freed");
            b.ledger.remove(e.id);
            row.* = null;
            b.keepFree(k);
            std.log.warn("flash: prompt cache host tier: restoring the state at {d} tokens failed in its copies ({s}); it is freed and the prompt goes on without it", .{ e.at, @errorName(err) });
            return err;
        };
        if (b.drafter) |d| d.restoreCtx(slot, k.ctx orelse return b.hostKeepDrop(row, k, error.NoContext), k.range) catch |err| return b.hostKeepDrop(row, k, err);
        b.ledger.served(e.id);
        xq.pathRan("host_keep_take");
        const ns = nowNs() - t0;
        const card = b.runner.snapBytes(e.at);
        std.log.info("flash: prompt cache host tier: restored the state at {d} of {d} tokens (kept: the host copy stays; {d} MiB a card at most in {d:.0} ms, {d:.1} GB/s a card; restores served {d})", .{ e.at, len, card >> 20, @as(f64, @floatFromInt(ns)) / 1e6, @as(f64, @floatFromInt(card)) / @as(f64, @floatFromInt(@max(ns, 1))), b.ledger.stats.restores });
    }

    /// hostKeepRestore's drafter-context failure: the state freed (ledger, row, buffers), `err` returned.
    fn hostKeepDrop(b: *Lanes, row: *?*Kept, k: *Kept, err: anyerror) anyerror {
        xq.pathRan("host_keep_restore_freed");
        b.ledger.remove(k.id);
        row.* = null;
        b.keepFree(k);
        std.log.warn("flash: prompt cache host tier: restoring the state at {d} tokens failed in its drafter context ({s}); it is freed", .{ k.snap.at, @errorName(err) });
        return err;
    }

    /// A host-tier state standing after a prefix of `ids`, promoted and restored into `slot`: the prefill goes on from
    /// its `at`. Null: no host state matches (or the promotion failed and the caller prefills from 0). Never a state
    /// at the prompt's end (at == ids.len leaves no row to compute the first token's logits: fn-hostdeep's deepest
    /// first made it the first one tried; Nov 26 review), as the store's restore and deepestHost already require.
    fn hostTake(b: *Lanes, slot: u32, ids: []const u32) ?u32 {
        if (b.closing or !b.ledger.enabled()) return null;
        var marks: [snap_host.MAX_ROWS]u32 = undefined;
        var n: usize = 0;
        for (b.ledger.entries[0..b.ledger.len]) |e| {
            // a host state at exactly this prompt's length: logged each time it is skipped (hashed only then)
            if (e.host and e.at == ids.len and e.key == snap_host.prefixHash(ids, e.at)) std.log.info("flash: prompt cache host tier: a state at the prompt's full length ({d} tokens) is not restored (no chunk would run): the prompt prefills from a shorter state or from 0", .{ids.len});
            if (!e.host or e.at == 0 or e.at >= ids.len) continue; // at < ids.len, as the VRAM path: a state at the prompt's end leaves no chunk to run, and restoreSlot4 does not set the last token (the first draw would read 0)
            marks[n] = e.at;
            n += 1;
        }
        std.mem.sort(u32, marks[0..n], {}, std.sort.asc(u32));
        // one pass over the ids: the hash after each candidate depth; then the deepest match is restored first (Nov 26:
        // the first match in ascending order restored the shallowest state and re-prefilled the rest)
        var keys: [snap_host.MAX_ROWS]u64 = undefined;
        var h = std.hash.Wyhash.init(0);
        var done: u32 = 0;
        for (marks[0..n], 0..) |m, i| {
            h.update(std.mem.sliceAsBytes(ids[done..m]));
            done = m;
            var probe = h;
            probe.update(std.mem.asBytes(&m));
            keys[i] = probe.final();
        }
        // TF_FLASH_HOST_SHALLOW=1: the old order (shallowest first), for an A/B (read once at open: 0 or unset is off)
        const shallow = b.host_shallow;
        for (0..n) |t| {
            const i = if (shallow) t else n - 1 - t;
            const m = marks[i];
            const e = b.ledger.findHost(keys[i]) orelse continue;
            const k = b.host_kept[b.ledger.row(e.id)] orelse continue;
            if (k.id != e.id) continue;
            if (b.ledger.promote(e.id) != .promoted) continue;
            b.runner.promoteSnap(&k.snap) catch {
                b.ledger.remove(e.id);
                return null;
            };
            b.restoreKept(slot, k) catch {
                b.ledger.remove(e.id);
                b.host_kept[b.ledger.row(e.id)] = null; // freed here: no entry may point at it
                b.keepFree(k);
                return null;
            };
            b.ledger.remove(e.id); // restored: the promoted buffers and the host bytes are done
            b.host_kept[b.ledger.row(e.id)] = null;
            b.keepFree(k);
            std.log.info("flash: prompt cache host tier: restored the state at {d} of {d} tokens ({d} host states matched by depth, {s} first)", .{ m, ids.len, n, if (shallow) "shallowest" else "deepest" });
            return m;
        }
        return null;
    }

    /// Frees every host-tier state (the lane host is closing: nothing is demoted, the pinned RAM goes back).
    pub fn hostTierFree(b: *Lanes) void {
        b.closing = true;
        if (b.runner.wtier) |w| w.waitAll() catch {};
        for (&b.host_kept) |*slot_k| if (slot_k.*) |k| {
            b.keepFree(k);
            slot_k.* = null;
        };
        b.ledger.clear();
        if (b.runner.wtier) |w| {
            for (&b.sess) |*x| if (x.*) |*ss| {
                ss.s.deinit(&w.a, w.gpa);
                x.* = null;
            };
            for (b.deferred.items) |d| b.runner.dropSnap(d.snap);
            b.deferred.deinit(b.gpa);
            b.deferred = .empty;
        }
    }

    fn restoreKept(b: *Lanes, slot: u32, k: *const Kept) !void {
        try b.runner.restoreSlot(slot, @constCast(&k.snap));
        if (b.drafter) |d| try d.restoreCtx(slot, k.ctx orelse return error.NoContext, k.range);
    }

    fn freeSlot(b: *const Lanes) ?u32 {
        var k: u32 = b.slots;
        while (k > 0) {
            k -= 1;
            if (b.owners[k] == null and !b.dead[k]) return k;
        }
        return null;
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const b = self(ptr);
        const lap = b.lapIn(.fill);
        defer b.lapOut(lap);
        if (b.clock) |c| c.chunk();
        try b.settle();
        const slot = b.slotOf(s) orelse (b.freeSlot() orelse return error.NoFreeSlot);
        b.owners[slot] = s;
        errdefer {
            b.owners[slot] = null;
            b.runner.poolRelease(slot);
        }
        b.seq += 1;
        b.admitted[slot] = b.seq;
        b.poolPressure(.{ .slot = slot, .pages = b.runner.poolStreamPages(@min(s.prompt().len + xq.pool.slack() + 256, b.runner.context)) });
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
        const lap = b.lapIn(.first);
        defer b.lapOut(lap);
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
        const lap = b.lapIn(.queue);
        defer b.lapOut(lap);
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
        if (windows.len == 0 or windows.len > xq.MAX_SLOTS or windows.len != out.len) return error.BadWindows;
        const lap = b.lapIn(.pre);
        defer b.lapOut(lap);
        try b.settle();
        try b.poolBetween();
        var wins: [xq.MAX_SLOTS]xq.Runner.Win = undefined;
        var total: usize = 0;
        for (windows, 0..) |w, i| {
            const rows = w.rows();
            if (total + rows > xq.MAX_ROWS) return error.WindowTooWide;
            const slot = b.slotOf(w.stream) orelse return error.UnknownStream;
            const ids = b.ids[total..][0..rows];
            ids[0] = w.pending;
            // the head's held drafts first (drafts()), then any the host knows
            if (w.held > b.runner.nheld[slot]) return error.HeldDrafts;
            @memcpy(ids[1..][0..w.held], b.runner.held[slot][0..w.held]);
            @memcpy(ids[1 + w.held ..], w.tokens);
            if (b.copy != .off and w.tokens.len > 0) xq.pathRan("srv_copy_window"); // host tokens: a copy (or forced rows)
            b.wcopy[i] = b.copy != .off and w.tokens.len > 0;
            wins[i] = .{ .slot = slot, .ids = ids, .parents = w.parents };
            b.wslots[i] = wins[i].slot;
            b.wfirst[i] = @intCast(total);
            b.widths[i] = @intCast(rows);
            if (rows > xq.MTP_DRAFTS_DEFAULT + 1) xq.pathRan("srv_mtp_wide"); // a window past today's 4 rows (TF_FLASH_MTP_K > 3)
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
        // TF_FLASH_LOGIT_ROWS: the rows of the windows that read logits on the host (every other row's stays on the
        // cards; rowLogits refuses one)
        r.logit_mask = null;
        defer r.logit_mask = null;
        if (b.logit_sel and r.want_logits and total <= 64) {
            var m: u64 = 0;
            for (windows, 0..) |w, i| if (w.stream.sampling != null or w.masks.len > 0) {
                for (0..b.widths[i]) |j| m |= @as(u64, 1) << @intCast(b.wfirst[i] + j);
            };
            r.logit_mask = m;
        }
        if (b.clock) |c| {
            var running: usize = 0;
            for (0..b.slots) |i| running += @intFromBool(b.owners[i] != null and !b.spilled[i] and b.fill_at[i] == null);
            c.roundStart(@intCast(total), @intCast(windows.len), b.wslots[0..windows.len], &b.admitted, running, r.want_logits);
        }
        const t0 = xq.now();
        const ple0 = if (r.timing) r.pleGatherNs() else 0;
        try r.verifyMulti(wins[0..windows.len]);
        if (b.clock) |c| {
            c.roundForward();
            c.mark(.post);
        }
        if (r.timing) {
            const t1 = xq.now();
            const k = @min(total, xq.MAX_ROWS);
            const pms = @as(f64, @floatFromInt(r.pleGatherNs() - ple0)) / 1e6;
            b.tple[k] += pms;
            b.tple_max[k] = @max(b.tple_max[k], pms);
            b.tv[k] += t1 - t0;
            if (b.tlast > 0 and t0 - b.tlast < 1.0) b.tg[k] += t0 - b.tlast;
            b.tn[k] += 1;
            b.tlast = t1;
            b.trounds += 1;
            // every 256 rounds, then the counters start over: each print covers only its own rounds
            if (b.trounds % 256 == 0) for (1..xq.MAX_ROWS + 1) |n| if (b.tn[n] > 0)
                std.log.info("flash: rounds of {d} rows: {d}, verify {d:.2} ms (PLE gather {d:.2} ms, largest {d:.2}), between {d:.2} ms", .{ n, b.tn[n], b.tv[n] * 1e3 / @as(f64, @floatFromInt(b.tn[n])), b.tple[n] / @as(f64, @floatFromInt(b.tn[n])), b.tple_max[n], b.tg[n] * 1e3 / @as(f64, @floatFromInt(b.tn[n])) });
            if (b.trounds % 256 == 0) if (r.pleProbe()) |pp| std.log.info("flash: PLE rows {d}, {d:.1}% fully in the page cache ({d} pages read from disk); gather calls <0.1/<0.5/<1/<2/<5/>=5 ms: {d}/{d}/{d}/{d}/{d}/{d}", .{ pp.rows, 100.0 * @as(f64, @floatFromInt(pp.hit)) / @as(f64, @floatFromInt(@max(pp.rows, 1))), pp.missed, pp.hist[0], pp.hist[1], pp.hist[2], pp.hist[3], pp.hist[4], pp.hist[5] });
            if (b.trounds % 256 == 0) {
                b.tv = @splat(0);
                b.tg = @splat(0);
                b.tn = @splat(0);
                b.tple = @splat(0);
                b.tple_max = @splat(0);
                r.pleProbeReset();
            }
        }
        b.tapped = windows.len;
        // structured greedy rows: their tokens among their grammars' on the device, all in one pass
        var nm: usize = 0;
        var mwords: usize = 0;
        for (windows, 0..) |w, i| if (w.masks.len > 0 and w.stream.sampling == null) {
            const words = w.masks.len / b.widths[i];
            if (mwords != 0 and words != mwords) return error.BadMasks;
            mwords = words;
            const bits = b.mask_bits orelse try b.gpa.alloc(u32, xq.MAX_ROWS * xq.MASK_WORDS);
            b.mask_bits = bits;
            if (words > xq.MASK_WORDS) return error.BadMasks;
            for (0..b.widths[i]) |j| {
                b.mask_rows[nm] = b.wfirst[i] + @as(u32, @intCast(j));
                @memcpy(bits[nm * words ..][0..words], w.masks[j * words ..][0..words]);
                nm += 1;
            }
        };
        var mtok: [xq.MAX_ROWS]u32 = undefined;
        if (nm > 0) try r.argmaxMasked(b.mask_rows[0..nm], b.mask_bits.?[0 .. nm * mwords], mwords, &mtok);
        // TF_FLASH_PICK_THREADS: every row the loop below may draw with `pick` drawn first, on the pool's threads
        // (rows the rejection rule takes are left to the loop, which draws any it then needs in order)
        // TF_SRV_DRAW_PAR: the rows the rejection rule decides too (their targets, and their draws after a rejection)
        const pre = if (b.pick_threads > 0 and r.want_logits) (if (b.draw_par) try b.preDrawAll(windows) else try b.preDraw(windows)) else 0;
        var mi: usize = 0;
        var row: u32 = 0;
        for (windows, out, 0..) |w, o, i| {
            const words = if (w.masks.len > 0) w.masks.len / b.widths[i] else 0;
            // sampled chain windows with head drafts that carry records: the rejection rule (xpu_flash_spec.zig) to the
            // first rejection; rows after it, the bonus row and host tokens: the stream's keyed draw
            var live = w.parents == null and words == 0 and if (w.stream.sampling) |sp| spec.applies(sp) else false;
            for (0..b.widths[i]) |j| {
                if (live and j < w.held) {
                    const rec = &b.runner.held_rec[b.wslots[i]][j];
                    if (rec.n > 0) {
                        const sp = w.stream.sampling.?;
                        var dist: *const spec.Dist = &b.dist;
                        if (pre > 0 and b.draw_par and b.wide.?.dhave[row]) { // preDrawAll's target of this row
                            try b.wide.?.dres[row];
                            dist = &b.wide.?.dists[row];
                        } else try spec.target(try r.rowLogits(row), sp, &b.dist);
                        const d = b.ids[b.wfirst[i] + 1 + j];
                        xq.pathRan("spec_decide");
                        const t = try spec.decide(dist, d, rec, sp, w.positions[j]);
                        o.sampled[j] = t;
                        b.spec_rows += 1;
                        if (t == d) b.spec_kept += 1 else live = false;
                        row += 1;
                        continue;
                    }
                }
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
                if (pre > 0 and b.picker.?.have[row]) {
                    o.sampled[j] = try b.picker.?.got[row];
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
        b.vrounds += 1;
        b.poolPressure(null);
    }

    /// TF_FLASH_PICK_THREADS: the host draws of a verify's sampled rows, each `pick` on its own row's logits at its
    /// own position, split across the pool's threads; the rows taken are flagged in picker.have. The rows of a chain
    /// window that the rejection rule decides (a held draft with a record) are skipped. Returns the rows drawn.
    fn preDraw(b: *Lanes, windows: []const be.Window) !usize {
        if (b.picker == null) {
            const p = try b.gpa.create(Picker);
            p.* = .{ .threaded = .init(std.heap.page_allocator, .{ .async_limit = .limited(b.pick_threads - 1) }) };
            b.picker = p;
        }
        const p = b.picker.?;
        @memset(&p.have, false);
        var n: usize = 0;
        var row: u32 = 0;
        for (windows, 0..) |w, i| {
            const words = if (w.masks.len > 0) w.masks.len / b.widths[i] else 0;
            const sp = w.stream.sampling orelse {
                row += b.widths[i];
                continue;
            };
            const live = w.parents == null and words == 0 and spec.applies(sp);
            for (0..b.widths[i]) |j| {
                defer row += 1;
                if (words > 0) continue;
                if (live and j < w.held and b.runner.held_rec[b.wslots[i]][j].n > 0) continue;
                p.list[n] = .{ .row = row, .position = w.positions[j], .sp = sp };
                n += 1;
            }
        }
        if (n < 2) return 0;
        xq.pathRan("srv_pick_par");
        const parts = @min(b.pick_threads, n);
        var group: std.Io.Group = .init;
        const io = p.threaded.io();
        defer group.cancel(io);
        for (1..parts) |k| group.async(io, Picker.run, .{ p, b, p.list[n * k / parts .. n * (k + 1) / parts] });
        Picker.run(p, b, p.list[0 .. n / parts]);
        try group.await(io);
        return n;
    }

    /// TF_SRV_DRAW_PAR: preDraw's rows and the rows it leaves to the loop's rejection rule (a held draft with a
    /// record), every one on the pool's threads (Wide.run); the rule's targets in wide.dists, the draws in the
    /// picker's got as preDraw leaves them. Returns the rows taken (0: fewer than two, the loop draws as before).
    fn preDrawAll(b: *Lanes, windows: []const be.Window) !usize {
        if (b.picker == null) {
            const p = try b.gpa.create(Picker);
            p.* = .{ .threaded = .init(std.heap.page_allocator, .{ .async_limit = .limited(b.pick_threads - 1) }) };
            b.picker = p;
        }
        if (b.wide == null) {
            const x = try b.gpa.create(Wide);
            x.* = .{};
            b.wide = x;
        }
        const p = b.picker.?;
        const x = b.wide.?;
        @memset(&p.have, false);
        @memset(&x.dhave, false);
        var n: usize = 0;
        var nrec: usize = 0;
        var row: u32 = 0;
        for (windows, 0..) |w, i| {
            const words = if (w.masks.len > 0) w.masks.len / b.widths[i] else 0;
            const sp = w.stream.sampling orelse {
                row += b.widths[i];
                continue;
            };
            const live = w.parents == null and words == 0 and spec.applies(sp);
            for (0..b.widths[i]) |j| {
                defer row += 1;
                if (words > 0) continue;
                const rec = live and j < w.held and b.runner.held_rec[b.wslots[i]][j].n > 0;
                x.list[n] = .{ .row = row, .position = w.positions[j], .sp = sp, .rec = rec };
                n += 1;
                nrec += @intFromBool(rec);
            }
        }
        if (n < 2) return 0;
        if (nrec > 0) xq.pathRan("srv_draw_par");
        const parts = @min(b.pick_threads, n);
        var group: std.Io.Group = .init;
        const io = p.threaded.io();
        defer group.cancel(io);
        for (1..parts) |k| group.async(io, Wide.run, .{ x, b, x.list[n * k / parts .. n * (k + 1) / parts] });
        Wide.run(x, b, x.list[0 .. n / parts]);
        try group.await(io);
        return n;
    }

    // ------------------------------------------------------------------ the KV pool's spills

    /// Whether a prompt of `prompt` tokens can start now: its pages free beside the running streams' needs, or
    /// freeable by spilling them within the host budget. (The lane host's admission thread asks; it reads the
    /// pool's atomics and this engine's bookkeeping, which only move between rounds.)
    pub fn admits(b: *const Lanes, prompt: u32) bool {
        const p = b.runner.kvPool() orelse return true;
        const want = b.runner.poolStreamPages(@min(prompt + xq.pool.slack() + 256, b.runner.context));
        if (want > p.capacity) return false;
        const used = b.poolUsed(want);
        if (used <= p.capacity) return true;
        // the shortfall must come from running streams, and their pages must fit the host budget
        const short: u64 = used - p.capacity;
        var spillable: u64 = 0; // decoding streams only: a filling one is never a victim
        for (0..b.slots) |i| if (b.owners[i] != null and !b.spilled[i] and b.fill_at[i] == null) {
            spillable += b.needPages(@intCast(i));
        };
        return short <= spillable and b.spillBytes() + short * xq.pool.PAGE * 4 <= b.spill_budget;
    }

    /// Pages a card slot `slot`'s stream needs for its next 256 tokens; a filling one, for its whole prompt (its
    /// pass cannot pause for room: a filling stream is never a victim).
    fn needPages(b: *const Lanes, slot: u32) usize {
        var at: usize = b.runner.posOf(slot);
        if (b.fill_at[slot] != null) if (b.owners[slot]) |s| {
            at = @max(at, s.prompt().len);
        };
        return b.runner.poolStreamPages(@min(at + 256 + xq.pool.slack(), b.runner.context));
    }

    /// Pages the running streams need soon plus the pages spills in flight still hold, against the capacity.
    fn poolShort(b: *const Lanes, extra: usize) bool {
        const p = b.runner.kvPool() orelse return false;
        return b.poolUsed(extra) > p.capacity;
    }

    fn poolUsed(b: *const Lanes, extra: usize) usize {
        const p = b.runner.kvPool() orelse return 0;
        var used: usize = extra;
        for (0..b.slots) |i| {
            if (b.owners[i] == null) continue;
            // running: its next 256 tokens; spilling (marked or copying out) or coming back: every page it holds
            // or is taking, plus that
            if (!b.spilled[i]) used += b.needPages(@intCast(i)) else switch (p.state(i)) {
                .out_req, .out_working, .in_req, .in_working, .in_done, .failed, .lost => used += @max(p.spill_pages[i], b.needPages(@intCast(i))),
                .none => used += b.needPages(@intCast(i)), // marked, not handed over yet: still mapped
                .out => {},
            }
        }
        return used;
    }

    /// Pinned host the spills hold or are about to (marked ones by their soon need, sized at copy-out).
    fn spillBytes(b: *const Lanes) u64 {
        const p = b.runner.kvPool() orelse return 0;
        var n: u64 = 0;
        for (0..b.slots) |i| if (b.spilled[i]) {
            const pages: u64 = switch (p.state(i)) {
                .out, .in_req, .in_working => p.spill_pages[i],
                else => @max(p.spill_pages[i], b.needPages(@intCast(i))),
            };
            n += pages * xq.pool.PAGE * 4;
        };
        return n;
    }

    /// Between rounds (verify's start, after settle): last round's victims to the mapper once the cards are done
    /// with them; streams the mapper brought back run again; the oldest spilled stream asked back if it fits.
    fn poolBetween(b: *Lanes) !void {
        b.wtPoll(); // write-through states that landed become ready (never waits)
        const p = b.runner.kvPool() orelse return;
        var marked = false;
        for (0..b.slots) |i| marked = marked or b.spill_mark[i];
        if (marked) {
            try b.runner.syncAll();
            for (0..b.slots) |i| if (b.spill_mark[i]) {
                b.spill_mark[i] = false;
                b.runner.wtFenceSlot(@intCast(i)); // write-through copies out of its pages land first
                p.spillRequest(i);
            };
        }
        var oldest: ?usize = null;
        for (0..b.slots) |i| {
            if (!b.spilled[i]) continue;
            switch (p.state(i)) {
                .in_done => {
                    p.resumed(i);
                    b.spilled[i] = false;
                    b.resumed_at[i] = b.vrounds;
                    if (b.owners[i]) |s| s.paused = false;
                    std.log.info("flash: slot {d} back from the host tier at {d} tokens", .{ i, b.runner.posOf(@intCast(i)) });
                },
                .out => if (oldest == null or b.spill_seq[i] < b.spill_seq[oldest.?]) {
                    oldest = i;
                },
                .failed => { // refused before any page left: it runs on where it is
                    p.acknowledge(i);
                    b.spilled[i] = false;
                    b.resumed_at[i] = b.vrounds;
                    if (b.owners[i]) |s| s.paused = false;
                    std.log.warn("flash: slot {d}'s spill was refused: it stays on the cards", .{i});
                },
                .lost => if (b.owners[i]) |s| { // pages gone: it cannot go on; it ends with an error, released next sweep
                    s.paused = false;
                    s.finished = true;
                    s.reason = .@"error";
                    s.problem = "the KV pool lost this stream's caches while moving them to or from host memory";
                    std.log.err("flash: slot {d}'s caches were lost in a spill: its request ends with an error", .{i});
                },
                else => {},
            }
        }
        // one resume at a time, with 64 pages of margin over everything the running streams need soon
        if (oldest) |i| {
            var busy = false;
            for (0..b.slots) |j| busy = busy or (b.spilled[j] and (p.state(j) == .in_req or p.state(j) == .in_working));
            if (!busy and !b.poolShort(p.spill_pages[i] + 64)) p.resumeRequest(i);
        }
    }

    /// The decode thread guarantees the next rounds' need: while it would not fit, the coldest running stream is
    /// paused and marked (spilled at the next verify, or at once when `now`: between rounds, before a prompt).
    /// `extra`: pages a prompt about to start needs. Never the last running stream, never `keep`.
    fn poolPressure(b: *Lanes, starting: ?struct { slot: u32, pages: usize }) void {
        const p = b.runner.kvPool() orelse return;
        const extra: usize = if (starting) |st| st.pages else 0;
        while (b.poolShort(extra)) {
            var running: usize = 0;
            for (0..b.slots) |i| running += @intFromBool(b.owners[i] != null and !b.spilled[i]);
            if (running <= 1 and starting == null) return;
            const v = b.victim(if (starting) |st| st.slot else null) orelse return;
            if (b.spillBytes() + @as(u64, b.needPages(@intCast(v))) * xq.pool.PAGE * 4 > b.spill_budget) {
                std.log.warn("flash: the KV pool is short and the host spill budget ({d} GiB) is full: streams wait for pages", .{b.spill_budget >> 30});
                return;
            }
            const s = b.owners[v].?;
            s.paused = true;
            b.spilled[v] = true;
            b.seq += 1;
            b.spill_seq[v] = b.seq;
            if (starting != null) {
                // between rounds already: the cards finish its last kernels, then the mapper takes it
                b.runner.syncAll() catch |e| std.log.err("flash: spill sync: {s}", .{@errorName(e)});
                p.spillRequest(v);
            } else b.spill_mark[v] = true;
            std.log.info("flash: the KV pool is short: slot {d} ({d} tokens, a {d}-token prompt) goes to the host tier", .{ v, b.runner.posOf(@intCast(v)), s.prompt().len });
        }
    }

    /// The coldest running stream: least recently served, then youngest; one back within 32 rounds only if no
    /// other. Null: none (all paused, or only `keep`).
    fn victim(b: *const Lanes, keep: ?u32) ?usize {
        var best: ?usize = null;
        var best_key: [3]u64 = undefined;
        for (0..b.slots) |i| {
            const s = b.owners[i] orelse continue;
            if (b.spilled[i] or b.fill_at[i] != null or (keep != null and keep.? == i)) continue; // never a filling one
            const recent: u64 = @intFromBool(b.resumed_at[i] != 0 and b.vrounds - b.resumed_at[i] < 32);
            const key = [3]u64{ recent, s.served orelse 0, std.math.maxInt(u64) - b.admitted[i] };
            if (best == null or std.mem.order(u64, &key, &best_key) == .lt) {
                best = i;
                best_key = key;
            }
        }
        return best;
    }

    /// Each window keeps a root path (a prefix of its chain, or a path down its tree).
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const b = self(ptr);
        const lap = b.lapIn(.keep);
        defer b.lapOut(lap);
        if (windows.len != b.count or paths.len != b.count) return error.NothingToKeep;
        for (paths) |p| if (p.len == 0) return error.NothingToKeep;
        b.count = 0;
        try b.keepRows(paths);
        if (b.clock) |c| {
            var t: u64 = 0;
            for (paths) |p| t += p.len;
            c.kept(t);
            if (c.sync) {
                xq.pathRan("srv_laps_sync");
                try b.runner.syncAll();
            }
        }
    }

    /// The MTP head: every request's kept rows (or its prompt's last row) absorbed in one pass, then each holds its
    /// drafts for the next round. Without the head: an attached drafter drafts through lanes.drafted.Drafted.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const b = self(ptr);
        const lap = b.lapIn(.draft);
        defer b.lapOut(lap);
        if (!b.runner.hasHead()) {
            for (requests) |q| if (q.depth > 0) return error.DraftNotAttached;
            return;
        }
        if (b.clock) |c| for (requests) |q| if (q.depth > 0) c.note(timing.Key.head);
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
            // a sampled stream the verify's rejection rule covers drafts from the head's distribution; every other one
            // (greedy, structured, top_k 0 or > 256) its argmax, which exact match verifies at least as well
            var samp: ?xq.Runner.Samp = null;
            if (q.stream.sampling) |sp| if (spec.applies(sp) and q.stream.grammar == null) {
                samp = .{ .seed = sp.seed, .temperature = @floatCast(sp.temperature), .top_k = sp.top_k, .top_p = @floatCast(sp.top_p), .min_p = @floatCast(sp.min_p) };
            };
            reqs[i] = .{ .slot = slot, .kept = kept, .follow = q.follow, .first = first, .start = q.start, .depth = q.depth, .samp = samp, .copied = q.copied };
            // past today's 3 drafts: lone greedy (TF_FLASH_MTP_K), sampled (TF_FLASH_MTP_K_SAMPLED), shared (_SHARED)
            if (b.runner.timing) b.st_depth[slot][@min(q.depth, xq.MAXD - 1)] += 1;
            if (q.depth > xq.MTP_DRAFTS_DEFAULT) {
                if (q.stream.sampling != null) xq.pathRan("srv_mtp_sampled_deep") else if (requests.len > 1) xq.pathRan("srv_mtp_shared_deep") else xq.pathRan("srv_mtp_lone_deep");
            }
        }
        try b.runner.drafts(reqs[0..requests.len]);
        if (b.clock) |c| if (c.sync) {
            xq.pathRan("srv_laps_sync");
            try b.runner.syncAll();
        };
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const b = self(ptr);
        const lap = b.lapIn(.release);
        defer b.lapOut(lap);
        b.settle() catch {};
        const slot = b.slotOf(s) orelse return;
        if (b.st_rounds[slot] > 0) {
            const n: f64 = @floatFromInt(b.st_rounds[slot]);
            // fn-depth: the depths its head requests asked ("depths asked d:n ..."; 0: absorb only, a copy's round)
            var hb: [256]u8 = undefined;
            var hw = std.Io.Writer.fixed(&hb);
            for (b.st_depth[slot], 0..) |c, dd| if (c > 0) hw.print(" {d}:{d}", .{ dd, c }) catch {};
            std.log.info("flash: mtp stream (slot {d}, {s}): {d} rounds, {d:.3} tokens a round, {d:.3} rows a round, {d} rounds past 4 rows (drafts at most {d}); depths asked{s}", .{ slot, if (s.sampling != null) "sampled" else "greedy", b.st_rounds[slot], @as(f64, @floatFromInt(b.st_kept[slot])) / n, @as(f64, @floatFromInt(b.st_rows[slot])) / n, b.st_deep[slot], xq.mtp_drafts, hw.buffered() });
            // fn-adapt3: Rule.adapt's cost ledger since boot (lone greedy rounds; a round is left out when a graph was
            // recorded or a shape ran eager in it)
            if (b.depth_adapt and s.sampling == null) std.log.info("flash: adapt ledger: {d} rounds kept, {d} left out (a graph recorded or a shape run eager in the round), {d} home refreshes since boot", .{ adapt_ledger[0], adapt_ledger[1], adapt_ledger[2] });
            // fn-copyfix: TF_FLASH_COPY's rounds on their own line (the line above is unchanged)
            if (b.copy != .off) {
                const nc: f64 = @floatFromInt(@max(1, b.st_copy[slot]));
                const rest: f64 = @floatFromInt(@max(1, b.st_rounds[slot] - b.st_copy[slot]));
                std.log.info("flash: copy stream (slot {d}, {s}): {d} of {d} rounds copied, {d:.3} tokens a copy round, {d:.3} tokens a head round", .{ slot, if (s.sampling != null) "sampled" else "greedy", b.st_copy[slot], b.st_rounds[slot], @as(f64, @floatFromInt(b.st_copy_kept[slot])) / nc, @as(f64, @floatFromInt(b.st_kept[slot] - b.st_copy_kept[slot])) / rest });
            }
        }
        b.st_depth[slot] = @splat(0);
        b.st_rounds[slot] = 0;
        b.st_kept[slot] = 0;
        b.st_rows[slot] = 0;
        b.st_deep[slot] = 0;
        b.st_copy[slot] = 0;
        b.st_copy_kept[slot] = 0;
        b.fill_at[slot] = null;
        b.runner.visDrop(slot); // a cancelled image prompt's rows
        if (!b.unspill(slot)) {
            b.dead[slot] = true;
            b.owners[slot] = null;
            b.wtEnd(slot); // its write-through chains go with it (the copies fenced first)
            return;
        }
        b.owners[slot] = null;
        b.runner.poolRelease(slot); // fences the slot's write-through copies first
        b.wtEnd(slot); // a cancelled pass's chains go now, not at the slot's next pass
        b.wakeOne();
    }

    /// A stream that ends while spilled: a pending request withdrawn, work in the mapper waited for (bounded), the
    /// host copy dropped. False: the mapper still holds the slot after 60 s; the caller never frees it (fail closed).
    fn unspill(b: *Lanes, slot: u32) bool {
        if (!b.spilled[slot]) return true;
        const p = b.runner.kvPool() orelse return true;
        std.log.info("flash: slot {d}'s stream ended while spilled ({s}{s})", .{ slot, @tagName(p.state(slot)), if (b.spill_mark[slot]) ", marked" else "" });
        b.spill_mark[slot] = false; // never handed over: its pages are still mapped, the slot's as before
        var waited: usize = 0;
        while (true) : (waited += 1) {
            switch (p.state(slot)) {
                .none => break,
                .out => {
                    p.dropSpilled(slot);
                    break;
                },
                .in_done => {
                    p.resumed(slot);
                    break;
                },
                .failed, .lost => {
                    p.acknowledge(slot);
                    break;
                },
                .out_req, .in_req => if (p.cancel(slot)) continue,
                .out_working, .in_working => {},
            }
            if (waited >= 60_000) {
                std.log.err("flash: slot {d} ended mid-spill and the mapper did not finish in 60 s: the slot is retired", .{slot});
                return false;
            }
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        b.spilled[slot] = false;
        return true;
    }

    /// No stream runs (the last one just ended) while some are paused by the pool: nobody would reach verify to
    /// bring them back, so one comes back here: a marked one is simply unpaused (its pages never left), a spilled
    /// one resumes with a bounded wait.
    fn wakeOne(b: *Lanes) void {
        const p = b.runner.kvPool() orelse return;
        for (0..b.slots) |i| if (b.owners[i] != null and !b.spilled[i] and !b.owners[i].?.paused) return;
        var pick: ?usize = null;
        for (0..b.slots) |i| if (b.owners[i] != null and b.spilled[i] and (pick == null or b.spill_seq[i] < b.spill_seq[pick.?])) {
            pick = i;
        };
        const i = pick orelse return;
        var waited: usize = 0;
        while (waited < 60_000) : (waited += 1) {
            if (b.spill_mark[i]) b.spill_mark[i] = false;
            switch (p.state(i)) {
                .none, .in_done => {
                    p.resumed(i);
                    b.spilled[i] = false;
                    b.resumed_at[i] = b.vrounds;
                    b.owners[i].?.paused = false;
                    std.log.info("flash: slot {d} back (no stream was running) at {d} tokens", .{ i, b.runner.posOf(@intCast(i)) });
                    return;
                },
                .out_req => _ = p.cancel(i),
                .out => p.resumeRequest(i),
                else => {},
            }
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        std.log.err("flash: slot {d} did not come back from the host tier in 60 s", .{i});
    }

    /// A stream the lone driver ended: out of its slot, and out of Drafted's streams if it came from the lanes.
    fn forget(b: *Lanes, s: *lanes.Stream) void {
        if (b.wrap) |w| return w.backend().release(s); // its release reaches releaseFn
        if (b.slotOf(s)) |slot| {
            if (!b.unspill(slot)) {
                b.dead[slot] = true;
                b.owners[slot] = null;
                return;
            }
            b.owners[slot] = null;
            b.runner.poolRelease(slot);
            b.wakeOne();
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

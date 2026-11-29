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
const fair = xq.pool_fair;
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
    spill_ns: [xq.MAX_SLOTS]u64 = @splat(0), // when it was paused for the host tier (poolFirst: the oldest past the bound)
    resumed_at: [xq.MAX_SLOTS]u64 = @splat(0), // the verify round it came back (not a victim for 32 rounds)
    admitted: [xq.MAX_SLOTS]u64 = @splat(0), // admission order (the youngest goes first among equals)
    seq: u64 = 0,
    vrounds: u64 = 0,
    fill_at: [xq.MAX_SLOTS]?usize = @splat(null), // a prompt pass in steps (prefillStepFn): the next row it runs
    /// The progress watchdog's rescues of streams on the host tier (rescueFn), numbered in rescue order (0: none): the
    /// first rescued comes back before every other spill and its return is reserved in the pool's count (poolUsed), so
    /// colder streams go to the host tier for it and no newer prompt takes its room; a later rescue never takes its
    /// place. Cleared when it is back on the cards or its stream ends.
    rescue_seq: [xq.MAX_SLOTS]u64 = @splat(0),
    rescues: u64 = 0,
    /// Held by the pool on the cards: paused with its pages kept and no growth, because the host spill budget is full
    /// (no spill) or the pool is full under it; it runs again once its next 256 tokens fit (poolBetween, tickFn). The
    /// pool's PoolFull paths (this, at_end, the start pricing, a chunk retried, the return margin, tickFn) are on
    /// whether or not the progress watchdog is (fn-watchdog4); only rescue_seq is the watchdog's (rescueFn).
    held: [xq.MAX_SLOTS]bool = @splat(false),
    /// At the KV pool's end (poolShortAlone): paused now, ended as `length` at the next poolBetween (as a lost stream is).
    at_end: [xq.MAX_SLOTS]bool = @splat(false),
    dead: [xq.MAX_SLOTS]bool = @splat(false), // the mapper never let go of it: never handed out again (fail closed)
    /// Pinned host the spills may hold, bytes over all four cards (--kv-spill-gib; TF_FLASH_SPILL_GIB).
    spill_budget: u64 = 40 << 30,
    /// fn-final (page-budget admission, D1): the oldest refused prompt start's claim on its pass's pages (claimStart);
    /// s null: none. Its stream pointer is compared, never read (the claim ends at the stream's release).
    /// `head`: the serial head's claim on its next chunk (it ranks after every stream on the host tier: fair2's rule counts
    /// their pages as held, so their returns go first); else a refused start's (it ranks by its age, and holds back the
    /// returns of streams spilled after it, so the room its own spills free is its).
    claim: struct { s: ?*const lanes.Stream = null, pages: usize = 0, seq: u64 = 0, seen_ns: u64 = 0, head: bool = false } = .{},
    /// The two clock-bounded waits (roomFor's landing wait, TF_FLASH_STEPS=0's 4 s whole-pass start wait) are backstops
    /// only; TF_FLASH_POOL_BACKSTOP=0 (test only; the windows refuse it in prod's ENVS) turns both off, so a window shows
    /// the pool's progress on page-budget admission alone. Ignored with TF_FLASH_STEPS=0 (a whole pass has no claim).
    backstop: bool = true,
    /// fn-final (review, Nov 29: the XPU server published no kv_pool_* lines, so poolfree.py could not check a thing): the
    /// lane host whose load ledger hears the pool's census (publishPool: /metrics kv_pool_*_tokens, /v1/load), set once
    /// at open; null: no ledger (the harness, the CPU tests). `census`: the one last sent (a change only is sent).
    host: ?*api.LaneHost = null,
    census: ?api.load_ledger.Pool = null,
    /// Prompts in steps between decode rounds (prefillStepFn); TF_FLASH_STEPS=0: whole prompts, as before.
    steps: bool = true,
    /// The pool's fair policy (qwen4exp_pool_fair.zig, with steps; off by default, TF_FLASH_POOL_FAIR=1: on): a long prompt waits
    /// for pages, chunk by chunk, instead of spilling decoding streams; a spill picks a long fill first, and only as
    /// many streams as the shortfall needs.
    fair: bool = false,
    stall_since: [xq.MAX_SLOTS]f64 = @splat(0), // a fill waiting for pages: since when (0: it is not), for its lines
    stall_logged: [xq.MAX_SLOTS]f64 = @splat(0),
    admit_waits: [8]AdmitWait = @splat(.{}), // prompts that wait to start, by length (the lane host asks every round)
    /// Head-of-line (fair; TF_FLASH_POOL_HOL=0: off): long prompts that could not start, their reserves promised to
    /// them against every request after them; a short one queues behind a waiter once it has waited hol_short_s
    /// (TF_FLASH_POOL_HOL_SHORT_S, default 0: at once).
    hol: bool = true,
    hol_short_s: f64 = 0,
    waiters: fair.Waiters = .{},
    /// Serial (fair, default; TF_FLASH_POOL_SERIAL=0: the whole-prompt reserve and head of line above): one long
    /// prefill at a time, oldest first (`waiters` is the long prompts' queue until their prefill is through), grown
    /// chunk by chunk beside what every slot holds and a floor of short streams; shorts start at once against the
    /// hard needs (fair.View.serialFitsAt, its levels).
    serial: bool = true,
    short_floor: usize = fair.SHORT_FLOOR, // TF_FLASH_POOL_SHORT_FLOOR
    head_wait_s: f64 = fair.HEAD_WAIT_S, // TF_FLASH_POOL_HEAD_WAIT_S
    min_decoders: usize = fair.MIN_DECODERS, // TF_FLASH_POOL_MIN_DECODERS
    head: struct { key: usize = 0, level: u2 = 0, stall: f64 = 0, since: f64 = 0 } = .{}, // the serial head's rule
    fills: [xq.MAX_SLOTS]FillStat = @splat(.{}), // a long prompt's times, for its line at the end of its prefill
    /// TF_FLASH_POOL_START_NEED=1 (off by default; bit-neutral): a starting prompt's pool pressure prices the slot it
    /// takes at position 0, not its last occupant's (a reused 250K slot double-counted ~2,200 pages a card and sent
    /// every decoder to the host tier: pfair4 full250, 26 gaps over 5 s, max 9.3 s), and under the serial policy asks
    /// for its first chunk's pages only (the head grows chunk by chunk through headFits; the whole prompt was never
    /// reserved, so pricing it spilled the long reply and the decoders at every 250K start)
    start_need: bool = false,
    /// TF_FLASH_TIMING: serial long chunks' host-timed ms by the context they start at (32K buckets), printed at the
    /// end of each long prefill (the chunk-ms-vs-context curve the burst rule's estimate rests on)
    chunk_hist_s: [9]f64 = @splat(0),
    chunk_hist_n: [9]u32 = @splat(0),
    /// TF_FLASH_POOL_CHUNK_DECODE=rows (off by default, 0; a multiple of 256 under 1,024): a long prompt's chunk while a
    /// decoder runs beside it is cut to this many rows (xq.subEnd: the window chunkEnd and the marks give, in multiples
    /// of 256 rows, so every row runs the kernels the whole window would); no decoder: the whole window. Each mixed
    /// step is one short chunk, then the decoders' share of it (Nov 26 decision: favor decode speed).
    chunk_decode: usize = 0,
    /// The window a slot's stepped pass is in (its end), kept across its pieces: a call without the cap finishes the
    /// window instead of starting 1,024 rows from mid-window, so the rows meet the uncut pass's windows. 0: none yet.
    win_end: [xq.MAX_SLOTS]usize = @splat(0),
    /// The window win_end names has had a piece cut from it (its later pieces, its last one too, are pieces): the
    /// timing split below and PATH-RAN pool_chunk_finish (an uncapped call finishing a cut window).
    win_cut: [xq.MAX_SLOTS]bool = @splat(false),
    /// A fill seen on the host tier with a cut window part-run (win_cut): PATH-RAN pool_chunk_spill_resume
    /// when its next piece runs (the window's end kept across the round trip).
    spill_mid: [xq.MAX_SLOTS]bool = @splat(false),
    /// A fill that waited (pages or the host tier) with a cut window part-run: PATH-RAN pool_chunk_wait_resume next piece.
    wait_mid: [xq.MAX_SLOTS]bool = @splat(false),
    /// The last chunkSlot's piece was one of a cut window's (switch on only): its time goes to cut_hist, not chunk_hist.
    piece_cut: bool = false,
    /// TF_FLASH_GRAPH_COUNT=1 (off by default): each long prefill's end line also names the batched graphs recorded
    /// since the start (tp4.srv_records; graphs recorded while serving show up as gaps).
    graph_count: bool = false,
    /// TF_FLASH_TIMING with the switch: the pieces of cut windows (piece_cut) by the context they start at (ms each,
    /// their rows); uncut windows (a prompt's last rows, a window that ends at a mark) stay in chunk_hist
    cut_hist_s: [9]f64 = @splat(0),
    cut_hist_n: [9]u32 = @splat(0),
    cut_hist_r: [9]u64 = @splat(0),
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
        var at = try b.beginSlot(s, slot, true);
        const ids = s.prompt();
        while (at < ids.len) at = try b.chunkSlot(s, slot, at, 0);
        try b.finishSlot(s, slot);
    }

    /// A prompt pass in steps between decode rounds (the lane host's fills): the first call takes a slot and sets
    /// the pass up, each call runs one chunk, true once the prompt is in. Chunks are cut exactly as prefillSlot
    /// cuts them (a whole pass and a stepped one give the same bits), so `max_rows` is not used to cut further.
    /// Why not the lane host's own cap (--decode-share's decode_cap_rows = 512, offered as `max_rows` only to a backend
    /// that declares chunk_invariant): this engine is not chunk-invariant (its prompt-cache rules are `planned`: the
    /// GDN chunk kernels, attn_pf, the copy-engine slabs and mx_predec change arithmetic with a chunk's rows), so it
    /// must not declare it, and a raw 512-row cap would restart windows mid-window and cut at rows the uncut pass never
    /// cuts. TF_FLASH_POOL_CHUNK_DECODE is the engine's own cut instead: only inside today's windows, in multiples of
    /// 256 rows from the window's start (xq.subEnd), the window's end kept across calls (win_end), so it needs no
    /// invariance claim; the window's exact server A/B (switch off vs on, byte-identical replies) is its proof.
    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) anyerror!bool {
        _ = max_rows;
        const b = self(ptr);
        const lap = b.lapIn(.fill);
        defer b.lapOut(lap);
        if (b.clock) |c| c.chunk();
        try b.settle();
        // fair: the pool's hand-offs and resumes here too (a spilled fill comes back with no decode round running)
        if (b.fair) try b.poolBetween();
        // the lane host re-picks a short prompt with no round between: it never waits here (fair)
        const short = s.prompt_len -| s.cached <= fair.SHORT_ROWS;
        const slot = if (b.slotOf(s)) |sl| sl else blk: {
            // not yet begun: a prompt the pool cannot hold now, even by spilling decoding streams, waits (the lane
            // host keeps the rounds going and asks again) instead of starving mid-pass
            // one larger than the whole pool can never fit: refused, never deferred forever (fail closed)
            if (b.runner.kvPool()) |p| if (b.runner.poolStreamPages(@min(s.prompt().len + xq.pool.slack() + 256, b.runner.context)) > p.capacity) {
                std.log.err("flash: a {d}-token prompt needs more pages than the whole KV pool ({d} a card): refused", .{ s.prompt().len, p.capacity });
                return error.PromptTooLong;
            };
            // fn-final (D1): its place among the pool's waiters, from its first start attempt (a stream spilled for it is
            // younger and never reserves against it; a waiter older than it does)
            if (s.pool_seq == 0) {
                b.seq += 1;
                s.pool_seq = b.seq;
            }
            if (b.claim.s == s) b.claim.seen_ns = nowNs(); // asked about: its claim is live (claimExpire)
            // fair: a long prompt waits until its whole reserve fits beside every promise; a short one starts
            // against the hard needs (poolPressure below spills only if even those do not fit)
            if (b.fair) {
                if (!short and !(if (b.serial) b.serialBegins(s) else b.fairBegins(s))) {
                    s.fill_waits = true;
                    return false;
                }
            } else if (!b.admitsAs(@intCast(s.prompt().len), .{ .start = s.pool_seq })) {
                b.claimStart(s, b.runner.poolStreamPages(@min(s.prompt().len + xq.pool.slack() + 256, b.runner.context)));
                s.fill_waits = true;
                return false;
            }
            const sl = b.freeSlot() orelse return error.NoFreeSlot;
            b.owners[sl] = s;
            errdefer {
                b.owners[sl] = null;
                b.runner.poolRelease(sl);
            }
            b.seq += 1;
            b.admitted[sl] = b.seq;
            // priced at the start (the watchdog on or off): marked streams to the mapper, pending resumes back, colder
            // streams out, and the pass begins only when its pages fit; short (spills in flight): not begun. `ask`: the
            // pages it asks poolPressure for (fair2's startPages: under TF_FLASH_POOL_START_NEED's serial policy, its first
            // chunk beyond the slot's charge at position 0); `fit`: the pages it must fit whole beside everything else
            // (startShort's convention). Fair off and START_NEED off: both are the whole pass, as fn-watchdog4c priced it.
            const pages = b.startPages(s, sl, short);
            b.roomFor(sl, pages.ask);
            if (b.startShort(sl, pages.fit)) {
                b.owners[sl] = null;
                b.runner.poolRelease(sl);
                xq.pathRan("pool_start_wait");
                // fn-final (D1): its pages claimed (reserved against every newer asker while it is the first waiter), so
                // the room its spills free is its at the next visit, the landing wait a backstop only
                b.claimStart(s, pages.fit);
                s.fill_waits = true; // the `pool` order reads a refused start as a wait, not a pass that ran
                return false;
            }
            b.claimEnd(s); // it begins: its claim (if it held one) ends, the next waiter is first
            b.fill_at[sl] = try b.beginSlot(s, sl, !b.fair);
            s.steps_ran += 1; // the lane host's count (Watch.steps, the watchdog's progress): the pass began (a restore may have run)
            if (b.serial and !short) b.fills[sl] = .{ .seen = if (b.waiters.find(@intFromPtr(s))) |e| e.since else xq.now(), .rounds = b.vrounds };
            break :blk sl;
        };
        errdefer b.fill_at[slot] = null;
        const ids = s.prompt();
        var at = b.fill_at[slot] orelse return error.NotFilling;
        // TF_FLASH_POOL_CHUNK_DECODE: a long prompt's piece while a decoder runs beside it (0: the whole window)
        const cap = b.chunkCap(short, slot);
        if (at < ids.len) {
            // fair: a long prompt's chunk runs only while the pool can map it beside the decoders' reserves; else
            // it waits (one call a visit: the decode rounds go on). Never on a slot whose pages are on the host tier.
            if (b.fair and b.spilled[slot]) {
                // its caches lost in a move (poolBetween ended the stream): the lane host drops the job
                if (b.runner.kvPool()) |p| if (p.state(slot) == .lost) {
                    std.log.err("flash: slot {d}'s caches were lost in a spill at {d} of {d} prompt rows: its request ends with an error", .{ slot, at, ids.len });
                    return error.SpillLost;
                };
                if (b.chunk_decode > 0 and b.win_cut[slot]) b.spill_mid[slot] = true; // a cut window part-run
                return b.fillWaits(slot, at, ids.len, "its pages are on the host tier");
            }
            if (b.fair and !short and !b.serial and !b.chunkFits(slot, b.fitEnd(s, slot, at, cap))) return b.fillWaits(slot, at, ids.len, "the decoders' reserve");
            if (b.fair and !short and b.serial and !b.headFits(s, slot, b.fitEnd(s, slot, at, cap))) {
                b.headClaim(s, slot, b.fitEnd(s, slot, at, cap));
                return b.fillWaits(slot, at, ids.len, "the head's chunk beside what the others hold and the short floor");
            }
            if (b.fair) b.fillGoes(slot, at, ids.len);
            s.fill_waits = false;
            try b.runner.select(slot);
            const t0 = xq.now();
            const from = at;
            at = b.chunkSlot(s, slot, at, cap) catch |e| {
                if (!xq.pool_plan.poolRetry(e)) return e;
                // the chunk's pages did not come within the pool's wait (the forward's first step: nothing ran, no row
                // written). Not an error mid-stream (the watchdog on or off): room is made now and the same chunk runs
                // again at the pass's next visit; no progress is counted, so with the watchdog on it is rescued at T and
                // the cap bounds it
                xq.pathRan("pool_chunk_retry");
                std.log.warn("flash: slot {d}'s prompt pass found no KV pages for its chunk at row {d} of {d} ({s}): marked streams to the mapper, colder ones to the host tier; the chunk runs again at the next visit", .{ slot, at, ids.len, @errorName(e) });
                b.poolRoom(slot);
                s.fill_waits = true; // a wait, not a chunk that ran (the `pool` order polls the fills behind it)
                return false;
            };
            b.fill_at[slot] = at;
            s.steps_ran += 1; // a chunk ran (the lane host's count: Watch.steps, the watchdog's progress)
            b.claimEnd(s); // the serial head's chunk ran: its claim ends (it claims again if its next chunk waits)
            if (b.serial and !short) {
                const f = &b.fills[slot];
                if (f.chunks == 0) f.first = t0;
                f.chunks += 1;
                const dt = xq.now() - t0;
                f.chunk_s += dt;
                if (b.chunk_decode > 0 and at < b.win_end[slot]) f.cut += 1;
                if (b.runner.timing) {
                    const k = @min(from / 32768, b.chunk_hist_s.len - 1);
                    if (b.piece_cut) {
                        b.cut_hist_s[k] += dt;
                        b.cut_hist_n[k] += 1;
                        b.cut_hist_r[k] += at - from;
                    } else {
                        b.chunk_hist_s[k] += dt;
                        b.chunk_hist_n[k] += 1;
                    }
                }
            }
        }
        if (at < ids.len) return false;
        b.fill_at[slot] = null;
        try b.finishSlot(s, slot);
        if (b.serial and !short) b.serialDone(s, slot);
        return true;
    }

    /// prefillSlot's start: the slot reset, a kept state restored; the row the pass goes on from. `whole`: the mapper
    /// maps toward the prompt's end at once (the fair policy's steps ask chunk by chunk instead).
    fn beginSlot(b: *Lanes, s: *lanes.Stream, slot: u32, whole: bool) !usize {
        const ids = s.prompt();
        if (ids.len == 0 or ids.len + s.max_new + 17 > b.runner.context) return error.PromptTooLong;
        const r = b.runner;
        // the mapper maps the slot toward the prompt's end while the pass runs; each chunk (and a restore) waits only
        // for its own rows
        if (whole) r.poolWant(slot, ids.len + xq.pool.slack());
        b.wtEnd(slot); // an earlier pass's copies out of this slot land before the reset writes it
        try r.select(slot);
        try r.reset();
        b.win_end[slot] = 0; // TF_FLASH_POOL_CHUNK_DECODE: no window yet (a slot's last pass left its own)
        b.win_cut[slot] = false;
        b.spill_mid[slot] = false;
        b.wait_mid[slot] = false;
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
    /// where the request's chunks and the cache's marks are, as a fresh pass cuts them. `cap` (TF_FLASH_POOL_CHUNK_DECODE
    /// with a decoder beside it; 0: none): the window's next piece of that many rows (xq.subEnd).
    fn chunkSlot(b: *Lanes, s: *lanes.Stream, slot: u32, at: usize, cap: usize) !usize {
        const ids = s.prompt();
        const r = b.runner;
        if (s.isCancelled()) return error.Cancelled;
        r.taps_on = b.drafter != null;
        defer r.taps_on = false;
        if (b.drafter) |d| try d.use(slot);
        const win = if (b.chunk_decode > 0) b.windowEnd(s, slot, at) else cutAt(s, at);
        const end = xq.subEnd(at, win, cap);
        b.piece_cut = false;
        if (b.chunk_decode > 0) {
            // the paths the window's server A/B requires (switch on only; the off path is cutAt as before)
            if (end < win) xq.pathRan("pool_chunk_decode");
            if (cap > 0 and at % xq.chunk_quantum != 0) xq.pathRan("pool_chunk_unaligned"); // a capped call from a restore depth or a mark
            if (cap > 0 and end == win and (win - at) % xq.chunk_quantum != 0 and !b.win_cut[slot]) xq.pathRan("pool_chunk_whole"); // capped, run whole
            if (cap == 0 and b.win_cut[slot]) xq.pathRan("pool_chunk_finish"); // no decoder this call: the cut window finished, not a new one
            if (b.spill_mid[slot]) {
                xq.pathRan("pool_chunk_spill_resume");
                b.spill_mid[slot] = false;
            }
            if (b.wait_mid[slot]) {
                xq.pathRan("pool_chunk_wait_resume");
                b.wait_mid[slot] = false;
            }
            b.piece_cut = end < win or b.win_cut[slot];
            b.win_cut[slot] = end < win;
        }
        try r.prompt(ids[at..end], end == ids.len);
        b.wtChunk(slot, @intCast(end)); // the chunk's settled rows to the host tier, on the copy engine behind it
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(end));
        return end;
    }

    /// The engine's chunk from `at`: chunkEnd's, cut where the request's chunks and the cache's marks are.
    fn cutAt(s: *const lanes.Stream, at: usize) usize {
        const ids = s.prompt();
        var end = xq.chunkEnd(at, ids.len);
        for (s.chunks) |cut| if (cut > at and cut < end) {
            end = cut;
        };
        for (s.reuse.marks) |mark| if (mark > at and mark < end) {
            end = mark;
        };
        return end;
    }

    /// TF_FLASH_POOL_CHUNK_DECODE: the window slot `slot`'s pass at `at` is in (cutAt at the window's start), kept
    /// until the pass reaches its end.
    fn windowEnd(b: *Lanes, s: *const lanes.Stream, slot: u32, at: usize) usize {
        if (b.win_end[slot] <= at or b.win_end[slot] > s.prompt().len) {
            const w = cutAt(s, at);
            b.win_end[slot] = w;
            b.win_cut[slot] = false;
            if (w < xq.chunkEnd(at, s.prompt().len) and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(w)) != null) xq.pathRan("pool_chunk_win_mark");
        }
        return b.win_end[slot];
    }

    /// The row the next chunk ends at, for the pool's checks before it runs: today's chunkEnd with the switch off (the
    /// same pages asked as before); with it, exactly what chunkSlot will run.
    fn fitEnd(b: *Lanes, s: *const lanes.Stream, slot: u32, at: usize, cap: usize) usize {
        if (b.chunk_decode == 0) return xq.chunkEnd(at, s.prompt().len);
        return xq.subEnd(at, b.windowEnd(s, slot, at), cap);
    }

    /// TF_FLASH_POOL_CHUNK_DECODE's cap for slot `slot`'s long prompt's next piece: the switch's rows while another
    /// stream decodes (not filling, not on the host tier, not paused or ended); 0 for a short prompt, the switch off,
    /// or no decoder.
    fn chunkCap(b: *const Lanes, short: bool, slot: u32) usize {
        if (b.chunk_decode == 0 or short) return 0;
        for (0..b.slots) |i| if (b.owners[i]) |o| {
            if (i != slot and !b.spilled[i] and b.fill_at[i] == null and !o.finished and !o.paused) return b.chunk_decode;
        };
        return 0;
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
        if (s.pool_seq == 0) s.pool_seq = b.seq; // fn-final: its place among the pool's waiters (its victims are younger)
        if (b.start_need) {
            xq.pathRan("pool_start_need");
            b.runner.forgetPos(slot); // a whole pass reserves the whole prompt: only the stale position goes
        }
        const pages = b.runner.poolStreamPages(@min(s.prompt().len + xq.pool.slack() + 256, b.runner.context));
        // TF_FLASH_STEPS=0's whole passes (the watchdog on or off): priced at the start as prefillStepFn's; a pass that
        // is short, or whose pages do not come mid-pass, goes back to the queue before any token (LaneMemory: the lane
        // host requeues it, the slot freed by the errdefer), never PoolFull mid-stream
        b.roomFor(slot, pages);
        // spills in flight land within a few hundred ms; a whole pass blocks the loop anyway. Bounded by the clock (4 s),
        // not by a count of sleeps (fn-watchdog4d: each sleep can run long)
        const until = nowNs() + 4 * std.time.ns_per_s;
        var spun = false;
        while (b.backstop and b.startShort(slot, pages) and nowNs() < until) {
            spun = true;
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);
        }
        if (b.startShort(slot, pages)) {
            // fn-final (review, Nov 29): the 4 s bound EXPIRED with the pass still short: the backstop acted (BACKSTOP)
            if (spun) {
                xq.pathRan("pool_backstop_expired");
                std.log.warn("flash: kv pool: backstop expired: a {d}-token whole pass waited 4 s at its start in slot {d} and is still short: it goes back to the queue", .{ s.prompt().len, slot });
            }
            return error.LaneMemory;
        }
        b.prefillSlot(s, slot) catch |e| {
            if (!xq.pool_plan.poolRetry(e)) return e;
            xq.pathRan("pool_pass_requeue");
            std.log.warn("flash: slot {d}'s whole prompt pass found no KV pages ({s}): it goes back to the queue (no token sent yet)", .{ slot, @errorName(e) });
            return error.LaneMemory;
        };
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
    /// freeable by spilling them within the host budget. (The lane host's admission asks, on the engine thread
    /// between rounds; it reads the pool's atomics and this engine's bookkeeping.) Fair: its whole reserve beside
    /// every promise (fair.View.admits), nobody spilled for it; a wait is logged.
    pub fn admits(b: *Lanes, prompt: u32) bool {
        return b.admitsAs(prompt, .new);
    }

    /// admits for `asker` (a new request, or a pass about to begin: prefillStepFn). Page-budget admission (fn-final, the
    /// D1 ruling; the watchdog on or off): while the pool's first waiter's reservation binds the asker (firstWaiter,
    /// reservesFor), a prompt, short or long, is admitted only when its pages fit in what is free less that reservation
    /// (and its margin), and held otherwise: nothing is spilled for it and no clock decides. Nothing waiting: as before,
    /// the shortfall may come from spilling running decoders within the host budget.
    fn admitsAs(b: *Lanes, prompt: u32, asker: Asker) bool {
        const p = b.runner.kvPool() orelse return true;
        const want = b.runner.poolStreamPages(@min(prompt + xq.pool.slack() + 256, b.runner.context));
        if (want > p.capacity) return false;
        if (b.fair) return if (b.serial) b.serialAdmits(prompt) else b.fairAdmits(prompt);
        const used = b.poolUsedFor(want, asker);
        if (used <= p.capacity) return true;
        if (b.reservesFor(asker)) {
            xq.pathRan("pool_wait_reserve"); // held: its pages do not fit beside the first waiter's reservation
            return false;
        }
        // the shortfall must come from running streams, and their pages must fit the host budget
        const short: u64 = used - p.capacity;
        var spillable: u64 = 0; // decoding streams only: a filling one is never a victim
        for (0..b.slots) |i| if (b.owners[i] != null and !b.spilled[i] and !b.held[i] and b.fill_at[i] == null) {
            spillable += b.needPages(@intCast(i));
        };
        return short <= spillable and b.spillBytes() + short * xq.pool.PAGE * 4 <= b.spill_budget;
    }

    /// The progress watchdog's never-fit check (Admit.never): when a `prompt`-token request could not be admitted even
    /// with nothing else running (admits' first refusal: its pages past the pool's whole capacity), the largest prompt
    /// that could; null: it fits some day (or there is no pool).
    pub fn neverFits(b: *const Lanes, prompt: u32) ?u32 {
        const p = b.runner.kvPool() orelse return null;
        const ctx = b.runner.context;
        const pages = struct {
            fn of(l: *const Lanes, n: usize, c: usize) usize {
                return l.runner.poolStreamPages(@min(n + xq.pool.slack() + 256, c));
            }
        };
        if (pages.of(b, prompt, ctx) <= p.capacity) return null;
        // the largest prompt whose pages fit (streamPages grows with tokens): a bisection over [0, prompt)
        var lo: usize = 0;
        var hi: usize = prompt; // pages.of(hi) > capacity
        if (pages.of(b, 0, ctx) > p.capacity) return 0;
        while (hi - lo > 1) {
            const mid = lo + (hi - lo) / 2;
            if (pages.of(b, mid, ctx) <= p.capacity) lo = mid else hi = mid;
        }
        return @intCast(lo);
    }

    /// Pages a card slot `slot`'s stream needs for its next 256 tokens; a filling one, for its whole prompt (its
    /// pass cannot pause for room: a filling stream is never a victim). Fair: a filling one for the rows it holds
    /// (its pass waits for the rest, chunk by chunk).
    fn needPages(b: *const Lanes, slot: u32) usize {
        var at: usize = b.runner.posOf(slot);
        if (b.fill_at[slot]) |fill| if (b.owners[slot]) |s| {
            at = if (b.fair) @max(at, fill) else @max(at, s.prompt().len);
        };
        return b.runner.poolStreamPages(@min(at + 256 + xq.pool.slack(), b.runner.context));
    }

    /// Who measures the pool (fn-final, page-budget admission): what the pool's first waiter's reservation means to it.
    const Asker = union(enum) {
        /// what the streams on the cards hold or need (a running stream's growth, holds, poolShortAlone): no reservation.
        /// The streams on the cards are never spilled for a reservation; the first comes back as they drain
        cards,
        /// a new request, or anything that waited after the first (admits, shortFn's queue, a return not first): the
        /// first's reservation and its return margin
        new,
        /// a prompt pass about to begin, first seen at this sequence number (Stream.pool_seq): the first's reservation
        /// only if the first waited before it (xq.pool_plan.reserves: a stream spilled for this pass never blocks it)
        start: u64,
        /// the pool's first return itself (poolBetween's resume, rescueFn, shortFn): its pages counted, no margin (the
        /// caller adds its own)
        first,
    };

    /// The pool's first waiter (fn-final, D1; the progress watchdog on or off): the watchdog's first rescued stream
    /// (sequence 0: ahead of everything), else whichever waited first of the oldest stream on the host tier (by
    /// spill_seq) and the pending start's claim (by its Stream.pool_seq). `pages`: what is reserved for it while it
    /// waits (a return on the host tier: returnPages; one still moving is counted by its state instead: 0; a claim: its
    /// pass's pages); `margin`: what an asker other than the first leaves free beside it (a return's returnMargin).
    const Waiter = struct { slot: ?usize, seq: u64, pages: usize, margin: usize };
    fn firstWaiter(b: *const Lanes) ?Waiter {
        const p = b.runner.kvPool() orelse return null;
        if (b.poolFirst()) |f| {
            const out = p.state(f) == .out;
            const pages = if (out) b.returnPages(@intCast(f)) else 0;
            return .{ .slot = f, .seq = if (b.rescue_seq[f] != 0) 0 else b.spill_seq[f], .pages = pages, .margin = if (out) xq.pool_plan.returnMargin(p.capacity, pages) else 0 };
        }
        if (b.claim.s != null) return .{ .slot = null, .seq = b.claim.seq, .pages = b.claim.pages, .margin = 0 };
        return null;
    }

    /// Whether the pool's first waiter's reservation binds `asker` (it waited before the asker; never the cards).
    fn reservesFor(b: *const Lanes, asker: Asker) bool {
        const f = b.firstWaiter() orelse return false;
        return switch (asker) {
            .cards => false,
            .new, .first => true,
            .start => |seq| xq.pool_plan.reserves(f.seq, seq),
        };
    }

    /// Pages the running streams need soon plus the pages spills in flight still hold, against the capacity, as a new
    /// request measures them (the first waiter's reservation and margin in).
    fn poolShort(b: *const Lanes, extra: usize) bool {
        return b.poolShortFor(extra, .new);
    }

    fn poolShortFor(b: *const Lanes, extra: usize, asker: Asker) bool {
        const p = b.runner.kvPool() orelse return false;
        return b.poolUsedFor(extra, asker) > p.capacity;
    }

    fn poolUsed(b: *const Lanes, extra: usize) usize {
        return b.poolUsedFor(extra, .new);
    }

    /// poolUsed as `asker` measures it: every stream's pages (running: its next 256 tokens; held: what it keeps; spilling
    /// or coming back: every page it holds or is taking), plus the pool's first waiter's reservation when it binds the
    /// asker (a return on the host tier: its returnPages, and for an asker other than the first itself its margin; a
    /// claim: its pass's pages). The asker .cards: what the streams on the cards hold or need, nothing reserved.
    fn poolUsedFor(b: *const Lanes, extra: usize, asker: Asker) usize {
        const p = b.runner.kvPool() orelse return 0;
        var used: usize = extra;
        for (0..b.slots) |i| {
            if (b.owners[i] == null) continue;
            // running: its next 256 tokens; spilling (marked or copying out) or coming back: every page it holds
            // or is taking, plus that; on the host tier: nothing (a reservation is counted below)
            if (!b.spilled[i]) used += if (b.held[i]) b.heldPages(@intCast(i)) else b.needPages(@intCast(i)) else switch (p.state(i)) {
                .out_req, .out_working, .in_req, .in_working, .in_done, .failed, .lost => used += @max(p.spill_pages[i], b.needPages(@intCast(i))),
                .none => used += b.needPages(@intCast(i)), // marked, not handed over yet: still mapped
                .out => {},
            }
        }
        if (!b.reservesFor(asker)) return used;
        const f = b.firstWaiter().?;
        used += f.pages;
        if (asker != .first) used += f.margin;
        return used;
    }

    /// fn-final (review, Nov 29; the free-page gate, tools/flash/poolfree.py): the pool's census for the load ledger
    /// (/metrics tensorfold:kv_pool_{capacity,available,promised,reclaimable}_tokens{pool="main"}), engine thread only
    /// (the claim and the waiters are the engine thread's). Pages a card, as tokens at the pool's mean density (poolTokens:
    /// the tokens a whole-context stream holds a page), so capacity = available + promised + what the streams on the cards
    /// hold or need. available: the capacity less the streams on the cards (poolUsedFor .cards: running at their next
    /// 256 tokens, held, spilling or coming back) and less every slot's hard need the pool still counts (Pool.room: a slot
    /// that was never released, the unspill 60 s dead-slot path, shows here even with no owner), less what is promised.
    /// promised: the pool's first waiter's reservation (a return's pages and margin, or a claim's pass) and a claim that
    /// is not the first waiter. reclaimable: 0 (the prompt store's states are not pool pages). At idle the census is the
    /// boot's: available = capacity, promised 0; anything else is a page or a promise that outlived its stream.
    pub fn poolCensus(b: *const Lanes) ?api.load_ledger.Pool {
        const p = b.runner.kvPool() orelse return null;
        const used = b.poolUsedFor(0, .cards);
        var promised: usize = 0;
        var claim_counted = false;
        if (b.firstWaiter()) |f| {
            promised += f.pages + f.margin;
            claim_counted = f.slot == null;
        }
        if (b.claim.s != null and !claim_counted) promised += b.claim.pages;
        const free = @min(p.capacity -| used, p.room());
        return .{ .capacity = b.poolTokens(p.capacity), .available = b.poolTokens(free -| promised), .promised = b.poolTokens(promised), .reclaimable = 0 };
    }

    /// `pages` pages a card as tokens: pages x context / the pages a whole-context stream takes (a linear count, so the
    /// census's parts add up; 0 with no pool shape).
    fn poolTokens(b: *const Lanes, pages: usize) u64 {
        const whole = b.runner.poolStreamPages(b.runner.context);
        if (whole == 0) return 0;
        return @as(u64, pages) * b.runner.context / whole;
    }

    /// The census to the lane host's load ledger when it changed since the last one sent (engine thread; boot, every host
    /// loop's tick, every release). No ledger (b.host null) or no pool: nothing.
    pub fn publishPool(b: *Lanes) void {
        const h = b.host orelse return;
        const c = b.poolCensus() orelse return;
        if (b.census) |last| if (std.meta.eql(last, c)) return;
        b.census = c;
        api.LaneHost.Load.poolChanged(h, c);
    }

    /// poolUsedFor(.cards) or (.new): `reserve` false, what the streams on the cards hold or need.
    fn poolUsedAs(b: *const Lanes, extra: usize, reserve: bool) usize {
        return b.poolUsedFor(extra, if (reserve) .new else .cards);
    }

    /// Pages a held stream keeps (its rows so far and the slack): it does not grow while held.
    fn heldPages(b: *const Lanes, slot: u32) usize {
        return b.runner.poolStreamPages(@min(b.runner.posOf(slot) + xq.pool.slack(), b.runner.context));
    }

    /// Pages a spilled stream's return takes: what it held, or its next 256 tokens' need if more, never past the whole
    /// pool (xq.pool_plan.returnPages: it can always come back alone; at the pool's end it then ends as length).
    fn returnPages(b: *const Lanes, slot: u32) usize {
        const p = b.runner.kvPool() orelse return 0;
        return xq.pool_plan.returnPages(p.capacity, p.spill_pages[slot], b.needPages(slot));
    }

    /// The pool's first return (the progress watchdog on or off): the watchdog's first rescued stream, else the stream
    /// paused for the host tier first (by spill_seq; a later spill never ahead) unless a refused start waited before it
    /// (its claim is then the first waiter: firstWaiter). From the moment it waits (fn-final, D1: no bound to wait out)
    /// its return is reserved against every newer asker (poolUsedFor: no new pass takes its pages, page-budget
    /// admission), it comes back before every other spill (poolBetween), and its pending resume is never cancelled
    /// (roomFor, poolShortAlone). Null: nothing on the host tier and nothing rescued (a pool that never filled).
    fn poolFirst(b: *const Lanes) ?usize {
        return b.rescueFirst() orelse b.waitFirst();
    }

    /// The oldest stream on the host tier (xq.pool_plan.firstWaiting, by spill_seq), unless the pending start's claim
    /// waited before it; no clock.
    fn waitFirst(b: *const Lanes) ?usize {
        var elig: [xq.MAX_SLOTS]bool = @splat(false);
        var any = false;
        for (0..b.slots) |i| {
            elig[i] = b.owners[i] != null and b.spilled[i];
            any = any or elig[i];
        }
        if (!any) return null;
        return xq.pool_plan.firstWaiting(b.spill_seq[0..b.slots], elig[0..b.slots], if (b.claim.s != null and !b.claim.head) b.claim.seq else std.math.maxInt(u64));
    }

    /// A prompt pass whose start was refused (pool_start_wait, or admits at its visit) claims its pages (fn-final, D1):
    /// while it is the pool's first waiter (it waited before every stream on the host tier) its pass is reserved against
    /// every newer asker, so the room its own spills free between visits is its, by pages, not by a landing wait. The
    /// oldest refused start holds the claim; it ends when that pass begins or its stream is released.
    fn claimStart(b: *Lanes, s: *lanes.Stream, pages: usize) void {
        b.claimAs(s, pages, false);
    }

    /// claimStart; `head`: the serial head's claim (FlashLanes.claim's two kinds).
    fn claimAs(b: *Lanes, s: *lanes.Stream, pages: usize, head: bool) void {
        if (b.claim.s) |c| if (c != s and b.claim.seq <= s.pool_seq) return; // an older start holds it
        if (b.claim.s != s) {
            if (head) xq.pathRan("pool_head_claim") else xq.pathRan("pool_start_claim");
            std.log.info("flash: a {d}-token prompt's {s} waits for {d} pages a card: they are claimed for it (no newer prompt takes them)", .{ s.prompt().len, if (head) "next chunk (the serial head)" else "start", pages });
        }
        b.claim = .{ .s = s, .pages = pages, .seq = s.pool_seq, .seen_ns = nowNs(), .head = head };
    }

    fn claimEnd(b: *Lanes, s: *const lanes.Stream) void {
        if (b.claim.s == s) b.claim = .{};
    }

    /// A claim whose stream the lane host has not asked about for 120 s is a release that never came (fail open, as
    /// fair2's head-of-line promises): an error line, and the claim ends. Not the admission mechanism: a safety net.
    fn claimExpire(b: *Lanes) void {
        if (b.claim.s == null) return;
        const idle = nowNs() -| b.claim.seen_ns;
        if (idle < 120 * std.time.ns_per_s) return;
        std.log.err("flash: kv pool: a refused prompt start was not asked about for {d:.0} s (its release never came): its claim on {d} pages ends", .{ @as(f64, @floatFromInt(idle)) / 1e9, b.claim.pages });
        b.claim = .{};
    }

    /// The progress watchdog's first rescued stream still owned and paused by the pool (xq.pool_plan.firstRescued:
    /// rescue order, a later rescue never ahead); null: none (with the watchdog off rescueFn never runs: rescue_seq stays 0).
    fn rescueFirst(b: *const Lanes) ?usize {
        var elig: [xq.MAX_SLOTS]bool = @splat(false);
        for (0..b.slots) |i| elig[i] = b.owners[i] != null and b.spilled[i];
        return xq.pool_plan.firstRescued(b.rescue_seq[0..b.slots], elig[0..b.slots]);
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
        // a reply at the KV pool's end (poolShortAlone): it ends as length, released at the next sweep
        for (0..b.slots) |i| if (b.at_end[i]) {
            b.at_end[i] = false;
            if (b.owners[i]) |s| {
                s.paused = false;
                s.finished = true;
                s.reason = .length;
            }
        };
        // held streams run again once their next 256 tokens fit beside everything else
        for (0..b.slots) |i| if (b.held[i]) {
            const s = b.owners[i] orelse {
                b.held[i] = false;
                continue;
            };
            // the hold's own measure (poolShortAlone): what the streams on the cards hold, a rescued return's
            // reservation left out, so a held stream is never kept off the cards by a return it blocks
            if (xq.pool_plan.holdEnds(p.capacity, b.poolUsedAs(0, false) -| b.heldPages(@intCast(i)), b.needPages(@intCast(i)))) {
                b.held[i] = false;
                s.paused = false;
                std.log.info("flash: slot {d} runs again: its pages fit ({d} tokens)", .{ i, b.runner.posOf(@intCast(i)) });
            }
        };
        var oldest: ?usize = null;
        for (0..b.slots) |i| {
            if (!b.spilled[i]) continue;
            if (p.state(i) == .out) {
                if (oldest == null or b.spill_seq[i] < b.spill_seq[oldest.?]) oldest = i;
            } else _ = b.takeBack(i);
        }
        // the pool's first return (poolFirst: the progress watchdog's first rescued stream, else the oldest on the host
        // tier, unless a refused start's claim waited first) comes back before every other spill, its return reserved
        // (poolUsedFor): while it is still on its way out, no other comes back; none: the oldest first, as before
        b.claimExpire();
        const first = b.poolFirst();
        if (first) |r| oldest = if (p.state(r) == .out) r else null;
        // one resume at a time, with 64 pages of margin over everything the running streams need soon (less when the
        // stream alone would leave fewer, xq.pool_plan.returnMargin, so a stream the pool held before always comes back
        // once nothing else holds pages; the watchdog on or off: with no 60 s wakeOne wait, it is the only way back)
        if (oldest) |i| {
            var busy = false;
            for (0..b.slots) |j| busy = busy or (b.spilled[j] and (p.state(j) == .in_req or p.state(j) == .in_working));
            const extra = if (first == i)
                xq.pool_plan.returnMargin(p.capacity, b.returnPages(@intCast(i))) // its pages already counted (reserved)
            else
                p.spill_pages[i] + xq.pool_plan.returnMargin(p.capacity, p.spill_pages[i]);
            // fair2's serial short floor: a long fill comes back with the short floor beside it (none once its head took
            // the floor). Never on the pool's first return (D2): it is counted at no more than the whole pool, so it can
            // always come back alone; a floor on it could keep it out for good
            const floor: usize = if (first != i and b.serial and b.fill_at[i] != null and b.head.level < 2) b.short_floor * b.runner.poolStreamPages(fair.SHORT_ROWS + fair.grow()) else 0;
            // the first measures beside its own reservation (its pages counted once, its margin in `extra`); any other
            // beside the first waiter's (a return's pages and margin, or a refused start's claim)
            if (!busy and !b.poolShortFor(extra + floor, if (first == i) .first else .new)) p.resumeRequest(i);
        }
    }

    /// A spilled slot whose move ended, taken back by the lanes (poolBetween each round; roomFor before a prompt pass is
    /// priced or its chunk retried, fn-watchdog4c): in_done runs again on the cards, failed stays on them, lost ends with
    /// an error. True: it came back (in_done). Anything else (on the host tier, a move pending or running): nothing.
    fn takeBack(b: *Lanes, i: usize) bool {
        const p = b.runner.kvPool() orelse return false;
        switch (p.state(i)) {
            .in_done => {
                const first_back = b.poolFirst() == i;
                p.resumed(i);
                b.spilled[i] = false;
                b.resumed_at[i] = b.vrounds;
                if (b.fills[i].spill_t > 0) b.fills[i].spill_s += xq.now() - b.fills[i].spill_t; // fair2's fill stat
                b.fills[i].spill_t = 0;
                if (b.owners[i]) |s| s.paused = false;
                std.log.info("flash: slot {d} back from the host tier at {d} tokens", .{ i, b.runner.posOf(@intCast(i)) });
                if (b.rescue_seq[i] != 0) {
                    b.rescue_seq[i] = 0;
                    xq.pathRan("progress_rescue_back");
                    std.log.info("flash: progress watchdog: slot {d} is back on the cards", .{i});
                }
                // fn-final: the pool's first waiter back (its reservation ends); how long it waited, for the window's record
                if (first_back) {
                    const waited = nowNs() -| b.spill_ns[i];
                    xq.pathRan("pool_first_back");
                    std.log.info("flash: slot {d}, the pool's first waiter, is back after {d:.1} s on the host tier", .{ i, @as(f64, @floatFromInt(waited)) / 1e9 });
                }
                return true;
            },
            .failed => { // refused before any page left: it runs on where it is
                p.acknowledge(i);
                b.fills[i].spill_t = 0;
                b.spilled[i] = false;
                b.resumed_at[i] = b.vrounds;
                b.rescue_seq[i] = 0;
                if (b.owners[i]) |s| s.paused = false;
                std.log.warn("flash: slot {d}'s spill was refused: it stays on the cards", .{i});
            },
            .lost => if (b.owners[i]) |s| { // pages gone: it cannot go on; it ends with an error, released next sweep
                // a prompt pass (fair): its next step fails it with SpillLost (the lane host drops the job; the discard
                // releases the slot, unspill acknowledges the lost move)
                if (b.fair and b.fill_at[i] != null) return false;
                s.paused = false;
                s.finished = true;
                s.reason = .@"error";
                s.problem = "the KV pool lost this stream's caches while moving them to or from host memory";
                std.log.err("flash: slot {d}'s caches were lost in a spill: its request ends with an error", .{i});
            },
            else => {},
        }
        return false;
    }

    /// The pool's tick (the lane host's Watch.upkeep; the progress watchdog on or off, fn-watchdog4), once a host loop
    /// on the engine thread between rounds. When no stream runs on the cards (every owner paused by the pool), no round
    /// reaches verify, so poolBetween runs here: marked streams go to the mapper, streams that came back and held
    /// streams that fit run again, and the next return (the first rescued, else the oldest spill) is asked back once it
    /// fits. It never waits: before it, the last stream's release waited up to 60 s for one return (wakeOne, retired),
    /// and in fn-watchdog3's tight window that wait failed 4 times (a 23K-token stream that could not fit while marked
    /// streams held their pages), each blocking the host loop 63.6 s: no cap was checked and nothing moved. A running
    /// or filling stream: nothing here.
    pub fn tickFn(ctx: *anyopaque) void {
        const b: *Lanes = @ptrCast(@alignCast(ctx));
        if (b.direct) return;
        _ = b.runner.kvPool() orelse return;
        b.publishPool(); // fn-final: the pool's census to the load ledger when it changed (every host loop)
        var owned = false;
        for (0..b.slots) |i| if (b.owners[i]) |s| {
            if (!b.spilled[i] and !s.paused) return; // its rounds (verify) or visits (prefillStepFn) do this
            owned = true;
        };
        if (!owned) return;
        b.settle() catch |e| {
            std.log.warn("flash: progress watchdog: the pool's tick could not settle the last round ({s})", .{@errorName(e)});
            return;
        };
        b.poolBetween() catch |e| std.log.warn("flash: progress watchdog: the pool's tick: {s}", .{@errorName(e)});
    }

    /// Room for a prompt pass on the cards whose pages did not come (prefillStepFn's retry; the watchdog's rescue of a
    /// filling prompt), between rounds: marked streams go to the mapper now (not at the next verify), pending resumes
    /// that have not begun go back to the host tier (the mapper serves a resume before a pass's pages; the first
    /// rescued keeps its request), and colder running streams go to the host tier at once (poolPressure, `slot` kept).
    fn poolRoom(b: *Lanes, slot: u32) void {
        b.roomFor(slot, 0);
    }

    /// poolRoom for a prompt about to begin (`pages`: its whole pass; 0: a pass on its way, counted by fill_at).
    fn roomFor(b: *Lanes, slot: u32, pages: usize) void {
        const p = b.runner.kvPool() orelse return;
        var marked = false;
        for (0..b.slots) |i| marked = marked or b.spill_mark[i];
        if (marked) {
            b.runner.syncAll() catch |e| {
                std.log.warn("flash: pool room: sync before the marked spills: {s}", .{@errorName(e)});
                return;
            };
            for (0..b.slots) |i| if (b.spill_mark[i]) {
                b.spill_mark[i] = false;
                b.runner.wtFenceSlot(@intCast(i)); // write-through copies out of its pages land first
                p.spillRequest(i);
            };
        }
        // fn-watchdog4c: streams the mapper brought back run again first (takeBack): a pass alone has no round to take them
        // back (poolBetween), and a slot left in_done holds pages steal passes by (fn-watchdog4b's tightoff: 152 retries)
        for (0..b.slots) |i| if (b.spilled[i] and b.takeBack(i)) xq.pathRan("pool_room_back");
        const first = b.poolFirst();
        for (0..b.slots) |i| if (b.spilled[i] and first != i and p.state(i) == .in_req) {
            _ = p.cancel(i); // back to .out: asked again by poolBetween when it fits
        };
        b.poolPressure(.{ .slot = slot, .pages = pages });
        // fn-watchdog4c: the spills asked for land within this visit (bounded), before the caller prices the pass
        // (startShort): between visits the rounds' returns and new admissions took the pages they freed, and a 23K-token
        // prompt never began (fn-watchdog4b's tightoff: 2,285 spills in 389 s, no row). Nothing in flight: no wait (no
        // clock read). Bounded by the clock (fn-watchdog4d: 2,000 one-ms sleeps ran past 2 s, the engine thread blocked).
        // fn-final: a backstop only (the pass's claim holds the room its spills free between visits, by pages);
        // TF_FLASH_POOL_BACKSTOP=0 (test only): no wait
        var waited = false;
        if (!b.backstop and p.busy()) xq.pathRan("pool_backstop_skip");
        if (b.backstop and p.busy()) {
            const until = nowNs() + xq.pool_plan.land_wait_ms * std.time.ns_per_ms;
            while (p.busy() and nowNs() < until) {
                waited = true;
                var ts: std.c.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
            }
        }
        if (waited) xq.pathRan("pool_room_land");
        // fn-final (review, Nov 29): the bound EXPIRED (spills still in flight at its end): the backstop acted, not the
        // page budget; starvecheck's verdict counts these (BACKSTOP)
        if (waited and p.busy()) {
            xq.pathRan("pool_backstop_expired");
            std.log.warn("flash: kv pool: backstop expired: roomFor's {d} ms landing wait ended with spills still in flight (slot {d})", .{ xq.pool_plan.land_wait_ms, slot });
        }
    }

    /// Whether a prompt about to begin in `slot` (owner set, no pass yet) is short of its whole pass's `pages` beside
    /// everything else (its slot's own stale charge, needPages at its old position, left out): xq.pool_plan.startFits.
    /// fn-final: measured as the pass's own start (Asker.start, its Stream.pool_seq): the pool's first waiter's
    /// reservation only if it waited before this pass was first seen (never the streams spilled for it).
    fn startShort(b: *const Lanes, slot: u32, pages: usize) bool {
        const p = b.runner.kvPool() orelse return false;
        const others = b.poolUsedFor(0, b.startAsker(slot)) -| b.needPages(slot);
        return !xq.pool_plan.startFits(p.capacity, others, pages);
    }

    /// The asker a pass in `slot` is (its Stream.pool_seq, stamped at its first start attempt); no owner: a new request.
    fn startAsker(b: *const Lanes, slot: u32) Asker {
        const o = b.owners[slot] orelse return .new;
        return if (o.pool_seq != 0) .{ .start = o.pool_seq } else .new;
    }

    /// The decode thread guarantees the next rounds' need: while it would not fit, the coldest running stream is
    /// paused and marked (spilled at the next verify, or at once when `now`: between rounds, before a prompt).
    /// `extra`: pages a prompt about to start needs. Never the last running stream, never `keep`.
    /// Fair: the victims picked in this call count as freed (their copies run; Pool.need waits for them), so only as
    /// many streams spill as the shortfall needs (the old loop counts a victim held until its copy-out is done, and
    /// so spilled every decoding stream for one long prompt: the Nov 25 soak).
    fn poolPressure(b: *Lanes, starting: ?struct { slot: u32, pages: usize }) void {
        const p = b.runner.kvPool() orelse return;
        const extra: usize = if (starting) |st| st.pages else 0;
        var going: usize = if (b.fair) b.outgoing() else 0;
        // fn-final (D1): a pass about to begin makes room beside the waiters that waited before it (Asker.start); a
        // running stream's growth is measured on the cards alone (never a spill for a reservation: the first comes back
        // as the cards drain, and a spill made for it would make the next stream on the host tier the first, and so on)
        const asker: Asker = if (starting) |st| b.startAsker(st.slot) else .cards;
        while (b.poolUsedFor(extra, asker) -| going > p.capacity) {
            var running: usize = 0;
            for (0..b.slots) |i| running += @intFromBool(b.owners[i] != null and !b.spilled[i] and !b.held[i] and !b.at_end[i]);
            if (running <= 1 and starting == null) return b.poolShortAlone();
            // fn-final (D1): a pass about to begin while an older waiter's pages are reserved takes only free pages: it
            // spills nothing (it waits, and claims its own pages if it is the oldest refused start)
            if (starting != null and b.reservesFor(asker)) {
                xq.pathRan("pool_start_hold");
                return;
            }
            const keep: ?u32 = if (starting) |st| st.slot else null;
            // fair: fair2's pick (a long fill between chunks first), never a held or at_end stream (fairVictim's filter)
            const picked = if (b.fair) b.fairVictim(keep) else if (b.victim(keep)) |v| Picked{ .slot = v, .why = "the coldest stream" } else null;
            const v = (picked orelse {
                if (starting == null) b.poolShortAlone();
                return;
            }).slot;
            // serial level 3: the head cannot fit beside the decoders and a short that starts (admitted just before)
            // never sends it out (each would, again and again); the short's pages come from the head's rows ahead
            if (b.serial and b.head.level == 3 and starting != null and b.fill_at[v] != null) return;
            const budget_ok = b.spillBytes() + @as(u64, b.needPages(@intCast(v))) * xq.pool.PAGE * 4 <= b.spill_budget;
            if (!budget_ok) {
                // the watchdog on or off: it waits on the cards (no spill, no growth) instead of the next rounds' pages
                // failing under the streams that run (PoolFull mid-stream)
                switch (xq.pool_plan.victimAction(budget_ok)) {
                    .hold => b.hold(v, "the host spill budget is full"),
                    .spill => unreachable,
                }
                continue;
            }
            // what poolUsed counts for it from here: marked, its need; handed over at once, its last spill's size too
            if (b.fair) going += if (starting != null) @max(p.spill_pages[v], b.needPages(@intCast(v))) else b.needPages(@intCast(v));
            const s = b.owners[v].?;
            b.claimEnd(s); // a claim holder sent to the host tier (fair: the serial head between chunks) waits as a spill
            s.paused = true;
            b.spilled[v] = true;
            b.fills[v].spill_t = xq.now();
            b.seq += 1;
            b.spill_seq[v] = b.seq;
            b.spill_ns[v] = nowNs();
            if (starting != null) {
                // between rounds already: the cards finish its last kernels, then the mapper takes it
                b.runner.syncAll() catch |e| std.log.err("flash: spill sync: {s}", .{@errorName(e)});
                p.spillRequest(v);
            } else b.spill_mark[v] = true;
            std.log.info("flash: the KV pool is short: slot {d} ({d} tokens, a {d}-token prompt) goes to the host tier: {s}", .{ v, b.runner.posOf(@intCast(v)), s.prompt().len, picked.?.why });
        }
    }

    /// Holds slot `v`'s stream on the cards (the watchdog on or off): paused, its pages kept, no growth; it runs again once its
    /// next 256 tokens fit (poolBetween, or the pool's tick when nothing runs: tickFn).
    fn hold(b: *Lanes, v: usize, why: []const u8) void {
        const s = b.owners[v] orelse return;
        s.paused = true;
        b.held[v] = true;
        xq.pathRan("pool_hold");
        std.log.warn("flash: {s}: slot {d} ({d} tokens) waits on the cards (paused, its pages kept, no growth) until pages free", .{ why, v, b.runner.posOf(@intCast(v)) });
    }

    /// After a round (the watchdog on or off), the pool still short of the running streams' next 256 tokens with no colder
    /// stream left to spill or hold: each running decoder whose next round's rows (a window of up to 64 and the slack)
    /// do not fit beside what everything else holds either waits on the cards (held) until pages free, or, at the KV
    /// pool's end (its next rows past the whole pool), ends as `length`: one reply's context limit is the pool's whole
    /// size. Never a round whose pages cannot come (PoolFull mid-stream fails every stream in the round).
    fn poolShortAlone(b: *Lanes) void {
        const p = b.runner.kvPool() orelse return;
        // spill or resume work in flight lands in a fraction of a second and the next round's need waits through it
        // (a busy mapper is progress): no hold on a shortfall that is only that
        if (p.busy()) return;
        // a resume not begun would take pages before the running streams' growth: back to the host tier (asked again
        // by poolBetween when it fits); the pool's first return keeps its request
        const first = b.poolFirst();
        for (0..b.slots) |i| if (b.spilled[i] and first != i and p.state(i) == .in_req) {
            _ = p.cancel(i);
        };
        for (0..b.slots) |i| {
            const s = b.owners[i] orelse continue;
            if (b.spilled[i] or b.held[i] or b.at_end[i] or b.fill_at[i] != null or s.finished) continue;
            const next = b.runner.poolStreamPages(@min(b.runner.posOf(@intCast(i)) + 64 + xq.pool.slack(), b.runner.context));
            // what the others hold, without a rescued return's reservation: the reservation spills colder streams, it
            // never holds the last one running (the rescued one comes back when that one ends or yields)
            const others = b.poolUsedAs(0, false) -| b.needPages(@intCast(i));
            if (!xq.pool_plan.holdNow(p.capacity, others, next)) continue; // its next round fits: it runs (only the look-ahead is short)
            switch (xq.pool_plan.shortStream(p.capacity, next)) {
                .hold => b.hold(i, "the KV pool is full under it"),
                .end => {
                    s.paused = true; // out of the next round; ended at the next poolBetween, as a lost stream is
                    b.at_end[i] = true;
                    xq.pathRan("pool_end_length");
                    std.log.warn("flash: slot {d}'s reply reached the KV pool's end at {d} tokens (its next rows need {d} pages a card of {d}): it ends as length, the server's limit for one reply", .{ i, b.runner.posOf(@intCast(i)), next, p.capacity });
                },
            }
        }
    }

    /// The lane host's progress watchdog's rescue (lane_host_progress.zig; TF_FLASH_PROGRESS_S), on the engine thread
    /// between rounds, for a stream that made no progress that long while nothing it waits on moved. A stream on the
    /// host tier: the coldest running decoders are marked for the host tier (handed to the mapper at the next verify,
    /// as poolPressure marks them), only as many as its return needs (the marked count as freed), never the last
    /// running decoder (its rounds reach poolBetween), and it comes back before older spills. A prompt that has not
    /// begun: priority (the lane host takes it first; admits asks again). Anything else: nothing.
    pub fn rescueFn(ctx: *anyopaque, s: *lanes.Stream, kind: api.progress.Kind) api.progress.Action {
        const b: *Lanes = @ptrCast(@alignCast(ctx));
        if (kind == .queued) {
            // not admitted: admits already counts every decoder spilling could free, so no spill helps it now; the lane
            // host puts it first in the queue (no later request passes it)
            xq.pathRan("progress_rescue_queued");
            return .priority;
        }
        const slot = b.slotOf(s) orelse {
            if (kind != .prompt) return .none;
            xq.pathRan("progress_rescue_wait");
            std.log.info("flash: progress watchdog: a {d}-token prompt that has not begun goes first (the pool could not take it: admits)", .{s.prompt().len});
            return .priority;
        };
        const p = b.runner.kvPool() orelse return .none;
        if (!b.spilled[slot]) {
            if (b.fill_at[slot] != null) {
                // a prompt pass on the cards with no chunk for T: its pages did not come (prefillStepFn retries the
                // chunk); marked streams to the mapper, colder ones to the host tier, now
                b.poolRoom(slot);
                xq.pathRan("progress_rescue_room");
                std.log.info("flash: progress watchdog: slot {d}'s prompt pass (row {d} of {d}) gets room: marked streams to the mapper, colder ones to the host tier", .{ slot, b.fill_at[slot].?, s.prompt().len });
                return .spill;
            }
            xq.pathRan("progress_rescue_none");
            std.log.info("flash: progress watchdog: slot {d} ({s}, {d} tokens) is on the cards: nothing to spill for it", .{ slot, @tagName(kind), b.runner.posOf(slot) });
            return .none;
        }
        if (b.rescue_seq[slot] == 0) {
            b.rescues += 1;
            b.rescue_seq[slot] = b.rescues; // its place in the rescue order: a later rescue never takes it
        }
        if (b.rescueFirst() != slot) {
            // behind an earlier rescue still on the host tier: it comes back after that one, before older spills
            xq.pathRan("progress_rescue_first");
            std.log.info("flash: progress watchdog: slot {d} ({d} tokens, {s}) on the host tier comes back after the earlier rescued slot {d}", .{ slot, b.runner.posOf(slot), @tagName(p.state(slot)), b.rescueFirst().? });
            return .priority;
        }
        // the first rescued: its return is counted (poolUsed); colder streams go until it fits, the last running one too
        // (with none running, the watchdog's tick brings it back: tickFn)
        const want = xq.pool_plan.returnMargin(p.capacity, b.returnPages(slot)); // its own pages: in poolUsed already
        var going: usize = 0;
        var marked: usize = 0;
        while (b.poolUsedFor(want, .first) -| going > p.capacity) {
            const v = b.victim(slot) orelse break;
            const pages = b.needPages(@intCast(v));
            if (b.spillBytes() + @as(u64, pages) * xq.pool.PAGE * 4 > b.spill_budget) break;
            going += pages;
            marked += 1;
            const o = b.owners[v].?;
            o.paused = true;
            b.spilled[v] = true;
            b.fills[v].spill_t = xq.now(); // fair2's fill stat (spill_s), as poolPressure's spills set it
            b.seq += 1;
            b.spill_seq[v] = b.seq;
            b.spill_ns[v] = nowNs();
            b.spill_mark[v] = true;
            std.log.info("flash: progress watchdog: slot {d} ({d} tokens) goes to the host tier so slot {d} comes back", .{ v, b.runner.posOf(@intCast(v)), slot });
        }
        // the marker names what happened: colder streams marked, or none could be (the last running one, the budget)
        if (marked > 0) xq.pathRan("progress_rescue_spill") else xq.pathRan("progress_rescue_first");
        std.log.info("flash: progress watchdog: slot {d} ({d} tokens, {s}) on the host tier comes back first; {d} colder streams marked for the host tier", .{ slot, b.runner.posOf(slot), @tagName(p.state(slot)), marked });
        return if (marked > 0) .spill else .priority;
    }

    /// The progress watchdog's "closer" (Rescue.short; engine thread, between rounds): pages `s` is short of what it
    /// waits for. Not on a card slot (a queued request, a prompt that has not begun): of admission, as `admits` counts
    /// it (the pool's shortfall less what spilling the running decoders within the spill budget would free); maxInt
    /// when it never fits. On the host tier: of its return (poolBetween's margin included). On the cards: 0.
    pub fn shortFn(ctx: *anyopaque, s: *lanes.Stream, _: api.progress.Kind, prompt: u32) u64 {
        const b: *Lanes = @ptrCast(@alignCast(ctx));
        const p = b.runner.kvPool() orelse return 0;
        const slot = b.slotOf(s) orelse {
            const want = b.runner.poolStreamPages(@min(prompt + xq.pool.slack() + 256, b.runner.context));
            if (want > p.capacity) return std.math.maxInt(u64);
            const used = b.poolUsed(want);
            if (used <= p.capacity) return 0;
            const short: u64 = used - p.capacity;
            var spillable: u64 = 0;
            for (0..b.slots) |i| if (b.owners[i] != null and !b.spilled[i] and !b.held[i] and b.fill_at[i] == null) {
                spillable += b.needPages(@intCast(i));
            };
            const page_bytes: u64 = xq.pool.PAGE * 4;
            const room: u64 = (b.spill_budget -| b.spillBytes()) / page_bytes; // pages the spill budget still takes
            return short -| @min(spillable, room);
        };
        if (!b.spilled[slot]) return 0;
        const margin = xq.pool_plan.returnMargin(p.capacity, b.returnPages(slot));
        const counted = b.poolFirst() == slot or p.state(slot) != .out; // in poolUsed already (reserved, or still mapped / moving)
        return b.poolUsedFor(if (counted) margin else b.returnPages(slot) + margin, if (b.poolFirst() == slot) .first else .new) -| p.capacity;
    }

    const Picked = struct { slot: usize, why: []const u8 };
    const AdmitWait = struct { prompt: u32 = 0, since: f64 = 0, logged: f64 = 0, seen: f64 = 0 };

    /// Pages of streams on their way out (marked, or handed to the mapper and copying): what poolUsed still counts
    /// until their pages are free.
    fn outgoing(b: *const Lanes) usize {
        const p = b.runner.kvPool() orelse return 0;
        var n: usize = 0;
        for (0..b.slots) |i| if (b.owners[i] != null and b.spilled[i]) switch (p.state(i)) {
            .none, .out_req, .out_working => n += if (p.state(i) == .none) b.needPages(@intCast(i)) else @max(p.spill_pages[i], b.needPages(@intCast(i))),
            else => {},
        };
        return n;
    }

    // ------------------------------------------------------------------ the fair policy (qwen4exp_pool_fair.zig)

    /// The slots as the fair policy reads them (between rounds).
    fn fairView(b: *const Lanes, buf: *[xq.MAX_SLOTS]fair.Slot) ?fair.View {
        const p = b.runner.kvPool() orelse return null;
        for (0..b.slots) |i| {
            const sl: u32 = @intCast(i);
            const s = b.owners[i] orelse {
                buf[i] = .{};
                continue;
            };
            const pos: usize = b.runner.posOf(sl);
            // a spilled stream keeps its pages promised while out (poolUsed counts none then): new prompts wait for
            // its return instead of filling the room a spill made for the decoders
            // (a fill: its whole prompt, so a younger prompt never takes the room it comes back to)
            buf[i] = if (b.spilled[i]) .{ .kind = .spilled, .pages = @max(
                if (p.state(i) == .none) b.needPages(sl) else @max(p.spill_pages[i], b.needPages(sl)),
                if (b.fill_at[i] != null and !b.serial) b.runner.poolStreamPages(@min(s.prompt().len + fair.grow(), b.runner.context)) else 0,
            ) } else if (b.fill_at[i]) |fill| .{
                .kind = .filling,
                .pos = @max(pos, fill),
                .prompt = s.prompt().len,
                .short = s.prompt_len -| s.cached <= fair.SHORT_ROWS,
                .admitted = b.admitted[i],
            } else .{
                .kind = if (s.finished) .finished else .decoding,
                .pos = pos,
                .admitted = b.admitted[i],
                .served = s.served orelse 0,
                .recent = b.resumed_at[i] != 0 and b.vrounds - b.resumed_at[i] < 32,
            };
        }
        return .{ .slots = buf[0..b.slots], .capacity = p.capacity, .layers = p.nlayers, .ctx = b.runner.context };
    }

    /// Pages promised to the head-of-line waiters before `key` (0: a new request, behind every one); a short
    /// prompt counts only waiters that have waited hol_short_s. A waiter the lane host has not asked about for 120 s
    /// is a release that never came: an error line, and its promise ends (fail open).
    fn holAhead(b: *Lanes, v: fair.View, key: usize, prompt: usize, now: f64) @TypeOf(b.waiters.ahead(v, 0, 0)) {
        if (!b.hol) return .{ .pages = 0, .oldest = null };
        for (&b.waiters.list) |*e| if (e.key != 0 and now - e.seen > 120) {
            std.log.err("flash: kv pool: a waiting {d}-token prompt was not asked about for {d:.0} s (its release never came): its promise ends", .{ e.prompt, now - e.seen });
            e.* = .{};
        };
        return b.waiters.ahead(v, key, if (prompt <= fair.SHORT_ROWS) now - b.hol_short_s else std.math.inf(f64));
    }

    /// prefillStepFn's start of a long prompt (fair): its reserve beside every promise and the waiters before it;
    /// else it waits there, a head-of-line waiter (its promise counted against every request after it).
    fn fairBegins(b: *Lanes, s: *lanes.Stream) bool {
        var buf: [xq.MAX_SLOTS]fair.Slot = undefined;
        const v = b.fairView(&buf) orelse return true;
        const now = xq.now();
        const key = @intFromPtr(s);
        const len = s.prompt().len;
        const ahead = b.holAhead(v, key, len, now);
        if (v.admitsBehind(ahead.pages, len)) {
            if (b.waiters.remove(key)) |was| std.log.info("flash: kv pool: the {d}-token prompt starts after {d:.1} s waiting for pages (head of line; {d} waiting behind it)", .{ len, now - was.since, b.waiters.count() });
            return true;
        }
        if (!b.hol) return b.admits(@intCast(len)); // no promise: the plain wait and its line
        const e = b.waiters.wait(key, len, now) orelse return b.admits(@intCast(len)); // the list is full: it waits unpromised
        if (e.logged == 0 or now - e.logged >= 30) {
            const at = v.split();
            std.log.info("flash: kv pool: a {d}-token prompt waits for pages, head of line ({d} a card promised to it, {d:.0} s so far; {d} waiting before it with {d}): decoders hold {d}, fills {d}, spills {d} of {d}; no decoding stream is spilled for it", .{ len, v.reserve(len), now - e.since, b.waiterCountBefore(e.seq), ahead.pages, at.decoders, at.fills, at.spills, v.capacity });
            e.logged = now;
        }
        return false;
    }

    fn waiterCountBefore(b: *const Lanes, seq: u64) usize {
        var n: usize = 0;
        for (b.waiters.list) |e| n += @intFromBool(e.key != 0 and e.seq < seq);
        return n;
    }

    /// admits, fair: the whole reserve beside every promise and every head-of-line waiter's; a wait logged when it
    /// starts, then every 30 s, naming the rule that holds it.
    fn fairAdmits(b: *Lanes, prompt: u32) bool {
        var buf: [xq.MAX_SLOTS]fair.Slot = undefined;
        const v = b.fairView(&buf) orelse return true;
        const now = xq.now();
        const found: ?*AdmitWait = for (&b.admit_waits) |*x| {
            if (x.prompt == prompt and x.since > 0) break x;
        } else null;
        const ahead = b.holAhead(v, 0, prompt, now);
        if (v.admitsBehind(ahead.pages, prompt)) {
            if (found) |w| {
                std.log.info("flash: kv pool: the {d}-token prompt starts after {d:.1} s waiting for pages", .{ prompt, now - w.since });
                w.* = .{};
            }
            return true;
        }
        // a new waiter takes a free entry, else the one asked about longest ago (a request that went away)
        const w = found orelse blk: {
            var old = &b.admit_waits[0];
            for (&b.admit_waits) |*x| if (x.seen < old.seen) {
                old = x;
            };
            old.* = .{ .prompt = prompt, .since = now };
            break :blk old;
        };
        w.seen = now;
        if (w.logged == 0 or now - w.logged >= 30) {
            const at = v.split();
            // the rule that holds it: the pages are there, but promised to a waiting long prompt
            if (ahead.oldest) |o| if (v.admits(prompt)) {
                std.log.info("flash: kv pool: a {s} {d}-token prompt queues behind a waiting {d}-token prompt ({d:.0} s waiting): {d} pages a card promised to the waiters (head of line)", .{ if (prompt <= fair.SHORT_ROWS) "short" else "long", prompt, o.prompt, now - o.since, ahead.pages });
                w.logged = now;
                return false;
            };
            std.log.info("flash: kv pool: a {d}-token prompt waits for pages ({d} a card, {d:.0} s so far): decoders hold {d}, fills {d}, spills {d} of {d}; no decoding stream is spilled for it", .{ prompt, v.reserve(prompt), now - w.since, at.decoders, at.fills, at.spills, v.capacity });
            w.logged = now;
        }
        return false;
    }

    const FillStat = struct { seen: f64 = 0, first: f64 = 0, chunks: u32 = 0, chunk_s: f64 = 0, rounds: u64 = 0, spill_s: f64 = 0, spill_t: f64 = 0, cut: u32 = 0 };

    /// Running decoding streams (not filling, not on the host tier, not ended).
    fn decoding(b: *const Lanes) usize {
        var n: usize = 0;
        for (0..b.slots) |i| if (b.owners[i]) |s| {
            n += @intFromBool(!b.spilled[i] and b.fill_at[i] == null and !s.finished);
        };
        return n;
    }

    /// admits, serial: a long prompt is always taken (it waits its turn inside, holding nothing, never in the lane
    /// host's queue where shorts would wait behind it); a short one when its hard need fits now or once the long
    /// fill between chunks goes to the host tier, except at the head's level 3 while min_decoders run.
    fn serialAdmits(b: *Lanes, prompt: u32) bool {
        if (prompt > fair.SHORT_ROWS) return true;
        const p = b.runner.kvPool() orelse return true;
        const now = xq.now();
        const w = &b.admit_waits[0]; // one line a 30 s for the shorts that wait
        if (b.head.level == 3 and b.decoding() >= b.min_decoders) {
            if (w.logged == 0 or now - w.logged >= 30) {
                std.log.info("flash: kv pool: a short {d}-token prompt queues: the long prompt in its prefill needs the pool beside {d} decoders (level 3: they thin to {d} as replies end)", .{ prompt, b.decoding(), b.min_decoders });
                w.logged = now;
            }
            return false;
        }
        const want = b.runner.poolStreamPages(@min(prompt + xq.pool.slack() + 256, b.runner.context));
        const used = b.poolUsed(want);
        if (used <= p.capacity) return true;
        // fn-final (D1): while the pool's first waiter (a return, a refused start, the serial head's next chunk) has
        // its pages reserved, a short is admitted only into what is free beside it: held, never by moving a long fill
        if (b.reservesFor(.new)) {
            xq.pathRan("pool_wait_reserve");
            if (w.logged == 0 or now - w.logged >= 30) {
                std.log.info("flash: kv pool: a short {d}-token prompt waits for pages: {d} of {d} a card with the pool's first waiter's pages reserved", .{ prompt, used, p.capacity });
                w.logged = now;
            }
            return false;
        }
        var fills: u64 = 0; // what the long fills between chunks would free
        for (0..b.slots) |i| if (b.owners[i] != null and !b.spilled[i] and b.fill_at[i] != null) {
            fills += b.needPages(@intCast(i));
        };
        if (used - p.capacity <= fills and b.spillBytes() + fills * xq.pool.PAGE * 4 <= b.spill_budget) return true;
        if (w.logged == 0 or now - w.logged >= 30) {
            std.log.info("flash: kv pool: a short {d}-token prompt waits for pages: the running streams' next tokens hold the pool ({d} of {d} a card), no long fill to move", .{ prompt, used, p.capacity });
            w.logged = now;
        }
        return false;
    }

    /// prefillStepFn's start of a long prompt, serial: its turn (the oldest long prompt not through its prefill) and
    /// its first chunk beside what the others hold (headFits); else it waits, holding nothing.
    fn serialBegins(b: *Lanes, s: *lanes.Stream) bool {
        const now = xq.now();
        const key = @intFromPtr(s);
        const len = s.prompt().len;
        const e = b.waiters.wait(key, len, now) orelse {
            std.log.warn("flash: kv pool: {d} long prompts wait already: a {d}-token prompt waits for a place in the queue", .{ fair.Waiters.MAX, len });
            return false;
        };
        const h = b.waiters.head().?;
        if (h.key != key) {
            if (e.logged == 0 or now - e.logged >= 30) {
                std.log.info("flash: kv pool: a {d}-token prompt waits its turn ({d:.0} s so far): one long prefill at a time, a {d}-token prompt's first ({d} waiting before it)", .{ len, now - e.since, h.prompt, b.waiterCountBefore(e.seq) });
                e.logged = now;
            }
            return false;
        }
        const end = @min(len, xq.chunkEnd(0, len));
        if (b.headFits(s, null, end)) return true;
        b.headClaim(s, null, end);
        return false;
    }

    /// fn-final (D1) under the serial policy: the head (the oldest long prompt not through its prefill) whose next chunk
    /// does not fit claims the pages that chunk maps toward (its end, the slack and the mapper's AHEAD, as
    /// fair.View.serialFits prices it) beyond what its slot is already counted at, so once it is the pool's first waiter
    /// no newer short takes them: the cards drain toward it. fair2's own rule (headFits, its levels) still decides when the
    /// chunk runs; the claim only keeps newer admissions out of its way.
    fn headClaim(b: *Lanes, s: *lanes.Stream, slot: ?u32, end: usize) void {
        const h = b.waiters.head() orelse return;
        if (h.key != @intFromPtr(s)) return;
        const target = b.runner.poolStreamPages(@min(end + xq.pool.slack() + xq.pool.AHEAD, b.runner.context));
        b.claimAs(s, target -| (if (slot) |sl| b.needPages(sl) else 0), true);
    }

    /// The serial head's chunk to `end` (slot null: its first, no slot yet) under its level's rule; a wait past
    /// head_wait_s raises the level (fair.View.serialFitsAt), each change logged. fn-final (review, Nov 29): beside the
    /// pool's first waiting return's margin too (headMargin), at every level.
    fn headFits(b: *Lanes, s: *const lanes.Stream, slot: ?u32, end: usize) bool {
        const key = @intFromPtr(s);
        var buf: [xq.MAX_SLOTS]fair.Slot = undefined;
        var v = b.fairView(&buf) orelse return true;
        v.margin = b.headMargin(s, slot);
        if (v.margin > 0) xq.pathRan("pool_head_margin");
        const now = xq.now();
        if (b.head.key != key) b.head = .{ .key = key, .since = now };
        // fn-final: a pool that cannot hold the head's chunk beside the short floor at all (nothing else held) skips the
        // levels that keep the floor (never in prod's pool; the 230-page starvecheck's floor alone is 312 pages)
        if (b.head.level < 2 and !v.floorFits(end, b.short_floor)) {
            b.head.level = 2;
            b.head.stall = 0;
            xq.pathRan("pool_head_nofloor");
            std.log.info("flash: kv pool: the long prompt's chunk to row {d} and the {d}-stream short floor do not fit the {d}-page pool at all: level 2 at once (no floor, decoders at their hard needs)", .{ end, b.short_floor, v.capacity });
        }
        if (v.serialFitsAt(if (slot) |sl| @as(usize, sl) else null, end, b.short_floor, b.head.level)) {
            b.head.stall = 0;
            return true;
        }
        if (b.head.stall == 0) {
            b.head.stall = now;
        } else if (now - b.head.stall >= b.head_wait_s and b.head.level < 3) {
            b.head.level += 1;
            b.head.stall = now;
            const sp = v.split();
            std.log.info("flash: kv pool: the long prompt in its prefill waited {d:.0} s for its chunk to row {d}: level {d} ({s}); decoders hold {d}, fills {d}, spills {d} of {d}", .{ b.head_wait_s, end, b.head.level, switch (b.head.level) {
                1 => "it takes the decoders' growth margin",
                2 => "and the short floor",
                else => "and new short requests queue while the decoders thin to the floor as their replies end",
            }, sp.decoders, sp.fills, sp.spills, v.capacity });
        }
        return false;
    }

    /// fn-final (review, Nov 29): the pages the head's chunk leaves free for the pool's first waiting return: its
    /// returnMargin, when that return binds the head's pass (it waited before the head was first seen:
    /// xq.pool_plan.reserves, so a stream spilled for this pass never holds it back) and is not the head's own slot.
    /// fairView already counts the return's pages (.spilled); without the margin the head's chunks could take the last
    /// pages its return asks for (poolBetween: returnFits) and keep a decoder on the host tier until the prefill ends.
    /// A claim (no slot) has no margin.
    fn headMargin(b: *const Lanes, s: *const lanes.Stream, slot: ?u32) usize {
        const f = b.firstWaiter() orelse return 0;
        const fs = f.slot orelse return 0;
        if (slot) |sl| if (sl == fs) return 0;
        if (!b.reservesFor(.{ .start = s.pool_seq })) return 0;
        return f.margin;
    }

    /// The pages a prompt about to start in `sl` asks for (prefillStepFn): `ask`, what roomFor / poolPressure make room
    /// for (fair2's number: beyond what poolUsed already counts for the slot, needPages at position 0); `fit`, what the
    /// pass must fit whole beside everything else (fn-watchdog4c's startShort convention: the slot's own charge left out,
    /// the full pages wanted). Default: both the whole prompt. TF_FLASH_POOL_START_NEED=1: the slot's last occupant's
    /// position forgotten first, and under the serial policy a long prompt's first chunk only (ask = its pages less the
    /// slot's charge at position 0, fit = its full pages).
    const StartPages = struct { ask: usize, fit: usize };
    fn startPages(b: *Lanes, s: *const lanes.Stream, sl: u32, short: bool) StartPages {
        const whole = b.runner.poolStreamPages(@min(s.prompt().len + xq.pool.slack() + 256, b.runner.context));
        if (!b.start_need) return .{ .ask = whole, .fit = whole };
        xq.pathRan("pool_start_need");
        b.runner.forgetPos(sl);
        if (!b.serial or short) return .{ .ask = whole, .fit = whole };
        const ids = s.prompt();
        // where the pass can start: a kept state of its prefix (VRAM) or the deepest host-tier match, as beginSlot
        // restores them; its first chunk from there
        var from: usize = 0;
        if (s.reuse.saved) |saved| {
            const k: *const Kept = @ptrCast(@alignCast(saved));
            if (k.snap.at < ids.len) from = k.snap.at;
        } else from = b.hostDepth(ids);
        // TF_FLASH_POOL_CHUNK_DECODE: its first piece as chunkSlot will cut it (chunkEnd's window, the marks aside)
        const first = b.runner.poolStreamPages(@min(xq.subEnd(from, xq.chunkEnd(from, ids.len), b.chunkCap(false, sl)) + xq.pool.slack() + 256, b.runner.context));
        return .{ .ask = @min(whole, first -| b.needPages(sl)), .fit = @min(whole, first) };
    }

    /// The depth hostTake would restore `ids` from (its deepest host-tier match), without taking it; 0: none.
    fn hostDepth(b: *const Lanes, ids: []const u32) usize {
        if (b.closing or !b.ledger.enabled()) return 0;
        var marks: [snap_host.MAX_ENTRIES]u32 = undefined;
        var n: usize = 0;
        for (b.ledger.entries[0..b.ledger.len]) |e| {
            if (!e.host or e.at == 0 or e.at >= ids.len) continue; // hostTake's rule (08191fb37): a state at the prompt's full length is not restored
            marks[n] = e.at;
            n += 1;
        }
        std.mem.sort(u32, marks[0..n], {}, std.sort.asc(u32));
        var h = std.hash.Wyhash.init(0);
        var done: u32 = 0;
        var deepest: usize = 0;
        for (marks[0..n]) |m| {
            h.update(std.mem.sliceAsBytes(ids[done..m]));
            done = m;
            var probe = h;
            probe.update(std.mem.asBytes(&m));
            if (b.ledger.findHost(probe.final()) != null) deepest = m;
        }
        return deepest;
    }

    /// A serial long prompt's prefill is through: out of the queue, the next one's turn, and its line.
    fn serialDone(b: *Lanes, s: *lanes.Stream, slot: u32) void {
        if (b.graph_count) std.log.info("flash: batched graphs recorded since the start: {d} (TF_FLASH_GRAPH_COUNT)", .{xq.Runner.srvTimes().records});
        const key = @intFromPtr(s);
        _ = b.waiters.remove(key);
        const level = b.head.level;
        if (b.head.key == key) b.head = .{};
        const f = b.fills[slot];
        const now = xq.now();
        std.log.info("flash: kv pool: a {d}-token prompt's prefill: {d:.1} s waiting (its turn and its first chunk's pages), {d:.1} s from its first chunk to its end: {d} chunks running {d:.1} s beside {d} decode rounds, {d:.1} s on the host tier; level {d}", .{ s.prompt().len, f.first - f.seen, now - f.first, f.chunks, f.chunk_s, b.vrounds - f.rounds, f.spill_s, level });
        if (b.chunk_decode > 0) std.log.info("flash: kv pool: TF_FLASH_POOL_CHUNK_DECODE: {d} of its {d} chunks cut to {d} rows beside decoders", .{ f.cut, f.chunks, b.chunk_decode });
        b.fills[slot] = .{};
        if (b.runner.timing and b.chunk_decode > 0) {
            var buf: [640]u8 = undefined;
            var w: std.Io.Writer = .fixed(&buf);
            for (b.cut_hist_s, b.cut_hist_n, b.cut_hist_r, 0..) |t, n, rows, k| if (n > 0) w.print(" {d}K+ {d:.0} ms (n {d}, {d} rows avg, {d:.0} ms per 1,024 rows);", .{ k * 32, t * 1e3 / @as(f64, @floatFromInt(n)), n, rows / n, t * 1e3 * 1024 / @as(f64, @floatFromInt(rows)) }) catch break;
            std.log.info("flash: long pieces of cut windows by the context they start at (host-timed, since the last line; uncut windows are in the next line):{s}", .{w.buffered()});
            b.cut_hist_s = @splat(0);
            b.cut_hist_n = @splat(0);
            b.cut_hist_r = @splat(0);
        }
        if (b.runner.timing) {
            var buf: [512]u8 = undefined;
            var w: std.Io.Writer = .fixed(&buf);
            for (b.chunk_hist_s, b.chunk_hist_n, 0..) |t, n, k| if (n > 0) w.print(" {d}K+ {d:.0} ms (n {d});", .{ k * 32, t * 1e3 / @as(f64, @floatFromInt(n)), n }) catch break;
            std.log.info("flash: long chunks by the context they start at, ms each (host-timed, since the last line):{s}", .{w.buffered()});
            b.chunk_hist_s = @splat(0);
            b.chunk_hist_n = @splat(0);
        }
    }

    /// Whether fill `slot`'s chunk to `end` may run (fair.View.chunkFits).
    fn chunkFits(b: *const Lanes, slot: u32, end: usize) bool {
        var buf: [xq.MAX_SLOTS]fair.Slot = undefined;
        const v = b.fairView(&buf) orelse return true;
        return v.chunkFits(slot, end);
    }

    /// A fill that waits for pages this call (prefillStepFn's false): a line when it starts waiting, then every 30 s.
    fn fillWaits(b: *Lanes, slot: u32, at: usize, len: usize, why: []const u8) bool {
        if (b.owners[slot]) |s| s.fill_waits = true; // the lane host's `pool` order polls on to the next fill
        if (b.chunk_decode > 0 and b.win_cut[slot]) b.wait_mid[slot] = true; // TF_FLASH_POOL_CHUNK_DECODE: a cut window part-run
        const now = xq.now();
        if (b.stall_since[slot] == 0) b.stall_since[slot] = now;
        if (b.stall_logged[slot] == 0 or now - b.stall_logged[slot] >= 30) {
            var buf: [xq.MAX_SLOTS]fair.Slot = undefined;
            if (b.fairView(&buf)) |v| {
                const sp = v.split();
                std.log.info("flash: kv pool: slot {d}'s prefill waits for pages at {d} of {d} rows ({s}, {d:.0} s so far): decoders hold {d}, fills {d}, spills {d} of {d}", .{ slot, at, len, why, now - b.stall_since[slot], sp.decoders, sp.fills, sp.spills, v.capacity });
            }
            b.stall_logged[slot] = now;
        }
        return false;
    }

    /// A fill whose chunk runs: the end of its wait, if it waited.
    fn fillGoes(b: *Lanes, slot: u32, at: usize, len: usize) void {
        if (b.stall_since[slot] == 0) return;
        std.log.info("flash: kv pool: slot {d}'s prefill goes on at {d} of {d} rows after {d:.1} s waiting for pages", .{ slot, at, len, xq.now() - b.stall_since[slot] });
        b.stall_since[slot] = 0;
        b.stall_logged[slot] = 0;
    }

    /// The fair victim (fair.View.victim) and why, for the spill line.
    fn fairVictim(b: *const Lanes, keep: ?u32) ?Picked {
        var buf: [xq.MAX_SLOTS]fair.Slot = undefined;
        const v = b.fairView(&buf) orelse return null;
        const w = v.victim(if (keep) |k| @as(usize, k) else null) orelse return null;
        // fairView has no held or at_end kinds (both read as decoding): such a pick falls back to the lanes' own victim,
        // which skips both. Mandatory, not cosmetic: the held sweep in poolBetween unpauses every held slot, and a held
        // slot sent to the host tier would run while its pages are moving; an at_end one is ending as length
        if (b.held[w.slot] or b.at_end[w.slot]) {
            xq.pathRan("pool_fair_victim_skip");
            const o = b.victim(keep) orelse return null;
            return .{ .slot = o, .why = "the coldest stream (fair2's pick was held or at the pool's end)" };
        }
        return .{ .slot = w.slot, .why = switch (w.why) {
            .prefill_waits => "a long prompt mid-pass waits there instead of a decoding stream",
            .coldest_decoder => "the coldest decoding stream (no long prompt mid-pass to wait instead)",
        } };
    }

    /// The coldest running stream: least recently served, then youngest; one back within 32 rounds only if no
    /// other. Null: none (all paused, or only `keep`).
    fn victim(b: *const Lanes, keep: ?u32) ?usize {
        var best: ?usize = null;
        var best_key: [3]u64 = undefined;
        for (0..b.slots) |i| {
            const s = b.owners[i] orelse continue;
            if (b.spilled[i] or b.held[i] or b.at_end[i] or b.fill_at[i] != null or (keep != null and keep.? == i)) continue; // never a filling one (nor a held one)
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
        defer b.publishPool(); // fn-final: the census after the release (the idle one included: no host loop may follow)
        b.settle() catch {};
        _ = b.waiters.remove(@intFromPtr(s)); // a waiter that never began has no slot: its promise ends here
        if (b.head.key == @intFromPtr(s)) b.head = .{};
        b.claimEnd(s); // a refused start released before it began: its claim ends with it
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
        b.rescue_seq[slot] = 0;
        b.held[slot] = false;
        b.at_end[slot] = false;
        b.stall_since[slot] = 0;
        b.stall_logged[slot] = 0;
        b.fills[slot] = .{};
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
        // fn-final (the stall-1 question): the pool idle again (no stream owns a slot): its count, for a window's
        // leak check after its load: the room (capacity less every slot's need) back at the capacity, no host copy,
        // nothing claimed or waiting. The ended streams' pages stay mapped to their slots as surplus (stealable)
        var any = false;
        for (0..b.slots) |i| any = any or b.owners[i] != null;
        if (!any) if (b.runner.kvPool()) |p| {
            xq.pathRan("pool_idle");
            std.log.info("flash: kv pool idle: room {d} of {d} pages a card (expected: all of them), host copies {d} MiB, {d} pages made, claim {s}, serial waiters {d}", .{ p.room(), p.capacity, p.hostHeld() >> 20, @atomicLoad(usize, &p.created, .monotonic), if (b.claim.s != null) "HELD" else "none", b.waiters.count() });
        };
        // no wakeOne (its 60 s wait, retired): the pool's tick, at the next host loop, without waiting (tickFn)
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
        b.fills[slot].spill_t = 0;
        return true;
    }

    /// A stream the lone driver ended: out of its slot, and out of Drafted's streams if it came from the lanes.
    fn forget(b: *Lanes, s: *lanes.Stream) void {
        if (b.wrap) |w| return w.backend().release(s); // its release reaches releaseFn
        _ = b.waiters.remove(@intFromPtr(s));
        b.claimEnd(s);
        if (b.slotOf(s)) |slot| {
            b.rescue_seq[slot] = 0;
            b.held[slot] = false;
            b.at_end[slot] = false;
            if (!b.unspill(slot)) {
                b.dead[slot] = true;
                b.owners[slot] = null;
                return;
            }
            b.owners[slot] = null;
            b.runner.poolRelease(slot);
            // no wakeOne (its 60 s wait, retired): the pool's tick, at the next host loop (tickFn)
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

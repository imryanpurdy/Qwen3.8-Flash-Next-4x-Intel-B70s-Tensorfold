//! Qwen3.8-Flash-Next (qwen4_exp) behind the XPU lane host: the method set native/xpu_lanes.zig drives
//! (select, reset, prompt, step, verifyMulti/keepPaths, logits, the prompt-cache snapshots and their
//! pinned-host tier) over qwen4exp_l1's four-card forward. One slot: the lane host queues further
//! streams. No drafter: `drafter` is the shape the lane code compiles against, never constructed.
const std = @import("std");
pub const ze = @import("ze");
const l1 = @import("qwen4exp_l1.zig");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const plem = @import("qwen4exp_ple_dev.zig");
const pleref = @import("qwen4exp_ple_ref.zig");
const tp4 = @import("qwen4exp_tp4.zig");
const absorb = @import("qwen4exp_absorb.zig");
pub const pathRan = dv.ran; // PATH-RAN markers (qwen4exp_dev.ran)
pub const pool = @import("qwen4exp_pool.zig");
pub const pool_plan = @import("qwen4exp_pool_plan.zig"); // the flash lanes' pool decisions, the watchdog on or off (pure)
pub const pool_fair = @import("qwen4exp_pool_fair.zig"); // the pool's fair policy (TF_FLASH_POOL_FAIR)
pub const ple = @import("qwen4exp_ple_dev.zig");
pub const wt = @import("qwen4exp_wt.zig"); // TF_FLASH_SNAP_DIRECT_HOST: the write-through host tier on the cards
pub const snap_arena = wt.arena;

/// The serving engine: TP4 (qwen4exp_tp4: dense layers and attention split across the cards, the decode
/// step replayed from a recorded list) unless a caller sets this before init (the single-card-dense path).
pub var engine_tp4 = true;
/// The MTP head (TP4): loaded at init when set (the server's drafter; --no-drafts or TF_FLASH_MTP=0 leave it out).
pub var mtp = false;
/// The head's drafts a round at most (verify windows of up to mtp_drafts + 1 rows): TF_FLASH_MTP_K (1..MAX_DRAFTS, default
/// 3, today's), set by the server before the lane host starts. The lane core's depth rule picks each round's depth up to
/// it; sampled streams and shared rounds keep their own caps (xpu_flash.zig).
pub var mtp_drafts: u32 = 3;
/// The deepest chain the engine's arrays hold (tp4.MAXK).
pub const MAX_DRAFTS: u32 = tp4.MAXK;
/// Today's draft count (the default; sampled streams' and shared rounds' cap unless their switches say otherwise).
pub const MTP_DRAFTS_DEFAULT: u32 = 3;
/// Per-draft arrays' depth (tp4.MAXD): the lanes' per-slot depth counts.
pub const MAXD: usize = tp4.MAXD;
/// Sets the draft count (and the pool's rows past a position, pool.slack()). Refuses 0 or more than MAX_DRAFTS.
pub fn setMtpDrafts(k: u32) !void {
    if (k == 0 or k > MAX_DRAFTS) return error.BadDraftCount;
    mtp_drafts = k;
    pool.chain_k = k;
}


pub const MAX_SLOTS = tp4.MAXS; // streams held at once (TP4; --parallel picks up to this many)
pub const MAX_ROWS = tp4.MAXR; // rows of one shared forward (verifyMulti's windows together, the head's absorb rows)
pub const VOCAB: usize = l1.VOCAB;
pub const D: usize = l1.D;
pub const MASK_WORDS = (VOCAB + 31) / 32;
pub const TAP_LAYERS = [5]usize{ 0, 0, 0, 0, 0 };
const NLY = l1.NLY;
const AKV: usize = 2;
const KV_ROW: usize = AKV * 256 * 2; // bf16 K (or V) bytes a position, one layer
const GDN_STATE: usize = l1.GV * 128 * 128 * 4;
const GDN_CONV: usize = 3 * l1.NCONV * 2;
const PLE_TAIL: usize = pleref.NT * pleref.WIDE * 2;
const IDX_ROW: usize = 128 * 2; // the indexer's raw key a position, and its pooled key a 4-key block (bf16)

/// An attention layer's kept bytes at `at` tokens: K rows, V rows, raw index keys, pooled blocks.
fn attnBytes(at: usize) usize {
    return 2 * at * KV_ROW + at * IDX_ROW + at / 4 * IDX_ROW;
}

pub fn now() f64 {
    return @as(f64, @floatFromInt(l1.nowNs())) / 1e9;
}

pub fn off(p: *anyopaque, bytes: usize) *anyopaque {
    return dv.off(p, bytes);
}

/// Prompt chunks of up to TMAX rows from the call's start, cut so a remainder under 64 rows runs on
/// its own: the GDN chunk kernels take multiples of 64, shorter rows go through the step kernels.
pub const chunkEnd = l1.chunkEnd;
/// chunkEnd's full chunk: the prompt cache's planned grid (xpu_flash.zig), so every mark is a cold cut.
pub const TMAX = l1.TMAX;
/// A chunk window's next piece under a cap (TF_FLASH_POOL_CHUNK_DECODE): multiples of 256 rows, the window's kernels.
pub const subEnd = l1.subEnd;
/// The cut's row quantum (subEnd's pieces are multiples of it; the server's PATH-RAN markers test rows against it).
pub const chunk_quantum = l1.chunks.QUANTUM;
/// A TF_FLASH_POOL_CHUNK_DECODE value: a multiple of 256 under TMAX, else null.
pub fn chunkCapOf(text: []const u8) ?usize {
    return l1.chunks.capOf(text, l1.TMAX);
}

/// Rank 0 as the lane code sees it: a drain and an allocation.
pub const RDev = struct {
    dev: *dv.Dev,
    allocated: u64 = 0,
    pub fn sync(r: *RDev) !void {
        try r.dev.sync();
    }
    pub fn alloc_(r: *RDev, n: usize) !*anyopaque {
        r.allocated += n;
        return r.dev.alloc(n);
    }
};

pub fn freeAfterQueue(d: *RDev, p: *anyopaque) void {
    d.dev.sync() catch return;
    d.dev.g.free(p);
}

/// The drafter the 27B lane code can attach; Flash-Next serves without one (its MTP head is a later rung).
pub const drafter = struct {
    pub const WIN: usize = 0;
    pub const Draw = struct { ctx: *anyopaque, row: *const fn (*anyopaque, u32, u64) anyerror!u32, gumbel: *const fn (*anyopaque, u64, u64) f64, temperature: f64 };
    pub const Round = struct { tokens: []const u32, terminal: u32, drafted: u32, accepted: u32 };
    pub const Drafter = struct {
        pub fn ctxBytes() usize {
            return 0;
        }
        pub fn use(_: *Drafter, _: u32) !void {
            return error.NoDrafter;
        }
        pub fn reset(_: *Drafter) void {}
        pub fn skip(_: *Drafter, _: u32) void {}
        pub fn addTaps(_: *Drafter, _: *anyopaque, _: u32) !void {
            return error.NoDrafter;
        }
        pub fn saveCtx(_: *Drafter, _: u32, _: *anyopaque) ![2]u32 {
            return error.NoDrafter;
        }
        pub fn restoreCtx(_: *Drafter, _: u32, _: *anyopaque, _: [2]u32) !void {
            return error.NoDrafter;
        }
        pub fn end(_: *Drafter) u64 {
            return 0;
        }
        pub fn restart(_: *Drafter, _: u64) void {}
        pub fn deinit(_: *Drafter) void {}
    };
    pub fn treeRound(_: *Drafter, _: u32, _: u32, _: u32, _: ?Draw, _: *[16]u32) !Round {
        return error.NoDrafter;
    }
};

/// Image input (--vision): the shared Qwen-VL geometry, and the checkpoint's vision config.
pub const qwen_vl = @import("core").qwen_vl;
pub const visionConfig = @import("qwen4exp_vision.zig").config;

pub const Runner = struct {
    wtier: ?*wt.Wt = null, // the write-through host tier (TF_FLASH_SNAP_DIRECT_HOST), started by wtStart
    gen: ?*l1.Gen = null,
    gen4: ?*tp4.Gen4 = null,
    ck: *ck.Ck,
    d: RDev,
    tp: u32 = 4,
    nslots: u32 = 1,
    pos: u32 = 0,
    last: u32 = 0,
    slot: u32 = 0,
    context: u32,
    seqs: [MAX_SLOTS]struct { pos: u32 = 0, last: u32 = 0 } = @splat(.{}),
    block: [MAX_ROWS]u32 = @splat(0), // the last forward's greedy pick a row
    taps_on: bool = false,
    on_taps: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque, *anyopaque, u32) anyerror!void } = null,
    acts: struct { taps: *anyopaque },
    logit_rows: []f32, // [MAX_ROWS][VOCAB]: the last forward's wanted rows
    nlog: usize = 0,
    ids32: [l1.TMAX]i32 = @splat(0),
    // MTP: each slot's held drafts, and whether its last trunk row waits (the head's hlast) for its next token
    held: [MAX_SLOTS][tp4.MAXD]u32 = undefined,
    held_rec: [MAX_SLOTS][tp4.MAXD]tp4.Rec = undefined, // each held draft's record (n 0: an argmax draft)
    nheld: [MAX_SLOTS]u32 = @splat(0),
    hpend: [MAX_SLOTS]bool = @splat(false),
    vwins: [MAX_SLOTS]struct { slot: u32, first: u32, width: u32 } = undefined, // the last verify's windows (a stream each)
    nvwins: usize = 0,
    vwide: bool = false, // the last verify had a window wider than one row: keepPaths moves the positions
    want_logits: bool = true, // the next verify's rows' logits to the host (a sampled or structured stream wants them)
    // TF_FLASH_COPY (set by the lane host): a round whose requests all hold no drafts (copies take the next windows)
    // still runs the head's absorb pass over their kept rows, so its cache has no gap when drafting resumes
    absorb_copies: bool = false,
    logit_mask: ?u64 = null, // TF_FLASH_LOGIT_ROWS: of those, only these rows (bit b: row b; null: every row)
    logit_have: ?u64 = null, // the last batched verify's copied rows when masked (rowLogits refuses the others)
    // TF_SRV_LOGITS=view: the last batched verify's rows in its graph's pinned plane ([nlog][VOCAB], read in place);
    // null: in logit_rows. Cleared by every forward before it runs (runNext, verifyMulti)
    logit_view: ?[*]const f32 = null,
    // TF_FLASH_TIMING (diagnostic): one-row forwards' time inside the engine, logged every 256
    t_ns: i64 = 0,
    t_n: u64 = 0,
    timing: bool = false,

    pub const Win = struct { slot: u32, ids: []const u32, parents: ?[]const i32 = null };

    /// TF_FLASH_TIMING=2: a batched forward's host time by part (tp4.SrvPart), summed while on.
    pub const SrvPart = tp4.SrvPart;
    pub const srv_parts = @typeInfo(tp4.SrvPart).@"enum".field_names.len;
    pub fn srvTiming(on: bool) void {
        tp4.srv_on = on;
    }
    /// fn-hostmt: how a replayed batched step's logits reach the host draws (tp4.SrvLogits); the server sets it from
    /// TF_SRV_LOGITS before load, the harness never does.
    pub const SrvLogits = tp4.SrvLogits;
    pub fn srvLogits(m: SrvLogits) void {
        tp4.srv_logits = m;
    }
    /// TF_FLASH_GRAPH_COUNT=1: batched graphs recorded counted without TF_FLASH_TIMING=2's laps.
    pub fn srvCount(on: bool) void {
        tp4.srv_count = on;
    }
    pub fn srvTimes() struct { ns: [srv_parts]i64, records: u64 } {
        return .{ .ns = tp4.srv_ns, .records = tp4.srv_records };
    }

    /// Q4_GRAPH_ANYSLOT: the batched graphs for every row count to `rows`, recorded before serving (tp4.prerecordB);
    /// the graphs recorded (0 with the switch off).
    pub fn prerecordGraphs(r: *Runner, rows: usize) !usize {
        const g4 = r.gen4 orelse return 0;
        return tp4.prerecordB(g4, 0, rows);
    }

    /// Q4_HGRAPH_ANYSLOT: the MTP head's graphs for every round shape up to `rows` absorbed rows in up to `slots`
    /// windows of up to `wmax` rows (the widest verify window the lanes plan), one-row windows from `plain` windows
    /// (TF_FLASH_PLAIN_STREAMS), every draft depth to the head's drafts (and the sampled host chain's one-pass graphs
    /// when Q4_SPEC is on, or Q4_CHAIN_HOST), recorded before serving (tp4.prerecordH): the graphs recorded (0 with
    /// the switch off) and the set's size and depths.
    pub const HeadPre = struct { recorded: usize = 0, shapes: usize = 0, dmin: usize = 0, dmax: usize = 0 };
    /// `dshared` (fn-depth): the deepest call of 2+ windows (mtp_drafts: every depth at every window count).
    pub fn prerecordHeadGraphs(r: *Runner, rows: usize, slots: usize, wmax: usize, plain: usize, dshared: usize) !HeadPre {
        const g4 = r.gen4 orelse return .{};
        const h = g4.head orelse return .{};
        const d0 = h.full or std.c.getenv("Q4_CHAIN_HOST") != null;
        const dmin: usize = if (d0) 0 else 1;
        const dmax: usize = mtp_drafts; // fn-kserve: the configured draft count (TF_FLASH_MTP_K)
        const n = try tp4.prerecordH(g4, rows, slots, wmax, plain, dmin, dmax, dshared);
        return .{ .recorded = n, .shapes = if (g4.hany) tp4.headSetSize(rows, slots, wmax, plain, dmin, dmax, dshared) else 0, .dmin = dmin, .dmax = dmax };
    }

    /// Q4_GRAPH_ANYSLOT (fn-wgraph): every slot's one-row decode step recorded before serving (tp4.prerecordOne, each
    /// slot selected in turn, the selection put back); the steps recorded.
    pub fn prerecordOneRows(r: *Runner) !usize {
        const g4 = r.gen4 orelse return 0;
        const was = r.slot;
        var n: usize = 0;
        for (0..r.nslots) |sl| {
            try r.select(@intCast(sl));
            n += try tp4.prerecordOne(g4);
        }
        try r.select(was);
        return n;
    }

    /// The server's pre-record is done: every graph recorded from here is one recorded while serving (tp4.servingBegin;
    /// TF_FLASH_NO_LIVE_RECORD=1: shapes without a graph run eager instead).
    pub fn servingBegin(r: *Runner) void {
        const g4 = r.gen4 orelse return;
        tp4.servingBegin(g4);
    }

    /// Graphs recorded while serving and eager runs (TF_FLASH_NO_LIVE_RECORD), each [trunk, one-row, head].
    pub fn liveCounts() struct { recorded: [3]u64, eager: [3]u64 } {
        return .{ .recorded = tp4.live_rec, .eager = tp4.live_eager };
    }

    /// Kernel launches appended so far, every card (the pre-record's size).
    pub fn launchCount() u64 {
        return dv.launch_count;
    }

    /// One kept slot state at `at` prompt tokens: every GDN layer's recurrence and conv window, every
    /// attention layer's K/V rows [0, at), the PLE block's 9-row window and n-gram history.
    pub const Snap = struct {
        at: u32,
        bytes: usize,
        tier: Tier = .device,
        gdn: [NLY]?*anyopaque = @splat(null), // GDN state then conv window, one buffer a GDN layer
        kv: [NLY]?*anyopaque = @splat(null), // K rows then V rows, one buffer an attention layer
        ple: ?*anyopaque = null,
        hist: [2]u32 = .{ pleref.eos, pleref.eos },
        // TP4: every layer's state is per card (its GDN heads, its K/V head, its copy of the indexer caches)
        card: [tp4.HL + 1][4]?*anyopaque = @splat(@splat(null)), // [HL]: the MTP head's cache, an attention layer's pieces
        hlast: [4]?*anyopaque = @splat(null), // the head's pending row (the prompt's last trunk row), each card's copy

        pub const Tier = enum { device, host };
    };

    pub fn init(dir: []const u8, context: u32) !*Runner {
        return initTp(dir, context, 4);
    }

    /// `ple_stream`: the n-gram table read from the checkpoint per lookup (NVMe + page cache) instead of
    /// 6.7 GiB a card resident.
    pub fn initTp(dir: []const u8, context: u32, tp_arg: u32) !*Runner {
        return initFlash(dir, context, tp_arg, true);
    }

    pub fn initFlash(dir: []const u8, context: u32, tp_arg: u32, ple_stream: bool) !*Runner {
        return initFlashSlots(dir, context, tp_arg, ple_stream, 1);
    }

    /// `slots` streams, each with its own state at the full context (TP4 only).
    pub fn initFlashSlots(dir: []const u8, context: u32, tp_arg: u32, ple_stream: bool, slots: u32) !*Runner {
        if (tp_arg != 4) return error.FlashNeedsTp4;
        const gpa = std.heap.c_allocator;
        l1.setContext(context);
        l1.lean = true;
        l1.ple_mode = if (ple_stream) .stream else .resident;
        const c = try gpa.create(ck.Ck);
        errdefer gpa.destroy(c);
        c.* = try ck.Ck.open(std.heap.page_allocator, dir); // the engine frees the reader's buffers with page_allocator
        if (engine_tp4) {
            tp4.mtp_on = mtp;
            tp4.pool_lazy = true; // streams map their pages as they start (poolEnsure); the host sets the capacity
            const g4 = try tp4.Gen4.initOpts(c, true, slots);
            const r = try gpa.create(Runner);
            r.* = .{
                .gen4 = g4,
                .nslots = slots,
                .ck = c,
                .d = .{ .dev = g4.dev(0) },
                .context = context,
                .acts = .{ .taps = g4.cd[0].logq },
                .logit_rows = try gpa.alloc(f32, MAX_ROWS * VOCAB),
            };
            try g4.resetStates();
            r.timing = std.c.getenv("TF_FLASH_TIMING") != null;
            for (0..4) |k| std.debug.print("flash: card {d} allocated {d:.2} GiB after load (context {d}, TP4)\n", .{ k, @as(f64, @floatFromInt(g4.dev(k).g.deviceBytes())) / (1 << 30), context });
            return r;
        }
        const g = try gpa.create(l1.Gen);
        errdefer gpa.destroy(g);
        g.* = try l1.Gen.init(c);
        const r = try gpa.create(Runner);
        r.* = .{
            .gen = g,
            .ck = c,
            .d = .{ .dev = &g.tp.devs[0] },
            .context = context,
            .acts = .{ .taps = g.log_dev },
            .logit_rows = try gpa.alloc(f32, MAX_ROWS * VOCAB),
        };
        try l1.resetStates(g);
        for (0..4) |k| std.debug.print("flash: card {d} allocated {d:.2} GiB after load (context {d})\n", .{ k, @as(f64, @floatFromInt(g.tp.devs[k].g.deviceBytes())) / (1 << 30), context });
        return r;
    }

    /// The KV pool (tp4.Gen4.pool*): want maps a slot toward `tokens` in the background, need waits for it,
    /// release hands a finished stream's pages back, start sets the capacity and starts the mapper.
    pub fn poolWant(r: *Runner, slot: u32, tokens: usize) void {
        if (r.gen4) |g4| g4.poolWant(slot, tokens);
    }
    pub fn poolNeed(r: *Runner, slot: u32, tokens: usize) !void {
        if (r.gen4) |g4| try g4.poolNeed(slot, tokens);
    }
    pub fn poolRelease(r: *Runner, slot: u32) void {
        r.wtFenceSlot(slot); // the write-through copies reading its pages land before the pages go
        if (r.gen4) |g4| g4.poolRelease(slot) catch |e| std.log.err("kv pool: release of slot {d}: {s}", .{ slot, @errorName(e) });
    }
    pub fn poolStart(r: *Runner, pages: usize) !void {
        if (r.gen4) |g4| try g4.poolStart(pages);
    }
    /// Physical pages the KV pool has made a card so far (the mapper's count; a log's read).
    pub fn poolMade(r: *const Runner) usize {
        const g4 = r.gen4 orelse return 0;
        return @atomicLoad(usize, &g4.pool.created, .monotonic);
    }
    pub fn poolRoom(r: *const Runner) usize {
        return if (r.gen4) |g4| g4.poolRoom() else 0;
    }
    /// The pool itself, for the lane engine's spill policy (its decode-thread calls: spillRequest, resumeRequest,
    /// state, resumed, dropSpilled).
    pub fn kvPool(r: *Runner) ?*pool.Pool {
        return if (r.gen4) |g4| &g4.pool else null;
    }
    /// The PLE table's host gather time so far, ns (TF_FLASH_TIMING: a round's share of it).
    pub fn pleGatherNs(r: *const Runner) i64 {
        const g4 = r.gen4 orelse return 0;
        const p = g4.ple orelse return 0;
        return p.gather_ns;
    }

    /// TF_FLASH_PLE_PROBE's counts (null: no probe).
    pub fn pleProbe(r: *const Runner) ?struct { rows: u64, hit: u64, missed: u64, hist: [6]u64 } {
        const g4 = r.gen4 orelse return null;
        const p = g4.ple orelse return null;
        if (!p.probe) return null;
        const s = p.probeStats();
        return .{ .rows = s.rows, .hit = s.hit, .missed = s.missed, .hist = s.hist };
    }

    pub fn pleProbeReset(r: *Runner) void {
        const g4 = r.gen4 orelse return;
        const p = g4.ple orelse return;
        p.probe_rows = 0;
        p.probe_hit = 0;
        p.probe_pages_missed = 0;
        p.gather_hist = @splat(0);
    }

    /// Every card drained (a spill's hand-off: the victim's last kernels are done).
    pub fn syncAll(r: *Runner) !void {
        if (r.gen4) |g4| for (0..4) |k| try g4.dev(k).sync();
    }
    pub fn poolStreamPages(r: *const Runner, tokens: usize) usize {
        return if (r.gen4) |g4| g4.poolStreamPages(tokens) else 0;
    }

    /// The least VRAM any card has left after load (its core total less what the engine allocated). Fails closed:
    /// an unreadable or implausible total is an error, never 0 or a guess (the owner's rule, 2026-11-23: the prompt-cache clamp
    /// and the KV pool size depend on it).
    pub fn minFreeVram(r: *Runner) !u64 {
        const g4 = r.gen4 orelse return error.NotLoaded;
        var least: u64 = std.math.maxInt(u64);
        for (0..4) |k| {
            const d = g4.dev(k);
            const total = try d.g.coreMemory();
            const used = d.g.deviceBytes();
            if (total < (16 << 30) or total > (256 << 30) or used >= total) {
                std.log.err("flash-next-xpu: card {d} reports {d} bytes of VRAM with {d} allocated: not believable", .{ k, total, used });
                return error.ImplausibleVram;
            }
            least = @min(least, total - used);
        }
        return least;
    }

    /// Card k's allocated bytes by load part (tp4.MemPart, in its order) and what it allocated since (lazy scratch,
    /// recorded steps' tables, kept states), for the boot breakdown.
    pub const MemPart = tp4.MemPart;
    pub fn memParts(r: *const Runner, k: usize) ?struct { parts: [tp4.mem_parts]usize, since: usize } {
        const g4 = r.gen4 orelse return null;
        return .{ .parts = g4.mem[k], .since = g4.tp.devs[k].g.deviceBytes() -| g4.mem_at[k] };
    }

    /// Card k's VRAM as the engine and the driver see it: allocated (deviceBytes: every device buffer and KV page made,
    /// none freed back), the core API's total, and Sysman's free and size (null if it fails).
    pub const SysMem = struct { free: u64, size: u64 };
    pub fn vramNow(r: *Runner, k: usize) !struct { alloc: u64, core: u64, sys: ?SysMem } {
        const g4 = r.gen4 orelse return error.NotLoaded;
        const d = g4.dev(k);
        const sys: ?SysMem = blk: {
            const m = d.g.memory() catch break :blk null; // without Sysman (WSL2) both are the core total
            break :blk .{ .free = m.free, .size = m.size };
        };
        return .{ .alloc = d.g.deviceBytes(), .core = try d.g.coreMemory(), .sys = sys };
    }

    pub fn deinit(r: *Runner) void {
        r.d.dev.sync() catch {};
        r.wtStop();
        // the process exits with the server; the cards' memory goes with the Level Zero context
    }

    pub fn deviceName(r: *Runner) []const u8 {
        return std.mem.sliceTo(&r.d.dev.g.props.name, 0);
    }

    pub fn select(r: *Runner, slot: u32) !void {
        if (slot >= r.nslots) return error.BadSlot;
        if (slot != r.slot) {
            r.store();
            r.slot = slot;
            r.pos = r.seqs[slot].pos;
            r.last = r.seqs[slot].last;
            r.nlog = 0;
        }
        if (r.gen4) |g4| try g4.select(slot);
    }

    pub fn store(r: *Runner) void {
        r.seqs[r.slot] = .{ .pos = r.pos, .last = r.last };
    }

    fn resetEngine(r: *Runner) !void {
        if (r.gen4) |g4| return g4.resetStates();
        try l1.resetStates(r.gen orelse return error.NotLoaded);
    }

    pub fn reset(r: *Runner) !void {
        try r.resetEngine();
        r.hpend[r.slot] = false;
        r.nheld[r.slot] = 0;
        r.pos = 0;
        r.last = 0;
        r.nlog = 0;
        r.store();
    }

    fn run(r: *Runner, ids: []const u32, want: usize, chunk: bool) !void {
        return r.runNext(ids, want, chunk, null);
    }

    /// run, with the next prompt chunk's ids (its PLE rows prefetched while this one runs on the cards).
    fn runNext(r: *Runner, ids: []const u32, want: usize, chunk: bool, next: ?[]const u32) !void {
        if (r.pos + ids.len > r.context) return error.ContextFull;
        const t0 = l1.nowNs();
        defer if (r.timing and ids.len == 1) {
            r.t_ns += l1.nowNs() - t0;
            r.t_n += 1;
            if (r.t_n % 256 == 0) std.log.info("flash: one-row forwards {d}, {d:.2} ms each inside the engine", .{ r.t_n, @as(f64, @floatFromInt(r.t_ns)) / 1e6 / @as(f64, @floatFromInt(r.t_n)) });
        };
        for (ids, 0..) |t, i| r.ids32[i] = @intCast(t);
        r.logit_have = null;
        r.logit_view = null;
        if (r.gen4) |g4| {
            var nx: [l1.TMAX]i32 = undefined;
            const nxs: ?[]const i32 = if (next) |n| blk: {
                for (n, 0..) |t, i| nx[i] = @intCast(t);
                break :blk nx[0..n.len];
            } else null;
            // an image prompt's chunk: its rows' M-RoPE offsets and the tower's rows over its pads (visBegin)
            if (chunk) try tp4.visBeforeChunk(g4, r.slot, r.pos, ids.len);
            defer if (chunk) tp4.visAfterChunk(g4);
            try tp4.forwardRowsNext(g4, r.ids32[0..ids.len], ids.len, r.pos, want, r.logit_rows, nxs);
            if (g4.head != null and chunk) {
                // a prompt chunk: the head's rows for it (one-row steps are the lane rounds', absorbed by drafts())
                try tp4.headPromptChunk(g4, r.slot, r.ids32[0..ids.len], r.pos, r.hpend[r.slot]);
                r.hpend[r.slot] = true;
            }
        } else try l1.forwardRows(r.gen orelse return error.NotLoaded, r.ids32[0..ids.len], ids.len, r.pos, want, r.logit_rows);
        r.nlog = want;
        r.pos += @intCast(ids.len);
    }

    /// The prompt from the slot's position, in 64-row chunks; `last`: its final row's logits are kept.
    pub fn prompt(r: *Runner, ids: []const u32, last: bool) !void {
        var at: usize = 0;
        while (at < ids.len) {
            const end = chunkEnd(at, ids.len);
            const want: usize = if (last and end == ids.len) 1 else 0;
            const nend = if (end < ids.len) chunkEnd(end, ids.len) else end;
            try r.runNext(ids[at..end], want, true, if (nend > end) ids[end..nend] else null);
            if (want == 1) r.last = l1.argmaxRow(r.logit_rows, 0, VOCAB);
            at = end;
        }
        r.store();
    }

    /// --vision: the image tower on card 3 (card 0 holds the most; load it before the KV pool takes what is left).
    pub fn visionOpen(r: *Runner) !void {
        const g4 = r.gen4 orelse return error.NoVision;
        try tp4.visionOpen(g4, 3);
    }
    pub fn hasVision(r: *const Runner) bool {
        const g4 = r.gen4 orelse return false;
        return g4.tower != null;
    }
    /// The selected slot's prompt pass begins with these images (none: text, its positions its own).
    pub fn visBegin(r: *Runner, ids: []const u32, images: anytype) !void {
        const g4 = r.gen4 orelse return if (images.len == 0) {} else error.NoVision;
        try tp4.visBegin(g4, r.slot, ids, images);
    }
    /// The selected slot's prompt is in: decode rows take its images' position offset.
    pub fn visEnd(r: *Runner) !void {
        const g4 = r.gen4 orelse return;
        try tp4.visEnd(g4, r.slot);
    }
    pub fn visDrop(r: *Runner, slot: u32) void {
        const g4 = r.gen4 orelse return;
        tp4.visDrop(g4, slot);
    }

    /// One decode row: `token` at the slot's position.
    pub fn step(r: *Runner, token: u32) !void {
        try r.run(&.{token}, 1, false);
        r.last = l1.argmaxRow(r.logit_rows, 0, VOCAB);
        r.store();
    }

    pub fn hasHead(r: *const Runner) bool {
        const g4 = r.gen4 orelse return false;
        return g4.head != null;
    }

    pub fn posOf(r: *const Runner, slot: u32) u32 {
        return if (slot == r.slot) r.pos else r.seqs[slot].pos;
    }

    /// A free slot taken by a new stream: its last occupant's position forgotten (beginSlot's reset zeroes it too, a
    /// step later; the KV pool's need, read in between, would otherwise price the new stream at the old one's length).
    pub fn forgetPos(r: *Runner, slot: u32) void {
        if (slot >= r.nslots) return;
        r.seqs[slot].pos = 0;
        if (slot == r.slot) r.pos = 0;
    }

    /// The lane round's windows: each a slot's pending token, then its drafts. One stream of one row: its recorded
    /// step. Otherwise one batched forward (tp4.forwardMulti, a slot's rows a verify window), row i's logits at row
    /// i. One-row windows are kept as they run; with a wider window the positions move in keepPaths.
    pub fn verifyMulti(r: *Runner, wins: []const Win) !void {
        var total: usize = 0;
        var wide = false;
        for (wins) |w| {
            if (w.parents) |pa| for (pa, 0..) |x, j| if (x != @as(i32, @intCast(j)) - 1) return error.TreesNotBuilt;
            total += w.ids.len;
            wide = wide or w.ids.len > 1;
        }
        if (wins.len == 0 or wins.len > MAX_SLOTS or total > MAX_ROWS) return error.WindowTooWide;
        r.nvwins = 0;
        r.vwide = false;
        r.logit_have = null;
        r.logit_view = null;
        if (!wide and wins.len == 1) {
            try r.select(wins[0].slot);
            try r.step(wins[0].ids[0]);
            r.block[0] = r.last;
            r.vwins[0] = .{ .slot = wins[0].slot, .first = 0, .width = 1 };
            r.nvwins = 1;
            if (r.gen4) |g4| try tp4.keepVerifyStreams(g4, 1);
            return;
        }
        const g4 = r.gen4 orelse return error.FlashOneRowWindows;
        r.store();
        var rows: [MAX_ROWS]tp4.Row = undefined;
        var t: usize = 0;
        for (wins, 0..) |w, i| {
            if (w.slot >= r.nslots) return error.BadSlot;
            const p = r.seqs[w.slot].pos;
            if (p + w.ids.len > r.context) return error.ContextFull;
            for (w.ids, 0..) |id, j| rows[t + j] = .{ .slot = w.slot, .id = @intCast(id), .pos = p + j };
            r.vwins[i] = .{ .slot = w.slot, .first = @intCast(t), .width = @intCast(w.ids.len) };
            t += w.ids.len;
        }
        r.nvwins = wins.len;
        g4.full_logits = r.want_logits;
        defer g4.full_logits = true;
        // the replayed step copies only the masked rows; an eager one (no graph) copies every row
        g4.logit_rows = if (r.want_logits and g4.want_graph) r.logit_mask else null;
        defer g4.logit_rows = null;
        try tp4.forwardMulti(g4, rows[0..total], r.logit_rows[0 .. total * VOCAB]);
        try tp4.keepVerifyStreams(g4, total);
        r.nlog = if (r.want_logits) total else 0;
        r.logit_have = g4.logit_rows;
        r.logit_view = if (r.want_logits) g4.logit_view else null;
        for (0..total) |i| r.block[i] = g4.best_rows[i];
        if (wide) {
            r.vwide = true;
            return;
        }
        for (wins, 0..) |w, i| {
            r.seqs[w.slot].pos += 1;
            r.seqs[w.slot].last = r.block[i];
        }
        r.pos = r.seqs[r.slot].pos;
        r.last = r.seqs[r.slot].last;
    }

    /// Window i keeps its first paths[i].len rows (a prefix: chains, no trees). One-row windows were kept as they ran.
    pub fn keepPaths(r: *Runner, paths: []const []const u32) !void {
        if (!r.vwide) {
            for (paths) |p| if (p.len != 1) return error.FlashOneRowWindows;
            return;
        }
        if (paths.len != r.nvwins) return error.BadKeep;
        const g4 = r.gen4 orelse return error.BadKeep;
        var keep: [MAX_SLOTS]usize = undefined;
        for (paths, 0..) |p, i| {
            if (p.len == 0 or p.len > r.vwins[i].width) return error.BadKeep;
            for (p, 0..) |row, j| if (row != j) return error.TreesNotBuilt;
            keep[i] = p.len;
        }
        try tp4.keepWindows(g4, keep[0..paths.len]);
        for (paths, 0..) |p, i| {
            const w = r.vwins[i];
            r.seqs[w.slot].pos += @intCast(p.len);
            r.seqs[w.slot].last = r.block[w.first + p.len - 1];
        }
        r.vwide = false;
        r.pos = r.seqs[r.slot].pos;
        r.last = r.seqs[r.slot].last;
    }

    /// One stream's draft request: its kept rows of the last verify (`kept`, their next tokens in `follow`) or, with
    /// kept null, its prompt's last row with the first drawn token `first`; then `depth` drafts held for it.
    /// `samp`: the stream's sampled-draft rule (null: argmax drafts, for greedy streams and those verified by exact match).
    /// `copied` (fn-copywide): depth 0 because a copy takes the stream's next window; with absorb_copies a call asking no
    /// drafts absorbs these requests' rows only.
    pub const DraftReq = struct { slot: u32, kept: ?u32, follow: []const u32, first: u32 = 0, start: u64, depth: u32, samp: ?tp4.Samp = null, copied: bool = false };
    pub const Samp = tp4.Samp;
    pub const Rec = tp4.Rec;

    /// The head absorbs every request's rows in one pass and chains to the deepest request's depth; each slot holds
    /// its first `depth` drafts (held[slot]) for its next verify window.
    pub fn drafts(r: *Runner, all: []const DraftReq) !void {
        const g4 = r.gen4 orelse return error.NoHead;
        const h = g4.head orelse return error.NoHead;
        if (all.len == 0) return;
        if (all.len > MAX_SLOTS) return error.TooManyStreams;
        // absorb-only rounds (a shared round past plain_streams) skip the head: its cache keeps a gap there, which
        // only costs acceptance later (the trunk verifies every draft). fn-copywide: with absorb_copies only the
        // requests a copy took (DraftReq.copied) are absorbed; the others skip as with copies off (adapt3 absorbed
        // every request: a 16-row head pass and depth-1 chain each plain round, -4.5 % greedy / -7.3 % sampled at 16)
        var depths: [MAX_SLOTS]u32 = undefined;
        var copied: [MAX_SLOTS]bool = undefined;
        var absorbs: [MAX_SLOTS]bool = undefined;
        for (all, 0..) |q, i| {
            depths[i] = q.depth;
            copied[i] = q.copied;
        }
        const how = absorb.pick(depths[0..all.len], copied[0..all.len], r.absorb_copies, absorbs[0..all.len]);
        if (how != .all) for (all, absorbs[0..all.len]) |q, absorbed| if (!absorbed) {
            r.nheld[q.slot] = 0;
            r.hpend[q.slot] = false;
        };
        if (how == .skip) return;
        var sub: [MAX_SLOTS]DraftReq = undefined;
        var reqs: []const DraftReq = all;
        if (how == .copied) {
            dv.ran("srv_copy_absorb");
            var m: usize = 0;
            for (all, absorbs[0..all.len]) |q, absorbed| if (absorbed) {
                sub[m] = q;
                m += 1;
            };
            reqs = sub[0..m];
        }
        r.store();
        var hr: [MAX_ROWS]tp4.Row = undefined; // the kept rows the head absorbs, window after window
        var slots: [MAX_SLOTS]usize = undefined;
        var n: usize = 0;
        var depth: u32 = 1;
        for (reqs, 0..) |q, qi| {
            if (q.slot >= r.nslots) return error.BadSlot;
            slots[qi] = q.slot;
            depth = @max(depth, @min(q.depth, mtp_drafts));
            if (q.kept) |j| {
                var vw: ?usize = null;
                for (r.vwins[0..r.nvwins], 0..) |w, i| if (w.slot == q.slot) {
                    vw = i;
                };
                const w = r.vwins[vw orelse return error.NoVerifyRows];
                if (j == 0 or j > w.width or q.follow.len < j or n + j > MAX_ROWS) return error.BadDraft;
                var src: [4]*anyopaque = undefined;
                for (0..4) |k| src[k] = dv.off(h.vh[k], @as(usize, w.first) * l1.WIDE * 2);
                try tp4.headIn(g4, n, src, j);
                for (0..j) |i| hr[n + i] = .{ .slot = q.slot, .id = @intCast(q.follow[i]), .pos = @intCast(q.start + i) };
                n += j;
            } else {
                if (n + 1 > MAX_ROWS) return error.BadDraft;
                const at = r.posOf(q.slot);
                if (at == 0) return error.NoPrompt;
                var src: [4]*anyopaque = undefined;
                for (0..4) |k| src[k] = h.hlast[q.slot][k];
                try tp4.headIn(g4, n, src, 1);
                hr[n] = .{ .slot = q.slot, .id = @intCast(q.first), .pos = at - 1 };
                n += 1;
            }
            r.hpend[q.slot] = false;
        }
        var out: [MAX_SLOTS][tp4.MAXD]u32 = undefined;
        for (reqs, 0..) |q, x| h.samp[x] = q.samp;
        try tp4.chainFrom(g4, hr[0..n], depth, &out, slots[0..reqs.len]);
        for (reqs, 0..) |q, x| {
            const k = @min(q.depth, mtp_drafts);
            @memcpy(r.held[q.slot][0..k], out[q.slot][0..k]);
            @memcpy(r.held_rec[q.slot][0..k], h.recs[x][0..k]);
            r.nheld[q.slot] = k;
        }
    }

    pub fn logits(r: *Runner) ![]f32 {
        if (r.nlog == 0) return error.NoLogits;
        return r.rowLogits(@intCast(r.nlog - 1));
    }

    pub fn rowLogits(r: *Runner, row: u32) ![]f32 {
        if (row >= r.nlog) return error.NoLogits;
        // a masked verify left the other rows stale: a read of one fails closed
        if (r.logit_have) |m| if (row >= 64 or (m >> @intCast(row)) & 1 == 0) {
            dv.ran("srv_logit_rows_refused");
            return error.NoLogits;
        };
        if (r.logit_view) |v| return @constCast(v[@as(usize, row) * VOCAB ..][0..VOCAB]);
        return r.logit_rows[@as(usize, row) * VOCAB ..][0..VOCAB];
    }

    /// Greedy rows among each row's allowed tokens (grammar bits), on the host logits.
    pub fn argmaxMasked(r: *Runner, rows: []const u32, bits: []const u32, words: usize, out: []u32) !void {
        for (rows, 0..) |row, i| {
            const l = try r.rowLogits(row);
            const m = bits[i * words ..][0..words];
            var best: ?usize = null;
            for (l, 0..) |v, id| {
                if (id / 32 >= words or (m[id / 32] >> @intCast(id % 32)) & 1 == 0) continue;
                if (best == null or v > l[best.?]) best = id;
            }
            out[i] = @intCast(best orelse return error.NoAllowedToken);
        }
    }

    // ---------------------------------------------------------------- the prompt cache's states

    /// TP4: what card k keeps of layer li at `at` tokens. Each card's GDN heads are its own. An attention
    /// layer's K/V head is the same bits on cards 0/1 and 2/3, and its indexer caches the same on all four, so
    /// one copy of each is kept, on a card that rotates with the attention layer (K/V on the even or the odd
    /// card of each pair, the indexer on card ai % 4) so every card holds the same share; the others restore
    /// from it. 63 -> 28 KB a token for the four cards together.
    fn kvKeeper(k: usize, ai: usize) usize {
        return (k & ~@as(usize, 1)) + ai % 2;
    }
    fn idxKeeper(ai: usize) usize {
        return ai % 4;
    }
    /// TP4 snapshot layers: the trunk's, then the MTP head's cache (HL) when it is loaded.
    fn snapLayers(head: bool) usize {
        return NLY + @intFromBool(head);
    }
    fn isAttn4(li: usize) bool {
        return li == tp4.HL or l1.isAttnLayer(li);
    }
    fn layerBytes4(li: usize, at: usize, k: usize) usize {
        if (!isAttn4(li)) return tp4.GV_L * 128 * 128 * 4 + 3 * tp4.NCONV_L * 2;
        const ai = li / 4;
        var n: usize = 0;
        if (kvKeeper(k, ai) == k) n += 2 * at * 512;
        if (idxKeeper(ai) == k) n += idxRawBytes(at) + at / 4 * IDX_ROW;
        return n;
    }
    /// TP4: the raw indexer keys a state keeps at `at` tokens: rows [0, at), or with the pool's rings
    /// (TF_FLASH_IKC_RING) the ring's first min(at, RING_ROWS) rows, which are rows [0, at) below RING_ROWS and the
    /// whole ring past it (a ring holds no rows past its page: a longer copy would run into the pooled keys).
    fn idxRawBytes(at: usize) usize {
        return (if (pool.ikc_ring) @min(at, pool.RING_ROWS) else at) * IDX_ROW;
    }

    /// The four cards' bytes of a kept state together (the host tier's charge).
    pub fn snapTotalBytes(r: *const Runner, at: u32) usize {
        if (r.gen4 == null) return r.snapBytes(at) * r.tp;
        var m: usize = PLE_TAIL;
        for (0..snapLayers(r.hasHead())) |li| for (0..4) |k| {
            m += layerBytes4(li, at, k);
        };
        if (r.hasHead()) m += 4 * l1.WIDE * 2;
        return m;
    }

    pub fn snapBytes(r: *const Runner, at: u32) usize {
        if (r.gen4 != null) {
            // the fullest card's bytes: what --prompt-cache-gib (a card's budget) is checked against
            var most: usize = 0;
            for (0..4) |k| {
                var m: usize = if (k == 0) PLE_TAIL else 0;
                for (0..snapLayers(r.hasHead())) |li| m += layerBytes4(li, at, k);
                if (r.hasHead()) m += l1.WIDE * 2;
                most = @max(most, m);
            }
            return most;
        }
        var n: usize = PLE_TAIL;
        for (0..NLY) |li| n += if (l1.isAttnLayer(li)) attnBytes(at) else GDN_STATE + GDN_CONV;
        return n;
    }

    pub fn slotBytes(r: *const Runner) usize {
        return r.snapBytes(r.context);
    }

    fn copy(r: *Runner, dst: *anyopaque, src: *anyopaque, n: usize) !void {
        if (n == 0) return;
        try ze.check(r.d.dev.g.api.zeCommandListAppendMemoryCopy(r.d.dev.list, dst, src, n, null, 0, null));
    }

    /// The slot's state as it stands (the prompt pass is at `at`), copied into fresh VRAM.
    fn copyOn(d: *dv.Dev, dst: *anyopaque, src: *anyopaque, n: usize) !void {
        if (n == 0) return;
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst, src, n, null, 0, null));
    }

    /// TP4: the layer's pieces on card k, in the snapshot's order, with their sizes.
    const Piece = struct { p: ?*anyopaque, n: usize };

    /// Layer li's pieces in the order a snapshot buffer holds them, as card k keeps them (layerBytes4); on a
    /// restore card k reads them from card `src` (its K/V partner for K/V, card 0 for the indexer).
    fn pieces4(g4: *tp4.Gen4, k: usize, li: usize, at: usize) [4]Piece {
        const cd = &g4.cd[k];
        const none: Piece = .{ .p = null, .n = 0 };
        if (!isAttn4(li)) return .{ .{ .p = cd.s0[li], .n = tp4.GV_L * 128 * 128 * 4 }, .{ .p = cd.cin[li], .n = 3 * tp4.NCONV_L * 2 }, none, none };
        var out: [4]Piece = .{ none, none, none, none };
        const ai = li / 4;
        if (kvKeeper(k, ai) == k) {
            out[0] = .{ .p = cd.kc[li], .n = at * 512 };
            out[1] = .{ .p = cd.vc[li], .n = at * 512 };
        }
        if (idxKeeper(ai) == k) {
            out[2] = .{ .p = cd.qsa.ikc[li], .n = idxRawBytes(at) };
            out[3] = .{ .p = cd.qsa.pooled[li], .n = at / 4 * IDX_ROW };
        }
        return out;
    }

    fn saveSlot4(r: *Runner, g4: *tp4.Gen4, at: u32) !Snap {
        var s: Snap = .{ .at = at, .bytes = r.snapBytes(at), .hist = g4.hist };
        errdefer r.dropSnap(s);
        if (g4.head) |h| if (r.hpend[r.slot]) for (0..4) |k| {
            const b = try g4.dev(k).alloc(l1.WIDE * 2);
            s.hlast[k] = b;
            try copyOn(g4.dev(k), b, h.hlast[r.slot][k], l1.WIDE * 2);
        };
        for (0..snapLayers(g4.head != null)) |li| for (0..4) |k| {
            const n = layerBytes4(li, at, k);
            if (n == 0) continue;
            const d = g4.dev(k);
            const b = try d.alloc(n);
            s.card[li][k] = b;
            var o: usize = 0;
            for (pieces4(g4, k, li, at)) |pc| {
                if (pc.n == 0) continue;
                try copyOn(d, off(b, o), pc.p orelse return error.NotLoaded, pc.n);
                o += pc.n;
            }
        };
        if (g4.ple) |p| {
            const b = try g4.dev(0).alloc(PLE_TAIL);
            s.ple = b;
            try copyOn(g4.dev(0), b, p.tail, PLE_TAIL);
        }
        for (0..4) |k| try g4.dev(k).sync();
        return s;
    }

    fn restoreSlot4(r: *Runner, g4: *tp4.Gen4, s: *const Snap) !void {
        return r.restoreSlot4From(g4, s, false);
    }

    /// `host_ok` (TF_FLASH_HOST_KEEP): a host-tier state's pinned buffers are the copies' sources, as moveSnap4's
    /// promotion reads them (one context over the four cards: every card reads any card's pinned host); the same
    /// bytes reach the same rows, and no device buffer is made.
    fn restoreSlot4From(r: *Runner, g4: *tp4.Gen4, s: *const Snap, host_ok: bool) !void {
        if (s.tier != .device and !(host_ok and s.tier == .host)) return error.SnapOnHost;
        try g4.resetStates();
        const at: usize = s.at;
        // the head's cache only if the state has it (a state kept without the head leaves it zeroed: cold drafts)
        const nl = if (g4.head != null and s.card[tp4.HL][0] != null) snapLayers(true) else NLY;
        for (0..nl) |li| for (0..4) |k| {
            const d = g4.dev(k);
            const cd = &g4.cd[k];
            if (!isAttn4(li)) {
                const b = s.card[li][k] orelse return error.BadSnap;
                try copyOn(d, cd.s0[li] orelse return error.NotLoaded, b, tp4.GV_L * 128 * 128 * 4);
                try copyOn(d, cd.cin[li] orelse return error.NotLoaded, off(b, tp4.GV_L * 128 * 128 * 4), 3 * tp4.NCONV_L * 2);
                continue;
            }
            // K/V from whichever card of the pair kept them, the indexer from its keeper (a buffer holds K/V
            // first when its card kept both)
            const ai = li / 4;
            const kk = kvKeeper(k, ai);
            const kv = s.card[li][kk] orelse return error.BadSnap;
            try copyOn(d, cd.kc[li] orelse return error.NotLoaded, kv, at * 512);
            try copyOn(d, cd.vc[li] orelse return error.NotLoaded, off(kv, at * 512), at * 512);
            const ik = idxKeeper(ai);
            const ix = s.card[li][ik] orelse return error.BadSnap;
            const io: usize = if (kvKeeper(ik, ai) == ik) 2 * at * 512 else 0;
            try copyOn(d, cd.qsa.ikc[li] orelse return error.NotLoaded, off(ix, io), idxRawBytes(at));
            try copyOn(d, cd.qsa.pooled[li] orelse return error.NotLoaded, off(ix, io + idxRawBytes(at)), at / 4 * IDX_ROW);
        };
        if (g4.ple) |p| if (s.ple) |b| try copyOn(g4.dev(0), p.tail, b, PLE_TAIL);
        r.hpend[r.slot] = false;
        if (g4.head) |h| if (s.hlast[0] != null) {
            for (0..4) |k| try copyOn(g4.dev(k), h.hlast[r.slot][k], s.hlast[k].?, l1.WIDE * 2);
            r.hpend[r.slot] = true;
        };
        g4.hist = s.hist;
        for (0..4) |k| try g4.dev(k).sync();
        r.pos = s.at;
        r.nlog = 0;
        r.store();
    }

    /// TP4 tier moves: every per-card buffer to pinned host (`to_host`) or back to its card.
    fn moveSnap4(g4: *tp4.Gen4, s: *Snap, to_host: bool) !void {
        var moved: Snap = s.*;
        for (&moved.hlast, s.hlast, 0..) |*dst, src_, k| if (src_) |src| {
            const d = g4.dev(k);
            const b = if (to_host) try d.g.hostAlloc(l1.WIDE * 2) else try d.alloc(l1.WIDE * 2);
            try copyOn(d, b, src, l1.WIDE * 2);
            dst.* = b;
        };
        for (0..tp4.HL + 1) |li| for (0..4) |k| {
            const src = s.card[li][k] orelse continue;
            const d = g4.dev(k);
            const n = layerBytes4(li, s.at, k);
            const dst = if (to_host) try d.g.hostAlloc(n) else try d.alloc(n);
            try copyOn(d, dst, src, n);
            moved.card[li][k] = dst;
        };
        if (s.ple) |src| {
            const d = g4.dev(0);
            const dst = if (to_host) try d.g.hostAlloc(PLE_TAIL) else try d.alloc(PLE_TAIL);
            try copyOn(d, dst, src, PLE_TAIL);
            moved.ple = dst;
        }
        for (0..4) |k| try g4.dev(k).sync();
        for (0..tp4.HL + 1) |li| for (0..4) |k| if (s.card[li][k]) |b| g4.dev(k).g.free(b);
        for (s.hlast, 0..) |x, k| if (x) |b| g4.dev(k).g.free(b);
        if (s.ple) |b| g4.dev(0).g.free(b);
        moved.tier = if (to_host) .host else .device;
        s.* = moved;
    }

    pub fn saveSlot(r: *Runner, slot: u32, at: u32) !Snap {
        if (r.gen4 != null) try r.select(slot);
        if (slot != r.slot or at != r.pos) return error.SnapNotAtPosition;
        if (r.gen4) |g4| return r.saveSlot4(g4, at);
        const g = r.gen orelse return error.NotLoaded;
        const d = r.d.dev;
        var s: Snap = .{ .at = at, .bytes = r.snapBytes(at), .hist = g.hist };
        errdefer r.dropSnap(s);
        for (0..NLY) |li| {
            if (l1.isAttnLayer(li)) {
                const kvb = @as(usize, at) * KV_ROW;
                const b = try d.alloc(@max(attnBytes(at), 64));
                s.kv[li] = b;
                try r.copy(b, g.as[li].kc, kvb);
                try r.copy(off(b, kvb), g.as[li].vc, kvb);
                try r.copy(off(b, 2 * kvb), g.qsa.ikc[li].?, @as(usize, at) * IDX_ROW);
                try r.copy(off(b, 2 * kvb + @as(usize, at) * IDX_ROW), g.qsa.pooled[li].?, @as(usize, at) / 4 * IDX_ROW);
            } else {
                const b = try d.alloc(GDN_STATE + GDN_CONV);
                s.gdn[li] = b;
                try r.copy(b, g.gs[li].s0, GDN_STATE);
                try r.copy(off(b, GDN_STATE), g.gs[li].cin, GDN_CONV);
            }
        }
        if (g.ple) |p| {
            const b = try d.alloc(PLE_TAIL);
            s.ple = b;
            try r.copy(b, p.tail, PLE_TAIL);
        }
        try d.sync();
        return s;
    }

    /// A kept state back into `slot`: the prompt pass goes on from its `at`.
    pub fn restoreSlot(r: *Runner, slot: u32, s: *Snap) !void {
        if (r.gen4 != null) try r.select(slot);
        if (slot != r.slot) return error.BadSlot;
        if (r.gen4) |g4| {
            try g4.poolNeed(slot, s.at + pool.slack()); // the rows the restore writes, mapped first
            return r.restoreSlot4(g4, s);
        }
        if (s.tier != .device) return error.SnapOnHost;
        const g = r.gen orelse return error.NotLoaded;
        const d = r.d.dev;
        try l1.resetStates(g);
        for (0..NLY) |li| {
            if (l1.isAttnLayer(li)) {
                const kvb = @as(usize, s.at) * KV_ROW;
                const b = s.kv[li] orelse return error.BadSnap;
                try r.copy(g.as[li].kc, b, kvb);
                try r.copy(g.as[li].vc, off(b, kvb), kvb);
                try r.copy(g.qsa.ikc[li].?, off(b, 2 * kvb), @as(usize, s.at) * IDX_ROW);
                try r.copy(g.qsa.pooled[li].?, off(b, 2 * kvb + @as(usize, s.at) * IDX_ROW), @as(usize, s.at) / 4 * IDX_ROW);
            } else {
                const b = s.gdn[li] orelse return error.BadSnap;
                try r.copy(g.gs[li].s0, b, GDN_STATE);
                try r.copy(g.gs[li].cin, off(b, GDN_STATE), GDN_CONV);
            }
        }
        if (g.ple) |p| if (s.ple) |b| try r.copy(p.tail, b, PLE_TAIL);
        g.hist = s.hist;
        try d.sync();
        r.pos = s.at;
        r.nlog = 0;
        r.store();
    }

    /// TF_FLASH_HOST_KEEP: a kept state back into `slot` from whichever tier holds it. A host-tier state is copied H2D
    /// straight into the slot's pages (as restoreSlot after a promotion, without the device buffers or the host
    /// copy's free), so it serves the next restore too. TP4 only.
    pub fn restoreSlotKept(r: *Runner, slot: u32, s: *const Snap) !void {
        try r.restoreSlotKeptPrep(slot, s);
        return r.restoreSlotKeptCopy(s);
    }

    /// restoreSlotKept's first part: `slot` selected and its pages mapped for the state's rows. Nothing is read from
    /// the state and nothing written to the slot yet, so an error here is never the state's (the lane keeps it).
    pub fn restoreSlotKeptPrep(r: *Runner, slot: u32, s: *const Snap) !void {
        const g4 = r.gen4 orelse return error.NeedsTp4;
        try r.select(slot);
        if (slot != r.slot) return error.BadSlot;
        try g4.poolNeed(slot, s.at + pool.slack());
    }

    /// restoreSlotKept's copies, into the slot restoreSlotKeptPrep selected.
    pub fn restoreSlotKeptCopy(r: *Runner, s: *const Snap) !void {
        const g4 = r.gen4 orelse return error.NeedsTp4;
        if (s.tier == .host) dv.ran("host_keep_restore");
        return r.restoreSlot4From(g4, s, true);
    }

    fn bufBytes(s: *const Snap, li: usize) usize {
        return if (l1.isAttnLayer(li)) @max(attnBytes(s.at), 64) else GDN_STATE + GDN_CONV;
    }

    pub fn dropSnap(r: *Runner, s: Snap) void {
        if (r.gen4) |g4| {
            for (0..4) |k| g4.dev(k).sync() catch {};
            for (0..tp4.HL + 1) |li| for (0..4) |k| if (s.card[li][k]) |b| g4.dev(k).g.free(b);
            for (s.hlast, 0..) |x, k| if (x) |b| g4.dev(k).g.free(b);
            if (s.ple) |b| g4.dev(0).g.free(b);
            return;
        }
        const d = r.d.dev;
        d.sync() catch {};
        for (0..NLY) |li| {
            if (s.gdn[li]) |b| d.g.free(b);
            if (s.kv[li]) |b| d.g.free(b);
        }
        if (s.ple) |b| d.g.free(b);
    }

    /// VRAM -> pinned host (the --prompt-cache-host-gib tier): the device buffers are freed.
    pub fn demoteSnap(r: *Runner, s: *Snap) !void {
        if (s.tier == .host) return;
        if (r.gen4) |g4| return moveSnap4(g4, s, true);
        const d = r.d.dev;
        var moved: Snap = s.*;
        for (0..NLY) |li| {
            const src = s.gdn[li] orelse s.kv[li] orelse continue;
            const n = bufBytes(s, li);
            const h = try d.g.hostAlloc(n);
            try r.copy(h, src, n);
            if (s.gdn[li] != null) moved.gdn[li] = h else moved.kv[li] = h;
        }
        if (s.ple) |src| {
            const h = try d.g.hostAlloc(PLE_TAIL);
            try r.copy(h, src, PLE_TAIL);
            moved.ple = h;
        }
        try d.sync();
        for (0..NLY) |li| {
            if (s.gdn[li]) |b| d.g.free(b);
            if (s.kv[li]) |b| d.g.free(b);
        }
        if (s.ple) |b| d.g.free(b);
        moved.tier = .host;
        s.* = moved;
    }

    /// Pinned host -> VRAM, so restoreSlot can take it.
    pub fn promoteSnap(r: *Runner, s: *Snap) !void {
        if (s.tier == .device) return;
        if (r.gen4) |g4| return moveSnap4(g4, s, false);
        const d = r.d.dev;
        var moved: Snap = s.*;
        for (0..NLY) |li| {
            const src = s.gdn[li] orelse s.kv[li] orelse continue;
            const n = bufBytes(s, li);
            const b = try d.alloc(n);
            try r.copy(b, src, n);
            if (s.gdn[li] != null) moved.gdn[li] = b else moved.kv[li] = b;
        }
        if (s.ple) |src| {
            const b = try d.alloc(PLE_TAIL);
            try r.copy(b, src, PLE_TAIL);
            moved.ple = b;
        }
        try d.sync();
        for (0..NLY) |li| {
            if (s.gdn[li]) |b| d.g.free(b);
            if (s.kv[li]) |b| d.g.free(b);
        }
        if (s.ple) |b| d.g.free(b);
        moved.tier = .device;
        s.* = moved;
    }

    /// TF_FLASH_SNAP_DIRECT_HOST: `bytes` of pinned host as the write-through tier's arena (TP4 only).
    pub fn wtStart(r: *Runner, bytes: u64) !*wt.Wt {
        const g4 = r.gen4 orelse return error.NeedsTp4;
        if (r.wtier) |w| return w;
        const w = try wt.Wt.init(std.heap.c_allocator, g4, bytes, g4.head != null);
        r.wtier = w;
        return w;
    }

    /// Frees the arena once every copy has landed (the lane host freed its states first).
    pub fn wtStop(r: *Runner) void {
        const w = r.wtier orelse return;
        r.wtier = null;
        w.deinit();
    }

    /// Slot `slot`'s write-through copies landed (its pages are about to be spilled, released or reused).
    pub fn wtFenceSlot(r: *Runner, slot: u32) void {
        const w = r.wtier orelse return;
        w.fenceSlot(slot) catch |e| std.log.err("flash: write-through fence of slot {d}: {s}", .{ slot, @errorName(e) });
    }

    /// What a mark's state carries beside its copies: the slot's PLE history and whether the head's row waits.
    pub fn wtMarkInfo(r: *Runner, slot: u32) !struct { hist: [2]u32, hpend: bool, ple: bool } {
        const g4 = r.gen4 orelse return error.NeedsTp4;
        try r.select(slot);
        return .{ .hist = g4.hist, .hpend = g4.head != null and r.hpend[slot], .ple = g4.ple != null };
    }

    /// A device snapshot's buffers as the write-through tier names them (a demotion's source).
    pub fn wtSnapRef(s: *const Snap) wt.Wt.SnapRef {
        return .{ .at = s.at, .card = &s.card, .hlast = &s.hlast, .ple = s.ple };
    }

    /// A write-through state back into `slot` (as restoreSlot: the rows mapped, the states reset, every byte put
    /// back from host on the destination cards' compute lists, the cards synced).
    pub fn wtRestore(r: *Runner, slot: u32, st: *const snap_arena.State) !void {
        try r.wtRestorePrep(slot, st);
        return r.wtRestoreCopy(slot, st);
    }

    /// wtRestore's first part: `slot` selected and its pages mapped for the state's rows; nothing read or written
    /// yet (an error here is never the state's: TF_FLASH_HOST_KEEP keeps it).
    pub fn wtRestorePrep(r: *Runner, slot: u32, st: *const snap_arena.State) !void {
        const g4 = r.gen4 orelse return error.NeedsTp4;
        _ = r.wtier orelse return error.NoWriteThrough;
        try r.select(slot);
        if (slot != r.slot) return error.BadSlot;
        try g4.poolNeed(slot, st.rows + pool.slack());
    }

    /// wtRestore's copies, into `slot` (selected by wtRestorePrep).
    pub fn wtRestoreCopy(r: *Runner, slot: u32, st: *const snap_arena.State) !void {
        const g4 = r.gen4 orelse return error.NeedsTp4;
        const w = r.wtier orelse return error.NoWriteThrough;
        if (slot != r.slot) return error.BadSlot;
        try g4.resetStates();
        try w.restore(slot, st);
        r.hpend[r.slot] = st.hpend and g4.head != null;
        g4.hist = st.hist;
        r.pos = st.rows;
        r.nlog = 0;
        r.store();
    }

    pub fn unallocatedSlots(_: *const Runner, _: u32) u32 {
        return 0;
    }
};

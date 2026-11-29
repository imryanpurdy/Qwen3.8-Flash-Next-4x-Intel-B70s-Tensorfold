//! The TP4 engine's shared KV pool (notes/flash-pool-design.md in the ops repo): every slot's paged caches (K, V,
//! the indexer's raw and pooled keys, a buffer an attention layer) are ranges of reserved device address space at the
//! full context; 2 MiB physical pages are mapped under them as streams grow, from one pool a card. Kernels, stream
//! tables and recorded steps keep the ranges' pointers, which never move.
//!
//! A map costs ~0.2-1 ms and the driver serializes them, so in the server a mapper thread owns every map and unmap:
//! it keeps each slot mapped toward its `target` (the decode thread's position plus AHEAD) and publishes `extent`,
//! the tokens a slot's pages cover, once they are mapped and zeroed. The decode thread only raises `hard` (the
//! tokens its next forward touches) and `target`, and waits for `extent >= hard`. A slot keeps its pages after its
//! stream ends; pages above what a slot needs are surplus another slot may take, top first. Taking a page lowers the
//! owner's extent first and re-reads its `hard` after (both sequentially consistent, as the decode thread's store of
//! `hard` and load of `extent`): either the mapper sees the new need and gives the page back, or the decode thread
//! sees the lowered extent and waits.
//!
//! The mapper is the only writer of the page lists once it runs; before it (the harness) `ensure` maps in place.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");

pub const PAGE: usize = 2 << 20;
pub const KINDS = 4;
/// Bytes a token in each kind of buffer: K and V (one 256-wide head of bf16), raw indexer key (128 bf16), pooled
/// indexer key (128 bf16 a 4-key block).
pub const kind_bytes = [KINDS]usize{ 512, 512, 256, 64 };
/// Rows past a stream's position a forward may write: the verify window and draft chain (17: a window of k + 1 rows
/// and the chain's k head-cache rows past it, k <= 8) and 256 more. TF_FLASH_MTP_K past 8 (chain_k) widens the first
/// term to 2k + 1; at k <= 8 it is 273, as it always was.
pub fn slack() usize {
    return @max(17, 2 * chain_k + 1) + 256;
}
/// The deepest draft chain a round runs (the server's TF_FLASH_MTP_K, set before serving; the harness's Q4_MTP_GEN).
pub var chain_k: usize = 3;
/// Tokens the mapper maps a live slot ahead of its position (a K/V buffer gains a page every 4,096 tokens).
pub const AHEAD: usize = 4096;
const R = 4;
const MAXL = 16; // paged layers at most (12 attention layers and the MTP head)
/// Slots at most (tp4.MAXS: --parallel up to 32; a slot's bookkeeping here is a few hundred bytes until it maps).
pub const MAXS = 32;

/// The raw indexer key buffers (kind 2) as rings of one page, RING_ROWS rows (TF_FLASH_IKC_RING=1, set before
/// Pool.init; off by default). Only qsa_pool reads raw keys back, the four of the block a row completes, so a ring
/// of 8,192 rows holds every key a pooling reads (a forward writes at most TMAX + SLACK rows past its block's first):
/// the same values in fewer pages, 17,472 -> 14,144 bytes a token a card over 13 paged layers. The kernels take
/// positions mod RING_ROWS (Qsa.ring); snapshots keep min(at, RING_ROWS) rows of it (Runner.idxRawBytes).
pub var ikc_ring = false;
pub const RING_ROWS: usize = PAGE / kind_bytes[2];
const RING_KIND: usize = 2;

pub fn pagesOf(kind: usize, tokens: usize) usize {
    if (ikc_ring and kind == RING_KIND) return @intFromBool(tokens > 0);
    return (tokens * kind_bytes[kind] + PAGE - 1) / PAGE;
}

/// Tokens `n` pages of `kind` cover (a ring's page covers any position).
fn tokensOf(kind: usize, n: usize) usize {
    if (ikc_ring and kind == RING_KIND) return if (n > 0) std.math.maxInt(usize) else 0;
    return n * PAGE / kind_bytes[kind];
}

/// Pages a stream of `tokens` tokens maps over `layers` paged layers.
pub fn streamPages(layers: usize, tokens: usize) usize {
    var n: usize = 0;
    for (0..KINDS) |k| n += pagesOf(k, tokens);
    return n * layers;
}

fn sleepNs(ns: u64) void {
    var ts: std.c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    while (std.c.nanosleep(&ts, &ts) != 0) {}
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// A slot's spill state. The decode thread moves none -> out_req, out -> in_req, and cancels out_req -> none or
/// in_req -> out (cmpxchg); the mapper takes out_req -> out_working -> out and in_req -> in_working -> in_done (cmpxchg
/// first, so a pending request is cancelled or worked on, never both).
/// failed: a spill refused before any page left (the stream runs on, its pages as they were); lost: a spill or
/// resume broke after pages moved (the stream cannot continue and ends with an error). Neither is ever left silent.
pub const Spill = enum(u8) { none, out_req, out_working, out, in_req, in_working, in_done, failed, lost };

pub const Pool = struct {
    devs: [R]*dv.Dev,
    vm: ze.VmApi,
    ctx: usize, // tokens a slot's ranges span
    nslots: usize,
    nlayers: usize,
    span: [KINDS]usize, // bytes a buffer of each kind spans (whole pages)
    slot_bytes: usize, // bytes of address space a slot a card
    base: [R]*anyopaque, // one reservation a card, slots one after another
    capacity: usize, // pages a card the pool may hold (the server sets it once the rest is allocated)
    created: usize = 0, // physical pages made a card
    free: [R]std.ArrayList(ze.H) = @splat(.empty),
    pages: [MAXS][MAXL][KINDS][R]std.ArrayList(ze.H) = @splat(@splat(@splat(@splat(.empty)))),
    // shared with the decode thread (atomics)
    target: [MAXS]usize = @splat(0), // tokens the mapper maps the slot toward
    hard: [MAXS]usize = @splat(0), // tokens the slot's next forward touches (0: no stream)
    extent: [MAXS]usize = @splat(0), // tokens the slot's mapped, zeroed pages cover (published by the mapper)
    starved: bool = false, // the mapper found no page for a slot below its target
    // spills (§3): a paused stream's pages to pinned host and back, done by the mapper
    spill: [MAXS]Spill = @splat(.none),
    host: [MAXS][R]?*anyopaque = @splat(@splat(null)), // a spilled slot's pages, a card, buffer after buffer
    held: [MAXS][MAXL][KINDS]usize = @splat(@splat(@splat(0))), // pages each buffer had when it spilled
    spill_pages: [MAXS]usize = @splat(0), // their total a card
    resume_need: [MAXS]usize = @splat(0), // the hard need it resumes with
    // pinned host the spills may hold over the four cards (the server's spill budget; a spill past it is refused
    // before any page leaves), and what they hold now (the mapper's; atomics)
    host_cap: usize = std.math.maxInt(usize),
    host_held: usize = 0,
    spills: u64 = 0,
    spill_ns: u64 = 0,
    resumes: u64 = 0,
    resume_ns: u64 = 0,
    quit: bool = false,
    // the mapper's own
    lists: [R]ze.H = @splat(null), // its immediate lists a card (zero fills)
    thread: ?std.Thread = null,
    maps: u64 = 0,
    map_ns: u64 = 0,
    delay_ns: u64 = 0, // TF_FLASH_SPILL_DELAY_MS (tests only): a held working state, so cancels land inside it
    resume_old: bool = false, // TF_FLASH_RESUME_OLD=1: a resume takes pages as it maps them, a shortfall loses it
    spill_all: bool = false, // TF_FLASH_SPILL_ALL=1: a spill copies every mapped page, not only its stream's need
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, devs: [R]*dv.Dev, ctx: usize, nslots: usize, nlayers: usize) !Pool {
        if (nslots > MAXS or nlayers > MAXL) return error.PoolShape;
        var p: Pool = .{ .devs = devs, .vm = try devs[0].g.vm(), .ctx = ctx, .nslots = nslots, .nlayers = nlayers, .span = undefined, .slot_bytes = 0, .base = undefined, .capacity = 0, .gpa = gpa };
        for (0..KINDS) |k| {
            p.span[k] = pagesOf(k, ctx) * PAGE;
            p.slot_bytes += p.span[k] * nlayers;
        }
        for (0..R) |r| {
            var va: ?*anyopaque = null;
            try ze.check(p.vm.zeVirtualMemReserve(devs[r].g.context, null, p.slot_bytes * nslots, &va));
            p.base[r] = va orelse return error.NoAddressSpace;
        }
        return p;
    }

    /// Slot `sl`'s buffer of `kind` for paged layer `pl` on card r.
    pub fn buf(p: *const Pool, r: usize, sl: usize, pl: usize, kind: usize) *anyopaque {
        var off = sl * p.slot_bytes + pl * (p.slot_bytes / p.nlayers);
        for (0..kind) |k| off += p.span[k];
        return dv.off(p.base[r], off);
    }

    /// Pages a card mapped now, over every slot (the mapper's view).
    pub fn mappedPages(p: *const Pool) usize {
        var n: usize = 0;
        for (0..p.nslots) |sl| for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            n += p.pages[sl][pl][k][0].items.len;
        };
        return n;
    }

    /// Tokens slot `sl`'s pages cover now (what the host guard checks a row against).
    pub fn covered(p: *const Pool, sl: usize) usize {
        return @atomicLoad(usize, &p.extent[sl], .seq_cst);
    }

    /// The extent the page lists give slot `sl`: the least any buffer covers.
    fn listExtent(p: *const Pool, sl: usize) usize {
        var e: usize = p.ctx;
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            e = @min(e, tokensOf(k, p.pages[sl][pl][k][0].items.len));
        };
        return e;
    }

    // ------------------------------------------------------------------ the harness: maps in place, no mapper

    /// Slot `sl` mapped (zeroed) to `tokens` tokens now, on the decode thread's lists, before any mapper runs.
    pub fn ensure(p: *Pool, sl: usize, tokens_: usize) !void {
        std.debug.assert(p.thread == null);
        const tokens = @min(tokens_, p.ctx);
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            const want = pagesOf(k, tokens);
            while (p.pages[sl][pl][k][0].items.len < want) {
                const i = p.pages[sl][pl][k][0].items.len;
                if (p.created >= p.capacity) return error.PoolFull;
                p.created += 1;
                for (0..R) |r| {
                    const d = p.devs[r];
                    const h = try d.g.physicalPage(&p.vm, PAGE);
                    const at = dv.off(p.buf(r, sl, pl, k), i * PAGE);
                    try ze.check(p.vm.zeVirtualMemMap(d.g.context, at, PAGE, h, 0, 1));
                    try p.pages[sl][pl][k][r].append(p.gpa, h);
                    const zero: u8 = 0;
                    try ze.check(p.vm.zeCommandListAppendMemoryFill(d.list, at, &zero, 1, PAGE, null, 0, null));
                }
            }
        };
        for (p.devs) |d| try d.sync();
        @atomicStore(usize, &p.extent[sl], p.listExtent(sl), .seq_cst);
        @atomicStore(usize, &p.hard[sl], tokens, .seq_cst);
        @atomicStore(usize, &p.target[sl], tokens, .seq_cst);
    }

    // ------------------------------------------------------------------ the decode thread's side

    /// Slot `sl`'s next forward touches rows below `tokens`: map toward `tokens + AHEAD`, and wait (bounded: 2 s
    /// without progress) until its pages cover `tokens`.
    pub fn need(p: *Pool, sl: usize, tokens_: usize) !void {
        const tokens = @min(tokens_, p.ctx);
        _ = @atomicRmw(usize, &p.hard[sl], .Max, tokens, .seq_cst);
        _ = @atomicRmw(usize, &p.target[sl], .Max, @min(tokens + AHEAD, p.ctx), .seq_cst);
        if (@atomicLoad(usize, &p.extent[sl], .seq_cst) >= tokens) return;
        var last = @atomicLoad(usize, &p.extent[sl], .seq_cst);
        var since = nowNs();
        while (true) {
            const e = @atomicLoad(usize, &p.extent[sl], .seq_cst);
            if (e >= tokens) return;
            if (e != last or p.busy()) { // a spill or resume in progress is progress (it frees or fills pages)
                last = e;
                since = nowNs();
            } else if (nowNs() - since > 2 * std.time.ns_per_s) return if (@atomicLoad(bool, &p.starved, .seq_cst)) error.PoolFull else error.PoolStalled;
            sleepNs(50_000);
        }
    }

    /// The stream in slot `sl` ended and its kernels are done (the caller synced the cards): every page surplus.
    pub fn release(p: *Pool, sl: usize) void {
        @atomicStore(usize, &p.hard[sl], 0, .seq_cst);
        @atomicStore(usize, &p.target[sl], 0, .seq_cst);
    }

    /// Pages a card held or promised to running streams' next forwards, and pages the pool may still give
    /// (free, unmade, surplus above every slot's need): what admission weighs a prompt against.
    pub fn room(p: *const Pool) usize {
        var used: usize = 0;
        for (0..p.nslots) |sl| used += streamPages(p.nlayers, @atomicLoad(usize, &p.hard[sl], .seq_cst));
        return p.capacity -| used;
    }

    // ------------------------------------------------------------------ the mapper thread

    pub fn startMapper(p: *Pool) !void {
        if (std.c.getenv("TF_FLASH_SPILL_DELAY_MS")) |v| {
            p.delay_ns = (std.fmt.parseInt(u64, std.mem.span(v), 10) catch 0) * std.time.ns_per_ms;
            std.log.warn("kv pool: TF_FLASH_SPILL_DELAY_MS: every spill and resume holds its working state {d} ms (tests only)", .{p.delay_ns / std.time.ns_per_ms});
        }
        if (std.c.getenv("TF_FLASH_RESUME_OLD")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
            p.resume_old = true;
            std.log.warn("kv pool: TF_FLASH_RESUME_OLD=1: a resume that finds the pool short loses its stream (the old path)", .{});
        };
        if (std.c.getenv("TF_FLASH_SPILL_ALL")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
            p.spill_all = true;
            std.log.warn("kv pool: TF_FLASH_SPILL_ALL=1: a spill copies every page its slot maps (the old size)", .{});
        };
        for (0..R) |r| p.lists[r] = try p.devs[r].g.immediate(1, 0); // the copy engine: fills beside the rounds
        p.thread = try std.Thread.spawn(.{}, run, .{p});
    }

    pub fn stopMapper(p: *Pool) void {
        @atomicStore(bool, &p.quit, true, .seq_cst);
        if (p.thread) |t| t.join();
        p.thread = null;
    }

    fn run(p: *Pool) void {
        while (!@atomicLoad(bool, &p.quit, .seq_cst)) {
            const did = p.step() catch |e| blk: {
                std.log.err("kv pool: mapper: {s}", .{@errorName(e)});
                break :blk false;
            };
            if (!did) sleepNs(1_000_000);
        }
    }

    /// One page mapped for the neediest slot below its target; false: nothing to do (or no page to be had).
    fn step(p: *Pool) !bool {
        // spills before resumes: a spill frees the pages a resume takes (one tried first would count them held);
        // TF_FLASH_RESUME_OLD keeps one pass in slot order
        for ([_]bool{ true, false }) |spills_only| for (0..p.nslots) |sl| switch (@atomicLoad(Spill, &p.spill[sl], .seq_cst)) {
            .out_req => if (@cmpxchgStrong(Spill, &p.spill[sl], .out_req, .out_working, .seq_cst, .seq_cst) == null) {
                p.spillOut(sl);
                return true;
            },
            .in_req => if (spills_only == p.resume_old and @cmpxchgStrong(Spill, &p.spill[sl], .in_req, .in_working, .seq_cst, .seq_cst) == null) {
                const ok = p.resumeIn(sl) catch |e| blk: {
                    std.log.err("kv pool: slot {d}'s resume failed ({s}): the stream is lost", .{ sl, @errorName(e) });
                    p.freeHost(sl);
                    @atomicStore(usize, &p.extent[sl], p.listExtent(sl), .seq_cst);
                    @atomicStore(Spill, &p.spill[sl], .lost, .seq_cst);
                    break :blk true;
                };
                if (ok) return true;
                @atomicStore(Spill, &p.spill[sl], .in_req, .seq_cst); // no room yet: nothing done, pending again
            },
            else => {},
        };
        // the neediest slot: least extent above its hard need, below its target
        var pick: ?usize = null;
        var margin: isize = std.math.maxInt(isize);
        for (0..p.nslots) |sl| {
            const t = @atomicLoad(usize, &p.target[sl], .seq_cst);
            const e = p.listExtent(sl);
            if (e >= t) continue;
            const m = @as(isize, @intCast(e)) - @as(isize, @intCast(@atomicLoad(usize, &p.hard[sl], .seq_cst)));
            if (m < margin) {
                margin = m;
                pick = sl;
            }
        }
        const sl = pick orelse {
            @atomicStore(bool, &p.starved, false, .seq_cst);
            return false;
        };
        // its buffer that covers least
        var bpl: usize = 0;
        var bk: usize = 0;
        var least: usize = std.math.maxInt(usize);
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            const c = tokensOf(k, p.pages[sl][pl][k][0].items.len);
            if (c < least) {
                least = c;
                bpl = pl;
                bk = k;
            }
        };
        var hs: [R]ze.H = undefined;
        if (p.free[0].items.len > 0) {
            for (0..R) |r| hs[r] = p.free[r].pop().?;
        } else if (p.created < p.capacity) {
            for (0..R) |r| hs[r] = try p.devs[r].g.physicalPage(&p.vm, PAGE);
            p.created += 1;
        } else if (!try p.steal(sl, &hs)) {
            @atomicStore(bool, &p.starved, true, .seq_cst);
            return false;
        }
        const t0 = nowNs();
        const i = p.pages[sl][bpl][bk][0].items.len;
        for (0..R) |r| {
            const d = p.devs[r];
            const at = dv.off(p.buf(r, sl, bpl, bk), i * PAGE);
            try ze.check(p.vm.zeVirtualMemMap(d.g.context, at, PAGE, hs[r], 0, 1));
            const zero: u8 = 0;
            try ze.check(p.vm.zeCommandListAppendMemoryFill(p.lists[r], at, &zero, 1, PAGE, null, 0, null));
        }
        for (0..R) |r| try ze.check(p.devs[r].g.api.zeCommandListHostSynchronize(p.lists[r], std.math.maxInt(u64)));
        for (0..R) |r| try p.pages[sl][bpl][bk][r].append(p.gpa, hs[r]);
        p.maps += R;
        p.map_ns += nowNs() - t0;
        @atomicStore(usize, &p.extent[sl], p.listExtent(sl), .seq_cst);
        return true;
    }

    /// A page set (one a card) taken from another slot's top, for slot `for_sl`: first pages above every slot's
    /// target, then above its hard need. False: none.
    fn steal(p: *Pool, for_sl: usize, hs: *[R]ze.H) !bool {
        for ([_]bool{ true, false }) |above_target| {
            for (0..p.nslots) |o| {
                if (o == for_sl or @atomicLoad(Spill, &p.spill[o], .seq_cst) != .none) continue;
                const keep_t = if (above_target) @atomicLoad(usize, &p.target[o], .seq_cst) else @atomicLoad(usize, &p.hard[o], .seq_cst);
                for (0..p.nlayers) |pl| for (0..KINDS) |k| {
                    const n = p.pages[o][pl][k][0].items.len;
                    if (n == 0 or n <= pagesOf(k, keep_t)) continue;
                    // lower the owner's published extent past this page, then re-read its need (see the top)
                    const after = @min(p.listExtentWithout(o, pl, k), tokensOf(k, n - 1));
                    @atomicStore(usize, &p.extent[o], after, .seq_cst);
                    if (@atomicLoad(usize, &p.hard[o], .seq_cst) > after) {
                        @atomicStore(usize, &p.extent[o], p.listExtent(o), .seq_cst);
                        continue;
                    }
                    for (0..R) |r| {
                        const at = dv.off(p.buf(r, o, pl, k), (n - 1) * PAGE);
                        try ze.check(p.vm.zeVirtualMemUnmap(p.devs[r].g.context, at, PAGE));
                        hs[r] = p.pages[o][pl][k][r].pop().?;
                    }
                    @atomicStore(usize, &p.extent[o], p.listExtent(o), .seq_cst);
                    return true;
                };
            }
        }
        return false;
    }

    // ------------------------------------------------------------------ spills

    /// The decode thread: slot `sl`'s stream is paused and its kernels are done (the caller synced): the mapper
    /// copies every mapped page to pinned host and frees them.
    pub fn spillRequest(p: *Pool, sl: usize) void {
        std.debug.assert(@atomicLoad(Spill, &p.spill[sl], .seq_cst) == .none);
        p.resume_need[sl] = @atomicLoad(usize, &p.hard[sl], .seq_cst);
        @atomicStore(Spill, &p.spill[sl], .out_req, .seq_cst);
    }

    /// The decode thread: a spilled slot comes back (pages mapped, rows copied in, its need as it left).
    pub fn resumeRequest(p: *Pool, sl: usize) void {
        if (@atomicLoad(Spill, &p.spill[sl], .seq_cst) == .out) @atomicStore(Spill, &p.spill[sl], .in_req, .seq_cst);
    }

    /// A spill or resume is pending or running.
    pub fn busy(p: *const Pool) bool {
        for (0..p.nslots) |sl| switch (@atomicLoad(Spill, &p.spill[sl], .seq_cst)) {
            .out_req, .out_working, .in_working => return true, // work that ends; a pending resume may wait for room
            else => {},
        };
        return false;
    }

    pub fn state(p: *const Pool, sl: usize) Spill {
        return @atomicLoad(Spill, &p.spill[sl], .seq_cst);
    }

    /// The decode thread, after in_done: the slot is a running stream's again, mapped ahead from here as any running
    /// slot (its pages stealable above its need again).
    pub fn resumed(p: *Pool, sl: usize) void {
        if (@atomicLoad(Spill, &p.spill[sl], .seq_cst) != .in_done) return;
        @atomicStore(Spill, &p.spill[sl], .none, .seq_cst);
        _ = @atomicRmw(usize, &p.target[sl], .Max, @min(@atomicLoad(usize, &p.hard[sl], .seq_cst) + AHEAD, p.ctx), .seq_cst);
    }

    /// The decode thread: a failed or lost slot acknowledged (its stream unpaused, or ended): back to none.
    pub fn acknowledge(p: *Pool, sl: usize) void {
        const st = @atomicLoad(Spill, &p.spill[sl], .seq_cst);
        if (st == .failed or st == .lost) @atomicStore(Spill, &p.spill[sl], .none, .seq_cst);
    }

    /// The decode thread: a spilled stream ended while out (or its pending resume was cancelled to out): its host
    /// copy freed (the mapper is not touching it).
    pub fn dropSpilled(p: *Pool, sl: usize) void {
        if (@atomicLoad(Spill, &p.spill[sl], .seq_cst) != .out) return;
        p.freeHost(sl);
        @atomicStore(Spill, &p.spill[sl], .none, .seq_cst);
    }

    /// A pending request withdrawn: out_req -> none (its pages never left) or in_req -> out. False: the mapper has it.
    pub fn cancel(p: *Pool, sl: usize) bool {
        if (@cmpxchgStrong(Spill, &p.spill[sl], .out_req, .none, .seq_cst, .seq_cst) == null) return true;
        if (@cmpxchgStrong(Spill, &p.spill[sl], .in_req, .out, .seq_cst, .seq_cst) == null) return true;
        return false;
    }

    // the spill buffers are the pool's own (p.host), so they skip the Gpu's owned-memory map, which the decode
    // thread mutates (keepMem): only the Level Zero calls, from the mapper thread
    fn hostAlloc(p: *Pool, r: usize, n: usize) !*anyopaque {
        var h: ?*anyopaque = null;
        const g = &p.devs[r].g;
        try ze.check(g.api.zeMemAllocHost(g.context, &.{}, n, 4096, &h));
        return h orelse error.OutOfHostMemory;
    }
    fn freeHost(p: *Pool, sl: usize) void {
        for (0..R) |r| if (p.host[sl][r]) |h| {
            _ = p.devs[r].g.api.zeMemFree(p.devs[r].g.context, h);
            _ = @atomicRmw(usize, &p.host_held, .Sub, p.spill_pages[sl] * PAGE, .seq_cst);
        };
        p.host[sl] = @splat(null);
    }

    /// Pinned host bytes the spills hold now, over the four cards.
    pub fn hostHeld(p: *const Pool) usize {
        return @atomicLoad(usize, &p.host_held, .seq_cst);
    }

    /// spillOutPages, with its failures turned into states: refused (failed) while every page is still in place,
    /// lost once any page has gone.
    fn spillOut(p: *Pool, sl: usize) void {
        var unmapping = false;
        p.spillOutPages(sl, &unmapping) catch |e| {
            p.freeHost(sl);
            if (unmapping) {
                std.log.err("kv pool: slot {d}'s spill broke while unmapping ({s}): the stream is lost", .{ sl, @errorName(e) });
                @atomicStore(usize, &p.extent[sl], p.listExtent(sl), .seq_cst);
                @atomicStore(Spill, &p.spill[sl], .lost, .seq_cst);
            } else if (e == error.HostBudgetFull) {
                std.log.warn("kv pool: slot {d}'s spill refused: the host spill budget is full ({d} of {d} MiB held): it stays on the cards", .{ sl, p.hostHeld() >> 20, @atomicLoad(usize, &p.host_cap, .seq_cst) >> 20 });
                @atomicStore(Spill, &p.spill[sl], .failed, .seq_cst);
            } else {
                std.log.err("kv pool: slot {d}'s spill refused ({s}): it stays on the cards", .{ sl, @errorName(e) });
                @atomicStore(Spill, &p.spill[sl], .failed, .seq_cst);
            }
        };
    }

    fn spillOutPages(p: *Pool, sl: usize, unmapping: *bool) !void {
        const t0 = nowNs();
        var n: usize = 0;
        // the pages under its hard need (every row a forward touched; pages above it are what steal takes from a
        // running stream, so none holds its state): the mapper's pages ahead and an earlier stream's surplus are
        // freed, not copied
        const keep = p.resume_need[sl];
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            const len = p.pages[sl][pl][k][0].items.len;
            p.held[sl][pl][k] = if (p.spill_all) len else @min(len, pagesOf(k, keep));
            n += p.held[sl][pl][k];
        };
        if (@atomicLoad(usize, &p.host_held, .seq_cst) + n * PAGE * R > @atomicLoad(usize, &p.host_cap, .seq_cst)) return error.HostBudgetFull;
        p.spill_pages[sl] = n;
        if (n > 0) for (0..R) |r| {
            p.host[sl][r] = try p.hostAlloc(r, n * PAGE); // every card's buffer before any copy
            _ = @atomicRmw(usize, &p.host_held, .Add, n * PAGE, .seq_cst);
        };
        if (n > 0) for (0..R) |r| {
            const d = p.devs[r];
            const h = p.host[sl][r].?;
            var at: usize = 0;
            for (0..p.nlayers) |pl| for (0..KINDS) |k| {
                const m = p.held[sl][pl][k];
                if (m > 0) try ze.check(d.g.api.zeCommandListAppendMemoryCopy(p.lists[r], dv.off(h, at * PAGE), p.buf(r, sl, pl, k), m * PAGE, null, 0, null));
                at += m;
            };
        };
        for (0..R) |r| try ze.check(p.devs[r].g.api.zeCommandListHostSynchronize(p.lists[r], std.math.maxInt(u64)));
        if (p.delay_ns > 0) {
            std.log.info("kv pool: slot {d} spilling (held {d} ms)", .{ sl, p.delay_ns / std.time.ns_per_ms });
            sleepNs(p.delay_ns);
        }
        unmapping.* = true; // from here a failure has lost pages
        @atomicStore(usize, &p.extent[sl], 0, .seq_cst);
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            for (0..R) |r| {
                const list = &p.pages[sl][pl][k][r];
                var i = list.items.len;
                while (i > 0) {
                    i -= 1;
                    try ze.check(p.vm.zeVirtualMemUnmap(p.devs[r].g.context, dv.off(p.buf(r, sl, pl, k), i * PAGE), PAGE));
                    try p.free[r].append(p.gpa, list.items[i]);
                }
                list.clearRetainingCapacity();
            }
        };
        @atomicStore(usize, &p.hard[sl], 0, .seq_cst);
        @atomicStore(usize, &p.target[sl], 0, .seq_cst);
        p.spills += 1;
        p.spill_ns += nowNs() - t0;
        std.log.info("kv pool: slot {d} spilled, {d} pages a card, {d:.2} s", .{ sl, n, @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 });
        @atomicStore(Spill, &p.spill[sl], .out, .seq_cst);
    }

    /// Pages steal may take from slot `o` now: every page above its hard need while its pages cover that need,
    /// none while they do not (a page gone would lower its extent further below it, which steal refuses).
    fn stealable(p: *const Pool, o: usize) usize {
        if (@atomicLoad(Spill, &p.spill[o], .seq_cst) != .none) return 0;
        const h = @atomicLoad(usize, &p.hard[o], .seq_cst);
        if (p.listExtent(o) < h) return 0;
        var n: usize = 0;
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            n += p.pages[o][pl][k][0].items.len -| pagesOf(k, h);
        };
        return n;
    }

    /// The spilled slot's pages back (false: not enough pages yet; the decode thread asked too early, or a slot's
    /// need grew while the pages were gathered: the stream stays on the host tier, its copy whole, and asks again).
    fn resumeIn(p: *Pool, sl: usize) !bool {
        const n = p.spill_pages[sl];
        // pages to be had: free, unmade, other slots' pages above their hard needs (what steal takes)
        var have = p.free[0].items.len + (p.capacity -| p.created);
        if (have < n) {
            for (0..p.nslots) |o| {
                if (o == sl) continue;
                if (!p.resume_old) {
                    have += p.stealable(o);
                    continue;
                }
                if (@atomicLoad(Spill, &p.spill[o], .seq_cst) != .none) continue;
                const h = @atomicLoad(usize, &p.hard[o], .seq_cst); // what steal may take: above the hard need
                for (0..p.nlayers) |pl| for (0..KINDS) |k| {
                    have += p.pages[o][pl][k][0].items.len -| pagesOf(k, h);
                };
            }
            if (have < n) return false;
        }
        const t0 = nowNs();
        if (p.delay_ns > 0) {
            std.log.info("kv pool: slot {d} resuming (held {d} ms)", .{ sl, p.delay_ns / std.time.ns_per_ms });
            sleepNs(p.delay_ns);
        }
        // every page in the free list before any is mapped: the decode thread raises other slots' hard needs
        // meanwhile (a prompt's pass, a decode step), so the count above can fall short; then the pages taken stay
        // free (surplus to whoever needs them), nothing of this slot has moved, and the resume waits
        if (!p.resume_old) for (0..R) |r| try p.free[r].ensureTotalCapacity(p.gpa, n);
        if (!p.resume_old) while (p.free[0].items.len < n) {
            var hs: [R]ze.H = undefined;
            if (p.created < p.capacity) {
                for (0..R) |r| hs[r] = try p.devs[r].g.physicalPage(&p.vm, PAGE);
                p.created += 1;
            } else if (!try p.steal(sl, &hs)) {
                std.log.warn("kv pool: slot {d}'s resume is {d} pages short (a stream's need grew): it stays on the host tier", .{ sl, n - p.free[0].items.len });
                return false;
            }
            for (0..R) |r| p.free[r].appendAssumeCapacity(hs[r]);
        };
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            for (0..p.held[sl][pl][k]) |i| {
                var hs: [R]ze.H = undefined;
                if (p.free[0].items.len > 0) {
                    for (0..R) |r| hs[r] = p.free[r].pop().?;
                } else if (p.created < p.capacity) {
                    for (0..R) |r| hs[r] = try p.devs[r].g.physicalPage(&p.vm, PAGE);
                    p.created += 1;
                } else if (!try p.steal(sl, &hs)) return error.PoolFull; // TF_FLASH_RESUME_OLD only: gathered above
                for (0..R) |r| {
                    try ze.check(p.vm.zeVirtualMemMap(p.devs[r].g.context, dv.off(p.buf(r, sl, pl, k), i * PAGE), PAGE, hs[r], 0, 1));
                    try p.pages[sl][pl][k][r].append(p.gpa, hs[r]);
                }
            }
        };
        for (0..R) |r| {
            const d = p.devs[r];
            const h = p.host[sl][r] orelse continue;
            var at: usize = 0;
            for (0..p.nlayers) |pl| for (0..KINDS) |k| {
                const m = p.held[sl][pl][k];
                if (m > 0) try ze.check(d.g.api.zeCommandListAppendMemoryCopy(p.lists[r], p.buf(r, sl, pl, k), dv.off(h, at * PAGE), m * PAGE, null, 0, null));
                at += m;
            };
        }
        for (0..R) |r| try ze.check(p.devs[r].g.api.zeCommandListHostSynchronize(p.lists[r], std.math.maxInt(u64)));
        p.freeHost(sl);
        @atomicStore(usize, &p.hard[sl], p.resume_need[sl], .seq_cst);
        // fn-watchdog4c: no pages mapped ahead until the decode thread has it back (resumed): while it is in_done steal
        // passes it by (a slot mid spill or resume), so pages mapped ahead here are pages no other slot can have and the
        // lanes do not count (its return is counted at what it held). fn-watchdog4b's tightoff: a 52-page return mapped
        // to 78 here while a prompt pass ran alone (no round to take it back), leaving the pass 152 of its 156 pages: 152
        // PoolFull retries until the returned stream's client left.
        @atomicStore(usize, &p.target[sl], p.resume_need[sl], .seq_cst);
        @atomicStore(usize, &p.extent[sl], p.listExtent(sl), .seq_cst);
        p.resumes += 1;
        p.resume_ns += nowNs() - t0;
        std.log.info("kv pool: slot {d} resumed, {d} pages a card, {d:.2} s", .{ sl, n, @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 });
        @atomicStore(Spill, &p.spill[sl], .in_done, .seq_cst);
        return true;
    }

    /// listExtent of slot `sl` with buffer (pl, k) one page shorter.
    fn listExtentWithout(p: *const Pool, sl: usize, pl0: usize, k0: usize) usize {
        var e: usize = p.ctx;
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            const n = p.pages[sl][pl][k][0].items.len - @intFromBool(pl == pl0 and k == k0);
            e = @min(e, tokensOf(k, n));
        };
        return e;
    }
};

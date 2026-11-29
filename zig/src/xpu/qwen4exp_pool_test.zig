//! The TP4 KV pool's resumes on the CPU: four fake cards whose Level Zero entries are host memory (a map is a no-op,
//! an unmap scribbles its range, a copy is a memcpy), driven through the real mapper thread. A spilled stream whose
//! resume finds the pool short stays spilled with its host copy and comes back once pages free up (Nov 25 soak:
//! "slot 2's resume failed (PoolFull): the stream is lost"). TF_FLASH_RESUME_OLD=1 runs the old path: both fail.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const kvp = @import("qwen4exp_pool.zig");
const fair = @import("qwen4exp_pool_fair.zig");
const expect = std.testing.expect;

test {
    _ = @import("qwen4exp_pool_fair.zig"); // the fair policy's rules (TF_FLASH_POOL_FAIR)
}

const R = 4;
const CTX: usize = 16384; // a slot's ranges: 4 + 4 + 2 + 1 pages over one paged layer

var next_page = std.atomic.Value(usize).init(0x10000);

fn okRc() callconv(.c) u32 {
    return 0;
}
fn fakeImmediate(_: ze.H, _: ze.H, _: *const ze.QueueDesc, out: *ze.H) callconv(.c) u32 {
    out.* = @ptrFromInt(0x1000);
    return 0;
}
fn fakeDestroy(_: ze.H) callconv(.c) u32 {
    return 0;
}
fn fakeHostSync(_: ze.H, _: u64) callconv(.c) u32 {
    return 0;
}
fn fakeCopy(_: ze.H, dst: ?*anyopaque, src: ?*const anyopaque, n: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
    return 0;
}
fn fakeAllocHost(_: ze.H, _: *const ze.HostAllocDesc, n: usize, _: usize, out: *?*anyopaque) callconv(.c) u32 {
    out.* = std.c.malloc(n);
    return if (out.* == null) 1 else 0;
}
fn fakeFree(_: ze.H, h: ?*anyopaque) callconv(.c) u32 {
    std.c.free(h);
    return 0;
}
fn fakeMap(_: ze.H, _: ?*const anyopaque, _: usize, _: ze.H, _: usize, _: u32) callconv(.c) u32 {
    return 0;
}
// unmaps inside [watch_lo, watch_hi) (a slot's range on one card), counted: a page taken from that slot
var watch_lo: usize = 0;
var watch_hi: usize = 0;
var watched_unmaps = std.atomic.Value(usize).init(0);

fn fakeUnmap(_: ze.H, at: ?*const anyopaque, n: usize) callconv(.c) u32 {
    @memset(@as([*]u8, @ptrCast(@constCast(at.?)))[0..n], 0xAA); // a page gone: its rows are not there any more
    const a = @intFromPtr(at.?);
    if (a >= watch_lo and a < watch_hi) _ = watched_unmaps.fetchAdd(1, .monotonic);
    return 0;
}
fn fakePhysical(_: ze.H, _: ze.H, _: *const ze.PhysicalMemDesc, out: *ze.H) callconv(.c) u32 {
    out.* = @ptrFromInt(next_page.fetchAdd(1, .monotonic));
    return 0;
}
fn fakeFill(_: ze.H, at: ?*anyopaque, pat: *const anyopaque, _: usize, n: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    @memset(@as([*]u8, @ptrCast(at.?))[0..n], @as(*const u8, @ptrCast(pat)).*);
    return 0;
}

const Fake = struct {
    devs: [R]dv.Dev,
    ranges: [R][]u8,
    pool: kvp.Pool,

    /// The pool as Pool.init lays it out, over host ranges (only what is touched is committed); `capacity` pages.
    fn init(f: *Fake, nslots: usize, capacity: usize) !void {
        var api: ze.Api = undefined;
        api.zeCommandListCreateImmediate = fakeImmediate;
        api.zeCommandListDestroy = fakeDestroy;
        api.zeCommandListHostSynchronize = fakeHostSync;
        api.zeCommandListAppendMemoryCopy = fakeCopy;
        api.zeMemAllocHost = fakeAllocHost;
        api.zeMemFree = fakeFree;
        const vm: ze.VmApi = .{ .zeVirtualMemReserve = undefined, .zeVirtualMemMap = fakeMap, .zeVirtualMemUnmap = fakeUnmap, .zePhysicalMemCreate = fakePhysical, .zeCommandListAppendMemoryFill = fakeFill };
        var p: kvp.Pool = .{ .devs = undefined, .vm = vm, .ctx = CTX, .nslots = nslots, .nlayers = 1, .span = undefined, .slot_bytes = 0, .base = undefined, .capacity = capacity, .gpa = std.heap.c_allocator };
        for (0..kvp.KINDS) |k| {
            p.span[k] = kvp.pagesOf(k, CTX) * kvp.PAGE;
            p.slot_bytes += p.span[k];
        }
        for (0..R) |r| {
            f.devs[r] = .{ .g = .{ .lib = undefined, .api = api, .driver = null, .device = @ptrFromInt(0x100 + r), .context = null, .props = undefined } };
            f.devs[r].list = @ptrFromInt(0x2000);
            p.devs[r] = &f.devs[r];
            f.ranges[r] = try std.heap.page_allocator.alloc(u8, p.slot_bytes * nslots);
            p.base[r] = f.ranges[r].ptr;
        }
        f.pool = p;
    }

    fn deinit(f: *Fake) void {
        f.pool.stopMapper();
        for (0..f.pool.nslots) |sl| if (f.pool.host[sl][0] != null) for (0..R) |r| std.c.free(f.pool.host[sl][r]);
        for (0..R) |r| std.heap.page_allocator.free(f.ranges[r]);
    }

    /// Slot `sl`'s mapped pages filled with a byte of their own (card, kind, page).
    fn write(f: *Fake, sl: usize) void {
        const p = &f.pool;
        for (0..R) |r| for (0..kvp.KINDS) |k| for (0..p.pages[sl][0][k][r].items.len) |i| {
            const at: [*]u8 = @ptrCast(dv.off(p.buf(r, sl, 0, k), i * kvp.PAGE));
            @memset(at[0..kvp.PAGE], @intCast((r * 64 + k * 16 + i + 1) & 0xff));
        };
    }

    fn check(f: *Fake, sl: usize) bool {
        return f.checkUnder(sl, CTX);
    }

    /// check, over the pages under `tokens` only.
    fn checkUnder(f: *Fake, sl: usize, tokens: usize) bool {
        const p = &f.pool;
        for (0..R) |r| for (0..kvp.KINDS) |k| for (0..@min(p.pages[sl][0][k][r].items.len, kvp.pagesOf(k, tokens))) |i| {
            const at: [*]const u8 = @ptrCast(dv.off(p.buf(r, sl, 0, k), i * kvp.PAGE));
            if (!std.mem.allEqual(u8, at[0..kvp.PAGE], @intCast((r * 64 + k * 16 + i + 1) & 0xff))) return false;
        };
        return true;
    }

    /// Every page made is free or mapped, on every card (read with the mapper stopped).
    fn conserved(f: *Fake) bool {
        const p = &f.pool;
        for (0..R) |r| {
            var mapped: usize = 0;
            for (0..p.nslots) |sl| for (0..kvp.KINDS) |k| {
                mapped += p.pages[sl][0][k][r].items.len;
            };
            if (p.created != p.free[r].items.len + mapped) return false;
        }
        return true;
    }

    /// The decode thread's need without its wait: hard and target at `tokens`.
    fn want(f: *Fake, sl: usize, tokens: usize) void {
        @atomicStore(usize, &f.pool.target[sl], tokens, .seq_cst);
        @atomicStore(usize, &f.pool.hard[sl], tokens, .seq_cst);
    }
};

fn sleepMs(ms: u64) void {
    var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(ms * std.time.ns_per_ms) };
    while (std.c.nanosleep(&ts, &ts) != 0) {}
}

/// Slot `sl` in one of `states` within 5 s.
fn waitState(p: *const kvp.Pool, sl: usize, states: []const kvp.Spill) !kvp.Spill {
    for (0..100_000) |_| {
        const st = p.state(sl);
        for (states) |s| if (st == s) return st;
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    std.debug.print("slot {d} stuck in {s}\n", .{ sl, @tagName(p.state(sl)) });
    return error.Timeout;
}

fn waitCovered(p: *const kvp.Pool, sl: usize, tokens: usize) !void {
    for (0..100_000) |_| {
        if (p.covered(sl) >= tokens) return;
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    return error.Timeout;
}

test "a stream's need grows while a resume gathers its pages: the resume waits with its host copy, then comes back whole" {
    std.testing.log_level = .err; // the expected "short" warning unprinted (an error still fails the test)
    var f: Fake = undefined;
    try f.init(4, 22);
    defer f.deinit();
    const p = &f.pool;
    try p.ensure(0, CTX); // the long stream: 11 pages a card
    try p.ensure(1, CTX); // a stream that ended: its 11 pages surplus
    p.release(1);
    f.write(0);
    try p.startMapper();
    p.spillRequest(0);
    _ = try waitState(p, 0, &.{.out});
    f.want(2, CTX); // the free pages go to slot 2; slot 1's surplus is all a resume can take
    try waitCovered(p, 2, CTX);
    p.delay_ns = 200 * std.time.ns_per_ms; // the resume holds after its count
    p.resumeRequest(0);
    _ = try waitState(p, 0, &.{.in_working});
    sleepMs(50);
    try p.need(1, 4096); // a short prompt on slot 1 meanwhile: 4 of its pages are its own again
    const st = try waitState(p, 0, &.{ .in_req, .in_done, .lost });
    p.delay_ns = 0;
    try expect(st != .lost);
    try expect(st == .in_req); // 7 pages to be had, 11 wanted
    for (0..R) |r| try expect(p.host[0][r] != null);
    p.release(1); // slot 1's stream ends: its pages are surplus again
    _ = try waitState(p, 0, &.{ .in_done, .lost });
    try expect(p.state(0) == .in_done);
    p.resumed(0);
    try expect(p.covered(0) >= CTX and p.host[0][0] == null);
    p.stopMapper();
    try expect(f.check(0));
    try expect(f.conserved());
}

test "a pending resume counts no pages of a slot below its need: a spill's pages make room without losing it" {
    var f: Fake = undefined;
    try f.init(5, 31);
    defer f.deinit();
    const p = &f.pool;
    try p.ensure(0, CTX); // the stream that spills and resumes: 11 pages
    try p.ensure(1, CTX); // a stream that ended: 11 surplus
    try p.ensure(2, 12288); // a decode stream spilled later: 9 pages
    p.release(1);
    f.write(0);
    try p.startMapper();
    f.want(3, 4096); // no page free: slot 3's 4 come off slot 1's first buffer, which is left empty
    try waitCovered(p, 3, 4096);
    p.spillRequest(0);
    _ = try waitState(p, 0, &.{.out});
    f.want(3, CTX); // the 11 freed pages go to slots 3 and 4
    try waitCovered(p, 3, CTX);
    f.want(4, 4096);
    try waitCovered(p, 4, 4096);
    f.want(1, 100); // a new stream on slot 1, starved: its first buffer has no page, its others 3 above its need
    sleepMs(20);
    p.resumeRequest(0); // no room: pending
    sleepMs(20);
    try expect(p.state(0) == .in_req or p.state(0) == .in_working);
    p.spillRequest(2); // 9 pages free: with the 4 slot 1 holds above its need once it is met, the resume fits
    _ = try waitState(p, 2, &.{.out});
    _ = try waitState(p, 0, &.{ .in_done, .lost });
    try expect(p.state(0) == .in_done);
    p.resumed(0);
    try waitCovered(p, 1, 100);
    p.stopMapper();
    try expect(f.check(0));
    try expect(f.conserved());
    try expect(p.host[2][0] != null); // slot 2's copy still held
}

test "a spill copies the pages under its stream's need, not the pages mapped ahead: its host bytes are what admission priced" {
    var f: Fake = undefined;
    try f.init(2, 22);
    defer f.deinit();
    const p = &f.pool;
    try p.ensure(0, 4096); // a stream at 4,096 rows: one page a buffer
    try p.startMapper();
    _ = @atomicRmw(usize, &p.target[0], .Max, CTX, .seq_cst); // the mapper maps it ahead to the whole range (or a longer stream left them)
    try waitCovered(p, 0, CTX);
    f.write(0);
    p.spillRequest(0);
    _ = try waitState(p, 0, &.{.out});
    try expect(p.spill_pages[0] == kvp.streamPages(1, 4096)); // 4 pages, not 11
    try expect(p.hostHeld() == kvp.streamPages(1, 4096) * kvp.PAGE * R);
    p.resumeRequest(0);
    _ = try waitState(p, 0, &.{ .in_done, .lost });
    try expect(p.state(0) == .in_done);
    p.resumed(0);
    try expect(p.hostHeld() == 0 and p.covered(0) >= 4096);
    p.stopMapper();
    try expect(f.checkUnder(0, 4096));
    try expect(f.conserved());
}

test "a spill past the host budget is refused before any page leaves: the stream stays on the cards" {
    var f: Fake = undefined;
    try f.init(2, 22);
    defer f.deinit();
    const p = &f.pool;
    try p.ensure(0, 4096);
    f.write(0);
    p.host_cap = 3 * kvp.PAGE * R; // room for 3 pages a card; the stream needs 4
    try p.startMapper();
    std.testing.log_level = .err;
    p.spillRequest(0);
    _ = try waitState(p, 0, &.{ .failed, .out, .lost });
    try expect(p.state(0) == .failed);
    try expect(p.hostHeld() == 0 and p.host[0][0] == null and p.covered(0) >= 4096);
    p.acknowledge(0);
    p.stopMapper();
    try expect(f.check(0));
    try expect(f.conserved());
}

// fn-watchdog3 (Nov 28): the pool full under a request that is already streaming. need() fails (PoolFull after the
// pool's 2 s wait) only before anything is written for the rows it asked: the flash lanes (the watchdog on or off) price a
// pass at its start, retry a chunk or a restore after making room, spill or hold colder streams for a reply's growth,
// and never let a round reach a need whose pages cannot come. These pin the pool's side of that: the failed need left
// the stream's rows whole, and a colder stream's spill gives the pages, the colder stream itself coming back whole.

/// Three streams in 22 pages a card: slot 0 at `at0` rows (the one that grows), slot 1 a colder full stream (11 pages),
/// slot 2 at 8,192 rows (6 pages); the rest free.
fn fullUnder(f: *Fake, at0: usize) !void {
    try f.init(3, 22);
    const p = &f.pool;
    if (at0 > 0) try p.ensure(0, at0);
    try p.ensure(1, CTX);
    try p.ensure(2, 8192);
    if (at0 > 0) f.write(0);
    f.write(1);
    try p.startMapper();
}

/// The colder stream goes to the host tier, then `sl`'s need for `tokens` is met.
fn spillColderThenNeed(f: *Fake, sl: usize, tokens: usize) !void {
    const p = &f.pool;
    p.spillRequest(1);
    _ = try waitState(p, 1, &.{.out});
    try p.need(sl, tokens);
    try expect(p.covered(sl) >= tokens);
}

/// Slot 0 ends; the colder stream comes back whole (spilled and resumed, never lost).
fn colderBack(f: *Fake) !void {
    const p = &f.pool;
    p.release(0);
    p.resumeRequest(1);
    _ = try waitState(p, 1, &.{ .in_done, .lost });
    try expect(p.state(1) == .in_done);
    p.resumed(1);
    p.stopMapper();
    try expect(f.check(1));
    try expect(f.conserved());
}

test "the pool full under a long reply's growth: its need fails with its rows whole; a colder stream's spill gives it the pages and comes back whole" {
    std.testing.log_level = .err;
    var f: Fake = undefined;
    try fullUnder(&f, 4096); // a reply at 4,096 rows (4 pages) growing to 16,384 (11): 7 more, 1 free
    defer f.deinit();
    const p = &f.pool;
    try std.testing.expectError(error.PoolFull, p.need(0, CTX)); // the failure the lanes must never let a round reach
    try expect(p.covered(0) >= 4096 and f.checkUnder(0, 4096)); // nothing it had is lost
    try spillColderThenNeed(&f, 0, CTX);
    try expect(f.checkUnder(0, 4096));
    try colderBack(&f);
}

test "the pool full under a prompt continuation: the chunk's need fails before any row, the pass's rows whole; after a colder stream's spill the same chunk's need is met" {
    std.testing.log_level = .err;
    var f: Fake = undefined;
    try fullUnder(&f, 4096); // a pass 4,096 rows in; its next chunk reaches 12,288 rows (9 pages: 5 more, 1 free)
    defer f.deinit();
    const p = &f.pool;
    try std.testing.expectError(error.PoolFull, p.need(0, 12288));
    try expect(f.checkUnder(0, 4096)); // the retry runs the same chunk on the same rows
    try spillColderThenNeed(&f, 0, 12288);
    try expect(f.checkUnder(0, 4096));
    try colderBack(&f);
}

test "the pool full under a restore: its rows' need fails before anything is copied in; after a colder stream's spill the restore's pages are there" {
    std.testing.log_level = .err;
    var f: Fake = undefined;
    try fullUnder(&f, 0); // a new pass restoring a kept 12,288-row state into an empty slot (9 pages: 5 free)
    defer f.deinit();
    const p = &f.pool;
    try std.testing.expectError(error.PoolFull, p.need(0, 12288));
    try spillColderThenNeed(&f, 0, 12288);
    try colderBack(&f);
}

// fn-watchdog4c (Nov 28): fn-watchdog4b's tightoff arm, slot 0's prompt pass (19,343 rows, 156 pages a card) beside a
// decoder the mapper had just brought back (slot 7, 52 pages, in_done): the mapper mapped the returned slot ahead to its
// target (its need + AHEAD: 78 pages) while it sat in_done, where steal passes it by, so the pass found 152 of its 156
// pages and its chunk failed PoolFull 152 times (2 s each) until slot 7's client left. Scaled to one layer: the lanes
// count 4 + 11 = 15 of 15 pages; mapped ahead the return holds 6 and the pass gets 9 of its 11.

test "a stream brought back is mapped no further than its need until the decode thread has it back: a prompt pass beside it gets every page the lanes counted for it" {
    std.testing.log_level = .err;
    var f: Fake = undefined;
    try f.init(3, 15);
    defer f.deinit();
    const p = &f.pool;
    try p.ensure(0, 8192); // the pass, 8,192 rows in: 6 pages
    try p.ensure(1, 2048); // a decoder at 2,048 tokens: one page a buffer (4)
    f.write(1);
    try p.startMapper();
    p.spillRequest(1);
    _ = try waitState(p, 1, &.{.out});
    p.resumeRequest(1); // the oldest spill asked back while the pass runs
    _ = try waitState(p, 1, &.{ .in_done, .lost });
    try expect(p.state(1) == .in_done);
    sleepMs(50); // the mapper's idle steps: nothing for a slot in_done past its need
    // no round takes slot 1 back (the pass runs alone); its next chunk reaches the prompt's end: 5 more pages (mapped
    // ahead, slot 1 would hold 6 and this need fail PoolFull: the pre-fix pool)
    _ = @atomicRmw(usize, &p.target[0], .Max, CTX, .seq_cst);
    try p.need(0, CTX);
    try expect(p.covered(0) >= CTX);
    var mapped: usize = 0;
    for (0..kvp.KINDS) |k| mapped += p.pages[1][0][k][0].items.len;
    try expect(mapped == kvp.streamPages(1, 2048)); // 4, not 6
    p.resumed(1); // the lanes take it back: mapped ahead from here as any running slot
    try expect(p.target[1] >= 2048 + kvp.AHEAD);
    p.stopMapper();
    try expect(f.checkUnder(1, 2048));
    try expect(f.conserved());
}

/// Watches slot `sl`'s range on card 0 for unmaps (pages taken from it), from 0.
fn watch(f: *Fake, sl: usize) void {
    watch_lo = @intFromPtr(f.ranges[0].ptr) + sl * f.pool.slot_bytes;
    watch_hi = watch_lo + f.pool.slot_bytes;
    watched_unmaps.store(0, .monotonic);
}

fn unwatch() void {
    watch_lo = 0;
    watch_hi = 0;
}

test "fair: a fill mapped chunk by chunk under the chunk rule never takes a decoder's pages ahead of it" {
    var f: Fake = undefined;
    try f.init(2, 12);
    defer f.deinit();
    defer unwatch();
    const p = &f.pool;
    watch(&f, 0);
    try p.startMapper();
    // a decoder at 3,000 rows: its next forward's rows, and the mapper's AHEAD past them (6 pages)
    try p.need(0, 3000 + 17 + kvp.slack());
    const target = @atomicLoad(usize, &p.target[0], .seq_cst);
    try waitCovered(p, 0, target);
    // a long prompt beside it, its chunks asked for one by one while the chunk rule lets them
    var slots = [_]fair.Slot{ .{ .kind = .decoding, .pos = 3000, .admitted = 2 }, .{ .kind = .filling, .prompt = 16000, .admitted = 1 } };
    const v: fair.View = .{ .slots = &slots, .capacity = 12, .layers = 1, .ctx = CTX };
    var end: usize = 1024;
    while (v.chunkFits(1, end)) : (end += 1024) {
        try p.need(1, end + kvp.slack()); // what the prompt chunk's forward waits for
        slots[1].pos = end;
    }
    try expect(end == 4096); // 3,072 rows in: the next chunk would need the decoder's reserve, so the fill waits
    sleepMs(30); // the mapper done with both targets
    try expect(watched_unmaps.load(.monotonic) == 0);
    try expect(p.covered(0) >= target and p.covered(1) >= 3072 + kvp.slack());
    try expect(!@atomicLoad(bool, &p.starved, .seq_cst));
    // the decoder grows past the reserve the fill left it: it is the fill's pages ahead that go, never below its
    // rows, and the chunk rule keeps the fill waiting
    try p.need(0, 4096 + 17 + kvp.slack());
    slots[0].pos = 4096;
    try expect(p.covered(1) >= 3072 + kvp.slack());
    try expect(!v.chunkFits(1, 4096));
    p.stopMapper();
    try expect(f.conserved());
}

test "a fill that asks for its whole prompt at once (the old start) takes the decoder's pages ahead of it" {
    var f: Fake = undefined;
    try f.init(2, 12);
    defer f.deinit();
    defer unwatch();
    const p = &f.pool;
    watch(&f, 0);
    try p.startMapper();
    try p.need(0, 3000 + 17 + kvp.slack());
    const target = @atomicLoad(usize, &p.target[0], .seq_cst);
    try waitCovered(p, 0, target);
    try p.need(1, 1024 + kvp.slack());
    _ = @atomicRmw(usize, &p.target[1], .Max, 16000 + kvp.slack(), .seq_cst); // beginSlot's poolWant
    for (0..2000) |_| {
        if (watched_unmaps.load(.monotonic) > 0) break;
        sleepMs(1);
    }
    p.stopMapper();
    try expect(watched_unmaps.load(.monotonic) > 0); // pages above the decoder's hard need, below its target
    try expect(f.conserved());
}

/// FlashLanes.unspill then releaseFn's poolRelease, as a stream that ends while spilled has them (the pool's side).
fn endSpilled(p: *kvp.Pool, sl: usize) !void {
    for (0..100_000) |_| {
        switch (p.state(sl)) {
            .none => break,
            .out => {
                p.dropSpilled(sl);
                break;
            },
            .in_done => {
                p.resumed(sl);
                break;
            },
            .failed, .lost => {
                p.acknowledge(sl);
                break;
            },
            .out_req, .in_req => if (p.cancel(sl)) continue,
            .out_working, .in_working => {},
        }
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
        _ = std.c.nanosleep(&ts, null);
    } else return error.Timeout;
    p.release(sl);
}

test "fn-final (the stall-1 question): after a load with spills, resumes, a return not yet taken back and ends while spilled drains, no page is lost or held: every slot idle, room back to the capacity, no host copy; twenty such loads leave the same idle pool, and a new load reaches every page" {
    std.testing.log_level = .err;
    var f: Fake = undefined;
    const cap: usize = 30;
    try f.init(4, cap);
    defer f.deinit();
    const p = &f.pool;
    try p.startMapper();
    var cycle: usize = 0;
    while (cycle < 20) : (cycle += 1) {
        // four streams: two long, two short (8 pages a card of the 30 held as surplus from the last cycle, or new)
        try p.need(0, 8192);
        try p.need(1, 4096);
        try p.need(2, 8192);
        try p.need(3, 2048);
        // slot 1 spills and comes back (taken back: resumed), slot 2 spills and ends on the host tier
        p.spillRequest(1);
        _ = try waitState(p, 1, &.{.out});
        p.spillRequest(2);
        _ = try waitState(p, 2, &.{.out});
        p.resumeRequest(1);
        _ = try waitState(p, 1, &.{ .in_done, .lost });
        try expect(p.state(1) == .in_done);
        p.resumed(1);
        try endSpilled(p, 2); // ended while out: its host copy dropped
        // slot 3 spills and is brought back by the mapper, and its stream ends before the lanes take it back (stall
        // 1's state: in_done, mapped no further than its need, unstealable until acknowledged)
        p.spillRequest(3);
        _ = try waitState(p, 3, &.{.out});
        p.resumeRequest(3);
        _ = try waitState(p, 3, &.{ .in_done, .lost });
        try expect(p.state(3) == .in_done);
        try endSpilled(p, 3);
        // slot 0 spills, its resume is asked, and it ends while that resume is pending or done
        p.spillRequest(0);
        _ = try waitState(p, 0, &.{.out});
        p.resumeRequest(0);
        try endSpilled(p, 0);
        // slot 1 ends on the cards
        p.release(1);
        // idle: nothing spilled or moving, no need, no host copy, every page the pool's to give
        for (0..4) |sl| {
            try expect(p.state(sl) == .none);
            try expect(@atomicLoad(usize, &p.hard[sl], .seq_cst) == 0 and @atomicLoad(usize, &p.target[sl], .seq_cst) == 0);
            for (0..R) |r| try expect(p.host[sl][r] == null);
        }
        try expect(!p.busy());
        try expect(p.room() == cap); // the expected value: the whole capacity (no fixed reservation in the pool)
        try expect(p.hostHeld() == 0);
        try expect(p.created <= cap);
    }
    // a new load reaches every page: two streams at the slot's whole range (11 + 11) and one at 8,192 rows (6): 28 of
    // the 30, from the free list and the ended streams' surplus (steal), with nothing to spare for a leak
    try p.need(0, CTX);
    try p.need(1, CTX);
    try p.need(2, 8192);
    try expect(p.covered(0) >= CTX and p.covered(1) >= CTX and p.covered(2) >= 8192);
    p.stopMapper();
    try expect(f.conserved()); // every page made is free or mapped, on every card
    try expect(p.created <= cap);
}

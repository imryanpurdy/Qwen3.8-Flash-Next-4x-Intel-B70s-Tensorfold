//! The TP4 KV pool's resumes on the CPU: four fake cards whose Level Zero entries are host memory (a map is a no-op,
//! an unmap scribbles its range, a copy is a memcpy), driven through the real mapper thread. A spilled stream whose
//! resume finds the pool short stays spilled with its host copy and comes back once pages free up (Nov 25 soak:
//! "slot 2's resume failed (PoolFull): the stream is lost"). TF_FLASH_RESUME_OLD=1 runs the old path: both fail.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const kvp = @import("qwen4exp_pool.zig");
const expect = std.testing.expect;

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
fn fakeUnmap(_: ze.H, at: ?*const anyopaque, n: usize) callconv(.c) u32 {
    @memset(@as([*]u8, @ptrCast(@constCast(at.?)))[0..n], 0xAA); // a page gone: its rows are not there any more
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

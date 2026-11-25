//! TF_FLASH_TIMING=2 (diagnostic): the engine thread's wall, every ms in a phase (lanes.laps), cycle by cycle, summed
//! by the round's composition and printed every 256 rounds. A cycle is one shared round's verify and everything until
//! the next verify starts: its picks, accept and commit, the head's drafts for the next round, keep, the lane host's
//! loop (mailboxes, admission, prompt steps, an idle wait) and the next round's plan. The laps are contiguous, so a
//! window's phases add up to its wall. TF_FLASH_TIMING=3 also drains the cards after draft and keep, so the head's and
//! keep's kernels land in their own phase instead of the next verify's wait (it serializes them: a probe, not a rate).
const std = @import("std");
const lanes = @import("lanes");
const xq = @import("xpu_flash");
const Lap = lanes.laps.Lap;
const NL = @typeInfo(Lap).@"enum".field_names.len;
const ND = xq.Runner.srv_parts;

/// A round's shape: its rows and windows, and what came with it.
pub const Key = struct {
    rows: u32,
    wins: u32,
    flags: u8,
    pub const drafted: u8 = 1; // a window wider than one row (head drafts verified)
    pub const sampled: u8 = 2; // logits to the host (a sampled or structured stream)
    pub const fill: u8 = 4; // a prompt step ran in the cycle
    pub const admit: u8 = 8; // a stream's first round (its slot's admission not seen in a round before)
    pub const head: u8 = 16; // the head drafted in the cycle (depth > 0)
    pub const partial: u8 = 32; // fewer windows than streams decoding (takeTurns' row cap left some out)
};

const Bucket = struct {
    key: Key,
    n: u64 = 0,
    ms: [NL]f64 = @splat(0),
    dev: [ND]f64 = @splat(0),
    tokens: u64 = 0,
    records: u64 = 0,
    chunks: u64 = 0,
};

pub const Clock = struct {
    sync: bool = false, // TF_FLASH_TIMING=3
    cur: Lap = .other,
    last: f64 = 0,
    cyc: [NL]f64 = @splat(0),
    open: ?Key = null, // the round whose cycle runs (null: before the first verify)
    flags: u8 = 0, // fill / head seen in the open cycle
    tokens: u64 = 0,
    chunks: u64 = 0,
    dev: [ND]i64 = @splat(0), // the open round's forward parts, ns
    records: u64 = 0,
    seen: [xq.MAX_SLOTS]u64 = @splat(0), // each slot's admission number at its last round
    buckets: [48]Bucket = undefined,
    nb: usize = 0,
    other: Bucket = .{ .key = .{ .rows = 0, .wins = 0, .flags = 0 } }, // cycles past the table's room
    since: f64 = 0, // the window's start
    cycles: u64 = 0,

    pub fn init(c: *Clock, sync: bool) void {
        c.* = .{ .sync = sync };
        xq.pathRan("srv_laps");
        c.last = xq.now();
        c.since = c.last;
        xq.Runner.srvTiming(true);
        lanes.laps.hook = .{ .ctx = c, .f = hookFn };
    }

    fn hookFn(ctx: *anyopaque, l: Lap) void {
        const c: *Clock = @ptrCast(@alignCast(ctx));
        c.mark(l);
    }

    /// The phase that runs from now (the time since the last mark is the previous phase's).
    pub fn mark(c: *Clock, l: Lap) void {
        const t = xq.now();
        c.cyc[@intFromEnum(c.cur)] += t - c.last;
        c.last = t;
        c.cur = l;
    }

    /// A nested phase (a backend call inside the loop's): enter returns the caller's, leave goes back to it.
    pub fn enter(c: *Clock, l: Lap) Lap {
        const p = c.cur;
        c.mark(l);
        return p;
    }
    pub fn leave(c: *Clock, p: Lap) void {
        c.mark(p);
    }

    pub fn note(c: *Clock, flag: u8) void {
        c.flags |= flag;
    }
    pub fn kept(c: *Clock, n: u64) void {
        c.tokens += n;
    }
    pub fn chunk(c: *Clock) void {
        c.chunks += 1;
        c.flags |= Key.fill;
    }

    /// Verify's forward starts (`t0`): the open cycle closes (pre is its last phase) and this round's opens.
    /// `admitted`: each window's slot's admission number; `running`: the streams decoding now.
    pub fn roundStart(c: *Clock, rows: u32, wins: u32, slots: []const u32, admitted: []const u64, running: usize, sampled: bool) void {
        c.mark(.verify);
        if (c.open != null) c.close() else {
            // the first round: the window starts here (load, warm-up and the first prompt are no cycle's)
            c.cyc = @splat(0);
            c.flags = 0;
            c.tokens = 0;
            c.chunks = 0;
            c.since = c.last;
        }
        var f: u8 = 0;
        if (rows > wins) f |= Key.drafted;
        if (sampled) f |= Key.sampled;
        if (wins < running) f |= Key.partial;
        for (slots) |s| {
            if (c.seen[s] != admitted[s]) f |= Key.admit;
            c.seen[s] = admitted[s];
        }
        c.open = .{ .rows = rows, .wins = wins, .flags = f };
        const t = xq.Runner.srvTimes();
        c.dev = t.ns;
        c.records = t.records;
    }

    /// Verify's forward returned: its parts (the runner's counters since roundStart).
    pub fn roundForward(c: *Clock) void {
        const t = xq.Runner.srvTimes();
        for (&c.dev, t.ns) |*d, n| d.* = n - d.*;
        c.records = t.records - c.records;
    }

    fn close(c: *Clock) void {
        var k = c.open.?;
        k.flags |= c.flags;
        const b = c.find(k);
        b.n += 1;
        for (&b.ms, c.cyc) |*m, x| m.* += x * 1e3;
        for (&b.dev, c.dev) |*d, x| d.* += @as(f64, @floatFromInt(x)) / 1e6;
        b.tokens += c.tokens;
        b.records += c.records;
        b.chunks += c.chunks;
        c.cyc = @splat(0);
        c.flags = 0;
        c.tokens = 0;
        c.chunks = 0;
        c.dev = @splat(0);
        c.records = 0;
        c.cycles += 1;
        if (c.cycles % 256 == 0) c.print();
    }

    fn find(c: *Clock, k: Key) *Bucket {
        for (c.buckets[0..c.nb]) |*b| if (std.meta.eql(b.key, k)) return b;
        if (c.nb == c.buckets.len) return &c.other;
        c.buckets[c.nb] = .{ .key = k };
        c.nb += 1;
        return &c.buckets[c.nb - 1];
    }

    fn print(c: *Clock) void {
        const t = xq.now();
        // the open cycle's laps so far belong to the next window: the closed cycles' phases are the window's wall
        // less the open cycle's share
        var open_ms: f64 = 0;
        for (c.cyc) |x| open_ms += x * 1e3;
        open_ms += (t - c.last) * 1e3;
        var sum: f64 = 0;
        var idle: f64 = 0;
        for (c.buckets[0..c.nb]) |b| for (b.ms) |m| {
            sum += m;
        };
        for (c.other.ms) |m| sum += m;
        for (c.buckets[0..c.nb]) |b| idle += b.ms[@intFromEnum(Lap.idle)];
        idle += c.other.ms[@intFromEnum(Lap.idle)];
        const wall = (t - c.since) * 1e3 - open_ms;
        std.log.info("flash: round breakdown: 256 cycles over {d:.1} ms of wall, {d:.1} ms in phases ({d:.1} of it idle), {d:.2} ms unattributed", .{ wall, sum, idle, wall - sum });
        for (c.buckets[0..c.nb]) |*b| line(b);
        if (c.other.n > 0) line(&c.other);
        c.nb = 0;
        c.other = .{ .key = .{ .rows = 0, .wins = 0, .flags = 0 } };
        c.since = t - open_ms / 1e3;
    }

    fn line(b: *const Bucket) void {
        const n: f64 = @floatFromInt(b.n);
        var busy: f64 = 0;
        for (b.ms, 0..) |m, i| {
            if (i != @intFromEnum(Lap.idle)) busy += m;
        }
        var buf: [2048]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        const k = b.key;
        w.print("flash: cycle {d} rows / {d} windows{s}{s}{s}{s}{s}{s}: {d} cycles, {d:.2} ms busy each, {d:.2} tokens kept each = {d:.1} tok/s busy;", .{
            k.rows,                                            k.wins,
            if (k.flags & Key.drafted != 0) " drafted" else " plain",
            if (k.flags & Key.head != 0) " +head" else "",     if (k.flags & Key.sampled != 0) " +sampled" else "",
            if (k.flags & Key.fill != 0) " +fill" else "",     if (k.flags & Key.admit != 0) " +admit" else "",
            if (k.flags & Key.partial != 0) " +partial" else "",
            b.n,                                             busy / n,
            @as(f64, @floatFromInt(b.tokens)) / n,           if (busy > 0) @as(f64, @floatFromInt(b.tokens)) * 1e3 / busy else 0,
        }) catch {};
        // every phase over 0.005 ms a cycle, in the enum's order
        for (b.ms, 0..) |m, i| if (m / n >= 0.005) {
            w.print(" {s} {d:.3}", .{ @tagName(@as(Lap, @enumFromInt(i))), m / n }) catch {};
        };
        w.print("; forward:", .{}) catch {};
        for (b.dev, 0..) |d, i| if (d / n >= 0.005) {
            w.print(" {s} {d:.3}", .{ @tagName(@as(xq.Runner.SrvPart, @enumFromInt(i))), d / n }) catch {};
        };
        w.print("; graphs recorded {d}, prompt steps {d}", .{ b.records, b.chunks }) catch {};
        std.log.info("{s}", .{w.buffered()});
    }
};

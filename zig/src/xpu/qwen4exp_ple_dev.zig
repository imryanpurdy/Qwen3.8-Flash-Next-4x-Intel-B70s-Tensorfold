//! qwen4_exp's PLE table + block on the XPU: the 128-shard n-gram table (26.82 GiB, 6.705 GiB a
//! card), the two ways to read it, and the six launches that make up the block at layer index 1.
//!
//! Layout: card c owns global rows [c*80,000,384, (c+1)*80,000,384) contiguous, 90 B a row
//! (32 shards a card). A row's 90 B is the 80 fp4 code bytes then the 10 e4m3 group scales, which
//! the checkpoint stores as two separate tensors; the resident fill interleaves them once.
//!
//! Two read paths, one dequant kernel, so the embed plane is bit-identical either way:
//!   resident - peer-copy each 90-B row out of the card that owns it into one staging plane on
//!              card 0, then ple_embed;
//!   streamed - pread the same 90 B a row into ONE pinned host plane, one H2D of the whole
//!              [rows*16][90] block, then ple_embed.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const img = @import("xpu_qwen4_kernels");
const ref = @import("qwen4exp_ple_ref.zig");

const gpa = std.heap.page_allocator;

pub const WIDE = ref.WIDE;
pub const D = ref.D;
pub const S = ref.S;
pub const HEADS = ref.HEADS;
pub const ROW_BYTES = ref.ROW_BYTES;
pub const NT = ref.NT;

pub const Mode = enum { resident, stream };

/// The streamed table kept whole in pinned host RAM (26.82 GiB): every lookup a memcpy instead of a read through the
/// page cache, which held only 12.7% of it after a day of serving (34% of lookups; a 4-row window waited 2.2 ms for
/// them, 0.09 ms with the table cached). `host_reserve`: bytes the host must keep available beside it (the host
/// prompt-cache tier, a floor, one spilled stream), set by the server; TF_FLASH_PLE_HOST=0 turns it off.
pub var host_table = true;
pub var host_reserve: u64 = 20 << 30;

const Shard = struct { fd: std.posix.fd_t, woff: u64, soff: u64 };

fn shardName(buf: []u8, i: usize, comptime suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.{s}", .{ i, suffix });
}

pub const Cap = struct {
    embed: []u16,
    key_raw: []u16,
    key: []u16,
    query: []u16,
    value: []u16,
    gate: []f32,
    gated: []u16,
    normed: []u16,
    branch: []u16,
    hout: []u16,
    stage: []u8,
};

pub const Ple = struct {
    d0: *dv.Dev,
    devs: *[4]dv.Dev,
    mode: Mode,
    maxrows: usize,
    table: [4]*anyopaque = .{ undefined, undefined, undefined, undefined },
    table_bytes: u64 = 0,
    stage: *anyopaque = undefined,
    hstage: *anyopaque = undefined, // pinned host plane, maxrows*16*90
    hstage2: *anyopaque = undefined, // the other one: the next prompt chunk's rows gathered while this one runs
    pref_at: usize = std.math.maxInt(usize), // the chunk (position, rows) hstage already holds (prefetched)
    pref_rows: usize = 0,

    k_embed: ze.H = null,
    k_norm: ze.H = null,
    k_dot: ze.H = null,
    k_gated: ze.H = null,
    k_conv: ze.H = null,
    k_tail: ze.H = null,

    w_key: *anyopaque = undefined,
    w_val: *anyopaque = undefined,
    w_conv: *anyopaque = undefined,
    w_nk: *anyopaque = undefined,
    w_nq: *anyopaque = undefined,
    w_nc: *anyopaque = undefined,

    embed: *anyopaque = undefined,
    key_raw: *anyopaque = undefined,
    key: *anyopaque = undefined,
    query: *anyopaque = undefined,
    value: *anyopaque = undefined,
    gate: *anyopaque = undefined,
    gated: *anyopaque = undefined,
    branch: *anyopaque = undefined,
    normed: *anyopaque = undefined,
    tail: *anyopaque = undefined,
    tail_next: *anyopaque = undefined,

    host_key: []u16 = &.{},
    host_val: []u16 = &.{},
    host_conv: []u16 = &.{},
    host_nk: []f32 = &.{},
    host_nq: []f32 = &.{},
    host_nc: []f32 = &.{},

    shards: [ref.shards]Shard = undefined,
    stage_host: []u8 = &.{}, // the last gathered plane, exactly the bytes the device dequantised
    lookups: u64 = 0,
    gscale: f32 = 1.0, // ngram_embedding.weight_scale_2
    last_h: *anyopaque = undefined, // the h plane the last launch modified in place
    gather_ns: i64 = 0, // gatherHost's pread time, and its calls (all, and one-row ones)
    gathers: u64 = 0,
    gather1_ns: i64 = 0,
    gathers1: u64 = 0,
    ring: ?std.os.linux.IoUring = null,
    no_ring: bool = false,
    // TF_FLASH_PLE_PROBE=1: before each read, whether its pages are in the page cache (mincore on a read-only map of
    // the checkpoint file), and how long each gather call takes
    probe: bool = false,
    pmaps: [16]struct { fd: std.posix.fd_t, base: [*]u8, len: usize } = undefined,
    npmaps: usize = 0,
    probe_rows: u64 = 0, // rows looked up
    probe_hit: u64 = 0, // both of a row's reads (codes, scales) served from the page cache
    probe_pages_missed: u64 = 0, // pages a lookup found not resident
    gather_hist: [6]u64 = @splat(0), // a gather call: < 0.1, < 0.5, < 1, < 2, < 5, >= 5 ms
    // the table in pinned host RAM (host_table): a shard's 80-B codes and 10-B scales, as the checkpoint stores them
    hcodes: [ref.shards][*]u8 = undefined,
    hscales: [ref.shards][*]u8 = undefined,
    in_host: bool = false,

    /// `want` is honoured unless the resident alloc fails, in which case the table is streamed and
    /// `mode` says so.
    pub fn init(c: *ck.Ck, d0: *dv.Dev, devs: *[4]dv.Dev, maxrows: usize, want: Mode) !Ple {
        var p: Ple = .{ .d0 = d0, .devs = devs, .mode = want, .maxrows = maxrows };
        var nb: [256]u8 = undefined;
        for (0..ref.shards) |i| {
            const w = try c.get(try shardName(&nb, i, "weight"));
            const s = try c.get(try shardName(&nb, i, "weight_scale"));
            if (w.len != @as(u64, ref.shard_rows) * 80 or s.len != @as(u64, ref.shard_rows) * 10) return error.BadShard;
            p.shards[i] = .{ .fd = w.fd, .woff = w.off, .soff = s.off };
        }
        if (std.c.getenv("TF_FLASH_PLE_PROBE") != null) p.initProbe();

        {
            // NVFP4 rows carry e2m1 codes and e4m3 group scales; the table's global scale multiplies every row.
            const g2 = try c.f32s("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2");
            defer c.gpa.free(g2);
            if (g2.len != 1) return error.BadShape;
            p.gscale = g2[0];
            ref.table_scale = g2[0];
        }
        const t0 = nowNs();
        p.host_key = try c.bf16("model.language_model.layers.1.ple.key_proj.weight");
        p.host_val = try c.bf16("model.language_model.layers.1.ple.value_proj.weight");
        p.host_conv = try c.bf16("model.language_model.layers.1.ple.conv1d.weight");
        p.host_nk = try c.f32s("model.language_model.layers.1.ple.norm_key.weight");
        p.host_nq = try c.f32s("model.language_model.layers.1.ple.norm_query.weight");
        p.host_nc = try c.f32s("model.language_model.layers.1.ple.norm_conv.weight");
        if (p.host_key.len != WIDE * D or p.host_val.len != D * D or p.host_conv.len != WIDE * 4) return error.BadShape;
        if (p.host_nk.len != WIDE or p.host_nq.len != WIDE or p.host_nc.len != WIDE) return error.BadShape;
        // The three norms are centered like the HC groups (true gamma 1 + w), but ple_norm4 and the
        // fp64 reference add the 1 themselves: the weights stay as stored.
        p.w_key = try d0.upload(std.mem.sliceAsBytes(p.host_key));
        p.w_val = try d0.upload(std.mem.sliceAsBytes(p.host_val));
        p.w_conv = try d0.upload(std.mem.sliceAsBytes(p.host_conv));
        p.w_nk = try d0.upload(std.mem.sliceAsBytes(p.host_nk));
        p.w_nq = try d0.upload(std.mem.sliceAsBytes(p.host_nq));
        p.w_nc = try d0.upload(std.mem.sliceAsBytes(p.host_nc));

        const m = try d0.module(img.ple[0..]);
        p.k_embed = try d0.kernel(m, "ple_embed", 256);
        p.k_norm = try d0.kernel(m, "ple_norm4", 256);
        p.k_dot = try d0.kernel(m, "ple_dot", 256);
        p.k_gated = try d0.kernel(m, "ple_gated", 256);
        p.k_conv = try d0.kernel(m, "ple_conv", 256);
        p.k_tail = try d0.kernel(m, "ple_tail", 256);

        p.stage = try d0.alloc(maxrows * HEADS * ROW_BYTES);
        p.hstage = try d0.g.hostAlloc(maxrows * HEADS * ROW_BYTES);
        p.hstage2 = try d0.g.hostAlloc(maxrows * HEADS * ROW_BYTES);
        p.stage_host = try gpa.alloc(u8, maxrows * HEADS * ROW_BYTES);

        p.embed = try d0.alloc(maxrows * D * 2);
        p.key_raw = try d0.alloc(maxrows * WIDE * 2);
        p.key = try d0.alloc(maxrows * WIDE * 2);
        p.query = try d0.alloc(maxrows * WIDE * 2);
        p.value = try d0.alloc(maxrows * D * 2);
        p.gate = try d0.alloc(maxrows * S * 4);
        p.gated = try d0.alloc(maxrows * WIDE * 2);
        p.branch = try d0.alloc(maxrows * WIDE * 2);
        p.normed = try d0.alloc(maxrows * WIDE * 2);
        p.tail = try d0.alloc(NT * WIDE * 2);
        p.tail_next = try d0.alloc(NT * WIDE * 2);
        try zero(d0, p.tail, NT * WIDE * 2);
        try zero(d0, p.tail_next, NT * WIDE * 2);

        std.debug.print("ple: weights + planes up ({d:.1} s), mode {s}\n", .{ secs(t0), @tagName(p.mode) });
        if (p.mode == .resident) {
            p.fillResident() catch |e| {
                std.debug.print("ple: resident table alloc/fill failed ({s}); streaming from the checkpoint\n", .{@errorName(e)});
                p.mode = .stream;
            };
        }
        if (p.mode == .stream and host_table) p.fillHost() catch |e| {
            std.log.warn("PLE: the table could not be kept in host RAM ({s}): STREAMING it from the checkpoint (slower single stream)", .{@errorName(e)});
        };
        if (p.mode == .stream and p.in_host) {
            std.log.info("PLE: table in pinned host RAM ({d:.2} GiB): lookups are copies", .{@as(f64, @floatFromInt(ref.shards * ref.shard_rows * ROW_BYTES)) / gib()});
        } else if (p.mode == .stream) {
            std.log.info("PLE: streaming the table from the checkpoint (lookups read through the page cache); staging {d} KB pinned", .{(maxrows * HEADS * ROW_BYTES) / 1024});
        } else {
            std.debug.print("ple: table resident, {d:.3} GiB total, {d:.3} GiB a card\n", .{ @as(f64, @floatFromInt(p.table_bytes)) / gib(), @as(f64, @floatFromInt(p.table_bytes / 4)) / gib() });
        }
        return p;
    }

    fn fillResident(p: *Ple) !void {
        const per = ref.shard_rows * ROW_BYTES;
        const wbuf = try gpa.alloc(u8, ref.shard_rows * 80);
        defer gpa.free(wbuf);
        const sbuf = try gpa.alloc(u8, ref.shard_rows * 10);
        defer gpa.free(sbuf);
        const rows = try gpa.alloc(u8, per);
        defer gpa.free(rows);
        const t0 = nowNs();
        for (0..4) |c| {
            const d = &p.devs[c];
            p.table[c] = try d.alloc(ref.rows_per_card * ROW_BYTES);
            p.table_bytes += ref.rows_per_card * ROW_BYTES;
            for (0..32) |k| {
                const sh = p.shards[c * 32 + k];
                try preadExact(sh.fd, wbuf, sh.woff);
                try preadExact(sh.fd, sbuf, sh.soff);
                for (0..ref.shard_rows) |r| {
                    @memcpy(rows[r * ROW_BYTES ..][0..80], wbuf[r * 80 ..][0..80]);
                    @memcpy(rows[r * ROW_BYTES + 80 ..][0..10], sbuf[r * 10 ..][0..10]);
                }
                try d.copyIn(dv.off(p.table[c], k * per), rows);
            }
            const mem = try ze.Gpu.memory(&d.g);
            std.debug.print("ple: card {d} table {d:.3} GiB resident, free {d:.3} GiB ({d:.1} s)\n", .{ c, @as(f64, @floatFromInt(ref.rows_per_card * ROW_BYTES)) / gib(), @as(f64, @floatFromInt(mem.free)) / gib(), secs(t0) });
        }
    }

    /// Gather one 90-B row a head into the staging plane, then keep a host copy of exactly those
    /// bytes so the reference dequantises what the device did.
    fn gather(p: *Ple, ids: []const [HEADS]usize, rows: usize) !void {
        const n = rows * HEADS;
        p.lookups += n;
        if (p.mode == .resident) {
            const d = p.d0;
            for (0..rows) |r| {
                for (0..HEADS) |h| {
                    const row = ids[r][h];
                    const c = ref.rowCard(row);
                    const dst = dv.off(p.stage, (r * HEADS + h) * ROW_BYTES);
                    try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst, dv.off(p.table[c], ref.rowByte(row)), ROW_BYTES, null, 0, null));
                }
            }
            try d.sync();
            try d.read(p.stage, p.stage_host[0 .. n * ROW_BYTES]);
        } else {
            const host: [*]u8 = @ptrCast(p.hstage);
            if (p.in_host) p.copyRows(ids, rows, host) else for (0..rows) |r| {
                for (0..HEADS) |h| {
                    const row = ids[r][h];
                    const s = row / ref.shard_rows;
                    const lr = row % ref.shard_rows;
                    const sh = p.shards[s];
                    const at = (r * HEADS + h) * ROW_BYTES;
                    try preadExact(sh.fd, host[at..][0..80], sh.woff + lr * 80);
                    try preadExact(sh.fd, host[at + 80 ..][0..10], sh.soff + lr * 10);
                }
            }
            @memcpy(p.stage_host[0 .. n * ROW_BYTES], host[0 .. n * ROW_BYTES]);
            try ze.check(p.d0.g.api.zeCommandListAppendMemoryCopy(p.d0.list, p.stage, p.hstage, n * ROW_BYTES, null, 0, null));
            try p.d0.sync();
        }
    }

    /// The block. `h` is the four 2560-wide streams, modified in place; `tin` is the 9-row window.
    fn launch(p: *Ple, ids: []const [HEADS]usize, rows: usize, h: *anyopaque, tin: *anyopaque, tout: *anyopaque) !void {
        const d = p.d0;
        try p.gather(ids, rows);
        const nvals: u32 = @intCast(rows * WIDE);
        const nemb: u32 = @intCast(rows * D);
        const r32: i32 = @intCast(rows);
        try d.launch(p.k_embed, .{ .x = (nemb + 255) / 256 }, .{ p.stage, p.embed, r32, p.gscale });
        try dv.gemmBf16(d, p.embed, p.w_key, p.key_raw, rows, WIDE, D, 1, WIDE);
        try dv.gemmBf16(d, p.embed, p.w_val, p.value, rows, D, D, 1, D);
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ h, p.w_nq, p.query, ref.EPS });
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ p.key_raw, p.w_nk, p.key, ref.EPS });
        try d.launch(p.k_dot, .{ .x = @intCast(rows * S) }, .{ p.key, p.query, p.gate });
        try d.launch(p.k_gated, .{ .x = (nvals + 255) / 256 }, .{ p.gate, p.value, p.gated, r32 });
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ p.gated, p.w_nc, p.normed, ref.EPS });
        try d.launch(p.k_conv, .{ .x = @intCast(rows), .y = @intCast(WIDE / 256) }, .{ tin, p.normed, p.w_conv, p.gated, p.branch, h, r32 });
        try d.launch(p.k_tail, .{ .x = @intCast(NT), .y = @intCast(WIDE / 256) }, .{ tin, p.normed, tout, r32 });
        try d.sync();
        p.last_h = h;
    }

    /// The whole table into pinned host RAM, a shard at a time (no single allocation near the driver's limits), then
    /// its pages dropped from the page cache so the table is not held twice. Refused (error) when MemAvailable cannot
    /// hold it beside host_reserve; a failure part way frees what it took.
    fn fillHost(p: *Ple) !void {
        const bytes: u64 = ref.shards * ref.shard_rows * ROW_BYTES;
        const before = try memAvailable();
        if (before < bytes + host_reserve) {
            std.log.warn("PLE: {d:.1} GiB of RAM available, the table needs {d:.1} GiB beside {d:.1} GiB kept free", .{ @as(f64, @floatFromInt(before)) / gib(), @as(f64, @floatFromInt(bytes)) / gib(), @as(f64, @floatFromInt(host_reserve)) / gib() });
            return error.NoRoomForTable;
        }
        const t0 = nowNs();
        const g = &p.d0.g;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            _ = g.api.zeMemFree(g.context, p.hcodes[i]);
            _ = g.api.zeMemFree(g.context, p.hscales[i]);
        };
        for (0..ref.shards) |i| {
            var c: ?*anyopaque = null;
            var s: ?*anyopaque = null;
            try ze.check(g.api.zeMemAllocHost(g.context, &.{}, ref.shard_rows * 80, 4096, &c));
            ze.check(g.api.zeMemAllocHost(g.context, &.{}, ref.shard_rows * 10, 4096, &s)) catch |e| {
                _ = g.api.zeMemFree(g.context, c);
                return e;
            };
            p.hcodes[i] = @ptrCast(c.?);
            p.hscales[i] = @ptrCast(s.?);
            made += 1;
            const sh = p.shards[i];
            try readAll(sh.fd, p.hcodes[i][0 .. ref.shard_rows * 80], sh.woff);
            try readAll(sh.fd, p.hscales[i][0 .. ref.shard_rows * 10], sh.soff);
            _ = std.os.linux.fadvise(sh.fd, @intCast(sh.woff), @intCast(ref.shard_rows * 80), std.os.linux.POSIX_FADV.DONTNEED);
            _ = std.os.linux.fadvise(sh.fd, @intCast(sh.soff), @intCast(ref.shard_rows * 10), std.os.linux.POSIX_FADV.DONTNEED);
        }
        p.in_host = true;
        const after = memAvailable() catch 0;
        std.log.info("PLE: {d:.2} GiB copied into pinned host RAM in {d:.1} s; RAM available {d:.1} -> {d:.1} GiB", .{ @as(f64, @floatFromInt(bytes)) / gib(), secs(t0), @as(f64, @floatFromInt(before)) / gib(), @as(f64, @floatFromInt(after)) / gib() });
    }

    /// The 90-B rows of `ids` from the host copy into the plane at `host` (codes then scales, as a read gives them).
    fn copyRows(p: *const Ple, ids: []const [HEADS]usize, rows: usize, host: [*]u8) void {
        for (0..rows) |r| for (0..HEADS) |h| {
            const row = ids[r][h];
            const s = row / ref.shard_rows;
            const lr = row % ref.shard_rows;
            const at = (r * HEADS + h) * ROW_BYTES;
            @memcpy(host[at..][0..80], p.hcodes[s][lr * 80 ..][0..80]);
            @memcpy(host[at + 80 ..][0..10], p.hscales[s][lr * 10 ..][0..10]);
        };
    }

    fn initProbe(p: *Ple) void {
        for (p.shards) |sh| {
            var known = false;
            for (p.pmaps[0..p.npmaps]) |m| known = known or m.fd == sh.fd;
            if (known or p.npmaps == p.pmaps.len) continue;
            const end = std.c.lseek(sh.fd, 0, std.c.SEEK.END);
            if (end <= 0) continue;
            const len: usize = @intCast(end);
            const m = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, sh.fd, 0);
            if (@intFromPtr(m) == std.math.maxInt(usize)) continue;
            p.pmaps[p.npmaps] = .{ .fd = sh.fd, .base = @ptrCast(m), .len = len };
            p.npmaps += 1;
        }
        p.probe = p.npmaps > 0;
        std.log.info("PLE probe: {d} checkpoint files mapped for page-cache residency", .{p.npmaps});
    }

    /// Pages of [off, off + len) of `fd` not in the page cache now (mincore; 0 if the file is not mapped).
    fn missing(p: *const Ple, fd: std.posix.fd_t, off: u64, len: usize) u64 {
        for (p.pmaps[0..p.npmaps]) |m| {
            if (m.fd != fd) continue;
            const a = off & ~@as(u64, 4095);
            const n: usize = @intCast((off + len - 1) / 4096 - a / 4096 + 1);
            var vec: [4]u8 = @splat(0);
            if (std.c.mincore(@ptrCast(@alignCast(m.base + a)), n * 4096, &vec) != 0) return 0;
            var miss: u64 = 0;
            for (vec[0..n]) |v| miss += @intFromBool(v & 1 == 0);
            return miss;
        }
        return 0;
    }

    /// The probe's counts so far (rows, rows fully cached, pages missed, gather-call histogram).
    pub fn probeStats(p: *const Ple) struct { rows: u64, hit: u64, missed: u64, hist: [6]u64 } {
        return .{ .rows = p.probe_rows, .hit = p.probe_hit, .missed = p.probe_pages_missed, .hist = p.gather_hist };
    }

    /// The host half of a streamed block (TP4, and its recorded decode step): the rows' 16 table rows a
    /// row pread into the pinned plane. No device work; appendBlock copies the plane up.
    pub fn gatherHost(p: *Ple, ids: []const [HEADS]usize, rows: usize) !void {
        if (p.mode != .stream) return error.PleNotStreamed;
        if (p.probe) for (0..rows) |r| for (0..HEADS) |h| {
            const row = ids[r][h];
            const sh = p.shards[row / ref.shard_rows];
            const lr = row % ref.shard_rows;
            const m = p.missing(sh.fd, sh.woff + lr * 80, 80) + p.missing(sh.fd, sh.soff + lr * 10, 10);
            p.probe_rows += 1;
            p.probe_hit += @intFromBool(m == 0);
            p.probe_pages_missed += m;
        };
        const t0 = nowNs();
        const n = rows * HEADS;
        p.lookups += n;
        const host: [*]u8 = @ptrCast(p.hstage);
        if (p.in_host) {
            p.copyRows(ids, rows, host);
            p.noteGather(t0, rows);
            return;
        }
        // all 2 * n reads in flight at once through io_uring (one NVMe round trip, not 2n of them at
        // queue depth 1: 32 uncached 90-B rows were ~2.4 ms a decode step); preads if the ring is unavailable
        if (p.ring == null and !p.no_ring) {
            if (std.os.linux.IoUring.init(256, 0)) |rg| {
                p.ring = rg;
            } else |_| p.no_ring = true;
        }
        if (p.ring) |*rg| {
            var i: usize = 0;
            while (i < 2 * n) {
                const batch = @min(2 * n - i, 256);
                for (i..i + batch) |j| {
                    const e = j / 2;
                    const row = ids[e / HEADS][e % HEADS];
                    const sh = p.shards[row / ref.shard_rows];
                    const lr = row % ref.shard_rows;
                    const at = e * ROW_BYTES;
                    if (j % 2 == 0) {
                        _ = try rg.read(j, sh.fd, .{ .buffer = host[at..][0..80] }, sh.woff + lr * 80);
                    } else _ = try rg.read(j, sh.fd, .{ .buffer = host[at + 80 ..][0..10] }, sh.soff + lr * 10);
                }
                _ = try rg.submit_and_wait(@intCast(batch));
                var got: usize = 0;
                var cqes: [256]std.os.linux.io_uring_cqe = undefined;
                while (got < batch) {
                    const c = try rg.copy_cqes(cqes[0 .. batch - got], @intCast(batch - got));
                    for (cqes[0..c]) |cq| {
                        const j: usize = @intCast(cq.user_data);
                        const want: i32 = if (j % 2 == 0) 80 else 10;
                        if (cq.res != want) {
                            // a short or failed read: redo that one synchronously
                            const e = j / 2;
                            const row = ids[e / HEADS][e % HEADS];
                            const sh = p.shards[row / ref.shard_rows];
                            const lr = row % ref.shard_rows;
                            const at = e * ROW_BYTES;
                            if (j % 2 == 0) try preadExact(sh.fd, host[at..][0..80], sh.woff + lr * 80) else try preadExact(sh.fd, host[at + 80 ..][0..10], sh.soff + lr * 10);
                        }
                    }
                    got += c;
                }
                i += batch;
            }
        } else {
            for (0..rows) |r| {
                for (0..HEADS) |h| {
                    const row = ids[r][h];
                    const sh = p.shards[row / ref.shard_rows];
                    const lr = row % ref.shard_rows;
                    const at = (r * HEADS + h) * ROW_BYTES;
                    try preadExact(sh.fd, host[at..][0..80], sh.woff + lr * 80);
                    try preadExact(sh.fd, host[at + 80 ..][0..10], sh.soff + lr * 10);
                }
            }
        }
        p.noteGather(t0, rows);
    }

    fn noteGather(p: *Ple, t0: i64, rows: usize) void {
        const dt = nowNs() - t0;
        p.gather_ns += dt;
        p.gathers += 1;
        if (p.probe) {
            const ms = @as(f64, @floatFromInt(dt)) / 1e6;
            p.gather_hist[if (ms < 0.1) 0 else if (ms < 0.5) 1 else if (ms < 1) 2 else if (ms < 2) 3 else if (ms < 5) 4 else 5] += 1;
        }
        if (rows == 1) {
            p.gather1_ns += dt;
            p.gathers1 += 1;
        }
    }

    /// The device half on d0's current list, with no host sync (so it can be recorded): the pinned plane
    /// up, the block on h in place, then the 9-row window advanced by a copy (tail <- tail_next) instead
    /// of run's pointer swap, which keeps every pointer fixed. Same kernels, same bits.
    pub fn appendBlock(p: *Ple, rows: usize, h: *anyopaque) !void {
        const d = p.d0;
        const n = rows * HEADS;
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, p.stage, p.hstage, n * ROW_BYTES, null, 0, null));
        const nvals: u32 = @intCast(rows * WIDE);
        const nemb: u32 = @intCast(rows * D);
        const r32: i32 = @intCast(rows);
        try d.launch(p.k_embed, .{ .x = (nemb + 255) / 256 }, .{ p.stage, p.embed, r32, p.gscale });
        try dv.gemmBf16(d, p.embed, p.w_key, p.key_raw, rows, WIDE, D, 1, WIDE);
        try dv.gemmBf16(d, p.embed, p.w_val, p.value, rows, D, D, 1, D);
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ h, p.w_nq, p.query, ref.EPS });
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ p.key_raw, p.w_nk, p.key, ref.EPS });
        try d.launch(p.k_dot, .{ .x = @intCast(rows * S) }, .{ p.key, p.query, p.gate });
        try d.launch(p.k_gated, .{ .x = (nvals + 255) / 256 }, .{ p.gate, p.value, p.gated, r32 });
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ p.gated, p.w_nc, p.normed, ref.EPS });
        try d.launch(p.k_conv, .{ .x = @intCast(rows), .y = @intCast(WIDE / 256) }, .{ p.tail, p.normed, p.w_conv, p.gated, p.branch, h, r32 });
        try d.launch(p.k_tail, .{ .x = @intCast(NT), .y = @intCast(WIDE / 256) }, .{ p.tail, p.normed, p.tail_next, r32 });
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, p.tail, p.tail_next, NT * WIDE * 2, null, 0, null));
        p.last_h = h;
    }

    /// appendBlock for `rows` rows of different streams (a batched decode step): the rows' shared stages at
    /// once, then each row's conv and window advance on its own stream's window `tins[r]` (one row each,
    /// so each stream's bits are its one-row block's). Same kernels.
    /// `staged` (Q4_GRAPH_ANYSLOT): `tins` are the step's own row planes, each row's advanced window lands in
    /// staged.next and moves on through tab_copy to where staged.tab's entry r says (the window's next row plane, or
    /// its stream at the window's last row): the same bytes as the copy into tins[r], at addresses a replay refills.
    pub const Staged = struct { next: *anyopaque, tab: *anyopaque, k: ze.H };
    pub const TAIL_W4: usize = NT * WIDE * 2 / 16; // a window's 16-byte words (tab_copy's n)
    comptime {
        if (NT * WIDE * 2 % (16 * 256) != 0) @compileError("tab_copy's grid: whole work-groups a window");
    }

    pub fn appendBlockRows(p: *Ple, rows: usize, h: *anyopaque, tins: []const *anyopaque, staged: ?Staged) !void {
        const d = p.d0;
        const n = rows * HEADS;
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, p.stage, p.hstage, n * ROW_BYTES, null, 0, null));
        const nvals: u32 = @intCast(rows * WIDE);
        const nemb: u32 = @intCast(rows * D);
        const r32: i32 = @intCast(rows);
        try d.launch(p.k_embed, .{ .x = (nemb + 255) / 256 }, .{ p.stage, p.embed, r32, p.gscale });
        try dv.gemmBf16(d, p.embed, p.w_key, p.key_raw, rows, WIDE, D, 1, WIDE);
        try dv.gemmBf16(d, p.embed, p.w_val, p.value, rows, D, D, 1, D);
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ h, p.w_nq, p.query, ref.EPS });
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ p.key_raw, p.w_nk, p.key, ref.EPS });
        try d.launch(p.k_dot, .{ .x = @intCast(rows * S) }, .{ p.key, p.query, p.gate });
        try d.launch(p.k_gated, .{ .x = (nvals + 255) / 256 }, .{ p.gate, p.value, p.gated, r32 });
        try d.launch(p.k_norm, .{ .x = @intCast(rows * S) }, .{ p.gated, p.w_nc, p.normed, ref.EPS });
        for (0..rows) |r| {
            const o = r * WIDE * 2;
            try d.launch(p.k_conv, .{ .x = 1, .y = @intCast(WIDE / 256) }, .{ tins[r], dv.off(p.normed, o), p.w_conv, dv.off(p.gated, o), dv.off(p.branch, o), dv.off(h, o), @as(i32, 1) });
            if (staged) |st| {
                try d.launch(p.k_tail, .{ .x = @intCast(NT), .y = @intCast(WIDE / 256) }, .{ tins[r], dv.off(p.normed, o), st.next, @as(i32, 1) });
                try d.launch(st.k, .{ .x = @intCast(TAIL_W4 / 256), .y = 1 }, .{ dv.off(st.tab, r * 16), @as(i32, TAIL_W4) });
                continue;
            }
            try d.launch(p.k_tail, .{ .x = @intCast(NT), .y = @intCast(WIDE / 256) }, .{ tins[r], dv.off(p.normed, o), p.tail_next, @as(i32, 1) });
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, tins[r], p.tail_next, NT * WIDE * 2, null, 0, null));
        }
        p.last_h = h;
    }

    /// The live path: the window advances a step.
    pub fn run(p: *Ple, ids: []const [HEADS]usize, rows: usize, h: *anyopaque) !void {
        try p.launch(ids, rows, h, p.tail, p.tail_next);
        const t = p.tail;
        p.tail = p.tail_next;
        p.tail_next = t;
    }

    /// A one-off block on a given window (the gate drives this, so the live window is untouched).
    pub fn runFixture(p: *Ple, ids: []const [HEADS]usize, rows: usize, h: *anyopaque, tin: *anyopaque, tout: *anyopaque) !void {
        try p.launch(ids, rows, h, tin, tout);
    }

    pub fn capture(p: *Ple, rows: usize) !Cap {
        return .{
            .embed = try readU16(p.d0, p.embed, rows * D),
            .key_raw = try readU16(p.d0, p.key_raw, rows * WIDE),
            .key = try readU16(p.d0, p.key, rows * WIDE),
            .query = try readU16(p.d0, p.query, rows * WIDE),
            .value = try readU16(p.d0, p.value, rows * D),
            .gate = try readF32(p.d0, p.gate, rows * S),
            .gated = try readU16(p.d0, p.gated, rows * WIDE),
            .normed = try readU16(p.d0, p.normed, rows * WIDE),
            .branch = try readU16(p.d0, p.branch, rows * WIDE),
            .hout = try readU16(p.d0, p.houtSrc(), rows * WIDE),
            .stage = try gpa.dupe(u8, p.stage_host[0 .. rows * HEADS * ROW_BYTES]),
        };
    }

    /// A fresh sequence: the 9-row conv window starts at zero (the n-gram history lives with the caller).
    pub fn reset(p: *Ple) !void {
        try zero(p.d0, p.tail, NT * WIDE * 2);
        try zero(p.d0, p.tail_next, NT * WIDE * 2);
    }

    /// `hout` is the caller's h plane, which the block modified in place.
    pub fn houtSrc(p: *Ple) *anyopaque {
        return p.last_h;
    }

    pub fn freeCap(c: *Cap) void {
        for ([_][]u16{ c.embed, c.key_raw, c.key, c.query, c.value, c.gated, c.normed, c.branch, c.hout }) |s| gpa.free(s);
        gpa.free(c.gate);
        gpa.free(c.stage);
    }

    /// The clamped fp64 reference on the same rows, stage by stage. Returns the report; `ref.ok`
    /// is the verdict.
    pub fn check(p: *Ple, rows: usize, h_in: []const u16, tail_in: []const u16, c: *const Cap, label: []const u8) !ref.Report {
        var o = try ref.allocOut(gpa, rows);
        defer ref.freeOut(gpa, &o);
        const embed = try ref.dequantPlane(gpa, rows, c.stage);
        defer gpa.free(embed);
        const w: ref.Wts = .{
            .key = p.host_key,
            .val = p.host_val,
            .conv = p.host_conv,
            .nk = p.host_nk,
            .nq = p.host_nq,
            .nc = p.host_nc,
        };
        const dp: ref.DevPlanes = .{
            .embed = c.embed,
            .key_raw = c.key_raw,
            .key = c.key,
            .query = c.query,
            .value = c.value,
            .gate = c.gate,
            .gated = c.gated,
            .normed = c.normed,
            .branch = c.branch,
            .hout = c.hout,
        };
        {
            // the gather itself: the staging plane must hold exactly the bytes the host pread
            const dev = try readU8(p.d0, p.stage, rows * HEADS * ROW_BYTES);
            defer gpa.free(dev);
            var bad: usize = 0;
            for (dev, 0..) |b, i| {
                if (b != c.stage[i]) bad += 1;
            }
            std.debug.print("  stage: {d}/{d} bytes device-vs-host mismatched\n", .{ bad, dev.len });
        }
        const t0 = nowNs();
        const rep = try ref.runClamped(rows, w, h_in, embed, tail_in, dp, &o);
        ref.print(rep, label, rows, secs(t0));
        return rep;
    }
};

fn readU16(d: *dv.Dev, p: *anyopaque, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    try d.read(p, std.mem.sliceAsBytes(out));
    return out;
}

fn readU8(d: *dv.Dev, p: *anyopaque, n: usize) ![]u8 {
    const out = try gpa.alloc(u8, n);
    try d.read(p, out);
    return out;
}

fn readF32(d: *dv.Dev, p: *anyopaque, n: usize) ![]f32 {
    const out = try gpa.alloc(f32, n);
    try d.read(p, std.mem.sliceAsBytes(out));
    return out;
}

fn nowNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1_000_000_000 + ts.nsec;
}
fn secs(t0: i64) f64 {
    return @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
}
fn gib() f64 {
    return @as(f64, 1 << 30);
}

fn zero(d: *dv.Dev, p: *anyopaque, bytes: usize) !void {
    const z = try gpa.alloc(u8, bytes);
    defer gpa.free(z);
    @memset(z, 0);
    try d.copyIn(p, z);
}

/// `buf` filled from `fd` at `off`, in 8 MiB reads.
fn readAll(fd: std.posix.fd_t, buf: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const want = @min(buf.len - done, 8 << 20);
        try preadExact(fd, buf[done..][0..want], off + done);
        done += want;
    }
}

/// /proc/meminfo's MemAvailable, bytes.
fn memAvailable() !u64 {
    const fd = std.c.open("/proc/meminfo", .{});
    if (fd < 0) return error.NoMeminfo;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return error.NoMeminfo;
    var it = std.mem.splitScalar(u8, buf[0..@intCast(n)], '\n');
    while (it.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var f = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \tkB");
        return (std.fmt.parseInt(u64, f.next() orelse return error.BadMeminfo, 10) catch return error.BadMeminfo) * 1024;
    }
    return error.BadMeminfo;
}

fn preadExact(fd: std.posix.fd_t, buf: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(off + done));
        if (n <= 0) return error.PleShortRead;
        done += @intCast(n);
    }
}

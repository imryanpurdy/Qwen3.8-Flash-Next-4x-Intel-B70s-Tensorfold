//! Rung 4a: pack every routed expert of the 48-layer chain into the resident NVFP4 tile layout,
//! one cache file a rank, so the depth loop can hold all 24,576 expert matrices resident instead
//! of re-packing per forward.
//!
//! Placement mirrors the TP4 round: rank r owns experts [r*128, (r+1)*128) of every layer, so its
//! file is 48 layers x 128 experts x 3 matrices (gate|up|down) in the exact concatenation
//! `fn_expert_gemm` walks (blocks, base plane, absolute rows, absolute sidecar, per-(slot, N16)
//! weight_scale_2).
//!
//! Cache: /models/fn-s34-pack/r{r}.bin plus r{r}.idx, a dense array of `Rec` in (layer, mat) order.
//! Packing runs one task a (rank, layer, mat): 576 tasks over N threads, each writing its own part
//! file, then one deterministic concat pass that builds the index.
//!
//! Mode: Q4_MODE=pack [TF_PACK_THREADS=n] [TF_PACK_DIR=/models/fn-s34-pack] [TF_PACK_KEEP=1]
const std = @import("std");
const ck = @import("qwen4exp_ck.zig");
const csf = @import("csf");
const tile = @import("nvfp4_tile");

const gpa = std.heap.page_allocator;

pub const NL: usize = 48;
pub const NE: usize = 512;
pub const NLOC: usize = 128;
pub const RANKS: usize = 4;
pub const HID: usize = 2560;
pub const MOE: usize = 640;
pub const NMAT: usize = 3;

pub const Rec = extern struct {
    blocks_off: u64 = 0,
    bases_off: u64 = 0,
    absrows_off: u64 = 0,
    absbytes_off: u64 = 0,
    gsc_off: u64 = 0,
    blocks_len: u64 = 0,
    bases_len: u64 = 0,
    absrows_len: u64 = 0,
    absbytes_len: u64 = 0,
    gsc_len: u64 = 0,
};

fn matName(m: usize) []const u8 {
    return switch (m) {
        0 => "gate_proj",
        1 => "up_proj",
        else => "down_proj",
    };
}

fn dims(m: usize) struct { n: usize, k: usize } {
    return if (m == 2) .{ .n = HID, .k = MOE } else .{ .n = MOE, .k = HID };
}

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

fn envU(name: [*:0]const u8, dflt: usize) usize {
    const s = env(name) orelse return dflt;
    return std.fmt.parseInt(usize, s, 10) catch dflt;
}


// ---------------------------------------------------------------- raw POSIX io

fn zpath(buf: *[512]u8, path: []const u8) ![*:0]const u8 {
    if (path.len + 1 > buf.len) return error.PathTooLong;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return @ptrCast(buf);
}

fn openW(path: []const u8) !c_int {
    var buf: [512]u8 = undefined;
    const z = try zpath(&buf, path);
    const fd = std.c.open(z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.OpenFailed;
    return fd;
}

fn openR(path: []const u8) !c_int {
    var buf: [512]u8 = undefined;
    const z = try zpath(&buf, path);
    const fd = std.c.open(z, .{}, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    return fd;
}

fn pwriteAll(fd: c_int, bytes: []const u8, off: u64) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.pwrite(fd, bytes.ptr + done, bytes.len - done, @intCast(off + done));
        if (n <= 0) return error.WriteFailed;
        done += @intCast(n);
    }
}

fn preadAll(fd: c_int, bytes: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.pread(fd, bytes.ptr + done, bytes.len - done, @intCast(off + done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
}

const Timespec = extern struct { sec: i64, nsec: i64 };
extern "c" fn clock_gettime(clk: c_int, ts: *Timespec) c_int;

/// Monotonic nanoseconds (CLOCK_MONOTONIC = 1); std.time has no Timer in this Zig.
fn nowNs() i64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(1, &ts);
    return ts.sec * 1_000_000_000 + ts.nsec;
}

fn mkdirp(path: []const u8) void {
    var buf: [512]u8 = undefined;
    const z = zpath(&buf, path) catch return;
    _ = std.c.mkdir(z, 0o755);
}

fn unlink(path: []const u8) void {
    var buf: [512]u8 = undefined;
    const z = zpath(&buf, path) catch return;
    _ = std.c.unlink(z);
}

/// One expert matrix: the stored code plane, the decoded e4m3 scale plane, the global f32, and
/// the 272-B tile permutation of the two.
const Mat = struct {
    n: usize,
    k: usize,
    codes: []u8,
    scales: []u8,
    gscale: f32,
    blocks: []u8,
    bases: []u8,
    abs_rows: []u16,
    abs_bytes: []u8,

    fn deinit(m: *Mat) void {
        gpa.free(m.codes);
        gpa.free(m.scales);
        gpa.free(m.blocks);
        gpa.free(m.bases);
        gpa.free(m.abs_rows);
        gpa.free(m.abs_bytes);
    }
};

fn loadMat(c: *ck.Ck, layer: usize, e: usize, mat: []const u8, n: usize, k: usize) !Mat {
    var name: [192]u8 = undefined;
    const w = try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ layer, e, mat });
    const codes = try c.raw(w);
    var nb: [224]u8 = undefined;
    const fname = try std.fmt.bufPrint(&nb, "{s}_scale.nvfp4_csf_fixed", .{w});
    const fixed = try c.raw(fname);
    const ename = try std.fmt.bufPrint(&nb, "{s}_scale.nvfp4_csf_exceptions", .{w});
    const exc = try c.raw(ename);
    const gname = try std.fmt.bufPrint(&nb, "{s}_scale_2", .{w});
    const g = try c.f32s(gname);
    defer gpa.free(fixed);
    defer gpa.free(exc);
    defer gpa.free(g);
    if (codes.len != n * (k / 2) or g.len != 1) return error.BadShape;
    const plane = csf.Plane.init(n, k / 16, fixed, exc) catch return error.BadCsf;
    const scales = try gpa.alloc(u8, n * (k / 16));
    errdefer gpa.free(scales);
    try plane.decode(scales, 0, n, 0, k / 16);
    const tiles = try tile.pack(gpa, scales, codes, n, k);
    return .{
        .n = n,
        .k = k,
        .codes = codes,
        .scales = scales,
        .gscale = g[0],
        .blocks = tiles.blocks,
        .bases = tiles.bases,
        .abs_rows = tiles.absolute_rows,
        .abs_bytes = tiles.absolute_bytes,
    };
}

/// One (rank, layer, mat) task: 128 experts concatenated in slot order. The absolute sidecar's
/// per-expert row ordinals are rebased onto the concatenated plane, exactly as the TP4 round's
/// packMat does, so `absolute_rows[slot*n + row]` indexes the rank-wide sidecar.
fn packTask(c: *ck.Ck, rank: usize, layer: usize, m: usize, path: []const u8) !u64 {
    const dm = dims(m);
    const n = dm.n;
    const k = dm.k;
    const nblk = n / 16;
    var blocks: std.ArrayList(u8) = .empty;
    defer blocks.deinit(gpa);
    var bases: std.ArrayList(u8) = .empty;
    defer bases.deinit(gpa);
    var absr: std.ArrayList(u16) = .empty;
    defer absr.deinit(gpa);
    var absb: std.ArrayList(u8) = .empty;
    defer absb.deinit(gpa);
    const gsc = try gpa.alloc(f32, NLOC * nblk);
    defer gpa.free(gsc);

    var ord_off: u32 = 0;
    for (0..NLOC) |i| {
        const e = rank * NLOC + i;
        var mm = try loadMat(c, layer, e, matName(m), n, k);
        defer mm.deinit();
        try blocks.appendSlice(gpa, mm.blocks);
        try bases.appendSlice(gpa, mm.bases);
        for (mm.abs_rows) |o| try absr.append(gpa, if (o == tile.no_absolute) o else @intCast(o + ord_off));
        try absb.appendSlice(gpa, mm.abs_bytes);
        ord_off += @intCast(mm.abs_bytes.len / (k / 16));
        for (0..nblk) |cb| gsc[i * nblk + cb] = mm.gscale;
    }

    const fd = try openW(path);
    defer _ = std.c.close(fd);
    const hdr = [7]u64{
        n, k,
        blocks.items.len, bases.items.len, absr.items.len * 2, absb.items.len, gsc.len * 4,
    };
    var off: u64 = 0;
    try pwriteAll(fd, std.mem.sliceAsBytes(&hdr), off);
    off += hdr.len * 8;
    try pwriteAll(fd, blocks.items, off);
    off += blocks.items.len;
    try pwriteAll(fd, bases.items, off);
    off += bases.items.len;
    try pwriteAll(fd, std.mem.sliceAsBytes(absr.items), off);
    off += absr.items.len * 2;
    try pwriteAll(fd, absb.items, off);
    off += absb.items.len;
    try pwriteAll(fd, std.mem.sliceAsBytes(gsc), off);
    off += gsc.len * 4;
    return off;
}

const Task = struct {
    c: *ck.Ck,
    dir: []const u8,
    next: *std.atomic.Value(usize),
    ok: *std.atomic.Value(usize),
    err: *std.atomic.Value(usize),
    bytes: *std.atomic.Value(u64),
};

fn worker(t: *Task) void {
    while (true) {
        const idx = t.next.fetchAdd(1, .monotonic);
        if (idx >= RANKS * NL * NMAT) return;
        const rank = idx / (NL * NMAT);
        const rest = idx % (NL * NMAT);
        const layer = rest / NMAT;
        const m = rest % NMAT;
        var pbuf: [512]u8 = undefined;
        const path = std.fmt.bufPrint(&pbuf, "{s}/part_{d}_{d}_{d}.bin", .{ t.dir, rank, layer, m }) catch {
            _ = t.err.fetchAdd(1, .monotonic);
            continue;
        };
        const wrote = packTask(t.c, rank, layer, m, path) catch |e| {
            std.debug.print("pack: FAIL r{d} l{d} m{d}: {s}\n", .{ rank, layer, m, @errorName(e) });
            _ = t.err.fetchAdd(1, .monotonic);
            continue;
        };
        _ = t.bytes.fetchAdd(wrote, .monotonic);
        const done = t.ok.fetchAdd(1, .monotonic) + 1;
        if (done % 32 == 0) std.debug.print("pack: {d}/{d} tasks, {d:.2} GiB written\n", .{ done, RANKS * NL * NMAT, @as(f64, @floatFromInt(t.bytes.load(.monotonic))) / (1 << 30) });
    }
}

fn concatRank(dir: []const u8, rank: usize, keep: bool) !void {
    var fbuf: [512]u8 = undefined;
    const out = try std.fmt.bufPrint(&fbuf, "{s}/r{d}.bin", .{ dir, rank });
    const fd = openW(out) catch |e| {
        std.debug.print("pack: concat open {s} failed: {s}\n", .{ out, @errorName(e) });
        return e;
    };
    defer _ = std.c.close(fd);
    var recs: [NL * NMAT]Rec = undefined;
    var off: u64 = 0;
    for (0..NL) |layer| {
        for (0..NMAT) |m| {
            var pbuf: [512]u8 = undefined;
            const part = try std.fmt.bufPrint(&pbuf, "{s}/part_{d}_{d}_{d}.bin", .{ dir, rank, layer, m });
            const pf = openR(part) catch |e| {
                std.debug.print("pack: part open {s} failed: {s}\n", .{ part, @errorName(e) });
                return e;
            };
            defer _ = std.c.close(pf);
            var hdr: [7]u64 = undefined;
            try preadAll(pf, std.mem.sliceAsBytes(&hdr), 0);
            const total = hdr[2] + hdr[3] + hdr[4] + hdr[5] + hdr[6];
            const buf = try gpa.alloc(u8, @intCast(total));
            defer gpa.free(buf);
            try preadAll(pf, buf, 56);
            try pwriteAll(fd, buf, off);
            const r: Rec = .{
                .blocks_off = off,
                .blocks_len = hdr[2],
                .bases_off = off + hdr[2],
                .bases_len = hdr[3],
                .absrows_off = off + hdr[2] + hdr[3],
                .absrows_len = hdr[4],
                .absbytes_off = off + hdr[2] + hdr[3] + hdr[4],
                .absbytes_len = hdr[5],
                .gsc_off = off + hdr[2] + hdr[3] + hdr[4] + hdr[5],
                .gsc_len = hdr[6],
            };
            recs[layer * NMAT + m] = r;
            off += total;
            if (!keep) unlink(part);
        }
    }
    var ibuf: [512]u8 = undefined;
    const ip = try std.fmt.bufPrint(&ibuf, "{s}/r{d}.idx", .{ dir, rank });
    const fi = try openW(ip);
    defer _ = std.c.close(fi);
    try pwriteAll(fi, std.mem.sliceAsBytes(&recs), 0);
    std.debug.print("pack: rank {d} -> {s} ({d:.3} GiB), index {s}\n", .{ rank, out, @as(f64, @floatFromInt(off)) / (1 << 30), ip });
}

pub fn run() !void {
    const nthreads = envU("TF_PACK_THREADS", @min(16, std.Thread.getCpuCount() catch 8));
    const dir = env("TF_PACK_DIR") orelse "/models/fn-s34-pack";
    const keep = env("TF_PACK_KEEP") != null;
    mkdirp(dir);
    std.debug.print("pack: {d} layers x {d} experts x {d} matrices over {d} ranks = {d} matrices, {d} threads -> {s}\n", .{
        NL, NE, NMAT, RANKS, NL * NE * NMAT, nthreads, dir,
    });
    var c = try ck.Ck.open(gpa, "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    defer c.deinit();

    const concat_only = env("TF_PACK_CONCAT_ONLY") != null;
    var next = std.atomic.Value(usize).init(0);
    var ok = std.atomic.Value(usize).init(0);
    var errs = std.atomic.Value(usize).init(0);
    var bytes = std.atomic.Value(u64).init(0);
    var t: Task = .{ .c = &c, .dir = dir, .next = &next, .ok = &ok, .err = &errs, .bytes = &bytes };
    const t0 = nowNs();
    if (!concat_only) {
        const threads = try gpa.alloc(std.Thread, nthreads);
        defer gpa.free(threads);
        for (threads) |*th| th.* = try std.Thread.spawn(.{}, worker, .{&t});
        for (threads) |th| th.join();
    }
    const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
    std.debug.print("pack: {d} tasks ok, {d} failed, {d:.3} GiB in {d:.1} s ({d:.2} GiB/min)\n", .{
        ok.load(.monotonic), errs.load(.monotonic), @as(f64, @floatFromInt(bytes.load(.monotonic))) / (1 << 30), dt, @as(f64, @floatFromInt(bytes.load(.monotonic))) / (1 << 30) / dt * 60.0,
    });
    if (errs.load(.monotonic) != 0) return error.PackFailed;
    for (0..RANKS) |r| try concatRank(dir, r, keep);
    std.debug.print("pack: done\n", .{});
}
//! Flash-Next NVFP4 expert decode v0 on XPU: rung 3 (FP64 group means on real prompt activations)
//! and the per-layer throughput receipt against the 583 GB/s roof.
//!
//! Weights: the S0 packer (`nvfp4_tile.fromCsf`) permutes the checkpoint's CSF streams into the
//! 272-B (N16, k32) blocks. The FP64 reference reads the checkpoint's own decoded scale plane and
//! code bytes, so the packer is checked end to end as well.
//!
//! Activations: `TF_FN_ACTS` (written by tools/fn-moe-s1/make_acts.py) holds real prompt tokens'
//! embeddings pushed through each layer's own pre-MoE norm weight.
//!
//! Usage: TF_FN_MODE=probe|rung3|bench|all TF_FN_ACTS=acts.bin TF_FN_DEV=0xe223 TF_FN_TP=4 tf-xpu-fn-expert-test

const std = @import("std");
const ze = @import("ze");
const csf = @import("csf");
const tile = @import("nvfp4_tile");
const st = @import("safetensors");
const kb = @import("fn_moe_kernels");

const gpa = std.heap.c_allocator;

const roof_gbs: f64 = 583.0;
const wg_lanes: u32 = 128;
const sgw: u32 = 8;

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

// ---------------------------------------------------------------- device

const Dev = struct {
    g: ze.Gpu,
    list: ze.H,
    staging: []u8 = &.{},
    allocated: usize = 0,

    fn init(device_id: u32) !Dev {
        const g = ze.Gpu.open(device_id) catch |e| {
            std.debug.print("skipped: no Level Zero device 0x{x} ({s})\n", .{ device_id, @errorName(e) });
            return error.NoDevice;
        };
        var d: Dev = .{ .g = g, .list = undefined };
        d.list = try d.g.immediate(0, 0);
        return d;
    }

    fn deinit(d: *Dev) void {
        d.sync() catch {};
        d.g.close();
    }

    fn kernel(d: *Dev, bin: []const u8, name: [*:0]const u8) !ze.H {
        return d.kernelLanes(bin, name, wg_lanes);
    }

    fn kernelLanes(d: *Dev, bin: []const u8, name: [*:0]const u8, lanes: u32) !ze.H {
        const m = try d.g.module(bin);
        const k = try d.g.kernel(m, name);
        try ze.check(d.g.api.zeKernelSetGroupSize(k, lanes, 1, 1));
        return k;
    }

    fn alloc(d: *Dev, bytes: usize) !*anyopaque {
        d.allocated += @max(bytes, 64);
        return d.g.deviceAlloc(@max(bytes, 64));
    }

    fn upload(d: *Dev, bytes: []const u8) !*anyopaque {
        const p = try d.alloc(bytes.len);
        try d.copyIn(p, bytes);
        return p;
    }

    fn copyIn(d: *Dev, dst: *anyopaque, bytes: []const u8) !void {
        if (d.staging.len == 0) d.staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(64 << 20)))[0 .. 64 << 20];
        var done: usize = 0;
        while (done < bytes.len) {
            const n = @min(d.staging.len, bytes.len - done);
            @memcpy(d.staging[0..n], bytes[done .. done + n]);
            const off: [*]u8 = @ptrCast(dst);
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, off + done, d.staging.ptr, n, null, 0, null));
            try d.sync();
            done += n;
        }
    }

    fn readBack(d: *Dev, src: *anyopaque, out: []u8) !void {
        const host = @as([*]u8, @ptrCast(try d.g.hostAlloc(out.len)))[0..out.len];
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, host.ptr, src, out.len, null, 0, null));
        try d.sync();
        @memcpy(out, host);
    }

    fn launch(d: *Dev, k: ze.H, grid: ze.GroupCount, args: anytype, ev: ze.H) !void {
        inline for (args, 0..) |a, i| try d.g.arg(k, i, a);
        try ze.check(d.g.api.zeCommandListAppendLaunchKernel(d.list, k, &grid, ev, 0, null));
    }

    fn sync(d: *Dev) !void {
        try ze.check(d.g.api.zeCommandListHostSynchronize(d.list, std.math.maxInt(u64)));
    }
};

// ---------------------------------------------------------------- checkpoint

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, off: i64, whence: c_int) i64;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;

fn mapFile(path: [:0]const u8) ![]const u8 {
    const fd = open(path.ptr, 0);
    if (fd < 0) return error.FileNotFound;
    defer _ = close(fd);
    const end = lseek(fd, 0, 2);
    if (end <= 0) return error.BadFile;
    const size: usize = @intCast(end);
    const base = mmap(null, size, 1, 2, fd, 0) orelse return error.MmapFailed;
    if (@intFromPtr(base) == std.math.maxInt(usize)) return error.MmapFailed;
    return @as([*]const u8, @ptrCast(base))[0..size];
}

const Checkpoint = struct {
    tensors: std.ArrayList(st.Tensor) = .empty,
    maps: std.ArrayList([]const u8) = .empty,
    headers: std.ArrayList(std.heap.ArenaAllocator) = .empty,

    fn addShard(c: *Checkpoint, path: [:0]const u8) !void {
        const fd = open(path.ptr, 0);
        if (fd < 0) return error.FileNotFound;
        defer _ = close(fd);
        const end = lseek(fd, 0, 2);
        if (end < 8) return error.BadSafetensors;
        const size: usize = @intCast(end);
        const base = mmap(null, size, 1, 2, fd, 0) orelse return error.MmapFailed;
        if (@intFromPtr(base) == std.math.maxInt(usize)) return error.MmapFailed;
        const bytes = @as([*]const u8, @ptrCast(base))[0..size];
        try c.headers.append(gpa, try st.parse(gpa, bytes, &c.tensors));
        try c.maps.append(gpa, bytes);
    }

    fn deinit(c: *Checkpoint) void {
        for (c.headers.items) |*h| h.deinit();
        for (c.maps.items) |m| _ = munmap(@ptrCast(@constCast(m.ptr)), m.len);
        c.tensors.deinit(gpa);
        c.maps.deinit(gpa);
        c.headers.deinit(gpa);
    }

    fn get(c: *const Checkpoint, name: []const u8) !st.Tensor {
        for (c.tensors.items) |t| if (std.mem.eql(u8, t.name, name)) return t;
        std.debug.print("missing tensor: {s}\n", .{name});
        return error.MissingTensor;
    }
};

// ---------------------------------------------------------------- fp4 / fp8 tables

const e2m1 = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

fn codeValue(c: u8) f64 {
    const v = e2m1[c & 7];
    return if (c & 8 != 0) -v else v;
}

fn e4m3(b: u8) f64 {
    const s: f64 = if (b & 0x80 != 0) -1 else 1;
    const e = (b >> 3) & 15;
    const m: f64 = @floatFromInt(b & 7);
    if (e == 0) return s * (m / 8.0) * std.math.pow(f64, 2, -6);
    return s * (1.0 + m / 8.0) * std.math.pow(f64, 2, @as(f64, @floatFromInt(@as(i32, e) - 7)));
}

fn lutBuild() [256]f32 {
    var t: [256]f32 = undefined;
    for (0..256) |i| t[i] = @floatCast(e4m3(@intCast(i)));
    return t;
}

/// bf16 bits as f64 (the checkpoint's gate weights).
fn bf16v(v: u16) f64 {
    return @as(f64, @bitCast(@as(u64, v) << 48));
}

/// fp16 bits as f64 (the activations the kernel consumes).
fn f16v(v: u16) f64 {
    return @floatCast(@as(f16, @bitCast(v)));
}

// ---------------------------------------------------------------- one expert's matrix slice

const Mat = struct {
    n: usize,
    k: usize,
    codes: []const u8,
    scales: []u8,
    gscale: f32,
    tiles: tile.Tiles,

    fn deinit(m: *Mat) void {
        m.tiles.deinit(gpa);
        gpa.free(m.scales);
    }
};

/// A TP4 column slice (row0 .. row0+n) of one expert matrix, K full.
fn loadMat(ck: *const Checkpoint, layer: u32, expert: u32, mat: []const u8, row0: usize, n: usize, k: usize) !Mat {
    var name: [160]u8 = undefined;
    const w = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ layer, expert, mat }));
    const fix = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale.nvfp4_csf_fixed", .{ layer, expert, mat }));
    const exc = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale.nvfp4_csf_exceptions", .{ layer, expert, mat }));
    const sc2 = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ layer, expert, mat }));
    const full_rows: usize = @intCast(w.shape[0]);
    const cols = k / 16;
    const stride = 16 + 8 * cols;
    if (row0 + n > full_rows) return error.BadSlice;
    const codes = w.bytes[row0 * (k / 2) ..][0 .. n * (k / 2)];
    const fixed = fix.bytes[(row0 / 16) * stride ..][0 .. (n / 16) * stride];
    var kept: std.ArrayList(u8) = .empty;
    defer kept.deinit(gpa);
    var i: usize = 0;
    while (i + 4 <= exc.bytes.len) : (i += 4) {
        const v = std.mem.readInt(u32, exc.bytes[i..][0..4], .little);
        const pos = v & 0xffffff;
        const row = pos / cols;
        if (row < row0 or row >= row0 + n) continue;
        const local = @as(u32, @intCast((row - row0) * cols + pos % cols)) | ((v >> 24) << 24);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, local, .little);
        try kept.appendSlice(gpa, &b);
    }
    const plane = try csf.Plane.init(n, cols, fixed, kept.items);
    const scales = try gpa.alloc(u8, n * cols);
    try plane.decode(scales, 0, n, 0, cols);
    const tiles = try tile.pack(gpa, scales, codes, n, k);
    return .{ .n = n, .k = k, .codes = codes, .scales = scales,
        .gscale = std.mem.bytesToValue(f32, sc2.bytes[0..4]), .tiles = tiles };
}

// ---------------------------------------------------------------- activations

const Acts = struct {
    rows: usize,
    dim: usize,
    layers: []u32,
    data: [][]f16,

    fn deinit(a: *Acts) void {
        for (a.data) |d| gpa.free(d);
        gpa.free(a.data);
        gpa.free(a.layers);
    }
};

fn loadActs(path: []const u8) !Acts {
    var nbuf: [512]u8 = undefined;
    const f = try mapFile(try std.fmt.bufPrintSentinel(&nbuf, "{s}", .{path}, 0));
    if (f.len < 8 or !std.mem.eql(u8, f[0..4], "FNA1")) return error.BadActs;
    const nlayers = std.mem.readInt(u32, f[4..8], .little);
    var off: usize = 8;
    const layers = try gpa.alloc(u32, nlayers);
    const data = try gpa.alloc([]f16, nlayers);
    var rows: usize = 0;
    var dim: usize = 0;
    for (0..nlayers) |i| {
        const l = std.mem.readInt(u32, f[off..][0..4], .little);
        const r = std.mem.readInt(u32, f[off + 4 ..][0..4], .little);
        const d = std.mem.readInt(u32, f[off + 8 ..][0..4], .little);
        off += 12;
        rows = r;
        dim = d;
        const v = try gpa.alloc(f16, @as(usize, r) * d);
        @memcpy(std.mem.sliceAsBytes(v), f[off..][0 .. @as(usize, r) * d * 2]);
        off += @as(usize, r) * d * 2;
        layers[i] = l;
        data[i] = v;
    }
    return .{ .rows = rows, .dim = dim, .layers = layers, .data = data };
}

// ---------------------------------------------------------------- the decode round

const Item = struct { e: u32, first: u32, cnt: u32 };

const Round = struct {
    items: std.ArrayList(Item) = .empty,
    members: std.ArrayList(u32) = .empty,

    fn deinit(r: *Round) void {
        r.items.deinit(gpa);
        r.members.deinit(gpa);
    }
};

/// Top-10 of 512 by the layer's real router gate over the prompt rows, grouped per expert.
fn routeRound(ck: *const Checkpoint, layer: u32, x: []const f16, rows: usize, dim: usize) !Round {
    var name: [128]u8 = undefined;
    const gt = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.gate.weight", .{layer}));
    const ne: usize = @intCast(gt.shape[0]);
    const k: usize = @intCast(gt.shape[1]);
    const gw = std.mem.bytesAsSlice(u16, gt.bytes[0 .. ne * k * 2]);

    const picks = try gpa.alloc(u32, rows * 10);
    defer gpa.free(picks);
    const logits = try gpa.alloc(f64, ne);
    defer gpa.free(logits);
    for (0..rows) |row| {
        @memset(logits, 0);
        for (0..k) |j| {
            const xv = f16v(@bitCast(x[row * dim + j]));
            if (xv == 0) continue;
            for (0..ne) |e| logits[e] += xv * bf16v(gw[e * k + j]);
        }
        var best: [10]f64 = undefined;
        for (&best) |*b| b.* = -std.math.inf(f64);
        var besti: [10]u32 = @splat(0);
        for (0..ne) |e| {
            var slot: usize = 10;
            for (0..10) |i| {
                if (logits[e] > best[i]) {
                    slot = i;
                    break;
                }
            }
            if (slot < 10) {
                var j: usize = 9;
                while (j > slot) : (j -= 1) {
                    best[j] = best[j - 1];
                    besti[j] = besti[j - 1];
                }
                best[slot] = logits[e];
                besti[slot] = @intCast(e);
            }
        }
        for (0..10) |i| picks[row * 10 + i] = besti[i];
    }

    const hist = try gpa.alloc(u32, ne);
    defer gpa.free(hist);
    @memset(hist, 0);
    for (picks) |e| hist[e] += 1;

    var r: Round = .{};
    const slot_of = try gpa.alloc(u32, ne);
    defer gpa.free(slot_of);
    @memset(slot_of, 0xffffffff);
    var first: u32 = 0;
    for (picks) |e| {
        if (slot_of[e] != 0xffffffff) continue;
        slot_of[e] = @intCast(r.items.items.len);
        try r.items.append(gpa, .{ .e = e, .first = first, .cnt = hist[e] });
        first += hist[e];
    }
    const members = try gpa.alloc(u32, rows * 10);
    defer gpa.free(members);
    const cursor = try gpa.alloc(u32, r.items.items.len);
    defer gpa.free(cursor);
    for (r.items.items, 0..) |it, i| cursor[i] = it.first;
    for (0..rows) |row| for (0..10) |i| {
        const e = picks[row * 10 + i];
        members[cursor[slot_of[e]]] = @intCast(row);
        cursor[slot_of[e]] += 1;
    };
    try r.members.appendSlice(gpa, members);
    return r;
}

// ---------------------------------------------------------------- fp64 reference

fn refGemm(m: *const Mat, x: []const f16, dim: usize, rows: []const u32, out: []f64) void {
    const cols = m.k / 16;
    for (rows, 0..) |row, mi| {
        for (0..m.n) |nn| {
            var acc: f64 = 0;
            const base = m.codes[nn * (m.k / 2) ..][0 .. m.k / 2];
            for (0..m.k) |kk| {
                const byte = base[kk / 2];
                const c: u8 = if (kk % 2 == 0) byte & 15 else byte >> 4;
                const w = codeValue(c) * e4m3(m.scales[nn * cols + kk / 16]) * @as(f64, m.gscale);
                acc += f16v(@bitCast(x[row * dim + kk])) * w;
            }
            out[mi * m.n + nn] = acc;
        }
    }
}

const Err = struct { worst_col: f64, max_abs: f64, rms: f64, rel_l2: f64 };

fn compare(out: []const f32, ref: []const f64, n: usize, rows: usize) Err {
    var sq: f64 = 0;
    var d2: f64 = 0;
    var max_abs: f64 = 0;
    for (0..rows * n) |i| {
        const r = ref[i];
        const e = @as(f64, out[i]) - r;
        sq += r * r;
        d2 += e * e;
        max_abs = @max(max_abs, @abs(e));
    }
    const rms = @sqrt(sq / @as(f64, @floatFromInt(rows * n)));
    var worst: f64 = 0;
    for (0..n) |c| {
        var col: f64 = 0;
        for (0..rows) |r| col = @max(col, @abs(@as(f64, out[r * n + c]) - ref[r * n + c]));
        worst = @max(worst, col);
    }
    return .{ .worst_col = worst / rms, .max_abs = max_abs, .rms = rms, .rel_l2 = @sqrt(d2 / sq) };
}


// ---------------------------------------------------------------- tile decode mirror

/// The weight the kernel decodes for output row `nn`, input `kk`, straight from the packed tile.
fn tileWeight(m: *const Mat, nn: usize, kk: usize) f64 {
    const cb = nn / 16;
    const lane = nn % 16;
    const groups = m.k / 32;
    const g = kk / 32;
    const blk = m.tiles.blocks[(cb * groups + g) * 272 ..][0..272];
    const byte = blk[lane * 16 + (kk % 32) / 2];
    const code: u8 = if (kk % 2 == 0) byte & 15 else byte >> 4;
    const base = m.tiles.bases[nn];
    var sb: u8 = undefined;
    if (base == 0xff) {
        sb = m.tiles.absolute_bytes[@as(usize, m.tiles.absolute_rows[nn]) * (m.k / 16) + kk / 16];
    } else {
        const nib = blk[256 + lane];
        sb = base + (if ((kk % 32) < 16) nib & 15 else nib >> 4);
    }
    return codeValue(code) * e4m3(sb) * @as(f64, m.gscale);
}


fn dumpDecode(d: *Dev, ck: *const Checkpoint, dlut: *anyopaque, layer: u32, e: u32) !void {
    std.debug.print("dump: creating kernel\n", .{});
    const kd = try d.kernel(&kb.expert8, "fn_decode_dump");
    std.debug.print("dump: kernel ok\n", .{});
    for (mats) |spec| {
        var m = try loadMat(ck, layer, e, spec.name, 0, spec.n, spec.k);
        defer m.deinit();
        const s = try uploadSlice(d, &m);
        std.debug.print("dump: slice uploaded {s} {d}x{d}\n", .{ spec.name, m.n, m.k });
        const dout = try d.alloc(m.n * m.k * 4);
        std.debug.print("dump: out alloc ok\n", .{});
        const wgs: u32 = @intCast((m.n / 16 + sgw - 1) / sgw);
        try d.launch(kd, .{ .x = wgs }, .{
            s.w, s.bases, s.abs_rows, s.abs_bytes, dlut, dout,
            @as(u32, @intCast(m.n)), @as(u32, @intCast(m.k)), @as(u32, @intCast(m.k / 32)), e,
        }, null);
        std.debug.print("dump: launched {d} groups\n", .{wgs});
        try d.sync();
        std.debug.print("dump: synced\n", .{});
        const out = try gpa.alloc(f32, m.n * m.k);
        defer gpa.free(out);
        try d.readBack(dout, std.mem.sliceAsBytes(out));
        var bad: usize = 0;
        var shown: usize = 0;
        for (0..m.n) |nn| {
            for (0..m.k) |kk| {
                const g = out[nn * m.k + kk];
                const h = tileWeight(&m, nn, kk);
                if (@abs(@as(f64, g) - h) > 1e-9 * @max(1.0, @abs(h))) {
                    if (shown < 5) {
                        std.debug.print("  {s} nn={d} kk={d}: gpu {d:.7} host {d:.7}\n", .{ spec.name, nn, kk, g, h });
                        shown += 1;
                    }
                    bad += 1;
                }
            }
        }
        std.debug.print("dump {s}: {d} of {d} weights differ\n", .{ spec.name, bad, m.n * m.k });
    }
}

fn mirror(ck: *const Checkpoint, layer: u32, e: u32) !void {
    for (mats) |spec| {
        var m = try loadMat(ck, layer, e, spec.name, 0, spec.n, spec.k);
        defer m.deinit();
        var bad: usize = 0;
        var first: usize = 0;
        var first_nn: usize = 0;
        var first_kk: usize = 0;
        var shown: usize = 0;
        for (0..m.n) |nn| {
            for (0..m.k) |kk| {
                const a = tileWeight(&m, nn, kk);
                const b = codeValue(if (kk % 2 == 0) m.codes[nn * (m.k / 2) + kk / 2] & 15 else m.codes[nn * (m.k / 2) + kk / 2] >> 4) *
                    e4m3(m.scales[nn * (m.k / 16) + kk / 16]) * @as(f64, m.gscale);
                if (@abs(a - b) > 1e-9) {
                    if (shown < 6) {
                        std.debug.print("  {s} nn={d} kk={d}: tile {d:.6} raw {d:.6}\n", .{ spec.name, nn, kk, a, b });
                        shown += 1;
                    }
                    bad += 1;
                    if (bad == 1) {
                        first = 1;
                        first_nn = nn;
                        first_kk = kk;
                    }
                }
            }
        }
        std.debug.print("mirror {s}: {d} of {d} weights differ (first {d},{d}: {d})\n", .{ spec.name, bad, m.n * m.k, first_nn, first_kk, first });
    }
}

// ---------------------------------------------------------------- device slices and launches

const Slice = struct {
    w: *anyopaque,
    bases: *anyopaque,
    abs_rows: *anyopaque,
    abs_bytes: *anyopaque,
    n: usize,
    k: usize,
    gscale: f32,
    bytes: u64,
};

fn uploadSlice(d: *Dev, m: *const Mat) !Slice {
    const zero: [1]u8 = .{0};
    return .{
        .w = try d.upload(m.tiles.blocks),
        .bases = try d.upload(m.tiles.bases),
        .abs_rows = try d.upload(std.mem.sliceAsBytes(m.tiles.absolute_rows)),
        .abs_bytes = if (m.tiles.absolute_bytes.len > 0) try d.upload(m.tiles.absolute_bytes) else try d.upload(&zero),
        .n = m.n,
        .k = m.k,
        .gscale = m.gscale,
        .bytes = m.tiles.packedBytes() + m.tiles.absolute_bytes.len,
    };
}

fn launchGemm(d: *Dev, k: ze.H, s: *const Slice, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, out_base: *anyopaque, out: *anyopaque, dlut: *anyopaque, item_count: u32,
    gsc: ?*anyopaque, ev: ze.H) !void {
    return launchGemmS(d, k, s, xdev, x_stride, members, items, out_base, out, dlut, item_count, sgw, gsc, ev);
}

fn launchGemmS(d: *Dev, k: ze.H, s: *const Slice, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, out_base: *anyopaque, out: *anyopaque, dlut: *anyopaque, item_count: u32, sgw_: u32,
    gsc: ?*anyopaque, ev: ze.H) !void {
    const wgs: u32 = @intCast((s.n / 16 + sgw_ - 1) / sgw_);
    try d.launch(k, .{ .x = item_count * wgs }, .{
        xdev, x_stride, members, items, out_base,
        s.w, s.bases, s.abs_rows, s.abs_bytes, dlut, out,
        @as(u32, @intCast(s.n)), @as(u32, @intCast(s.k)), @as(u32, @intCast(s.k / 32)),
        wgs, s.gscale, gsc, item_count,
    }, ev);
}

fn launchQdot(d: *Dev, k: ze.H, s: *const Slice, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, out_base: *anyopaque, out: *anyopaque, dlut: *anyopaque, item_count: u32,
    rows_y: u32, gsc: ?*anyopaque, ev: ze.H) !void {
    const wgs: u32 = @intCast((s.n / 16 + sgw - 1) / sgw);
    try d.launch(k, .{ .x = wgs, .y = rows_y, .z = item_count }, .{
        xdev, x_stride, members, items, out_base,
        s.w, s.bases, s.abs_rows, s.abs_bytes, dlut, out,
        @as(u32, @intCast(s.n)), @as(u32, @intCast(s.k)), @as(u32, @intCast(s.k / 32)),
        wgs, s.gscale, gsc, item_count,
    }, ev);
}

const Spec = struct { name: []const u8, n: usize, k: usize };

/// The checkpoint's routed-expert matrices (TP1 shapes): gate|up [640, 2560], down [2560, 640].
const mats = [_]Spec{
    .{ .name = "gate_proj", .n = 640, .k = 2560 },
    .{ .name = "up_proj", .n = 640, .k = 2560 },
    .{ .name = "down_proj", .n = 2560, .k = 640 },
};

/// TP4 hands each card n/4 rows of every matrix: gate|up 160, down 640.
fn sliceSpecs(tp: usize) [3]Spec {
    var out: [3]Spec = undefined;
    for (mats, 0..) |m, i| out[i] = .{ .name = m.name, .n = m.n / tp, .k = m.k };
    return out;
}

// ---------------------------------------------------------------- rung 3

fn rung3(d: *Dev, ck: *const Checkpoint, layer: u32, x: []const f16, dim: usize, r: *Round, dlut: *anyopaque, k8: ze.H, k16: ze.H, kq: ze.H, ks4: ze.H) !void {
    const take = @min(r.items.items.len, blk: {
        const s = env("TF_FN_TAKE") orelse break :blk 6;
        break :blk std.fmt.parseInt(usize, s, 10) catch 6;
    });
    std.debug.print("rung 3: {d} experts x 3 matrices against float64; 1 row = the item's own, 8 rows = the round's prompt rows\n", .{take});
    std.debug.print("| expert | matrix | rows | dpas worst col/rms | dpas max abs/rms | dpas rel L2 | qdot worst col/rms | qdot rel L2 | dpas-s4 worst col/rms | dpas-s4 rel L2 |\n|---|---|---|---|---|---|---|---|---|---|\n", .{});
    const xall = try d.upload(std.mem.sliceAsBytes(x));
    var differing: usize = 0;
    var compared: usize = 0;
    var worst_all: f64 = 0;
    var worst_q: f64 = 0;
    var worst_s4: f64 = 0;
    for (r.items.items[0..take]) |it| {
        for (mats) |spec| {
            var m = try loadMat(ck, layer, it.e, spec.name, 0, spec.n, spec.k);
            defer m.deinit();
            const s = try uploadSlice(d, &m);
            for ([_]usize{ 1, 8 }) |want| {
                const rows_v = try gpa.alloc(u32, want);
                defer gpa.free(rows_v);
                if (want == 1) rows_v[0] = r.members.items[it.first] else for (0..8) |i| rows_v[i] = @intCast(i);
                const dmem = try d.upload(std.mem.sliceAsBytes(rows_v));
                const items = [_]u32{ 0, 0, @intCast(want) };
                const ob = [_]u32{0};
                const ditems = try d.upload(std.mem.sliceAsBytes(&items));
                const dob = try d.upload(std.mem.sliceAsBytes(&ob));
                const dout = try d.alloc(want * m.n * 4);
                try launchGemm(d, k8, &s, xall, @intCast(dim), dmem, ditems, dob, dout, dlut, 1, null, null);
                try d.sync();
                const out = try gpa.alloc(f32, want * m.n);
                defer gpa.free(out);
                try d.readBack(dout, std.mem.sliceAsBytes(out));
                const ref = try gpa.alloc(f64, want * m.n);
                defer gpa.free(ref);
                refGemm(&m, x, dim, rows_v, ref);
                const e = compare(out, ref, m.n, want);
                worst_all = @max(worst_all, e.worst_col);
                // the vector fallback on the same data: separates a DPAS operand bug from a
                // reference/packer bug
                try launchQdot(d, kq, &s, xall, @intCast(dim), dmem, ditems, dob, dout, dlut, 1, @intCast(want), null, null);
                try d.sync();
                const qout = try gpa.alloc(f32, want * m.n);
                defer gpa.free(qout);
                try d.readBack(dout, std.mem.sliceAsBytes(qout));
                const q = compare(qout, ref, m.n, want);
                worst_q = @max(worst_q, q.worst_col);
                // the fused-path work-group shape (SGW=4) on the same data
                try launchGemmS(d, ks4, &s, xall, @intCast(dim), dmem, ditems, dob, dout, dlut, 1, 4, null, null);
                try d.sync();
                const s4out = try gpa.alloc(f32, want * m.n);
                defer gpa.free(s4out);
                try d.readBack(dout, std.mem.sliceAsBytes(s4out));
                const s4 = compare(s4out, ref, m.n, want);
                worst_s4 = @max(worst_s4, s4.worst_col);
                std.debug.print("| {d} | {s} | {d} | {d:.2} | {d:.2} | {d:.2} | {d:.2} | {d:.2} | {d:.2} | {d:.2} |\n", .{ it.e, spec.name, want, e.worst_col, e.max_abs / e.rms, e.rel_l2, q.worst_col, q.rel_l2, s4.worst_col, s4.rel_l2 });
                if (env("TF_FN_DUMPROW") != null and want == 1 and std.mem.eql(u8, spec.name, "gate_proj")) {
                    // which reference column each kernel column matches: a lane permutation shows up here
                    var line: [16]u32 = undefined;
                    for (0..16) |c| {
                        var bestj: u32 = 0;
                        var bestd: f64 = 1e30;
                        for (0..m.n) |j| {
                            const dd = @abs(@as(f64, out[c]) - ref[j]);
                            if (dd < bestd) {
                                bestd = dd;
                                bestj = @intCast(j);
                            }
                        }
                        line[c] = bestj;
                    }
                    std.debug.print("dumprow: kernel col -> ref col {any}\n", .{line});
                    // which (row, k) of the tile each kernel column actually used
                    var pairs: [16][2]u32 = undefined;
                    for (0..16) |c| {
                        var bn: u32 = 0;
                        var bk: u32 = 0;
                        var bd: f64 = 1e30;
                        for (0..64) |nn| {
                            for (0..32) |kk| {
                                const dd = @abs(@as(f64, out[c]) - tileWeight(&m, nn, kk));
                                if (dd < bd) {
                                    bd = dd;
                                    bn = @intCast(nn);
                                    bk = @intCast(kk);
                                }
                            }
                        }
                        pairs[c] = .{ bn, bk };
                    }
                    std.debug.print("dumprow: kernel col -> (tile row, k) {any}\n", .{pairs});
                    std.debug.print("dumprow: out {any}\n        ref {any}\n", .{ out[0..16], ref[0..16] });
                }
                if (env("TF_FN_DBG") != null) {
                    std.debug.print("dbg {s} {d}: ref {any}\n  dpas {any}\n  qdot {any}\n", .{ spec.name, want, ref[0..8], out[0..8], qout[0..8] });
                }

                // decode tile (8 rows a pass) vs prompt tile (16 rows a pass) on the same 16 rows
                if (want == 8) {
                    const r16 = try gpa.alloc(u32, 16);
                    defer gpa.free(r16);
                    for (0..16) |i| r16[i] = @intCast(i);
                    const d16 = try d.upload(std.mem.sliceAsBytes(r16));
                    const items16 = [_]u32{ 0, 0, 16 };
                    const di16 = try d.upload(std.mem.sliceAsBytes(&items16));
                    const o8 = try d.alloc(16 * m.n * 4);
                    const o16 = try d.alloc(16 * m.n * 4);
                    try launchGemm(d, k8, &s, xall, @intCast(dim), d16, di16, dob, o8, dlut, 1, null, null);
                    try launchGemm(d, k16, &s, xall, @intCast(dim), d16, di16, dob, o16, dlut, 1, null, null);
                    try d.sync();
                    const b8 = try gpa.alloc(u8, 16 * m.n * 4);
                    defer gpa.free(b8);
                    const b16 = try gpa.alloc(u8, 16 * m.n * 4);
                    defer gpa.free(b16);
                    try d.readBack(o8, b8);
                    try d.readBack(o16, b16);
                    for (b8, b16) |a, b| {
                        compared += 1;
                        if (a != b) differing += 1;
                    }
                }
            }
        }
    }
    std.debug.print("decode tile (8 rows/pass, two passes) vs prompt tile (16 rows/pass): {d} of {d} bytes differ\n", .{ differing, compared });
    std.debug.print("rung 3 worst column: dpas {e:.2}, qdot {e:.2}, dpas-s4 {e:.2} of rms over {d} comparisons\n", .{ worst_all, worst_q, worst_s4, take * 3 * 2 });
}

// ---------------------------------------------------------------- throughput

const Packed = struct {
    slices: []Slice,
    bytes: u64,
};

/// Every expert of the round, packed once per matrix into one buffer indexed by the item's slot.
fn packAll(d: *Dev, ck: *const Checkpoint, layer: u32, r: *const Round, spec: Spec) !Packed {
    const n = r.items.items.len;
    var blocks: std.ArrayList(u8) = .empty;
    defer blocks.deinit(gpa);
    var bases: std.ArrayList(u8) = .empty;
    defer bases.deinit(gpa);
    var absr: std.ArrayList(u16) = .empty;
    defer absr.deinit(gpa);
    var absb: std.ArrayList(u8) = .empty;
    defer absb.deinit(gpa);
    const slices = try gpa.alloc(Slice, n);
    var bytes: u64 = 0;
    var ord_off: u32 = 0;
    for (r.items.items, 0..) |it, i| {
        var m = try loadMat(ck, layer, it.e, spec.name, 0, spec.n, spec.k);
        try blocks.appendSlice(gpa, m.tiles.blocks);
        try bases.appendSlice(gpa, m.tiles.bases);
        for (m.tiles.absolute_rows) |o| try absr.append(gpa, if (o == tile.no_absolute) o else @intCast(o + ord_off));
        try absb.appendSlice(gpa, m.tiles.absolute_bytes);
        ord_off += @intCast(m.tiles.absolute_bytes.len / (m.k / 16));
        bytes += m.tiles.packedBytes() + m.tiles.absolute_bytes.len;
        slices[i] = .{ .w = undefined, .bases = undefined, .abs_rows = undefined, .abs_bytes = undefined,
            .n = m.n, .k = m.k, .gscale = m.gscale, .bytes = 0 };
        m.deinit();
    }
    const zero: [1]u8 = .{0};
    const w = try d.upload(blocks.items);
    const b = try d.upload(bases.items);
    const ar = try d.upload(std.mem.sliceAsBytes(absr.items));
    const ab = if (absb.items.len > 0) try d.upload(absb.items) else try d.upload(&zero);
    for (slices) |*s| {
        s.w = w;
        s.bases = b;
        s.abs_rows = ar;
        s.abs_bytes = ab;
    }
    return .{ .slices = slices, .bytes = bytes };
}

fn bench(d: *Dev, ck: *const Checkpoint, layer: u32, x: []const f16, dim: usize, r: *Round, dlut: *anyopaque, k8: ze.H, kq: ze.H, k2: ze.H) !void {
    const reps: u32 = blk: {
        const s = env("TF_FN_REPS") orelse break :blk 10;
        break :blk std.fmt.parseInt(u32, s, 10) catch 10;
    };
    const tp: usize = blk: {
        const s = env("TF_FN_TP") orelse break :blk 4;
        break :blk std.fmt.parseInt(usize, s, 10) catch 4;
    };
    const specs = sliceSpecs(tp);

    // The plan's decode round: 16 prompt rows x top-10 = 160 expert-row pairs over ~138.6
    // distinct experts (1.15 rows/expert). Built here from the measured distinct-expert count
    // so the roof arithmetic uses the round's real shape.
    const plan_n: u32 = 139;
    const plan_pairs: u32 = 160;
    var plan: Round = .{};
    defer plan.deinit();
    {
        var first: u32 = 0;
        for (0..plan_n) |i| {
            const cnt: u32 = if (i < plan_pairs - plan_n) 2 else 1; // 21 x 2 + 118 x 1 = 160
            try plan.items.append(gpa, .{ .e = @intCast(i), .first = first, .cnt = cnt });
            first += cnt;
        }
        for (0..plan_pairs) |j| try plan.members.append(gpa, @intCast(j % 16));
    }

    const sets = [_]struct { label: []const u8, round: *Round }{
        .{ .label = "real round", .round = r },
        .{ .label = "plan shape", .round = &plan },
    };
    var packs: [2][3]Packed = undefined;
    var bytes: [2]u64 = .{ 0, 0 };
    for (sets, 0..) |s, si| {
        for (specs, 0..) |spec, mi| {
            packs[si][mi] = try packAll(d, ck, layer, s.round, spec);
            bytes[si] += packs[si][mi].bytes;
        }
        std.debug.print("\n{s}: {d} distinct experts, {d} pairs ({d:.2} rows/expert), TP{d}\n", .{
            s.label, s.round.items.items.len, s.round.members.items.len,
            @as(f64, @floatFromInt(s.round.members.items.len)) / @as(f64, @floatFromInt(s.round.items.items.len)), tp,
        });
        std.debug.print("weights read per layer per card: {d} B ({d:.2} MB); roof time {d:.1} us at {d:.0} GB/s\n", .{
            bytes[si], @as(f64, @floatFromInt(bytes[si])) / 1e6,
            @as(f64, @floatFromInt(bytes[si])) / (roof_gbs * 1e3), roof_gbs,
        });
    }

    const xall = try d.upload(std.mem.sliceAsBytes(x));
    std.debug.print("\n| set | form | case | rows | per-layer us | GB/s | % of roof |\n|---|---|---|---|---|---|---|\n", .{});
    const row_cases = [_]struct { label: []const u8, rows: u32 }{
        .{ .label = "1 row/expert", .rows = 1 },
        .{ .label = "8 rows/expert", .rows = 8 },
        .{ .label = "round rows", .rows = 0 },
    };
    for (sets, 0..) |set, si| {
        for (row_cases) |c| {
            const n_items: u32 = @intCast(set.round.items.items.len);
            const items = try gpa.alloc(u32, n_items * 3);
            defer gpa.free(items);
            const ob = try gpa.alloc(u32, n_items);
            defer gpa.free(ob);
            var rows_total: u32 = 0;
            for (set.round.items.items, 0..) |it, i| {
                const cnt: u32 = if (c.rows == 0) it.cnt else c.rows;
                items[3 * i] = @intCast(i); // dense slot in the packed buffer
                items[3 * i + 1] = rows_total;
                items[3 * i + 2] = cnt;
                ob[i] = rows_total;
                rows_total += cnt;
            }
            const mem = try gpa.alloc(u32, rows_total);
            defer gpa.free(mem);
            var at: u32 = 0;
            for (set.round.items.items, 0..) |it, i| {
                const cnt = items[3 * i + 2];
                for (0..cnt) |j| {
                    mem[at] = if (c.rows == 0) set.round.members.items[it.first + j] else @intCast(j % 16);
                    at += 1;
                }
            }
            const ditems = try d.upload(std.mem.sliceAsBytes(items));
            const dob = try d.upload(std.mem.sliceAsBytes(ob));
            const dmem = try d.upload(std.mem.sliceAsBytes(mem));
            const dout = try d.alloc(@as(usize, rows_total) * 2560 * 4);
            const evs = try d.g.events(3);

            // the 32-lane work-group (SGW=2) must reproduce the 128-lane one bit for bit
            {
                for (mats, 0..) |_, mi| {
                    try launchGemmS(d, k8, &packs[si][mi].slices[0], xall, @intCast(dim), dmem, ditems, dob, dout, dlut, n_items, 8, null, evs[mi]);
                }
                try d.sync();
                const o8 = try gpa.alloc(u8, @as(usize, rows_total) * 2560 * 4);
                defer gpa.free(o8);
                try d.readBack(dout, o8);
                for (mats, 0..) |_, mi| {
                    try launchGemmS(d, k2, &packs[si][mi].slices[0], xall, @intCast(dim), dmem, ditems, dob, dout, dlut, n_items, 2, null, evs[mi]);
                }
                try d.sync();
                const o2 = try gpa.alloc(u8, @as(usize, rows_total) * 2560 * 4);
                defer gpa.free(o2);
                try d.readBack(dout, o2);
                var diff: u64 = 0;
                for (o8, o2) |a, b| {
                    if (a != b) diff += 1;
                }
                std.debug.print("  s2 vs s8 check ({s}, {d} rows): {d} of {d} bytes differ\n", .{ c.label, rows_total, diff, o8.len });
            }

            const forms = [_]struct { label: []const u8, qdot: bool, sgw_: u32 }{
                .{ .label = "dpas-s8", .qdot = false, .sgw_ = 8 },
                .{ .label = "dpas-s2", .qdot = false, .sgw_ = 2 },
                .{ .label = "qdot", .qdot = true, .sgw_ = 8 },
            };
            for (forms) |form| {
                // warm-up pass, untimed: first touch of the packed buffers pulls them through L2
                for (0..1) |_| {
                    for (mats, 0..) |_, mi| {
                        if (form.qdot) {
                            try launchQdot(d, kq, &packs[si][mi].slices[0], xall, @intCast(dim), dmem, ditems, dob, dout, dlut, n_items, 16, null, null);
                        } else {
                            try launchGemmS(d, if (form.sgw_ == 2) k2 else k8, &packs[si][mi].slices[0], xall, @intCast(dim), dmem, ditems, dob, dout, dlut, n_items, form.sgw_, null, null);
                        }
                    }
                    try d.sync();
                }
                var tt: [3]f64 = .{ 0, 0, 0 };
                for (0..reps) |_| {
                    for (mats, 0..) |_, mi| {
                        if (form.qdot) {
                            try launchQdot(d, kq, &packs[si][mi].slices[0], xall, @intCast(dim), dmem, ditems, dob, dout, dlut, n_items, 16, null, evs[mi]);
                        } else {
                            try launchGemmS(d, if (form.sgw_ == 2) k2 else k8, &packs[si][mi].slices[0], xall, @intCast(dim), dmem, ditems, dob, dout, dlut, n_items, form.sgw_, null, evs[mi]);
                        }
                    }
                    try d.sync();
                    for (0..3) |mi| {
                        tt[mi] += try d.g.seconds(evs[mi]);
                        try ze.check(d.g.api.zeEventHostReset(evs[mi]));
                    }
                }
                const us = (tt[0] + tt[1] + tt[2]) / @as(f64, @floatFromInt(reps)) * 1e6;
                const gbs = @as(f64, @floatFromInt(bytes[si])) / (us * 1e3);
                std.debug.print("| {s} | {s} | {s} | {d} | {d:.1} | {d:.1} | {d:.1} % |\n", .{
                    set.label, form.label, c.label, rows_total, us, gbs, gbs / roof_gbs * 100,
                });
                std.debug.print("  (gate {d:.1} us, up {d:.1} us, down {d:.1} us per rep, GPU event time)\n", .{
                    tt[0] / @as(f64, @floatFromInt(reps)) * 1e6, tt[1] / @as(f64, @floatFromInt(reps)) * 1e6,
                    tt[2] / @as(f64, @floatFromInt(reps)) * 1e6,
                });
            }
        }
    }
}

/// The compiled kernels the v1 table needs.
const Kernels = struct {
    v0: ze.H,        // the frozen v0 source, PASSROWS=8 SGW=8
    p8: ze.H,        // v1, PASSROWS=8 SGW=8 (the decode tile)
    f4: ze.H,        // v1, PASSROWS=8 SGW=4 (fused gate|up: 20 N16 blocks = 5 full work-groups)
    f4p1: ze.H,      // v1, PASSROWS=1 SGW=4
    f4k256: ze.H,    // v1, PASSROWS=8 SGW=4, KS=256 (8 tiles in flight)
    f8k256: ze.H,    // v1, PASSROWS=8 SGW=8, KS=256
    f4g128: ze.H,    // v1, PASSROWS=8 SGW=4, 128 GRF per thread
    f4p16: ze.H,     // v1, PASSROWS=16 SGW=4 (rounds that spread past 8 rows/expert)
    f4k5: ze.H,      // v1, PASSROWS=8 SGW=4, KS=512
    f4k6: ze.H,      // v1, PASSROWS=8 SGW=4, KS=640
    q8: ze.H,        // qdot from the SGW=8 binary
    q4: ze.H,        // qdot from the SGW=4 binary
    q2: ze.H,        // qdot from the SGW=2 binary (32-lane work-group)
};

// ---------------------------------------------------------------- v1: fused gate|up + dispatch

/// Every pointer a launch needs, so one launcher serves a single matrix (Slice) and the fused
/// gate|up buffer alike. gsc is the per-N16-block weight_scale_2 (null: scalar gscale, v0 path).
const Buf = struct {
    w: *anyopaque,
    bases: *anyopaque,
    abs_rows: *anyopaque,
    abs_bytes: *anyopaque,
    n: usize,
    k: usize,
    gscale: f32,
    gsc: ?*anyopaque,

    fn ofSlice(s: Slice) Buf {
        return .{ .w = s.w, .bases = s.bases, .abs_rows = s.abs_rows, .abs_bytes = s.abs_bytes,
            .n = s.n, .k = s.k, .gscale = s.gscale, .gsc = null };
    }
};

/// A compiled variant: which embedded binary, its work-group shape, and whether it is the qdot
/// kernel (whose grid is (blocks, rows, items) instead of a flat item*work-group list).
const Form = struct {
    label: []const u8,
    k: ze.H,
    sgw: u32,
    qdot: bool,
    passrows: u32,
    ks: u32,
};

fn launchB(d: *Dev, f: Form, b: Buf, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, ob: *anyopaque, out: *anyopaque, dlut: *anyopaque, n_items: u32,
    rows_y: u32, ev: ze.H) !void {
    const wgs: u32 = @intCast((b.n / 16 + f.sgw - 1) / f.sgw);
    const grid: ze.GroupCount = if (f.qdot) .{ .x = wgs, .y = rows_y, .z = n_items } else .{ .x = n_items * wgs };
    try d.launch(f.k, grid, .{
        xdev, x_stride, members, items, ob,
        b.w, b.bases, b.abs_rows, b.abs_bytes, dlut, out,
        @as(u32, @intCast(b.n)), @as(u32, @intCast(b.k)), @as(u32, @intCast(b.k / 32)),
        wgs, b.gscale, b.gsc, n_items,
    }, ev);
}

/// The frozen v0 kernel: no per-block gscale argument.
fn launchV0(d: *Dev, f: Form, b: Buf, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, ob: *anyopaque, out: *anyopaque, dlut: *anyopaque, n_items: u32, ev: ze.H) !void {
    const wgs: u32 = @intCast((b.n / 16 + f.sgw - 1) / f.sgw);
    try d.launch(f.k, .{ .x = n_items * wgs }, .{
        xdev, x_stride, members, items, ob,
        b.w, b.bases, b.abs_rows, b.abs_bytes, dlut, out,
        @as(u32, @intCast(b.n)), @as(u32, @intCast(b.k)), @as(u32, @intCast(b.k / 32)),
        wgs, b.gscale, n_items,
    }, ev);
}

/// gate|up packed as one n=320 matrix: cb 0..nblk/2-1 = gate, cb nblk/2..nblk-1 = up, with the
/// per-N16-block weight_scale_2 the fused launch needs (one expert has its own weight_scale_2 per
/// matrix, so the scalar gscale cannot serve both halves).
const Fused = struct {
    b: Buf,
    bytes: u64,
};

fn packGateUp(d: *Dev, ck: *const Checkpoint, layer: u32, r: *const Round, half_n: usize, k: usize) !Fused {
    const nblk_half = half_n / 16;
    const nblk = 2 * nblk_half;
    const cols = k / 16;
    const items_n = r.items.items.len;

    var blocks: std.ArrayList(u8) = .empty;
    defer blocks.deinit(gpa);
    var bases: std.ArrayList(u8) = .empty;
    defer bases.deinit(gpa);
    var absr: std.ArrayList(u16) = .empty;
    defer absr.deinit(gpa);
    var absb: std.ArrayList(u8) = .empty;
    defer absb.deinit(gpa);
    const gsc = try gpa.alloc(f32, items_n * nblk);
    defer gpa.free(gsc);
    var ord_off: u32 = 0;
    var bytes: u64 = 0;
    for (r.items.items, 0..) |it, i| {
        var mg = try loadMat(ck, layer, it.e, "gate_proj", 0, half_n, k);
        defer mg.deinit();
        var mu = try loadMat(ck, layer, it.e, "up_proj", 0, half_n, k);
        defer mu.deinit();
        try blocks.appendSlice(gpa, mg.tiles.blocks);
        try blocks.appendSlice(gpa, mu.tiles.blocks);
        try bases.appendSlice(gpa, mg.tiles.bases);
        try bases.appendSlice(gpa, mu.tiles.bases);
        for (mg.tiles.absolute_rows) |o| try absr.append(gpa, if (o == tile.no_absolute) o else @intCast(o + ord_off));
        ord_off += @intCast(mg.tiles.absolute_bytes.len / cols);
        for (mu.tiles.absolute_rows) |o| try absr.append(gpa, if (o == tile.no_absolute) o else @intCast(o + ord_off));
        ord_off += @intCast(mu.tiles.absolute_bytes.len / cols);
        try absb.appendSlice(gpa, mg.tiles.absolute_bytes);
        try absb.appendSlice(gpa, mu.tiles.absolute_bytes);
        for (0..nblk_half) |cb| gsc[i * nblk + cb] = mg.gscale;
        for (0..nblk_half) |cb| gsc[i * nblk + nblk_half + cb] = mu.gscale;
        bytes += mg.tiles.packedBytes() + mu.tiles.packedBytes() +
            mg.tiles.absolute_bytes.len + mu.tiles.absolute_bytes.len;
    }
    const zero: [1]u8 = .{0};
    return .{ .bytes = bytes, .b = .{
        .w = try d.upload(blocks.items),
        .bases = try d.upload(bases.items),
        .abs_rows = try d.upload(std.mem.sliceAsBytes(absr.items)),
        .abs_bytes = if (absb.items.len > 0) try d.upload(absb.items) else try d.upload(&zero),
        .n = 2 * half_n,
        .k = k,
        .gscale = 0,
        .gsc = try d.upload(std.mem.sliceAsBytes(gsc)),
    } };
}

/// One kernel's GPU time over `reps` runs, warm-up excluded, from a host-visible event.
fn timeB(d: *Dev, f: Form, b: Buf, xdev: *anyopaque, x_stride: u32, members: *anyopaque,
    items: *anyopaque, ob: *anyopaque, out: *anyopaque, dlut: *anyopaque, n_items: u32,
    rows_y: u32, reps: u32, ev: ze.H) !f64 {
    try launchB(d, f, b, xdev, x_stride, members, items, ob, out, dlut, n_items, rows_y, null);
    try d.sync();
    var t: f64 = 0;
    for (0..reps) |_| {
        try launchB(d, f, b, xdev, x_stride, members, items, ob, out, dlut, n_items, rows_y, ev);
        try d.sync();
        t += try d.g.seconds(ev);
        try ze.check(d.g.api.zeEventHostReset(ev));
    }
    return t / @as(f64, @floatFromInt(reps)) * 1e6;
}

/// Two launches (gate|up then down_proj) timed as one unit: the event spans both.
fn timePair(d: *Dev, f1: Form, b1: Buf, f2: Form, b2: Buf, xdev: *anyopaque, x_stride: u32,
    mem: *anyopaque, items: *anyopaque, ob: *anyopaque, out1: *anyopaque, out2: *anyopaque,
    dlut: *anyopaque, n_items: u32, rows_y: u32, reps: u32, ev1: ze.H, ev2: ze.H) !f64 {
    try launchB(d, f1, b1, xdev, x_stride, mem, items, ob, out1, dlut, n_items, rows_y, null);
    try launchB(d, f2, b2, xdev, x_stride, mem, items, ob, out2, dlut, n_items, rows_y, null);
    try d.sync();
    var t: f64 = 0;
    for (0..reps) |_| {
        // One event per launch (an event signals on the command it is attached to), summed because
        // the queue is in-order: the two kernels run back to back with no host round trip between.
        try launchB(d, f1, b1, xdev, x_stride, mem, items, ob, out1, dlut, n_items, rows_y, ev1);
        try launchB(d, f2, b2, xdev, x_stride, mem, items, ob, out2, dlut, n_items, rows_y, ev2);
        try d.sync();
        t += try d.g.seconds(ev1) + try d.g.seconds(ev2);
        try ze.check(d.g.api.zeEventHostReset(ev1));
        try ze.check(d.g.api.zeEventHostReset(ev2));
    }
    return t / @as(f64, @floatFromInt(reps)) * 1e6;
}

fn cmpF32(a: []const f32, b: []const f32) usize {
    var diff: usize = 0;
    for (a, b) |xv, yv| {
        if (@as(u32, @bitCast(xv)) != @as(u32, @bitCast(yv))) diff += 1;
    }
    return diff;
}

/// The plan's decode round: 160 expert-row pairs over 139 distinct experts (1.15 rows/expert).
fn planRound(plan_n: u32, plan_pairs: u32) !Round {
    var plan: Round = .{};
    var first: u32 = 0;
    for (0..plan_n) |i| {
        const cnt: u32 = if (i < plan_pairs - plan_n) 2 else 1;
        try plan.items.append(gpa, .{ .e = @intCast(i), .first = first, .cnt = cnt });
        first += cnt;
    }
    for (0..plan_pairs) |j| try plan.members.append(gpa, @intCast(j % 16));
    return plan;
}

/// items/out_base/members for a row case: `rows` rows per item (0 = the round's own counts).
const CaseBuf = struct {
    items: *anyopaque,
    ob: *anyopaque,
    mem: *anyopaque,
    rows_total: u32,
    max_rows: u32,
    n_items: u32,
};

fn caseBuf(d: *Dev, round: *const Round, rows: u32, member_rule: bool) !CaseBuf {
    const n_items: u32 = @intCast(round.items.items.len);
    const items = try gpa.alloc(u32, n_items * 3);
    defer gpa.free(items);
    const ob = try gpa.alloc(u32, n_items);
    defer gpa.free(ob);
    var rows_total: u32 = 0;
    var max_rows: u32 = 1;
    for (round.items.items, 0..) |it, i| {
        const cnt: u32 = if (rows == 0) it.cnt else rows;
        items[3 * i] = @intCast(i); // dense slot in the packed buffer
        items[3 * i + 1] = rows_total;
        items[3 * i + 2] = cnt;
        ob[i] = rows_total;
        rows_total += cnt;
        max_rows = @max(max_rows, cnt);
    }
    const mem = try gpa.alloc(u32, rows_total);
    defer gpa.free(mem);
    var at: u32 = 0;
    for (round.items.items, 0..) |it, i| {
        const cnt = items[3 * i + 2];
        for (0..cnt) |j| {
            mem[at] = if (member_rule) round.members.items[it.first + j] else @intCast(j % 16);
            at += 1;
        }
    }
    return .{
        .items = try d.upload(std.mem.sliceAsBytes(items)),
        .ob = try d.upload(std.mem.sliceAsBytes(ob)),
        .mem = try d.upload(std.mem.sliceAsBytes(mem)),
        .rows_total = rows_total,
        .max_rows = max_rows,
        .n_items = n_items,
    };
}

/// Split a case into the two dispatch buckets: 1-row items (qdot / PASSROWS=1) and multi-row
/// items (DPAS-8). Both buckets keep the case's own out_base, so the outputs land in place.
const Buckets = struct { q: CaseBuf, d: CaseBuf };

fn buckets(d: *Dev, round: *const Round, rows: u32, member_rule: bool) !Buckets {
    const n_items: u32 = @intCast(round.items.items.len);
    var qi: std.ArrayList(u32) = .empty;
    defer qi.deinit(gpa);
    var di: std.ArrayList(u32) = .empty;
    defer di.deinit(gpa);
    var rows_total: u32 = 0;
    const ob_all = try gpa.alloc(u32, n_items);
    defer gpa.free(ob_all);
    const mem = try gpa.alloc(u32, 4096 * 16);
    defer gpa.free(mem);
    var at: u32 = 0;
    for (round.items.items, 0..) |it, i| {
        const cnt: u32 = if (rows == 0) it.cnt else rows;
        ob_all[i] = rows_total;
        const rec = [_]u32{ @intCast(i), rows_total, cnt };
        if (cnt == 1) try qi.appendSlice(gpa, &rec) else try di.appendSlice(gpa, &rec);
        for (0..cnt) |j| {
            mem[at] = if (member_rule) round.members.items[it.first + j] else @intCast(j % 16);
            at += 1;
        }
        rows_total += cnt;
    }
    const qob = try gpa.alloc(u32, qi.items.len / 3);
    defer gpa.free(qob);
    for (0..qob.len) |i| qob[i] = qi.items[3 * i + 1];
    const dob = try gpa.alloc(u32, di.items.len / 3);
    defer gpa.free(dob);
    for (0..dob.len) |i| dob[i] = di.items[3 * i + 1];
    return .{
        .q = .{ .items = try d.upload(std.mem.sliceAsBytes(qi.items)), .ob = try d.upload(std.mem.sliceAsBytes(qob)),
            .mem = try d.upload(std.mem.sliceAsBytes(mem[0..at])), .rows_total = rows_total, .max_rows = 1,
            .n_items = @intCast(qi.items.len / 3) },
        .d = .{ .items = try d.upload(std.mem.sliceAsBytes(di.items)), .ob = try d.upload(std.mem.sliceAsBytes(dob)),
            .mem = try d.upload(std.mem.sliceAsBytes(mem[0..at])), .rows_total = rows_total, .max_rows = 8,
            .n_items = @intCast(di.items.len / 3) },
    };
}

fn envU32(name: [*:0]const u8, dflt: u32) u32 {
    const s = env(name) orelse return dflt;
    return std.fmt.parseInt(u32, s, 10) catch dflt;
}

/// The v1 roof table: fused gate|up forms x down forms at the plan shape and at 1/8 rows, then the
/// per-item dispatch policy that combines the winners.
fn benchV1(d: *Dev, ck: *const Checkpoint, layer: u32, x: []const f16, dim: usize, r: *Round,
    dlut: *anyopaque, kern: Kernels) !void {
    const reps = envU32("TF_FN_REPS", 10);
    const tp: usize = envU32("TF_FN_TP", 4);
    const specs = sliceSpecs(tp);
    const gu_n = specs[0].n;
    const gu_k = specs[0].k;

    var plan = try planRound(139, 160);
    defer plan.deinit();

    const sets = [_]struct { label: []const u8, round: *Round }{
        .{ .label = "plan shape", .round = &plan },
        .{ .label = "real round", .round = r },
    };
    const xall = try d.upload(std.mem.sliceAsBytes(x));
    const xstr: u32 = @intCast(dim);
    const evs = try d.g.events(5);

    for (sets) |set| {
        const fu = try packGateUp(d, ck, layer, set.round, gu_n, gu_k);
        const dn = try packAll(d, ck, layer, set.round, specs[2]);
        const total_bytes = fu.bytes + dn.bytes;
        const roof_us = @as(f64, @floatFromInt(total_bytes)) / (roof_gbs * 1e3);
        std.debug.print("\nv1 {s}: {d} items, {d} pairs ({d:.2} rows/expert), TP{d}\n", .{
            set.label, set.round.items.items.len, set.round.members.items.len,
            @as(f64, @floatFromInt(set.round.members.items.len)) / @as(f64, @floatFromInt(set.round.items.items.len)), tp,
        });
        std.debug.print("  weights {d} B ({d:.2} MB) per layer per card, roof {d:.1} us at {d:.0} GB/s\n", .{
            total_bytes, @as(f64, @floatFromInt(total_bytes)) / 1e6, roof_us, roof_gbs,
        });
        std.debug.print("  gate|up fused {d} B ({d:.2} MB, roof {d:.1} us) + down {d} B ({d:.2} MB, roof {d:.1} us)\n", .{
            fu.bytes, @as(f64, @floatFromInt(fu.bytes)) / 1e6, @as(f64, @floatFromInt(fu.bytes)) / (roof_gbs * 1e3),
            dn.bytes, @as(f64, @floatFromInt(dn.bytes)) / 1e6, @as(f64, @floatFromInt(dn.bytes)) / (roof_gbs * 1e3),
        });

        const gu_forms = [_]Form{
            .{ .label = "gu-dpas-s8", .k = kern.p8, .sgw = 8, .qdot = false, .passrows = 8, .ks = 128 },
            .{ .label = "gu-dpas-s4", .k = kern.f4, .sgw = 4, .qdot = false, .passrows = 8, .ks = 128 },
            .{ .label = "gu-dpas-s4-k256", .k = kern.f4k256, .sgw = 4, .qdot = false, .passrows = 8, .ks = 256 },
            .{ .label = "gu-dpas-s8-k256", .k = kern.f8k256, .sgw = 8, .qdot = false, .passrows = 8, .ks = 256 },
            .{ .label = "gu-dpas-s4-g128", .k = kern.f4g128, .sgw = 4, .qdot = false, .passrows = 8, .ks = 128 },
            .{ .label = "gu-dpas-s4-k512", .k = kern.f4k5, .sgw = 4, .qdot = false, .passrows = 8, .ks = 512 },
            .{ .label = "gu-dpas-s4-k640", .k = kern.f4k6, .sgw = 4, .qdot = false, .passrows = 8, .ks = 640 },
            .{ .label = "gu-qdot-s4", .k = kern.q4, .sgw = 4, .qdot = true, .passrows = 8, .ks = 128 },
            .{ .label = "gu-qdot-s8", .k = kern.q8, .sgw = 8, .qdot = true, .passrows = 8, .ks = 128 },
            .{ .label = "gu-qdot-s2", .k = kern.q2, .sgw = 2, .qdot = true, .passrows = 8, .ks = 128 },
            .{ .label = "gu-dpas-s4-p16", .k = kern.f4p16, .sgw = 4, .qdot = false, .passrows = 16, .ks = 128 },
        };
        const dn_forms = [_]Form{
            .{ .label = "dn-dpas-s8", .k = kern.p8, .sgw = 8, .qdot = false, .passrows = 8, .ks = 128 },
            .{ .label = "dn-dpas-s4", .k = kern.f4, .sgw = 4, .qdot = false, .passrows = 8, .ks = 128 },
            .{ .label = "dn-qdot-s8", .k = kern.q8, .sgw = 8, .qdot = true, .passrows = 8, .ks = 128 },
            .{ .label = "dn-qdot-s4", .k = kern.q4, .sgw = 4, .qdot = true, .passrows = 8, .ks = 128 },
        };
        std.debug.print("\n| set | rows | gate|up form | gu us | down form | dn us | total us | GB/s | % roof |\n|---|---|---|---|---|---|---|---|---|\n", .{});
        for ([_]struct { label: []const u8, rows: u32 }{
            .{ .label = "1 row/expert", .rows = 1 },
            .{ .label = "8 rows/expert", .rows = 8 },
            .{ .label = "round rows", .rows = 0 },
        }) |c| {
            const cb = try caseBuf(d, set.round, c.rows, c.rows == 0);
            const out_gu = try d.alloc(@as(usize, cb.rows_total) * fu.b.n * 4);
            const out_dn = try d.alloc(@as(usize, cb.rows_total) * dn.slices[0].n * 4);
            // The card's clock ramps under sustained load, so every variant is measured twice and
            // the faster pass is kept: a single cold pass reads 10-25 % low.
            var gu_us: [11]f64 = @splat(std.math.inf(f64));
            var dn_us: [4]f64 = @splat(std.math.inf(f64));
            for (0..2) |_| {
                for (gu_forms, 0..) |f, fi| {
                    gu_us[fi] = @min(gu_us[fi], try timeB(d, f, fu.b, xall, xstr, cb.mem, cb.items, cb.ob, out_gu, dlut,
                        @intCast(set.round.items.items.len), cb.max_rows, reps, evs[0]));
                }
                for (dn_forms, 0..) |f, fi| {
                    dn_us[fi] = @min(dn_us[fi], try timeB(d, f, Buf.ofSlice(dn.slices[0]), xall, xstr, cb.mem, cb.items, cb.ob, out_dn, dlut,
                        @intCast(set.round.items.items.len), cb.max_rows, reps, evs[1]));
                }
            }
            for (gu_forms, 0..) |f, fi| {
                const tot = gu_us[fi] + dn_us[0];
                const gbs = @as(f64, @floatFromInt(total_bytes)) / (tot * 1e3);
                std.debug.print("| {s} | {s} | {s} | {d:.1} | dn-dpas-s8 | {d:.1} | {d:.1} | {d:.1} | {d:.1} % |\n", .{
                    set.label, c.label, f.label, gu_us[fi], dn_us[0], tot, gbs, gbs / roof_gbs * 100,
                });
            }
            for (dn_forms[1..], 1..) |f, fi| {
                const tot = gu_us[1] + dn_us[fi];
                const gbs = @as(f64, @floatFromInt(total_bytes)) / (tot * 1e3);
                std.debug.print("| {s} | {s} | gu-dpas-s4 | {d:.1} | {s} | {d:.1} | {d:.1} | {d:.1} | {d:.1} % |\n", .{
                    set.label, c.label, gu_us[1], f.label, dn_us[fi], tot, gbs, gbs / roof_gbs * 100,
                });
            }

            // The dispatch policy: 1-row items to qdot (s4), multi-row items to DPAS-8 (s4),
            // down_proj to DPAS-8 (s8) at every row count.
            const bk = try buckets(d, set.round, c.rows, c.rows == 0);
            const n_q: u32 = @intCast(bk.q.rows_total);
            const n_d: u32 = @intCast(bk.d.rows_total);
            var tq: f64 = std.math.inf(f64);
            var td: f64 = std.math.inf(f64);
            for (0..2) |_| {
                if (n_q > 0) tq = @min(tq, try timeB(d, gu_forms[7], fu.b, xall, xstr, bk.q.mem, bk.q.items, bk.q.ob, out_gu, dlut,
                    bk.q.n_items, 1, reps, evs[2]));
                if (n_d > 0) td = @min(td, try timeB(d, gu_forms[1], fu.b, xall, xstr, bk.d.mem, bk.d.items, bk.d.ob, out_gu, dlut,
                    bk.d.n_items, bk.d.max_rows, reps, evs[2]));
            }
            if (n_q == 0) tq = 0;
            if (n_d == 0) td = 0;
            const policy = tq + td + dn_us[0];
            const pgbs = @as(f64, @floatFromInt(total_bytes)) / (policy * 1e3);
            std.debug.print("| {s} | {s} | POLICY qdot-s4 {d:.1} + dpas-s4 {d:.1} | {d:.1} | dn-dpas-s8 | {d:.1} | {d:.1} | {d:.1} | {d:.1} % |\n", .{
                set.label, c.label, tq, td, tq + td, dn_us[0], policy, pgbs, pgbs / roof_gbs * 100,
            });

            // The chosen dispatch, launched as one unit: 1-row rounds to qdot (which wins only
            // there), rounds of up to 8 rows/expert to the fused DPAS-8 tile, rounds that spread
            // past 8 rows to the 16-row tile (PASSROWS=8 would re-read the weights twice).
            // down_proj: qdot-s4 at 1 row, DPAS-s8 above.
            // SGW=4 (64-lane WG) needs enough items to fill the machine: at 139 items it wins, at 30
            // it loses to SGW=8, which packs three 128-lane WGs per item.
            const n_items_round: u32 = @intCast(set.round.items.items.len);
            const gu_pick: Form = if (cb.max_rows == 1) gu_forms[7] else if (cb.max_rows <= 8) (if (n_items_round < 64) gu_forms[0] else gu_forms[1]) else gu_forms[10];
            const dn_pick: Form = if (cb.max_rows == 1) dn_forms[3] else dn_forms[0];
            var pol: f64 = std.math.inf(f64);
            for (0..2) |_| {
                pol = @min(pol, try timePair(d, gu_pick, fu.b, dn_pick, Buf.ofSlice(dn.slices[0]),
                    xall, xstr, cb.mem, cb.items, cb.ob, out_gu, out_dn, dlut,
                    @intCast(set.round.items.items.len), cb.max_rows, reps, evs[3], evs[4]));
            }
            const polgbs = @as(f64, @floatFromInt(total_bytes)) / (pol * 1e3);
            std.debug.print("| {s} | {s} | POLICY {s} + {s} | {d:.1} | {d:.1} | {d:.1} % |\n", .{
                set.label, c.label, gu_pick.label, dn_pick.label, pol, polgbs, polgbs / roof_gbs * 100,
            });
        }
    }
}

/// v1 correctness: the fused n=320 launch against v0's separate gate and up launches (byte for
/// byte), and every new PASSROWS/work-group variant against the same v0 output.
/// The >8 rows/expert branch of the dispatch: p16 must reproduce v0's per-item launches exactly
/// on a tile that needs two passes under PASSROWS=8.
fn checkP16(d: *Dev, plan: *const Round, fu: Fused, gate: Packed, up: Packed, xall: *anyopaque,
    xstr: u32, dlut: *anyopaque, kern: Kernels, n_items: u32, gu_n: u32, rows: u32) !void {
    const cb = try caseBuf(d, plan, rows, false);
    const out_g = try d.alloc(@as(usize, cb.rows_total) * gu_n * 4);
    const out_u = try d.alloc(@as(usize, cb.rows_total) * gu_n * 4);
    const out_f = try d.alloc(@as(usize, cb.rows_total) * fu.b.n * 4);
    var ia: std.ArrayList(u32) = .empty;
    defer ia.deinit(gpa);
    var oa: std.ArrayList(u32) = .empty;
    defer oa.deinit(gpa);
    var rtot: u32 = 0;
    for (plan.items.items, 0..) |_, i| {
        try ia.append(gpa, @intCast(i));
        try ia.append(gpa, rtot);
        try ia.append(gpa, rows);
        try oa.append(gpa, rtot);
        rtot += rows;
    }
    const ia_dev = try d.upload(std.mem.sliceAsBytes(ia.items));
    const oa_dev = try d.upload(std.mem.sliceAsBytes(oa.items));
    const v0f = Form{ .label = "v0", .k = kern.v0, .sgw = 8, .qdot = false, .passrows = 8, .ks = 128 };
    for (0..plan.items.items.len) |i| {
        const pi: *anyopaque = @ptrCast(@as([*]u8, @ptrCast(ia_dev)) + 12 * i);
        const po: *anyopaque = @ptrCast(@as([*]u8, @ptrCast(oa_dev)) + 4 * i);
        try launchV0(d, v0f, Buf.ofSlice(gate.slices[i]), xall, xstr, cb.mem, pi, po, out_g, dlut, 1, null);
        try launchV0(d, v0f, Buf.ofSlice(up.slices[i]), xall, xstr, cb.mem, pi, po, out_u, dlut, 1, null);
    }
    try d.sync();
    const g = try gpa.alloc(f32, @as(usize, cb.rows_total) * gu_n);
    defer gpa.free(g);
    const u = try gpa.alloc(f32, @as(usize, cb.rows_total) * gu_n);
    defer gpa.free(u);
    try d.readBack(out_g, std.mem.sliceAsBytes(g));
    try d.readBack(out_u, std.mem.sliceAsBytes(u));

    try launchB(d, .{ .label = "", .k = kern.f4p16, .sgw = 4, .qdot = false, .passrows = 16, .ks = 128 }, fu.b,
        xall, xstr, cb.mem, cb.items, cb.ob, out_f, dlut, n_items, rows, null);
    try d.sync();
    const fv = try gpa.alloc(f32, @as(usize, cb.rows_total) * fu.b.n);
    defer gpa.free(fv);
    try d.readBack(out_f, std.mem.sliceAsBytes(fv));
    var dg: usize = 0;
    var du: usize = 0;
    for (0..cb.rows_total) |rr| {
        dg += cmpF32(fv[rr * fu.b.n ..][0..gu_n], g[rr * gu_n ..][0..gu_n]);
        du += cmpF32(fv[rr * fu.b.n + gu_n ..][0..gu_n], u[rr * gu_n ..][0..gu_n]);
    }
    std.debug.print("  {d} rows, fused dpas-s4-p16: gate {d}/{d} cols differ from v0, up {d}/{d}\n", .{
        rows, dg, @as(usize, cb.rows_total) * gu_n, du, @as(usize, cb.rows_total) * gu_n,
    });
}

fn v1check(d: *Dev, ck: *const Checkpoint, layer: u32, x: []const f16, dim: usize, dlut: *anyopaque, kern: Kernels) !void {
    const tp: usize = envU32("TF_FN_TP", 4);
    const specs = sliceSpecs(tp);
    const gu_n = specs[0].n;
    const gu_k = specs[0].k;
    var plan = try planRound(139, 160);
    defer plan.deinit();

    const gate = try packAll(d, ck, layer, &plan, specs[0]);
    const up = try packAll(d, ck, layer, &plan, specs[1]);
    const fu = try packGateUp(d, ck, layer, &plan, gu_n, gu_k);
    const xall = try d.upload(std.mem.sliceAsBytes(x));
    const xstr: u32 = @intCast(dim);
    const n_items: u32 = @intCast(plan.items.items.len);

    const v0gate = Form{ .label = "v0", .k = kern.v0, .sgw = 8, .qdot = false, .passrows = 8, .ks = 128 };
    std.debug.print("\nv1 check: fused gate|up vs v0's separate launches, {d} items\n", .{n_items});
    for ([_]u32{ 1, 8 }) |rows| {
        const cb = try caseBuf(d, &plan, rows, false);
        const out_g = try d.alloc(@as(usize, cb.rows_total) * gu_n * 4);
        const out_u = try d.alloc(@as(usize, cb.rows_total) * gu_n * 4);
        const out_f = try d.alloc(@as(usize, cb.rows_total) * fu.b.n * 4);
        // v0's kernel takes a scalar weight_scale_2, so the reference runs one item at a time with
        // that item's own gscale (all items share one weight blob, selected by the item slot).
        var ia: std.ArrayList(u32) = .empty;
        defer ia.deinit(gpa);
        var oa: std.ArrayList(u32) = .empty;
        defer oa.deinit(gpa);
        var rtot: u32 = 0;
        for (plan.items.items, 0..) |_, i| {
            try ia.append(gpa, @intCast(i));
            try ia.append(gpa, rtot);
            try ia.append(gpa, rows);
            try oa.append(gpa, rtot);
            rtot += rows;
        }
        const ia_dev = try d.upload(std.mem.sliceAsBytes(ia.items));
        const oa_dev = try d.upload(std.mem.sliceAsBytes(oa.items));
        for (0..plan.items.items.len) |i| {
            const pi: *anyopaque = @ptrCast(@as([*]u8, @ptrCast(ia_dev)) + 12 * i);
            const po: *anyopaque = @ptrCast(@as([*]u8, @ptrCast(oa_dev)) + 4 * i);
            try launchV0(d, v0gate, Buf.ofSlice(gate.slices[i]), xall, xstr, cb.mem, pi, po, out_g, dlut, 1, null);
            try launchV0(d, v0gate, Buf.ofSlice(up.slices[i]), xall, xstr, cb.mem, pi, po, out_u, dlut, 1, null);
        }
        try d.sync();
        const g = try gpa.alloc(f32, @as(usize, cb.rows_total) * gu_n);
        defer gpa.free(g);
        const u = try gpa.alloc(f32, @as(usize, cb.rows_total) * gu_n);
        defer gpa.free(u);
        try d.readBack(out_g, std.mem.sliceAsBytes(g));
        try d.readBack(out_u, std.mem.sliceAsBytes(u));

        for ([_]struct { label: []const u8, f: Form }{
            .{ .label = "dpas-s8-p8", .f = .{ .label = "", .k = kern.p8, .sgw = 8, .qdot = false, .passrows = 8, .ks = 128 } },
            .{ .label = "dpas-s4-p8", .f = .{ .label = "", .k = kern.f4, .sgw = 4, .qdot = false, .passrows = 8, .ks = 128 } },
            .{ .label = "dpas-s4-p8-k256", .f = .{ .label = "", .k = kern.f4k256, .sgw = 4, .qdot = false, .passrows = 8, .ks = 256 } },
            .{ .label = "dpas-s4-p8-g128", .f = .{ .label = "", .k = kern.f4g128, .sgw = 4, .qdot = false, .passrows = 8, .ks = 128 } },
            .{ .label = "dpas-s4-p16", .f = .{ .label = "", .k = kern.f4p16, .sgw = 4, .qdot = false, .passrows = 16, .ks = 128 } },
        }) |v| {
            try launchB(d, v.f, fu.b, xall, xstr, cb.mem, cb.items, cb.ob, out_f, dlut, n_items, cb.max_rows, null);
            try d.sync();
            const fv = try gpa.alloc(f32, @as(usize, cb.rows_total) * fu.b.n);
            defer gpa.free(fv);
            try d.readBack(out_f, std.mem.sliceAsBytes(fv));
            var dg: usize = 0;
            var du: usize = 0;
            for (0..cb.rows_total) |rr| {
                dg += cmpF32(fv[rr * fu.b.n ..][0..gu_n], g[rr * gu_n ..][0..gu_n]);
                du += cmpF32(fv[rr * fu.b.n + gu_n ..][0..gu_n], u[rr * gu_n ..][0..gu_n]);
            }
            std.debug.print("  {d} rows, fused {s}: gate {d}/{d} cols differ from v0, up {d}/{d}\n", .{
                rows, v.label, dg, @as(usize, cb.rows_total) * gu_n, du, @as(usize, cb.rows_total) * gu_n,
            });
        }

        // qdot through the fused buffer (its own arithmetic order, still bit-stable across SGW).
        try launchB(d, .{ .label = "", .k = kern.q8, .sgw = 8, .qdot = true, .passrows = 8, .ks = 128 }, fu.b,
            xall, xstr, cb.mem, cb.items, cb.ob, out_f, dlut, n_items, cb.max_rows, null);
        try d.sync();
        const q8v = try gpa.alloc(f32, @as(usize, cb.rows_total) * fu.b.n);
        defer gpa.free(q8v);
        try d.readBack(out_f, std.mem.sliceAsBytes(q8v));
        try launchB(d, .{ .label = "", .k = kern.q4, .sgw = 4, .qdot = true, .passrows = 8, .ks = 128 }, fu.b,
            xall, xstr, cb.mem, cb.items, cb.ob, out_f, dlut, n_items, cb.max_rows, null);
        try d.sync();
        const q4v = try gpa.alloc(f32, @as(usize, cb.rows_total) * fu.b.n);
        defer gpa.free(q4v);
        try d.readBack(out_f, std.mem.sliceAsBytes(q4v));
        std.debug.print("  {d} rows, fused qdot s4 vs s8: {d}/{d} floats differ\n", .{
            rows, cmpF32(q4v, q8v), @as(usize, cb.rows_total) * fu.b.n,
        });

        if (rows == 1) {
            // PASSROWS=1 with SGW=4 over the same 1-row items.
            try launchB(d, .{ .label = "", .k = kern.f4p1, .sgw = 4, .qdot = false, .passrows = 1, .ks = 128 }, fu.b,
                xall, xstr, cb.mem, cb.items, cb.ob, out_f, dlut, n_items, 1, null);
            try d.sync();
            const p1v = try gpa.alloc(f32, @as(usize, cb.rows_total) * fu.b.n);
            defer gpa.free(p1v);
            try d.readBack(out_f, std.mem.sliceAsBytes(p1v));
            var dg: usize = 0;
            var du: usize = 0;
            for (0..cb.rows_total) |rr| {
                dg += cmpF32(p1v[rr * fu.b.n ..][0..gu_n], g[rr * gu_n ..][0..gu_n]);
                du += cmpF32(p1v[rr * fu.b.n + gu_n ..][0..gu_n], u[rr * gu_n ..][0..gu_n]);
            }
            std.debug.print("  1 row, fused dpas-s4-p1: gate {d}/{d} cols differ from v0, up {d}/{d}\n", .{
                dg, @as(usize, cb.rows_total) * gu_n, du, @as(usize, cb.rows_total) * gu_n,
            });
        }
    }
    try checkP16(d, &plan, fu, gate, up, xall, xstr, dlut, kern, n_items, @intCast(gu_n), 12);
}

// ---------------------------------------------------------------- main

pub fn main() !void {
    // Zig 0.17's std has no process.args(): the mode and paths come from the environment.
    const mode = env("TF_FN_MODE") orelse "all";
    const acts_path = env("TF_FN_ACTS") orelse "fn-s1-acts.bin";
    const ckpt_path = env("TF_FN_CKPT") orelse "/data/hf/Qwen3.8-Flash-Next-FP4-Local";
    const dev_id: u32 = blk: {
        const s = env("TF_FN_DEV") orelse break :blk 0xe223;
        break :blk std.fmt.parseInt(u32, s, 0) catch 0xe223;
    };

    var d = Dev.init(dev_id) catch return;
    defer d.deinit();

    if (std.mem.eql(u8, mode, "probe")) return probe(&d);
    if (std.mem.eql(u8, mode, "fp4")) return probeFp4(&d);

    var ck: Checkpoint = .{};
    defer ck.deinit();
    var shards = std.ArrayList([:0]const u8).empty;
    defer {
        for (shards.items) |s| gpa.free(s);
        shards.deinit(gpa);
    }
    {
        // The index's weight_map names the shards; no directory iteration (0.17's std.fs wants an Io).
        var buf: [512]u8 = undefined;
        const idxpath = try std.fmt.bufPrintSentinel(&buf, "{s}/model.safetensors.index.json", .{ckpt_path}, 0);
        const idx = try mapFile(idxpath);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(gpa);
        var at: usize = 0;
        while (std.mem.indexOfPos(u8, idx, at, "\"tensors/")) |p| : (at = p + 1) {
            const s = p + 1;
            const e = std.mem.indexOfScalarPos(u8, idx, s, '"') orelse break;
            try seen.put(gpa, idx[s..e], {});
        }
        var it = seen.keyIterator();
        while (it.next()) |name| try shards.append(gpa, try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ ckpt_path, name.* }, 0));
    }
    std.sort.block([:0]const u8, shards.items, {}, struct {
        fn lt(_: void, a: [:0]const u8, b: [:0]const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    for (shards.items) |s| try ck.addShard(s);
    std.debug.print("checkpoint: {d} shards, {d} tensors\n", .{ shards.items.len, ck.tensors.items.len });

    if (std.mem.eql(u8, mode, "mirror")) {
        const l: u32 = blk: {
            const s = env("TF_FN_LAYER") orelse break :blk 0;
            break :blk std.fmt.parseInt(u32, s, 10) catch 0;
        };
        const e: u32 = blk: {
            const s = env("TF_FN_EXPERT") orelse break :blk 0;
            break :blk std.fmt.parseInt(u32, s, 10) catch 0;
        };
        return mirror(&ck, l, e);
    }

    var acts = try loadActs(acts_path);
    // Isolation probes: x all ones tests the weight/scale path only; a delta at k = j tests the
    // A operand's k order.
    if (env("TF_FN_XTEST")) |kind| {
        for (acts.data[0]) |*v| v.* = 0;
        if (std.mem.eql(u8, kind, "ones")) {
            for (acts.data[0]) |*v| v.* = 1.0;
        } else {
            const j: usize = blk: {
                const s = env("TF_FN_XJ") orelse break :blk 0;
                break :blk std.fmt.parseInt(usize, s, 10) catch 0;
            };
            acts.data[0][j] = 1.0;
        }
        std.debug.print("xtest: {s}, x[0..4] = {any}\n", .{ kind, acts.data[0][0..4] });
    }
    defer acts.deinit();
    std.debug.print("activations: {d} rows x {d}, layers {any}\n", .{ acts.rows, acts.dim, acts.layers });

    const lut = lutBuild();
    const dlut = try d.upload(std.mem.sliceAsBytes(&lut));

    const do_rung3 = std.mem.eql(u8, mode, "rung3") or std.mem.eql(u8, mode, "all");
    const do_bench = std.mem.eql(u8, mode, "bench") or std.mem.eql(u8, mode, "all");
    const do_v1 = std.mem.eql(u8, mode, "v1") or std.mem.eql(u8, mode, "all");

    if (std.mem.eql(u8, mode, "dump")) {
        const l: u32 = blk: {
            const s = env("TF_FN_LAYER") orelse break :blk 0;
            break :blk std.fmt.parseInt(u32, s, 10) catch 0;
        };
        const e: u32 = blk: {
            const s = env("TF_FN_EXPERT") orelse break :blk 182;
            break :blk std.fmt.parseInt(u32, s, 10) catch 182;
        };
        return dumpDecode(&d, &ck, dlut, l, e);
    }

    const k8 = try d.kernel(&kb.expert8, "fn_expert_gemm");
    const k16 = try d.kernel(&kb.expert16, "fn_expert_gemm");
    const kq = try d.kernel(&kb.expert8, "fn_expert_gemm_qdot");
    const k2 = try d.kernelLanes(&kb.expert2, "fn_expert_gemm", 32);
    const kern = Kernels{
        .v0 = try d.kernel(&kb.expertv0, "fn_expert_gemm"),
        .p8 = k8,
        .f4 = try d.kernelLanes(&kb.expertf4, "fn_expert_gemm", 64),
        .f4p1 = try d.kernelLanes(&kb.expertf4p1, "fn_expert_gemm", 64),
        .f4k256 = try d.kernelLanes(&kb.expertf4k2, "fn_expert_gemm", 64),
        .f8k256 = try d.kernel(&kb.expertf8k2, "fn_expert_gemm"),
        .f4g128 = try d.kernelLanes(&kb.expertf4g128, "fn_expert_gemm", 64),
        .f4p16 = try d.kernelLanes(&kb.expertf4p16, "fn_expert_gemm", 64),
        .f4k5 = try d.kernelLanes(&kb.expertf4k5, "fn_expert_gemm", 64),
        .f4k6 = try d.kernelLanes(&kb.expertf4k6, "fn_expert_gemm", 64),
        .q8 = kq,
        .q4 = try d.kernelLanes(&kb.expertf4, "fn_expert_gemm_qdot", 64),
        .q2 = try d.kernelLanes(&kb.expert2, "fn_expert_gemm_qdot", 32),
    };
    const kf4 = kern.f4;

    for (acts.layers, 0..) |layer, li| {
        const x = acts.data[li];
        var r = try routeRound(&ck, layer, x, acts.rows, acts.dim);
        defer r.deinit();
        std.debug.print("\nlayer {d}: {d} distinct experts over {d} rows ({d} pairs), {d:.2} rows/expert\n", .{ layer, r.items.items.len, acts.rows, r.members.items.len, @as(f64, @floatFromInt(r.members.items.len)) / @as(f64, @floatFromInt(r.items.items.len)) });
        if (do_rung3) try rung3(&d, &ck, layer, x, acts.dim, &r, dlut, k8, k16, kq, kf4);
        if (do_bench and li == 0) try bench(&d, &ck, layer, x, acts.dim, &r, dlut, k8, kq, k2);
        if (do_v1 and li == 0) {
            try v1check(&d, &ck, layer, x, acts.dim, dlut, kern);
            try benchV1(&d, &ck, layer, x, acts.dim, &r, dlut, kern);
        }
    }
}


fn probeFp4(d: *Dev) !void {
    const k = try d.kernel(&kb.expert8, "fn_probe_fp4");
    var w: [1]u32 = .{0x01234567}; // nibbles 7,6,5,4,3,2,1,0 => k 0..7
    const dw = try d.upload(std.mem.sliceAsBytes(&w));
    const out = try d.alloc(128 * 16 * 2);
    try d.launch(k, .{ .x = 1 }, .{ dw, out }, null);
    try d.sync();
    var h2: [128 * 16]u16 = undefined;
    try d.readBack(out, std.mem.sliceAsBytes(&h2));
    std.debug.print("fp4: lane0 halfs {any}\n", .{h2[0..16]});
}

fn probe(d: *Dev) !void {
    const k = try d.kernel(&kb.expert8, "fn_probe_a");
    var a: [8 * 16]u16 = undefined;
    for (&a, 0..) |*v, i| v.* = @intCast(i + 1);
    const da = try d.upload(std.mem.sliceAsBytes(&a));
    const ref = try d.alloc(128 * 8 * 2);
    const m1 = try d.alloc(128 * 8 * 2);
    const m2 = try d.alloc(128 * 8 * 2);
    try d.launch(k, .{ .x = 1 }, .{ da, ref, m1, m2 }, null);
    try d.sync();
    var hr: [128 * 8]u16 = undefined;
    var h1: [128 * 8]u16 = undefined;
    var h2: [128 * 8]u16 = undefined;
    try d.readBack(ref, std.mem.sliceAsBytes(&hr));
    try d.readBack(m1, std.mem.sliceAsBytes(&h1));
    try d.readBack(m2, std.mem.sliceAsBytes(&h2));
    var e1: usize = 0;
    var e2: usize = 0;
    for (0..128 * 8) |i| {
        if (hr[i] != h1[i]) e1 += 1;
        if (hr[i] != h2[i]) e2 += 1;
    }
    std.debug.print("probe: ref[0..8] = {any}\n       m1[0..8]  = {any}\n       m2[0..8]  = {any}\n", .{ hr[0..8], h1[0..8], h2[0..8] });
    std.debug.print("probe: map1 (column-major, now used) differs in {d}/1024, map2 (row-major, v0) differs in {d}/1024\n", .{ e1, e2 });
}
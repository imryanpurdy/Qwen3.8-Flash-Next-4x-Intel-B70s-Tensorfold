//! Flash-Next MoE stage S2 device tests: routing glue (fn_route_logits, fn_route_topk), the
//! expert-run plan (moe_plan), the 11-slot combine fused with the residual add + RMSNorm, and the
//! dequantized bf16 reference expert path — then the first end-to-end MoE block (route -> plan ->
//! experts -> combine) on one layer of the checkpoint.
//!
//! Usage: TF_FN_MODE=route|plan|combine|bf16|e2e|all TF_FN_ROWS=1024 TF_FN_LAYER=0
//!        TF_FN_ACTS=fn-s1-acts.bin TF_FN_DEV=0xe223 TF_FN_DUMP=fn-s2-route.bin tf-xpu-fn-route-test
//!
//! The routing contract is checked against tools/fn-moe-s2/route_ref.py, which reads the dump this
//! program writes (x, logits, picks, wts) and recomputes the logits in float64 from the checkpoint's
//! own bf16 gate, then the top-10 and the fp32 softmax over the selected set.

const std = @import("std");
const ze = @import("ze");
const csf = @import("csf");
const st = @import("safetensors");
const kb = @import("fn_route_kernels");

const gpa = std.heap.c_allocator;

const NE: u32 = 512; // routed experts
const NEP: u32 = 576; // gate rows: 512 routed + the shared row at 512, padded to a multiple of 64
const HID: u32 = 2560;
const TOPK: u32 = 10;
const SLOTS: u32 = 11;

// set when a plan-accounting assertion fails, so the process exits non-zero
var PLAN_FAIL: bool = false;
const MOE: u32 = 640;
const EPS: f32 = 1e-6;

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

fn envU32(name: [*:0]const u8, dflt: u32) u32 {
    const s = env(name) orelse return dflt;
    return std.fmt.parseInt(u32, s, 10) catch dflt;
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
        const host = @as([*]u8, @ptrCast(try d.g.hostAlloc(out.len)))[0 .. out.len];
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

// ---------------------------------------------------------------- files / checkpoint

const Timespec = extern struct { sec: i64, nsec: i64 };

/// libc through one namespace: the decl names must stay the libc symbol names to link.
const libc = struct {
    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn write(fd: c_int, buf: [*]const u8, n: usize) isize;
    extern "c" fn lseek(fd: c_int, off: i64, whence: c_int) i64;
    extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) ?*anyopaque;
    extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
    extern "c" fn clock_gettime(clk: c_int, ts: *Timespec) c_int;
};

/// Monotonic nanoseconds (CLOCK_MONOTONIC = 1); std.time lost nanoTimestamp in this Zig.
fn nowNs() i64 {
    var ts: Timespec = undefined;
    _ = libc.clock_gettime(1, &ts);
    return ts.sec * 1_000_000_000 + ts.nsec;
}

fn mapFile(path: [:0]const u8) ![]const u8 {
    const fd = libc.open(path.ptr, 0);
    if (fd < 0) return error.FileNotFound;
    defer _ = libc.close(fd);
    const end = libc.lseek(fd, 0, 2);
    if (end <= 0) return error.BadFile;
    const size: usize = @intCast(end);
    const base = libc.mmap(null, size, 1, 2, fd, 0) orelse return error.MmapFailed;
    if (@intFromPtr(base) == std.math.maxInt(usize)) return error.MmapFailed;
    return @as([*]const u8, @ptrCast(base))[0..size];
}

fn writeFile(path: [:0]const u8, bytes: []const u8) !void {
    const fd = libc.open(path.ptr, 1 | 64 | 512, @as(c_int, 0o644));
    if (fd < 0) return error.OpenFailed;
    defer _ = libc.close(fd);
    var done: usize = 0;
    while (done < bytes.len) {
        const n = libc.write(fd, bytes.ptr + done, bytes.len - done);
        if (n <= 0) return error.WriteFailed;
        done += @intCast(n);
    }
}

const Checkpoint = struct {
    tensors: std.ArrayList(st.Tensor) = .empty,
    maps: std.ArrayList([]const u8) = .empty,
    headers: std.ArrayList(std.heap.ArenaAllocator) = .empty,

    fn addShard(c: *Checkpoint, path: [:0]const u8) !void {
        const fd = libc.open(path.ptr, 0);
        if (fd < 0) return error.FileNotFound;
        defer _ = libc.close(fd);
        const end = libc.lseek(fd, 0, 2);
        if (end < 8) return error.BadSafetensors;
        const size: usize = @intCast(end);
        const base = libc.mmap(null, size, 1, 2, fd, 0) orelse return error.MmapFailed;
        if (@intFromPtr(base) == std.math.maxInt(usize)) return error.MmapFailed;
        const bytes = @as([*]const u8, @ptrCast(base))[0..size];
        try c.headers.append(gpa, try st.parse(gpa, bytes, &c.tensors));
        try c.maps.append(gpa, bytes);
    }

    fn deinit(c: *Checkpoint) void {
        for (c.headers.items) |*h| h.deinit();
        for (c.maps.items) |m| _ = libc.munmap(@ptrCast(@constCast(m.ptr)), m.len);
        c.tensors.deinit(gpa);
        c.maps.deinit(gpa);
        c.headers.deinit(gpa);
    }

    fn get(c: *const Checkpoint, name: []const u8) !st.Tensor {
        for (c.tensors.items) |t| if (std.mem.eql(u8, t.name, name)) return t;
        std.debug.print("missing tensor: {s}\n", .{name});
        return error.MissingTensor;
    }

    fn open(root: []const u8) !Checkpoint {
        var c: Checkpoint = .{};
        var shards: std.ArrayList([:0]const u8) = .empty;
        defer {
            for (shards.items) |s| gpa.free(s);
            shards.deinit(gpa);
        }
        var buf: [512]u8 = undefined;
        const idxpath = try std.fmt.bufPrintSentinel(&buf, "{s}/model.safetensors.index.json", .{root}, 0);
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
        while (it.next()) |name| try shards.append(gpa, try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ root, name.* }, 0));
        std.sort.block([:0]const u8, shards.items, {}, struct {
            fn lt(_: void, a: [:0]const u8, b: [:0]const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        for (shards.items) |s| try c.addShard(s);
        return c;
    }
};

// ---------------------------------------------------------------- bf16 / fp16 / e4m3

fn toBf(x: f32) u16 {
    var u: u32 = @bitCast(x);
    u +%= 0x7fff + ((u >> 16) & 1);
    return @truncate(u >> 16);
}

fn bfv(v: u16) f64 {
    // bf16 is the top half of an f32: widen through f32 (f64's exponent bias differs)
    return @floatCast(@as(f32, @bitCast(@as(u32, v) << 16)));
}

fn f16v(v: u16) f64 {
    return @floatCast(@as(f16, @bitCast(v)));
}

fn e4m3(b: u8) f64 {
    const s: f64 = if (b & 0x80 != 0) -1 else 1;
    const e = (b >> 3) & 15;
    const m: f64 = @floatFromInt(b & 7);
    if (e == 0) return s * (m / 8.0) * std.math.pow(f64, 2, -6);
    return s * (1.0 + m / 8.0) * std.math.pow(f64, 2, @as(f64, @floatFromInt(@as(i32, e) - 7)));
}

fn codeValue(c: u8) f64 {
    const t = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const v = t[c & 7];
    return if (c & 8 != 0) -v else v;
}

fn rbf(x: f64) f64 {
    return bfv(toBf(@floatCast(x)));
}

// ---------------------------------------------------------------- one expert matrix (dequantized)

const Mat = struct {
    n: usize,
    k: usize,
    codes: []const u8,
    scales: []u8,
    gscale: f32,

    fn deinit(m: *Mat) void {
        gpa.free(m.scales);
    }

    /// The checkpoint's NVFP4 weight as bf16 (code * e4m3(scale) * weight_scale_2), row-major [n][k].
    fn dequant(m: *const Mat) ![]u16 {
        const out = try gpa.alloc(u16, m.n * m.k);
        const cols = m.k / 16;
        const gs: f64 = m.gscale;
        for (0..m.n) |nn| {
            for (0..m.k) |kk| {
                const byte = m.codes[nn * (m.k / 2) + kk / 2];
                const c: u8 = if (kk % 2 == 0) byte & 15 else byte >> 4;
                const w = codeValue(c) * e4m3(m.scales[nn * cols + kk / 16]) * gs;
                out[nn * m.k + kk] = toBf(@floatCast(w));
            }
        }
        return out;
    }
};

fn loadMat(ck: *const Checkpoint, layer: u32, expert: u32, mat: []const u8, n: usize, k: usize) !Mat {
    var name: [160]u8 = undefined;
    const w = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ layer, expert, mat }));
    const fix = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale.nvfp4_csf_fixed", .{ layer, expert, mat }));
    const exc = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale.nvfp4_csf_exceptions", .{ layer, expert, mat }));
    const sc2 = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ layer, expert, mat }));
    const full_rows: usize = @intCast(w.shape[0]);
    const cols = k / 16;
    const stride = 16 + 8 * cols;
    if (n > full_rows) return error.BadSlice;
    const codes = w.bytes[0 .. n * (k / 2)];
    const fixed = fix.bytes[0 .. (n / 16) * stride];
    const plane = try csf.Plane.init(n, cols, fixed, exc.bytes);
    const scales = try gpa.alloc(u8, n * cols);
    try plane.decode(scales, 0, n, 0, cols);
    return .{ .n = n, .k = k, .codes = codes, .scales = scales,
        .gscale = std.mem.bytesToValue(f32, sc2.bytes[0..4]) };
}

// ---------------------------------------------------------------- activations (FNA1)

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

// ---------------------------------------------------------------- gate matrix (fp16, shared row appended)

fn buildGate(ck: *const Checkpoint, layer: u32) ![]u16 {
    var name: [128]u8 = undefined;
    const gt = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.gate.weight", .{layer}));
    const sh = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{layer}));
    const out = try gpa.alloc(u16, NEP * HID);
    @memset(out, 0);
    std.debug.print("gate tensor: dtype {s} rank {d} shape {any} bytes {d}; raw0 {x} {x} {x} {x}\n", .{ gt.dtype, gt.rank, gt.shape[0..2], gt.bytes.len, gt.bytes[0], gt.bytes[1], gt.bytes[2], gt.bytes[3] });
    const gw = std.mem.bytesAsSlice(u16, gt.bytes[0 .. NE * HID * 2]);
    const sw = std.mem.bytesAsSlice(u16, sh.bytes[0 .. HID * 2]);
    for (0..NE * HID) |i| out[i] = @bitCast(@as(f16, @floatCast(bfv(gw[i]))));
    for (0..HID) |i| out[NE * HID + i] = @bitCast(@as(f16, @floatCast(bfv(sw[i]))));
    return out;
}

// ---------------------------------------------------------------- launches

fn launchLogits(d: *Dev, k: ze.H, xdev: *anyopaque, xstr: u32, rows: u32, gate: *anyopaque,
    ne: u32, nepad: u32, kdim: u32, logits: *anyopaque) !void {
    const gx = (nepad + 63) / 64;
    const gy = (rows + 15) / 16;
    try d.launch(k, .{ .x = gx, .y = gy }, .{ xdev, xstr, rows, gate, ne, nepad, kdim, logits }, null);
}

fn launchTopk(d: *Dev, k: ze.H, logits: *anyopaque, nl: u32, ne: u32, pick: *anyopaque,
    wts: *anyopaque, rows: u32) !void {
    try d.launch(k, .{ .x = rows }, .{ logits, nl, ne, TOPK, SLOTS, pick, wts, @as(u32, 1) }, null);
}

fn launchPlan(d: *Dev, k: ze.H, picks: *anyopaque, pairs: u32, items: *anyopaque,
    members: *anyopaque, counts: *anyopaque) !void {
    try d.launch(k, .{ .x = 1 }, .{ picks, pairs, items, members, counts }, null);
}

fn launchCombine(d: *Dev, k: ze.H, x: *anyopaque, ey: *anyopaque, wts: *anyopaque,
    w: *anyopaque, y: *anyopaque, rows: u32) !void {
    try d.launch(k, .{ .x = rows }, .{ x, ey, wts, w, y, HID, SLOTS, EPS }, null);
}

fn launchNorm(d: *Dev, k: ze.H, x: *anyopaque, w: *anyopaque, y: *anyopaque, rows: u32) !void {
    try d.launch(k, .{ .x = rows }, .{ x, w, y, HID, EPS }, null);
}

fn launchGemm(d: *Dev, k: ze.H, x: *anyopaque, xstr: u32, w: *anyopaque, rmap: *anyopaque,
    y: *anyopaque, n: u32, kdim: u32, rows: u32) !void {
    try d.launch(k, .{ .x = (n + 127) / 128, .y = rows }, .{ x, xstr, w, rmap, y, n, kdim }, null);
}

// ---------------------------------------------------------------- route (real gate, random rows)

fn modeRoute(d: *Dev, ck: *const Checkpoint, layer: u32, rows: u32) !void {
    const gate_h = try buildGate(ck, layer);
    defer gpa.free(gate_h);
    if (env("TF_FN_GATE_DUMP")) |gp| {
        var gbuf: [512]u8 = undefined;
        try writeFile(try std.fmt.bufPrintSentinel(&gbuf, "{s}", .{gp}, 0), std.mem.sliceAsBytes(gate_h));
        std.debug.print("gate dumped: {d} halfs\n", .{gate_h.len});
    }

    var prng = std.Random.DefaultPrng.init(0x5eed_5eed_1234_abcd);
    const rnd = prng.random();
    const x_h = try gpa.alloc(u16, @as(usize, rows) * HID);
    defer gpa.free(x_h);
    for (x_h) |*v| {
        const f: f32 = (rnd.float(f32) * 2.0 - 1.0) * 2.0;
        v.* = @bitCast(@as(f16, @floatCast(f)));
    }

    const gate = try d.upload(std.mem.sliceAsBytes(gate_h));
    const xdev = try d.upload(std.mem.sliceAsBytes(x_h));
    const logits = try d.alloc(@as(usize, rows) * NEP * 4);
    const pick = try d.alloc(@as(usize, rows) * SLOTS * 2);
    const wts = try d.alloc(@as(usize, rows) * SLOTS * 4);

    const k_log = try d.kernelLanes(&kb.route, "fn_route_logits", 128);
    const k_top = try d.kernelLanes(&kb.route, "fn_route_topk", 128);

    const ev = try d.g.events(2);
    const reps = envU32("TF_FN_REPS", 5);
    var t_log: f64 = std.math.inf(f64);
    var t_top: f64 = std.math.inf(f64);
    for (0..2) |_| {
        var a: f64 = 0;
        var b: f64 = 0;
        for (0..reps) |_| {
            try launchLogits(d, k_log, xdev, HID, rows, gate, NE, NEP, HID, logits);
            try d.sync();
            try launchLogits(d, k_log, xdev, HID, rows, gate, NE, NEP, HID, logits);
            try d.sync();
            try launchTopk(d, k_top, logits, NEP, NE, pick, wts, rows);
            try d.sync();
            try ze.check(d.g.api.zeEventHostReset(ev[0]));
            try ze.check(d.g.api.zeEventHostReset(ev[1]));
            try d.launch(k_log, .{ .x = (NEP + 63) / 64, .y = (rows + 15) / 16 },
                .{ xdev, HID, rows, gate, NE, NEP, HID, logits }, ev[0]);
            try d.launch(k_top, .{ .x = rows }, .{ logits, NEP, NE, TOPK, SLOTS, pick, wts, @as(u32, 1) }, ev[1]);
            try d.sync();
            a += try d.g.seconds(ev[0]);
            b += try d.g.seconds(ev[1]);
        }
        t_log = @min(t_log, a / @as(f64, @floatFromInt(reps)) * 1e6);
        t_top = @min(t_top, b / @as(f64, @floatFromInt(reps)) * 1e6);
    }

    const log_bytes = try gpa.alloc(u8, @as(usize, rows) * NEP * 4);
    defer gpa.free(log_bytes);
    const pick_a = try gpa.alloc(u8, @as(usize, rows) * SLOTS * 2);
    defer gpa.free(pick_a);
    const wts_a = try gpa.alloc(u8, @as(usize, rows) * SLOTS * 4);
    defer gpa.free(wts_a);
    try d.readBack(logits, log_bytes);
    try d.readBack(pick, pick_a);
    try d.readBack(wts, wts_a);

    // determinism: the same input through the same kernels must give the same bytes
    const log2 = try gpa.alloc(u8, log_bytes.len);
    defer gpa.free(log2);
    const pick_b = try gpa.alloc(u8, pick_a.len);
    defer gpa.free(pick_b);
    const wts_b = try gpa.alloc(u8, wts_a.len);
    defer gpa.free(wts_b);
    try launchLogits(d, k_log, xdev, HID, rows, gate, NE, NEP, HID, logits);
    try d.sync();
    try launchTopk(d, k_top, logits, NEP, NE, pick, wts, rows);
    try d.sync();
    try d.readBack(logits, log2);
    try d.readBack(pick, pick_b);
    try d.readBack(wts, wts_b);
    var dlog: usize = 0;
    var dpick: usize = 0;
    var dwts: usize = 0;
    for (log_bytes, log2) |a, b| if (a != b) {
        dlog += 1;
    };
    for (pick_a, pick_b) |a, b| if (a != b) {
        dpick += 1;
    };
    for (wts_a, wts_b) |a, b| if (a != b) {
        dwts += 1;
    };

    const pk = try gpa.alloc(u16, @as(usize, rows) * SLOTS);
    defer gpa.free(pk);
    @memcpy(std.mem.sliceAsBytes(pk), pick_a);
    const wv = try gpa.alloc(f32, @as(usize, rows) * SLOTS);
    defer gpa.free(wv);
    @memcpy(std.mem.sliceAsBytes(wv), wts_a);
    var sums: [16]f64 = @splat(0);
    for (0..@min(rows, 16)) |r| for (0..TOPK) |j| {
        sums[r] += wv[r * SLOTS + j];
    };
    std.debug.print("route: {d} rows x {d} experts (gate row {d} = shared)\n", .{ rows, NE, NE });
    std.debug.print("  logits {d:.1} us, topk {d:.1} us per launch ({d:.0} rows/s)\n", .{ t_log, t_top, @as(f64, @floatFromInt(rows)) / ((t_log + t_top) * 1e-6) });
    std.debug.print("  determinism: {d}/{d} logit bytes, {d}/{d} pick bytes, {d}/{d} weight bytes differ on a second run\n", .{ dlog, log_bytes.len, dpick, pick_a.len, dwts, wts_a.len });
    std.debug.print("  first row: picks {any}\n  weights {any}\n", .{ pk[0..SLOTS], wv[0..SLOTS] });
    std.debug.print("  routed weight sums (rows 0..{d}): {any}\n", .{ @min(rows, 16), sums[0..@min(rows, 16)] });

    // dump for the Python reference: x (fp16), logits (f32), picks (u16), weights (f32)
    const dump_path = env("TF_FN_DUMP") orelse "fn-s2-route.bin";
    var nbuf: [512]u8 = undefined;
    const hdr = try gpa.alloc(u8, 20);
    defer gpa.free(hdr);
    @memcpy(hdr[0..4], "FNR1");
    std.mem.writeInt(u32, hdr[4..8], rows, .little);
    std.mem.writeInt(u32, hdr[8..12], NE, .little);
    std.mem.writeInt(u32, hdr[12..16], NEP, .little);
    std.mem.writeInt(u32, hdr[16..20], HID, .little);
    const body = try gpa.alloc(u8, hdr.len + x_h.len * 2 + log_bytes.len + pick_a.len + wts_a.len);
    defer gpa.free(body);
    @memcpy(body[0..hdr.len], hdr);
    var at: usize = hdr.len;
    @memcpy(body[at..][0 .. x_h.len * 2], std.mem.sliceAsBytes(x_h));
    at += x_h.len * 2;
    @memcpy(body[at..][0..log_bytes.len], log_bytes);
    at += log_bytes.len;
    @memcpy(body[at..][0..pick_a.len], pick_a);
    at += pick_a.len;
    @memcpy(body[at..][0..wts_a.len], wts_a);
    at += wts_a.len;
    try writeFile(try std.fmt.bufPrintSentinel(&nbuf, "{s}", .{dump_path}, 0), body[0..at]);
    std.debug.print("  dumped {d} bytes to {s}\n", .{ at, dump_path });
}

// ---------------------------------------------------------------- plan

fn modePlan(d: *Dev, ck: *const Checkpoint, layer: u32, rows: u32) !void {
    const k_plan = try d.kernelLanes(&kb.route, "moe_plan", 512);
    const pairs = rows * TOPK;
    const items = try d.alloc(pairs * 3 * 4);
    const members = try d.alloc(pairs * 4);
    const counts = try d.alloc(4);
    const picks = try gpa.alloc(u16, pairs);
    defer gpa.free(picks);

    const cases = [_]struct { label: []const u8, seed: u64, skew: u32 }{
        .{ .label = "random routing (real gate)", .seed = 0, .skew = 0 },
        .{ .label = "skewed: 30 experts", .seed = 0, .skew = 30 },
        .{ .label = "skewed: 7 experts", .seed = 0, .skew = 7 },
    };
    for (cases) |c| {
        if (c.skew == 0) {
            // real routing: run the router on the same random rows the route mode uses
            const gate_h = try buildGate(ck, layer);
            defer gpa.free(gate_h);
            var prng = std.Random.DefaultPrng.init(0x5eed_5eed_1234_abcd);
            const rnd = prng.random();
            const x_h = try gpa.alloc(u16, @as(usize, rows) * HID);
            defer gpa.free(x_h);
            for (x_h) |*v| {
                const f: f32 = (rnd.float(f32) * 2.0 - 1.0) * 2.0;
                v.* = @bitCast(@as(f16, @floatCast(f)));
            }
            const gate = try d.upload(std.mem.sliceAsBytes(gate_h));
            const xdev = try d.upload(std.mem.sliceAsBytes(x_h));
            const logits = try d.alloc(@as(usize, rows) * NEP * 4);
            const pick = try d.alloc(@as(usize, rows) * SLOTS * 2);
            const wts = try d.alloc(@as(usize, rows) * SLOTS * 4);
            try launchLogits(d, try d.kernelLanes(&kb.route, "fn_route_logits", 128), xdev, HID, rows, gate, NE, NEP, HID, logits);
            try d.sync();
            try launchTopk(d, try d.kernelLanes(&kb.route, "fn_route_topk", 128), logits, NEP, NE, pick, wts, rows);
            try d.sync();
            const raw = try gpa.alloc(u16, @as(usize, rows) * SLOTS);
            defer gpa.free(raw);
            try d.readBack(pick, std.mem.sliceAsBytes(raw));
            for (0..rows) |r| for (0..TOPK) |j| {
                picks[r * TOPK + j] = raw[r * SLOTS + j];
            };
        } else {
            var prng = std.Random.DefaultPrng.init(0xabc_0000 + c.skew);
            const rnd = prng.random();
            for (picks) |*p| p.* = @intCast(rnd.uintLessThan(u32, c.skew));
        }
        const dp = try d.upload(std.mem.sliceAsBytes(picks));
        try launchPlan(d, k_plan, dp, pairs, items, members, counts);
        try d.sync();
        const a_items = try gpa.alloc(u8, pairs * 3 * 4);
        defer gpa.free(a_items);
        const a_mem = try gpa.alloc(u8, pairs * 4);
        defer gpa.free(a_mem);
        const a_cnt = try gpa.alloc(u8, 4);
        defer gpa.free(a_cnt);
        try d.readBack(items, a_items);
        try d.readBack(members, a_mem);
        try d.readBack(counts, a_cnt);
        try launchPlan(d, k_plan, dp, pairs, items, members, counts);
        try d.sync();
        const b_items = try gpa.alloc(u8, a_items.len);
        defer gpa.free(b_items);
        const b_mem = try gpa.alloc(u8, a_mem.len);
        defer gpa.free(b_mem);
        const b_cnt = try gpa.alloc(u8, a_cnt.len);
        defer gpa.free(b_cnt);
        try d.readBack(items, b_items);
        try d.readBack(members, b_mem);
        try d.readBack(counts, b_cnt);

        var dit: usize = 0;
        var dme: usize = 0;
        var dcn: usize = 0;
        for (a_items, b_items) |x1, x2| if (x1 != x2) {
            dit += 1;
        };
        for (a_mem, b_mem) |x1, x2| if (x1 != x2) {
            dme += 1;
        };
        for (a_cnt, b_cnt) |x1, x2| if (x1 != x2) {
            dcn += 1;
        };

        const it = try gpa.alloc(u32, pairs * 3);
        defer gpa.free(it);
        @memcpy(std.mem.sliceAsBytes(it), a_items);
        const me = try gpa.alloc(u32, pairs);
        defer gpa.free(me);
        @memcpy(std.mem.sliceAsBytes(me), a_mem);
        const n_items = std.mem.bytesToValue(u32, a_cnt[0..4]);
        // accounting: every pair exactly once, items ascending by expert id, offsets contiguous
        const seen = try gpa.alloc(u8, pairs);
        defer gpa.free(seen);
        @memset(seen, 0);
        var dup: usize = 0;
        var oob: usize = 0;
        for (me) |p| {
            if (p >= pairs) {
                oob += 1;
            } else if (seen[p] != 0) {
                dup += 1;
            } else seen[p] = 1;
        }
        var missing: usize = 0;
        for (seen) |s| if (s == 0) {
            missing += 1;
        };
        var sum_cnt: usize = 0;
        var sorted = true;
        var contiguous = true;
        var at_off: usize = 0;
        for (0..n_items) |i| {
            const e = it[3 * i];
            const first = it[3 * i + 1];
            const cnt = it[3 * i + 2];
            if (i > 0 and e <= it[3 * (i - 1)]) sorted = false;
            if (first != at_off) contiguous = false;
            at_off += cnt;
            sum_cnt += cnt;
        }
        std.debug.print("plan [{s}]: {d} pairs -> {d} items ({d:.2} rows/expert)\n", .{ c.label, pairs, n_items, @as(f64, @floatFromInt(pairs)) / @as(f64, @floatFromInt(n_items)) });
        std.debug.print("  determinism: {d}/{d} item bytes, {d}/{d} member bytes, {d}/{d} count bytes differ on a second run\n", .{ dit, a_items.len, dme, a_mem.len, dcn, 4 });
        std.debug.print("  accounting: {d} duplicate, {d} missing, {d} out of range; sum(counts) = {d}/{d}; items ascending = {}, offsets contiguous = {}\n", .{ dup, missing, oob, sum_cnt, pairs, sorted, contiguous });
        // The striding fix (moe_plan walks the pair list with a local-size stride, not one
        // thread per pair < get_local_size(0)): at pairs > 512 every pair must still land,
        // once, in ascending order inside its expert's block.
        var mem_unsorted: usize = 0;
        var mem_mismatch: usize = 0;
        for (0..n_items) |i| {
            const e = it[3 * i];
            const first = it[3 * i + 1];
            const cnt = it[3 * i + 2];
            var prev: u32 = 0;
            for (0..cnt) |j| {
                const m = me[first + j];
                if (j > 0 and m <= prev) mem_unsorted += 1;
                if (m >= pairs) {
                    mem_mismatch += 1;
                } else if (picks[m] != e) mem_mismatch += 1;
                prev = m;
            }
        }
        std.debug.print("  members ascending within item: {d} violations; member pick == item expert: {d} violations\n", .{ mem_unsorted, mem_mismatch });
        const ok = dup == 0 and missing == 0 and oob == 0 and sum_cnt == pairs and sorted and contiguous and
            mem_unsorted == 0 and mem_mismatch == 0 and dit == 0 and dme == 0 and dcn == 0;
        std.debug.print("  -> PLAN {s}: {d} pairs, {d} items, striding path {s}\n", .{
            if (ok) "PASS" else "FAIL", pairs, n_items, if (pairs > 512) "exercised" else "NOT exercised",
        });
        if (!ok) PLAN_FAIL = true;
        std.debug.print("  items[0..3] (expert, first, count): {d},{d},{d} {d},{d},{d} {d},{d},{d}\n", .{ it[0], it[1], it[2], it[3], it[4], it[5], it[6], it[7], it[8] });
    }
}

// ---------------------------------------------------------------- combine

fn modeCombine(d: *Dev, rows: u32, n: u32) !void {
    var prng = std.Random.DefaultPrng.init(0xc0ffee_5eed);
    const rnd = prng.random();
    const ey = try gpa.alloc(f32, @as(usize, rows) * SLOTS * n);
    defer gpa.free(ey);
    for (ey) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * 2.0;
    const wt = try gpa.alloc(f32, @as(usize, rows) * SLOTS);
    defer gpa.free(wt);
    for (wt) |*v| v.* = rnd.float(f32);
    const xh = try gpa.alloc(u16, @as(usize, rows) * n);
    defer gpa.free(xh);
    for (xh) |*v| v.* = toBf((rnd.float(f32) * 2.0 - 1.0) * 2.0);
    const wh = try gpa.alloc(u16, n);
    defer gpa.free(wh);
    for (wh) |*v| v.* = toBf(0.5 + rnd.float(f32));

    const dey = try d.upload(std.mem.sliceAsBytes(ey));
    const dwt = try d.upload(std.mem.sliceAsBytes(wt));
    const dw = try d.upload(std.mem.sliceAsBytes(wh));
    const dx = try d.upload(std.mem.sliceAsBytes(xh));
    const dy = try d.alloc(@as(usize, rows) * n * 2);
    const dy2 = try d.alloc(@as(usize, rows) * n * 2);

    try launchCombine(d, try d.kernelLanes(&kb.route, "fn_combine", 128), dx, dey, dwt, dw, dy, rows);
    try d.sync();

    const xo = try gpa.alloc(u16, @as(usize, rows) * n);
    defer gpa.free(xo);
    const yo = try gpa.alloc(u16, @as(usize, rows) * n);
    defer gpa.free(yo);
    const y2 = try gpa.alloc(u16, @as(usize, rows) * n);
    defer gpa.free(y2);
    try d.readBack(dx, std.mem.sliceAsBytes(xo));
    try d.readBack(dy, std.mem.sliceAsBytes(yo));
    // the standalone norm over the SAME combined residual the fused launch left in x
    const dx2 = try d.upload(std.mem.sliceAsBytes(xo));
    try launchNorm(d, try d.kernelLanes(&kb.route, "fn_rmsnorm", 128), dx2, dw, dy2, rows);
    try d.sync();
    try d.readBack(dy2, std.mem.sliceAsBytes(y2));
    var fused_diff: usize = 0;
    for (yo, y2) |a, b| if (a != b) {
        fused_diff += 1;
    };

    // fp64 reference, mirroring the kernel's bf16 roundings exactly
    var worst_x: f64 = 0;
    var worst_y: f64 = 0;
    var worst_nr: f64 = 0;
    var sq_nr: f64 = 0;
    var rms_x: f64 = 0;
    var rms_y: f64 = 0;
    var sq_x: f64 = 0;
    var sq_y: f64 = 0;
    const xref = try gpa.alloc(f64, @as(usize, rows) * n);
    defer gpa.free(xref);
    for (0..rows) |r| {
        for (0..n) |i| {
            var acc: f64 = 0;
            for (0..SLOTS) |kk| acc += @as(f64, wt[r * SLOTS + kk]) * @as(f64, ey[(r * SLOTS + kk) * n + i]);
            const delta = rbf(acc);
            const s = rbf(bfv(xh[r * n + i]) + delta);
            xref[r * n + i] = s;
        }
        var ss: f64 = 0;
        for (0..n) |i| ss += xref[r * n + i] * xref[r * n + i];
        const scale = 1.0 / std.math.sqrt(ss / @as(f64, @floatFromInt(n)) + @as(f64, EPS));
        for (0..n) |i| {
            const yv = rbf(xref[r * n + i] * scale * bfv(wh[i]));
            const dyv = bfv(yo[r * n + i]);
            worst_y = @max(worst_y, @abs(dyv - yv));
            sq_y += yv * yv;
            const dxv = bfv(xo[r * n + i]);
            worst_x = @max(worst_x, @abs(dxv - xref[r * n + i]));
            sq_x += xref[r * n + i] * xref[r * n + i];
            // the residual without any intermediate rounding, for the 2e-3-of-rms bound
            var accn: f64 = 0;
            for (0..SLOTS) |kk| accn += @as(f64, wt[r * SLOTS + kk]) * @as(f64, ey[(r * SLOTS + kk) * n + i]);
            const sn = bfv(xh[r * n + i]) + accn;
            worst_nr = @max(worst_nr, @abs(dxv - sn));
            sq_nr += sn * sn;
        }
    }
    rms_x = std.math.sqrt(sq_x / @as(f64, @floatFromInt(@as(usize, rows) * n)));
    rms_y = std.math.sqrt(sq_y / @as(f64, @floatFromInt(@as(usize, rows) * n)));
    std.debug.print("combine: {d} rows x {d}, 11 slots, fused residual + RMSNorm\n", .{ rows, n });
    std.debug.print("  fused norm vs standalone fn_rmsnorm: {d}/{d} bf16 bytes differ\n", .{ fused_diff, @as(usize, rows) * n });
    std.debug.print("  fp64 parity (same bf16 roundings): residual max-abs/rms {e:.3}, y max-abs/rms {e:.3}\n", .{ worst_x / rms_x, worst_y / rms_y });
    std.debug.print("  fp64 parity (residual, no intermediate rounding, 2e-3 bound): max-abs/rms {e:.3}\n", .{ worst_nr / std.math.sqrt(sq_nr / @as(f64, @floatFromInt(@as(usize, rows) * n))) });
}

// ---------------------------------------------------------------- bf16 expert path

fn modeBf16(d: *Dev, ck: *const Checkpoint, layer: u32) !void {
    const specs = [_]struct { name: []const u8, n: usize, k: usize }{
        .{ .name = "gate_proj", .n = 640, .k = 2560 },
        .{ .name = "up_proj", .n = 640, .k = 2560 },
        .{ .name = "down_proj", .n = 2560, .k = 640 },
    };
    const k_gemm = try d.kernelLanes(&kb.route, "fn_bf16_gemm", 128);
    const rows: usize = 8;
    var prng = std.Random.DefaultPrng.init(0xb1f16_5eed);
    const rnd = prng.random();
    const x_h = try gpa.alloc(u16, rows * HID);
    defer gpa.free(x_h);
    for (x_h) |*v| v.* = toBf((rnd.float(f32) * 2.0 - 1.0) * 2.0);
    const rmap = try gpa.alloc(u32, rows);
    defer gpa.free(rmap);
    for (rmap, 0..) |*r, i| r.* = @intCast(i);

    std.debug.print("bf16 expert path: {d} experts, {d} rows, fp64 dot per matrix\n", .{ @as(u32, 4), @as(u32, rows) });
    std.debug.print("| expert | matrix | worst col/rms | max abs/rms | rel L2 |\n|---|---|---|---|---|\n", .{});
    var worst_all: f64 = 0;
    for ([_]u32{ 0, 1, 2, 3 }) |e| {
        for (specs) |s| {
            var m = try loadMat(ck, layer, e, s.name, s.n, s.k);
            defer m.deinit();
            const w = try m.dequant();
            defer gpa.free(w);
            const xstr: u32 = if (s.k == HID) HID else MOE;
            const xs = try gpa.alloc(u16, rows * s.k);
            defer gpa.free(xs);
            if (s.k == HID) {
                @memcpy(xs, x_h);
            } else {
                for (xs) |*v| v.* = toBf((rnd.float(f32) * 2.0 - 1.0) * 1.0);
            }
            const dw = try d.upload(std.mem.sliceAsBytes(w));
            const dx = try d.upload(std.mem.sliceAsBytes(xs));
            const drm = try d.upload(std.mem.sliceAsBytes(rmap));
            const dy = try d.alloc(rows * s.n * 4);
            try launchGemm(d, k_gemm, dx, xstr, dw, drm, dy, @intCast(s.n), @intCast(s.k), @intCast(rows));
            try d.sync();
            const out = try gpa.alloc(f32, rows * s.n);
            defer gpa.free(out);
            try d.readBack(dy, std.mem.sliceAsBytes(out));
            const ref = try gpa.alloc(f64, rows * s.n);
            defer gpa.free(ref);
            for (0..rows) |r| {
                const xr = xs[r * s.k ..][0..s.k];
                for (0..s.n) |nn| {
                    var acc: f64 = 0;
                    const wr = w[nn * s.k ..][0..s.k];
                    for (0..s.k) |kk| acc += bfv(xr[kk]) * bfv(wr[kk]);
                    ref[r * s.n + nn] = acc;
                }
            }
            var sq: f64 = 0;
            var d2: f64 = 0;
            var mx: f64 = 0;
            for (0..rows * s.n) |i| {
                const dd = @as(f64, out[i]) - ref[i];
                sq += ref[i] * ref[i];
                d2 += dd * dd;
                mx = @max(mx, @abs(dd));
            }
            const rms = std.math.sqrt(sq / @as(f64, @floatFromInt(rows * s.n)));
            var worst: f64 = 0;
            for (0..s.n) |c| {
                var col: f64 = 0;
                for (0..rows) |r| col = @max(col, @abs(@as(f64, out[r * s.n + c]) - ref[r * s.n + c]));
                worst = @max(worst, col);
            }
            const rel = std.math.sqrt(d2 / sq);
            worst_all = @max(worst_all, worst / rms);
            std.debug.print("| {d} | {s} | {e:.3} | {e:.3} | {e:.3} |\n", .{ e, s.name, worst / rms, mx / rms, rel });
        }
    }
    std.debug.print("bf16 worst column over all experts/matrices: {e:.3} of rms\n", .{worst_all});
}

// ---------------------------------------------------------------- end to end block

fn modeE2E(d: *Dev, ck: *const Checkpoint, acts_path: []const u8, layer: u32) !void {
    var acts = try loadActs(acts_path);
    defer acts.deinit();
    var li: usize = 0;
    for (acts.layers, 0..) |l, i| if (l == layer) {
        li = i;
    };
    const rows: usize = acts.rows;
    std.debug.print("\ne2e MoE block, layer {d}, {d} real rows\n", .{ layer, rows });

    // 1. router gate (fp16, shared row appended) + the block input
    const gate_h = try buildGate(ck, layer);
    defer gpa.free(gate_h);
    const x_h = try gpa.alloc(u16, rows * HID);
    defer gpa.free(x_h);
    for (0..rows * HID) |i| x_h[i] = @bitCast(acts.data[li][i]);
    const gate = try d.upload(std.mem.sliceAsBytes(gate_h));
    const xdev = try d.upload(std.mem.sliceAsBytes(x_h));
    const logits = try d.alloc(rows * NEP * 4);
    const pick = try d.alloc(rows * SLOTS * 2);
    const wts = try d.alloc(rows * SLOTS * 4);
    try launchLogits(d, try d.kernelLanes(&kb.route, "fn_route_logits", 128), xdev, HID, @intCast(rows), gate, NE, NEP, HID, logits);
    try d.sync();
    try launchTopk(d, try d.kernelLanes(&kb.route, "fn_route_topk", 128), logits, NEP, NE, pick, wts, @intCast(rows));
    try d.sync();
    const picks_h = try gpa.alloc(u16, rows * SLOTS);
    defer gpa.free(picks_h);
    const wts_h = try gpa.alloc(f32, rows * SLOTS);
    defer gpa.free(wts_h);
    try d.readBack(pick, std.mem.sliceAsBytes(picks_h));
    try d.readBack(wts, std.mem.sliceAsBytes(wts_h));

    // 2. plan over the 10 routed picks per row
    const pairs = rows * TOPK;
    const picks10 = try gpa.alloc(u16, pairs);
    defer gpa.free(picks10);
    for (0..rows) |r| for (0..TOPK) |j| {
        picks10[r * TOPK + j] = picks_h[r * SLOTS + j];
    };
    const d_p10 = try d.upload(std.mem.sliceAsBytes(picks10));
    const items = try d.alloc(pairs * 3 * 4);
    const members = try d.alloc(pairs * 4);
    const counts = try d.alloc(4);
    try launchPlan(d, try d.kernelLanes(&kb.route, "moe_plan", 512), d_p10, @intCast(pairs), items, members, counts);
    try d.sync();
    const items_h = try gpa.alloc(u32, pairs * 3);
    defer gpa.free(items_h);
    const mem_h = try gpa.alloc(u32, pairs);
    defer gpa.free(mem_h);
    const cnt_h = try gpa.alloc(u8, 4);
    defer gpa.free(cnt_h);
    try d.readBack(items, std.mem.sliceAsBytes(items_h));
    try d.readBack(members, std.mem.sliceAsBytes(mem_h));
    try d.readBack(counts, cnt_h);
    const n_items = std.mem.bytesToValue(u32, cnt_h[0..4]);
    std.debug.print("  route: {d} pairs -> {d} items ({d:.2} rows/expert)\n", .{ pairs, n_items, @as(f64, @floatFromInt(pairs)) / @as(f64, @floatFromInt(n_items)) });

    // 3. dequantize every touched expert's three matrices to bf16 and run the reference path
    const gu_h = try gpa.alloc(u16, @as(usize, n_items) * 2 * MOE * HID);
    defer gpa.free(gu_h);
    const dn_h = try gpa.alloc(u16, @as(usize, n_items) * HID * MOE);
    defer gpa.free(dn_h);
    const ws = try gpa.alloc([]u16, @as(usize, n_items) * 3); // host copies for the fp64 reference
    defer {
        for (ws) |w| gpa.free(w);
        gpa.free(ws);
    }
    var t0 = nowNs();
    for (0..n_items) |i| {
        const e = items_h[3 * i];
        var mg = try loadMat(ck, layer, e, "gate_proj", MOE, HID);
        const wg = try mg.dequant();
        mg.deinit();
        var mu = try loadMat(ck, layer, e, "up_proj", MOE, HID);
        const wu = try mu.dequant();
        mu.deinit();
        var md = try loadMat(ck, layer, e, "down_proj", HID, MOE);
        const wd = try md.dequant();
        md.deinit();
        @memcpy(gu_h[i * 2 * MOE * HID ..][0 .. MOE * HID], wg);
        @memcpy(gu_h[i * 2 * MOE * HID + MOE * HID ..][0 .. MOE * HID], wu);
        @memcpy(dn_h[i * HID * MOE ..][0 .. HID * MOE], wd);
        ws[i * 3] = wg;
        ws[i * 3 + 1] = wu;
        ws[i * 3 + 2] = wd;
    }
    const deq_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    std.debug.print("  dequantized {d} experts x 3 matrices to bf16 in {d:.0} ms ({d:.2} MB)\n", .{
        n_items, deq_ms, @as(f64, @floatFromInt(gu_h.len + dn_h.len)) * 2.0 / 1e6,
    });

    // the expert path and the combine read bf16 (the model's own activation dtype); the router
    // takes the fp16 rows, so keep both widenings of the same bf16 values
    const x_bf = try gpa.alloc(u16, rows * HID);
    defer gpa.free(x_bf);
    for (0..rows * HID) |i| x_bf[i] = toBf(@floatCast(f16v(x_h[i])));
    const xref_bf = try gpa.alloc(f64, rows * HID);
    defer gpa.free(xref_bf);
    for (0..rows * HID) |i| xref_bf[i] = bfv(x_bf[i]);

    // the gate/up gemm reads one row per local slot, so stage the item's rows in member order:
    // x_item[first + r] = x[member / TOPK]
    const x_item = try gpa.alloc(u16, @as(usize, pairs) * HID);
    defer gpa.free(x_item);
    for (0..n_items) |i| {
        const first = items_h[3 * i + 1];
        for (0..items_h[3 * i + 2]) |r| {
            const pr = mem_h[first + r];
            @memcpy(x_item[(first + r) * HID ..][0..HID], x_bf[(pr / TOPK) * HID ..][0..HID]);
        }
    }
    const d_xitem = try d.upload(std.mem.sliceAsBytes(x_item));

    // one rmap for the whole dispatch: rmap_all[first + r] = the pair index of that row, so the
    // down gemm for an item reads rmap_all + first and no per-item upload happens in the loop
    const rmap_all = try gpa.alloc(u32, pairs);
    defer gpa.free(rmap_all);
    for (0..pairs) |q| {
        const p = mem_h[q];
        rmap_all[q] = @intCast((p / TOPK) * SLOTS + (p % TOPK));
    }
    const d_rmap_all = try d.upload(std.mem.sliceAsBytes(rmap_all));

    const d_gu = try d.upload(std.mem.sliceAsBytes(gu_h));
    const d_dn = try d.upload(std.mem.sliceAsBytes(dn_h));
    const d_act = try d.alloc(@as(usize, rows) * MOE * 2);
    const d_g = try d.alloc(@as(usize, rows) * MOE * 4);
    const d_u = try d.alloc(@as(usize, rows) * MOE * 4);
    const d_ey = try d.alloc(@as(usize, rows) * SLOTS * HID * 4);
    const rmap_local = try gpa.alloc(u32, rows);
    defer gpa.free(rmap_local);
    for (rmap_local, 0..) |*r, i| r.* = @intCast(i);
    const d_rmap_local = try d.upload(std.mem.sliceAsBytes(rmap_local));
    const k_gemm = try d.kernelLanes(&kb.route, "fn_bf16_gemm", 128);
    const k_swi = try d.kernelLanes(&kb.route, "fn_swiglu", 128);

    t0 = nowNs();
    for (0..n_items) |i| {
        const first = items_h[3 * i + 1];
        const cnt = items_h[3 * i + 2];
        const gu = @as([*]u8, @ptrCast(d_gu)) + i * 2 * MOE * HID * 2;
        // gate and up on the item's rows (local row order), then SwiGLU, then down onto the pair slots
        const xi = @as([*]u8, @ptrCast(d_xitem)) + first * HID * 2;
        try launchGemm(d, k_gemm, @ptrCast(xi), HID, @ptrCast(gu), d_rmap_local, d_g, MOE, HID, cnt);
        try launchGemm(d, k_gemm, @ptrCast(xi), HID, @ptrCast(gu + MOE * HID * 2), d_rmap_local, d_u, MOE, HID, cnt);
        try d.launch(k_swi, .{ .x = (cnt * MOE + 127) / 128 }, .{ d_g, d_u, d_act, cnt * MOE }, null);
        const dn = @as([*]u8, @ptrCast(d_dn)) + i * HID * MOE * 2;
        const drm = @as([*]u8, @ptrCast(d_rmap_all)) + first * 4;
        try launchGemm(d, k_gemm, d_act, MOE, @ptrCast(dn), @ptrCast(drm), d_ey, HID, MOE, cnt);
        if (env("TF_FN_SYNC") != null) try d.sync();
        if (i == 0 and env("TF_FN_DBG") != null) {
            try d.sync();
            const gg = try gpa.alloc(f32, cnt * MOE);
            defer gpa.free(gg);
            const uu = try gpa.alloc(f32, cnt * MOE);
            defer gpa.free(uu);
            const aa = try gpa.alloc(u16, cnt * MOE);
            defer gpa.free(aa);
            try d.readBack(d_g, std.mem.sliceAsBytes(gg));
            try d.readBack(d_u, std.mem.sliceAsBytes(uu));
            try d.readBack(d_act, std.mem.sliceAsBytes(aa));
            const wgd = ws[0];
            const wud = ws[1];
            var wg_d: f64 = 0;
            var wu_d: f64 = 0;
            var wa_d: f64 = 0;
            var rg: f64 = 0;
            for (0..cnt) |r| {
                for (0..MOE) |nn| {
                    var a: f64 = 0;
                    var b: f64 = 0;
                    const row0 = mem_h[items_h[1] + r] / TOPK;
                    for (0..HID) |kk| {
                        const xv = xref_bf[row0 * HID + kk];
                        a += xv * bfv(wgd[nn * HID + kk]);
                        b += xv * bfv(wud[nn * HID + kk]);
                    }
                    wg_d = @max(wg_d, @abs(@as(f64, gg[r * MOE + nn]) - a));
                    wu_d = @max(wu_d, @abs(@as(f64, uu[r * MOE + nn]) - b));
                    rg = @max(rg, @abs(a));
                    const sv = a / (1.0 + std.math.exp(-a));
                    wa_d = @max(wa_d, @abs(bfv(aa[r * MOE + nn]) - rbf(sv * b)));
                }
            }
            std.debug.print("  dbg item0 (expert {d}, cnt {d}): |g| max {e:.3}, g diff {e:.3}, u diff {e:.3}, act diff {e:.3}\n", .{ items_h[0], cnt, rg, wg_d, wu_d, wa_d });
            std.debug.print("  dbg g[0..4] dev {any} ref-ish\n", .{gg[0..4]});
        }
    }
    try d.sync();
    const gemm_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    std.debug.print("  expert path: {d} items x (gate+up+swiglu+down) in {d:.0} ms\n", .{ n_items, gemm_ms });

    // slot 10 (shared expert) is zero for this stage: the MXFP8 shared expert is S5
    const ey_h = try gpa.alloc(f32, rows * SLOTS * HID);
    defer gpa.free(ey_h);
    try d.readBack(d_ey, std.mem.sliceAsBytes(ey_h));
    for (0..rows) |r| @memset(ey_h[(r * SLOTS + TOPK) * HID ..][0..HID], 0);

    // 4. combine with the residual and the next RMSNorm (hc_norm stream 0 as the norm weight)
    var name: [160]u8 = undefined;
    const hc = try ck.get(try std.fmt.bufPrint(&name, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{layer}));
    const hcf = std.mem.bytesAsSlice(f32, hc.bytes[0 .. 4 * 4 * HID]);
    const w_h = try gpa.alloc(u16, HID);
    defer gpa.free(w_h);
    for (0..HID) |i| w_h[i] = toBf(hcf[i]);

    const bx = try gpa.alloc(u16, rows * HID);
    defer gpa.free(bx);
    @memcpy(bx, x_bf);
    const d_bx = try d.upload(std.mem.sliceAsBytes(bx));
    const d_w = try d.upload(std.mem.sliceAsBytes(w_h));
    const d_y = try d.alloc(rows * HID * 2);
    const d_ey2 = try d.upload(std.mem.sliceAsBytes(ey_h));
    const d_wts = try d.upload(std.mem.sliceAsBytes(wts_h));
    try launchCombine(d, try d.kernelLanes(&kb.route, "fn_combine", 128), d_bx, d_ey2, d_wts, d_w, d_y, @intCast(rows));
    try d.sync();
    const y_h = try gpa.alloc(u16, rows * HID);
    defer gpa.free(y_h);
    try d.readBack(d_y, std.mem.sliceAsBytes(y_h));

    // 5. the fp64 reference for the whole block
    const gate_f = try gpa.alloc(f64, NEP * HID);
    defer gpa.free(gate_f);
    for (gate_h, 0..) |v, i| gate_f[i] = f16v(v);
    var worst_log: f64 = 0;
    var worst_w: f64 = 0;
    var worst_ey: f64 = 0;
    var worst_y: f64 = 0;
    var sq_ey: f64 = 0;
    var sq_y: f64 = 0;
    var picks_diff: usize = 0;
    var big_ey: usize = 0;
    var worst_at: struct { pair: usize = 0, col: usize = 0, dev: f32 = 0, ref: f64 = 0, expert: u32 = 0 } = .{};
    var w_bad: usize = 0;
    const pair_diff = try gpa.alloc(f64, rows * TOPK);
    defer gpa.free(pair_diff);
    @memset(pair_diff, 0);
    const xref = try gpa.alloc(f64, rows * HID);
    defer gpa.free(xref);
    for (0..rows * HID) |i| xref[i] = f16v(x_h[i]);

    for (0..rows) |r| {
        // logits in fp64, top-10 by value desc / id asc
        const logr = try gpa.alloc(f64, NE);
        defer gpa.free(logr);
        @memset(logr, 0);
        for (0..HID) |kk| {
            const xv = xref[r * HID + kk];
            if (xv == 0) continue;
            for (0..NE) |e| logr[e] += xv * gate_f[e * HID + kk];
        }
        var best: [TOPK]f64 = @splat(-std.math.inf(f64));
        var besti: [TOPK]u32 = @splat(0);
        for (0..NE) |e| {
            var slot: usize = TOPK;
            for (0..TOPK) |i| {
                if (logr[e] > best[i]) {
                    slot = i;
                    break;
                }
            }
            if (slot < TOPK) {
                var j: usize = TOPK - 1;
                while (j > slot) : (j -= 1) {
                    best[j] = best[j - 1];
                    besti[j] = besti[j - 1];
                }
                best[slot] = logr[e];
                besti[slot] = @intCast(e);
            }
        }
        for (0..TOPK) |i| {
            if (picks_h[r * SLOTS + i] != besti[i]) picks_diff += 1;
            worst_log = @max(worst_log, @abs(logr[besti[i]] - logr[picks_h[r * SLOTS + i]]));
        }
        // fp32 softmax over the selected set, in rank order
        var ex: [TOPK]f32 = undefined;
        var tot: f32 = 0;
        const top32: f32 = @floatCast(best[0]);
        for (0..TOPK) |i| {
            ex[i] = std.math.exp(@as(f32, @floatCast(best[i])) - top32);
            tot += ex[i];
        }
        for (0..TOPK) |i| {
            const wr = ex[i] / tot;
            const wdiff = @abs(wr - wts_h[r * SLOTS + i]);
            worst_w = @max(worst_w, @as(f64, wdiff));
            if (wdiff > 1e-6) w_bad += 1;
        }
        // expert outputs in fp64 from the dequantized bf16 weights
        for (0..TOPK) |j| {
            const e = picks_h[r * SLOTS + j];
            const pair = r * TOPK + j;
            // find the item slot for this expert
            var slot: usize = 0;
            for (0..n_items) |i| {
                if (items_h[3 * i] == e) slot = i;
            }
            const wg = ws[slot * 3];
            const wu = ws[slot * 3 + 1];
            const wd = ws[slot * 3 + 2];
            const g = try gpa.alloc(f64, MOE);
            defer gpa.free(g);
            const u = try gpa.alloc(f64, MOE);
            defer gpa.free(u);
            for (0..MOE) |nn| {
                var a: f64 = 0;
                var b: f64 = 0;
                for (0..HID) |kk| {
                    const xv = xref_bf[r * HID + kk];
                    a += xv * bfv(wg[nn * HID + kk]);
                    b += xv * bfv(wu[nn * HID + kk]);
                }
                g[nn] = a;
                u[nn] = b;
            }
            const act = try gpa.alloc(f64, MOE);
            defer gpa.free(act);
            for (0..MOE) |nn| {
                const gv = g[nn];
                const sv = gv / (1.0 + std.math.exp(-gv));
                act[nn] = rbf(sv * u[nn]);
            }
            const dev_row = ey_h[((pair / TOPK) * SLOTS + pair % TOPK) * HID ..][0..HID];
            var sq: f64 = 0;
            for (0..HID) |nn| {
                var a: f64 = 0;
                for (0..MOE) |kk| a += act[kk] * bfv(wd[nn * MOE + kk]);
                sq += a * a;
                const dd = @abs(@as(f64, dev_row[nn]) - a);
                pair_diff[pair] = @max(pair_diff[pair], dd);
                if (dd > worst_ey) {
                    worst_ey = dd;
                    worst_at = .{ .pair = pair, .col = nn, .dev = dev_row[nn], .ref = a, .expert = e };
                }
                sq_ey += a * a;
                if (dd > 0.1) big_ey += 1;
            }
        }
        // combine + norm in fp64, mirroring the kernel's rounding steps
        const xrow = try gpa.alloc(f64, HID);
        defer gpa.free(xrow);
        for (0..HID) |i| {
            var acc: f64 = 0;
            for (0..SLOTS) |kk| acc += @as(f64, wts_h[r * SLOTS + kk]) * @as(f64, ey_h[(r * SLOTS + kk) * HID + i]);
            xrow[i] = rbf(bfv(bx[r * HID + i]) + rbf(acc));
        }
        var ss: f64 = 0;
        for (0..HID) |i| ss += xrow[i] * xrow[i];
        const scale = 1.0 / std.math.sqrt(ss / @as(f64, @floatFromInt(HID)) + @as(f64, EPS));
        for (0..HID) |i| {
            const yv = rbf(xrow[i] * scale * bfv(w_h[i]));
            sq_y += yv * yv;
            worst_y = @max(worst_y, @abs(bfv(y_h[r * HID + i]) - yv));
        }
    }
    // coverage: every routed pair must have been written by the down gemm
    var covered = try gpa.alloc(u8, rows * TOPK);
    defer gpa.free(covered);
    @memset(covered, 0);
    var sum_cnt: usize = 0;
    for (0..n_items) |i| {
        sum_cnt += items_h[3 * i + 2];
        for (0..items_h[3 * i + 2]) |r| covered[mem_h[items_h[3 * i + 1] + r]] = 1;
    }
    var n_cov: usize = 0;
    for (covered) |v| n_cov += v;
    var huge: usize = 0;
    var sq_dev: f64 = 0;
    for (0..rows * TOPK) |pair| {
        for (0..HID) |nn| {
            const v = @as(f64, ey_h[((pair / TOPK) * SLOTS + pair % TOPK) * HID + nn]);
            sq_dev += v * v;
            if (@abs(v) > 1e4) huge += 1;
        }
    }
    std.debug.print("  plan coverage: {d}/{d} pairs, sum(counts) = {d}/{d}; ey rms(device) {e:.3}, entries > 1e4: {d}\n", .{ n_cov, rows * TOPK, sum_cnt, pairs, std.math.sqrt(sq_dev / @as(f64, @floatFromInt(rows * TOPK * HID))), huge });
    std.debug.print("  parity vs fp64 reference:\n", .{});
    std.debug.print("    picks: {d} of {d} slots differ; worst logit gap at a pick {e:.2}\n", .{ picks_diff, rows * TOPK, worst_log });
    std.debug.print("    weights: {d} of {d} above 1e-6, worst max-abs {e:.3}\n", .{ w_bad, rows * TOPK, worst_w });
    std.debug.print("    expert out (ey): worst max-abs/rms {e:.3}, {d} entries off by >0.1\n", .{ worst_ey / std.math.sqrt(sq_ey / @as(f64, @floatFromInt(rows * TOPK * HID))), big_ey });
    std.debug.print("      worst at pair {d} (row {d} slot {d}, expert {d}) col {d}: dev {e:.4} ref {e:.4}\n", .{ worst_at.pair, worst_at.pair / TOPK, worst_at.pair % TOPK, worst_at.expert, worst_at.col, worst_at.dev, worst_at.ref });
    // where in the row the worst pair goes wrong: recompute it and list the bad columns
    {
        const wp = worst_at.pair;
        const e = worst_at.expert;
        var owner: usize = 0;
        var owner_e: u32 = 0;
        for (0..n_items) |i| {
            for (0..items_h[3 * i + 2]) |r| {
                if (mem_h[items_h[3 * i + 1] + r] == wp) {
                    owner = i;
                    owner_e = items_h[3 * i];
                }
            }
        }
        var slot: usize = 0;
        for (0..n_items) |i| {
            if (items_h[3 * i] == e) slot = i;
        }
        std.debug.print("      pair {d}: pick says expert {d} (item {d}), plan says item {d} expert {d}\n", .{ wp, e, slot, owner, owner_e });
        const wg = ws[slot * 3];
        const wu = ws[slot * 3 + 1];
        const wd = ws[slot * 3 + 2];
        const r = wp / TOPK;
        const act = try gpa.alloc(f64, MOE);
        defer gpa.free(act);
        for (0..MOE) |nn| {
            var a: f64 = 0;
            var b: f64 = 0;
            for (0..HID) |kk| {
                const xv = xref_bf[r * HID + kk];
                a += xv * bfv(wg[nn * HID + kk]);
                b += xv * bfv(wu[nn * HID + kk]);
            }
            const sv = a / (1.0 + std.math.exp(-a));
            act[nn] = rbf(sv * b);
        }
        var shown: usize = 0;
        var nbad: usize = 0;
        for (0..HID) |nn| {
            var a: f64 = 0;
            for (0..MOE) |kk| a += act[kk] * bfv(wd[nn * MOE + kk]);
            const dd = @abs(@as(f64, ey_h[((wp / TOPK) * SLOTS + wp % TOPK) * HID + nn]) - a);
            if (dd > 0.1) {
                nbad += 1;
                if (shown < 12) {
                    std.debug.print("        bad col {d}: dev {e:.4} ref {e:.4}\n", .{ nn, ey_h[((wp / TOPK) * SLOTS + wp % TOPK) * HID + nn], a });
                    shown += 1;
                }
            }
        }
        std.debug.print("      pair {d}: {d} of {d} columns off by >0.1\n", .{ wp, nbad, HID });
        // and the same row through the plan's own expert, to see whether the plan or the pick won
        if (owner_e != e) {
            const wg2 = ws[owner * 3];
            const wu2 = ws[owner * 3 + 1];
            const wd2 = ws[owner * 3 + 2];
            var mx: f64 = 0;
            const act2 = try gpa.alloc(f64, MOE);
            defer gpa.free(act2);
            for (0..MOE) |nn| {
                var a: f64 = 0;
                var b: f64 = 0;
                for (0..HID) |kk| {
                    const xv = xref_bf[r * HID + kk];
                    a += xv * bfv(wg2[nn * HID + kk]);
                    b += xv * bfv(wu2[nn * HID + kk]);
                }
                act2[nn] = rbf((a / (1.0 + std.math.exp(-a))) * b);
            }
            for (0..HID) |nn| {
                var a: f64 = 0;
                for (0..MOE) |kk| a += act2[kk] * bfv(wd2[nn * MOE + kk]);
                mx = @max(mx, @abs(@as(f64, ey_h[((wp / TOPK) * SLOTS + wp % TOPK) * HID + nn]) - a));
            }
            std.debug.print("      device vs ref through the plan's expert {d}: worst {e:.4}\n", .{ owner_e, mx });
        }
    }
    // targeted: re-run the worst pair's item alone and dump its g/act/rmap for that local row
    {
        const wp = worst_at.pair;
        var owner: usize = 0;
        var lrow: usize = 0;
        for (0..n_items) |i| {
            for (0..items_h[3 * i + 2]) |r| {
                if (mem_h[items_h[3 * i + 1] + r] == wp) {
                    owner = i;
                    lrow = r;
                }
            }
        }
        const first = items_h[3 * owner + 1];
        const cnt = items_h[3 * owner + 2];
        const rm = try gpa.alloc(u32, cnt);
        defer gpa.free(rm);
        for (0..cnt) |r| rm[r] = mem_h[first + r];
        const drm2 = @as([*]u8, @ptrCast(d_rmap_all)) + first * 4;
        const ey2 = try d.alloc(@as(usize, rows) * SLOTS * HID * 4);
        const xi = @as([*]u8, @ptrCast(d_xitem)) + first * HID * 2;
        const gu = @as([*]u8, @ptrCast(d_gu)) + owner * 2 * MOE * HID * 2;
        const dn = @as([*]u8, @ptrCast(d_dn)) + owner * HID * MOE * 2;
        try launchGemm(d, k_gemm, @ptrCast(xi), HID, @ptrCast(gu), d_rmap_local, d_g, MOE, HID, cnt);
        try launchGemm(d, k_gemm, @ptrCast(xi), HID, @ptrCast(gu + MOE * HID * 2), d_rmap_local, d_u, MOE, HID, cnt);
        try d.launch(k_swi, .{ .x = (cnt * MOE + 127) / 128 }, .{ d_g, d_u, d_act, cnt * MOE }, null);
        try launchGemm(d, k_gemm, d_act, MOE, @ptrCast(dn), @ptrCast(drm2), ey2, HID, MOE, cnt);
        try d.sync();
        const gg = try gpa.alloc(f32, cnt * MOE);
        defer gpa.free(gg);
        const aa = try gpa.alloc(u16, cnt * MOE);
        defer gpa.free(aa);
        const ee = try gpa.alloc(f32, @as(usize, rows) * SLOTS * HID);
        defer gpa.free(ee);
        try d.readBack(d_g, std.mem.sliceAsBytes(gg));
        try d.readBack(d_act, std.mem.sliceAsBytes(aa));
        try d.readBack(ey2, std.mem.sliceAsBytes(ee));
        var z: usize = 0;
        for (0..HID) |c| {
            if (ee[((wp / TOPK) * SLOTS + wp % TOPK) * HID + c] == 0.0) z += 1;
        }
        std.debug.print("    rerun item {d} (expert {d} cnt {d} first {d} lrow {d}): rmap {any}, g[lrow][0..3] {any}, act[lrow][0..3] {any}, zeros in ey row {d}/{d}\n", .{
            owner, items_h[3 * owner], cnt, first, lrow, rm, gg[lrow * MOE ..][0..3], aa[lrow * MOE ..][0..3], z, HID,
        });
    }
    std.debug.print("      items whose worst pair diff > 0.1:\n", .{});
    for (0..n_items) |i| {
        var mx: f64 = 0;
        var bad: usize = 0;
        var bp: usize = 0;
        var lr: usize = 0;
        for (0..items_h[3 * i + 2]) |r| {
            const p = mem_h[items_h[3 * i + 1] + r];
            const pd = pair_diff[p];
            if (pd > mx) {
                mx = pd;
                bp = p;
                lr = r;
            }
            if (pd > 0.1) bad += 1;
        }
        if (mx > 0.1) {
            var z: usize = 0;
            for (0..HID) |c| {
                if (ey_h[((bp / TOPK) * SLOTS + bp % TOPK) * HID + c] == 0.0) z += 1;
            }
            std.debug.print("        item {d}: expert {d} cnt {d} first {d}, worst {e:.3} at pair {d} (lrow {d}), bad pairs {d}, zeros in dev row {d}/{d}\n", .{ i, items_h[3 * i], items_h[3 * i + 2], items_h[3 * i + 1], mx, bp, lr, bad, z, HID });
        }
    }
    std.debug.print("    block y (post-norm): worst max-abs/rms {e:.3}, y rms {e:.3}, residual rms {e:.3}, zeros {d}\n", .{
        worst_y / std.math.sqrt(sq_y / @as(f64, @floatFromInt(rows * HID))),
        std.math.sqrt(sq_y / @as(f64, @floatFromInt(rows * HID))),
        blk: {
            var ss: f64 = 0;
            for (bx) |v| {
                const fv = bfv(v);
                ss += fv * fv;
            }
            break :blk std.math.sqrt(ss / @as(f64, @floatFromInt(rows * HID)));
        },
        blk: {
            var z: usize = 0;
            for (y_h) |v| {
                if (v == 0) z += 1;
            }
            break :blk z;
        },
    });
    if (env("TF_FN_DUMP")) |dp| {
        var buf: [512]u8 = undefined;
        try writeFile(try std.fmt.bufPrintSentinel(&buf, "{s}.y", .{dp}, 0), std.mem.sliceAsBytes(y_h));
        try writeFile(try std.fmt.bufPrintSentinel(&buf, "{s}.pick", .{dp}, 0), std.mem.sliceAsBytes(picks_h));
        try writeFile(try std.fmt.bufPrintSentinel(&buf, "{s}.wts", .{dp}, 0), std.mem.sliceAsBytes(wts_h));
        std.debug.print("  dumped {s}.{{y,pick,wts}}\n", .{dp});
    }
    std.debug.print("  device bytes: {d:.2} MB resident\n", .{@as(f64, @floatFromInt(d.allocated)) / 1e6});
}


// ---------------------------------------------------------------- probe: what the logits kernel really computes

fn modeProbe(d: *Dev) !void {
    const rows: u32 = 16;
    const gate_h = try gpa.alloc(u16, NEP * HID);
    defer gpa.free(gate_h);
    const x_h = try gpa.alloc(u16, @as(usize, rows) * HID);
    defer gpa.free(x_h);
    const one: u16 = @bitCast(@as(f16, 1.0));
    const k_log = try d.kernelLanes(&kb.route, "fn_route_logits", 128);
    const gate = try d.upload(std.mem.sliceAsBytes(gate_h));
    const xdev = try d.upload(std.mem.sliceAsBytes(x_h));
    const logits = try d.alloc(@as(usize, rows) * NEP * 4);
    const out = try gpa.alloc(f32, @as(usize, rows) * NEP);
    defer gpa.free(out);

    // probe A: every gate entry 1, every input 1 -> every logit must be 2560
    @memset(gate_h, one);
    @memset(x_h, one);
    try d.copyIn(gate, std.mem.sliceAsBytes(gate_h));
    try d.copyIn(xdev, std.mem.sliceAsBytes(x_h));
    try launchLogits(d, k_log, xdev, HID, rows, gate, NE, NEP, HID, logits);
    try d.sync();
    try d.readBack(logits, std.mem.sliceAsBytes(out));
    var n_ok: usize = 0;
    for (0..rows) |r| {
        for (0..NE) |e| {
            if (out[r * NEP + e] == 2560.0) n_ok += 1;
        }
    }
    std.debug.print("probe A (all ones): {d}/{d} logits == 2560\n", .{ n_ok, @as(usize, rows) * NE });
    std.debug.print("  row0 e0..15: {any}\n", .{out[0..16]});
    std.debug.print("  row0 e64..79: {any}\n", .{out[64..80]});
    std.debug.print("  row0 e128..143: {any}\n", .{out[128..144]});
    std.debug.print("  row1 e0..7: {any}\n", .{out[NEP..][0..8]});

    // probe B: gate[e][k] = 1 only at k == e, x[r][k] = k*0.001 -> logit[e] = 0.001*e
    for (0..NEP) |e| {
        for (0..HID) |kk| gate_h[e * HID + kk] = if (kk == e % HID) one else 0;
    }
    for (0..rows) |r| {
        for (0..HID) |kk| x_h[r * HID + kk] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(kk)) * 0.001)));
    }
    try d.copyIn(gate, std.mem.sliceAsBytes(gate_h));
    try d.copyIn(xdev, std.mem.sliceAsBytes(x_h));
    try launchLogits(d, k_log, xdev, HID, rows, gate, NE, NEP, HID, logits);
    try d.sync();
    try d.readBack(logits, std.mem.sliceAsBytes(out));
    var n_b: usize = 0;
    for (0..NE) |e| {
        const want: f32 = @as(f32, @floatFromInt(e)) * 0.001;
        if (@abs(out[e] - want) < 0.0006) n_b += 1;
    }
    std.debug.print("probe B (one-hot gate): {d}/{d} logits == 0.001*e\n", .{ n_b, NE });
    std.debug.print("  e0..15: {any}\n", .{out[0..16]});
    std.debug.print("  e64..79: {any}\n", .{out[64..80]});
    std.debug.print("  e504..511: {any}\n", .{out[504..512]});
}

// ---------------------------------------------------------------- main

pub fn main() !void {
    const mode = env("TF_FN_MODE") orelse "all";
    const ckpt_path = env("TF_FN_CKPT") orelse "/data/hf/Qwen3.8-Flash-Next-FP4-Local";
    const acts_path = env("TF_FN_ACTS") orelse "fn-s1-acts.bin";
    const layer = envU32("TF_FN_LAYER", 0);
    const rows = envU32("TF_FN_ROWS", 1024);
    const dev_id: u32 = blk: {
        const s = env("TF_FN_DEV") orelse break :blk 0xe223;
        break :blk std.fmt.parseInt(u32, s, 0) catch 0xe223;
    };

    var d = Dev.init(dev_id) catch return;
    defer d.deinit();

    var ck = try Checkpoint.open(ckpt_path);
    defer ck.deinit();
    std.debug.print("checkpoint: {d} tensors\n", .{ck.tensors.items.len});

    if (std.mem.eql(u8, mode, "probe")) try modeProbe(&d);
    if (std.mem.eql(u8, mode, "route") or std.mem.eql(u8, mode, "all")) try modeRoute(&d, &ck, layer, rows);
    if (std.mem.eql(u8, mode, "plan") or std.mem.eql(u8, mode, "all")) try modePlan(&d, &ck, layer, rows);
    if (std.mem.eql(u8, mode, "combine") or std.mem.eql(u8, mode, "all")) try modeCombine(&d, 16, HID);
    if (std.mem.eql(u8, mode, "bf16") or std.mem.eql(u8, mode, "all")) try modeBf16(&d, &ck, layer);
    if (std.mem.eql(u8, mode, "e2e") or std.mem.eql(u8, mode, "all")) try modeE2E(&d, &ck, acts_path, layer);
    if (PLAN_FAIL) {
        std.debug.print("PLAN COVERAGE: FAIL\n", .{});
        std.process.exit(2);
    }
}

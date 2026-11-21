//! Standalone projection-GEMM probe (mode `probe`): one kernel, one shape, per-launch timings.
//! Q4_PROBE_KERNEL = gemv | gemv8 | gemm32 | gemm_bf16 | gemm_f16; Q4_PROBE_ROWS, Q4_PROBE_N,
//! Q4_PROBE_K, Q4_PROBE_CHUNK, Q4_PROBE_OUT (0 f32 / 1 bf16 / 2 fp16), Q4_PROBE_YLD.
//! gemm_bf16 / gemm_f16 run one full-N launch and check it against an fp64 host dot.
const std = @import("std");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const ze = @import("ze");

const gpa = std.heap.page_allocator;

const Timespec = extern struct { sec: i64, nsec: i64 };
extern "c" fn clock_gettime(clk: c_int, ts: *Timespec) c_int;

/// Monotonic nanoseconds (CLOCK_MONOTONIC = 1); std.time has no Timer in this Zig.
fn nowNs() i64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(1, &ts);
    return ts.sec * 1_000_000_000 + ts.nsec;
}

fn envInt(name: [*:0]const u8, dflt: usize) usize {
    const v = std.c.getenv(name) orelse return dflt;
    const s = std.mem.span(v);
    return std.fmt.parseInt(usize, s, 10) catch dflt;
}

/// fp64 dot of the two planes as the GEMM's own input type.
fn dotF(comptime fp16: bool, x: []const u16, w: []const u16) f64 {
    var acc: @Vector(8, f64) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        var xv: @Vector(8, f64) = undefined;
        var wv: @Vector(8, f64) = undefined;
        inline for (0..8) |j| {
            xv[j] = @floatCast(if (fp16) ck.f16ToF32(x[i + j]) else ck.bf16ToF32(x[i + j]));
            wv[j] = @floatCast(if (fp16) ck.f16ToF32(w[i + j]) else ck.bf16ToF32(w[i + j]));
        }
        acc += xv * wv;
    }
    return @reduce(.Add, acc);
}

pub fn run() !void {
    const kernel: []const u8 = if (std.c.getenv("Q4_PROBE_KERNEL")) |v| std.mem.span(v) else "gemv8";
    const rows = envInt("Q4_PROBE_ROWS", 64);
    const n = envInt("Q4_PROBE_N", 16640);
    const k = envInt("Q4_PROBE_K", 2560);
    var chunk = envInt("Q4_PROBE_CHUNK", 256);
    if (chunk == 0) chunk = n;
    const out_mode: i32 = @intCast(envInt("Q4_PROBE_OUT", 0));
    const yld = envInt("Q4_PROBE_YLD", n);
    const fp16 = std.mem.eql(u8, kernel, "gemm_f16");

    var d = try dv.Dev.open();
    defer d.deinit();

    std.debug.print("probe: {s} rows {d} n {d} k {d} chunk {d} out {d} yld {d}\n", .{ kernel, rows, n, k, chunk, out_mode, yld });

    // 64 rows always: gemm32 tiles 32 rows and the DPAS GEMM 64 rows a group, so a shorter buffer
    // would be read past its end.
    const pad_rows: usize = @max(rows, 64);
    const xh = try gpa.alloc(u16, pad_rows * k);
    defer gpa.free(xh);
    const wh = try gpa.alloc(u16, n * k);
    defer gpa.free(wh);
    var seed: u64 = 0x1234_5678;
    for (xh, 0..) |*v, i| {
        seed = seed *% 6364136223846793005 +% 1442695040888963407;
        const f: f32 = @as(f32, @floatFromInt((seed >> 40) & 0x3ff)) / 512.0 - 1.0 + @as(f32, @floatFromInt(i % 7)) * 0.01;
        v.* = if (fp16) ck.f32ToF16(f) else ck.toBf16(f);
    }
    for (wh, 0..) |*v, i| {
        seed = seed *% 6364136223846793005 +% 1442695040888963407;
        const f: f32 = @as(f32, @floatFromInt((seed >> 40) & 0x3ff)) / 1024.0 - 0.5 + @as(f32, @floatFromInt(i % 11)) * 0.002;
        v.* = if (fp16) ck.f32ToF16(f) else ck.toBf16(f);
    }

    const x = try d.alloc(pad_rows * k * 2);
    const w = try d.alloc(n * k * 2);
    const y = try d.alloc(pad_rows * yld * (if (out_mode == 0) @as(usize, 4) else 2));
    try d.copyIn(x, std.mem.sliceAsBytes(xh));
    try d.copyIn(w, std.mem.sliceAsBytes(wh));

    var total_ns: i64 = 0;
    var launches: usize = 0;
    if (std.mem.startsWith(u8, kernel, "gemm_")) {
        const reps = envInt("Q4_PROBE_REP", 1);
        var best: i64 = std.math.maxInt(i64);
        var first: i64 = 0;
        for (0..reps) |i| {
            const t1 = nowNs();
            if (fp16) {
                try dv.gemmF16(&d, x, w, y, rows, n, k, out_mode, yld);
            } else {
                try dv.gemmBf16(&d, x, w, y, rows, n, k, out_mode, yld);
            }
            d.sync() catch |e| {
                std.debug.print("probe: sync failed: {s}\n", .{@errorName(e)});
                return e;
            };
            const dt = nowNs() - t1;
            if (i == 0) first = dt else best = @min(best, dt);
        }
        total_ns = if (reps > 1) best else first;
        std.debug.print("  first {d:.1} us, best {d:.1} us of {d} reps\n", .{
            @as(f64, @floatFromInt(first)) / 1000.0, @as(f64, @floatFromInt(best)) / 1000.0, reps,
        });
        launches = 1;
        const buf = try gpa.alloc(u8, pad_rows * yld * 4);
        defer gpa.free(buf);
        try d.read(y, buf[0 .. pad_rows * yld * (if (out_mode == 0) @as(usize, 4) else 2)]);
        const yf32 = std.mem.bytesAsSlice(f32, buf[0 .. pad_rows * yld * 4]);
        const yu16 = std.mem.bytesAsSlice(u16, buf[0 .. pad_rows * yld * 2]);
        var max_abs: f64 = 0;
        var max_rel: f64 = 0;
        var mag: f64 = 0;
        const rr = [_]usize{ 0, 1, 7, 8, 31, 32, 63 };
        const cc = [_]usize{ 0, 1, 15, 16, 63, 64, n / 2, n - 1, n - 17 };
        for (rr) |r| {
            if (r >= rows) continue;
            for (cc) |c| {
                if (c >= n) continue;
                const ref = if (fp16) dotF(true, xh[r * k ..][0..k], wh[c * k ..][0..k]) else dotF(false, xh[r * k ..][0..k], wh[c * k ..][0..k]);
                const got: f64 = switch (out_mode) {
                    0 => yf32[r * yld + c],
                    1 => ck.bf16ToF32(yu16[r * yld + c]),
                    else => ck.f16ToF32(yu16[r * yld + c]),
                };
                max_abs = @max(max_abs, @abs(got - ref));
                max_rel = @max(max_rel, @abs(got - ref) / @max(@abs(ref), 1e-9));
                mag = @max(mag, @abs(ref));
            }
        }
        std.debug.print("  check: max_abs {e:.3} max_rel {e:.3} |ref|max {e:.3}\n", .{ max_abs, max_rel, mag });
    } else {
        var c: usize = 0;
        while (c < n) : (c += chunk) {
            const m = @min(chunk, n - c);
            const t0 = nowNs();
            if (std.mem.eql(u8, kernel, "gemv")) {
                try dv.gemv(&d, x, dv.off(w, c * k * 2), y, rows, m, k, 0, 0, out_mode, c, yld);
            } else if (std.mem.eql(u8, kernel, "gemv8")) {
                try dv.gemv8(&d, x, dv.off(w, c * k * 2), y, rows, m, k, 0, 0, out_mode, c, yld);
            } else {
                try dv.gemm32(&d, x, dv.off(w, c * k * 2), y, rows, m, k, 0, 0, out_mode, c, yld);
            }
            d.sync() catch |e| {
                std.debug.print("probe: sync failed at col {d} after {d} launches: {s}\n", .{ c, launches, @errorName(e) });
                return e;
            };
            const ns = nowNs() - t0;
            total_ns += ns;
            launches += 1;
            const wbytes: f64 = @floatFromInt(m * k * 2);
            std.debug.print("probe: cols [{d},{d}) {d:.3} ms  weight {d:.1} GB/s\n", .{ c, c + m, @as(f64, @floatFromInt(ns)) / 1e6, wbytes / (@as(f64, @floatFromInt(ns)) / 1e9) / 1e9 });
        }
    }

    const nsf: f64 = @floatFromInt(@max(total_ns, 1));
    const bytes: f64 = @floatFromInt(n * k * 2 + rows * k * 2 + rows * n * (if (out_mode == 0) @as(usize, 4) else 2));
    std.debug.print("  total {d:.1} us over {d} launches -> {d:.1} GB/s, {d:.1} GFLOP/s\n", .{
        nsf / 1000.0, launches, bytes / nsf, 2.0 * @as(f64, @floatFromInt(rows * n * k)) / nsf,
    });
}

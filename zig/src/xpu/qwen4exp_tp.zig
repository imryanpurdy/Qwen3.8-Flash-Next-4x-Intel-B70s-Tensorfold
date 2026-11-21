//! TP4's allreduce over a host window: the shape of §5.2's `/dev/shm` block (one slot a rank, one
//! arrival flag a rank), with the same protocol — write your slot, publish, spin for the others,
//! then every rank sums the slots in rank order, so the bits do not depend on who arrived first.
//!
//! The GPU path maps the window in shared memory; here it is a heap block, which is enough for L0
//! to prove the ordering rule and the barrier. Widths: 2560 fp32 for a row-parallel down_proj or an
//! attention/GDN output, 324 for HC's rank-320 mix, 62080 for a vocab shard's logits.
const std = @import("std");

pub const ranks = 4;
pub const hc_width = 324;
pub const hidden_width = 2560;

pub const Window = struct {
    gpa: std.mem.Allocator,
    slots: [ranks][]f32,
    arrived: [ranks]std.atomic.Value(u32),
    width: usize,

    pub fn init(gpa: std.mem.Allocator, width: usize) !Window {
        if (width == 0) return error.UnexpectedTensor;
        var w: Window = .{ .gpa = gpa, .slots = undefined, .arrived = undefined, .width = width };
        for (0..ranks) |r| {
            w.slots[r] = try gpa.alloc(f32, width);
            w.arrived[r] = std.atomic.Value(u32).init(0);
        }
        errdefer for (0..ranks) |r| if (w.slots[r].len != 0) gpa.free(w.slots[r]);
        return w;
    }

    pub fn deinit(w: *Window) void {
        for (w.slots) |s| w.gpa.free(s);
    }

    /// Between requests: every arrival flag back to 0.
    pub fn reset(w: *Window) void {
        for (&w.arrived) |*a| a.store(0, .monotonic);
    }
};

/// This rank's `local` into its slot, then its arrival flag (release: the slot is visible first).
pub fn publish(w: *Window, rank: usize, local: []const f32) !void {
    if (rank >= ranks or local.len != w.width) return error.UnexpectedTensor;
    @memcpy(w.slots[rank], local);
    _ = w.arrived[rank].fetchAdd(1, .release);
}

/// Spin until every rank has published for this round.
pub fn await(w: *Window) void {
    for (&w.arrived) |*a| while (a.load(.acquire) == 0) std.atomic.spinLoopHint();
}

/// `out` = the slots summed in rank order, whatever order they arrived in.
pub fn sum(w: *Window, out: []f32) !void {
    if (out.len != w.width) return error.UnexpectedTensor;
    @memset(out, 0);
    for (0..ranks) |r| {
        for (w.slots[r], out) |v, *o| o.* += v;
    }
}

/// Publish, wait for all 4, then `out` = the slots summed in rank order (the deterministic order
/// the device path uses too).
pub fn allreduce(w: *Window, rank: usize, local: []const f32, out: []f32) !void {
    try publish(w, rank, local);
    await(w);
    try sum(w, out);
}

const t = std.testing;

const Job = struct {
    w: *Window,
    rank: usize,
    local: []const f32,
    out: []f32,
    err: ?anyerror = null,
};

fn run(j: *Job) void {
    allreduce(j.w, j.rank, j.local, j.out) catch |e| {
        j.err = e;
    };
}

test "TP allreduce: 4 threads agree bit-for-bit, three runs in a row, on a 2560-wide row split" {
    const width = hidden_width;
    const in_dim = 2560;
    const q = in_dim / ranks; // 640 columns a rank
    const x = try t.allocator.alloc(f32, in_dim);
    defer t.allocator.free(x);
    const wmat = try t.allocator.alloc(f32, width * in_dim);
    defer t.allocator.free(wmat);
    var state: u32 = 99;
    for (x) |*v| {
        state = state *% 1664525 +% 1013904223;
        v.* = @as(f32, @floatFromInt((state >> 8) & 0xFFFF)) / 65536.0 - 0.5;
    }
    for (wmat) |*v| {
        state = state *% 1664525 +% 1013904223;
        v.* = @as(f32, @floatFromInt((state >> 8) & 0xFFFF)) / 65536.0 - 0.5;
    }

    var win = try Window.init(t.allocator, width);
    defer win.deinit();
    // one buffer a rank: the ranks compute concurrently, so a shared one would race
    var locals: [ranks][]f32 = undefined;
    for (&locals) |*l| l.* = try t.allocator.alloc(f32, width);
    defer for (locals) |l| t.allocator.free(l);
    var outs: [ranks][]f32 = undefined;
    for (&outs) |*o| o.* = try t.allocator.alloc(f32, width);
    defer for (outs) |o| t.allocator.free(o);

    var first: [width]f32 = undefined;
    for (0..3) |run_i| {
        win.reset();
        var jobs: [ranks]Job = undefined;
        var threads: [ranks]std.Thread = undefined;
        for (0..ranks) |r| {
            // rank r owns columns [r*q, (r+1)*q) of the input dimension
            for (0..width) |i| {
                const row = wmat[i * in_dim + r * q ..][0..q];
                var acc: f32 = 0;
                for (row, x[r * q ..][0..q]) |wv, xv| acc += wv * xv;
                locals[r][i] = acc;
            }
            jobs[r] = .{ .w = &win, .rank = r, .local = locals[r], .out = outs[r] };
            threads[r] = try std.Thread.spawn(.{}, run, .{&jobs[r]});
        }
        for (threads) |th| th.join();
        for (jobs) |j| try t.expectEqual(@as(?anyerror, null), j.err);

        // every rank sees the same bits, in rank order
        for (1..ranks) |r| try t.expectEqualSlices(f32, outs[0], outs[r]);
        if (run_i == 0) {
            @memcpy(&first, outs[0]);
        } else try t.expectEqualSlices(f32, &first, outs[0]);
    }

    // against a float64 reference over the whole row: f32 partial sums, 1e-5 of the max magnitude
    var max_abs: f64 = 0;
    var worst: f64 = 0;
    for (0..width) |i| {
        var ref: f64 = 0;
        for (0..in_dim) |j| ref += @as(f64, wmat[i * in_dim + j]) * @as(f64, x[j]);
        max_abs = @max(max_abs, @abs(ref));
        worst = @max(worst, @abs(@as(f64, first[i]) - ref));
    }
    try t.expect(max_abs > 1.0);
    try t.expect(worst <= max_abs * 1e-5);
    std.debug.print("\nTP: 3 runs x 4 threads x {d} rows, worst |f32 - f64| {e} of max {d:.3} (limit {e}), rank order identical across runs\n", .{ width, worst, max_abs, max_abs * 1e-5 });
}

test "TP allreduce: the 324-wide HC partials are published one at a time and summed in rank order" {
    var win = try Window.init(t.allocator, hc_width);
    defer win.deinit();
    var parts: [ranks][hc_width]f32 = undefined;
    var out: [hc_width]f32 = undefined;
    var state: u32 = 7;
    for (&parts) |*p| {
        for (p) |*v| {
            state = state *% 1664525 +% 1013904223;
            v.* = @as(f32, @floatFromInt((state >> 8) & 0xFFFF)) / 65536.0 - 0.5;
        }
    }
    // the barrier is only complete once all four have published; a single-threaded test publishes
    // them in turn, then waits and sums once
    win.reset();
    for (0..ranks) |r| try publish(&win, r, &parts[r]);
    await(&win);
    try sum(&win, &out);
    for (0..hc_width) |i| {
        var ref: f64 = 0;
        for (0..ranks) |r| ref += @as(f64, parts[r][i]);
        try t.expect(@abs(@as(f64, out[i]) - ref) <= 1e-6);
    }
    // a second round over the same window: reset, republish, same bits
    win.reset();
    for (0..ranks) |r| try publish(&win, r, &parts[r]);
    await(&win);
    var again: [hc_width]f32 = undefined;
    try sum(&win, &again);
    try t.expectEqualSlices(f32, &out, &again);

    try t.expectError(error.UnexpectedTensor, publish(&win, ranks, &parts[0]));
    try t.expectError(error.UnexpectedTensor, publish(&win, 0, parts[0][0..323]));
    try t.expectError(error.UnexpectedTensor, sum(&win, out[0..323]));
}

//! TF_SRV_SCAN_VEC=1 (fn-srvs1, off by default): the host draws' top-k scan (pickRow's, xpu_flash_spec.target's)
//! with a 16-lane prefilter. The scalar scan skips an element when the k best are full and it is not above the k-th
//! (`n == k and !(v > vals[k - 1])`) and fails on a non-finite one. A block of 16 is skipped whole only when the k
//! best are full, every lane is finite and every lane is <= the k-th's value: each lane is then one the scalar scan
//! skips too (vals[k - 1] is an f32 value widened to f64, so the f32 compare is the f64 compare, and it does not move
//! inside a block nothing is inserted from). Any other block runs the scalar scan's statements element by element,
//! the tail too. Same vals, ids, n and error, by construction (and the test below, on rows with ties, signed zeros,
//! denormals, NaN and infinities). A sampled 248,320-entry row at top_k 20: 206 -> 34 us on a Zen2 3955WX.
const std = @import("std");

/// TF_SRV_SCAN_VEC: set once by Lanes.initOptions before the lane host starts (never written after: the draw
/// threads only read it).
pub var vec: bool = false;

var ran_n: std.atomic.Value(u64) = .init(0);

/// `row`'s k largest (k in 1..256) into vals / ids, best first, equal values the lower id first; the count kept.
pub fn scanVec(comptime Id: type, row: []const f32, k: usize, vals: *[256]f64, ids: *[256]Id) error{NonfiniteLogits}!usize {
    if (ran_n.fetchAdd(1, .monotonic) == 0) std.debug.print("PATH-RAN srv_scan_vec\n", .{});
    const W = 16;
    const V = @Vector(W, f32);
    const big: V = @splat(std.math.floatMax(f32));
    var n: usize = 0;
    var i: usize = 0;
    while (i < row.len) {
        const end = @min(i + W, row.len);
        if (n == k and end - i == W) {
            const v: V = row[i..][0..W].*;
            const thr: V = @splat(@as(f32, @floatCast(vals[k - 1])));
            // NaN fails both compares; +-inf fails the first: such a block is scanned element by element
            if (@reduce(.And, @abs(v) <= big) and @reduce(.And, v <= thr)) {
                i = end;
                continue;
            }
        }
        while (i < end) : (i += 1) {
            const v: f64 = row[i];
            if (!std.math.isFinite(v)) return error.NonfiniteLogits;
            if (n == k and !(v > vals[k - 1])) continue;
            var j = if (n < k) n else k - 1;
            if (n < k) n += 1;
            while (j > 0 and v > vals[j - 1]) : (j -= 1) {
                vals[j] = vals[j - 1];
                ids[j] = ids[j - 1];
            }
            vals[j] = v;
            ids[j] = @intCast(i);
        }
    }
    return n;
}

/// The scalar scan as pickRow and spec.target write it (the test's reference).
fn scanScalar(comptime Id: type, row: []const f32, k: usize, vals: *[256]f64, ids: *[256]Id) error{NonfiniteLogits}!usize {
    var n: usize = 0;
    for (row, 0..) |v32, i| {
        const v: f64 = v32;
        if (!std.math.isFinite(v)) return error.NonfiniteLogits;
        if (n == k and !(v > vals[k - 1])) continue;
        var j = if (n < k) n else k - 1;
        if (n < k) n += 1;
        while (j > 0 and v > vals[j - 1]) : (j -= 1) {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
        }
        vals[j] = v;
        ids[j] = @intCast(i);
    }
    return n;
}

fn check(comptime Id: type, row: []const f32, k: usize) !void {
    var va: [256]f64 = undefined;
    var ia: [256]Id = undefined;
    var vb: [256]f64 = undefined;
    var ib: [256]Id = undefined;
    const a = scanScalar(Id, row, k, &va, &ia);
    const b = scanVec(Id, row, k, &vb, &ib);
    if (a) |na| {
        const nb = try b;
        try std.testing.expectEqual(na, nb);
        for (0..na) |j| {
            try std.testing.expectEqual(@as(u64, @bitCast(va[j])), @as(u64, @bitCast(vb[j])));
            try std.testing.expectEqual(ia[j], ib[j]);
        }
    } else |ea| try std.testing.expectError(ea, b);
}

test "scanVec: the scalar scan's vals, ids, count and error" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(20261126);
    const rnd = prng.random();
    const full = try gpa.alloc(f32, 248320);
    defer gpa.free(full);
    for (0..2400) |t| {
        const len: usize = switch (t % 4) {
            0 => rnd.uintLessThan(usize, 300) + 1,
            1 => 4096 + rnd.uintLessThan(usize, 37),
            2 => 16 * (1 + rnd.uintLessThan(usize, 64)),
            else => full.len,
        };
        const row = full[0..len];
        for (row) |*v| v.* = switch (t % 7) {
            0 => rnd.floatNorm(f32) * 3,
            1 => @floatFromInt(rnd.uintLessThan(u32, 8)), // heavy ties
            2 => if (rnd.boolean()) 0.0 else -0.0,
            3 => rnd.floatNorm(f32) * 3 + @as(f32, @floatFromInt(rnd.uintLessThan(u32, 4))) * 1e-7,
            4 => @as(f32, @floatFromInt(rnd.uintLessThan(u32, 1000))) - 500,
            5 => std.math.floatMin(f32) * @as(f32, @floatFromInt(rnd.uintLessThan(u32, 5))) * 0.25, // denormals
            else => rnd.floatNorm(f32) * 2.5 + if (rnd.uintLessThan(u32, 5000) == 0) @as(f32, 20) else 0,
        };
        if (t % 11 == 0) row[rnd.uintLessThan(usize, len)] = std.math.nan(f32);
        if (t % 13 == 0) row[rnd.uintLessThan(usize, len)] = std.math.inf(f32);
        if (t % 17 == 0) row[rnd.uintLessThan(usize, len)] = -std.math.inf(f32);
        const k = switch (t % 5) {
            0 => 1,
            1 => 20,
            2 => 256,
            else => 1 + rnd.uintLessThan(usize, 256),
        };
        try check(u32, row, k);
        try check(u64, row, k);
    }
}

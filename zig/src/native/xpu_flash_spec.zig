//! Speculative rejection sampling for a sampled stream's MTP window (notes/flash-spec-sampling-design.md in the ops
//! notes): the head draws each draft d from its own distribution q (the draft record), the trunk's row gives the
//! target p, and d is kept with probability min(1, p(d) / q(d)); on a rejection the row's token is drawn from
//! max(0, p - q), renormalised. The committed tokens then have p's distribution exactly, whatever q is.
const std = @import("std");
const lanes = @import("lanes");
const sampling = lanes.sampling;
const topk = @import("xpu_flash_topk.zig");
pub const Sampling = sampling.Sampling;

extern "c" fn exp(x: f64) f64;
extern "c" fn log(x: f64) f64;

/// Keys of the verify's two draws, apart from the stream's own keyed draw (seed, position, id) and the head's.
const ACC_SALT: u64 = 0x6a09e667f3bcc909;
const RES_SALT: u64 = 0xbb67ae8584caa73b;

/// The head's record of one draft (written by the cards' top_combine or the host chain): its kept candidates in
/// order, their q, and which one it drew. n == 0: the draft is the head's argmax (no record; exact match applies).
pub const Rec = struct { n: u32 = 0, d: u32 = 0, ids: [32]u32 = undefined, q: [32]f32 = undefined };

/// A row's target: the candidates `sampling.choose` draws among for pickRow's top-k scan, with their scaled logits
/// and probabilities.
pub const Dist = struct {
    n: usize = 0,
    ids: [256]u32 = undefined,
    scaled: [256]f64 = undefined,
    p: [256]f64 = undefined,

    fn of(d: *const Dist, id: u32) f64 {
        for (d.ids[0..d.n], d.p[0..d.n]) |x, p| if (x == id) return p;
        return 0;
    }
};

/// Whether `s` takes the rejection rule: sampled with a top-k pickRow scans (1..256). Others keep exact match.
pub fn applies(s: Sampling) bool {
    return s.temperature > 0 and s.top_k > 0 and s.top_k <= 256;
}

fn before(a: f64, ia: u32, b: f64, ib: u32) bool {
    return a > b or (a == b and ia < ib);
}

/// `row`'s target under `s` (applies(s)): pickRow's scan for the top_k largest (equal values: the lower id first),
/// then chooseOrdered's cut, op for op: the scale by 1 / max(T, 1e-6), top_p over libc exp with numpy's pairwise sum
/// (`below + 1` kept), the min_p floor. p is the softmax of the kept scaled logits.
pub fn target(row: []const f32, s: Sampling, out: *Dist) !void {
    std.debug.assert(applies(s));
    var vals: [256]f64 = undefined;
    const n = try scan(row, s, &vals, out);
    return finish(&vals, n, s, out);
}

/// target's scan: the top_k largest of `row` into vals and out.ids (TF_SRV_SCAN_VEC: xpu_flash_topk's prefiltered
/// form, the same vals, ids and count); the count kept.
pub fn scan(row: []const f32, s: Sampling, vals: *[256]f64, out: *Dist) !usize {
    const k: usize = @min(s.top_k, row.len);
    if (topk.vec) return topk.scanVec(u32, row, k, vals, &out.ids);
    var n: usize = 0;
    for (row, 0..) |v32, i| {
        const v: f64 = v32;
        if (!std.math.isFinite(v)) return error.NonfiniteLogits;
        if (n == k and !(v > vals[k - 1])) continue;
        var j = if (n < k) n else k - 1;
        if (n < k) n += 1;
        while (j > 0 and v > vals[j - 1]) : (j -= 1) {
            vals[j] = vals[j - 1];
            out.ids[j] = out.ids[j - 1];
        }
        vals[j] = v;
        out.ids[j] = @intCast(i);
    }
    return n;
}

/// target after its scan: the n kept (vals, out.ids) cut and normalised into out (vals is read, not changed).
pub fn finish(vals: *const [256]f64, n: usize, s: Sampling, out: *Dist) !void {
    // choose() sorts its candidates by value then id; the scan's order already is that (asserted)
    for (1..n) |j| std.debug.assert(before(vals[j - 1], out.ids[j - 1], vals[j], out.ids[j]));
    const t = @max(s.temperature, 1e-6);
    for (out.scaled[0..n], vals[0..n]) |*x, v| x.* = v / t;
    var keep = n;
    if (s.top_p > 0.0 and s.top_p < 1.0) {
        var probs: [256]f64 = undefined;
        for (probs[0..n], out.scaled[0..n]) |*p, x| p.* = exp(x - out.scaled[0]);
        const total = sampling.pairwiseSum(probs[0..n]);
        var cum: f64 = 0.0;
        var below: usize = 0;
        for (probs[0..n]) |*p| {
            p.* /= total;
            cum += p.*;
            if (cum < s.top_p) below += 1;
        }
        keep = @min(keep, below + 1);
    }
    if (s.min_p > 0.0) {
        const floor = out.scaled[0] + s.minLog();
        var m: usize = 0;
        for (out.scaled[0..keep]) |x| {
            if (x >= floor) m += 1;
        }
        keep = m;
    }
    if (keep == 0) return error.NoAllowedToken;
    var total: f64 = 0;
    for (out.p[0..keep], out.scaled[0..keep]) |*p, x| {
        p.* = exp(x - out.scaled[0]);
        total += p.*;
    }
    for (out.p[0..keep]) |*p| p.* /= total;
    out.n = keep;
}

fn gumbel(seed: u64, position: u64, id: u64) f64 {
    return -log(-log(sampling.uniform(seed, position, id)));
}

/// The token row `position` commits when its draft is `d` with record `r`: d with probability min(1, p(d) / q(d)),
/// else a draw from max(0, p - q). A record that does not name d is a bug: refused (fail closed).
pub fn decide(dist: *const Dist, d: u32, r: anytype, s: Sampling, position: u64) !u32 {
    if (r.n == 0 or r.n > 32 or r.d >= r.n or r.ids[r.d] != d) return error.DraftRecordMismatch;
    const qd: f64 = r.q[r.d];
    if (!(qd > 0)) return error.DraftRecordMismatch;
    const pd = dist.of(d);
    if (sampling.uniform(s.seed ^ ACC_SALT, position, 0) * qd < pd) return d;
    // rejected: p(d) < q(d), so the residual has mass and none of it on d
    var best: ?u32 = null;
    var best_score = -std.math.inf(f64);
    for (dist.ids[0..dist.n], dist.p[0..dist.n]) |id, p| {
        var q: f64 = 0;
        for (r.ids[0..r.n], r.q[0..r.n]) |x, v| if (x == id) {
            q = v;
        };
        const res = p - q;
        if (!(res > 0)) continue;
        const score = log(res) + gumbel(s.seed ^ RES_SALT, position, id);
        if (best == null or score > best_score) {
            best = id;
            best_score = score;
        }
    }
    if (best) |id| return id;
    // rounding left no residual: p without d (never d itself: it was rejected)
    for (dist.ids[0..dist.n], dist.scaled[0..dist.n]) |id, x| {
        if (id == d) continue;
        const score = x + gumbel(s.seed ^ RES_SALT, position, id);
        if (best == null or score > best_score) {
            best = id;
            best_score = score;
        }
    }
    return best orelse error.NoResidual;
}

test "target: the keyed Gumbel draw over its kept set is sampling.choose's draw" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rnd = prng.random();
    const sets = [_]Sampling{
        .{ .seed = 0, .temperature = 1.0, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 0, .temperature = 0.7, .top_k = 20, .top_p = 0.8 },
        .{ .seed = 0, .temperature = 1.3, .top_k = 50, .top_p = 1.0 },
        .{ .seed = 0, .temperature = 1.0, .top_k = 256, .top_p = 0.9, .min_p = 0.05 },
        .{ .seed = 0, .temperature = 0.6, .top_k = 5, .top_p = 0.0 },
    };
    const row = try gpa.alloc(f32, 4096);
    defer gpa.free(row);
    var vals: [256]f64 = undefined;
    var ids: [256]u64 = undefined;
    for (0..400) |trial| {
        const spread: f32 = @floatFromInt(1 + trial % 8);
        for (row) |*v| v.* = rnd.floatNorm(f32) * spread;
        if (trial % 5 == 0) row[rnd.uintLessThan(usize, row.len)] = row[rnd.uintLessThan(usize, row.len)]; // a tie
        for (sets) |s0| {
            var s = s0;
            s.seed = rnd.int(u64);
            const position = rnd.uintLessThan(u64, 1 << 20);
            var dist: Dist = .{};
            try target(row, s, &dist);
            // the same keyed noise over the kept set
            var best: usize = 0;
            var bs = -std.math.inf(f64);
            for (0..dist.n) |j| {
                const score = dist.scaled[j] + gumbel(s.seed, position, dist.ids[j]);
                if (j == 0 or score > bs) {
                    best = j;
                    bs = score;
                }
            }
            // pickRow's path: its scan, then choose
            const k = s.top_k;
            var n: usize = 0;
            for (row, 0..) |v32, i| {
                const v: f64 = v32;
                if (n == k and !(v > vals[k - 1])) continue;
                var j = if (n < k) n else k - 1;
                if (n < k) n += 1;
                while (j > 0 and v > vals[j - 1]) : (j -= 1) {
                    vals[j] = vals[j - 1];
                    ids[j] = ids[j - 1];
                }
                vals[j] = v;
                ids[j] = i;
            }
            const want = try sampling.choose(gpa, vals[0..n], ids[0..n], position, s);
            try std.testing.expectEqual(want, @as(u64, dist.ids[best]));
        }
    }
}

test "decide: committed tokens follow p for any q (a small vocabulary, many keys)" {
    // p over 6 tokens; the head's q differs; the committed token's frequencies must match p
    const pv = [_]f64{ 0.4, 0.25, 0.15, 0.1, 0.06, 0.04 };
    const qv = [_]f32{ 0.1, 0.5, 0.05, 0.3, 0.05, 0.0 };
    var dist: Dist = .{ .n = 6 };
    for (0..6) |i| {
        dist.ids[i] = @intCast(i);
        dist.p[i] = pv[i];
        dist.scaled[i] = log(pv[i]);
    }
    var rec: Rec = .{ .n = 5 };
    for (0..5) |i| {
        rec.ids[i] = @intCast(i);
        rec.q[i] = qv[i];
    }
    var counts: [6]u64 = @splat(0);
    var accepted: u64 = 0;
    const N: u64 = 400_000;
    const s: Sampling = .{ .seed = 99, .temperature = 1.0, .top_k = 6 };
    for (0..N) |i| {
        // the head's draw d ~ q, from its own key
        const u = sampling.uniform(12345, i, 7);
        var cum: f64 = 0;
        var dj: usize = 4;
        for (0..5) |j| {
            cum += qv[j];
            if (u < cum) {
                dj = j;
                break;
            }
        }
        rec.d = @intCast(dj);
        const t = try decide(&dist, @intCast(dj), &rec, s, i);
        counts[t] += 1;
        if (t == dj) accepted += 1;
    }
    var want_acc: f64 = 0;
    for (0..6) |i| want_acc += @min(pv[i], if (i < 5) @as(f64, qv[i]) else 0);
    for (0..6) |i| {
        const f = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(N));
        try std.testing.expect(@abs(f - pv[i]) < 0.004);
    }
    // acceptance sum(min(p, q)) for a draft drawn from q (a chance draft hit counts too: d drawn and kept)
    const a = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(N));
    try std.testing.expect(a >= want_acc - 0.004);
}

test "target: TF_SRV_SCAN_VEC's scan gives the same Dist, bit for bit" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(1126);
    const rnd = prng.random();
    const row = try gpa.alloc(f32, 248320);
    defer gpa.free(row);
    const sets = [_]Sampling{
        .{ .seed = 0, .temperature = 1.0, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 0, .temperature = 0.6, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 0, .temperature = 1.0, .top_k = 256, .top_p = 0.9, .min_p = 0.05 },
        .{ .seed = 0, .temperature = 0.7, .top_k = 1, .top_p = 0.0 },
    };
    defer topk.vec = false;
    for (0..60) |trial| {
        for (row) |*v| v.* = if (trial % 3 == 0) @floatFromInt(rnd.uintLessThan(u32, 16)) else rnd.floatNorm(f32) * 2.5;
        if (trial % 7 == 0) row[rnd.uintLessThan(usize, row.len)] = std.math.nan(f32);
        for (sets) |s| {
            var a: Dist = .{};
            var b: Dist = .{};
            topk.vec = false;
            const ea = target(row, s, &a);
            topk.vec = true;
            const eb = target(row, s, &b);
            if (ea) |_| {
                try eb;
                try std.testing.expectEqual(a.n, b.n);
                try std.testing.expectEqualSlices(u32, a.ids[0..a.n], b.ids[0..b.n]);
                try std.testing.expectEqualSlices(u64, @as([]const u64, @ptrCast(a.p[0..a.n])), @as([]const u64, @ptrCast(b.p[0..b.n])));
                try std.testing.expectEqualSlices(u64, @as([]const u64, @ptrCast(a.scaled[0..a.n])), @as([]const u64, @ptrCast(b.scaled[0..b.n])));
            } else |e| try std.testing.expectError(e, eb);
        }
    }
}

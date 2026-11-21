//! qwen4_exp's hyper-connection host math: four residual streams mixed through a rank-320
//! bottleneck, the 5-kernel decomposition of §2 in one place so L0 can check it without a GPU.
//!
//!   hc_down      part[s][j]  = h[s] . W_down[j, s*2560..]      (320)  and W_inj[t, s*2560..] (4)
//!   hc_reduce_act act[j]     = bf16(bf16(sum_s part[s][j]) / 4); act = bf16(silu(act))
//!                 inj[t]     = bf16(2 * bf16(sigmoid(y)))
//!   hc_rinv      xs[g]       = sum of act^2 over each 32-wide group (the rinv partials)
//!   hc_upmix     out[s][i]   = (sum_r W_up[s*2560+i, r] * act[r]) * inj[s]
//!   writeback    out becomes the mixer's delta on stream s
const std = @import("std");
const core = @import("core");

pub const streams = 4;
pub const dims = 2560;
pub const low = 320;
pub const ndn = low + streams; // 324: 320 act + 4 inj per stream's partial row
pub const act_groups = low / 32;

const round32 = core.bf16_round.round32;

pub const Error = error{ UnexpectedTensor, Overflow };

/// One rank's share: stream s's 324 partials from its own 2560-wide slice of h.
pub fn downPartial(h: []const f32, w_down: []const f32, w_inj: []const f32, part: []f32) !void {
    if (h.len != streams * dims or w_down.len != low * streams * dims or
        w_inj.len != streams * streams * dims or part.len != streams * ndn) return error.UnexpectedTensor;
    for (0..streams) |s| {
        const hs = h[s * dims ..][0..dims];
        for (0..low) |j| {
            const row = w_down[j * streams * dims + s * dims ..][0..dims];
            var acc: f32 = 0;
            for (hs, row) |a, b| acc += a * b;
            part[s * ndn + j] = acc;
        }
        for (0..streams) |i| {
            const row = w_inj[i * streams * dims + s * dims ..][0..dims];
            var acc: f32 = 0;
            for (hs, row) |a, b| acc += a * b;
            part[s * ndn + low + i] = acc;
        }
    }
}

/// The 4 ranks' partials summed (rank order), averaged, then activated: 320 silu values, 4 gates.
pub fn reduceAct(part: []const f32, act: []f32, inj: []f32) !void {
    if (part.len != streams * ndn or act.len != low or inj.len != streams) return error.UnexpectedTensor;
    for (0..low) |j| {
        var acc: f32 = 0;
        for (0..streams) |s| acc += part[s * ndn + j];
        const y = round32(round32(acc) / @as(f32, @floatFromInt(streams)));
        act[j] = round32(y / (1.0 + @exp(-y)));
    }
    for (0..streams) |i| {
        var acc: f32 = 0;
        for (0..streams) |s| acc += part[s * ndn + low + i];
        const y = round32(round32(acc) / @as(f32, @floatFromInt(streams)));
        inj[i] = round32(2.0 * round32(1.0 / (1.0 + @exp(-y))));
    }
}

/// hc_rinv's partials: one sum of squares per 32-wide group of the activation.
pub fn groupSquares(act: []const f32, xs: []f32) !void {
    if (act.len != low or xs.len != act_groups) return error.UnexpectedTensor;
    for (0..act_groups) |g| {
        var acc: f32 = 0;
        for (act[g * 32 ..][0..32]) |v| acc += v * v;
        xs[g] = acc;
    }
}

/// The rank-320 mix back up to 4 streams of 2560, each scaled by its stream's injection gate.
pub fn upmix(w_up: []const f32, act: []const f32, inj: []const f32, out: []f32) !void {
    if (w_up.len != streams * dims * low or act.len != low or inj.len != streams or out.len != streams * dims)
        return error.UnexpectedTensor;
    for (0..streams) |s| {
        for (0..dims) |i| {
            const row = w_up[(s * dims + i) * low ..][0..low];
            var acc: f32 = 0;
            for (row, act) |w, a| acc += w * a;
            out[s * dims + i] = acc * inj[s];
        }
    }
}

const t = std.testing;

/// The reference generator's LCG (gen_ref.py): f32 in [-1, 1), rounded to bf16 as the weights are.
fn Lcg(comptime seed: u32) type {
    return struct {
        var state: u32 = seed;
        fn next() f32 {
            state = state *% 1664525 +% 1013904223;
            const u: f32 = @floatFromInt((state >> 8) & 0xFFFF);
            return round32(u / 65536.0 * 2.0 - 1.0);
        }
    };
}

const Ref = Lcg(12345);

fn fill(buf: []f32) void {
    for (buf) |*v| v.* = Ref.next();
}

fn closeAbs(a: f64, b: f64, tol: f64) bool {
    return @abs(a - b) <= tol;
}

/// One bf16 step at |v|, the tolerance for a value the reference rounded once.
fn bf16Step(v: f64) f64 {
    const a = @abs(v);
    return if (a == 0) 1e-9 else a * 0x1p-8;
}

test "HC: rank-320 mix over 4 streams matches the float64 reference" {
    // the same draws, in the same order, as gen_ref.py's HC block
    const h = try t.allocator.alloc(f32, streams * dims);
    defer t.allocator.free(h);
    const w_down = try t.allocator.alloc(f32, low * streams * dims);
    defer t.allocator.free(w_down);
    const w_inj = try t.allocator.alloc(f32, streams * streams * dims);
    defer t.allocator.free(w_inj);
    const w_up = try t.allocator.alloc(f32, streams * dims * low);
    defer t.allocator.free(w_up);
    fill(h);
    fill(w_down);
    fill(w_inj);
    fill(w_up);
    try t.expectEqual(@as(f32, -0.5546875), h[0]);
    try t.expectEqual(@as(f32, -0.47265625), h[h.len - 1]);

    const part = try t.allocator.alloc(f32, streams * ndn);
    defer t.allocator.free(part);
    const act = try t.allocator.alloc(f32, low);
    defer t.allocator.free(act);
    const inj = try t.allocator.alloc(f32, streams);
    defer t.allocator.free(inj);
    const xs = try t.allocator.alloc(f32, act_groups);
    defer t.allocator.free(xs);
    const out = try t.allocator.alloc(f32, streams * dims);
    defer t.allocator.free(out);

    try downPartial(h, w_down, w_inj, part);
    try reduceAct(part, act, inj);
    try groupSquares(act, xs);
    try upmix(w_up, act, inj, out);

    // act: head exact-ish, sum to 1e-3
    const want_act = [4]f64{ -0.263671875, -0.212890625, -0.00070953369140625, 1.40625 };
    for (want_act, 0..) |w, i| try t.expect(closeAbs(act[i], w, bf16Step(w)));
    var act_sum: f64 = 0;
    for (act) |v| act_sum += v;
    try t.expect(closeAbs(act_sum, 1004.3395159861248, 0.01));

    // the 4 injection gates
    const want_inj = [4]f64{ 0.921875, 0.0272216796875, 2.0, 4.685716703534126e-09 };
    for (want_inj, inj) |w, got| try t.expect(closeAbs(got, w, bf16Step(w)));

    // the rinv partials: 10 groups of 32
    var xs_sum: f64 = 0;
    for (xs) |v| xs_sum += v;
    try t.expect(closeAbs(xs_sum, 10140.332318149693, 0.05));

    // the mixed streams: f32 dots of 320 terms, so head values to 5e-2 and the
    // cancellation-limited tail to 1e-3 (its true size is ~1e-7)
    const want_head = [4]f64{ 53.596236025028595, -99.92127862134981, 31.910530562141332, 45.715515316041646 };
    for (want_head, 0..) |w, i| try t.expect(closeAbs(out[i], w, 5e-2));
    const want_tail = [4]f64{ -1.5802875368225113e-08, -8.363977301205399e-07, 6.154100341348708e-08, 3.920243924975256e-07 };
    for (want_tail, 0..) |w, i| try t.expect(closeAbs(out[out.len - 4 + i], w, 1e-3));
    var sum: f64 = 0;
    var abs_sum: f64 = 0;
    for (out) |v| {
        sum += v;
        abs_sum += @abs(@as(f64, v));
    }
    try t.expect(closeAbs(sum, 10600.49130686969, 0.5));
    try t.expect(closeAbs(abs_sum, 353199.3017357531, 0.5));
    var head_dev: f64 = 0;
    for (want_head, 0..) |w, i| head_dev = @max(head_dev, @abs(@as(f64, out[i]) - w));
    std.debug.print("\nHC: act_sum {d:.6} (want 1004.339516), xs_sum {d:.6} (want 10140.332318), out_sum {d:.6} (want 10600.491307), abs_sum {d:.3} (want 353199.302), max head dev {e} (limit 5e-2)\n", .{ act_sum, xs_sum, sum, abs_sum, head_dev });
}

test "HC: shapes are checked, and a short activation buffer is refused" {
    var h: [streams * dims]f32 = @splat(0);
    var part: [streams * ndn]f32 = @splat(0);
    var act: [low]f32 = @splat(0);
    var inj: [streams]f32 = @splat(0);
    var xs: [act_groups]f32 = @splat(0);
    const w_down = try t.allocator.alloc(f32, low * streams * dims);
    defer t.allocator.free(w_down);
    const w_inj = try t.allocator.alloc(f32, streams * streams * dims);
    defer t.allocator.free(w_inj);
    @memset(w_down, 0);
    @memset(w_inj, 0);
    try downPartial(&h, w_down, w_inj, &part);
    try reduceAct(&part, &act, &inj);
    try groupSquares(&act, &xs);
    for (inj) |v| try t.expectEqual(@as(f32, 1.0), v); // sigmoid(0) doubled
    try t.expectError(error.UnexpectedTensor, reduceAct(part[0 .. part.len - 1], &act, &inj));
    try t.expectError(error.UnexpectedTensor, groupSquares(act[0..319], &xs));
    const short: [3]f32 = @splat(0);
    var zeros: [streams * dims]f32 = @splat(0);
    try t.expectError(error.UnexpectedTensor, upmix(&short, &act, &inj, &zeros));
}

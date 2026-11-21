//! Rung 2 of the full-model rung: the vocab-sharded load path.
//!
//! `embed_tokens` and `lm_head` are both [248320, 2560] bf16 (1.18 GiB each). Replicated on all
//! four cards that is 2.36 GiB a card; sharded by vocab each card holds a quarter, 0.30 GiB, which
//! is where the 0.89 GiB a card of headroom in the L2 plan comes from. This mode proves the shard
//! itself is exact: rank r's slice is uploaded to rank r's card, read back, and compared byte for
//! byte with the checkpoint rows it came from, then hashed, so the check is on the bits and not on
//! a re-encode. It also proves the four slices cover the vocab exactly once.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");

const gpa = std.heap.page_allocator;
const VOCAB: usize = 248320;
const D: usize = 2560;
const RANKS: usize = 4;
const GI = 1 << 30;

fn digest(bytes: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(bytes);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn hex(b: [32]u8) [64]u8 {
    var o: [64]u8 = undefined;
    const digits = "0123456789abcdef";
    for (b, 0..) |v, i| {
        o[2 * i] = digits[v >> 4];
        o[2 * i + 1] = digits[v & 15];
    }
    return o;
}

const Report = struct { name: []const u8, rows: usize, mism: usize, bytes: u64 };

pub fn run() !void {
    var c = try ck.Ck.open(gpa, "/data/hf/Qwen3.8-Flash-Next-FP4-Local");
    defer c.deinit();

    var devs: [RANKS]dv.Dev = undefined;
    try dv.Dev.openPeers(RANKS, devs[0..]);
    var gpus: [RANKS]ze.Gpu = undefined;
    for (0..RANKS) |i| gpus[i] = devs[i].g;
    defer ze.Gpu.closePeers(gpus[0..]);

    const per = VOCAB / RANKS;
    std.debug.print("shard: {d} ranks, vocab {d}, {d} rows a rank ({d} bf16 elems, {d:.3} GiB)\n", .{
        RANKS, VOCAB, per, per * D, @as(f64, @floatFromInt(per * D * 2)) / GI,
    });
    if (per * RANKS != VOCAB) return error.BadShard;

    var reps: [2 * RANKS]Report = undefined;
    var nrep: usize = 0;

    // embed_tokens: row range [r*per, (r+1)*per). lm_head: the same split of the same vocab.
    for ([_]struct { name: []const u8, tensor: []const u8, sharded: bool }{
        .{ .name = "embed_tokens", .tensor = "model.language_model.embed_tokens.weight", .sharded = true },
        .{ .name = "lm_head", .tensor = "lm_head.weight", .sharded = true },
    }) |which| {
        var covered: usize = 0;
        for (0..RANKS) |r| {
            const row0 = r * per;
            const shard = try c.bf16Rows(which.tensor, @intCast(row0), @intCast(per));
            defer gpa.free(shard);
            if (shard.len != per * D) return error.BadShape;

            const d = &devs[r];
            const p = try d.upload(std.mem.sliceAsBytes(shard));
            defer d.g.free(p);
            const back = try gpa.alloc(u16, per * D);
            defer gpa.free(back);
            try d.read(p, std.mem.sliceAsBytes(back));

            var mism: usize = 0;
            for (back, shard) |a, b| {
                if (a != b) mism += 1;
            }
            const hs = digest(std.mem.sliceAsBytes(shard));
            const hb = digest(std.mem.sliceAsBytes(back));
            std.debug.print("  {s:<13} rank {d} rows {d}..{d}  {d:.3} GiB  mismatches {d}/{d}  sha {s} {s}\n", .{
                which.name, r, row0, row0 + per - 1,
                @as(f64, @floatFromInt(shard.len * 2)) / GI, mism, shard.len,
                &hex(hs), if (std.mem.eql(u8, &hs, &hb)) "round-trip OK" else "ROUND-TRIP DIFFERS",
            });
            reps[nrep] = .{ .name = which.name, .rows = per, .mism = mism, .bytes = @intCast(shard.len * 2) };
            nrep += 1;
            covered += per;
        }
        if (covered != VOCAB) return error.CoverageIncomplete;
        std.debug.print("  {s:<13} coverage {d}/{d} rows exactly once\n", .{ which.name, covered, VOCAB });
    }

    var total: u64 = 0;
    var mism: usize = 0;
    for (reps[0..nrep]) |rep| {
        total += rep.bytes;
        mism += rep.mism;
    }
    const replicated: u64 = @intCast(2 * VOCAB * D * 2);
    std.debug.print("\nshard: {d:.3} GiB resident across 4 cards ({d:.3} GiB a card), replicated would be {d:.3} GiB a card; saved {d:.3} GiB a card\n", .{
        @as(f64, @floatFromInt(total)) / GI,
        @as(f64, @floatFromInt(total)) / GI / RANKS,
        @as(f64, @floatFromInt(replicated)) / GI,
        @as(f64, @floatFromInt(replicated)) / GI - @as(f64, @floatFromInt(total)) / GI / RANKS,
    });
    std.debug.print("shard: mismatches {d} -> {s}\n", .{ mism, if (mism == 0) "PASS (every rank's slice round-trips bit for bit)" else "FAIL" });
    if (mism != 0) return error.ShardMismatch;
}

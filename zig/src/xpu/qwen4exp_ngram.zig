//! qwen4_exp's n-gram table geometry on the XPU host: 16 heads of 3-grams over a 20M-row base,
//! padded to the 128-way shard grid. The row-id rule is core's `ngram_geometry` (the rule every
//! backend shares); this module pins its policy and checks it against a Python reference.
const std = @import("std");
const geom = @import("ngram_geometry");
const cfg = @import("qwen4exp_config.zig");

pub const Policy = geom.Policy;
pub const View = geom.View;

/// The checkpoint's own numbers: text_config.ngram_size 3, heads_per_ngram 8, vocab 248320,
/// eos 248044, ngram_vocab_size_base 20,000,000, split parts 128, seed 1234, ordinal 0.
pub const ngram = cfg.ngram;
pub const heads_per_ngram = cfg.heads_per_ngram;
pub const vocab = cfg.vocab;
pub const eos: u32 = 248044;
pub const base = cfg.ngram_vocab_base;
pub const divisor = cfg.ngram_divisor;
pub const seed: u64 = 1234;
pub const ordinal: usize = 0;

/// The n-gram policy of shard set 0: 16 heads, each a prime-sized slab, offsets cumulative.
pub fn init(gpa: std.mem.Allocator) !Policy {
    return Policy.init(gpa, ngram, heads_per_ngram, vocab, eos, base, seed, ordinal);
}

/// `history` (oldest first, ngram-1 ids) plus `token` into 16 global row ids; the history advances.
pub fn ids(p: Policy, history: []u32, token: u32, out: []usize) !void {
    return p.step(history, token, out);
}

/// The table's row count: the 16 prime slabs, padded to a multiple of `divisor`.
pub fn rows() !usize {
    return geom.tableRows(base, cfg.ngram_heads, ordinal, divisor);
}

/// A fresh decode window's history: ngram-1 copies of eos, so the first token hashes no context.
pub fn freshHistory() [ngram - 1]u32 {
    return @splat(eos);
}

const t = std.testing;

/// The Python reference (this session's `gen_ref.py`), which implements `ngram_geometry.Policy`'s
/// rule directly: splitmix64 multipliers over the seed, successive primes after base-1, the signed
/// remainder into each head's slab.
const want_sizes = [16]u64{ 20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171 };
const want_offsets = [16]usize{ 0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275 };
const want_mult = [3]u64{ 23703573157769, 20109073645365, 8052911324071 };
const want_tokens = [8]u32{ 100, 200, 300, 400, 500, 248044, 600, 700 };
const want_ids = [8][16]usize{
    .{ 5727835, 21884476, 43702108, 66434789, 84094509, 104112171, 134886528, 157314943, 162363667, 189466439, 200618315, 232121522, 258547276, 266199001, 289022207, 305180972 },
    .{ 6669481, 25231135, 54517055, 75522994, 90676203, 102395039, 139974376, 143415227, 164675732, 199178354, 201246635, 232214480, 253236281, 274617176, 281823939, 318456244 },
    .{ 6129193, 20484628, 57667260, 77728366, 86357215, 109234597, 123551585, 149309416, 172664702, 184433127, 201501905, 227445817, 243341740, 279238932, 284538191, 311036336 },
    .{ 8950960, 39009892, 54050508, 79119865, 89190879, 119217009, 124258310, 144317584, 174022881, 198810976, 211076360, 220481091, 242901567, 265324557, 292799606, 310178075 },
    .{ 10748886, 21034810, 46189315, 61418497, 91626967, 101698917, 136809215, 156960499, 174713139, 184326588, 205558243, 237743013, 252582874, 267425885, 299041136, 317121524 },
    .{ 7574389, 30287526, 56061286, 77091753, 96854570, 111051190, 133229554, 144449709, 177863819, 180172436, 218222502, 233007978, 255287449, 278626454, 293308294, 308482891 },
    .{ 9375575, 31623704, 56478920, 79455070, 88743533, 105969032, 122553475, 159392405, 163684959, 184404598, 218120293, 228440050, 241696283, 276180905, 287948721, 308834529 },
    .{ 4438117, 28344384, 50300959, 61043967, 87398721, 116184434, 129363599, 146937099, 168763091, 194353116, 209354975, 237264806, 243826404, 270746883, 299800255, 305663868 },
};

test "ngram geometry: 16 prime slabs, 20M base, 128-way padding, 320,001,536 rows" {
    const p = try init(t.allocator);
    defer p.deinit();
    try t.expectEqualSlices(u64, &want_sizes, p.sizes);
    try t.expectEqualSlices(usize, &want_offsets, p.offsets);
    try t.expectEqualSlices(u64, &want_mult, p.multipliers);
    try t.expectEqual(@as(usize, 320001536), try rows());
    // the slabs are contiguous and unpadded; the table's total is padded up to the 128-way grid
    var sum: usize = 0;
    for (p.sizes) |s| sum += @intCast(s);
    try t.expectEqual(@as(usize, 320001446), sum);
    try t.expectEqual(@as(usize, 320001536), std.mem.alignForward(usize, sum, divisor));
    try t.expectEqual(try rows(), std.mem.alignForward(usize, sum, divisor));
}

test "ngram ids: eight steps from a fresh eos window, then across an eos in the history" {
    const p = try init(t.allocator);
    defer p.deinit();
    var history = freshHistory();
    try t.expectEqual(@as(usize, 2), history.len);
    var out: [16]usize = undefined;
    for (want_tokens, 0..) |token, i| {
        try ids(p, &history, token, &out);
        try t.expectEqualSlices(usize, &want_ids[i], &out);
        try t.expectEqual(token, history[history.len - 1]);
    }
    try t.expectEqual(@as(u32, 700), history[1]);
}

test "ngram ids: an out-of-vocab token and a wrong-length output are refused" {
    const p = try init(t.allocator);
    defer p.deinit();
    var history = freshHistory();
    var out: [16]usize = undefined;
    try t.expectError(error.NgramTokenOutOfRange, ids(p, &history, vocab, &out));
    var short: [15]usize = undefined;
    try t.expectError(error.InvalidNgramGeometry, ids(p, &history, 5, &short));
}

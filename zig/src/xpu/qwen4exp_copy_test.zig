//! fn-copyfix: prompt-lookup copies on the code prompt, on the CPU (zig build test-copy-code-host). The fixture is the
//! code prompt as the chat template renders it and the server's greedy reply to it (a reproduction of the file):
//! both lookups, the harness's (Q4_COPY) and the lane core's SuffixLookup (TF_FLASH_COPY), must find long matches
//! into the prompt from the reply's first lines and propose what the reply goes on to say. With
//! Q4_TEST_TOKENIZER=<the checkpoint's tokenizer.json> and Q4_TEST_PCODE=<the code prompt file>, the harness's
//! Q4_GEN_CHAT encoding of the file is checked against the fixture's prompt ids, token for token.
const std = @import("std");
const lanes = @import("lanes");
const tokenizer = @import("tokenizer");
const cp = @import("qwen4exp_copy.zig");
const fx = @import("qwen4exp_copy_fixture.zig");
const t = std.testing;

const Walk = struct { rounds: usize = 0, copies: usize = 0, kept: usize = 0, first: ?usize = null, whole: usize = 0 };

/// The verify rule on a known reply: a window's drafts are kept while they equal the reply, plus the target's own
/// next token. Rounds without a copy keep `other` tokens (the MTP head's, which the CPU cannot run).
fn keptOf(prop: []const u32, reply: []const u32, c: usize) usize {
    var a: usize = 0;
    while (a < prop.len and c + a < reply.len and prop[a] == reply[c + a]) a += 1;
    return a;
}

/// runMtp's alt rule: a copy of up to `want` rows when the match is at least `conf` tokens (Q4_COPY_CONF), from
/// lookups of at least `min` (Q4_COPY_MIN), over the history prompt ++ the reply's committed tokens.
fn walkHarness(prompt: []const u32, reply: []const u32, want: usize, min: usize, conf: usize, other: usize) !Walk {
    const hist = try t.allocator.alloc(u32, prompt.len + reply.len);
    defer t.allocator.free(hist);
    @memcpy(hist[0..prompt.len], prompt);
    @memcpy(hist[prompt.len..], reply);
    var w: Walk = .{};
    var out: [64]u32 = undefined;
    var c: usize = 1;
    while (c < reply.len) {
        const r = cp.copyLookup(hist[0 .. prompt.len + c], min, out[0..want]);
        var kept = other;
        if (r.n >= 2 and r.match >= conf) {
            // the copy is the history's own continuation: every proposed token exists in the prompt or the reply
            const a = keptOf(out[0..r.n], reply, c);
            if (a == r.n) w.whole += 1;
            kept = a + 1;
            w.copies += 1;
            w.kept += kept;
            if (w.first == null) w.first = c;
        }
        w.rounds += 1;
        c += kept;
    }
    return w;
}

test "copy on code: the harness's lookup copies the reproduction from its 11th token" {
    // the CPU simulation's numbers (fn-copyfix, the same walk in Python): 44 rounds, 42 copied, 502 tokens kept by
    // copies (11.95 a copy round), 41 copies kept whole; at 15 rows a copy: 34 rounds, 32 copies, 15.69 a copy round
    const w11 = try walkHarness(&fx.prompt, &fx.reply, 11, 3, 8, 5);
    try t.expectEqual(@as(?usize, 11), w11.first);
    try t.expectEqual(@as(usize, 44), w11.rounds);
    try t.expectEqual(@as(usize, 42), w11.copies);
    try t.expectEqual(@as(usize, 502), w11.kept);
    try t.expectEqual(@as(usize, 41), w11.whole);
    const w15 = try walkHarness(&fx.prompt, &fx.reply, 15, 3, 8, 5);
    try t.expectEqual(@as(usize, 34), w15.rounds);
    try t.expectEqual(@as(usize, 32), w15.copies);
    try t.expectEqual(@as(usize, 502), w15.kept);
}

test "copy on code: the harness's first long match lands in the prompt and continues the file" {
    const hist = try t.allocator.alloc(u32, fx.prompt.len + 11);
    defer t.allocator.free(hist);
    @memcpy(hist[0..fx.prompt.len], &fx.prompt);
    @memcpy(hist[fx.prompt.len..], fx.reply[0..11]);
    var out: [11]u32 = undefined;
    const r = cp.copyLookup(hist, 3, &out);
    try t.expect(r.match >= 8);
    try t.expectEqual(@as(usize, 11), r.n);
    try t.expectEqualSlices(u32, fx.reply[11..22], out[0..11]);
    // before it, the fence and the file's first tokens (which follow "\n\n" in the prompt, "```zig\n" in the reply)
    // match fewer than 8 tokens: no copy
    for (1..11) |c| {
        const q = cp.copyLookup(hist[0 .. fx.prompt.len + c], 3, &out);
        try t.expect(q.match < 8);
    }
}

test "copy on code: the lane core's SuffixLookup proposes the reproduction (TF_FLASH_COPY's proposer)" {
    // the lane host's proposer (lane_stream.zig: min_match 4, ngram 3) asked as root_copy.prepare asks it: the
    // stream's context, the round's pending token as the tail, at most 11 tokens (a 12-row window less its pending
    // row); a copy needs 8 matching tokens (enter_match, TF_FLASH_COPY_MATCH) and 2 copied
    var s = try lanes.SuffixLookup.init(t.allocator, .{ .min_match = 4 });
    defer s.deinit();
    const hist = try t.allocator.alloc(u32, fx.prompt.len + fx.reply.len);
    defer t.allocator.free(hist);
    @memcpy(hist[0..fx.prompt.len], &fx.prompt);
    @memcpy(hist[fx.prompt.len..], &fx.reply);
    var w: Walk = .{};
    var c: usize = 1;
    while (c < fx.reply.len) {
        const got = try s.proposeAfter(hist[0 .. fx.prompt.len + c - 1], hist[fx.prompt.len + c - 1 ..][0..1], 11);
        var kept: usize = 5;
        if (got.len >= 2 and s.last_match >= 8) {
            const a = keptOf(got, &fx.reply, c);
            try s.observe(@intCast(got.len), @intCast(a));
            kept = a + 1;
            w.copies += 1;
            w.kept += kept;
            if (w.first == null) w.first = c;
        }
        w.rounds += 1;
        c += kept;
    }
    try t.expectEqual(@as(?usize, 11), w.first);
    try t.expectEqual(@as(usize, 44), w.rounds);
    try t.expectEqual(@as(usize, 42), w.copies);
    try t.expectEqual(@as(usize, 502), w.kept);
    try t.expectEqual(@as(i64, 0), s.silenced_rounds);
}

fn readPath(a: std.mem.Allocator, path: []const u8) ![]u8 {
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(z);
    const fd = std.c.open(z.ptr, .{});
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end <= 0 or end > 64 << 20) return error.ReadFailed;
    const buf = try a.alloc(u8, @intCast(end));
    errdefer a.free(buf);
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
    return buf;
}

test "copy on code: Q4_GEN_CHAT's encoding is the template's (Q4_TEST_TOKENIZER, Q4_TEST_PCODE)" {
    const tp = std.c.getenv("Q4_TEST_TOKENIZER") orelse return error.SkipZigTest;
    const pp = std.c.getenv("Q4_TEST_PCODE") orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try tokenizer.parse(a, try readPath(a, std.mem.span(tp)));
    defer tok.deinit();
    const ids = try tok.encode(a, try cp.chatWrap(a, try readPath(a, std.mem.span(pp))));
    try t.expectEqualSlices(u32, &fx.prompt, ids);
    // the reply's text encodes back to its ids (the reproduction's tokens are the ones the lookup saw)
    const text = try tok.decode(a, &fx.reply, false);
    try t.expectEqualSlices(u32, &fx.reply, try tok.encode(a, text));
}

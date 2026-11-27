//! The harness's prompt-lookup copies (Q4_COPY, runMtp in qwen4exp_tp4.zig) and its chat form of a prompt
//! (Q4_GEN_CHAT), apart from the device code so the host tests reach them (qwen4exp_copy_test.zig).
const std = @import("std");

/// The longest earlier occurrence of `hist`'s suffix (its last token included; the most recent on a tie, at most 64
/// tokens compared), and up to out.len tokens that followed it, which must exist in hist. Returns the copied count and
/// the match length in tokens (0, 0: none of at least `min`).
pub fn copyLookup(hist: []const u32, min: usize, out: []u32) struct { n: usize, match: usize } {
    const L = hist.len;
    if (L < 2 or out.len == 0) return .{ .n = 0, .match = 0 };
    const last = hist[L - 1];
    var best: usize = 0;
    var at: usize = 0;
    var e: usize = L - 1;
    while (e > 0) {
        e -= 1;
        if (hist[e] != last) continue;
        var m: usize = 1;
        while (m < 64 and m <= e and hist[e - m] == hist[L - 1 - m]) m += 1;
        if (m > best) {
            best = m;
            at = e;
            if (m >= 64) break;
        }
    }
    if (best < min) return .{ .n = 0, .match = 0 };
    const n = @min(out.len, L - 1 - at);
    @memcpy(out[0..n], hist[at + 1 ..][0..n]);
    return .{ .n = n, .match = best };
}

/// Q4_GEN_CHAT=1: `text` as the model's chat template renders one user turn with thinking off (chat_template.jinja:
/// the content trimmed, then the assistant's header and an empty think block), the prompt the server's
/// /v1/chat/completions builds for `{"messages": [{"role": "user", "content": text}], "chat_template_kwargs":
/// {"enable_thinking": false}}`. Without it the harness prefills the raw text, and a model given a source file to
/// reproduce continues the file instead (new tokens: no copy can match). The tokenizer's encode turns the template's
/// special spellings into their ids. Caller frees.
pub fn chatWrap(a: std.mem.Allocator, text: []const u8) ![]u8 {
    const body = std.mem.trim(u8, text, " \t\r\n");
    return std.fmt.allocPrint(a, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .{body});
}

test "copyLookup: the longest, most recent suffix match and its continuation" {
    var o: [4]u32 = undefined;
    // 1 2 3 9 ... 1 2 3 7 ... 2 3: the suffix "2 3" matches at both; "x 2 3" with x = 1 at both: the latest wins
    const h = [_]u32{ 1, 2, 3, 9, 5, 1, 2, 3, 7, 8, 1, 2, 3 };
    const r = copyLookup(&h, 2, &o);
    try std.testing.expectEqual(@as(usize, 3), r.match);
    try std.testing.expectEqual(@as(usize, 4), r.n);
    try std.testing.expectEqualSlices(u32, &.{ 7, 8, 1, 2 }, o[0..4]);
    // a longer match beats a more recent one
    const h2 = [_]u32{ 4, 5, 6, 1, 5, 6, 2, 4, 5, 6 };
    const r2 = copyLookup(&h2, 2, &o);
    try std.testing.expectEqual(@as(usize, 3), r2.match);
    try std.testing.expectEqual(@as(u32, 1), o[0]);
    // under min: none; the continuation stops at the history's end
    try std.testing.expectEqual(@as(usize, 0), copyLookup(&h2, 4, &o).n);
    const h3 = [_]u32{ 7, 7, 7 };
    const r3 = copyLookup(&h3, 1, &o);
    try std.testing.expectEqual(@as(usize, 2), r3.match);
    try std.testing.expectEqual(@as(usize, 1), r3.n);
}

test "copyLookup: the match counts tokens back from the last one, to the history's first" {
    var o: [8]u32 = undefined;
    // the suffix 1 2 3 4 5 6 7 8 repeats the history's start: a match of all 8 tokens (position 0 included), and the
    // continuation is what followed the first occurrence, from its next token
    const h = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 40, 41, 42, 1, 2, 3, 4, 5, 6, 7, 8 };
    const r = copyLookup(&h, 8, &o);
    try std.testing.expectEqual(@as(usize, 8), r.match);
    try std.testing.expectEqualSlices(u32, &.{ 40, 41, 42, 1, 2, 3, 4, 5 }, o[0..r.n]);
    // 7 tokens of agreement are under a threshold of 8
    const h2 = [_]u32{ 9, 2, 3, 4, 5, 6, 7, 8, 40, 41, 42, 1, 2, 3, 4, 5, 6, 7, 8 };
    try std.testing.expectEqual(@as(usize, 0), copyLookup(&h2, 8, &o).n);
    try std.testing.expectEqual(@as(usize, 7), copyLookup(&h2, 7, &o).match);
}

test "chatWrap: one user turn, thinking off, the content trimmed" {
    const a = std.testing.allocator;
    const s = try chatWrap(a, "  HELLO\n");
    defer a.free(s);
    try std.testing.expectEqualStrings("<|im_start|>user\nHELLO<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", s);
}

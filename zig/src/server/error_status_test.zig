//! fn-final (the Nov 29 ruling): "Errors must not return as HTTP 200. Any request the server can't finish gets a proper error
//! status (503 with Retry-After for capacity, 500 for internal) before streaming starts. If streaming has already
//! started, end it with an OpenAI-style error event and a non-'stop' finish_reason, so proxies and clients see a
//! failure, not a short answer." Over HTTP with serve.run and drain_test.zig's stub engine (bytes as tokens), on the
//! chat, completions, Responses and Messages routes: an end before the stream's head (the head now waits for the first
//! token or a due keepalive) answers with its status; an end after it streams the error event, a finish_reason
//! "error" chunk and [DONE] (Responses: response.failed; Messages: its error event), never "stop".
const std = @import("std");
const posix = @import("sys").posix;
const d = @import("drain_test.zig");
const routes = @import("routes.zig");
const testing = std.testing;
const Allocator = std.mem.Allocator;

fn chat(a: Allocator, marker: []const u8, stream: bool) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":\"go {s}\"}}],\"stream\":{},\"max_tokens\":50}}", .{ marker, stream });
}
fn completion(a: Allocator, marker: []const u8, stream: bool) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"prompt\":\"go {s} \",\"stream\":{},\"max_tokens\":50}}", .{ marker, stream });
}
fn response(a: Allocator, marker: []const u8, stream: bool) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"input\":\"go {s} \",\"stream\":{},\"max_output_tokens\":50}}", .{ marker, stream });
}
fn message(a: Allocator, marker: []const u8, stream: bool) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"model\":\"slow\",\"max_tokens\":50,\"stream\":{},\"messages\":[{{\"role\":\"user\",\"content\":\"go {s} \"}}]}}", .{ stream, marker });
}

const retry = std.fmt.comptimePrint("Retry-After: {d}", .{routes.capacity_retry_s});

fn has(hay: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, hay, needle) != null;
}

fn show(what: []const u8, r: d.Reply) void {
    std.debug.print("error status: {s}: {d}\n{s}\n\n{s}\n", .{ what, r.status, r.head, r.body[0..@min(r.body.len, 2000)] });
}

/// A failure before the head: its status, Retry-After on a 503, no SSE bytes at all.
fn expectStatus(what: []const u8, r: d.Reply, status: u16, code: ?[]const u8) !void {
    errdefer show(what, r);
    try testing.expectEqual(status, r.status);
    if (status == 503) try testing.expect(has(r.head, retry));
    if (code) |c| try testing.expect(has(r.body, c));
    try testing.expect(!has(r.body, "data:") and !has(r.body, "event:"));
    try testing.expect(!has(r.head, "text/event-stream"));
}

/// A chat / completions failure after the head: 200, an error event, then a finish_reason "error" chunk, then [DONE];
/// no "stop" finish anywhere.
fn expectStreamFailed(what: []const u8, r: d.Reply, kind: []const u8, code: ?[]const u8) !void {
    errdefer show(what, r);
    try testing.expectEqual(@as(u16, 200), r.status);
    const err = std.mem.indexOf(u8, r.body, "data: {\"error\": {") orelse return error.NoErrorEvent;
    const fin = std.mem.indexOf(u8, r.body, "\"finish_reason\": \"error\"") orelse return error.NoErrorFinish;
    const done = std.mem.lastIndexOf(u8, r.body, "data: [DONE]") orelse return error.NoDone;
    try testing.expect(err < fin and fin < done);
    try testing.expect(has(r.body[err..fin], kind));
    if (code) |c| try testing.expect(has(r.body[err..fin], c));
    try testing.expect(!has(r.body, "\"finish_reason\": \"stop\""));
}

test "error status: before the stream starts a capacity end is a 503 with Retry-After and an internal one a 500, on chat, completions, Responses and Messages, streamed or whole; after it starts, an error event and finish_reason \"error\", never a 200 that looks like an answer" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const gpa = testing.allocator;
    const io = testing.io;
    var tt: d.TestText = .{};
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    try env.put("TF_SSE_KEEPALIVE_S", "0.1");
    var slow: d.Slow = .{ .gpa = gpa, .io = io };
    var x: d.Served = .{};
    const t = try d.start(gpa, io, &env, &slow, &tt, &x);
    const port = d.listen_port.load(.acquire);

    // the control: a reply that ends well is a 200 with its "stop"
    const ok = try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@short", true));
    try testing.expectEqual(@as(u16, 200), ok.status);
    try testing.expect(has(ok.body, "\"finish_reason\": \"stop\"") and has(ok.body, "data: [DONE]"));

    // 1. before the head: capacity (the KV pool's PoolFull) is a 503 with Retry-After and engine_busy, every route
    for ([_]bool{ true, false }) |stream| {
        try expectStatus("chat poolfull", try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@poolfull", stream)), 503, "engine_busy");
        try expectStatus("completions poolfull", try d.request(a, io, port, "POST", "/v1/completions", try completion(a, "@poolfull", stream)), 503, "engine_busy");
        try expectStatus("responses poolfull", try d.request(a, io, port, "POST", "/v1/responses", try response(a, "@poolfull", stream)), 503, null);
        try expectStatus("messages poolfull", try d.request(a, io, port, "POST", "/v1/messages", try message(a, "@poolfull", stream)), 503, "overloaded_error");
        // an internal error is a 500 (never a 400 or a 200)
        try expectStatus("chat internal", try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@internal", stream)), 500, "SpillLost");
        try expectStatus("messages internal", try d.request(a, io, port, "POST", "/v1/messages", try message(a, "@internal", stream)), 500, "api_error");
        // the engine cancelling on its own (a halt, a shutdown) is a retryable 503, not a 200 "cancelled"
        try expectStatus("chat engine cancel", try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@engcancel", stream)), 503, "engine_unavailable");
        // fn-final (review, Nov 29): a prompt the KV pool can never hold is a 400 context_length_exceeded, streamed or
        // whole, on every route: no 200 head with an error event in it (the old streamedContext), no Retry-After
        try expectStatus("chat neverfit", try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@neverfit", stream)), 400, "context_length_exceeded");
        try expectStatus("completions neverfit", try d.request(a, io, port, "POST", "/v1/completions", try completion(a, "@neverfit", stream)), 400, "context_length_exceeded");
        try expectStatus("responses neverfit", try d.request(a, io, port, "POST", "/v1/responses", try response(a, "@neverfit", stream)), 400, null);
        try expectStatus("messages neverfit", try d.request(a, io, port, "POST", "/v1/messages", try message(a, "@neverfit", stream)), 400, null);
    }

    // 2. after the head (3 tokens out, then the engine fails): the error event, finish_reason "error", [DONE]
    try expectStreamFailed("chat poolmid", try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@poolmid", true)), "\"type\": \"server_error\"", "engine_busy");
    try expectStreamFailed("chat internalmid", try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@internalmid", true)), "\"type\": \"server_error\"", "SpillLost");
    try expectStreamFailed("completions poolmid", try d.request(a, io, port, "POST", "/v1/completions", try completion(a, "@poolmid", true)), "\"type\": \"server_error\"", "engine_busy");
    // a keepalive opened the head before any token, then PoolFull: a stream that started, so the error event
    try expectStreamFailed("chat latefail", try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@latefail", true)), "\"type\": \"server_error\"", "engine_busy");
    // Responses: response.failed, never response.completed; Messages: its error event (overloaded), never message_stop
    {
        const r = try d.request(a, io, port, "POST", "/v1/responses", try response(a, "@poolmid", true));
        errdefer show("responses poolmid", r);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(has(r.body, "event: response.failed") and !has(r.body, "event: response.completed"));
    }
    {
        const r = try d.request(a, io, port, "POST", "/v1/messages", try message(a, "@poolmid", true));
        errdefer show("messages poolmid", r);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(has(r.body, "event: error") and has(r.body, "overloaded_error") and !has(r.body, "event: message_stop"));
    }
    // a whole reply that fails after tokens came is still its status (nothing was sent)
    try expectStatus("chat poolmid whole", try d.request(a, io, port, "POST", "/v1/chat/completions", try chat(a, "@poolmid", false)), 503, "engine_busy");

    try posix.raise(.TERM);
    t.join();
    try testing.expectEqual(@as(u8, 0), x.code);
}

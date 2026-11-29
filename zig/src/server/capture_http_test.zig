//! TF_SRV_CAPTURE_DIR through the OpenAI handler with an inert scripted engine (no sockets, no GPU): the captured line's
//! id is the reply's own id (its ``done`` line's), and a body the field checks refuse leaves no line (as the request log).
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api");
const json = @import("json");
const HfText = @import("hf_text.zig").HfText;
const fixture = @import("hf_eos_fixture.zig");
const openai = @import("openai.zig");
const request_log = @import("request_log.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

const Script = struct {
    fn engine(s: *Script) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 262144, .reasoning = false };
    }
    fn submit(_: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ 1, 2 } });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .length } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Reply = struct {
    status: ?u16 = null,
    whole: ?json.Value = null,
    fn out(r: *Reply) openai.Out {
        return .{ .ctx = r, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(_: *anyopaque, _: ?json.Value) error{Closed}!void {}
    fn reply(ctx: *anyopaque, status_code: u16, value: json.Value) void {
        const r: *Reply = @ptrCast(@alignCast(ctx));
        r.status = status_code;
        r.whole = value;
    }
};

test "capture: an HTTP completion's captured line carries the reply's id, its route and the body as sent; a body refused by the field checks gets none" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var f = try fixture.Fixture.init(gpa, io, null);
    defer f.deinit();
    var problem: []const u8 = "";
    const text = try HfText.load(gpa, io, f.path, null, a, &problem);
    defer text.deinit();
    var script = Script{};
    const srv = try Server.init(gpa, io, script.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .capture_dir = dir,
    }, null);
    defer srv.deinit();
    var conn = Conn{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    const before = std.Io.Clock.real.now(io).toMilliseconds();
    var ok = Reply{};
    openai.run(srv, a, ok.out(), .{ .conn = &conn }, false, (try json.parse(a, "{\"model\":\"m\",\"prompt\":[0],\"max_tokens\":2,\"seed\":7}")).ok);
    try std.testing.expectEqual(@as(?u16, 200), ok.status);
    const reply_id = ok.whole.?.strField("id").?;
    var refused = Reply{};
    openai.run(srv, a, refused.out(), .{ .conn = &conn }, false, (try json.parse(a, "{\"model\":\"m\",\"prompt\":[0],\"ignore_eos\":\"yes\"}")).ok);
    try std.testing.expect(refused.status.? >= 400);
    const after = std.Io.Clock.real.now(io).toMilliseconds();
    const got = try tmp.dir.readFileAlloc(io, request_log.capture_file, a, .limited(1 << 16));
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, got, "\n"), '\n');
    const first = (try json.parse(a, lines.next().?)).ok;
    try std.testing.expectEqualStrings(reply_id, first.strField("id").?);
    try std.testing.expectEqualStrings("completion", first.strField("route").?);
    const t = first.get("received_unix_ms").?.int64().?;
    try std.testing.expect(t >= before and t <= after);
    try std.testing.expectEqual(@as(i64, 7), first.get("body").?.get("seed").?.int64().?);
    // the refused body (ignore_eos not a boolean: refused by the field checks, before the request log and the capture,
    // as the request log skips it): no line
    try std.testing.expect(lines.next() == null);
}

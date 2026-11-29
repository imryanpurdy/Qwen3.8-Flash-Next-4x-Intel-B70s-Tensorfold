//! TENSORFOLD_REQUEST_LOG: each chat and completion body appended as one JSON line, images redacted, for replays.
//! TF_SRV_CAPTURE_DIR: the same body wrapped with its reply id and arrival time (DIR/requests.jsonl), so a replay can
//! pace requests as they arrived and join each to its ``done`` line (the same id). Both are off unless set.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const json = @import("json");
const meta = @import("file_meta.zig").meta;
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// The body with every image part's URL replaced, the rest kept.
fn redact(a: Allocator, v: Value) Allocator.Error!Value {
    switch (v) {
        .array => |items| {
            const out = try a.alloc(Value, items.len);
            for (items, out) |item, *slot| slot.* = try redact(a, item);
            return .{ .array = out };
        },
        .object => |o| {
            if (v.typeIs("image_url")) {
                const copy = try json.copyObject(a, o);
                const url = try json.newObject(a);
                try url.put(a, "url", .{ .string = "<redacted>" });
                try copy.put(a, "image_url", .{ .object = url });
                return .{ .object = copy };
            }
            if (v.typeIs("file")) {
                const copy = try json.copyObject(a, o);
                const file_obj = try json.newObject(a);
                if (v.get("file")) |f| if (f == .object) if (f.get("filename")) |fn_val| try file_obj.put(a, "filename", fn_val);
                try file_obj.put(a, "file_data", .{ .string = "<redacted>" });
                try copy.put(a, "file", .{ .object = file_obj });
                return .{ .object = copy };
            }
            const out = try json.newObject(a);
            for (o.keys(), o.values()) |k, item| try out.put(a, k, try redact(a, item));
            return .{ .object = out };
        },
        else => return v,
    }
}

fn background(body: Value) bool {
    if (body.strField("priority")) |p| return std.mem.eql(u8, p, "background");
    return false;
}

/// Appends ``body`` to ``path`` unless it is background work (batch jobs are not client traffic).
pub fn append(a: Allocator, path: []const u8, body: Value) void {
    if (background(body)) return;
    const line = json.stringify(a, redact(a, body) catch return, .{}) catch return;
    writeLine(a, path, line, &warned);
}

/// The capture file in ``dir`` (TF_SRV_CAPTURE_DIR).
pub const capture_file = "requests.jsonl";

/// Appends ``{"id", "route", "received_unix_ms", "body"}`` to ``dir``/requests.jsonl: the body as ``append`` keeps it
/// (images and files redacted, background work skipped), ``id`` the reply's (its ``done`` line's), ``route`` chat or
/// completion. Nothing is written without an id (a route that plans a body without running it).
pub fn capture(a: Allocator, dir: []const u8, id: []const u8, is_chat: bool, received_ms: i64, body: Value) void {
    if (id.len == 0 or background(body)) return;
    const o = json.newObject(a) catch return;
    o.put(a, "id", .{ .string = id }) catch return;
    o.put(a, "route", .{ .string = if (is_chat) "chat" else "completion" }) catch return;
    o.put(a, "received_unix_ms", json.intValue(a, received_ms) catch return) catch return;
    o.put(a, "body", redact(a, body) catch return) catch return;
    const line = json.stringify(a, .{ .object = o }, .{}) catch return;
    const path = std.mem.concat(a, u8, &.{ dir, "/", capture_file }) catch return;
    writeLine(a, path, line, &capture_warned);
}

/// One whole line appended to ``path``, created owner-only; refused (warned once) if it is a link or others can read it.
fn writeLine(a: Allocator, path: []const u8, line: []const u8, flag: *std.atomic.Value(bool)) void {
    const pathz = a.dupeSentinel(u8, path, 0) catch return;
    const fd = platform.c.open(pathz, .{ .ACCMODE = .WRONLY, .APPEND = true, .CREAT = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return warnOnce(flag, path, "it cannot be opened, or it is a symbolic link");
    defer _ = platform.c.close(fd);
    if (!private(fd)) return warnOnce(flag, path, "it is not a regular file only its owner can read");
    const framed = std.mem.concat(a, u8, &.{ line, "\n" }) catch return;
    _ = platform.c.write(fd, framed.ptr, framed.len);
}

/// A regular file no one but its owner can read or write: a name in a shared directory can be someone else's file.
fn private(fd: platform.c.fd_t) bool {
    if (builtin.os.tag == .windows) return true; // NTFS keeps access in ACLs, not mode bits
    const m = meta(fd, null) orelse return false;
    return m.mode & 0o170000 == 0o100000 and m.mode & 0o077 == 0;
}

var warned = std.atomic.Value(bool).init(false);
var capture_warned = std.atomic.Value(bool).init(false);

fn warnOnce(flag: *std.atomic.Value(bool), path: []const u8, why: []const u8) void {
    if (flag.swap(true, .monotonic)) return;
    std.log.warn("{s} {s} gets no requests: {s}", .{ if (flag == &capture_warned) "TF_SRV_CAPTURE_DIR" else "TENSORFOLD_REQUEST_LOG", path, why });
}

test "the request log is created owner-only and keeps image URLs out" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/requests.jsonl", .{tmp.sub_path});
    const url = try json.newObject(a);
    try url.put(a, "url", .{ .string = "https://example.test/private.png" });
    const part = try json.newObject(a);
    try part.put(a, "type", .{ .string = "image_url" });
    try part.put(a, "image_url", .{ .object = url });
    const body = try json.newObject(a);
    const file = (try json.parse(a, "{\"type\": \"file\", \"file\": {\"filename\": \"a.pdf\", \"file_data\": \"JVBERi1zZWNyZXQ=\"}}")).ok;
    try body.put(a, "messages", .{ .array = try a.dupe(Value, &.{ .{ .object = part }, file }) });
    append(a, path, .{ .object = body });
    if (comptime @import("builtin").os.tag != .windows) { // Windows files have no mode bits
        const st = try std.Io.Dir.cwd().statFile(std.testing.io, path, .{}); // Linux's libc has no stat for std.c
        try std.testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.permissions.toMode())) & 0o777);
    }
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(1 << 16));
    try std.testing.expect(std.mem.indexOf(u8, text, "<redacted>") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "example.test") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "JVBERi1zZWNyZXQ=") == null and std.mem.indexOf(u8, text, "a.pdf") != null);
}

test "appends from several threads keep every line whole" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd = try std.process.currentPathAlloc(std.testing.io, a);
    defer a.free(cwd);
    const path = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}/log.jsonl", .{ cwd, tmp.sub_path });
    defer a.free(path);
    const threads = 8;
    const lines = 200;
    const head = "{\"line\": \"";
    const Worker = struct {
        fn run(p: []const u8, k: u8) void {
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const text = arena.allocator().alloc(u8, 300) catch return;
            @memset(text, 'a' + k);
            for (0..lines) |_| {
                const o = json.newObject(arena.allocator()) catch return;
                o.put(arena.allocator(), "line", .{ .string = text }) catch return;
                append(arena.allocator(), p, .{ .object = o });
            }
        }
    };
    var workers: [threads]std.Thread = undefined;
    for (&workers, 0..) |*w, k| w.* = try std.Thread.spawn(.{}, Worker.run, .{ path, @as(u8, @intCast(k)) });
    for (workers) |w| w.join();
    const got = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(1 << 24));
    defer a.free(got);
    var counts: [threads]usize = @splat(0);
    var it = std.mem.splitScalar(u8, got, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        try std.testing.expectEqual(head.len + 300 + 2, line.len);
        const k = line[head.len] - 'a';
        try std.testing.expect(k < threads);
        for (line[head.len..][0..300]) |c| try std.testing.expectEqual('a' + k, c);
        counts[k] += 1;
    }
    for (counts) |n| try std.testing.expectEqual(@as(usize, lines), n);
}

test "a log others can read, or a symbolic link, gets no requests; the owner's own file still does" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    if (builtin.os.tag == .windows) return error.SkipZigTest; // refusal by mode bits and links; NTFS keeps access in ACLs
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const body = try json.newObject(a);
    try body.put(a, "model", .{ .string = "m" });
    // a name another user created first, readable by others: nothing is appended to it
    try tmp.dir.writeFile(io, .{ .sub_path = "taken.jsonl", .data = "" });
    try tmp.dir.setFilePermissions(io, "taken.jsonl", .fromMode(0o644), .{}); // set after creating: a umask clears bits
    append(a, try std.fmt.allocPrint(a, "{s}/taken.jsonl", .{dir}), .{ .object = body });
    try std.testing.expectEqual(@as(usize, 0), (try tmp.dir.readFileAlloc(io, "taken.jsonl", a, .limited(1 << 10))).len);
    // a symbolic link to another file: the target is never written
    try tmp.dir.writeFile(io, .{ .sub_path = "target", .data = "", .flags = .{ .permissions = .fromMode(0o600) } });
    try tmp.dir.symLink(io, "target", "link.jsonl", .{});
    append(a, try std.fmt.allocPrint(a, "{s}/link.jsonl", .{dir}), .{ .object = body });
    try std.testing.expectEqual(@as(usize, 0), (try tmp.dir.readFileAlloc(io, "target", a, .limited(1 << 10))).len);
    // the owner's own 0600 file keeps its lines
    append(a, try std.fmt.allocPrint(a, "{s}/target", .{dir}), .{ .object = body });
    try std.testing.expect((try tmp.dir.readFileAlloc(io, "target", a, .limited(1 << 10))).len > 0);
}

test "capture: a line holds the reply id, route, arrival time and the redacted body; background work and id-less plans are skipped" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const url = try json.newObject(a);
    try url.put(a, "url", .{ .string = "https://example.test/private.png" });
    const part = try json.newObject(a);
    try part.put(a, "type", .{ .string = "image_url" });
    try part.put(a, "image_url", .{ .object = url });
    const body = try json.newObject(a);
    try body.put(a, "model", .{ .string = "qwen-256k" });
    try body.put(a, "stream", .{ .bool = true });
    try body.put(a, "messages", .{ .array = try a.dupe(Value, &.{.{ .object = part }}) });
    capture(a, dir, "chatcmpl-abc", true, 1764201600123, .{ .object = body });
    capture(a, dir, "", true, 1764201600200, .{ .object = body }); // planned, never run: no line
    const bg = try json.copyObject(a, body);
    try bg.put(a, "priority", .{ .string = "background" });
    capture(a, dir, "cmpl-bg", false, 1764201600300, .{ .object = bg }); // batch work: no line
    capture(a, dir, "cmpl-def", false, 1764201600456, .{ .object = body });
    if (comptime builtin.os.tag != .windows) {
        const st = try tmp.dir.statFile(io, capture_file, .{});
        try std.testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.permissions.toMode())) & 0o777);
    }
    const text = try tmp.dir.readFileAlloc(io, capture_file, a, .limited(1 << 16));
    try std.testing.expect(std.mem.indexOf(u8, text, "example.test") == null);
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, text, "\n"), '\n');
    var n: usize = 0;
    const want = [_]struct { []const u8, []const u8, i64 }{ .{ "chatcmpl-abc", "chat", 1764201600123 }, .{ "cmpl-def", "completion", 1764201600456 } };
    while (lines.next()) |line| : (n += 1) {
        try std.testing.expect(n < want.len);
        const v = (try json.parse(a, line)).ok;
        try std.testing.expectEqualStrings(want[n][0], v.strField("id").?);
        try std.testing.expectEqualStrings(want[n][1], v.strField("route").?);
        try std.testing.expectEqual(want[n][2], v.get("received_unix_ms").?.int64().?);
        const b = v.get("body").?;
        try std.testing.expectEqualStrings("qwen-256k", b.strField("model").?);
        try std.testing.expect(b.get("stream").?.bool);
        try std.testing.expect(std.mem.indexOf(u8, line, "<redacted>") != null);
    }
    try std.testing.expectEqual(want.len, n);
}

test "capture: a capture file others can read gets no lines" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.writeFile(io, .{ .sub_path = capture_file, .data = "" });
    try tmp.dir.setFilePermissions(io, capture_file, .fromMode(0o644), .{});
    const body = try json.newObject(a);
    try body.put(a, "model", .{ .string = "m" });
    capture(a, dir, "chatcmpl-x", true, 1, .{ .object = body });
    try std.testing.expectEqual(@as(usize, 0), (try tmp.dir.readFileAlloc(io, capture_file, a, .limited(1 << 10))).len);
}

//! fn-watchdog4's decoupling, checked on the CPU from the sources themselves (Nov 28 ruling b: the KV pool's PoolFull
//! fix is always on, TF_FLASH_PROGRESS_S=0 turns off only the watchdog). FlashLanes cannot be built on the CPU (its
//! runner is the TP4 engine on the cards), so these are structural tests over xpu_flash_lanes.zig and xpu_flash.zig
//! with comments blanked (and, for brace depth and names, string contents too). They fail when any pool path is gated
//! on the watchdog switch again, by the old field or by any other route the switch could take into FlashLanes:
//!   - no watchdog-switch name in FlashLanes (progress_on, after_ns, progress_ns, cap_mult, test_stall,
//!     TF_FLASH_PROGRESS), no Lanes field named for the watchdog, wakeOne (the 60 s wait) gone from both files;
//!   - xpu_flash.zig: the switch's value (progress_ns) used only where it was (its parse, the test-stall check, Admit.never,
//!     Watch.after_ns, the watchdog block and its log); that block sets only the rescue hooks, nothing in FlashLanes;
//!     Watch.upkeep (the pool's tick), Watch.steps and the pool-fix boot line set before it, unconditionally;
//!   - each pool path where it runs, unconditional at its site: the start pricing (prefillStepFn), a chunk's PoolFull
//!     retried, a whole pass requeued (prefillFn), the held / at_end sweeps and the return margin (poolBetween), the
//!     hold (poolPressure, hold), poolShortAlone, tickFn and rescueFirst.
//! Their proof (kept with the window's CPU record): each path with its gate re-added in a scratch copy fails them.
const std = @import("std");
const t = std.testing;

const lanes_src = @embedFile("xpu_flash_lanes.zig");
const flash_src = @embedFile("xpu_flash.zig");

/// A source with comments blanked (`text`: strings kept) and also string / char contents blanked (`code`), the same
/// length as the source, so offsets, lines and brace depth agree between the two.
const Src = struct {
    text: []u8,
    code: []u8,
    starts: []usize, // each line's first byte
    depth: []i32, // brace depth (code) at each line's start

    fn init(gpa: std.mem.Allocator, src: []const u8) !Src {
        const text = try gpa.dupe(u8, src);
        errdefer gpa.free(text);
        const code = try gpa.dupe(u8, src);
        errdefer gpa.free(code);
        var i: usize = 0;
        while (i < src.len) {
            const c = src[i];
            if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
                while (i < src.len and src[i] != '\n') : (i += 1) {
                    text[i] = ' ';
                    code[i] = ' ';
                }
            } else if (c == '\\' and i + 1 < src.len and src[i + 1] == '\\') {
                while (i < src.len and src[i] != '\n') : (i += 1) code[i] = ' '; // a multiline string's line
            } else if (c == '"' or c == '\'') {
                i += 1;
                while (i < src.len and src[i] != c and src[i] != '\n') : (i += 1) {
                    if (src[i] == '\\' and i + 1 < src.len) {
                        code[i] = ' ';
                        i += 1;
                    }
                    code[i] = ' ';
                }
                i += 1;
            } else i += 1;
        }
        var n: usize = 1;
        for (src) |x| n += @intFromBool(x == '\n');
        const starts = try gpa.alloc(usize, n);
        errdefer gpa.free(starts);
        const depth = try gpa.alloc(i32, n);
        var l: usize = 0;
        var d: i32 = 0;
        starts[0] = 0;
        depth[0] = 0;
        for (code, 0..) |x, k| switch (x) {
            '{' => d += 1,
            '}' => d -= 1,
            '\n' => {
                l += 1;
                starts[l] = k + 1;
                depth[l] = d;
            },
            else => {},
        };
        return .{ .text = text, .code = code, .starts = starts, .depth = depth };
    }

    fn deinit(s: *Src, gpa: std.mem.Allocator) void {
        gpa.free(s.text);
        gpa.free(s.code);
        gpa.free(s.starts);
        gpa.free(s.depth);
    }

    fn lineEnd(s: *const Src, l: usize) usize {
        return if (l + 1 < s.starts.len) s.starts[l + 1] - 1 else s.text.len;
    }

    /// Line `l` without comments, trimmed (strings kept).
    fn line(s: *const Src, l: usize) []const u8 {
        return std.mem.trim(u8, s.text[s.starts[l]..s.lineEnd(l)], " \t\r");
    }

    fn lineOf(s: *const Src, at: usize) usize {
        var l: usize = 0;
        while (l + 1 < s.starts.len and s.starts[l + 1] <= at) l += 1;
        return l;
    }
};

/// A function's body: lines (first, end) and the depth of its own statements.
const Body = struct { src: *const Src, first: usize, end: usize, d: i32 };

/// The one function whose signature line holds `sig` (e.g. "fn tickFn("); fails if none or more than one.
fn body(s: *const Src, sig: []const u8) !Body {
    const at = std.mem.indexOf(u8, s.text, sig) orelse {
        std.debug.print("decouple: no `{s}` in the source\n", .{sig});
        return error.NotFound;
    };
    if (std.mem.indexOfPos(u8, s.text, at + 1, sig) != null) {
        std.debug.print("decouple: `{s}` twice in the source\n", .{sig});
        return error.Ambiguous;
    }
    const l0 = s.lineOf(at);
    const d0 = s.depth[l0];
    var k = l0 + 1;
    while (k < s.starts.len and s.depth[k] > d0) k += 1;
    // [l0 + 1, k - 1): the body; k - 1 is the closing brace's line
    return .{ .src = s, .first = l0 + 1, .end = k - 1, .d = d0 + 1 };
}

/// The line in `b` that is exactly `want`; null: none.
fn find(b: Body, want: []const u8) ?usize {
    var l = b.first;
    while (l < b.end) : (l += 1) if (std.mem.eql(u8, b.src.line(l), want)) return l;
    return null;
}

/// The next non-empty line after `l` in `b`.
fn nextLine(b: Body, l: usize) ?usize {
    var k = l + 1;
    while (k < b.end) : (k += 1) if (b.src.line(k).len > 0) return k;
    return null;
}

fn has(b: Body, frag: []const u8) bool {
    return std.mem.indexOf(u8, b.src.text[b.src.starts[b.first]..b.src.starts[b.end]], frag) != null;
}

/// `want` is a line of `fn` at the depth `at_depth` relative to the body's own statements (0: a statement of the
/// function itself), so no `if` / block added around it hides it from the path that runs it.
fn expectAt(b: Body, fn_name: []const u8, want: []const u8, at_depth: i32) !usize {
    const l = find(b, want) orelse {
        std.debug.print("decouple: {s} has no line `{s}` (a pool path moved or gated)\n", .{ fn_name, want });
        return error.MissingLine;
    };
    if (b.src.depth[l] != b.d + at_depth) {
        std.debug.print("decouple: {s}'s `{s}` is at depth {d}, not {d} (wrapped in a condition?)\n", .{ fn_name, want, b.src.depth[l] - b.d, at_depth });
        return error.WrongDepth;
    }
    return l;
}

/// The line after `after` (by its text) is `want`, at the same depth: nothing put between them.
fn expectNext(b: Body, fn_name: []const u8, after: []const u8, want: []const u8) !void {
    const l = find(b, after) orelse {
        std.debug.print("decouple: {s} has no line `{s}`\n", .{ fn_name, after });
        return error.MissingLine;
    };
    const n = nextLine(b, l) orelse return error.MissingLine;
    if (!std.mem.eql(u8, b.src.line(n), want)) {
        std.debug.print("decouple: in {s}, after `{s}` comes `{s}`, not `{s}`\n", .{ fn_name, after, b.src.line(n), want });
        return error.WrongNext;
    }
}

/// A whole-word use of `name` in `hay`; its offset.
fn word(hay: []const u8, name: []const u8) ?usize {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, hay, from, name)) |at| {
        const before_ok = at == 0 or !isIdent(hay[at - 1]);
        const after_ok = at + name.len >= hay.len or !isIdent(hay[at + name.len]);
        if (before_ok and after_ok) return at;
        from = at + 1;
    }
    return null;
}

fn isIdent(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn load(src: []const u8) !Src {
    return Src.init(t.allocator, src);
}

test "decouple (fn-watchdog4): no watchdog-switch name in FlashLanes, no watchdog field, wakeOne retired in both files" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    var f = try load(flash_src);
    defer f.deinit(t.allocator);
    // names the switch's value would take into FlashLanes (the old field, the lane host's Watch fields, the env)
    for ([_][]const u8{ "progress_on", "after_ns", "progress_ns", "cap_mult", "test_stall", "wakeOne" }) |n| if (word(l.code, n)) |at| {
        std.debug.print("decouple: xpu_flash_lanes.zig uses `{s}` at line {d} (the pool's paths are the watchdog's again?)\n", .{ n, l.lineOf(at) + 1 });
        return error.SwitchName;
    };
    if (std.mem.indexOf(u8, l.text, "TF_FLASH_PROGRESS")) |at| {
        std.debug.print("decouple: xpu_flash_lanes.zig reads TF_FLASH_PROGRESS* at line {d}\n", .{l.lineOf(at) + 1});
        return error.SwitchName;
    }
    for ([_][]const u8{ "progress_on", "wakeOne" }) |n| if (word(f.code, n)) |at| {
        std.debug.print("decouple: xpu_flash.zig uses `{s}` at line {d}\n", .{ n, f.lineOf(at) + 1 });
        return error.SwitchName;
    };
    // the Lanes struct's own fields: none named for the watchdog (a switch by another name)
    const lb = try body(&l, "pub const Lanes = struct {");
    var k = lb.first;
    var fields: usize = 0;
    while (k < lb.end) : (k += 1) {
        if (l.depth[k] != lb.d) continue;
        const ln = l.line(k);
        const colon = std.mem.indexOfScalar(u8, ln, ':') orelse continue;
        const name = ln[0..colon];
        if (name.len == 0 or std.mem.indexOfAny(u8, name, " (=.") != null) continue; // not a field
        fields += 1;
        if (std.mem.indexOf(u8, name, "progress") != null or std.mem.indexOf(u8, name, "watch") != null) {
            std.debug.print("decouple: Lanes has a field `{s}` (line {d}): the watchdog switch in FlashLanes\n", .{ name, k + 1 });
            return error.WatchdogField;
        }
    }
    try t.expect(fields > 40); // the scan saw the struct's fields (rescue_seq, held, at_end, ... among them)
}

test "decouple (fn-watchdog4): xpu_flash.zig sets the pool's upkeep, steps and the pool-fix boot line unconditionally; the watchdog block sets only its rescue hooks" {
    var f = try load(flash_src);
    defer f.deinit(t.allocator);
    const o = try body(&f, "pub fn open(");
    const after = try expectAt(o, "open", "h.host.progress.after_ns = progress_ns;", 0);
    const up = try expectAt(o, "open", "h.host.progress.upkeep = .{ .ctx = &h.back, .tick = FlashLanes.tickFn };", 0);
    const st = try expectAt(o, "open", "h.host.progress.steps = true;", 0);
    const gate = try expectAt(o, "open", "if (progress_ns > 0) {", 0);
    var boot: ?usize = null;
    var k = o.first;
    while (k < o.end) : (k += 1) if (std.mem.indexOf(u8, f.line(k), "never PoolFull mid-stream, the progress watchdog on or off") != null) {
        try t.expect(boot == null);
        boot = k;
    };
    const bl = boot orelse {
        std.debug.print("decouple: open has no pool-fix boot line\n", .{});
        return error.MissingLine;
    };
    if (f.depth[bl] != o.d or !std.mem.startsWith(u8, f.line(bl), "std.log.info(")) {
        std.debug.print("decouple: the pool-fix boot line is not an unconditional statement of open (line {d})\n", .{bl + 1});
        return error.WrongDepth;
    }
    for ([_]usize{ up, st, bl }) |x| if (!(after < x and x < gate)) {
        std.debug.print("decouple: line {d} is not between Watch.after_ns and the watchdog's block (lines {d}..{d})\n", .{ x + 1, after + 1, gate + 1 });
        return error.Order;
    };
    // the watchdog's block: only its rescue hooks are set; nothing in FlashLanes (h.back) is
    var e = gate + 1;
    while (e < o.end and f.depth[e] > o.d) e += 1;
    var rescue_set = false;
    k = gate + 1;
    while (k < e) : (k += 1) {
        const c = std.mem.trim(u8, f.code[f.starts[k]..f.lineEnd(k)], " \t\r");
        if (std.mem.indexOf(u8, c, "h.back") != null and !std.mem.startsWith(u8, c, "h.host.progress.rescue = .{ .ctx = &h.back,")) {
            std.debug.print("decouple: the watchdog block touches FlashLanes at line {d}: `{s}`\n", .{ k + 1, f.line(k) });
            return error.GatedInFlashLanes;
        }
        for ([_][]const u8{ "upkeep", "tickFn", "steps", "poolFits" }) |n| if (word(c, n) != null) {
            std.debug.print("decouple: the watchdog block sets `{s}` at line {d}: `{s}`\n", .{ n, k + 1, f.line(k) });
            return error.GatedInFlashLanes;
        };
        if (std.mem.indexOf(u8, c, " = ") != null) {
            if (std.mem.startsWith(u8, c, "h.host.progress.rescue = .{ .ctx = &h.back, .call = FlashLanes.rescueFn, .short = FlashLanes.shortFn };")) {
                rescue_set = true;
            } else if (!std.mem.startsWith(u8, c, "const ts = ")) {
                std.debug.print("decouple: the watchdog block assigns at line {d}: `{s}` (only its rescue hooks belong there)\n", .{ k + 1, f.line(k) });
                return error.GatedInFlashLanes;
            }
        }
    }
    try t.expect(rescue_set);
    // the switch's value, used only where it was: its parse, the test-stall check, after_ns, the block, its log
    // (fn-final, review Nov 29: Admit.never no longer reads it: a prompt the pool can never hold ends at once either way)
    try t.expect(has(o, ".never = &poolNever }"));
    const allowed = [_][]const u8{
        "const progress_ns = blk: {",
        "if (progress_test != .off and progress_ns == 0) {",
        "h.host.progress.after_ns = progress_ns;",
        "if (progress_ns > 0) {",
        "const ts = @as(f64, @floatFromInt(progress_ns)) / 1e9;",
    };
    var seen: usize = 0;
    var from: usize = 0;
    while (word(f.code[from..], "progress_ns")) |rel| {
        const at = from + rel;
        const ln = f.lineOf(at);
        const txt = f.line(ln);
        var ok = false;
        for (allowed) |a| ok = ok or std.mem.indexOf(u8, txt, a) != null;
        var uses: usize = 0;
        var w: usize = 0;
        const lc = f.code[f.starts[ln]..f.lineEnd(ln)];
        while (word(lc[w..], "progress_ns")) |r2| : (uses += 1) w += r2 + 1;
        if (!ok or uses != 1) {
            std.debug.print("decouple: xpu_flash.zig uses the watchdog switch (progress_ns) at line {d}: `{s}`\n", .{ ln + 1, txt });
            return error.SwitchUse;
        }
        seen += 1;
        from = f.lineEnd(ln);
    }
    try t.expectEqual(@as(usize, allowed.len), seen);
}

test "decouple (fn-watchdog4): a prompt pass is priced at its start and a chunk's PoolFull is retried, unconditionally (prefillStepFn)" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    const b = try body(&l, "fn prefillStepFn(");
    // ANCHOR EDIT 1 (fn-final, INTEGRATE.md 3b): fair2's startPages prices the start as {ask, fit} (fair off and
    // START_NEED off: both the whole pass, as before); roomFor makes room for `ask`, startShort prices `fit`
    const pages = "const pages = b.startPages(s, sl, short);";
    const pl = find(b, pages) orelse return error.MissingLine;
    const room = try expectAt(b, "prefillStepFn", "b.roomFor(sl, pages.ask);", l.depth[pl] - b.d);
    try expectNext(b, "prefillStepFn", pages, "b.roomFor(sl, pages.ask);");
    try expectNext(b, "prefillStepFn", "b.roomFor(sl, pages.ask);", "if (b.startShort(sl, pages.fit)) {");
    _ = try expectAt(b, "prefillStepFn", "xq.pathRan(\"pool_start_wait\");", l.depth[room] - b.d + 1);
    try t.expect(!has(b, "b.poolPressure(")); // the old ungated start (watchdog off) priced nothing
    // the chunk: PoolFull (poolRetry) is a retry, never the error; no other condition in front of it
    // ANCHOR EDIT 2 (fn-final): fair2's chunkSlot takes the piece cap (TF_FLASH_POOL_CHUNK_DECODE; 0: the whole window)
    try expectNext(b, "prefillStepFn", "at = b.chunkSlot(s, slot, at, cap) catch |e| {", "if (!xq.pool_plan.poolRetry(e)) return e;");
    try expectNext(b, "prefillStepFn", "if (!xq.pool_plan.poolRetry(e)) return e;", "xq.pathRan(\"pool_chunk_retry\");");
}

test "decouple (fn-watchdog4): a whole pass is priced at its start and requeued on PoolFull, unconditionally (prefillFn)" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    const b = try body(&l, "fn prefillFn(");
    try expectNext(b, "prefillFn", "const pages = b.runner.poolStreamPages(@min(s.prompt().len + xq.pool.slack() + 256, b.runner.context));", "b.roomFor(slot, pages);");
    _ = try expectAt(b, "prefillFn", "b.roomFor(slot, pages);", 0);
    // fn-final (review, Nov 29): the refusal marks a backstop that expired first, then returns LaneMemory
    _ = try expectAt(b, "prefillFn", "if (b.startShort(slot, pages)) {", 0);
    _ = try expectAt(b, "prefillFn", "return error.LaneMemory;", 1);
    _ = try expectAt(b, "prefillFn", "b.prefillSlot(s, slot) catch |e| {", 0);
    try expectNext(b, "prefillFn", "b.prefillSlot(s, slot) catch |e| {", "if (!xq.pool_plan.poolRetry(e)) return e;");
    try expectNext(b, "prefillFn", "if (!xq.pool_plan.poolRetry(e)) return e;", "xq.pathRan(\"pool_pass_requeue\");");
    // the old ungated pass (watchdog off): poolPressure then `return b.prefillSlot(s, slot)`, PoolFull mid-stream
    try t.expect(!has(b, "return b.prefillSlot("));
    try t.expect(!has(b, "b.poolPressure("));
}

test "decouple (fn-watchdog4): the at_end and held sweeps and the return margin run unconditionally (poolBetween)" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    const b = try body(&l, "fn poolBetween(");
    _ = try expectAt(b, "poolBetween", "for (0..b.slots) |i| if (b.at_end[i]) {", 0);
    _ = try expectAt(b, "poolBetween", "for (0..b.slots) |i| if (b.held[i]) {", 0);
    _ = try expectAt(b, "poolBetween", "const first = b.poolFirst();", 0); // fn-watchdog4c: the rescued first, else the oldest past the bound
    // the margin: the first rescued's reserved return, else the spill's pages and pool_plan.returnMargin (no old +64 arm)
    _ = try expectAt(b, "poolBetween", "const extra = if (first == i)", 1);
    try t.expect(has(b, "p.spill_pages[i] + xq.pool_plan.returnMargin(p.capacity, p.spill_pages[i]);"));
    try t.expect(!has(b, "p.spill_pages[i] + 64"));
}

test "decouple (fn-watchdog4): a full spill budget holds and a lone short stream goes to poolShortAlone, unconditionally (poolPressure, hold, poolShortAlone)" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    const pp = try body(&l, "fn poolPressure(");
    _ = try expectAt(pp, "poolPressure", "if (running <= 1 and starting == null) return b.poolShortAlone();", 1);
    try expectNext(pp, "poolPressure", "if (!budget_ok) {", "switch (xq.pool_plan.victimAction(budget_ok)) {");
    try t.expect(has(pp, ".hold => b.hold(v, \"the host spill budget is full\"),"));
    const h = try body(&l, "fn hold(");
    try expectNext(h, "hold", "const s = b.owners[v] orelse return;", "s.paused = true;");
    _ = try expectAt(h, "hold", "xq.pathRan(\"pool_hold\");", 0);
    const a = try body(&l, "fn poolShortAlone(");
    try t.expectEqualStrings("const p = b.runner.kvPool() orelse return;", l.line(nextLine(a, a.first - 1).?));
    try expectNext(a, "poolShortAlone", "const p = b.runner.kvPool() orelse return;", "if (p.busy()) return;");
    try expectNext(a, "poolShortAlone", "if (p.busy()) return;", "const first = b.poolFirst();");
    try t.expect(has(a, "xq.pathRan(\"pool_end_length\");"));
    try t.expect(has(a, ".hold => b.hold(i, \"the KV pool is full under it\"),"));
}

test "decouple (fn-watchdog4): the pool's tick and the rescued order run with the watchdog off too (tickFn, rescueFirst)" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    // tickFn's every statement, as fn-watchdog4 has them (a block's closing line starts inside it, so it is not one): the
    // only early returns are a direct engine, no pool, a running stream, nothing owned; fn-final: the census publish
    const tk = try body(&l, "pub fn tickFn(");
    const want = [_][]const u8{
        "const b: *Lanes = @ptrCast(@alignCast(ctx));",
        "if (b.direct) return;",
        "_ = b.runner.kvPool() orelse return;",
        "b.publishPool();",
        "var owned = false;",
        "for (0..b.slots) |i| if (b.owners[i]) |s| {",
        "if (!owned) return;",
        "b.settle() catch |e| {",
        "b.poolBetween() catch |e| std.log.warn(\"flash: progress watchdog: the pool's tick: {s}\", .{@errorName(e)});",
    };
    var got: usize = 0;
    var k = tk.first;
    while (k < tk.end) : (k += 1) {
        if (l.depth[k] != tk.d or l.line(k).len == 0) continue;
        if (got >= want.len or !std.mem.eql(u8, l.line(k), want[got])) {
            std.debug.print("decouple: tickFn's statement {d} is `{s}`, not `{s}`\n", .{ got + 1, l.line(k), if (got < want.len) want[got] else "(none)" });
            return error.TickChanged;
        }
        got += 1;
    }
    try t.expectEqual(want.len, got);
    // rescueFirst: no early return (the old one returned null with the watchdog off, before the rescued order)
    const rf = try body(&l, "fn rescueFirst(");
    try t.expect(!has(rf, "return null"));
    _ = try expectAt(rf, "rescueFirst", "return xq.pool_plan.firstRescued(b.rescue_seq[0..b.slots], elig[0..b.slots]);", 0);
}

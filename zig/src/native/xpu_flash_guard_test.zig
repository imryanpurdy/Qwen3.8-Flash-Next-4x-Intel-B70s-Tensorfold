//! fn-watchdog4c's progress guarantee for streams that wait on the KV pool, checked on the CPU from the sources
//! (FlashLanes cannot be built on the CPU: its runner is the TP4 engine on the cards), as xpu_flash_decouple_test.zig
//! checks fn-watchdog4's pool paths: each new path where it runs and unconditional at its site (no watchdog switch, no
//! other condition in front of it), so the page-count model in zig/src/xpu/qwen4exp_pool_sim_test.zig, which runs the
//! same pool_plan decisions in the same places, is the loop FlashLanes runs. fn-final (the D1 ruling) replaced the
//! 40 s admission stop with page-budget admission; these guards pin that:
//!   - poolFirst = the watchdog's first rescued, else waitFirst (the oldest stream on the host tier by spill_seq,
//!     pool_plan.firstWaiting, unless a refused start's claim waited first; no clock); firstWaiter (the pool's first
//!     waiter: poolFirst, else the claim) is the one reservation, counted in poolUsedFor whenever it binds the asker
//!     (reservesFor); rescueFirst is left only to poolFirst itself and the watchdog's rescueFn;
//!   - admitsAs admits only what fits beside a binding reservation (no spill path while it binds); a pass about to
//!     begin spills nothing for an older waiter (poolPressure) and claims its pages when refused; growth is measured on
//!     the cards alone;
//!   - roomFor takes back returns that landed (takeBack, shared with poolBetween) before poolPressure; its landing wait
//!     (pool_plan.land_wait_ms) and prefillFn's 4 s start wait are backstops behind Lanes.backstop
//!     (TF_FLASH_POOL_BACKSTOP=0), set nowhere but xpu_flash.zig's switch;
//!   - returnPages counts a return through pool_plan.returnPages (never past the pool);
//!   - every pause for the host tier stamps spill_ns beside spill_seq.
//! Their proof (kept with the window's CPU record): each path removed or gated in a scratch copy fails them.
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

test "guard (fn-final): the pool's first waiter is the rescued first, else the oldest on the host tier unless a refused start's claim waited first, by sequence (no clock), and every reservation site uses it" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    const pf = try body(&l, "fn poolFirst(");
    try t.expectEqualStrings("return b.rescueFirst() orelse b.waitFirst();", l.line(nextLine(pf, pf.first - 1).?));
    try t.expect(nextLine(pf, nextLine(pf, pf.first - 1).?) == null); // its only statement
    const wf = try body(&l, "fn waitFirst(");
    _ = try expectAt(wf, "waitFirst", "elig[i] = b.owners[i] != null and b.spilled[i];", 1);
    _ = try expectAt(wf, "waitFirst", "if (!any) return null;", 0);
    _ = try expectAt(wf, "waitFirst", "return xq.pool_plan.firstWaiting(b.spill_seq[0..b.slots], elig[0..b.slots], if (b.claim.s != null and !b.claim.head) b.claim.seq else std.math.maxInt(u64));", 0);
    try t.expect(!has(wf, "nowNs()")); // no clock decides who waits first
    var returns: usize = 0;
    var k = wf.first;
    while (k < wf.end) : (k += 1) returns += @intFromBool(word(l.code[l.starts[k]..l.lineEnd(k)], "return") != null);
    try t.expectEqual(@as(usize, 2), returns); // nothing else returns early
    // the first waiter: poolFirst, else the claim
    const fw = try body(&l, "fn firstWaiter(");
    _ = try expectAt(fw, "firstWaiter", "if (b.poolFirst()) |f| {", 0);
    _ = try expectAt(fw, "firstWaiter", "if (b.claim.s != null) return .{ .slot = null, .seq = b.claim.seq, .pages = b.claim.pages, .margin = 0 };", 0);
    // the one reservation: poolUsedFor adds the first waiter whenever it binds the asker, nothing else reserves
    const used = try body(&l, "fn poolUsedFor(");
    _ = try expectAt(used, "poolUsedFor", "if (!b.reservesFor(asker)) return used;", 0);
    try expectNext(used, "poolUsedFor", "if (!b.reservesFor(asker)) return used;", "const f = b.firstWaiter().?;");
    try expectNext(used, "poolUsedFor", "const f = b.firstWaiter().?;", "used += f.pages;");
    try expectNext(used, "poolUsedFor", "used += f.pages;", "if (asker != .first) used += f.margin;");
    const rv = try body(&l, "fn reservesFor(");
    try t.expect(has(rv, ".cards => false,") and has(rv, ".new, .first => true,") and has(rv, ".start => |seq| xq.pool_plan.reserves(f.seq, seq),"));
    // the sites: poolBetween's order, roomFor's and poolShortAlone's cancels, shortFn's count
    for ([_][]const u8{ "fn poolBetween(", "fn roomFor(", "fn poolShortAlone(" }) |sig| {
        const fb = try body(&l, sig);
        _ = try expectAt(fb, sig, "const first = b.poolFirst();", 0);
    }
    try t.expect(has(try body(&l, "pub fn shortFn("), "const counted = b.poolFirst() == slot or p.state(slot) != .out;"));
    // rescueFirst only in poolFirst and the watchdog's rescueFn (its own order); nowhere else
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, l.code, from, "b.rescueFirst()")) |at| : (from = at + 1) {
        const ln = l.lineOf(at);
        const in_pf = ln >= pf.first and ln < pf.end;
        const rf = try body(&l, "pub fn rescueFn(");
        if (!in_pf and !(ln >= rf.first and ln < rf.end)) {
            std.debug.print("guard: rescueFirst() used at line {d} (`{s}`): the pool's first return is poolFirst\n", .{ ln + 1, l.line(ln) });
            return error.RescueFirstSite;
        }
    }
    // the 40 s stop is gone from the code: no wait bound, no admission stop
    for ([_][]const u8{ "poolStops", "admitStops", "wait_bound_ns", "firstWaiter(b.spill_ns" }) |n| if (std.mem.indexOf(u8, l.code, n)) |at| {
        std.debug.print("guard: `{s}` at line {d}: a time-based admission stop again\n", .{ n, l.lineOf(at) + 1 });
        return error.TimerAdmission;
    };
}

test "guard (fn-final): admission is page-budget: what does not fit beside the reservation is held (no spill path while it binds); a pass about to begin spills nothing for an older waiter and claims its pages when refused; growth measures the cards alone; returns are counted within the pool" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    const ad = try body(&l, "pub fn admits(");
    try t.expectEqualStrings("return b.admitsAs(prompt, .new);", l.line(nextLine(ad, ad.first - 1).?));
    const a = try body(&l, "fn admitsAs(");
    try expectNext(a, "admitsAs", "if (want > p.capacity) return false;", "if (b.fair) return if (b.serial) b.serialAdmits(prompt) else b.fairAdmits(prompt);");
    try expectNext(a, "admitsAs", "const used = b.poolUsedFor(want, asker);", "if (used <= p.capacity) return true;");
    try expectNext(a, "admitsAs", "if (used <= p.capacity) return true;", "if (b.reservesFor(asker)) {");
    _ = try expectAt(a, "admitsAs", "if (b.reservesFor(asker)) {", 0);
    try expectNext(a, "admitsAs", "if (b.reservesFor(asker)) {", "xq.pathRan(\"pool_wait_reserve\");");
    try expectNext(a, "admitsAs", "xq.pathRan(\"pool_wait_reserve\");", "return false;");
    const sa = try body(&l, "fn serialAdmits(");
    _ = try expectAt(sa, "serialAdmits", "if (b.reservesFor(.new)) {", 0);
    try expectNext(sa, "serialAdmits", "if (used <= p.capacity) return true;", "if (b.reservesFor(.new)) {");
    const pp = try body(&l, "fn poolPressure(");
    _ = try expectAt(pp, "poolPressure", "const asker: Asker = if (starting) |st| b.startAsker(st.slot) else .cards;", 0);
    _ = try expectAt(pp, "poolPressure", "while (b.poolUsedFor(extra, asker) -| going > p.capacity) {", 0);
    _ = try expectAt(pp, "poolPressure", "if (starting != null and b.reservesFor(asker)) {", 1);
    try expectNext(pp, "poolPressure", "if (starting != null and b.reservesFor(asker)) {", "xq.pathRan(\"pool_start_hold\");");
    const ss = try body(&l, "fn startShort(");
    _ = try expectAt(ss, "startShort", "const others = b.poolUsedFor(0, b.startAsker(slot)) -| b.needPages(slot);", 0);
    const st = try body(&l, "fn prefillStepFn(");
    try t.expect(has(st, "} else if (!b.admitsAs(@intCast(s.prompt().len), .{ .start = s.pool_seq })) {"));
    try expectNext(st, "prefillStepFn", "xq.pathRan(\"pool_start_wait\");", "b.claimStart(s, pages.fit);");
    try expectNext(st, "prefillStepFn", "b.claimEnd(s);", "b.fill_at[sl] = try b.beginSlot(s, sl, !b.fair);"); // its first claimEnd: the pass begins
    for ([_][]const u8{ "fn releaseFn(", "fn forget(" }) |sig| try t.expect(has(try body(&l, sig), "b.claimEnd(s);"));
    // the first return's own resume and rescue measure beside its own pages (no second margin)
    try t.expect(has(try body(&l, "fn poolBetween("), "if (!busy and !b.poolShortFor(extra + floor, if (first == i) .first else .new)) p.resumeRequest(i);"));
    try t.expect(has(try body(&l, "pub fn rescueFn("), "while (b.poolUsedFor(want, .first) -| going > p.capacity) {"));
    const rp = try body(&l, "fn returnPages(");
    _ = try expectAt(rp, "returnPages", "return xq.pool_plan.returnPages(p.capacity, p.spill_pages[slot], b.needPages(slot));", 0);
}

test "guard (fn-watchdog4c): roomFor takes back landed returns before pricing and lets its spills land after; poolBetween shares takeBack" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    const r = try body(&l, "fn roomFor(");
    const back = "for (0..b.slots) |i| if (b.spilled[i] and b.takeBack(i)) xq.pathRan(\"pool_room_back\");";
    const lb = try expectAt(r, "roomFor", back, 0);
    const lp = try expectAt(r, "roomFor", "b.poolPressure(.{ .slot = slot, .pages = pages });", 0);
    // the landing wait (fn-watchdog4d): whenever the mapper is busy, bounded by the clock, not by a count of sleeps;
    // fn-final: a backstop only, behind Lanes.backstop (TF_FLASH_POOL_BACKSTOP=0)
    const lw = try expectAt(r, "roomFor", "if (b.backstop and p.busy()) {", 0);
    try expectNext(r, "roomFor", "if (b.backstop and p.busy()) {", "const until = nowNs() + xq.pool_plan.land_wait_ms * std.time.ns_per_ms;");
    try expectNext(r, "roomFor", "const until = nowNs() + xq.pool_plan.land_wait_ms * std.time.ns_per_ms;", "while (p.busy() and nowNs() < until) {");
    _ = try expectAt(r, "roomFor", "while (p.busy() and nowNs() < until) {", 1);
    try t.expect(lb < lp and lp < lw);
    try expectNext(r, "roomFor", back, "const first = b.poolFirst();");
    try t.expect(has(r, "var waited = false;"));
    // TF_FLASH_STEPS=0's whole-pass start wait: the clock too
    const pw = try body(&l, "fn prefillFn(");
    try t.expect(has(pw, "const until = nowNs() + 4 * std.time.ns_per_s;") and has(pw, "while (b.backstop and b.startShort(slot, pages) and nowNs() < until) {"));
    // fn-final (review, Nov 29): both bounds mark their EXPIRY (starvecheck's BACKSTOP counts it); a wait that ends inside
    // its bound marks nothing
    try t.expect(has(r, "if (waited and p.busy()) {") and has(r, "xq.pathRan(\"pool_backstop_expired\");"));
    try t.expect(has(pw, "if (spun) {") and has(pw, "xq.pathRan(\"pool_backstop_expired\");"));
    const pb = try body(&l, "fn poolBetween(");
    _ = try expectAt(pb, "poolBetween", "} else _ = b.takeBack(i);", 2); // the slot loop's if / else
    try t.expect(!has(pb, "p.resumed(i);")); // the in_done branch lives in takeBack only
    const tb = try body(&l, "fn takeBack(");
    try t.expect(has(tb, "p.resumed(i);") and has(tb, "b.spilled[i] = false;") and has(tb, "p.acknowledge(i);"));
}

test "guard (fn-watchdog4c): every pause for the host tier stamps spill_ns beside spill_seq" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    var seqs: usize = 0;
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, l.text, from, "b.spill_seq[v] = b.seq;")) |at| : (from = at + 1) {
        seqs += 1;
        const ln = l.lineOf(at);
        var k = ln + 1;
        while (l.line(k).len == 0) k += 1;
        if (!std.mem.eql(u8, l.line(k), "b.spill_ns[v] = nowNs();")) {
            std.debug.print("guard: line {d} sets spill_seq without spill_ns after it (`{s}`)\n", .{ ln + 1, l.line(k) });
            return error.SpillClock;
        }
    }
    try t.expectEqual(@as(usize, 2), seqs); // poolPressure and rescueFn
}

test "guard (fn-final): the backstops' switch is set only by TF_FLASH_POOL_BACKSTOP=0 with stepped prompts, and gates only the two clock-bounded waits" {
    var l = try load(lanes_src);
    defer l.deinit(t.allocator);
    var f = try load(flash_src);
    defer f.deinit(t.allocator);
    // FlashLanes reads it in roomFor's landing wait and prefillFn's start wait, nowhere else; never writes it
    var from: usize = 0;
    var reads: usize = 0;
    const r = try body(&l, "fn roomFor(");
    const pw = try body(&l, "fn prefillFn(");
    while (std.mem.indexOfPos(u8, l.code, from, "b.backstop")) |at| : (from = at + 1) {
        const ln = l.lineOf(at);
        if (!((ln >= r.first and ln < r.end) or (ln >= pw.first and ln < pw.end))) {
            std.debug.print("guard: b.backstop read at line {d} (`{s}`): it gates only the two backstop waits\n", .{ ln + 1, l.line(ln) });
            return error.BackstopSite;
        }
        reads += 1;
    }
    try t.expectEqual(@as(usize, 3), reads); // roomFor's skip marker and wait, prefillFn's wait
    // xpu_flash.zig: one write, under the switch's env and stepped prompts, with its TEST ONLY line and marker
    var writes: usize = 0;
    from = 0;
    while (std.mem.indexOfPos(u8, f.code, from, "h.back.backstop = false;")) |at| : (from = at + 1) writes += 1;
    try t.expectEqual(@as(usize, 1), writes);
    try t.expect(std.mem.indexOf(u8, f.text, "if (std.c.getenv(\"TF_FLASH_POOL_BACKSTOP\")) |v| if (std.mem.eql(u8, std.mem.span(v), \"0\")) {") != null);
    try t.expect(std.mem.indexOf(u8, f.text, "fq.pathRan(\"pool_backstop_off\");") != null);
    try t.expect(std.mem.indexOf(u8, f.text, "TF_FLASH_POOL_BACKSTOP=0: TEST ONLY") != null);
}

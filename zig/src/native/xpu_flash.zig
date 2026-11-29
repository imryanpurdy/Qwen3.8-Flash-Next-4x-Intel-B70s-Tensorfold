//! Qwen3.8-Flash-Next on the XPU lane host: the 27B's LaneServed shape over the Flash runner (one slot, no drafter),
//! with the prompt cache and its pinned-host tier (--prompt-cache-gib, --prompt-cache-host-gib).
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const fq = @import("xpu_flash");
const FlashLanes = @import("xpu_flash_lanes.zig").Lanes;
const sampling = lanes.sampling;
const topk = @import("xpu_flash_topk.zig");
const vl = fq.qwen_vl;
// the tokens the chat template wraps an image in: vision_start, image_pad, vision_end (text that spells one stays text)
const vis_markers = [3]u32{ 248053, 248056, 248054 };
const Allocator = std.mem.Allocator;

fn pickCtx(ctx: *anyopaque, row: []const f32, position: u64, s: api.Sampling) !u32 {
    const gpa: *const Allocator = @ptrCast(@alignCast(ctx));
    return pickRow(gpa.*, row, position, s);
}

fn pickRow(gpa: Allocator, row: []const f32, position: u64, s: api.Sampling) !u32 {
    // greedy: the first maximum (ties to the lower id), as sampling.choose takes it, without copying the
    // 248K-entry row into f64 values and ids first (4 MB a token)
    if (s.temperature <= 0) {
        var best: usize = 0;
        for (row, 0..) |v, i| {
            if (!std.math.isFinite(v)) return error.NonfiniteLogits;
            if (v > row[best]) best = i;
        }
        return @intCast(best);
    }
    if (s.top_k == 0 or s.top_k > 256) return pickAll(gpa, row, position, s);
    const k: usize = s.top_k;
    var vals: [256]f64 = undefined;
    var ids: [256]u64 = undefined;
    var n: usize = 0;
    // TF_SRV_SCAN_VEC: the same scan with xpu_flash_topk's 16-lane prefilter (the same vals, ids and count)
    if (topk.vec) {
        n = try topk.scanVec(u64, row, k, &vals, &ids);
    } else for (row, 0..) |v32, i| {
        const v: f64 = v32;
        if (!std.math.isFinite(v)) return error.NonfiniteLogits;
        if (n == k and !(v > vals[k - 1])) continue; // equal values keep the lower id, already held
        var j = if (n < k) n else k - 1;
        if (n < k) n += 1;
        while (j > 0 and v > vals[j - 1]) : (j -= 1) {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
        }
        vals[j] = v;
        ids[j] = i;
    }
    return @intCast(try sampling.choose(gpa, vals[0..n], ids[0..n], position, s));
}

fn pickAll(gpa: Allocator, row: []const f32, position: u64, s: api.Sampling) !u32 {
    const values = try gpa.alloc(f64, row.len);
    defer gpa.free(values);
    const ids = try gpa.alloc(u64, row.len);
    defer gpa.free(ids);
    for (values, ids, row, 0..) |*v, *id, x, i| {
        v.* = x;
        if (!std.math.isFinite(v.*)) return error.NonfiniteLogits;
        id.* = i;
    }
    return @intCast(try sampling.choose(gpa, values, ids, position, s));
}

const Served = struct {
    gpa: Allocator,
    back: FlashLanes,
    cfg: lanes.Config,
    wall: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null,
    io: std.Io = undefined,
    vis_cfg: ?vl.Config = null, // --vision: the checkpoint's processor settings (prepareImage)

    fn close(ptr: *anyopaque) void {
        const h: *Served = @ptrCast(@alignCast(ptr));
        h.host.stop();
        h.back.hostTierFree();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.cfg.deinit(h.gpa);
        for (h.back.first_logits) |l| if (l) |x| h.gpa.free(x);
        if (h.back.mask_bits) |x| h.gpa.free(x);
        if (h.back.masked_vals) |x| h.gpa.free(x);
        if (h.back.masked_ids) |x| h.gpa.free(x);
        h.gpa.destroy(@as(*Allocator, @ptrCast(@alignCast(h.back.pick_ctx))));
        h.back.runner.deinit();
        h.gpa.destroy(h);
    }
};

const Snaps = struct {
    fn of(ptr: *anyopaque) *Served {
        return @ptrCast(@alignCast(ptr));
    }
    fn bytes(ptr: *anyopaque, at: u32) u64 {
        return of(ptr).back.storeBytes(at); // keepBytes, or a direct host state's HOST_CHARGE
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
        const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
        return @ptrCast(try of(ptr).back.keepSave(s, at));
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {
        return error.RestoredInPrefill;
    }
    fn drop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        of(ptr).back.keepDrop(@ptrCast(@alignCast(saved)));
    }
};

fn gib(v: ?f64, default: f64) u64 {
    const g = v orelse default;
    return if (g > 0) std.math.lossyCast(u64, g * (1 << 30)) else 0;
}

/// --vision: an image's bytes as the tower's input (core/picture's decode, the processor's resize and patches).
fn prepareImage(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
    const h: *Served = @ptrCast(@alignCast(ctx));
    const p = try vl.geometry.prepare(h.io, a, bytes, h.vis_cfg.?, max_tokens);
    return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
}

/// /proc/meminfo's MemAvailable, bytes.
fn memAvailable() !u64 {
    const fd = std.c.open("/proc/meminfo", .{});
    if (fd < 0) return error.NoMeminfo;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return error.NoMeminfo;
    var it = std.mem.splitScalar(u8, buf[0..@intCast(n)], '\n');
    while (it.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var f = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \tkB");
        const kb = std.fmt.parseInt(u64, f.next() orelse return error.BadMeminfo, 10) catch return error.BadMeminfo;
        if (kb == 0) return error.BadMeminfo;
        return kb * 1024;
    }
    return error.BadMeminfo;
}

fn toGib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

/// Every card's VRAM by part (Runner.memParts: what each load phase allocated), the KV pool's capacity, the kept
/// states' budget and the headroom against the core total, and Sysman's free with the gap it leaves past the engine's
/// allocations: the driver's own memory and recorded command lists, which deviceBytes never counts. "since" is what
/// was allocated after load: the pool's pages as made, kept states, recorded steps' tables, lazy scratch, and every
/// image's tower planes, which deviceBytes keeps counting after they are freed (so after images the gap reads low).
fn vramLines(runner: *fq.Runner, tag: []const u8, pool_pages: usize, budget: u64, headroom: u64) void {
    for (0..4) |k| {
        const m = runner.memParts(k) orelse return;
        const v = runner.vramNow(k) catch |err| {
            std.log.warn("flash-next-xpu: card {d} VRAM {s}: unreadable ({s})", .{ k, tag, @errorName(err) });
            continue;
        };
        const p = m.parts;
        const P = fq.Runner.MemPart;
        const pool_b: u64 = @as(u64, pool_pages) * fq.pool.PAGE;
        // what the plan leaves: the core total less the load, the pool's capacity, the kept states' budget and the
        // headroom (about 0 on the fullest card, which sized the pool; the others' surplus is what balancing gains)
        const left = @as(f64, @floatFromInt(v.core)) - @as(f64, @floatFromInt(v.alloc -| m.since)) - @as(f64, @floatFromInt(pool_b + budget + headroom));
        var sys_buf: [160]u8 = undefined;
        const sys: []const u8 = if (v.sys) |x| std.fmt.bufPrint(&sys_buf, "Sysman free {d:.2} of {d:.2}, used past the engine's allocations {d:.2}", .{
            toGib(x.free), toGib(x.size), (@as(f64, @floatFromInt(x.size - @min(x.free, x.size))) - @as(f64, @floatFromInt(v.alloc))) / (1 << 30),
        }) catch "Sysman: ?" else "Sysman: unreadable";
        std.log.info("flash-next-xpu: card {d} VRAM GiB {s}: experts {d:.2} moe {d:.2} dense {d:.2} head {d:.2} vocab {d:.2} work {d:.2} ple {d:.2} slots {d:.2} tower {d:.2} = load {d:.2}, since {d:.2} (pool pages made {d:.2}); KV pool {d:.2} ({d} pages), prompt cache {d:.2}, headroom {d:.2}, left {d:.2} of core {d:.2}; {s}", .{
            k,                                    tag,
            toGib(p[@intFromEnum(P.experts)]),   toGib(p[@intFromEnum(P.moe)]),
            toGib(p[@intFromEnum(P.dense)]),     toGib(p[@intFromEnum(P.head)]),
            toGib(p[@intFromEnum(P.vocab)]),     toGib(p[@intFromEnum(P.work)]),
            toGib(p[@intFromEnum(P.ple)]),       toGib(p[@intFromEnum(P.slots)]),
            toGib(p[@intFromEnum(P.tower)]),     toGib(v.alloc -| m.since),
            toGib(m.since),                      toGib(runner.poolMade() * fq.pool.PAGE),
            toGib(pool_b),                       pool_pages,
            toGib(budget),                       toGib(headroom),
            left / (1 << 30),                    toGib(v.core),
            sys,
        });
    }
}

fn vramLog(runner: *fq.Runner, secs: u32, pool_pages: usize, budget: u64, headroom: u64) void {
    while (true) {
        var ts: std.c.timespec = .{ .sec = @intCast(secs), .nsec = 0 };
        while (std.c.nanosleep(&ts, &ts) != 0) {}
        vramLines(runner, "now", pool_pages, budget, headroom);
    }
}

/// A request is admitted when its prompt's pages are free in the KV pool or can be made free by spilling running
/// streams to the host tier within its budget (Lanes.admits).
fn poolFits(ctx: *anyopaque, prompt: u32, _: u32) bool {
    const b: *FlashLanes = @ptrCast(@alignCast(ctx));
    return b.admits(prompt);
}

/// Admit.never (the progress watchdog's immediate refusal): the largest prompt the KV pool could hold alone, when
/// `prompt` never fits it.
fn poolNever(ctx: *anyopaque, prompt: u32, _: u32) ?u32 {
    const b: *FlashLanes = @ptrCast(@alignCast(ctx));
    return b.neverFits(prompt);
}

const MtpK = struct { k: u32, sampled: u32, shared: u32, pin: bool };

/// TF_FLASH_MTP_K / _SAMPLED / _SHARED / _PIN (see open). Fails closed: a value that is not a whole number in
/// 1..MAX_DRAFTS refuses the start; the sampled and shared caps are at most k.
fn mtpK(a: Allocator, problem: *[]const u8) !MtpK {
    const S = struct {
        fn one(al: Allocator, pr: *[]const u8, name: [:0]const u8, dflt: u32) !u32 {
            const v = std.c.getenv(name) orelse return dflt;
            const n = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0;
            if (n == 0 or n > fq.MAX_DRAFTS) {
                pr.* = try std.fmt.allocPrint(al, "{s} is {s}: the XPU engine drafts 1 to {d} tokens a round", .{ name, std.mem.span(v), fq.MAX_DRAFTS });
                return error.BadDraftCount;
            }
            return n;
        }
    };
    const k = try S.one(a, problem, "TF_FLASH_MTP_K", fq.MTP_DRAFTS_DEFAULT);
    const sampled = @min(k, try S.one(a, problem, "TF_FLASH_MTP_K_SAMPLED", fq.MTP_DRAFTS_DEFAULT));
    const shared = @min(k, try S.one(a, problem, "TF_FLASH_MTP_K_SHARED", fq.MTP_DRAFTS_DEFAULT));
    const pin = if (std.c.getenv("TF_FLASH_MTP_K_PIN")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false;
    return .{ .k = k, .sampled = sampled, .shared = shared, .pin = pin };
}

/// The engine on the four cards: `context` tokens a stream, one stream at a time (the lane host queues).
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const context: u32 = @intCast(o.context orelse 32768);
    if (context < 256 or context > 262144) {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine holds 256 to 262144 tokens a stream of Qwen3.8-Flash-Next, not {d}", .{context});
        return null;
    }
    const resident = if (std.c.getenv("TF_FLASH_PLE")) |v| std.mem.eql(u8, std.mem.span(v), "resident") else false;
    const slots: u32 = @intCast(@min(@max(o.lanes, 1), fq.MAX_SLOTS));
    // the MTP head drafts unless --no-drafts (or TF_FLASH_MTP=0); its drafts never change a token (the trunk verifies)
    fq.mtp = o.drafts and if (std.c.getenv("TF_FLASH_MTP")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    // TF_FLASH_MTP_K=k (1..MAX_DRAFTS, default 3 = today): the head's drafts a round at most, verify windows of up to
    // k + 1 rows; the lane core's depth rule picks each round's depth up to it (TF_FLASH_MTP_K_PIN=1: a lone greedy
    // stream drafts k every round). Greedy replies never depend on it (the trunk verifies every draft). A sampled
    // stream drafts at most TF_FLASH_MTP_K_SAMPLED (default 3): any other depth than today's moves which rows the
    // rejection rule decides, so seeded sampled replies would differ from today's draws. A shared round (2+ streams)
    // drafts at most TF_FLASH_MTP_K_SHARED a stream (default 3: today's multi-stream policy, unmeasured deeper).
    const mk = mtpK(a, problem) catch return null;
    // TF_FLASH_PROGRESS_S (fn-watchdog; default 30, 0: off): the lane host's progress watchdog. A request with no prompt
    // chunk and no token for that long, while nothing it waits on moves, is rescued (its prompt first; a stream on the
    // host tier comes back first, colder ones spilled for it: Lanes.rescueFn), and ends at twice it with a retryable
    // 503 (code engine_stalled). Read before load: a value that is not seconds in [1, 3600] (or 0) refuses the start.
    const progress_ns = blk: {
        const v: []const u8 = if (std.c.getenv("TF_FLASH_PROGRESS_S")) |x| std.mem.span(x) else "30";
        break :blk api.progress.parseSeconds(v) orelse {
            problem.* = try std.fmt.allocPrint(a, "TF_FLASH_PROGRESS_S is seconds from 1 to 3600 (0: off), not {s}", .{v});
            return null;
        };
    };
    // TF_FLASH_PROGRESS_CAP (default 10): the absolute cap in multiples of TF_FLASH_PROGRESS_S: a request with no
    // progress of its own that long ends, whatever it waits on (2..120; anything else refuses the start). 10 x 30 s =
    // 300 s: the longest legitimate wait without progress of its own is a paused reply or a pool-room request behind a
    // max-context prefill (250K: 62 s solo, ~125 s at decode share 0.5 beside streams); 300 s is over twice that.
    const progress_cap = blk: {
        const v = std.c.getenv("TF_FLASH_PROGRESS_CAP") orelse break :blk api.progress.Watch.default_cap_mult;
        break :blk api.progress.parseCap(std.mem.span(v)) orelse {
            problem.* = try std.fmt.allocPrint(a, "TF_FLASH_PROGRESS_CAP is a whole multiple of TF_FLASH_PROGRESS_S from 2 to 120, not {s}", .{std.mem.span(v)});
            return null;
        };
    };
    // TF_FLASH_PROGRESS_TEST_STALL (off by default; the watchdog's positive control): rescue | fail | alt holds every
    // long prompt before its first chunk (lane_host_progress.testHeld). Anything else refuses the start.
    const progress_test = blk: {
        const v = std.c.getenv("TF_FLASH_PROGRESS_TEST_STALL") orelse break :blk api.progress.TestStall.off;
        break :blk api.progress.parseTestStall(std.mem.span(v)) orelse {
            problem.* = try std.fmt.allocPrint(a, "TF_FLASH_PROGRESS_TEST_STALL is rescue, fail or alt (0 or unset: off), not {s}", .{std.mem.span(v)});
            return null;
        };
    };
    if (progress_test != .off and progress_ns == 0) {
        problem.* = try std.fmt.allocPrint(a, "TF_FLASH_PROGRESS_TEST_STALL={s} needs the progress watchdog on (TF_FLASH_PROGRESS_S is 0)", .{@tagName(progress_test)});
        return null;
    }
    fq.setMtpDrafts(mk.k) catch unreachable;
    if (mk.k != fq.MTP_DRAFTS_DEFAULT or mk.sampled != fq.MTP_DRAFTS_DEFAULT or mk.shared != fq.MTP_DRAFTS_DEFAULT or mk.pin)
        std.log.info("flash-next-xpu: MTP drafts a round at most {d} (verify windows to {d} rows), sampled streams {d}, shared rounds {d}{s}", .{ mk.k, mk.k + 1, mk.sampled, mk.shared, if (mk.pin) ", lone greedy rounds pinned at k" else "" });
    // host RAM is one budget: the PLE table (26.8 GiB pinned, single stream needs it), the host prompt-cache tier,
    // then spill (sized below from what is left). The table needs the tier, a 20 GiB floor and one spilled 64K stream
    // (~5 GiB) to stay available beside it, or it streams from the checkpoint (TF_FLASH_PLE_HOST=0: always streams).
    fq.ple.host_table = if (std.c.getenv("TF_FLASH_PLE_HOST")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    fq.ple.host_reserve = gib(o.prompt_cache_host_gib, 0.0) + (25 << 30);
    // fn-hostmt (view by default since the Nov 26 hostmt window; =off restores the copy): TF_SRV_LOGITS=view a sampled
    // verify's logits rows read in place from the recorded step's pinned plane (no host copy); =mt the copy on four
    // threads. Before load: every graph records its layout
    {
        const m: []const u8 = if (std.c.getenv("TF_SRV_LOGITS")) |v| std.mem.span(v) else "view";
        const mode: fq.Runner.SrvLogits = if (std.mem.eql(u8, m, "view")) .view else if (std.mem.eql(u8, m, "mt")) .mt else if (std.mem.eql(u8, m, "0") or std.mem.eql(u8, m, "off")) .off else {
            problem.* = try std.fmt.allocPrint(a, "TF_SRV_LOGITS is view, mt or off, not {s}", .{m});
            return null;
        };
        fq.Runner.srvLogits(mode);
        std.log.info("flash: fn-hostmt: TF_SRV_LOGITS {s}", .{@tagName(mode)});
    }
    const runner = fq.Runner.initFlashSlots(o.dir, context, 4, !resident, slots) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine could not load {s}: {s}", .{ o.dir, @errorName(err) });
        return null;
    };
    // --vision: the image tower before the VRAM read below, so the KV pool leaves it room
    var vis_cfg: ?vl.Config = null;
    if (o.vision != null) {
        vis_cfg = fq.visionConfig(o.dir) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "--vision: {s} has no image tower the XPU engine reads ({s})", .{ o.dir, @errorName(err) });
            return null;
        };
        if (vis_cfg.?.out_hidden != fq.D or vis_cfg.?.image_token != vis_markers[1] or vis_cfg.?.vision_start != vis_markers[0] or vis_cfg.?.vision_end != vis_markers[2]) {
            problem.* = try std.fmt.allocPrint(a, "--vision: {s}'s vision config is not Flash-Next's (output width or image tokens differ)", .{o.dir});
            return null;
        }
        runner.visionOpen() catch |err| {
            problem.* = try std.fmt.allocPrint(a, "--vision: the XPU engine could not load the image tower: {s}", .{@errorName(err)});
            return null;
        };
    }
    var budget = gib(o.prompt_cache_gib, 2.0);
    // what every card has left after load: the prompt-cache clamp and the KV pool both depend on it, so a failed
    // read refuses the start (fail closed), never a skipped clamp
    const free = runner.minFreeVram() catch |err| {
        std.log.err("flash-next-xpu: CANNOT READ FREE VRAM ({s}): refusing to start; the prompt-cache clamp and the KV pool size need it", .{@errorName(err)});
        problem.* = try std.fmt.allocPrint(a, "the XPU engine could not read the cards' free VRAM ({s}), which its memory limits need", .{@errorName(err)});
        return null;
    };
    {
        // kept states live beside the model on every card: past the VRAM a card has left, the driver evicts to
        // system RAM (2026-11-22 02:44Z: --prompt-cache-gib 24 at 256K context pushed card 0 over, the xe
        // eviction took host RAM until the OOM killer ran). Keep 2 GiB a card of headroom.
        const room = free -| (2 << 30);
        if (budget > room) {
            std.log.warn("flash-next-xpu: --prompt-cache-gib {d:.1} passes the {d:.1} GiB a card has left after load (less 2 GiB headroom): kept states get {d:.1} GiB", .{ @as(f64, @floatFromInt(budget)) / (1 << 30), @as(f64, @floatFromInt(free)) / (1 << 30), @as(f64, @floatFromInt(room)) / (1 << 30) });
            budget = room;
        }
    }
    // the headroom the KV pool leaves every card past the kept states' budget: 1.5 GiB (recorded lists, the driver's
    // own memory, lazy scratch and an image's tower planes). TF_FLASH_POOL_HEADROOM_GIB (or TF_FLASH_HEADROOM_GIB):
    // another, sized from measured peaks (Nov 26: 1.0 GiB, the heaviest soak peak ~0.9 GiB under the driver's 30.3);
    // less than 0.5 GiB is refused
    var headroom: u64 = 3 << 29;
    if (std.c.getenv("TF_FLASH_POOL_HEADROOM_GIB") orelse std.c.getenv("TF_FLASH_HEADROOM_GIB")) |v| {
        const h = std.fmt.parseFloat(f64, std.mem.span(v)) catch {
            problem.* = try std.fmt.allocPrint(a, "TF_FLASH_HEADROOM_GIB is not a number: {s}", .{std.mem.span(v)});
            return null;
        };
        if (!(h >= 0.5)) {
            problem.* = try std.fmt.allocPrint(a, "TF_FLASH_HEADROOM_GIB {s} is below 0.5 GiB", .{std.mem.span(v)});
            return null;
        }
        headroom = std.math.lossyCast(u64, h * (1 << 30));
        std.log.warn("flash-next-xpu: TF_FLASH_HEADROOM_GIB: the KV pool leaves {d:.2} GiB a card of headroom (default 1.5)", .{h});
    }
    var pool_pages: usize = 0;
    {
        // the KV pool: what every card has left after load, less the kept states' budget and the headroom
        const pool_bytes = free -| budget -| headroom;
        std.log.info("flash-next-xpu: free VRAM after load {d:.2} GiB a card (the least card): KV pool = free - {d:.2} GiB of kept states - {d:.2} GiB of headroom", .{ @as(f64, @floatFromInt(free)) / (1 << 30), @as(f64, @floatFromInt(budget)) / (1 << 30), @as(f64, @floatFromInt(headroom)) / (1 << 30) });
        var pages = pool_bytes / fq.pool.PAGE;
        // TF_FLASH_POOL_GIB: a smaller pool (spill tests); never larger than what the cards have
        if (std.c.getenv("TF_FLASH_POOL_GIB")) |v| {
            const cap = std.fmt.parseFloat(f64, std.mem.span(v)) catch {
                problem.* = try std.fmt.allocPrint(a, "TF_FLASH_POOL_GIB is not a number: {s}", .{std.mem.span(v)});
                return null;
            };
            pages = @min(pages, std.math.lossyCast(usize, cap * (1 << 30)) / fq.pool.PAGE);
            std.log.warn("flash-next-xpu: TF_FLASH_POOL_GIB caps the KV pool at {d} pages a card", .{pages});
        }
        if (pages < runner.poolStreamPages(4096)) {
            problem.* = try std.fmt.allocPrint(a, "the XPU engine has {d:.1} GiB a card left for the KV pool after load and the prompt cache; a stream needs more", .{@as(f64, @floatFromInt(pool_bytes)) / (1 << 30)});
            return null;
        }
        runner.poolStart(pages) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "the XPU engine could not start its KV pool: {s}", .{@errorName(err)});
            return null;
        };
        const per_tok = runner.poolStreamPages(65536);
        std.log.info("flash-next-xpu: KV pool {d:.1} GiB a card: ~{d}K tokens across {d} streams of up to {d} (pages mapped as streams grow)", .{ @as(f64, @floatFromInt(pages * fq.pool.PAGE)) / (1 << 30), pages * 64 / per_tok, slots, context });
        pool_pages = pages;
    }
    vramLines(runner, "at boot", pool_pages, budget, headroom);
    const host_budget = gib(o.prompt_cache_host_gib, 0.0);
    // TF_FLASH_SNAP_DIRECT_HOST: states past the device tier (1) or every state (all) go straight to the host tier;
    // it needs one (fail closed: a switch that could keep nothing refuses the start)
    const snap_host = @import("xpu_qwen27").snap_host;
    const direct = snap_host.parseDirect(if (std.c.getenv("TF_FLASH_SNAP_DIRECT_HOST")) |v| std.mem.span(v) else null) catch {
        problem.* = try std.fmt.allocPrint(a, "TF_FLASH_SNAP_DIRECT_HOST is 0, 1 or all, not {s}", .{std.mem.span(std.c.getenv("TF_FLASH_SNAP_DIRECT_HOST").?)});
        return null;
    };
    if (direct != .off and host_budget == 0) {
        problem.* = try std.fmt.allocPrint(a, "TF_FLASH_SNAP_DIRECT_HOST={s} stores prompt states in the host tier: it needs --prompt-cache-host-gib", .{std.mem.span(std.c.getenv("TF_FLASH_SNAP_DIRECT_HOST").?)});
        return null;
    }
    const h = try gpa.create(Served);
    errdefer gpa.destroy(h);
    const gpa_box = try gpa.create(Allocator);
    errdefer gpa.destroy(gpa_box);
    gpa_box.* = gpa;
    h.gpa = gpa;
    h.cache = null;
    h.io = io;
    h.vis_cfg = vis_cfg;
    h.back = .{ .gpa = gpa, .runner = runner, .drafter = null, .pick = pickCtx, .pick_ctx = gpa_box, .slots = slots, .mtp_sampled = mk.sampled, .mtp_shared = mk.shared, .mtp_pin = mk.pin };
    h.back.pick_row = true; // fn-srvs1's TF_SRV_DRAW_PAR: `pick` is pickRow (its top-k draw is a scan, then choose)
    // TF_FLASH_PICK_THREADS's draws allocate from a thread-safe allocator (the values drawn do not depend on it)
    const mt_box = try gpa.create(Allocator);
    errdefer gpa.destroy(mt_box);
    mt_box.* = std.heap.smp_allocator;
    h.back.pick_ctx_mt = mt_box;
    h.back.ledger = snap_host.Ledger.init(host_budget);
    h.back.snap_direct = direct;
    h.back.device_budget = budget;
    // TF_FLASH_HOST_KEEP=1: host-tier states stay after a restore and leave only by LRU (xpu_flash_lanes.zig host_keep);
    // 0 or unset: as before. Anything else, or the switch without a host tier, refuses the start (fail closed)
    if (std.c.getenv("TF_FLASH_HOST_KEEP")) |v| {
        const x = std.mem.span(v);
        if (std.mem.eql(u8, x, "1")) {
            if (host_budget == 0) {
                problem.* = try std.fmt.allocPrint(a, "TF_FLASH_HOST_KEEP=1 keeps host-tier states after a restore: it needs --prompt-cache-host-gib", .{});
                return null;
            }
            h.back.host_keep = true;
            h.back.ledger.cap = snap_host.MAX_ROWS; // the budget, not the table, bounds the tier (nothing is in it yet)
            std.log.info("flash-next-xpu: TF_FLASH_HOST_KEEP=1: a host-tier state stays after each restore (restored H2D into the slot, never promoted) and leaves the tier only by LRU under its budget ({d} ledger rows)", .{h.back.ledger.cap});
        } else if (!(x.len == 0 or std.mem.eql(u8, x, "0"))) {
            problem.* = try std.fmt.allocPrint(a, "TF_FLASH_HOST_KEEP is 0 or 1, not {s}", .{x});
            return null;
        }
    }
    // TF_FLASH_HOST_SHALLOW=1 (fn-hostdeep's A/B): hostTake's old shallowest-first order; 0 or unset: deepest first
    if (std.c.getenv("TF_FLASH_HOST_SHALLOW")) |v| {
        const x = std.mem.span(v);
        if (std.mem.eql(u8, x, "1")) {
            h.back.host_shallow = true;
            std.log.info("flash-next-xpu: TF_FLASH_HOST_SHALLOW=1: host-tier restores try the shallowest match first (the old order)", .{});
        } else if (!(x.len == 0 or std.mem.eql(u8, x, "0"))) {
            problem.* = try std.fmt.allocPrint(a, "TF_FLASH_HOST_SHALLOW is 0 or 1, not {s}", .{x});
            return null;
        }
    }
    h.back.steps = if (std.c.getenv("TF_FLASH_STEPS")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    // the pool's fair policy (prompts in steps only: a whole pass cannot wait between chunks); off by default until it
    // meets its targets: TF_FLASH_POOL_FAIR=1 turns it on; unset or =0 is the policy before it (a starting prompt
    // spills the coldest decoding streams for its whole prompt)
    h.back.fair = h.back.steps and if (std.c.getenv("TF_FLASH_POOL_FAIR")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    // head-of-line waiters (fair): TF_FLASH_POOL_HOL=0 off; TF_FLASH_POOL_HOL_SHORT_S: a short request queues behind a
    // waiter only once it has waited that long (default 0: at once)
    h.back.hol = if (std.c.getenv("TF_FLASH_POOL_HOL")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    if (std.c.getenv("TF_FLASH_POOL_HOL_SHORT_S")) |v| h.back.hol_short_s = std.fmt.parseFloat(f64, std.mem.span(v)) catch 0;
    // serial (fair, default): one long prefill at a time, no whole-prompt reserve, a short floor; TF_FLASH_POOL_SERIAL=0:
    // the whole-prompt reserve and the head of line above
    h.back.serial = h.back.fair and if (std.c.getenv("TF_FLASH_POOL_SERIAL")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    if (std.c.getenv("TF_FLASH_POOL_SHORT_FLOOR")) |v| h.back.short_floor = std.fmt.parseInt(usize, std.mem.span(v), 10) catch h.back.short_floor;
    if (std.c.getenv("TF_FLASH_POOL_HEAD_WAIT_S")) |v| h.back.head_wait_s = std.fmt.parseFloat(f64, std.mem.span(v)) catch h.back.head_wait_s;
    if (std.c.getenv("TF_FLASH_POOL_MIN_DECODERS")) |v| h.back.min_decoders = std.fmt.parseInt(usize, std.mem.span(v), 10) catch h.back.min_decoders;
    // TF_FLASH_POOL_START_NEED=1 (off by default, bit-neutral): a starting prompt's pool pressure at its slot's position
    // 0 and, serial, its first chunk only (Lanes.start_need)
    h.back.start_need = if (std.c.getenv("TF_FLASH_POOL_START_NEED")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (h.back.start_need) std.log.info("flash-next-xpu: TF_FLASH_POOL_START_NEED=1: a starting prompt is priced at its slot's position 0{s}", .{if (h.back.serial) " and its first chunk (serial)" else ""});
    // TF_FLASH_POOL_BACKSTOP=0 (fn-final; TEST ONLY, the windows refuse it in prod's ENVS): the pool's two clock-bounded
    // waits (roomFor's landing wait, TF_FLASH_STEPS=0's whole-pass start wait) are backstops; off, the pool's progress
    // rests on page-budget admission alone (Lanes.backstop). Stepped prompts only: a whole pass has no claim
    if (std.c.getenv("TF_FLASH_POOL_BACKSTOP")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) {
        if (h.back.steps) {
            h.back.backstop = false;
            fq.pathRan("pool_backstop_off");
            std.log.warn("flash-next-xpu: TF_FLASH_POOL_BACKSTOP=0: TEST ONLY, the KV pool's landing wait and whole-pass start wait are off (page-budget admission alone)", .{});
        } else std.log.warn("flash-next-xpu: TF_FLASH_POOL_BACKSTOP=0 ignored with TF_FLASH_STEPS=0 (a whole pass has no claim on its pages): the backstops stay on", .{});
    };
    // TF_FLASH_GRAPH_COUNT=1 (off by default, a counter only): batched graphs recorded, named at each long prefill's end
    if (std.c.getenv("TF_FLASH_GRAPH_COUNT")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
        h.back.graph_count = true;
        fq.Runner.srvCount(true);
        fq.pathRan("graph_count");
    };
    // TF_FLASH_POOL_CHUNK_DECODE=rows (off by default; a multiple of 256 under 1,024): a long prompt's chunk while a
    // decoder runs is cut to that many rows (Lanes.chunk_decode; the same kernels a row, the window's bits)
    if (std.c.getenv("TF_FLASH_POOL_CHUNK_DECODE")) |v| {
        if (fq.chunkCapOf(std.mem.span(v))) |n| {
            h.back.chunk_decode = n;
            std.log.info("flash-next-xpu: TF_FLASH_POOL_CHUNK_DECODE={d}: a long prompt's chunk is cut to {d} rows while a decoder runs beside it (whole 1,024-row chunks when none does){s}", .{ n, n, if (h.back.steps) "" else "; no effect: prompts are not stepped (TF_FLASH_STEPS=0)" });
        } else std.log.warn("flash-next-xpu: TF_FLASH_POOL_CHUNK_DECODE={s} is not a multiple of 256 under 1,024: off", .{std.mem.span(v)});
    }
    if (h.back.serial) std.log.info("flash-next-xpu: KV pool policy: fair, serial (one long prefill at a time, oldest first, grown chunk by chunk beside what the others hold and {d} short streams' reserves; shorts start at once against the hard needs; the head waits {d:.0} s a level: decoders' margin, then the floor, then new shorts queue while {d} decoders run; a spill takes a long fill between chunks first; running streams keep their position plus {d} tokens; TF_FLASH_POOL_SERIAL=0 / TF_FLASH_POOL_SHORT_FLOOR / TF_FLASH_POOL_HEAD_WAIT_S / TF_FLASH_POOL_MIN_DECODERS / TF_FLASH_POOL_FAIR unset or =0: off)", .{ h.back.short_floor, h.back.head_wait_s, h.back.min_decoders, fq.pool_fair.grow() }) else if (h.back.fair) std.log.info("flash-next-xpu: KV pool policy: fair (a long prompt waits for pages, chunk by chunk; running streams keep their position plus {d} tokens; a spill takes a long prompt mid-pass first; TF_FLASH_POOL_FAIR unset or =0: off); head of line {s} (a waiting long prompt's reserve is promised against every request after it; shorts queue behind it after {d:.0} s; TF_FLASH_POOL_HOL=0 / TF_FLASH_POOL_HOL_SHORT_S)", .{ fq.pool_fair.grow(), if (h.back.hol) "on" else "off", h.back.hol_short_s }) else std.log.info("flash-next-xpu: KV pool policy: a starting prompt spills the coldest streams for its whole prompt (TF_FLASH_POOL_FAIR unset or not 1, or TF_FLASH_STEPS=0)", .{});
    {
        // pinned host for spills: what the box has available less the host prompt-cache tier and a 20 GiB floor
        // (health.sh fails under 12 GiB; the CPU reference and the page cache need room). Fails closed: an
        // unreadable MemAvailable, or room for less than one 64K stream, refuses the start.
        const avail = memAvailable() catch |err| {
            std.log.err("flash-next-xpu: CANNOT READ MemAvailable ({s}): refusing to start; the spill budget needs it", .{@errorName(err)});
            problem.* = try std.fmt.allocPrint(a, "the XPU engine could not read the host's available memory ({s}), which its spill budget needs", .{@errorName(err)});
            return null;
        };
        // at most the design's 40 GiB by default (a long CPU reference on this box needs the rest); MemAvailable caps it
        var spill = @min(avail -| host_budget -| (20 << 30), 40 << 30);
        if (std.c.getenv("TF_FLASH_SPILL_GIB")) |v| {
            const g = std.fmt.parseFloat(f64, std.mem.span(v)) catch {
                problem.* = try std.fmt.allocPrint(a, "TF_FLASH_SPILL_GIB is not a number: {s}", .{std.mem.span(v)});
                return null;
            };
            spill = @min(spill, std.math.lossyCast(u64, g * (1 << 30)));
        }
        const one = @as(u64, runner.poolStreamPages(65536)) * fq.pool.PAGE * 4;
        if (spill < one) {
            problem.* = try std.fmt.allocPrint(a, "the host has {d:.1} GiB available: after the {d:.1} GiB prompt-cache tier and a 20 GiB floor, less than one 64K stream ({d:.1} GiB) is left to spill to", .{ @as(f64, @floatFromInt(avail)) / (1 << 30), @as(f64, @floatFromInt(host_budget)) / (1 << 30), @as(f64, @floatFromInt(one)) / (1 << 30) });
            return null;
        }
        h.back.spill_budget = spill;
        // the pool refuses a spill past it before any page leaves (the lanes' admission and victims are priced
        // against the same budget first, so a refusal is a backstop)
        if (runner.kvPool()) |p| @atomicStore(usize, &p.host_cap, spill, .seq_cst);
        if (direct != .off) {
            // the write-through tier's arena, sized from the host RAM at boot as the pool is from VRAM (Nov 26):
            // min(--prompt-cache-host-gib, MemAvailable - the spill budget - a 16 GiB floor), whole GiB, pinned now.
            // MemAvailable was read before it (the PLE table already pinned), so with every spill at its budget the
            // box keeps the floor; the two never count the same RAM.
            const floor: u64 = 16 << 30;
            const room = avail -| spill -| floor;
            const arena_bytes = @min(host_budget, room) / (1 << 30) * (1 << 30);
            std.log.info("flash-next-xpu: write-through arena = min({d:.1} GiB --prompt-cache-host-gib, {d:.1} GiB MemAvailable - {d:.1} GiB spill budget - {d:.1} GiB floor = {d:.1}) = {d:.1} GiB", .{ toGib(host_budget), toGib(avail), toGib(spill), toGib(floor), toGib(room), toGib(arena_bytes) });
            if (arena_bytes < 1 << 30) {
                std.log.err("flash-next-xpu: TF_FLASH_SNAP_DIRECT_HOST: less than 1 GiB of host RAM is left for the write-through tier: refusing to start", .{});
                problem.* = try std.fmt.allocPrint(a, "TF_FLASH_SNAP_DIRECT_HOST: {d:.1} GiB available less the {d:.1} GiB spill budget and a 16 GiB floor leaves under 1 GiB for the host tier", .{ toGib(avail), toGib(spill) });
                return null;
            }
            const w = runner.wtStart(arena_bytes) catch |err| {
                std.log.err("flash-next-xpu: TF_FLASH_SNAP_DIRECT_HOST: could not pin the {d:.1} GiB host tier ({s}): refusing to start", .{ toGib(arena_bytes), @errorName(err) });
                problem.* = try std.fmt.allocPrint(a, "TF_FLASH_SNAP_DIRECT_HOST: the XPU engine could not pin its {d:.1} GiB host tier ({s})", .{ toGib(arena_bytes), @errorName(err) });
                return null;
            };
            const cap = h.back.ledger.cap; // TF_FLASH_HOST_KEEP's rows, set above, survive the arena's budget
            h.back.ledger = snap_host.Ledger.init(arena_bytes);
            h.back.ledger.cap = cap;
            const after = memAvailable() catch 0;
            const al = w.arenaLine();
            std.log.info("flash-next-xpu: write-through host tier: {d} MiB pinned in {d:.0} ms as {d} slabs of 2 MiB (MemAvailable {d:.1} -> {d:.1} GiB; with spills at their {d:.1} GiB budget {d:.1} GiB would be left); copies on queue group {d} engine {d}{s}", .{ al.total_mib, w.pin_ms, w.a.total(), toGib(avail), toGib(after), toGib(spill), toGib(after -| spill), w.queue[0], w.queue[1], if (w.shared) " (shared with Q4_POVL's and the KV pool mapper's)" else " (its own engine)" });
        }
        const long = @as(u64, runner.poolStreamPages(125_000 + fq.pool.slack())) * fq.pool.PAGE * 4;
        std.log.info("flash-next-xpu: pinned host at boot: {d:.1} GiB available, less the {d:.1} GiB prompt-cache tier and a 20 GiB floor: KV spills up to {d:.1} GiB (four cards; a 125K stream spills {d:.2} GiB)", .{ @as(f64, @floatFromInt(avail)) / (1 << 30), @as(f64, @floatFromInt(host_budget)) / (1 << 30), @as(f64, @floatFromInt(spill)) / (1 << 30), @as(f64, @floatFromInt(long)) / (1 << 30) });
    }
    if (h.back.host_keep) std.log.info("flash-next-xpu: TF_FLASH_HOST_KEEP=1: the host tier's ledger has {d} rows ({d} MiB budget)", .{ h.back.ledger.cap, h.back.ledger.host_budget >> 20 });
    if (runner.hasHead()) {
        try h.back.measure(); // the depth rule prices drafts against the windows' and the head's measured ms
        std.log.info("flash-next-xpu: MTP head, a pass {d:.2} ms; windows 1-{d} rows {d:.1}-{d:.1} ms", .{ h.back.head_ms, h.back.timed, h.back.costs[0].ms, h.back.costs[h.back.timed - 1].ms });
        vramLines(runner, "after the measured windows", pool_pages, budget, headroom);
    }
    // TF_FLASH_VRAM_LOG=SECONDS: every card's line again every SECONDS (recorded steps, kept states and the pool's pages
    // as they grow; Sysman reads only, the engine untouched)
    if (std.c.getenv("TF_FLASH_VRAM_LOG")) |v| {
        const secs = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0;
        if (secs > 0) {
            const t = try std.Thread.spawn(.{}, vramLog, .{ runner, secs, pool_pages, budget, headroom });
            t.detach();
        }
    }
    h.back.copyOptions(); // TF_FLASH_COPY: before the pre-record, whose head set follows the copy windows' width
    try h.back.adaptOptions(); // TF_FLASH_DEPTH_ADAPT (fn-depth): before the pre-record (its multi-window depth cap)
    try h.back.prerecord(); // Q4_GRAPH_ANYSLOT / Q4_HGRAPH_ANYSLOT: every shape the lanes can produce, before serving
    vramLines(runner, "after the pre-record", pool_pages, budget, headroom);
    try h.back.initOptions(); // TF_FLASH_TIMING=2, TF_FLASH_LOGIT_ROWS, TF_FLASH_PICK_THREADS (after measure: no laps)
    runner.servingBegin(); // fn-wgraph: every graph recorded from here counts as recorded while serving
    h.cfg = try lanes.Config.init(gpa, h.back.facts(), 16, 15);
    errdefer h.cfg.deinit(gpa);
    h.wall = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, h.back.backend(), h.wall.clock());
    errdefer h.core.deinit();
    h.back.adaptLine(h.core.rule.k); // TF_FLASH_DEPTH_ADAPT's line, from the rule the engine runs (fn-adapt3)
    // stepped prompts: decoders get half the wall time while a long prompt fills (the lane host default, all of it to
    // the prompt, left 14 streams at 0.6 tok/s beside a 200K prefill); --decode-share overrides
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .name = "flash-next-xpu", .draft_sources = .{ .drafter = null, .mtp = runner.hasHead() }, .lanes = slots, .context_window = context, .prefill_step = 0, .structures = true, .admit = .{ .ctx = &h.back, .fits = poolFits, .never = &poolNever }, .decode_share = if (h.back.steps) o.decode_share orelse 0.5 else o.decode_share });
    h.host.progress.after_ns = progress_ns;
    // fn-final (review, Nov 29): the KV pool's census on /metrics (kv_pool_*_tokens) and /v1/load, from the engine
    // thread as it changes (FlashLanes.publishPool), its first one now, before the engine thread owns the pool
    if (runner.kvPool() != null) {
        h.host.capacity = .{ .mode = .paged };
        h.back.host = &h.host;
        h.back.publishPool();
    }
    h.host.progress.cap_mult = progress_cap;
    h.host.progress.test_stall = progress_test;
    // the KV pool's PoolFull fix (fn-watchdog4, Nov 28: a streaming request dying because the pool filled is an
    // engine correctness bug): on whether or not the progress watchdog is (TF_FLASH_PROGRESS_S=0 turns off only the
    // watchdog's rescues and ends). The pool's tick every host loop (FlashLanes.tickFn: held streams run again, the next
    // return asked back, while no stream runs), and a short prompt the pool refused ends that visit's short prompts
    // (FlashLanes counts Stream.steps_ran)
    h.host.progress.upkeep = .{ .ctx = &h.back, .tick = FlashLanes.tickFn };
    h.host.progress.steps = true;
    std.log.info("flash-next-xpu: KV pool full under a stream: a prompt pass begins only when its pages fit, a chunk whose pages did not come runs again after room is made, a whole pass goes back to the queue, a reply's growth spills or holds colder streams, a reply at the pool's end ends as length; never PoolFull mid-stream, the progress watchdog on or off", .{});
    // fn-final (the D1 ruling): the pool's own progress guarantee for streams that wait on it is page-budget admission
    // (FlashLanes.firstWaiter / poolUsedFor / claimStart), the watchdog on or off; the two clock waits are backstops
    std.log.info("flash-next-xpu: KV pool admission by page budget: the first stream on the host tier (or a refused prompt start, whichever waited first) has its pages reserved from the moment it waits; a new prompt pass, short or long, begins only when its pages fit beside that reservation and is held otherwise; the streams on the cards are never spilled for it; no timer; a stream brought back is mapped ahead only once it runs; backstops (the 2 s landing wait, the 4 s whole-pass start wait) {s}; the progress watchdog on or off", .{if (h.back.backstop) "on" else "OFF (TF_FLASH_POOL_BACKSTOP=0, test only)"});
    if (progress_ns > 0) {
        h.host.progress.rescue = .{ .ctx = &h.back, .call = FlashLanes.rescueFn, .short = FlashLanes.shortFn };
        const ts = @as(f64, @floatFromInt(progress_ns)) / 1e9;
        std.log.info("flash-next-xpu: progress watchdog on: a request with no prompt chunk and no token for {d:.0} s is rescued (again every {d:.0} s while it gets closer), whatever it waits on; only when the engine makes no progress on any request for {d:.0} s (a livelock) does the youngest stalled request end with a retryable 503 (engine_stalled); absolute cap {d:.0} s of no progress of its own, waits on others included (TF_FLASH_PROGRESS_CAP={d}); a request the KV pool can never hold ends at once (400 context_length_exceeded); TF_FLASH_PROGRESS_S=0: off", .{ ts, ts, 2 * ts, ts * @as(f64, @floatFromInt(progress_cap)), progress_cap });
        if (progress_test != .off) std.log.warn("flash-next-xpu: TF_FLASH_PROGRESS_TEST_STALL={s}: TEST ONLY, every long prompt is held before its first chunk ({s})", .{ @tagName(progress_test), switch (progress_test) {
            .rescue => "each released at its rescue",
            .fail => "none released: each is rescued while others progress and ends at the cap; alone, at twice the threshold (a global stall)",
            else => "the 1st, 3rd, ... released at their rescue; the 2nd, 4th, ... held for good (the cap beside others, twice the threshold alone)",
        } });
    } else std.log.info("flash-next-xpu: progress watchdog off (TF_FLASH_PROGRESS_S=0); a request the KV pool can never hold still ends at once (400 context_length_exceeded)", .{});
    // the fair pool's fill order (lane_host_fill `pool`): the oldest long prompt that can run takes the chunk, the
    // waiting ones before it polled each visit (the head-of-line waiters' FCFS), bursts while every decoder is fresh.
    // TENSORFOLD_PREFILL_POLICY set: that order instead.
    if (h.back.fair and std.c.getenv("TENSORFOLD_PREFILL_POLICY") == null) h.host.share.policy = .pool;
    // fcfs steps the oldest long prompt every visit whether or not it can run: a head-of-line waiter there would hold
    // the fills whose pages it waits for, for good
    if (h.back.fair and (h.back.hol or h.back.serial) and h.host.share.policy == .fcfs) {
        std.log.warn("flash-next-xpu: TENSORFOLD_PREFILL_POLICY=fcfs under the fair pool's head of line would stall: the `pool` order instead (oldest long prompt that can run)", .{});
        h.host.share.policy = .pool;
    }
    {
        const sh = h.host.share;
        std.log.info("flash-next-xpu: prompt steps: order {s}, prompt share {d:.2} (--decode-share); bursts {s}: more chunks a visit while every decoder's last token is under {d} ms through the next chunk, up to {d} ms a visit, then the decoders' {d:.2} share of it (TENSORFOLD_PREFILL_BURST_AGE_MS / TENSORFOLD_PREFILL_BURST_MS=0: off / TENSORFOLD_PREFILL_BURST_DECODE)", .{ @tagName(sh.policy), sh.p, if (sh.policy == .pool and sh.burst_ns > 0) "on" else "off", @divTrunc(sh.burst_age_ns, std.time.ns_per_ms), @divTrunc(sh.burst_ns, std.time.ns_per_ms), sh.burst_decode });
    }
    if (vis_cfg) |c| {
        const vo = o.vision.?;
        // v1 tower attention is scalar (O(patches^2)): 1,024 image tokens a request unless --vision-image-tokens says
        const tokens: u32 = if (vo.image_tokens_set) vo.image_tokens else @min(vo.image_tokens, 1024);
        h.host.info_.vision = .{ .ctx = h, .prepare = prepareImage, .image_token = c.image_token, .markers = &vis_markers, .image_tokens = tokens, .max_images = vo.max_images, .explain = vl.geometry.problem };
        std.log.info("flash-next-xpu: image input on (tower on card 3): {d} image tokens and {d} images a request", .{ tokens, vo.max_images });
    }
    // the store plans and keeps the marks; with no device tier (--prompt-cache-gib 0) and the direct switch on it
    // still plans them, against a nominal budget of HOST_CHARGE states that is not taken from the KV pool
    const store_budget: u64 = if (budget > 0) budget else if (direct != .off) snap_host.HOST_CHARGE * snap_host.MAX_ENTRIES else 0;
    if (store_budget > 0) {
        // planned on the prompt pass's own chunk grid (TMAX, 1,024 rows; fn-grid1024, Nov 27): chunkSlot restarts its
        // TMAX chunks at a resume and cuts at every mark, so at a 64-row grid a restored remainder ran off the cold
        // pass's chunk grid and a near-tie could round the other way (hostkeep-20261126 turn 2); on TMAX every mark and
        // resume is a cold cut and a cache-on pass runs the no-cache pass's chunks (core/prompt_cache_grid_test.zig)
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .planned = true, .grid = @intCast(fq.TMAX) }, store_budget);
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        std.log.info("flash-next-xpu: prompt cache of {d:.1} GiB{s}", .{ @as(f64, @floatFromInt(budget)) / (1 << 30), if (host_budget > 0) " plus a pinned-host tier" else "" });
        switch (direct) {
            .off => {},
            .over => std.log.info("flash-next-xpu: TF_FLASH_SNAP_DIRECT_HOST=1: prompt states over {d} MiB a card go straight to the {d:.1} GiB host tier and restore from it in place", .{ budget >> 20, @as(f64, @floatFromInt(host_budget)) / (1 << 30) }),
            .all => std.log.info("flash-next-xpu: TF_FLASH_SNAP_DIRECT_HOST=all: every prompt state goes straight to the {d:.1} GiB host tier and restores from it in place", .{@as(f64, @floatFromInt(host_budget)) / (1 << 30)}),
        }
    }
    errdefer if (h.cache) |*store| store.deinit();
    try h.host.start();
    std.log.info("flash-next-xpu: tp=4, 1 stream of {d} tokens, PLE {s}", .{ context, if (resident) "resident" else "streamed from the checkpoint" });
    return .{ .engine = h.host.engine(), .close = Served.close, .ctx = h };
}

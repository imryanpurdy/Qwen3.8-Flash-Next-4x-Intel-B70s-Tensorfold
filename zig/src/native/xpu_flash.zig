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
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .name = "flash-next-xpu", .draft_sources = .{ .drafter = null, .mtp = runner.hasHead() }, .lanes = slots, .context_window = context, .prefill_step = 0, .structures = true, .admit = .{ .ctx = &h.back, .fits = poolFits }, .decode_share = if (h.back.steps) 0.5 else null });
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

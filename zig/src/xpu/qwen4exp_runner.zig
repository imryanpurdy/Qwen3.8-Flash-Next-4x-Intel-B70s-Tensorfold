//! Qwen3.8-Flash-Next (qwen4_exp) behind the XPU lane host: the method set native/xpu_lanes.zig drives
//! (select, reset, prompt, step, verifyMulti/keepPaths, logits, the prompt-cache snapshots and their
//! pinned-host tier) over qwen4exp_l1's four-card forward. One slot: the lane host queues further
//! streams. No drafter: `drafter` is the shape the lane code compiles against, never constructed.
const std = @import("std");
pub const ze = @import("ze");
const l1 = @import("qwen4exp_l1.zig");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const plem = @import("qwen4exp_ple_dev.zig");
const pleref = @import("qwen4exp_ple_ref.zig");


pub const MAX_SLOTS = 1;
pub const VOCAB: usize = l1.VOCAB;
pub const D: usize = l1.D;
pub const MASK_WORDS = (VOCAB + 31) / 32;
pub const TAP_LAYERS = [5]usize{ 0, 0, 0, 0, 0 };
const NLY = l1.NLY;
const AKV: usize = 2;
const KV_ROW: usize = AKV * 256 * 2; // bf16 K (or V) bytes a position, one layer
const GDN_STATE: usize = l1.GV * 128 * 128 * 4;
const GDN_CONV: usize = 3 * l1.NCONV * 2;
const PLE_TAIL: usize = pleref.NT * pleref.WIDE * 2;
const IDX_ROW: usize = 128 * 2; // the indexer's raw key a position, and its pooled key a 4-key block (bf16)

/// An attention layer's kept bytes at `at` tokens: K rows, V rows, raw index keys, pooled blocks.
fn attnBytes(at: usize) usize {
    return 2 * at * KV_ROW + at * IDX_ROW + at / 4 * IDX_ROW;
}

pub fn now() f64 {
    return @as(f64, @floatFromInt(l1.nowNs())) / 1e9;
}

pub fn off(p: *anyopaque, bytes: usize) *anyopaque {
    return dv.off(p, bytes);
}

/// Prompt chunks of up to TMAX rows from the call's start, cut so a remainder under 64 rows runs on
/// its own: the GDN chunk kernels take multiples of 64, shorter rows go through the step kernels.
pub fn chunkEnd(at: usize, len: usize) usize {
    const left = len - at;
    if (left <= l1.T) return len;
    if (left >= l1.TMAX) return at + l1.TMAX;
    return at + left / l1.T * l1.T;
}

/// Rank 0 as the lane code sees it: a drain and an allocation.
pub const RDev = struct {
    dev: *dv.Dev,
    allocated: u64 = 0,
    pub fn sync(r: *RDev) !void {
        try r.dev.sync();
    }
    pub fn alloc_(r: *RDev, n: usize) !*anyopaque {
        r.allocated += n;
        return r.dev.alloc(n);
    }
};

pub fn freeAfterQueue(d: *RDev, p: *anyopaque) void {
    d.dev.sync() catch return;
    d.dev.g.free(p);
}

/// The drafter the 27B lane code can attach; Flash-Next serves without one (its MTP head is a later rung).
pub const drafter = struct {
    pub const WIN: usize = 0;
    pub const Draw = struct { ctx: *anyopaque, row: *const fn (*anyopaque, u32, u64) anyerror!u32, gumbel: *const fn (*anyopaque, u64, u64) f64, temperature: f64 };
    pub const Round = struct { tokens: []const u32, terminal: u32, drafted: u32, accepted: u32 };
    pub const Drafter = struct {
        pub fn ctxBytes() usize {
            return 0;
        }
        pub fn use(_: *Drafter, _: u32) !void {
            return error.NoDrafter;
        }
        pub fn reset(_: *Drafter) void {}
        pub fn skip(_: *Drafter, _: u32) void {}
        pub fn addTaps(_: *Drafter, _: *anyopaque, _: u32) !void {
            return error.NoDrafter;
        }
        pub fn saveCtx(_: *Drafter, _: u32, _: *anyopaque) ![2]u32 {
            return error.NoDrafter;
        }
        pub fn restoreCtx(_: *Drafter, _: u32, _: *anyopaque, _: [2]u32) !void {
            return error.NoDrafter;
        }
        pub fn end(_: *Drafter) u64 {
            return 0;
        }
        pub fn restart(_: *Drafter, _: u64) void {}
        pub fn deinit(_: *Drafter) void {}
    };
    pub fn treeRound(_: *Drafter, _: u32, _: u32, _: u32, _: ?Draw, _: *[16]u32) !Round {
        return error.NoDrafter;
    }
};

pub const Runner = struct {
    gen: *l1.Gen,
    ck: *ck.Ck,
    d: RDev,
    tp: u32 = 4,
    pos: u32 = 0,
    last: u32 = 0,
    slot: u32 = 0,
    context: u32,
    seqs: [MAX_SLOTS]struct { pos: u32 = 0, last: u32 = 0 } = @splat(.{}),
    block: [16]u32 = @splat(0),
    taps_on: bool = false,
    on_taps: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque, *anyopaque, u32) anyerror!void } = null,
    acts: struct { taps: *anyopaque },
    logit_rows: []f32, // [16][VOCAB]: the last forward's wanted rows
    nlog: usize = 0,
    ids32: [l1.TMAX]i32 = @splat(0),

    pub const Win = struct { slot: u32, ids: []const u32, parents: ?[]const i32 = null };

    /// One kept slot state at `at` prompt tokens: every GDN layer's recurrence and conv window, every
    /// attention layer's K/V rows [0, at), the PLE block's 9-row window and n-gram history.
    pub const Snap = struct {
        at: u32,
        bytes: usize,
        tier: Tier = .device,
        gdn: [NLY]?*anyopaque = @splat(null), // GDN state then conv window, one buffer a GDN layer
        kv: [NLY]?*anyopaque = @splat(null), // K rows then V rows, one buffer an attention layer
        ple: ?*anyopaque = null,
        hist: [2]u32 = .{ pleref.eos, pleref.eos },

        pub const Tier = enum { device, host };
    };

    pub fn init(dir: []const u8, context: u32) !*Runner {
        return initTp(dir, context, 4);
    }

    /// `ple_stream`: the n-gram table read from the checkpoint per lookup (NVMe + page cache) instead of
    /// 6.7 GiB a card resident.
    pub fn initTp(dir: []const u8, context: u32, tp_arg: u32) !*Runner {
        return initFlash(dir, context, tp_arg, true);
    }

    pub fn initFlash(dir: []const u8, context: u32, tp_arg: u32, ple_stream: bool) !*Runner {
        if (tp_arg != 4) return error.FlashNeedsTp4;
        const gpa = std.heap.c_allocator;
        l1.setContext(context);
        l1.lean = true;
        l1.ple_mode = if (ple_stream) .stream else .resident;
        const c = try gpa.create(ck.Ck);
        errdefer gpa.destroy(c);
        c.* = try ck.Ck.open(std.heap.page_allocator, dir); // the engine frees the reader's buffers with page_allocator
        const g = try gpa.create(l1.Gen);
        errdefer gpa.destroy(g);
        g.* = try l1.Gen.init(c);
        const r = try gpa.create(Runner);
        r.* = .{
            .gen = g,
            .ck = c,
            .d = .{ .dev = &g.tp.devs[0] },
            .context = context,
            .acts = .{ .taps = g.log_dev },
            .logit_rows = try gpa.alloc(f32, 16 * VOCAB),
        };
        try l1.resetStates(g);
        for (0..4) |k| std.debug.print("flash: card {d} allocated {d:.2} GiB after load (context {d})\n", .{ k, @as(f64, @floatFromInt(g.tp.devs[k].g.deviceBytes())) / (1 << 30), context });
        return r;
    }

    pub fn deinit(r: *Runner) void {
        r.d.dev.sync() catch {};
        // the process exits with the server; the cards' memory goes with the Level Zero context
    }

    pub fn deviceName(r: *Runner) []const u8 {
        return std.mem.sliceTo(&r.d.dev.g.props.name, 0);
    }

    pub fn select(r: *Runner, slot: u32) !void {
        if (slot >= MAX_SLOTS) return error.BadSlot;
        r.slot = slot;
    }

    pub fn store(r: *Runner) void {
        r.seqs[r.slot] = .{ .pos = r.pos, .last = r.last };
    }

    pub fn reset(r: *Runner) !void {
        try l1.resetStates(r.gen);
        r.pos = 0;
        r.last = 0;
        r.nlog = 0;
        r.store();
    }

    fn run(r: *Runner, ids: []const u32, want: usize) !void {
        if (r.pos + ids.len > r.context) return error.ContextFull;
        for (ids, 0..) |t, i| r.ids32[i] = @intCast(t);
        try l1.forwardRows(r.gen, r.ids32[0..ids.len], ids.len, r.pos, want, r.logit_rows);
        r.nlog = want;
        r.pos += @intCast(ids.len);
    }

    /// The prompt from the slot's position, in 64-row chunks; `last`: its final row's logits are kept.
    pub fn prompt(r: *Runner, ids: []const u32, last: bool) !void {
        var at: usize = 0;
        while (at < ids.len) {
            const end = chunkEnd(at, ids.len);
            const want: usize = if (last and end == ids.len) 1 else 0;
            try r.run(ids[at..end], want);
            if (want == 1) r.last = l1.argmaxRow(r.logit_rows, 0, VOCAB);
            at = end;
        }
        r.store();
    }

    /// One decode row: `token` at the slot's position.
    pub fn step(r: *Runner, token: u32) !void {
        try r.run(&.{token}, 1);
        r.last = l1.argmaxRow(r.logit_rows, 0, VOCAB);
        r.store();
    }

    /// The lane round's windows: one slot, one row (no drafts), so the row is kept as it runs.
    pub fn verifyMulti(r: *Runner, wins: []const Win) !void {
        if (wins.len != 1 or wins[0].ids.len != 1 or wins[0].slot != r.slot) return error.FlashOneRowWindows;
        try r.step(wins[0].ids[0]);
        r.block[0] = r.last;
    }

    /// A 1-row window keeps its row (verify already advanced the slot).
    pub fn keepPaths(r: *Runner, paths: []const []const u32) !void {
        for (paths) |p| if (p.len != 1) return error.FlashOneRowWindows;
        _ = r;
    }

    pub fn logits(r: *Runner) ![]f32 {
        if (r.nlog == 0) return error.NoLogits;
        return r.logit_rows[(r.nlog - 1) * VOCAB ..][0..VOCAB];
    }

    pub fn rowLogits(r: *Runner, row: u32) ![]f32 {
        if (row >= r.nlog) return error.NoLogits;
        return r.logit_rows[@as(usize, row) * VOCAB ..][0..VOCAB];
    }

    /// Greedy rows among each row's allowed tokens (grammar bits), on the host logits.
    pub fn argmaxMasked(r: *Runner, rows: []const u32, bits: []const u32, words: usize, out: []u32) !void {
        for (rows, 0..) |row, i| {
            const l = try r.rowLogits(row);
            const m = bits[i * words ..][0..words];
            var best: ?usize = null;
            for (l, 0..) |v, id| {
                if (id / 32 >= words or (m[id / 32] >> @intCast(id % 32)) & 1 == 0) continue;
                if (best == null or v > l[best.?]) best = id;
            }
            out[i] = @intCast(best orelse return error.NoAllowedToken);
        }
    }

    // ---------------------------------------------------------------- the prompt cache's states

    pub fn snapBytes(_: *const Runner, at: u32) usize {
        var n: usize = PLE_TAIL;
        for (0..NLY) |li| n += if (l1.isAttnLayer(li)) attnBytes(at) else GDN_STATE + GDN_CONV;
        return n;
    }

    pub fn slotBytes(r: *const Runner) usize {
        return r.snapBytes(r.context);
    }

    fn copy(r: *Runner, dst: *anyopaque, src: *anyopaque, n: usize) !void {
        if (n == 0) return;
        try ze.check(r.d.dev.g.api.zeCommandListAppendMemoryCopy(r.d.dev.list, dst, src, n, null, 0, null));
    }

    /// The slot's state as it stands (the prompt pass is at `at`), copied into fresh VRAM.
    pub fn saveSlot(r: *Runner, slot: u32, at: u32) !Snap {
        if (slot != r.slot or at != r.pos) return error.SnapNotAtPosition;
        const g = r.gen;
        const d = r.d.dev;
        var s: Snap = .{ .at = at, .bytes = r.snapBytes(at), .hist = g.hist };
        errdefer r.dropSnap(s);
        for (0..NLY) |li| {
            if (l1.isAttnLayer(li)) {
                const kvb = @as(usize, at) * KV_ROW;
                const b = try d.alloc(@max(attnBytes(at), 64));
                s.kv[li] = b;
                try r.copy(b, g.as[li].kc, kvb);
                try r.copy(off(b, kvb), g.as[li].vc, kvb);
                try r.copy(off(b, 2 * kvb), g.qsa.ikc[li].?, @as(usize, at) * IDX_ROW);
                try r.copy(off(b, 2 * kvb + @as(usize, at) * IDX_ROW), g.qsa.pooled[li].?, @as(usize, at) / 4 * IDX_ROW);
            } else {
                const b = try d.alloc(GDN_STATE + GDN_CONV);
                s.gdn[li] = b;
                try r.copy(b, g.gs[li].s0, GDN_STATE);
                try r.copy(off(b, GDN_STATE), g.gs[li].cin, GDN_CONV);
            }
        }
        if (g.ple) |p| {
            const b = try d.alloc(PLE_TAIL);
            s.ple = b;
            try r.copy(b, p.tail, PLE_TAIL);
        }
        try d.sync();
        return s;
    }

    /// A kept state back into `slot`: the prompt pass goes on from its `at`.
    pub fn restoreSlot(r: *Runner, slot: u32, s: *Snap) !void {
        if (slot != r.slot) return error.BadSlot;
        if (s.tier != .device) return error.SnapOnHost;
        const g = r.gen;
        const d = r.d.dev;
        try l1.resetStates(g);
        for (0..NLY) |li| {
            if (l1.isAttnLayer(li)) {
                const kvb = @as(usize, s.at) * KV_ROW;
                const b = s.kv[li] orelse return error.BadSnap;
                try r.copy(g.as[li].kc, b, kvb);
                try r.copy(g.as[li].vc, off(b, kvb), kvb);
                try r.copy(g.qsa.ikc[li].?, off(b, 2 * kvb), @as(usize, s.at) * IDX_ROW);
                try r.copy(g.qsa.pooled[li].?, off(b, 2 * kvb + @as(usize, s.at) * IDX_ROW), @as(usize, s.at) / 4 * IDX_ROW);
            } else {
                const b = s.gdn[li] orelse return error.BadSnap;
                try r.copy(g.gs[li].s0, b, GDN_STATE);
                try r.copy(g.gs[li].cin, off(b, GDN_STATE), GDN_CONV);
            }
        }
        if (g.ple) |p| if (s.ple) |b| try r.copy(p.tail, b, PLE_TAIL);
        g.hist = s.hist;
        try d.sync();
        r.pos = s.at;
        r.nlog = 0;
        r.store();
    }

    fn bufBytes(s: *const Snap, li: usize) usize {
        return if (l1.isAttnLayer(li)) @max(attnBytes(s.at), 64) else GDN_STATE + GDN_CONV;
    }

    pub fn dropSnap(r: *Runner, s: Snap) void {
        const d = r.d.dev;
        d.sync() catch {};
        for (0..NLY) |li| {
            if (s.gdn[li]) |b| d.g.free(b);
            if (s.kv[li]) |b| d.g.free(b);
        }
        if (s.ple) |b| d.g.free(b);
    }

    /// VRAM -> pinned host (the --prompt-cache-host-gib tier): the device buffers are freed.
    pub fn demoteSnap(r: *Runner, s: *Snap) !void {
        if (s.tier == .host) return;
        const d = r.d.dev;
        var moved: Snap = s.*;
        for (0..NLY) |li| {
            const src = s.gdn[li] orelse s.kv[li] orelse continue;
            const n = bufBytes(s, li);
            const h = try d.g.hostAlloc(n);
            try r.copy(h, src, n);
            if (s.gdn[li] != null) moved.gdn[li] = h else moved.kv[li] = h;
        }
        if (s.ple) |src| {
            const h = try d.g.hostAlloc(PLE_TAIL);
            try r.copy(h, src, PLE_TAIL);
            moved.ple = h;
        }
        try d.sync();
        for (0..NLY) |li| {
            if (s.gdn[li]) |b| d.g.free(b);
            if (s.kv[li]) |b| d.g.free(b);
        }
        if (s.ple) |b| d.g.free(b);
        moved.tier = .host;
        s.* = moved;
    }

    /// Pinned host -> VRAM, so restoreSlot can take it.
    pub fn promoteSnap(r: *Runner, s: *Snap) !void {
        if (s.tier == .device) return;
        const d = r.d.dev;
        var moved: Snap = s.*;
        for (0..NLY) |li| {
            const src = s.gdn[li] orelse s.kv[li] orelse continue;
            const n = bufBytes(s, li);
            const b = try d.alloc(n);
            try r.copy(b, src, n);
            if (s.gdn[li] != null) moved.gdn[li] = b else moved.kv[li] = b;
        }
        if (s.ple) |src| {
            const b = try d.alloc(PLE_TAIL);
            try r.copy(b, src, PLE_TAIL);
            moved.ple = b;
        }
        try d.sync();
        for (0..NLY) |li| {
            if (s.gdn[li]) |b| d.g.free(b);
            if (s.kv[li]) |b| d.g.free(b);
        }
        if (s.ple) |b| d.g.free(b);
        moved.tier = .device;
        s.* = moved;
    }

    pub fn unallocatedSlots(_: *const Runner, _: u32) u32 {
        return 0;
    }
};

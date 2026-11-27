//! TF_FLASH_SNAP_DIRECT_HOST on the cards: the write-through host tier's pinned arena, copy lists and timelines
//! (snap_arena.zig plans; this runs them). Nothing here waits on the lane thread except a fence (`wait`), which the
//! callers take only where a slot's pages are about to leave (a spill, a release) or at close.
//!
//! - The arena: --prompt-cache-host-gib of pinned host pinned once at boot, in 1 GiB regions cut into 2 MiB slabs.
//!   No pinned allocation afterwards.
//! - A ticket per card orders each batch of copies: a compute-side event (signalled on the card's compute list after
//!   the chunk's kernels, or after a mark's small copies) and a copy-side one (signalled on the write-through list after
//!   its copies). The write-through list waits on the compute event first, so it reads a chunk's KV rows only once
//!   the chunk's kernels wrote them. Both lists are in order: a ticket done means every earlier one on that card is.
//! - The write-through list sits on its own copy engine when the device has one more than Q4_POVL's and the KV pool
//!   mapper's (group 1, engine 0): another copy-only group's engine 0, else group 1's engine 1, else it shares engine
//!   0 (said at boot). TF_FLASH_WT_QUEUE=ordinal:index picks one.
const std = @import("std");
const ze = @import("ze");
const tp4 = @import("qwen4exp_tp4.zig");
const l1 = @import("qwen4exp_l1.zig");
const pleref = @import("qwen4exp_ple_ref.zig");
const kvp = @import("qwen4exp_pool.zig"); // TF_FLASH_IKC_RING (kvp.ikc_ring): the raw indexer keys in rings
pub const arena = @import("snap_arena.zig");

const R = tp4.R;
const NLY = l1.NLY;
const E: usize = 256; // tickets in flight a card (a ring of event pairs)
const REGION: usize = 1 << 30;
const GDN_S0: usize = tp4.GV_L * 128 * 128 * 4;
const GDN_CIN: usize = 3 * tp4.NCONV_L * 2;
const PLE_TAIL: usize = pleref.NT * pleref.WIDE * 2;
const IDX_ROW: usize = 128 * 2;
const HROW: usize = l1.WIDE * 2;

/// Fixed item tags: kind << 16 | layer.
pub const T_S0: u32 = 0;
pub const T_CIN: u32 = 1;
pub const T_PLE: u32 = 2;
pub const T_HLAST: u32 = 3;
fn tag(kind: u32, layer: usize) u32 {
    return kind << 16 | @as(u32, @intCast(layer));
}

/// A K/V pair's keeper card for attention layer `ai` (the runner's kvKeeper), and the indexer's (idxKeeper).
fn kvKeeper(k: usize, ai: usize) usize {
    return (k & ~@as(usize, 1)) + ai % 2;
}
fn idxKeeper(ai: usize) usize {
    return ai % 4;
}
fn isAttn4(li: usize) bool {
    return li == tp4.HL or l1.isAttnLayer(li);
}

pub const Wt = struct {
    gpa: std.mem.Allocator,
    g4: *tp4.Gen4,
    head: bool,
    pieces: [R][]arena.Piece = @splat(&.{}),
    layout: arena.Layout = undefined,
    a: arena.Arena = undefined,
    regions: std.ArrayList([]u8) = .empty,
    lists: [R]ze.H = @splat(null),
    cev: [R][E]ze.H = undefined,
    wev: [R][E]ze.H = undefined,
    next: [R]u64 = @splat(1), // the next ticket a card hands out (0: none)
    done: [R]u64 = @splat(0), // every ticket at or below it has landed
    slot_last: [tp4.MAXS][R]u64 = @splat(@splat(0)),
    queue: [2]u32 = .{ 1, 0 },
    shared: bool = true, // the write-through list shares Q4_POVL's and the mapper's copy engine
    fixed_buf: [R][2 * NLY + 2]arena.Fixed = undefined,
    pin_ms: f64 = 0,
    said_poll: bool = false,

    /// `bytes` of pinned host (whole 1 GiB regions), the layout of a slot's state, the lists and events.
    pub fn init(gpa: std.mem.Allocator, g4: *tp4.Gen4, bytes: u64, head: bool) !*Wt {
        const w = try gpa.create(Wt);
        errdefer gpa.destroy(w);
        w.* = .{ .gpa = gpa, .g4 = g4, .head = head };
        errdefer w.freePieces();
        try w.buildLayout();
        const nreg: usize = @intCast(bytes / REGION);
        if (nreg == 0) return error.HostTierTooSmall;
        const t0 = l1.nowNs();
        errdefer w.regions.deinit(gpa); // registered first: runs after the regions are freed
        errdefer for (w.regions.items) |x| g4.dev(0).g.free(x.ptr);
        for (0..nreg) |_| {
            const p = try g4.dev(0).g.hostAlloc(REGION); // the four cards share one context: every card reads it
            const reg = @as([*]u8, @ptrCast(p))[0..REGION];
            w.regions.append(gpa, reg) catch |e| {
                g4.dev(0).g.free(p);
                return e;
            };
        }
        w.pin_ms = @as(f64, @floatFromInt(l1.nowNs() - t0)) / 1e6;
        w.a = try arena.Arena.init(gpa, arena.SLAB, w.regions.items);
        errdefer w.a.deinit(gpa);
        try w.pickQueue();
        for (0..R) |k| w.lists[k] = try g4.dev(k).g.immediateAt(w.queue[0], w.queue[1]);
        var gs: [R]ze.Gpu = undefined;
        for (0..R) |k| gs[k] = g4.dev(k).g;
        const evs = try gpa.alloc(ze.H, 2 * R * E);
        defer gpa.free(evs);
        try ze.Gpu.sharedEventsScope(gs[0..], evs, 4); // host scope: the lane thread polls the copy-side ones
        for (0..R) |k| for (0..E) |i| {
            w.cev[k][i] = evs[(k * E + i) * 2];
            w.wev[k][i] = evs[(k * E + i) * 2 + 1];
        };
        return w;
    }

    fn freePieces(w: *Wt) void {
        for (w.pieces) |p| if (p.len > 0) w.gpa.free(p);
    }

    /// Every card's pieces in saveSlot4's order (pieces4): per attention layer (the head's last), K and V on the
    /// pair's keeper (restored to both cards of the pair), the indexer's raw and pooled keys on its keeper (restored
    /// to all four). The head's rows land one chunk late (lag 1).
    fn buildLayout(w: *Wt) !void {
        const nl = NLY + @intFromBool(w.head);
        for (0..R) |k| {
            var ps: std.ArrayList(arena.Piece) = .empty;
            errdefer ps.deinit(w.gpa);
            for (0..nl) |li| {
                if (!isAttn4(li)) continue;
                const ai = li / 4;
                const lag: u32 = if (li == tp4.HL) 1 else 0;
                if (kvKeeper(k, ai) == k) {
                    const pair: u8 = @as(u8, 0b11) << @intCast(k & ~@as(usize, 1));
                    try ps.append(w.gpa, .{ .layer = @intCast(li), .kind = 0, .row_bytes = 512, .lag = lag, .dests = pair });
                    try ps.append(w.gpa, .{ .layer = @intCast(li), .kind = 1, .row_bytes = 512, .lag = lag, .dests = pair });
                }
                if (idxKeeper(ai) == k) {
                    // a ring's rows are overwritten by later chunks: snap_arena copies it whole at the mark (its first
                    // min(at, RING_ROWS) rows, Runner.idxRawBytes), never through
                    const ring: u32 = if (kvp.ikc_ring) @intCast(kvp.RING_ROWS) else 0;
                    try ps.append(w.gpa, .{ .layer = @intCast(li), .kind = 2, .row_bytes = IDX_ROW, .lag = lag, .dests = 0b1111, .ring = ring });
                    try ps.append(w.gpa, .{ .layer = @intCast(li), .kind = 3, .row_bytes = IDX_ROW, .div = 4, .lag = lag, .dests = 0b1111 });
                }
            }
            w.pieces[k] = try ps.toOwnedSlice(w.gpa);
        }
        w.layout = .{ .pieces = &w.pieces };
    }

    fn pickQueue(w: *Wt) !void {
        if (std.c.getenv("TF_FLASH_WT_QUEUE")) |v| {
            var it = std.mem.splitScalar(u8, std.mem.span(v), ':');
            const o = std.fmt.parseInt(u32, it.next() orelse "", 10) catch return error.BadWtQueue;
            const i = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch return error.BadWtQueue;
            w.queue = .{ o, i };
            w.shared = o == 1 and i == 0;
            return;
        }
        var buf: [16]ze.QueueGroupProperties = undefined;
        const groups = try w.g4.dev(0).g.queueGroups(w.g4.dev(0).g.device, &buf);
        for (groups, 0..) |g, o| std.log.info("flash: write-through: queue group {d}: flags 0x{x}, {d} engines", .{ o, g.flags, g.num_queues });
        // another copy-only group (link copy engines) first, then a second engine of group 1
        for (groups, 0..) |g, o| if (o != 1 and g.flags & 2 != 0 and g.flags & 1 == 0 and g.num_queues > 0) {
            w.queue = .{ @intCast(o), 0 };
            w.shared = false;
            return;
        };
        if (groups.len > 1 and groups[1].flags & 2 != 0 and groups[1].num_queues > 1) {
            w.queue = .{ 1, 1 };
            w.shared = false;
            return;
        }
        w.queue = .{ 1, 0 };
        w.shared = true;
    }

    pub fn deinit(w: *Wt) void {
        w.waitAll() catch {};
        w.a.deinit(w.gpa);
        for (w.regions.items) |x| w.g4.dev(0).g.free(x.ptr);
        w.regions.deinit(w.gpa);
        w.freePieces();
        w.gpa.destroy(w);
    }

    // ------------------------------------------------------------------------------------------------- timelines

    fn api(w: *const Wt) *const ze.Api {
        return &w.g4.tp.devs[0].g.api;
    }

    /// The event signalled (0); not yet (ZE_RESULT_NOT_READY, 1); anything else is said once (a timeline that never
    /// advances would leave every state pending with nothing in the log).
    fn landed(w: *Wt, ev: ze.H, k: usize, t: u64) bool {
        const rc = w.api().zeEventHostSynchronize(ev, 0);
        if (rc == 0) return true;
        if (rc != 1 and !w.said_poll) {
            w.said_poll = true;
            std.log.err("flash: write-through: card {d} ticket {d}: event query returned 0x{x} (not NOT_READY): its states stay pending", .{ k, t, rc });
        }
        return false;
    }

    /// Advance each card's watermark over the tickets that have landed (no waiting).
    pub fn poll(w: *Wt) void {
        for (0..R) |k| while (w.done[k] + 1 < w.next[k]) {
            if (!w.landed(w.wev[k][(w.done[k] + 1) % E], k, w.done[k] + 1)) break;
            w.done[k] += 1;
        };
    }

    pub fn isDone(w: *Wt, tickets: []const u64) bool {
        for (tickets, 0..) |t, k| if (t > w.done[k]) return false;
        return true;
    }

    /// Blocks until `tickets` have landed (a fence: a slot's pages are about to leave, or the tier closes).
    pub fn wait(w: *Wt, tickets: []const u64) !void {
        for (tickets, 0..) |t, k| if (t > w.done[k]) {
            try ze.check(w.api().zeEventHostSynchronize(w.wev[k][t % E], std.math.maxInt(u64)));
            w.done[k] = t;
        };
    }

    pub fn waitAll(w: *Wt) !void {
        var last: [R]u64 = undefined;
        for (0..R) |k| last[k] = w.next[k] - 1;
        try w.wait(&last);
    }

    pub fn fenceSlot(w: *Wt, slot: usize) !void {
        try w.wait(&w.slot_last[slot]);
    }

    /// A fresh ticket on card k: its ring pair's previous use waited for (it landed long ago) and reset.
    fn ticket(w: *Wt, k: usize) !u64 {
        const t = w.next[k];
        const i = t % E;
        if (t > E) {
            var old: [R]u64 = @splat(0);
            old[k] = t - E;
            try w.wait(&old);
            const zapi = w.api();
            try ze.check(zapi.zeEventHostReset(w.cev[k][i]));
            try ze.check(zapi.zeEventHostReset(w.wev[k][i]));
        }
        w.next[k] = t + 1;
        return t;
    }

    // ------------------------------------------------------------------------------------------------- copies

    pub const Where = union(enum) {
        slot: usize, // the slot's live caches (its pages, GDN states, PLE window, head row)
        snap: *const SnapRef, // a device snapshot's buffers (demotion)
    };

    /// A device snapshot's buffers as the runner's Snap holds them (qwen4exp_runner.Runner.Snap, TP4 part).
    pub const SnapRef = struct {
        at: u32,
        card: *const [tp4.HL + 1][R]?*anyopaque,
        hlast: *const [R]?*anyopaque,
        ple: ?*anyopaque,
    };

    fn off(p: *anyopaque, o: u64) *anyopaque {
        return @ptrFromInt(@intFromPtr(p) + @as(usize, @intCast(o)));
    }

    /// The device address a DevRef names.
    fn devAddr(w: *Wt, where: Where, r: arena.DevRef) !*anyopaque {
        const g4 = w.g4;
        switch (r) {
            .host => return error.HostRef,
            .piece => |p| switch (where) {
                .slot => |sl| {
                    const st = &g4.st[p.card][sl];
                    const base = switch (p.kind) {
                        0 => st.kc[p.layer],
                        1 => st.vc[p.layer],
                        2 => st.ikc[p.layer],
                        else => st.pooled[p.layer],
                    } orelse return error.NotLoaded;
                    return off(base, p.off);
                },
                .snap => |s| {
                    // saveSlot4's buffer for (layer, card): K | V (the pair's keeper) then raw | pooled keys (the
                    // indexer's keeper)
                    const b = s.card[p.layer][p.card] orelse return error.BadSnap;
                    const ai: usize = p.layer / 4;
                    const kv: u64 = if (kvKeeper(p.card, ai) == p.card) 2 * @as(u64, s.at) * 512 else 0;
                    // the raw keys as saveSlot4 keeps them: min(at, RING_ROWS) rows with the rings (idxRawBytes)
                    const raw: u64 = (if (kvp.ikc_ring) @min(@as(u64, s.at), kvp.RING_ROWS) else s.at) * IDX_ROW;
                    const o: u64 = switch (p.kind) {
                        0 => 0,
                        1 => @as(u64, s.at) * 512,
                        2 => kv,
                        else => kv + raw,
                    };
                    return off(b, o + p.off);
                },
            },
            .fixed => |f| {
                const kind = f.tag >> 16;
                const layer: usize = f.tag & 0xffff;
                switch (where) {
                    .slot => |sl| {
                        const st = &g4.st[f.card][sl];
                        const base: ?*anyopaque = switch (kind) {
                            T_S0 => st.s0[layer],
                            T_CIN => st.cin[layer],
                            T_PLE => if (g4.ple) |pl| pl.tail else null, // the selected slot's window (select swaps it)
                            else => if (g4.head) |h| h.hlast[sl][f.card] else null,
                        };
                        return off(base orelse return error.NotLoaded, f.off);
                    },
                    .snap => |s| {
                        const base: ?*anyopaque = switch (kind) {
                            T_S0 => s.card[layer][f.card],
                            T_CIN => if (s.card[layer][f.card]) |b| off(b, GDN_S0) else null,
                            T_PLE => s.ple,
                            else => s.hlast[f.card],
                        };
                        return off(base orelse return error.BadSnap, f.off);
                    },
                }
            },
        }
    }

    /// The Fixed items of a state on each card, in saveSlot4's terms: every GDN layer's state and conv window,
    /// card 0's PLE window, and the head's pending row on every card when it waits (`hpend`).
    pub fn fixedItems(w: *Wt, ple: bool, hpend: bool) [R][]const arena.Fixed {
        var out: [R][]const arena.Fixed = undefined;
        for (0..R) |k| {
            var n: usize = 0;
            for (0..NLY) |li| if (!isAttn4(li)) {
                w.fixed_buf[k][n] = .{ .tag = tag(T_S0, li), .bytes = GDN_S0 };
                w.fixed_buf[k][n + 1] = .{ .tag = tag(T_CIN, li), .bytes = GDN_CIN };
                n += 2;
            };
            if (k == 0 and ple) {
                w.fixed_buf[k][n] = .{ .tag = tag(T_PLE, 0), .bytes = PLE_TAIL };
                n += 1;
            }
            if (hpend and w.head) {
                w.fixed_buf[k][n] = .{ .tag = tag(T_HLAST, 0), .bytes = HROW };
                n += 1;
            }
            out[k] = w.fixed_buf[k][0..n];
        }
        return out;
    }

    pub const Order = enum {
        after_chunk, // the write-through list waits on an event behind the compute list's work so far, then copies
        on_compute, // the copies on the compute list itself (in the slot's order), then the tickets as above
        free_standing, // the write-through list only (host to host, or a finished device snapshot)
    };

    /// Runs `copies` (to host) and returns each card's ticket (0: no copy on that card). `slot`: the fence they
    /// count toward (null: none, a demotion's snapshot).
    pub fn issue(w: *Wt, where: Where, order: Order, copies: []const arena.Copy, slot: ?usize, out_tickets: []u64) !void {
        const zapi = w.api();
        var used: [R]bool = @splat(false);
        for (copies) |c| used[c.card] = true;
        if (order == .on_compute) for (copies) |c| {
            const d = w.g4.dev(c.card);
            const src = try w.devAddr(where, c.src);
            try ze.check(zapi.zeCommandListAppendMemoryCopy(d.list, c.dst, src, c.len, null, 0, null));
        };
        for (0..R) |k| {
            out_tickets[k] = 0;
            if (!used[k]) continue;
            const t = try w.ticket(k);
            const i = t % E;
            if (order != .free_standing) {
                try ze.check(zapi.zeCommandListAppendSignalEvent(w.g4.dev(k).list, w.cev[k][i]));
                var ev = [1]ze.H{w.cev[k][i]};
                try ze.check(zapi.zeCommandListAppendWaitOnEvents(w.lists[k], 1, &ev));
            }
            if (order != .on_compute) for (copies) |c| if (c.card == k) {
                const src: *const anyopaque = switch (c.src) {
                    .host => |h| h,
                    else => try w.devAddr(where, c.src),
                };
                try ze.check(zapi.zeCommandListAppendMemoryCopy(w.lists[k], c.dst, src, c.len, null, 0, null));
            };
            try ze.check(zapi.zeCommandListAppendSignalEvent(w.lists[k], w.wev[k][i]));
            out_tickets[k] = t;
            if (slot) |sl| w.slot_last[sl][k] = t;
        }
    }

    /// A state back into `slot` (selected; its pages mapped by the caller): every Put H2D on the destination card's
    /// compute list, then the cards synced (as restoreSlot4).
    pub fn restore(w: *Wt, slot: usize, st: *const arena.State) !void {
        const zapi = w.api();
        var puts: std.ArrayList(arena.Put) = .empty;
        defer puts.deinit(w.gpa);
        try st.restore(&w.layout, &w.a, w.gpa, &puts);
        for (puts.items) |p| {
            const dst = try w.devAddr(.{ .slot = slot }, p.dst);
            try ze.check(zapi.zeCommandListAppendMemoryCopy(w.g4.dev(p.card).list, dst, p.src, p.len, null, 0, null));
        }
        for (0..R) |k| try w.g4.dev(k).sync();
    }

    pub fn arenaLine(w: *const Wt) struct { used_mib: u64, total_mib: u64 } {
        return .{ .used_mib = w.a.used() * w.a.slab >> 20, .total_mib = w.a.total() * w.a.slab >> 20 };
    }
};

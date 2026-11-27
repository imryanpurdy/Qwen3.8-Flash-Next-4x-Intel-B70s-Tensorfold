//! The prompt cache's write-through host tier (TF_FLASH_SNAP_DIRECT_HOST, the Nov 26 redesign): a slab pool over
//! pinned host memory made once at boot, and the copy plans that fill it while a prompt is prefilled. Pure bookkeeping
//! and planning (no device, no Level Zero): the runner executes the plans on the cards; the tests run them as memcpy
//! over fake cards and check every restored byte against the device snapshot's.
//!
//! A kept state is the device snapshot's bytes (qwen4exp_runner.zig saveSlot4: every attention layer's K, V, indexer
//! keys and pooled keys for rows [0, at) on the card that keeps them, every GDN layer's state and conv window, the PLE
//! window, the MTP head's pending row), laid out per PIECE (one layer's one kind on its keeper card) in a CHAIN of
//! slabs, so rows sit at the same byte offset in every state of a prompt and a later turn shares the slabs of the
//! rows it resumed from (refcounted; the slab it goes on writing in is copied first).
//!
//! Write-through: a Session per prompt pass copies each chunk's newly settled rows of every piece to its chains (the
//! runner runs them on a copy engine after an event behind the chunk's kernels). A row is settled once nothing writes
//! it again: trunk rows when their chunk ran; the MTP head writes row p one chunk late (its pending row), so its pieces
//! lag one row (`lag`); a pooled key block (`div` 4) once its four rows are in. At a mark the State takes refs on the
//! chains' settled prefix and copies, from the live slot, its own small parts: the GDN states, conv windows, PLE
//! window and head row (`Fixed` items) and each piece's not-yet-settled tail (the head's last row and block). So a
//! State's bytes are exactly what saveSlot4 copies at that mark, whatever the session writes after it.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const SLAB: usize = 2 << 20;
pub const MAX_REGIONS = 256;

/// One piece of a layer on the card that keeps it: rows of `row_bytes` (`div` rows a record: the pooled keys are one
/// record per 4-key block), settled `lag` rows behind the pass, written back on restore to every card in `dests`.
pub const Piece = struct {
    layer: u16,
    kind: u8, // the runner's: 0 K, 1 V, 2 indexer keys, 3 pooled keys
    row_bytes: u32,
    div: u32 = 1,
    lag: u32 = 0,
    dests: u8, // bit c: card c's copy of this piece is restored from it
    /// A ring of this many rows (TF_FLASH_IKC_RING: the raw indexer keys; row p at p mod ring, later chunks overwrite
    /// it), 0: linear. A state keeps the ring's first min(rows, ring) rows as they stand at its mark (the device
    /// snapshot's idxRawBytes), so a ring's bytes are never written through: copied whole at the mark.
    ring: u32 = 0,
};

/// Bytes of `rows` rows of a piece (whole records only); a ring's: its first min(rows, ring) rows.
pub fn pieceBytes(p: Piece, rows: u64) u64 {
    const r = if (p.ring > 0) @min(rows, p.ring) else rows;
    return r / p.div * p.row_bytes;
}

/// Bytes of a piece no later chunk writes again, once the pass stands at `rows` (a ring's: none, any row of it may be
/// overwritten by the next chunk, however far behind the copies run).
pub fn settledBytes(p: Piece, rows: u64) u64 {
    if (p.ring > 0) return 0;
    return pieceBytes(p, rows -| p.lag);
}

/// Every card's pieces, in a fixed order (the runner's layout; the tests' fake one).
pub const Layout = struct {
    pieces: []const []const Piece, // [card][i]
    pub fn cards(l: *const Layout) usize {
        return l.pieces.len;
    }
};

/// A small part of a state copied whole at its mark (the runner names it by `tag`): a GDN layer's state or conv
/// window, the PLE window, the head's pending row.
pub const Fixed = struct { tag: u32, bytes: usize };

/// The slab pool: `regions` of pinned host memory cut in slabs, each with a reference count.
pub const Arena = struct {
    slab: usize,
    bases: [MAX_REGIONS][*]u8 = undefined,
    nregions: usize = 0,
    per_region: u32 = 0,
    refs: []u16 = &.{},
    free_ids: []u32 = &.{},
    nfree: usize = 0,

    /// Regions of equal size (a multiple of `slab`), already pinned by the caller.
    pub fn init(gpa: Allocator, slab: usize, regions: []const []u8) !Arena {
        if (regions.len == 0 or regions.len > MAX_REGIONS) return error.BadArena;
        var a: Arena = .{ .slab = slab };
        a.per_region = @intCast(regions[0].len / slab);
        if (a.per_region == 0) return error.BadArena;
        for (regions, 0..) |r, i| {
            if (r.len / slab != a.per_region) return error.BadArena;
            a.bases[i] = r.ptr;
        }
        a.nregions = regions.len;
        const n = a.per_region * regions.len;
        a.refs = try gpa.alloc(u16, n);
        @memset(a.refs, 0);
        a.free_ids = try gpa.alloc(u32, n);
        // lowest ids on top of the stack (first taken), for deterministic tests
        for (a.free_ids, 0..) |*f, i| f.* = @intCast(n - 1 - i);
        a.nfree = n;
        return a;
    }

    pub fn deinit(a: *Arena, gpa: Allocator) void {
        gpa.free(a.refs);
        gpa.free(a.free_ids);
        a.* = .{ .slab = a.slab };
    }

    pub fn total(a: *const Arena) usize {
        return a.refs.len;
    }
    pub fn free(a: *const Arena) usize {
        return a.nfree;
    }
    pub fn used(a: *const Arena) usize {
        return a.refs.len - a.nfree;
    }

    pub fn take(a: *Arena) ?u32 {
        if (a.nfree == 0) return null;
        a.nfree -= 1;
        const id = a.free_ids[a.nfree];
        std.debug.assert(a.refs[id] == 0);
        a.refs[id] = 1;
        return id;
    }

    pub fn ref(a: *Arena, id: u32) void {
        std.debug.assert(a.refs[id] > 0);
        a.refs[id] += 1;
    }

    pub fn unref(a: *Arena, id: u32) void {
        std.debug.assert(a.refs[id] > 0);
        a.refs[id] -= 1;
        if (a.refs[id] == 0) {
            a.free_ids[a.nfree] = id;
            a.nfree += 1;
        }
    }

    pub fn ptr(a: *const Arena, id: u32) [*]u8 {
        return a.bases[id / a.per_region] + @as(usize, id % a.per_region) * a.slab;
    }
};

/// A piece's bytes in slabs, offset 0 first.
pub const Chain = struct {
    ids: std.ArrayList(u32) = .empty,

    /// Slabs enough for `bytes`: what is missing taken from the pool (error.ArenaFull: the slabs taken so far stay).
    pub fn cover(c: *Chain, a: *Arena, gpa: Allocator, bytes: u64) !void {
        const need: usize = @intCast((bytes + a.slab - 1) / a.slab);
        while (c.ids.items.len < need) {
            const id = a.take() orelse return error.ArenaFull;
            c.ids.append(gpa, id) catch {
                a.unref(id);
                return error.OutOfMemory;
            };
        }
    }

    /// A chain referencing this one's slabs over [0, bytes).
    pub fn prefix(c: *const Chain, a: *Arena, gpa: Allocator, bytes: u64) !Chain {
        const n: usize = @intCast((bytes + a.slab - 1) / a.slab);
        std.debug.assert(n <= c.ids.items.len);
        var out: Chain = .{};
        try out.ids.appendSlice(gpa, c.ids.items[0..n]);
        for (out.ids.items) |id| a.ref(id);
        return out;
    }

    pub fn release(c: *Chain, a: *Arena, gpa: Allocator) void {
        for (c.ids.items) |id| a.unref(id);
        c.ids.deinit(gpa);
        c.* = .{};
    }

    pub fn segs(c: *const Chain, a: *const Arena, lo: u64, hi: u64) SegIter {
        return .{ .a = a, .c = c, .pos = lo, .hi = hi };
    }
};

/// A chain's bytes [lo, hi) cut at slab edges: each host span and the byte offset it holds.
pub const Seg = struct { host: [*]u8, off: u64, len: usize };
pub const SegIter = struct {
    a: *const Arena,
    c: *const Chain,
    pos: u64,
    hi: u64,
    pub fn next(it: *SegIter) ?Seg {
        if (it.pos >= it.hi) return null;
        const i: usize = @intCast(it.pos / it.a.slab);
        const in: usize = @intCast(it.pos % it.a.slab);
        const len: usize = @intCast(@min(it.a.slab - in, it.hi - it.pos));
        const s: Seg = .{ .host = it.a.ptr(it.c.ids.items[i]) + in, .off = it.pos, .len = len };
        it.pos += len;
        return s;
    }
};

/// Where a copy reads (to host) or writes (from host) on the cards: a piece's bytes at `off` (the slot's live caches,
/// or a device snapshot's buffer when demoting), a Fixed item's, or host memory (a shared slab's copy).
pub const DevRef = union(enum) {
    piece: struct { card: u8, layer: u16, kind: u8, off: u64 },
    fixed: struct { card: u8, tag: u32, off: u64 },
    host: [*]const u8,
};

/// To host: `len` bytes from `src` into `dst`, run on card `card`'s lists.
pub const Copy = struct { card: u8, dst: [*]u8, src: DevRef, len: usize };
/// From host: `len` bytes from `src` into `dst` (never .host) on card `card`.
pub const Put = struct { card: u8, dst: DevRef, src: [*]const u8, len: usize };

fn emitTo(out: *std.ArrayList(Copy), gpa: Allocator, a: *const Arena, c: *const Chain, lo: u64, hi: u64, card: u8, src: DevRef) !void {
    var it = c.segs(a, lo, hi);
    while (it.next()) |s| {
        var r = src;
        const rel = s.off - lo;
        switch (r) {
            .piece => |*p| p.off += rel,
            .fixed => |*f| f.off += rel,
            .host => |*h| h.* = h.* + @as(usize, @intCast(rel)),
        }
        try out.append(gpa, .{ .card = card, .dst = s.host, .src = r, .len = s.len });
    }
}

fn chainsFor(gpa: Allocator, l: *const Layout) ![][]Chain {
    const out = try gpa.alloc([]Chain, l.cards());
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |x| gpa.free(x);
        gpa.free(out);
    }
    for (l.pieces, 0..) |ps, k| {
        out[k] = try gpa.alloc(Chain, ps.len);
        for (out[k]) |*c| c.* = .{};
        made = k + 1;
    }
    return out;
}

fn releaseChains(cs: [][]Chain, a: *Arena, gpa: Allocator) void {
    for (cs) |row| {
        for (row) |*c| c.release(a, gpa);
        gpa.free(row);
    }
    gpa.free(cs);
}

/// A kept state in the arena: `rows` rows; per piece the chain's first `chained` bytes (the settled prefix, or all of
/// it for a demoted device state), the rest in `own[card]` after the Fixed items.
pub const State = struct {
    rows: u32,
    exact: bool, // every piece byte in its chain (a device state moved here); else settled bytes, the tail in own
    chains: [][]Chain,
    own: []Chain,
    fixed: [][]Fixed,
    tickets: []u64, // a card's copy timeline mark that completes it (the runner's)
    hist: [2]u32 = .{ 0, 0 },
    hpend: bool = false,

    pub fn chained(st: *const State, p: Piece) u64 {
        return if (st.exact) pieceBytes(p, st.rows) else settledBytes(p, st.rows);
    }

    fn fixedBytes(st: *const State, k: usize) u64 {
        var n: u64 = 0;
        for (st.fixed[k]) |f| n += f.bytes;
        return n;
    }

    /// Slabs it references (shared ones counted in every state that holds them), bytes.
    pub fn bytes(st: *const State, a: *const Arena) u64 {
        var n: u64 = 0;
        for (st.chains) |row| for (row) |c| {
            n += c.ids.items.len;
        };
        for (st.own) |c| n += c.ids.items.len;
        return n * a.slab;
    }

    pub fn deinit(st: *State, a: *Arena, gpa: Allocator) void {
        releaseChains(st.chains, a, gpa);
        for (st.own) |*c| c.release(a, gpa);
        gpa.free(st.own);
        for (st.fixed) |f| gpa.free(f);
        gpa.free(st.fixed);
        gpa.free(st.tickets);
        st.* = undefined;
    }

    /// The copies that put it back into a slot: every piece to every card in its dests (the settled prefix from
    /// the chain, the tail from own), every Fixed item to its card.
    pub fn restore(st: *const State, l: *const Layout, a: *const Arena, gpa: Allocator, out: *std.ArrayList(Put)) !void {
        for (l.pieces, 0..) |ps, k| {
            var o: u64 = st.fixedBytes(k);
            var fo: u64 = 0;
            for (st.fixed[k]) |f| {
                try putFrom(out, gpa, a, &st.own[k], fo, fo + f.bytes, @intCast(k), .{ .fixed = .{ .card = @intCast(k), .tag = f.tag, .off = 0 } });
                fo += f.bytes;
            }
            for (ps, 0..) |p, i| {
                const ch = st.chained(p);
                const all = pieceBytes(p, st.rows);
                for (0..l.cards()) |d| if (p.dests & (@as(u8, 1) << @intCast(d)) != 0) {
                    const dst: DevRef = .{ .piece = .{ .card = @intCast(d), .layer = p.layer, .kind = p.kind, .off = 0 } };
                    try putFrom(out, gpa, a, &st.chains[k][i], 0, ch, @intCast(d), dst);
                    if (all > ch) try putFrom(out, gpa, a, &st.own[k], o, o + (all - ch), @intCast(d), withOff(dst, ch));
                };
                o += all - ch;
            }
        }
    }
};

fn withOff(r: DevRef, off: u64) DevRef {
    var x = r;
    switch (x) {
        .piece => |*p| p.off = off,
        .fixed => |*f| f.off = off,
        .host => {},
    }
    return x;
}

fn putFrom(out: *std.ArrayList(Put), gpa: Allocator, a: *const Arena, c: *const Chain, lo: u64, hi: u64, card: u8, dst: DevRef) !void {
    var it = c.segs(a, lo, hi);
    while (it.next()) |s| {
        var d = dst;
        const rel = s.off - lo;
        switch (d) {
            .piece => |*p| p.off += rel,
            .fixed => |*f| f.off += rel,
            .host => unreachable,
        }
        try out.append(gpa, .{ .card = card, .dst = d, .src = s.host, .len = s.len });
    }
}

/// One prompt pass's write-through: its chains (the writer's references) and the rows it has handed out.
pub const Session = struct {
    layout: *const Layout,
    chains: [][]Chain,
    done: u32, // the pass stands here: every settled byte below it is planned
    pins: std.ArrayList(u32) = .empty, // the source's slabs its copies read, held until the session ends

    /// A pass resuming at `at`: from `source` (the host state it restored, `source.rows == at`): its slabs below the
    /// first byte this pass writes shared, the slab holding that byte copied (host to host, `out`); from a device
    /// state or nothing (`source` null, `at` > 0): the slot's settled rows below `at` copied to host (`out`, after
    /// the restore). error.ArenaFull leaves the session to deinit (or a retry after the caller frees room).
    pub fn begin(gpa: Allocator, a: *Arena, l: *const Layout, at: u32, source: ?*const State, out: *std.ArrayList(Copy)) !Session {
        var s: Session = .{ .layout = l, .chains = try chainsFor(gpa, l), .done = at };
        errdefer s.deinit(a, gpa);
        if (source) |src| {
            if (src.rows != at or src.exact) return error.BadSource;
            for (l.pieces, 0..) |ps, k| for (ps, 0..) |p, i| {
                const first = settledBytes(p, at); // this pass writes from here on
                const sc = &src.chains[k][i];
                const whole: usize = @intCast(first / a.slab);
                try s.chains[k][i].ids.appendSlice(gpa, sc.ids.items[0..whole]);
                for (sc.ids.items[0..whole]) |id| a.ref(id);
            };
            // phase 2: the boundary slabs (taken all before any copy is planned, so a retry plans nothing twice)
            for (l.pieces, 0..) |ps, k| for (ps, 0..) |p, i| try s.chains[k][i].cover(a, gpa, settledBytes(p, at));
            for (l.pieces, 0..) |ps, k| for (ps, 0..) |p, i| {
                const first = settledBytes(p, at);
                const lo = first - first % a.slab;
                if (first == lo) continue;
                const sc = &src.chains[k][i];
                const sid = sc.ids.items[@intCast(lo / a.slab)];
                try s.pins.append(gpa, sid);
                a.ref(sid); // the copy reads it after this returns: the source may be dropped meanwhile
                try emitTo(out, gpa, a, &s.chains[k][i], lo, first, @intCast(k), .{ .host = a.ptr(sid) });
            };
        } else if (at > 0) {
            for (l.pieces, 0..) |ps, k| for (ps, 0..) |p, i| try s.chains[k][i].cover(a, gpa, settledBytes(p, at));
            for (l.pieces, 0..) |ps, k| for (ps, 0..) |p, i| {
                try emitTo(out, gpa, a, &s.chains[k][i], 0, settledBytes(p, at), @intCast(k), .{ .piece = .{ .card = @intCast(k), .layer = p.layer, .kind = p.kind, .off = 0 } });
            };
        }
        return s;
    }

    /// The pass ran to `end`: the rows it settled, copied from the slot (`out`, on the copy engine after the chunk).
    pub fn chunk(s: *Session, gpa: Allocator, a: *Arena, end: u32, out: *std.ArrayList(Copy)) !void {
        if (end < s.done) return error.Backwards;
        const l = s.layout;
        for (l.pieces, 0..) |ps, k| for (ps, 0..) |p, i| try s.chains[k][i].cover(a, gpa, settledBytes(p, end));
        for (l.pieces, 0..) |ps, k| for (ps, 0..) |p, i| {
            const lo = settledBytes(p, s.done);
            const hi = settledBytes(p, end);
            if (hi > lo) try emitTo(out, gpa, a, &s.chains[k][i], lo, hi, @intCast(k), .{ .piece = .{ .card = @intCast(k), .layer = p.layer, .kind = p.kind, .off = lo } });
        };
        s.done = end;
    }

    /// A state at the pass's position: the chains' settled prefix referenced, the Fixed items and each piece's
    /// unsettled tail copied from the slot (`out`, in the slot's order: on the compute list, before the next chunk).
    pub fn mark(s: *Session, gpa: Allocator, a: *Arena, fixed: []const []const Fixed, out: *std.ArrayList(Copy)) !State {
        const l = s.layout;
        if (fixed.len != l.cards()) return error.BadFixed;
        var st: State = .{ .rows = s.done, .exact = false, .chains = try chainsFor(gpa, l), .own = &.{}, .fixed = &.{}, .tickets = &.{} };
        errdefer releaseChains(st.chains, a, gpa);
        st.own = try gpa.alloc(Chain, l.cards());
        for (st.own) |*c| c.* = .{};
        errdefer {
            for (st.own) |*c| c.release(a, gpa);
            gpa.free(st.own);
        }
        st.fixed = try gpa.alloc([]Fixed, l.cards());
        var nf: usize = 0;
        errdefer {
            for (st.fixed[0..nf]) |f| gpa.free(f);
            gpa.free(st.fixed);
        }
        for (fixed, 0..) |f, k| {
            st.fixed[k] = try gpa.dupe(Fixed, f);
            nf = k + 1;
        }
        st.tickets = try gpa.alloc(u64, l.cards());
        errdefer gpa.free(st.tickets);
        @memset(st.tickets, 0);
        for (l.pieces, 0..) |ps, k| {
            var own: u64 = st.fixedBytes(k);
            for (ps, 0..) |p, i| {
                st.chains[k][i] = try s.chains[k][i].prefix(a, gpa, settledBytes(p, st.rows));
                own += pieceBytes(p, st.rows) - settledBytes(p, st.rows);
            }
            try st.own[k].cover(a, gpa, own);
        }
        for (l.pieces, 0..) |ps, k| {
            var o: u64 = 0;
            for (st.fixed[k]) |f| {
                try emitTo(out, gpa, a, &st.own[k], o, o + f.bytes, @intCast(k), .{ .fixed = .{ .card = @intCast(k), .tag = f.tag, .off = 0 } });
                o += f.bytes;
            }
            for (ps) |p| {
                const lo = settledBytes(p, st.rows);
                const hi = pieceBytes(p, st.rows);
                if (hi > lo) try emitTo(out, gpa, a, &st.own[k], o, o + (hi - lo), @intCast(k), .{ .piece = .{ .card = @intCast(k), .layer = p.layer, .kind = p.kind, .off = lo } });
                o += hi - lo;
            }
        }
        return st;
    }

    pub fn deinit(s: *Session, a: *Arena, gpa: Allocator) void {
        releaseChains(s.chains, a, gpa);
        s.chains = &.{};
        for (s.pins.items) |id| a.unref(id);
        s.pins.deinit(gpa);
    }
};

/// A device snapshot moved whole to the arena (a device-tier state evicted under the switch): every piece's bytes
/// and Fixed item from the snapshot's buffers (`out`: DevRef.piece / .fixed name the snapshot's, not the slot's).
pub fn demoted(gpa: Allocator, a: *Arena, l: *const Layout, rows: u32, fixed: []const []const Fixed, out: *std.ArrayList(Copy)) !State {
    var st: State = .{ .rows = rows, .exact = true, .chains = try chainsFor(gpa, l), .own = &.{}, .fixed = &.{}, .tickets = &.{} };
    errdefer releaseChains(st.chains, a, gpa);
    st.own = try gpa.alloc(Chain, l.cards());
    for (st.own) |*c| c.* = .{};
    errdefer {
        for (st.own) |*c| c.release(a, gpa);
        gpa.free(st.own);
    }
    st.fixed = try gpa.alloc([]Fixed, l.cards());
    var nf: usize = 0;
    errdefer {
        for (st.fixed[0..nf]) |f| gpa.free(f);
        gpa.free(st.fixed);
    }
    for (fixed, 0..) |f, k| {
        st.fixed[k] = try gpa.dupe(Fixed, f);
        nf = k + 1;
    }
    st.tickets = try gpa.alloc(u64, l.cards());
    errdefer gpa.free(st.tickets);
    @memset(st.tickets, 0);
    for (l.pieces, 0..) |ps, k| {
        for (ps, 0..) |p, i| try st.chains[k][i].cover(a, gpa, pieceBytes(p, rows));
        try st.own[k].cover(a, gpa, st.fixedBytes(k));
    }
    for (l.pieces, 0..) |ps, k| {
        for (ps, 0..) |p, i| try emitTo(out, gpa, a, &st.chains[k][i], 0, pieceBytes(p, rows), @intCast(k), .{ .piece = .{ .card = @intCast(k), .layer = p.layer, .kind = p.kind, .off = 0 } });
        var o: u64 = 0;
        for (st.fixed[k]) |f| {
            try emitTo(out, gpa, a, &st.own[k], o, o + f.bytes, @intCast(k), .{ .fixed = .{ .card = @intCast(k), .tag = f.tag, .off = 0 } });
            o += f.bytes;
        }
    }
    return st;
}

/// One write-through call's copy plan (a pass's start, a chunk, a mark, a demotion), grown and freed by the one
/// allocator it was made with: the arena's (the Wt's, std.heap.c_allocator in the server). The lanes used to grow
/// their plan lists with the Wt's allocator (the gpa handed to Session.begin / chunk / mark / demoted) and free them
/// with their own (the server's SafeAllocator): the first non-empty plan killed the server with its kernels in flight
/// (Nov 26 snaphost2, wtChunk's `defer copies.deinit(b.gpa)`: "free of invalid memory [len: 3168]", 66 Copies, a
/// chunk's 65 pieces at Flash-Next's layout). A Plan cannot be freed with another allocator.
pub const Plan = struct {
    gpa: Allocator,
    list: std.ArrayList(Copy) = .empty,

    pub fn init(gpa: Allocator) Plan {
        return .{ .gpa = gpa };
    }

    pub fn deinit(p: *Plan) void {
        p.list.deinit(p.gpa);
        p.list = .empty;
    }

    pub fn items(p: *const Plan) []const Copy {
        return p.list.items;
    }

    // Each call plans afresh (a retry after error.ArenaFull plans every copy once), with the plan's own allocator for
    // the session's or state's bookkeeping too (the one their deinit takes: the arena's).

    pub fn begin(p: *Plan, a: *Arena, l: *const Layout, at: u32, source: ?*const State) !Session {
        p.list.clearRetainingCapacity();
        return Session.begin(p.gpa, a, l, at, source, &p.list);
    }

    pub fn chunk(p: *Plan, s: *Session, a: *Arena, end: u32) !void {
        p.list.clearRetainingCapacity();
        return s.chunk(p.gpa, a, end, &p.list);
    }

    pub fn mark(p: *Plan, s: *Session, a: *Arena, fixed: []const []const Fixed) !State {
        p.list.clearRetainingCapacity();
        return s.mark(p.gpa, a, fixed, &p.list);
    }

    pub fn demotedState(p: *Plan, a: *Arena, l: *const Layout, rows: u32, fixed: []const []const Fixed) !State {
        p.list.clearRetainingCapacity();
        return demoted(p.gpa, a, l, rows, fixed, &p.list);
    }
};

// ------------------------------------------------------------------------------------------------- tests: fake cards

const testing = std.testing;
const NC = 4;
const MAXR = 2048; // rows a fake slot holds

/// Flash's shape, small: per card a trunk attention layer whose K/V card 0 and 2 keep (copied to their pair), the
/// indexer on card k == layer % 4, and a head layer (lag 1) on card 0; Fixed items two GDN layers and a pending row.
const fake_pieces = [NC][]const Piece{
    &.{ .{ .layer = 0, .kind = 0, .row_bytes = 24, .dests = 0b0011 }, .{ .layer = 0, .kind = 1, .row_bytes = 24, .dests = 0b0011 }, .{ .layer = 0, .kind = 2, .row_bytes = 8, .dests = 0b1111 }, .{ .layer = 0, .kind = 3, .row_bytes = 8, .div = 4, .dests = 0b1111 }, .{ .layer = 9, .kind = 0, .row_bytes = 24, .lag = 1, .dests = 0b0011 }, .{ .layer = 9, .kind = 1, .row_bytes = 24, .lag = 1, .dests = 0b0011 }, .{ .layer = 9, .kind = 2, .row_bytes = 8, .lag = 1, .dests = 0b1111 }, .{ .layer = 9, .kind = 3, .row_bytes = 8, .div = 4, .lag = 1, .dests = 0b1111 } },
    &.{.{ .layer = 1, .kind = 2, .row_bytes = 8, .dests = 0b1111 }},
    &.{ .{ .layer = 0, .kind = 0, .row_bytes = 24, .dests = 0b1100 }, .{ .layer = 0, .kind = 1, .row_bytes = 24, .dests = 0b1100 } },
    &.{},
};
const fake_layout: Layout = .{ .pieces = &fake_pieces };
const fake_fixed = [NC][]const Fixed{
    &.{ .{ .tag = 1, .bytes = 37 }, .{ .tag = 2, .bytes = 5 } },
    &.{.{ .tag = 1, .bytes = 37 }},
    &.{.{ .tag = 1, .bytes = 37 }},
    &.{ .{ .tag = 1, .bytes = 37 }, .{ .tag = 3, .bytes = 11 } },
};

/// One slot on four fake cards: every (card, layer, kind) cache and every Fixed item, as bytes.
const Slot = struct {
    caches: [NC][10][4][MAXR * 24]u8 = undefined,
    items: [NC][4][64]u8 = undefined,
    layout: *const Layout = &fake_layout,
    lag: usize = 0, // chunks the copy engine runs behind the cards (pass): its copies read the slot that late

    fn ref(sl: *Slot, r: DevRef) [*]u8 {
        return switch (r) {
            .piece => |p| @as([*]u8, &sl.caches[p.card][p.layer][p.kind]) + @as(usize, @intCast(p.off)),
            .fixed => |f| @as([*]u8, &sl.items[f.card][f.tag]) + @as(usize, @intCast(f.off)),
            .host => unreachable,
        };
    }

    /// The pass writes rows [from, to): trunk rows now, the head's row p one chunk late (rows [from-1, to-1)), the
    /// pooled block of four rows once its last row is in; the head's pending row and block hold stale bytes.
    fn run(sl: *Slot, rng: std.Random, from: u32, to: u32) void {
        for (0..NC) |k| for (sl.layout.pieces[k]) |p| {
            const buf = &sl.caches[k][p.layer][p.kind];
            if (p.ring > 0) { // row q of the pass at q mod ring: the head's late row too, the pending one garbage
                var q = from -| p.lag;
                while (q < to) : (q += 1) {
                    const o: usize = @intCast((q % p.ring) * p.row_bytes);
                    rng.bytes(buf[o .. o + p.row_bytes]);
                }
                continue;
            }
            const f = from -| p.lag;
            const t = to -| p.lag;
            // settled rows [f, t), plus garbage where the next chunk writes again (the head's pending row)
            const lo: usize = @intCast(f / p.div * p.row_bytes);
            const hi: usize = @intCast(t / p.div * p.row_bytes);
            rng.bytes(buf[lo..hi]);
            const end: usize = @intCast(pieceBytes(p, to));
            if (end > hi) rng.bytes(buf[hi..end]);
        };
        for (&sl.items) |*c| for (c) |*it| rng.bytes(it); // the GDN states move every chunk
    }

    /// What saveSlot4 copies at `rows`: each piece's bytes, each Fixed item (the device snapshot, for comparing).
    fn snapshot(sl: *Slot, gpa: Allocator, rows: u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (0..NC) |k| {
            for (fake_fixed[k]) |f| try out.appendSlice(gpa, sl.items[k][f.tag][0..f.bytes]);
            for (sl.layout.pieces[k]) |p| try out.appendSlice(gpa, sl.caches[k][p.layer][p.kind][0..@intCast(pieceBytes(p, rows))]);
        }
        return out.toOwnedSlice(gpa);
    }

    /// Restored: what each card's copy holds of the snapshot's bytes (the dests checked too: every card in a
    /// piece's dests holds the same bytes).
    fn restored(sl: *Slot, gpa: Allocator, rows: u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (0..NC) |k| {
            for (fake_fixed[k]) |f| try out.appendSlice(gpa, sl.items[k][f.tag][0..f.bytes]);
            for (sl.layout.pieces[k]) |p| {
                const n: usize = @intCast(pieceBytes(p, rows));
                const own = sl.caches[k][p.layer][p.kind][0..n];
                for (0..NC) |d| if (p.dests & (@as(u8, 1) << @intCast(d)) != 0)
                    try testing.expectEqualSlices(u8, own, sl.caches[d][p.layer][p.kind][0..n]);
                try out.appendSlice(gpa, own);
            }
        }
        return out.toOwnedSlice(gpa);
    }
};

fn runCopies(sl: *Slot, copies: []const Copy) void {
    for (copies) |c| {
        const src: [*]const u8 = switch (c.src) {
            .host => |h| h,
            else => sl.ref(c.src),
        };
        @memcpy(c.dst[0..c.len], src[0..c.len]);
    }
}

fn runPuts(sl: *Slot, puts: []const Put) void {
    for (puts) |p| @memcpy(sl.ref(p.dst)[0..p.len], p.src[0..p.len]);
}

const Rig = struct {
    gpa: Allocator,
    mem: []u8,
    arena: Arena,

    fn init(gpa: Allocator, slab: usize, nslab: usize) !Rig {
        const mem = try gpa.alloc(u8, slab * nslab);
        const half = (nslab / 2) * slab;
        // two regions, as the runner pins several
        const regions = [_][]u8{ mem[0..half], mem[half .. 2 * half] };
        return .{ .gpa = gpa, .mem = mem, .arena = try Arena.init(gpa, slab, &regions) };
    }
    fn deinit(r: *Rig) void {
        r.arena.deinit(r.gpa);
        r.gpa.free(r.mem);
    }
};

/// A pass from `at` (its restored source, if any) through chunks ending at `ends`, keeping a state at each of
/// `marks` (chunk ends); returns the states and their device snapshots, taken at the mark.
fn pass(rig: *Rig, sl: *Slot, rng: std.Random, at: u32, source: ?*const State, ends: []const u32, marks: []const u32, states: *std.ArrayList(State), snaps: *std.ArrayList([]u8)) !void {
    const gpa = rig.gpa;
    var copies: std.ArrayList(Copy) = .empty;
    defer copies.deinit(gpa);
    var s = try Session.begin(gpa, &rig.arena, sl.layout, at, source, &copies);
    defer s.deinit(&rig.arena, gpa);
    // the copy engine's queue: each batch runs `sl.lag` chunks after it was issued, reading the slot as it then is
    var queued: std.ArrayList(std.ArrayList(Copy)) = .empty;
    defer {
        for (queued.items) |*q| q.deinit(gpa);
        queued.deinit(gpa);
    }
    try queued.append(gpa, try copies.clone(gpa)); // behind the restore
    var from = at;
    for (ends) |e| {
        while (queued.items.len > sl.lag) {
            var q = queued.orderedRemove(0);
            runCopies(sl, q.items);
            q.deinit(gpa);
        }
        sl.run(rng, from, e);
        copies.clearRetainingCapacity();
        try s.chunk(gpa, &rig.arena, e, &copies);
        try queued.append(gpa, try copies.clone(gpa));
        if (std.mem.indexOfScalar(u32, marks, e) != null) {
            copies.clearRetainingCapacity();
            try states.append(gpa, try s.mark(gpa, &rig.arena, &fake_fixed, &copies));
            runCopies(sl, copies.items); // on the compute list, in the slot's order: now
            try snaps.append(gpa, try sl.snapshot(gpa, e));
        }
        from = e;
    }
    for (queued.items) |q| runCopies(sl, q.items); // the states are ready once these land
}

fn restoreInto(rig: *Rig, sl: *Slot, rng: std.Random, st: *const State) ![]u8 {
    for (&sl.caches) |*c| for (c) |*l| for (l) |*x| rng.bytes(x); // another stream had the slot
    var puts: std.ArrayList(Put) = .empty;
    defer puts.deinit(rig.gpa);
    try st.restore(sl.layout, &rig.arena, rig.gpa, &puts);
    runPuts(sl, puts.items);
    return sl.restored(rig.gpa, st.rows);
}

fn freeAll(rig: *Rig, states: *std.ArrayList(State), snaps: *std.ArrayList([]u8)) void {
    for (states.items) |*st| st.deinit(&rig.arena, rig.gpa);
    states.deinit(rig.gpa);
    for (snaps.items) |x| rig.gpa.free(x);
    snaps.deinit(rig.gpa);
}

test "arena: slabs are taken, shared and freed by reference; a full pool says so" {
    var rig = try Rig.init(testing.allocator, 64, 8);
    defer rig.deinit();
    const a = &rig.arena;
    try testing.expectEqual(@as(usize, 8), a.free());
    var ids: [8]u32 = undefined;
    for (&ids) |*x| x.* = a.take().?;
    try testing.expect(a.take() == null);
    a.ref(ids[3]);
    a.unref(ids[3]);
    try testing.expectEqual(@as(usize, 0), a.free()); // still held once
    a.unref(ids[3]);
    try testing.expectEqual(@as(usize, 1), a.free());
    for (ids, 0..) |x, i| if (i != 3) a.unref(x);
    try testing.expectEqual(@as(usize, 8), a.free());
    // every slab is its own span of the regions
    var seen: [8]usize = undefined;
    for (0..8) |i| seen[i] = @intFromPtr(a.ptr(@intCast(i))) - @intFromPtr(rig.mem.ptr);
    for (seen, 0..) |o, i| try testing.expectEqual(i * 64, o);
}

test "arena: a chain's segments cover [lo, hi) once, cut at slab edges" {
    var rig = try Rig.init(testing.allocator, 64, 16);
    defer rig.deinit();
    var c: Chain = .{};
    defer c.release(&rig.arena, testing.allocator);
    try c.cover(&rig.arena, testing.allocator, 1000);
    try testing.expectEqual(@as(usize, 16), c.ids.items.len);
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    for (0..500) |_| {
        const lo = r.uintLessThan(u64, 1000);
        const hi = lo + r.uintLessThan(u64, 1000 - lo + 1);
        var it = c.segs(&rig.arena, lo, hi);
        var at = lo;
        while (it.next()) |s| {
            try testing.expectEqual(at, s.off);
            try testing.expect(s.len > 0 and s.len <= 64);
            try testing.expect((s.off % 64) + s.len <= 64);
            at += s.len;
        }
        try testing.expectEqual(hi, at);
    }
    try testing.expectError(error.ArenaFull, c.cover(&rig.arena, testing.allocator, 1025));
}

test "write-through: each state restores the device snapshot's bytes at its mark, whatever the pass wrote after" {
    const gpa = testing.allocator;
    var rig = try Rig.init(gpa, 40, 4096); // slabs smaller than a row run: rows straddle slab edges
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    const sl = try gpa.create(Slot);
    defer gpa.destroy(sl);
    sl.layout = &fake_layout;
    sl.lag = 0;
    for (&sl.caches) |*c| for (c) |*l| for (l) |*x| rng.bytes(x);
    var states: std.ArrayList(State) = .empty;
    var snaps: std.ArrayList([]u8) = .empty;
    defer freeAll(&rig, &states, &snaps);
    // chunks of 1024-like and odd sizes (block edges mid-chunk), marks mid-pass and at the end
    try pass(&rig, sl, rng, 0, null, &.{ 64, 129, 130, 257, 400, 401, 513 }, &.{ 129, 257, 401, 513 }, &states, &snaps);
    for (states.items, snaps.items) |*st, want| {
        const got = try restoreInto(&rig, sl, rng, st);
        defer gpa.free(got);
        try testing.expectEqualSlices(u8, want, got);
    }
    // the states share the chains' slabs: the deepest holds the most
    try testing.expect(states.items[3].bytes(&rig.arena) > states.items[0].bytes(&rig.arena));
}

test "write-through: a later turn resumes a host state (shared slabs, its boundary copied); forks never touch it" {
    const gpa = testing.allocator;
    var rig = try Rig.init(gpa, 48, 4096);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(12);
    const rng = prng.random();
    const sl = try gpa.create(Slot);
    defer gpa.destroy(sl);
    sl.layout = &fake_layout;
    sl.lag = 0;
    for (&sl.caches) |*c| for (c) |*l| for (l) |*x| rng.bytes(x);
    var states: std.ArrayList(State) = .empty;
    var snaps: std.ArrayList([]u8) = .empty;
    defer freeAll(&rig, &states, &snaps);
    try pass(&rig, sl, rng, 0, null, &.{ 100, 200, 301 }, &.{301}, &states, &snaps);
    const free_after_one = rig.arena.free();
    // two forks of the 301-row state, each restored then extended differently
    for (0..2) |_| {
        const src = &states.items[0];
        const got = try restoreInto(&rig, sl, rng, src);
        gpa.free(got);
        try pass(&rig, sl, rng, 301, src, &.{ 333, 450, 451 }, &.{ 333, 451 }, &states, &snaps);
    }
    for (states.items, snaps.items) |*st, want| {
        const got = try restoreInto(&rig, sl, rng, st);
        defer gpa.free(got);
        try testing.expectEqualSlices(u8, want, got);
    }
    // the source dropped while a fork's boundary copies are still queued: the copies read slabs it pinned
    {
        var copies: std.ArrayList(Copy) = .empty;
        defer copies.deinit(gpa);
        var src = states.orderedRemove(0);
        gpa.free(snaps.orderedRemove(0));
        const got0 = try restoreInto(&rig, sl, rng, &src);
        gpa.free(got0);
        var s = try Session.begin(gpa, &rig.arena, &fake_layout, 301, &src, &copies);
        src.deinit(&rig.arena, gpa); // dropped by LRU before the copy engine ran
        var hog: Chain = .{}; // its slabs taken by someone else meanwhile
        hog.cover(&rig.arena, gpa, @as(u64, rig.arena.free()) * 48) catch {};
        for (hog.ids.items) |id| @memset(rig.arena.ptr(id)[0..48], 0xab);
        runCopies(sl, copies.items);
        sl.run(rng, 301, 360);
        copies.clearRetainingCapacity();
        hog.release(&rig.arena, gpa);
        try s.chunk(gpa, &rig.arena, 360, &copies);
        runCopies(sl, copies.items);
        copies.clearRetainingCapacity();
        var st = try s.mark(gpa, &rig.arena, &fake_fixed, &copies);
        runCopies(sl, copies.items);
        const want = try sl.snapshot(gpa, 360);
        defer gpa.free(want);
        const got = try restoreInto(&rig, sl, rng, &st);
        defer gpa.free(got);
        try testing.expectEqualSlices(u8, want, got);
        st.deinit(&rig.arena, gpa);
        s.deinit(&rig.arena, gpa);
    }
    // sharing: a fork took fewer new slabs than a fresh 451-row state would
    var fresh: u64 = 0;
    for (fake_pieces) |ps| for (ps) |p| {
        fresh += (pieceBytes(p, 451) + 47) / 48;
    };
    try testing.expect(free_after_one - rig.arena.free() < 2 * fresh);
}

test "write-through: a pass resumed from a device state copies the slot's settled rows first" {
    const gpa = testing.allocator;
    var rig = try Rig.init(gpa, 64, 2048);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(13);
    const rng = prng.random();
    const sl = try gpa.create(Slot);
    defer gpa.destroy(sl);
    sl.layout = &fake_layout;
    sl.lag = 0;
    for (&sl.caches) |*c| for (c) |*l| for (l) |*x| rng.bytes(x);
    sl.run(rng, 0, 192); // the rows a device restore put back (the head's row 191 still pending)
    var states: std.ArrayList(State) = .empty;
    var snaps: std.ArrayList([]u8) = .empty;
    defer freeAll(&rig, &states, &snaps);
    try pass(&rig, sl, rng, 192, null, &.{ 300, 620 }, &.{ 300, 620 }, &states, &snaps);
    for (states.items, snaps.items) |*st, want| {
        const got = try restoreInto(&rig, sl, rng, st);
        defer gpa.free(got);
        try testing.expectEqualSlices(u8, want, got);
    }
}

test "write-through: a demoted device snapshot restores its bytes; every slab goes back when all is freed" {
    const gpa = testing.allocator;
    var rig = try Rig.init(gpa, 32, 4096);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(14);
    const rng = prng.random();
    const sl = try gpa.create(Slot);
    defer gpa.destroy(sl);
    sl.layout = &fake_layout;
    sl.lag = 0;
    for (&sl.caches) |*c| for (c) |*l| for (l) |*x| rng.bytes(x);
    sl.run(rng, 0, 257);
    const want = try sl.snapshot(gpa, 257);
    defer gpa.free(want);
    var copies: std.ArrayList(Copy) = .empty;
    defer copies.deinit(gpa);
    var st = try demoted(gpa, &rig.arena, &fake_layout, 257, &fake_fixed, &copies);
    runCopies(sl, copies.items); // here the slot stands in for the snapshot's buffers
    const got = try restoreInto(&rig, sl, rng, &st);
    defer gpa.free(got);
    try testing.expectEqualSlices(u8, want, got);
    st.deinit(&rig.arena, gpa);
    try testing.expectEqual(rig.arena.total(), rig.arena.free());
}

test "write-through: a full arena fails the call; a retry after room is freed plans each copy once" {
    const gpa = testing.allocator;
    var rig = try Rig.init(gpa, 64, 2048);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(15);
    const rng = prng.random();
    const sl = try gpa.create(Slot);
    defer gpa.destroy(sl);
    sl.layout = &fake_layout;
    sl.lag = 0;
    for (&sl.caches) |*c| for (c) |*l| for (l) |*x| rng.bytes(x);
    var hog: Chain = .{};
    try hog.cover(&rig.arena, gpa, (2048 - 20) * 64); // another state holds most of the pool
    var copies: std.ArrayList(Copy) = .empty;
    defer copies.deinit(gpa);
    var s = try Session.begin(gpa, &rig.arena, &fake_layout, 0, null, &copies);
    errdefer s.deinit(&rig.arena, gpa);
    sl.run(rng, 0, 300);
    try testing.expectError(error.ArenaFull, s.chunk(gpa, &rig.arena, 300, &copies));
    try testing.expectEqual(@as(usize, 0), copies.items.len); // nothing planned on a failure
    try testing.expectEqual(@as(u32, 0), s.done);
    hog.release(&rig.arena, gpa); // the caller dropped an old state
    try s.chunk(gpa, &rig.arena, 300, &copies);
    runCopies(sl, copies.items);
    var total: usize = 0;
    for (copies.items) |c| total += c.len;
    var want: u64 = 0;
    for (fake_pieces) |ps| for (ps) |p| {
        want += settledBytes(p, 300);
    };
    try testing.expectEqual(want, total);
    var st = try s.mark(gpa, &rig.arena, &fake_fixed, &copies);
    s.deinit(&rig.arena, gpa);
    st.deinit(&rig.arena, gpa);
    try testing.expectEqual(rig.arena.total(), rig.arena.free());
}

/// The fake layout with the raw indexer keys in rings of RING rows (TF_FLASH_IKC_RING), the head's too.
const RING = 64;
const ring_pieces = blk: {
    var out: [NC][]const Piece = undefined;
    for (fake_pieces, 0..) |ps, k| {
        var row: [ps.len]Piece = undefined;
        for (ps, 0..) |p, i| {
            row[i] = p;
            if (p.kind == 2) row[i].ring = RING;
        }
        const fixed = row;
        out[k] = &fixed;
    }
    break :blk out;
};
const ring_layout: Layout = .{ .pieces = &ring_pieces };

fn ringRig(gpa: Allocator, seed: u64, lag: usize) !struct { rig: Rig, sl: *Slot, prng: std.Random.DefaultPrng } {
    const sl = try gpa.create(Slot);
    sl.layout = &ring_layout;
    sl.lag = lag;
    var prng = std.Random.DefaultPrng.init(seed);
    for (&sl.caches) |*c| for (c) |*l| for (l) |*x| prng.random().bytes(x);
    return .{ .rig = try Rig.init(gpa, 256, 8192), .sl = sl, .prng = prng };
}

test "write-through, rings: a copy engine 8 chunks behind still saves the device snapshot's bytes at every mark" {
    // a ~250K prompt in miniature: 1,950 rows through a 64-row ring is ~30 wraps (250K over 8,192 is 30.5); chunks of
    // 33-65 rows (odd ends: pooled blocks partial at a chunk's end, completed by the next), marks mid-pass and at the end
    const gpa = testing.allocator;
    var r = try ringRig(gpa, 21, 8);
    defer r.rig.deinit();
    defer gpa.destroy(r.sl);
    const rng = r.prng.random();
    var ends: std.ArrayList(u32) = .empty;
    defer ends.deinit(gpa);
    var e: u32 = 0;
    while (e < 1950) {
        e = @min(1950, e + 33 + rng.uintLessThan(u32, 33));
        try ends.append(gpa, e);
    }
    const marks = [_]u32{ ends.items[3], ends.items[17], ends.items[ends.items.len / 2], ends.items[ends.items.len - 2], 1950 };
    var states: std.ArrayList(State) = .empty;
    var snaps: std.ArrayList([]u8) = .empty;
    defer freeAll(&r.rig, &states, &snaps);
    try pass(&r.rig, r.sl, rng, 0, null, ends.items, &marks, &states, &snaps);
    try testing.expectEqual(marks.len, states.items.len);
    for (states.items, snaps.items) |*st, want| {
        const got = try restoreInto(&r.rig, r.sl, rng, st);
        defer gpa.free(got);
        try testing.expectEqualSlices(u8, want, got);
    }
}

test "write-through, rings: a later turn from a ring state, behind by 8 chunks, and its forks" {
    const gpa = testing.allocator;
    var r = try ringRig(gpa, 22, 8);
    defer r.rig.deinit();
    defer gpa.destroy(r.sl);
    const rng = r.prng.random();
    var states: std.ArrayList(State) = .empty;
    var snaps: std.ArrayList([]u8) = .empty;
    defer freeAll(&r.rig, &states, &snaps);
    var ends: [24]u32 = undefined;
    for (&ends, 0..) |*x, i| x.* = @intCast(41 * (i + 1)); // 41-row chunks: never on a block or ring edge
    try pass(&r.rig, r.sl, rng, 0, null, &ends, &.{ 410, 984 }, &states, &snaps);
    for (0..2) |_| {
        const src = &states.items[1];
        gpa.free(try restoreInto(&r.rig, r.sl, rng, src));
        var more: [20]u32 = undefined;
        for (&more, 0..) |*x, i| x.* = @intCast(984 + 47 * (i + 1));
        try pass(&r.rig, r.sl, rng, 984, src, &more, &.{ 984 + 47 * 7, 984 + 47 * 20 }, &states, &snaps);
    }
    for (states.items, snaps.items) |*st, want| {
        const got = try restoreInto(&r.rig, r.sl, rng, st);
        defer gpa.free(got);
        try testing.expectEqualSlices(u8, want, got);
    }
}

test "write-through, rings: a ring is copied whole at the mark (its bytes as the device snapshot keeps them)" {
    const p: Piece = .{ .layer = 0, .kind = 2, .row_bytes = 256, .ring = 8192, .dests = 0b1111 };
    try testing.expectEqual(@as(u64, 0), settledBytes(p, 250_000));
    try testing.expectEqual(@as(u64, 8192 * 256), pieceBytes(p, 250_000)); // Runner.idxRawBytes: min(at, RING_ROWS)
    try testing.expectEqual(@as(u64, 1000 * 256), pieceBytes(p, 1000));
    const pooled: Piece = .{ .layer = 0, .kind = 3, .row_bytes = 256, .div = 4, .dests = 0b1111 };
    try testing.expectEqual(@as(u64, 62_500 * 256), settledBytes(pooled, 250_001)); // complete blocks only
}

// ------------------------------------------------------------- the lanes' plans (Nov 26 snaphost2: wtChunk's panic)

/// An allocator that knows what it handed out, as the server's SafeAllocator does: a free (or resize) of memory it
/// never allocated is counted, its length kept, and not passed on (the SafeAllocator panics on it: "free of invalid
/// memory ... or corrupted metadata"). deinit frees what is still live and says how much was.
const Owner = struct {
    back: Allocator,
    live: std.AutoHashMapUnmanaged(usize, struct { len: usize, al: std.mem.Alignment }) = .empty,
    foreign: usize = 0,
    foreign_len: usize = 0, // the first foreign free's length

    fn allocator(o: *Owner) Allocator {
        return .{ .ptr = o, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = std.mem.Allocator.noRemap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        const o: *Owner = @ptrCast(@alignCast(ctx));
        o.live.ensureUnusedCapacity(o.back, 1) catch return null;
        const p = o.back.rawAlloc(len, al, ra) orelse return null;
        o.live.putAssumeCapacity(@intFromPtr(p), .{ .len = len, .al = al });
        return p;
    }
    fn resize(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, n: usize, ra: usize) bool {
        const o: *Owner = @ptrCast(@alignCast(ctx));
        const e = o.live.getPtr(@intFromPtr(m.ptr)) orelse {
            o.noteForeign(m.len);
            return false;
        };
        if (!o.back.rawResize(m, al, n, ra)) return false;
        e.len = n;
        return true;
    }
    fn free(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, ra: usize) void {
        const o: *Owner = @ptrCast(@alignCast(ctx));
        if (o.live.fetchRemove(@intFromPtr(m.ptr)) == null) return o.noteForeign(m.len);
        o.back.rawFree(m, al, ra);
    }
    fn noteForeign(o: *Owner, len: usize) void {
        if (o.foreign == 0) o.foreign_len = len;
        o.foreign += 1;
    }
    /// What is still live, freed; its count.
    fn deinit(o: *Owner) usize {
        const n = o.live.count();
        var it = o.live.iterator();
        while (it.next()) |e| o.back.rawFree(@as([*]u8, @ptrFromInt(e.key_ptr.*))[0..e.value_ptr.len], e.value_ptr.al, @returnAddress());
        o.live.deinit(o.back);
        return n;
    }
};

/// Flash-Next's write-through layout (qwen4exp_wt.zig buildLayout), at small row sizes: 48 layers, full attention at
/// li % 4 == 3 and the MTP head (layer 48, lag 1); K and V on the pair's keeper (card & ~1) + ai % 2, the indexer's
/// raw keys (a ring: TF_FLASH_IKC_RING, never written through) and pooled keys (div 4) on card ai % 4.
fn flashLayout(store: *[NC][32]Piece, lens: *[NC][]const Piece) Layout {
    var n: [NC]usize = @splat(0);
    for (0..49) |li| {
        if (!(li == 48 or li % 4 == 3)) continue;
        const ai = li / 4;
        const lag: u32 = if (li == 48) 1 else 0;
        for (0..NC) |k| {
            if ((k & ~@as(usize, 1)) + ai % 2 == k) {
                const pair: u8 = @as(u8, 0b11) << @intCast(k & ~@as(usize, 1));
                store[k][n[k]] = .{ .layer = @intCast(li), .kind = 0, .row_bytes = 16, .lag = lag, .dests = pair };
                store[k][n[k] + 1] = .{ .layer = @intCast(li), .kind = 1, .row_bytes = 16, .lag = lag, .dests = pair };
                n[k] += 2;
            }
            if (ai % 4 == k) {
                store[k][n[k]] = .{ .layer = @intCast(li), .kind = 2, .row_bytes = 8, .lag = lag, .dests = 0b1111, .ring = 64 };
                store[k][n[k] + 1] = .{ .layer = @intCast(li), .kind = 3, .row_bytes = 8, .div = 4, .lag = lag, .dests = 0b1111 };
                n[k] += 2;
            }
        }
    }
    for (0..NC) |k| lens[k] = store[k][0..n[k]];
    return .{ .pieces = lens };
}

/// The pre-fix lanes' plan (wtBegin / wtChunk / wtKeep / wtOffer before the fix): grown by the arena's allocator in
/// Session.begin / chunk / mark / demoted, freed with the lanes' own (`defer copies.deinit(b.gpa)`).
const BeforePlan = struct {
    gpa: Allocator, // the arena's (w.gpa)
    lanes: Allocator, // b.gpa
    list: std.ArrayList(Copy) = .empty,
    fn deinit(p: *BeforePlan) void {
        p.list.deinit(p.lanes);
    }
    fn items(p: *const BeforePlan) []const Copy {
        return p.list.items;
    }
    fn begin(p: *BeforePlan, a: *Arena, l: *const Layout, at: u32, source: ?*const State) !Session {
        p.list.clearRetainingCapacity();
        return Session.begin(p.gpa, a, l, at, source, &p.list);
    }
    fn chunk(p: *BeforePlan, s: *Session, a: *Arena, end: u32) !void {
        p.list.clearRetainingCapacity();
        return s.chunk(p.gpa, a, end, &p.list);
    }
    fn mark(p: *BeforePlan, s: *Session, a: *Arena, fixed: []const []const Fixed) !State {
        p.list.clearRetainingCapacity();
        return s.mark(p.gpa, a, fixed, &p.list);
    }
    fn demotedState(p: *BeforePlan, a: *Arena, l: *const Layout, rows: u32, fixed: []const []const Fixed) !State {
        p.list.clearRetainingCapacity();
        return demoted(p.gpa, a, l, rows, fixed, &p.list);
    }
};

fn mkPlan(comptime P: type, w: Allocator, lanes: Allocator) P {
    return if (P == Plan) Plan.init(w) else .{ .gpa = w, .lanes = lanes };
}

/// The lanes' write-through calls as the snaphost2 server made them, one plan a call, freed at the call's end. In the
/// server: two 30,815-token requests (the second resumed at 30,784 from a device state) kept everything on the device
/// (no plan was ever non-empty); the next pass began at 0 (wtBegin: nothing to copy, an empty plan, no free) and its
/// first wtChunk planned 65 copies, whose free with the lanes' allocator panicked (xpu_flash_lanes.zig:723). Here, at
/// a small Flash-Next layout: a pass at 0 (an empty wtBegin) and its first chunk (that panic's plan); a pass resumed
/// at 30,784 (wtBegin copies the slot's settled rows), a chunk to 30,815, a host state there (wtKeep); a device state
/// demoted (wtOffer); a later turn from the host state (shared slabs) and a chunk. Returns the copies planned by the
/// first chunk of the pass begun at 0.
fn lanesReplay(comptime P: type, w: Allocator, lanes: Allocator, a: *Arena, l: *const Layout) !usize {
    const fixed = [NC][]const Fixed{ &.{.{ .tag = 1, .bytes = 40 }}, &.{}, &.{.{ .tag = 2, .bytes = 24 }}, &.{} };
    var states: std.ArrayList(State) = .empty;
    defer {
        for (states.items) |*st| st.deinit(a, w);
        states.deinit(w);
    }
    var first_chunk: usize = 0;
    {
        var s = blk: {
            var p = mkPlan(P, w, lanes); // wtBegin at 0: nothing to copy, nothing allocated (no free either)
            defer p.deinit();
            const s = try p.begin(a, l, 0, null);
            try testing.expectEqual(@as(usize, 0), p.items().len);
            break :blk s;
        };
        defer s.deinit(a, w);
        for ([_]u32{ 31, 4096, 9000 }, 0..) |e, i| {
            var p = mkPlan(P, w, lanes); // wtChunk: the first one is the server's panic (xpu_flash_lanes.zig:723)
            defer p.deinit();
            try p.chunk(&s, a, e);
            if (i == 0) first_chunk = p.items().len;
        }
    }
    {
        var s = blk: {
            var p = mkPlan(P, w, lanes); // wtBegin resumed at 30,784: the slot's settled rows copied first
            defer p.deinit();
            const s = try p.begin(a, l, 30784, null);
            try testing.expect(p.items().len > 0);
            break :blk s;
        };
        defer s.deinit(a, w);
        {
            var p = mkPlan(P, w, lanes); // wtChunk: 30784 -> 30815
            defer p.deinit();
            try p.chunk(&s, a, 30815);
        }
        var p = mkPlan(P, w, lanes); // wtKeep at 30815
        defer p.deinit();
        try states.append(w, try p.mark(&s, a, &fixed));
    }
    {
        var p = mkPlan(P, w, lanes); // wtOffer: a device state of 9,000 rows moved to the arena
        defer p.deinit();
        try states.append(w, try p.demotedState(a, l, 9000, &fixed));
    }
    {
        var s = blk: {
            var p = mkPlan(P, w, lanes); // wtBegin from the host state (its boundary slabs copied)
            defer p.deinit();
            break :blk try p.begin(a, l, 30815, &states.items[0]);
        };
        defer s.deinit(a, w);
        var p = mkPlan(P, w, lanes);
        defer p.deinit();
        try p.chunk(&s, a, 30815 + 500);
    }
    return first_chunk;
}

fn lanesRun(comptime P: type) !struct { wt: Owner, lanes: Owner, first_chunk: usize, left: usize } {
    var wt: Owner = .{ .back = testing.allocator };
    var lanes: Owner = .{ .back = testing.allocator };
    var store: [NC][32]Piece = undefined;
    var lens: [NC][]const Piece = undefined;
    const l = flashLayout(&store, &lens);
    const mem = try testing.allocator.alloc(u8, 4096 * 12288);
    defer testing.allocator.free(mem);
    const regions = [_][]u8{ mem[0 .. 4096 * 6144], mem[4096 * 6144 ..] };
    var a = try Arena.init(wt.allocator(), 4096, &regions);
    const first = try lanesReplay(P, wt.allocator(), lanes.allocator(), &a, &l);
    try testing.expectEqual(a.total(), a.free()); // every slab back
    a.deinit(wt.allocator());
    const left = wt.deinit();
    _ = lanes.deinit();
    return .{ .wt = wt, .lanes = lanes, .first_chunk = first, .left = left };
}

/// The check both plans face: every plan freed into the allocator that grew it, nothing left, the first chunk's 65.
fn lanesClean(comptime P: type) !void {
    const r = try lanesRun(P);
    try testing.expectEqual(@as(usize, 65), r.first_chunk); // one copy a written-through piece (12 layers + the head)
    try testing.expectEqual(@as(usize, 0), r.lanes.foreign); // the lanes' allocator never sees a plan
    try testing.expectEqual(@as(usize, 0), r.wt.foreign);
    try testing.expectEqual(@as(usize, 0), r.left); // and nothing leaks
}

test "write-through, the lanes' plans: a pass at 0, its chunks, a restore at 30,784 of 30,815 free every plan into the allocator that grew it" {
    try lanesClean(Plan);
}

test "write-through, the lanes' plans: the same check fails on the pre-fix pattern (the arena's plan freed with the lanes' allocator: the server's panic)" {
    try testing.expectError(error.TestExpectedEqual, lanesClean(BeforePlan));
    const r = try lanesRun(BeforePlan);
    // the first non-empty plan (the pass at 0's first wtChunk, as in the server) is the first foreign free: 65 Copies
    // grown one at a time = a capacity of 66 = 3,168 bytes on x86_64, the panic's len
    try testing.expectEqual(@as(usize, 65), r.first_chunk);
    if (@import("builtin").cpu.arch == .x86_64) try testing.expectEqual(@as(usize, 3168), r.lanes.foreign_len);
    try testing.expect(r.lanes.foreign >= 6); // every non-empty plan: the chunks, a begin, a mark, a demotion
    try testing.expect(r.wt.foreign == 0);
    try testing.expect(r.left >= 6); // the arena's allocator still holds every plan the lanes "freed"
}

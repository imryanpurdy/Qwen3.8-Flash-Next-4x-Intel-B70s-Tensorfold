//! The prompt cache's pinned-host-RAM tier: which kept states sit in VRAM and which were demoted to pinned host
//! memory, under `--prompt-cache-host-gib`. Pure bookkeeping (no device, no allocator) so it is tested on the host;
//! the D2H/H2D copies live in slot_states.zig (demoteSnap / promoteSnap) and run through the pinned staging buffer.
//!
//! Shape: every snapshot keeps ONE BUFFER PER LAYER per TP rank on both tiers (the 78f42f240 layout). A demotion moves
//! a snapshot's layer buffers to pinned host memory one layer at a time; a promotion allocates the same layer buffers
//! back on the device. Bytes are the payload bytes the prompt cache charges (snapBytes x TP ranks plus the DFlash2
//! context when a drafter is attached); driver rounding is not counted, as --prompt-cache-gib does not count it.
const std = @import("std");

/// Host-tier entries: at most the prompt cache's kept states; the store itself holds fewer. The ledger's default row
/// count (Ledger.cap): resident and host states share these rows.
pub const MAX_ENTRIES = 64;

/// The ledger's room: TF_FLASH_HOST_KEEP sets Ledger.cap to this (Nov 26 review: at 64 rows the table, not the 32 GiB
/// budget, bounded how many host states stay; at 1,024 the budget binds first for any state above ~1,100 tokens a card
/// at 32 GiB). A power of two, as MAX_ENTRIES is, so ids wrapping at 2^32 keep their rows. Arrays are sized to it; the
/// default cap (64) leaves every bound and row exactly as before.
pub const MAX_ROWS = 1024;

pub const Outcome = enum {
    demoted,
    demoted_after_dropping, // older host entries were dropped to make room
    refused_off, // no --prompt-cache-host-gib: the host tier is off, the caller frees the snapshot
    refused_full, // the snapshot is larger than the whole host budget, or no host entry was left to drop
    refused_missing, // no such id in the ledger
    already_host,
    promoted,
    not_host,
    refused_duplicate, // addHost: the id is already in the ledger
};

pub const Entry = struct {
    id: u32 = 0,
    key: u64 = 0, // the hash of the prompt prefix the state stands after
    at: u32 = 0,
    bytes: u64 = 0,
    used: u64 = 0, // LRU stamp: the last time the state was saved, demoted or promoted
    host: bool = false,
    ready: bool = true, // false: its copies to host are in flight (write-through); never found, restored or dropped
};

/// Counters a server line reports: demotions, promotions, host entries dropped for room, refusals, frees.
pub const Stats = struct {
    resident_bytes: u64 = 0,
    host_bytes: u64 = 0,
    demotions: u64 = 0,
    promotions: u64 = 0,
    host_evictions: u64 = 0,
    refusals: u64 = 0,
    drops: u64 = 0,
    stored: u64 = 0, // states stored straight to the host tier (TF_FLASH_SNAP_DIRECT_HOST), never on the device tier
    restores: u64 = 0, // host-tier states restored straight into a slot's pages (the host copy stays)
};

/// TF_FLASH_SNAP_DIRECT_HOST: where a new kept state goes. `off` (unset or 0): the device tier, as before (a state
/// past --prompt-cache-gib is not kept anywhere; the host tier only takes demotions). `over` (1): a state larger than
/// the device tier's budget is copied from the slot's pages straight into the pinned host tier. `all`: every state is.
pub const Direct = enum { off, over, all };

pub fn parseDirect(v: ?[]const u8) error{BadDirect}!Direct {
    const x = v orelse return .off;
    if (x.len == 0 or std.mem.eql(u8, x, "0")) return .off;
    if (std.mem.eql(u8, x, "1")) return .over;
    if (std.mem.eql(u8, x, "all")) return .all;
    return error.BadDirect;
}

/// What a state stored straight to the host tier charges the device tier's budget (the prompt cache store's
/// `bytes`): it holds no VRAM, but a charge of 0 reads as "no state" in the store's rewind rule.
pub const HOST_CHARGE: u64 = 1 << 20;

/// Whether a state of `bytes` (a card's, as the store charges it) is stored straight to the host tier under `mode`
/// with a device tier of `device_budget` bytes a card. The same answer at planning and at save time: a function of
/// the state's size alone, never of what the device tier holds at the moment.
pub fn goesDirect(mode: Direct, device_budget: u64, bytes: u64) bool {
    return switch (mode) {
        .off => false,
        .over => bytes > device_budget,
        .all => true,
    };
}

/// The store's charge for a state of `bytes` a card: HOST_CHARGE when it goes straight to host, else its bytes.
pub fn storeCharge(mode: Direct, device_budget: u64, bytes: u64) u64 {
    return if (goesDirect(mode, device_budget, bytes)) HOST_CHARGE else bytes;
}

pub const Ledger = struct {
    host_budget: u64 = 0, // pinned host bytes the tier may hold (0: off)
    entries: [MAX_ROWS]Entry = @splat(.{}),
    len: usize = 0,
    cap: usize = MAX_ENTRIES, // rows in use (MAX_ENTRIES; TF_FLASH_HOST_KEEP: MAX_ROWS), a power of two
    tick: u64 = 0,
    stats: Stats = .{},
    // host entries demote dropped for room, until the caller takes them: their pinned buffers are still the
    // caller's to free (the ledger only forgets them)
    dropped: [MAX_ROWS]u32 = undefined,
    ndropped: usize = 0,

    pub fn init(host_budget: u64) Ledger {
        return .{ .host_budget = host_budget };
    }

    pub fn enabled(l: *const Ledger) bool {
        return l.host_budget > 0;
    }

    fn index(l: *const Ledger, id: u32) ?usize {
        for (l.entries[0..l.len], 0..) |e, i| if (e.id == id) return i;
        return null;
    }

    fn indexKey(l: *const Ledger, key: u64) ?usize {
        for (l.entries[0..l.len], 0..) |e, i| if (e.key == key and e.host and e.ready) return i;
        return null;
    }

    /// A host entry under `key`, ready or still being copied (a pass does not keep the same prefix twice).
    pub fn findKey(l: *const Ledger, key: u64) ?Entry {
        for (l.entries[0..l.len]) |e| if (e.key == key and e.host) return e;
        return null;
    }

    pub fn find(l: *const Ledger, id: u32) ?Entry {
        const i = l.index(id) orelse return null;
        return l.entries[i];
    }

    /// The host entry a prompt prefix's state stands behind, if it is in the host tier.
    pub fn findHost(l: *const Ledger, key: u64) ?Entry {
        const i = l.indexKey(key) orelse return null;
        return l.entries[i];
    }

    /// A new kept state, resident in VRAM. `bytes` is its payload on every rank together.
    pub fn add(l: *Ledger, id: u32, key: u64, at: u32, bytes: u64) !void {
        if (l.index(id) != null) return error.Duplicate;
        if (l.len == l.cap) return error.TableFull;
        l.tick += 1;
        l.entries[l.len] = .{ .id = id, .key = key, .at = at, .bytes = bytes, .used = l.tick };
        l.len += 1;
        l.stats.resident_bytes += bytes;
    }

    /// The least recently used host entry (null: none).
    fn lruHost(l: *const Ledger) ?usize {
        var best: ?usize = null;
        for (l.entries[0..l.len], 0..) |e, i| {
            if (!e.host or !e.ready) continue; // a state still being copied is never dropped (its buffers are in use)
            if (best == null or e.used < l.entries[best.?].used) best = i;
        }
        return best;
    }

    fn dropAt(l: *Ledger, i: usize) void {
        const e = l.entries[i];
        std.debug.assert(e.host);
        l.stats.host_bytes -= e.bytes;
        l.stats.host_evictions += 1;
        l.stats.drops += 1;
        if (l.ndropped < MAX_ROWS) {
            l.dropped[l.ndropped] = e.id;
            l.ndropped += 1;
        }
        const last = l.len - 1;
        l.entries[i] = l.entries[last];
        l.len = last;
    }

    /// The ids demote dropped since the last call: the caller frees their host buffers now.
    pub fn takeDropped(l: *Ledger) []const u32 {
        const n = l.ndropped;
        l.ndropped = 0;
        return l.dropped[0..n];
    }

    /// VRAM -> host: the ledger's side of the demotion, decided before any copy is made. The caller then copies
    /// `bytes` to pinned host memory; on a copy error it calls `remove` (which frees the reservation).
    pub fn demote(l: *Ledger, id: u32) Outcome {
        const i = l.index(id) orelse {
            l.stats.refusals += 1;
            return .refused_missing;
        };
        if (l.entries[i].host) return .already_host;
        if (!l.enabled()) {
            l.stats.refusals += 1;
            return .refused_off;
        }
        if (l.entries[i].bytes > l.host_budget) {
            l.stats.refusals += 1;
            return .refused_full;
        }
        var dropped = false;
        while (l.stats.host_bytes + l.entries[i].bytes > l.host_budget) {
            const victim = l.lruHost() orelse {
                l.stats.refusals += 1;
                return .refused_full;
            };
            l.dropAt(victim);
            dropped = true;
        }
        // dropAt moves the last entry into the dropped slot: find this one again rather than keep the pointer
        const j = l.index(id) orelse return .refused_missing;
        const e = &l.entries[j];
        l.stats.resident_bytes -= e.bytes;
        l.stats.host_bytes += e.bytes;
        l.stats.demotions += 1;
        l.tick += 1;
        e.used = l.tick;
        e.host = true;
        return if (dropped) .demoted_after_dropping else .demoted;
    }

    /// A new state stored straight into the host tier (never resident): the ledger's side, decided before any pinned
    /// buffer is made. Room comes from dropping the least recently used host states (takeDropped names them, the
    /// caller frees them before it allocates). On `.demoted` / `.demoted_after_dropping` the caller copies the state
    /// to pinned host; on a copy error it calls `remove` (which frees the reservation).
    pub fn addHost(l: *Ledger, id: u32, key: u64, at: u32, bytes: u64) Outcome {
        return l.insertHost(id, key, at, bytes, true, true);
    }

    /// The write-through tier's entry (TF_FLASH_SNAP_DIRECT_HOST): its copies are in flight (not found, restored or
    /// dropped until setReady), and its room is the slab arena's, not the byte budget (shared slabs make the bytes an
    /// over-count); a full table still gives up the oldest ready host entry's row.
    pub fn addPending(l: *Ledger, id: u32, key: u64, at: u32, bytes: u64) Outcome {
        return l.insertHost(id, key, at, bytes, false, false);
    }

    /// Its copies landed: the state may be found, restored and dropped.
    pub fn setReady(l: *Ledger, id: u32) void {
        const i = l.index(id) orelse return;
        l.entries[i].ready = true;
    }

    /// A resident state moved to the write-through tier (demoted under the switch): host, pending, `bytes` (its slabs).
    pub fn movePending(l: *Ledger, id: u32, bytes: u64) Outcome {
        const i = l.index(id) orelse {
            l.stats.refusals += 1;
            return .refused_missing;
        };
        const e = &l.entries[i];
        if (e.host) return .already_host;
        l.stats.resident_bytes -= e.bytes;
        e.bytes = bytes;
        l.stats.host_bytes += bytes;
        l.stats.demotions += 1;
        l.tick += 1;
        e.used = l.tick;
        e.host = true;
        e.ready = false;
        return .demoted;
    }

    /// The least recently used ready host entry dropped for room (named by takeDropped too); null: none.
    pub fn dropOldest(l: *Ledger) ?u32 {
        return l.dropOldestBut(null);
    }

    /// dropOldest, never `keep` (the state a pass is sharing slabs from at that moment).
    pub fn dropOldestBut(l: *Ledger, keep: ?u32) ?u32 {
        var best: ?usize = null;
        for (l.entries[0..l.len], 0..) |e, i| {
            if (!e.host or !e.ready) continue;
            if (keep != null and e.id == keep.?) continue;
            if (best == null or e.used < l.entries[best.?].used) best = i;
        }
        const i = best orelse return null;
        const id = l.entries[i].id;
        l.dropAt(i);
        return id;
    }

    fn insertHost(l: *Ledger, id: u32, key: u64, at: u32, bytes: u64, budgeted: bool, ready: bool) Outcome {
        if (!l.enabled()) {
            l.stats.refusals += 1;
            return .refused_off;
        }
        if (l.index(id) != null) {
            l.stats.refusals += 1;
            return .refused_duplicate; // never two entries under one id
        }
        if (budgeted and bytes > l.host_budget) {
            l.stats.refusals += 1;
            return .refused_full;
        }
        var dropped = false;
        while (budgeted and l.stats.host_bytes + bytes > l.host_budget) {
            const victim = l.lruHost() orelse {
                l.stats.refusals += 1;
                return .refused_full;
            };
            l.dropAt(victim);
            dropped = true;
        }
        if (l.len == l.cap) {
            // a full table (resident states count too): the oldest host state makes the row, else refused
            const victim = l.lruHost() orelse {
                l.stats.refusals += 1;
                return .refused_full;
            };
            l.dropAt(victim);
            dropped = true;
        }
        l.tick += 1;
        l.entries[l.len] = .{ .id = id, .key = key, .at = at, .bytes = bytes, .used = l.tick, .host = true, .ready = ready };
        l.len += 1;
        l.stats.host_bytes += bytes;
        l.stats.stored += 1;
        return if (dropped) .demoted_after_dropping else .demoted;
    }

    /// addHost's reservation undone (the copies to pinned host failed): the bytes and the count go back.
    pub fn unstore(l: *Ledger, id: u32) void {
        const i = l.index(id) orelse return;
        if (!l.entries[i].host) return;
        l.remove(id);
        l.stats.stored -|= 1;
    }

    /// The state is the most recently used (a store found it already kept).
    pub fn touch(l: *Ledger, id: u32) void {
        const i = l.index(id) orelse return;
        l.tick += 1;
        l.entries[i].used = l.tick;
    }

    /// A host state served a restore and stays in the tier: it becomes the most recently used.
    pub fn served(l: *Ledger, id: u32) void {
        const i = l.index(id) orelse return;
        if (!l.entries[i].host) return;
        l.touch(id);
        l.stats.restores += 1;
    }

    /// The deepest host state standing after a prefix of `ids` that leaves at least one id to prefill (its `at` <
    /// ids.len: the pass's last chunk makes the first token's logits). One pass over the ids, hashing at each
    /// candidate depth as prefixHash does.
    pub fn deepestHost(l: *const Ledger, ids: []const u32) ?Entry {
        var marks: [MAX_ROWS]u32 = undefined;
        var n: usize = 0;
        for (l.entries[0..l.len]) |e| {
            if (!e.host or e.at == 0 or e.at >= ids.len) continue;
            if (std.mem.indexOfScalar(u32, marks[0..n], e.at) != null) continue;
            marks[n] = e.at;
            n += 1;
        }
        std.mem.sort(u32, marks[0..n], {}, std.sort.asc(u32));
        var h = std.hash.Wyhash.init(0);
        var done: u32 = 0;
        var best: ?Entry = null;
        for (marks[0..n]) |m| {
            h.update(std.mem.sliceAsBytes(ids[done..m]));
            done = m;
            var probe = h;
            probe.update(std.mem.asBytes(&m));
            if (l.findHost(probe.final())) |e| best = e; // ascending: a later match is deeper
        }
        return best;
    }

    /// Host -> VRAM: the H2D copies follow; the ledger counts the bytes back as resident.
    pub fn promote(l: *Ledger, id: u32) Outcome {
        const i = l.index(id) orelse {
            l.stats.refusals += 1;
            return .refused_missing;
        };
        const e = &l.entries[i];
        if (!e.host) return .not_host;
        l.stats.host_bytes -= e.bytes;
        l.stats.resident_bytes += e.bytes;
        l.stats.promotions += 1;
        l.tick += 1;
        e.used = l.tick;
        e.host = false;
        return .promoted;
    }

    /// The state is gone (restored and freed, or dropped): its bytes leave whichever tier held them.
    pub fn remove(l: *Ledger, id: u32) void {
        const i = l.index(id) orelse return;
        const e = l.entries[i];
        if (e.host) l.stats.host_bytes -= e.bytes else l.stats.resident_bytes -= e.bytes;
        l.stats.drops += 1;
        const last = l.len - 1;
        l.entries[i] = l.entries[last];
        l.len = last;
    }

    pub fn clear(l: *Ledger) void {
        l.len = 0;
        l.stats.resident_bytes = 0;
        l.stats.host_bytes = 0;
    }

    /// The caller's row for `id` (its states are held at host_kept[row(id)]).
    pub fn row(l: *const Ledger, id: u32) usize {
        return id % l.cap;
    }

    /// TF_FLASH_HOST_KEEP: a row for a new HOST entry (the write-through tier's wtKeep; a resident state never calls
    /// it). A full table gives up its least recently used ready host state (named by takeDropped, the caller frees it):
    /// the LRU among host states, as insertHost's own full-table rule; false: every row is resident or still being
    /// copied. At MAX_ROWS the byte budget binds first for every state above ~1,100 tokens a card.
    pub fn makeRow(l: *Ledger) bool {
        if (l.len < l.cap) return true;
        const victim = l.lruHost() orelse return false;
        l.dropAt(victim);
        return true;
    }

    /// Whether no entry's id falls on the caller's row `r`.
    pub fn rowFree(l: *const Ledger, r: usize) bool {
        for (l.entries[0..l.len]) |e| if (l.row(e.id) == r) return false;
        return true;
    }

    /// TF_FLASH_HOST_KEEP: the first id from `start` (wrapping) whose row neither an entry nor the caller (`held`:
    /// its rows in use, l.cap of them) holds, so a new state never displaces a kept one on its row (only LRU evicts a
    /// host state). Null: every row is taken (a full table). One pass over the entries, one over the rows.
    pub fn freshId(l: *const Ledger, start: u32, held: []const bool) ?u32 {
        std.debug.assert(held.len == l.cap);
        var taken: [MAX_ROWS]bool = undefined;
        @memcpy(taken[0..l.cap], held);
        for (l.entries[0..l.len]) |e| taken[l.row(e.id)] = true;
        var id = start;
        for (0..l.cap) |_| {
            if (!taken[l.row(id)]) return id;
            id +%= 1;
        }
        return null;
    }
};

/// The hash of a prompt prefix `ids[0..at]`: a host-tier state is found by the exact prefix it stands after, so a
/// hit cannot carry another prompt's rows. Streamed, so the marks of one prompt cost one pass over its ids.
pub fn prefixHash(ids: []const u32, at: u32) u64 {
    var h = std.hash.Wyhash.init(0);
    h.update(std.mem.sliceAsBytes(ids[0..@min(at, ids.len)]));
    h.update(std.mem.asBytes(&at)); // 0..n and n..0 do not collide
    return h.final();
}

test "host tier: budget refusal, LRU drops and byte accounting" {
    var l = Ledger.init(1000);
    try l.add(1, 0xaa, 100, 800);
    try l.add(2, 0xbb, 200, 400);
    try std.testing.expectEqual(@as(u64, 1200), l.stats.resident_bytes);
    try std.testing.expectEqual(Outcome.demoted, l.demote(1));
    try std.testing.expectEqual(@as(u64, 800), l.stats.host_bytes);
    try std.testing.expectEqual(@as(u64, 400), l.stats.resident_bytes);
    // 400 more does not fit beside 800: the older host entry is dropped
    try std.testing.expectEqual(Outcome.demoted_after_dropping, l.demote(2));
    try std.testing.expectEqual(@as(u64, 400), l.stats.host_bytes);
    try std.testing.expectEqual(@as(u64, 1), l.stats.host_evictions);
    try std.testing.expect(l.find(1) == null); // dropped from the ledger
    try std.testing.expect(l.findHost(0xbb) != null);
}

test "host tier: a drop names the state, so its pinned buffers are freed and the tier's bytes stay under the budget" {
    // Nov 25 soak: dropped host entries kept their pinned buffers (nothing freed them) until host RAM ran out
    var l = Ledger.init(1000);
    var held: u64 = 0; // what the caller's buffers hold
    for (1..9) |id| {
        try l.add(@intCast(id), id, 100, 300);
        const o = l.demote(@intCast(id));
        try std.testing.expect(o == .demoted or o == .demoted_after_dropping);
        held += 300;
        for (l.takeDropped()) |gone| {
            try std.testing.expect(l.find(gone) == null);
            held -= 300;
        }
        try std.testing.expect(held <= 1000);
        try std.testing.expectEqual(l.stats.host_bytes, held);
    }
    try std.testing.expectEqual(@as(usize, 0), l.takeDropped().len);
}

test "host tier: a state larger than the budget is refused, not demoted" {
    var l = Ledger.init(1000);
    try l.add(7, 1, 250000, 2 << 30);
    try std.testing.expectEqual(Outcome.refused_full, l.demote(7));
    try std.testing.expectEqual(@as(u64, 0), l.stats.host_bytes);
    try std.testing.expectEqual(@as(u64, 1), l.stats.refusals);
    try std.testing.expect(!l.find(7).?.host);
}

test "host tier: no --prompt-cache-host-gib leaves the tier off" {
    var l = Ledger.init(0);
    try l.add(3, 9, 64, 4096);
    try std.testing.expectEqual(Outcome.refused_off, l.demote(3));
    try std.testing.expectEqual(@as(u64, 0), l.stats.host_bytes);
    try std.testing.expect(!l.enabled());
}

test "host tier: promote returns the bytes to VRAM and keeps the entry found by prefix" {
    var l = Ledger.init(4096);
    try l.add(4, 0x1234, 128, 1024);
    try std.testing.expectEqual(Outcome.demoted, l.demote(4));
    try std.testing.expectEqual(Outcome.promoted, l.promote(4));
    try std.testing.expectEqual(@as(u64, 1024), l.stats.resident_bytes);
    try std.testing.expectEqual(@as(u64, 0), l.stats.host_bytes);
    try std.testing.expect(l.findHost(0x1234) == null); // no longer in the host tier
    l.remove(4);
    try std.testing.expectEqual(@as(u64, 0), l.stats.resident_bytes);
    try std.testing.expectEqual(@as(usize, 0), l.len);
}

test "host tier: LRU order is the order states were last touched" {
    var l = Ledger.init(4000);
    try l.add(10, 1, 100, 1000);
    try l.add(11, 2, 200, 1000);
    try l.add(12, 3, 300, 1000);
    _ = l.demote(10);
    _ = l.demote(11);
    _ = l.demote(12); // all three fit: 3000
    // touch 10 so 11 is the least recently used, then force one drop
    _ = l.promote(10);
    _ = l.demote(10);
    try l.add(13, 4, 400, 1500);
    try std.testing.expectEqual(Outcome.demoted_after_dropping, l.demote(13));
    try std.testing.expect(l.find(11) == null); // dropped: least recently used
    try std.testing.expect(l.findHost(2) == null);
    try std.testing.expect(l.findHost(1) != null);
    try std.testing.expect(l.findHost(3) != null);
    try std.testing.expect(l.findHost(4) != null);
    try std.testing.expectEqual(@as(u64, 3500), l.stats.host_bytes);
}

test "host tier: table full is refused without touching the bytes" {
    var l = Ledger.init(1 << 40);
    var i: u32 = 0;
    while (i < MAX_ENTRIES) : (i += 1) try l.add(i, i, i, 64);
    try std.testing.expectError(error.TableFull, l.add(99, 99, 99, 64));
    try std.testing.expectError(error.Duplicate, l.add(0, 0, 0, 64));
}

/// A mocked save/restore state machine over the ledger: `vram` is a slot's copy, `host` the tier's. The bytes are
/// copied, not allocated, so the test checks the tier returns the same state it took and that a restore of a
/// host-tier state is only served once it is promoted.
const Mock = struct {
    vram: [4096]u8 = @splat(0),
    host: [4096]u8 = @splat(0),
    resident: bool = false,
    demotions: usize = 0,
    promotions: usize = 0,

    fn fill(m: *Mock) void {
        for (&m.vram, 0..) |*b, i| b.* = @truncate(i *% 37 + 11);
        m.resident = true;
    }

    fn demote(m: *Mock, l: *Ledger, id: u32) bool {
        switch (l.demote(id)) {
            .demoted, .demoted_after_dropping => {},
            else => return false,
        }
        @memcpy(m.host[0..], m.vram[0..]); // D2H through the pinned staging buffer, per layer
        @memset(m.vram[0..], 0);
        m.resident = false;
        m.demotions += 1;
        return true;
    }

    fn promote(m: *Mock, l: *Ledger, id: u32) bool {
        if (l.promote(id) != .promoted) return false;
        @memcpy(m.vram[0..], m.host[0..]); // H2D through the pinned staging buffer, per layer
        @memset(m.host[0..], 0);
        m.resident = true;
        m.promotions += 1;
        return true;
    }
};

test "host tier: a demoted state restores the same bytes after promotion" {
    var l = Ledger.init(8192);
    var m: Mock = .{};
    m.fill();
    const before = m.vram;
    try l.add(1, prefixHash(&[_]u32{ 1, 2, 3, 4 }, 4), 4, 4096);
    try std.testing.expect(m.demote(&l, 1));
    try std.testing.expect(!m.resident);
    try std.testing.expectEqualSlices(u8, &before, &m.host);
    try std.testing.expect(m.promote(&l, 1));
    try std.testing.expect(m.resident);
    try std.testing.expectEqualSlices(u8, &before, &m.vram);
    try std.testing.expectEqual(@as(usize, 1), m.demotions);
    try std.testing.expectEqual(@as(usize, 1), m.promotions);
    try std.testing.expectEqual(@as(u64, 4096), l.stats.resident_bytes);
}

test "host tier: prefix hashes separate depths and prompts" {
    const a = [_]u32{ 5, 6, 7, 8, 9 };
    try std.testing.expect(prefixHash(&a, 4) != prefixHash(&a, 5));
    try std.testing.expect(prefixHash(&a, 3) == prefixHash(&a, 3));
    const b = [_]u32{ 5, 6, 7, 0, 9 };
    try std.testing.expect(prefixHash(&a, 4) != prefixHash(&b, 4));
}

test "direct host: TF_FLASH_SNAP_DIRECT_HOST parses off / 1 / all and refuses anything else" {
    try std.testing.expectEqual(Direct.off, try parseDirect(null));
    try std.testing.expectEqual(Direct.off, try parseDirect(""));
    try std.testing.expectEqual(Direct.off, try parseDirect("0"));
    try std.testing.expectEqual(Direct.over, try parseDirect("1"));
    try std.testing.expectEqual(Direct.all, try parseDirect("all"));
    for ([_][]const u8{ "2", "on", "ALL", "true", " 1" }) |bad| try std.testing.expectError(error.BadDirect, parseDirect(bad));
}

test "direct host: the device-or-host decision is the state's size against the device tier, the store charged accordingly" {
    const mib: u64 = 1 << 20;
    const dev = 512 * mib; // --prompt-cache-gib 0.5
    // the Nov 26 window's states (a card's bytes, the fullest card): 30,784 tokens 275 MiB, 126,336 tokens 1,045 MiB
    try std.testing.expect(!goesDirect(.over, dev, 275 * mib));
    try std.testing.expect(goesDirect(.over, dev, 1045 * mib));
    try std.testing.expect(!goesDirect(.over, dev, dev)); // exactly the budget still fits the device tier
    try std.testing.expect(goesDirect(.all, dev, 275 * mib));
    try std.testing.expect(goesDirect(.all, 0, 1));
    try std.testing.expect(!goesDirect(.off, dev, 1045 * mib));
    try std.testing.expect(goesDirect(.over, 0, 1)); // no device tier: every state goes to host
    try std.testing.expectEqual(@as(u64, 275 * mib), storeCharge(.over, dev, 275 * mib));
    try std.testing.expectEqual(HOST_CHARGE, storeCharge(.over, dev, 1045 * mib));
    try std.testing.expectEqual(HOST_CHARGE, storeCharge(.all, dev, 275 * mib));
    try std.testing.expectEqual(@as(u64, 1045 * mib), storeCharge(.off, dev, 1045 * mib)); // off: refused past the budget, as before
    try std.testing.expect(HOST_CHARGE > 0 and HOST_CHARGE <= 64 * mib);
}

test "direct host: a stored state is host bytes only; room comes from the least recently used host state, named for freeing" {
    var l = Ledger.init(10_000);
    try std.testing.expectEqual(Outcome.demoted, l.addHost(1, 0x11, 126_336, 4000));
    try std.testing.expectEqual(Outcome.demoted, l.addHost(2, 0x22, 30_784, 4000));
    try std.testing.expectEqual(@as(u64, 8000), l.stats.host_bytes);
    try std.testing.expectEqual(@as(u64, 0), l.stats.resident_bytes);
    try std.testing.expectEqual(@as(usize, 0), l.takeDropped().len);
    try std.testing.expectEqual(Outcome.demoted_after_dropping, l.addHost(3, 0x33, 241_000, 3000));
    const gone = l.takeDropped();
    try std.testing.expectEqual(@as(usize, 1), gone.len);
    try std.testing.expectEqual(@as(u32, 1), gone[0]); // the oldest
    try std.testing.expect(l.find(1) == null);
    try std.testing.expectEqual(@as(u64, 7000), l.stats.host_bytes);
    try std.testing.expectEqual(@as(u64, 3), l.stats.stored);
    try std.testing.expectEqual(@as(u64, 0), l.stats.demotions); // stored, not demoted
    try std.testing.expect(l.findHost(0x33).?.host);
    try std.testing.expectEqual(@as(u32, 241_000), l.findHost(0x33).?.at);
}

test "direct host: refusals reserve nothing (tier off, larger than the budget, a duplicate id)" {
    var off = Ledger.init(0);
    try std.testing.expectEqual(Outcome.refused_off, off.addHost(1, 1, 64, 100));
    try std.testing.expectEqual(@as(usize, 0), off.len);
    var l = Ledger.init(1000);
    try std.testing.expectEqual(Outcome.refused_full, l.addHost(2, 2, 64, 1001));
    try std.testing.expectEqual(@as(usize, 0), l.len);
    try std.testing.expectEqual(Outcome.demoted, l.addHost(3, 3, 64, 600));
    try std.testing.expectEqual(Outcome.refused_duplicate, l.addHost(3, 4, 128, 100));
    try std.testing.expectEqual(@as(u64, 600), l.stats.host_bytes);
    try std.testing.expectEqual(@as(usize, 1), l.len);
    try std.testing.expectEqual(@as(u64, 2), l.stats.refusals);
    try std.testing.expectEqual(@as(u64, 1), off.stats.refusals);
    try std.testing.expectEqual(@as(usize, 0), l.takeDropped().len);
}

test "direct host: a full table gives the oldest host state's row; a table of resident states refuses" {
    var l = Ledger.init(1 << 40);
    var i: u32 = 0;
    while (i < MAX_ENTRIES) : (i += 1) try l.add(i, i, 64, 64);
    try std.testing.expectEqual(Outcome.refused_full, l.addHost(100, 100, 64, 64));
    try std.testing.expectEqual(@as(usize, MAX_ENTRIES), l.len);
    // one of them demoted: it is the row a new host state takes
    try std.testing.expectEqual(Outcome.demoted, l.demote(5));
    try std.testing.expectEqual(Outcome.demoted_after_dropping, l.addHost(101, 101, 64, 64));
    const gone = l.takeDropped();
    try std.testing.expectEqual(@as(usize, 1), gone.len);
    try std.testing.expectEqual(@as(u32, 5), gone[0]);
    try std.testing.expectEqual(@as(usize, MAX_ENTRIES), l.len);
    try std.testing.expectEqual(@as(u64, 64), l.stats.host_bytes);
}

test "direct host: unstore after failed copies returns the bytes and the count" {
    var l = Ledger.init(1000);
    try std.testing.expectEqual(Outcome.demoted, l.addHost(7, 7, 64, 500));
    l.unstore(7);
    try std.testing.expectEqual(@as(u64, 0), l.stats.host_bytes);
    try std.testing.expectEqual(@as(u64, 0), l.stats.stored);
    try std.testing.expectEqual(@as(usize, 0), l.len);
    l.unstore(7); // gone: nothing
    try l.add(8, 8, 64, 100);
    l.unstore(8); // resident: not a stored state, left alone
    try std.testing.expectEqual(@as(u64, 100), l.stats.resident_bytes);
}

test "direct host: a restore leaves the state in the tier as the most recently used" {
    var l = Ledger.init(3000);
    try std.testing.expectEqual(Outcome.demoted, l.addHost(1, 0xa, 64, 1000));
    try std.testing.expectEqual(Outcome.demoted, l.addHost(2, 0xb, 64, 1000));
    l.served(1); // served a restore: 2 is now the oldest
    try std.testing.expectEqual(@as(u64, 1), l.stats.restores);
    try std.testing.expectEqual(Outcome.demoted_after_dropping, l.addHost(3, 0xc, 64, 1500));
    const gone = l.takeDropped();
    try std.testing.expectEqual(@as(usize, 1), gone.len);
    try std.testing.expectEqual(@as(u32, 2), gone[0]);
    try std.testing.expect(l.findHost(0xa) != null);
    try std.testing.expectEqual(@as(u64, 2500), l.stats.host_bytes);
}

test "direct host: the deepest matching prefix, never a state at the prompt's end, never a resident one" {
    var ids: [400]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i * 7 + 3);
    var l = Ledger.init(1 << 30);
    try std.testing.expectEqual(Outcome.demoted, l.addHost(1, prefixHash(&ids, 64), 64, 10));
    try std.testing.expectEqual(Outcome.demoted, l.addHost(2, prefixHash(&ids, 128), 128, 10));
    try std.testing.expectEqual(Outcome.demoted, l.addHost(3, prefixHash(&ids, 192), 192, 10));
    try l.add(4, prefixHash(&ids, 320), 320, 10); // resident: the store serves it, not the host tier
    try std.testing.expectEqual(@as(u32, 192), l.deepestHost(&ids).?.at);
    try std.testing.expectEqual(@as(u32, 3), l.deepestHost(&ids).?.id);
    try std.testing.expectEqual(@as(u32, 128), l.deepestHost(ids[0..192]).?.at); // 192 would leave no row to prefill
    var other = ids;
    other[150] +%= 1; // the prompts part between 128 and 192
    try std.testing.expectEqual(@as(u32, 128), l.deepestHost(&other).?.at);
    other[10] +%= 1;
    try std.testing.expect(l.deepestHost(&other) == null);
    try std.testing.expect(l.deepestHost(ids[0..64]) == null);
}

/// A slot's pages and the host tier's buffers for the direct path: a store copies the slot's pages to the host
/// (the slot is untouched), a restore copies them back (the host copy is untouched).
const DirectMock = struct {
    slot: [4096]u8 = @splat(0),
    host: [4]?[4096]u8 = @splat(null),
    held: u64 = 0,

    fn store(m: *DirectMock, l: *Ledger, id: u32, key: u64, at: u32) bool {
        switch (l.addHost(id, key, at, 4096)) {
            .demoted, .demoted_after_dropping => {},
            else => return false,
        }
        for (l.takeDropped()) |gone| m.free(gone);
        m.host[id % 4] = m.slot; // D2H from the slot's pages, layer by layer, into pinned host
        m.held += 4096;
        return true;
    }

    fn restore(m: *DirectMock, l: *Ledger, ids: []const u32) ?u32 {
        const e = l.deepestHost(ids) orelse return null;
        m.slot = m.host[e.id % 4] orelse return null; // H2D straight into the slot's pages
        l.served(e.id);
        return e.at;
    }

    fn free(m: *DirectMock, id: u32) void {
        if (m.host[id % 4] != null) {
            m.host[id % 4] = null;
            m.held -= 4096;
        }
    }
};

test "direct host: a state stored straight to host restores the same bytes, every time, and its host copy stays" {
    var ids: [300]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i);
    var l = Ledger.init(3 * 4096);
    var m: DirectMock = .{};
    for (&m.slot, 0..) |*b, i| b.* = @truncate(i *% 37 + 11);
    const kept = m.slot;
    try std.testing.expect(m.store(&l, 1, prefixHash(&ids, 256), 256));
    try std.testing.expectEqualSlices(u8, &kept, &m.slot); // the store leaves the slot as it was
    for (0..3) |_| {
        @memset(&m.slot, 0xee); // another stream used the slot
        try std.testing.expectEqual(@as(?u32, 256), m.restore(&l, &ids));
        try std.testing.expectEqualSlices(u8, &kept, &m.slot);
        try std.testing.expectEqualSlices(u8, &kept, &m.host[1].?);
    }
    try std.testing.expectEqual(@as(u64, 3), l.stats.restores);
    try std.testing.expectEqual(@as(u64, 1), l.stats.stored);
    try std.testing.expectEqual(@as(u64, 0), l.stats.resident_bytes);
    try std.testing.expectEqual(@as(u64, 4096), l.stats.host_bytes);
}

test "direct host: stored and demoted states share the budget; every byte the ledger forgets is freed" {
    // random stores, demotions, restores and removals over a shadow of the caller's pinned buffers: the ledger's
    // host bytes always equal what the caller still holds, never past the budget, and drops are always named
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const r = prng.random();
    const budget: u64 = 10_000;
    var l = Ledger.init(budget);
    var held: [256]u64 = @splat(0); // a host state's bytes the caller holds, by id (0: none)
    var resident: [256]bool = @splat(false);
    var next: u32 = 0;
    for (0..4000) |_| {
        const op = r.uintLessThan(u8, 5);
        switch (op) {
            0 => { // a new state straight to host
                if (next == held.len) break;
                const id = next;
                next += 1;
                const bytes = 500 + r.uintLessThan(u64, 4000);
                const o = l.addHost(id, id, 64, bytes);
                for (l.takeDropped()) |gone| held[gone] = 0;
                if (o == .demoted or o == .demoted_after_dropping) held[id] = bytes;
            },
            1 => { // a device state, later demoted
                if (next == held.len) break;
                const id = next;
                next += 1;
                const bytes = 500 + r.uintLessThan(u64, 4000);
                l.add(id, id, 64, bytes) catch continue;
                resident[id] = true;
                const o = l.demote(id);
                for (l.takeDropped()) |gone| held[gone] = 0;
                if (o == .demoted or o == .demoted_after_dropping) {
                    held[id] = bytes;
                } else l.remove(id);
                resident[id] = false;
            },
            2 => if (next > 0) l.served(r.uintLessThan(u32, next)), // a restore
            3 => if (next > 0) { // a failed restore: the state is freed
                const id = r.uintLessThan(u32, next);
                if (held[id] > 0) {
                    l.remove(id);
                    held[id] = 0;
                }
            },
            else => if (next > 0) { // a failed store's copies
                const id = r.uintLessThan(u32, next);
                if (held[id] > 0 and l.find(id) != null) {
                    l.unstore(id);
                    held[id] = 0;
                }
            },
        }
        var sum: u64 = 0;
        for (held) |b| sum += b;
        try std.testing.expectEqual(sum, l.stats.host_bytes);
        try std.testing.expect(sum <= budget);
        for (held, 0..) |b, id| if (b > 0) try std.testing.expect(l.find(@intCast(id)).?.host);
    }
    for (held, 0..) |b, id| if (b > 0) l.remove(@intCast(id));
    try std.testing.expectEqual(@as(u64, 0), l.stats.host_bytes);
    try std.testing.expectEqual(@as(usize, 0), l.len);
}

test "write-through ledger: a pending state is never found, restored or dropped until its copies land" {
    var ids: [300]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i);
    var l = Ledger.init(1 << 40);
    try std.testing.expectEqual(Outcome.demoted, l.addPending(1, prefixHash(&ids, 128), 128, 1 << 30));
    try std.testing.expect(l.findHost(prefixHash(&ids, 128)) == null);
    try std.testing.expect(l.findKey(prefixHash(&ids, 128)) != null); // a pass does not keep it twice
    try std.testing.expect(l.deepestHost(&ids) == null);
    try std.testing.expect(l.dropOldest() == null); // its slabs are being written: not a victim
    l.setReady(1);
    try std.testing.expectEqual(@as(u32, 128), l.deepestHost(&ids).?.at);
    try std.testing.expect(l.dropOldestBut(1) == null); // the state a pass shares from is never the victim
    try std.testing.expectEqual(@as(?u32, 1), l.dropOldest());
    try std.testing.expectEqual(@as(usize, 1), l.takeDropped().len);
    try std.testing.expectEqual(@as(u64, 0), l.stats.host_bytes);
}

test "write-through ledger: no byte budget (the arena is the room), the table's rows still bounded" {
    var l = Ledger.init(1000);
    // shared slabs make each state's bytes an over-count: the ledger takes them past the byte budget
    try std.testing.expectEqual(Outcome.demoted, l.addPending(1, 1, 64, 4000));
    try std.testing.expectEqual(Outcome.demoted, l.addPending(2, 2, 64, 4000));
    try std.testing.expectEqual(@as(u64, 8000), l.stats.host_bytes);
    try std.testing.expectEqual(Outcome.refused_duplicate, l.addPending(2, 3, 64, 1));
    var off = Ledger.init(0);
    try std.testing.expectEqual(Outcome.refused_off, off.addPending(1, 1, 64, 1));
    var full = Ledger.init(1 << 40);
    var i: u32 = 0;
    while (i < MAX_ENTRIES) : (i += 1) _ = full.addPending(i, i, 64, 1);
    try std.testing.expectEqual(Outcome.refused_full, full.addPending(100, 100, 64, 1)); // every row pending
    full.setReady(7);
    try std.testing.expectEqual(Outcome.demoted_after_dropping, full.addPending(100, 100, 64, 1));
    try std.testing.expectEqual(@as(u32, 7), full.takeDropped()[0]);
}

test "write-through ledger: a resident state moved to the tier is pending, then a host state like any other" {
    var l = Ledger.init(1 << 40);
    try l.add(5, 0x55, 30_784, 1000);
    try std.testing.expectEqual(Outcome.demoted, l.movePending(5, 1 << 20));
    try std.testing.expectEqual(@as(u64, 0), l.stats.resident_bytes);
    try std.testing.expectEqual(@as(u64, 1 << 20), l.stats.host_bytes);
    try std.testing.expect(l.findHost(0x55) == null);
    l.setReady(5);
    try std.testing.expect(l.findHost(0x55) != null);
    try std.testing.expectEqual(Outcome.already_host, l.movePending(5, 1));
}

/// TF_FLASH_HOST_KEEP over the legacy tier (no write-through): demoted states are pinned host buffers the caller holds
/// by row (host_kept[l.row(id)], as xpu_flash_lanes.zig does); a restore copies them H2D into the slot and the host
/// copy stays (served), so only LRU eviction under the budget frees one. `rows` shadows the caller's buffers: each row
/// holds the id it was filled for and that state's bytes, and a free is checked against the ledger (never a row the
/// ledger still names, never twice). The policy it mirrors (xpu_flash_lanes.zig newId / keptAlready / hostKeepRestore):
/// a resident state takes a free row or none (it never evicts a host state for a row); a host insert (write-through)
/// at a full table takes the LRU host row; an evicted state whose prefix is held is not kept twice; a restore that
/// fails before its copies keeps the state, one whose copies failed frees it.
const KeepMock = struct {
    rows: [MAX_ROWS]?struct { id: u32, data: [64]u8 } = @splat(null),
    next: u32 = 0,
    frees: usize = 0,
    dedups: usize = 0,

    fn ledger(budget: u64) Ledger {
        var l = Ledger.init(budget);
        l.cap = MAX_ROWS; // what TF_FLASH_HOST_KEEP=1 sets
        return l;
    }

    fn held(m: *const KeepMock, l: *const Ledger) [MAX_ROWS]bool {
        var h: [MAX_ROWS]bool = @splat(false);
        for (m.rows[0..l.cap], h[0..l.cap]) |r, *x| x.* = r != null;
        return h;
    }

    /// A new device state (keepSave under the switch): a fresh id on a free row and its ledger entry; no free row
    /// (a full table): refused (the state stays VRAM-only), nothing evicted.
    fn save(m: *KeepMock, l: *Ledger, ids: []const u32, at: u32, bytes: u64) !u32 {
        const h = m.held(l);
        const id = l.freshId(m.next, h[0..l.cap]) orelse return error.TableFull;
        m.next = id +% 1;
        try l.add(id, prefixHash(ids, at), at, bytes);
        return id;
    }

    /// A new state straight to the host tier (wtKeep under the switch): a full table gives up its LRU host row.
    fn store(m: *KeepMock, l: *Ledger, ids: []const u32, at: u32, bytes: u64) !?u32 {
        if (l.findKey(prefixHash(ids, at))) |e| { // kept already: touched (wtKeep)
            l.touch(e.id);
            return null;
        }
        if (l.makeRow()) try m.freeDropped(l);
        const h = m.held(l);
        const id = l.freshId(m.next, h[0..l.cap]) orelse return null;
        m.next = id +% 1;
        switch (l.addHost(id, prefixHash(ids, at), at, bytes)) {
            .demoted, .demoted_after_dropping => {},
            else => return null,
        }
        try m.freeDropped(l);
        try m.fill(l, id);
        return id;
    }

    fn fill(m: *KeepMock, l: *const Ledger, id: u32) !void {
        const at = l.find(id).?.at;
        const row = l.row(id);
        try std.testing.expect(m.rows[row] == null); // a fresh id never lands on a held row
        var data: [64]u8 = undefined;
        for (&data, 0..) |*b, i| b.* = @truncate(i *% 31 +% at +% id *% 7);
        m.rows[row] = .{ .id = id, .data = data };
    }

    /// The store evicted it: demoted to the host tier (its bytes are the state's: a pattern of its id and depth),
    /// unless the tier holds its prefix already (keptAlready: that copy touched, this one out of the ledger).
    fn demote(m: *KeepMock, l: *Ledger, id: u32) !bool {
        const key = l.find(id).?.key;
        if (l.findKey(key)) |e| if (e.id != id) {
            l.touch(e.id);
            l.remove(id);
            m.dedups += 1;
            return false;
        };
        const o = l.demote(id);
        try m.freeDropped(l);
        switch (o) {
            .demoted, .demoted_after_dropping => {},
            else => {
                l.remove(id);
                return false;
            },
        }
        try m.fill(l, id);
        return true;
    }

    /// The deepest host state, copied into `slot` with the host copy kept (hostKeepRestore).
    fn restore(m: *KeepMock, l: *Ledger, ids: []const u32, slot: *[64]u8) ?Entry {
        const e = l.deepestHost(ids) orelse return null;
        const r = m.rows[l.row(e.id)] orelse return null;
        if (r.id != e.id) return null;
        slot.* = r.data;
        l.served(e.id);
        return e;
    }

    /// hostKeepRestore's failure: before its copies (the slot or its pages: the state is kept, untouched) or in them
    /// (the state is freed: ledger, row, buffers).
    fn restoreFails(m: *KeepMock, l: *Ledger, ids: []const u32, in_copies: bool) ?Entry {
        const e = l.deepestHost(ids) orelse return null;
        if (in_copies) {
            l.remove(e.id);
            m.rows[l.row(e.id)] = null;
            m.frees += 1;
        }
        return e;
    }

    fn freeDropped(m: *KeepMock, l: *Ledger) !void {
        for (l.takeDropped()) |gone| {
            try std.testing.expect(l.find(gone) == null); // the ledger forgot it first
            const row = l.row(gone);
            const r = m.rows[row] orelse return error.DoubleFree;
            try std.testing.expectEqual(gone, r.id);
            m.rows[row] = null;
            m.frees += 1;
        }
    }

    /// Every held row is a host entry of the ledger under the same id, and every host entry is held.
    fn consistent(m: *const KeepMock, l: *const Ledger) !void {
        for (m.rows) |r| if (r) |x| try std.testing.expect(l.find(x.id).?.host);
        for (l.entries[0..l.len]) |e| if (e.host) {
            const r = m.rows[l.row(e.id)] orelse return error.HostEntryNotHeld;
            try std.testing.expectEqual(e.id, r.id);
        };
    }
};

fn conversation(comptime n: usize) [n]u32 {
    var ids: [n]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i *% 2654435761 % 151_000);
    return ids;
}

test "host keep: the same state restored again and again gives the same bytes and stays in the tier" {
    const ids = conversation(4000);
    var l = KeepMock.ledger(1 << 20);
    var m: KeepMock = .{};
    const id = try m.save(&l, &ids, 3000, 1000);
    try std.testing.expect(try m.demote(&l, id));
    const kept = m.rows[l.row(id)].?.data;
    var slot: [64]u8 = undefined;
    for (1..6) |n| {
        @memset(&slot, 0xee); // another stream used the slot
        const e = m.restore(&l, &ids, &slot).?;
        try std.testing.expectEqual(@as(u32, 3000), e.at);
        try std.testing.expectEqualSlices(u8, &kept, &slot);
        try std.testing.expectEqual(@as(u64, n), l.stats.restores);
        try std.testing.expectEqual(@as(u64, 1000), l.stats.host_bytes); // nothing promoted, nothing freed
        try std.testing.expectEqual(@as(u64, 0), l.stats.resident_bytes);
        try std.testing.expectEqual(@as(u64, 0), l.stats.promotions);
        try m.consistent(&l);
    }
    try std.testing.expectEqual(@as(usize, 0), m.frees);
}

test "host keep: two continuations of one state both restore it (a branching session)" {
    // turn 3 sent twice with different follow-ups: both prompts extend turn 2's, so both find the state at its end
    const base = conversation(3000);
    var a: [3600]u32 = undefined;
    var b: [3500]u32 = undefined;
    @memcpy(a[0..3000], &base);
    @memcpy(b[0..3000], &base);
    for (a[3000..], 0..) |*x, i| x.* = @intCast(500_000 + i);
    for (b[3000..], 0..) |*x, i| x.* = @intCast(700_000 + i);
    var l = KeepMock.ledger(1 << 20);
    var m: KeepMock = .{};
    const t2 = try m.save(&l, &base, 2990, 900); // turn 2's state, just short of its prompt's end
    try std.testing.expect(try m.demote(&l, t2));
    const kept = m.rows[l.row(t2)].?.data;
    var slot: [64]u8 = undefined;
    const ea = m.restore(&l, &a, &slot).?;
    try std.testing.expectEqual(t2, ea.id);
    try std.testing.expectEqualSlices(u8, &kept, &slot);
    // branch a's own states (past the fork) are kept and demoted beside it
    const a3 = try m.save(&l, &a, 3590, 1000);
    try std.testing.expect(try m.demote(&l, a3));
    @memset(&slot, 0);
    const eb = m.restore(&l, &b, &slot).?; // branch b: a's deeper state is not its prefix
    try std.testing.expectEqual(t2, eb.id);
    try std.testing.expectEqual(@as(u32, 2990), eb.at);
    try std.testing.expectEqualSlices(u8, &kept, &slot);
    try std.testing.expectEqual(a3, m.restore(&l, &a, &slot).?.id); // a resumed again: its own deeper state
    try std.testing.expectEqual(@as(u64, 3), l.stats.restores);
    try m.consistent(&l);
}

test "host keep: LRU eviction under a small budget, restores counting as use" {
    var ids: [8][2000]u32 = undefined;
    for (&ids, 0..) |*p, s| for (p, 0..) |*x, i| {
        x.* = @intCast(s * 100_000 + i);
    };
    var l = KeepMock.ledger(3000); // three 1000-byte states
    var m: KeepMock = .{};
    var id: [8]u32 = undefined;
    for (0..3) |s| {
        id[s] = try m.save(&l, &ids[s], 1500, 1000);
        try std.testing.expect(try m.demote(&l, id[s]));
    }
    var slot: [64]u8 = undefined;
    _ = m.restore(&l, &ids[0], &slot).?; // 0 used: 1 is now the least recently used
    id[3] = try m.save(&l, &ids[3], 1500, 1000);
    try std.testing.expect(try m.demote(&l, id[3]));
    try std.testing.expect(l.find(id[1]) == null);
    try std.testing.expect(m.restore(&l, &ids[1], &slot) == null);
    _ = m.restore(&l, &ids[2], &slot).?; // order now 0, 3, 2: 0 goes next
    id[4] = try m.save(&l, &ids[4], 1500, 1000);
    try std.testing.expect(try m.demote(&l, id[4]));
    try std.testing.expect(l.find(id[0]) == null);
    for ([_]usize{ 2, 3, 4 }) |s| try std.testing.expect(m.restore(&l, &ids[s], &slot) != null);
    try std.testing.expectEqual(@as(usize, 2), m.frees);
    try std.testing.expectEqual(@as(u64, 3000), l.stats.host_bytes);
    try m.consistent(&l);
}

test "host keep: the deepest match first, with kept shallower copies still in the tier" {
    // an agent session: each turn's state kept and demoted; every turn after restores the previous turn's state, the
    // shallower ones stay (kept) and are never chosen over a deeper match
    const ids = conversation(6 * 1000 + 100);
    var l = KeepMock.ledger(1 << 30);
    var m: KeepMock = .{};
    var slot: [64]u8 = undefined;
    for (1..7) |t| {
        const len: u32 = @intCast(t * 1000 + 100);
        if (t > 1) {
            const e = m.restore(&l, ids[0..len], &slot).?;
            try std.testing.expectEqual(@as(u32, @intCast((t - 1) * 1000)), e.at); // the previous turn's, not an older one
        }
        const id = try m.save(&l, ids[0..len], @intCast(t * 1000), 100 * t);
        try std.testing.expect(try m.demote(&l, id));
    }
    try std.testing.expectEqual(@as(usize, 6), l.len); // all six kept
    try std.testing.expectEqual(@as(u32, 6000), l.deepestHost(&ids).?.at);
    try std.testing.expectEqual(@as(u32, 3000), l.deepestHost(ids[0..3500]).?.at);
    try std.testing.expectEqual(@as(u32, 2000), l.deepestHost(ids[0..3000]).?.at); // never a state at the prompt's end
    var other = ids;
    other[2500] +%= 1; // a prompt that parts from the session between 2000 and 3000
    try std.testing.expectEqual(@as(u32, 2000), l.deepestHost(&other).?.at);
    // the shallowest-first walk (TF_FLASH_HOST_SHALLOW, hostTake's) and deepestHost agree on which states match
    var n: usize = 0;
    for (l.entries[0..l.len]) |e| {
        if (e.at < other.len and l.findHost(prefixHash(&other, e.at)) != null) n += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), n);
    try m.consistent(&l);
}

test "host keep: 200 states all stay under the switch's rows; the budget's LRU is what evicts" {
    var ids: [200][100]u32 = undefined;
    for (&ids, 0..) |*p, s| for (p, 0..) |*x, i| {
        x.* = @intCast(s * 1000 + i);
    };
    // the switch's table (MAX_ROWS): more states than the old 64 rows, all demoted and kept, none freed
    var l = KeepMock.ledger(1 << 40);
    var m: KeepMock = .{};
    var all: [200]u32 = undefined;
    for (0..200) |s| {
        all[s] = try m.save(&l, &ids[s], 50, 10);
        try std.testing.expect(try m.demote(&l, all[s]));
        try m.consistent(&l);
    }
    try std.testing.expectEqual(@as(usize, 200), l.len);
    try std.testing.expectEqual(@as(usize, 0), m.frees);
    // a budget of 100 such states: the byte budget's LRU evicts the oldest, in order, and nothing else does
    var b = KeepMock.ledger(1000);
    var mb: KeepMock = .{};
    for (0..200) |s| {
        all[s] = try mb.save(&b, &ids[s], 50, 10);
        try std.testing.expect(try mb.demote(&b, all[s]));
        try mb.consistent(&b);
    }
    try std.testing.expectEqual(@as(usize, 100), b.len);
    try std.testing.expectEqual(@as(usize, 100), mb.frees);
    for (0..100) |s| try std.testing.expect(b.find(all[s]) == null);
    for (100..200) |s| try std.testing.expect(b.find(all[s]).?.host);
}

test "host keep: a resident state never evicts a host state for a row; a host insert takes the LRU host row" {
    var ids: [70][100]u32 = undefined;
    for (&ids, 0..) |*p, s| for (p, 0..) |*x, i| {
        x.* = @intCast(s * 1000 + i);
    };
    // the default table (64 rows) under the policy: 64 host states fill it
    var l = Ledger.init(1 << 40);
    var m: KeepMock = .{};
    var all: [70]u32 = undefined;
    for (0..MAX_ENTRIES) |s| {
        all[s] = try m.save(&l, &ids[s], 50, 10);
        try std.testing.expect(try m.demote(&l, all[s]));
    }
    try std.testing.expectError(error.TableFull, m.save(&l, &ids[64], 50, 10)); // refused: VRAM-only
    try std.testing.expectEqual(@as(usize, 0), m.frees);
    for (0..MAX_ENTRIES) |s| try std.testing.expect(l.find(all[s]).?.host);
    // a write-through state at the full table: the LRU host state's row (state 0's)
    const w = (try m.store(&l, &ids[65], 50, 10)).?;
    try std.testing.expectEqual(@as(usize, 1), m.frees);
    try std.testing.expect(l.find(all[0]) == null);
    try std.testing.expect(l.find(w).?.host);
    try m.consistent(&l);
    // a table of resident states (none may be dropped): no row anywhere
    var r = Ledger.init(1 << 40);
    var i: u32 = 0;
    while (i < MAX_ENTRIES) : (i += 1) try r.add(i, i, 64, 64);
    try std.testing.expect(!r.makeRow());
    var none: [MAX_ENTRIES]bool = @splat(false);
    try std.testing.expect(r.freshId(0, &none) == null);
    none[3] = true;
    var e = Ledger.init(1 << 40);
    try e.add(4, 4, 64, 64);
    try std.testing.expectEqual(@as(?u32, 5), e.freshId(3, &none)); // row 3 held by the caller, row 4 by an entry
    try std.testing.expectEqual(@as(?u32, 64 + 2), e.freshId(64 + 2, &none));
    // ids wrap at 2^32 (a multiple of the rows): rows 62 and 63 held, the next free row is 0's id 0
    none[62] = true;
    none[63] = true;
    try std.testing.expectEqual(@as(?u32, 0), e.freshId(std.math.maxInt(u32) - 1, &none));
    // the switch's rows: the same rules over MAX_ROWS
    var k = KeepMock.ledger(1 << 40);
    var wide: [MAX_ROWS]bool = @splat(false);
    wide[MAX_ROWS - 1] = true;
    try k.add(0, 0, 64, 64);
    try std.testing.expectEqual(@as(?u32, 1), k.freshId(std.math.maxInt(u32), &wide)); // rows 1023 and 0 taken
    try std.testing.expectEqual(@as(usize, 5), k.row(MAX_ROWS + 5));
}

test "host keep: an evicted state whose prefix the tier holds is not kept twice" {
    const ids = conversation(2000);
    var l = KeepMock.ledger(1 << 20);
    var m: KeepMock = .{};
    const a = try m.save(&l, &ids, 1500, 1000);
    try std.testing.expect(try m.demote(&l, a));
    var slot: [64]u8 = undefined;
    _ = m.restore(&l, &ids, &slot).?;
    const b = try m.save(&l, &ids, 1500, 1000); // the same prefix kept again on the device by a later pass
    const used = l.find(a).?.used;
    try std.testing.expect(!try m.demote(&l, b)); // its eviction: the held copy stays, this one goes
    try std.testing.expectEqual(@as(usize, 1), m.dedups);
    try std.testing.expect(l.find(b) == null);
    try std.testing.expect(l.find(a).?.used > used); // the held copy is the most recently used
    try std.testing.expectEqual(@as(u64, 1000), l.stats.host_bytes);
    try std.testing.expectEqual(@as(u64, 0), l.stats.resident_bytes);
    try m.consistent(&l);
}

test "host keep: random saves, demotions, restores, failed restores: no double free, no dangling row, bytes exact" {
    var prng = std.Random.DefaultPrng.init(0xbeef);
    const r = prng.random();
    var l = KeepMock.ledger(20_000);
    var m: KeepMock = .{};
    var ids: [64][300]u32 = undefined;
    for (&ids, 0..) |*p, s| for (p, 0..) |*x, i| {
        x.* = @intCast(s * 1000 + i);
    };
    var live: [64]?u32 = @splat(null); // a resident state per prompt, not yet demoted
    var slot: [64]u8 = undefined;
    for (0..5000) |_| {
        const s = r.uintLessThan(usize, 64);
        switch (r.uintLessThan(u8, 6)) {
            0 => if (live[s] == null) {
                live[s] = m.save(&l, &ids[s], @intCast(50 + r.uintLessThan(u32, 200)), 500 + r.uintLessThan(u64, 3000)) catch null;
            },
            1 => if (live[s]) |id| {
                _ = try m.demote(&l, id);
                live[s] = null;
            },
            2 => if (m.restore(&l, &ids[s], &slot)) |e| {
                try std.testing.expectEqualSlices(u8, &m.rows[l.row(e.id)].?.data, &slot);
            },
            3 => _ = try m.store(&l, &ids[s], @intCast(50 + r.uintLessThan(u32, 200)), 500 + r.uintLessThan(u64, 3000)),
            4 => if (m.restoreFails(&l, &ids[s], false)) |e| { // before its copies: kept
                try std.testing.expect(l.find(e.id).?.host);
            },
            else => if (m.restoreFails(&l, &ids[s], true)) |e| { // in its copies: freed (row and ledger)
                try std.testing.expect(l.find(e.id) == null);
            },
        }
        try m.consistent(&l);
        var sum: u64 = 0;
        for (l.entries[0..l.len]) |e| if (e.host) {
            sum += e.bytes;
        };
        try std.testing.expectEqual(sum, l.stats.host_bytes);
        try std.testing.expect(l.stats.host_bytes <= l.host_budget);
    }
}

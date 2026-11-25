//! The prompt cache's pinned-host-RAM tier: which kept states sit in VRAM and which were demoted to pinned host
//! memory, under `--prompt-cache-host-gib`. Pure bookkeeping (no device, no allocator) so it is tested on the host;
//! the D2H/H2D copies live in slot_states.zig (demoteSnap / promoteSnap) and run through the pinned staging buffer.
//!
//! Shape: every snapshot keeps ONE BUFFER PER LAYER per TP rank on both tiers (the 78f42f240 layout). A demotion moves
//! a snapshot's layer buffers to pinned host memory one layer at a time; a promotion allocates the same layer buffers
//! back on the device. Bytes are the payload bytes the prompt cache charges (snapBytes x TP ranks plus the DFlash2
//! context when a drafter is attached); driver rounding is not counted, as --prompt-cache-gib does not count it.
const std = @import("std");

/// Host-tier entries: at most the prompt cache's kept states; the store itself holds fewer.
pub const MAX_ENTRIES = 64;

pub const Outcome = enum {
    demoted,
    demoted_after_dropping, // older host entries were dropped to make room
    refused_off, // no --prompt-cache-host-gib: the host tier is off, the caller frees the snapshot
    refused_full, // the snapshot is larger than the whole host budget, or no host entry was left to drop
    refused_missing, // no such id in the ledger
    already_host,
    promoted,
    not_host,
};

pub const Entry = struct {
    id: u32 = 0,
    key: u64 = 0, // the hash of the prompt prefix the state stands after
    at: u32 = 0,
    bytes: u64 = 0,
    used: u64 = 0, // LRU stamp: the last time the state was saved, demoted or promoted
    host: bool = false,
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
};

pub const Ledger = struct {
    host_budget: u64 = 0, // pinned host bytes the tier may hold (0: off)
    entries: [MAX_ENTRIES]Entry = @splat(.{}),
    len: usize = 0,
    tick: u64 = 0,
    stats: Stats = .{},
    // host entries demote dropped for room, until the caller takes them: their pinned buffers are still the
    // caller's to free (the ledger only forgets them)
    dropped: [MAX_ENTRIES]u32 = undefined,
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
        for (l.entries[0..l.len], 0..) |e, i| if (e.key == key and e.host) return i;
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
        if (l.len == MAX_ENTRIES) return error.TableFull;
        l.tick += 1;
        l.entries[l.len] = .{ .id = id, .key = key, .at = at, .bytes = bytes, .used = l.tick };
        l.len += 1;
        l.stats.resident_bytes += bytes;
    }

    /// The least recently used host entry (null: none).
    fn lruHost(l: *const Ledger) ?usize {
        var best: ?usize = null;
        for (l.entries[0..l.len], 0..) |e, i| {
            if (!e.host) continue;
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
        if (l.ndropped < MAX_ENTRIES) {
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

//! A slot's states across TP={1,2,4}: allocation on first use, and the prompt cache's snapshots (save, restore, drop)
//! in VRAM, with a pinned-host-RAM tier they are demoted to under `--prompt-cache-host-gib`.
const q = @import("qwen27.zig");
const dev = @import("dev.zig");
const fwd = @import("forward.zig");
const Runner = q.Runner;
const copy = dev.copy;
const kvBytes = fwd.kvBytes;
const off = dev.off;

/// Per-card bytes a slot's states take: GDN and convolution states, and the K/V cache of `context` positions.
pub fn slotBytes(_: *const Runner) usize {
    const sh = q.tpShape();
    const rec_b = @as(usize, sh.gv) * 128 * 128 * 4;
    const conv_b = 3 * @as(usize, sh.nconv) * 2;
    return 48 * (2 * rec_b + 2 * conv_b) + 16 * 2 * kvBytes();
}

/// A slot's state after `at` prompt tokens (prompt cache): one buffer per layer and TP rank, on the device or (after
/// a demotion under `--prompt-cache-host-gib`) in pinned host memory. `bufs` and `host` are the same layers' bytes on
/// the two tiers; a snapshot is on exactly one of them.
/// With one buffer per rank, two-card int8 K/V resumes failed in the 165K and 250K tests (a 131K run completed; the
/// first failing depth is unknown): the first 2 MiB of rank 0's buffer did not hold what the save copied. With one
/// buffer per layer that failure was absent in the two replays tested; its cause is unknown (B70-DOCS
/// results/2026/11/b70-breakthrough-20261118/tp/tptf/REPORT.md). Every configuration takes this layout, host tier
/// included: with the trigger unknown, none can be shown to be outside it, and one layout keeps save and restore a
/// single code path.
pub const Snap = struct {
    at: u32,
    bufs: [4][q.LAYERS]?*anyopaque = @splat(@splat(null)),
    host: [4][q.LAYERS]?*anyopaque = @splat(@splat(null)),
    bytes: usize,
    tier: Tier = .device,

    pub const Tier = enum { device, host };
};

pub fn recBytes() usize {
    return @as(usize, q.tpShape().gv) * 128 * 128 * 4;
}

pub fn convBytes() usize {
    return 3 * @as(usize, q.tpShape().nconv) * 2;
}

pub fn kvRow() usize {
    const akv: usize = q.tpShape().akv;
    return if (q.kv_i8) akv * 256 else akv * 256 * 2;
}

pub fn kvScalesRow() usize {
    return @as(usize, q.tpShape().akv) * 4;
}

/// A layer's bytes in a state at `at` tokens: K and V rows (and int8 scales) for attention, else GDN and conv states.
fn layerSnapBytes(attn: bool, at: u32) usize {
    return if (attn) 2 * @as(usize, at) * (kvRow() + if (q.kv_i8) kvScalesRow() else 0) else recBytes() + convBytes();
}

/// Per-rank payload bytes saveSlot copies at `at` tokens. The prompt cache charges this plus the DFlash2 context
/// (Lanes.keepBytes) against --prompt-cache-gib; the driver's rounding and bookkeeping for each of the LAYERS buffers
/// is not counted (not measured).
pub fn snapBytes(r: *const Runner, at: u32) usize {
    var n: usize = 0;
    for (&r.model.layers) |*l| n += layerSnapBytes(l.attn, at);
    return n;
}

/// Copies `slot`'s state standing at `at` tokens into new device memory on each TP rank.
pub fn saveSlot(r: *Runner, slot: u32, at: u32) !Snap {
    try r.select(slot);
    if (r.pos != at or r.multi_count != 0) return error.SlotNotThere;
    const bytes = r.snapBytes(at);
    const rb = recBytes();
    const cb = convBytes();
    const kvr = kvRow();
    const kvs = kvScalesRow();
    var snap: Snap = .{ .at = at, .bytes = bytes };
    errdefer r.dropSnap(snap);

    for (0..r.tp) |rk| {
        const d = r.devAt(rk);
        const m = r.modelAt(rk);
        for (&m.layers, &snap.bufs[rk]) |*l, *slot_buf| {
            const buf = try d.alloc_(layerSnapBytes(l.attn, at));
            slot_buf.* = buf;
            var o: usize = 0;
            if (l.attn) {
                for ([_]*anyopaque{ l.kc.?, l.vc.? }) |c| {
                    try copy(d, off(buf, o), c, @as(usize, at) * kvr);
                    o += @as(usize, at) * kvr;
                    if (q.kv_i8) {
                        try copy(d, off(buf, o), off(c, @as(usize, q.MAX_CTX) * kvr), @as(usize, at) * kvs);
                        o += @as(usize, at) * kvs;
                    }
                }
                continue;
            }
            try copy(d, buf, l.rec.?, rb);
            try copy(d, off(buf, rb), l.conv[l.conv_cur].?, cb);
        }
    }
    return snap;
}

/// Makes `slot` stand where `snap` was taken (its prompt pass goes on from snap.at). A host-tier state is promoted
/// first: its layer buffers go back to the device through the pinned staging buffer, then the slot's states are
/// copied from them and the queue is drained, so the next prefill reads a settled state (the 165K failure was a
/// restore that did not).
pub fn restoreSlot(r: *Runner, slot: u32, snap: *Snap) !void {
    if (snap.tier == .host) try promoteSnap(r, snap);
    try r.select(slot);
    const at = snap.at;
    const rb = recBytes();
    const cb = convBytes();
    const kvr = kvRow();
    const kvs = kvScalesRow();
    for (0..r.tp) |rk| {
        const d = r.devAt(rk);
        const m = r.modelAt(rk);
        for (&m.layers, snap.bufs[rk]) |*l, slot_buf| {
            const buf = slot_buf.?;
            var o: usize = 0;
            if (l.attn) {
                for ([_]*anyopaque{ l.kc.?, l.vc.? }) |c| {
                    try copy(d, c, off(buf, o), @as(usize, at) * kvr);
                    o += @as(usize, at) * kvr;
                    if (q.kv_i8) {
                        try copy(d, off(c, @as(usize, q.MAX_CTX) * kvr), off(buf, o), @as(usize, at) * kvs);
                        o += @as(usize, at) * kvs;
                    }
                }
                continue;
            }
            try copy(d, l.rec.?, buf, rb);
            try copy(d, l.conv[l.conv_cur].?, off(buf, rb), cb);
        }
    }
    r.pos = at;
    r.block_rows = 0;
    r.tree_on = false;
    try r.syncAll();
}

/// The pinned staging buffer the port's D2H and H2D copies go through (dev.staging: USM host memory, 256 MiB).
fn staging(d: *dev.Dev) ![]u8 {
    if (d.staging.len == 0) d.staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(256 << 20)))[0 .. 256 << 20];
    return d.staging;
}

/// Device -> pinned host, through the staging buffer: each chunk is copied to the staging buffer, drained, then
/// copied into `dst` (which is itself pinned, zeMemAllocHost). The extra hop is the established port rule: the
/// driver's copy list never writes a host destination directly.
fn downToHost(d: *dev.Dev, dst: *anyopaque, src: *anyopaque, n: usize) !void {
    const st = try staging(d);
    var done: usize = 0;
    while (done < n) {
        const k = @min(st.len, n - done);
        try copy(d, st.ptr, off(src, done), k);
        try d.sync();
        @memcpy(@as([*]u8, @ptrCast(dst))[done..][0..k], st[0..k]);
        done += k;
    }
}

/// Pinned host -> device, through the staging buffer, drained per chunk.
fn upFromHost(d: *dev.Dev, dst: *anyopaque, src: *anyopaque, n: usize) !void {
    const st = try staging(d);
    var done: usize = 0;
    while (done < n) {
        const k = @min(st.len, n - done);
        @memcpy(st[0..k], @as([*]const u8, @ptrCast(src))[done..][0..k]);
        try copy(d, off(dst, done), st.ptr, k);
        try d.sync();
        done += k;
    }
}

/// VRAM -> pinned host: every layer buffer of `snap` moves to a pinned host buffer of the same size, one buffer per
/// layer per TP rank (the save layout), and the device buffer is freed. The queue is drained per rank before its
/// buffers are read, so a save still in flight is complete. Returns with snap.tier = .host.
pub fn demoteSnap(r: *Runner, snap: *Snap) !void {
    if (snap.tier == .host) return;
    const at = snap.at;
    for (0..r.tp) |rk| {
        const d = r.devAt(rk);
        const m = r.modelAt(rk);
        try d.sync(); // the save's copies must have landed before they are read
        for (&m.layers, &snap.bufs[rk], &snap.host[rk]) |*l, *slot_buf, *host_buf| {
            const n = layerSnapBytes(l.attn, at);
            const h = try d.g.hostAlloc(n); // zeMemAllocHost, the call rt.allocHost wraps
            errdefer d.g.free(h);
            try downToHost(d, h, slot_buf.*.?, n);
            d.g.free(slot_buf.*.?);
            slot_buf.* = null;
            host_buf.* = h;
        }
    }
    snap.tier = .host;
}

/// Pinned host -> VRAM: each layer's host buffer becomes a device buffer of the same size (one buffer per layer per
/// rank), then the host buffer is freed. Every rank is drained before the caller's restore queues its copies, so a
/// promoted state is complete before the next prefill.
pub fn promoteSnap(r: *Runner, snap: *Snap) !void {
    if (snap.tier == .device) return;
    const at = snap.at;
    for (0..r.tp) |rk| {
        const d = r.devAt(rk);
        const m = r.modelAt(rk);
        for (&m.layers, &snap.bufs[rk], &snap.host[rk]) |*l, *slot_buf, *host_buf| {
            const h = host_buf.* orelse continue;
            const n = layerSnapBytes(l.attn, at);
            const buf = try d.alloc_(n);
            errdefer d.g.free(buf);
            try upFromHost(d, buf, h, n);
            d.g.free(h);
            host_buf.* = null;
            slot_buf.* = buf;
        }
        try d.sync();
    }
    snap.tier = .device;
}

/// Frees a snapshot's buffers on both tiers, after one wait per rank that holds any (a partial save leaves later
/// ranks empty: they are skipped). Dev.sync drains the list first; if it then returns an error (XPU_PROFILE's timing
/// read), that rank's buffers stay allocated until the device closes.
pub fn dropSnap(r: *Runner, snap: Snap) void {
    for (0..r.tp) |rk| {
        const any = for (snap.bufs[rk], snap.host[rk]) |b, h| {
            if (b != null or h != null) break true;
        } else false;
        if (!any) continue;
        const d = r.devAt(rk);
        d.sync() catch continue;
        for (snap.bufs[rk]) |b| if (b) |p| d.g.free(p);
        for (snap.host[rk]) |h| if (h) |p| d.g.free(p);
    }
}

/// Frees `p` once the queue has drained; kept (until the device closes) when the queue cannot be waited for.
pub fn freeAfterQueue(d: *dev.Dev, p: *anyopaque) void {
    d.sync() catch return;
    d.g.free(p);
}

/// Slots whose states are not allocated yet (they take slotBytes on first use).
pub fn unallocatedSlots(r: *const Runner, slots: u32) u32 {
    var n: u32 = 0;
    for (0..slots) |i| n += @intFromBool(for (&r.model.layers) |*l| {
        if (l.attn) break l.slot_kc[i] == null;
    } else true);
    return n;
}

/// `slot`'s states, allocated (zero) on its first use across all TP ranks.
pub fn ensure(r: *Runner, slot: u32) !void {
    const rb = recBytes();
    const cb = convBytes();
    for (0..r.tp) |rk| {
        const d = r.devAt(rk);
        const m = r.modelAt(rk);
        var had: [q.LAYERS]bool = undefined;
        for (&m.layers, &had) |*l, *h| h.* = if (l.attn) l.slot_kc[slot] != null else l.slot_rec[slot] != null;
        errdefer {
            for (&m.layers, had) |*l, h| {
                if (h) continue;
                const c = &l.slot_conv[slot];
                for ([_]*?*anyopaque{ &l.slot_kc[slot], &l.slot_vc[slot], &l.slot_rec[slot], &l.slot_save[slot], &c[0], &c[1] }) |pp| if (pp.*) |p| {
                    freeAfterQueue(d, p);
                    pp.* = null;
                };
            }
        }
        for (&m.layers) |*l| {
            if (l.attn) {
                if (l.slot_kc[slot] != null) continue;
                l.slot_kc[slot] = try d.alloc_(kvBytes());
                l.slot_vc[slot] = try d.alloc_(kvBytes());
            } else {
                if (l.slot_rec[slot] != null) continue;
                l.slot_rec[slot] = try d.alloc_(rb);
                l.slot_save[slot] = try d.alloc_(rb);
                try d.fill(l.slot_rec[slot].?, @as(u32, 0), rb);
                for (&l.slot_conv[slot]) |*cv| {
                    cv.* = try d.alloc_(cb);
                    try d.fill(cv.*.?, @as(u16, 0), cb);
                }
                l.slot_cur[slot] = 0;
            }
        }
        try d.sync();
    }
}

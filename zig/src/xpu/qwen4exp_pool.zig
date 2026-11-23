//! The TP4 engine's shared KV pool (notes/flash-pool-design.md in the ops repo): every slot's paged caches (K, V,
//! the indexer's raw and pooled keys, a buffer an attention layer) are ranges of reserved device address space at the
//! full context; 2 MiB physical pages are mapped under them as streams need them, from one pool a card. Kernels,
//! stream tables and recorded steps keep the ranges' pointers, which never move.
//!
//! A slot keeps its mapped pages after its stream ends (a map costs ~165 us). `reserved` is the tokens the slot's
//! stream may reach (0: free); pages above pages(reserved) in a buffer are the slot's surplus, which another slot
//! may take, from the top. The lane host's ledger promises at most `capacity` pages over the running streams, and
//! every mapped page is promised or surplus, so `ensure` always finds the pages a promised stream needs.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");

pub const PAGE: usize = 2 << 20;
pub const KINDS = 4;
/// Bytes a token in each kind of buffer: K and V (one 256-wide head of bf16), raw indexer key (128 bf16), pooled
/// indexer key (128 bf16 a 4-key block).
pub const kind_bytes = [KINDS]usize{ 512, 512, 256, 64 };
/// Rows past a request's prompt and reply a stream may write: the verify window and draft chain (17) and 256 more.
pub const SLACK: usize = 17 + 256;
const R = 4;
const MAXL = 16; // paged layers at most (12 attention layers and the MTP head)
const MAXS = 16;

pub fn pagesOf(kind: usize, tokens: usize) usize {
    return (tokens * kind_bytes[kind] + PAGE - 1) / PAGE;
}

/// The tokens a request's stream may reach: what the ledger prices and what prefill maps.
pub fn reserveTokens(prompt: usize, max_tokens: usize, context: usize) usize {
    return @min(prompt + max_tokens + SLACK, context);
}

/// Pages a stream of `tokens` maps over `layers` paged layers.
pub fn streamPages(layers: usize, tokens: usize) usize {
    var n: usize = 0;
    for (0..KINDS) |k| n += pagesOf(k, tokens);
    return n * layers;
}

pub const Pool = struct {
    devs: [R]*dv.Dev,
    vm: ze.VmApi,
    ctx: usize, // tokens a slot's ranges span
    nslots: usize,
    nlayers: usize,
    span: [KINDS]usize, // bytes a buffer of each kind spans (whole pages)
    slot_bytes: usize, // bytes of address space a slot a card
    base: [R]*anyopaque, // one reservation a card, slots one after another
    capacity: usize, // pages a card the pool may hold (set by the host once the rest is allocated)
    created: usize = 0, // physical pages made a card
    free: [R]std.ArrayList(ze.H) = @splat(.empty),
    pages: [MAXS][MAXL][KINDS][R]std.ArrayList(ze.H) = @splat(@splat(@splat(@splat(.empty)))),
    reserved: [MAXS]usize = @splat(0),
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, devs: [R]*dv.Dev, ctx: usize, nslots: usize, nlayers: usize) !Pool {
        if (nslots > MAXS or nlayers > MAXL) return error.PoolShape;
        var p: Pool = .{ .devs = devs, .vm = try devs[0].g.vm(), .ctx = ctx, .nslots = nslots, .nlayers = nlayers, .span = undefined, .slot_bytes = 0, .base = undefined, .capacity = 0, .gpa = gpa };
        for (0..KINDS) |k| {
            p.span[k] = pagesOf(k, ctx) * PAGE;
            p.slot_bytes += p.span[k] * nlayers;
        }
        for (0..R) |r| {
            var va: ?*anyopaque = null;
            try ze.check(p.vm.zeVirtualMemReserve(devs[r].g.context, null, p.slot_bytes * nslots, &va));
            p.base[r] = va orelse return error.NoAddressSpace;
        }
        return p;
    }

    /// Slot `sl`'s buffer of `kind` for paged layer `pl` on card r.
    pub fn buf(p: *const Pool, r: usize, sl: usize, pl: usize, kind: usize) *anyopaque {
        var off = sl * p.slot_bytes + pl * (p.slot_bytes / p.nlayers);
        for (0..kind) |k| off += p.span[k];
        return dv.off(p.base[r], off);
    }

    /// Pages a card mapped now, over every slot.
    pub fn mappedPages(p: *const Pool) usize {
        var n: usize = 0;
        for (0..p.nslots) |sl| for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            n += p.pages[sl][pl][k][0].items.len;
        };
        return n;
    }

    /// Bytes of slot `sl`'s `kind` buffers its reservation covers (what a sweep over a stream's caches may touch).
    pub fn reservedBytes(p: *const Pool, sl: usize, kind: usize) usize {
        return pagesOf(kind, p.reserved[sl]) * PAGE;
    }

    /// Slot `sl` holds a stream of up to `tokens` tokens: its missing pages mapped (zeroed), from the free list, new
    /// pages up to capacity, then other slots' surplus. The cards must not be running slot `sl`'s kernels.
    pub fn ensure(p: *Pool, sl: usize, tokens_: usize) !void {
        const tokens = @min(tokens_, p.ctx);
        var missing: usize = 0;
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            missing += pagesOf(k, tokens) -| p.pages[sl][pl][k][0].items.len;
        };
        const fresh = p.capacity -| p.created;
        if (missing > p.free[0].items.len + fresh) try p.reclaim(sl, missing - p.free[0].items.len - fresh);
        for (0..p.nlayers) |pl| for (0..KINDS) |k| {
            const want = pagesOf(k, tokens);
            const have = p.pages[sl][pl][k][0].items.len;
            if (want <= have) continue;
            for (have..want) |i| {
                const from_free = p.free[0].items.len > 0;
                if (!from_free) {
                    if (p.created >= p.capacity) return error.PoolFull;
                    p.created += 1;
                }
                for (0..R) |r| {
                    const d = p.devs[r];
                    const h = if (from_free) p.free[r].pop().? else try d.g.physicalPage(&p.vm, PAGE);
                    const at = dv.off(p.buf(r, sl, pl, k), i * PAGE);
                    try ze.check(p.vm.zeVirtualMemMap(d.g.context, at, PAGE, h, 0, 1));
                    try p.pages[sl][pl][k][r].append(p.gpa, h);
                    const zero: u8 = 0;
                    try ze.check(p.vm.zeCommandListAppendMemoryFill(d.list, at, &zero, 1, PAGE, null, 0, null));
                }
            }
        };
        p.reserved[sl] = tokens;
        if (missing > 0) for (p.devs) |d| try d.sync();
    }

    /// The stream in slot `sl` ended: its pages stay mapped, all of them surplus now.
    pub fn release(p: *Pool, sl: usize) void {
        p.reserved[sl] = 0;
    }

    /// `n` pages back to the free list from other slots' surplus (the top pages of their buffers).
    fn reclaim(p: *Pool, sl: usize, n_: usize) !void {
        var n = n_;
        for (p.devs) |d| try d.sync(); // a taken page's last reader (the slot's previous stream) is done
        var other: usize = 0;
        while (other < p.nslots and n > 0) : (other += 1) {
            if (other == sl) continue;
            for (0..p.nlayers) |pl| for (0..KINDS) |k| {
                const keep = pagesOf(k, p.reserved[other]);
                while (n > 0 and p.pages[other][pl][k][0].items.len > keep) {
                    const i = p.pages[other][pl][k][0].items.len - 1;
                    for (0..R) |r| {
                        const at = dv.off(p.buf(r, other, pl, k), i * PAGE);
                        try ze.check(p.vm.zeVirtualMemUnmap(p.devs[r].g.context, at, PAGE));
                        try p.free[r].append(p.gpa, p.pages[other][pl][k][r].pop().?);
                    }
                    n -= 1;
                }
            };
        }
        if (n > 0) return error.PoolFull;
    }
};

//! How an engine admits a request beside its running streams: a fit check, or a byte budget it promises from.
const kv_ledger = @import("kv_ledger.zig");

pub const Admit = struct {
    ctx: *anyopaque,
    fits: *const fn (ctx: *anyopaque, prompt: u32, max_tokens: u32) bool,
    /// The largest prompt the family's pool could ever hold, when this one never fits (even with nothing else
    /// running); null: it can fit. Read by the lane host's progress watchdog only (lane_host_progress.never: such a
    /// request ends at once instead of waiting); null hook: never asked.
    never: ?*const fn (ctx: *anyopaque, prompt: u32, max_tokens: u32) ?u32 = null,
};

/// The bytes the lane host may promise at once, and what one request's caches cost at most (core/kv_ledger.zig).
pub const Ledger = struct {
    ctx: *anyopaque,
    total: u64,
    cost: *const fn (ctx: *anyopaque, prompt: u32, max_tokens: u32) u64,
    standing: kv_ledger.Standing = .{}, // streams paid at load, in `total`: the engine's own sequence (#1943)
};

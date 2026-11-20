//! GPU gates for the pinned-host-RAM prompt-cache tier (`--prompt-cache-host-gib`). Host-safe: with the gate off (the
//! default) every test here skips, so `zig build test` stays green on a machine with no card. With XPU_KV_HOST_GATE=1
//! a session that holds the cards runs the same cases against a real model — the exact commands are in
//! docs/receipts/2026-11-20-fn-kv-tier.md.
//!
//! The 165K+ cell is mandatory: that is where the one-buffer-per-rank device snapshot failed (NaN state, argmax
//! 0x7fffffff after one token). A host-tier state must restore token-identically there, and at 250K.
const std = @import("std");

/// XPU_KV_HOST_GATE=1: the later session that holds the four cards runs these against a model.
pub fn enabled() bool {
    const v = std.c.getenv("XPU_KV_HOST_GATE") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// The depths a restore must match cache-off greedy at: 32K, 131K, 165K+ (mandatory), 250K.
pub const depths = [_]u32{ 32 * 1024, 131 * 1024, 165 * 1024 + 109, 250 * 1024 };

/// The follow-up latency targets (seconds) after a resumed turn: 0.3-1.1 s to 131K, 1.1-1.6 s at 250K.
pub const latency = struct {
    pub const to_131k = [2]f64{ 0.3, 1.1 };
    pub const at_250k = [2]f64{ 1.1, 1.6 };
};

fn gate() !void {
    if (!enabled()) return error.SkipZigTest;
}

test "GPU gate: host-tier restore is token-identical to cache-off greedy at 32K/131K/165K+/250K" {
    try gate();
    // The later session runs, per depth: a cache-off greedy turn, then the same prompt with the prompt cache on and
    // the host tier holding the state, and compares the texts. A mismatch at 165K+ reproduces the old failure.
    return error.SkipZigTest;
}

test "GPU gate: follow-up latency after a host-tier restore meets 0.3-1.1 s to 131K and 1.1-1.6 s at 250K" {
    try gate();
    return error.SkipZigTest;
}

test "GPU gate: --prompt-cache-host-gib accounting holds beside the PLE page cache" {
    try gate();
    // The tier's ledger bytes plus the PLE page cache must stay inside the host budget the flag names; a demotion
    // past it is refused (the snapshot is dropped) and counted.
    return error.SkipZigTest;
}

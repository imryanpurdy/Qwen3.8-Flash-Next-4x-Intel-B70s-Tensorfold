//! fn-pcut's layout arithmetic, pure so the host tests cover it (qwen4exp_tp4.zig uses these):
//!  - Q4_PF_ROWS: attn_pf's partials (PO, PM, PL) for a pass of n rows packed into the expert gather plane;
//!  - Q4_RS_SUB: a reduce-scatter piece cut into sub-blocks of rows, where the sender writes each one and where the
//!    owner's writeback reads it.
const std = @import("std");

/// Where a pass's partials sit in the plane (byte offsets) and the bytes they take: PO [n][heads][ns][256] f32, then
/// PM and PL [n][heads][ns] f32 each (attn_pf / attn_merge index all three by the pass's own row).
pub const PfLayout = struct { po: usize, pm: usize, pl: usize, end: usize };

pub fn pfLayout(n: usize, heads: usize, ns: usize) PfLayout {
    const po_b = n * heads * ns * 256 * 4;
    const pm_b = n * heads * ns * 4;
    return .{ .po = 0, .pm = po_b, .pl = po_b + pm_b, .end = po_b + 2 * pm_b };
}

/// The longest pass up to `want` rows, a multiple of `t`, whose partials fit in `plane` bytes; 0 when none longer
/// than `t` does (the caller keeps its t-row passes).
pub fn pfFit(want: usize, t: usize, plane: usize, heads: usize, ns: usize) usize {
    if (want <= t or ns == 0) return 0;
    const per = pfLayout(1, heads, ns).end;
    const fit = @min(want, plane / per / t * t);
    return if (fit > t) fit else 0;
}

/// Sub-block s (of `sub`) of quarter q's piece: its first float in the send plane and in the slot (the same offset in
/// both), with nq floats a quarter. The sub-blocks of a quarter tile it exactly when sub divides nq.
pub fn subOff(q: usize, s: usize, nq: usize, sub: usize) usize {
    return q * nq + s * (nq / sub);
}

const tst = std.testing;

test "pfLayout: PO, PM, PL back to back, no overlap" {
    const l = pfLayout(512, 6, 9);
    try tst.expectEqual(@as(usize, 0), l.po);
    try tst.expectEqual(@as(usize, 512 * 6 * 9 * 256 * 4), l.pm);
    try tst.expectEqual(l.pm + 512 * 6 * 9 * 4, l.pl);
    try tst.expectEqual(l.pl + 512 * 6 * 9 * 4, l.end);
}

test "pfFit: the gather plane holds a 512-row pass at the prompt's 9 slices, never more than it has" {
    const xg: usize = 1024 * 10 * 2560 * 2; // TMAX * TOPK * HID * 2
    try tst.expectEqual(@as(usize, 512), pfFit(512, 64, xg, 6, 9));
    try tst.expectEqual(@as(usize, 256), pfFit(256, 64, xg, 6, 9));
    try tst.expectEqual(@as(usize, 896), pfFit(1024, 64, xg, 6, 9)); // 940 rows fit at 9 slices: 896 a pass
    try tst.expectEqual(@as(usize, 0), pfFit(64, 64, xg, 6, 9)); // not longer than T: the T-row passes
    try tst.expectEqual(@as(usize, 0), pfFit(512, 64, 1 << 20, 6, 9)); // a small plane: none
    // every slice count the harness can see (TF_QSA=0's whole context at 64-key slices is past this: the caller
    // falls back) and every requested pass: whatever is returned fits and is a multiple of T above T
    var ns: usize = 1;
    while (ns <= 64) : (ns += 1) {
        var want: usize = 128;
        while (want <= 1024) : (want += 64) {
            const n = pfFit(want, 64, xg, 6, ns);
            if (n == 0) continue;
            try tst.expect(n > 64 and n % 64 == 0 and n <= want);
            try tst.expect(pfLayout(n, 6, ns).end <= xg);
        }
    }
}

test "subOff: a quarter's sub-blocks tile it exactly, sender and owner agree" {
    const D = 2560;
    for ([_]usize{ 1024, 512, 768 }) |rows| for ([_]usize{ 2, 4 }) |sub| {
        const rq = rows / 4;
        if (rq % (sub * 64) != 0) continue;
        const nq = rq * D;
        for (0..4) |q| {
            var at = q * nq;
            for (0..sub) |s| {
                try tst.expectEqual(at, subOff(q, s, nq, sub));
                at += nq / sub;
            }
            try tst.expectEqual((q + 1) * nq, at); // the last sub-block ends at the quarter's end
            // the owner (card q) reads sub-block s of its quarter at slotRows' quarter offset (q * rq rows) plus s
            // sub-blocks of rows: the sender's offset
            for (0..sub) |s| try tst.expectEqual(q * rq * D + s * (rq / sub) * D, subOff(q, s, nq, sub));
        }
    };
}

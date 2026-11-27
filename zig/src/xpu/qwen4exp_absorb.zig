//! fn-copywide: which of a draft call's requests the MTP head runs for (Runner.drafts). A call with a request asking
//! drafts runs the head for all of them (absorb and chain, as with copies off). A call asking none skips the head with
//! copies off; with TF_FLASH_COPY=alt's absorb on, only the requests whose depth is 0 because a copy takes their next
//! window (DraftRequest.copied) are absorbed, so a plain wide round or a sampled stream runs exactly the copies-off path
//! (adapt3 absorbed every request of such a call: an extra head pass and depth-1 chain over all 16 rows a round).
const std = @import("std");

pub const Pick = enum {
    /// no head work: every request holds no drafts (the copies-off path)
    skip,
    /// the head absorbs and chains every request
    all,
    /// the head absorbs only the requests `run` marks (copy rounds); the others hold none, as skipped
    copied,
};

/// `depths[i]`, `copied[i]`: request i's depth and its copy flag; `absorb`: Runner.absorb_copies. With .copied, run[i]
/// says whether request i is absorbed (the rest are as in .skip).
pub fn pick(depths: []const u32, copied: []const bool, absorb: bool, run: []bool) Pick {
    std.debug.assert(depths.len == copied.len and run.len >= depths.len);
    for (depths) |d| if (d > 0) {
        @memset(run[0..depths.len], true);
        return .all;
    };
    @memset(run[0..depths.len], false);
    if (!absorb) return .skip;
    var any = false;
    for (copied, run[0..copied.len]) |c, *r| {
        r.* = c;
        any = any or c;
    }
    return if (any) .copied else .skip;
}

const t = std.testing;

test "absorb pick: a plain wide round (16 requests at depth 0, none copied) runs no head work" {
    const d: [16]u32 = @splat(0);
    const c: [16]bool = @splat(false);
    var run: [16]bool = undefined;
    try t.expectEqual(Pick.skip, pick(&d, &c, true, &run));
    for (run) |r| try t.expect(!r);
    try t.expectEqual(Pick.skip, pick(&d, &c, false, &run));
}

test "absorb pick: a copy round absorbs its copied requests only" {
    var d: [16]u32 = @splat(0);
    var c: [16]bool = @splat(false);
    c[3] = true;
    var run: [16]bool = undefined;
    try t.expectEqual(Pick.copied, pick(&d, &c, true, &run));
    for (run, 0..) |r, i| try t.expectEqual(i == 3, r);
    // absorb off (TF_FLASH_COPY_ABSORB=0): skipped as before
    try t.expectEqual(Pick.skip, pick(&d, &c, false, &run));
    // a lone copy round (the single-stream copy path): absorbed as adapt3 did
    try t.expectEqual(Pick.copied, pick(d[0..1], &.{true}, true, run[0..1]));
    try t.expect(run[0]);
    // one request asking drafts: every request runs, as with copies off
    d[5] = 3;
    try t.expectEqual(Pick.all, pick(&d, &c, true, &run));
    for (run) |r| try t.expect(r);
    try t.expectEqual(Pick.all, pick(&d, &c, false, &run));
}

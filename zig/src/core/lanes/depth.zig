//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth and FamilyRounds._head_depth).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");
pub const pricedBatched = alloc.pricedBatched;
pub const Constants = @import("depth_constants.zig").Constants;
pub const HoldCost = @import("hold_price.zig").HoldCost;
const holdMs = @import("hold_price.zig").holdMs;

/// A stream's acceptance by depth and probe counters (Python `_depth_state[stream]`).
pub const State = struct {
    p: []f64,
    rounds: u64 = 0,
    plain: ?u64 = null,
    wait: ?u64 = null,
    ms: ?Table = null, // plain_guard: the stream's own round times
    // Rule.adapt (fn-depth; greedy streams' lone depth rule only): a second, fast estimate of the acceptance by depth,
    // its observations a depth, whether the last head round kept every draft and the depth the rule last picked. `p`
    // above moves exactly as without it (the shared allocator and sampled streams read only `p`).
    q: []f64 = &.{},
    seen: []u32 = &.{},
    full: bool = false,
    last: i64 = 0,
    drafted: i64 = 0, // the drafts the last observed head round actually tried (the full-accept step's base)

    pub fn deinit(st: *State, gpa: Allocator) void {
        gpa.free(st.p);
        if (st.q.len > 0) gpa.free(st.q);
        if (st.seen.len > 0) gpa.free(st.seen);
        if (st.ms) |*t| t.deinit(gpa);
    }
};

/// Rule.adapt's PATH-RAN markers (fn-depth): the lane core has no marker sink of its own, so a server sets `adapt_ran`
/// (null: none printed; tests and every other backend leave it null).
pub const AdaptMark = enum {
    pick, // adaptDepth chose a lone greedy stream's depth
    deep, // ... and chose past today's 3 drafts
    full_deeper, // the full-accept step: one deeper than a round that kept every draft it tried
    copy_override, // a copy ahead replaced the adaptive pick (headDepth)
    fallback, // adapt on, a lone greedy stream, but depth() took another rule (plain_guard / no window costs / pin / floor)
    home_held, // fn-adapt2: the argmax was another depth, but it did not beat adapt_home's rate by adapt_margin
    full_unpaid, // fn-adapt2: a round kept every draft, but one deeper did not beat adapt_home's rate by the margin
    home_probe, // fn-adapt3: the pick was not home and home's cost had gone adapt_home_every picks unobserved: home drafts
    ledger_kept, // fn-adapt3: a lone greedy round's ledger parts went into the cost ledger (observeAdaptCost)
    ledger_left, // fn-adapt3: ... a part of it was left out: the backend recorded a graph or ran a shape eager in it
};

/// fn-adapt3: which parts of a lone greedy round ran outside the backend's steady state (Backend.unsteadyRuns moved:
/// a graph recorded while serving, or a shape with no graph run eager). Such a part's time is the recording's, not the
/// depth's, and stays out of Rule.adapt's ledger; the round's acceptance is observed as always.
pub const Unsteady = struct {
    verify: bool = false, // the round up to its head call (its late flush, verify and keep)
    head: bool = false, // the head call that drafted the next round's depth
};
pub var adapt_ran: ?*const fn (AdaptMark) void = null;
fn adaptMark(m: AdaptMark) void {
    if (adapt_ran) |f| f(m);
}

/// What the rule reads of a stream when it decides.
pub const Who = struct {
    state: *?State,
    draft_room: i64,
    finished: bool,
    forced: bool,
    granted: ?u32 = null,
    grant_short: bool = false, // the last grant left some held drafts unverified (the width did not bind)
    gain: ?f64 = null, // the drafts its last grant expected to keep (null: none priced)
    stream: ?*anyopaque = null,
    sampled: bool = false, // keyed draws: host work a row that a greedy round does not have
};

/// Whether a copied continuation is ahead of a stream (the round loop proposes; Python `_copy_proposal`).
pub const Probe = struct {
    ptr: *anyopaque,
    copy: *const fn (ptr: *anyopaque, who: *const Who) bool,
};

/// A shared round's time past its forward: `ms` without its head steps, `head` the steps' modeled time.
pub const Overhead = struct { streams: u32, ms: f64, head: f64 = 0.0 };

pub const Rule = struct {
    gpa: Allocator,
    k: Constants = .{},
    prior: []const f64,
    most_drafts: u32,
    sampled_most: u32 = 0, // a sampled stream's drafts a round at most (0: most_drafts; Model.sampled_depth)
    shared_most: u32 = 0, // a stream's drafts in a shared round at most (0: most_drafts; Model.shared_depth)
    pin_most: bool = false, // a lone greedy stream drafts its most every round, no rule (Model.pin_depth)
    adapt: bool = false, // fn-depth (Model.depth_adapt): a lone greedy stream's depth from adaptDepth (sampled: as before)
    family_costs: *const Table,
    shared_costs: *const Table,
    mtp_step_ms: f64,
    draft_step_ms: f64 = 0, // a shared round's draft past a stream's first (budgets price it)
    plain_guard: bool,
    node_probabilities: bool,
    granted_depth: bool = false, // node_probabilities: a stream drafts its last grant plus draft_slack, lone ones too
    confidence_floor: ?f64 = null,
    plain_streams: u32 = 0, // a shared round with this many streams or more drafts none (0: off; a family's switch)
    batch_rows: u32,
    batched_heads: bool = false, // one batch drafts every stream of a shared round (steps: the deepest stream's)
    row_cost: @import("row_cost.zig").RowCost = .{}, // what a row costs past shared_costs here, under k.learn_rows
    round_ms: Table = .{}, // a round's wall time by drafts, every stream's: what sampled streams price by
    overhead: std.ArrayList(Overhead) = .empty, // a shared round's ms past its forward, by streams (insertion order)
    greedy_ms: Table = .{}, // round_ms from greedy rounds alone: what greedy streams price by
    shared_rounds: u64 = 0,
    greedy_overhead: std.ArrayList(Overhead) = .empty, // overhead from rounds without a sampled stream
    // Rule.adapt's ledger (fn-depth review): a lone greedy round's time split at its drafting. adapt_verify by the drafts
    // the round verified (the round up to its head call), adapt_head by the depth its head call then drafted (the next
    // round's drafts), so a depth's cost is its own verify plus its own head chain, whatever depth follows it.
    adapt_verify: Table = .{},
    adapt_head: Table = .{},
    // fn-adapt3: the ledger's rounds, kept and left out (a part recorded a graph or ran eager), and the parts left out;
    // the server prints them at each greedy stream's release (the window's MEASURE)
    adapt_kept_rounds: u64 = 0,
    adapt_left_rounds: u64 = 0,
    adapt_left_verify: u64 = 0,
    adapt_left_head: u64 = 0,
    // fn-adapt3: lone greedy picks since home's verify part was last observed (k.adapt_home_every), rule-wide as the
    // ledger is: every stream prices from the same costs
    adapt_home_age: u64 = 0,

    shared_price: @import("shared_price.zig").Prices = .{},

    hold_order: []usize = &.{}, // reused hold ordering, at most batch_rows entries

    pub fn deinit(r: *Rule) void {
        r.shared_price.deinit(r.gpa);
        r.gpa.free(r.hold_order);
        r.row_cost.deinit(r.gpa);
        r.round_ms.deinit(r.gpa);
        r.overhead.deinit(r.gpa);
        r.greedy_ms.deinit(r.gpa);
        r.greedy_overhead.deinit(r.gpa);
        r.adapt_verify.deinit(r.gpa);
        r.adapt_head.deinit(r.gpa);
    }

    /// The drafts a stream may take a round: most_drafts, under the sampled cap for a sampled stream and the shared
    /// cap in a shared round (each 0: no cap, so a family that sets neither keeps most_drafts).
    pub fn mostFor(r: *const Rule, who: Who, shared: bool) u32 {
        var m = r.most_drafts;
        if (who.sampled and r.sampled_most > 0) m = @min(m, r.sampled_most);
        if (shared and r.shared_most > 0) m = @min(m, r.shared_most);
        return m;
    }

    pub fn rates(r: *Rule, who: Who) ![]f64 {
        if (who.state.* == null) {
            const n = @min(r.prior.len, @max(1, r.most_drafts));
            who.state.* = .{ .p = try r.gpa.dupe(f64, r.prior[0..n]) };
        }
        return who.state.*.?.p;
    }

    /// Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves toward whether it was kept.
    pub fn observeDepth(r: *Rule, who: Who, proposed: i64, accepted: i64) !void {
        const p = try r.rates(who);
        const n = @min(@max(proposed, 0), @as(i64, @intCast(p.len)));
        var j: i64 = 0;
        while (j < n) : (j += 1) {
            if (accepted < j) break;
            const hit: f64 = if (accepted > j) 1.0 else 0.0;
            const at: usize = @intCast(j);
            p[at] += r.k.depth_rate * (hit - p[at]);
        }
        if (r.adapt and !who.sampled) try r.observeAdapt(who, proposed, accepted);
    }

    /// Rule.adapt: the fast estimate's rates by depth (from the prior, as `p` starts), made at a stream's first use.
    fn adaptRates(r: *Rule, who: Who) ![]f64 {
        _ = try r.rates(who);
        const st = &who.state.*.?;
        if (st.q.len == 0) {
            const q = try r.gpa.alloc(f64, st.p.len);
            errdefer r.gpa.free(q); // q and seen are made together or not at all (observeAdapt indexes both)
            const seen = try r.gpa.alloc(u32, st.p.len);
            @memcpy(q, r.prior[0..st.p.len]);
            @memset(seen, 0);
            st.q = q;
            st.seen = seen;
        }
        return st.q;
    }

    /// Rule.adapt: draft j tried (drafts 1 .. j - 1 kept) moves q[j] by max(adapt_rate, 1 / (seen + adapt_prior_n)): a
    /// running mean over the prior's adapt_prior_n pseudo-rounds at first (a reply's first rounds move it fast), an
    /// exponential average of the recent rounds after (memory ~1 / adapt_rate rounds). Greedy streams only.
    fn observeAdapt(r: *Rule, who: Who, proposed: i64, accepted: i64) !void {
        const q = try r.adaptRates(who);
        const st = &who.state.*.?;
        const n = @min(@max(proposed, 0), @as(i64, @intCast(q.len)));
        var j: i64 = 0;
        while (j < n) : (j += 1) {
            if (accepted < j) break;
            const hit: f64 = if (accepted > j) 1.0 else 0.0;
            const at: usize = @intCast(j);
            const w = @max(r.k.adapt_rate, 1.0 / (@as(f64, @floatFromInt(st.seen[at])) + r.k.adapt_prior_n));
            q[at] += w * (hit - q[at]);
            st.seen[at] +|= 1;
        }
        st.full = proposed > 0 and accepted >= proposed;
        st.drafted = @max(proposed, 0);
    }

    /// Rule.adapt: a lone greedy round's ms at `drafts`: its verify part plus its head part, each the measured time at
    /// that depth (adapt_verify / adapt_head, cost_rate's average) when it ran, else its load-time model (the window
    /// cost for drafts + 1 rows; mtp_step_ms a draft) shifted by what the nearest measured depth took beyond its model
    /// (a round's fixed host and launch time, which the models leave out), so an untried depth is priced like the
    /// tried ones around it. null: no window cost at drafts + 1 rows.
    pub fn adaptCost(r: *Rule, drafts: i64, who: Who) !?f64 {
        _ = who;
        const verify = r.adaptPart(.verify, drafts) orelse return null;
        const head = r.adaptPart(.head, drafts) orelse return null;
        return verify + head;
    }

    const AdaptPart = enum { verify, head };

    fn adaptModel(r: *const Rule, part: AdaptPart, drafts: i64) ?f64 {
        return switch (part) {
            .verify => r.family_costs.get(drafts + 1),
            .head => r.mtp_step_ms * @as(f64, @floatFromInt(drafts)),
        };
    }

    fn adaptPart(r: *const Rule, part: AdaptPart, drafts: i64) ?f64 {
        const table = switch (part) {
            .verify => &r.adapt_verify,
            .head => &r.adapt_head,
        };
        const model = r.adaptModel(part, drafts) orelse return null;
        if (table.get(drafts)) |v| return v;
        var near_dist: i64 = std.math.maxInt(i64);
        var beyond: f64 = 0;
        for (table.slots, 0..) |slot, d| {
            const ms = slot orelse continue;
            const di: i64 = @intCast(d);
            if (di == 0) continue;
            const m = r.adaptModel(part, di) orelse continue;
            const dist = if (di > drafts) di - drafts else drafts - di;
            // the nearest measured depth; below before above on ties (slots ascend: the first of a tie is below)
            if (dist < near_dist) {
                near_dist = dist;
                beyond = ms - m;
            }
        }
        return model + beyond;
    }

    /// Rule.adapt's ledger, one lone greedy round (engine.familyRound): `verify_ms` its time up to its head call, for the
    /// `drafts` drafts it verified (0: a copy round's, not a head depth's: not kept); `head_ms` that head call's time,
    /// for the `head_depth` drafts it made (0: none drafted, absorb only). A stream's first round (the prefill-to-decode
    /// switch) is left out, as observeCost leaves it out.
    ///
    /// fn-adapt3: a part that ran unsteady (`unsteady`: the backend recorded a graph or ran a shape eager in it) is left
    /// out too. The ledger keeps a depth's cost until that depth runs again (blend: a depth's first observation is its
    /// cost outright), so fn-adapt2's window, with slot-keyed graphs recorded at each shape's first use (~15 ms a trunk
    /// step, ~3-5 ms a head chain), priced depths 4-5 (and home 3, from its nearest measured neighbour) at their
    /// recording rounds while depth 6, run every round, washed its own out: prose at depth 6 for nine replies.
    pub fn observeAdaptCost(r: *Rule, drafts: i64, verify_ms: f64, head_depth: i64, head_ms: f64, initializing: bool, unsteady: Unsteady) !void {
        if (!r.adapt or initializing) return;
        const verify = drafts > 0;
        const head = head_depth > 0;
        if (!verify and !head) return;
        const left_verify = verify and unsteady.verify;
        const left_head = head and unsteady.head;
        if (verify and !left_verify) {
            try r.blend(&r.adapt_verify, drafts, verify_ms);
            if (drafts == @max(r.k.adapt_home, 1)) r.adapt_home_age = 0;
        }
        if (head and !left_head) try r.blend(&r.adapt_head, head_depth, head_ms);
        r.adapt_left_verify += @intFromBool(left_verify);
        r.adapt_left_head += @intFromBool(left_head);
        if (left_verify or left_head) {
            r.adapt_left_rounds += 1;
            adaptMark(.ledger_left);
        } else {
            r.adapt_kept_rounds += 1;
            adaptMark(.ledger_kept);
        }
    }

    /// Rule.adapt: the fast estimate's expected tokens a ms at `drafts` (null: no window cost there, or none at all).
    fn adaptRate(r: *Rule, q: []const f64, drafts: i64, who: Who) !?f64 {
        const cost = (try r.adaptCost(drafts, who)) orelse return null;
        if (!(cost > 0)) return null;
        var expected: f64 = 1.0;
        var run: f64 = 1.0;
        var j: usize = 0;
        while (j < drafts) : (j += 1) {
            run *= if (j < q.len) q[j] else q[q.len - 1];
            expected += run;
        }
        return expected / cost;
    }

    /// Rule.adapt, a lone greedy stream: the depth with the most expected tokens a ms from the fast estimate and
    /// adaptCost, held at adapt_home unless it beats home's rate by adapt_margin; after a round that kept every draft it
    /// drafted, one deeper than that round (the rates past a depth move only when it runs) when that depth beats home
    /// by the margin too, else depth_probe_every's periodic probe one past the pick.
    ///
    /// fn-adapt2: on prose the rate is flat across depths 3-5 (each draft past 3 lands ~0.3 tokens for ~1.5 ms, the
    /// round's own rate), so a strict argmax over a ~5-round estimate wandered 2..7 and the unpriced step (a full
    /// accept, ~1 round in 3 at depth 3-4) ratcheted 3 -> 4 -> 5 -> 6 with no price at all: the depth window's prose
    /// topics drafted 3.76 deep for +0.21 tokens a round and -0.69 % tok/s. On code and tool output deeper pays by
    /// 10-25 % a step, far past the margin.
    fn adaptDepth(r: *Rule, who: Who, most: i64) !i64 {
        const q = try r.adaptRates(who);
        var best: i64 = 1;
        var best_rate: f64 = -1.0;
        var expected: f64 = 1.0;
        var run: f64 = 1.0;
        var d: i64 = 1;
        while (d <= most) : (d += 1) {
            const cost = (try r.adaptCost(d, who)) orelse break;
            const at: usize = @intCast(d - 1);
            run *= if (at < q.len) q[at] else q[q.len - 1];
            expected += run;
            if (cost > 0 and expected / cost > best_rate) {
                best = d;
                best_rate = expected / cost;
            }
        }
        const st = &who.state.*.?;
        st.rounds += 1;
        r.adapt_home_age +|= 1;
        // home's rate: another depth must beat it by the margin (null: home unpriced, the strict argmax as before)
        const home = @min(@max(r.k.adapt_home, 1), most);
        const home_rate = try r.adaptRate(q, home, who);
        const bar: ?f64 = if (home_rate) |h| (1.0 + r.k.adapt_margin) * h else null;
        if (bar) |b| if (best != home and best_rate < b) {
            best = home;
            best_rate = home_rate.?;
            adaptMark(.home_held);
        };
        // fn-adapt3: home's cost refreshed: the pick left home and home's verify part has gone adapt_home_every picks
        // unobserved. The ledger moves a depth only when it runs and the probe goes one deeper only, so without this
        // a home cost that came out high (a slow round, a recording) is never measured again and every depth beats it
        if (r.k.adapt_home_every > 0 and best != home and r.adapt_home_age >= r.k.adapt_home_every) {
            r.adapt_home_age = 0;
            st.full = false;
            st.last = home;
            adaptMark(.home_probe);
            adaptMark(.pick);
            return home;
        }
        // the full-accept step's base is the depth that round actually tried (st.drafted): a copy override, a root
        // copy, a shared round's budget or the draft room can draft fewer than the rule's last pick
        var stepped = false;
        if (st.full and st.drafted >= best and st.drafted < most) {
            const next = st.drafted + 1;
            var pays = true;
            if (r.k.adapt_priced_step) if (bar) |b| {
                const nr = try r.adaptRate(q, next, who);
                pays = nr != null and nr.? >= b;
            };
            if (pays) {
                best = next;
                stepped = true;
                adaptMark(.full_deeper);
            } else adaptMark(.full_unpaid);
        }
        // a step takes the place of the probe (as in fn-depth); an unpaid step leaves the round to it
        if (!stepped and best < most and st.rounds % r.k.depth_probe_every == 0) best += 1;
        st.full = false;
        st.last = best;
        adaptMark(.pick);
        if (best > 3) adaptMark(.deep);
        return best;
    }

    /// Round times by depth: the stream's own under `plain_guard`, else greedy rounds' for a greedy stream.
    fn costs(r: *Rule, who: ?Who) !*Table {
        const w = who orelse return &r.round_ms;
        if (!r.plain_guard) return if (w.sampled) &r.round_ms else &r.greedy_ms;
        _ = try r.rates(w);
        const st = &w.state.*.?;
        if (st.ms == null) st.ms = .{};
        return &st.ms.?;
    }

    /// A stream's first round carries the prefill-to-decode switch: its time stays out of the costs.
    pub fn observeCost(r: *Rule, drafts: i64, ms: f64, initializing: bool, who: ?Who) !void {
        if (drafts < 0 or (drafts == 0 and !r.plain_guard) or initializing) return;
        const table = try r.costs(who);
        try r.blend(table, drafts, ms);
        if (table == &r.greedy_ms) try r.blend(&r.round_ms, drafts, ms); // a greedy round counts for every stream too
    }

    fn blend(r: *Rule, table: *Table, drafts: i64, ms: f64) !void {
        const before = table.get(drafts);
        try table.put(r.gpa, drafts, if (before) |b| b + r.k.cost_rate * (ms - b) else ms);
    }

    /// Measured round time when there is one, else the load-time forward cost plus head steps.
    pub fn roundCost(r: *Rule, drafts: i64, who: ?Who) !?f64 {
        const table = try r.costs(who);
        if (table.get(drafts)) |v| return v;
        const forward = r.family_costs.get(drafts + 1) orelse return null;
        var modeled = forward + r.mtp_step_ms * @as(f64, @floatFromInt(drafts));
        if (r.plain_guard) {
            // untimed: its model plus the least time a row of a timed round took beyond its model
            var least: ?f64 = null;
            for (table.slots, 0..) |slot, d| {
                const ms = slot orelse continue;
                const fc = r.family_costs.get(@intCast(d + 1)) orelse continue;
                const beyond = (ms - fc - r.mtp_step_ms * @as(f64, @floatFromInt(d))) / @as(f64, @floatFromInt(d + 1));
                least = if (least) |l| (if (beyond < l) beyond else l) else beyond;
            }
            const floor = least orelse 0.0;
            modeled += @as(f64, @floatFromInt(drafts + 1)) * (if (floor > 0.0) floor else 0.0);
        }
        return modeled;
    }

    /// The most expected tokens a ms, probing one depth farther every `depth_probe_every` rounds.
    pub fn depth(r: *Rule, who: Who) !i64 {
        const most = @min(@as(i64, r.mostFor(who, false)), @max(1, who.draft_room - 1));
        if (most <= 0) return 0;
        if (r.adapt and !who.sampled and (r.pin_most or (r.confidence_floor != null and !r.k.floor_rates) or r.plain_guard or r.family_costs.empty())) adaptMark(.fallback);
        if (r.pin_most and !who.sampled) return most;
        if (r.confidence_floor != null and !who.sampled and !r.k.floor_rates) return most;
        if (r.adapt and !who.sampled and !r.plain_guard and !r.family_costs.empty()) return r.adaptDepth(who, most);
        const p = try r.rates(who);
        if (r.family_costs.empty()) {
            const want: i64 = if (p[0] < 0.8) 1 else if (p[0] < 0.9) 2 else 3;
            return @max(1, @min(most, want));
        }
        var best: i64 = 1;
        var best_rate: f64 = -1.0;
        if (r.plain_guard) {
            if (try r.roundCost(0, who)) |plain| {
                if (plain != 0.0) { // a draft must beat plain by plain_margin: estimates near the line are noise
                    best = 0;
                    best_rate = r.k.plain_margin / plain;
                }
            }
        }
        var expected: f64 = 1.0;
        var run: f64 = 1.0;
        var d: i64 = 1;
        while (d <= most) : (d += 1) {
            const cost = (try r.roundCost(d, who)) orelse break;
            const at: usize = @intCast(d - 1);
            run *= if (at < p.len) p[at] else p[p.len - 1];
            expected += run;
            if (expected / cost > best_rate) {
                best = d;
                best_rate = expected / cost;
            }
        }
        const st = &who.state.*.?;
        st.rounds += 1;
        if (best == 0) return @intFromBool(r.probePlain(st));
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        if (best < most and st.rounds % r.k.depth_probe_every == 0) best += 1;
        return best;
    }

    /// One draft after `wait` plain rounds in a row; each probe doubles the wait until drafting wins again.
    fn probePlain(r: *Rule, st: *State) bool {
        st.plain = (st.plain orelse 0) + 1;
        const wait = st.wait orelse r.k.depth_probe_every;
        if (st.plain.? < wait) return false;
        st.plain = 0;
        st.wait = @min(2 * wait, r.k.plain_wait_most);
        return true;
    }

    /// Drafts past a grant: none when it stopped short of the held drafts (the width did not bind), else grant_slack.
    fn slack(r: *const Rule, who: Who) i64 {
        return if (who.grant_short) r.k.short_slack else r.k.grant_slack;
    }

    /// The last grant plus its slack (the deepest chain before any); after a grant of none, a probe of draft_slack.
    fn grantDepth(r: *Rule, who: Who) !i64 {
        const most = @min(@as(i64, r.mostFor(who, false)), @max(1, who.draft_room - 1));
        const granted = who.granted orelse return most;
        _ = try r.rates(who);
        const st = &who.state.*.?;
        if (granted == 0) return if (!r.plain_guard or r.probePlain(st)) @min(most, r.k.draft_slack) else 0;
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        return @min(most, @as(i64, granted) + r.slack(who));
    }

    /// Python `_head_depth`: the next round's head drafts for a stream (0 when forced, 1 or none with a copy ahead).
    pub fn headDepth(r: *Rule, who: *const Who, budget: ?i64, probe: Probe) !i64 {
        const d: i64 = if (who.finished) 0 else if (budget) |b| b else if (r.granted_depth)
            try r.grantDepth(who.*)
        else if (r.node_probabilities and !((who.sampled or r.k.floor_rates) and r.confidence_floor != null))
            @min(@as(i64, r.mostFor(who.*, false)), @max(1, who.draft_room - 1))
        else
            try r.depth(who.*);
        if (r.adapt and !who.sampled and !who.finished and budget == null and (r.granted_depth or r.node_probabilities)) adaptMark(.fallback);
        if (who.forced) return 0;
        if (d != 0 and probe.copy(probe.ptr, who)) {
            if (r.adapt and !who.sampled and budget == null) adaptMark(.copy_override);
            return @intFromBool(!r.k.copy_first);
        }
        return d;
    }

    /// A shared hold pads every block to its deepest: depths cut so the drafting streams' blocks fit `rows` (one pass).
    pub fn capPass(out: []i64, rows: u32) void {
        var n: i64 = 0;
        for (out) |d| n += @intFromBool(d > 0);
        if (n == 0) return;
        const most = @max(1, @divFloor(@as(i64, rows), n));
        for (out) |*d| d.* = @min(d.*, most);
    }

    /// Granted holds kept, most expected drafts a row first, while they raise the next round's expected tokens a ms.
    pub fn payHolds(r: *Rule, whos: []const Who, sampled: bool, out: []i64) !void {
        return r.payHoldsFor(whos, sampled, out, whos.len);
    }

    pub fn payHoldsFor(r: *Rule, whos: []const Who, sampled: bool, out: []i64, total_streams: usize) !void {
        if (whos.len > r.batch_rows) return error.BadHoldStreamCount;
        if (r.hold_order.len == 0) r.hold_order = try r.gpa.alloc(usize, r.batch_rows);
        const order = r.hold_order[0..whos.len];
        var m: usize = 0;
        var probes: usize = 0; // a probe after a grant of none keeps its hold: it measures the stream again
        var deepest: i64 = 0;
        for (whos, out, 0..) |w, d, i| {
            if (d <= 0) continue;
            if (w.granted == @as(?u32, 0)) {
                probes += 1;
                deepest = @max(deepest, d);
            } else {
                order[m] = i;
                m += 1;
            }
        }
        if (m == 0) return;
        const Ctx = struct {
            r: *Rule,
            whos: []const Who,
            fn less(c: @This(), x: usize, y: usize) bool {
                const gx = c.r.gainOf(c.whos[x]) catch 0;
                const gy = c.r.gainOf(c.whos[y]) catch 0;
                return gx * rowsOf(c.whos[y]) > gy * rowsOf(c.whos[x]) or (gx * rowsOf(c.whos[y]) == gy * rowsOf(c.whos[x]) and x < y);
            }
        };
        std.mem.sort(usize, order[0..m], Ctx{ .r = r, .whos = whos }, Ctx.less);
        const paired = r.sharedPrice(total_streams, sampled);
        const streams = if (paired != null) total_streams else whos.len;
        const fixed = if (paired) |p| p.fixed else r.fixedMs(streams, sampled);
        var rows: f64 = @floatFromInt(streams);
        var tokens = rows;
        const plain = r.shared_costs.get(@intCast(streams)) orelse return;
        const probe_ms = if (probes > 0) holdMs(r.k.hold_costs, probes, deepest) else 0;
        var best = tokens / (plain + (if (paired) |p| p.plain else fixed) + probe_ms);
        var keep: usize = 0;
        for (order[0..m], 1..) |i, k| {
            rows += rowsOf(whos[i]);
            tokens += try r.gainOf(whos[i]);
            deepest = @max(deepest, out[i]);
            const verify = r.shared_costs.get(@intFromFloat(@ceil(rows))) orelse break;
            const extra = (if (paired) |p| p.row else r.row_cost.extraMs(streams, sampled)) * (rows - @as(f64, @floatFromInt(streams)));
            const now = tokens / (verify + (if (extra < 0) @max(extra, plain - verify) else extra) + fixed + holdMs(r.k.hold_costs, k + probes, deepest));
            if (now > best) {
                best = now;
                keep = k;
            }
        }
        for (order[keep..m]) |i| out[i] = 0;
    }

    /// The drafts a granted stream's next round is expected to keep: its last grant's, or its first draft's rate.
    fn gainOf(r: *Rule, w: Who) !f64 {
        if (w.gain) |g| if (w.granted != null) return g;
        return (try r.rates(w))[0];
    }

    fn rowsOf(w: Who) f64 {
        return @floatFromInt(@max(1, w.granted orelse 1));
    }

    /// Head drafts for the streams of a shared round, sized by allocation over their chain chances.
    pub fn budgets(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64) !void {
        return r.budgetsFor(whos, probe, sampled, out, whos.len);
    }

    /// Non-head streams still contribute their plain rows to a shared round's width and exact-count price.
    pub fn budgetsFor(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64, total_streams: usize) !void {
        const paired = r.sharedPrice(total_streams, sampled);
        const streams = if (paired != null) total_streams else whos.len;
        // drafts lose here: none asked, no head pass
        if (r.plain_streams > 0 and whos.len >= r.plain_streams) return @memset(out, 0);
        if (r.confidence_floor != null) {
            for (whos, out) |*w, *o| o.* = try r.headDepth(w, null, probe);
            return;
        }
        if (r.node_probabilities) {
            for (whos, out) |*w, *o| {
                const inner = try r.headDepth(w, null, probe);
                const granted: i64 = if (w.granted) |g| g else r.most_drafts;
                o.* = if (r.granted_depth) inner else try r.headDepth(w, @min(inner, granted + r.k.draft_slack), probe);
            }
            if (r.granted_depth) capPass(out, r.batch_rows);
            if (r.granted_depth and r.k.hold_costs.len > 0) try r.payHoldsFor(whos, sampled, out, total_streams);
            return;
        }
        const most = try r.gpa.alloc(i64, whos.len);
        defer r.gpa.free(most);
        const probs = try r.gpa.alloc([]f64, streams);
        @memset(probs, &.{});
        defer r.gpa.free(probs);
        var made: usize = 0;
        defer for (probs[0..made]) |p| r.gpa.free(p);
        for (whos, most, probs[0..whos.len]) |w, *m, *p| {
            m.* = @min(@as(i64, r.mostFor(w, true)), @max(1, w.draft_room - 1));
            p.* = try alloc.chainProbabilities(r.gpa, try r.rates(w), @intCast(m.*));
            made += 1;
        }
        const ones = try r.gpa.alloc(u32, streams);
        defer r.gpa.free(ones);
        @memset(ones, 1);
        const head: alloc.HeadCost = .{ .step_ms = r.sharedStepMs(), .batched = r.batched_heads, .row_ms = r.row_cost.extraMs(whos.len, sampled), .least_rows = r.row_cost.leastRows(whos.len, sampled) };
        const all_counts = if (paired) |p|
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, p.fixed, r.row_cost.capRows(streams, sampled, @max(streams, r.batch_rows)), .{ .plain_ms = p.plain, .step_ms = r.sharedStepMs(), .extra_step_ms = r.draft_step_ms, .batched = r.batched_heads and pricedBatched(), .row_ms = p.row, .least_rows = r.row_cost.leastRows(streams, sampled) })
        else if (r.draft_step_ms != 0)
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, r.overheadMs(whos.len, sampled), r.row_cost.capRows(whos.len, sampled, @max(whos.len, r.batch_rows)), .{ .step_ms = r.draft_step_ms, .batched = r.batched_heads and pricedBatched(), .free_first = true, .row_ms = r.row_cost.extraMs(whos.len, sampled), .least_rows = head.least_rows })
        else
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, r.fixedMs(whos.len, sampled), r.row_cost.capRows(whos.len, sampled, @max(whos.len, r.batch_rows)), head);
        defer r.gpa.free(all_counts);
        const counts = all_counts[0..whos.len];
        if (streams == whos.len) r.probeShared(whos, most, counts);
        if (r.plain_guard) {
            // no draft where none pays; a probe after a growing run of plain rounds
            for (whos, counts) |w, *c| {
                const st = &w.state.*.?;
                st.rounds += 1;
                if (c.* != 0) {
                    st.plain = 0;
                    st.wait = r.k.depth_probe_every;
                } else c.* = @intFromBool(r.probePlain(st));
            }
            for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @as(i64, c)), probe);
            return;
        }
        for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @max(1, @as(i64, c))), probe);
    }

    // One extra offered row, rotating streams; the normal window allocator still prices and trims it.
    fn probeShared(r: *Rule, whos: []const Who, most: []const i64, counts: []u32) void {
        r.shared_rounds +%= 1;
        const every = r.k.depth_probe_every;
        if (whos.len == 0 or every == 0 or r.shared_rounds % every != 0) return;
        var rows: u64 = whos.len;
        for (counts) |c| rows += c;
        if (rows >= @max(whos.len, r.batch_rows)) return;
        const first: usize = @intCast((r.shared_rounds / every -% 1) % whos.len);
        for (0..whos.len) |offset| {
            const i = (first + offset) % whos.len;
            if (whos[i].finished or whos[i].forced or counts[i] == 0 or counts[i] >= most[i]) continue;
            counts[i] += 1;
            return;
        }
    }

    /// Independent plain price and the row slope from a plain/drafted pair, at this exact count and mode.
    pub fn sharedPrice(r: *const Rule, streams: usize, sampled: bool) ?@import("shared_price.zig").Price {
        if (streams < 2 or !r.plain_guard or r.confidence_floor != null) return null;
        var price = r.shared_price.price(streams, sampled, r.row_cost.extraMs(streams, sampled)) orelse return null;
        // The independent plain point owns the intercept; row learning owns the signed, noise-tested slope.
        if (r.k.learn_rows) price.row = r.row_cost.extraMs(streams, sampled);
        return price;
    }

    /// Held drafts have already run; every verify option retains the round's same head fixed cost.
    pub fn verifyPrice(r: *const Rule, streams: usize, sampled: bool) ?@import("shared_price.zig").Price {
        var price = r.sharedPrice(streams, sampled) orelse return null;
        const head = if (r.nearest(streams, sampled)) |o| o.head else 0;
        price.plain += head;
        price.fixed += head;
        return price;
    }

    /// Only completed timed shared rounds advance this count/mode's calibration clock.
    pub fn observeShared(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64, plain: bool, calibration: bool) !void {
        try r.observeSharedPrice(streams, rows, ms, sampled, head_ms, plain, calibration);
        try r.observeOverhead(streams, rows, ms, sampled, head_ms);
    }

    /// The independent residual uses the same batching policy as next-draft allocation.
    pub fn observeSharedPrice(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64, plain: bool, calibration: bool) !void {
        if (streams > 1 and r.plain_guard and r.confidence_floor == null) {
            const residual = if (r.shared_costs.get(@intCast(rows))) |forward| ms - forward - head_ms else std.math.nan(f64);
            try r.shared_price.observe(r.gpa, streams, rows, residual, sampled, plain, calibration);
        }
    }

    /// A shared round's ms beyond its forward at this many streams (the nearest measured count, first seen on ties).
    pub fn overheadMs(r: *const Rule, streams: usize, sampled: bool) f64 {
        const o = r.nearest(streams, sampled) orelse return 8.0;
        return o.ms + o.head;
    }

    /// overheadMs without the head steps the measured rounds drafted.
    pub fn fixedMs(r: *const Rule, streams: usize, sampled: bool) f64 {
        const o = r.nearest(streams, sampled) orelse return 8.0;
        return o.ms;
    }

    fn nearest(r: *const Rule, streams: usize, sampled: bool) ?Overhead {
        const list = if (sampled) r.overhead.items else r.greedy_overhead.items;
        if (list.len == 0) return null;
        var best = list[0];
        for (list[1..]) |o| {
            if (distance(o.streams, streams) < distance(best.streams, streams)) best = o;
        }
        return best;
    }

    /// Shared pricing can retain a family policy while lone rounds use a measured head step.
    pub fn sharedStepMs(r: *const Rule) f64 {
        return r.k.shared_step_ms orelse r.mtp_step_ms;
    }

    /// The modeled time of a shared round's head steps for the depths it drafted.
    pub fn headMs(r: *const Rule, depths: []const i64) f64 {
        return r.headCost(depths, r.batched_heads);
    }

    pub fn pricedHeadMs(r: *const Rule, depths: []const i64) f64 {
        return r.headCost(depths, r.batched_heads and pricedBatched());
    }

    fn headCost(r: *const Rule, depths: []const i64, batched: bool) f64 {
        var steps: i64 = 0;
        for (depths) |d| steps = if (batched) @max(steps, d) else steps + d;
        return r.sharedStepMs() * @as(f64, @floatFromInt(steps));
    }

    /// `sampled`: the round drew keyed samples, so it counts for sampled streams' overhead alone; `head_ms` its drafts.
    pub fn observeOverhead(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64) !void {
        const forward = r.shared_costs.get(@intCast(rows)) orelse return;
        if (r.k.learn_rows) try r.row_cost.observe(r.gpa, streams, rows, ms - forward - head_ms, sampled);
        // rows the table underprices are no fixed cost: called fixed, they would make the next draft look cheaper
        const row_ms = r.row_cost.extraMs(streams, sampled);
        // no fit yet: a wide round's excess may be its rows, and adding it to the overhead draws the next round wider
        if (r.k.learn_rows and streams > 1 and row_ms == 0 and rows > streams) return;
        const paid = alloc.rowTerm(r.shared_costs, true, .{ .row_ms = row_ms }, rows, streams);
        const extra = if (ms - forward - paid > 0.0) ms - forward - paid else 0.0;
        const fixed = if (extra - head_ms > 0.0) extra - head_ms else 0.0;
        try r.addOverhead(&r.overhead, streams, fixed, extra - fixed);
        if (!sampled) try r.addOverhead(&r.greedy_overhead, streams, fixed, extra - fixed);
    }

    fn addOverhead(r: *Rule, list: *std.ArrayList(Overhead), streams: u32, fixed: f64, head: f64) !void {
        for (list.items) |*o| {
            if (o.streams == streams) {
                o.ms = o.ms + 0.2 * (fixed - o.ms);
                o.head = o.head + 0.2 * (head - o.head);
                return;
            }
        }
        try list.append(r.gpa, .{ .streams = streams, .ms = fixed, .head = head });
    }
};

fn distance(a: u32, b: usize) usize {
    const x: usize = a;
    return if (x > b) x - b else b - x;
}

test {
    _ = @import("depth_test.zig");
    _ = @import("shared_price_test.zig");
    _ = @import("shared_verify_price_test.zig");
    _ = @import("shared_warm_price_test.zig");
    _ = @import("shared_calibration_test.zig");
    _ = @import("shared_warmup_test.zig");
    _ = @import("shared_head_price_test.zig");
    _ = @import("shared_price_learning_test.zig");
}

test {
    _ = @import("shared_step_test.zig");
}

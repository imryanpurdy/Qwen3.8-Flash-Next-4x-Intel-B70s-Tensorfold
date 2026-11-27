//! Depth policy and shared draft prices supplied by a model.
pub const Constants = struct {
    shared_step_ms: ?f64 = null, // a shared round's head step, when it differs from the lone price

    depth_rate: f64 = 0.15, // weight of the newest round in a depth's acceptance
    learn_rows: bool = false, // shared_costs came from another machine: learn what a row costs here
    depth_probe_every: u64 = 8, // rounds between probes one depth deeper
    // Rule.adapt: the newest round's weight in the fast estimate at least: a running mean over a depth's first ~18
    // observations, then ~20 rounds' memory (fn-adapt2; fn-depth's 0.2, ~5 rounds, let one lucky run of prose tip a
    // depth whose rate differs from its neighbours' by 1-2 %)
    adapt_rate: f64 = 0.05,
    adapt_prior_n: f64 = 2.0, // Rule.adapt: the prior counts as this many rounds while a depth has few of its own
    // Rule.adapt (fn-adapt2): the depth a lone greedy stream holds unless another beats its expected tokens a ms by
    // adapt_margin (today's default depth: measured every round, so its rate is the least noisy); the full-accept step
    // goes one deeper only when that depth beats it by the margin too. adapt_margin 0 with adapt_priced_step false is
    // fn-depth's rule (strict argmax, an unpriced step).
    adapt_home: i64 = 3,
    adapt_margin: f64 = 0.03,
    adapt_priced_step: bool = true,
    // Rule.adapt (fn-adapt3): the lone greedy picks between home-cost refreshes at most. The ledger keeps a depth's cost
    // until that depth runs again, and probes go one deeper only, so a home depth the rule left kept whatever its last
    // rounds cost (fn-adapt2's window: a recording-time cost at depths 3-5 held prose at depth 6 for nine replies). When
    // the pick is not home and home's verify part has not been observed for this many picks, the round drafts at home
    // (PATH-RAN lanes_adapt_home_probe). 0: never (fn-adapt2's rule).
    adapt_home_every: u64 = 64,
    cost_rate: f64 = 0.2, // weight of the newest round in a depth's measured time
    plain_margin: f64 = 1.05, // a drafted depth must beat plain rounds' tokens a ms by this much
    plain_wait_most: u64 = 128, // plain rounds between probes at most
    draft_slack: i64 = 2, // drafts a stream offers past what its last shared round granted it
    grant_slack: i64 = 1, // granted depths: drafts past a grant that verified every draft the stream held
    short_slack: i64 = 0, // granted depths: drafts past a grant that left some of them unverified
    copy_first: bool = false, // a copy ahead takes the next round whole: the head drafts none for it (else one)
    floor_rates: bool = false, // under a confidence floor a greedy stream keeps its rates' depth too (else it drafts the most)
    hold_costs: []const @import("hold_price.zig").HoldCost = &.{}, // a drafter's own hold pass by blocks and depth: granted holds must pay for it
};

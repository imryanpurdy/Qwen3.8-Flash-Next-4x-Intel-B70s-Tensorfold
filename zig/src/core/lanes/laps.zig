//! Lap marks for a backend's round breakdown (Flash-Next's TF_FLASH_TIMING=2): the lane host's loop and the round
//! loop name the phase they enter; a backend that times its rounds sets `hook` before the host starts, and its own
//! calls (verify, draft, keep, prompt steps) mark theirs. Unset (every other backend, and by default) a mark is one
//! load and a branch. Marks come from the engine thread only.
pub const Lap = enum(u8) {
    // the lane host's default loop (lane_host.zig run)
    loop, // its top: cancels, memory pressure, disk and score answers, learn refusals
    admit, // admitOne until none
    fill_host, // fill.run around the prompt steps (the steps themselves: `fill`)
    sweep_host, // the core's sweep before a round
    deliver, // deliverPending: each request's new tokens to its mailbox
    status, // noteLive, the closing and idle checks
    idle, // waiting for an arrival (no stream decodes)
    reclaim, // lone.reclaim
    // the round loop (Engine.step, shared_round.zig)
    step, // its start: the live list, a pipelined stream's landing
    turns, // takeTurns
    plan, // each stream's window plan
    allocate, // the shared draft allocation
    constrain, // grammars
    build, // the windows
    conclude, // each window's accept and commit
    budgets, // the draft depths
    keep_call, // around backend.keep
    observe, // the cost and price updates
    sweep, // trail, sweep, state after the round
    // the backend's own
    pre, // verify's start: settle, pool spills, window rows
    verify, // the forward (runner.verifyMulti)
    post, // verify's picks: device ids, host draws, masks
    draft, // the MTP head (runner.drafts)
    keep, // keepPaths (and settle's)
    fill, // a prompt step or whole prompt (prefillStepFn, prefillFn)
    cache, // a prompt-cache save inside a prompt pass
    release, // a stream's slot handed back
    queue, // a one-row step outside a shared round
    first, // a prompt's first draw
    other, // before the first mark
};

pub const Hook = struct { ctx: *anyopaque, f: *const fn (ctx: *anyopaque, lap: Lap) void };

/// The timing backend's clock (null: marks do nothing).
pub var hook: ?Hook = null;

pub inline fn mark(l: Lap) void {
    if (hook) |h| h.f(h.ctx, l);
}

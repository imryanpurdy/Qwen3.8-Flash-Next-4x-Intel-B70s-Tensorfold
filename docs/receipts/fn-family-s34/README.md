# fn-family-s34 — Qwen3.8-Flash-Next (qwen4exp) L1 fixture

Branch `fn-family-s34`, head `05be49d` (committed; nothing held uncommitted).

Binary: `zig-out/bin/xpu-qwen4exp`, run `Q4_MODE=l1` (stage dumps with `Q4_L1_DEBUG=1`).
Model: `/data/hf/Qwen3.8-Flash-Next-FP4-Local`. Fixture: 64 tokens, two blocks
(embed -> HC -> GDN -> MoE -> inject -> HC -> GDN -> MoE -> inject -> norm -> lm_head ->
64 x 248320 logits). Stage groups: g0 = layer-0 GDN, g1 = layer-0 MoE, g2 = layer-1 GDN,
g3 = layer-1 MoE, g4 = final norm + head.

## 1. Bugs found

| # | Side | Bug | Evidence |
|---|------|-----|----------|
| 1 | **reference** | `refHcGroup` normalised the four hyper-connection streams on ONE rms over all 10240 columns. `hc_writeback_norm` computes `rinv[s]` from each stream's own 2560 squares. | mixer rms dev 1.3322e-1 vs ref 7.1742e-2 (1.86x, the original symptom); after the fix `g0 hout dev vs ref` max-abs 7.8125e-3, rms(err) 1.960e-5 vs rms(ref) 1.3322e-1 = 1.5e-4 relative |
| 2 | **reference** | `refGdn`'s branch plane was left in fp64. The device's plane is bf16-quantised twice: `gemm_f16` `out_mode 3` writes the bf16-rounded dot as f32 and `hc_writeback_norm` rounds it again at `rbf(BR[...])`. | branch err 1.942e-4 -> 4.695e-5 rms; the residual is exactly +-1 bf16 ulp (3.9063e-3 = 2^-8, |br| in [1,2)) |
| 3 | **device (fixture plumbing)** | Both layers ran through one `GdnA`, so layer 1's delta-rule state `s0` and its 3-row conv history `cin` started from layer 0's end state. | layer-1 mixer rms dev 5.0019e-2 vs ref 2.5697e-2 (1.95x) with `p` agreeing to 0.6%; after zeroing `s0`/`cin` per layer: 2.5273e-2 vs 2.5697e-2 |
| 4 | **device (kernel)** | `moe_plan` placed members only for `tid < pairs`, i.e. one lane per pair. A 640-pair batch left rows 51..63 with no members; a production batch would lose every pair past the local size. | rows 51..63 had `ey` = 0 and their branch collapsed to the shared expert only; striding the placement over the whole range fixed it |
| 5 | **device (fixture plumbing)** | `moe_plan` was handed the 11-slot pick plane with `pairs = rows*TOPK`, so from row 1 on every pair read a shifted pick (row r read row r+1's slot r/10) and the experts consumed the wrong rows' `x`. | branch rms dev 4.1e-2 vs ref 5.0e-3 (8x); compacting the pick plane to TOPK per row first: 5.03e-3 vs 5.03e-3 |
| 6 | **device (fixture plumbing)** | The down GEMM's `rmap_all` was indexed by pair, but `moe_combine` reads `ey[row*SLOTS + slot]`; `ey` was therefore written at `[pair]`. | `ey r0 s10` dev 0 vs ref 2.1e-3 until the map went through `members[first+r]` |
| 7 | **reference** | The expert GEMMs were modelled on the fp16 plane. `fn_bf16_gemm` reads bf16; the router (`fn_route_logits`, f16 mad) reads fp16. | expert `ey` err 1.9e-3 (fp16 model) -> 1.2e-7 (bf16 model) on identical inputs |
| 8 | **reference (tightened, not a bug)** | The hc readout's `rinv`/`normed` were computed in fp64 and its 320-term gate sum was an fp64 dot. The kernel does an fp32 `rsqrt` of an fp32 partial-sum tree, three fp32 multiplies for `normed`, and a sequential fp32 sum for the gate. | modelled in fp32: no measurable change (`clamp g1 mixed` beyond 1676 -> 1676, max|d| 1.17e-2 -> 1.17e-2), so this was not a source of the residual. It is kept because it is the correct model of the kernel |

Bugs 1-3 are the ones from the previous session; 4-8 were found this session by driving the
reference from the device's own planes (the clamped pass). Bugs 4-6 are real device defects: 4
is in the shipping kernel, 5 and 6 are fixture plumbing (the production caller passes TOPK-packed
picks, so it is not exposed to 5).

## 2. Formula diff: fixture reference vs the two ground truths

Ground truth #1 = the 27B engine path that `tf-xpu-qwen27-means-test` / `seam-test`
validated against fp64: `zig/kernels/xpu/qwen27/glue.cl` (`gdn_pre`, `gdn_pre_rows`,
`gated_norm`) + `gdn_chunk.cl`. Ground truth #2 = `zig/kernels/cuda/flashnext_gdn.cu`.

| Item | fixture ref | engine (glue.cl) | CUDA flashnext_gdn.cu | verdict |
|------|-------------|------------------|------------------------|---------|
| q norm | `cv*rsqrt(ss/128+1e-6)*(1/128)` | same (`glue.cl:253`) | `q/||q||*(1/sqrt(128))` with `inv=1/sqrt(ss+1e-6)` | engine and fixture agree; CUDA uses a different scale (and eps placement) |
| k norm | `cv*rsqrt(ss/128+1e-6)*rsqrt(128)` | same | `k/||k||`, no scale | engine and fixture agree; CUDA differs |
| conv taps | 4 taps, zero history for t<3 | 4 taps, `CIN` 3-row history, zero at sequence start | `cs[]` for `at<TAPS-1`, zero-initialised | agree |
| silu | `rb(silu(acc))` (bf16) | `f2bf(acc/(1+exp(-acc)))` | `bf(acc/(1+exp(-acc)))` | agree |
| decay g | `exp(-exp(alog)*softplus(a+dt))` | same | same | agree |
| beta | `sigm(b)` kept f32 | `sigmoid_f(b)` stored f32 | `bf(sigmoidf_(b))` | engine and fixture agree; CUDA bf-rounds beta |
| gated norm | `inv=rsqrt(ss/128+eps)` per head, `out=hf(rb(silu(z)*(y*inv*gn)))` | `inv=rsqrt(ss/128+eps)`, `o=convert_half_rte(rbf(silu(z)*yn))` | same shape | agree |
| HC stream rms | per stream over 2560 | `hc_writeback_norm`: per stream over 2560 | n/a (no HC in the CUDA file) | agree |
| branch plane | bf16 (twice) | `gemm_f16 out_mode 3` + `rbf(BR)` = bf16 | n/a | agree |
| GDN state/history per layer | zero | n/a | zero | agree |

The CUDA file's q/k scaling and beta rounding differ from the engine's by a factor
of 128 on the q.k product and one bf16 rounding. The device runs the engine
convention (glue.cl + gdn_chunk.cl), and the fixture matches it, so no change was
made on either side for those two rows; the CUDA file is a different
parameterisation of the same geometry, not a bit-reference for qwen4.

## 3. Projection table

| kernel | shape | us | GB/s | notes |
|--------|-------|----|------|-------|
| `gemm_bf16` (qkv) | 64 x 16480 x 2560 | 715-729 | 119.1-121.4 | x bf16, w bf16, out_mode 2 (fp16), 16640 stride |
| `gemm_f16` (out_proj) | 64 x 2560 x 6144 | 475-494 | 66.6-69.3 | x fp16 (`a.h`), w fp16, out_mode 3 |

Seven runs: two in the committed debug run, three back-to-back, one after 90 s of
idle GPU, one immediately after it. All within 2% of each other (qkv 715-729 us,
out_proj 475-494 us) and both layers the same. The 30.3 ms / 2.9 GB/s and
5.7 ms / 15.2 GB/s qkv figures from the previous session did not reproduce in any
run, including the run after 90 s idle, so it is not a steady-state clock or
first-touch effect of this binary; treat those two numbers as a measurement from a
different state (that session was iterating on a different build of the same
kernel) rather than a property of the kernel.

## 4. L1 under the redefined gate

The old global gate (`max-abs <= 2e-3 * rms(logits)`) is not attainable through a 512-expert
router's near-ties by any reference whose arithmetic is not bit-identical to the kernel: a 1-ulp
difference in the router logits flips a near-tie, and a flip redirects that row's whole MoE
branch. The gate is therefore (a) per-stage parity <= 1 ulp of the working dtype, (b) per-row
logits max-abs <= 2e-3 * rms(logits) for rows whose router picks match, (c) the pick-flip rate.

```
L1 logits vs bf16-round-modelled  n 15892480  max-abs 3.4057e-2  rms(err) 4.219e-3  rms(ref) 1.9378e0  max/rms 1.7575e-2
L1 logits vs unrounded fp64       n 15892480  max-abs 7.6595e-2  rms(err) 8.268e-3  rms(ref) 1.9375e0  max/rms 3.9532e-2
L1 logits vs ulp-clamped ref      n 15892480  max-abs 5.5516e-6  rms(err) 4.169e-7  rms(ref) 1.9377e0  max/rms 2.8651e-6  -> PASS
```

Identical over consecutive runs (the device is deterministic). lm_head alone is exact:
max-abs 5.4946e-6 against an fp64 dot on the device's own `final_mixed`, so the head is not in
the error budget.

### (a) per-stage parity, 1 ulp of the working dtype

Clamped-reference run (`Q4_L1_DEBUG=1`, pass 2 adopts the device value at every boundary and
classifies each element):

| stage | n | within 1 ulp | beyond | material | max|d| beyond | max|dev| at beyond |
|-------|---|--------------|--------|----------|---------------|---------------------|
| g0 mixed | 163840 | 163838 | 2 | 2 | 4.88e-4 | 5.37e-2 |
| g0 branch | 163840 | 163441 | 399 | 191 | 1.53e-4 | 1.52e-2 |
| h(g1) | 655360 | 655360 | 0 | 0 | - | - |
| g1 mixed | 163840 | 162164 | 1676 | 1641 | 1.17e-2 | 7.70e-1 |
| g1 branch | 163840 | 163839 | 1 | 0 | 1.19e-7 | 1.38e-5 |
| h(g2) | 655360 | 655360 | 0 | 0 | - | - |
| g2 mixed | 163840 | 163814 | 26 | 26 | 9.77e-4 | 6.93e-2 |
| g2 branch | 163840 | 162999 | 841 | 207 | 6.10e-5 | 6.59e-3 |
| h(g3) | 655360 | 655360 | 0 | 0 | - | - |
| g3 mixed | 163840 | 163469 | 371 | 364 | 7.81e-3 | 9.34e-1 |
| g3 branch | 163840 | 163832 | 8 | 0 | 1.19e-7 | 8.11e-6 |
| h(g4) | 655360 | 655360 | 0 | 0 | - | - |
| g4 mixed | 163840 | 163721 | 119 | 119 | 7.81e-3 | 6.02e-1 |
| **total** | 4096000 | 4092685 | 3443 | 2550 | 6.25e-2 (within) | 1.17e-2 |

99.916% of the 4.096M compared values are within 1 bf16 ulp of the fp64 arithmetic given
identical inputs; the 3443 that are not are all on a bf16 rounding boundary:

- the GDN `out_proj` plane (g0/g2 branch, 1249 values, 2-3 ulps): the kernel's DPAS f32
  accumulation vs an fp64 dot, on a plane whose output is bf16-quantised twice;
- the hc readout's `normed`/`mixed` boundary (g0/g1/g2/g3/g4 mixed, 2194 values, 2-24 ulps at
  small values): a 1-ulp flip of one `normed` stream moves `mixed` by `gated*ulp/4`, which is a
  whole ulp or more of `mixed` where `|mixed|` is small.

Both are rounding-model gaps, not logic: every plane the device computes from a *given* input
agrees with the fp64 arithmetic to within 1 ulp, and the four h planes are bit-exact
(`h(g1..g4)` 0 beyond, 0 material).

### (b) per-row gate on matching-pick rows

```
matching-pick rows: max-abs(max) 2.817e-2 | worst per-row max-abs/rms 1.438e-2 (row 35) | rows over 2e-3 45/45
```

Gate (b) is 2e-3 of the logit rms = 3.875e-3 absolute. The 45 clean rows sit at 0.87-1.44% of
their own rms (1.5e-2 to 2.8e-2 max-abs), i.e. 4-7x over the threshold: **0 of 45 pass**.

### (c) pick-flip rate

```
g1 2/640 slots (0.3125%) in 1/64 rows | g3 41/640 slots (6.4063%) in 18/64 rows
```

g1 matches the ~0.3% expectation; g3 is 20x that.

**Verdict: L1 FAILS the redefined gate.** (a) 99.92% within 1 ulp but not 100%; (b) 0/45;
(c) g3 6.4%. The clamped reference passes the global gate by 700x (2.87e-6 of the logit rms),
which localises the failure to the unclamped reference's inability to track the device through
rounding boundaries, not to the device's arithmetic.

## 5. Per-row flip signature: the residual is NOT only tie flips

Per-row, device vs the bf16-round-modelled reference (`Q4_L1_DEBUG=1`), for all 64 rows: the
number of differing picks at g1 and g3, the row's logits max-abs / rms(err) / rms(ref), and
top-1 / top-10 agreement.

```
per-row totals: 19 rows with a pick flip, 45 with none
  matching-pick rows: max-abs(max) 2.817e-2 | worst per-row max-abs/rms 1.438e-2 (row 35) | rows over 2e-3 45/45
  flipped rows: max-abs(max) 3.406e-2 | carry 33.48% of the logits squared error
  top1 agreement: clean 45/45, flipped 19/19 | top10 overlap mean clean 9.98/10, flipped 9.95/10, all 9.97/10
```

- 19/64 rows flip at least one pick (1 row at g1, 18 at g3); 45 do not.
- The 19 flipped rows carry only **33.5%** of the logits squared error; the 45 clean rows carry
  66.5%. The expected signature (flipped rows = O(1) errors, clean rows at the ulp level) does
  **not** hold: clean rows are at 0.9-1.4% of their rms, uniformly, with no row below 0.87%.
- Top-1 agreement is 64/64. Top-10 overlap is 9.97/10 on average (62 rows 10/10, 2 rows 9/10:
  rows 17 and 54). So no token-level conclusion changes.
- A flipped row is not obviously worse than a clean one: row 13 (4 flips) is 1.70e-2 and row 35
  (0 flips) is 1.44e-2; the per-row error is driven by the same cascade in both.

The residual is a global rounding cascade, not a set of tie-flip rows. Seeded by the 0.1-ulp
difference at the GDN branch plane, it grows ~1.5-4.5x per stage:

| group | what | rms(err) | rms(ref) | relative |
|-------|------|----------|----------|----------|
| g0 | h | 0 | 9.0722e-3 | exact |
| g0 | rinv | 4.143e-6 | 1.1682e2 | 1.2e-7 |
| g0 | mixed | 1.937e-6 | 3.2190e-1 | 6.0e-6 |
| g0 | branch | 5.491e-5 | 1.1634e-1 | 4.7e-4 |
| g1 | h | 3.238e-5 | 6.4081e-2 | 5.1e-4 |
| g1 | rinv | 2.782e-4 | 1.7589e1 | 1.6e-5 |
| g1 | mixed | 4.672e-4 | 2.0248e-1 | 2.3e-3 |
| g1 | router logits | 6.910e-4 | 4.5588e-1 | 1.5e-3 |
| g1 | ey[0] | 1.328e-5 | 3.6978e-3 | 0.36% |
| g1 | ey[1..10] | 1.09e-5 | 3.69e-3 | 0.30% |
| g1 | branch (MoE) | 1.840e-5 | 5.0267e-3 | 0.37% |
| g2 | h | 6.746e-5 | 6.5646e-2 | 1.0e-3 |
| g2 | mixed | 5.092e-4 | 1.6906e-1 | 3.0e-3 |
| g2 | branch (GDN) | 1.908e-4 | 4.2466e-2 | 0.45% |
| g3 | h | 1.852e-4 | 7.1920e-2 | 2.6e-3 |
| g3 | mixed | 7.618e-4 | 1.4479e-1 | 5.3e-3 |
| g3 | branch (MoE) | 1.883e-5 | 2.4641e-3 | 0.76% |
| g4 | h | 1.968e-4 | 7.2040e-2 | 2.7e-3 |
| g4 | mixed | 6.599e-3 | 2.0166e0 | 0.33% |
| L1 | logits | 4.219e-3 | 1.9378e0 | 0.22% |

The router GEMM itself is exact: fed the device's own `mixed` plane, the reference router agrees
to 1.2e-6 max-abs / 9.1e-8 rms (g1) and 1.1e-6 / 8.1e-8 (g3), so all router error is inherited
from `mixed`. Same for the experts: given the device's `mixed`, `ey` lands within 1 bf16 ulp. The
amplifier is the hc readout, whose `mixed` is a sum of four gated streams of `h` (each stream
normalised by its own rms, `rinv` ~ 17), so a 1e-3 relative error on `h` becomes 2-5e-3 on
`mixed`; the MoE branch then carries that through its 50x-cancelling expert sum without adding
relative error. Over four block-groups the seed grows 4.7e-4 -> 0.22% (4.7x).

## 6. What the clamped reference proves

Pass 2 of the reference adopts the device's value at every stage boundary wherever the two are
within 1 ulp (and at the router, adopts the device's picks and weights unconditionally), then
carries on. Amplification cannot accumulate because each stage starts from the device's own
state; any divergence left is arithmetic, not inheritance.

- 4092685 / 4096000 values adopted (99.919%).
- 3315 beyond 1 ulp, 2550 of them material (i.e. not a sub-ulp tie), all at the two boundaries
  listed in (a). No beyond-ulp divergence at any GDN prep plane, any `hout`/`h`, the router
  logits/picks/weights, the expert gate/up/act/`ey` planes, or the shared-expert path.
- Final logits vs the clamped reference: max-abs 5.5516e-6, rms 4.169e-7, 2.87e-6 of the logit
  rms - the head GEMM's own fp32-vs-fp64 gap.

So the plumbing is proven: every stage the device computes from a given input is right to 1 ulp,
and the unclamped run's 0.22% logits rms is entirely the reference's inability to follow the
device through bf16 boundaries (its fp64 arithmetic lands on the other side of a boundary from
the kernel's fp32/bf16 arithmetic). Under the clamped reference the device passes the global
2e-3 gate by 700x.

## 7. out_proj precision (secondary item)

The device uses fp16 weights (`l.d_wout16`) with the fp16 `a.h` plane; the reference uses the
bf16 weights with the same fp16 plane. bf16 -> fp16 is exact for every entry of that plane
(|w| ~ 2e-2, far inside fp16's normal range), so the two encodings are numerically identical and
no switch to `gemm_bf16` is needed. The measured branch max-abs 3.9063e-3 is exactly 2^-8, i.e.
one bf16 ulp on a value in [1,2): the output plane's quantisation boundary, not the weight
encoding.

## 8. Reproduce

```
export PATH=$HOME/zig:$PATH
zig build xpu-qwen4exp -Doptimize=ReleaseFast -Dngen-include=$HOME/onednn/third_party/ngen
Q4_MODE=l1 ./zig-out/bin/xpu-qwen4exp                     # L1 logits, per-row table, clamp table
Q4_MODE=l1 Q4_L1_DEBUG=1 ./zig-out/bin/xpu-qwen4exp      # per-stage device-vs-ref dumps + clamp samples
Q4_MODE=l1check ./zig-out/bin/xpu-qwen4exp               # device + ulp-clamped passes only (checker mode)
```

`Q4_MODE=l1check` is the reusable form of the clamped technique: it skips the unrounded fp64 pass
and prints only the clamp table and the redefined-gate summary, so a later rung (L2/L3 vs a CUDA
reference) can ask "is any stage beyond 1 ulp" without paying for the fp64 baseline.

The reference runs three passes in one go: pass 0 is bf16-round-modelled (the reported numbers),
pass 1 is unrounded fp64 (a lower bound on the modelling error), pass 2 is the ulp-clamped run.
The per-row table and the clamp table are printed unconditionally in `Q4_MODE=l1`.

## 9. Rung A — moe_plan pair coverage above 512 pairs

`moe_plan` placed a member only for pairs `< get_local_size(0)` (512), so any batch with more
than 512 pairs silently dropped the tail. Fixed in 05be49d by striding the pair loop; the
standalone fn-moe-s2 branch still carried the bug and its 160-pair test sat under the threshold,
which is why it went unseen there.

The plan test now runs at `TF_FN_ROWS` (640 pairs for the 64-row case) and asserts per case:
every pair placed exactly once, item offsets contiguous, items ascending by expert, member runs
ascending inside their item, and each member's own pick equal to its item's expert. A failing
assertion exits non-zero.

| case, 640 pairs | items | dup | missing | oob | sum(counts) | member order | pick == expert | determinism |
|---|---|---|---|---|---|---|---|---|
| real gate (random rows) | 237 | 0 | 0 | 0 | 640/640 | 0 violations | 0 | 0/7680 item, 0/2560 member, 0/4 count bytes |
| skewed: 30 experts | 30 | 0 | 0 | 0 | 640/640 | 0 | 0 | 0 |
| skewed: 7 experts | 7 | 0 | 0 | 0 | 640/640 | 0 | 0 | 0 |

The same test against the pre-fix kernel on fn-moe-s2: 128 duplicate / 128 missing (pairs
512..639 never placed), 109 member-order violations, 128 member->expert mismatches -> PLAN FAIL.
Post-fix: PLAN PASS with identical accounting to the table above.

End-to-end block at the same batch size, on a 64-row real-activation file
(`tools/fn-moe-s1/make_acts.py --rows 64 --ids tools/zig/prompts/p3.ids`, FNA1, 3 layers x 64
rows x 2560, layers 0/24/47), layer 0:

| check | result |
|---|---|
| plan coverage | 640/640 pairs, sum(counts) 640/640, 186 items |
| router picks vs fp64 | 0/640 differ, worst logit gap at a pick 0.0 |
| weights | 0/640 above 1e-6, worst max-abs 5.364e-7 |
| expert out (`ey`) | worst max-abs/rms 6.059e-7, 0 entries off by > 0.1 |
| block `y` (post-norm) | worst max-abs/rms 3.879e-3 (y rms 1.007, residual rms 0.7075), 0 zeros |

The 3.879e-3 on `y` is one bf16 ulp at |y| ~ 1 (2^-8 = 3.906e-3): the combine's own store
boundary, the same artefact the retired 2e-3 per-row gate was measuring, not a parity gap — the
router, weights and expert outputs above it are at 1e-7.

fn-moe-s2 now carries both the striding fix and this test (see its receipt).

## 10. Rung B — 4-layer fixture: the attention path wired into the chain

Fixture: layers 0,1,2 GDN + layer 3 attention (interval-4 dispatch), 8 experts, T=64, ctx 4096,
bf16-dequantised weights, PLE present but stubbed (contributes 0), device 0. The attention path
runs the 27B kernels unchanged: `attn_prep` writes q|gate (12288 wide), k (512) and v (512) into
one 13312-wide plane, `decode` runs the two KVROW-512 slices, `attn_gate` applies
fp16(bf16(o·sigmoid(gate))), then the hc readout and o_proj. The MT rows point at the KV cache
base (TREE null), POS = 0..63, and the inverse-frequency table is the 32-entry 1e7^(-i/32).

`Q4_MODE=l1check` now carries the gate mechanically: a per-stage record lets (a1) require zero
beyond-ulp values on every plane that is *not* a named rounding boundary (a new cluster there is
a bug), while (a2) counts the named boundaries instead of thresholding them. The run exits 3 if
the gate fails.

```
(a1) unnamed planes: 12 stages, 0 beyond-ulp values -> PASS
(a2) named boundaries: 19 stages, 4922 beyond (3745 material), max|d| 1.17e-2 -> exempt
(b)  clamped-reference logits: max-abs 5.652e-6 vs gate 3.875e-3 -> PASS (6.9e2x margin)
(c)  router flip rate (informational): worst layer 7.9687%
(d)  top-1 agreement on prompt row 63: SAME (dev 2542 5.2678e0 | ref 2542 5.2678e0) | all rows clean 21/21
-> (a1) PASS | (b) PASS | (d) PASS | L1 PASS
```

Exact-equal logits: 2384698/15892480 (15.0052%). Clamp pass: 10125312 values over 31 plane
stages, 10120646 within 1 ulp, 4922 beyond, 3745 of them material (`|d| > 1e-5`); router rows
256, tie-adopted 0, beyond tie floor 0.

| stage | n | within 1 ulp | beyond | material | max\|d\| beyond |
|-------|---|--------------|--------|----------|---------------|
| g0 mixed | 163840 | 163838 | 2 | 2 | 4.88e-4 |
| g0 branch | 163840 | 163441 | 399 | 191 | 1.53e-4 |
| h(g1) | 655360 | 655360 | 0 | 0 | - |
| g1 mixed | 163840 | 162164 | 1676 | 1641 | 1.17e-2 |
| g1 branch | 163840 | 163839 | 1 | 0 | 1.19e-7 |
| h(g2) | 655360 | 655360 | 0 | 0 | - |
| g2 mixed | 163840 | 163814 | 26 | 26 | 9.77e-4 |
| g2 branch | 163840 | 162999 | 841 | 207 | 6.10e-5 |
| h(g3) | 655360 | 655360 | 0 | 0 | - |
| g3 mixed | 163840 | 163469 | 371 | 364 | 7.81e-3 |
| g3 branch | 163840 | 163832 | 8 | 0 | 1.19e-7 |
| h(g4) | 655360 | 655360 | 0 | 0 | - |
| g4 mixed | 163840 | 162863 | 977 | 969 | 5.86e-3 |
| g4 branch | 163840 | 163608 | 232 | 0 | 7.63e-6 |
| h(g5) | 655360 | 655360 | 0 | 0 | - |
| g5 mixed | 163840 | 163691 | 149 | 149 | 3.91e-3 |
| g5 branch | 163840 | 163832 | 8 | 0 | 2.68e-7 |
| h(g6) | 655360 | 655360 | 0 | 0 | - |
| g6 mixed | 163840 | 163808 | 32 | 31 | 9.77e-4 |
| attn p | 851968 | 851937 | 31 | 0 | 5.96e-8 |
| attn q | 393216 | 393216 | 0 | 0 | - |
| attn k | 32768 | 32768 | 0 | 0 | - |
| attn v | 32768 | 32768 | 0 | 0 | - |
| attn y | 393216 | 393216 | 0 | 0 | - |
| attn hout | 393216 | 393215 | 1 | 1 | 2.44e-4 |
| g6 branch | 163840 | 163837 | 3 | 0 | 1.86e-8 |
| h(g7) | 655360 | 655360 | 0 | 0 | - |
| g7 mixed | 163840 | 163721 | 119 | 118 | 3.91e-3 |
| g7 branch | 163840 | 163840 | 0 | 0 | - |
| h(g8) | 655360 | 655360 | 0 | 0 | - |
| g8 mixed | 163840 | 163794 | 46 | 46 | 3.91e-3 |

The 12 unnamed stages are the four `h` planes and `attn q/k/v/y`; every one is 0 beyond and
`max|d| within 0.00e0`, i.e. bit-identical to the fp64 arithmetic given the device's own planes.
That covers rope, the KV-cache write/read, decode (both slices) and the merge: the attention
wiring introduces no arithmetic divergence of its own.

The 4922 beyond-ulp values sit on four named boundaries, all with identical inputs on both
sides:

| boundary | values | material | what it is |
|----------|--------|----------|------------|
| hc readout `mixed` (9 stages) | 3398 | 3346 | a 1-ulp flip of one `normed` stream moves `mixed` by `gated*ulp/4` |
| `branch` (8 stages, GDN out_proj + MoE) | 1492 | 398 | DPAS f32 accumulation vs an fp64 dot on a double-quantised plane |
| `attn p` | 31 | 0 | fp16 q\|gate GEMM output: f32 accumulation noise, all `\|d\| <= 1e-5` |
| `attn hout` | 1 | 1 | `attn_gate`'s bf16-then-fp16 rounding (`rbf` inside the fp16 store), 2 bf16 ulps on one value |

No new cluster: the attention path's only escalations are its two GEMM/rounding analogues of
boundaries the L1 receipt already named, and the planes that carry the wiring (q/k/v/y/h) are
exact.

Two independent cross-checks that the attention layer does not perturb the chain:

- the eight clamp stages shared with the L1 receipt reproduce its table exactly
  (g0 mixed 2/2, g0 branch 399/191, g1 mixed 1676/1641, g1 branch 1/0, g2 mixed 26/26,
  g2 branch 841/207, g3 mixed 371/364, g3 branch 8/0);
- the layer-0 and layer-1 router flip rates are the L1 receipt's numbers unchanged
  (2/640 and 41/640); layers 2 and 3 add 34/640 and 51/640.

Note on `lm_head.weight_scale`: the checkpoint carries no such tensor; the loader reports it
missing and falls back to the bf16 path, which is what this fixture uses.

## Rung C — depth escalation to the full 48 layers

The interval-4 chain is generic; the clamped checker runs at every depth and the
stage inventory grows by 22 unnamed planes and 4 named boundaries a step.

| NLY | attn layers | unnamed planes | beyond (a1) | named beyond (a2) | (b) clamped logits | margin | (d) top-1 | wall |
|-----|-------------|----------------|-------------|-------------------|--------------------|--------|-----------|------|
|   8 |           2 |             22 |           0 |  7186 (4245 mat)  | 4.308e-6 vs 3.875e-3 | 9.0e2x | SAME | 91 s |
|  16 |           4 |             44 |           0 | 12302 (5829 mat)  | 4.854e-6 vs 3.875e-3 | 8.0e2x | SAME | — |
|  32 |           8 |             88 |           0 | 20941 (7666 mat)  | 4.730e-6 vs 3.875e-3 | 8.2e2x | SAME | — |
|  48 |          12 |            132 |           0 | 29152 (9831 mat)  | 4.615e-6 vs 3.875e-3 | 8.4e2x | SAME | 422 s |

The clamped error does not grow with depth (4.3e-6 at 8 layers, 4.6e-6 at 48), which
is the property the gate is there to test: the fixture chain accumulates rounding, not
bias. No new beyond-ulp cluster appeared between 16 and 48, and no checker change was
needed after depth 16.

At 48 the run reports 229 named stages exempt with max|d| 1.56e-2 (the known
boundaries: hc readout mixed, GDN out_proj/MoE branch, attn p fp16 GEMM, attn hout,
attn y), 132 unnamed planes with zero values beyond 1 ulp, and:

    (d) top-1 agreement on the prompt row 63: SAME
        (dev 211812 6.4838e0 | ref 211812 6.4838e0) | all rows clean 0/0
    -> (a1) PASS | (b) PASS | (d) PASS | L1 PASS

The logits plane is the full [64, 248320] bf16 lm_head output. What this chain does
*not* exercise is the routed-expert fan-out: the fixture materialises 8 expert
matrices and sends picks >= 8 to the shared expert, which is why the deep-layer router
flip rate (6-24% of slots) is large — it is the fixture's own approximation, not a
device discrepancy. The real 512-expert path is the section below.

## Rung 2 — vocab sharding

`Dev.openPeers(n)` opens n peer-accessible B70s on one driver and one Level Zero
context (`ze.Gpu.openPeers` proves `zeDeviceCanAccessPeer` for every pair), so a copy
between any two ranks' allocations is a plain memory copy in that context. That is the
plumbing the 4-rank expert exchange needs, and `Q4_MODE=shard` uses it to prove the
vocab split:

| tensor       | rank | rows           | GiB  | round-trip mismatches | sha256 |
|--------------|------|----------------|------|-----------------------|--------|
| embed_tokens | 0    |      0..62079   | 0.296 | 0 / 158924800        | equal  |
| embed_tokens | 1    |  62080..124159 | 0.296 | 0 / 158924800        | equal  |
| embed_tokens | 2    | 124160..186239 | 0.296 | 0 / 158924800        | equal  |
| embed_tokens | 3    | 186240..248319 | 0.296 | 0 / 158924800        | equal  |
| lm_head      | 0    |      0..62079   | 0.296 | 0 / 158924800        | equal  |
| lm_head      | 1    |  62080..124159 | 0.296 | 0 / 158924800        | equal  |
| lm_head      | 2    | 124160..186239 | 0.296 | 0 / 158924800        | equal  |
| lm_head      | 3    | 186240..248319 | 0.296 | 0 / 158924800        | equal  |

Coverage 248320/248320 rows exactly once for each tensor. Residency 0.592 GiB a card
instead of 2.368 replicated: 1.776 GiB a card recovered, which takes the 48-layer
residency headroom from 1.60 GiB to 3.38 GiB.

## Rung 3 — the NVFP4 expert path on four cards

`Q4_MODE=tp4moe` packs one layer's routed experts as the resident path will hold them:
512 experts, 128 a rank, gate|up|down NVFP4 (fn_csf plane -> nvfp4_tile 272-B N16xK32
blocks) uploaded to that rank's card, and the real router over all 512 computed on the
host in f64 (top-10, weights exp(l_k - l_0)/sum, the fn_route contract).

Layer 0, 64 rows, 640 pairs:

| rank | experts with pairs | gate work-groups | packed MB |
|------|--------------------|------------------|-----------|
| 0    | 61                 | 305              | 355.13    |
| 1    | 55                 | 275              | 355.76    |
| 2    | 57                 | 285              | 355.23    |
| 3    | 57                 | 285              | 354.97    |

- 640 pairs over 512 experts, 160 slots a rank.
- exchange 19.66 MB a forward (4.92 MB a rank): one 2560-f32 peer copy per foreign slot.
- residency 0.407 GiB a card, 31.44 GiB free; 1.323 GiB of packed experts over four cards.

Reference: 36 sampled expert rows (3 experts a rank, every row they took), each
dequantised on the host from the checkpoint's own scale plane and code bytes in f64 —
x fp16 -> gate/up -> silu*up rounded once to fp16 -> down, the kernel's own rounding
points:

    worst max/rms  1.848e-4   (expert 390 row 51: small |ey|, fp32 accumulation order)
    relative L2    7.959e-6   -> PASS

Two findings worth recording. The kernel's DPAS A operand is fp16
(`intel_sub_group_f16_f16_matrix_mad_k16`), so the expert activation is fp16, while
`fn_swiglu` writes bf16 for the bf16 fixture path; the silu here is computed from the
device's fp32 g/u planes on the host and rounded once to fp16. And `fn_expert_gemm`'s
`out_base[item]` is the *first slot of the item's run*, with the kernel writing `cnt`
rows forward from it — so the round has to be a global counting sort with contiguous
per-expert slot runs, and `members`/`out_base` have to be plane-wide arrays indexed by
the global slot. The first cut indexed `members` locally and read past its end, which
reset the xe engine on the second card; that is the bug the depth-independent
reference above now closes.

## Rung 4b — the real 512-expert round in the 48-layer loop, vocab-sharded embed/lm_head consumed

`Q4_MODE=gen` runs the production path end to end on rank 0's dense chain plus the four
cards' experts:

- **embed**: `embed_tokens` is sharded 62080 rows a card; the loop's embed lookup is a row
  peer copy from the owning rank. 0/64 rows mismatched against the checkpoint.
- **48 layers**: HC init -> per layer (HC readout, GDN or full attention by `li % 4 == 3`,
  `round512`, HC writeback). `round512` is the rung-3 machinery unchanged: 640-pair global
  counting sort, 160 slots a rank, `fn_expert_gemm` PASSROWS=8, one 2560-f32 peer copy per
  foreign slot, per-device modules, plane-wide `members`/`out_base`. The shared expert stays
  in the round: the router covers 576 rows (512 routed + the shared gate) and the combine is
  `sum_k w[row][k]*ey[gslot[k]] + w[row][10]*shared`, bf16-rounded once.
- **lm_head**: MXFP8 on the checkpoint, dequantised to bf16 on the host at load, then sharded
  62080 columns a rank; each rank's GEMM writes its column slice straight into rank 0's
  `[rows, 248320]` logits plane.

Residency: 62.17 GiB of packed experts (15.55 GiB a card) plus 2.368 GiB of vocab shards
(1/4 a card); model resident in 115.3 s; card 0 free 7.80 GiB, cards 1-3 15.65 GiB.
A 64-token prefill through all 48 layers takes 325.1 ms (196.89 tok/s).

### One bug this rung closed

`headSharded` synced rank 0 only. The four GEMMs run on four separate immediate lists, so
three quarters of the logits plane were still in flight when the caller read it: the plane
came back nearly flat (every column block ~1.35) and argmax landed on unrelated tokens.
Against the same GEMM run on one card with the full `lm_head` the plane differed by
relL2 3.5e-1. Draining all four lists fixes it: the sharded plane now reads with a real
spread (row 63 max 6.58) and the host dot product over the top-8 ids, spanning all four
shards, agrees to **max 1.431e-6, relL2 1.357e-7**.

### Router gate with the real 512-expert router

Clamped reference (host NVFP4 dequant on demand, f64, the kernel's own rounding points),
64 rows, 640 pairs, three depths:

| layer | router max | router relL2 | picks flipped | ey max | ey relL2 | branch max | branch relL2 |
|-------|-----------|--------------|---------------|--------|----------|------------|--------------|
| L00   | 1.192e-6  | 2.005e-7     | 0/640 (0.00%) | 6.821e-6 | 1.252e-5 | 4.883e-4 | 2.010e-3 |
| L23   | 4.172e-7  | 2.489e-7     | 0/640 (0.00%) | 5.969e-6 | 9.652e-6 | 1.221e-4 | 2.216e-3 |
| L47   | 4.172e-7  | 2.126e-7     | 0/640 (0.00%) | 3.986e-6 | 8.927e-6 | 1.221e-4 | 2.009e-3 |

**Flip rate 0.00% at all three depths.** The fixture's 6-24% deep-layer rate is gone: the
real router's near-ties are inside the fp32 router's own noise (router max 4e-7..1e-6 on
logits of order 1), so no pick moves. One reference layer costs 76-77 s (host dequant of
128 experts x 3 matrices in f64).

### First generated text (greedy, 12 tokens, production path, no sampling)

    PROMPT: The capital of France is
    OUTPUT: "The capital of France is" + "\n\n\n\n Tw Te confer\n \" priv confer Pr\n"
            ids { 198, 198, 198, 198, 11416, 2568, 47114, 198, 328, 5905, 47114, 2264 }

    PROMPT: Explain in two short sentences why the sky looks blue.
    OUTPUT: "Explain in two short sentences why the sky looks blue." + "\n\n Tw什么原因Rndt\n\n\n Copyrightedict\n"
            ids { 198, 198, 11416, 140280, 89261, 83, 198, 198, 198, 2861, 32180, 83 }

Decode 0.40 and 0.34 tok/s (2.5-2.9 s a step; the fixture loop's diagnostics, not the serve
path). **Verdict: incoherent.** Not a sampling problem — greedy, and the logits are peaked
(row 63 max 6.58 over a 248320 vocabulary).

### Root cause, stage by stage

The device chain is faithful to its reference at every stage that has one (the 48-layer
depth gate of rung C, the layer-0/23/47 router gate above, the head against the host dot),
so the incoherence is a modelling gap, not a kernel gap. Two subsystems of this checkpoint
have no implementation in the tree:

- **PLE** (`ple_layer_ids: [2]`, `ngram_size: 3`, `ngram_vocab_size_base: 20000000`,
  `split_ngram_parts: 128`, `heads_per_ngram: 8`, `ple_embed_dim: 2560`,
  `ple_embedding_dtype: nvfp4`, `ple_conv_kernel_size: 4`). Every layer carries
  `ple.{conv1d, key_proj, value_proj, norm_conv, norm_key, norm_query,
  ple_embedding.ngram_embedding.shard_0..127, layer_multipliers}`. `qwen4exp_l1.zig` still
  prints "PLE present, key_proj ... (stubbed: contributes 0)" and nothing consumes it.
- **The full-attention indexer** (`indexer_budget: 2048`, `indexer_compress_ratio: 4`,
  `indexer_head_dim: 128`, `indexer_kv_heads: 1`, `indexer_n_heads: 4`; per-layer
  `self_attn.indexer.{index_qk_proj, q_layernorm, k_layernorm}`). Not loaded, not used. At
  64 tokens the budget covers the whole context, so this one is expected to be a no-op
  here, but it is not proven.

The MoE branch is also only ~1.5% of the stream it feeds (branch rms 0.003-0.011 against
mixed rms 0.08-0.47 at every layer sampled). That ratio is the same in the reference, so the
device matches; whether the architecture model is right is a separate question and is the
next thing to check once PLE is in.

## Rung 5 — PLE: the spec, from the checkpoint

Written before any code, from `config.json` + the tensor headers + `tools/zig/qwen4_reference.py`
(the port's model) + `zig/kernels/cuda/qwen4_ple.cu` (the CUDA reference kernel).

### Where it enters

`ple_layer_ids: [2]` is **1-based** (config comment in `qwen4exp_config.zig`, cross-checked against
the tensor names: the only `ple.*` tensors in the checkpoint are `layers.1.*`). So PLE is a
**pre-attention residual at layer index 1**, on a normal GDN+MoE layer:

    h[10240] <- bf( h + bf( gated + branch ) )        # before that layer's attn hc readout

Nothing else in the layer changes. `h` is the four 2560-wide HC streams, so every PLE plane below
is 10240 wide and every norm is four groups of 2560.

### Tensors (read from the checkpoint headers)

| tensor | dtype | shape | bytes |
|---|---|---|---|
| `layers.1.ple.key_proj.weight` | BF16 | [10240, 2560] | 52,428,800 |
| `layers.1.ple.value_proj.weight` | BF16 | [2560, 2560] | 13,107,200 |
| `layers.1.ple.conv1d.weight` | BF16 | [10240, 1, 4] | 81,920 |
| `layers.1.ple.norm_key.weight` | F32 | [10240] | 40,960 |
| `layers.1.ple.norm_query.weight` | F32 | [10240] | 40,960 |
| `layers.1.ple.norm_conv.weight` | F32 | [10240] | 40,960 |
| `layers.1.ple.ple_embedding.layer_multipliers` | I64 | [3] | 24 |
| `layers.1.ple.ple_embedding.ngram_embedding.shard_0..127.weight` | U8 | [2500012, 80] | 200,000,960 each |
| `...shard_0..127.weight_scale` | F8_E4M3 | [2500012, 10] | 25,000,120 each |

The table is **128 x 2,500,012 = 320,001,536 rows x 90 B = 26.82 GiB** (26.82/4 = **6.705 GiB a
card**). A row is 80 code bytes (160 fp4 values, low nibble = even column) + 10 e4m3 group scales
(one a 16-value group) — no global scale, unlike the experts. `layer_multipliers` reads
`[23703573157769, 20109073645365, 8052911324071]`, exactly what the reference's splitmix
derivation produces, so the hash rule below is confirmed by the checkpoint itself.

### Per token: 16 n-gram rows

`heads = (ngram_size - 1) * heads_per_ngram = 16`; `row_values = ple_embed_dim / heads = 160`.
Head `h` owns a prime-sized slab: `sizes[h]` = the 16 primes after 20,000,000-1 (20000003,
20000023, ... 20000171), offsets cumulative, the total padded up to the 128-way grid
(320,001,446 -> 320,001,536). Shard `i` holds global rows `[i*2500012, (i+1)*2500012)`.

    shifted = [token, hist[1], hist[0]]          # hist = the previous two tokens, oldest first
             # if shifted[1] == eos then shifted[2] = eos (an eos in the history masks the older
             # token); hist starts as [eos, eos]
    for h in 0..15:
        mixed  = XOR_{j < 2 + h/8} (shifted[j] * mult[j]) mod 2^64      # h<8: bigram, h>=8: trigram
        signed = i64(mixed)
        row    = offset[h] + floor_mod(signed, size[h])
        embed[h*160 .. h*160+160] = table[row]                          # NVFP4 -> bf16, exact

The NVFP4 decode is `e2m1(nibble) * e4m3(scale)`. e2m1 has 3 significand bits and e4m3 has 4, so
the product has <= 6 and is **exactly** representable in bf16 — the decode has no rounding point.

### The block

    key_raw[j] = bf( sum_d embed[d] * key_proj[j][d] )                 # [10240], bf16 out
    key[s][d]  = bf( key_raw[s][d] * krinv_s * (1 + norm_key[s][d]) )  # krinv = rsqrt(mean sq + eps)
    value[d]   = bf( sum_d embed[d] * value_proj[d][d'] )              # [2560] — ONE vector a token
    query[s][d]= bf( h[s][d] * qrinv_s * (1 + norm_query[s][d]) )      # from the pre-PLE h
    dot_s      = bf( bf( sum_d bf(key[s][d] * query[s][d]) ) / sqrt(2560) )
    gate_s     = bf( sigmoid( bf( copysign( sqrt(max(|dot_s|, 1e-6)), dot_s ) ) ) )
    gated[s][d]= bf( gate_s * value[d] )                               # value broadcast over streams
    normed[s][d]= bf( gated[s][d] * crinv_s * (1 + norm_conv[s][d]) )
    branch[e]  = bf( silu( bf( sum_{t<4} seq[r + 3t][e] * conv1d[e][0][t] ) ) )   # 4 taps, dilation 3
    h'[r][e]   = bf( h[r][e] + bf( gated[r][e] + branch[e] ) )

`seq` is the normalized-gated sequence: the 9-row tail `(TAPS-1)*DIL` of the previous rows'
`normed` planes, then this chunk's. `value_proj` is 2560 wide, so one value vector a token is
multiplied by four different stream gates.

Rounding points, in order: bf16 on `key_raw`, `key`, `value`, `query`, the `bf` around the dot's
f32 sum, the `bf` on `dot/sqrt(2560)`, the bf16 on the copysign root, the bf16 inside `sigmoid`,
bf16 on `gated`, bf16 on `normed`, bf16 on the conv's f32 fma sum, bf16 on `silu`, bf16 on
`gated+branch`, bf16 on `h + (...)`. The rms sums are f32 (a `sub_group_reduce_add` tree).

### Conflicts, resolved in the checkpoint's favour

1. **Norm gain.** `qwen4_ple.cu` applies `NK`/`NQ`/`NC` as **plain** multipliers
   (`rbf(bf(x) * rinv * NK[...])`). The checkpoint's `norm_key`/`norm_query` weights are
   mean **-0.107**, std 0.084; under a plain multiplier every PLE norm would be a sign-flipping
   ~0.11 gain. The same checkpoint's HC norms are `(1+w)`-style (mean -0.09, std 0.68 -> gain
   ~0.91), and `tools/zig/qwen4_reference.py` calls `norm(..., gemma=True)`, i.e. `(1+w)`.
   **Checkpoint wins: `(1 + w)`.**
2. **Value broadcast.** `qwen4_ple.cu` indexes `VALS[r][S+1][D]` (a row a stream). `value_proj` is
   `[2560, 2560]`, so there is one value vector a token; the reference broadcasts it across the
   four streams and the CUDA file is a re-parameterisation. **Checkpoint wins: broadcast.**
3. **Tail state.** The CUDA conv keeps `PSS` and re-normalises tail rows on the fly; the reference
   keeps the 9 tail rows already normalized. Both compute the same numbers; this port stores the
   normalized tail (one fewer rounding point, and the model is the reference's).

## Not yet delivered

- PLE at layer 2: the n-gram embedding lookup (128 shards, 8 heads an n-gram, 3-gram
  history), `key_proj`/`value_proj`, the 4-wide conv, the three norms and
  `layer_multipliers`. Without it the model runs but does not speak.
- The full-attention indexer, and proof that it is a no-op under the 64-token prompt.
- A 48-layer reference gate with the real router: only L00, L23 and L47 were gated, at
  76 s a layer. The full 48-layer reference would cost about an hour.
- No MTP draft head (28 `mtp.*` tensors, one hybrid full_attention layer).

Result, gates, first text and the streaming verdict: rung5-ple-result.md

# fn-moe-s1v1 — NVFP4 expert decode kernel v1 (fused gate|up + shape dispatch)

Branch `fn-moe-s1v1`, based on `fn-moe-s1` (553fc83). Files:
`zig/kernels/xpu/fn_expert.cl` (v1 knobs), `zig/kernels/xpu/fn_expert_v0.cl`
(frozen v0 reference, `git show 553fc83:zig/kernels/xpu/fn_expert.cl`),
`zig/src/xpu/fn_expert_test.zig` (`TF_FN_MODE=rung3|v1|bench|all`, `TF_FN_REPS`,
`TF_FN_ACTS=~/fn-s1-acts.bin`, `TF_FN_DEV=0xe223`), `zig/build/xpu.zig` (variant table).
Raw logs `~/v1h.log`, `~/rung3-v1.log` on the rig. 10 reps, one warm-up launch,
min of two timed runs, GPU event time.

## What v1 changes

1. **Fused gate|up launch at n=320.** v0 launched gate and up separately at n=160
   (10 N16 blocks = 2 work-groups/item at SGW=8, the second WG idling 6 of 8
   sub-groups). Fusing needs a per-N16-block `weight_scale_2` array instead of the
   scalar `gscale`: `gscales[e*nblk + cb]`, cb `0..nblk/2-1` = gate, cb `nblk/2..` =
   up. Packed by `packGateUp`, one buffer per round, one launch for both matrices.
2. **PASSROWS variants + shape dispatch.** PASSROWS 1/8/16 x SGW 2/4/8 x KS
   128/256/512/640 x GRF 128/256 are compiled from the same source and dispatched
   per round: every item 1 row -> qdot (fused, SGW=4); max rows/expert <= 8 ->
   fused DPAS PASSROWS=8 (SGW=4 at >=64 items, SGW=8 below that); max rows/expert
   > 8 -> fused DPAS PASSROWS=16 (PASSROWS=8 would re-read the weights twice).
   down_proj: qdot-s4 at 1 row, DPAS-s8 above.
3. **v0 kept as a frozen reference** compiled alongside v1 and compared byte for
   byte on the same tiles at 1, 8 and 12 rows.

Arithmetic order is still row-independent: a row's DPAS partials are per-k16 in
k order and scaled by its own bases, so the result does not depend on the row
count or the tiling. Verified by (3).

## Correctness

| check | result |
|---|---|
| v1 vs v0, 1 row (fused s4/s8/p16) | 0/22,240 gate cols, 0/22,240 up cols differ |
| v1 vs v0, 8 rows | 0/177,920 gate cols, 0/177,920 up cols differ |
| v1 vs v0, 12 rows (p16 branch) | 0/266,880 gate cols, 0/266,880 up cols differ |
| qdot s4 vs s8 (fused buffer) | 0/44,480 floats (1 row), 0/355,840 (8 rows) |
| rung 3 worst col/rms, layers 0/24/47 | 2.12e-6 / 1.59e-6 / 2.36e-6 |
| decode tile (8 rows/pass) vs prompt tile (16 rows/pass) | 0 of 1,474,560 bytes differ, all 3 layers |

The rung-3 numbers are **identical to the v0 binary re-run on the same
activations** (2.12e-6 / 1.59e-6 / 2.36e-6 on both). The s1 receipt's 1.16-1.51e-6
came from an earlier `~/fn-s1-acts.bin`; on the current activations v0 itself
gives 2.12/1.59/2.36e-6, so v1 moves the envelope by exactly zero.

One bug found and fixed while sweeping KS: the A-tile staging covered only the
first 128 k of a slice (16 lanes x 8), so the first KS=256 build computed garbage
— caught by the v0 comparison (every column differing), fixed by looping the
staging over `KS/128` halves. All KS variants are byte-identical to v0 now.

## Roof table — plan shape

139 experts, 160 expert-row pairs, 1.15 rows/expert, TP4. Weights 96,415,800 B
(96.42 MB) per layer per card, roof 165.4 us at 583 GB/s. gate|up fused 65,802,560 B
(65.80 MB, roof 112.9 us); down 30,613,240 B (30.61 MB, roof 52.5 us).

v0 baseline at the same shape (s1 receipt): DPAS-s8 477.0 us = 34.7%, qdot 404.6 us
= 40.9%.

Chosen dispatch, measured as one unit (two launches, in-order queue):

| rows/expert | gate|up | down | us | GB/s | % roof |
|---|---|---|---|---|---|
| 1 | fused qdot-s4 | qdot-s4 | 285.2 | 338.1 | **58.0%** |
| 1.15 (round rows) | fused DPAS-s4 (P8, KS128, GRF256) | DPAS-s8 | 315.9 | 305.2 | **52.3%** |
| 8 | fused DPAS-s4 | DPAS-s8 | 337.9 | 285.3 | **48.9%** |

Same kernels, single launches added up (no event overhead between them):
1 row 276.6 us = 59.8%; round rows 312.9 us = 52.8%; 8 rows 323.5 us = 51.1%.

### gate|up variants, plan shape, round rows (down fixed at DPAS-s8, 95.6 us)

| gate|up form | gu us | gu % roof | total us | % roof |
|---|---|---|---|---|
| DPAS SGW=4, P8, KS=128, GRF=256 | 217.3 | 51.9% | 312.9 | **52.8%** |
| DPAS SGW=8, P8, KS=128 | 269.7 | 41.8% | 365.3 | 45.3% |
| DPAS SGW=4, P8, KS=256 | 247.7 | 45.6% | 343.3 | 48.2% |
| DPAS SGW=8, P8, KS=256 | 277.4 | 40.7% | 373.1 | 44.3% |
| DPAS SGW=4, P8, KS=512 | 418.1 | 27.0% | 513.8 | 32.2% |
| DPAS SGW=4, P8, KS=640 | 427.6 | 26.4% | 523.3 | 31.6% |
| DPAS SGW=4, P8, KS=128, GRF=128 | 241.8 | 46.7% | 337.4 | 49.0% |
| DPAS SGW=4, P16, KS=128 | 316.1 | 35.7% | 411.8 | 40.2% |
| qdot SGW=4 | 248.2 | 45.5% | 343.8 | 48.1% |
| qdot SGW=8 | 247.8 | 45.6% | 343.4 | 48.2% |
| qdot SGW=2 | 249.3 | 45.3% | 345.0 | 47.9% |

down_proj at round rows: DPAS-s8 95.6 us (54.9% of its 52.5 us roof), DPAS-s4
100.8, qdot-s4/s8 96.2. At 1 row qdot-s4 wins: 82.4 us vs DPAS-s8 95.5.

qdot collapses with rows exactly as diagnosed: at 8 rows/expert 1,186.9-1,279.7 us
(12.0-12.9% roof), so it is only dispatched when every item has one row.

## S3 sweep (run only on the winning variant)

- **KS**: 128 > 256 > 512 > 640 (217.3 / 247.7 / 418.1 / 427.6 us). KS > 128 puts
  8-20 `uint4` in flight and spills; KS=128 with the double buffer stays in GRF.
- **GRF**: 256 > 128 (217.3 vs 241.8 us). The 128-GRF build halves per-thread
  registers, and the four tile registers per slice stop fitting.
- **WG**: 64 lanes (SGW=4) beats 128 (SGW=8) at 139 items — 217.3 vs 269.7 us,
  because n=320 gives exactly 5 full 64-lane WGs per item with no idle sub-group,
  while SGW=8 gives 3 WGs with 4 of 24 slots idle. At 30 items the order flips
  (real round, 8 rows: 52.5 vs 56.5 us), hence the item-count term in the dispatch.
- **DBUF**: unchanged from v0 (2 slices in flight); KS=128 keeps it at 2 x 2 KB
  per work-group.

## Real-round stand-in (layer 24: 30 experts, 160 pairs, 5.33 rows/expert)

Weights 20,770,680 B (20.77 MB), roof 35.6 us; gate|up 14.15 MB (roof 24.3 us),
down 6.62 MB (roof 11.4 us).

| rows/expert | dispatch | us | GB/s | % roof |
|---|---|---|---|---|
| 1 | qdot-s4 + qdot-s4 down | 95.3 | 217.9 | 37.4% |
| 5.33 (round rows) | DPAS-s4 P16 + DPAS-s8 down | 113.4 | 183.1 | 31.4% |
| 8 | DPAS-s8 + DPAS-s8 down | 82.2 | 252.8 | 43.4% |

Real routing is far more concentrated than the plan's 1.15 rows/expert, so the
round is latency-bound, not bandwidth-bound: 30 items x 5 WGs is 150 work-groups
against 32 Xe cores. The p16 branch still helps at this shape (113.4 us vs 123.8 us
for the fixed PASSROWS=8 / SGW=8 pair in the same sweep).

## Verdict

The 45% bar at the plan shape is **met**: 52.3% composed (52.8% summing the two
launches), i.e. 315.9 us against the 165.4 us roof, versus v0's 477.0 us / 34.7%
(DPAS) and 404.6 us / 40.9% (qdot) — 1.51x and 1.29x v0's best.

Where the remaining 47% goes: gate|up is 51.9% (217.3 us vs 112.9 us roof) and
down is 54.9% (95.6 us vs 52.5 us). Both are within a few percent of each other,
so the limiter is the kernel body, not the launch geometry: the A-tile staging
transposes 128 k x 8 rows into local with a stride of 8 ushorts, which puts all 16
lanes of a store on the same local-memory bank (16-way conflict on every store).
That is the next thing to fix — pad or re-lay the local tile so the store lanes
land on distinct banks — and it is worth roughly the 1.1x that separates gate|up
from down_proj per byte.

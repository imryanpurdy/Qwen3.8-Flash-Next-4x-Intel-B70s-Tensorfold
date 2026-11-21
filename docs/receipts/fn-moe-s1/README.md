# fn-moe-s1 — NVFP4 expert decode kernel v0 + rung 3

Branch fn-moe-s1, based on fn-moe-s0 (8848ccc). Kernel: `zig/kernels/xpu/fn_expert.cl`,
host CSF glue `zig/src/xpu/fn_csf.zig`, GPU test `zig/src/xpu/fn_expert_test.zig`
(env: `TF_FN_MODE=rung3|bench`, `TF_FN_REPS`, `TF_FN_ACTS=~/fn-s1-acts.bin`).
Raw logs: `~/rung3-s1.log`, `~/bench-s1d.log` on the rig (device 0, 20 reps, warm-up excluded,
GPU event time).

## Rung 3 (FP64 group-means, real activations, layers 0/24/47, TP4 shapes) — PASS

Worst column vs FP64 dot of decoded weights, as fraction of output rms,
6 comparisons per layer, identical for DPAS and qdot paths:

| layer | 1 row | 8 rows |
|---|---|---|
| 0 | 1.16e-6 | 1.16e-6 |
| 24 | 1.35e-6 | 1.35e-6 |
| 47 | 1.51e-6 | 1.51e-6 |

Inside the int4 qwen27 group-means envelope (worst-col/rms at the 1e-6 level,
docs/xpu/README.md:80, `XPU_FP64_REF=1`).

## Decode-vs-prompt bit-exactness — PASS

8-row/pass decode tile vs 16-row/pass prompt tile: 0 of 245,760 bytes differ
per layer (0/24/47). SGW=2 (32-lane WG) build byte-identical to the 128-lane
build on all six bench cases.

## Throughput vs the 583 GB/s roof — the 45% bar is NOT met by v0

Plan decode round shape: 139 distinct experts, 160 expert-row pairs
(1.15 rows/expert), weights 96.42 MB/layer/card, roof 165.4 us.

| variant | rows/expert | us | GB/s | % roof |
|---|---|---|---|---|
| DPAS-s8 | 1 | 471.8 | 204.3 | 35.0% |
| DPAS-s2 | 1 | 480.1 | 200.8 | 34.4% |
| qdot | 1 | 365.8 | 263.6 | **45.2%** |
| DPAS-s8 | 8 | 482.3 | 199.9 | 34.3% |
| DPAS-s2 | 8 | 478.1 | 201.7 | 34.6% |
| qdot | 8 | 1993.1 | 48.4 | 8.3% |
| DPAS-s8 | 1.15 (round) | 477.0 | 202.1 | 34.7% |
| qdot | 1.15 (round) | 404.6 | 238.3 | 40.9% |

Per-matrix at round rows, DPAS-s8: gate 186.8 us (27.8%), up 186.6 us (27.8%),
down 103.6 us (50.2%). qdot: gate 140.0 (32.9%), up 142.2 (32.5%), down 122.5 (42.4%).

Real stand-in activations (embed -> rmsnorm -> hc_norm) route more concentrated
than the plan's 138.6-expert assumption: layer 24 -> 30 experts (5.33 rows/expert,
215.5 us DPAS), layer 47 -> 55 experts (2.91 rows/expert). Absolute per-layer
time at the plan shape is ~405-477 us; the plan's 1.15 rows/expert worst case
is unverified against real routing until S2 wires the real HC mix.

## Diagnosis (v1 directions, not yet built)

1. gate/up at n=160 = 10 N16 blocks = 2 work-groups/item; the second WG idles
   6 of 8 sub-groups -> 27.8% roof. A fused gate|up n=320 launch (needs a
   per-N16-block weight_scale_2 array instead of the scalar gscale) halves the
   launches and doubles the blocks per WG.
2. DPAS PASSROWS=8 always computes 8 rows; at 1 row/expert 7 are wasted ->
   math-bound. A 1-row-specialised DPAS path, or qdot (which wins at 1 row:
   45.2%), per shape.
3. qdot collapses at 8 rows (8.3%) — shape-dispatch, not one kernel for all.

## Scope notes

- Bench is device 0 only; TP4 wall-clock inferred (same per-card time if
  balanced), not measured across 4 cards.
- No commit of these numbers was made by the authoring session (iteration cap);
  committed by the lead with logs verified against the receipt above.

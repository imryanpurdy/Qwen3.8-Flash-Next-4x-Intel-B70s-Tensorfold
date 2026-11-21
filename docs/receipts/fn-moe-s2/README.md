# fn-moe-s2 — routing glue + bf16 reference expert path

Branch `fn-moe-s2`, based on `fn-moe-s1v1` (3926f53). Files:
`zig/kernels/xpu/fn_route.cl` (all S2 kernels), `zig/src/xpu/fn_route_test.zig`
(device tests, fp64 reference, e2e block), `zig/build/xpu.zig` (step
`xpu-fn-moe-s2`, exe `tf-xpu-fn-route-test`), `tools/fn-moe-s2/route_ref.py`
(host oracle for the routing dump), `tools/fn-moe-s2/route_dbg.py`.

Modes: `TF_FN_MODE=route|plan|combine|bf16|e2e|all|probe`, knobs `TF_FN_ROWS`,
`TF_FN_LAYER`, `TF_FN_ACTS`, `TF_FN_DUMP`, `TF_FN_GATE_DUMP`, `TF_FN_SYNC`,
`TF_FN_DBG`. Device 0 only, one process, no server.

## Kernels (fn_route.cl)

1. **fn_route_logits** — 16 rows x 64 experts per work-group, 128 lanes = 8
   sub-groups: sub-groups 0-3 own rows r0..r0+7, 4-7 own r0+8..r0+15, each
   sub-group 16 experts. One `m8n16k16` DPAS per (sub-group, k16); A is the
   column-major 8-row tile, B is lane j = expert j's 16 k values. The gate
   (512 routed rows + the shared row folded in at index 512, `ne_pad = 576`) is
   staged in SLM in `KS=128`-input slices, so the gate matrix is read once per
   work-group. Arithmetic: per-k16 partial from zero, `acc += partial` in fp32,
   k ascending — a row's bits do not depend on the row count or the expert block.
2. **fn_route_topk** — 128 work-items per row, `MOST=4`, parity block-best
   (`route_rows.cu:18-21`), 10 iterations. Total-order key
   `(float bits << 32) | ~id`, so ties resolve to the lower expert id. Weights
   `exp(l_k - l_0) / sum` in fp32 over the *selected* set only
   (`norm_topk_prob`), no bias, no `routed_scaling_factor`. Items < 10 write
   PICK/WTS; slot 10 = `(512, sigmoid(L[512]))` from the shared gate row.
3. **moe_plan** — 512-bin SLM counting sort with a stable in-pair-index rank,
   no atomics: `items` (expert, first, count) ascending by expert id, `members`
   contiguous, `counts` = number of non-empty bins. XPU twin of
   `zig/src/cuda/grouped.zig:24-30`.
4. **fn_combine** — 11 slots summed in slot order (10 routed + shared), fused
   with the next residual add and RMSNorm in one launch, bf16 stores.
5. **fn_rmsnorm** — the standalone norm the fused combine must match bit for bit.
6. **fn_bf16_gemm / fn_swiglu** — the dequantized reference expert path:
   `y[rmap[row]][col] = sum_k bf16(x) * bf16(w)` accumulated in fp64 with one
   final f32 store, activation row staged in SLM once per 128 columns;
   `act = bf16(silu(g) * u)`.

Dispatch layout (the one the combine reads): `ey[row*SLOTS + slot]`,
`rmap[first+r] = slot of member r`, `x_item[first+r] = x[member / TOPK]`
(the gate/up gemm indexes x by its local row, not by the member's row).

## Correctness

| check | result |
|---|---|
| route, 1024 rows, layer 0, real gate | top-10 sets 1024/1024 exact, 0 slots differ |
| weights vs the device's own logits (softmax logic alone) | 0/10,240 above 1e-6, worst 1.192e-7 |
| weights vs the fp64 oracle | 3/10,240 above 1e-6, worst 1.073e-6 |
| shared slot 10 (sigmoid) | 0/1,024 above 1e-6, worst 1.192e-7 |
| logits vs fp64 | max-abs 6.403e-6, 4.419e-6 of rms (rms 1.449) |
| routed weight sums, 16 rows | 1.0 +- 1.2e-7 |
| route determinism (second run) | 0/2,359,296 logit, 0/22,528 pick, 0/45,056 weight bytes differ |
| route throughput | logits 948 us, topk 58 us per 1024 rows = 1.02M rows/s |
| plan, 160 pairs, skewed 30 experts | 30 items, 0 duplicate, 0 missing, 0 out of range, sum(counts) 160/160, ascending, contiguous |
| plan, skewed 7 experts | 7 items, same accounting |
| plan determinism (second run) | 0/1,920 item, 0/640 member, 0/4 count bytes differ |
| combine, 16 rows x 2560, 11 slots | fused norm vs standalone `fn_rmsnorm`: 0/40,960 bf16 bytes differ |
| combine vs fp64 under the specified bf16 roundings | residual 0.000e0, y 0.000e0 |
| combine vs an unrounded fp64 pipeline | 1.563e-2 of rms (bf16 output floor, ~4 ulp) |
| bf16 expert path, 9 experts x gate/up/down | worst column 1.779e-7 of rms (rung-3 envelope 1e-6) |

## End-to-end MoE block (device 0, layer 0, 16 rows of the real activation slice)

route -> plan -> experts (dequantized bf16) -> combine + residual + RMSNorm, all
on checkpoint weights:

| step | number |
|---|---|
| host dequant, 81 distinct experts x 3 matrices | 796.26 MB in 6.6 s |
| expert path, 81 items (gate+up+swiglu+down) | 33 ms |
| plan coverage | 160/160 pairs, sum(counts) 160/160 |
| picks vs fp64 | 0/160 slots differ, worst logit gap at a pick 0.0 |
| weights vs fp64 | 0/160 above 1e-6, worst 5.364e-7 |
| expert outputs (ey) vs fp64 | 8.474e-7 of rms, 0 entries off by >0.1 |
| block y (post-norm) vs the rounding-modelled reference | 0.000e0, y rms 1.005, residual rms 0.701, 0 zeros |
| determinism | y/pick/wts byte-identical across two runs |

## Determinism contract

The router is replicated under TP4, so every reduction is a fixed tree
(sub-group reduce + fixed 8-entry scan), every sum is in a fixed order, ties go
to the lower expert id, the softmax renormalises in fp32 over the selected set,
and `moe_plan` uses a stable rank instead of atomics. Measured: 0 bytes differ on
a second run for logits/picks/weights, items/members/counts, and the whole block
output.

## Known limits

- 3 of 10,240 weights sit at 1.073e-6 against the fp64 oracle (bound 1e-6). The
  cause is the fp16 DPAS logits (4.4e-6 of rms), not the softmax: against the
  device's own logits the same weights are 0/10,240 at 1.192e-7.
- The 2e-3 combine bound holds only against an fp64 reference that applies the
  specified bf16 roundings (0.000e0). Against an unrounded fp64 pipeline the
  block sits at 1.563e-2 of rms, which is the bf16 output quantisation floor
  (~4 ulp of the max element) and cannot be met while y is bf16.
- Dequantising all 512 experts is a one-time fixture cost: ~5.0 GB bf16 and
  ~42 s at the measured 81-experts/6.6 s rate.
- The e2e run is a single MoE block on one layer; the 2-layer fixture needs the
  layer glue owned by the family session.

## Reproduce

```
PATH=$HOME/zig:$PATH zig build xpu-fn-moe-s2 -Doptimize=ReleaseFast \
  -Dngen-include=$HOME/onednn/third_party/ngen
TF_FN_MODE=route TF_FN_ROWS=1024 TF_FN_DUMP=/tmp/r ./zig-out/bin/tf-xpu-fn-route-test
python3 tools/fn-moe-s2/route_ref.py /tmp/r /data/hf/Qwen3.8-Flash-Next-FP4-Local 0
TF_FN_MODE=plan|combine|bf16 ./zig-out/bin/tf-xpu-fn-route-test
TF_FN_MODE=e2e TF_FN_LAYER=0 TF_FN_ACTS=$HOME/fn-s1-acts.bin \
  ./zig-out/bin/tf-xpu-fn-route-test
```

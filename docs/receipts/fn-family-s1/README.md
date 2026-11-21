# Qwen3.8-Flash-Next family bring-up — stage S1

S1 is the family skeleton: the `qwen4_exp_text` config gate, the admission entry, the fixture
slicer, and the L0 host rung. Nothing here opens a device; S2 owns the runner that loads the NVFP4
experts and S7 owns the MTP head.

Checkpoint this stage is checked against: `Qwen3.8-Flash-Next-FP4-Local` — 21 shards under
`tensors/`, `config.json` and `model.safetensors.index.json` at the root, ModelOpt NVFP4 routed
experts (weight, input_scale, CSF fixed table, CSF exceptions, scale-2) with MXFP8 elsewhere.

## Files

| file | what it holds |
|---|---|
| `zig/src/xpu/qwen4exp_config.zig` | the shape gate (`check`, `checkSliced`, `admit`), the `Slice`, the generated-config fixture |
| `zig/src/xpu/qwen4exp_family.zig` | `model_type = "qwen4_exp_text"`, the one advertised format |
| `zig/src/xpu/qwen4exp_fixture.zig` | what a sliced fixture contains: tensor counts, expert parameters, the description line |
| `zig/src/xpu/qwen4exp_inventory.zig` | every name a slice loads, and the index accounting (0 missing, 0 unexpected) |
| `zig/src/xpu/qwen4exp_ngram.zig` | the 3-gram policy: 16 prime slabs, 20M base, ids, 320,001,536 rows |
| `zig/src/xpu/qwen4exp_ple.zig` | PLE spans and reads: NVFP4 shard pairs, the INT8 artifact, bf16 fixture |
| `zig/src/xpu/qwen4exp_hc.zig` | the rank-320 hyper-connection mix over 4 streams |
| `zig/src/xpu/qwen4exp_tp.zig` | the TP4 allreduce window: publish, barrier, rank-order sum |
| `zig/src/xpu/qwen4exp_host_test.zig` | the L0 rung itself |

Engine wiring: `zig/src/native/xpu.zig` advertises the family and routes `qwen4_exp_text` to
`openQwen4`, which reads `--layers`/`--experts` into a `Slice` and refuses anything the config gate
rejects. `zig/src/core/engine_api.zig` carries `layers`/`experts` in `api.Open`;
`zig/src/server/cli.zig` and `cli_gpu_flags.zig` parse them (`--layers 1..48`, `--experts 1..512`).

## Geometry pinned by S1

- 48 layers, full attention every fourth one starting at index 3: 12 attention + 36 GDN.
- hidden 2560, GQA 24 heads / 2 KV / head_dim 256, theta 1e7, partial rotary 0.25, mrope
  interleaved [11, 11, 10], max position 262144, vocab 248320.
- GDN: 16k key / 48 value heads, head dim 128, conv kernel 4 (3 states).
- MoE: 512 routed experts, top-10, moe_intermediate 640, shared expert 640.
- Hyper-connections: 4 streams, low rank 320 (ndn 324).
- PLE at layer index 1 (`ple_layer_ids: [2]`, 1-based), 3-gram, 16 heads, 20M base vocab.
- Indexer 4 q / 1 kv / 128, budget 2048, compress 4. MTP: one layer. Vision tower: out of scope.

## Slicing

`--layers N` keeps layers `0..N-1`, so the interval-4 pattern is kept whole (layer 3, 7, … are the
attention layers). `--experts E` keeps experts `0..E-1` of every kept layer. The PLE block rides
layer 1, so a slice with `--layers 1` has no PLE.

A sliced fixture contains, exactly:

- the text tower's own tensors: 5 top-level (embed, 3 hyper-connection mixer, lm_head) + 30 a layer
  + 266 PLE tensors when layer 1 is kept (6 PLE projections, 3 n-gram metadata tensors, 128 shard
  pairs, 1 scale-2);
- 15 tensors an expert a layer (3 projections × weight, input_scale, CSF fixed, CSF exceptions,
  scale-2);
- nothing of the MTP head (4,637 tensors) and nothing of the vision tower (499), which S1 declares
  but does not read.

Full slice: 1,711 text + 368,640 expert = 370,351 loaded names, plus 4,637 MTP and 499 vision
declared. A fixture's own index is checked against the plan for the same slice, so a slice's index
holds only the kept names and the accounting still closes (dropped names are counted `sliced`, never
`unexpected`).

## L0 results

`PATH=$HOME/zig:$PATH zig build test-qwen4exp-host -Dxpu -Dngen-include=$HOME/onednn/third_party/ngen`
— 29/29 pass. The engine build (`zig build -Dxpu -Dngen-include=…`) compiles the admission path.

| # | test | numbers |
|---|---|---|
| 1 | config gate names the family and format | `qwen4_exp_text`, `nvfp4-mxfp8-modelopt` |
| 2 | admission on the real `config.json`, whole and 5 slices | 48/512, 1/2, 2/8, 4/8, 6/8, 12/64 admitted; 49 layers refused |
| 3 | tamper sweep | 12 shapes/quant/schedule tampered, each refused by its own error |
| 4 | fixture slicing | full 1,711 + 368,640; 1 layer 35 + 30; out-of-range refused |
| 5 | inventory vs `model.safetensors.index.json` | 375,487 index names: 370,351 loaded, 4,637 MTP, 499 vision, 0 sliced, **0 missing, 0 unexpected** |
| 6 | inventory sliced | 1/2: 65 loaded / 370,286 sliced; 2/8: 571 / 369,780; 4/8: 871 / 369,480; 12/64: 12,151 / 358,200 — 0 missing, 0 unexpected each |
| 7 | shard headers | 38 representative tensors, 0 failed (BF16/F32/F8_E4M3/U8/U32/I64 as the loader expects) |
| 8 | n-gram geometry vs Python reference | 16 slabs, sizes/offsets/multipliers exact, 320,001,446 unpadded → 320,001,536 rows |
| 9 | n-gram ids vs Python reference | 8 steps from a fresh EOS window and across an EOS in the history, ids exact |
| 10 | PLE spans | 3 layouts: codes/scales spans exact per row |
| 11 | PLE read (bf16 fixture) | every row bit-exact; INT8 row `q × row_scale` |
| 12 | PLE artifact | `ple_ngram_int8_rowscale.safetensors` U8[320,001,536, 164] |
| 13 | HC rank-320 mix, 4 streams | `act_sum` 1004.339516 (want 1004.339516), `xs_sum` 10140.332458 (want 10140.332318, dev 1.4e-4), `out_sum` 10600.490563 (want 10600.491307, dev 7.4e-4), `abs_sum` 353199.302 (want 353199.302), max head deviation 7.45e-6 against a 5e-2 limit |
| 14 | TP4 allreduce | 3 runs × 4 threads × 2560 rows: worst |f32 − f64| 1.058e-5 on a max of 15.793 (limit 1.579e-4), the four ranks bit-identical and identical across runs |
| 15 | TP4 window (324-wide) | 4 publishes, one barrier, rank-order sum exact to 1e-6; second round bit-identical; rank ≥ 4, width 323 and a short output refused |

Measured lines are printed by the tests (`std.debug.print`) so a rerun shows them. The suite was run
five times in a row with the same result.

## Not run

No GPU or Level Zero binary was executed in this stage: the L0 rung is host-only and a TP4 server
may hold the cards. S2 starts the device path.

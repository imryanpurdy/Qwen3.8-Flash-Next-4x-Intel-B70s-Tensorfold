# Rung 5 — PLE on XPU: result

Branch `fn-family-s34`. Kernel commit `fa12c149e`; gates/dumps/48-layer sweep `56ad1a2ec`.
Spec: `docs/receipts/fn-family-s34/README.md` (Rung 5 — PLE), banked at `f38323ff1`.

## What shipped

| file | contents |
|---|---|
| `zig/kernels/xpu/qwen4exp/ple.cl` | `ple_embed` (gather 90-B row + NVFP4 dequant, e2m1*e4m3 exact in bf16), `ple_norm4` (4x2560 gemma, 1+w), `ple_dot` (per-stream 2560-dot), `ple_gated` (sigmoid gate x value), `ple_conv` (4 taps, dilation 3, over the 9-row normalized tail, writes BRANCH and adds in place into H), tail kernel |
| `zig/build/xpu.zig` | `ple_q4` ocloc entry (same opts as `hc_q4`), `pub const ple` |
| `zig/src/xpu/qwen4exp_ple_dev.zig` | `Ple`: resident and stream modes, pinned 90 KB host stage, `pread` gather, lookups counter |
| `zig/src/xpu/qwen4exp_ple_ref.zig` | clamped fp64 reference, dequant on demand, adopts the device plane at each stage boundary |
| `zig/src/xpu/qwen4exp_l1.zig` | `pleAtLayer1` wired at `li == 1` before `hcReadout`; deep-L24 fixture; plane dumps; `Q4_GATE_ALL` |

Geometry is the checkpoint's, not the CUDA file's: `ple_layer_ids [2]` is 1-based -> layer index 1;
16 heads = (`ngram_size` 3 - 1) x `heads_per_ngram` 8; 160 values/head; `ple_conv_kernel_size` 4;
`ple_embed_dim` 2560. Norms are Gemma-style (`1 + w`); `value_proj` is [2560,2560], one value vector
per token broadcast across the four stream gates.

Table: 128 shards x 2,500,012 rows x 90 B = 320,001,536 rows = 26.822 GiB. Card c owns global rows
`[c*80,000,384, (c+1)*80,000,384)`, byte offset `(row % 80,000,384) * 90`.

Two read paths, one dequant: resident peer-copies the 90-B rows into a device staging plane; streamed
`pread`s them into one pinned host staging buffer and does a single H2D of the whole `[rows*16][90]`
plane. Both feed the same kernel, so the embed plane is bit-identical by construction.

## Per-block gate — 64-row fixture, clamped fp64 reference

Both blocks PASS under the standing tolerance (clamped pass, no NEW beyond-ulp cluster, top-1
agreement). One isolated immaterial element appears in `key_raw` in both runs; it is a near-zero GEMM
output where f64 and the DPAS f32 accumulator disagree:

| plane | n | within ulp | beyond | material | exact | max abs diff |
|---|---|---|---|---|---|---|
| embed | 163840 | 163840 | 0 | 0 | 163840 | 0 |
| key_raw | 655360 | 655359 | 1 | 0 | 655304 | 5.72e-6 (value 4.673e-4, idx 87643) |
| value | 163840 | 163840 | 0 | 0 | 163825 | 0 |
| key | 655360 | 655360 | 0 | 0 | 655229 | 0 |
| query | 655360 | 655360 | 0 | 0 | 655117 | 0 |
| gate | 256 | 256 | 0 | 0 | 256 | 0 |
| gated | 655360 | 655360 | 0 | 0 | 655360 | 0 |
| normed | 655360 | 655360 | 0 | 0 | 655156 | 0 |
| branch | 655360 | 655360 | 0 | 0 | 655360 | 0 |
| hout | 655360 | 655360 | 0 | 0 | 655360 | 0 |

Deep L24 (same ids, zeroed window, the layer's own pre-readout h plane): PASS with the same numbers,
except `query` exact 655158 and `normed` exact 655174 — the deep h plane only enters through
`norm_query`, so this is the intended invariance check and it holds.

Device-vs-host staging check: 0 / 92160 bytes mismatched, both blocks.

## Full loop with PLE live (48 layers, 64 rows)

- embed rows vs checkpoint: 0 / 64 mismatched.
- PLE block cost: 16.9 ms for 64 rows (1024 lookups), 1.1-1.3 ms per decode step (16 lookups).
- Layer-0 clamped block: router max 1.192e-6 relL2 2.005e-7, picks 0/640 flipped, ey max 6.821e-6
  relL2 1.252e-5, branch max 4.883e-4 relL2 2.010e-3. PASS.
- Head host-vs-device: max 2.384e-6, relL2 1.921e-7 over the 8 ids of row 63.
- MoE branch-vs-mixed rms ratio (rung 4b saw ~1.5%): L00 1.5%, L01 0.8%, L02 1.1%, L03 0.8%,
  L07 1.5%, L15 1.0%, L23 1.9%, L31 1.1%, L39 4.8%, L47 1.1% -> mean 1.5%, median 1.1%.
  **PLE does not change it.**
- 64-token prefill 27 s at 48 layers; greedy decode 773.5 ms/step (1.29 tok/s).

## First text — VERBATIM, garbage

```
=== PROMPT: The capital of France is
=== CONTINUATION (48 new tokens, 773.5 ms a step, 1.29 tok/s):
The capital of France isexerc不成条件iddle(_frag( vir�_illy intersectQ,_STATIC dndoimp廊志 dbus消_unsetde (   元赖 ksamchas本Brhovทาง ALSE纷_ real (- Annprm

=== PROMPT: Explain in two short sentences why the sky looks blue.
=== CONTINUATION (48 new tokens, 774.0 ms a step, 1.29 tok/s):
Explain in two short sentences why the sky looks blue.  ( _bt- Fououncedamenjsc在地illingcapmane(人造alle不熟悉loadModelamarin Negrch interabuULEELL宜Indexicinamenos_prepCppmenoscht Disclek fac疑jih  ( _bt- Fououncedamen
```

Not coherent. Root cause, stage by stage against the clamped checker — every covered stage is green:

1. embed vs checkpoint: exact (0/64).
2. PLE block at L1 and L24: PASS (table above), so the new kernels are not the fault.
3. Layer-0 MoE block: PASS (router 1.19e-6, ey relL2 1.25e-5).
4. Head host-vs-device: 1.9e-7 relL2, so the sharded head and the final norm agree with the host path.
5. Depth is not the fault: the same 64-token prompt built at `-Dnly=4` and `-Dnly=48` produces the
   **same** first tokens (`exerc不成条件iddle(_frag( vir...`), i.e. the 44 extra layers add nothing —
   the trajectory is dominated by an early stage.
6. Config cross-check: `layer_types` puts `full_attention` at indices 3,7,...,47, matching
   `isAttnLayer(li) = li % 4 == 3`; `num_experts_per_tok` 10, `num_experts` 512, `hc_count` 4,
   `hc_lowrank` 320 all match the runner's constants. So the schedule is not miswired.

The remaining uncovered stage is the 12 full-attention layers (li % 4 == 3) — the clamped per-layer
checker takes `mixed` as its input and recomputes only the MoE block, so it cannot see attention, the
HC readout/writeback chain, or the linear-attention (GDN) layers. That is where the next gate has to
go: a clamped reference for one `full_attention` layer and one `linear_attention` layer, the same
adopt-the-device-plane convention as the PLE block.

## NVMe streaming — port lead's directive

`Q4_PLE=stream`: nothing resident, one pinned 90 KB staging buffer, `pread` per 90-B row, one H2D per
block.

- **Plane identity: BIT-IDENTICAL.** `cmp` on the 64-row 48-layer dumps: `embed`, `stage`,
  layer-1 `hout` all identical between resident and streamed.
- **Freed VRAM: 6.706 GiB per card** (26.822 GiB total). Card 0 free went 8.212 -> 14.98 GiB;
  cards 1-3 8.941/8.944 -> 15.65 GiB. Resident fits (no OOM at 64-token prefill), so both modes run.
- **Latency cost:** PLE block 16.9 -> 122.7 ms per 64-row prefill (+105.8 ms, once per prefill);
  decode step 773.5 -> 778.4 ms (+4.9 ms, +0.6%), of which the PLE part is 1.1-1.3 -> 2.4-3.1 ms.
  At 1 lookup per head per step the page-in cost is ~0.09 ms/row.
- **Token-level parity: cannot be asserted for either pairing, and streaming is not the cause.**
  The stack is not run-to-run deterministic: two identical resident runs differ by logits max|d| 7.258,
  relL2 1.43e-1, top-1 59/64. Resident-vs-streamed is inside the same envelope (6.324, 1.52e-1,
  61/64). Greedy text: resident run A and run B identical; the streamed run diverged at token 1
  (`werb/per P/interfaces正独ewaacreimp...`). Same magnitude of flip, different coin toss — a
  near-tied expert pick, not a PLE difference.

That nondeterminism is itself a rung-4 defect worth a ticket: the clamped reference is deterministic
and the device path is not, so any gate on a full forward can only be statistical until the reduction
order is pinned.

## 48-layer clamped gate — PASS

`Q4_GATE_ALL=1` over the 64-row fixture, real router, 79-81 s a layer, 3920 s total.

- 48 / 48 layers gated.
- **0 expert picks flipped** out of 30,720 (48 x 640).
- Worst relL2 across the 48 layers: router 2.61e-7 (L11), ey 1.79e-5 (L29), branch 2.84e-3 (L35).
- Per-layer worst absolutes stay at the single-ulp scale of the plane: router <= 1.19e-6,
  ey <= 2.58e-5, branch <= 4.88e-4.

So every MoE block in the stack, the PLE block at L1 and L24, the embedding, and the sharded head all
match their clamped fp64 references. The garbage text therefore cannot originate in any stage that is
currently gated; it has to be in the stages the clamped checker does not cover -- the 12
`full_attention` layers, the 36 `linear_attention` (GDN) layers, or the HC readout/writeback chain.

## MTP

Not attempted: the stretch is conditional on coherent text, and the text is not coherent.

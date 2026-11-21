# Flash-Next NVFP4 MoE, stage S0: CSF scale decode and the 272-byte tile packer

Host-only. No device code, no Level Zero, no GPU process was started; a TP4
server may have held the cards throughout.

## Source and environment

- Branch `fn-moe-s0`, base `4b21412` (`xpu-latest`, upstream
  `xpu-qwen27-w4a8-g64-prefill`). Code in `3bb55e8`.
- Zig 0.17.0, gcc 13.3.0, Linux x86_64, four Arc Pro B70 cards (none touched).
- Checkpoint `Qwen3.8-Flash-Next-FP4-Local`: 48 layers, 512 experts, routed
  experts `modelopt` NVFP4 group-16 with `weight_scale_encoding: "csf"`,
  21 shards under `tensors/`.

**The checkpoint path in the task brief is not this checkpoint.** The directory
`/srv/hf-devan/Qwen3.8-Flash-Next-W4A16` (17 shards) holds an AWQ
pack-quantized snapshot: `I32 weight_packed`, `BF16 weight_scale`, no
`nvfp4_csf_*` tensor on any expert, and its `config.json` matches
`/data/awq-snapshot-trial/config.json` (`pack-quantized`, group 128, int4). A
scan of all 17 headers found zero CSF tensors. The NVFP4 CSF checkpoint used
here is `/data/hf/Qwen3.8-Flash-Next-FP4-Local`; its `config.json` has the
`text_config` the design cites (hidden 2560, moe 640, 512 experts, top-10,
48 layers) and its headers match §0.1 exactly.

## What was built

- `tools/fn-moe-s0/csf_decode.py` — the independent Python reference. Reads
  the safetensors headers directly (no torch), implements `_decode_csf`: per
  16-row slab one base byte per row then that row's `cols/2` nibble bytes, low
  nibble first, `base + code` in E4M3 byte space, then the sorted
  u24-position/u8-value exception records written as absolute bytes. It also
  writes the fixture the Zig tests read and the 48-layer byte accounting.
- `zig/src/families/flashnext/nvfp4_tile.zig` — `pack`, `unpack` and `fromCsf`
  for the §1.2 layout: one block per (N16, k32) is 272 B, 16 lanes of 16 code
  bytes (lane *j* = row *j*'s 32 nibbles for that k32 group) then 16 lanes of
  one nibble byte (16-blocks 2g, 2g+1, low nibble first), over a base plane of
  one byte per output row. It reuses `core/nvfp4_csf.zig`'s `Plane`, which
  already enforces `fixed.len == rows/16 * (16 + 8*cols)`, bases ≤ 240 and
  strictly sorted exception records.
- `zig/src/families/flashnext/nvfp4_tile_test.zig` — rungs 1 and 2, plus the
  TP4 slice shapes and a hand-checked block-placement test.
- `zig/src/families/flashnext/fixtures/rung12_embed.bin` (2,840,106 B,
  SHA-256 `24308355cbb2d2ac08ef516174f0b5dba863caa26d6ef4ddfce80de6d9caa608`)
  — layers 0 and 47 × experts 0, 1, 2 × gate/up/down: each matrix's two CSF
  streams and the reference's decoded plane. Committed so the test is
  hermetic; the real code bytes are not embedded (14.7 MB) and come from the
  full fixture by environment variable.
- Build step `test-fn-moe-s0`, wired into `zig build test`.

## Rung 1 — CSF decode, host

`zig build test-fn-moe-s0 -Dxpu -Dngen-include=...`:

```
rung1: 18 matrices, 1843200 values compared, 0 differing, 12933 exceptions
       (0 mismatched, 0 out of order), max base 104
```

- 18 of 18 matrices, 1,843,200 decoded scale bytes, **0 differing** from the
  Python reference (bit patterns, not a tolerance).
- 12,933 exception records, all inside range, strictly increasing (each
  position used exactly once) and every one present in the output as its
  stored absolute byte.
- Max base 104 over 23,040 rows, well under the 240 ceiling.

## Rung 2 — packer round-trip

```
rung2: 18 matrices, 1843200 scale values and 14745600 code bytes round-tripped
       (0 differing scales, 0 differing codes), 5940 absolute rows of 23040,
       15690240 packed bytes
rung2 TP4 slices: 18 slices, 3922560 packed bytes, 0 differing scales,
       0 differing codes
rung2 real codes: 18 matrices, 14745600 code bytes, 0 differing scales,
       0 differing codes
```

- `bytes == 272*(n/16)*(k/32) + n` asserted per matrix, and the same identity is
  checked for the two TP4 shapes: gate/up `272*10*80 + 160 = 217,760` B,
  down `272*40*20 + 640 = 218,240` B per expert per card.
- The last line is the same round-trip on the checkpoint's real FP4 codes
  (`TF_MOE_S0_FULL_FIXTURE`); the committed fixture uses deterministic code
  bytes so the test does not carry 14.7 MB.

**Finding the design should absorb: 25.8 % of rows need the absolute plane.**
5,940 of 23,040 sampled rows have a scale span wider than 15 E4M3 ULPs, so
`base + 0..15` cannot hold them and they go to the sidecar. §3.2 calls this
"rare" because 0.7 % of *cells* are exceptions, but a row only needs one
far-out exception and gate rows have ~160 cells, so the row rate is 26 %, not
sub-1 %. The base plane marks them with `0xff` (real bases are ≤ 240), so the
tile buffer keeps its exact size and the kernel branches once per row as
designed. Byte cost per expert per card: tile buffer 653,760 B (smaller than
the 654,753 B CSF stream), ordinals 1,920 B, absolute rows ~19,800 B at the
sampled rate → **675,480 B, i.e. 15.46 GiB/card**, 0.47 GiB more than keeping
the CSF stream resident. A per-row sparse exception list (≈245 records ×
2 B + 960 count bytes ≈ 1.45 KB) would instead land at 15.00 GiB/card; that is
an S1 kernel-shape decision, not an S0 one.

## VRAM accounting: 13.6 vs 15.0 GiB per card

Recomputed from the headers of all 48 layers × 512 experts × 3 matrices, with
the exact per-card exception distribution (not a quarter-of-the-total guess):

| item | bytes | GiB |
| --- | ---: | ---: |
| all routed expert tensors, whole checkpoint | 64,364,183,848 | 59.9438 |
| per card, TP4 column-parallel, card 0 | 16,091,209,048 | 14.9861 |
| card 1 | 16,091,302,800 | 14.9862 |
| card 2 | 16,091,346,812 | 14.9862 |
| card 3 | 16,091,209,924 | 14.9861 |

Card 0 decomposes exactly as: FP4 codes 15,099,494,400 + CSF fixed planes
967,311,360 + exception records 24,108,376 + `weight_scale_2` 294,912.
Per expert per card that is 654,753 B = 614,400 codes + 39,360 fixed + 981
exceptions + 12 scalars; §0.1's 655,816 B estimate is 0.16 % high because it
assumed 2,056 B of exceptions per card (measured: 981, i.e. ~245 records).

**15.0 GiB is right; 13.6 GiB cannot be right.** The FP4 code bytes alone are
15,099,494,400 B = 14.0625 GiB/card, so any figure below that is impossible
before a single scale byte is counted. 13.6 GiB = 14,602,888,806 B is
594,193 B per expert-card, 96.7 % of the code bytes. The nearest arithmetic
that lands there is codes-only over 46 layers (13.4766 GiB) or 47 layers
(13.7686 GiB); the real figure is 1.39 GiB (9.3 %) higher than 13.6. The
likely origin is an estimate that counted only 4-bit codes and rounded the
layer count down, dropping the 6 % CSF planes.

## Reproduction

```
zig build test-fn-moe-s0 -Dxpu -Dngen-include=$HOME/onednn/third_party/ngen
TF_MOE_S0_FULL_FIXTURE=<full fixture> <test binary> --cache-dir=.zig-cache
python3 tools/fn-moe-s0/csf_decode.py --account /tmp/account.json
python3 tools/fn-moe-s0/csf_decode.py --out embed.bin --manifest manifest.json \
        --codes-out full.bin
```

`manifest.json` in this directory records, per sampled matrix, the tensor name,
shapes, stream sizes, exception count, decoded SHA-256, min/max base and widest
row span. The full fixture's SHA-256 is
`a3db1405b54eb6e212e4a07f5897ba25898242552f75f2d805407244ae6acbd5`; it is
not committed.

## Limits

- Rungs 1 and 2 sample 18 matrices (2 layers × 3 experts × 3 matrices). The
  VRAM accounting is exhaustive: every header of all 48 layers and all 512
  experts.
- The 25.8 % absolute-row rate is measured on those 18 matrices (5,940 of
  23,040 rows) and extrapolated in the packed-size line; it is labelled as
  sampled.
- `zig build test -Dxpu` reports 10,013 pass / 78 skip / 1 fail. The failure is
  `zig/src/server/deepseek_fixture_test.zig` (a server response-hash golden),
  and it reproduces unchanged on a clean worktree at base `4b21412`
  (1,489 pass / 8 skip / 1 fail in `test-cuda-host` both ways). It is
  unrelated to these files.
- No GPU or Level Zero binary was run; S0 makes no performance claim.

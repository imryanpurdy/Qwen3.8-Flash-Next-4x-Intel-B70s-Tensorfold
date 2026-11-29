# Qwen3.8-Flash-Next on 4x Intel Arc Pro B70 (TensorFold)

Serves **Qwen3.8-Flash-Next** (`nvidia/Qwen3.8-Flash-Next-FP4-Local` at `b9ce18a`) from four Intel Arc Pro B70 cards
through an OpenAI-compatible API, on a port of [TensorFold](https://github.com/ashhart/TensorFold)'s native engine to
Level Zero: no PyTorch, OpenCL C kernels built with `ocloc`, the four cards split tensor-parallel (attention and GDN by
head, 128 of the 512 experts a card), MTP drafting with adaptive depth, and one KV pool shared by all streams.

- 16 concurrent streams, each up to **262,144 tokens**, sharing a ~548K-token KV pool in VRAM (7.6 GiB a card,
  measured with `--vision`); a stream's pages are mapped as it grows, and under pressure the coldest stream moves to
  pinned host memory and comes back byte-identical.
- Long prompts fill in steps between decode rounds, so other streams keep generating.
- Prompt cache (2 GiB VRAM + 32 GiB host): long prompt states are written straight to the host tier and stay there
  after a restore, and a reply from a cached prefix is the same as with no cache. Tool calling, structured outputs.
- Image input with `--vision` (the model's ViT spread over cards 1-3, up to 4 images and 1,024 image tokens a
  request). Image replies are token-identical to the engine's own reference harness, and the tower is
  within 1.7e-5 relative L2 of an fp32 CPU reference. Text speed is unchanged.
- The engine is the `engine` branch of this repository (submodule `engine/`, pinned).

## Hardware it was measured on

4x Intel Arc Pro B70 (32 GB each, PCIe 4.0 x16), 32-core Threadripper, 128 GB RAM, the checkpoint on NVMe. The RAM
matters: the engine keeps the model's 26.8 GiB per-layer embedding (PLE) table in pinned host memory (every token
looks up 16 of its rows; read through the page cache instead, a single stream ran 99 tok/s, not 110-124), beside a
32 GiB host prompt-cache tier (pinned at start; smaller if the RAM left after the spill budget and a 16 GiB floor is
less) and up to 40 GiB for spilled streams.
Ubuntu 24.04.5, kernel 6.17.0-1010-intel, Intel compute runtime 26.31.39395.13, Level Zero loader 1.32.0.

## Start and stop

```
git clone --recursive <this repository> && cd <it>
./start.sh      # checks the host, builds the engine, fetches the checkpoint (~96 GB) to NVMe, serves on 127.0.0.1:8000
./stop.sh       # drains and stops; never force-kills
```

`./start.sh --help` lists the optional flags (`--port`, `--host`, `--models DIR`, `--name`, `--parallel`,
`--context`, `--host-cache-gib`, `--vision`, and `--prepare`: build and download only, no GPU use). Needs: `git`, `curl`, `python3`, `ocloc`, the `xe` driver, the Level Zero runtime,
membership of the `render` group, `python3-venv`. From a fresh clone on this box: the engine build took ~4 minutes
(Zig 0.17.0 and oneDNN's nGEN headers are fetched at pinned versions), the checkpoint download ~25 minutes at
~65 MB/s (unauthenticated; set `HF_TOKEN` for Hugging Face's higher limits), then serving ~90 s after `./start.sh` (about 30 s of it copying the PLE table into RAM).
`--prepare` does the build and download while another engine still holds the cards. `start.sh` refuses to start
while anything else has the cards open.
`start.sh` sets the server's open-files and stack limits (`ulimit -n 1048576`, `ulimit -s 16384`) before launching
and refuses to start if the hard limits are lower. A systemd unit that runs it needs `LimitNOFILE=1048576` and
`LimitSTACK=16M` (system units do not read `/etc/security/limits.conf`).

## Results

Measured through the API on the hardware above, the pinned engine (built with the toolchain `start.sh` pins), the
engine switches `start.sh` sets, default flags plus `--vision`, nothing else on the server. Greedy chats, thinking
off, 256 tokens a reply.

| Concurrent streams | Aggregate | Per stream | Each reply identical to the same request alone |
| ---: | ---: | ---: | ---: |
| 1 | 181.1 tok/s | 186.4 tok/s | 1/1 |
| 4 | 330.5 tok/s | 97.0 tok/s | 4/4 |
| 8 | 374.3 tok/s | 57.8 tok/s | 8/8 |
| 16 | 538.3 tok/s | 35.3 tok/s | 16/16 |

Single stream, 12 different chats one after another: 174.9 tok/s mean greedy; 169.0 tok/s sampled at the server's
default sampling (temperature 1.0, top_k 20, top_p 0.95). 16 sampled streams at once (256 tokens each, 3 rounds):
497.0 tok/s aggregate, 33.2 tok/s a stream, no errors. MTP drafting runs up to 11 tokens ahead: a lone greedy
stream picks its draft depth from its own acceptance against the measured cost of each round (a depth other than 3
must win by 3 %), and draft windows are extended with tokens copied from the prompt or the reply where they match
(at 16 streams each stream gets one plain row a round). Sampled drafts are drawn from the MTP head's own distribution and kept by
speculative rejection sampling (min(1, p/q), the residual on a rejection), so sampled replies follow the model's
distribution exactly (checked against MTP off on 1,000-seed samples a case); a seed's reply can differ with load.

Long prompts, one at a time with nothing cached (one document type, nested prefixes; 1,024 greedy tokens after each;
medians of 2 runs):

| Prompt | Time to first token | Prefill | Decode after it |
| ---: | ---: | ---: | ---: |
| 31,627 tokens | 6.60 s | 4,790 tok/s | 167.8 tok/s |
| 127,956 tokens | 28.56 s | 4,480 tok/s | 167.0 tok/s |
| 249,731 tokens | 61.14 s | 4,084 tok/s | 167.6 tok/s |

Under a burst of long prompts the KV pool spills streams to a host tier: a spilled stream waits with its host copy
until pages are free (no stream is dropped), spills are held to a pinned-RAM budget set at boot from MemAvailable, and
the host prompt-cache tier frees the states it drops (a 30-minute soak of three 105K-125K prompts beside 12 decode
streams: no errors, host RAM level).

Long context: two 199,661-token prompts with a needle each, beside 14 short chats: both needles found and every short
reply identical to its solo run; the short streams kept decoding at ~11 tok/s each while the long prompts filled.
With the KV pool capped to force spills (1-2 GiB a card), spilled and resumed streams (8 short ones; three 30K ones,
325 pages a card each, 0.5-0.7 s a move) all gave the same text as alone.

**Fidelity.** Every build is gated against an independent fp32 CPU reference of the model: the device is run along
the reference's own greedy path and scored on top-1 agreement (gaps under 0.1 logit count as ties), logit cosine and
top-5 overlap, each against a single-card control run of the same engine. The served configuration passes at 4K
(1,024 steps) and 64K (256 steps). The gate files below were run on an earlier build; every engine switch added
since gives the same device bits as the path it replaces (checked on the 4K, 1,024-step run, and with MTP drafting
on) before it is served.
[results/gate-4k-1024-steps.txt](results/gate-4k-1024-steps.txt) (the shipped configuration is the `puretile0` row;
the other rows are rejected alternatives), [results/gate-64k-256-steps.txt](results/gate-64k-256-steps.txt) (the
shipped configuration is `g64_tp4`).

| Gate | Control: disagreements / cos mean / cos p01 / top-5 | Served: disagreements / cos mean / cos p01 / top-5 |
| --- | --- | --- |
| 4K, 1,024 steps | 5 / 0.99813 / 0.97598 / 4.788 | 5 / 0.99818 / 0.98153 / 4.805 |
| 64K, 256 steps | 6 / 0.99466 / 0.95388 / 4.637 | 5 / 0.99468 / 0.95833 / 4.637 |

Long prompts beside decoding streams (three 105K-125K prompts looping beside 12 decode streams, 30 minutes): each
decoding stream kept at least 14.1 tok/s (p10), the longest gap between two tokens of any stream was 1.42 s (p99 per
stream at most 0.27 s), short chats got their first token within 0.27 s (p99), and a 125K prompt's first token came in
190 s at p90. A 250K document beside 12 decode streams was answered correctly (needle, facts, summary).

A full KV pool no longer fails a request: a prompt pass starts only when its pages fit, a spilled stream's return is
reserved so it always comes back, and a chunk whose pages did not arrive runs again. Errors are never returned inside
an HTTP 200: before streaming they get a proper status (503 with Retry-After when the server is busy, 400 when a
request does not fit the context), and after streaming starts an error event and finish_reason "error".

## Known issues

- With the KV pool capped far below its default (a test setting), streams moved to the host tier can wait up to about
  a minute for pages; no stream is lost or cut.

## Credits

TensorFold by its contributors (Apache-2.0), with XPU work from the SergiioB/TensorFold fork; see NOTICE.
The checkpoint is NVIDIA's, under its own license.

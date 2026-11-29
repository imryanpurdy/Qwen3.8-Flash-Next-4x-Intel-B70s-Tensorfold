#!/usr/bin/env bash
# Qwen3.8-Flash-Next on 4x Intel Arc Pro B70: TensorFold's native XPU engine (Level Zero), an OpenAI-compatible API.
#
#   ./start.sh [--port 8000] [--host 127.0.0.1] [--models DIR] [--name qwen3.8-flash-next]
#              [--parallel 16] [--context 262144] [--host-cache-gib 32] [--vision] [--prepare]
#
# Checks the host, builds the pinned engine (engine/, a submodule), fetches the checkpoint to an NVMe disk (the engine
# reads its per-layer embedding (PLE) table from there for every token), starts the server and waits until it answers.
# Every flag is optional; --vision adds image input (the tower spread over cards 1-3);
# --prepare builds and downloads only (no GPU use). ./stop.sh stops the server.
# Logs and build outputs live in .state/.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
STATE=$ROOT/.state
mkdir -p "$STATE"

PORT=8000 HOST=127.0.0.1 MODELS="" NAME=qwen3.8-flash-next PARALLEL=16 CONTEXT=262144 HOST_CACHE=32 PREPARE=0 VISION=()
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT=$2; shift 2 ;;
    --host) HOST=$2; shift 2 ;;
    --models) MODELS=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --parallel) PARALLEL=$2; shift 2 ;;
    --context) CONTEXT=$2; shift 2 ;;
    --host-cache-gib) HOST_CACHE=$2; shift 2 ;;
    --vision) VISION=(--vision); shift ;;
    --prepare) PREPARE=1; shift ;;
    -h | --help) sed -n 2,11p "$0"; exit 0 ;;
    *) echo "start.sh: unknown flag $1 (--help)" >&2; exit 2 ;;
  esac
done

# pins: the checkpoint, the toolchain the engine was built and gated with
REPO=nvidia/Qwen3.8-Flash-Next-FP4-Local
REV=b9ce18a6887e18c089fdea8509a33e63429a3300
ZIG_VER=0.17.0
ZIG_SHA256=1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026
ONEDNN_REV=c450910ed18f33658f2f7c4141b539d57ee8c5e5 # for its nGEN headers only
HF_HUB_VER=1.32.0
TESTED_KERNEL=6.17.0-1010-intel

die() { echo "start.sh: $*" >&2; exit 1; }
warn() { echo "start.sh: warning: $*" >&2; }
gib() { awk -v b="$1" 'BEGIN { printf "%.1f", b / 1073741824 }'; }
# limit FLAG VALUE: raise the soft limit (ulimit -FLAG) to VALUE, refusing if the hard limit is lower
limit() {
  local hard what item key
  case "$1" in
    n) what="open-files" item=nofile key="LimitNOFILE=$2" ;;
    s) what="stack-size (KiB)" item=stack key="LimitSTACK=$(($2 / 1024))M" ;;
  esac
  hard=$(ulimit -H"$1")
  if [ "$hard" != unlimited ] && [ "$hard" -lt "$2" ]; then
    die "the hard $what limit (ulimit -H$1) is $hard; the server needs $2. Raise it: in /etc/security/limits.conf ('* hard $item $2', then log in again), or with $key in the systemd unit that runs start.sh"
  fi
  ulimit -S"$1" "$2"
}

if [ -f "$STATE/serve.pid" ] && kill -0 "$(cat "$STATE/serve.pid")" 2>/dev/null; then
  die "already running (pid $(cat "$STATE/serve.pid")); ./stop.sh first"
fi

# ---------------------------------------------------------------- 1. the host
echo "== host"
# the server's open-files and stack limits
limit n 1048576
limit s 16384
echo "  open-files limit: $(ulimit -Sn), stack limit: $(ulimit -Ss) KiB"
for t in git curl python3 ocloc findmnt; do command -v "$t" > /dev/null || die "needs '$t' on PATH (ocloc: Intel's intel-ocloc package)"; done
python3 -c 'import ensurepip, venv' 2> /dev/null || die "python3 cannot make virtual environments: install python3-venv"
CARDS=()
for d in /sys/bus/pci/devices/*; do
  [ "$(cat "$d/vendor")" = 0x8086 ] && [ "$(cat "$d/device")" = 0xe223 ] && CARDS+=("$d")
done
[ ${#CARDS[@]} -eq 4 ] || die "found ${#CARDS[@]} Intel Arc Pro B70 (8086:e223); the engine needs exactly 4"
for d in "${CARDS[@]}"; do
  drv=$(basename "$(readlink -f "$d/driver" 2> /dev/null)")
  [ "$drv" = xe ] || die "$(basename "$d") is bound to '${drv:-no driver}'; the engine needs the xe kernel driver"
  # the slot's link is the root port's (the card's own switch reports an internal x1 link)
  p=$(readlink -f "$d") last=""
  while [ -e "$p/current_link_width" ]; do last=$p; p=$(dirname "$p"); done
  sp=$(cut -d' ' -f1 "$last/current_link_speed") w=$(cat "$last/current_link_width")
  echo "  card $(basename "$d"): xe, PCIe slot link $sp GT/s x$w"
  awk -v s="$sp" 'BEGIN { exit !(s >= 16) }' || warn "$(basename "$d") links at $sp GT/s; the results below were measured at PCIe 4.0 (16 GT/s) x16"
  [ "$w" -ge 16 ] || warn "$(basename "$d") links at x$w; the results below were measured at x16"
  render=$(ls -d "$d"/drm/renderD* 2> /dev/null | head -1)
  [ -n "$render" ] && [ -r "/dev/dri/$(basename "$render")" ] && [ -w "/dev/dri/$(basename "$render")" ] ||
    die "no read/write access to $(basename "$d")'s render node: add this user to the 'render' group"
  # one engine on the cards at a time
  for fd in /proc/[0-9]*/fd/*; do
    [ "$(readlink "$fd" 2> /dev/null)" = "/dev/dri/$(basename "$render")" ] || continue
    pid=$(echo "$fd" | cut -d/ -f3)
    [ "$pid" = "$$" ] && continue
    msg="pid $pid ($(cat /proc/$pid/comm 2> /dev/null)) has $(basename "$d") open; one engine on the cards at a time"
    if [ $PREPARE = 1 ]; then warn "$msg (--prepare: carrying on, the cards are not used)"; break; else die "$msg"; fi
  done
done
k=$(uname -r)
echo "  kernel $k"
[ "$k" = "$TESTED_KERNEL" ] || warn "kernel $k; measured on $TESTED_KERNEL"
for lib in libze_loader.so.1 libze_intel_gpu.so.1; do
  ldconfig -p | grep -q "$lib" || die "Level Zero runtime missing ($lib): install Intel's compute runtime (level-zero, intel-level-zero-gpu)"
done
echo "  Intel compute runtime (ocloc) $(ocloc --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?' | head -1); measured on 26.31.39395.13"
ml=$(ulimit -l)
echo "  locked-memory limit: $ml"
# measured with 16,473,800 KiB (Level Zero pins the host tiers itself); below that is untested
[ "$ml" = unlimited ] || [ "$ml" -ge 16473800 ] || warn "ulimit -l is $ml KiB, below the 16,473,800 KiB the results were measured with"
avail=$(awk '/^MemAvailable:/ { print $2 * 1024 }' /proc/meminfo)
need=$(((27 + HOST_CACHE + 20 + 5) * 1073741824)) # the PLE table pinned (26.8 GiB), the host prompt-cache tier, a floor, one spill
echo "  RAM available: $(gib "$avail") GiB"
[ "$avail" -ge "$need" ] || die "$(gib "$avail") GiB of RAM available; it needs $(gib "$need") (the 26.8 GiB PLE table pinned, --host-cache-gib $HOST_CACHE, a 20 GiB floor, one spilled stream); lower --host-cache-gib"

# ---------------------------------------------------------------- 2. the engine
echo "== engine"
if [ -d .git ] || [ -f .git ]; then git submodule update --init engine; fi
[ -f engine/build.zig ] || die "engine/ is empty: clone with --recursive, or run 'git submodule update --init engine'"
COMMIT=$(git -C engine rev-parse --short=12 HEAD)
BIN=$STATE/bin/$COMMIT/tensorfold-native
if [ ! -x "$BIN" ]; then
  ZIG=$STATE/zig-x86_64-linux-$ZIG_VER/zig
  if [ ! -x "$ZIG" ]; then
    echo "  fetching Zig $ZIG_VER"
    curl -fsSL -o "$STATE/zig.tar.xz" "https://ziglang.org/download/$ZIG_VER/zig-x86_64-linux-$ZIG_VER.tar.xz"
    echo "$ZIG_SHA256  $STATE/zig.tar.xz" | sha256sum -c --quiet || die "the Zig download does not match its published sha256"
    tar -C "$STATE" -xJf "$STATE/zig.tar.xz" && rm "$STATE/zig.tar.xz"
  fi
  if [ ! -d "$STATE/onednn/third_party/ngen" ]; then
    echo "  fetching oneDNN $ONEDNN_REV (nGEN headers)"
    git clone -q --filter=blob:none --no-checkout https://github.com/oneapi-src/oneDNN "$STATE/onednn"
    git -C "$STATE/onednn" checkout -q "$ONEDNN_REV" -- third_party/ngen
  fi
  echo "  building engine $COMMIT (a few minutes the first time)"
  (cd engine && "$ZIG" build xpu-native -Doptimize=ReleaseFast -Dngen-include="$STATE/onednn/third_party/ngen") > "$STATE/build.log" 2>&1 ||
    { tail -20 "$STATE/build.log" >&2; die "engine build failed (log: .state/build.log)"; }
  mkdir -p "$(dirname "$BIN")" && cp engine/zig-out/xpu/bin/tensorfold-native "$BIN"
fi
echo "  engine $COMMIT: $BIN"

# ---------------------------------------------------------------- 3. the checkpoint, on NVMe
echo "== checkpoint"
on_nvme() { findmnt -rn -o SOURCE -T "$1" | grep -q '^/dev/nvme'; }
if [ -z "$MODELS" ]; then
  # an existing copy on any NVMe mount, else the NVMe mount with the most room (>= 110 GB) this user can write
  best="" best_free=0
  while read -r tgt src; do
    case "$src" in /dev/nvme*) ;; *) continue ;; esac
    for c in "$tgt" "$tgt"/*; do
      [ -f "$c/Qwen3.8-Flash-Next-FP4-Local/model.safetensors.index.json" ] && { best=$c; break 2; }
    done
    [ -w "$tgt" ] || continue
    free=$(df -B1 --output=avail "$tgt" | tail -1)
    [ "$free" -gt "$best_free" ] && { best=$tgt best_free=$free; }
  done < <(findmnt -rn -o TARGET,SOURCE)
  [ -n "$best" ] || die "no writable NVMe mount found; give one with --models DIR"
  MODELS=$best
fi
CK=$MODELS/Qwen3.8-Flash-Next-FP4-Local
on_nvme "$MODELS" || warn "$MODELS is not on NVMe: the PLE table is read from the checkpoint for every token, so decode will be slower"
complete() { # every shard the index names is present
  python3 - "$CK" << 'EOF2'
import json, os, sys
ck = sys.argv[1]
try:
    files = set(json.load(open(os.path.join(ck, "model.safetensors.index.json")))["weight_map"].values())
except OSError:
    sys.exit(1)
sys.exit(1 if [f for f in files if not os.path.exists(os.path.join(ck, f))] else 0)
EOF2
}
if ! complete; then
  free=$(df -B1 --output=avail "$MODELS" | tail -1)
  [ -d "$CK" ] || [ "$free" -ge 110000000000 ] || die "$MODELS has $(gib "$free") GiB free; the checkpoint needs ~96 GiB"
  if [ ! -x "$STATE/venv/bin/hf" ]; then
    python3 -m venv "$STATE/venv" && "$STATE/venv/bin/pip" install -q "huggingface_hub==$HF_HUB_VER"
  fi
  echo "  fetching $REPO @ ${REV:0:7} into $CK (~96 GiB; resumes if interrupted)"
  "$STATE/venv/bin/hf" download "$REPO" --revision "$REV" --local-dir "$CK" > "$STATE/download.log" 2>&1 ||
    { tail -5 "$STATE/download.log" >&2; die "checkpoint download failed (log: .state/download.log)"; }
  complete || die "the checkpoint is incomplete; run ./start.sh again to resume"
fi
echo "  $CK"

if [ $PREPARE = 1 ]; then
  echo "Prepared: engine $COMMIT built, checkpoint complete in $CK. ./start.sh serves."
  exit 0
fi

# ---------------------------------------------------------------- 4. the server
echo "== server"
LOG=$STATE/serve.log
# the engine switches the README's results were measured with (unset, the engine runs its default paths)
ENGINE_ENV=(
  # the KV pool takes the free VRAM after load minus the prompt cache and 1.0 GiB of headroom (measured: the peak
  # leaves ~0.9 GiB under what the driver offers)
  TF_FLASH_POOL_HEADROOM_GIB=1.0
  # MTP drafts up to 11 tokens ahead, a lone greedy stream picking its depth from its own acceptance; draft windows
  # extended with tokens copied from the prompt or reply where they match
  TF_FLASH_MTP_K=11 TF_FLASH_DEPTH_ADAPT=1 TF_FLASH_COPY=alt
  # prompt chunks: PLE pushes, weight-block norms and sums, the GDN state layout, dense and expert GEMM variants
  Q4_PLE_HQ=push Q4_WBN=h Q4_WB_SUM4=1 Q4_GDN_STATE=f Q4_TQ_SMALL=41p:2 Q4_TQ_BIG=42p:8:2:1 Q4_HC_UPF=1 Q4_PQKV=1
  Q4_XGATHER_B=1 Q4_GX_B=w0 Q4_PFOLD_H=1 Q4_GX2V=n2
  # prompt chunks: attention passes of 512 rows, attention by row quarters under the reduce-scatter, reduce-scatter
  # pieces in two sub-blocks
  Q4_PF_ROWS=512 Q4_ATT_OVL=1 Q4_RS_SUB=2
  # decode: attention over one work-group a slice and row, the indexer select kernel, the HC readout GEMVs
  Q4_ATTN_WG=3 Q4_QSA_SEL=2 Q4_QSA_WIN_YD=256 Q4_HCG_PM=p Q4_HCG_UP=j Q4_HCG_ACT=1
  # decode: the sparse attention select split across heads
  Q4_QSA_SPLIT=1
  # the shared KV pool's fair scheduling: a prompt pass starts only when its pages fit, a long prompt's chunks are cut
  # to 512 rows while other streams decode, no prompt bursts
  TF_FLASH_POOL_FAIR=1 TF_FLASH_POOL_START_NEED=1 TF_FLASH_POOL_CHUNK_DECODE=512 TENSORFOLD_PREFILL_BURST_MS=0
  # the host prompt-cache tier: states stay after a restore (LRU only), and states past the VRAM tier are written
  # straight to a host arena of --host-cache-gib pinned at start
  TF_FLASH_HOST_KEEP=1 TF_FLASH_SNAP_DIRECT_HOST=1
)
if [ "$HOST_CACHE" = 0 ]; then # both host-tier switches need the tier
  ENGINE_ENV=("${ENGINE_ENV[@]/TF_FLASH_HOST_KEEP=1/TF_FLASH_HOST_KEEP=0}")
  ENGINE_ENV=("${ENGINE_ENV[@]/TF_FLASH_SNAP_DIRECT_HOST=1/TF_FLASH_SNAP_DIRECT_HOST=0}")
fi
# --decode-share 0.45: decoding streams get 45 % of the GPU's time while a long prompt fills (the prompt 55 %). It is a
# flag, not an env: this engine ignores TENSORFOLD_PREFILL_SHARE whenever it sets the share itself
env "${ENGINE_ENV[@]}" nohup "$BIN" serve "$CK" --tp 4 --host "$HOST" --port "$PORT" --name "$NAME" --context "$CONTEXT" --parallel "$PARALLEL" \
  --prompt-cache-gib 2 --prompt-cache-host-gib "$HOST_CACHE" --decode-share 0.45 --no-update-check "${VISION[@]}" > "$LOG" 2>&1 &
echo $! > "$STATE/serve.pid"
echo "  pid $(cat "$STATE/serve.pid"), log .state/serve.log; loading (1-3 min, longer on the first start while the page cache fills)"
for _ in $(seq 1 180); do
  grep -q "serving $NAME" "$LOG" && break
  kill -0 "$(cat "$STATE/serve.pid")" 2> /dev/null || { tail -15 "$LOG" >&2; rm -f "$STATE/serve.pid"; die "the server exited while loading"; }
  sleep 5
done
grep -q "serving $NAME" "$LOG" || die "not ready after 15 min (log: .state/serve.log); ./stop.sh stops it"
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$NAME\"" ||
  die "the server loaded but does not answer on :$PORT"
grep -E 'KV pool|allocated .* after load' "$LOG" | sed 's/^/  /' | head -6
echo
echo "Serving $NAME at http://$HOST:$PORT/v1 (OpenAI-compatible). Try:"
echo "  curl http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\": \"$NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}]}'"
echo "Stop it with ./stop.sh."

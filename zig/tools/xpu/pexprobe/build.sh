#!/usr/bin/env bash
# pexprobe: hc.cl with the engine's options (zig/build/xpu.zig hc_q4), its own kernels, the host program.
set -euo pipefail
cd "$(dirname "$0")"
T=../../../..
ocloc compile -q -file $T/zig/kernels/xpu/qwen4exp/hc.cl -device bmg -options "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -I $T/zig/kernels/xpu/qwen4exp -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2 -I $T/zig/kernels/xpu/qwen27" -output_no_suffix -output hc_q4 -out_dir .
ocloc compile -q -file pex.cl -device bmg -output pex -out_dir .
cc -O2 -std=gnu11 -Wall -o pexprobe pexprobe.c -lze_loader

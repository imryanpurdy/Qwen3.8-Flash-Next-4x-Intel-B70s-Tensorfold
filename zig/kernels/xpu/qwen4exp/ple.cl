// qwen4_exp's PLE block at layer index 1, on Xe2.
//
// The spec is docs/receipts/fn-family-s34/README.md "Rung 5 - PLE", which was read off the
// checkpoint; zig/kernels/cuda/qwen4_ple.cu is the CUDA reference for the geometry. Two places
// follow the checkpoint rather than that file, as the spec settled:
//   * the three norms are Gemma-style (1 + w), not the CUDA file's plain multiply;
//   * value_proj is [2560,2560], so one value vector a token is broadcast over the four streams.
//
// Every bf16 rounding point below is one bf() of the spec, in its order:
//   key_raw, key, value, query, the dot's sum, dot/sqrt(2560), the copysign root, sigmoid,
//   gated, normed, the conv's fma sum, silu, gated+branch, h+(...).
//
// ple_embed(STAGE, EMB, rows)      90-B NVFP4 rows -> bf16 [rows][10240]  (e2m1*e4m3 is exact)
// ple_norm4(SRC, W, DST, eps)      per-stream Gemma norm: DST = bf((x*rinv)*(1+w)), 4 x 2560
// ple_dot(KEY, QUERY, GATE)        the per-stream dot, the copysign root, sigmoid -> GATE[row*4+s]
// ple_gated(GATE, VAL, GATED, rows) GATED = bf(gate_s * value[d]), value broadcast over streams
// ple_conv(TAIL, NORMED, CW, GATED, H, rows) 4 taps dilation 3 over the 9-row tail then the chunk;
//                                  silu, then H = bf(H + bf(gated + branch)) in place
// ple_tail(TAIL, NORMED, OUT, rows) the next 9-row normalized tail, out of band (ping-pong)
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#include "shape.h"

#define PLE_D Q4_D        // 2560
#define PLE_WIDE Q4_HC_WIDE // 10240
#define PLE_S Q4_HC_S     // 4
#define PLE_HEADS 16
#define PLE_RV 160
#define PLE_TAPS 4
#define PLE_DIL 3
#define PLE_NT 9          // (TAPS-1)*DIL
#define PLE_ROW_BYTES 90  // 80 fp4 code bytes + 10 e4m3 block scales

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf2f(ushort v) { return as_float((uint)v << 16); }
static inline ushort f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf2f(f2bf(f)); }
static inline float silu_f(float x) { return x / (1.0f + exp(-x)); }

// NVFP4's two components. e2m1 is the 16-entry fp4 code; e4m3 is the per-16-value group scale.
__constant float E2M1[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };

static inline float e4m3f(uchar b) {
  const float s = (b & 0x80) ? -1.0f : 1.0f;
  const int e = (b >> 3) & 0xF;
  const int m = b & 0x7;
  if (e == 0) return s * ((float)m / 8.0f) * ldexp(1.0f, -6);
  return s * (1.0f + (float)m / 8.0f) * ldexp(1.0f, e - 7);
}

// One value a work-item: row = g / 2560, column w = g % 2560. The table gives a token 16 heads of
// 160 = 2560 values, which is key_proj's input width (and value_proj's): the 10240-wide PLE plane
// starts at key_raw, not here. Head hd = w/160, index vi = w%160.
// The product of a 3-significand-bit fp4 code and a 4-bit e4m3 scale is exact in bf16, so the
// conversion below has no rounding point (the store is the identity).
KERNEL(256) void ple_embed(global const uchar *STAGE, global ushort *EMB, int rows, float gs) {
  const long g = (long)get_group_id(0) * 256 + get_local_id(0);
  if (g >= (long)rows * PLE_D) return;
  const int w = (int)(g % PLE_D);
  const int r = (int)(g / PLE_D);
  const int hd = w / PLE_RV;
  const int vi = w % PLE_RV;
  const global uchar *row = STAGE + (long)(r * PLE_HEADS + hd) * PLE_ROW_BYTES;
  const uchar byte = row[vi >> 1];
  const uchar nib = (vi & 1) ? (uchar)(byte >> 4) : (uchar)(byte & 0xF);
  const float sc = e4m3f(row[80 + (vi >> 4)]);
  EMB[g] = f2bf(E2M1[nib & 0xF] * sc * gs);   // gs: the table's global weight_scale_2 (3.3e-5)
}

// One work-group a (row, stream). The rms is an f32 sum, as hc_writeback_norm's is: 256 strided
// lanes, sub_group_reduce_add over 16 lanes, then the 16 subgroup sums in order.
KERNEL(256) void ple_norm4(global const ushort *SRC, global const float *W, global ushort *DST, float eps) {
  local float red[16];
  const int g = get_group_id(0);
  const int r = g >> 2, s = g & 3;
  const long base = (long)r * PLE_WIDE + (long)s * PLE_D;
  const global float *ws = W + s * PLE_D;
  const int tid = get_local_id(0);
  float ss = 0.0f;
  for (int i = tid; i < PLE_D; i += 256) {
    const float x = bf2f(SRC[base + i]);
    ss = fma(x, x, ss);
  }
  const float part = sub_group_reduce_add(ss);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = part;
  barrier(CLK_LOCAL_MEM_FENCE);
  float all = 0.0f;
#pragma unroll
  for (int w = 0; w < 16; ++w) all += red[w];
  const float rinv = rsqrt(all / (float)PLE_D + eps);
  for (int i = tid; i < PLE_D; i += 256) {
    const float x = bf2f(SRC[base + i]);
    DST[base + i] = f2bf((x * rinv) * (1.0f + ws[i]));
  }
}

// dot_s = bf( bf(sum_d bf(key*query)) / sqrt(2560) ), the copysign root, then sigmoid.
KERNEL(256) void ple_dot(global const ushort *KEY, global const ushort *QUERY, global float *GATE) {
  local float red[16];
  const int g = get_group_id(0);
  const int r = g >> 2, s = g & 3;
  const long base = (long)r * PLE_WIDE + (long)s * PLE_D;
  const int tid = get_local_id(0);
  float dot = 0.0f;
  for (int i = tid; i < PLE_D; i += 256) dot += rbf(bf2f(KEY[base + i]) * bf2f(QUERY[base + i]));
  const float part = sub_group_reduce_add(dot);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = part;
  barrier(CLK_LOCAL_MEM_FENCE);
  float all = 0.0f;
#pragma unroll
  for (int w = 0; w < 16; ++w) all += red[w];
  float gate = rbf(rbf(all) / sqrt((float)PLE_D));
  const float mag = sqrt(fmax(fabs(gate), 1e-6f));
  gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
  const float sg = rbf(1.0f / (1.0f + exp(-gate)));
  if (tid == 0) GATE[(long)r * PLE_S + s] = sg;
}

KERNEL(256) void ple_gated(global const float *GATE, global const ushort *VAL, global ushort *GATED, int rows) {
  const long g = (long)get_group_id(0) * 256 + get_local_id(0);
  if (g >= (long)rows * PLE_WIDE) return;
  const int e = (int)(g % PLE_WIDE);
  const int r = (int)(g / PLE_WIDE);
  const int s = e / PLE_D;
  const int d = e % PLE_D;
  GATED[g] = f2bf(GATE[(long)r * PLE_S + s] * bf2f(VAL[(long)r * PLE_D + d]));
}

// acc = sum_{t<4} seq[r + 3t] * conv1d[e][0][t], t=0 the oldest tap; seq[0..9] is the tail.
// branch = bf(silu(bf(acc))) is kept in BRANCH (the gate reads it); H = bf(H + bf(gated + branch)).
KERNEL(256) void ple_conv(global const ushort *TAIL, global const ushort *NORMED, global const ushort *CW,
                          global const ushort *GATED, global ushort *BRANCH, global ushort *H, int rows) {
  const int r = get_group_id(0);
  const int e = get_group_id(1) * 256 + get_local_id(0);
  if (e >= PLE_WIDE) return;
  float acc = 0.0f;
#pragma unroll
  for (int t = 0; t < PLE_TAPS; ++t) {
    const int at = r + t * PLE_DIL;
    const float xv = (at < PLE_NT) ? bf2f(TAIL[(long)at * PLE_WIDE + e]) : bf2f(NORMED[(long)(at - PLE_NT) * PLE_WIDE + e]);
    acc = fma(bf2f(CW[(long)e * PLE_TAPS + t]), xv, acc);
  }
  const float act = rbf(silu_f(rbf(acc)));
  const long at = (long)r * PLE_WIDE + e;
  BRANCH[at] = f2bf(act);
  const float gv = bf2f(GATED[at]);
  const float ple = rbf(gv + act);
  H[at] = f2bf(bf2f(H[at]) + ple);
}

// The next tail is seq[rows .. rows+9] of the (9 + rows) window; OUT must not alias TAIL.
KERNEL(256) void ple_tail(global const ushort *TAIL, global const ushort *NORMED, global ushort *OUT, int rows) {
  const int j = get_group_id(0);
  const int e = get_group_id(1) * 256 + get_local_id(0);
  if (e >= PLE_WIDE) return;
  const int at = rows + j;
  OUT[(long)j * PLE_WIDE + e] = (at < PLE_NT) ? TAIL[(long)at * PLE_WIDE + e] : NORMED[(long)(at - PLE_NT) * PLE_WIDE + e];
}

// qwen4_exp's hyper-connection kernels and the fixture's dense GEMV/MLP glue, on Xe2.
//
// The reference is zig/kernels/cuda/flashnext_hc.cu, which runs the same arithmetic as glue.py and
// qmm.py: every bf16 rounding point below is one of its rbf() calls, in the same order.
//
// The CUDA down GEMM takes the four streams as separate K slices and writes PART[slice][row][j];
// hc_reduce_act then sums the slices in order. hc_down here does the same: grid z is the slice, so
// the association of the 10240-wide dot is the reference's, not a single-pass variant's. (The
// single-pass variant is measured against this one on the host in qwen4exp_main.zig.)
//
// hc_writeback_norm(H, HOUT, PSS, BR, INJ, SCALE, NORMED, RINV, eps, MODE)
//   MODE 0: the four streams as they stand, their per-256-slice sums, and the normed rows.
//   MODE 1: first inject the block's branch into every stream, then the same.
// hc_down(NORMED, W, PART, NDN)      PART[sl][r][j] = normed[r][sl*2560..] . W[j][sl*2560..]
// hc_reduce_act(PART, ACT, XS, INJ, HAS_INJ, M)  the SK slices summed in order
// hc_upmix(ACT, W, NORMED, MIXED)    the rank-320 mix back to one 2560-wide row a token
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#include "shape.h"

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf2f(ushort v) { return as_float((uint)v << 16); }
static inline ushort f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf2f(f2bf(f)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu_f(float x) { return x / (1.0f + exp(-x)); }

// One work-group a row: 10 column slices x 4 streams, the streams' rms partials, then the normed rows.
KERNEL(256) void hc_writeback_norm(global const ushort *H, global ushort *HOUT, global float *PSS,
                                   global const float *BR, global const ushort *INJ, global const float *SCALE,
                                   global ushort *NORMED, global float *RINV, float eps, int MODE) {
  local float red[Q4_HC_NC][16][Q4_HC_S];
  local float rinv[Q4_HC_S];
  const int r = get_group_id(0), tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  float hv[Q4_HC_NC][Q4_HC_S];
#pragma unroll
  for (int c = 0; c < Q4_HC_NC; ++c) {
    const int d = c * 256 + tid;
    // The branch is a 2560-wide row: its column is d, not the lane. One br for the whole row was
    // the S3 bug — nine of ten slices took the first slice's branch.
    const float br = MODE ? rbf(BR[(long)r * Q4_HC_D + d]) : 0.0f;
#pragma unroll
    for (int s = 0; s < Q4_HC_S; ++s) {
      const long at = ((long)r * Q4_HC_S + s) * Q4_HC_D + d;
      float v = bf2f(H[at]);
      if (MODE) {
        v = rbf(fma(br, bf2f(INJ[r * Q4_HC_S + s]), v));
        HOUT[at] = f2bf(v);
      }
      hv[c][s] = v;
      const float ss = sub_group_reduce_add(v * v);
      if (lane == 0) red[c][sg][s] = ss;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid < Q4_HC_S) {
    float all = 0.0f;
#pragma unroll
    for (int c = 0; c < Q4_HC_NC; ++c) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 16; ++w) total += red[c][w][tid];
      PSS[((long)r * Q4_HC_NC + c) * Q4_HC_S + tid] = total;
      all += total;
    }
    rinv[tid] = rsqrt(all / (float)Q4_HC_D + eps);
    RINV[(long)r * Q4_HC_S + tid] = rinv[tid]; // the parity test reads the device's own scale
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int c = 0; c < Q4_HC_NC; ++c)
#pragma unroll
    for (int s = 0; s < Q4_HC_S; ++s) {
      const int col = s * Q4_HC_D + c * 256 + tid;
      NORMED[((long)r * Q4_HC_S + s) * Q4_HC_D + c * 256 + tid] = f2bf(hv[c][s] * rinv[s] * SCALE[col]);
    }
}

// hc_wbn_h (Q4_WBN, the prompt writeback): hc_writeback_norm with every load of the row issued before its first
// store. HOUT is H in place, so in hc_writeback_norm each (c, s) step's load waits behind the previous step's store
// (the compiler cannot move a load of H above a store to HOUT): 40 memory round trips in a row a work-item. Each
// work-item reads only the elements it writes, so reading them all first reads the same values. The same
// statements on them in the same order: hc_writeback_norm's bits. hc_wbn_h4: the branch as the TP exchange's four
// f32 slots (ar_sum4q's rank-order sum, rounded once, then rbf as hc_writeback_norm does: rbf(rbf(x)) == rbf(x)),
// so the prompt exchange stops at its waits (Q4_WB_SUM4). B0..B3 at the rows' quarter (a view), MODE 1 only.
#define Q4_HC_WBN_H(NAME, BR_ARGS, BR_LOAD)                                                                          \
  KERNEL(256) void NAME(global const ushort *H, global ushort *HOUT, global float *PSS, BR_ARGS,                     \
                        global const ushort *INJ, global const float *SCALE, global ushort *NORMED,                  \
                        global float *RINV, float eps, int MODE) {                                                   \
    local float red[Q4_HC_NC][16][Q4_HC_S];                                                                          \
    local float rinv[Q4_HC_S];                                                                                       \
    const int r = get_group_id(0), tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(); \
    ushort hr[Q4_HC_NC][Q4_HC_S];                                                                                    \
    float brv[Q4_HC_NC], inj[Q4_HC_S];                                                                               \
    _Pragma("unroll") for (int c = 0; c < Q4_HC_NC; ++c) {                                                           \
      const int d = c * 256 + tid;                                                                                   \
      const long bi = (long)r * Q4_HC_D + d;                                                                         \
      brv[c] = MODE ? rbf(BR_LOAD) : 0.0f;                                                                           \
      _Pragma("unroll") for (int s = 0; s < Q4_HC_S; ++s) hr[c][s] = H[((long)r * Q4_HC_S + s) * Q4_HC_D + d];      \
    }                                                                                                                \
    _Pragma("unroll") for (int s = 0; s < Q4_HC_S; ++s) inj[s] = MODE ? bf2f(INJ[r * Q4_HC_S + s]) : 0.0f;          \
    float hv[Q4_HC_NC][Q4_HC_S];                                                                                     \
    _Pragma("unroll") for (int c = 0; c < Q4_HC_NC; ++c) {                                                           \
      const int d = c * 256 + tid;                                                                                   \
      _Pragma("unroll") for (int s = 0; s < Q4_HC_S; ++s) {                                                          \
        const long at = ((long)r * Q4_HC_S + s) * Q4_HC_D + d;                                                       \
        float v = bf2f(hr[c][s]);                                                                                    \
        if (MODE) {                                                                                                  \
          v = rbf(fma(brv[c], inj[s], v));                                                                           \
          HOUT[at] = f2bf(v);                                                                                        \
        }                                                                                                            \
        hv[c][s] = v;                                                                                                \
        const float ss = sub_group_reduce_add(v * v);                                                                \
        if (lane == 0) red[c][sg][s] = ss;                                                                           \
      }                                                                                                              \
    }                                                                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    if (tid < Q4_HC_S) {                                                                                             \
      float all = 0.0f;                                                                                              \
      _Pragma("unroll") for (int c = 0; c < Q4_HC_NC; ++c) {                                                         \
        float total = 0.0f;                                                                                          \
        _Pragma("unroll") for (int w = 0; w < 16; ++w) total += red[c][w][tid];                                      \
        PSS[((long)r * Q4_HC_NC + c) * Q4_HC_S + tid] = total;                                                       \
        all += total;                                                                                                \
      }                                                                                                              \
      rinv[tid] = rsqrt(all / (float)Q4_HC_D + eps);                                                                 \
      RINV[(long)r * Q4_HC_S + tid] = rinv[tid];                                                                     \
    }                                                                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    _Pragma("unroll") for (int c = 0; c < Q4_HC_NC; ++c)                                                             \
      _Pragma("unroll") for (int s = 0; s < Q4_HC_S; ++s) {                                                          \
        const int col = s * Q4_HC_D + c * 256 + tid;                                                                 \
        NORMED[((long)r * Q4_HC_S + s) * Q4_HC_D + c * 256 + tid] = f2bf(hv[c][s] * rinv[s] * SCALE[col]);           \
      }                                                                                                              \
  }
#define Q4_HC_BR1 global const float *BR
#define Q4_HC_BR4 global const float *B0, global const float *B1, global const float *B2, global const float *B3
Q4_HC_WBN_H(hc_wbn_h, Q4_HC_BR1, BR[bi])
Q4_HC_WBN_H(hc_wbn_h4, Q4_HC_BR4, ((B0[bi] + B1[bi]) + B2[bi]) + B3[bi])
#undef Q4_HC_BR1
#undef Q4_HC_BR4
#undef Q4_HC_WBN_H

// A work-group a (row, down row, K slice): one stream's 2560-wide dot, strided shares then the 16 subgroups in order.
KERNEL(256) void hc_down(global const ushort *NORMED, global const ushort *W, global float *PART, int NDN) {
  local float red[16];
  const int r = get_group_id(0), j = get_group_id(1), sl = get_group_id(2), tid = get_local_id(0);
  const long base = (long)r * Q4_HC_WIDE + (long)sl * Q4_HC_D, wbase = (long)j * Q4_HC_WIDE + (long)sl * Q4_HC_D;
  float acc = 0.0f;
  for (int i = tid; i < Q4_HC_D; i += 256) acc += bf2f(NORMED[base + i]) * bf2f(W[wbase + i]);
  const float s = sub_group_reduce_add(acc);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    float t = 0.0f;
#pragma unroll
    for (int w = 0; w < 16; ++w) t += red[w];
    PART[((long)sl * get_num_groups(0) + r) * NDN + j] = t;
  }
}

// A work-group a row: the SK slices summed in order, 320 activated columns, 4 injection gates, the activation's 32-group sums.
KERNEL(512) void hc_reduce_act(global const float *PART, global ushort *ACT, global float *XS, global ushort *INJ,
                               int HAS_INJ, int M) {
  local float a_s[512];
  const int r = get_group_id(0), i = get_local_id(0);
  const int n = Q4_HC_LOW + (HAS_INJ ? Q4_HC_S : 0);
  if (i < n) {
    float v = PART[(long)r * Q4_HC_NDN + i];
#pragma unroll
    for (int s = 1; s < Q4_HC_S; ++s) v += PART[((long)s * M + r) * Q4_HC_NDN + i];
    v = rbf(rbf(v) / (float)Q4_HC_S); // the CUDA form rounds the sum, divides, rounds again
    if (i < Q4_HC_LOW) {
      const float a = rbf(silu_f(v));
      ACT[(long)r * Q4_HC_LOW + i] = f2bf(a);
      a_s[i] = a;
    } else {
      INJ[(long)r * Q4_HC_S + (i - Q4_HC_LOW)] = f2bf(2.0f * rbf(sigmoid_f(v)));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i < Q4_HC_XS) {
    float sum = 0.0f;
    for (int k = 0; k < 32; ++k) { const float a2 = a_s[i * 32 + k]; sum += a2 * a2; }
    XS[(long)r * Q4_HC_XS + i] = sum;
  }
}

// A work-group a (row, 32 columns): each stream's rank-320 mix, its gate and the normed row, then the 4-stream mean.
KERNEL(32) void hc_upmix(global const ushort *ACT, global const ushort *W, global const ushort *NORMED,
                         global ushort *MIXED) {
  const int r = get_group_id(0), j = get_group_id(1), tid = get_local_id(0);
  const int d = j * 32 + tid; // 32 work-items: both subgroups of the group carry their own column
  float total = 0.0f;
#pragma unroll
  for (int s = 0; s < Q4_HC_S; ++s) {
    const long wrow = (long)(s * Q4_HC_D + d) * Q4_HC_LOW;
    float acc = 0.0f;
    for (int q = 0; q < Q4_HC_LOW; ++q) acc += bf2f(W[wrow + q]) * bf2f(ACT[(long)r * Q4_HC_LOW + q]);
    const float gated = rbf(sigmoid_f(rbf(acc)));
    const float nv = bf2f(NORMED[((long)r * Q4_HC_S + s) * Q4_HC_D + d]);
    total += rbf(gated * nv);
  }
  MIXED[(long)r * Q4_HC_D + d] = f2bf(rbf(total / (float)Q4_HC_S));
}

// ---- the fixture's glue ----

// The four streams of a fresh sequence: the same token embedding replicated into each.
KERNEL(256) void embed_streams(global const int *IDS, global const ushort *E, global ushort *H, int D) {
  const int r = get_group_id(0), tid = get_local_id(0);
  const long src = (long)IDS[r] * D;
  for (int d = tid; d < D; d += 256) {
    const ushort v = E[src + d];
#pragma unroll
    for (int s = 0; s < Q4_HC_S; ++s) H[((long)r * Q4_HC_S + s) * D + d] = v;
  }
}

// Y[r][yoff + n] = X[r] . W[n]; x_mode/w_mode 0 bf16 / 1 fp16, out_mode 0 f32 / 1 bf16 / 2 fp16.
KERNEL(256) void gemv(global const void *X, global const void *W, global void *Y, int N, int K, int x_mode,
                      int w_mode, int out_mode, int yoff, int yld) {
  const int r = get_group_id(0), n = get_group_id(1) * 256 + get_local_id(0);
  if (n >= N) return;
  const long xb = (long)r * K, wb = (long)n * K;
  float acc = 0.0f;
  if (x_mode == 0) {
    global const ushort *x = (global const ushort *)X;
    if (w_mode == 0) {
      global const ushort *w = (global const ushort *)W;
      for (int k = 0; k < K; ++k) acc += bf2f(x[xb + k]) * bf2f(w[wb + k]);
    } else {
      global const half *w = (global const half *)W;
      for (int k = 0; k < K; ++k) acc += bf2f(x[xb + k]) * (float)w[wb + k];
    }
  } else {
    global const half *x = (global const half *)X;
    if (w_mode == 0) {
      global const ushort *w = (global const ushort *)W;
      for (int k = 0; k < K; ++k) acc += (float)x[xb + k] * bf2f(w[wb + k]);
    } else {
      global const half *w = (global const half *)W;
      for (int k = 0; k < K; ++k) acc += (float)x[xb + k] * (float)w[wb + k];
    }
  }
  const long at = (long)r * yld + yoff + n;
  if (out_mode == 0) ((global float *)Y)[at] = acc;
  else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(acc);
  else ((global half *)Y)[at] = convert_half_rte(acc);
}

// act = fp16(bf16(SiLU(g) . u)), gate block then up block.
KERNEL(256) void swiglu(global const half *GU, global half *H, int FF) {
  const int r = get_group_id(0), tid = get_local_id(0);
  const long b = (long)r * 2 * FF;
  for (int i = tid; i < FF; i += 256) H[(long)r * FF + i] = convert_half_rte(rbf(silu_f((float)GU[b + i]) * (float)GU[b + FF + i]));
}

// BR[r][d] = bf16(sum_k Y[r][k][d] * WTS[r][k]), the slots in order (the last one is the shared expert).
KERNEL(256) void moe_combine(global const float *Y, global const float *WTS, global float *BR, int D, int SLOTS) {
  const int r = get_group_id(0), tid = get_local_id(0);
  for (int d = tid; d < D; d += 256) {
    float acc = 0.0f;
    for (int k = 0; k < SLOTS; ++k) acc = fma(Y[((long)r * SLOTS + k) * D + d], WTS[r * SLOTS + k], acc);
    BR[(long)r * D + d] = rbf(acc);
  }
}

static inline float ldx(global const void *X, int x_mode, long i) {
  return x_mode ? (float)((global const half *)X)[i] : bf2f(((global const ushort *)X)[i]);
}
static inline float ldw(global const void *W, int w_mode, long i) {
  return w_mode ? (float)((global const half *)W)[i] : bf2f(((global const ushort *)W)[i]);
}

// Eight rows a group: the weight row is read once and reused, so a 248320-wide head streams it once.
KERNEL(256) void gemv8(global const void *X, global const void *W, global void *Y, int N, int K, int x_mode,
                       int w_mode, int out_mode, int yoff, int yld) {
  const int rb = get_group_id(0), n = get_group_id(1) * 256 + get_local_id(0);
  if (n >= N) return;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
  const long wb = (long)n * K;
  for (int k = 0; k < K; ++k) {
    const float wv = ldw(W, w_mode, wb + k);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += ldx(X, x_mode, ((long)rb * 8 + i) * K + k) * wv;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const long at = ((long)rb * 8 + i) * yld + yoff + n;
    if (out_mode == 0) ((global float *)Y)[at] = acc[i];
    else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(acc[i]);
    else ((global half *)Y)[at] = convert_half_rte(acc[i]);
  }
}

// 32 rows a group, 256 columns: the k tile sits in local memory, so each weight row is read once per
// 32 rows instead of once per row. gemv/gemv8 re-read the whole 84 MB projection per 8 rows.
KERNEL(256) void gemm32(global const void *X, global const void *W, global void *Y, int N, int K, int x_mode,
                        int w_mode, int out_mode, int yoff, int yld) {
  local float xt[32][256];
  const int rb = get_group_id(0), lane = get_local_id(0);
  const int n = get_group_id(1) * 256 + lane;
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
  for (int k0 = 0; k0 < K; k0 += 256) {
    const int kk = min(256, K - k0);
#pragma unroll 8
    for (int i = 0; i < 32; ++i) xt[i][lane] = (k0 + lane < K) ? ldx(X, x_mode, ((long)rb * 32 + i) * K + k0 + lane) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n < N) {
      for (int k = 0; k < kk; ++k) {
        const float wv = ldw(W, w_mode, (long)n * K + k0 + k);
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] += xt[i][k] * wv;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (n < N) {
    const long base = (long)rb * 32 * yld + yoff + n;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const long at = base + (long)i * yld;
      if (out_mode == 0) ((global float *)Y)[at] = acc[i];
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(acc[i]);
      else ((global half *)Y)[at] = convert_half_rte(acc[i]);
    }
  }
}

// ---------------------------------------------------------------- projection GEMM (DPAS)
//
// The fixture's projections are dense bf16 planes (or fp16 activations x bf16 weights for the
// out_proj): the engine's proven qwen27/gemm.cl consumes int4 weights with affine scales and
// dequantizes inside the GEMM, so it cannot take these planes without requantizing them, which
// would move the logits far outside the 2e-3 gate. This kernel is the same DPAS k16 structure the
// engine's W4N prompt GEMM uses -- sub-group 16, m8n16k16, fp32 accumulate, k ascending, A through
// intel_sub_group_2d_block_read_16b_8r16x1c and the store through the matching block write -- with
// the weight tile read straight out of the bf16 plane instead of an int4 plane and its scales.
//
// One work-group: 64 rows x 64 columns. Sub-group h owns rows 8h..8h+7 and walks four 16-column
// tiles, so every weight row is read exactly once per work-group: a lane owns one output column and
// reads its 16 k-values as one 32-byte aligned vector, which is a whole sector and wastes nothing.
//
// The k loop is software-pipelined one step: with one work-group resident per XU the block-read and
// weight-load latency is otherwise fully exposed, which measured 755 us for a single work-group and
// 120 GB/s for the full lm_head plane. a0/a1 are the current and next A tile; the weight vectors are
// plain vload16 and the compiler hoists them once the loop body is branch-free, so the column is
// clamped rather than compared against N (a straddling tile cannot happen: N is a multiple of 16).
//
// gemm_bf16(X, ald, W, Y, M, N, K, out_mode, yld)   X bf16 [M][ald], W bf16 [N][K]
// gemm_f16 (X, ald, W, Y, M, N, K, out_mode, yld)   X fp16 [M][ald], W fp16 [N][K]
//   out_mode 0 = f32, 1 = bf16, 2 = fp16, 3 = f32 carrying the bf16-rounded value (the branch planes
//   hc_writeback_norm and moe_combine read are f32, and both round once at the residual).
//   Y is [M][yld]; N is the true weight rows, so the caller can write a 16480-column projection into
//   a 16640-stride buffer. N must be a multiple of 16.

#define Q4G_NCOL 4

#define Q4G_READ_A(DST, K0) \
  intel_sub_group_2d_block_read_16b_8r16x1c((global void *)X, ald * 2, M, ald * 2, (int2)((K0), m0), \
                                            (private ushort *)&(DST))

#define Q4_GEMM(SFX, MAD)                                                                       \
  KERNEL(128) void gemm_##SFX(global const ushort *X, int ald, global const ushort *W,          \
                              global void *Y, int M, int N, int K, int out_mode, int yld) {     \
    const int sg = get_sub_group_id();                                                         \
    const int lane = get_sub_group_local_id();                                                 \
    const int m0 = get_group_id(1) * 64 + sg * 8; /* grid y: 64-row blocks of M */            \
    const int n0 = get_group_id(0) * (Q4G_NCOL * 16);                                          \
    float8 acc[Q4G_NCOL];                                                                      \
    _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) acc[j] = (float8)(0.0f);              \
    short8 a0, a1;                                                                             \
    if (K >= 16) { Q4G_READ_A(a0, 0); a1 = a0; }                                               \
    for (int k0 = 0; k0 + 16 <= K; k0 += 16) {                                                 \
      if (k0 + 32 <= K) Q4G_READ_A(a1, k0 + 16);                                               \
      _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) {                                   \
        const int col = min(n0 + j * 16 + lane, N - 1);                                        \
        int8 b = as_int8(vload16(0, (global const ushort *)(W + (long)col * K + k0)));         \
        acc[j] = MAD(a0, b, acc[j]);                                                           \
      }                                                                                        \
      a0 = a1;                                                                                 \
    }                                                                                          \
    _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) {                                     \
      const int col = n0 + j * 16;                                                             \
      if (col >= N) continue;                                                                  \
      if (out_mode == 0) {                                                                     \
        uint8 h = as_uint8(acc[j]);                                                            \
        intel_sub_group_2d_block_write_32b_8r16x1c(Y, yld * 4, M, yld * 4,                     \
                                                  (int2)(col, m0), (private uint *)&h);        \
      } else if (out_mode == 1) {                                                              \
        ushort8 h = (ushort8)(f2bf(acc[j][0]), f2bf(acc[j][1]), f2bf(acc[j][2]),               \
                              f2bf(acc[j][3]), f2bf(acc[j][4]), f2bf(acc[j][5]),               \
                              f2bf(acc[j][6]), f2bf(acc[j][7]));                               \
        intel_sub_group_2d_block_write_16b_8r16x1c(Y, yld * 2, M, yld * 2,                     \
                                                  (int2)(col, m0), (private ushort *)&h);      \
      } else if (out_mode == 2) {                                                              \
        half8 h = convert_half8_rte(acc[j]);                                                   \
        intel_sub_group_2d_block_write_16b_8r16x1c(Y, yld * 2, M, yld * 2,                     \
                                                  (int2)(col, m0), (private ushort *)&h);      \
      } else {                                                                                 \
        float8 h;                                                                              \
        for (int r = 0; r < 8; ++r) h[r] = as_float((uint)f2bf(acc[j][r]) << 16);              \
        uint8 u = as_uint8(h);                                                                 \
        intel_sub_group_2d_block_write_32b_8r16x1c(Y, yld * 4, M, yld * 4,                     \
                                                  (int2)(col, m0), (private uint *)&u);        \
      }                                                                                        \
    }                                                                                          \
  }

Q4_GEMM(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16)
Q4_GEMM(f16, intel_sub_group_f16_f16_matrix_mad_k16)

// gemv_bf16 / gemv_f16 (X, ald, W, Y, M, N, K, out_mode, yld): the decode-row twin of gemm_*, M <= 8.
// gemm_* keeps eight sub-groups on eight 8-row A tiles and reads every weight vector once per
// sub-group, so at M = 1 seven of them read weights for zero rows (~120 GB/s on these planes).
// Here a sub-group owns one output column: each lane reads 16 consecutive k of the weight row
// (32 B; the sub-group 512 B contiguous), the X rows come out of cache, and the k partials are
// summed across the lanes at the end. Same out_mode semantics as gemm_*.
#define Q4_GEMV(SFX, CVT)                                                                       \
  KERNEL(256) void gemv_##SFX(global const ushort *X, int ald, global const ushort *W,          \
                              global void *Y, int M, int N, int K, int out_mode, int yld) {     \
    const int lane = get_sub_group_local_id();                                                 \
    const int n = get_group_id(0) * 16 + get_sub_group_id();                                   \
    if (n >= N) return;                                                                        \
    float4 acc[8];                                                                             \
    _Pragma("unroll") for (int m = 0; m < 8; ++m) acc[m] = (float4)(0.0f);                     \
    global const ushort *wr = W + (long)n * K;                                                 \
    for (int k0 = lane * 16; k0 < K; k0 += 256) {                                              \
      const float16 wf = CVT(vload16(0, wr + k0));                                             \
      _Pragma("unroll") for (int m = 0; m < 8; ++m) {                                          \
        if (m < M) {                                                                           \
          const float16 p = CVT(vload16(0, X + (long)m * ald + k0)) * wf;                      \
          acc[m] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                                 \
        }                                                                                      \
      }                                                                                        \
    }                                                                                          \
    _Pragma("unroll") for (int m = 0; m < 8; ++m) {                                            \
      if (m >= M) break;                                                                       \
      const float s = sub_group_reduce_add((acc[m].x + acc[m].y) + (acc[m].z + acc[m].w));     \
      if (lane != 0) continue;                                                                 \
      const long at = (long)m * yld + n;                                                       \
      if (out_mode == 0) ((global float *)Y)[at] = s;                                          \
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                              \
      else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                    \
      else ((global float *)Y)[at] = rbf(s);                                                   \
    }                                                                                          \
  }

#define Q4V_BF(v) as_float16(convert_uint16(v) << 16)
#define Q4V_F16(v) convert_float16(as_half16(v))
Q4_GEMV(bf16, Q4V_BF)
Q4_GEMV(f16, Q4V_F16)

// ---- the prompt-chunk readout: hc_down and hc_upmix read the HC weights once a row (13 MB a row a
// readout, 6.7 GB at 1024 rows), so a chunk of rows takes the down, inject and up projections as DPAS
// GEMMs (gemm_bf16) and these two kernels the element-wise rest, at hc_reduce_act's and hc_upmix's
// rounding points. Y [rows][320] f32 down sums, YI [rows][16] f32 inject sums (4 used), G [rows][10240]
// f32 up projections.
KERNEL(256) void hc_act_dense(global const float *Y, global const float *YI, global ushort *ACT, global float *XS,
                              global ushort *INJ, int HAS_INJ) {
  local float a_s[Q4_HC_LOW];
  const int r = get_group_id(0), i = get_local_id(0);
  for (int c = i; c < Q4_HC_LOW; c += 256) {
    const float v = rbf(rbf(Y[(long)r * Q4_HC_LOW + c]) / (float)Q4_HC_S);
    const float a = rbf(silu_f(v));
    ACT[(long)r * Q4_HC_LOW + c] = f2bf(a);
    a_s[c] = a;
  }
  if (HAS_INJ && i < Q4_HC_S) {
    const float v = rbf(rbf(YI[(long)r * 16 + i]) / (float)Q4_HC_S);
    INJ[(long)r * Q4_HC_S + i] = f2bf(2.0f * rbf(sigmoid_f(v)));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i < Q4_HC_XS) {
    float sum = 0.0f;
    for (int k = 0; k < 32; ++k) { const float a2 = a_s[i * 32 + k]; sum += a2 * a2; }
    XS[(long)r * Q4_HC_XS + i] = sum;
  }
}

KERNEL(256) void hc_mix_dense(global const float *G, global const ushort *NORMED, global ushort *MIXED) {
  const int r = get_group_id(0), d = get_group_id(1) * 256 + get_local_id(0);
  float total = 0.0f;
#pragma unroll
  for (int s = 0; s < Q4_HC_S; ++s) {
    const float gated = rbf(sigmoid_f(rbf(G[(long)r * Q4_HC_S * Q4_HC_D + s * Q4_HC_D + d])));
    const float nv = bf2f(NORMED[((long)r * Q4_HC_S + s) * Q4_HC_D + d]);
    total += rbf(gated * nv);
  }
  MIXED[(long)r * Q4_HC_D + d] = f2bf(rbf(total / (float)Q4_HC_S));
}
// hc_mix_dense_b (Q4_HC_G16): G as the up GEMM's bf16 output (out_mode 1 stores f2bf(acc), so bf2f(G) is hc_mix_dense's
// rbf(G) of the f32 plane): the same values, half of G's bytes written and read.
KERNEL(256) void hc_mix_dense_b(global const ushort *G, global const ushort *NORMED, global ushort *MIXED) {
  const int r = get_group_id(0), d = get_group_id(1) * 256 + get_local_id(0);
  float total = 0.0f;
#pragma unroll
  for (int s = 0; s < Q4_HC_S; ++s) {
    const float gated = rbf(sigmoid_f(bf2f(G[(long)r * Q4_HC_S * Q4_HC_D + s * Q4_HC_D + d])));
    const float nv = bf2f(NORMED[((long)r * Q4_HC_S + s) * Q4_HC_D + d]);
    total += rbf(gated * nv);
  }
  MIXED[(long)r * Q4_HC_D + d] = f2bf(rbf(total / (float)Q4_HC_S));
}

// ---- MXFP8 weights as stored (F8_E4M3 values, one e8m0 exponent a 32 inputs): the dense projections
// without the bf16/fp16 widening. e4m3 x 2^(s-127) has at most 4 significant bits, so it is exact in
// bf16, fp16 and f32: these kernels form the same products as gemv_*/gemm_* over the widened planes
// (same lanes, same k order), at half the bytes. W u8 [N][K], S u8 [N][K/32]; K a multiple of 32.
static inline float e4m3_value(uint b) {
  const float s = (b & 0x80u) ? -1.0f : 1.0f;
  const uint e = (b >> 3) & 15u, m = b & 7u;
  if (e == 15u && m == 7u) return NAN;
  if (e == 0u) return s * (float)m * 0.001953125f; // m/8 x 2^-6
  return s * ldexp(1.0f + (float)m * 0.125f, (int)e - 7);
}
static inline void mx_lut(local float *lut) { (void)lut; }
// e4m3 bits re-laid as fp16 bits (sign to bit 15, exponent+mantissa shifted by 7) is the value x 2^-8
// for normals and subnormals alike (bias 15 vs 7); the scale takes the 2^8 back. Exact, no table. (The
// checkpoint holds no e4m3 NaN, which this would read as 480 x 2^-8.)
static inline float16 mx16(local const float *lut, uchar16 b, float sc) {
  const ushort16 u = convert_ushort16(b);
  const ushort16 h = ((u & (ushort)0x80) << 8) | ((u & (ushort)0x7F) << 7);
  return convert_float16(as_half16(h)) * (sc * 256.0f);
}
static inline float mx_scale(uchar s) { return as_float((uint)s << 23); }

#define Q4_GEMV_MX(SFX, XCVT)                                                                    \
  KERNEL(256) void gemv_mx_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                 global void *Y, int M, int N, int K, int out_mode, int yld) {     \
    local float lut[256];                                                                       \
    mx_lut(lut);                                                                                \
    const int lane = get_sub_group_local_id();                                                  \
    const int n = get_group_id(0) * 16 + get_sub_group_id();                                    \
    if (n >= N) return;                                                                         \
    float4 acc[8];                                                                              \
    _Pragma("unroll") for (int m = 0; m < 8; ++m) acc[m] = (float4)(0.0f);                      \
    global const uchar *wr = W + (long)n * K;                                                   \
    global const uchar *sr = S + (long)n * (K / 32);                                            \
    for (int k0 = lane * 16; k0 < K; k0 += 256) {                                               \
      const float16 wf = mx16(lut, vload16(0, wr + k0), mx_scale(sr[k0 >> 5]));                 \
      _Pragma("unroll") for (int m = 0; m < 8; ++m) {                                           \
        if (m < M) {                                                                            \
          const float16 p = XCVT(vload16(0, X + (long)m * ald + k0)) * wf;                      \
          acc[m] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                                  \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int m = 0; m < 8; ++m) {                                             \
      if (m >= M) break;                                                                        \
      const float s = sub_group_reduce_add((acc[m].x + acc[m].y) + (acc[m].z + acc[m].w));      \
      if (lane != 0) continue;                                                                  \
      const long at = (long)m * yld + n;                                                        \
      if (out_mode == 0) ((global float *)Y)[at] = s;                                           \
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                               \
      else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                     \
      else ((global float *)Y)[at] = rbf(s);                                                    \
    }                                                                                           \
  }
Q4_GEMV_MX(bf16, Q4V_BF)
Q4_GEMV_MX(f16, Q4V_F16)

// The prompt-chunk GEMM over MXFP8: gemm_*'s tile and k order, the B operand decoded in registers.
static inline int8 mx_b_bf16(local const float *lut, global const uchar *w, float sc) {
  const float16 f = mx16(lut, vload16(0, w), 1.0f) * sc;
  ushort16 u;
  u.s0 = f2bf(f.s0); u.s1 = f2bf(f.s1); u.s2 = f2bf(f.s2); u.s3 = f2bf(f.s3);
  u.s4 = f2bf(f.s4); u.s5 = f2bf(f.s5); u.s6 = f2bf(f.s6); u.s7 = f2bf(f.s7);
  u.s8 = f2bf(f.s8); u.s9 = f2bf(f.s9); u.sa = f2bf(f.sa); u.sb = f2bf(f.sb);
  u.sc = f2bf(f.sc); u.sd = f2bf(f.sd); u.se = f2bf(f.se); u.sf = f2bf(f.sf);
  return as_int8(u);
}
static inline int8 mx_b_f16(local const float *lut, global const uchar *w, float sc) {
  return as_int8(convert_half16_rte(mx16(lut, vload16(0, w), 1.0f) * sc));
}

#define Q4_GEMM_MX(SFX, MAD, BCVT)                                                               \
  KERNEL(128) void gemm_mx_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                 global void *Y, int M, int N, int K, int out_mode, int yld) {     \
    local float lut[256];                                                                       \
    mx_lut(lut);                                                                                \
    const int sg = get_sub_group_id();                                                          \
    const int lane = get_sub_group_local_id();                                                  \
    const int m0 = get_group_id(1) * 64 + sg * 8;                                               \
    const int n0 = get_group_id(0) * (Q4G_NCOL * 16);                                           \
    float8 acc[Q4G_NCOL];                                                                       \
    _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) acc[j] = (float8)(0.0f);               \
    short8 a0, a1;                                                                              \
    if (K >= 16) { Q4G_READ_A(a0, 0); a1 = a0; }                                                \
    for (int k0 = 0; k0 + 16 <= K; k0 += 16) {                                                  \
      if (k0 + 32 <= K) Q4G_READ_A(a1, k0 + 16);                                                \
      _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) {                                    \
        const int col = min(n0 + j * 16 + lane, N - 1);                                         \
        const int8 b = BCVT(lut, W + (long)col * K + k0, mx_scale(S[(long)col * (K / 32) + (k0 >> 5)])); \
        acc[j] = MAD(a0, b, acc[j]);                                                            \
      }                                                                                         \
      a0 = a1;                                                                                  \
    }                                                                                           \
    _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) {                                      \
      const int col = n0 + j * 16;                                                              \
      if (col >= N) continue;                                                                   \
      if (out_mode == 0) {                                                                      \
        uint8 h = as_uint8(acc[j]);                                                             \
        intel_sub_group_2d_block_write_32b_8r16x1c(Y, yld * 4, M, yld * 4, (int2)(col, m0), (private uint *)&h); \
      } else if (out_mode == 1) {                                                               \
        ushort8 h = (ushort8)(f2bf(acc[j][0]), f2bf(acc[j][1]), f2bf(acc[j][2]), f2bf(acc[j][3]), \
                              f2bf(acc[j][4]), f2bf(acc[j][5]), f2bf(acc[j][6]), f2bf(acc[j][7])); \
        intel_sub_group_2d_block_write_16b_8r16x1c(Y, yld * 2, M, yld * 2, (int2)(col, m0), (private ushort *)&h); \
      } else if (out_mode == 2) {                                                               \
        half8 h = convert_half8_rte(acc[j]);                                                    \
        intel_sub_group_2d_block_write_16b_8r16x1c(Y, yld * 2, M, yld * 2, (int2)(col, m0), (private ushort *)&h); \
      } else {                                                                                  \
        float8 h;                                                                               \
        for (int r = 0; r < 8; ++r) h[r] = as_float((uint)f2bf(acc[j][r]) << 16);               \
        uint8 u = as_uint8(h);                                                                  \
        intel_sub_group_2d_block_write_32b_8r16x1c(Y, yld * 4, M, yld * 4, (int2)(col, m0), (private uint *)&u); \
      }                                                                                         \
    }                                                                                           \
  }
Q4_GEMM_MX(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, mx_b_bf16)
Q4_GEMM_MX(f16, intel_sub_group_f16_f16_matrix_mad_k16, mx_b_f16)

// gemm_mx_r8_*: gemm_mx_*'s tile and k order for M <= 8 rows (a batched decode step): every sub-group takes the
// one 8-row A tile and its own 64 output columns, so the XMX does the rows (gemm_mx at M <= 8 left seven of its
// eight sub-groups on empty rows, each re-reading the weights). Not gemv_mx's bits: CPU-gated (Q4_MX_DPAS).
#define Q4_GEMM_MXR8(SFX, MAD, BCVT)                                                               \
  KERNEL(128) void gemm_mx_r8_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                 global void *Y, int M, int N, int K, int out_mode, int yld) {     \
    local float lut[256];                                                                       \
    mx_lut(lut);                                                                                \
    const int sg = get_sub_group_id();                                                          \
    const int lane = get_sub_group_local_id();                                                  \
    const int m0 = 0;                                               \
    const int n0 = (get_group_id(0) * 8 + sg) * (Q4G_NCOL * 16);                                           \
    if (n0 >= N) return;                                                                        \
    float8 acc[Q4G_NCOL];                                                                       \
    _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) acc[j] = (float8)(0.0f);               \
    short8 a0, a1;                                                                              \
    if (K >= 16) { Q4G_READ_A(a0, 0); a1 = a0; }                                                \
    for (int k0 = 0; k0 + 16 <= K; k0 += 16) {                                                  \
      if (k0 + 32 <= K) Q4G_READ_A(a1, k0 + 16);                                                \
      _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) {                                    \
        const int col = min(n0 + j * 16 + lane, N - 1);                                         \
        const int8 b = BCVT(lut, W + (long)col * K + k0, mx_scale(S[(long)col * (K / 32) + (k0 >> 5)])); \
        acc[j] = MAD(a0, b, acc[j]);                                                            \
      }                                                                                         \
      a0 = a1;                                                                                  \
    }                                                                                           \
    _Pragma("unroll") for (int j = 0; j < Q4G_NCOL; ++j) {                                      \
      const int col = n0 + j * 16;                                                              \
      if (col >= N) continue;                                                                   \
      if (out_mode == 0) {                                                                      \
        uint8 h = as_uint8(acc[j]);                                                             \
        intel_sub_group_2d_block_write_32b_8r16x1c(Y, yld * 4, M, yld * 4, (int2)(col, m0), (private uint *)&h); \
      } else if (out_mode == 1) {                                                               \
        ushort8 h = (ushort8)(f2bf(acc[j][0]), f2bf(acc[j][1]), f2bf(acc[j][2]), f2bf(acc[j][3]), \
                              f2bf(acc[j][4]), f2bf(acc[j][5]), f2bf(acc[j][6]), f2bf(acc[j][7])); \
        intel_sub_group_2d_block_write_16b_8r16x1c(Y, yld * 2, M, yld * 2, (int2)(col, m0), (private ushort *)&h); \
      } else if (out_mode == 2) {                                                               \
        half8 h = convert_half8_rte(acc[j]);                                                    \
        intel_sub_group_2d_block_write_16b_8r16x1c(Y, yld * 2, M, yld * 2, (int2)(col, m0), (private ushort *)&h); \
      } else {                                                                                  \
        float8 h;                                                                               \
        for (int r = 0; r < 8; ++r) h[r] = as_float((uint)f2bf(acc[j][r]) << 16);               \
        uint8 u = as_uint8(h);                                                                  \
        intel_sub_group_2d_block_write_32b_8r16x1c(Y, yld * 4, M, yld * 4, (int2)(col, m0), (private uint *)&u); \
      }                                                                                         \
    }                                                                                           \
  }
Q4_GEMM_MXR8(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, mx_b_bf16)
Q4_GEMM_MXR8(f16, intel_sub_group_f16_f16_matrix_mad_k16, mx_b_f16)
// gemm_mx_t8_*: gemm_mx_r8 with the weights loaded the way a decode GEMV streams them: a transposed 2D block
// read hands each lane 32 contiguous fp8 bytes of its own column (16 columns x 32 k a load, one e8m0 block),
// decoded in registers to two k16 B operands. gemm_mx's k16 order, so gemm_mx_r8's sums. Q4_MX_DPAS=2.
#define Q4_GEMM_MXT8(SFX, MAD, CVT16, NCT)                                                            \
  KERNEL(128) void gemm_mx_t##NCT##_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                    global void *Y, int M, int N, int K, int out_mode, int yld) { \
    const int sg = get_sub_group_id();                                                          \
    const int lane = get_sub_group_local_id();                                                  \
    const int m0 = 0;                                                                           \
    const int n0 = (get_group_id(0) * 8 + sg) * (NCT * 16);                                \
    if (n0 >= N) return;                                                                        \
    float8 acc[NCT];                                                                       \
    _Pragma("unroll") for (int j = 0; j < NCT; ++j) acc[j] = (float8)(0.0f);               \
    for (int k0 = 0; k0 + 32 <= K; k0 += 32) {                                                  \
      short8 a0, a1;                                                                            \
      Q4G_READ_A(a0, k0);                                                                       \
      Q4G_READ_A(a1, k0 + 16);                                                                  \
      _Pragma("unroll") for (int j = 0; j < NCT; ++j) {                                    \
        const int nb = n0 + j * 16;                                                             \
        uint8 raw;                                                                              \
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K, N, K, (int2)(k0 / 4, nb), (private uint *)&raw); \
        const int col = min(nb + lane, N - 1);                                                  \
        const float sc = mx_scale(S[(long)col * (K / 32) + (k0 >> 5)]);                         \
        const uchar16 lo = as_uchar16(raw.s0123), hi = as_uchar16(raw.s4567);                   \
        acc[j] = MAD(a0, CVT16(mx16(0, lo, sc)), acc[j]);                                       \
        acc[j] = MAD(a1, CVT16(mx16(0, hi, sc)), acc[j]);                                       \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int j = 0; j < NCT; ++j) {                                      \
      const int col = n0 + j * 16;                                                              \
      if (col >= N) continue;                                                                   \
      if (out_mode == 0) {                                                                      \
        uint8 h = as_uint8(acc[j]);                                                             \
        intel_sub_group_2d_block_write_32b_8r16x1c(Y, yld * 4, M, yld * 4, (int2)(col, m0), (private uint *)&h); \
      } else if (out_mode == 1) {                                                               \
        ushort8 h = (ushort8)(f2bf(acc[j][0]), f2bf(acc[j][1]), f2bf(acc[j][2]), f2bf(acc[j][3]), \
                              f2bf(acc[j][4]), f2bf(acc[j][5]), f2bf(acc[j][6]), f2bf(acc[j][7])); \
        intel_sub_group_2d_block_write_16b_8r16x1c(Y, yld * 2, M, yld * 2, (int2)(col, m0), (private ushort *)&h); \
      } else if (out_mode == 2) {                                                               \
        half8 h = convert_half8_rte(acc[j]);                                                    \
        intel_sub_group_2d_block_write_16b_8r16x1c(Y, yld * 2, M, yld * 2, (int2)(col, m0), (private ushort *)&h); \
      } else {                                                                                  \
        float8 h;                                                                               \
        for (int r = 0; r < 8; ++r) h[r] = as_float((uint)f2bf(acc[j][r]) << 16);               \
        uint8 u = as_uint8(h);                                                                  \
        intel_sub_group_2d_block_write_32b_8r16x1c(Y, yld * 4, M, yld * 4, (int2)(col, m0), (private uint *)&u); \
      }                                                                                         \
    }                                                                                           \
  }
static inline int8 cvt16_bf16(float16 f) {
  ushort16 u;
  u.s0 = f2bf(f.s0); u.s1 = f2bf(f.s1); u.s2 = f2bf(f.s2); u.s3 = f2bf(f.s3);
  u.s4 = f2bf(f.s4); u.s5 = f2bf(f.s5); u.s6 = f2bf(f.s6); u.s7 = f2bf(f.s7);
  u.s8 = f2bf(f.s8); u.s9 = f2bf(f.s9); u.sa = f2bf(f.sa); u.sb = f2bf(f.sb);
  u.sc = f2bf(f.sc); u.sd = f2bf(f.sd); u.se = f2bf(f.se); u.sf = f2bf(f.sf);
  return as_int8(u);
}
static inline int8 cvt16_f16(float16 f) { return as_int8(convert_half16_rte(f)); }
Q4_GEMM_MXT8(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, cvt16_bf16, 4)
Q4_GEMM_MXT8(f16, intel_sub_group_f16_f16_matrix_mad_k16, cvt16_f16, 4)
Q4_GEMM_MXT8(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, cvt16_bf16, 1)
Q4_GEMM_MXT8(f16, intel_sub_group_f16_f16_matrix_mad_k16, cvt16_f16, 1)

// ---- bandwidth probes (Q4_MODE=bw): the MXFP8 GEMV's read pattern without its math. bw_rows: a
// sub-group a K-byte row, 16 B a lane a step (gemv_mx_*); bw_rows4: four rows a sub-group, their four
// 16-B loads issued before any is used; bw_flat: 64 B a lane a step over the whole buffer.
KERNEL(256) void bw_rows(global const uchar *W, global uint *OUT, int N, int K) {
  const int lane = get_sub_group_local_id(), n = get_group_id(0) * 16 + get_sub_group_id();
  if (n >= N) return;
  uint acc = 0;
  for (int k0 = lane * 16; k0 < K; k0 += 256) {
    const uint4 v = as_uint4(vload16(0, W + (long)n * K + k0));
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) OUT[n] = acc;
}
KERNEL(256) void bw_rows4(global const uchar *W, global uint *OUT, int N, int K) {
  const int lane = get_sub_group_local_id(), n0 = (get_group_id(0) * 16 + get_sub_group_id()) * 4;
  if (n0 >= N) return;
  uint acc = 0;
  for (int k0 = lane * 16; k0 < K; k0 += 256) {
    uint4 v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = as_uint4(vload16(0, W + (long)(n0 + r) * K + k0));
#pragma unroll
    for (int r = 0; r < 4; ++r) acc ^= v[r].x ^ v[r].y ^ v[r].z ^ v[r].w;
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) OUT[n0 / 4] = acc;
}
KERNEL(256) void bw_flat(global const uchar *W, global uint *OUT, long bytes) {
  const long g = get_global_id(0), stride = get_global_size(0) * 64;
  uint acc = 0;
  for (long i = g * 64; i + 64 <= bytes; i += stride) {
    const uint16 v = vload16(0, (global const uint *)(W + i));
    acc ^= v.s0 ^ v.s5 ^ v.sa ^ v.sf ^ v.s3;
  }
  if (acc == 0x12345678u) OUT[0] = acc;
}

// gemv_mx_c4_*: four output columns a sub-group (M <= 2): the activation row is read once for four weight
// rows and four 16-B weight loads are in flight a step. Each column's lane sums keep gemv_mx_*'s order,
// so the outputs are the same bits.
#define Q4_GEMV_MX4(SFX, XCVT)                                                                   \
  KERNEL(256) void gemv_mx_c4_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                    global void *Y, int M, int N, int K, int out_mode, int yld) { \
    const int lane = get_sub_group_local_id();                                                  \
    const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * 4;                             \
    if (n0 >= N) return;                                                                        \
    float4 acc[2][4];                                                                           \
    _Pragma("unroll") for (int m = 0; m < 2; ++m) _Pragma("unroll") for (int c = 0; c < 4; ++c) acc[m][c] = (float4)(0.0f); \
    for (int k0 = lane * 16; k0 < K; k0 += 256) {                                               \
      uchar16 wb[4];                                                                            \
      float sc[4];                                                                              \
      _Pragma("unroll") for (int c = 0; c < 4; ++c) {                                           \
        const int n = min(n0 + c, N - 1);                                                       \
        wb[c] = vload16(0, W + (long)n * K + k0);                                               \
        sc[c] = mx_scale(S[(long)n * (K / 32) + (k0 >> 5)]);                                     \
      }                                                                                         \
      _Pragma("unroll") for (int m = 0; m < 2; ++m) {                                           \
        if (m < M) {                                                                            \
          const float16 xf = XCVT(vload16(0, X + (long)m * ald + k0));                          \
          _Pragma("unroll") for (int c = 0; c < 4; ++c) {                                       \
            const float16 p = xf * mx16(0, wb[c], sc[c]);                                       \
            acc[m][c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                             \
          }                                                                                     \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int m = 0; m < 2; ++m) {                                             \
      if (m >= M) break;                                                                        \
      _Pragma("unroll") for (int c = 0; c < 4; ++c) {                                           \
        const float s = sub_group_reduce_add((acc[m][c].x + acc[m][c].y) + (acc[m][c].z + acc[m][c].w)); \
        if (lane != 0 || n0 + c >= N) continue;                                                 \
        const long at = (long)m * yld + n0 + c;                                                 \
        if (out_mode == 0) ((global float *)Y)[at] = s;                                         \
        else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                             \
        else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                   \
        else ((global float *)Y)[at] = rbf(s);                                                  \
      }                                                                                         \
    }                                                                                           \
  }
Q4_GEMV_MX4(bf16, Q4V_BF)
Q4_GEMV_MX4(f16, Q4V_F16)

// gemv_mx_c8_*: one row (M == 1), eight output columns a sub-group: eight weight loads in flight a step.
#define Q4_GEMV_MX8(SFX, XCVT)                                                                   \
  KERNEL(256) void gemv_mx_c8_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                    global void *Y, int M, int N, int K, int out_mode, int yld) { \
    const int lane = get_sub_group_local_id();                                                  \
    const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * 8;                             \
    if (n0 >= N) return;                                                                        \
    float4 acc[8];                                                                              \
    _Pragma("unroll") for (int c = 0; c < 8; ++c) acc[c] = (float4)(0.0f);                      \
    for (int k0 = lane * 16; k0 < K; k0 += 256) {                                               \
      uchar16 wb[8];                                                                            \
      float sc[8];                                                                              \
      _Pragma("unroll") for (int c = 0; c < 8; ++c) {                                           \
        const int n = min(n0 + c, N - 1);                                                       \
        wb[c] = vload16(0, W + (long)n * K + k0);                                               \
        sc[c] = mx_scale(S[(long)n * (K / 32) + (k0 >> 5)]);                                     \
      }                                                                                         \
      const float16 xf = XCVT(vload16(0, X + k0));                                              \
      _Pragma("unroll") for (int c = 0; c < 8; ++c) {                                           \
        const float16 p = xf * mx16(0, wb[c], sc[c]);                                           \
        acc[c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                                    \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int c = 0; c < 8; ++c) {                                             \
      const float s = sub_group_reduce_add((acc[c].x + acc[c].y) + (acc[c].z + acc[c].w));      \
      if (lane != 0 || n0 + c >= N) continue;                                                   \
      const long at = n0 + c;                                                                   \
      if (out_mode == 0) ((global float *)Y)[at] = s;                                           \
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                               \
      else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                     \
      else ((global float *)Y)[at] = rbf(s);                                                    \
    }                                                                                           \
  }
Q4_GEMV_MX8(bf16, Q4V_BF)
Q4_GEMV_MX8(f16, Q4V_F16)

// ---- the decode readout (one row): hc_down's and hc_upmix's sums in their own order, with wide loads.
// hc_down_v: a sub-group a (row, down row, stream slice). Lane L of hc_down's sub-group w summed the
// elements L + 16w + 256j over j; a block read of 256 at 256j hands lane L exactly those 16 (one a w),
// so acc[w] is that thread's sum, the reduce is that sub-group's, and the w sum is hc_down's red[] sum.
KERNEL(256) void hc_down_v(global const ushort *NORMED, global const ushort *W, global float *PART, int NDN, int rows) {
  const int g = get_group_id(0) * 16 + get_sub_group_id();
  if (g >= rows * NDN * Q4_HC_S) return;
  const int r = g / (NDN * Q4_HC_S), j = (g / Q4_HC_S) % NDN, sl = g % Q4_HC_S;
  const global ushort *x = NORMED + (long)r * Q4_HC_WIDE + (long)sl * Q4_HC_D;
  const global ushort *w = W + (long)j * Q4_HC_WIDE + (long)sl * Q4_HC_D;
  float acc[16];
#pragma unroll
  for (int u = 0; u < 16; ++u) acc[u] = 0.0f;
  for (int k0 = 0; k0 < Q4_HC_D; k0 += 256) {
    const ushort16 xv = intel_sub_group_block_read_us16((global ushort *)(x + k0));
    const ushort16 wv = intel_sub_group_block_read_us16((global ushort *)(w + k0));
    const float16 p = Q4V_BF(xv) * Q4V_BF(wv);
    acc[0] += p.s0; acc[1] += p.s1; acc[2] += p.s2; acc[3] += p.s3;
    acc[4] += p.s4; acc[5] += p.s5; acc[6] += p.s6; acc[7] += p.s7;
    acc[8] += p.s8; acc[9] += p.s9; acc[10] += p.sa; acc[11] += p.sb;
    acc[12] += p.sc; acc[13] += p.sd; acc[14] += p.se; acc[15] += p.sf;
  }
  float t = 0.0f;
#pragma unroll
  for (int u = 0; u < 16; ++u) t += sub_group_reduce_add(acc[u]);
  if (get_sub_group_local_id() == 0) PART[((long)sl * rows + r) * NDN + j] = t;
}

// hc_up_v: G[c] = ACT . UP[c] for one row, a work-item a column, q in hc_upmix's order (0..319), the
// row read 16 at a time. hc_mix_dense then gates and mixes as hc_upmix did.
KERNEL(256) void hc_up_v(global const ushort *ACT, global const ushort *W, global float *G) {
  const int c = get_global_id(0);
  if (c >= Q4_HC_WIDE) return;
  const global ushort *wr = W + (long)c * Q4_HC_LOW;
  float acc = 0.0f;
  for (int q0 = 0; q0 < Q4_HC_LOW; q0 += 16) {
    const float16 p = Q4V_BF(vload16(0, wr + q0)) * Q4V_BF(vload16(0, ACT + q0));
    acc += p.s0; acc += p.s1; acc += p.s2; acc += p.s3; acc += p.s4; acc += p.s5; acc += p.s6; acc += p.s7;
    acc += p.s8; acc += p.s9; acc += p.sa; acc += p.sb; acc += p.sc; acc += p.sd; acc += p.se; acc += p.sf;
  }
  G[c] = acc;
}

// hc_up_v2: hc_up_v with the column's 20 weight loads (and the 20 act loads) issued before any is used;
// the products and the sum are hc_up_v's, in its order: the same bits.
// Grid (WIDE / 256, rows): row get_group_id(1)'s act and G rows (one row: the decode readout).
KERNEL(256) void hc_up_v2(global const ushort *ACT, global const ushort *W, global float *G) {
  const int c = get_global_id(0);
  if (c >= Q4_HC_WIDE) return;
  ACT += (long)get_group_id(1) * Q4_HC_LOW;
  G += (long)get_group_id(1) * Q4_HC_WIDE;
  const global ushort *wr = W + (long)c * Q4_HC_LOW;
  ushort16 wv[Q4_HC_LOW / 16];
#pragma unroll
  for (int i = 0; i < Q4_HC_LOW / 16; ++i) wv[i] = vload16(0, wr + i * 16);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < Q4_HC_LOW / 16; ++i) {
    const float16 p = Q4V_BF(wv[i]) * Q4V_BF(vload16(0, ACT + i * 16));
    acc += p.s0; acc += p.s1; acc += p.s2; acc += p.s3; acc += p.s4; acc += p.s5; acc += p.s6; acc += p.s7;
    acc += p.s8; acc += p.s9; acc += p.sa; acc += p.sb; acc += p.sc; acc += p.sd; acc += p.se; acc += p.sf;
  }
  G[c] = acc;
}

// hc_upmix_f: a decode readout's hc_reduce_act + hc_up_v2 + hc_mix_dense in one kernel (rows <= 8), the same
// arithmetic: a work-group of 256 = 4 streams x 64 output columns recomputes the 320 activations from the four
// down partials in hc_reduce_act's order (work-group 0 also writes ACT, INJ and XS as it did), each work-item
// makes its column's gate as hc_up_v2 does (into local memory), and 64 of them mix the 4 streams as
// hc_mix_dense does. X16 (nullable): the mixed row as fp16 too (fn_bf16_to_f16's, for the router and experts).
// Grid (D / 64, rows).
KERNEL(256) void hc_upmix_f(global const float *PART, global ushort *ACT, global float *XS, global ushort *INJ, int HAS_INJ,
                            int M, global const ushort *W, global const ushort *NORMED, global ushort *MIXED, global half *X16) {
  local float a_s[Q4_HC_LOW];
  local float g_s[Q4_HC_S][64];
  const int r = get_group_id(1), i = get_local_id(0);
  const bool first = get_group_id(0) == 0;
  const int n = Q4_HC_LOW + (HAS_INJ ? Q4_HC_S : 0);
  for (int j = i; j < n; j += 256) {
    float v = PART[(long)r * Q4_HC_NDN + j];
#pragma unroll
    for (int s = 1; s < Q4_HC_S; ++s) v += PART[((long)s * M + r) * Q4_HC_NDN + j];
    v = rbf(rbf(v) / (float)Q4_HC_S);
    if (j < Q4_HC_LOW) {
      const float a = rbf(silu_f(v));
      a_s[j] = a;
      if (first) ACT[(long)r * Q4_HC_LOW + j] = f2bf(a);
    } else if (first) {
      INJ[(long)r * Q4_HC_S + (j - Q4_HC_LOW)] = f2bf(2.0f * rbf(sigmoid_f(v)));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (first && i < Q4_HC_XS) {
    float sum = 0.0f;
    for (int k = 0; k < 32; ++k) { const float a2 = a_s[i * 32 + k]; sum += a2 * a2; }
    XS[(long)r * Q4_HC_XS + i] = sum;
  }
  const int s = i / 64, dl = i % 64, d = get_group_id(0) * 64 + dl;
  {
    const global ushort *wr = W + (long)(s * Q4_HC_D + d) * Q4_HC_LOW;
    ushort16 wv[Q4_HC_LOW / 16];
#pragma unroll
    for (int q = 0; q < Q4_HC_LOW / 16; ++q) wv[q] = vload16(0, wr + q * 16);
    float acc = 0.0f;
#pragma unroll
    for (int q = 0; q < Q4_HC_LOW / 16; ++q) {
      float16 av;
      av.s0 = a_s[q * 16 + 0]; av.s1 = a_s[q * 16 + 1]; av.s2 = a_s[q * 16 + 2]; av.s3 = a_s[q * 16 + 3];
      av.s4 = a_s[q * 16 + 4]; av.s5 = a_s[q * 16 + 5]; av.s6 = a_s[q * 16 + 6]; av.s7 = a_s[q * 16 + 7];
      av.s8 = a_s[q * 16 + 8]; av.s9 = a_s[q * 16 + 9]; av.sa = a_s[q * 16 + 10]; av.sb = a_s[q * 16 + 11];
      av.sc = a_s[q * 16 + 12]; av.sd = a_s[q * 16 + 13]; av.se = a_s[q * 16 + 14]; av.sf = a_s[q * 16 + 15];
      const float16 p = Q4V_BF(wv[q]) * av;
      acc += p.s0; acc += p.s1; acc += p.s2; acc += p.s3; acc += p.s4; acc += p.s5; acc += p.s6; acc += p.s7;
      acc += p.s8; acc += p.s9; acc += p.sa; acc += p.sb; acc += p.sc; acc += p.sd; acc += p.se; acc += p.sf;
    }
    g_s[s][dl] = acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i < 64) {
    float total = 0.0f;
#pragma unroll
    for (int t = 0; t < Q4_HC_S; ++t) {
      const float gated = rbf(sigmoid_f(rbf(g_s[t][i])));
      const float nv = bf2f(NORMED[((long)r * Q4_HC_S + t) * Q4_HC_D + d]);
      total += rbf(gated * nv);
    }
    const ushort m = f2bf(rbf(total / (float)Q4_HC_S));
    MIXED[(long)r * Q4_HC_D + d] = m;
    if (X16) X16[(long)r * Q4_HC_D + d] = convert_half_rte(bf2f(m));
  }
}

// Y[n] = X . W[n] for one bf16 row, eight bf16 weight rows a sub-group.
KERNEL(256) void gemv_bf16_c8(global const ushort *X, global const ushort *W, global float *Y, int N, int K) {
  const int lane = get_sub_group_local_id();
  const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * 8;
  if (n0 >= N) return;
  float4 acc[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) acc[c] = (float4)(0.0f);
  for (int k0 = lane * 16; k0 < K; k0 += 256) {
    ushort16 wb[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) wb[c] = vload16(0, W + (long)min(n0 + c, N - 1) * K + k0);
    const float16 xf = Q4V_BF(vload16(0, X + k0));
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float16 p = xf * Q4V_BF(wb[c]);
      acc[c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);
    }
  }
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const float s = sub_group_reduce_add((acc[c].x + acc[c].y) + (acc[c].z + acc[c].w));
    if (lane == 0 && n0 + c < N) Y[n0 + c] = s;
  }
}

// ---- hc_writeback_norm split for small row counts (a work-group a row was 10x under-filled at
// decode): hc_wb_pss does one (row, column slice) - the writeback and that slice's per-stream sums,
// the same reduces as hc_writeback_norm's slice c - and hc_wb_norm sums the ten slices in c order
// (the same `all`), then normalizes its slice. HOUT is H in place, so hc_wb_norm reads the values the
// writeback stored (bf16-exact). Same bits as hc_writeback_norm.
KERNEL(256) void hc_wb_pss(global const ushort *H, global ushort *HOUT, global float *PSS,
                           global const float *BR, global const ushort *INJ, int MODE) {
  local float red[16][Q4_HC_S];
  const int r = get_group_id(0), c = get_group_id(1), tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int d = c * 256 + tid;
  const float br = MODE ? rbf(BR[(long)r * Q4_HC_D + d]) : 0.0f;
#pragma unroll
  for (int s = 0; s < Q4_HC_S; ++s) {
    const long at = ((long)r * Q4_HC_S + s) * Q4_HC_D + d;
    float v = bf2f(H[at]);
    if (MODE) {
      v = rbf(fma(br, bf2f(INJ[r * Q4_HC_S + s]), v));
      HOUT[at] = f2bf(v);
    }
    const float ss = sub_group_reduce_add(v * v);
    if (lane == 0) red[sg][s] = ss;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid < Q4_HC_S) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 16; ++w) total += red[w][tid];
    PSS[((long)r * Q4_HC_NC + c) * Q4_HC_S + tid] = total;
  }
}
// hc_wb_pss4: hc_wb_pss reading the branch as the TP exchange's four slots (ar_sum4r's rank-order sum, rounded
// once, folded in): the same value, one kernel fewer an exchange.
KERNEL(256) void hc_wb_pss4(global const ushort *H, global ushort *HOUT, global float *PSS, global const float *B0,
                            global const float *B1, global const float *B2, global const float *B3, global const ushort *INJ, int MODE) {
  local float red[16][Q4_HC_S];
  const int r = get_group_id(0), c = get_group_id(1), tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int d = c * 256 + tid;
  const long bi = (long)r * Q4_HC_D + d;
  const float br = MODE ? rbf(((B0[bi] + B1[bi]) + B2[bi]) + B3[bi]) : 0.0f;
#pragma unroll
  for (int s = 0; s < Q4_HC_S; ++s) {
    const long at = ((long)r * Q4_HC_S + s) * Q4_HC_D + d;
    float v = bf2f(H[at]);
    if (MODE) {
      v = rbf(fma(br, bf2f(INJ[r * Q4_HC_S + s]), v));
      HOUT[at] = f2bf(v);
    }
    const float ss = sub_group_reduce_add(v * v);
    if (lane == 0) red[sg][s] = ss;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid < Q4_HC_S) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 16; ++w) total += red[w][tid];
    PSS[((long)r * Q4_HC_NC + c) * Q4_HC_S + tid] = total;
  }
}
KERNEL(256) void hc_wb_norm(global const ushort *HOUT, global const float *PSS, global const float *SCALE,
                            global ushort *NORMED, global float *RINV, float eps) {
  const int r = get_group_id(0), c = get_group_id(1), tid = get_local_id(0);
  float rinv[Q4_HC_S];
#pragma unroll
  for (int s = 0; s < Q4_HC_S; ++s) {
    float all = 0.0f;
#pragma unroll
    for (int cc = 0; cc < Q4_HC_NC; ++cc) all += PSS[((long)r * Q4_HC_NC + cc) * Q4_HC_S + s];
    rinv[s] = rsqrt(all / (float)Q4_HC_D + eps);
  }
  if (c == 0 && tid < Q4_HC_S) RINV[(long)r * Q4_HC_S + tid] = rinv[tid];
#pragma unroll
  for (int s = 0; s < Q4_HC_S; ++s) {
    const int col = s * Q4_HC_D + c * 256 + tid;
    const long at = ((long)r * Q4_HC_S + s) * Q4_HC_D + c * 256 + tid;
    NORMED[at] = f2bf(bf2f(HOUT[at]) * rinv[s] * SCALE[col]);
  }
}

// gemv_c8_*: gemv_* for one row (M == 1), eight output columns a sub-group: the same lane sums and
// reduce per column (same bits), eight weight loads in flight a step.
#define Q4_GEMV_C8(SFX, CVT)                                                                    \
  KERNEL(256) void gemv_c8_##SFX(global const ushort *X, int ald, global const ushort *W,       \
                                 global void *Y, int M, int N, int K, int out_mode, int yld) {  \
    const int lane = get_sub_group_local_id();                                                 \
    const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * 8;                            \
    if (n0 >= N) return;                                                                       \
    float4 acc[8];                                                                             \
    _Pragma("unroll") for (int c = 0; c < 8; ++c) acc[c] = (float4)(0.0f);                     \
    for (int k0 = lane * 16; k0 < K; k0 += 256) {                                              \
      ushort16 wb[8];                                                                          \
      _Pragma("unroll") for (int c = 0; c < 8; ++c) wb[c] = vload16(0, W + (long)min(n0 + c, N - 1) * K + k0); \
      const float16 xf = CVT(vload16(0, X + k0));                                              \
      _Pragma("unroll") for (int c = 0; c < 8; ++c) {                                          \
        const float16 p = xf * CVT(wb[c]);                                                     \
        acc[c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                                   \
      }                                                                                        \
    }                                                                                          \
    _Pragma("unroll") for (int c = 0; c < 8; ++c) {                                            \
      const float s = sub_group_reduce_add((acc[c].x + acc[c].y) + (acc[c].z + acc[c].w));     \
      if (lane != 0 || n0 + c >= N) continue;                                                  \
      const long at = n0 + c;                                                                  \
      if (out_mode == 0) ((global float *)Y)[at] = s;                                          \
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                              \
      else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                    \
      else ((global float *)Y)[at] = rbf(s);                                                   \
    }                                                                                          \
  }
Q4_GEMV_C8(bf16, Q4V_BF)
Q4_GEMV_C8(f16, Q4V_F16)

// gemv_mx_c{C}d{D}_*: one row, C output columns a sub-group, D k-steps of weight loads issued before
// any is used (C x D 16-B loads in flight a lane). Each column's lane sum still runs k ascending, the
// reduce is gemv_mx's: same bits for every C and D.
#define Q4_GEMV_MXCD(C, DD, SFX, XCVT)                                                           \
  KERNEL(256) void gemv_mx_c##C##d##DD##_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                    global void *Y, int M, int N, int K, int out_mode, int yld) { \
    const int lane = get_sub_group_local_id();                                                  \
    const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * C;                             \
    if (n0 >= N) return;                                                                        \
    float4 acc[C];                                                                              \
    _Pragma("unroll") for (int c = 0; c < C; ++c) acc[c] = (float4)(0.0f);                      \
    for (int kb = lane * 16; kb < K; kb += 256 * DD) {                                          \
      uchar16 wb[DD][C];                                                                        \
      float sc[DD][C];                                                                          \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = min(kb + 256 * u, K - 16);                                               \
        _Pragma("unroll") for (int c = 0; c < C; ++c) {                                         \
          const int n = min(n0 + c, N - 1);                                                     \
          wb[u][c] = vload16(0, W + (long)n * K + k0);                                          \
          sc[u][c] = mx_scale(S[(long)n * (K / 32) + (k0 >> 5)]);                               \
        }                                                                                       \
      }                                                                                         \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = kb + 256 * u;                                                            \
        if (k0 < K) {                                                                           \
          const float16 xf = XCVT(vload16(0, X + k0));                                          \
          _Pragma("unroll") for (int c = 0; c < C; ++c) {                                       \
            const float16 p = xf * mx16(0, wb[u][c], sc[u][c]);                                 \
            acc[c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                                \
          }                                                                                     \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int c = 0; c < C; ++c) {                                             \
      const float s = sub_group_reduce_add((acc[c].x + acc[c].y) + (acc[c].z + acc[c].w));      \
      if (lane != 0 || n0 + c >= N) continue;                                                   \
      const long at = n0 + c;                                                                   \
      if (out_mode == 0) ((global float *)Y)[at] = s;                                           \
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                               \
      else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                     \
      else ((global float *)Y)[at] = rbf(s);                                                    \
    }                                                                                           \
  }
Q4_GEMV_MXCD(8, 2, bf16, Q4V_BF)
Q4_GEMV_MXCD(4, 4, bf16, Q4V_BF)
Q4_GEMV_MXCD(2, 8, bf16, Q4V_BF)
Q4_GEMV_MXCD(1, 8, bf16, Q4V_BF)
Q4_GEMV_MXCD(8, 2, f16, Q4V_F16)
Q4_GEMV_MXCD(4, 4, f16, Q4V_F16)
Q4_GEMV_MXCD(2, 8, f16, Q4V_F16)
Q4_GEMV_MXCD(1, 8, f16, Q4V_F16)

// gemv_c{C}d{D}_*: gemv_*'s one-row form for 16-bit weights (the router), C output columns a sub-group, D
// k-steps of weight loads issued before any is used. Each column's lane sum runs k ascending with gemv_*'s
// expression and reduce: the same bits as gemv_* at M = 1.
#define Q4_GEMV_CD(C, DD, SFX, CVT)                                                              \
  KERNEL(256) void gemv_c##C##d##DD##_##SFX(global const ushort *X, int ald, global const ushort *W, \
                                    global void *Y, int M, int N, int K, int out_mode, int yld) { \
    const int lane = get_sub_group_local_id();                                                  \
    const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * C;                             \
    if (n0 >= N) return;                                                                        \
    float4 acc[C];                                                                              \
    _Pragma("unroll") for (int c = 0; c < C; ++c) acc[c] = (float4)(0.0f);                      \
    for (int kb = lane * 16; kb < K; kb += 256 * DD) {                                          \
      ushort16 wb[DD][C];                                                                       \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = min(kb + 256 * u, K - 16);                                               \
        _Pragma("unroll") for (int c = 0; c < C; ++c) wb[u][c] = vload16(0, W + (long)min(n0 + c, N - 1) * K + k0); \
      }                                                                                         \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = kb + 256 * u;                                                            \
        if (k0 < K) {                                                                           \
          const float16 xf = CVT(vload16(0, X + k0));                                           \
          _Pragma("unroll") for (int c = 0; c < C; ++c) {                                       \
            const float16 p = xf * CVT(wb[u][c]);                                               \
            acc[c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                                \
          }                                                                                     \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int c = 0; c < C; ++c) {                                             \
      const float s = sub_group_reduce_add((acc[c].x + acc[c].y) + (acc[c].z + acc[c].w));      \
      if (lane != 0 || n0 + c >= N) continue;                                                   \
      const long at = n0 + c;                                                                   \
      if (out_mode == 0) ((global float *)Y)[at] = s;                                           \
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                               \
      else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                     \
      else ((global float *)Y)[at] = rbf(s);                                                    \
    }                                                                                           \
  }
Q4_GEMV_CD(1, 8, f16, Q4V_F16)
Q4_GEMV_CD(2, 8, f16, Q4V_F16)
Q4_GEMV_CD(2, 4, f16, Q4V_F16)
Q4_GEMV_CD(4, 4, f16, Q4V_F16)

// gemv_mx_m{C}d{D}_*: gemv_mx_* for M <= 8 rows (a batched decode step) with C output columns a sub-group and
// D k-steps of weight loads in flight: every (row, column) sum runs k ascending in gemv_mx's expression and
// reduce, so each row gets the bits it gets alone.
#define Q4_GEMV_MXM(C, DD, SFX, XCVT)                                                            \
  KERNEL(256) void gemv_mx_m##C##d##DD##_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                    global void *Y, int M, int N, int K, int out_mode, int yld) { \
    const int lane = get_sub_group_local_id();                                                  \
    const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * C;                             \
    if (n0 >= N) return;                                                                        \
    float4 acc[8][C];                                                                           \
    _Pragma("unroll") for (int m = 0; m < 8; ++m)                                               \
      _Pragma("unroll") for (int c = 0; c < C; ++c) acc[m][c] = (float4)(0.0f);                 \
    for (int kb = lane * 16; kb < K; kb += 256 * DD) {                                          \
      uchar16 wb[DD][C];                                                                        \
      float sc[DD][C];                                                                          \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = min(kb + 256 * u, K - 16);                                               \
        _Pragma("unroll") for (int c = 0; c < C; ++c) {                                         \
          const int n = min(n0 + c, N - 1);                                                     \
          wb[u][c] = vload16(0, W + (long)n * K + k0);                                          \
          sc[u][c] = mx_scale(S[(long)n * (K / 32) + (k0 >> 5)]);                               \
        }                                                                                       \
      }                                                                                         \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = kb + 256 * u;                                                            \
        if (k0 < K) {                                                                           \
          float16 wf[C];                                                                        \
          _Pragma("unroll") for (int c = 0; c < C; ++c) wf[c] = mx16(0, wb[u][c], sc[u][c]);    \
          _Pragma("unroll") for (int m = 0; m < 8; ++m) {                                       \
            if (m < M) {                                                                        \
              const float16 xf = XCVT(vload16(0, X + (long)m * ald + k0));                      \
              _Pragma("unroll") for (int c = 0; c < C; ++c) {                                   \
                const float16 p = xf * wf[c];                                                   \
                acc[m][c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                         \
              }                                                                                 \
            }                                                                                   \
          }                                                                                     \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int m = 0; m < 8; ++m) {                                             \
      if (m >= M) break;                                                                        \
      _Pragma("unroll") for (int c = 0; c < C; ++c) {                                           \
        const float s = sub_group_reduce_add((acc[m][c].x + acc[m][c].y) + (acc[m][c].z + acc[m][c].w)); \
        if (lane != 0 || n0 + c >= N) continue;                                                 \
        const long at = (long)m * yld + n0 + c;                                                 \
        if (out_mode == 0) ((global float *)Y)[at] = s;                                         \
        else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                             \
        else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                   \
        else ((global float *)Y)[at] = rbf(s);                                                  \
      }                                                                                         \
    }                                                                                           \
  }
Q4_GEMV_MXM(2, 4, bf16, Q4V_BF)
Q4_GEMV_MXM(4, 2, bf16, Q4V_BF)
Q4_GEMV_MXM(2, 4, f16, Q4V_F16)
Q4_GEMV_MXM(4, 2, f16, Q4V_F16)

// ---- TP exchange (allreduce over the peer mapping). Every rank ends with the same bits: the four
// partials are always summed in rank order, ((p0 + p1) + p2) + p3, whoever arrived first.
// ar_push3: this rank's partial into its slot on the three other cards (peer stores).
KERNEL(256) void ar_push3(global const float *SRC, global float *D0, global float *D1, global float *D2, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const float v = SRC[i];
  D0[i] = v;
  D1[i] = v;
  D2[i] = v;
}
// ar_push3f: ar_push3 with the fence folded in: after a work-group's stores (a global barrier, so they are issued),
// its first lane loads the work-group's last stored value back from each peer, which PCIe keeps behind them; the
// kernel completes, and its event signals, only after every work-group's read-back.
KERNEL(256) void ar_push3f(global const float *SRC, global float *D0, global float *D1, global float *D2, int n,
                           global float *SINK) {
  const int i = get_global_id(0);
  if (i < n) {
    const float v = SRC[i];
    D0[i] = v;
    D1[i] = v;
    D2[i] = v;
  }
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (get_local_id(0) == 0) {
    const int last = min((int)(get_group_id(0) + 1) * 256, n) - 1;
    SINK[get_group_id(0)] = ((volatile global float *)D0)[last] + ((volatile global float *)D1)[last] + ((volatile global float *)D2)[last];
  }
}
// ar_fence3: one load from the end of each slot this card just pushed into. PCIe keeps a read behind the
// posted writes ahead of it on the same path, so when this kernel completes (and the event after it signals)
// every pushed value has reached the peer: without it the event, a write to host memory, can overtake them.
KERNEL(16) void ar_fence3(global const volatile float *D0, global const volatile float *D1, global const volatile float *D2,
                          int n, global float *SINK) {
  if (get_global_id(0) == 0) SINK[0] = D0[n - 1] + D1[n - 1] + D2[n - 1];
}
// ar_sum4: OUT = ((P0 + P1) + P2) + P3; the P are local slots (push) or peer partials (pull).
KERNEL(256) void ar_sum4(global const float *P0, global const float *P1, global const float *P2, global const float *P3,
                         global float *OUT, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  OUT[i] = ((P0[i] + P1[i]) + P2[i]) + P3[i];
}
// ar_sum4r: the same sum rounded once to bf16, held as f32: the branch plane's convention (out_mode 3,
// fn_moe_final), applied to the whole sum rather than to each card's partial.
KERNEL(256) void ar_sum4r(global const float *P0, global const float *P1, global const float *P2, global const float *P3,
                          global float *OUT, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  OUT[i] = rbf(((P0[i] + P1[i]) + P2[i]) + P3[i]);
}
// moe_fold: this card's MoE partial in place, PART = fma(wsh, SH, PART), with wsh the shared slot's gate
// (WTS[row * slots + topk]); the gate scales the card's shared-expert slice before the cards are summed.
KERNEL(256) void moe_fold(global float *PART, global const float *SH, global const float *WTS, int n, int slots, int topk) {
  const int row = get_group_id(1);
  const int c = get_global_id(0);
  if (c >= n) return;
  const long i = (long)row * n + c;
  PART[i] = fma(WTS[row * slots + topk], SH[i], PART[i]);
}
// embed_gather4: row t of OUT = the embedding row of IDS[t], read from whichever card holds its quarter of
// the vocab (E0..E3, PER rows each, through the peer mapping).
KERNEL(256) void embed_gather4(global const int *IDS, global const ushort *E0, global const ushort *E1, global const ushort *E2,
                               global const ushort *E3, int per, global ushort *OUT, int d) {
  const int t = get_group_id(1);
  const int c = get_global_id(0);
  if (c >= d) return;
  const int id = IDS[t];
  const int q = id / per;
  global const ushort *E = q == 0 ? E0 : q == 1 ? E1 : q == 2 ? E2 : E3;
  OUT[(long)t * d + c] = E[(long)(id - q * per) * d + c];
}
// ar_step (probe only): the next round's partial from this round's sum, so the rounds depend on each other.
KERNEL(256) void ar_step(global const float *IN, global float *PART, float r, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  PART[i] = IN[i] * 0.25f + r;
}

// gdn_conv_commit: a batched decode step's post-window conv states (SCR, one 3 x NCONV plane a row) into
// each row's stream (MT[8 row + 2], the conv-in pointer gdn_pre read). Grid (rows, n / 256).
// A verify window's rows (width MT[8 row + 7] > 1) leave their stream's window alone: gdn_conv_keep moves it
// once the kept rows are known.
KERNEL(256) void gdn_conv_commit(global const ulong *MT, global const half *SCR, int n) {
  const int row = get_group_id(0), i = get_group_id(1) * 256 + get_local_id(0);
  if (i >= n || MT[row * 8 + 7] != 1) return;
  ((global half *)MT[row * 8 + 2])[i] = SCR[(long)row * n + i];
}

// tab_copy: entry e's n 16-byte words from TAB[2 e + 1] to TAB[2 e], a plain copy (Q4_GRAPH_ANYSLOT: a batched step's
// PLE windows between their streams and the step's row planes, the addresses from a table filled before each replay).
// Grid (n / 256, entries).
KERNEL(256) void tab_copy(global const ulong *TAB, int n) {
  const int i = get_group_id(0) * 256 + get_local_id(0);
  if (i >= n) return;
  global const ulong *e = TAB + (long)get_group_id(1) * 2;
  ((global uint4 *)e[0])[i] = ((global const uint4 *)e[1])[i];
}

// gdn_conv_keep: a stream's conv window after `j` kept rows of a verify window, in place: the last 3 rows of
// [CIN (3 rows), P's first j rows] (P: the window's stashed projection, row stride `ld` halves). Grid n / 256.
KERNEL(256) void gdn_conv_keep(global half *CIN, global const half *P, int ld, int j, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  for (int r = 0; r < 3; r++) CIN[(long)r * n + i] = (j + r < 3) ? CIN[(long)(j + r) * n + i] : P[(long)(j + r - 3) * ld + i];
}

// ---- the MTP head's entry (notes/flash-mtp-design.md)
// mtp_rms: Y[row] = bf16(rbf(X[row] * rsqrt(mean(X[row]^2) + eps)) * G), X and Y bf16 [rows][n], G f32 [n] (the
// centred gamma, 1 + w, folded at load). Grid (rows): one work-group a row.
KERNEL(256) void mtp_rms(global const ushort *X, global const float *G, global ushort *Y, int n, float eps) {
  local float red[256];
  const int row = get_group_id(0), lid = get_local_id(0);
  global const ushort *x = X + (long)row * n;
  float ss = 0.0f;
  for (int i = lid; i < n; i += 256) {
    const float v = bf2f(x[i]);
    ss += v * v;
  }
  red[lid] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1) {
    if (lid < s) red[lid] += red[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float rinv = rsqrt(red[0] / (float)n + eps);
  for (int i = lid; i < n; i += 256) Y[(long)row * n + i] = f2bf(rbf(bf2f(x[i]) * rinv) * G[i]);
}

// mtp_add: H[row][s][c] = bf16(BE[row][c] + PH[row][s][c]), the embedding branch added to each of the four
// streams (n = rows x 4 x 2560 elements).
KERNEL(256) void mtp_add(global const ushort *BE, global const ushort *PH, global ushort *H, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const int row = i / (4 * 2560), c = i % 2560;
  H[i] = f2bf(bf2f(BE[(long)row * 2560 + c]) + bf2f(PH[i]));
}

// ---- decode GEMVs for a few rows (verify windows, batched streams) at the one-row kernels' shapes.
// gemv_mx_r{MR}c{C}d{D}_* (MXFP8 weights) and gemv_r{MR}c{C}d{D}_* (16-bit weights): up to MR rows (M at run
// time), C output columns a sub-group, D k-steps of weight loads in flight. Every (row, column) sum runs k
// ascending in the one-row kernels' expression and reduce (gemv_mx_c*d*, gemv_c*d*, gemv_*): each row gets the
// bits it gets alone. The weights are read once for all the rows.
#define Q4_GEMV_MXR(MR, C, DD, SFX, XCVT)                                                        \
  KERNEL(256) void gemv_mx_r##MR##c##C##d##DD##_##SFX(global const ushort *X, int ald, global const uchar *W, \
                                    global const uchar *S, global void *Y, int M, int N, int K, int out_mode, int yld) { \
    const int lane = get_sub_group_local_id();                                                  \
    const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * C;                             \
    if (n0 >= N) return;                                                                        \
    float4 acc[MR][C];                                                                          \
    _Pragma("unroll") for (int m = 0; m < MR; ++m)                                              \
      _Pragma("unroll") for (int c = 0; c < C; ++c) acc[m][c] = (float4)(0.0f);                 \
    for (int kb = lane * 16; kb < K; kb += 256 * DD) {                                          \
      uchar16 wb[DD][C];                                                                        \
      float sc[DD][C];                                                                          \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = min(kb + 256 * u, K - 16);                                               \
        _Pragma("unroll") for (int c = 0; c < C; ++c) {                                         \
          const int n = min(n0 + c, N - 1);                                                     \
          wb[u][c] = vload16(0, W + (long)n * K + k0);                                          \
          sc[u][c] = mx_scale(S[(long)n * (K / 32) + (k0 >> 5)]);                               \
        }                                                                                       \
      }                                                                                         \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = kb + 256 * u;                                                            \
        if (k0 < K) {                                                                           \
          float16 xf[MR];                                                                       \
          _Pragma("unroll") for (int m = 0; m < MR; ++m)                                        \
            xf[m] = m < M ? XCVT(vload16(0, X + (long)m * ald + k0)) : (float16)(0.0f);         \
          _Pragma("unroll") for (int c = 0; c < C; ++c) {                                       \
            const float16 wf = mx16(0, wb[u][c], sc[u][c]);                                     \
            _Pragma("unroll") for (int m = 0; m < MR; ++m) {                                    \
              const float16 p = xf[m] * wf;                                                     \
              acc[m][c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                           \
            }                                                                                   \
          }                                                                                     \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int m = 0; m < MR; ++m) {                                            \
      if (m >= M) break;                                                                        \
      _Pragma("unroll") for (int c = 0; c < C; ++c) {                                           \
        const float s = sub_group_reduce_add((acc[m][c].x + acc[m][c].y) + (acc[m][c].z + acc[m][c].w)); \
        if (lane != 0 || n0 + c >= N) continue;                                                 \
        const long at = (long)m * yld + n0 + c;                                                 \
        if (out_mode == 0) ((global float *)Y)[at] = s;                                         \
        else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                             \
        else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                   \
        else ((global float *)Y)[at] = rbf(s);                                                  \
      }                                                                                         \
    }                                                                                           \
  }
#define Q4_GEMV_R(MR, C, DD, SFX, CVT)                                                           \
  KERNEL(256) void gemv_r##MR##c##C##d##DD##_##SFX(global const ushort *X, int ald, global const ushort *W, \
                                    global void *Y, int M, int N, int K, int out_mode, int yld) { \
    const int lane = get_sub_group_local_id();                                                  \
    const int n0 = (get_group_id(0) * 16 + get_sub_group_id()) * C;                             \
    if (n0 >= N) return;                                                                        \
    float4 acc[MR][C];                                                                          \
    _Pragma("unroll") for (int m = 0; m < MR; ++m)                                              \
      _Pragma("unroll") for (int c = 0; c < C; ++c) acc[m][c] = (float4)(0.0f);                 \
    for (int kb = lane * 16; kb < K; kb += 256 * DD) {                                          \
      ushort16 wb[DD][C];                                                                       \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = min(kb + 256 * u, K - 16);                                               \
        _Pragma("unroll") for (int c = 0; c < C; ++c) wb[u][c] = vload16(0, W + (long)min(n0 + c, N - 1) * K + k0); \
      }                                                                                         \
      _Pragma("unroll") for (int u = 0; u < DD; ++u) {                                          \
        const int k0 = kb + 256 * u;                                                            \
        if (k0 < K) {                                                                           \
          float16 xf[MR];                                                                       \
          _Pragma("unroll") for (int m = 0; m < MR; ++m)                                        \
            xf[m] = m < M ? CVT(vload16(0, X + (long)m * ald + k0)) : (float16)(0.0f);          \
          _Pragma("unroll") for (int c = 0; c < C; ++c) {                                       \
            const float16 wf = CVT(wb[u][c]);                                                   \
            _Pragma("unroll") for (int m = 0; m < MR; ++m) {                                    \
              const float16 p = xf[m] * wf;                                                     \
              acc[m][c] += (p.s0123 + p.s4567) + (p.s89ab + p.scdef);                           \
            }                                                                                   \
          }                                                                                     \
        }                                                                                       \
      }                                                                                         \
    }                                                                                           \
    _Pragma("unroll") for (int m = 0; m < MR; ++m) {                                            \
      if (m >= M) break;                                                                        \
      _Pragma("unroll") for (int c = 0; c < C; ++c) {                                           \
        const float s = sub_group_reduce_add((acc[m][c].x + acc[m][c].y) + (acc[m][c].z + acc[m][c].w)); \
        if (lane != 0 || n0 + c >= N) continue;                                                 \
        const long at = (long)m * yld + n0 + c;                                                 \
        if (out_mode == 0) ((global float *)Y)[at] = s;                                         \
        else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                             \
        else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                   \
        else ((global float *)Y)[at] = rbf(s);                                                  \
      }                                                                                         \
    }                                                                                           \
  }
#define Q4_MXR_ALL(MR, C, DD) Q4_GEMV_MXR(MR, C, DD, bf16, Q4V_BF) Q4_GEMV_MXR(MR, C, DD, f16, Q4V_F16)
Q4_MXR_ALL(2, 8, 1)
Q4_MXR_ALL(2, 4, 2)
Q4_MXR_ALL(2, 2, 4)
Q4_MXR_ALL(2, 1, 8)
Q4_MXR_ALL(4, 4, 1)
Q4_MXR_ALL(4, 2, 2)
Q4_MXR_ALL(4, 1, 4)
Q4_MXR_ALL(8, 2, 1)
Q4_MXR_ALL(8, 1, 2)
Q4_GEMV_R(2, 8, 1, bf16, Q4V_BF)
Q4_GEMV_R(4, 4, 1, bf16, Q4V_BF)
Q4_GEMV_R(8, 2, 1, bf16, Q4V_BF)
Q4_GEMV_R(2, 2, 4, f16, Q4V_F16)
Q4_GEMV_R(4, 2, 4, f16, Q4V_F16)
Q4_GEMV_R(8, 1, 4, f16, Q4V_F16)

// mtp_zero: n 32-bit words to zero (a reset slot's head caches: attention over rows it never wrote reads zeros).
KERNEL(256) void mtp_zero(global uint *P, int n) {
  const int i = get_global_id(0);
  if (i < n) P[i] = 0u;
}

// ---- the persistent-kernel probe (Q4_SYNC_PROBE): an empty launch's cost in a recorded list, and a grid barrier's
// inside one cooperative launch (every work-group resident): the barrier must beat the launch for a persistent
// per-layer kernel to pay.
KERNEL(256) void probe_nop(global int *X) {
  if (get_global_id(0) == 0 && X[0] == 12345) X[1] = 1;
}
KERNEL(256) void probe_gbar(global volatile int *C, int nbar) {
  const int G = get_num_groups(0);
  for (int b = 1; b <= nbar; b++) {
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (get_local_id(0) == 0) {
      atomic_inc(C);
      while (atomic_add(C, 0) < b * G) {}
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
  }
}

// ---- v3 decode on the XMX (notes/flash-v3-design.md §2): gemm_mx_x{MT}k{KS}_* = X[M][K] . W[N][K]^T, MXFP8 weights,
// M <= 8 MT rows. A work-group of KS sub-groups takes 16 columns (a lane a column); sub-group s takes a 1/KS slice of
// K. A 32-k block: the lane's 32 weights e4m3 -> fp16 (the bits shifted: exact, subnormals too, x 2^-8), two DPAS
// m8n16k16 into a block sum, which the column's e8m0 scale (x 256) carries into the total; the KS partials summed in
// SLM. Activations as fp16 (exact for bf16 values in fp16's normal range). Reorders the K sum: the CPU reference gates it.
static inline int2 e4m3x4_h(uint x) {
  const uint lo = ((x & 0x80u) << 8) | ((x & 0x7Fu) << 7) | ((x & 0x8000u) << 16) | ((x & 0x7F00u) << 15);
  const uint hi = ((x & 0x800000u) >> 8) | ((x & 0x7F0000u) >> 9) | (x & 0x80000000u) | ((x & 0x7F000000u) >> 1);
  return (int2)(as_int(lo), as_int(hi));
}
#define XH_BF(v) as_short(convert_half(bf2f(v)))
#define XH_F16(v) as_short(v)
// X2D_ROWS: rows 0 .. 8 MT - 1 of the 16-k column block at k of X (rows past M read as zero) into u, by 2D block reads
// (one a 32-row slab): the values the per-row loads of gemm_*_x read, in one or two instructions.
#define X2D_ROWS(MT, X, ald, M, K, k, u)                                                               \
  if ((MT) == 1) intel_sub_group_2d_block_read_16b_8r16x1c((global void *)X, K * 2, M, ald * 2, (int2)(k, 0), u); \
  else if ((MT) == 2) intel_sub_group_2d_block_read_16b_16r16x1c((global void *)X, K * 2, M, ald * 2, (int2)(k, 0), u); \
  else _Pragma("unroll") for (int sl = 0; sl < (MT) / 4; ++sl)                                     \
    intel_sub_group_2d_block_read_16b_32r16x1c((global void *)X, K * 2, M, ald * 2, (int2)(k, sl * 32), u + sl * 32);
#ifndef X2D_ON
#define X2D_ON 1
#endif
#define X2D_OK(X, ald, K) ((((ulong)(X)) & 63) == 0 && (((ald) * 2) & 15) == 0 && (K) * 2 >= 64)

#define Q4_GEMM_MXX(MT, KS, SFX, XH)                                                               \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * KS, 1, 1)))          \
  kernel void gemm_mx_x##MT##k##KS##_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                           global void *Y, int M, int N, int K, int out_mode, int yld) {   \
    local float part[KS][8 * MT][16];                                                              \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                            \
    const int n0 = get_group_id(0) * 16, n = min(n0 + lane, N - 1);                                \
    const int nb = K / 32, per = (nb + KS - 1) / KS, b0 = sg * per, b1 = min(nb, b0 + per);        \
    const bool x2d = X2D_ON && X2D_OK(X, ald, K);                                                   \
    float8 acc[MT];                                                                                \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) acc[t] = (float8)(0.0f);                        \
    global const uchar *wr = W + (long)n * K;                                                      \
    global const uchar *sr = S + (long)n * nb;                                                     \
    /* the next block's weights and scale issued before this block's math (the same values) */  \
    uint8 wn = b0 < b1 ? vload8(0, (global const uint *)(wr + b0 * 32)) : (uint8)(0);              \
    uchar sn = b0 < b1 ? sr[b0] : (uchar)0;                                                        \
    for (int b = b0; b < b1; b++) {                                                                \
      const int k0 = b * 32;                                                                       \
      const uint8 w = wn;                                                                          \
      const uchar sb = sn;                                                                         \
      if (b + 1 < b1) { wn = vload8(0, (global const uint *)(wr + k0 + 32)); sn = sr[b + 1]; }     \
      const int2 q0 = e4m3x4_h(w.s0), q1 = e4m3x4_h(w.s1), q2 = e4m3x4_h(w.s2), q3 = e4m3x4_h(w.s3); \
      const int2 q4 = e4m3x4_h(w.s4), q5 = e4m3x4_h(w.s5), q6 = e4m3x4_h(w.s6), q7 = e4m3x4_h(w.s7); \
      const int8 blo = (int8)(q0.x, q0.y, q1.x, q1.y, q2.x, q2.y, q3.x, q3.y);                     \
      const int8 bhi = (int8)(q4.x, q4.y, q5.x, q5.y, q6.x, q6.y, q7.x, q7.y);                     \
      const float sc = mx_scale(sb) * 256.0f;                                                      \
      ushort u0[8 * MT], u1[8 * MT];                                                               \
      if (x2d) { X2D_ROWS(MT, X, ald, M, K, k0, u0) X2D_ROWS(MT, X, ald, M, K, k0 + 16, u1) }       \
      _Pragma("unroll") for (int t = 0; t < MT; ++t) {                                             \
        short8 a0, a1;                                                                             \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                            \
          const int m = t * 8 + r;                                                                 \
          const bool live = m < M;                                                                 \
          const long xo = (long)(live ? m : 0) * ald + k0 + lane;                                  \
          /* the 2D read zero-fills rows past M (XH(0) = 0): no select on that path */            \
          a0[r] = x2d ? XH(u0[m]) : live ? XH((ushort)X[xo]) : (short)0;                          \
          a1[r] = x2d ? XH(u1[m]) : live ? XH((ushort)X[xo + 16]) : (short)0;                     \
        }                                                                                          \
        float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a0, blo, (float8)(0.0f));                 \
        p = intel_sub_group_f16_f16_matrix_mad_k16(a1, bhi, p);                                    \
        acc[t] = fma(p, (float8)(sc), acc[t]);                                                     \
      }                                                                                            \
    }                                                                                              \
    _Pragma("unroll") for (int t = 0; t < MT; ++t)                                                 \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) part[sg][t * 8 + r][lane] = acc[t][r];          \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
    for (int m = sg; m < M && m < 8 * MT; m += KS) {                                               \
      float s = 0.0f;                                                                              \
      _Pragma("unroll") for (int q = 0; q < KS; ++q) s += part[q][m][lane];                        \
      if (n0 + lane >= N) continue;                                                                \
      const long at = (long)m * yld + n0 + lane;                                                   \
      if (out_mode == 0) ((global float *)Y)[at] = s;                                              \
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                                  \
      else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                        \
      else ((global float *)Y)[at] = rbf(s);                                                       \
    }                                                                                              \
  }
#define Q4_MXX_ALL(MT, KS) Q4_GEMM_MXX(MT, KS, bf16, XH_BF) Q4_GEMM_MXX(MT, KS, f16, XH_F16)
Q4_MXX_ALL(1, 4)
Q4_MXX_ALL(1, 8)
Q4_MXX_ALL(1, 16)
Q4_MXX_ALL(2, 8)
Q4_MXX_ALL(4, 8)
Q4_MXX_ALL(8, 8)
Q4_MXX_ALL(1, 32)
Q4_MXX_ALL(2, 4)
Q4_MXX_ALL(2, 16)
Q4_MXX_ALL(2, 32)
// batched decode rows 17..64 (dv.dec_rows): the one-row K splits at 4 and 8 row tiles (each row's sum is the same at
// any MT). x4k32 / x8k16 hold 64 KB of SLM partials (Q4_ROWS_SLM64; otherwise two launches of x2k32 / x4k16 rows).
Q4_MXX_ALL(4, 4)
Q4_MXX_ALL(4, 16)
Q4_MXX_ALL(4, 32)
Q4_MXX_ALL(8, 4)
Q4_MXX_ALL(8, 16)

// gemm_w16_x{MT}k{KS}_{bf16,f16} = X[M][K] . W[N][K]^T with 16-bit weights (bf16 x bf16 or fp16 x fp16, the weights
// as stored: HC, router, lm_head, PLE): gemm_mx_x's shape (a lane a column, KS sub-groups over K, SLM sum), the B
// tile straight from the weights, DPAS m8n16k16 twice a 32-k block. Reorders the K sum: the CPU reference gates it.
#define Q4_GEMM_W16X(MT, KS, SFX, MAD)                                                             \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * KS, 1, 1)))          \
  kernel void gemm_w16_x##MT##k##KS##_##SFX(global const ushort *X, int ald, global const ushort *W,        \
                                            global void *Y, int M, int N, int K, int out_mode, int yld) {   \
    local float part[KS][8 * MT][16];                                                              \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                            \
    const int n0 = get_group_id(0) * 16, n = min(n0 + lane, N - 1);                                \
    const int nb = K / 32, per = (nb + KS - 1) / KS, b0 = sg * per, b1 = min(nb, b0 + per);        \
    const bool x2d = X2D_ON && X2D_OK(X, ald, K);                                                   \
    float8 acc[MT];                                                                                \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) acc[t] = (float8)(0.0f);                        \
    global const ushort *wr = W + (long)n * K;                                                     \
    for (int b = b0; b < b1; b++) {                                                                \
      const int k0 = b * 32;                                                                       \
      const uint16 w = vload16(0, (global const uint *)(wr + k0));                                 \
      const int8 blo = as_int8(w.lo), bhi = as_int8(w.hi);                                         \
      ushort u0[8 * MT], u1[8 * MT];                                                               \
      if (x2d) { X2D_ROWS(MT, X, ald, M, K, k0, u0) X2D_ROWS(MT, X, ald, M, K, k0 + 16, u1) }       \
      _Pragma("unroll") for (int t = 0; t < MT; ++t) {                                             \
        short8 a0, a1;                                                                             \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                            \
          const int m = t * 8 + r;                                                                 \
          const bool live = m < M;                                                                 \
          const long xo = (long)(live ? m : 0) * ald + k0 + lane;                                  \
          a0[r] = live ? as_short((ushort)(x2d ? u0[m] : X[xo])) : (short)0;                                 \
          a1[r] = live ? as_short((ushort)(x2d ? u1[m] : X[xo + 16])) : (short)0;                            \
        }                                                                                          \
        acc[t] = MAD(a0, blo, acc[t]);                                                             \
        acc[t] = MAD(a1, bhi, acc[t]);                                                             \
      }                                                                                            \
    }                                                                                              \
    _Pragma("unroll") for (int t = 0; t < MT; ++t)                                                 \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) part[sg][t * 8 + r][lane] = acc[t][r];          \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
    for (int m = sg; m < M && m < 8 * MT; m += KS) {                                               \
      float s = 0.0f;                                                                              \
      _Pragma("unroll") for (int q = 0; q < KS; ++q) s += part[q][m][lane];                        \
      if (n0 + lane >= N) continue;                                                                \
      const long at = (long)m * yld + n0 + lane;                                                   \
      if (out_mode == 0) ((global float *)Y)[at] = s;                                              \
      else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                                  \
      else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                        \
      else ((global float *)Y)[at] = rbf(s);                                                       \
    }                                                                                              \
  }
#define Q4_W16X_ALL(MT, KS) Q4_GEMM_W16X(MT, KS, bf16, intel_sub_group_bf16_bf16_matrix_mad_k16) Q4_GEMM_W16X(MT, KS, f16, intel_sub_group_f16_f16_matrix_mad_k16)
Q4_W16X_ALL(1, 4)
Q4_W16X_ALL(1, 16)
Q4_W16X_ALL(2, 8)
Q4_W16X_ALL(4, 8)
Q4_W16X_ALL(1, 32)
Q4_W16X_ALL(2, 4)
Q4_W16X_ALL(2, 16)
Q4_W16X_ALL(2, 32)
// batched decode rows 17..64 (gemm_mx_x's set above)
Q4_W16X_ALL(4, 4)
Q4_W16X_ALL(4, 16)
Q4_W16X_ALL(4, 32)
Q4_W16X_ALL(8, 4)
Q4_W16X_ALL(8, 16)

// ---- gemm_mx_v / gemm_w16_v: the decode XMX GEMMs above with their sums for every row and column, restructured
// for the cost of an added row. gemm_*_v{MT}k{KS}c{NC}j{J}{w|t}_{bf16,f16} gives row m, column n the bits that
// gemm_*_x{any}k{KS} gives it: K in KS slices of per = ceil(nb / KS) 32-k blocks, each block's DPAS pair (k 0-15
// into a zero start, then k 16-31; MX: scaled by the column's e8m0 and added into the slice's total in block order,
// 16-bit: accumulated in place), the KS slice totals summed in SLM in slice order from 0. A row's bits depend on KS
// alone (the dispatch picks it from K, as xmxPick does), never on M or the variant. What changes:
//  - MT 8-row tiles at most a work-group, tiles wholly past M skipped (a uniform branch), grid y the row blocks of
//    8 MT: one KS for 1..64 rows, so every batched row keeps its solo bits (x4k8 at 17-32 rows does not);
//  - activations only by 2D block reads (the dispatch checks X2D_OK), one 8-row read a tile and 16-k half, landing
//    in the DPAS A layout: no per-row selects, and for fp16 activations no moves;
//  - the next block's activations, weights and scales issued before this block's math, into two register sets
//    used in turn (the loop unrolled by two: no copies);
//  - NC 16-column blocks a sub-group: each activation tile (and its bf16 -> fp16 conversion) read once for NC
//    weight tiles;
//  - J slices a sub-group, one after another (KS / J sub-groups a work-group): fewer, longer threads;
//  - WT t: the weights by transposed 2D block reads (each lane its own column's contiguous k, the values vload
//    hands it), w: vload a lane as gemm_*_x;
//  - flags bit 0: each sub-group first prefetches its whole weight range into the cache (2D prefetch, 64 B rows).
// The same arithmetic in the same order: the same bits (xmxprobe checks every variant against solo rows).
#define MXV_XREAD(XB, k, t)                                                                       \
  intel_sub_group_2d_block_read_16b_8r16x1c((global void *)X, K * 2, M, ald * 2, (int2)((k), m0 + 8 * (t)), (private ushort *)&(XB))
#define MXV_XH8_BF(v) ((short8)(XH_BF(v.s0), XH_BF(v.s1), XH_BF(v.s2), XH_BF(v.s3), XH_BF(v.s4), XH_BF(v.s5), XH_BF(v.s6), XH_BF(v.s7)))
#define MXV_XH8_F16(v) as_short8(v)
#define MXV_W_w(WV, b, c) WV = vload8(0, (global const uint *)(W + (long)ncol[c] * K + (b) * 32))
#define MXV_W_t(WV, b, c)                                                                         \
  intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K, N, K, (int2)((b) * 8, n0 + 16 * (c)), (private uint *)&(WV))
#define MXV_LOAD(WT, WV, SV, XA, XB, b)                                                           \
  {                                                                                               \
    _Pragma("unroll") for (int c = 0; c < NC_; ++c) {                                              \
      MXV_W_##WT(WV[c], b, c);                                                                    \
      SV[c] = S[(long)ncol[c] * nb + (b)];                                                        \
    }                                                                                             \
    _Pragma("unroll") for (int t = 0; t < MT_; ++t) if (t == 0 || t < mt) {                       \
      MXV_XREAD(XA[t], (b) * 32, t);                                                              \
      MXV_XREAD(XB[t], (b) * 32 + 16, t);                                                         \
    }                                                                                             \
  }
#define MXV_MATH(XH8, WV, SV, XA, XB)                                                             \
  {                                                                                               \
    int8 blo[NC_], bhi[NC_];                                                                      \
    float sc[NC_];                                                                                \
    _Pragma("unroll") for (int c = 0; c < NC_; ++c) {                                             \
      const uint8 w = WV[c];                                                                      \
      const int2 q0 = e4m3x4_h(w.s0), q1 = e4m3x4_h(w.s1), q2 = e4m3x4_h(w.s2), q3 = e4m3x4_h(w.s3); \
      const int2 q4 = e4m3x4_h(w.s4), q5 = e4m3x4_h(w.s5), q6 = e4m3x4_h(w.s6), q7 = e4m3x4_h(w.s7); \
      blo[c] = (int8)(q0.x, q0.y, q1.x, q1.y, q2.x, q2.y, q3.x, q3.y);                            \
      bhi[c] = (int8)(q4.x, q4.y, q5.x, q5.y, q6.x, q6.y, q7.x, q7.y);                            \
      sc[c] = mx_scale(SV[c]) * 256.0f;                                                           \
    }                                                                                             \
    /* tile 0 is always live (a work-group has a row); a tile's A operands built once for the NC columns */ \
    _Pragma("unroll") for (int t = 0; t < MT_; ++t) if (t == 0 || t < mt) {                       \
      const short8 a0 = XH8(XA[t]), a1 = XH8(XB[t]);                                             \
      _Pragma("unroll") for (int c = 0; c < NC_; ++c) {                                           \
        float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a0, blo[c], (float8)(0.0f));            \
        p = intel_sub_group_f16_f16_matrix_mad_k16(a1, bhi[c], p);                                \
        acc[c][t] = fma(p, (float8)(sc[c]), acc[c][t]);                                           \
      }                                                                                           \
    }                                                                                             \
  }
// slice q's last block done: its totals to SLM, the next slice from zero
#define MXV_FLUSH(bb)                                                                             \
  if ((bb) + 1 == qend) {                                                                         \
    _Pragma("unroll") for (int c = 0; c < NC_; ++c)                                                \
      _Pragma("unroll") for (int t = 0; t < MT_; ++t) {                                            \
        if (t == 0 || t < mt) _Pragma("unroll") for (int r = 0; r < 8; ++r) part[q][t * 8 + r][c * 16 + lane] = acc[c][t][r]; \
        acc[c][t] = (float8)(0.0f);                                                               \
      }                                                                                           \
    q++;                                                                                          \
    qend = min(nb, (q + 1) * per);                                                                \
  }
// the work-group's rows, the KS totals in slice order from 0, as gemm_*_x
#define MXV_TAIL                                                                                  \
  for (; q < qlo + J_; ++q)                                                                        \
    _Pragma("unroll") for (int c = 0; c < NC_; ++c)                                                \
      _Pragma("unroll") for (int t = 0; t < MT_; ++t)                                              \
        if (t < mt) _Pragma("unroll") for (int r = 0; r < 8; ++r) part[q][t * 8 + r][c * 16 + lane] = 0.0f; \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
  const int rows = min(8 * MT_, M - m0);                                                           \
  for (int i = sg; i < rows * NC_; i += KS_ / J_) {                                                  \
    const int m = i / NC_, c = i - m * NC_;                                                         \
    float s = 0.0f;                                                                               \
    _Pragma("unroll") for (int qq = 0; qq < KS_; ++qq) s += part[qq][m][c * 16 + lane];             \
    const int col = n0 + c * 16 + lane;                                                           \
    if (col >= N) continue;                                                                       \
    const long at = (long)(m0 + m) * yld + col;                                                   \
    if (out_mode == 0) ((global float *)Y)[at] = s;                                               \
    else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                                   \
    else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                         \
    else ((global float *)Y)[at] = rbf(s);                                                        \
  }
// the common head: this work-group's 16 NC columns and 8 MT rows, the sub-group's slices qlo .. qlo + J - 1 and their
// blocks [B0, B1) (contiguous), the cache prefetch of that weight range (flags bit 0; WB bytes a 32-k block)
#define MXV_HEAD(WB)                                                                              \
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                             \
  const int n0 = get_group_id(0) * 16 * NC_, m0 = get_group_id(1) * 8 * MT_;                        \
  const int mt = min(MT_, (M - m0 + 7) / 8);                                                       \
  const int nb = K / 32, per = (nb + KS_ - 1) / KS_;                                                \
  const int qlo = sg * J_, B0 = qlo * per, B1 = min(nb, (qlo + J_) * per);                            \
  int ncol[NC_];                                                                                   \
  _Pragma("unroll") for (int c = 0; c < NC_; ++c) ncol[c] = min(n0 + c * 16 + lane, N - 1);        \
  if (flags & 1)                                                                                  \
    _Pragma("unroll") for (int c = 0; c < NC_; ++c)                                                \
      for (int bb = B0; bb < B1; bb += 64 / (WB))                                                 \
        intel_sub_group_2d_block_prefetch_8b_16r32x2c((global void *)W, K * ((WB) / 32), N, K * ((WB) / 32), (int2)(bb * (WB), n0 + 16 * c)); \
  float8 acc[NC_][MT_];                                                                             \
  _Pragma("unroll") for (int c = 0; c < NC_; ++c)                                                  \
    _Pragma("unroll") for (int t = 0; t < MT_; ++t) acc[c][t] = (float8)(0.0f);                    \
  int q = qlo, qend = min(nb, (qlo + 1) * per);

#define Q4_GEMM_MXV(MT, KS, NC, J, WT, SFX, XH8)                                                  \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * (KS / J), 1, 1))) \
  kernel void gemm_mx_v##MT##k##KS##c##NC##j##J##WT##_##SFX(global const ushort *X, int ald, global const uchar *W, \
      global const uchar *S, global void *Y, int M, int N, int K, int out_mode, int yld, int flags) {   \
    enum { MT_ = MT, KS_ = KS, NC_ = NC, J_ = J };                                                \
    local float part[KS][8 * MT][16 * NC];                                                        \
    MXV_HEAD(32)                                                                                  \
    uint8 w0[NC], w1[NC];                                                                         \
    uchar s0[NC], s1[NC];                                                                         \
    ushort8 xa0[MT], xb0[MT], xa1[MT], xb1[MT];                                                   \
    if (B0 < B1) MXV_LOAD(WT, w0, s0, xa0, xb0, B0)                                               \
    for (int b = B0; b < B1; b += 2) {                                                            \
      if (b + 1 < B1) MXV_LOAD(WT, w1, s1, xa1, xb1, b + 1)                                       \
      MXV_MATH(XH8, w0, s0, xa0, xb0)                                                             \
      MXV_FLUSH(b)                                                                                \
      if (b + 1 < B1) {                                                                           \
        if (b + 2 < B1) MXV_LOAD(WT, w0, s0, xa0, xb0, b + 2)                                     \
        MXV_MATH(XH8, w1, s1, xa1, xb1)                                                           \
        MXV_FLUSH(b + 1)                                                                          \
      }                                                                                           \
    }                                                                                             \
    MXV_TAIL                                                                                      \
  }

// gemm_w16_v: gemm_w16_x's sums (bf16 x bf16 or fp16 x fp16, the B tiles straight from the weights) in the same
// restructured shape; WT t: two transposed 2D reads a block (16 k each, the halves vload16 hands a lane).
#define W16V_W_w(WL, WH, b, c)                                                                    \
  {                                                                                               \
    const uint16 w_ = vload16(0, (global const uint *)(W + (long)ncol[c] * K + (b) * 32));       \
    WL = as_int8(w_.lo);                                                                          \
    WH = as_int8(w_.hi);                                                                          \
  }
#define W16V_W_t(WL, WH, b, c)                                                                    \
  {                                                                                               \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K * 2, N, K * 2, (int2)((b) * 16, n0 + 16 * (c)), (private uint *)&(WL)); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K * 2, N, K * 2, (int2)((b) * 16 + 8, n0 + 16 * (c)), (private uint *)&(WH)); \
  }
#define W16V_LOAD(WT, WL, WH, XA, XB, b)                                                          \
  {                                                                                               \
    _Pragma("unroll") for (int c = 0; c < NC_; ++c) W16V_W_##WT(WL[c], WH[c], b, c)               \
    _Pragma("unroll") for (int t = 0; t < MT_; ++t) if (t == 0 || t < mt) {                       \
      MXV_XREAD(XA[t], (b) * 32, t);                                                              \
      MXV_XREAD(XB[t], (b) * 32 + 16, t);                                                         \
    }                                                                                             \
  }
#define W16V_MATH(MAD, WL, WH, XA, XB)                                                            \
  _Pragma("unroll") for (int c = 0; c < NC_; ++c)                                                  \
    _Pragma("unroll") for (int t = 0; t < MT_; ++t) if (t == 0 || t < mt) {                       \
      acc[c][t] = MAD(as_short8(XA[t]), WL[c], acc[c][t]);                                        \
      acc[c][t] = MAD(as_short8(XB[t]), WH[c], acc[c][t]);                                        \
    }
#define Q4_GEMM_W16V(MT, KS, NC, J, WT, SFX, MAD)                                                 \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * (KS / J), 1, 1))) \
  kernel void gemm_w16_v##MT##k##KS##c##NC##j##J##WT##_##SFX(global const ushort *X, int ald, global const ushort *W, \
      global void *Y, int M, int N, int K, int out_mode, int yld, int flags) {                    \
    enum { MT_ = MT, KS_ = KS, NC_ = NC, J_ = J };                                                \
    local float part[KS][8 * MT][16 * NC];                                                        \
    MXV_HEAD(64)                                                                                  \
    int8 l0[NC], h0[NC], l1[NC], h1[NC];                                                          \
    ushort8 xa0[MT], xb0[MT], xa1[MT], xb1[MT];                                                   \
    if (B0 < B1) W16V_LOAD(WT, l0, h0, xa0, xb0, B0)                                              \
    for (int b = B0; b < B1; b += 2) {                                                            \
      if (b + 1 < B1) W16V_LOAD(WT, l1, h1, xa1, xb1, b + 1)                                      \
      W16V_MATH(MAD, l0, h0, xa0, xb0)                                                            \
      MXV_FLUSH(b)                                                                                \
      if (b + 1 < B1) {                                                                           \
        if (b + 2 < B1) W16V_LOAD(WT, l0, h0, xa0, xb0, b + 2)                                    \
        W16V_MATH(MAD, l1, h1, xa1, xb1)                                                          \
        MXV_FLUSH(b + 1)                                                                          \
      }                                                                                           \
    }                                                                                             \
    MXV_TAIL                                                                                      \
  }

// The instantiated set (qwen4exp_dev.zig MXV_LIST / W16V_LIST name them; SLM part = KS x MT x NC x 2 KB <= 64 KB).
// MX at KS 16 (every dense MX shape but the shared down) and 4 (the shared down, K 160).
#define Q4_MXV_ALL(MT, KS, NC, J, WT) Q4_GEMM_MXV(MT, KS, NC, J, WT, bf16, MXV_XH8_BF) Q4_GEMM_MXV(MT, KS, NC, J, WT, f16, MXV_XH8_F16)
#define Q4_MXV_KS(MT, NC, J, WT) Q4_MXV_ALL(MT, 16, NC, J, WT) Q4_MXV_ALL(MT, 4, NC, J, WT)
Q4_MXV_KS(1, 1, 1, w)
Q4_MXV_KS(1, 1, 1, t)
Q4_MXV_KS(2, 1, 1, t)
Q4_MXV_KS(4, 1, 1, w)
Q4_MXV_KS(4, 1, 1, t)
Q4_MXV_KS(2, 2, 1, t)
Q4_MXV_KS(4, 2, 1, t)
Q4_MXV_KS(4, 2, 2, t)
Q4_MXV_KS(8, 1, 1, t)
// 16-bit at KS 32 (the HC down, K 10,240), 16 (router, lm_head, PLE) and 4 (the HC up, K 320)
#define Q4_W16V_ALL(MT, KS, NC, J, WT) Q4_GEMM_W16V(MT, KS, NC, J, WT, bf16, intel_sub_group_bf16_bf16_matrix_mad_k16) Q4_GEMM_W16V(MT, KS, NC, J, WT, f16, intel_sub_group_f16_f16_matrix_mad_k16)
#define Q4_W16V_KS(MT, NC, J, WT) Q4_W16V_ALL(MT, 32, NC, J, WT) Q4_W16V_ALL(MT, 16, NC, J, WT) Q4_W16V_ALL(MT, 4, NC, J, WT)
Q4_W16V_KS(1, 1, 1, w)
Q4_W16V_KS(1, 1, 1, t)
Q4_W16V_KS(2, 1, 1, t)
Q4_W16V_KS(4, 1, 1, t)
Q4_W16V_KS(2, 2, 1, t)
Q4_W16V_KS(2, 2, 2, t)

// ---- v3 HC decode readout (rows <= 8): down and inject in one XMX GEMM (gemm_w16_x over the stacked 324-row plane),
// hc_act324 for the activation and gates, then hc_upmix_x: the up projection on the XMX with the gate and the
// 4-stream mean in its epilogue (hc_mix_dense's rounding), mixed and its fp16 copy written once.
KERNEL(256) void hc_act324(global const float *Y, global ushort *ACT, global float *XS, global ushort *INJ, int HAS_INJ) {
  local float a_s[Q4_HC_LOW];
  const int r = get_group_id(0), i = get_local_id(0);
  for (int c = i; c < Q4_HC_LOW; c += 256) {
    const float v = rbf(rbf(Y[(long)r * Q4_HC_NDN + c]) / (float)Q4_HC_S);
    const float a = rbf(silu_f(v));
    ACT[(long)r * Q4_HC_LOW + c] = f2bf(a);
    a_s[c] = a;
  }
  if (HAS_INJ && i < Q4_HC_S) {
    const float v = rbf(rbf(Y[(long)r * Q4_HC_NDN + Q4_HC_LOW + i]) / (float)Q4_HC_S);
    INJ[(long)r * Q4_HC_S + i] = f2bf(2.0f * rbf(sigmoid_f(v)));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i < Q4_HC_XS) {
    float sum = 0.0f;
    for (int k = 0; k < 32; ++k) { const float a2 = a_s[i * 32 + k]; sum += a2 * a2; }
    XS[(long)r * Q4_HC_XS + i] = sum;
  }
}

#define KSU 2
// rows <= 16: two A tiles of 8 over the same four B tiles
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * KSU, 1, 1)))
kernel void hc_upmix_x(global const ushort *ACT, global const ushort *W, global const ushort *NORMED, global ushort *MIXED,
                       global half *X16, int M) {
  local float part[KSU][Q4_HC_S][16][16];
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const int d = get_group_id(0) * 16 + lane;
  const int nb = Q4_HC_LOW / 32, per = (nb + KSU - 1) / KSU, b0 = sg * per, b1 = min(nb, b0 + per);
  const int MT = M > 8 ? 2 : 1;
  float8 acc[2][Q4_HC_S];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int s = 0; s < Q4_HC_S; ++s) acc[t][s] = (float8)(0.0f);
  for (int b = b0; b < b1; b++) {
    const int k0 = b * 32;
    int8 wl[Q4_HC_S], wh[Q4_HC_S];
#pragma unroll
    for (int s = 0; s < Q4_HC_S; ++s) {
      const uint16 w = vload16(0, (global const uint *)(W + (long)(s * Q4_HC_D + d) * Q4_HC_LOW + k0));
      wl[s] = as_int8(w.lo);
      wh[s] = as_int8(w.hi);
    }
    for (int t = 0; t < MT; ++t) {
      short8 a0, a1;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int m = t * 8 + r;
        const bool live = m < M;
        const long xo = (long)(live ? m : 0) * Q4_HC_LOW + k0 + lane;
        a0[r] = live ? as_short(ACT[xo]) : (short)0;
        a1[r] = live ? as_short(ACT[xo + 16]) : (short)0;
      }
#pragma unroll
      for (int s = 0; s < Q4_HC_S; ++s) {
        acc[t][s] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, wl[s], acc[t][s]);
        acc[t][s] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, wh[s], acc[t][s]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int s = 0; s < Q4_HC_S; ++s)
#pragma unroll
      for (int r = 0; r < 8; ++r) part[sg][s][t * 8 + r][lane] = acc[t][s][r];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg != 0) return;
  for (int r = 0; r < M; ++r) {
    float total = 0.0f;
#pragma unroll
    for (int s = 0; s < Q4_HC_S; ++s) {
      float g = part[0][s][r][lane];
#pragma unroll
      for (int q = 1; q < KSU; ++q) g += part[q][s][r][lane];
      const float gated = rbf(sigmoid_f(rbf(g)));
      const float nv = bf2f(NORMED[((long)r * Q4_HC_S + s) * Q4_HC_D + d]);
      total += rbf(gated * nv);
    }
    const float m = rbf(total / (float)Q4_HC_S);
    MIXED[(long)r * Q4_HC_D + d] = f2bf(m);
    if (X16) X16[(long)r * Q4_HC_D + d] = convert_half(m);
  }
}

// hc_upmix_x4: hc_upmix_x with one HC stream a sub-group (KSU x S sub-groups a work-group, 4x the sub-groups: the
// old grid ran 320 on the card and read its 6.55 MB at ~213 GB/s at 16 rows). Each (row tile, stream) accumulator
// takes the same DPAS sequence over the same K half as hc_upmix_x's, the partials meet in SLM in the same order and
// the epilogue is the same arithmetic (rows spread over the sub-groups): the same bits.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * KSU * Q4_HC_S, 1, 1)))
kernel void hc_upmix_x4(global const ushort *ACT, global const ushort *W, global const ushort *NORMED, global ushort *MIXED,
                        global half *X16, int M) {
  local float part[KSU][Q4_HC_S][16][16];
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), kq = sg % KSU, s = sg / KSU;
  const int d = get_group_id(0) * 16 + lane;
  const int nb = Q4_HC_LOW / 32, per = (nb + KSU - 1) / KSU, b0 = kq * per, b1 = min(nb, b0 + per);
  const int MT = M > 8 ? 2 : 1;
  float8 acc[2] = {(float8)(0.0f), (float8)(0.0f)};
  const bool x2d = X2D_ON && X2D_OK(ACT, Q4_HC_LOW, Q4_HC_LOW);
  for (int b = b0; b < b1; b++) {
    const int k0 = b * 32;
    const uint16 w = vload16(0, (global const uint *)(W + (long)(s * Q4_HC_D + d) * Q4_HC_LOW + k0));
    const int8 wl = as_int8(w.lo), wh = as_int8(w.hi);
    // the activation rows by 2D block reads (16 rows, past M zero): gemm_*_x's X2D, the same values
    ushort u0[16], u1[16];
    if (x2d) { X2D_ROWS(2, ACT, Q4_HC_LOW, M, Q4_HC_LOW, k0, u0) X2D_ROWS(2, ACT, Q4_HC_LOW, M, Q4_HC_LOW, k0 + 16, u1) }
    for (int t = 0; t < MT; ++t) {
      short8 a0, a1;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int m = t * 8 + r;
        const bool live = m < M;
        const long xo = (long)(live ? m : 0) * Q4_HC_LOW + k0 + lane;
        a0[r] = live ? as_short((ushort)(x2d ? u0[m] : ACT[xo])) : (short)0;
        a1[r] = live ? as_short((ushort)(x2d ? u1[m] : ACT[xo + 16])) : (short)0;
      }
      acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, wl, acc[t]);
      acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, wh, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int r = 0; r < 8; ++r) part[kq][s][t * 8 + r][lane] = acc[t][r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = sg; r < M; r += KSU * Q4_HC_S) {
    float total = 0.0f;
#pragma unroll
    for (int s2 = 0; s2 < Q4_HC_S; ++s2) {
      float g = part[0][s2][r][lane];
#pragma unroll
      for (int q = 1; q < KSU; ++q) g += part[q][s2][r][lane];
      const float gated = rbf(sigmoid_f(rbf(g)));
      const float nv = bf2f(NORMED[((long)r * Q4_HC_S + s2) * Q4_HC_D + d]);
      total += rbf(gated * nv);
    }
    const float m = rbf(total / (float)Q4_HC_S);
    MIXED[(long)r * Q4_HC_D + d] = f2bf(m);
    if (X16) X16[(long)r * Q4_HC_D + d] = convert_half(m);
  }
}

// hc_upmix_x4w: hc_upmix_x4 for a batched decode step of up to 64 rows (dv.dec_rows: 17..64 rows, up to MAXS streams'
// verify windows) in one launch: up to 8 A tiles of 8 rows over the same B tile, the up weights read once (a launch a
// 16-row slab re-reads all 6.55 MB). Each (row tile, stream) accumulator takes hc_upmix_x4's DPAS sequence over the
// same K half, the partials meet in SLM in the same order (32 KB) and the epilogue is the same arithmetic: each row's
// bits are its one-row readout's at any M.
#define Q4_UPMIX_W 8
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * KSU * Q4_HC_S, 1, 1)))
kernel void hc_upmix_x4w(global const ushort *ACT, global const ushort *W, global const ushort *NORMED, global ushort *MIXED,
                         global half *X16, int M) {
  local float part[KSU][Q4_HC_S][8 * Q4_UPMIX_W][16];
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), kq = sg % KSU, s = sg / KSU;
  const int d = get_group_id(0) * 16 + lane;
  const int nb = Q4_HC_LOW / 32, per = (nb + KSU - 1) / KSU, b0 = kq * per, b1 = min(nb, b0 + per);
  const int MT = min((M + 7) / 8, Q4_UPMIX_W);
  float8 acc[Q4_UPMIX_W];
#pragma unroll
  for (int t = 0; t < Q4_UPMIX_W; ++t) acc[t] = (float8)(0.0f);
  const bool x2d = X2D_ON && X2D_OK(ACT, Q4_HC_LOW, Q4_HC_LOW);
  for (int b = b0; b < b1; b++) {
    const int k0 = b * 32;
    const uint16 w = vload16(0, (global const uint *)(W + (long)(s * Q4_HC_D + d) * Q4_HC_LOW + k0));
    const int8 wl = as_int8(w.lo), wh = as_int8(w.hi);
    // the activation rows by 2D block reads (64 rows, past M zero): gemm_*_x's X2D, the same values
    ushort u0[8 * Q4_UPMIX_W], u1[8 * Q4_UPMIX_W];
    if (x2d) { X2D_ROWS(Q4_UPMIX_W, ACT, Q4_HC_LOW, M, Q4_HC_LOW, k0, u0) X2D_ROWS(Q4_UPMIX_W, ACT, Q4_HC_LOW, M, Q4_HC_LOW, k0 + 16, u1) }
#pragma unroll
    for (int t = 0; t < Q4_UPMIX_W; ++t) {
      if (t >= MT) break;
      short8 a0, a1;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int m = t * 8 + r;
        const bool live = m < M;
        const long xo = (long)(live ? m : 0) * Q4_HC_LOW + k0 + lane;
        a0[r] = live ? as_short((ushort)(x2d ? u0[m] : ACT[xo])) : (short)0;
        a1[r] = live ? as_short((ushort)(x2d ? u1[m] : ACT[xo + 16])) : (short)0;
      }
      acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, wl, acc[t]);
      acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, wh, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < Q4_UPMIX_W; ++t)
#pragma unroll
    for (int r = 0; r < 8; ++r) part[kq][s][t * 8 + r][lane] = acc[t][r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = sg; r < M && r < 8 * Q4_UPMIX_W; r += KSU * Q4_HC_S) {
    float total = 0.0f;
#pragma unroll
    for (int s2 = 0; s2 < Q4_HC_S; ++s2) {
      float g = part[0][s2][r][lane];
#pragma unroll
      for (int q = 1; q < KSU; ++q) g += part[q][s2][r][lane];
      const float gated = rbf(sigmoid_f(rbf(g)));
      const float nv = bf2f(NORMED[((long)r * Q4_HC_S + s2) * Q4_HC_D + d]);
      total += rbf(gated * nv);
    }
    const float m = rbf(total / (float)Q4_HC_S);
    MIXED[(long)r * Q4_HC_D + d] = f2bf(m);
    if (X16) X16[(long)r * Q4_HC_D + d] = convert_half(m);
  }
}

// ---- the decode HC readout, fused (Q4_HC_PMX; dv.hcReadoutX at <= 16 rows). Every value is the one the default
// kernels (gemm_w16_x{1,2}k32 over the stacked 324-row plane, hc_act324, hc_upmix_x4, hc_wb_norm) give it:
// - hc_pmx_slice: K slice q of gemm_w16_x{MT}k32 (its 10 blocks, k ascending, two DPAS a block into the slice's
//   accumulator), each block's weights and activation rows issued a block ahead (the same values).
// - hc_premix_x{MT}: the 32 slices as gemm_w16_x{MT}k32's work-group (the slices summed in SLM from 0 in slice order)
//   with hc_act324's activation and inject gates in the epilogue: both are elementwise in the column's sum.
// - hc_premix_s{KQ}x{MT}: the same slices over KQ work-groups a 16-column block (32 / KQ sub-groups each), so the
//   21 blocks spread over every Xe core; each slice's tile goes to PART[slice][row][324] and hc_act324s sums the
//   32 in slice order from 0 (the SLM sum's order), then runs hc_act324.
// - hc_upmix_x4f: hc_upmix_x4 (the same sums and epilogue) with the five weight blocks of its K half and its epilogue
//   inputs issued before any math, and (XS set) hc_act324's 32-group sums of the activation in work-group 0.
// - PSS set (Q4_HC_NORMF): the readout normalizes on the fly and the writeback stops at hc_wb_pss4. X is the streams
//   H, and each normed bf16 is rebuilt where it is read exactly as hc_wb_norm stores it: rinv = rsqrt(the ten slice
//   sums in slice order / D + eps), f2bf(h * rinv * scale).
#define Q4_HC_PMX_KS 32
#define Q4_HC_PMX_ROWS 16
#ifndef Q4_PMX_APF
#define Q4_PMX_APF 1 // the activation rows a block ahead too (the 128-register image reads them at use: no spill)
#endif
// rinv of stream s for row `lane` (hc_wb_norm's), each lane its row
static inline float hc_rinv_row(global const float *PSS, int m, int s, int M, float eps) {
  float rv = 0.0f;
  if (m < M) {
    float all = 0.0f;
#pragma unroll
    for (int cc = 0; cc < Q4_HC_NC; ++cc) all += PSS[((long)m * Q4_HC_NC + cc) * Q4_HC_S + s];
    rv = rsqrt(all / (float)Q4_HC_D + eps);
  }
  return rv;
}
// hc_act324's arithmetic for one column of one row's down / inject sum y (and y itself into Y); the activation back
static inline float hc_act_col(global float *Y, global ushort *ACT, global ushort *INJ, int HAS_INJ, int m, int c, float y) {
  Y[(long)m * Q4_HC_NDN + c] = y;
  const float v = rbf(rbf(y) / (float)Q4_HC_S);
  float a = 0.0f;
  if (c < Q4_HC_LOW) {
    a = rbf(silu_f(v));
    ACT[(long)m * Q4_HC_LOW + c] = f2bf(a);
  } else if (HAS_INJ) {
    INJ[(long)m * Q4_HC_S + c - Q4_HC_LOW] = f2bf(2.0f * rbf(sigmoid_f(v)));
  }
  return a;
}
#define Q4_HC_PMX_SLICE(MT)                                                                         \
  static inline void hc_pmx_slice##MT(global const ushort *X, global const ushort *W, int M, int q, int n,          \
                                      global const float *PSS, global const float *SCALE, float eps, float8 *acc) {  \
    const int K = Q4_HC_WIDE, lane = get_sub_group_local_id();                                     \
    const int per = Q4_HC_WIDE / 32 / Q4_HC_PMX_KS, b0 = q * per;                                  \
    const bool x2d = X2D_ON && X2D_OK(X, K, K);                                                     \
    const bool fold = PSS != 0;                                                                     \
    global const ushort *wr = W + (long)n * K;                                                      \
    uint16 wn = vload16(0, (global const uint *)(wr + b0 * 32));                                    \
    ushort p0[8 * MT], p1[8 * MT];                                                                  \
    if (Q4_PMX_APF && x2d) { X2D_ROWS(MT, X, K, M, K, b0 * 32, p0) X2D_ROWS(MT, X, K, M, K, b0 * 32 + 16, p1) } \
    float xr = 0.0f; /* lane m: row m's rinv for stream cs */                                       \
    int cs = -1;                                                                                    \
    for (int j = 0; j < per; ++j) {                                                                 \
      const int k0 = (b0 + j) * 32;                                                                 \
      const uint16 w = wn;                                                                          \
      ushort u0[8 * MT], u1[8 * MT];                                                                \
      if (Q4_PMX_APF) {                                                                             \
        _Pragma("unroll") for (int m = 0; m < 8 * MT; ++m) { u0[m] = p0[m]; u1[m] = p1[m]; }        \
      } else if (x2d) { X2D_ROWS(MT, X, K, M, K, k0, u0) X2D_ROWS(MT, X, K, M, K, k0 + 16, u1) }    \
      if (j + 1 < per) {                                                                            \
        wn = vload16(0, (global const uint *)(wr + k0 + 32));                                       \
        if (Q4_PMX_APF && x2d) { X2D_ROWS(MT, X, K, M, K, k0 + 32, p0) X2D_ROWS(MT, X, K, M, K, k0 + 48, p1) } \
      }                                                                                             \
      const int8 blo = as_int8(w.lo), bhi = as_int8(w.hi);                                          \
      float sc0 = 0.0f, sc1 = 0.0f;                                                                 \
      if (fold) {                                                                                   \
        const int s = k0 / Q4_HC_D;                                                                 \
        if (s != cs) {                                                                              \
          cs = s;                                                                                   \
          xr = hc_rinv_row(PSS, lane, s, min(M, 8 * MT), eps);                                      \
        }                                                                                           \
        sc0 = SCALE[k0 + lane];                                                                     \
        sc1 = SCALE[k0 + 16 + lane];                                                                \
      }                                                                                             \
      _Pragma("unroll") for (int t = 0; t < MT; ++t) {                                              \
        short8 a0, a1;                                                                              \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                             \
          const int m = t * 8 + r;                                                                  \
          const bool live = m < M;                                                                  \
          const long xo = (long)(live ? m : 0) * K + k0 + lane;                                     \
          ushort x0 = x2d ? u0[m] : X[xo], x1 = x2d ? u1[m] : X[xo + 16];                           \
          if (fold) {                                                                               \
            const float rv = sub_group_broadcast(xr, m);                                            \
            x0 = f2bf(bf2f(x0) * rv * sc0);                                                         \
            x1 = f2bf(bf2f(x1) * rv * sc1);                                                         \
          }                                                                                         \
          a0[r] = live ? as_short(x0) : (short)0;                                                   \
          a1[r] = live ? as_short(x1) : (short)0;                                                   \
        }                                                                                           \
        acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, blo, acc[t]);                         \
        acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bhi, acc[t]);                         \
      }                                                                                             \
    }                                                                                               \
  }
Q4_HC_PMX_SLICE(1)
Q4_HC_PMX_SLICE(2)

#define Q4_HC_PREMIX(MT)                                                                            \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * Q4_HC_PMX_KS, 1, 1)))      \
  kernel void hc_premix_x##MT(global const ushort *X, global const ushort *W, global float *Y, global ushort *ACT,    \
                              global ushort *INJ, int HAS_INJ, int M, global const float *PSS,                      \
                              global const float *SCALE, float eps) {                                               \
    local float part[Q4_HC_PMX_KS][8 * MT][16];                                                     \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                             \
    const int n0 = get_group_id(0) * 16, n = min(n0 + lane, Q4_HC_NDN - 1);                         \
    float8 acc[MT];                                                                                 \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) acc[t] = (float8)(0.0f);                         \
    hc_pmx_slice##MT(X, W, M, sg, n, PSS, SCALE, eps, acc);                                         \
    _Pragma("unroll") for (int t = 0; t < MT; ++t)                                                  \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) part[sg][t * 8 + r][lane] = acc[t][r];           \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
    for (int m = sg; m < M && m < 8 * MT; m += Q4_HC_PMX_KS) {                                      \
      float s = 0.0f;                                                                               \
      _Pragma("unroll") for (int q = 0; q < Q4_HC_PMX_KS; ++q) s += part[q][m][lane];                \
      if (n0 + lane >= Q4_HC_NDN) continue;                                                         \
      hc_act_col(Y, ACT, INJ, HAS_INJ, m, n0 + lane, s);                                            \
    }                                                                                               \
  }
Q4_HC_PREMIX(1)
Q4_HC_PREMIX(2)

#define Q4_HC_PREMIX_S(KQ, MT)                                                                      \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * (Q4_HC_PMX_KS / KQ), 1, 1))) \
  kernel void hc_premix_s##KQ##x##MT(global const ushort *X, global const ushort *W, global float *PART, int M,      \
                                     global const float *PSS, global const float *SCALE, float eps) {               \
    const int lane = get_sub_group_local_id(), q = get_group_id(1) * (Q4_HC_PMX_KS / KQ) + get_sub_group_id();      \
    const int n0 = get_group_id(0) * 16, n = min(n0 + lane, Q4_HC_NDN - 1);                         \
    float8 acc[MT];                                                                                 \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) acc[t] = (float8)(0.0f);                         \
    hc_pmx_slice##MT(X, W, M, q, n, PSS, SCALE, eps, acc);                                          \
    if (n0 + lane >= Q4_HC_NDN) return;                                                             \
    _Pragma("unroll") for (int t = 0; t < MT; ++t)                                                  \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                               \
        const int m = t * 8 + r;                                                                    \
        if (m < M) PART[((long)q * Q4_HC_PMX_ROWS + m) * Q4_HC_NDN + n0 + lane] = acc[t][r];         \
      }                                                                                             \
  }
Q4_HC_PREMIX_S(2, 1)
Q4_HC_PREMIX_S(2, 2)
Q4_HC_PREMIX_S(4, 1)
Q4_HC_PREMIX_S(4, 2)

// hc_act324s: hc_act324 over the sum of hc_premix_s's 32 slice planes (from 0, in slice order), the sum kept in Y.
KERNEL(256) void hc_act324s(global const float *PART, global float *Y, global ushort *ACT, global float *XS, global ushort *INJ, int HAS_INJ) {
  local float a_s[Q4_HC_LOW];
  const int r = get_group_id(0), i = get_local_id(0);
  for (int c = i; c < Q4_HC_NDN; c += 256) {
    float y = 0.0f;
#pragma unroll
    for (int q = 0; q < Q4_HC_PMX_KS; ++q) y += PART[((long)q * Q4_HC_PMX_ROWS + r) * Q4_HC_NDN + c];
    const float a = hc_act_col(Y, ACT, INJ, HAS_INJ, r, c, y);
    if (c < Q4_HC_LOW) a_s[c] = a;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i < Q4_HC_XS) {
    float sum = 0.0f;
    for (int k = 0; k < 32; ++k) { const float a2 = a_s[i * 32 + k]; sum += a2 * a2; }
    XS[(long)r * Q4_HC_XS + i] = sum;
  }
}

#define Q4_UPMIX_NB (Q4_HC_LOW / 32 / KSU) // 5 blocks a K half
#ifndef Q4_UPMIXF_PF
#define Q4_UPMIXF_PF Q4_UPMIX_NB // weight blocks in flight (all five; the 128-register image takes 2)
#endif
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * KSU * Q4_HC_S, 1, 1)))
kernel void hc_upmix_x4f(global const ushort *ACT, global const ushort *W, global const ushort *NORMED, global ushort *MIXED,
                         global half *X16, int M, global const ushort *H, global const float *PSS, global const float *SCALE,
                         float eps, global float *XS) {
  local float part[KSU][Q4_HC_S][16][16];
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), kq = sg % KSU, s = sg / KSU, tid = get_local_id(0);
  const int d = get_group_id(0) * 16 + lane;
  const int b0 = kq * Q4_UPMIX_NB;
  const int MT = M > 8 ? 2 : 1;
  const bool fold = PSS != 0;
  // the K half's weight blocks, Q4_UPMIXF_PF of them in flight before any math
  global const uint *wr = (global const uint *)(W + (long)(s * Q4_HC_D + d) * Q4_HC_LOW + b0 * 32);
  uint16 wv[Q4_UPMIXF_PF];
#pragma unroll
  for (int j = 0; j < Q4_UPMIXF_PF; ++j) wv[j] = vload16(0, wr + j * 16);
  // the epilogue's inputs for this sub-group's rows (sg, sg + 8): the normed values, or the streams and their scales
  ushort nvr[2][Q4_HC_S];
  float rvr[2][Q4_HC_S], scl[Q4_HC_S];
#pragma unroll
  for (int s2 = 0; s2 < Q4_HC_S; ++s2) scl[s2] = fold ? SCALE[s2 * Q4_HC_D + d] : 0.0f;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int r = sg + e * KSU * Q4_HC_S;
#pragma unroll
    for (int s2 = 0; s2 < Q4_HC_S; ++s2) {
      nvr[e][s2] = 0;
      rvr[e][s2] = 0.0f;
    }
    if (r < M) {
      const float x = fold && lane < Q4_HC_S ? hc_rinv_row(PSS, r, lane, M, eps) : 0.0f;
#pragma unroll
      for (int s2 = 0; s2 < Q4_HC_S; ++s2) {
        const long at = ((long)r * Q4_HC_S + s2) * Q4_HC_D + d;
        nvr[e][s2] = fold ? H[at] : NORMED[at];
        rvr[e][s2] = sub_group_broadcast(x, s2);
      }
    }
  }
  float8 acc[2] = {(float8)(0.0f), (float8)(0.0f)};
  const bool x2d = X2D_ON && X2D_OK(ACT, Q4_HC_LOW, Q4_HC_LOW);
#pragma unroll
  for (int j = 0; j < Q4_UPMIX_NB; ++j) {
    const int k0 = (b0 + j) * 32;
    const uint16 w = wv[j % Q4_UPMIXF_PF];
    if (j + Q4_UPMIXF_PF < Q4_UPMIX_NB) wv[j % Q4_UPMIXF_PF] = vload16(0, wr + (j + Q4_UPMIXF_PF) * 16);
    const int8 wl = as_int8(w.lo), wh = as_int8(w.hi);
    ushort u0[16], u1[16];
    if (x2d) { X2D_ROWS(2, ACT, Q4_HC_LOW, M, Q4_HC_LOW, k0, u0) X2D_ROWS(2, ACT, Q4_HC_LOW, M, Q4_HC_LOW, k0 + 16, u1) }
    for (int t = 0; t < MT; ++t) {
      short8 a0, a1;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int m = t * 8 + r;
        const bool live = m < M;
        const long xo = (long)(live ? m : 0) * Q4_HC_LOW + k0 + lane;
        a0[r] = live ? as_short((ushort)(x2d ? u0[m] : ACT[xo])) : (short)0;
        a1[r] = live ? as_short((ushort)(x2d ? u1[m] : ACT[xo + 16])) : (short)0;
      }
      acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, wl, acc[t]);
      acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, wh, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int r = 0; r < 8; ++r) part[kq][s][t * 8 + r][lane] = acc[t][r];
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int r = sg + e * KSU * Q4_HC_S;
    if (r >= M) break;
    float total = 0.0f;
#pragma unroll
    for (int s2 = 0; s2 < Q4_HC_S; ++s2) {
      float g = part[0][s2][r][lane];
#pragma unroll
      for (int q = 1; q < KSU; ++q) g += part[q][s2][r][lane];
      const float gated = rbf(sigmoid_f(rbf(g)));
      const float nv = fold ? bf2f(f2bf(bf2f(nvr[e][s2]) * rvr[e][s2] * scl[s2])) : bf2f(nvr[e][s2]);
      total += rbf(gated * nv);
    }
    const float m = rbf(total / (float)Q4_HC_S);
    MIXED[(long)r * Q4_HC_D + d] = f2bf(m);
    if (X16) X16[(long)r * Q4_HC_D + d] = convert_half(m);
  }
  if (XS != 0 && get_group_id(0) == 0)
    for (int t = tid; t < M * Q4_HC_XS; t += 16 * KSU * Q4_HC_S) {
      const int r = t / Q4_HC_XS, i = t % Q4_HC_XS;
      float sum = 0.0f;
      for (int k = 0; k < 32; ++k) { const float a2 = bf2f(ACT[(long)r * Q4_HC_LOW + i * 32 + k]); sum += a2 * a2; }
      XS[(long)r * Q4_HC_XS + i] = sum;
    }
}

// ---- fn-hcgemv (Nov 26): the decode HC readout's two GEMVs at 1..16 rows (Q4_HCG_PM / Q4_HCG_UP / Q4_HCG_ACT,
// dv.hcReadoutHcg), with more of a sub-group's loads in flight, the pre-mix over more of the card, and the up-mix in
// one wave. Every value is the default kernels' (gemm_w16_x{MT}k32 over the stacked 324-row plane, hc_act324,
// hc_upmix_x4 / hc_upmix_x4f): the same products, the same DPAS chains, the same sums in the same order.
//  - hcg_slice{MT}: K slice q of gemm_w16_x{MT}k32 (its 10 blocks, k ascending, a block's two DPAS into the slice's
//    accumulator in place). gemm_w16_x{MT}k32 issues a block's weights and activation tiles at the block (nothing in
//    flight ahead); this keeps Q4_HCG_PF{MT} blocks of both in flight (a ring: block j + PF issues as block j's math
//    starts). PSS set (Q4_HC_NORMF): X is the streams, each value normalized where it is read as hc_pmx_slice does.
//  - hc_pmk{KQ}x{MT}: the 32 slices over KQ work-groups a 16-column block (grid 21 x KQ: 21 / 42 / 84 work-groups
//    for 32 Xe cores; gemm_w16_x{MT}k32 is KQ 1). KQ 1 sums the 32 slice totals in SLM from slice 0 in order, as
//    gemm_w16_x{MT}k32. KQ 2 / 4: each work-group stores its slices' totals to PART[slice][row][324] (hc_premix_s's
//    planes), a device-scope release, then one atomic ticket a column block; the work-group that draws the last
//    ticket resets it (so a replayed graph finds it zero), acquires, and sums the 32 from PART from slice 0 in order:
//    the SLM sum's additions on the same values (an f32 stored and loaded is exact). One launch, no hc_act324s.
//    ACT set: hc_act324's activation and inject gates in the epilogue (hc_premix_x's hc_act_col: elementwise in the
//    column's sum); else Y alone (then hc_act324 as today).
//  - hc_upmix_x4p{MT}: hc_upmix_x4f's arguments and values (hc_upmix_x4's DPAS chain a (stream, K half) over its 5
//    blocks, the halves met in SLM in order, the same epilogue), Q4_HCG_UPF blocks' weights and activation tiles in
//    flight (hc_upmix_x4f: the weights only), the epilogue's inputs issued before the math.
//  - hc_upmix_x4j{MT}: the same with one sub-group a stream taking both K halves one after another (two accumulators,
//    10 blocks, Q4_HCG_UJF in flight; 4 sub-groups a work-group): 640 threads, one wave at 256 registers
//    (hc_upmix_x4's 1,280 ran in 1.25 waves). Always from this image (the 128-register image has the wave already).
// The 128-register image (rows_hc_q4) builds these with fewer blocks in flight so that the ones it serves do not spill
// (build xpu.zig: Q4_HCG_PF1 / PF2 / UPF / UPF2 / UJF / UJF2; the values do not depend on the depths).
//  - XS set (both up-mixes): hc_act324's 32-group sums of the activation (hc_upmix_x4f's loop, the same values), one
//    (row, group) a sub-group across the grid, issued before the math (hc_upmix_x4f: all in work-group 0, after it).
#ifndef Q4_HCG_PF1
#define Q4_HCG_PF1 5 // pre-mix blocks in flight a sub-group at <= 8 rows (of a slice's 10)
#endif
#ifndef Q4_HCG_PF2
#define Q4_HCG_PF2 2 // at 9..16 rows (twice the activation tiles a block: 4 spills at 256 registers)
#endif
#ifndef Q4_HCG_UPF
#define Q4_HCG_UPF 5 // hc_upmix_x4p: of a K half's 5, at <= 8 rows
#endif
#ifndef Q4_HCG_UPF2
#define Q4_HCG_UPF2 5 // at 9..16 rows
#endif
#ifndef Q4_HCG_UJF
#define Q4_HCG_UJF 6 // hc_upmix_x4j: of the 10, at <= 8 rows
#endif
#ifndef Q4_HCG_UJF2
#define Q4_HCG_UJF2 3 // at 9..16 rows (6 spills at 256 registers)
#endif
#define HCG_PER (Q4_HC_WIDE / 32 / Q4_HC_PMX_KS) // 10 blocks a slice
// one 8-row tile (rows 8 t .. 8 t + 7, past M zero) of the 16-k column block at k of X by a 2D block read: the values
// gemm_w16_x{MT}k32's X2D_ROWS reads (the dispatch requires X2D_OK, so no per-row path and no selects)
#define HCG_XR(X, ld, k, t, v) intel_sub_group_2d_block_read_16b_8r16x1c((global void *)(X), (ld) * 2, M, (ld) * 2, (int2)((k), 8 * (t)), (private ushort *)&(v))
// block jb of the slice into ring slot p: weights, the activation tiles, the norm scales (fold)
#define HCG_LOAD(MT, p, jb)                                                                         \
  {                                                                                                 \
    const int kk = (b0 + (jb)) * 32;                                                                \
    wv[p] = vload16(0, (global const uint *)(wr + kk));                                             \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) { HCG_XR(X, K, kk, t, xa[p][t]); HCG_XR(X, K, kk + 16, t, xb[p][t]); } \
    if (fold) {                                                                                     \
      sa[p] = SCALE[kk + lane];                                                                     \
      sb[p] = SCALE[kk + 16 + lane];                                                                \
    }                                                                                               \
  }
#define HCG_SLICE(MT, PF)                                                                           \
  static inline void hcg_slice##MT(global const ushort *X, global const ushort *W, int M, int q, int n,              \
                                   global const float *PSS, global const float *SCALE, float eps, float8 *acc) {      \
    const int K = Q4_HC_WIDE, lane = get_sub_group_local_id();                                     \
    const int b0 = q * HCG_PER;                                                                     \
    const bool fold = PSS != 0;                                                                     \
    global const ushort *wr = W + (long)n * K;                                                      \
    uint16 wv[PF];                                                                                  \
    ushort8 xa[PF][MT], xb[PF][MT];                                                                 \
    float sa[PF], sb[PF];                                                                           \
    _Pragma("unroll") for (int j = 0; j < PF; ++j) HCG_LOAD(MT, j, j)                               \
    /* lane m: row m's rinv for the slice's stream (a slice's 320 k lie in one stream: hc_pmx_slice's value) */ \
    const float xr = fold ? hc_rinv_row(PSS, lane, (b0 * 32) / Q4_HC_D, min(M, 8 * MT), eps) : 0.0f; \
    _Pragma("unroll") for (int j = 0; j < HCG_PER; ++j) {                                           \
      const int p = j % PF;                                                                         \
      const uint16 w = wv[p];                                                                       \
      ushort8 u0[MT], u1[MT];                                                                       \
      _Pragma("unroll") for (int t = 0; t < MT; ++t) { u0[t] = xa[p][t]; u1[t] = xb[p][t]; }        \
      const float sc0 = fold ? sa[p] : 0.0f, sc1 = fold ? sb[p] : 0.0f;                             \
      if (j + PF < HCG_PER) HCG_LOAD(MT, p, j + PF)                                                 \
      const int8 blo = as_int8(w.lo), bhi = as_int8(w.hi);                                          \
      _Pragma("unroll") for (int t = 0; t < MT; ++t) {                                              \
        short8 a0 = as_short8(u0[t]), a1 = as_short8(u1[t]);                                        \
        if (fold)                                                                                   \
          _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                           \
            const int m = t * 8 + r;                                                                \
            const float rv = sub_group_broadcast(xr, m);                                            \
            const ushort x0 = f2bf(bf2f(u0[t][r]) * rv * sc0), x1 = f2bf(bf2f(u1[t][r]) * rv * sc1); \
            a0[r] = m < M ? as_short(x0) : (short)0;                                                \
            a1[r] = m < M ? as_short(x1) : (short)0;                                                \
          }                                                                                         \
        acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, blo, acc[t]);                         \
        acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bhi, acc[t]);                         \
      }                                                                                             \
    }                                                                                               \
  }
HCG_SLICE(1, Q4_HCG_PF1)
HCG_SLICE(2, Q4_HCG_PF2)

#define HCG_PMK(KQ, MT)                                                                             \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * (Q4_HC_PMX_KS / KQ), 1, 1))) \
  kernel void hc_pmk##KQ##x##MT(global const ushort *X, global const ushort *W, global float *Y, global ushort *ACT,  \
                                global ushort *INJ, int HAS_INJ, int M, global const float *PSS,                    \
                                global const float *SCALE, float eps, global float *PART, global int *TICK) {      \
    enum { NSG = Q4_HC_PMX_KS / KQ };                                                               \
    local float part[KQ == 1 ? Q4_HC_PMX_KS : 1][8 * MT][16];                                       \
    local int last;                                                                                 \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), cb = get_group_id(0);      \
    const int q = get_group_id(1) * NSG + sg;                                                       \
    const int n0 = cb * 16, n = min(n0 + lane, Q4_HC_NDN - 1);                                      \
    float8 acc[MT];                                                                                 \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) acc[t] = (float8)(0.0f);                         \
    hcg_slice##MT(X, W, M, q, n, PSS, SCALE, eps, acc);                                             \
    if (KQ == 1) {                                                                                  \
      _Pragma("unroll") for (int t = 0; t < MT; ++t)                                                \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) part[sg][t * 8 + r][lane] = acc[t][r];         \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
    } else {                                                                                        \
      if (n0 + lane < Q4_HC_NDN)                                                                    \
        _Pragma("unroll") for (int t = 0; t < MT; ++t)                                              \
          _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                           \
            const int m = t * 8 + r;                                                                \
            if (m < M) PART[((long)q * Q4_HC_PMX_ROWS + m) * Q4_HC_NDN + n0 + lane] = acc[t][r];    \
          }                                                                                         \
      /* the stores visible device-wide before the ticket; the last work-group of the column block sums */ \
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);      \
      work_group_barrier(CLK_LOCAL_MEM_FENCE);                                                      \
      if (get_local_id(0) == 0) {                                                                   \
        volatile global atomic_int *tk = (volatile global atomic_int *)(TICK + cb);                 \
        const int got = atomic_fetch_add_explicit(tk, 1, memory_order_acq_rel, memory_scope_device); \
        last = got == KQ - 1;                                                                       \
        if (got == KQ - 1) atomic_store_explicit(tk, 0, memory_order_relaxed, memory_scope_device);  \
      }                                                                                             \
      work_group_barrier(CLK_LOCAL_MEM_FENCE);                                                      \
      if (!last) return;                                                                            \
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);      \
    }                                                                                               \
    const int nc = min(n0 + lane, Q4_HC_NDN - 1);                                                   \
    for (int m = sg; m < M && m < 8 * MT; m += NSG) {                                               \
      float s = 0.0f;                                                                               \
      if (KQ == 1) {                                                                                \
        _Pragma("unroll") for (int qq = 0; qq < Q4_HC_PMX_KS; ++qq) s += part[qq][m][lane];         \
      } else {                                                                                      \
        float pv[Q4_HC_PMX_KS];                                                                     \
        _Pragma("unroll") for (int qq = 0; qq < Q4_HC_PMX_KS; ++qq)                                 \
          pv[qq] = PART[((long)qq * Q4_HC_PMX_ROWS + m) * Q4_HC_NDN + nc];                          \
        _Pragma("unroll") for (int qq = 0; qq < Q4_HC_PMX_KS; ++qq) s += pv[qq];                    \
      }                                                                                             \
      if (n0 + lane >= Q4_HC_NDN) continue;                                                         \
      if (ACT) hc_act_col(Y, ACT, INJ, HAS_INJ, m, n0 + lane, s);                                   \
      else Y[(long)m * Q4_HC_NDN + n0 + lane] = s;                                                  \
    }                                                                                               \
  }
HCG_PMK(1, 1)
HCG_PMK(1, 2)
HCG_PMK(2, 1)
HCG_PMK(2, 2)
HCG_PMK(4, 1)
HCG_PMK(4, 2)

// the up-mixes' XS (set): hc_upmix_x4f's 32-group sum for (row, group) `it`, one a sub-group, it over the grid
#define HCG_XS(NSG)                                                                                 \
  if (XS != 0) {                                                                                    \
    const int it = get_group_id(0) + get_num_groups(0) * sg;                                        \
    if (it < M * Q4_HC_XS) {                                                                        \
      const int r = it / Q4_HC_XS, i = it % Q4_HC_XS;                                               \
      float sum = 0.0f;                                                                             \
      for (int k = 0; k < 32; ++k) { const float a2 = bf2f(ACT[(long)r * Q4_HC_LOW + i * 32 + k]); sum += a2 * a2; } \
      if (lane == 0) XS[(long)r * Q4_HC_XS + i] = sum;                                              \
    }                                                                                               \
  }
// the epilogue's inputs for rows sg + e * NSG (e < NE): the normed values, or the streams and their rinv / scales
#define HCG_EPI_PRE(NSG, NE)                                                                        \
  ushort nvr[NE][Q4_HC_S];                                                                          \
  float rvr[NE][Q4_HC_S], scl[Q4_HC_S];                                                             \
  _Pragma("unroll") for (int s2 = 0; s2 < Q4_HC_S; ++s2) scl[s2] = fold ? SCALE[s2 * Q4_HC_D + d] : 0.0f; \
  _Pragma("unroll") for (int e = 0; e < NE; ++e) {                                                  \
    const int r = sg + e * (NSG);                                                                   \
    _Pragma("unroll") for (int s2 = 0; s2 < Q4_HC_S; ++s2) {                                        \
      nvr[e][s2] = 0;                                                                               \
      rvr[e][s2] = 0.0f;                                                                            \
    }                                                                                               \
    if (r < M) {                                                                                    \
      const float x = fold && lane < Q4_HC_S ? hc_rinv_row(PSS, r, lane, M, eps) : 0.0f;            \
      _Pragma("unroll") for (int s2 = 0; s2 < Q4_HC_S; ++s2) {                                      \
        const long at = ((long)r * Q4_HC_S + s2) * Q4_HC_D + d;                                     \
        nvr[e][s2] = fold ? H[at] : NORMED[at];                                                     \
        rvr[e][s2] = sub_group_broadcast(x, s2);                                                    \
      }                                                                                             \
    }                                                                                               \
  }
// hc_upmix_x4's epilogue for those rows (hc_upmix_x4f's, the fold's normed values rebuilt as hc_wb_norm stores them)
#define HCG_EPI(NSG, NE)                                                                            \
  _Pragma("unroll") for (int e = 0; e < NE; ++e) {                                                  \
    const int r = sg + e * (NSG);                                                                   \
    if (r >= M) break;                                                                              \
    float total = 0.0f;                                                                             \
    _Pragma("unroll") for (int s2 = 0; s2 < Q4_HC_S; ++s2) {                                        \
      float g = part[0][s2][r][lane];                                                               \
      _Pragma("unroll") for (int qq = 1; qq < KSU; ++qq) g += part[qq][s2][r][lane];                \
      const float gated = rbf(sigmoid_f(rbf(g)));                                                   \
      const float nv = fold ? bf2f(f2bf(bf2f(nvr[e][s2]) * rvr[e][s2] * scl[s2])) : bf2f(nvr[e][s2]); \
      total += rbf(gated * nv);                                                                     \
    }                                                                                               \
    const float mv = rbf(total / (float)Q4_HC_S);                                                   \
    MIXED[(long)r * Q4_HC_D + d] = f2bf(mv);                                                        \
    if (X16) X16[(long)r * Q4_HC_D + d] = convert_half(mv);                                         \
  }
// up-mix block (global block index bb of the 10) into ring slot p: weights and activation tiles
#define HCG_ULOAD(MT, p, bb)                                                                        \
  {                                                                                                 \
    wv[p] = vload16(0, (global const uint *)(wr + (bb) * 32));                                      \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) { HCG_XR(ACT, Q4_HC_LOW, (bb) * 32, t, xa[p][t]); HCG_XR(ACT, Q4_HC_LOW, (bb) * 32 + 16, t, xb[p][t]); } \
  }
// the math of block bb from ring slot p into accumulators A (hc_upmix_x4's per-block DPAS pair a row tile; its
// activation rows past M are the 2D read's zeros, the values its selects give)
#define HCG_UMATH(MT, p, bb, A)                                                                     \
  {                                                                                                 \
    const uint16 w = wv[p];                                                                         \
    ushort8 u0[MT], u1[MT];                                                                         \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) { u0[t] = xa[p][t]; u1[t] = xb[p][t]; }          \
    NEXT                                                                                            \
    const int8 wl = as_int8(w.lo), wh = as_int8(w.hi);                                              \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) {                                                \
      A[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(u0[t]), wl, A[t]);                  \
      A[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(u1[t]), wh, A[t]);                  \
    }                                                                                               \
  }
#define HCG_UPX(MT)                                                                                 \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * KSU * Q4_HC_S, 1, 1)))      \
  kernel void hc_upmix_x4p##MT(global const ushort *ACT, global const ushort *W, global const ushort *NORMED,        \
                               global ushort *MIXED, global half *X16, int M, global const ushort *H,               \
                               global const float *PSS, global const float *SCALE, float eps, global float *XS) {   \
    enum { PF = MT == 1 ? Q4_HCG_UPF : Q4_HCG_UPF2, MTV = MT };                                                       \
    local float part[KSU][Q4_HC_S][16][16];                                                         \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), kq = sg % KSU, s = sg / KSU; \
    const int d = get_group_id(0) * 16 + lane;                                                      \
    const int b0 = kq * Q4_UPMIX_NB;                                                                \
    const bool fold = PSS != 0;                                                                     \
    global const ushort *wr = W + (long)(s * Q4_HC_D + d) * Q4_HC_LOW;                              \
    uint16 wv[PF];                                                                                  \
    ushort8 xa[PF][MT], xb[PF][MT];                                                                 \
    _Pragma("unroll") for (int j = 0; j < PF; ++j) HCG_ULOAD(MT, j, b0 + j)                         \
    HCG_EPI_PRE(KSU * Q4_HC_S, MT)                                                                  \
    HCG_XS(KSU * Q4_HC_S)                                                                           \
    float8 acc[MT];                                                                                 \
    _Pragma("unroll") for (int t = 0; t < MT; ++t) acc[t] = (float8)(0.0f);                         \
    _Pragma("unroll") for (int j = 0; j < Q4_UPMIX_NB; ++j) {                                       \
      const int p = j % PF;                                                                         \
      HCG_UMATH(MT, p, b0 + j, acc)                                                                 \
    }                                                                                               \
    _Pragma("unroll") for (int t = 0; t < MT; ++t)                                                  \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) part[kq][s][t * 8 + r][lane] = acc[t][r];        \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
    HCG_EPI(KSU * Q4_HC_S, MT)                                                                      \
  }
// NEXT: the ring's refill at block j (expanded inside the kernels: MTV, PF, b0, j, p are theirs)
#define NEXT if (j + PF < Q4_UPMIX_NB) HCG_ULOAD(MTV, p, b0 + j + PF)
HCG_UPX(1)
HCG_UPX(2)
#undef NEXT

#define HCG_UPJ(MT)                                                                                 \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * Q4_HC_S, 1, 1)))            \
  kernel void hc_upmix_x4j##MT(global const ushort *ACT, global const ushort *W, global const ushort *NORMED,        \
                               global ushort *MIXED, global half *X16, int M, global const ushort *H,               \
                               global const float *PSS, global const float *SCALE, float eps, global float *XS) {   \
    enum { PF = MT == 1 ? Q4_HCG_UJF : Q4_HCG_UJF2, NB2 = KSU * Q4_UPMIX_NB, MTV = MT };                                 \
    local float part[KSU][Q4_HC_S][16][16];                                                         \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), s = sg;                     \
    const int d = get_group_id(0) * 16 + lane;                                                      \
    const bool fold = PSS != 0;                                                                     \
    global const ushort *wr = W + (long)(s * Q4_HC_D + d) * Q4_HC_LOW;                              \
    uint16 wv[PF];                                                                                  \
    ushort8 xa[PF][MT], xb[PF][MT];                                                                 \
    _Pragma("unroll") for (int j = 0; j < PF; ++j) HCG_ULOAD(MT, j, j)                              \
    HCG_EPI_PRE(Q4_HC_S, 2 * MT)                                                                    \
    HCG_XS(Q4_HC_S)                                                                                 \
    /* K half kq's chain into acc[kq], as hc_upmix_x4's sub-group (kq, s) */                        \
    float8 acc[KSU][MT];                                                                            \
    _Pragma("unroll") for (int h = 0; h < KSU; ++h)                                                 \
      _Pragma("unroll") for (int t = 0; t < MT; ++t) acc[h][t] = (float8)(0.0f);                    \
    _Pragma("unroll") for (int j = 0; j < NB2; ++j) {                                               \
      const int p = j % PF;                                                                         \
      HCG_UMATH(MT, p, j, acc[j / Q4_UPMIX_NB])                                                     \
    }                                                                                               \
    _Pragma("unroll") for (int h = 0; h < KSU; ++h) {                                               \
      _Pragma("unroll") for (int t = 0; t < MT; ++t)                                                \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) part[h][s][t * 8 + r][lane] = acc[h][t][r];    \
    }                                                                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
    HCG_EPI(Q4_HC_S, 2 * MT)                                                                        \
  }
#define NEXT if (j + PF < NB2) HCG_ULOAD(MTV, p, j + PF)
HCG_UPJ(1)
HCG_UPJ(2)
#undef NEXT

// ---- keepWindows in two launches a card: every (window, GDN layer) entry of TAB (10 u64 each: Q, K, V, G, BETA, S,
// CIN, P, kept rows, 0) at once. gdn_keep_step: gdn_step's recurrence over the entry's kept rows, the stream's state
// in place (grid 16, GV, entries); gdn_keep_conv: the conv window moved over them (grid n / 256, entries).
KERNEL(16) void gdn_keep_step(global const ulong *TAB, int GK, int GV) {
  const int vb = get_group_id(0), h = get_group_id(1), lane = get_sub_group_local_id();
  global const ulong *e = TAB + (long)get_group_id(2) * 10;
  global const ushort *Q = (global const ushort *)e[0];
  global const ushort *K = (global const ushort *)e[1];
  global const ushort *V = (global const ushort *)e[2];
  global const float *G = (global const float *)e[3];
  global const float *BETA = (global const float *)e[4];
  global float *S = (global float *)e[5];
  const int T = (int)e[8], kh = h / (GV / GK);
  float s[8][8];
  for (int r = 0; r < 8; r++)
    for (int i = 0; i < 8; i++) s[r][i] = S[((long)h * 128 + vb * 8 + r) * 128 + i * 16 + lane];
  for (int t = 0; t < T; t++) {
    float q[8], k[8];
    for (int i = 0; i < 8; i++) {
      q[i] = bf2f(Q[((long)t * GK + kh) * 128 + i * 16 + lane]);
      k[i] = bf2f(K[((long)t * GK + kh) * 128 + i * 16 + lane]);
    }
    const float g = G[(long)t * GV + h], beta = BETA[(long)t * GV + h];
    for (int r = 0; r < 8; r++) {
      float mem = 0.0f;
      for (int i = 0; i < 8; i++) {
        s[r][i] *= g;
        mem += s[r][i] * k[i];
      }
      mem = sub_group_reduce_add(mem);
      const float u = (bf2f(V[((long)t * GV + h) * 128 + vb * 8 + r]) - mem) * beta;
      for (int i = 0; i < 8; i++) s[r][i] += k[i] * u;
    }
  }
  for (int r = 0; r < 8; r++)
    for (int i = 0; i < 8; i++) S[((long)h * 128 + vb * 8 + r) * 128 + i * 16 + lane] = s[r][i];
}
KERNEL(256) void gdn_keep_conv(global const ulong *TAB, int ld, int n) {
  const int i = get_global_id(0);
  global const ulong *e = TAB + (long)get_group_id(1) * 10;
  global half *CIN = (global half *)e[6];
  global const half *P = (global const half *)e[7];
  const int j = (int)e[8];
  if (i >= n) return;
  for (int r = 0; r < 3; r++) CIN[(long)r * n + i] = (j + r < 3) ? CIN[(long)(j + r) * n + i] : P[(long)(j + r - 3) * ld + i];
}

// row_argmax: each row's first maximum over its N logits (lowest column on ties), as (value, column) pairs:
// a decode step's greedy pick on the card without the logits leaving it. Grid (rows).
KERNEL(256) void row_argmax(global const float *L, global float2 *OUT, int N, int ld) {
  local float bv[256];
  local int bi[256];
  const int r = get_group_id(0), t = get_local_id(0);
  global const float *row = L + (long)r * ld;
  float v = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = t; i < N; i += 256) {
    const float x = row[i];
    if (x > v) { v = x; idx = i; }
  }
  bv[t] = v;
  bi[t] = idx;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) {
      const float ov = bv[t + s];
      const int oi = bi[t + s];
      if (ov > bv[t] || (ov == bv[t] && oi < bi[t])) { bv[t] = ov; bi[t] = oi; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (t == 0) OUT[r] = (float2)(bv[0], as_float(bi[0]));
}

// ---- v3 prompt GEMMs on the XMX (notes/flash-v3-design.md §4): Y[M][N] = X[M][K] . W[N][K]^T for prompt chunks.
// A sub-group owns a 32-row x 32-column tile: per 16-k step four A blocks (8 rows each, one block read a row) and two
// B tiles (16 columns, a lane a column's 16 k), eight DPAS m8n16k16 into eight float8 accumulators. A work-group is
// 8 sub-groups: 64 rows x 128 columns. gemm_w16_tile_*: 16-bit weights as stored (bf16 x bf16, fp16 x fp16).
// gemm_mx_tile: MXFP8 weights in gemm_mx_*'s arithmetic (below, at its definition). Rows past M and columns past N
// are computed on clamped addresses and not stored.
#define TILE_STORE(Y, M, N, yld, out_mode, m0, n0, acc)                                            \
  _Pragma("unroll") for (int t = 0; t < 4; ++t)                                                   \
    _Pragma("unroll") for (int c = 0; c < 2; ++c)                                                 \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                             \
        const int m = m0 + t * 8 + r, n = n0 + c * 16 + lane;                                      \
        if (m >= M || n >= N) continue;                                                            \
        const float s = acc[t][c][r];                                                              \
        const long at = (long)m * yld + n;                                                         \
        if (out_mode == 0) ((global float *)Y)[at] = s;                                            \
        else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                                \
        else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                      \
        else ((global float *)Y)[at] = rbf(s);                                                     \
      }
#define Q4_GEMM_W16_TILE(SFX, MAD)                                                                 \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))  \
  kernel void gemm_w16_tile_##SFX(global const ushort *X, int ald, global const ushort *W, global void *Y, \
                                  int M, int N, int K, int out_mode, int yld) {                    \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                            \
    const int m0 = get_group_id(1) * 64 + (sg / 4) * 32, n0 = get_group_id(0) * 128 + (sg % 4) * 32; \
    float8 acc[4][2];                                                                              \
    _Pragma("unroll") for (int t = 0; t < 4; ++t) acc[t][0] = acc[t][1] = (float8)(0.0f);        \
    global const ushort *wr0 = W + (long)min(n0 + lane, N - 1) * K;                                \
    global const ushort *wr1 = W + (long)min(n0 + 16 + lane, N - 1) * K;                           \
    for (int k0 = 0; k0 < K; k0 += 16) {                                                           \
      const int8 b0 = as_int8(vload8(0, (global const uint *)(wr0 + k0)));                        \
      const int8 b1 = as_int8(vload8(0, (global const uint *)(wr1 + k0)));                        \
      _Pragma("unroll") for (int t = 0; t < 4; ++t) {                                              \
        short8 a;                                                                                  \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                            \
          const int m = min(m0 + t * 8 + r, M - 1);                                                \
          a[r] = as_short(intel_sub_group_block_read_us((global const ushort *)(X + (long)m * ald + k0))); \
        }                                                                                          \
        acc[t][0] = MAD(a, b0, acc[t][0]);                                                         \
        acc[t][1] = MAD(a, b1, acc[t][1]);                                                         \
      }                                                                                            \
    }                                                                                              \
    TILE_STORE(Y, M, N, yld, out_mode, m0, n0, acc)                                                \
  }
Q4_GEMM_W16_TILE(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16)
Q4_GEMM_W16_TILE(f16, intel_sub_group_f16_f16_matrix_mad_k16)

// gemm_w16_tile2 / gemm_mx_tile2: the same tiles and arithmetic (bits) as gemm_w16_tile / gemm_mx_tile, the operands
// by 2D block reads: a 16-k step's four A tiles (32 rows) in one read, not 32 row reads (rows past M read as zero and
// are not stored); w16's B tiles (16 columns x 16 k of W [N][K]) as one transposed 32-bit read each, the k pairs a
// lane already holds. Needs 64-byte aligned X / W and row pitches that are multiples of 16 bytes.
#define TILE2_A(a, X, ald, M, K, k0, m0)                                                              \
  {                                                                                                  \
    ushort a32[32];                                                                                  \
    intel_sub_group_2d_block_read_16b_32r16x1c((global void *)X, K * 2, M, ald * 2, (int2)(k0, m0), a32); \
    _Pragma("unroll") for (int t = 0; t < 4; ++t)                                                   \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) a[t][r] = as_short(a32[t * 8 + r]);             \
  }
#define Q4_GEMM_W16_TILE2(SFX, MAD)                                                                \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))  \
  kernel void gemm_w16_tile2_##SFX(global const ushort *X, int ald, global const ushort *W, global void *Y, \
                                   int M, int N, int K, int out_mode, int yld) {                   \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                            \
    const int m0 = get_group_id(1) * 64 + (sg / 4) * 32, n0 = get_group_id(0) * 128 + (sg % 4) * 32; \
    float8 acc[4][2];                                                                              \
    _Pragma("unroll") for (int t = 0; t < 4; ++t) acc[t][0] = acc[t][1] = (float8)(0.0f);        \
    for (int k0 = 0; k0 < K; k0 += 16) {                                                           \
      uint b0u[8], b1u[8];                                                                         \
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K * 2, N, K * 2, (int2)(k0 / 2, n0), b0u); \
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K * 2, N, K * 2, (int2)(k0 / 2, n0 + 16), b1u); \
      const int8 b0 = (int8)(b0u[0], b0u[1], b0u[2], b0u[3], b0u[4], b0u[5], b0u[6], b0u[7]);    \
      const int8 b1 = (int8)(b1u[0], b1u[1], b1u[2], b1u[3], b1u[4], b1u[5], b1u[6], b1u[7]);    \
      short8 a[4];                                                                                 \
      TILE2_A(a, X, ald, M, K, k0, m0)                                                             \
      _Pragma("unroll") for (int t = 0; t < 4; ++t) {                                              \
        acc[t][0] = MAD(a[t], b0, acc[t][0]);                                                      \
        acc[t][1] = MAD(a[t], b1, acc[t][1]);                                                      \
      }                                                                                            \
    }                                                                                              \
    TILE_STORE(Y, M, N, yld, out_mode, m0, n0, acc)                                                \
  }
Q4_GEMM_W16_TILE2(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16)
Q4_GEMM_W16_TILE2(f16, intel_sub_group_f16_f16_matrix_mad_k16)

// gemm_mx_tile: gemm_mx_*'s arithmetic (each 16-k step's B decoded to bf16 or fp16 as e4m3 x its block scale, exact
// for bf16, the A rows as stored, one DPAS a step into the running total) on the 32-row x 32-column sub-group tile of
// gemm_w16_tile. The earlier form (activations bf16 -> fp16, a 32-k block's DPAS sum scaled into the total) failed
// the 1,024-step CPU-reference gate; this one is meant to give gemm_mx's bits, checked against them.
#define Q4_GEMM_MX_TILE(SFX, MAD, BCVT)                                                            \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))  \
  kernel void gemm_mx_tile_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                 global void *Y, int M, int N, int K, int out_mode, int yld) {     \
    local float lut[256];                                                                          \
    mx_lut(lut);                                                                                   \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                            \
    const int m0 = get_group_id(1) * 64 + (sg / 4) * 32, n0 = get_group_id(0) * 128 + (sg % 4) * 32; \
    float8 acc[4][2];                                                                              \
    _Pragma("unroll") for (int t = 0; t < 4; ++t) acc[t][0] = acc[t][1] = (float8)(0.0f);        \
    const int na = min(n0 + lane, N - 1), nbb = min(n0 + 16 + lane, N - 1);                         \
    global const uchar *wr0 = W + (long)na * K, *wr1 = W + (long)nbb * K;                          \
    global const uchar *sr0 = S + (long)na * (K / 32), *sr1 = S + (long)nbb * (K / 32);            \
    for (int k0 = 0; k0 + 16 <= K; k0 += 16) {                                                     \
      const int8 b0 = BCVT(lut, wr0 + k0, mx_scale(sr0[k0 >> 5]));                                 \
      const int8 b1 = BCVT(lut, wr1 + k0, mx_scale(sr1[k0 >> 5]));                                 \
      _Pragma("unroll") for (int t = 0; t < 4; ++t) {                                              \
        short8 a;                                                                                  \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                            \
          const int m = min(m0 + t * 8 + r, M - 1);                                                \
          a[r] = as_short(intel_sub_group_block_read_us((global const ushort *)(X + (long)m * ald + k0))); \
        }                                                                                          \
        acc[t][0] = MAD(a, b0, acc[t][0]);                                                         \
        acc[t][1] = MAD(a, b1, acc[t][1]);                                                         \
      }                                                                                            \
    }                                                                                              \
    TILE_STORE(Y, M, N, yld, out_mode, m0, n0, acc)                                                \
  }
Q4_GEMM_MX_TILE(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, mx_b_bf16)
Q4_GEMM_MX_TILE(f16, intel_sub_group_f16_f16_matrix_mad_k16, mx_b_f16)
#define Q4_GEMM_MX_TILE2(SFX, MAD, BCVT)                                                           \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))  \
  kernel void gemm_mx_tile2_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                  global void *Y, int M, int N, int K, int out_mode, int yld) {    \
    local float lut[256];                                                                          \
    mx_lut(lut);                                                                                   \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                            \
    const int m0 = get_group_id(1) * 64 + (sg / 4) * 32, n0 = get_group_id(0) * 128 + (sg % 4) * 32; \
    float8 acc[4][2];                                                                              \
    _Pragma("unroll") for (int t = 0; t < 4; ++t) acc[t][0] = acc[t][1] = (float8)(0.0f);        \
    const int na = min(n0 + lane, N - 1), nbb = min(n0 + 16 + lane, N - 1);                         \
    global const uchar *wr0 = W + (long)na * K, *wr1 = W + (long)nbb * K;                          \
    global const uchar *sr0 = S + (long)na * (K / 32), *sr1 = S + (long)nbb * (K / 32);            \
    for (int k0 = 0; k0 + 16 <= K; k0 += 16) {                                                     \
      const int8 b0 = BCVT(lut, wr0 + k0, mx_scale(sr0[k0 >> 5]));                                 \
      const int8 b1 = BCVT(lut, wr1 + k0, mx_scale(sr1[k0 >> 5]));                                 \
      short8 a[4];                                                                                 \
      TILE2_A(a, X, ald, M, K, k0, m0)                                                             \
      _Pragma("unroll") for (int t = 0; t < 4; ++t) {                                              \
        acc[t][0] = MAD(a[t], b0, acc[t][0]);                                                      \
        acc[t][1] = MAD(a[t], b1, acc[t][1]);                                                      \
      }                                                                                            \
    }                                                                                              \
    TILE_STORE(Y, M, N, yld, out_mode, m0, n0, acc)                                                \
  }
Q4_GEMM_MX_TILE2(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, mx_b_bf16)
Q4_GEMM_MX_TILE2(f16, intel_sub_group_f16_f16_matrix_mad_k16, mx_b_f16)

// gemm_w16_tile3 / gemm_mx_tile3: tile2's operands and arithmetic (bits) on a 32-row x 64-column sub-group tile, one A
// read feeding four B tiles (16 DPAS a 16-k step); a work-group 2 x 4 sub-groups, 64 rows x 256 columns (wide N).
#define TILE3_BODY(BLOAD, MAD)                                                                       \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                            \
    const int m0 = get_group_id(1) * 64 + (sg / 4) * 32, n0 = get_group_id(0) * 256 + (sg % 4) * 64; \
    float8 acc[4][4];                                                                              \
    _Pragma("unroll") for (int t = 0; t < 4; ++t)                                                  \
      _Pragma("unroll") for (int c = 0; c < 4; ++c) acc[t][c] = (float8)(0.0f);                   \
    for (int k0 = 0; k0 + 16 <= K; k0 += 16) {                                                     \
      int8 b[4];                                                                                   \
      BLOAD                                                                                        \
      short8 a[4];                                                                                 \
      TILE2_A(a, X, ald, M, K, k0, m0)                                                             \
      _Pragma("unroll") for (int t = 0; t < 4; ++t)                                                \
        _Pragma("unroll") for (int c = 0; c < 4; ++c) acc[t][c] = MAD(a[t], b[c], acc[t][c]);     \
    }                                                                                              \
    float8 lo[4][2], hi[4][2];                                                                     \
    _Pragma("unroll") for (int t = 0; t < 4; ++t) {                                                \
      lo[t][0] = acc[t][0]; lo[t][1] = acc[t][1]; hi[t][0] = acc[t][2]; hi[t][1] = acc[t][3];     \
    }                                                                                              \
    TILE_STORE(Y, M, N, yld, out_mode, m0, n0, lo)                                                 \
    TILE_STORE(Y, M, N, yld, out_mode, m0, n0 + 32, hi)
#define W16_B3                                                                                     \
      _Pragma("unroll") for (int c = 0; c < 4; ++c) {                                              \
        uint u[8];                                                                                 \
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K * 2, N, K * 2, (int2)(k0 / 2, n0 + 16 * c), u); \
        b[c] = (int8)(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);                             \
      }
#define Q4_GEMM_W16_TILE3(SFX, MAD)                                                                \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))  \
  kernel void gemm_w16_tile3_##SFX(global const ushort *X, int ald, global const ushort *W, global void *Y, \
                                   int M, int N, int K, int out_mode, int yld) {                   \
    TILE3_BODY(W16_B3, MAD)                                                                        \
  }
Q4_GEMM_W16_TILE3(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16)
Q4_GEMM_W16_TILE3(f16, intel_sub_group_f16_f16_matrix_mad_k16)
#define Q4_GEMM_MX_TILE3(SFX, MAD, BCVT)                                                           \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))  \
  kernel void gemm_mx_tile3_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                  global void *Y, int M, int N, int K, int out_mode, int yld) {    \
    local float lut[256];                                                                          \
    mx_lut(lut);                                                                                   \
    TILE3_BODY(                                                                                    \
      _Pragma("unroll") for (int c = 0; c < 4; ++c) {                                              \
        const int nc = min(n0 + 16 * c + lane, N - 1);                                             \
        b[c] = BCVT(lut, W + (long)nc * K + k0, mx_scale(S[(long)nc * (K / 32) + (k0 >> 5)]));     \
      }, MAD)                                                                                      \
  }
Q4_GEMM_MX_TILE3(bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, mx_b_bf16)
Q4_GEMM_MX_TILE3(f16, intel_sub_group_f16_f16_matrix_mad_k16, mx_b_f16)

// ---- gemm_w16_tf{MT}{NC} / gemm_mx_tf{MT}{NC}{w|t}: the tile GEMMs' arithmetic (tile2's bits) on a flat grid of
// sub-group tiles of MT 8-row A tiles x NC 16-column B tiles, for the prompt shapes tile2's fixed 64 x 128 work-group
// fits badly. Per output element exactly tile2's chain: k ascending in 16-k steps, one DPAS a step into the running
// total from zero (an element's DPAS result depends only on its row and column, so the tile shape never moves a bit).
//  - flat grid: sub-group t of the launch takes tile (t / ntn, t % ntn) of ceil(M / 8MT) x ceil(N / 16NC), the
//    tiles past the end exit (no barriers here). Small tiles give an occupancy-starved shape (the HC pre-mix: M 256,
//    N 324, K 10240 is 12 tile2 work-groups, 96 sub-groups on a 1,024-thread card) up to 7x the threads, and N 324
//    wastes 12 columns at NC 1 instead of 60;
//  - MT 8 (64 rows x 32 columns): an MXFP8 B tile decoded once for 8 DPAS, not 4 (tile2's decode is ALU-bound);
//  - mx WT t: the weights by one transposed 2D read a column block and 32-k block (each lane its column's 32 bytes,
//    the bytes tile2's vload16 pair hands it), the scale once a block, then the two 16-k steps in order; w: tile2's
//    per-lane vload16;
//  - flags bit 0: the outputs by 2D block writes (8 rows x 16 columns a message, clipped at M and N), the values
//    TILE_STORE writes; the dispatch checks Y's alignment and pitch; bit 1: 2D cache prefetches ahead (TF_PF_*);
//  - grid y > 1 (split-K, Q4_SPLITK, a different sum order: CPU-gated): slice z of y takes k [z kz, (z+1) kz), kz a
//    multiple of 32, and writes its f32 total to plane z of Y ([y][M][yld]); tile_ksum adds the planes in z order.
#define TF_A(MT, a, k0)                                                                             \
  {                                                                                                 \
    ushort au[8 * (MT)];                                                                            \
    if ((MT) == 1) intel_sub_group_2d_block_read_16b_8r16x1c((global void *)X, K * 2, M, ald * 2, (int2)(k0, m0), au); \
    else if ((MT) == 2) intel_sub_group_2d_block_read_16b_16r16x1c((global void *)X, K * 2, M, ald * 2, (int2)(k0, m0), au); \
    else _Pragma("unroll") for (int sl = 0; sl < (MT) / 4; ++sl)                                    \
      intel_sub_group_2d_block_read_16b_32r16x1c((global void *)X, K * 2, M, ald * 2, (int2)(k0, m0 + 32 * sl), au + 32 * sl); \
    _Pragma("unroll") for (int t = 0; t < (MT); ++t)                                                \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) a[t][r] = as_short(au[t * 8 + r]);              \
  }
#define TF_HEAD(MT, NC)                                                                             \
  const int lane = get_sub_group_local_id();                                                        \
  const int ntn = (N + 16 * (NC) - 1) / (16 * (NC)), ntm = (M + 8 * (MT) - 1) / (8 * (MT));         \
  const int tt = get_group_id(0) * 8 + get_sub_group_id();                                          \
  if (tt >= ntn * ntm) return;                                                                      \
  const int n0 = (tt % ntn) * 16 * (NC), m0 = (tt / ntn) * 8 * (MT);                                \
  const int nz = get_num_groups(1), z = get_group_id(1);                                            \
  const int kz = nz > 1 ? ((K / 32 + nz - 1) / nz) * 32 : K;                                        \
  const int ka = z * kz, kb = min(K, ka + kz);                                                      \
  if (nz > 1) Y = (global void *)((global float *)Y + (long)z * M * yld);                           \
  float8 acc[MT][NC];                                                                               \
  _Pragma("unroll") for (int t = 0; t < (MT); ++t)                                                  \
    _Pragma("unroll") for (int c = 0; c < (NC); ++c) acc[t][c] = (float8)(0.0f);
#define TF_MATH(MT, NC, MAD, a, b)                                                                  \
  _Pragma("unroll") for (int t = 0; t < (MT); ++t)                                                  \
    _Pragma("unroll") for (int c = 0; c < (NC); ++c) acc[t][c] = MAD(a[t], b[c], acc[t][c]);
// the stores: TILE_STORE's values, element by element or (flags bit 0) as 2D block writes
#define TF_STORE(MT, NC)                                                                            \
  if (flags & 1) {                                                                                  \
    _Pragma("unroll") for (int t = 0; t < (MT); ++t)                                                \
      _Pragma("unroll") for (int c = 0; c < (NC); ++c) {                                            \
        const int2 at = (int2)(n0 + c * 16, m0 + t * 8);                                            \
        if (at.x >= N || at.y >= M) continue;                                                       \
        const float8 s = acc[t][c];                                                                 \
        if (out_mode == 0) {                                                                        \
          uint8 h = as_uint8(s);                                                                    \
          intel_sub_group_2d_block_write_32b_8r16x1c(Y, N * 4, M, yld * 4, at, (private uint *)&h); \
        } else if (out_mode == 1) {                                                                 \
          ushort8 h = (ushort8)(f2bf(s[0]), f2bf(s[1]), f2bf(s[2]), f2bf(s[3]), f2bf(s[4]), f2bf(s[5]), f2bf(s[6]), f2bf(s[7])); \
          intel_sub_group_2d_block_write_16b_8r16x1c(Y, N * 2, M, yld * 2, at, (private ushort *)&h); \
        } else if (out_mode == 2) {                                                                 \
          ushort8 h = as_ushort8(convert_half8_rte(s));                                             \
          intel_sub_group_2d_block_write_16b_8r16x1c(Y, N * 2, M, yld * 2, at, (private ushort *)&h); \
        } else {                                                                                    \
          uint8 h;                                                                                  \
          _Pragma("unroll") for (int r = 0; r < 8; ++r) h[r] = (uint)f2bf(s[r]) << 16;              \
          intel_sub_group_2d_block_write_32b_8r16x1c(Y, N * 4, M, yld * 4, at, (private uint *)&h); \
        }                                                                                           \
      }                                                                                             \
  } else                                                                                            \
    _Pragma("unroll") for (int t = 0; t < (MT); ++t)                                                \
      _Pragma("unroll") for (int c = 0; c < (NC); ++c)                                              \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                             \
          const int m = m0 + t * 8 + r, n = n0 + c * 16 + lane;                                     \
          if (m >= M || n >= N) continue;                                                           \
          const float s = acc[t][c][r];                                                             \
          const long at = (long)m * yld + n;                                                        \
          if (out_mode == 0) ((global float *)Y)[at] = s;                                           \
          else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);                               \
          else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);                     \
          else ((global float *)Y)[at] = rbf(s);                                                    \
        }
// flags bit 1 (the dispatch sets it for occupancy-starved shapes): the operands pd = flags >> 8 16-k steps ahead into the
// cache by 2D prefetches, a 32-k slab of A and of 16-bit B, a 64-k slab of MXFP8 B a message: at 96 threads a card (the
// pre-mix's tile2 grid) a thread's loads wait out their whole latency every step (640 steps, ~550 clocks each), and
// neither smaller tiles (as many steps a thread) nor its few neighbours hide it. No register or arithmetic change.
#define TF_PF_A(MT, kp)                                                                             \
  if ((MT) == 1) intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void *)X, K * 2, M, ald * 2, (int2)(kp, m0)); \
  else if ((MT) == 2) intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void *)X, K * 2, M, ald * 2, (int2)(kp, m0)); \
  else _Pragma("unroll") for (int sl = 0; sl < (MT) / 4; ++sl)                                      \
    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void *)X, K * 2, M, ald * 2, (int2)(kp, m0 + 32 * sl));
#define TF_PF_W16(NC, kp)                                                                           \
  _Pragma("unroll") for (int c = 0; c < (NC); ++c)                                                  \
    intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void *)W, K * 2, N, K * 2, (int2)(kp, n0 + 16 * c));
#define TF_PF_W8(NC, kp)                                                                            \
  _Pragma("unroll") for (int c = 0; c < (NC); ++c)                                                  \
    intel_sub_group_2d_block_prefetch_8b_16r32x2c((global void *)W, K, N, K, (int2)(kp, n0 + 16 * c));
#define Q4_GEMM_W16_TF(MT, NC, SFX, MAD)                                                            \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))   \
  kernel void gemm_w16_tf##MT##NC##_##SFX(global const ushort *X, int ald, global const ushort *W, global void *Y, \
                                         int M, int N, int K, int out_mode, int yld, int flags) {   \
    TF_HEAD(MT, NC)                                                                                 \
    for (int k0 = ka; k0 < kb; k0 += 16) {                                                          \
      if ((flags & 2) && (k0 & 31) == 0) {                                                          \
        const int kp = k0 + 16 * (flags >> 8);                                                      \
        TF_PF_A(MT, kp)                                                                             \
        TF_PF_W16(NC, kp)                                                                           \
      }                                                                                             \
      int8 b[NC];                                                                                   \
      _Pragma("unroll") for (int c = 0; c < (NC); ++c) {                                            \
        uint u[8];                                                                                  \
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K * 2, N, K * 2, (int2)(k0 / 2, n0 + 16 * c), u); \
        b[c] = (int8)(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);                              \
      }                                                                                             \
      short8 a[MT];                                                                                 \
      TF_A(MT, a, k0)                                                                               \
      TF_MATH(MT, NC, MAD, a, b)                                                                    \
    }                                                                                               \
    TF_STORE(MT, NC)                                                                                \
  }
// mx_bv_*: mx_b_*'s expression on bytes already in registers (the same values, the same operations)
static inline int8 mx_bv_bf16(uchar16 w, float sc) {
  const float16 f = mx16(0, w, 1.0f) * sc;
  ushort16 u;
  u.s0 = f2bf(f.s0); u.s1 = f2bf(f.s1); u.s2 = f2bf(f.s2); u.s3 = f2bf(f.s3);
  u.s4 = f2bf(f.s4); u.s5 = f2bf(f.s5); u.s6 = f2bf(f.s6); u.s7 = f2bf(f.s7);
  u.s8 = f2bf(f.s8); u.s9 = f2bf(f.s9); u.sa = f2bf(f.sa); u.sb = f2bf(f.sb);
  u.sc = f2bf(f.sc); u.sd = f2bf(f.sd); u.se = f2bf(f.se); u.sf = f2bf(f.sf);
  return as_int8(u);
}
static inline int8 mx_bv_f16(uchar16 w, float sc) { return as_int8(convert_half16_rte(mx16(0, w, 1.0f) * sc)); }
// WT w: a lane's 16 bytes a step by one 16-byte load (tile2: vload16 of bytes); t: one transposed 2D read a 32-k block
#define Q4_GEMM_MX_TFW(MT, NC, SFX, MAD, BV)                                                        \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))   \
  kernel void gemm_mx_tf##MT##NC##w_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                               global void *Y, int M, int N, int K, int out_mode, int yld, int flags) { \
    TF_HEAD(MT, NC)                                                                                 \
    global const uchar *wr[NC], *sr[NC];                                                            \
    _Pragma("unroll") for (int c = 0; c < (NC); ++c) {                                              \
      const int nc = min(n0 + 16 * c + lane, N - 1);                                                \
      wr[c] = W + (long)nc * K;                                                                     \
      sr[c] = S + (long)nc * (K / 32);                                                              \
    }                                                                                               \
    for (int k0 = ka; k0 < kb; k0 += 16) {                                                          \
      if (flags & 2) {                                                                              \
        const int kp = k0 + 16 * (flags >> 8);                                                      \
        if ((k0 & 31) == 0) TF_PF_A(MT, kp)                                                         \
        if ((k0 & 63) == 0) TF_PF_W8(NC, kp)                                                        \
      }                                                                                             \
      uint4 wq[NC];                                                                                 \
      uchar se[NC];                                                                                 \
      _Pragma("unroll") for (int c = 0; c < (NC); ++c) {                                            \
        wq[c] = vload4(0, (global const uint *)(wr[c] + k0));                                       \
        se[c] = sr[c][k0 >> 5];                                                                     \
      }                                                                                             \
      int8 b[NC];                                                                                   \
      _Pragma("unroll") for (int c = 0; c < (NC); ++c) b[c] = BV(as_uchar16(wq[c]), mx_scale(se[c])); \
      short8 a[MT];                                                                                 \
      TF_A(MT, a, k0)                                                                               \
      TF_MATH(MT, NC, MAD, a, b)                                                                    \
    }                                                                                               \
    TF_STORE(MT, NC)                                                                                \
  }
#define Q4_GEMM_MX_TFT(MT, NC, SFX, MAD, BV)                                                        \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))   \
  kernel void gemm_mx_tf##MT##NC##t_##SFX(global const ushort *X, int ald, global const uchar *W, global const uchar *S, \
                                               global void *Y, int M, int N, int K, int out_mode, int yld, int flags) { \
    TF_HEAD(MT, NC)                                                                                 \
    global const uchar *sr[NC];                                                                     \
    _Pragma("unroll") for (int c = 0; c < (NC); ++c) sr[c] = S + (long)min(n0 + 16 * c + lane, N - 1) * (K / 32); \
    for (int k0 = ka; k0 < kb; k0 += 32) {                                                          \
      if (flags & 2) {                                                                              \
        const int kp = k0 + 16 * (flags >> 8);                                                      \
        TF_PF_A(MT, kp)                                                                             \
        if ((k0 & 63) == 0) TF_PF_W8(NC, kp)                                                        \
      }                                                                                             \
      uint8 wv[NC];                                                                                 \
      uchar se[NC];                                                                                 \
      _Pragma("unroll") for (int c = 0; c < (NC); ++c) {                                            \
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K, N, K, (int2)(k0 / 4, n0 + 16 * c), (private uint *)&wv[c]); \
        se[c] = sr[c][k0 >> 5];                                                                     \
      }                                                                                             \
      _Pragma("unroll") for (int h = 0; h < 2; ++h) {                                               \
        uint4 wq[NC];                                                                               \
        _Pragma("unroll") for (int c = 0; c < (NC); ++c) wq[c] = h ? wv[c].hi : wv[c].lo;           \
        int8 b[NC];                                                                                 \
        _Pragma("unroll") for (int c = 0; c < (NC); ++c) b[c] = BV(as_uchar16(wq[c]), mx_scale(se[c])); \
        short8 a[MT];                                                                               \
        TF_A(MT, a, k0 + 16 * h)                                                                    \
        TF_MATH(MT, NC, MAD, a, b)                                                                  \
      }                                                                                             \
    }                                                                                               \
    TF_STORE(MT, NC)                                                                                \
  }
#define Q4_TF_ALL(MT, NC)                                                                           \
  Q4_GEMM_W16_TF(MT, NC, bf16, intel_sub_group_bf16_bf16_matrix_mad_k16)                            \
  Q4_GEMM_W16_TF(MT, NC, f16, intel_sub_group_f16_f16_matrix_mad_k16)                               \
  Q4_GEMM_MX_TFW(MT, NC, bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, mx_bv_bf16)                \
  Q4_GEMM_MX_TFW(MT, NC, f16, intel_sub_group_f16_f16_matrix_mad_k16, mx_bv_f16)                    \
  Q4_GEMM_MX_TFT(MT, NC, bf16, intel_sub_group_bf16_bf16_matrix_mad_k16, mx_bv_bf16)                \
  Q4_GEMM_MX_TFT(MT, NC, f16, intel_sub_group_f16_f16_matrix_mad_k16, mx_bv_f16)
// the configs the dispatch names (qwen4exp_dev.zig TF_CFGS, same order)
Q4_TF_ALL(1, 1)
Q4_TF_ALL(2, 1)
Q4_TF_ALL(2, 2)
Q4_TF_ALL(4, 1)
Q4_TF_ALL(4, 2)
Q4_TF_ALL(8, 2)

// ---- gemm_w16_tq{MT}{NC}{p|n}_* (Q4_TQ_SMALL / Q4_TQ_BIG, off): gemm_w16_tf's per-element chain (tile2's bits: k
// ascending in 16-k steps, one DPAS a step into the running total from zero) with the launch's shape left free:
//  - no fixed work-group: a group is get_num_sub_groups() sub-groups (the dispatch picks 1..8), so a small grid spreads
//    over the 32 Xe cores (the pre-mix's 88 tf42 sub-groups fill 11 groups: 11 cores of 32);
//  - flags bits 4-7 WM: a group takes WM M tiles x (sub-groups / WM) N tiles (tile2's 64 x 128 is WM 2 at 42), the
//    A and B tiles its sub-groups share read once into the core's L1; WM 0: tf's flat order. Bit 2: the groups (or
//    the flat tiles) walk M first, so each column block of B (the weights) serves every M tile while it is cached;
//  - p: the next 16-k step's A and B read into a second register set before this step's DPAS (the two sets in turn),
//    so a thread's own math covers its load latency; n: tf's loop (one set, loads then DPAS).
//  Flags bits 0, 1, 8+ as tf (2D stores, prefetches). No split-K. Reads past K (the p form's last look-ahead) are
//  outside the 2D surface: they return zero and are never used.
#define TQ_HEAD(MT, NC)                                                                             \
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), nsg = get_num_sub_groups();   \
  const int ntn = (N + 16 * (NC) - 1) / (16 * (NC)), ntm = (M + 8 * (MT) - 1) / (8 * (MT));         \
  const int wm = (flags >> 4) & 15, gi = get_group_id(0), mfirst = flags & 4;                       \
  int tm, tn;                                                                                       \
  if (wm == 0) {                                                                                    \
    const int tt = gi * nsg + sg;                                                                   \
    tm = mfirst ? tt % ntm : tt / ntn;                                                              \
    tn = mfirst ? tt / ntm : tt % ntn;                                                              \
  } else {                                                                                          \
    const int wn = nsg / wm, gm = (ntm + wm - 1) / wm, gn = (ntn + wn - 1) / wn;                    \
    tm = (mfirst ? gi % gm : gi / gn) * wm + sg % wm;                                               \
    tn = (mfirst ? gi / gm : gi % gn) * wn + sg / wm;                                               \
  }                                                                                                 \
  if (tm >= ntm || tn >= ntn) return;                                                               \
  const int n0 = tn * 16 * (NC), m0 = tm * 8 * (MT);                                                \
  float8 acc[MT][NC];                                                                               \
  _Pragma("unroll") for (int t = 0; t < (MT); ++t)                                                  \
    _Pragma("unroll") for (int c = 0; c < (NC); ++c) acc[t][c] = (float8)(0.0f);
// a 16-k step's B tiles: tf's transposed 32-bit reads (16 columns x 16 k of W [N][K], the k pairs a lane holds)
#define TQ_B(NC, b, k0)                                                                             \
  _Pragma("unroll") for (int c = 0; c < (NC); ++c) {                                                \
    uint u[8];                                                                                      \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K * 2, N, K * 2, (int2)((k0) / 2, n0 + 16 * c), u); \
    b[c] = (int8)(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);                                  \
  }
#define TQ_PF(MT, NC, k0)                                                                           \
  if (flags & 2) {                                                                                  \
    const int kp = (k0) + 16 * (flags >> 8);                                                        \
    TF_PF_A(MT, kp)                                                                                 \
    TF_PF_W16(NC, kp)                                                                               \
  }
#define TQ_LOOP_n(MT, NC, MAD)                                                                      \
  for (int k0 = 0; k0 < K; k0 += 16) {                                                              \
    if ((k0 & 31) == 0) TQ_PF(MT, NC, k0)                                                           \
    int8 b[NC];                                                                                     \
    TQ_B(NC, b, k0)                                                                                 \
    short8 a[MT];                                                                                   \
    TF_A(MT, a, k0)                                                                                 \
    TF_MATH(MT, NC, MAD, a, b)                                                                      \
  }
// the A sets carried as TF_A's raw 2D-read arrays, the short8 tiles formed at use (a loop-carried short8 set cost 32
// register moves an iteration, each waiting on its load)
#define TQ_AREAD(MT, au, k0)                                                                        \
  if ((MT) == 1) intel_sub_group_2d_block_read_16b_8r16x1c((global void *)X, K * 2, M, ald * 2, (int2)((k0), m0), au); \
  else if ((MT) == 2) intel_sub_group_2d_block_read_16b_16r16x1c((global void *)X, K * 2, M, ald * 2, (int2)((k0), m0), au); \
  else _Pragma("unroll") for (int sl = 0; sl < (MT) / 4; ++sl)                                      \
    intel_sub_group_2d_block_read_16b_32r16x1c((global void *)X, K * 2, M, ald * 2, (int2)((k0), m0 + 32 * sl), au + 32 * sl);
#define TQ_MATH_AU(MT, NC, MAD, au, b)                                                              \
  {                                                                                                 \
    short8 a[MT];                                                                                   \
    _Pragma("unroll") for (int t = 0; t < (MT); ++t)                                                \
      _Pragma("unroll") for (int r = 0; r < 8; ++r) a[t][r] = as_short(au[t * 8 + r]);              \
    TF_MATH(MT, NC, MAD, a, b)                                                                      \
  }
#define TQ_LOOP_p(MT, NC, MAD)                                                                      \
  ushort au0[8 * (MT)], au1[8 * (MT)];                                                              \
  int8 b0[NC], b1[NC];                                                                              \
  TQ_B(NC, b0, 0)                                                                                   \
  TQ_AREAD(MT, au0, 0)                                                                              \
  for (int k0 = 0; k0 < K; k0 += 32) {                                                              \
    TQ_PF(MT, NC, k0)                                                                               \
    TQ_B(NC, b1, k0 + 16)                                                                           \
    TQ_AREAD(MT, au1, k0 + 16)                                                                      \
    TQ_MATH_AU(MT, NC, MAD, au0, b0)                                                                \
    if (k0 + 16 >= K) break;                                                                        \
    TQ_B(NC, b0, k0 + 32)                                                                           \
    TQ_AREAD(MT, au0, k0 + 32)                                                                      \
    TQ_MATH_AU(MT, NC, MAD, au1, b1)                                                                \
  }
#define Q4_GEMM_W16_TQ(MT, NC, P, SFX, MAD)                                                         \
  __attribute__((intel_reqd_sub_group_size(16)))                                                    \
  kernel void gemm_w16_tq##MT##NC##P##_##SFX(global const ushort *X, int ald, global const ushort *W, global void *Y, \
                                            int M, int N, int K, int out_mode, int yld, int flags) { \
    TQ_HEAD(MT, NC)                                                                                 \
    TQ_LOOP_##P(MT, NC, MAD)                                                                        \
    TF_STORE(MT, NC)                                                                                \
  }
#define Q4_TQ_ALL(MT, NC, P)                                                                        \
  Q4_GEMM_W16_TQ(MT, NC, P, bf16, intel_sub_group_bf16_bf16_matrix_mad_k16)                         \
  Q4_GEMM_W16_TQ(MT, NC, P, f16, intel_sub_group_f16_f16_matrix_mad_k16)
// the configs the dispatch names (qwen4exp_dev.zig TQ_CFGS, same order)
Q4_TQ_ALL(2, 1, p)
Q4_TQ_ALL(4, 1, p)
Q4_TQ_ALL(4, 2, p)
Q4_TQ_ALL(4, 2, n)
Q4_TQ_ALL(8, 2, n)
Q4_TQ_ALL(4, 4, n)

// gemm_w16_hcupf (Q4_HC_UPF, off): a prompt chunk's HC up GEMM (G = ACT . W_up^T, [M][4 x 2560] f32) with hc_mix_dense
// as its epilogue. A sub-group takes 32 rows x one 16-column block d0 of the 2560 in all four streams (B tiles at
// s x 2560 + d0); each G element's chain is tf42's (16-k steps ascending, one DPAS a step from zero: the f32 the tile
// GEMM stores), then hc_mix_dense's expressions on those values, streams in order: mixed's bits without G's round
// trip through memory (10.5 MB written and read a 256-row readout) or the second launch. The sub-groups of a group
// walk M (the B tiles they share read once into L1).
KERNEL(128) void gemm_w16_hcupf(global const ushort *X, int ald, global const ushort *W, global const ushort *NORMED,
                                global ushort *MIXED, int M, int K) {
  const int lane = get_sub_group_local_id(), N = Q4_HC_S * Q4_HC_D;
  const int ntm = (M + 31) / 32, tt = get_group_id(0) * 8 + get_sub_group_id();
  if (tt >= ntm * (Q4_HC_D / 16)) return;
  const int m0 = (tt % ntm) * 32, d0 = (tt / ntm) * 16;
  float8 acc[4][Q4_HC_S];
  _Pragma("unroll") for (int t = 0; t < 4; ++t)
    _Pragma("unroll") for (int s = 0; s < Q4_HC_S; ++s) acc[t][s] = (float8)(0.0f);
  for (int k0 = 0; k0 < K; k0 += 16) {
    int8 b[Q4_HC_S];
    _Pragma("unroll") for (int s = 0; s < Q4_HC_S; ++s) {
      uint u[8];
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, K * 2, N, K * 2, (int2)(k0 / 2, s * Q4_HC_D + d0), u);
      b[s] = (int8)(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
    }
    short8 a[4];
    TF_A(4, a, k0)
    _Pragma("unroll") for (int t = 0; t < 4; ++t)
      _Pragma("unroll") for (int s = 0; s < Q4_HC_S; ++s) acc[t][s] = intel_sub_group_bf16_bf16_matrix_mad_k16(a[t], b[s], acc[t][s]);
  }
  const int d = d0 + lane;
  _Pragma("unroll") for (int t = 0; t < 4; ++t)
    _Pragma("unroll") for (int r = 0; r < 8; ++r) {
      const int m = m0 + t * 8 + r;
      if (m >= M) continue;
      // hc_mix_dense's statements on G[m][s x 2560 + d] = acc[t][s][r]
      float total = 0.0f;
      _Pragma("unroll") for (int s = 0; s < Q4_HC_S; ++s) {
        const float gated = rbf(sigmoid_f(rbf(acc[t][s][r])));
        const float nv = bf2f(NORMED[((long)m * Q4_HC_S + s) * Q4_HC_D + d]);
        total += rbf(gated * nv);
      }
      MIXED[(long)m * Q4_HC_D + d] = f2bf(rbf(total / (float)Q4_HC_S));
    }
}

// tile_ksum: split-K's planes P [nz][M][N] (f32) added in z order from plane 0, then TILE_STORE's out_mode into Y.
KERNEL(256) void tile_ksum(global const float *P, int nz, global void *Y, int M, int N, int out_mode, int yld) {
  const int i = get_global_id(0);
  if (i >= M * N) return;
  float s = P[i];
  for (int q = 1; q < nz; ++q) s += P[(long)q * M * N + i];
  const int m = i / N, n = i - m * N;
  const long at = (long)m * yld + n;
  if (out_mode == 0) ((global float *)Y)[at] = s;
  else if (out_mode == 1) ((global ushort *)Y)[at] = f2bf(s);
  else if (out_mode == 2) ((global half *)Y)[at] = convert_half_rte(s);
  else ((global float *)Y)[at] = rbf(s);
}

// mx_unpack_*: an MXFP8 plane decoded once into 16-bit weights [N][K] by mx_b_* itself (the B operand every MXFP8 tile
// GEMM builds for each of its 16-k steps), so a 16-bit tile GEMM over it forms the MXFP8 tile's products in the same
// order (Q4_MX_PREDEC: the decode once a chunk instead of once a 32-row tile). One work-item a 16-k group.
#define Q4_MX_UNPACK(SFX, BCVT)                                                                     \
  KERNEL(256) void mx_unpack_##SFX(global const uchar *W, global const uchar *S, global ushort *OUT, int N, int K) { \
    local float lut[1];                                                                             \
    const int i = get_global_id(0), g = K / 16;                                                     \
    if (i >= N * g) return;                                                                         \
    const int n = i / g, k0 = (i - n * g) * 16;                                                     \
    const int8 b = BCVT(lut, W + (long)n * K + k0, mx_scale(S[(long)n * (K / 32) + (k0 >> 5)]));    \
    vstore8(as_uint8(b), 0, (global uint *)(OUT + (long)n * K + k0));                               \
  }
Q4_MX_UNPACK(bf16, mx_b_bf16)
Q4_MX_UNPACK(f16, mx_b_f16)

// ---- the prompt-chunk exchange as reduce-scatter + all-gather (half the bytes of the 3-way push, the same sums):
// ar_rs_push3: quarter Q[t] of this rank's partial into its slot on peer t (each peer sums its own quarter);
// ar_sum4q: this rank's quarter, ((p0 + p1) + p2) + p3 in rank order, rounded once to bf16 (ar_sum4r's sum);
// ar_ag_push3: that quarter into the same place of the three peers' outputs. Each push ends with a read-back of the
// last element it wrote to each peer (ar_fence3's ordering).
KERNEL(256) void ar_rs_push3(global const float *SRC, global float *D0, global float *D1, global float *D2,
                             int q0, int q1, int q2, int nq) {
  const int i = get_global_id(0);
  if (i >= 3 * nq) return;
  const int t = i / nq, j = i % nq;
  const int q = t == 0 ? q0 : (t == 1 ? q1 : q2);
  global float *D = t == 0 ? D0 : (t == 1 ? D1 : D2);
  D[(long)q * nq + j] = SRC[(long)q * nq + j];
}
KERNEL(256) void ar_sum4q(global const float *P0, global const float *P1, global const float *P2, global const float *P3,
                          global float *OUT, int q, int nq) {
  const int i = get_global_id(0);
  if (i >= nq) return;
  const long at = (long)q * nq + i;
  OUT[at] = rbf(((P0[at] + P1[at]) + P2[at]) + P3[at]);
}
KERNEL(256) void ar_ag_push3(global const float *OUT, global float *D0, global float *D1, global float *D2, int q, int nq) {
  const int i = get_global_id(0);
  if (i >= nq) return;
  const long at = (long)q * nq + i;
  const float v = OUT[at];
  D0[at] = v;
  D1[at] = v;
  D2[at] = v;
}
// ar_ag_push3_bf: the all-gather of ar_sum4q's quarter as bf16 bits (its values are rounded to bf16 already, so the
// upper half of each float is the whole value): half the bytes; ar_expand_bf widens the other quarters back in place.
// (8 values a work-item in one 16-byte store: 2-byte peer stores ran 8.6x slower than the f32 push)
KERNEL(256) void ar_ag_push3_bf(global const float *OUT, global ushort *D0, global ushort *D1, global ushort *D2, int q, int nq) {
  const int i = get_global_id(0) * 8;
  if (i >= nq) return;
  const long at = (long)q * nq + i;
  const uint8 u = as_uint8(vload8(0, OUT + at));
  const uint4 v = (uint4)((u.s0 >> 16) | (u.s1 & 0xffff0000u), (u.s2 >> 16) | (u.s3 & 0xffff0000u),
                          (u.s4 >> 16) | (u.s5 & 0xffff0000u), (u.s6 >> 16) | (u.s7 & 0xffff0000u));
  vstore4(v, 0, (global uint *)(D0 + at));
  vstore4(v, 0, (global uint *)(D1 + at));
  vstore4(v, 0, (global uint *)(D2 + at));
}
KERNEL(256) void ar_expand_bf(global const ushort *B, global float *OUT, int q, int nq) {
  const int i = get_global_id(0);
  if (i >= 4 * nq || i / nq == q) return;
  OUT[i] = as_float((uint)B[i] << 16);
}
// ag_push3_u4: card q's quarter of a plane (nq4 16-byte units) into the same place on the other three cards.
KERNEL(256) void ag_push3_u4(global const uint4 *SRC, global uint4 *D0, global uint4 *D1, global uint4 *D2, int q, int nq4) {
  const int i = get_global_id(0);
  if (i >= nq4) return;
  const long at = (long)q * nq4 + i;
  const uint4 v = SRC[at];
  D0[at] = v;
  D1[at] = v;
  D2[at] = v;
}
// ---- the reduce-scatter's push in other shapes (qwen4exp_tp4.zig rs_push / rs_w):
// ar_rs_push3_u4: ar_rs_push3's bytes as 16-byte stores, each work-item writing its 4 floats of all three peers'
// quarters (ar_rs_push3 writes 4-byte stores, its grid blocked by peer: with every card's peers in rank order, cards
// 1-3 all push into card 0 first). The same bytes in the same places (Q4_RS_PUSH=u4).
KERNEL(256) void ar_rs_push3_u4(global const uint4 *SRC, global uint4 *D0, global uint4 *D1, global uint4 *D2,
                                int q0, int q1, int q2, int nq4) {
  const int i = get_global_id(0);
  if (i >= nq4) return;
  const long a0 = (long)q0 * nq4 + i, a1 = (long)q1 * nq4 + i, a2 = (long)q2 * nq4 + i;
  const uint4 v0 = SRC[a0], v1 = SRC[a1], v2 = SRC[a2];
  D0[a0] = v0;
  D1[a1] = v1;
  D2[a2] = v2;
}
// ar_rs_push3_bf (Q4_RS_W=16, a rounding change): the peers' quarters as bf16 (each partial rounded to nearest even
// once: half the bytes), 8 values a work-item in one 16-byte store a peer, the peers interleaved; the owner's own
// quarter stays f32 in its slot. ar_sum4q_bf: ar_sum4q's rank-order sum over the three bf16 terms and the f32 own.
static inline uint4 bf8(const float8 x) {
  return (uint4)((uint)f2bf(x.s0) | ((uint)f2bf(x.s1) << 16), (uint)f2bf(x.s2) | ((uint)f2bf(x.s3) << 16),
                 (uint)f2bf(x.s4) | ((uint)f2bf(x.s5) << 16), (uint)f2bf(x.s6) | ((uint)f2bf(x.s7) << 16));
}
KERNEL(256) void ar_rs_push3_bf(global const float *SRC, global ushort *D0, global ushort *D1, global ushort *D2,
                                int q0, int q1, int q2, int nq) {
  const int i = get_global_id(0) * 8;
  if (i >= nq) return;
  const long a0 = (long)q0 * nq + i, a1 = (long)q1 * nq + i, a2 = (long)q2 * nq + i;
  const uint4 v0 = bf8(vload8(0, SRC + a0)), v1 = bf8(vload8(0, SRC + a1)), v2 = bf8(vload8(0, SRC + a2));
  *(global uint4 *)(D0 + a0) = v0;
  *(global uint4 *)(D1 + a1) = v1;
  *(global uint4 *)(D2 + a2) = v2;
}
static inline float rs_term_bf(global const void *P, int k, int q, long at) {
  return k == q ? ((global const float *)P)[at] : bf2f(((global const ushort *)P)[at]);
}
KERNEL(256) void ar_sum4q_bf(global const void *P0, global const void *P1, global const void *P2, global const void *P3,
                             global float *OUT, int q, int nq) {
  const int i = get_global_id(0);
  if (i >= nq) return;
  const long at = (long)q * nq + i;
  OUT[at] = rbf(((rs_term_bf(P0, 0, q, at) + rs_term_bf(P1, 1, q, at)) + rs_term_bf(P2, 2, q, at)) + rs_term_bf(P3, 3, q, at));
}
// ar_rs_push3_f24 (Q4_RS_W=24, a rounding change): the peers' quarters as each float's top 24 bits (sign, exponent,
// 15 mantissa bits; rounded to nearest even: 3/4 of the bytes, 2^-16 relative), 16 values a work-item in three
// 16-byte stores a peer (4 values in 3 words: a | b << 24, b >> 8 | c << 16, c >> 16 | d << 8). Quarter q of a slot
// starts at byte 3 q nq. ar_sum4q_f24: 4 values a work-item, the own term f32, ar_sum4q's order.
static inline uint f24(float x) {
  const uint u = as_uint(x);
  return (u + 0x7fu + ((u >> 8) & 1u)) >> 8;
}
static inline uint3 f24x4(const float4 x) {
  const uint a = f24(x.s0), b = f24(x.s1), c = f24(x.s2), d = f24(x.s3);
  return (uint3)(a | (b << 24), (b >> 8) | (c << 16), (c >> 16) | (d << 8));
}
static inline float4 unf24x4(const uint3 w) {
  return as_float4((uint4)(w.s0 << 8, ((w.s0 >> 24) | (w.s1 << 8)) << 8, ((w.s1 >> 16) | (w.s2 << 16)) << 8, w.s2 & 0xffffff00u));
}
static inline void rs_f24_one(global const float *SRC, global uint4 *D, long at) { // at: a multiple of 16
  const float16 x = vload16(0, SRC + at);
  const uint3 w0 = f24x4(x.s0123), w1 = f24x4(x.s4567), w2 = f24x4(x.s89ab), w3 = f24x4(x.scdef);
  global uint4 *o = D + at / 16 * 3;
  o[0] = (uint4)(w0, w1.s0);
  o[1] = (uint4)(w1.s12, w2.s01);
  o[2] = (uint4)(w2.s2, w3);
}
KERNEL(256) void ar_rs_push3_f24(global const float *SRC, global uint4 *D0, global uint4 *D1, global uint4 *D2,
                                 int q0, int q1, int q2, int nq) {
  const int i = get_global_id(0) * 16;
  if (i >= nq) return;
  rs_f24_one(SRC, D0, (long)q0 * nq + i);
  rs_f24_one(SRC, D1, (long)q1 * nq + i);
  rs_f24_one(SRC, D2, (long)q2 * nq + i);
}
static inline float4 rs_term_f24(global const void *P, int k, int q, long at) { // at: a multiple of 4
  return k == q ? vload4(0, (global const float *)P + at) : unf24x4(vload3(0, (global const uint *)P + at / 4 * 3));
}
KERNEL(256) void ar_sum4q_f24(global const void *P0, global const void *P1, global const void *P2, global const void *P3,
                              global float *OUT, int q, int nq) {
  const int i = get_global_id(0) * 4;
  if (i >= nq) return;
  const long at = (long)q * nq + i;
  const float4 s = ((rs_term_f24(P0, 0, q, at) + rs_term_f24(P1, 1, q, at)) + rs_term_f24(P2, 2, q, at)) + rs_term_f24(P3, 3, q, at);
  vstore4((float4)(rbf(s.s0), rbf(s.s1), rbf(s.s2), rbf(s.s3)), 0, OUT + at);
}
KERNEL(16) void ar_fence_q(global const volatile float *D0, global const volatile float *D1, global const volatile float *D2,
                           int a0, int a1, int a2, global float *SINK) {
  if (get_global_id(0) == 0) SINK[0] = D0[a0] + D1[a1] + D2[a2];
}

// ---- the MTP chain on the cards: each card's draft rows' (max, column) pairs into every card's pair plane (a rank's
// PW = tp4.MAXS slots), then pair_combine: the first maximum over the cards (rank order: the lowest column on ties) as the next
// pass's token ids, without the host.
// PW: a rank's slots in the planes (tp4.MAXS), the grid (nw + 15) / 16 work-groups.
KERNEL(16) void pair_push4(global const float2 *SRC, global float2 *D0, global float2 *D1, global float2 *D2,
                           global float2 *D3, int rank, int nw, int PW) {
  const int w = get_global_id(0);
  if (w >= nw) return;
  const float2 v = SRC[w];
  D0[rank * PW + w] = v;
  D1[rank * PW + w] = v;
  D2[rank * PW + w] = v;
  D3[rank * PW + w] = v;
}
// MAP (nullable): the draft vocabulary, rank q's columns at MAP[MOFF[q] ..], NC[q] of them: a column is its id there.
KERNEL(16) void pair_combine(global const float2 *PB, int nw, global int *IDS, int VP, global const int *MAP,
                             int4 MOFF, int4 NC, int PW) {
  const int w = get_global_id(0);
  if (w >= nw) return;
  float best = -INFINITY;
  int id = 0;
  for (int q = 0; q < 4; q++) {
    const float2 p = PB[q * PW + w];
    const int col = as_int(p.y);
    const int lim = MAP ? NC[q] : VP;
    if (col >= 0 && col < lim && p.x > best) {
      best = p.x;
      id = MAP ? MAP[MOFF[q] + col] : q * VP + col;
    }
  }
  IDS[w] = id;
}

// swiglu_gu: the shared expert's gate|up stacked GEMM output (GU f32 [rows][2N]: gate N, then up N) to its bf16
// activation [rows][N], fn_swiglu's expression.
KERNEL(256) void swiglu_gu(global const float *GU, global ushort *ACT, int N, int total) {
  const int i = get_global_id(0);
  if (i >= total) return;
  const int r = i / N, c = i % N;
  const float gv = GU[(long)r * 2 * N + c], uv = GU[(long)r * 2 * N + N + c];
  ACT[i] = f2bf((gv / (1.0f + exp(-gv))) * uv);
}

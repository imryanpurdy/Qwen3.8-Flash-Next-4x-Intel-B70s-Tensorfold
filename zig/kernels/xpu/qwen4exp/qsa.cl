// qwen4_exp's QSA sparse indexer, on Xe2.
//
// The spec is tools/qsa_indexer/qsa-indexer-spec.md (branch qsa-spec) with qsa_proto.py as the
// executable reference: --faithful reproduces every f32 rounding point of the CUDA kernels, and
// qsa_golden_4096.txt holds its per-row digests. The two places the design doc gets wrong are
// settled there and honoured here: HALF = 32 (only dims 0..63 rotate, C1) and the gamma
// convention is 1 + gamma (the checkpoint stores gamma, the plane holds 1+gamma as f32).
//
//   qsa_proj(H, W, S, P, rows)        P[r,640] = MXFP8(h[r,2560] @ index_qk_proj^T), f32 acc, one bf16 cut
//   qsa_proj_bf16(H, W, P, rows)     the MTP layer's unquantized path (C3): no scale plane
//   qsa_iq(P, GQ, INV, IQ, pos0)     IQ[r,4,128] = rbf(rope(rbf(f32(x*rinv)*(1+gq)), pos=r, HALF=32))
//   qsa_ikc(P, IKC, rows)            IKC[r,128] = P[r,512:640], raw, no norm, no rope
//   qsa_pool(IKC, GK, INV, POOLED, pos0)  bf16 mean of 4 keys -> RMSNorm(1+gk) -> rope at pos=4b
//   qsa_scores(IQ, POOLED, SC, maxblocks, pos0)  the 4-term FMA chain + xor butterfly, 4 heads in order
//   qsa_select(SC, IDS, NKR, SPR, maxblocks, pos0)  4-pass radix on the monotone key, stable descending
//
// Every reduction below is written as the CUDA reference's association, not a friendlier one:
// 32-lane xor butterflies (offsets 16,8,4,2,1) over shared local memory, and block_sum_serial's
// four warp totals added in order 0..3. Xe's sub_group_reduce_add over 16 lanes has a different
// tree, so it is not used for any number the spec pins.
//
// Scores are computed only for rows with complete > TOP; a dense row (complete <= TOP) is skipped
// entirely (fn_qsa_scores returns early), and qsa_select leaves its IDS untouched, NKR = end, SPR = 0.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#include "shape.h"

#define QSA_DI 128      // indexer_head_dim
#define QSA_HI 4        // indexer_n_heads
#define QSA_RATIO 4     // indexer_compress_ratio
#define QSA_TOP 512     // indexer_budget / ratio
#define QSA_IDW 2052    // TOP*ratio + ratio: int32 a row, the last 4 slots the causal tail
#define QSA_PW 640      // projection rows: 4 query heads + 1 key head
#define QSA_ROT 64      // partial_rotary_factor 0.25 x head_dim 256
#define QSA_HALF 32     // QSA_ROT / 2: only dims 0..63 rotate (C1)
#define QSA_EPS 1e-6f

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf2f(ushort v) { return as_float((uint)v << 16); }
static inline ushort f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf2f(f2bf(f)); }

// e4m3 code and e8m0 block scale, exactly as ple.cl reads its NVFP4 planes; the product is exact in
// f32 (4- and 8-bit significands), so the dequant has no rounding point of its own. 0x7F/0xFF are
// the format's NaNs and stay NaN, as in the reference's fp8_e4m3_to_f32.
static inline float e4m3f(uchar b) {
  const float s = (b & 0x80) ? -1.0f : 1.0f;
  const int e = (b >> 3) & 0xF;
  const int m = b & 0x7;
  if (e == 15 && m == 7) return NAN;
  if (e == 0) return s * ((float)m / 8.0f) * ldexp(1.0f, -6);
  return s * (1.0f + (float)m / 8.0f) * ldexp(1.0f, e - 7);
}
static inline float e8m0f(uchar e) { return ldexp(1.0f, (int)e - 127); }

// One xor-butterfly stage sequence over a 32-lane row in SLM: every lane ends with the row's total,
// and the association is reduce.cuh's warp_sum (16, 8, 4, 2, 1). All 32 lanes must call this.
static inline float xor32(volatile __local float *row, int lane) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    const float t = row[lane] + row[lane ^ o];
    barrier(CLK_LOCAL_MEM_FENCE);
    row[lane] = t;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  return row[lane];
}

// reduce.cuh:69: fdiv, fadd, fsqrt, fdiv, in that order.
static inline float rms_scale(float ss) {
  return 1.0f / sqrt(ss / (float)QSA_DI + QSA_EPS);
}

// ------------------------------------------------------------------ projection

// One work-group a (row, projection row). The 16-lane subgroups sum their strided partials, then
// the 16 subgroup totals in order: a fixed tree, so the plane is deterministic run to run.
KERNEL(256) void qsa_proj(global const ushort *H, global const uchar *W, global const uchar *S,
                          global ushort *P, int rows) {
  local float red[16];
  const int g = get_group_id(0);
  const int r = g / QSA_PW, o = g % QSA_PW;
  const int tid = get_local_id(0);
  const global uchar *wr = W + (long)o * Q4_D;
  const global uchar *sr = S + (long)o * (Q4_D / 32);
  const global ushort *hr = H + (long)r * Q4_D;
  float acc = 0.0f;
  for (int k = tid; k < Q4_D; k += 256) {
    const float w = e4m3f(wr[k]) * e8m0f(sr[k >> 5]);
    acc = fma(w, bf2f(hr[k]), acc);
  }
  const float part = sub_group_reduce_add(acc);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = part;
  barrier(CLK_LOCAL_MEM_FENCE);
  float all = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) all += red[i];
  if (tid == 0) P[(long)r * QSA_PW + o] = f2bf(all);
}

// The MTP layer's BF16 projection: same shape, no scale plane (C3).
KERNEL(256) void qsa_proj_bf16(global const ushort *H, global const ushort *W, global ushort *P, int rows) {
  local float red[16];
  const int g = get_group_id(0);
  const int r = g / QSA_PW, o = g % QSA_PW;
  const int tid = get_local_id(0);
  const global ushort *wr = W + (long)o * Q4_D;
  const global ushort *hr = H + (long)r * Q4_D;
  float acc = 0.0f;
  for (int k = tid; k < Q4_D; k += 256) acc = fma(bf2f(wr[k]), bf2f(hr[k]), acc);
  const float part = sub_group_reduce_add(acc);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = part;
  barrier(CLK_LOCAL_MEM_FENCE);
  float all = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) all += red[i];
  if (tid == 0) P[(long)r * QSA_PW + o] = f2bf(all);
}

// ------------------------------------------------------------------ index queries and keys

// M-RoPE (images): a stream-table row's word 4 packs its rope offsets on the t, h, w axes (21-bit signed fields at
// bits 0, 21, 42; zero for text). Rotary pair i (0..31) takes h if i % 3 == 1 and i < 33, w if i % 3 == 2 and i < 30,
// else t (the checkpoint's interleaved sections 11 / 11 / 10). A null table or a zero word: the old position.
static inline int word_off(ulong w, int i) {
  const long rw = (long)w;
  return (i % 3 == 1 && i < 33) ? (int)((rw << 22) >> 43) : (i % 3 == 2 && i < 30) ? (int)((rw << 1) >> 43) : (int)((rw << 43) >> 43);
}
static inline int rope_off(global const ulong *MT, long row, int i) { return MT ? word_off(MT[row * 8 + 4], i) : 0; }

// One work-group a (row, index head), 128 lanes = one dim each.
//   ss = block_sum_serial(x*x): four 32-lane butterflies, then the totals added 0,1,2,3
//   xn = rbf(f32(x*rinv) * (1+gq))
//   IQ = rbf(xn*c - xpn*s) on dims 0..31, rbf(xn*s + xpn*c) on 32..63, xn beyond (C1)
// pos = pos0 + r.
// POS (nullable, the recorded decode step): row r's position is POS[r] instead of pos0 + r.
KERNEL(128) void qsa_iq(global const ushort *P, global const float *GQ, global const float *INV,
                        global ushort *IQ, int pos0, global const int *POS, global const ulong *MT) {
  local float ssbuf[QSA_DI];
  local float xs[QSA_DI];
  local float total_l;
  const int g = get_group_id(0);
  const int r = g / QSA_HI, h = g % QSA_HI;
  const int tid = get_local_id(0), warp = tid >> 5, lane = tid & 31;
  const global ushort *src = P + (long)r * QSA_PW + h * QSA_DI;
  const float x = bf2f(src[tid]);
  ssbuf[tid] = x * x;
  barrier(CLK_LOCAL_MEM_FENCE);
  xor32(&ssbuf[warp * 32], lane);
  if (tid == 0) {
    float t = 0.0f;
    t += ssbuf[0];
    t += ssbuf[32];
    t += ssbuf[64];
    t += ssbuf[96];
    total_l = t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rinv = rms_scale(total_l);
  const float xn = rbf((x * rinv) * (1.0f + GQ[tid]));
  xs[tid] = xn;
  barrier(CLK_LOCAL_MEM_FENCE);
  float out = xn;
  const int pos = POS ? POS[r] : pos0 + r;
  if (tid < QSA_HALF) {
    const float ang = (float)(pos + rope_off(MT, r, tid)) * INV[tid];
    const float c = cos(ang), s = sin(ang);
    const float a = xn * c;                 // __fmul_rn(xn, c)
    const float b = xs[tid + QSA_HALF] * s; // __fmul_rn(xpn, s)
    out = rbf(a - b);                       // fsub, one bf16 cut
  } else if (tid < QSA_ROT) {
    const float ang = (float)(pos + rope_off(MT, r, tid - QSA_HALF)) * INV[tid - QSA_HALF];
    const float c = cos(ang), s = sin(ang);
    const float a = xs[tid - QSA_HALF] * s;
    const float b = xn * c;
    out = rbf(a + b);
  }
  IQ[(long)g * QSA_DI + tid] = f2bf(out);
}

// IKC is the key head of the projection copied verbatim: no norm, no rope (spec 2.2).
// Launch ceil(rows * 128 / 256) work-groups of 256: the guard covers an odd row count.
// POS (nullable): IKC is the cache base and row r's key lands at cache row POS[r]; else IKC is already offset.
KERNEL(256) void qsa_ikc(global const ushort *P, global ushort *IKC, int rows, global const int *POS) {
  const long g = (long)get_group_id(0) * 256 + get_local_id(0);
  if (g >= (long)rows * QSA_DI) return;
  const int r = (int)(g / QSA_DI), d = (int)(g % QSA_DI);
  const long at = POS ? (long)POS[r] * QSA_DI + d : g;
  IKC[at] = P[(long)r * QSA_PW + QSA_HI * QSA_DI + d];
}

// ------------------------------------------------------------------ pooling

// One work-group a completed block of 4 keys.
//   acc = ((ikc0 + ikc1) + ikc2) + ikc3, f32 in key order from the FIRST key (fn_qsa_pool_body
//   starts at keys[0], not at 0.0f: a leading +0.0f add would turn a -0.0 key into +0.0);
//   mean = rbf(acc / 4), then the same norm+rope as IQ, at pos = pos0 + 4b, with the k gamma.
// POS (nullable, one decode row, one work-group): IKC/POOLED are the cache bases and the block is the one
// that row completes, if any (POS[0] + 1 a multiple of 4); pos0 is then unused.
// MT (with POS): the completing row's word 4 (a decode row's offsets are its stream's, every axis; its block starts
// past the prompt's last image row). BOFF (prompt chunks, nullable): block b's first row's packed offsets, BOFF[b].
KERNEL(128) void qsa_pool(global const ushort *IKC, global const float *GK, global const float *INV,
                          global ushort *POOLED, int pos0, global const int *POS, global const ulong *MT,
                          global const ulong *BOFF) {
  local float ssbuf[QSA_DI];
  local float xs[QSA_DI];
  local float total_l;
  int b = get_group_id(0);
  ulong ow = BOFF ? BOFF[b] : 0; // the block's packed offsets: BOFF[b] (prompt) or the completing row's (decode)
  if (POS) { // a window's rows (one work-group each): row g's block, if it completes one
    const int end = POS[get_group_id(0)] + 1;
    if (end % QSA_RATIO) return;
    b = end / QSA_RATIO - 1;
    pos0 = 0;
    ow = MT ? MT[(long)get_group_id(0) * 8 + 4] : 0;
  }
  const int tid = get_local_id(0), warp = tid >> 5, lane = tid & 31;
  const global ushort *k0 = IKC + (long)(b * QSA_RATIO + 0) * QSA_DI;
  float acc = bf2f(k0[tid]);
  acc += bf2f(k0[QSA_DI + tid]);
  acc += bf2f(k0[2 * QSA_DI + tid]);
  acc += bf2f(k0[3 * QSA_DI + tid]);
  const float x = rbf(acc / (float)QSA_RATIO);
  ssbuf[tid] = x * x;
  barrier(CLK_LOCAL_MEM_FENCE);
  xor32(&ssbuf[warp * 32], lane);
  if (tid == 0) {
    float t = 0.0f;
    t += ssbuf[0];
    t += ssbuf[32];
    t += ssbuf[64];
    t += ssbuf[96];
    total_l = t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rinv = rms_scale(total_l);
  const float xn = rbf((x * rinv) * (1.0f + GK[tid]));
  xs[tid] = xn;
  barrier(CLK_LOCAL_MEM_FENCE);
  float out = xn;
  const int pos = pos0 + b * QSA_RATIO;
  if (tid < QSA_HALF) {
    const float ang = (float)(pos + word_off(ow, tid)) * INV[tid];
    const float c = cos(ang), s = sin(ang);
    out = rbf(xn * c - xs[tid + QSA_HALF] * s);
  } else if (tid < QSA_ROT) {
    const float ang = (float)(pos + word_off(ow, tid - QSA_HALF)) * INV[tid - QSA_HALF];
    const float c = cos(ang), s = sin(ang);
    out = rbf(xs[tid - QSA_HALF] * s + xn * c);
  }
  POOLED[(long)b * QSA_DI + tid] = f2bf(out);
}

// ------------------------------------------------------------------ scores

// SC[r,b] for b < complete, only when complete > TOP. Eight blocks a work-group, 32 lanes a block:
// per lane a 4-term FMA chain over the 128 dims, then the xor butterfly, fmax(.,0), the four heads
// added in order 0..3 with fadd, then fdiv by sqrt(128).
// A work-group scores 8 blocks a tile and strides over tiles by the grid's y size, so a recorded launch
// covers any context; each block's sum is the same either way. POS (nullable): row's position POS[row].
KERNEL(256) void qsa_scores(global const ushort *IQ, global const ushort *POOLED, global float *SC,
                            int maxblocks, int pos0, global const int *POS) {
  local float buf[8][QSA_HI][32];
  const int row = get_group_id(0);
  const int q = get_local_id(0) >> 5, lane = get_local_id(0) & 31;
  const int complete = ((POS ? POS[row] : pos0 + row) + 1) / QSA_RATIO;
  for (int tile = get_group_id(1); tile * 8 < complete && complete > QSA_TOP; tile += get_num_groups(1)) {
  const int b = tile * 8 + q;
  const bool live = (b < complete) && (complete > QSA_TOP);
  const global ushort *k = POOLED + (long)b * QSA_DI + lane * 4;
  const global ushort *iq = IQ + (long)row * QSA_HI * QSA_DI + lane * 4;
  if (live) {
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) {
      float part = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) part = fma(bf2f(iq[h * QSA_DI + e]), bf2f(k[e]), part);
      buf[q][h][lane] = part;
    }
  } else {
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) buf[q][h][lane] = 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    float t[QSA_HI];
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) t[h] = buf[q][h][lane] + buf[q][h][lane ^ o];
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) buf[q][h][lane] = t[h];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane == 0 && live) {
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) total += fmax(buf[q][h][0], 0.0f);
    SC[(long)row * maxblocks + b] = total / sqrt((float)QSA_DI);
  }
  barrier(CLK_LOCAL_MEM_FENCE); // the next tile reuses buf
  }
}

// ------------------------------------------------------------------ selection

// flashnext_batch.cu:384: order-preserving key. Negative bits flip, positive get the top bit.
static inline uint qsa_key(float v) {
  const uint u = as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One work-group a row. Four passes of 8 bits, a 256-bin histogram a pass and a suffix-sum cut,
// then the emit in ascending block order: keys > cut first, then the first `need` keys == cut.
// That is exactly a stable descending sort truncated at TOP (spec 2.4), and it is what makes the
// tie band at the cut (mean 9.2 blocks, up to 43) resolve the way CUDA does.
KERNEL(256) void qsa_select(global const float *SC, global int *IDS, global int *NKR, global int *SPR,
                            int maxblocks, int pos0, global const int *POS) {
  local uint hist[256];
  local uint prefix_l, need_l;
  const int row = get_group_id(0);
  const int tid = get_local_id(0);
  const int end = (POS ? POS[row] : pos0 + row) + 1;
  const int complete = end / QSA_RATIO;
  if (complete <= QSA_TOP) {
    if (tid == 0) {
      NKR[row] = end;
      SPR[row] = 0;
    }
    return; // dense: IDS untouched, as the reference leaves it
  }
  const global float *sc = SC + (long)row * maxblocks;
  uint prefix = 0u, need = QSA_TOP;
#pragma unroll 1
  for (int p = 0; p < 4; ++p) {
    const int shift = 24 - 8 * p;
    hist[tid] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = tid; b < complete; b += 256) {
      const uint k = qsa_key(sc[b]);
      const bool in_prefix = (p == 0) || ((k >> (shift + 8)) == (prefix >> (shift + 8)));
      if (in_prefix) atomic_inc((volatile __local uint *)&hist[(k >> shift) & 0xFFu]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
      uint cum = 0u;
      int c = 255;
      for (; c >= 0; --c) {
        if (cum + hist[c] >= need) break;
        cum += hist[c];
      }
      prefix_l = prefix | ((uint)c << shift);
      need_l = need - cum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prefix = prefix_l;
    need = need_l;
  }
  const uint cut = prefix;
  // The picks in ascending block order, written in parallel: thread tid owns blocks [c0, c1), counts its
  // above-cut and at-cut blocks, the counts are scanned, and a pick's slot is (above-cut blocks before it)
  // + min(at-cut blocks before it, need). Exactly TOP - need blocks are above the cut, so this is the
  // serial walk's output (it took every above-cut block and the first `need` at-cut ones), id for id.
  local uint above_l[256], tie_l[256];
  global int *ids = IDS + (long)row * QSA_IDW;
  const int per = (complete + 255) / 256;
  const int c0 = min(tid * per, complete), c1 = min(c0 + per, complete);
  uint na = 0u, nt = 0u;
  for (int b = c0; b < c1; ++b) {
    const uint k = qsa_key(sc[b]);
    if (k > cut) na++;
    else if (k == cut) nt++;
  }
  above_l[tid] = na;
  tie_l[tid] = nt;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    uint sa = 0u, st = 0u;
    for (int i = 0; i < 256; ++i) {
      const uint a = above_l[i], t = tie_l[i];
      above_l[i] = sa;
      tie_l[i] = st;
      sa += a;
      st += t;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint ab = above_l[tid], tb = tie_l[tid];
  for (int b = c0; b < c1; ++b) {
    const uint k = qsa_key(sc[b]);
    int at = -1;
    if (k > cut) {
      at = (int)(ab + min(tb, need));
      ab++;
    } else if (k == cut) {
      if (tb < need) at = (int)(ab + tb);
      tb++;
    }
    if (at >= 0) {
      ids[at * QSA_RATIO + 0] = b * QSA_RATIO + 0;
      ids[at * QSA_RATIO + 1] = b * QSA_RATIO + 1;
      ids[at * QSA_RATIO + 2] = b * QSA_RATIO + 2;
      ids[at * QSA_RATIO + 3] = b * QSA_RATIO + 3;
    }
  }
  if (tid == 0) {
    // the incomplete tail [4*complete, end), at most 3 ids, at IDS[TOP*4 ..]
    for (int t = QSA_RATIO * complete; t < end; ++t) ids[QSA_TOP * QSA_RATIO + (t - QSA_RATIO * complete)] = t;
    NKR[row] = QSA_TOP * QSA_RATIO + (end - QSA_RATIO * complete);
    SPR[row] = 1;
  }
}

// qsa_scores_x: qsa_scores on the XMX, for prompt chunks (Q4_QSA_X; the decode rows keep qsa_scores). Per head the
// rows' 128-dim dot products against the pooled keys as bf16 DPAS (products exact, f32 sums in the DPAS's order, not
// the 4-term chains + butterfly), then fmax(., 0) and the four heads added in order 0..3, / sqrt(128). A different
// summation order than the spec's, so it is gated on the CPU reference, not on bits. A sub-group: 16 rows x 32 blocks
// (2 m8 tiles x 2 n16 tiles); a work-group of 4 sub-groups 16 rows x 128 blocks, striding over block tiles by the
// grid's y size. The A tiles and the pooled keys by 2D block reads (rows past NR and blocks past MAXB read as zero).
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(64, 1, 1)))
kernel void qsa_scores_x(global const ushort *IQ, global const ushort *POOLED, global float *SC,
                         int maxblocks, int pos0, global const int *POS, int NR) {
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const int row0 = get_group_id(0) * 16;
  int lastc = 0; // the largest complete among the work-group's rows (they are in position order)
  for (int i = 0; i < 16; ++i) {
    const int m = row0 + i;
    if (m < NR) lastc = max(lastc, ((POS ? POS[m] : pos0 + m) + 1) / QSA_RATIO);
  }
  if (lastc <= QSA_TOP) return;
  for (int tile = get_group_id(1); tile * 128 < lastc; tile += get_num_groups(1)) {
    const int b0 = tile * 128 + sg * 32;
    if (b0 >= lastc) continue;
    float8 total[2][2];
    total[0][0] = total[0][1] = total[1][0] = total[1][1] = (float8)(0.0f); // 0 + relu0, as qsa_scores (a -0 stays +0)
    for (int h = 0; h < QSA_HI; ++h) {
      float8 acc[2][2];
      acc[0][0] = acc[0][1] = acc[1][0] = acc[1][1] = (float8)(0.0f);
#pragma unroll
      for (int kk = 0; kk < QSA_DI / 16; ++kk) {
        ushort a16[16];
        intel_sub_group_2d_block_read_16b_16r16x1c((global void *)IQ, QSA_HI * QSA_DI * 2, NR, QSA_HI * QSA_DI * 2,
                                                    (int2)(h * QSA_DI + kk * 16, row0), a16);
        short8 a0, a1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          a0[r] = as_short(a16[r]);
          a1[r] = as_short(a16[8 + r]);
        }
        uint u0[8], u1[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)POOLED, QSA_DI * 2, maxblocks, QSA_DI * 2, (int2)(kk * 8, b0), u0);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)POOLED, QSA_DI * 2, maxblocks, QSA_DI * 2, (int2)(kk * 8, b0 + 16), u1);
        const int8 bb0 = (int8)(u0[0], u0[1], u0[2], u0[3], u0[4], u0[5], u0[6], u0[7]);
        const int8 bb1 = (int8)(u1[0], u1[1], u1[2], u1[3], u1[4], u1[5], u1[6], u1[7]);
        acc[0][0] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, bb0, acc[0][0]);
        acc[0][1] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, bb1, acc[0][1]);
        acc[1][0] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bb0, acc[1][0]);
        acc[1][1] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bb1, acc[1][1]);
      }
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int c = 0; c < 2; ++c) total[t][c] = total[t][c] + fmax(acc[t][c], 0.0f);
    }
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int m = row0 + t * 8 + i;
        if (m >= NR) continue;
        const int complete = ((POS ? POS[m] : pos0 + m) + 1) / QSA_RATIO;
        if (complete <= QSA_TOP) continue;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int b = b0 + c * 16 + lane;
          if (b < complete) SC[(long)m * maxblocks + b] = total[t][c][i] / sqrt((float)QSA_DI);
        }
      }
  }
}

// qsa_scores_x2: qsa_scores_x with each 16-dim DPAS from zero and the head's eight partials added in fp32 (Q4_QSA_X=2)
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(64, 1, 1)))
kernel void qsa_scores_x2(global const ushort *IQ, global const ushort *POOLED, global float *SC,
                         int maxblocks, int pos0, global const int *POS, int NR) {
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const int row0 = get_group_id(0) * 16;
  int lastc = 0; // the largest complete among the work-group's rows (they are in position order)
  for (int i = 0; i < 16; ++i) {
    const int m = row0 + i;
    if (m < NR) lastc = max(lastc, ((POS ? POS[m] : pos0 + m) + 1) / QSA_RATIO);
  }
  if (lastc <= QSA_TOP) return;
  for (int tile = get_group_id(1); tile * 128 < lastc; tile += get_num_groups(1)) {
    const int b0 = tile * 128 + sg * 32;
    if (b0 >= lastc) continue;
    float8 total[2][2];
    total[0][0] = total[0][1] = total[1][0] = total[1][1] = (float8)(0.0f); // 0 + relu0, as qsa_scores (a -0 stays +0)
    for (int h = 0; h < QSA_HI; ++h) {
      float8 acc[2][2];
      acc[0][0] = acc[0][1] = acc[1][0] = acc[1][1] = (float8)(0.0f);
#pragma unroll
      for (int kk = 0; kk < QSA_DI / 16; ++kk) {
        ushort a16[16];
        intel_sub_group_2d_block_read_16b_16r16x1c((global void *)IQ, QSA_HI * QSA_DI * 2, NR, QSA_HI * QSA_DI * 2,
                                                    (int2)(h * QSA_DI + kk * 16, row0), a16);
        short8 a0, a1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          a0[r] = as_short(a16[r]);
          a1[r] = as_short(a16[8 + r]);
        }
        uint u0[8], u1[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)POOLED, QSA_DI * 2, maxblocks, QSA_DI * 2, (int2)(kk * 8, b0), u0);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)POOLED, QSA_DI * 2, maxblocks, QSA_DI * 2, (int2)(kk * 8, b0 + 16), u1);
        const int8 bb0 = (int8)(u0[0], u0[1], u0[2], u0[3], u0[4], u0[5], u0[6], u0[7]);
        const int8 bb1 = (int8)(u1[0], u1[1], u1[2], u1[3], u1[4], u1[5], u1[6], u1[7]);
        // a DPAS from zero per 16 dims, the partials added in fp32 (the DPAS does not carry the running sum)
        acc[0][0] += intel_sub_group_bf16_bf16_matrix_mad_k16(a0, bb0, (float8)(0.0f));
        acc[0][1] += intel_sub_group_bf16_bf16_matrix_mad_k16(a0, bb1, (float8)(0.0f));
        acc[1][0] += intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bb0, (float8)(0.0f));
        acc[1][1] += intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bb1, (float8)(0.0f));
      }
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int c = 0; c < 2; ++c) total[t][c] = total[t][c] + fmax(acc[t][c], 0.0f);
    }
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int m = row0 + t * 8 + i;
        if (m >= NR) continue;
        const int complete = ((POS ? POS[m] : pos0 + m) + 1) / QSA_RATIO;
        if (complete <= QSA_TOP) continue;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int b = b0 + c * 16 + lane;
          if (b < complete) SC[(long)m * maxblocks + b] = total[t][c][i] / sqrt((float)QSA_DI);
        }
      }
  }
}


// ---- the same three kernels for a batched step's rows of different streams in one launch each: row r's key cache
// and pooled plane from its stream table (TAB = the layer's mtab rows: word 2 the indexer key cache, word 3 the pooled
// plane), each row's work exactly the per-window launch's (qsa_ikc / qsa_pool / qsa_scores with POS).
KERNEL(256) void qsa_ikc_t(global const ushort *P, global const ulong *TAB, int rows, global const int *POS) {
  const long g = (long)get_group_id(0) * 256 + get_local_id(0);
  if (g >= (long)rows * QSA_DI) return;
  const int r = (int)(g / QSA_DI), d = (int)(g % QSA_DI);
  global ushort *IKC = (global ushort *)TAB[(long)r * 8 + 2];
  const long at = POS ? (long)POS[r] * QSA_DI + d : g;
  IKC[at] = P[(long)r * QSA_PW + QSA_HI * QSA_DI + d];
}
KERNEL(128) void qsa_pool_t(global const ulong *TAB, global const float *GK, global const float *INV,
                          int pos0, global const int *POS) {
  global const ushort *IKC = (global const ushort *)TAB[(long)get_group_id(0) * 8 + 2];
  global ushort *POOLED = (global ushort *)TAB[(long)get_group_id(0) * 8 + 3];
  local float ssbuf[QSA_DI];
  local float xs[QSA_DI];
  local float total_l;
  int b = get_group_id(0);
  if (POS) { // a window's rows (one work-group each): row g's block, if it completes one
    const int end = POS[get_group_id(0)] + 1;
    if (end % QSA_RATIO) return;
    b = end / QSA_RATIO - 1;
    pos0 = 0;
  }
  const ulong ow = TAB[(long)get_group_id(0) * 8 + 4]; // the row's packed rope offsets (its stream's, decode)
  const int tid = get_local_id(0), warp = tid >> 5, lane = tid & 31;
  const global ushort *k0 = IKC + (long)(b * QSA_RATIO + 0) * QSA_DI;
  float acc = bf2f(k0[tid]);
  acc += bf2f(k0[QSA_DI + tid]);
  acc += bf2f(k0[2 * QSA_DI + tid]);
  acc += bf2f(k0[3 * QSA_DI + tid]);
  const float x = rbf(acc / (float)QSA_RATIO);
  ssbuf[tid] = x * x;
  barrier(CLK_LOCAL_MEM_FENCE);
  xor32(&ssbuf[warp * 32], lane);
  if (tid == 0) {
    float t = 0.0f;
    t += ssbuf[0];
    t += ssbuf[32];
    t += ssbuf[64];
    t += ssbuf[96];
    total_l = t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rinv = rms_scale(total_l);
  const float xn = rbf((x * rinv) * (1.0f + GK[tid]));
  xs[tid] = xn;
  barrier(CLK_LOCAL_MEM_FENCE);
  float out = xn;
  const int pos = pos0 + b * QSA_RATIO;
  if (tid < QSA_HALF) {
    const float ang = (float)(pos + word_off(ow, tid)) * INV[tid];
    const float c = cos(ang), s = sin(ang);
    out = rbf(xn * c - xs[tid + QSA_HALF] * s);
  } else if (tid < QSA_ROT) {
    const float ang = (float)(pos + word_off(ow, tid - QSA_HALF)) * INV[tid - QSA_HALF];
    const float c = cos(ang), s = sin(ang);
    out = rbf(xs[tid - QSA_HALF] * s + xn * c);
  }
  POOLED[(long)b * QSA_DI + tid] = f2bf(out);
}
KERNEL(256) void qsa_scores_t(global const ushort *IQ, global const ulong *TAB, global float *SC,
                            int maxblocks, int pos0, global const int *POS) {
  global const ushort *POOLED = (global const ushort *)TAB[(long)get_group_id(0) * 8 + 3];
  local float buf[8][QSA_HI][32];
  const int row = get_group_id(0);
  const int q = get_local_id(0) >> 5, lane = get_local_id(0) & 31;
  const int complete = ((POS ? POS[row] : pos0 + row) + 1) / QSA_RATIO;
  for (int tile = get_group_id(1); tile * 8 < complete && complete > QSA_TOP; tile += get_num_groups(1)) {
  const int b = tile * 8 + q;
  const bool live = (b < complete) && (complete > QSA_TOP);
  const global ushort *k = POOLED + (long)b * QSA_DI + lane * 4;
  const global ushort *iq = IQ + (long)row * QSA_HI * QSA_DI + lane * 4;
  if (live) {
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) {
      float part = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) part = fma(bf2f(iq[h * QSA_DI + e]), bf2f(k[e]), part);
      buf[q][h][lane] = part;
    }
  } else {
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) buf[q][h][lane] = 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    float t[QSA_HI];
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) t[h] = buf[q][h][lane] + buf[q][h][lane ^ o];
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) buf[q][h][lane] = t[h];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane == 0 && live) {
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < QSA_HI; ++h) total += fmax(buf[q][h][0], 0.0f);
    SC[(long)row * maxblocks + b] = total / sqrt((float)QSA_DI);
  }
  barrier(CLK_LOCAL_MEM_FENCE); // the next tile reuses buf
  }
}

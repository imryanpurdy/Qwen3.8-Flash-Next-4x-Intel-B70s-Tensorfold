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
// POS (nullable): IKC is the cache base and row r's key lands at cache row POS[r]; else at row P0 + r (P0 = 0 with
// IKC already offset). RING (0: off): the cache holds RING rows (a power of 2) and a position's row is its index
// mod RING. Only the block being completed is ever read back (qsa_pool), so a ring of 8,192 rows holds every key a
// pooling reads (TF_FLASH_IKC_RING: one 2 MiB page a buffer instead of ctx / 8,192); the values are the same.
KERNEL(256) void qsa_ikc(global const ushort *P, global ushort *IKC, int rows, global const int *POS, int P0,
                         int RING) {
  const long g = (long)get_group_id(0) * 256 + get_local_id(0);
  if (g >= (long)rows * QSA_DI) return;
  const int r = (int)(g / QSA_DI), d = (int)(g % QSA_DI);
  int row = POS ? POS[r] : P0 + r;
  if (RING) row &= RING - 1;
  const long at = (long)row * QSA_DI + d;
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
// RING (0: off, qsa_ikc's): IKC is the cache base and the block's keys sit at rows (pos0 + 4b + j) mod RING.
KERNEL(128) void qsa_pool(global const ushort *IKC, global const float *GK, global const float *INV,
                          global ushort *POOLED, int pos0, global const int *POS, global const ulong *MT,
                          global const ulong *BOFF, int RING) {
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
  const long kr = RING ? (long)((pos0 + b * QSA_RATIO) & (RING - 1)) : (long)(b * QSA_RATIO);
  const global ushort *k0 = IKC + kr * QSA_DI;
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
KERNEL(256) void qsa_ikc_t(global const ushort *P, global const ulong *TAB, int rows, global const int *POS,
                           int RING) {
  const long g = (long)get_group_id(0) * 256 + get_local_id(0);
  if (g >= (long)rows * QSA_DI) return;
  const int r = (int)(g / QSA_DI), d = (int)(g % QSA_DI);
  global ushort *IKC = (global ushort *)TAB[(long)r * 8 + 2];
  const long at = POS ? (long)(RING ? (POS[r] & (RING - 1)) : POS[r]) * QSA_DI + d : g;
  IKC[at] = P[(long)r * QSA_PW + QSA_HI * QSA_DI + d];
}
KERNEL(128) void qsa_pool_t(global const ulong *TAB, global const float *GK, global const float *INV,
                          int pos0, global const int *POS, int RING) {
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
  const long kr = RING ? (long)((pos0 + b * QSA_RATIO) & (RING - 1)) : (long)(b * QSA_RATIO);
  const global ushort *k0 = IKC + kr * QSA_DI;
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

// ------------------------------------------------------------------ selection, parallel form (Q4_QSA_SEL=1)

// qsa_select2: qsa_select's picks id for id, with no serial section. Every step is integer and exact, and the output is
// fixed by the pick set alone (the picks in ascending block order), so any exact search for the cut gives the same ids:
//   - one read finds the rows' largest and smallest key; the bits above their highest differing bit are common to every
//     key (a pass over them would put every key in one bin and leave `need` unchanged), so the passes start below it;
//   - 11-bit digits (2,048 bins), not 8: at most 3 passes over the scores; a pass's histogram adds lane 0's bin once a
//     sub-group (the scores sit in a few bins, and same-address local atomics serialize), the other lanes one each;
//   - the cut bin from a work-group scan (sub-group scans, then the 16 totals) instead of thread 0's walk: thread t
//     owns 8 bins in descending order, and the one thread whose range holds the `need`-th key walks its 8;
//   - when the cut bin is taken whole (need == its count), the picks are already fixed: every key above the bin and
//     every key in it; the search stops and the emit compares keys at that prefix (the full search would end at the
//     bin's smallest key with need = its count: the same set);
//   - the emit's exclusive counts by the same work-group scan, the 4 ids of a pick as one int4 store.
#define QSA_SW 11
#define QSA_SB (1 << QSA_SW)
#define QSA_SPT (QSA_SB / 256)

static inline uint qsa_shr(uint k, int s) { return s >= 32 ? 0u : k >> s; }

// a 256-thread inclusive scan of (a, t) in thread order; sg_l: 32 uints of local memory, free again on return
static inline uint2 qsa_wg_scan2(uint a, uint t, local uint *sg_l) {
  const uint sa = sub_group_scan_inclusive_add(a), st = sub_group_scan_inclusive_add(t);
  const int sg = get_sub_group_id();
  if (get_sub_group_local_id() == 15) {
    sg_l[sg] = sa;
    sg_l[16 + sg] = st;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint ba = 0u, bt = 0u;
  for (int i = 0; i < sg; ++i) {
    ba += sg_l[i];
    bt += sg_l[16 + i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  return (uint2)(ba + sa, bt + st);
}

KERNEL(256) void qsa_select2(global const float *SC, global int *IDS, global int *NKR, global int *SPR,
                             int maxblocks, int pos0, global const int *POS) {
  local uint hist[QSA_SB];
  local uint sg_l[32];
  local uint res_l[3];
  const int row = get_group_id(0);
  const int tid = get_local_id(0), sg = get_sub_group_id(), sl = get_sub_group_local_id();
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
  // the keys' range: the bits above the highest bit where the largest and smallest differ are every key's
  uint kmax = 0u, kmin = 0xFFFFFFFFu;
  for (int b = tid; b < complete; b += 256) {
    const uint k = qsa_key(sc[b]);
    kmax = max(kmax, k);
    kmin = min(kmin, k);
  }
  kmax = sub_group_reduce_max(kmax);
  kmin = sub_group_reduce_min(kmin);
  if (sl == 0) {
    sg_l[sg] = kmax;
    sg_l[16 + sg] = kmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint mx = sg_l[0], mn = sg_l[16];
  for (int i = 1; i < 16; ++i) {
    mx = max(mx, sg_l[i]);
    mn = min(mn, sg_l[16 + i]);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int hi = (mx == mn) ? 0 : 32 - (int)clz(mx ^ mn); // bits [hi, 32) are common
  uint prefix = hi >= 32 ? 0u : (mx >> hi) << hi;
  uint need = QSA_TOP;
#pragma unroll 1
  while (hi > 0) {
    const int sh = max(hi - QSA_SW, 0);
    const uint mask = (1u << (hi - sh)) - 1u;
    for (int i = tid; i < QSA_SB; i += 256) hist[i] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ph = qsa_shr(prefix, hi);
    for (int b0 = 0; b0 < complete; b0 += 256) { // uniform trip count: the sub-group calls below need every lane
      const int b = b0 + tid;
      const uint k = b < complete ? qsa_key(sc[b]) : 0u;
      const bool in = b < complete && qsa_shr(k, hi) == ph;
      const uint bin = in ? ((k >> sh) & mask) : (uint)QSA_SB;
      const uint lead = sub_group_broadcast(bin, 0);
      const bool same = bin == lead;
      const uint cnt = sub_group_reduce_add(same ? 1u : 0u);
      if (sl == 0 && lead < QSA_SB) atomic_add((volatile __local uint *)&hist[lead], cnt);
      if (!same && bin < QSA_SB) atomic_inc((volatile __local uint *)&hist[bin]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // keys in bins >= c, c descending: thread t owns bins top - 8t .. top - 8t - 7
    const int top = QSA_SB - 1 - QSA_SPT * tid;
    uint own = 0u;
#pragma unroll
    for (int j = 0; j < QSA_SPT; ++j) own += hist[top - j];
    const uint s_in = qsa_wg_scan2(own, 0u, sg_l).x;
    const uint s_ex = s_in - own;
    if (s_ex < need && need <= s_in) {
      uint cum = s_ex;
      int c = top;
      for (int j = 0; j < QSA_SPT; ++j, --c) {
        const uint h = hist[c];
        if (cum + h >= need) break;
        cum += h;
      }
      res_l[0] = prefix | ((uint)c << sh);
      res_l[1] = need - cum;
      res_l[2] = hist[c];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prefix = res_l[0];
    need = res_l[1];
    const uint grp = res_l[2];
    hi = sh;
    if (need == grp) break; // the cut bin taken whole: the picks are fixed at prefix bits [hi, 32)
  }
  // the emit, as qsa_select's: thread tid's blocks [c0, c1), the counts scanned, a pick's slot its rank among the picks
  const uint cutp = qsa_shr(prefix, hi);
  global int *ids = IDS + (long)row * QSA_IDW;
  const int per = (complete + 255) / 256;
  const int c0 = min(tid * per, complete), c1 = min(c0 + per, complete);
  uint na = 0u, nt = 0u;
  for (int b = c0; b < c1; ++b) {
    const uint k = qsa_shr(qsa_key(sc[b]), hi);
    if (k > cutp) na++;
    else if (k == cutp) nt++;
  }
  const uint2 inc = qsa_wg_scan2(na, nt, sg_l);
  uint ab = inc.x - na, tb = inc.y - nt;
  for (int b = c0; b < c1; ++b) {
    const uint k = qsa_shr(qsa_key(sc[b]), hi);
    int at = -1;
    if (k > cutp) {
      at = (int)(ab + min(tb, need));
      ab++;
    } else if (k == cutp) {
      if (tb < need) at = (int)(ab + tb);
      tb++;
    }
    if (at >= 0) vstore4((int4)(b * QSA_RATIO, b * QSA_RATIO + 1, b * QSA_RATIO + 2, b * QSA_RATIO + 3), at, ids);
  }
  if (tid == 0) {
    for (int t = QSA_RATIO * complete; t < end; ++t) ids[QSA_TOP * QSA_RATIO + (t - QSA_RATIO * complete)] = t;
    NKR[row] = QSA_TOP * QSA_RATIO + (end - QSA_RATIO * complete);
    SPR[row] = 1;
  }
}

// ------------------------------------------------------------------ decode scores, a sub-group a block (Q4_QSA_WIN=1)

// qsa_scores_tw / qsa_scores_w: qsa_scores' sums bit for bit, with no local memory and no barriers. The spec's 32 lanes
// of 4 dims fold onto 16: lane l holds lanes l and l + 16 (dims 4l..4l+3 and 64+4l..64+4l+3), so the butterfly's
// offset-16 stage (buf[l] + buf[l ^ 16]) is the lane's own add and offsets 8, 4, 2, 1 are sub_group_shuffle_xor (the
// same pairs, the same operand order); lane 0 ends with buf[0], and the heads go 0 + relu, in order, / sqrt(128).
// Up to QSA_G rows of one stream share each key read: a verify window's rows score the same pooled plane.
#define QSA_G 4

static inline float qsa_dot_sg(ulong qa, ulong qb, ulong ka, ulong kb) {
  float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    c0 = fma(bf2f((ushort)(qa >> (16 * e))), bf2f((ushort)(ka >> (16 * e))), c0);
    c1 = fma(bf2f((ushort)(qb >> (16 * e))), bf2f((ushort)(kb >> (16 * e))), c1);
  }
  float t = c0 + c1;
  t = t + sub_group_shuffle_xor(t, 8);
  t = t + sub_group_shuffle_xor(t, 4);
  t = t + sub_group_shuffle_xor(t, 2);
  t = t + sub_group_shuffle_xor(t, 1);
  return t;
}

// rows r0 .. r0 + nr - 1 (nr <= QSA_G) of one pooled plane; a work-group's sub-groups stride over the blocks by the
// grid's y size, each row's blocks b < its complete (none for a dense row)
static inline void qsa_scores_rows(global const ushort *IQ, global const ushort *POOLED, global float *SC, int maxblocks,
                                   int pos0, global const int *POS, int r0, int nr) {
  const int lane = get_sub_group_local_id();
  int comp[QSA_G];
  ulong qv[QSA_G][QSA_HI][2];
  int maxc = 0;
#pragma unroll
  for (int i = 0; i < QSA_G; ++i) {
    comp[i] = 0;
    if (i < nr) {
      const int c = ((POS ? POS[r0 + i] : pos0 + r0 + i) + 1) / QSA_RATIO;
      comp[i] = c > QSA_TOP ? c : 0;
      maxc = max(maxc, comp[i]);
      const global ulong *q = (const global ulong *)(IQ + (long)(r0 + i) * QSA_HI * QSA_DI);
#pragma unroll
      for (int h = 0; h < QSA_HI; ++h) {
        qv[i][h][0] = q[h * (QSA_DI / 4) + lane];
        qv[i][h][1] = q[h * (QSA_DI / 4) + 16 + lane];
      }
    }
  }
  const int nsg = get_num_sub_groups();
  for (int b = get_group_id(1) * nsg + get_sub_group_id(); b < maxc; b += get_num_groups(1) * nsg) {
    const global ulong *kp = (const global ulong *)(POOLED + (long)b * QSA_DI);
    const ulong ka = kp[lane], kb = kp[16 + lane];
#pragma unroll
    for (int i = 0; i < QSA_G; ++i) {
      if (b < comp[i]) {
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < QSA_HI; ++h) total += fmax(qsa_dot_sg(qv[i][h][0], qv[i][h][1], ka, kb), 0.0f);
        if (lane == 0) SC[(long)(r0 + i) * maxblocks + b] = total / sqrt((float)QSA_DI);
      }
    }
  }
}

// a batched step's rows (qsa_scores_t's arguments): row r's pooled plane is TAB word 3, its window's first row and
// width words 6 and 7; the work-group of the row at offset 0, G, 2G, .. of its window scores up to G of its rows
KERNEL(128) void qsa_scores_tw(global const ushort *IQ, global const ulong *TAB, global float *SC,
                               int maxblocks, int pos0, global const int *POS) {
  const int row = get_group_id(0);
  const int wf = (int)TAB[(long)row * 8 + 6], ww = (int)TAB[(long)row * 8 + 7];
  if ((row - wf) % QSA_G) return;
  global const ushort *POOLED = (global const ushort *)TAB[(long)row * 8 + 3];
  qsa_scores_rows(IQ, POOLED, SC, maxblocks, pos0, POS, row, min(QSA_G, wf + ww - row));
}

// one window's rows (qsa_scores' arguments, the rows of one stream): the work-group of row 0, G, 2G, .. scores G rows
KERNEL(128) void qsa_scores_w(global const ushort *IQ, global const ushort *POOLED, global float *SC,
                              int maxblocks, int pos0, global const int *POS, int nrows) {
  const int row = get_group_id(0);
  if (row % QSA_G) return;
  qsa_scores_rows(IQ, POOLED, SC, maxblocks, pos0, POS, row, min(QSA_G, nrows - row));
}

// ------------------------------------------------------------------ selection, wide form (Q4_QSA_SEL=2 / 3)

// qsa_select3 (1,024 threads) / qsa_select3h (512): qsa_select2's algorithm step for step on a wider work-group, for
// the decode / verify / head launches (at most QSA_DEC_ROWS rows: one Xe core a row, so a long row's sweeps were one
// core's 256 threads walking every score ~6 times, 244 iterations a sweep at 250K). Every sweep reads 4 consecutive
// scores a thread an iteration (vload4: 4-byte alignment) and the work-group is 2 / 4x wider: 8 / 16x fewer serial
// iterations a sweep. What it computes is qsa_select2's, value for value:
//   - the same min / max (max and min are order-free), so the same common prefix and the same first digit;
//   - the same 11-bit digits from the same bit; each pass's histogram is an exact integer count of the same keys
//     (local atomics, any order), so the same cut bin, `need` and early stop at every pass;
//   - the emit: thread t owns a contiguous run of blocks (a multiple of 4 long), its above-cut / at-cut counts are
//     scanned in thread order (integer sums), so a pick's slot is its rank among the picks in ascending block order,
//     as in qsa_select2; the same int4 stores, the same tail ids, NKR and SPR.
// The picks are the TOP largest keys, ties at the cut to the lowest blocks: the same set and the same ids by
// construction (any exact search for that set gives them), and here even the same intermediate states.
#define QSA_S3SG 64 // sg_l's half: room for 1,024 / 16 sub-groups

// a work-group inclusive scan of (a, t) in thread order (nsg sub-groups of 16); sg_l: 2 x QSA_S3SG uints, free on return
static inline uint2 qsa_wg_scan2n(uint a, uint t, local uint *sg_l) {
  const uint sa = sub_group_scan_inclusive_add(a), st = sub_group_scan_inclusive_add(t);
  const int sg = get_sub_group_id(), sl = get_sub_group_local_id();
  if (sl == 15) {
    sg_l[sg] = sa;
    sg_l[QSA_S3SG + sg] = st;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint ba = 0u, bt = 0u;
  for (int i = sl; i < sg; i += 16) {
    ba += sg_l[i];
    bt += sg_l[QSA_S3SG + i];
  }
  ba = sub_group_reduce_add(ba);
  bt = sub_group_reduce_add(bt);
  barrier(CLK_LOCAL_MEM_FENCE);
  return (uint2)(ba + sa, bt + st);
}

// scores b .. b + 3 of the row (b a multiple of 4), the ones at or past lim read as 0 (and never counted by the caller)
static inline float4 qsa_ld4(const global float *sc, int b, int lim) {
  if (b + 3 < lim) return vload4(0, sc + b);
  float4 v = (float4)(0.0f);
  if (b < lim) v.s0 = sc[b];
  if (b + 1 < lim) v.s1 = sc[b + 1];
  if (b + 2 < lim) v.s2 = sc[b + 2];
  return v;
}

// one key of a histogram pass: qsa_select2's sub-group-led add (every lane of the sub-group calls it)
static inline void qsa_hist1(local uint *hist, uint k, bool valid, int hi, uint ph, int sh, uint mask, int sl) {
  const bool in = valid && qsa_shr(k, hi) == ph;
  const uint bin = in ? ((k >> sh) & mask) : (uint)QSA_SB;
  const uint lead = sub_group_broadcast(bin, 0);
  const bool same = bin == lead;
  const uint cnt = sub_group_reduce_add(same ? 1u : 0u);
  if (sl == 0 && lead < QSA_SB) atomic_add((volatile __local uint *)&hist[lead], cnt);
  if (!same && bin < QSA_SB) atomic_inc((volatile __local uint *)&hist[bin]);
}

static inline void qsa_select3_run(const int NT, global const float *SC, global int *IDS, global int *NKR, global int *SPR,
                                   int maxblocks, int pos0, global const int *POS, local uint *hist, local uint *sg_l,
                                   local uint *res_l) {
  const int row = get_group_id(0);
  const int tid = get_local_id(0), sg = get_sub_group_id(), sl = get_sub_group_local_id();
  const int nsg = NT / 16, spt = QSA_SB / NT, step = 4 * NT;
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
  uint kmax = 0u, kmin = 0xFFFFFFFFu;
  for (int b = 4 * tid; b < complete; b += step) {
    const float4 v = qsa_ld4(sc, b, complete);
    const uint k0 = qsa_key(v.s0), k1 = qsa_key(v.s1), k2 = qsa_key(v.s2), k3 = qsa_key(v.s3);
    kmax = max(kmax, k0);
    kmin = min(kmin, k0);
    if (b + 1 < complete) {
      kmax = max(kmax, k1);
      kmin = min(kmin, k1);
    }
    if (b + 2 < complete) {
      kmax = max(kmax, k2);
      kmin = min(kmin, k2);
    }
    if (b + 3 < complete) {
      kmax = max(kmax, k3);
      kmin = min(kmin, k3);
    }
  }
  kmax = sub_group_reduce_max(kmax);
  kmin = sub_group_reduce_min(kmin);
  if (sl == 0) {
    sg_l[sg] = kmax;
    sg_l[QSA_S3SG + sg] = kmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint mx = 0u, mn = 0xFFFFFFFFu;
  for (int i = sl; i < nsg; i += 16) {
    mx = max(mx, sg_l[i]);
    mn = min(mn, sg_l[QSA_S3SG + i]);
  }
  mx = sub_group_reduce_max(mx);
  mn = sub_group_reduce_min(mn);
  barrier(CLK_LOCAL_MEM_FENCE);
  int hi = (mx == mn) ? 0 : 32 - (int)clz(mx ^ mn); // bits [hi, 32) are common
  uint prefix = hi >= 32 ? 0u : (mx >> hi) << hi;
  uint need = QSA_TOP;
#pragma unroll 1
  while (hi > 0) {
    const int sh = max(hi - QSA_SW, 0);
    const uint mask = (1u << (hi - sh)) - 1u;
    for (int i = tid; i < QSA_SB; i += NT) hist[i] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ph = qsa_shr(prefix, hi);
    for (int b0 = 0; b0 < complete; b0 += step) { // uniform trip count: the sub-group calls below need every lane
      const int b = b0 + 4 * tid;
      const float4 v = qsa_ld4(sc, b, complete);
      qsa_hist1(hist, qsa_key(v.s0), b < complete, hi, ph, sh, mask, sl);
      qsa_hist1(hist, qsa_key(v.s1), b + 1 < complete, hi, ph, sh, mask, sl);
      qsa_hist1(hist, qsa_key(v.s2), b + 2 < complete, hi, ph, sh, mask, sl);
      qsa_hist1(hist, qsa_key(v.s3), b + 3 < complete, hi, ph, sh, mask, sl);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // keys in bins >= c, c descending: thread t owns bins top - spt t .. top - spt t - (spt - 1)
    const int top = QSA_SB - 1 - spt * tid;
    uint own = 0u;
    for (int j = 0; j < spt; ++j) own += hist[top - j];
    const uint s_in = qsa_wg_scan2n(own, 0u, sg_l).x;
    const uint s_ex = s_in - own;
    if (s_ex < need && need <= s_in) {
      uint cum = s_ex;
      int c = top;
      for (int j = 0; j < spt; ++j, --c) {
        const uint h = hist[c];
        if (cum + h >= need) break;
        cum += h;
      }
      res_l[0] = prefix | ((uint)c << sh);
      res_l[1] = need - cum;
      res_l[2] = hist[c];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prefix = res_l[0];
    need = res_l[1];
    const uint grp = res_l[2];
    hi = sh;
    if (need == grp) break; // the cut bin taken whole: the picks are fixed at prefix bits [hi, 32)
  }
  // the emit: thread tid's blocks [c0, c1) (a multiple of 4 long but the last), the counts scanned, a pick's slot its
  // rank among the picks
  const uint cutp = qsa_shr(prefix, hi);
  global int *ids = IDS + (long)row * QSA_IDW;
  const int per = ((complete + step - 1) / step) * 4;
  const int c0 = min(tid * per, complete), c1 = min(c0 + per, complete);
  uint na = 0u, nt = 0u;
  for (int b = c0; b < c1; b += 4) {
    const float4 v = qsa_ld4(sc, b, c1);
    const uint k[4] = {qsa_shr(qsa_key(v.s0), hi), qsa_shr(qsa_key(v.s1), hi), qsa_shr(qsa_key(v.s2), hi), qsa_shr(qsa_key(v.s3), hi)};
    for (int j = 0; j < 4 && b + j < c1; ++j) {
      if (k[j] > cutp) na++;
      else if (k[j] == cutp) nt++;
    }
  }
  const uint2 inc = qsa_wg_scan2n(na, nt, sg_l);
  uint ab = inc.x - na, tb = inc.y - nt;
  for (int b = c0; b < c1; b += 4) {
    const float4 v = qsa_ld4(sc, b, c1);
    const uint k[4] = {qsa_shr(qsa_key(v.s0), hi), qsa_shr(qsa_key(v.s1), hi), qsa_shr(qsa_key(v.s2), hi), qsa_shr(qsa_key(v.s3), hi)};
    for (int j = 0; j < 4 && b + j < c1; ++j) {
      const int bb = b + j;
      int at = -1;
      if (k[j] > cutp) {
        at = (int)(ab + min(tb, need));
        ab++;
      } else if (k[j] == cutp) {
        if (tb < need) at = (int)(ab + tb);
        tb++;
      }
      if (at >= 0) vstore4((int4)(bb * QSA_RATIO, bb * QSA_RATIO + 1, bb * QSA_RATIO + 2, bb * QSA_RATIO + 3), at, ids);
    }
  }
  if (tid == 0) {
    for (int t = QSA_RATIO * complete; t < end; ++t) ids[QSA_TOP * QSA_RATIO + (t - QSA_RATIO * complete)] = t;
    NKR[row] = QSA_TOP * QSA_RATIO + (end - QSA_RATIO * complete);
    SPR[row] = 1;
  }
}

// 1,024 threads need 128 registers a thread: built only into the 128-register image (rows_qsa_q4, -DQSA_SEL1024)
#ifdef QSA_SEL1024
KERNEL(1024) void qsa_select3(global const float *SC, global int *IDS, global int *NKR, global int *SPR, int maxblocks,
                              int pos0, global const int *POS) {
  local uint hist[QSA_SB];
  local uint sg_l[2 * QSA_S3SG];
  local uint res_l[3];
  qsa_select3_run(1024, SC, IDS, NKR, SPR, maxblocks, pos0, POS, hist, sg_l, res_l);
}
#endif

KERNEL(512) void qsa_select3h(global const float *SC, global int *IDS, global int *NKR, global int *SPR, int maxblocks,
                              int pos0, global const int *POS) {
  local uint hist[QSA_SB];
  local uint sg_l[2 * QSA_S3SG];
  local uint res_l[3];
  qsa_select3_run(512, SC, IDS, NKR, SPR, maxblocks, pos0, POS, hist, sg_l, res_l);
}

// ------------------------------------------------------------------ selection, split form (Q4_QSA_SPLIT=1)

// fn-headsel (only in the rows_qsasp_q4 image, -DQSA_SPLIT: every other image preprocesses to the same source as
// before). A decode / verify / head launch of n <= QSA_DEC_ROWS rows runs qsa_select3 as one 1,024-thread work-group a
// row: at 250K one Xe core walks 62.5K scores ~6 times (16 serial iterations a sweep), 93 us a head launch. Here the row
// is cut into chunks over an (n, G) grid (G work-groups a row, G = min(16, 32 / n): one launch fills the 32 Xe cores), each
// work-group selects its chunk's TOP picks (qsa_select3's search and emit on the chunk), then one work-group a row selects
// the row's TOP among the chunks' picks (qsa_sp_merge). What it computes is qsa_select3's, id for id:
//   - the order: block a before block b iff key(a) > key(b), or key(a) == key(b) and a < b (a total order: blocks are
//     distinct). qsa_select3's picks are the row's first TOP blocks in it (the keys above the cut, then the first `need`
//     at the cut in ascending block order), written in ascending block order.
//   - a chunk's picks are the chunk's first TOP blocks in the same order (the same search on the chunk's keys; a chunk of
//     at most TOP blocks: all of them). A block among the row's first TOP has fewer than TOP blocks before it in the row,
//     so fewer than TOP before it in its chunk: it is among its chunk's picks. So the row's first TOP are the first TOP
//     of the union of the chunks' picks, in the same order.
//   - the merge runs the same search on the picks' keys (the same uint keys, stored), in position order: chunk g's picks
//     at slots g x TOP.. in ascending block order, chunks in block order, every chunk but the last exactly TOP picks
//     (chunks of >= QSA_SP_CH > TOP blocks), so the positions are contiguous and ascending in block. Ties at the cut go
//     to the lowest positions = the lowest blocks, and a pick's slot is its rank among the picks in position order =
//     ascending block order: the same int4 ids at the same slots, the same tail ids, NKR and SPR; IDS slots past them
//     untouched, as qsa_select3 leaves them.
//   - a row of complete <= QSA_SP_DMAX blocks (two sweeps or fewer: no gain from a split) is qsa_select3 itself on work-
//     group (row, 0) (the same search and emit on the whole row) and the merge leaves it; a dense row (complete <= TOP)
//     is left to the merge, which writes NKR = end and SPR = 0 and leaves IDS untouched.
// Scratch: CK / CB, (rows x G x TOP) uints / ints at the launch's first row; the launch's rows each their own G x TOP.
#ifdef QSA_SPLIT
#define QSA_SP_NT 1024  // threads a work-group (4 x 1,024 keys a sweep iteration)
#define QSA_SP_CH 4096  // a chunk's least length: one sweep iteration; > TOP
#define QSA_SP_DMAX 8192 // complete <= this: qsa_select3's work-group alone (direct)

// the chunk length of a row of `complete` blocks over G work-groups: a multiple of 4, at least QSA_SP_CH
static inline int qsa_sp_chunk(int complete, int G) {
  const int c = (complete + G - 1) / G;
  return max(QSA_SP_CH, (c + 3) & ~3);
}

// keys of positions b .. b + 3 of a source (b a multiple of 4): scores as their order-preserving keys (fsrc) or stored
// keys; positions at or past lim read as 0 bits (never counted by the caller)
static inline uint4 qsa_sp_ld4(const global uint *src, int fsrc, int b, int lim) {
  uint4 u = (uint4)(0u);
  if (b + 3 < lim) u = vload4(0, src + b);
  else {
    if (b < lim) u.s0 = src[b];
    if (b + 1 < lim) u.s1 = src[b + 1];
    if (b + 2 < lim) u.s2 = src[b + 2];
  }
  if (fsrc) u = (uint4)(qsa_key(as_float(u.s0)), qsa_key(as_float(u.s1)), qsa_key(as_float(u.s2)), qsa_key(as_float(u.s3)));
  return u;
}

// qsa_select3_run's search on positions 0 .. n - 1 of src (n > TOP), step for step: (prefix, hi, need) at its end into
// *o_prefix / *o_hi / *o_need (scalars: a vector return through the barriers misread lanes on the CPU runtime)
static inline void qsa_sp_cut(const global uint *src, int fsrc, int n, local uint *hist, local uint *sg_l, local uint *res_l,
                              uint *o_prefix, int *o_hi, uint *o_need) {
  const int NT = QSA_SP_NT;
  const int tid = get_local_id(0), sg = get_sub_group_id(), sl = get_sub_group_local_id();
  const int nsg = NT / 16, spt = QSA_SB / NT, step = 4 * NT;
  uint kmax = 0u, kmin = 0xFFFFFFFFu;
  for (int b = 4 * tid; b < n; b += step) {
    const uint4 k = qsa_sp_ld4(src, fsrc, b, n);
    kmax = max(kmax, k.s0);
    kmin = min(kmin, k.s0);
    if (b + 1 < n) {
      kmax = max(kmax, k.s1);
      kmin = min(kmin, k.s1);
    }
    if (b + 2 < n) {
      kmax = max(kmax, k.s2);
      kmin = min(kmin, k.s2);
    }
    if (b + 3 < n) {
      kmax = max(kmax, k.s3);
      kmin = min(kmin, k.s3);
    }
  }
  kmax = sub_group_reduce_max(kmax);
  kmin = sub_group_reduce_min(kmin);
  if (sl == 0) {
    sg_l[sg] = kmax;
    sg_l[QSA_S3SG + sg] = kmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint mx = 0u, mn = 0xFFFFFFFFu;
  for (int i = sl; i < nsg; i += 16) {
    mx = max(mx, sg_l[i]);
    mn = min(mn, sg_l[QSA_S3SG + i]);
  }
  mx = sub_group_reduce_max(mx);
  mn = sub_group_reduce_min(mn);
  barrier(CLK_LOCAL_MEM_FENCE);
  int hi = (mx == mn) ? 0 : 32 - (int)clz(mx ^ mn); // bits [hi, 32) are common
  uint prefix = hi >= 32 ? 0u : (mx >> hi) << hi;
  uint need = QSA_TOP;
#pragma unroll 1
  while (hi > 0) {
    const int sh = max(hi - QSA_SW, 0);
    const uint mask = (1u << (hi - sh)) - 1u;
    for (int i = tid; i < QSA_SB; i += NT) hist[i] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ph = qsa_shr(prefix, hi);
    for (int b0 = 0; b0 < n; b0 += step) { // uniform trip count: the sub-group calls below need every lane
      const int b = b0 + 4 * tid;
      const uint4 k = qsa_sp_ld4(src, fsrc, b, n);
      qsa_hist1(hist, k.s0, b < n, hi, ph, sh, mask, sl);
      qsa_hist1(hist, k.s1, b + 1 < n, hi, ph, sh, mask, sl);
      qsa_hist1(hist, k.s2, b + 2 < n, hi, ph, sh, mask, sl);
      qsa_hist1(hist, k.s3, b + 3 < n, hi, ph, sh, mask, sl);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int top = QSA_SB - 1 - spt * tid;
    uint own = 0u;
    for (int j = 0; j < spt; ++j) own += hist[top - j];
    const uint s_in = qsa_wg_scan2n(own, 0u, sg_l).x;
    const uint s_ex = s_in - own;
    if (s_ex < need && need <= s_in) {
      uint cum = s_ex;
      int c = top;
      for (int j = 0; j < spt; ++j, --c) {
        const uint h = hist[c];
        if (cum + h >= need) break;
        cum += h;
      }
      res_l[0] = prefix | ((uint)c << sh);
      res_l[1] = need - cum;
      res_l[2] = hist[c];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prefix = res_l[0];
    need = res_l[1];
    const uint grp = res_l[2];
    hi = sh;
    if (need == grp) break; // the cut bin taken whole: the picks are fixed at prefix bits [hi, 32)
  }
  *o_prefix = prefix;
  *o_hi = hi;
  *o_need = need;
}

// qsa_select3_run's emit on positions 0 .. n - 1 of src with the cut: a pick's slot is its rank among the picks in
// position order. To ids (ock null: block bsrc[i], or bbase + i without bsrc; 4 ids a block) or as candidates
// (ock[slot] = its key, ocb[slot] = bbase + i)
static inline void qsa_sp_emit(const global uint *src, int fsrc, int n, uint prefix, int hi, uint need, global uint *ock,
                               global int *ocb, int bbase, const global int *bsrc, global int *ids, local uint *sg_l) {
  const int tid = get_local_id(0), step = 4 * QSA_SP_NT;
  const uint cutp = qsa_shr(prefix, hi);
  const int per = ((n + step - 1) / step) * 4;
  const int c0 = min(tid * per, n), c1 = min(c0 + per, n);
  uint na = 0u, nt = 0u;
  for (int b = c0; b < c1; b += 4) {
    const uint4 v = qsa_sp_ld4(src, fsrc, b, c1);
    const uint k[4] = {qsa_shr(v.s0, hi), qsa_shr(v.s1, hi), qsa_shr(v.s2, hi), qsa_shr(v.s3, hi)};
    for (int j = 0; j < 4 && b + j < c1; ++j) {
      if (k[j] > cutp) na++;
      else if (k[j] == cutp) nt++;
    }
  }
  const uint2 inc = qsa_wg_scan2n(na, nt, sg_l);
  uint ab = inc.x - na, tb = inc.y - nt;
  for (int b = c0; b < c1; b += 4) {
    const uint4 v = qsa_sp_ld4(src, fsrc, b, c1);
    const uint kf[4] = {v.s0, v.s1, v.s2, v.s3};
    for (int j = 0; j < 4 && b + j < c1; ++j) {
      const int i = b + j;
      const uint k = qsa_shr(kf[j], hi);
      int at = -1;
      if (k > cutp) {
        at = (int)(ab + min(tb, need));
        ab++;
      } else if (k == cutp) {
        if (tb < need) at = (int)(ab + tb);
        tb++;
      }
      if (at >= 0) {
        if (ock) {
          ock[at] = kf[j];
          ocb[at] = bbase + i;
        } else {
          const int bb = bsrc ? bsrc[i] : bbase + i;
          vstore4((int4)(bb * QSA_RATIO, bb * QSA_RATIO + 1, bb * QSA_RATIO + 2, bb * QSA_RATIO + 3), at, ids);
        }
      }
    }
  }
}

// the incomplete tail's ids, NKR and SPR of a sparse row (qsa_select3's, by work-item 0)
static inline void qsa_sp_tail(global int *ids, global int *NKR, global int *SPR, int row, int end, int complete) {
  if (get_local_id(0) == 0) {
    for (int t = QSA_RATIO * complete; t < end; ++t) ids[QSA_TOP * QSA_RATIO + (t - QSA_RATIO * complete)] = t;
    NKR[row] = QSA_TOP * QSA_RATIO + (end - QSA_RATIO * complete);
    SPR[row] = 1;
  }
}

// grid (rows, G): work-group (row, g) selects chunk g's picks into CK / CB, or (complete <= QSA_SP_DMAX) work-group
// (row, 0) is qsa_select3 on the row; a dense row: nothing (the merge writes it)
KERNEL(1024) void qsa_sp_part(global const float *SC, global uint *CK, global int *CB, global int *IDS, global int *NKR,
                              global int *SPR, int maxblocks, int pos0, global const int *POS, int G) {
  local uint hist[QSA_SB];
  local uint sg_l[2 * QSA_S3SG];
  local uint res_l[3];
  const int row = get_group_id(0), g = get_group_id(1);
  const int end = (POS ? POS[row] : pos0 + row) + 1;
  const int complete = end / QSA_RATIO;
  if (complete <= QSA_TOP) return;
  const global uint *sc = (const global uint *)(SC + (long)row * maxblocks);
  if (complete <= QSA_SP_DMAX) {
    if (g != 0) return;
    global int *ids = IDS + (long)row * QSA_IDW;
    uint prefix, need;
    int hi;
    qsa_sp_cut(sc, 1, complete, hist, sg_l, res_l, &prefix, &hi, &need);
    qsa_sp_emit(sc, 1, complete, prefix, hi, need, 0, 0, 0, 0, ids, sg_l);
    qsa_sp_tail(ids, NKR, SPR, row, end, complete);
    return;
  }
  const int ch = qsa_sp_chunk(complete, G), ng = (complete + ch - 1) / ch;
  if (g >= ng) return;
  const int b0 = g * ch, n = min(ch, complete - b0);
  global uint *ck = CK + ((long)row * G + g) * QSA_TOP;
  global int *cb = CB + ((long)row * G + g) * QSA_TOP;
  if (n <= QSA_TOP) { // the last chunk, short: every block a pick, in block order
    for (int i = get_local_id(0); i < n; i += QSA_SP_NT) {
      ck[i] = qsa_key(as_float(sc[b0 + i]));
      cb[i] = b0 + i;
    }
    return;
  }
  uint prefix, need;
  int hi;
  qsa_sp_cut(sc + b0, 1, n, hist, sg_l, res_l, &prefix, &hi, &need);
  qsa_sp_emit(sc + b0, 1, n, prefix, hi, need, ck, cb, b0, 0, 0, sg_l);
}

// one work-group a row: the row's TOP picks among its chunks' (CK / CB as qsa_sp_part left them), into IDS / NKR / SPR;
// a direct row (complete <= QSA_SP_DMAX) is left as qsa_sp_part wrote it; a dense row: NKR = end, SPR = 0, IDS untouched
KERNEL(1024) void qsa_sp_merge(global const uint *CK, global const int *CB, global int *IDS, global int *NKR, global int *SPR,
                               int pos0, global const int *POS, int G) {
  local uint hist[QSA_SB];
  local uint sg_l[2 * QSA_S3SG];
  local uint res_l[3];
  const int row = get_group_id(0);
  const int end = (POS ? POS[row] : pos0 + row) + 1;
  const int complete = end / QSA_RATIO;
  if (complete <= QSA_TOP) {
    if (get_local_id(0) == 0) {
      NKR[row] = end;
      SPR[row] = 0;
    }
    return; // dense: IDS untouched, as the reference leaves it
  }
  if (complete <= QSA_SP_DMAX) return;
  const int ch = qsa_sp_chunk(complete, G), ng = (complete + ch - 1) / ch;
  const int n = QSA_TOP * (ng - 1) + min(QSA_TOP, complete - (ng - 1) * ch);
  const global uint *ck = CK + (long)row * G * QSA_TOP;
  const global int *cb = CB + (long)row * G * QSA_TOP;
  global int *ids = IDS + (long)row * QSA_IDW;
  uint prefix, need;
  int hi;
  qsa_sp_cut(ck, 0, n, hist, sg_l, res_l, &prefix, &hi, &need);
  qsa_sp_emit(ck, 0, n, prefix, hi, need, 0, 0, 0, cb, ids, sg_l);
  qsa_sp_tail(ids, NKR, SPR, row, end, complete);
}
#endif

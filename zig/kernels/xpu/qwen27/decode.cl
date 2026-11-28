// Qwen3.8-27B decode kernels on Intel Xe2: serial GDN (a few tokens) and attention over the cache.
#pragma OPENCL FP_CONTRACT OFF
#include "shape.h"

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf2f(ushort h) { return as_float((uint)h << 16); }
static inline ushort f2bf(float f) {
  return intel_convert_bfloat16_as_ushort(f); // hardware conversion (round to nearest even)
}

// Tree table of a verified block (<= 16 rows): TREE[t*17] = depth | SAVE | LOAD flags, then the ancestor row per depth.
#define DEPTH(t) (TREE[(t) * 17] & 255)
#define SAVE(t) (TREE[(t) * 17] & 256)
#define LOAD(t) (TREE[(t) * 17] & 512)
#define ANC(t, d) TREE[(t) * 17 + 1 + (d)]

// Serial GDN over T tokens: one subgroup per (8 v rows, V head), the lane holds 8 k columns; ROWS, TREE, MT: modes.
KERNEL(16) void gdn_step(global const ushort *Q, global const ushort *K, global const ushort *V, global const float *G,
                         global const float *BETA, global const float *S, global float *SO, global ushort *Y, int T,
                         global const int *ROWS, global const int *TREE, global float *SL, global const ulong *MT) {
  // MT (if non-null): several streams, grid (16, Q27_GV, rows); a window's first row starts from its stream's state.
  const int vb = get_group_id(0), h = get_group_id(1), lane = get_sub_group_local_id(), kh = h / Q27_GVK;
  int t0 = 0;
  if (MT) {
    t0 = get_group_id(2);
    if ((int)MT[t0 * 8 + 6] != t0) return;            // not a window's first row
    S = (global const float *)MT[t0 * 8 + 4];
    SO = (global float *)MT[t0 * 8 + 5];
    T = t0 + (int)MT[t0 * 8 + 7];
  }
  float s[8][8];
  for (int r = 0; r < 8; r++)
    for (int i = 0; i < 8; i++) s[r][i] = S[((long)h * 128 + vb * 8 + r) * 128 + i * 16 + lane];
  for (int t = t0; t < T; t++) {
    const int row = ROWS ? ROWS[t] : t;
    if (TREE && DEPTH(t) > 0 && LOAD(t)) {              // the parent's state, from its slot
      const int par = ANC(t, DEPTH(t) - 1);
      for (int r = 0; r < 8; r++)
        for (int i = 0; i < 8; i++) s[r][i] = SL[(((long)par * Q27_GV + h) * 128 + vb * 8 + r) * 128 + i * 16 + lane];
    } else if (TREE && DEPTH(t) == 0)
      for (int r = 0; r < 8; r++)
        for (int i = 0; i < 8; i++) s[r][i] = S[((long)h * 128 + vb * 8 + r) * 128 + i * 16 + lane];
    float q[8], k[8];
    for (int i = 0; i < 8; i++) {
      q[i] = bf2f(Q[((long)row * Q27_GK + kh) * 128 + i * 16 + lane]);
      k[i] = bf2f(K[((long)row * Q27_GK + kh) * 128 + i * 16 + lane]);
    }
    const float g = G[(long)row * Q27_GV + h], beta = BETA[(long)row * Q27_GV + h];
    for (int r = 0; r < 8; r++) {
      float mem = 0.0f;
      for (int i = 0; i < 8; i++) {
        s[r][i] *= g;
        mem += s[r][i] * k[i];
      }
      mem = sub_group_reduce_add(mem);
      const float u = (bf2f(V[((long)row * Q27_GV + h) * 128 + vb * 8 + r]) - mem) * beta;
      float y = 0.0f;
      for (int i = 0; i < 8; i++) {
        s[r][i] += k[i] * u;
        y += s[r][i] * q[i];
      }
      y = sub_group_reduce_add(y);
      if (lane == 0) Y[((long)t * Q27_GV + h) * 128 + vb * 8 + r] = f2bf(y);
    }
    if (TREE && SAVE(t))
      for (int r = 0; r < 8; r++)
        for (int i = 0; i < 8; i++) SL[(((long)t * Q27_GV + h) * 128 + vb * 8 + r) * 128 + i * 16 + lane] = s[r][i];
  }
  if (!TREE)
    for (int r = 0; r < 8; r++)
      for (int i = 0; i < 8; i++) SO[((long)h * 128 + vb * 8 + r) * 128 + i * 16 + lane] = s[r][i];
}

// Decode attention by key slices: one subgroup per (slice, K/V head, query part, row). Grid y is AKV * QPARTS.
#ifdef Q27_SPLIT
#define SPLIT Q27_SPLIT // a build that holds longer contexts in fewer slices (qwen4_exp: 256)
#else
#define SPLIT 32
#endif
// XPU_ATTN_PREF: the row at pos takes its keys below pref_base(pos, CH) from attn_pref's chunks, cut by position.
#define PREW 16
#define PREMIN 1024 // rows below PREMIN + PREW keep the slices alone
static inline int pref_base(int pos, int CH) { return pos < PREMIN + PREW ? 0 : ((pos - PREW) / CH) * CH; }
// The slices of attn_decode (PRE 0) and of attn_tail (PRE: the chunk size, slices start at the row's pref_base).
// Q27_QSA (qwen4_exp): a row whose SPR is set attends to its indexer's keys IDS[t][0, NKR) (cache rows, the chosen
// 4-key blocks then the causal tail) instead of every key up to its position; SPR = 0 rows stay dense.
#ifdef Q27_QSA
#define QSA_IDW 2052
#define QSA_ARGS , global const int *IDS, global const int *NKR, global const int *SPR
#define QSA_PASS , IDS, NKR, SPR
#else
#define QSA_ARGS
#define QSA_PASS
#endif
static inline void attn_slices(global const ushort *Q, global const ushort *KC, global const ushort *VC, global float *PM,
                               global float *PL, global float *PO, int p0, int NS, float scale, global const int *TREE,
                               global const ulong *MT, global const int *POS, int cap, int PRE QSA_ARGS) {
  // MT (if non-null): several streams, one row each; with TREE, tree windows; cap > 0: int8 cache (256 bytes per row).
#if Q27_QPARTS == 1
  const int sp = get_group_id(0), hk = get_group_id(1), t = get_group_id(2), lane = get_sub_group_local_id();
#else
  const int sp = get_group_id(0), hk = get_group_id(1) / Q27_QPARTS, t = get_group_id(2), lane = get_sub_group_local_id();
  const int qh0 = hk * Q27_GQA + (get_group_id(1) % Q27_QPARTS) * Q27_QPG; // the first query head held
#endif
  int base = p0, wf = 0;
  if (MT) {
    KC = (global const ushort *)MT[t * 8];
    VC = (global const ushort *)MT[t * 8 + 1];
    wf = (int)MT[t * 8 + 6];
    base = TREE ? POS[wf] : 0x7fffffff;
  }
  int last = MT ? POS[t] : p0 + DEPTH(t);
#ifdef Q27_QSA
  const bool sparse = SPR && SPR[t];
  if (sparse) last = NKR[t] - 1;
#endif
  const int j0 = sp * SPLIT + (PRE ? pref_base(last, PRE) : 0), j1 = min(j0 + SPLIT, last + 1);
  if (PRE && j0 > last) return;                         // attn_merge2 reads only the slices a row used
  float q[Q27_QPG][16], o[Q27_QPG][16], m[Q27_QPG], l[Q27_QPG];
  for (int a = 0; a < Q27_QPG; a++) {
    for (int i = 0; i < 16; i++) {
#if Q27_QPARTS == 1
      q[a][i] = bf2f(Q[((long)t * Q27_AQ + hk * Q27_GQA + a) * 256 + i * 16 + lane]);
#else
      q[a][i] = bf2f(Q[((long)t * Q27_AQ + qh0 + a) * 256 + i * 16 + lane]);
#endif
      o[a][i] = 0.0f;
    }
    m[a] = -INFINITY;
    l[a] = 0.0f;
  }
  // Software-pipelined: key j + 1's K and V rows are loaded while key j is scored and accumulated, so the
  // loop waits on memory once a key instead of twice (K, then V). The arithmetic and its order are unchanged.
#ifdef Q27_QSA
#define KROW(j) (sparse ? (long)IDS[(long)t * QSA_IDW + (j)] : ((j) < base ? (j) : base + ANC(t, (j) - base) - wf))
#else
#define KROW(j) ((j) < base ? (j) : base + ANC(t, (j) - base) - wf) // cache row of key j
#endif
#define LOADKV(j, KD, VD)                                                                                       \
  do {                                                                                                          \
    const long kr_ = KROW(j);                                                                                   \
    if (cap) {                                                                                                  \
      const global char *k8 = (const global char *)KC + (kr_ * Q27_AKV + hk) * 256;                              \
      const float ks = ((const global float *)((const global char *)KC + (long)cap * Q27_KVROW))[kr_ * Q27_AKV + hk]; \
      const global char *v8 = (const global char *)VC + (kr_ * Q27_AKV + hk) * 256;                              \
      const float vs = ((const global float *)((const global char *)VC + (long)cap * Q27_KVROW))[kr_ * Q27_AKV + hk]; \
      for (int i = 0; i < 16; i++) {                                                                            \
        KD[i] = (float)k8[i * 16 + lane] * ks;                                                                  \
        VD[i] = (float)v8[i * 16 + lane] * vs;                                                                  \
      }                                                                                                         \
    } else                                                                                                      \
      for (int i = 0; i < 16; i++) {                                                                            \
        KD[i] = bf2f(KC[(kr_ * Q27_AKV + hk) * 256 + i * 16 + lane]);                                           \
        VD[i] = bf2f(VC[(kr_ * Q27_AKV + hk) * 256 + i * 16 + lane]);                                           \
      }                                                                                                         \
  } while (0)
  float kn[16], vn[16];
  if (j0 < j1) LOADKV(j0, kn, vn);
  for (int j = j0; j < j1; j++) {
    float kv[16], vv[16];
    for (int i = 0; i < 16; i++) {
      kv[i] = kn[i];
      vv[i] = vn[i];
    }
    if (j + 1 < j1) LOADKV(j + 1, kn, vn);
    float sc[Q27_QPG];
    for (int a = 0; a < Q27_QPG; a++) {
      float d = 0.0f;
      for (int i = 0; i < 16; i++) d += q[a][i] * kv[i];
      sc[a] = sub_group_reduce_add(d) * scale;
    }
    for (int i = 0; i < 16; i++) kv[i] = vv[i];
    for (int a = 0; a < Q27_QPG; a++) {
      const float mn = fmax(m[a], sc[a]);
      const float al = exp(m[a] - mn), p = exp(sc[a] - mn);
      l[a] = l[a] * al + p;
      for (int i = 0; i < 16; i++) o[a][i] = o[a][i] * al + p * kv[i];
      m[a] = mn;
    }
  }
#undef LOADKV
#undef KROW
  for (int a = 0; a < Q27_QPG; a++) {
#if Q27_QPARTS == 1
    const long base = ((long)t * Q27_AQ + hk * Q27_GQA + a) * NS + sp;
#else
    const long base = ((long)t * Q27_AQ + qh0 + a) * NS + sp;
#endif
    if (lane == 0) {
      PM[base] = m[a];
      PL[base] = l[a];
    }
    for (int i = 0; i < 16; i++) PO[base * 256 + i * 16 + lane] = o[a][i];
  }
}

KERNEL(16) void attn_decode(global const ushort *Q, global const ushort *KC, global const ushort *VC, global float *PM,
                            global float *PL, global float *PO, int p0, int NS, float scale, global const int *TREE,
                            global const ulong *MT, global const int *POS, int cap QSA_ARGS) {
  attn_slices(Q, KC, VC, PM, PL, PO, p0, NS, scale, TREE, MT, POS, cap, 0 QSA_PASS);
}

// attn_decode_p<D> (Q4_ATTN_PD=D, qwen4_exp TP4): attn_decode's slices with D keys in flight a sub-group instead of
// one. The grid, the work split, the outputs and every key's arithmetic and order are attn_decode's (the same bits);
// what moves is when the loads issue:
//   - a key's K and V rows by block reads, two of 8 elements a row (lane l, element i: dims 16 i + l and 128 + 16 i + l,
//     attn_decode's lane-to-dim map), kept as raw bf16 until the key is used (bf2f is exact);
//   - key j's slot is refilled with key j + D the moment key j is taken, so D - 1 keys' loads stay in flight while it
//     is scored and accumulated (attn_decode: none);
//   - the cache row a refill reads (the indexer's IDS for a sparse row) is looked up D keys earlier, off the load's path;
//   - whole D-key groups run without branches: a refill past the slice's last key re-reads that key (a written row)
//     and is never used; the last < D keys run guarded.
// p<D>: Q27_QPG heads a sub-group (attn_decode's grid), D <= 3 (4 slots spill 4 KB at 256 registers); p<D>h: one head a
// sub-group (grid y Q27_AKV x Q27_GQA; a head's sums are its own, so the bits do not move), D <= 4. int8 caches
// (cap > 0) take attn_decode's loop. Built where Q27_QPG <= 2 (the TP4 images: at QPG 6 even attn_decode spills).
#if Q27_QPG <= 2
#define AP_LOAD(KR, K0, K1, V0, V1)                                                                       \
  do {                                                                                                    \
    const long r_ = ((long)(KR) * Q27_AKV + hk) * 256;                                                    \
    K0 = intel_sub_group_block_read_us8(KC + r_);                                                         \
    K1 = intel_sub_group_block_read_us8(KC + r_ + 128);                                                   \
    V0 = intel_sub_group_block_read_us8(VC + r_);                                                         \
    V1 = intel_sub_group_block_read_us8(VC + r_ + 128);                                                   \
  } while (0)

// one key: attn_decode's loop body on a key's raw rows
static inline void ap_key(const float (*q)[16], float (*o)[16], float *m, float *l, ushort8 k0, ushort8 k1, ushort8 v0,
                          ushort8 v1, float scale, const int qpg) {
  float sc[Q27_QPG];
  for (int a = 0; a < Q27_QPG; a++) if (a < qpg) {
    float d = 0.0f;
    for (int i = 0; i < 8; i++) d += q[a][i] * bf2f(k0[i]);
    for (int i = 0; i < 8; i++) d += q[a][8 + i] * bf2f(k1[i]);
    sc[a] = sub_group_reduce_add(d) * scale;
  }
  for (int a = 0; a < Q27_QPG; a++) if (a < qpg) {
    const float mn = fmax(m[a], sc[a]);
    const float al = exp(m[a] - mn), p = exp(sc[a] - mn);
    l[a] = l[a] * al + p;
    for (int i = 0; i < 8; i++) o[a][i] = o[a][i] * al + p * bf2f(v0[i]);
    for (int i = 0; i < 8; i++) o[a][8 + i] = o[a][8 + i] * al + p * bf2f(v1[i]);
    m[a] = mn;
  }
}

static inline void attn_slices_p(global const ushort *Q, global const ushort *KC, global const ushort *VC, global float *PM,
                                 global float *PL, global float *PO, int p0, int NS, float scale, global const int *TREE,
                                 global const ulong *MT, global const int *POS, int cap, const int D, const int qpg QSA_ARGS) {
  if (cap) {
    attn_slices(Q, KC, VC, PM, PL, PO, p0, NS, scale, TREE, MT, POS, cap, 0 QSA_PASS);
    return;
  }
  // grid y: Q27_AKV x (Q27_GQA / qpg) query parts, qpg heads a sub-group (qpg <= Q27_QPG; the head loops run to
  // Q27_QPG with a constant guard, so they unroll before the constant reaches them: no private arrays)
  const int parts = Q27_GQA / qpg;
  const int sp = get_group_id(0), hk = get_group_id(1) / parts, t = get_group_id(2), lane = get_sub_group_local_id();
  const int qh0 = hk * Q27_GQA + (get_group_id(1) % parts) * qpg;
  int base = p0, wf = 0;
  if (MT) {
    KC = (global const ushort *)MT[t * 8];
    VC = (global const ushort *)MT[t * 8 + 1];
    wf = (int)MT[t * 8 + 6];
    base = TREE ? POS[wf] : 0x7fffffff;
  }
  int last = MT ? POS[t] : p0 + DEPTH(t);
#ifdef Q27_QSA
  const bool sparse = SPR && SPR[t];
  if (sparse) last = NKR[t] - 1;
#endif
  const int j0 = sp * SPLIT, j1 = min(j0 + SPLIT, last + 1);
  float q[Q27_QPG][16], o[Q27_QPG][16], m[Q27_QPG], l[Q27_QPG];
  for (int a = 0; a < Q27_QPG; a++) if (a < qpg) {
    for (int i = 0; i < 16; i++) {
      q[a][i] = bf2f(Q[((long)t * Q27_AQ + qh0 + a) * 256 + i * 16 + lane]);
      o[a][i] = 0.0f;
    }
    m[a] = -INFINITY;
    l[a] = 0.0f;
  }
#ifdef Q27_QSA
#define KROW(j) (sparse ? (long)IDS[(long)t * QSA_IDW + (j)] : ((j) < base ? (j) : base + ANC(t, (j) - base) - wf))
#else
#define KROW(j) ((j) < base ? (j) : base + ANC(t, (j) - base) - wf)
#endif
  if (j0 < j1) {
    // slot u (u < D) holds key j0 + u + D g; kr_u is the cache row of the key its next refill reads (clamped to the
    // slice). Named registers a slot, each guarded by the constant u < D: no private arrays.
    ushort8 k0_0, k1_0, v0_0, v1_0, k0_1, k1_1, v0_1, v1_1, k0_2, k1_2, v0_2, v1_2, k0_3, k1_3, v0_3, v1_3;
    long kr_0, kr_1, kr_2, kr_3;
#define AP_PRO(u)                                                               \
  if (u < D) {                                                                  \
    AP_LOAD(KROW(min(j0 + u, j1 - 1)), k0_##u, k1_##u, v0_##u, v1_##u);         \
    kr_##u = KROW(min(j0 + u + D, j1 - 1));                                     \
  }
#define AP_STEP(u)                                                              \
  if (u < D) {                                                                  \
    const ushort8 a0 = k0_##u, a1 = k1_##u, b0 = v0_##u, b1 = v1_##u;           \
    AP_LOAD(kr_##u, k0_##u, k1_##u, v0_##u, v1_##u); /* key j + u + D, or the slice's last key again */ \
    kr_##u = KROW(min(j + u + 2 * D, j1 - 1));                                  \
    ap_key(q, o, m, l, a0, a1, b0, b1, scale, qpg);                             \
  }
#define AP_REM(u) \
  if (u < D && j + u < j1) ap_key(q, o, m, l, k0_##u, k1_##u, v0_##u, v1_##u, scale, qpg);
    AP_PRO(0) AP_PRO(1) AP_PRO(2) AP_PRO(3)
    int j = j0;
    for (; j + D <= j1; j += D) {
      AP_STEP(0) AP_STEP(1) AP_STEP(2) AP_STEP(3)
    }
    AP_REM(0) AP_REM(1) AP_REM(2) AP_REM(3)
#undef AP_PRO
#undef AP_STEP
#undef AP_REM
  }
#undef KROW
  for (int a = 0; a < Q27_QPG; a++) if (a < qpg) {
    const long ob = ((long)t * Q27_AQ + qh0 + a) * NS + sp;
    if (lane == 0) {
      PM[ob] = m[a];
      PL[ob] = l[a];
    }
    for (int i = 0; i < 16; i++) PO[ob * 256 + i * 16 + lane] = o[a][i];
  }
}
#undef AP_LOAD

#define ATTN_DECODE_P(NAME, D, QPG)                                                                                     \
  KERNEL(16) void NAME(global const ushort *Q, global const ushort *KC, global const ushort *VC, global float *PM,      \
                       global float *PL, global float *PO, int p0, int NS, float scale, global const int *TREE,         \
                       global const ulong *MT, global const int *POS, int cap QSA_ARGS) {                               \
    attn_slices_p(Q, KC, VC, PM, PL, PO, p0, NS, scale, TREE, MT, POS, cap, D, QPG QSA_PASS);                           \
  }
ATTN_DECODE_P(attn_decode_p1, 1, Q27_QPG)
ATTN_DECODE_P(attn_decode_p2, 2, Q27_QPG)
ATTN_DECODE_P(attn_decode_p3, 3, Q27_QPG)
// a head a sub-group (grid y Q27_AKV x Q27_GQA): half the arithmetic a key, twice the sub-groups, and room for 4 slots
ATTN_DECODE_P(attn_decode_p1h, 1, 1)
ATTN_DECODE_P(attn_decode_p2h, 2, 1)
ATTN_DECODE_P(attn_decode_p3h, 3, 1)
ATTN_DECODE_P(attn_decode_p4h, 4, 1)
#undef ATTN_DECODE_P

// attn_decode_wg<H> (Q4_ATTN_WG=<H>, qwen4_exp TP4): attn_decode's slices -- the same keys, slices, PM / PL / PO and
// attn_merge -- with a slice's work spread over one work-group of sub-groups for H query heads, instead of one
// sub-group a head walking the slice's 256 keys one after another (latency-bound: ~4 keys' loads in flight a sub-group,
// each K / V row re-read by every head). Why the bits cannot move: in attn_decode's key loop only l = l * al + p and
// o = o * al + p * v round serially. The running max m_j = fmax(m_{j-1}, s_j) is a prefix max, exact in any grouping
// (fmax returns one of its inputs; a NaN is skipped either way), and al_j = exp(m_{j-1} - m_j), p_j = exp(s_j - m_j)
// are functions of (m_{j-1}, m_j, s_j) alone. So, per (slice, H heads, row):
//   1. scores: sub-group g scores keys g, g + NSG, ...: the key's K row read once for the H heads, each head's dot
//      attn_decode_p<D>h's (lane = dims 16 i + lane and 128 + 16 i + lane, the i-order chain from 0.0f,
//      sub_group_reduce_add at SIMD16, then times scale); the key's V row prefetched into the cache, its cache row kept;
//   2. per head (sub-group a < H): the prefix max over the slice (16 keys a row of lanes, a 4-step shuffle scan, the
//      carry of the earlier rows), then al_j and p_j with attn_decode's expressions, into local memory;
//   3. the recurrences in key order from attn_decode's init (o = 0, l = 0, m = -inf): sub-group g < NSG - 1 holds dims
//      16 DPL g + 16 i + lane (i < DPL) of o for the H heads, o = o * al + p * v key by key; the last sub-group runs
//      l = l * al + p for the H heads. FP_CONTRACT is off (this file), so each is a mul, a mul and an add as in 4h.
// The one value that may differ in its bits is a zero's sign in m (fmax(-0, +0) keeps its first operand), and it only
// reaches exp(x - m) (exp(+-0) = 1) and PM (attn_merge takes exp(PM - max)): no output bit. int8 caches (cap > 0) are
// not covered (the TP4 hosts never pass one). Grid (NS, Q27_AKV x Q27_GQA / H, rows); 16 (16 / DPL + 1) work-items.
#if defined(Q27_QSA) && Q27_GQA == 6
static inline void attn_wg(global const ushort *Q, global const ushort *KC, global const ushort *VC, global float *PM,
                           global float *PL, global float *PO, int p0, int NS, float scale, global const int *TREE,
                           global const ulong *MT, global const int *POS, local float *SP, local float *AL,
                           local int *KR, local float *MF, const int H, const int DPL QSA_ARGS) {
  const int NSG = 16 / DPL + 1, parts = Q27_GQA / H;
  const int sp = get_group_id(0), hk = get_group_id(1) / parts, t = get_group_id(2);
  const int lane = get_sub_group_local_id(), g = get_sub_group_id();
  const int qh0 = hk * Q27_GQA + (get_group_id(1) % parts) * H;
  int base = p0, wf = 0;
  if (MT) {
    KC = (global const ushort *)MT[t * 8];
    VC = (global const ushort *)MT[t * 8 + 1];
    wf = (int)MT[t * 8 + 6];
    base = TREE ? POS[wf] : 0x7fffffff;
  }
  int last = MT ? POS[t] : p0 + DEPTH(t);
  const bool sparse = SPR && SPR[t];
  if (sparse) last = NKR[t] - 1;
  const int j0 = sp * SPLIT, n = min(j0 + SPLIT, last + 1) - j0; // keys of this slice (<= 0: none)
#define KROW(j) (sparse ? (long)IDS[(long)t * QSA_IDW + (j)] : ((j) < base ? (j) : base + ANC(t, (j) - base) - wf))
  // 1. scores
  {
    float q[Q27_GQA][16];
    __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) if (a < H)
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++)
        q[a][i] = bf2f(Q[((long)t * Q27_AQ + qh0 + a) * 256 + i * 16 + lane]);
    for (int k0 = g; k0 < n; k0 += 4 * NSG) {
      ushort8 ka[4], kb[4];
      int kr[4];
      __attribute__((opencl_unroll_hint)) for (int u = 0; u < 4; u++) {
        kr[u] = (int)KROW(j0 + min(k0 + u * NSG, n - 1)); // past the slice: its last key again, never used
        const long r_ = ((long)kr[u] * Q27_AKV + hk) * 256;
        ka[u] = intel_sub_group_block_read_us8(KC + r_);
        kb[u] = intel_sub_group_block_read_us8(KC + r_ + 128);
        intel_sub_group_block_prefetch_us8(VC + r_);
        intel_sub_group_block_prefetch_us8(VC + r_ + 128);
      }
      __attribute__((opencl_unroll_hint)) for (int u = 0; u < 4; u++) {
        const int idx = k0 + u * NSG;
        if (idx < n) {
          __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) if (a < H) {
            float d = 0.0f;
            for (int i = 0; i < 8; i++) d += q[a][i] * bf2f(ka[u][i]);
            for (int i = 0; i < 8; i++) d += q[a][8 + i] * bf2f(kb[u][i]);
            const float s = sub_group_reduce_add(d) * scale;
            if (lane == 0) SP[a * SPLIT + idx] = s;
          }
          if (lane == 0) KR[idx] = kr[u];
        }
      }
    }
  }
#undef KROW
  barrier(CLK_LOCAL_MEM_FENCE);
  // 2. the prefix max and al, p (p over the score, in place)
  if (g < H) {
    const int a = g;
    float carry = -INFINITY; // m before the row: attn_decode's m at the row's first key
    for (int r0 = 0; r0 < n; r0 += 16) {
      const int idx = r0 + lane;
      const float s = idx < n ? SP[a * SPLIT + idx] : -INFINITY;
      float inc = s;
      __attribute__((opencl_unroll_hint)) for (int dd = 1; dd < 16; dd <<= 1) {
        const float y = intel_sub_group_shuffle(inc, (uint)max(lane - dd, 0));
        if (lane >= dd) inc = fmax(inc, y);
      }
      const float prv = intel_sub_group_shuffle(inc, (uint)max(lane - 1, 0));
      const float mn = fmax(carry, inc);                     // m after key idx
      const float m = lane == 0 ? carry : fmax(carry, prv);  // m before it
      if (idx < n) {
        AL[a * SPLIT + idx] = exp(m - mn);
        SP[a * SPLIT + idx] = exp(s - mn);
      }
      carry = fmax(carry, sub_group_broadcast(inc, 15));
    }
    if (lane == 0) MF[a] = carry;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // 3. the recurrences, key by key
  if (g < NSG - 1) {
    const int dim0 = g * 16 * DPL;
    float o[Q27_GQA][4];
    __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++)
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 4; i++) o[a][i] = 0.0f;
    for (int r0 = 0; r0 < n; r0 += 16) {
      const int idx = min(r0 + lane, n - 1);
      const int krl = KR[idx];
      float alr[Q27_GQA], pr[Q27_GQA];
      __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) if (a < H) {
        alr[a] = AL[a * SPLIT + idx];
        pr[a] = SP[a * SPLIT + idx];
      }
      ushort vv[16][4];
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 16; k++) {
        const global ushort *vp = VC + ((long)sub_group_broadcast(krl, k) * Q27_AKV + hk) * 256 + dim0;
        if (DPL == 4) {
          const ushort4 x = intel_sub_group_block_read_us4(vp);
          vv[k][0] = x.s0; vv[k][1] = x.s1; vv[k][2] = x.s2; vv[k][3] = x.s3;
        } else if (DPL == 2) {
          const ushort2 x = intel_sub_group_block_read_us2(vp);
          vv[k][0] = x.s0; vv[k][1] = x.s1;
        } else vv[k][0] = intel_sub_group_block_read_us(vp);
      }
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 16; k++) if (r0 + k < n) {
        __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) if (a < H) {
          const float al = sub_group_broadcast(alr[a], k), p = sub_group_broadcast(pr[a], k);
          __attribute__((opencl_unroll_hint)) for (int i = 0; i < 4; i++) if (i < DPL)
            o[a][i] = o[a][i] * al + p * bf2f(vv[k][i]);
        }
      }
    }
    __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) if (a < H) {
      const long ob = ((long)t * Q27_AQ + qh0 + a) * NS + sp;
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 4; i++) if (i < DPL)
        PO[ob * 256 + dim0 + 16 * i + lane] = o[a][i];
    }
  } else {
    float l[Q27_GQA];
    __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) l[a] = 0.0f;
    for (int r0 = 0; r0 < n; r0 += 16) {
      const int idx = min(r0 + lane, n - 1);
      float alr[Q27_GQA], pr[Q27_GQA];
      __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) if (a < H) {
        alr[a] = AL[a * SPLIT + idx];
        pr[a] = SP[a * SPLIT + idx];
      }
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 16; k++) if (r0 + k < n) {
        __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) if (a < H) {
          const float al = sub_group_broadcast(alr[a], k), p = sub_group_broadcast(pr[a], k);
          l[a] = l[a] * al + p;
        }
      }
    }
    __attribute__((opencl_unroll_hint)) for (int a = 0; a < Q27_GQA; a++) if (a < H) {
      const long ob = ((long)t * Q27_AQ + qh0 + a) * NS + sp;
      if (lane == 0) {
        PM[ob] = MF[a];
        PL[ob] = l[a];
      }
    }
  }
}

#define ATTN_DECODE_WG(NAME, H, DPL)                                                                                    \
  KERNEL(16 * (16 / DPL + 1)) void NAME(global const ushort *Q, global const ushort *KC, global const ushort *VC,       \
                                        global float *PM, global float *PL, global float *PO, int p0, int NS,           \
                                        float scale, global const int *TREE, global const ulong *MT,                   \
                                        global const int *POS, int cap QSA_ARGS) {                                      \
    local float SP[H * SPLIT], AL[H * SPLIT], MF[H];                                                                    \
    local int KR[SPLIT];                                                                                                \
    attn_wg(Q, KC, VC, PM, PL, PO, p0, NS, scale, TREE, MT, POS, SP, AL, KR, MF, H, DPL QSA_PASS);                      \
  }
ATTN_DECODE_WG(attn_decode_wg6, 6, 1)
ATTN_DECODE_WG(attn_decode_wg3, 3, 2)
ATTN_DECODE_WG(attn_decode_wg2, 2, 4)
#undef ATTN_DECODE_WG
#endif // Q27_QSA && Q27_GQA == 6
#endif // Q27_QPG <= 2

// Merge of the slices, in order: O bf16 [T, Q27_AQ, 256]. One subgroup per (head, row).
KERNEL(16) void attn_merge(global const float *PM, global const float *PL, global const float *PO, global ushort *O,
                           int p0, int NS, global const int *TREE, global const int *POS QSA_ARGS) {
  const int hh = get_group_id(0), t = get_group_id(1), lane = get_sub_group_local_id();
  int used = (POS ? POS[t] : p0 + DEPTH(t)) / SPLIT + 1; // non-empty slices of row t
#ifdef Q27_QSA
  if (SPR && SPR[t]) used = (NKR[t] - 1) / SPLIT + 1;
#endif
  const long base = ((long)t * Q27_AQ + hh) * NS;
  float m = -INFINITY;
  for (int s = 0; s < used; s++) m = fmax(m, PM[base + s]);
  float l = 0.0f, o[16];
  for (int i = 0; i < 16; i++) o[i] = 0.0f;
  for (int s = 0; s < used; s++) {
    const float w = exp(PM[base + s] - m);
    l += PL[base + s] * w;
    for (int i = 0; i < 16; i++) o[i] += PO[(base + s) * 256 + i * 16 + lane] * w;
  }
  for (int i = 0; i < 16; i++) O[((long)t * Q27_AQ + hh) * 256 + i * 16 + lane] = f2bf(o[i] / l);
}

// Commit of a kept path: its K, V rows move to positions p0 + depth in depth order, never overwriting an unread row.
KERNEL(16) void kv_move(global ushort *KC, global ushort *VC, int p0, global const int *PATH, int n, int cap) {
  const int hk = get_group_id(0), lane = get_sub_group_local_id();
  for (int d = 0; d < n; d++) {
    const long src = ((long)(p0 + PATH[d]) * Q27_AKV + hk) * 256, dst = ((long)(p0 + d) * Q27_AKV + hk) * 256;
    if (src == dst) continue;
    if (cap) {                                         // int8: 256 bytes (16 per lane) and the scale
      global uint *k = (global uint *)KC, *v = (global uint *)VC;
      for (int i = 0; i < 4; i++) {
        k[dst / 4 + i * 16 + lane] = k[src / 4 + i * 16 + lane];
        v[dst / 4 + i * 16 + lane] = v[src / 4 + i * 16 + lane];
      }
      if (lane == 0) {
        global float *ks = (global float *)((global char *)KC + (long)cap * Q27_KVROW),
                     *vs = (global float *)((global char *)VC + (long)cap * Q27_KVROW);
        ks[dst / 256] = ks[src / 256];
        vs[dst / 256] = vs[src / 256];
      }
      continue;
    }
    for (int i = 0; i < 16; i++) {
      KC[dst + i * 16 + lane] = KC[src + i * 16 + lane];
      VC[dst + i * 16 + lane] = VC[src + i * 16 + lane];
    }
  }
}

// EXL3 probe (mul1 codebook, docs/recipes/exl3.md): X * W_q over K-tile slices, W_q decoded on the fly from TR.
KERNEL(16) void exl3_gemv(global const ushort *TR, global const half *X, global float *Y, int K, int N, int T, int bits,
                          int kslices) {
  // the tile is read once per subgroup and distributed by shuffle, like the activations of its 16 K rows
  const int nt = get_group_id(0), ks = get_group_id(1), lane = get_sub_group_local_id();
  const int per = K / 16 / kslices, kt0 = ks * per, R = 256 * bits, nw = 8 * bits;
  const float c1 = (float)as_half((ushort)0x1EEE), c0 = (float)as_half((ushort)0xC931);
  float acc0[8], acc1[8];
  for (int t = 0; t < 8; t++) acc0[t] = acc1[t] = 0.0f;
  for (int kt = kt0; kt < kt0 + per; kt++) {
    global const uint *tw = (global const uint *)(TR + ((long)kt * (N / 16) + nt) * 16 * bits);
    const uint r0 = tw[lane], r1 = lane + 16 < nw ? tw[lane + 16] : 0u;
    float xr[8];
    for (int t = 0; t < 8; t++) xr[t] = t < T ? (float)X[(long)t * K + kt * 16 + lane] : 0.0f;
    __attribute__((opencl_unroll_hint))
    for (int v = 0; v < 16; v++) {
      const int p = lane * 16 + v;
      int a = (p + 1) * bits - 16;
      a += a < 0 ? R : 0;
      const int wi = a >> 5, wj = wi + 1 == nw ? 0 : wi + 1, sh = a & 31;
      const uint w0a = sub_group_shuffle(r0, wi & 15), w0b = sub_group_shuffle(r1, wi & 15);
      const uint w1a = sub_group_shuffle(r0, wj & 15), w1b = sub_group_shuffle(r1, wj & 15);
      const uint w0 = wi < 16 ? w0a : w0b, w1 = wj < 16 ? w1a : w1b;
      const uint hi = sh ? (w0 << sh) | (w1 >> (32 - sh)) : w0; // the 32 bits starting at bit a
      const uint s = hi >> 16;
      const uint xx = s * 0x83DCD12Du;
      const uint bs = (xx & 0x00FF00FFu) + ((xx >> 8) & 0x00FF00FFu);
      const float w = (float)(1024u + (bs & 0xFFFFu) + (bs >> 16)) * c1 + c0;
      const int l = p >> 3, j = p & 7, row = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1);
      for (int t = 0; t < 8; t++) {
        if (t >= T) break;
        const float xv = sub_group_shuffle(xr[t], row);
        if (j >> 2) acc1[t] += xv * w; else acc0[t] += xv * w;
      }
    }
  }
  for (int t = 0; t < T && t < 8; t++) {
    const float a0 = acc0[t] + sub_group_shuffle_xor(acc0[t], 1), a1 = acc1[t] + sub_group_shuffle_xor(acc1[t], 1);
    if ((lane & 1) == 0) {
      const long base = ((long)ks * T + t) * N + nt * 16 + lane / 2;
      Y[base] = a0;
      Y[base + 8] = a1;
    }
  }
}

// Prompt attention holds Q27_GQA query heads of one K/V head. GQA 6 is the 27B image. attn_prompt8 stays at GQA 6.
#if Q27_GQA == 6 || Q27_GQA == 8
// Prompt attention (FlashAttention-2 on bf16 DPAS), causal, 256-wide heads; fixed key order, so a row's bits ignore T.
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void attn_prompt(global const ushort *Q, global const ushort *KC, global const ushort *VC, global ushort *O,
                        int p0, int T, float scale) {
  local ushort P[Q27_GQA * 8 * 128];                         // A tiles: (tile of 8 queries, 16 keys), r × 16 + lane
#if Q27_GQA == 6
  local float MX[3][2][16], SM[3][2][16], A[48];
#elif Q27_GQA == 8
  local float MX[Q27_GQA / 2][2][16], SM[Q27_GQA / 2][2][16], A[Q27_GQA * 8];
#endif
  const int t0 = get_group_id(0) * 8, hk = get_group_id(1), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int nkeys = p0 + min(t0 + 7, T - 1) + 1;
  const bool qk = sg < Q27_GQA;
  const int g = sg / 2, kh = sg % 2;
  const int tq = lane % 8, hq = 2 * g + lane / 8;      // the lane's query: token t0 + tq, head Q27_GQA hk + hq
  const int qpos = p0 + t0 + tq;
  const bool qok = t0 + tq < T;
  global const uint *qrow = (global const uint *)(Q + ((long)(t0 + tq) * Q27_AQ + hk * Q27_GQA + hq) * 256);
  const float sl = scale * M_LOG2E_F;
  float8 o[Q27_GQA][2];
  for (int i = 0; i < Q27_GQA; i++) o[i][0] = o[i][1] = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (int k0 = 0; k0 < nkeys; k0 += 128) {
    if (qk) {
      const int kb = k0 + kh * 64;                   // the 64 keys of this subgroup
      float8 s[8];
      for (int b = 0; b < 8; b++) s[b] = 0.0f;
      for (int ds = 0; ds < 16; ds++) {
        const int8 qb = qok ? as_int8(vload8(0, qrow + ds * 8)) : (int8)(0);
        __attribute__((opencl_unroll_hint))
        for (int h2 = 0; h2 < 2; h2++) {
          ushort ka[32];                               // 32 keys × 16 dimensions: 4 A tiles of 8 keys
          intel_sub_group_2d_block_read_16b_32r16x1c((global void *)(KC + hk * 256), 256 * 2, nkeys, Q27_AKV * 256 * 2,
                                                     (int2)(ds * 16, kb + h2 * 32), ka);
          __attribute__((opencl_unroll_hint))
          for (int b = 0; b < 4; b++) {
            short8 a;
            for (int r = 0; r < 8; r++) a[r] = (short)ka[b * 8 + r];
            s[h2 * 4 + b] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, qb, s[h2 * 4 + b]);
          }
        }
      }
      float mx = -INFINITY;
      __attribute__((opencl_unroll_hint))
      for (int b = 0; b < 8; b++)
        __attribute__((opencl_unroll_hint))
        for (int r = 0; r < 8; r++) {
          const float x = kb + b * 8 + r > qpos ? -INFINITY : s[b][r] * sl;
          s[b][r] = x;
          mx = fmax(mx, x);
        }
      MX[g][kh][lane] = mx;
      barrier(CLK_LOCAL_MEM_FENCE);
      const float mn = fmax(m, fmax(mx, MX[g][kh ^ 1][lane]));
      const float alpha = mn == -INFINITY ? 1.0f : native_exp2(m - mn);
      float sum = 0.0f;
      local ushort *pt = P + (hq * 8) * 128 + tq * 16;
      __attribute__((opencl_unroll_hint))
      for (int b = 0; b < 8; b++)
        __attribute__((opencl_unroll_hint))
        for (int r = 0; r < 8; r++) {
          const float p = mn == -INFINITY ? 0.0f : native_exp2(s[b][r] - mn);
          sum += p;
          const int key = kh * 64 + b * 8 + r;      // within the block
          pt[(key / 16) * 128 + key % 16] = f2bf(p);
        }
      SM[g][kh][lane] = sum;
      if (kh == 0) A[hq * 8 + tq] = alpha;
      m = mn;
      barrier(CLK_LOCAL_MEM_FENCE);
      l = l * alpha + SM[g][0][lane] + SM[g][1][lane];
    } else {
      barrier(CLK_LOCAL_MEM_FENCE);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    __attribute__((opencl_unroll_hint))
    for (int i = 0; i < Q27_GQA; i++)
      __attribute__((opencl_unroll_hint))
      for (int r = 0; r < 8; r++) {
        const float al = A[i * 8 + r];
        o[i][0][r] *= al;
        o[i][1][r] *= al;
      }
    for (int c = 0; c < 8; c++) {
      if (k0 + c * 16 >= nkeys) break;
      short8 pa[Q27_GQA];
      __attribute__((opencl_unroll_hint))
      for (int i = 0; i < Q27_GQA; i++) pa[i] = as_short8(intel_sub_group_block_read_us8(P + (i * 8 + c) * 128));
      __attribute__((opencl_unroll_hint))
      for (int dt = 0; dt < 2; dt++) {
        uint8 vw;
        intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void *)(VC + hk * 256), 256 * 2, nkeys,
                                                             Q27_AKV * 256 * 2, (int2)((sg * 2 + dt) * 16, k0 + c * 16),
                                                             (private uint *)&vw);
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < Q27_GQA; i++) o[i][dt] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[i], as_int8(vw), o[i][dt]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (qk && kh == 0) A[hq * 8 + tq] = 1.0f / l;
  barrier(CLK_LOCAL_MEM_FENCE);
  __attribute__((opencl_unroll_hint))
  for (int i = 0; i < Q27_GQA; i++)
    __attribute__((opencl_unroll_hint))
    for (int r = 0; r < 8; r++) {
      if (t0 + r >= T) break;
      const float inv = A[i * 8 + r];
      global ushort *dst = O + ((long)(t0 + r) * Q27_AQ + hk * Q27_GQA + i) * 256 + sg * 32 + lane;
      dst[0] = f2bf(o[i][0][r] * inv);
      dst[16] = f2bf(o[i][1][r] * inv);
    }
}

#endif // Q27_GQA == 6 || Q27_GQA == 8

#if Q27_GQA == 6
// Prompt attention over the int8 cache: same partitioning as attn_prompt, int8 DPAS for S and fp16 for O += P*V.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void attn_prompt8(global const ushort *Q, global const char *KC, global const char *VC, global ushort *O,
                         int p0, int T, float scale, int cap) {
  local ushort P[6 * 8 * 128];
  local uint QI[3 * 8 * 8 * 16];                       // (group, 32 dimensions, word) × lane: Q in int8, 4 per word
  local float MX[3][2][16], SM[3][2][16], A[48], QS[48];
  const int t0 = get_group_id(0) * 8, hk = get_group_id(1), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int nkeys = p0 + min(t0 + 7, T - 1) + 1;
  const bool qk = sg < 6;
  const int g = sg / 2, kh = sg % 2;
  const int tq = lane % 8, hq = 2 * g + lane / 8;
  const int qpos = p0 + t0 + tq;
  const bool qok = t0 + tq < T;
  global const float *KS = (global const float *)(KC + (long)cap * Q27_KVROW), *VS = (global const float *)(VC + (long)cap * Q27_KVROW);
  if (qk && kh == 0) {                                 // the lane's query, Q in int8
    global const ushort *qrow = Q + ((long)(t0 + tq) * Q27_AQ + hk * 6 + hq) * 256;
    float mq = 0.0f;
    if (qok)
      for (int e = 0; e < 16; e++) {
        const ushort16 x = vload16(e, qrow);
        for (int b = 0; b < 16; b++) mq = fmax(mq, fabs(bf2f(x[b])));
      }
    const float qs = mq > 0.0f ? mq / 127.0f : 1.0f, iq = 1.0f / qs;
    for (int e = 0; e < 16; e++) {                     // 16 dimensions: 4 words
      const ushort16 x = qok ? vload16(e, qrow) : (ushort16)(0);
      for (int j = 0; j < 4; j++) {
        uint u = 0;
        for (int b = 0; b < 4; b++) u |= ((uint)(uchar)(char)rint(bf2f(x[j * 4 + b]) * iq)) << (8 * b);
        const int w = e * 4 + j;
        QI[((g * 8 + w / 8) * 8 + w % 8) * 16 + lane] = u;
      }
    }
    QS[hq * 8 + tq] = qs;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float qsl = qk ? QS[hq * 8 + tq] * scale * M_LOG2E_F : 0.0f;
  float8 o[6][2];
  for (int i = 0; i < 6; i++) o[i][0] = o[i][1] = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (int k0 = 0; k0 < nkeys; k0 += 128) {
    if (qk) {
      const int kb = k0 + kh * 64;
      int8 si[8];
      for (int b = 0; b < 8; b++) si[b] = 0;
      for (int ds = 0; ds < 8; ds++) {                 // steps of 32 dimensions
        const int8 qb = as_int8(intel_sub_group_block_read8(QI + (g * 8 + ds) * 128));
        __attribute__((opencl_unroll_hint))
        for (int h2 = 0; h2 < 2; h2++) {
          ushort ka[32];                               // 32 keys × 32 bytes: 4 A tiles of 8 keys
          intel_sub_group_2d_block_read_16b_32r16x1c((global void *)(KC + hk * 256), 256, nkeys, Q27_AKV * 256,
                                                     (int2)(ds * 16, kb + h2 * 32), ka);
          __attribute__((opencl_unroll_hint))
          for (int b = 0; b < 4; b++) {
            short8 a;
            for (int r = 0; r < 8; r++) a[r] = (short)ka[b * 8 + r];
            si[h2 * 4 + b] = intel_sub_group_i8_i8_matrix_mad_k32(a, qb, si[h2 * 4 + b]);
          }
        }
      }
      float ksc[4];                                    // scales of the 64 keys, 4 per lane
      for (int c = 0; c < 4; c++) {
        const int key = kb + c * 16 + lane;
        ksc[c] = key < nkeys ? KS[(long)key * Q27_AKV + hk] : 0.0f;
      }
      float8 s[8];
      float mx = -INFINITY;
      __attribute__((opencl_unroll_hint))
      for (int b = 0; b < 8; b++)
        __attribute__((opencl_unroll_hint))
        for (int r = 0; r < 8; r++) {
          const int kk = b * 8 + r;
          const float ks = sub_group_broadcast(ksc[kk / 16], kk % 16);
          const float x = kb + kk > qpos ? -INFINITY : (float)si[b][r] * ks * qsl;
          s[b][r] = x;
          mx = fmax(mx, x);
        }
      MX[g][kh][lane] = mx;
      barrier(CLK_LOCAL_MEM_FENCE);
      const float mn = fmax(m, fmax(mx, MX[g][kh ^ 1][lane]));
      const float alpha = mn == -INFINITY ? 1.0f : native_exp2(m - mn);
      float vsc[4];
      for (int c = 0; c < 4; c++) {
        const int key = kb + c * 16 + lane;
        vsc[c] = key < nkeys ? VS[(long)key * Q27_AKV + hk] : 0.0f;
      }
      float sum = 0.0f;
      local ushort *pt = P + (hq * 8) * 128 + tq * 16;
      __attribute__((opencl_unroll_hint))
      for (int b = 0; b < 8; b++)
        __attribute__((opencl_unroll_hint))
        for (int r = 0; r < 8; r++) {
          const int kk = b * 8 + r;
          const float p = mn == -INFINITY ? 0.0f : native_exp2(s[b][r] - mn);
          sum += p;
          const int key = kh * 64 + kk;
          pt[(key / 16) * 128 + key % 16] = as_ushort(convert_half(p * sub_group_broadcast(vsc[kk / 16], kk % 16)));
        }
      SM[g][kh][lane] = sum;
      if (kh == 0) A[hq * 8 + tq] = alpha;
      m = mn;
      barrier(CLK_LOCAL_MEM_FENCE);
      l = l * alpha + SM[g][0][lane] + SM[g][1][lane];
    } else {
      barrier(CLK_LOCAL_MEM_FENCE);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    __attribute__((opencl_unroll_hint))
    for (int i = 0; i < 6; i++)
      __attribute__((opencl_unroll_hint))
      for (int r = 0; r < 8; r++) {
        const float al = A[i * 8 + r];
        o[i][0][r] *= al;
        o[i][1][r] *= al;
      }
    for (int c2 = 0; c2 < 4; c2++) {                   // 32 keys at a time
      if (k0 + c2 * 32 >= nkeys) break;
      __attribute__((opencl_unroll_hint))
      for (int dt = 0; dt < 2; dt++) {
        uint w8[8];                                    // lane: dimension 16 (2 sg + dt) + lane; word j: keys 4j … 4j + 3
        intel_sub_group_2d_block_read_transform_8b_32r16x1c((global void *)(VC + hk * 256), 256, nkeys, Q27_AKV * 256,
                                                            (int2)((sg * 2 + dt) * 16, k0 + c2 * 32), w8);
        __attribute__((opencl_unroll_hint))
        for (int hc = 0; hc < 2; hc++) {               // 16 keys: 8 fp16 pairs (keys 2j, 2j + 1), int8 → fp16 exact
          uint8 vw;
          __attribute__((opencl_unroll_hint))
          for (int j = 0; j < 4; j++) {
            const half4 h = convert_half4(as_char4(w8[hc * 4 + j]));
            vw[2 * j] = as_uint(h.s01);
            vw[2 * j + 1] = as_uint(h.s23);
          }
          __attribute__((opencl_unroll_hint))
          for (int i = 0; i < 6; i++) {
            const short8 pa = as_short8(intel_sub_group_block_read_us8(P + (i * 8 + c2 * 2 + hc) * 128));
            o[i][dt] = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(vw), o[i][dt]);
          }
        }
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (qk && kh == 0) A[hq * 8 + tq] = 1.0f / l;
  barrier(CLK_LOCAL_MEM_FENCE);
  __attribute__((opencl_unroll_hint))
  for (int i = 0; i < 6; i++)
    __attribute__((opencl_unroll_hint))
    for (int r = 0; r < 8; r++) {
      if (t0 + r >= T) break;
      const float inv = A[i * 8 + r];
      global ushort *dst = O + ((long)(t0 + r) * Q27_AQ + hk * 6 + i) * 256 + sg * 32 + lane;
      dst[0] = f2bf(o[i][0][r] * inv);
      dst[16] = f2bf(o[i][1][r] * inv);
    }
}
#endif // Q27_GQA == 6

#if defined(Q27_QSA) && Q27_GQA <= 8
// attn_pf: attn_decode's slices for a prompt chunk's rows on the XMX (qwen4_exp TP4, Q4_PF_ATTN). The same work split
// and outputs as attn_decode (a row's keys -- its indexer's IDS[t][0, NKR) when SPR[t], else 0..POS[t] -- in SPLIT-key
// slices, PM / PL / PO a (row, head, slice), merged by attn_merge unchanged), but a slice is one work-group of two
// sub-groups that hold all Q27_GQA heads of the K/V head at once, so each key's K and V rows are read once a row
// instead of once a query part (attn_decode's QPARTS sub-groups each re-read them), and the products run as bf16
// DPAS instead of a serial FMA chain a key:
//   S = Q K^T: a tile of 16 keys; M = the heads (padded to 8, the pad rows zero), N = the keys, K = the dims. Sub-group
//     hf holds dims [128 hf, 128 hf + 128) of Q (the A operand, lane = dim) and gathers each lane's own key's 32-byte
//     dim pairs (the B operand: lane = key, so the indexer's scattered rows load as plain per-lane reads). Each 16-dim
//     DPAS starts from zero and the eight partials add in fp32 (qsa_scores_x2's form), then the two halves' partials
//     add through local memory (a + b == b + a, so both sub-groups hold the same bits) and scale.
//   softmax: per head, the tile's max over the lanes (sub_group_reduce_max), max-subtracted exp() in fp32, the running
//     max and a per-lane fp32 partial of l rescaled by exp(m_old - m_new) a tile (not a key); l = the lanes' sum.
//   O += P V: P comes out of the scores in the A layout (lane = key), V is the B operand (lane = dim, key pairs packed
//     from 16 uniform block reads of the gathered rows). P is split into NP bf16 pieces, a DPAS each (the high one
//     from zero, the small ones chained), added in fp32: NP = 3 is P exactly (24 significand bits = 8 + 8 + 8, so
//     every product p v is exact in fp32), NP = 2 P to ~16 bits, NP = 1 bf16 P (FlashAttention's form). O stays
//     fp32 (lane = dim), rescaled a tile.
// Every sum is fp32 and every exp max-subtracted, but the order differs from attn_decode's key-serial chain: CPU-gated.
// Grid (NS, Q27_AKV, rows), 32 work-items; MT and POS required (the multi-stream form attnCard passes), cap 0 only.
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#define PF_HALF 128
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(32, 1, 1)))
kernel void attn_pf(global const ushort *Q, global float *PM, global float *PL, global float *PO, int NS, float scale,
                    global const ulong *MT, global const int *POS, global const int *IDS, global const int *NKR,
                    global const int *SPR, int NP) {
  local float XS[2][2][8][16]; // (tile parity, sub-group, head, lane): the halves' score partials
  const int sp = get_group_id(0), hk = get_group_id(1), t = get_group_id(2);
  const int lane = get_sub_group_local_id(), hf = get_sub_group_id(), d0 = hf * PF_HALF, qh0 = hk * Q27_GQA;
  global const ushort *KC = (global const ushort *)MT[t * 8];
  global const ushort *VC = (global const ushort *)MT[t * 8 + 1];
  const bool sparse = SPR && SPR[t];
  const int last = sparse ? NKR[t] - 1 : POS[t];
  const int j0 = sp * SPLIT, j1 = min(j0 + SPLIT, last + 1);
  short8 qa[8]; // A tiles of Q: chunk c = dims d0 + 16 c + lane, register m = head
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 8; c++)
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++)
      qa[c][m] = m < Q27_GQA ? as_short(Q[((long)t * Q27_AQ + qh0 + m) * 256 + d0 + c * 16 + lane]) : (short)0;
  float8 o[8]; // O: chunk c = dims d0 + 16 c + lane, register m = head
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 8; c++) o[c] = (float8)(0.0f);
  float8 mr = (float8)(-INFINITY), ls = (float8)(0.0f); // per head: the running max, this lane's part of l
  int par = 0;
  for (int jt = j0; jt < j1; jt += 16, par ^= 1) {
    const int jl = min(jt + lane, j1 - 1); // a lane past the slice re-reads its last key (a written row), masked
    const int kr = sparse ? IDS[(long)t * QSA_IDW + jl] : jl;
    global const uint *kp = (global const uint *)(KC + ((long)kr * Q27_AKV + hk) * 256 + d0);
    float8 s = (float8)(0.0f);
    __attribute__((opencl_unroll_hint)) for (int c = 0; c < 8; c++)
      s += intel_sub_group_bf16_bf16_matrix_mad_k16(qa[c], as_int8(vload8(c, kp)), (float8)(0.0f));
    ushort8 vr[16]; // key k's V row at this half: lane = dim, element c = dims d0 + 16 c + lane
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 16; k++)
      vr[k] = intel_sub_group_block_read_us8(VC + ((long)sub_group_broadcast(kr, k) * Q27_AKV + hk) * 256 + d0);
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) XS[par][hf][m][lane] = s[m];
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool live = jt + lane < j1;
    float8 al = (float8)(1.0f), p = (float8)(0.0f);
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < Q27_GQA; m++) {
      const float x = live ? (s[m] + XS[par][hf ^ 1][m][lane]) * scale : -INFINITY;
      const float mn = fmax(mr[m], sub_group_reduce_max(x)); // finite: lane 0 is always live
      al[m] = exp(mr[m] - mn);
      p[m] = exp(x - mn);
      ls[m] = ls[m] * al[m] + p[m];
      mr[m] = mn;
    }
    // P in NP bf16 pieces (pad heads zero): ph + pm + pl == p exactly at NP = 3
    short8 ph, pm, pl;
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) {
      const ushort h = f2bf(p[m]);
      const float r1 = p[m] - bf2f(h);
      const ushort u = f2bf(r1);
      ph[m] = as_short(h);
      pm[m] = as_short(u);
      pl[m] = as_short(f2bf(r1 - bf2f(u)));
    }
    __attribute__((opencl_unroll_hint)) for (int c = 0; c < 8; c++) {
      int8 vb; // B: lane = dim, word i = keys (2i, 2i + 1)
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++)
        vb[i] = as_int((uint)vr[2 * i][c] | ((uint)vr[2 * i + 1][c] << 16));
      // the high piece's DPAS from zero; the two small pieces (|pm v + pl v| <= 2^-8 |p v|) chained in one DPAS
      // accumulator, then added in fp32
      float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(ph, vb, (float8)(0.0f));
      if (NP > 2) d += intel_sub_group_bf16_bf16_matrix_mad_k16(pm, vb, intel_sub_group_bf16_bf16_matrix_mad_k16(pl, vb, (float8)(0.0f)));
      else if (NP > 1) d += intel_sub_group_bf16_bf16_matrix_mad_k16(pm, vb, (float8)(0.0f));
      o[c] = o[c] * al + d;
    }
  }
  __attribute__((opencl_unroll_hint)) for (int m = 0; m < Q27_GQA; m++) {
    const long base = ((long)t * Q27_AQ + qh0 + m) * NS + sp;
    const float l = sub_group_reduce_add(ls[m]);
    if (hf == 0 && lane == 0) {
      PM[base] = mr[m];
      PL[base] = l;
    }
    __attribute__((opencl_unroll_hint)) for (int c = 0; c < 8; c++) PO[base * 256 + d0 + c * 16 + lane] = o[c][m];
  }
}
#undef PF_HALF
#endif // Q27_QSA && Q27_GQA <= 8

#include "decode_prefix.cl"

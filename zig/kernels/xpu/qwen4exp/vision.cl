// Flash-Next's image tower (the Qwen3-VL ViT: 27 blocks of 1,152, 16 heads of 72, MLP 4,304, a 2 x 2 merger to
// 2,560) on the XPU: the kernels between its GEMMs (the GEMMs are the tile GEMMs over bf16 / MXFP8 weights).
// The residual stream is f32 [n][1152]; GEMM inputs fp16 hi / lo pairs (the reference: tools/fn_ref/vision_ref.py, fp32).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define VD 1152
#define VH 16
#define VHD 72
#define VRH 36 // rotate_half's half, and the axial table's width (18 h + 18 w frequencies)

static inline float bf2f(ushort v) { return as_float((uint)v << 16); }
static inline ushort f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); }

// The GEMM inputs are fp16 pairs: a value x goes in as hi = fp16(x) in row r and lo = fp16(x - hi) in row r + n (the
// GEMM runs over 2n rows, the same weights), and every consumer adds its two output rows in f32: the products of a
// ~22-bit input. One fp16 rounding of the inputs alone was rel L2 6.6e-3 against the fp32 reference (most of it the
// patch rows), split 2.5e-6 (tools/fn_ref/vision_prec.py, CPU emulation). f2h: f32 -> fp16 storage bits.
static inline ushort f2h(float f) { return as_ushort(convert_half_rte(f)); }
static inline float h2f(ushort h) { return (float)as_half(h); }
// a GEMM input value as its hi / lo pair: Y[i] and Y[i + off]
static inline void put2(global ushort *Y, long i, long off, float x) {
  const ushort hi = f2h(x);
  Y[i] = hi;
  Y[i + off] = f2h(x - h2f(hi));
}
// f32 -> fp16 pairs (the patch rows: n values, the lo half at n)
__attribute__((reqd_work_group_size(256, 1, 1))) kernel void vis_to_bf16(global const float *X, global ushort *Y, int n) {
  const int i = get_global_id(0);
  if (i < n) put2(Y, i, n, X[i]);
}
// bf16 weights -> fp16 (once at load: the patch embedding)
__attribute__((reqd_work_group_size(256, 1, 1))) kernel void vis_bf_to_h(global const ushort *X, global ushort *Y, int n) {
  const int i = get_global_id(0);
  if (i < n) Y[i] = f2h(bf2f(X[i]));
}

// X[p] = patch GEMM row (hi + lo) + bias + sum of the 4 bilinear taps of the 48 x 48 position table (weights TAPW)
__attribute__((reqd_work_group_size(256, 1, 1))) kernel void vis_embed(global const float *Y, global const ushort *BIAS,
                                                                       global const ushort *TAB, global const int *TAPS,
                                                                       global const float *TAPW, global float *X) {
  const int p = get_group_id(0);
  const long lo = (long)get_num_groups(0) * VD;
  for (int c = get_local_id(0); c < VD; c += 256) {
    float pe = 0.0f;
    for (int t = 0; t < 4; t++) pe += bf2f(TAB[(long)TAPS[p * 4 + t] * VD + c]) * TAPW[p * 4 + t];
    const long o = (long)p * VD + c;
    X[o] = ((Y[o] + Y[o + lo]) + bf2f(BIAS[c])) + pe;
  }
}

// LayerNorm (eps 1e-6, weight and bias) of f32 rows of width W into fp16 pairs (lo rows after all n); a work-group a row
__attribute__((reqd_work_group_size(256, 1, 1))) kernel void vis_ln(global const float *X, global const ushort *G,
                                                                    global const ushort *B, global ushort *Y, int W) {
  local float red[256];
  const int r = get_group_id(0), t = get_local_id(0);
  global const float *x = X + (long)r * W;
  float s = 0.0f;
  for (int c = t; c < W; c += 256) s += x[c];
  red[t] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) {
    if (t < o) red[t] += red[t + o];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float mean = red[0] / W;
  barrier(CLK_LOCAL_MEM_FENCE);
  float v = 0.0f;
  for (int c = t; c < W; c += 256) {
    const float d = x[c] - mean;
    v += d * d;
  }
  red[t] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) {
    if (t < o) red[t] += red[t + o];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float rs = rsqrt(red[0] / W + 1e-6f);
  const long lo = (long)get_num_groups(0) * W;
  for (int c = t; c < W; c += 256) put2(Y, (long)r * W + c, lo, (x[c] - mean) * rs * bf2f(G[c]) + bf2f(B[c]));
}

// The qkv GEMM's rows (f32 [2n][3 x 1152], hi + lo) + bias into head-major Q, K, V (f32 [16][n][72]), q and k rotated by the
// axial rope: dim d's frequency is INV[d % 18] at the patch's h (d % 36 < 18) or w; rotate_half over 36 + 36.
__attribute__((reqd_work_group_size(128, 1, 1))) kernel void vis_qkv_rope(global const float *QKV, global const ushort *BIAS,
                                                                         global const int *POS, global const float *INV,
                                                                         global float *Q, global float *K, global float *V, int n) {
  const int p = get_group_id(0), h = get_group_id(1), d = get_local_id(0);
  if (d >= VHD) return;
  global const float *row = QKV + (long)p * 3 * VD, *rlo = row + (long)n * 3 * VD;
  const int dd = d % VRH;
  const float ang = (float)(dd < 18 ? POS[p * 2] : POS[p * 2 + 1]) * INV[dd % 18];
  const float c = cos(ang), s = sin(ang);
  const int o = h * VHD + d, op = h * VHD + (d < VRH ? d + VRH : d - VRH);
  const float qx = (row[o] + rlo[o]) + bf2f(BIAS[o]), qp = (row[op] + rlo[op]) + bf2f(BIAS[op]);
  const float kx = (row[VD + o] + rlo[VD + o]) + bf2f(BIAS[VD + o]), kp = (row[VD + op] + rlo[VD + op]) + bf2f(BIAS[VD + op]);
  const float rq = d < VRH ? -qp : qp, rk = d < VRH ? -kp : kp;
  const long at = ((long)h * n + p) * VHD + d;
  Q[at] = qx * c + rq * s;
  K[at] = kx * c + rk * s;
  V[at] = (row[2 * VD + o] + rlo[2 * VD + o]) + bf2f(BIAS[2 * VD + o]);
}

// Full attention over one image's n patches: a sub-group a (query, head), the keys in order with a running softmax,
// f32 throughout; O fp16 pairs [2n][1152] (heads concatenated), the proj GEMM's input.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16, 1, 1)))
kernel void vis_attn(global const float *Q, global const float *K, global const float *V, global ushort *O, int n, float scale) {
  const int p = get_group_id(0), h = get_group_id(1), lane = get_sub_group_local_id();
  global const float *q = Q + ((long)h * n + p) * VHD;
  float qv[5], ov[5];
  for (int i = 0; i < 5; i++) {
    const int d = i * 16 + lane;
    qv[i] = d < VHD ? q[d] : 0.0f;
    ov[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  for (int j = 0; j < n; j++) {
    global const float *k = K + ((long)h * n + j) * VHD;
    float s = 0.0f;
    for (int i = 0; i < 5; i++) {
      const int d = i * 16 + lane;
      if (d < VHD) s += qv[i] * k[d];
    }
    s = sub_group_reduce_add(s) * scale;
    const float mn = fmax(m, s), al = exp(m - mn), pw = exp(s - mn);
    l = l * al + pw;
    global const float *v = V + ((long)h * n + j) * VHD;
    for (int i = 0; i < 5; i++) {
      const int d = i * 16 + lane;
      if (d < VHD) ov[i] = ov[i] * al + pw * v[d];
    }
    m = mn;
  }
  for (int i = 0; i < 5; i++) {
    const int d = i * 16 + lane;
    if (d < VHD) put2(O, (long)p * VD + h * VHD + d, (long)n * VD, ov[i] / l);
  }
}

// X[r][c] += (Y hi + lo)[r][c] * SCALE + bias[c] (a projection back into the residual stream; lo rows at TOTAL)
__attribute__((reqd_work_group_size(256, 1, 1))) kernel void vis_bias_res(global const float *Y, global const ushort *BIAS,
                                                                          float scale, global float *X, int N, int total) {
  const int i = get_global_id(0);
  if (i < total) X[i] += (Y[i] + Y[i + total]) * scale + bf2f(BIAS[i % N]);
}

// OUT = act((Y hi + lo) * SCALE + bias) as fp16 pairs: ACT 0 gelu (tanh form, the blocks' MLP), 1 gelu (erf, the merger)
__attribute__((reqd_work_group_size(256, 1, 1))) kernel void vis_bias_gelu(global const float *Y, global const ushort *BIAS,
                                                                           float scale, global ushort *OUT, int N, int total, int ACT) {
  const int i = get_global_id(0);
  if (i >= total) return;
  const float x = (Y[i] + Y[i + total]) * scale + bf2f(BIAS[i % N]);
  float g;
  if (ACT == 0) g = 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  else g = 0.5f * x * (1.0f + erf(x * 0.7071067811865476f));
  put2(OUT, i, total, g);
}

// OUT = (Y hi + lo) * SCALE + bias, f32 (the merger's output rows)
__attribute__((reqd_work_group_size(256, 1, 1))) kernel void vis_bias_out(global const float *Y, global const ushort *BIAS,
                                                                          float scale, global float *OUT, int N, int total) {
  const int i = get_global_id(0);
  if (i < total) OUT[i] = (Y[i] + Y[i + total]) * scale + bf2f(BIAS[i % N]);
}

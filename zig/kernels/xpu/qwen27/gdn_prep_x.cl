// gdn_prep with its arrays indexed by constants (qwen4exp Q4_GDN_PREP=u): gdn_prep's loops bounded by ti / 2 (a
// function of the sub-group) and its column block bj = sub-group put acc, a and tcol in private memory. Here the
// loops run to their constant bounds with the same condition inside, and the column block is spelled out per bj:
// the same statements in the same order on the same values: gdn_prep's bits.
KERNEL_WG(64) void gdn_prep_u(global const ushort *K, global const ushort *V, global const float *G,
                            global const float *BETA, global float *LA, global ushort *WB, global float *U0, int HK,
                            int HV, int NC, int skip) {
  // T = (I + A)^-1 takes the place of A once the inversion is done, saving local memory
  local float as_[CK * CK], la[CK], be[CK], co[CK];
  local float *ts = as_;
  const int c = get_group_id(0), h = get_group_id(1), lane = get_sub_group_local_id(), kh = h / (HV / HK);
  const int sg = get_sub_group_id(), T = NC * CK;
  const global ushort *Kh = K + kh * D, *Vh = V + h * D;
  // Cumulative decay within the chunk (scan in packets of 16, fixed order; subgroup 0).
  float carry = 0.0f;
  for (int b = 0; b < CK / 16 && sg == 0; b++) {
    const int t = c * CK + b * 16 + lane;
    // subnormal or zero g (very strong gate): log g bounded, otherwise −∞ − (−∞) = NaN below; e^−87 < 1e−37
    const float s = sub_group_scan_inclusive_add(fmax(log(G[(long)t * HV + h]), -87.0f)) + carry;
    const float bt = BETA[(long)t * HV + h];
    la[b * 16 + lane] = s;
    be[b * 16 + lane] = bt;
    co[b * 16 + lane] = bt * exp(s);
    LA[((long)h * NC + c) * CK + b * 16 + lane] = s;
    carry = sub_group_broadcast(s, 15);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // A[t, i] = beta_t e^(la_t - la_i) (k_t . k_i), i < t; row tiles {sg, 7 - sg} balance the triangular load.
  for (int w = 0; w < 2 && !(skip & 1); w++) {
    const int ti = w == 0 ? sg : CK / 8 - 1 - sg;
    float8 acc[CK / 16];
    for (int tj = 0; tj < CK / 16; tj++) acc[tj] = 0.0f;
    for (int kk = 0; kk < D / 16; kk++) {
      ushort8 a;
      RD16(Kh, D * 2, T, HK * D * 2, kk * 16, c * CK + ti * 8, a);
#pragma unroll
      for (int tj = 0; tj < CK / 16; tj++)
        if (tj <= ti / 2) {
          uint8 b;
          RDT(Kh, D * 2, T, HK * D * 2, kk * 8, c * CK + tj * 16, b);
          acc[tj] = DPAS(a, b, acc[tj]);
        }
    }
    for (int tj = 0; tj < CK / 16; tj++) {
      const int i = tj * 16 + lane;
      for (int r = 0; r < 8; r++) {
        const int t = ti * 8 + r;
        as_[t * CK + i] = i < t ? be[t] * ((skip & 8) ? 1.0f : exp(la[t] - la[i])) * acc[tj][r] : 0.0f;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // T = (I + A)^-1 by 16 x 16 blocks (unit lower triangular), fixed summation order; L and D are read as broadcasts.
  local float dsm[CK / 16][16 * 16];
  for (int bi = sg; bi == sg && !(skip & 2); bi++) {        // diagonal block bi = subgroup
    float d[16];
#pragma unroll
    for (int r = 0; r < 16; r++) {
      float x = r == lane ? 1.0f : 0.0f;
#pragma unroll
      for (int k = 0; k < r; k++) x -= as_[(bi * 16 + r) * CK + bi * 16 + k] * d[k];
      d[r] = lane <= r ? x : 0.0f;
    }
#pragma unroll
    for (int r = 0; r < 16; r++) dsm[bi][r * 16 + lane] = d[r];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float tcol[CK / 16][16];                           // T_kj, the lane's column, k = bj..3
  // column block bj = subgroup, one copy a constant bj: tcol indexed by constants (gdn_prep: a private array)
#define GPU_TCOL(BJ)                                                                                                   \
  {                                                                                                                    \
    _Pragma("unroll") for (int r = 0; r < 16; r++) tcol[BJ][r] = dsm[BJ][r * 16 + lane];                               \
    _Pragma("unroll") for (int bi = (BJ) + 1; bi < CK / 16; bi++) {                                                    \
      float x[16];                                                                                                     \
      _Pragma("unroll") for (int r = 0; r < 16; r++) x[r] = 0.0f;                                                      \
      _Pragma("unroll") for (int bk = (BJ); bk < bi; bk++)                                                             \
      _Pragma("unroll") for (int k = 0; k < 16; k++) {                                                                 \
        const float tk = tcol[bk][k];                                                                                  \
        _Pragma("unroll") for (int r = 0; r < 16; r++) x[r] += as_[(bi * 16 + r) * CK + bk * 16 + k] * tk;             \
      }                                                                                                                \
      _Pragma("unroll") for (int r = 0; r < 16; r++) {                                                                 \
        float y = 0.0f;                                                                                                \
        _Pragma("unroll") for (int k = 0; k <= r; k++) y -= dsm[bi][r * 16 + k] * x[k];                                \
        tcol[bi][r] = y;                                                                                               \
      }                                                                                                                \
    }                                                                                                                  \
  }
  if (!(skip & 2)) {
    if (sg == 0) GPU_TCOL(0) else if (sg == 1) GPU_TCOL(1) else if (sg == 2) GPU_TCOL(2) else GPU_TCOL(3)
  }
#undef GPU_TCOL
  barrier(CLK_LOCAL_MEM_FENCE);                      // A is no longer read: T is written in its place
  for (int bj = sg; bj == sg && !(skip & 2); bj++) {
#pragma unroll
    for (int bi = 0; bi < CK / 16; bi++)
#pragma unroll
      for (int r = 0; r < 16; r++) ts[(bi * 16 + r) * CK + bj * 16 + lane] = bi < bj ? 0.0f : tcol[bi][r];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // W = (T.diag(beta e^la)).K then U0 = (T.diag(beta)).V; T's column scaling precedes the bf16 rounding of operand A.
  for (int pass = 0; pass < 2 && !(skip & 4); pass++) {
    const local float *sc = pass == 0 ? co : be;
    for (int w = 0; w < 2; w++) {                    // row tiles {sg, 7 − sg}, all columns
      const int ti = w == 0 ? sg : CK / 8 - 1 - sg;
      ushort8 a[CK / 16][3];
#pragma unroll
      for (int q = 0; q < CK / 16; q++)
        if (q <= ti / 2) {
          const float f = sc[q * 16 + lane];
          for (int r = 0; r < 8; r++) SPLIT3(ts[(ti * 8 + r) * CK + q * 16 + lane] * f, a[q][0][r], a[q][1][r], a[q][2][r]);
        }
      float8 acc[D / 16];
      for (int tj = 0; tj < D / 16; tj++) acc[tj] = 0.0f;
#pragma unroll
      for (int q = 0; q < CK / 16; q++)              // T[t][i] = 0 if i > t
        if (q <= ti / 2)
#pragma unroll
        for (int tj = 0; tj < D / 16; tj++) {
          uint8 b;
          if (pass == 0)
            RDV(Kh, D * 2, T, HK * D * 2, tj * 16, c * CK + q * 16, b);
          else
            RDV(Vh, D * 2, T, HV * D * 2, tj * 16, c * CK + q * 16, b);
          acc[tj] = DPAS(a[q][2], b, DPAS(a[q][1], b, DPAS(a[q][0], b, acc[tj])));
        }
      const int row = (c * HV + h) * CK + ti * 8;
      int ew[8];
      for (int r = 0; r < 8 && pass == 0; r++) {
        float m;
        ROWMAX(acc, D / 16, r, m);
        ew[r] = rexp(m);
        if (lane == 0) ((global float *)(WB + 2L * NC * HV * CK * D))[row + r] = (float)ew[r];
      }
      for (int tj = 0; tj < D / 16; tj++) {
        if (pass == 0) {
          ushort8 o[2];
          for (int r = 0; r < 8; r++) SPLIT2(acc[tj][r], ew[r], o[0][r], o[1][r]);
          for (int p = 0; p < 2; p++)
            intel_sub_group_2d_block_write_16b_8r16x1c((global void *)(WB + (long)p * NC * HV * CK * D), D * 2,
                                                       NC * HV * CK, D * 2, (int2)(tj * 16, row), (private ushort *)&o[p]);
        } else
          intel_sub_group_2d_block_write_32b_8r16x1c((global void *)U0, D * 4, NC * HV * CK, D * 4,
                                                     (int2)(tj * 16, row), (private uint *)&acc[tj]);
      }
    }
  }
}

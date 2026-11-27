// gdn_state's recurrence, two A/B knobs (included by gdn_chunk.cl once per variant; qwen4exp's Q4_GDN_STATE):
//   GSX_NS: sub-groups a work-group (16: gdn_state's one head a work-group; 4 or 1: a head over 4 or 16 work-groups,
//           so the 12 heads of a TP4 card spread over every Xe core instead of 12). The sub-groups never share data
//           (no barrier, no local memory): each holds its 8 v rows of S, so the split moves no bits.
//   GSX_LA: 1: W / K tiles loaded three (kk, tt) steps ahead of their DPAS (a ring of 4), U0 / WE one kk ahead, the
//           next chunk's W (both planes), K (all four 64-byte lines of a row) and U0 prefetched; 0: gdn_state's loads.
//           The same tiles, the same DPAS chains in the same order per accumulator, the same fp32 scalar ops in the
//           same order (FP_CONTRACT OFF): gdn_state's bits. 2 (fn-pmisc): 1's prefetches of the next chunk, 0's
//           loads (1's ring spills 8,960 bytes; prefetches move no data into registers).
// GSX_NAME, GSX_NS, GSX_LA are defined by the includer and undefined here.
KERNEL_WG(16 * GSX_NS) void GSX_NAME(global const ushort *K, global const ushort *WB, global const float *U0,
                                     global const float *LA, global const float *S0, global float *SF,
                                     global ushort *HS, global ushort *VN, int HK, int HV, int NC) {
  const int nw = (D / RV) / GSX_NS;                  // work-groups a head
  const int h = get_group_id(0) / nw, sg = (get_group_id(0) % nw) * GSX_NS + get_sub_group_id();
  const int lane = get_sub_group_local_id(), kh = h / (HV / HK);
  const int v0 = sg * RV, T = NC * CK;
  const global ushort *Kh = K + kh * D;
  const global float *WE = (const global float *)(WB + 2L * NC * HV * CK * D);
  global float *HE = (global float *)(HS + 2L * NC * HV * D * D), *VE = (global float *)(VN + 2L * NC * HV * D * CK);
  float8 s[D / 16];
  for (int tj = 0; tj < D / 16; tj++)
    intel_sub_group_2d_block_read_32b_8r16x1c((global void *)S0, D * 4, HV * D, D * 4, (int2)(tj * 16, h * D + v0),
                                              (private uint *)&s[tj]);
  for (int c = 0; c < NC; c++) {
    const int row = (c * HV + h) * D + v0;           // v row of HS and VN
    const int trow = (c * HV + h) * CK;              // t row of WB and U0
    if (c + 1 < NC) {                                // next chunk: W, K (and with GSX_LA: W's lo plane, U0)
      const int nrow = ((c + 1) * HV + h) * CK;
      for (int tt = 0; tt < CK / 16; tt++) {
#if GSX_LA
        for (int x = 0; x < D; x += 32) {
          for (int p = 0; p < 2; p++)
            intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void *)(WB + (long)p * NC * HV * CK * D), D * 2,
                                                           NC * HV * CK, D * 2, (int2)(x, nrow + tt * 16));
          intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void *)Kh, D * 2, T, HK * D * 2, (int2)(x, (c + 1) * CK + tt * 16));
        }
        // this sub-group's 8 columns of U0 (32 bytes a row), as a 16-bit surface
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void *)U0, D * 4, NC * HV * CK, D * 4, (int2)(v0 * 2, nrow + tt * 16));
#else
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void *)WB, D * 2, NC * HV * CK, D * 2, (int2)(0, nrow + tt * 16));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void *)WB, D * 2, NC * HV * CK, D * 2, (int2)(64, nrow + tt * 16));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void *)Kh, D * 2, T, HK * D * 2, (int2)(0, (c + 1) * CK + tt * 16));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void *)Kh, D * 2, T, HK * D * 2, (int2)(64, (c + 1) * CK + tt * 16));
#endif
      }
    }
#if GSX_LA != 1
    int es[8];
    for (int r = 0; r < 8; r++) {
      float m;
      ROWMAX(s, D / 16, r, m);
      es[r] = rexp(m);
      if (lane == 0) HE[row + r] = (float)es[r];
    }
    for (int tj = 0; tj < D / 16; tj++) {
      ushort8 o[2];
      for (int r = 0; r < 8; r++) SPLIT2(s[tj][r], es[r], o[0][r], o[1][r]);
      for (int p = 0; p < 2; p++)
        intel_sub_group_2d_block_write_16b_8r16x1c((global void *)(HS + (long)p * NC * HV * D * D), D * 2, NC * HV * D,
                                                   D * 2, (int2)(tj * 16, row), (private ushort *)&o[p]);
    }
    // Uᵀ[v][t] = U0[t][v] − Σ_k S[v][k] W[t][k].
    float8 u[CK / 16];
    for (int tt = 0; tt < CK / 16; tt++) u[tt] = 0.0f;
    for (int kk = 0; kk < D / 16; kk++) {
      ushort8 a[2];
      for (int r = 0; r < 8; r++) SPLIT2(s[kk][r], es[r], a[0][r], a[1][r]);
      for (int tt = 0; tt < CK / 16; tt++) {
        uint8 b[2];
        for (int p = 0; p < 2; p++)
          RDT(WB + (long)p * NC * HV * CK * D, D * 2, NC * HV * CK, D * 2, kk * 8, trow + tt * 16, b[p]);
        u[tt] = DPH3(a, b, u[tt]);
      }
    }
    float8 ut[CK / 16];
    for (int tt = 0; tt < CK / 16; tt++) {
      const int ew = (int)WE[trow + tt * 16 + lane];
      float8 u0;
      RDT(U0, D * 4, NC * HV * CK, D * 4, v0, trow + tt * 16, u0);
      for (int r = 0; r < 8; r++) ut[tt][r] = u0[r] - ldexp(u[tt][r], -(es[r] + ew));
    }
#else
    // The (kk, tt) steps' W tiles in a ring of CK / 16 = 4 (slot tt): step kk.tt loads the tiles of step kk.tt + 3.
#define GSX_LDW(kk, tt, dst)                                                                                           \
  for (int p_ = 0; p_ < 2; p_++)                                                                                       \
    RDT(WB + (long)p_ * NC * HV * CK * D, D * 2, NC * HV * CK, D * 2, (kk) * 8, trow + (tt) * 16, dst[p_])
    uint8 bw[CK / 16][2];
    GSX_LDW(0, 0, bw[0]);                            // the first three steps' tiles: S is not needed for them
    GSX_LDW(0, 1, bw[1]);
    GSX_LDW(0, 2, bw[2]);
    int es[8];
    for (int r = 0; r < 8; r++) {
      float m;
      ROWMAX(s, D / 16, r, m);
      es[r] = rexp(m);
      if (lane == 0) HE[row + r] = (float)es[r];
    }
#pragma unroll                                       // fully: s indexed by constants (a partial unroll puts s in private memory)
    for (int tj = 0; tj < D / 16; tj++) {
      ushort8 o[2];
      for (int r = 0; r < 8; r++) SPLIT2(s[tj][r], es[r], o[0][r], o[1][r]);
      for (int p = 0; p < 2; p++)
        intel_sub_group_2d_block_write_16b_8r16x1c((global void *)(HS + (long)p * NC * HV * D * D), D * 2, NC * HV * D,
                                                   D * 2, (int2)(tj * 16, row), (private ushort *)&o[p]);
    }
    // Uᵀ[v][t] = U0[t][v] − Σ_k S[v][k] W[t][k]; kk spelled out (s indexed by constants: no private array).
    float8 u[CK / 16];
    for (int tt = 0; tt < CK / 16; tt++) u[tt] = 0.0f;
    float8 u0[CK / 16];
    int ew[CK / 16];
#define GSX_UKK(kk)                                                                                                    \
  {                                                                                                                    \
    ushort8 a[2];                                                                                                      \
    for (int r = 0; r < 8; r++) SPLIT2(s[kk][r], es[r], a[0][r], a[1][r]);                                             \
    _Pragma("unroll") for (int tt = 0; tt < CK / 16; tt++) {                                                           \
      const int n_ = (kk) * (CK / 16) + tt + 3;                                                                        \
      if (n_ < (D / 16) * (CK / 16)) GSX_LDW(n_ / (CK / 16), n_ % (CK / 16), bw[(tt + 3) % (CK / 16)]);              \
      if ((kk) == D / 16 - 1) {                                                                                        \
        ew[tt] = (int)WE[trow + tt * 16 + lane];                                                                       \
        RDT(U0, D * 4, NC * HV * CK, D * 4, v0, trow + tt * 16, u0[tt]);                                               \
      }                                                                                                                \
      u[tt] = DPH3(a, bw[tt], u[tt]);                                                                                  \
    }                                                                                                                  \
  }
    GSX_UKK(0) GSX_UKK(1) GSX_UKK(2) GSX_UKK(3) GSX_UKK(4) GSX_UKK(5) GSX_UKK(6) GSX_UKK(7)
#undef GSX_UKK
#undef GSX_LDW
    // the S update's K tiles, the same ring (slot tt): the first three issued before the Uᵀ / VN work
#define GSX_LDK(tj, tt, dst) RDV(Kh, D * 2, T, HK * D * 2, (tj) * 16, c * CK + (tt) * 16, dst)
    uint8 bk[CK / 16];
    GSX_LDK(0, 0, bk[0]);
    GSX_LDK(0, 1, bk[1]);
    GSX_LDK(0, 2, bk[2]);
    float8 ut[CK / 16];
    for (int tt = 0; tt < CK / 16; tt++)
      for (int r = 0; r < 8; r++) ut[tt][r] = u0[tt][r] - ldexp(u[tt][r], -(es[r] + ew[tt]));
#endif
    int ev[8];
    for (int r = 0; r < 8; r++) {
      float m;
      ROWMAX(ut, CK / 16, r, m);
      ev[r] = rexp(m);
      if (lane == 0) VE[row + r] = (float)ev[r];
    }
    const float lc = LA[((long)h * NC + c) * CK + CK - 1];
    ushort8 a[CK / 16][3];                           // Uᵀ·diag(e^(la_C − la)), A operand of the update
    for (int tt = 0; tt < CK / 16; tt++) {
      const float d = exp(lc - LA[((long)h * NC + c) * CK + tt * 16 + lane]);
      ushort8 o[2];
      for (int r = 0; r < 8; r++) {
        SPLIT2(ut[tt][r], ev[r], o[0][r], o[1][r]);
        SPLIT3(ut[tt][r] * d, a[tt][0][r], a[tt][1][r], a[tt][2][r]);
      }
      for (int p = 0; p < 2; p++)
        intel_sub_group_2d_block_write_16b_8r16x1c((global void *)(VN + (long)p * NC * HV * D * CK), CK * 2, NC * HV * D,
                                                   CK * 2, (int2)(tt * 16, row), (private ushort *)&o[p]);
    }
    // S ← e^la_C·S + Σ_t a[v][t] K[t][k].
    const float dc = exp(lc);
#if GSX_LA != 1
    for (int tj = 0; tj < D / 16; tj++) {
      s[tj] *= dc;
      for (int tt = 0; tt < CK / 16; tt++) {
        uint8 b;
        RDV(Kh, D * 2, T, HK * D * 2, tj * 16, c * CK + tt * 16, b);
        s[tj] = DPAS(a[tt][2], b, DPAS(a[tt][1], b, DPAS(a[tt][0], b, s[tj])));
      }
    }
#else
#define GSX_STJ(tj)                                                                                                    \
  {                                                                                                                    \
    s[tj] *= dc;                                                                                                       \
    _Pragma("unroll") for (int tt = 0; tt < CK / 16; tt++) {                                                           \
      const int n_ = (tj) * (CK / 16) + tt + 3;                                                                        \
      if (n_ < (D / 16) * (CK / 16)) GSX_LDK(n_ / (CK / 16), n_ % (CK / 16), bk[(tt + 3) % (CK / 16)]);              \
      s[tj] = DPAS(a[tt][2], bk[tt], DPAS(a[tt][1], bk[tt], DPAS(a[tt][0], bk[tt], s[tj])));                           \
    }                                                                                                                  \
  }
    GSX_STJ(0) GSX_STJ(1) GSX_STJ(2) GSX_STJ(3) GSX_STJ(4) GSX_STJ(5) GSX_STJ(6) GSX_STJ(7)
#undef GSX_STJ
#undef GSX_LDK
#endif
  }
  for (int tj = 0; tj < D / 16; tj++)
    intel_sub_group_2d_block_write_32b_8r16x1c((global void *)SF, D * 4, HV * D, D * 4, (int2)(tj * 16, h * D + v0),
                                               (private uint *)&s[tj]);
}
#undef GSX_NAME
#undef GSX_NS
#undef GSX_LA

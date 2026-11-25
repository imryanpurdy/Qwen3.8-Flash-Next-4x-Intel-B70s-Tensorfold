// gdn_out with its second half's loops unrolled in full (qwen4exp Q4_GDN_OUT=u): gdn_out's partial unroll of the
// epilogue loops leaves acc / pu indexed by a variable, so both arrays (the DPAS accumulators) live in private memory
// and every DPAS chain goes through scratch loads and stores. The same statements in the same order: gdn_out's bits.
KERNEL_WG(128) void gdn_out_u(global const ushort *Q, global const ushort *K, global const float *LA,
                            global const ushort *HS, global const ushort *VN, global ushort *Y, int HK, int HV,
                            int NC) {
  local ushort pa[2][(CK / 8) * (CK / 16) * 128], qa[(CK / 8) * (D / 16) * 128];
  local float la[CK], qe[CK], pe[CK], el[CK];
  const int c = get_group_id(0), h = get_group_id(1), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int kh = h / (HV / HK), T = NC * CK;
  const global ushort *Qh = Q + kh * D, *Kh = K + kh * D;
  if (sg < CK / 16) la[sg * 16 + lane] = LA[((long)h * NC + c) * CK + sg * 16 + lane];
  {
    const int ti = sg;                               // rows t = 8 sg .. 8 sg + 7
    ushort8 aq[D / 16];
    float8 qf[D / 16];
    for (int kk = 0; kk < D / 16; kk++) {
      RD16(Qh, D * 2, T, HK * D * 2, kk * 16, c * CK + ti * 8, aq[kk]);
      for (int r = 0; r < 8; r++) qf[kk][r] = as_float((uint)aq[kk][r] << 16);
    }
    int eq[8];
    for (int r = 0; r < 8; r++) {
      float m;
      ROWMAX(qf, D / 16, r, m);
      eq[r] = rexp_b(m);
      if (lane == 0) qe[ti * 8 + r] = (float)eq[r];
    }
    for (int kk = 0; kk < D / 16; kk++) {            // a bf16 q scaled by 2^e is exact in fp16 down to 2^-24
      ushort8 hq;
      for (int r = 0; r < 8; r++) hq[r] = as_ushort(convert_half_rte(ldexp(qf[kk][r], eq[r])));
      intel_sub_group_block_write_us8(qa + (ti * (D / 16) + kk) * 128, hq);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 pf[CK / 16];
    for (int tj = 0; tj < CK / 16; tj++) {
      float8 acc = 0.0f;
      for (int kk = 0; kk < D / 16 && tj <= ti / 2; kk++) {
        uint8 b;
        RDT(Kh, D * 2, T, HK * D * 2, kk * 8, c * CK + tj * 16, b);
        acc = DPAS(aq[kk], b, acc);
      }
      const int i = tj * 16 + lane;
      for (int r = 0; r < 8; r++) {
        const int t = ti * 8 + r;
        pf[tj][r] = i <= t ? exp(la[t] - la[i]) * acc[r] : 0.0f;
      }
    }
    int ep[8];
    for (int r = 0; r < 8; r++) {
      float m;
      ROWMAX(pf, CK / 16, r, m);
      ep[r] = rexp_b(m);
      if (lane == 0) pe[ti * 8 + r] = (float)ep[r];
    }
    for (int r = 0; r < 8; r++) {
      const float e = exp(la[ti * 8 + r]);
      if (lane == 0) el[ti * 8 + r] = e;
    }
    for (int tj = 0; tj < CK / 16; tj++) {
      ushort8 o[2];
      for (int r = 0; r < 8; r++) SPLIT2(pf[tj][r], ep[r], o[0][r], o[1][r]);
      for (int p = 0; p < 2; p++) intel_sub_group_block_write_us8(pa[p] + (ti * (CK / 16) + tj) * 128, o[p]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int n = sg;                                  // columns v = 16 n .. 16 n + 15
  const int vrow = (c * HV + h) * D + n * 16;
  float8 acc[CK / 8];
#pragma unroll
  for (int ti = 0; ti < CK / 8; ti++) acc[ti] = 0.0f;
#pragma unroll
  for (int kk = 0; kk < D / 16; kk++) {              // Q·Sᵀ: B = (S[v][2p], S[v][2p+1]), transposed read of HS
    uint8 b[2];
#pragma unroll
    for (int p = 0; p < 2; p++) RDT(HS + (long)p * NC * HV * D * D, D * 2, NC * HV * D, D * 2, kk * 8, vrow, b[p]);
#pragma unroll
    for (int ti = 0; ti < CK / 8; ti++) {
      const ushort8 qv = intel_sub_group_block_read_us8(qa + (ti * (D / 16) + kk) * 128);
      acc[ti] = DPH(qv, b[0], DPH(qv, b[1], acc[ti]));
    }
  }
  const global float *HE = (const global float *)(HS + 2L * NC * HV * D * D);
  const global float *VE = (const global float *)(VN + 2L * NC * HV * D * CK);
  const int eh = (int)HE[vrow + lane], ev = (int)VE[vrow + lane];
  int qlo = 0, qhi = 0, plo = 0, phi = 0;            // the rows' exponent ranges, the same on every lane
  for (int j = 0; j < CK / 16; j++) {
    const int q = (int)qe[j * 16 + lane], p = (int)pe[j * 16 + lane];
    qlo = min(qlo, sub_group_reduce_min(q)), qhi = max(qhi, sub_group_reduce_max(q));
    plo = min(plo, sub_group_reduce_min(p)), phi = max(phi, sub_group_reduce_max(p));
  }
  // ldexp(x, n) is the one multiply x * 2^n for n in [-124, 127]; here n = -(row exponent + lane exponent)
  const int one = sub_group_all(eh + qlo >= -127 && eh + qhi <= 124 && ev + plo >= -127 && ev + phi <= 124);
  const int bh = 0x3F800000 - (eh << 23), bv = 0x3F800000 - (ev << 23);
  if (one) {
#pragma unroll
    for (int ti = 0; ti < CK / 8; ti++)
#pragma unroll
      for (int r = 0; r < 8; r++)
        acc[ti][r] = acc[ti][r] * as_float(bh - ((int)qe[ti * 8 + r] << 23)) * el[ti * 8 + r];
  } else {
#pragma unroll
    for (int ti = 0; ti < CK / 8; ti++)
#pragma unroll
      for (int r = 0; r < 8; r++) acc[ti][r] = ldexp(acc[ti][r], -((int)qe[ti * 8 + r] + eh)) * el[ti * 8 + r];
  }
  float8 pu[CK / 8];
#pragma unroll
  for (int ti = 0; ti < CK / 8; ti++) pu[ti] = 0.0f;
#pragma unroll
  for (int kk = 0; kk < CK / 16; kk++) {             // P·U: B = (U[2p][v], U[2p+1][v]), transposed read of VN
    uint8 b[2];
#pragma unroll
    for (int p = 0; p < 2; p++) RDT(VN + (long)p * NC * HV * D * CK, CK * 2, NC * HV * D, CK * 2, kk * 8, vrow, b[p]);
#pragma unroll
    for (int ti = kk * 2; ti < CK / 8; ti++) {
      ushort8 pv[2];
#pragma unroll
      for (int p = 0; p < 2; p++) pv[p] = intel_sub_group_block_read_us8(pa[p] + (ti * (CK / 16) + kk) * 128);
      pu[ti] = DPH3(pv, b, pu[ti]);
    }
  }
  if (one) {
#pragma unroll
    for (int ti = 0; ti < CK / 8; ti++)
#pragma unroll
      for (int r = 0; r < 8; r++) acc[ti][r] += pu[ti][r] * as_float(bv - ((int)pe[ti * 8 + r] << 23));
  } else {
#pragma unroll
    for (int ti = 0; ti < CK / 8; ti++)
#pragma unroll
      for (int r = 0; r < 8; r++) acc[ti][r] += ldexp(pu[ti][r], -((int)pe[ti * 8 + r] + ev));
  }
#pragma unroll
  for (int ti = 0; ti < CK / 8; ti++) {
    ushort8 o;
#pragma unroll
    for (int r = 0; r < 8; r++) o[r] = bf(acc[ti][r]);
    intel_sub_group_2d_block_write_16b_8r16x1c((global void *)Y, HV * D * 2, T, HV * D * 2,
                                               (int2)(h * D + n * 16, c * CK + ti * 8), (private ushort *)&o);
  }
}

// Flash-Next NVFP4 routed-expert decode, v0: one expert item per work-group pair, N16 x k32
// tiles of 272 B (S0's packer), fp16 DPAS m8n16k16 from zero per k16 with an fp32 scale fold.
//
// Block layout (nvfp4_tile.zig): [expert][cb][g] = 16 lanes x 16 code bytes (lane j = row j's 32
// nibbles of k32 group g) then 16 lanes x 1 nibble byte (16-blocks 2g, 2g+1, low nibble first).
// bases: [expert][n], one E4M3 base byte per output row; 0xff marks a row held verbatim in the
// absolute sidecar (abs_rows -> ordinal into abs_bytes, cols bytes of k/16 each).
//
// Arithmetic order per output row: k ascending; per k16 a DPAS partial from zero, then
// acc = fma(part, scale, acc) in fp32; the matrix's weight_scale_2 multiplies once at the end.
// The same order is used for every row count and for the PASSROWS=16 prompt tile, so the bits of
// a row do not depend on the number of rows or on the tiling.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SG 16
#ifndef SGW
#define SGW 8                 // sub-groups per work-group (2 for narrow n: fewer idle sub-groups)
#endif
#define WGL (SG * SGW)        // 128 lanes at SGW=8, 32 at SGW=2
#define KS 128                // inputs staged per activation slice
#define ABS_BASE 0xff

#ifndef PASSROWS
#define PASSROWS 8            // rows per pass: 8 = decode tile, 16 = prompt tile
#endif

// Two E2M1 codes at bits 0..3 and 4..7 of v as a half2: the magnitude goes to the exponent
// field (bits 9..11 of each half) and the sign to bit 15; the fma with 2^14 (0x7400) and -0 is
// exact for all 16 codes (c=1 -> 0.5, c=7 -> 1.5 x 2^-12 x 2^14 = 6, c=8 -> -0).
// The CUDA fp4pair pairs code i with code i+4 (its 16-bit halves); the S0 tile stores k in
// natural order, so the pairs here are consecutive (2j, 2j+1) to match the DPAS B slot order.
inline uint fp4pair(uint v) {
  const uint t = ((v & 0x00000007u) << 9) | ((v & 0x00000008u) << 12) |
                 ((v & 0x00000070u) << 21) | ((v & 0x00000080u) << 24);
  return as_uint(fma(as_half2(t), (half2)(16384.0h, 16384.0h), (half2)(-0.0h, -0.0h)));
}

// The 16 codes of one k16 half as the DPAS B operand (8 half2, k ascending).
inline int8 dec16(uint w0, uint w1) {
  return (int8)((int)fp4pair(w0), (int)fp4pair(w0 >> 8), (int)fp4pair(w0 >> 16), (int)fp4pair(w0 >> 24),
                (int)fp4pair(w1), (int)fp4pair(w1 >> 8), (int)fp4pair(w1 >> 16), (int)fp4pair(w1 >> 24));
}

// The DPAS A operand is column-major: for an 8x16 tile each lane holds the 8 rows of one k
// column (fn_probe_a reads exactly that from a global 8x16 block). The staged slice is therefore
// kept as dst[k][row] so lane j reads rows 0..7 at k = j with one vload8.
//
// Gather `nr` rows of item `it` (members[first + r0 + r]) for k slice `slice` into `dst`.
inline void stage(__local ushort *dst, __global const ushort *x, uint x_stride, __global const uint *members,
                  uint first, uint r0, uint nr, uint slice, uint tid, uint k) {
  const uint kbase = slice * KS;
  const uint rows_per_pass = WGL / SG;   // 8 at SGW=8, 2 at SGW=2
  const uint koff = (tid % SG) * 8;      // 16 lanes cover the 128 staged k
  for (uint row = tid / SG; row < PASSROWS; row += rows_per_pass) {
    ushort8 v;
    if (row < nr) {
      const uint pr = members[first + r0 + row];
      v = vload8(0, x + (ulong)pr * x_stride + kbase + koff);
    } else {
      v = (ushort8)(0);
    }
    for (uint i = 0; i < 8; i++) dst[(koff + i) * PASSROWS + row] = v[i];  // dst[k][row]
  }
}

// One expert item: `cnt` rows over all K, PASSROWS rows per pass.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gemm(__global const ushort *x, uint x_stride, __global const uint *members,
                           __global const uint *items, __global const uint *out_base,
                           __global const uchar *w, __global const uchar *bases,
                           __global const ushort *abs_rows, __global const uchar *abs_bytes,
                           __global const float *lut, __global float *out,
                           uint n, uint k, uint groups, uint wgs, float gscale, uint item_count) {
  __local float lut_s[256];
  __local ushort abuf[2][KS][PASSROWS];
  const uint tid = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();

  for (uint i = tid; i < 256u; i += WGL) lut_s[i] = lut[i];
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint it = get_group_id(0) / wgs;
  const uint blk0 = (get_group_id(0) % wgs) * SGW;
  const uint cb = blk0 + sg;
  const uint nblk = n / 16u;
  const uint cols = k / 16u;
  const uint e = items[3 * it];
  const uint first = items[3 * it + 1];
  const uint cnt = items[3 * it + 2];
  const uint ob = out_base[it];
  const bool act = cb < nblk;

  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  uchar base = ABS_BASE;
  uint ord = 0;
  if (act) {
    base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
    if (base == ABS_BASE) ord = abs_rows[(ulong)e * n + cb * 16u + lane];
  }

  const uint nslice = k / KS;
  for (uint r0 = 0; r0 < cnt; r0 += PASSROWS) {
    const uint nr = min((uint)PASSROWS, cnt - r0);
    float8 acc[PASSROWS / 8];
#pragma unroll
    for (uint h = 0; h < PASSROWS / 8; h++) acc[h] = 0.0f;
    stage(&abuf[0][0][0], x, x_stride, members, first, r0, nr, 0, tid, k);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 0; s < nslice; s++) {
      if (s + 1 < nslice) stage(&abuf[(s + 1) & 1][0][0], x, x_stride, members, first, r0, nr, s + 1, tid, k);
      if (act) {
        __local ushort *ab = &abuf[s & 1][0][0];
        // all four k32 tiles of this slice in flight at once: one DRAM round-trip per slice
        // instead of four serialised ones (the serial form measured 142 GB/s on gate|up)
        const __global uchar *gbase = wp + (ulong)(s * (KS / 32)) * 272u;
        uint4 wv0 = vload4(0, (__global const uint *)(gbase + lane * 16u));
        uint4 wv1 = vload4(0, (__global const uint *)(gbase + 272u + lane * 16u));
        uint4 wv2 = vload4(0, (__global const uint *)(gbase + 544u + lane * 16u));
        uint4 wv3 = vload4(0, (__global const uint *)(gbase + 816u + lane * 16u));
        uchar nb0 = intel_sub_group_block_read_uc((__global uchar *)(gbase + 256u));
        uchar nb1 = intel_sub_group_block_read_uc((__global uchar *)(gbase + 528u));
        uchar nb2 = intel_sub_group_block_read_uc((__global uchar *)(gbase + 800u));
        uchar nb3 = intel_sub_group_block_read_uc((__global uchar *)(gbase + 1072u));
#pragma unroll
        for (uint gg = 0; gg < KS / 32; gg++) {
          const uint g = s * (KS / 32) + gg;
          const uint4 wv = gg == 0 ? wv0 : (gg == 1 ? wv1 : (gg == 2 ? wv2 : wv3));
          const uchar nib = gg == 0 ? nb0 : (gg == 1 ? nb1 : (gg == 2 ? nb2 : nb3));
          float s0, s1;
          if (base == ABS_BASE) {
            s0 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g]];
            s1 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g + 1u]];
          } else {
            s0 = lut_s[base + (nib & 15u)];
            s1 = lut_s[base + (nib >> 4)];
          }
#pragma unroll
          for (uint t = 0; t < 2; t++) {
            const int8 b = t ? dec16(wv.z, wv.w) : dec16(wv.x, wv.y);
            const float sv = t ? s1 : s0;
#pragma unroll
            for (uint h = 0; h < PASSROWS / 8; h++) {
              const ushort8 av = vload8(0, &ab[(gg * 32u + 16u * t + lane) * PASSROWS + 8u * h]);
              const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(av), b, (float8)(0.0f));
              acc[h] = fma(p, (float8)(sv), acc[h]);
            }
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (act) {
#pragma unroll
      for (uint h = 0; h < PASSROWS / 8; h++) {
        const float8 g = acc[h] * gscale;
#pragma unroll
        for (uint i = 0; i < 8; i++) {
          const uint r = r0 + 8 * h + i;
          if (r < cnt) out[(ulong)(ob + r) * n + cb * 16u + lane] = g[i];
        }
      }
    }
  }
}

// The vector fallback (moe.cl:85's qdot with the fp16 decode): one sub-group per (item, row, N16
// block range), lane j owns column cb*16 + j and sums k in ascending order in fp32.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gemm_qdot(__global const ushort *x, uint x_stride, __global const uint *members,
                                __global const uint *items, __global const uint *out_base,
                                __global const uchar *w, __global const uchar *bases,
                                __global const ushort *abs_rows, __global const uchar *abs_bytes,
                                __global const float *lut, __global float *out,
                                uint n, uint k, uint groups, uint wgs, float gscale, uint item_count) {
  __local float lut_s[256];
  const uint tid = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  for (uint i = tid; i < 256u; i += WGL) lut_s[i] = lut[i];
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint it = get_group_id(2);
  const uint r = get_group_id(1);
  const uint cnt = items[3 * it + 2];
  if (r >= cnt) return;
  const uint e = items[3 * it];
  const uint first = items[3 * it + 1];
  const uint cb = get_group_id(0) * SGW + sg;
  const uint nblk = n / 16u;
  const uint cols = k / 16u;
  if (cb >= nblk) return;

  const uint pr = members[first + r];
  __global const ushort *xp = x + (ulong)pr * x_stride;
  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  uchar base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
  uint ord = 0;
  if (base == ABS_BASE) ord = abs_rows[(ulong)e * n + cb * 16u + lane];

  float acc = 0.0f;
  for (uint g = 0; g < groups; g++) {
    const uint4 wv = vload4(0, (__global const uint *)(wp + (ulong)g * 272u + lane * 16u));
    const uchar nib = intel_sub_group_block_read_uc((__global uchar *)(wp + (ulong)g * 272u + 256u));
    float s0, s1;
    if (base == ABS_BASE) {
      s0 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g]];
      s1 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g + 1u]];
    } else {
      s0 = lut_s[base + (nib & 15u)];
      s1 = lut_s[base + (nib >> 4)];
    }
    const uint kb = g * 32u;
#pragma unroll
    for (uint t = 0; t < 2; t++) {
      const int8 b = t ? dec16(wv.z, wv.w) : dec16(wv.x, wv.y);
      const float sv = t ? s1 : s0;
      float p = 0.0f;
#pragma unroll
      for (uint j = 0; j < 8; j++) {
        const float2 f = convert_float2(as_half2((uint)b[j]));
        const float2 xv = convert_float2(vload_half2(0, xp + kb + 16 * t + 2 * j));
        p = fma(f.x, xv.x, p);
        p = fma(f.y, xv.y, p);
      }
      acc = fma(p, sv, acc);
    }
  }
  out[(ulong)(out_base[it] + r) * n + cb * 16u + lane] = acc * gscale;
}

// Which staged row a lane must read: compares the 2D block read of a global 8x16 block (the
// operand gemm.cl feeds DPAS) against both candidate vload8 maps. Diagnostic only.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_probe_a(__global const ushort *a, __global ushort *ref, __global ushort *m1, __global ushort *m2) {
  short8 r;
  intel_sub_group_2d_block_read_16b_8r16x1c((global void *)a, 32, 8, 32, (int2)(0, 0), (private ushort *)&r);
  const uint lane = get_sub_group_local_id();
  const uint o = get_local_id(0) * 8u;
  for (uint i = 0; i < 8u; i++) ref[o + i] = (ushort)r[i];
  // column-major A: lane j holds rows 0..7 at k = j
  ushort8 v1;
  for (uint r = 0; r < 8u; r++) v1[r] = a[r * 16u + lane];
  // row-major A (what v0 assumed): lane j holds 8 k of one row
  const ushort8 v2 = vload8(0, a + (lane % 8u) * 16u + 8u * (lane / 8u));
  for (uint i = 0; i < 8u; i++) {
    m1[o + i] = v1[i];
    m2[o + i] = v2[i];
  }
}

// Diagnostic: the weights the decode path produces, as floats, for one expert matrix. Lets the
// host compare the GPU's tile decode against the packer's bytes without DPAS in the way.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_decode_dump(__global const uchar *w, __global const uchar *bases,
                           __global const ushort *abs_rows, __global const uchar *abs_bytes,
                           __global const float *lut, __global float *out,
                           uint n, uint k, uint groups, uint e) {
  __local float lut_s[256];
  const uint tid = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  for (uint i = tid; i < 256u; i += WGL) lut_s[i] = lut[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint nblk = n / 16u;
  const uint cb = get_group_id(0) * SGW + get_sub_group_id();
  if (cb >= nblk) return;
  const uint cols = k / 16u;
  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  const uchar base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
  uint ord = 0;
  if (base == ABS_BASE) ord = abs_rows[(ulong)e * n + cb * 16u + lane];
  const uint row = cb * 16u + lane;
  for (uint g = 0; g < groups; g++) {
    const uint4 wv = vload4(0, (__global const uint *)(wp + (ulong)g * 272u + lane * 16u));
    const uchar nib = intel_sub_group_block_read_uc((__global uchar *)(wp + (ulong)g * 272u + 256u));
    float s0, s1;
    if (base == ABS_BASE) {
      s0 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g]];
      s1 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g + 1u]];
    } else {
      s0 = lut_s[base + (nib & 15u)];
      s1 = lut_s[base + (nib >> 4)];
    }
    const int8 b0 = dec16(wv.x, wv.y), b1 = dec16(wv.z, wv.w);
    for (uint j = 0; j < 8; j++) {
      const float2 f0 = convert_float2(as_half2((uint)b0[j]));
      const float2 f1 = convert_float2(as_half2((uint)b1[j]));
      out[(ulong)row * k + g * 32u + 2u * j] = f0.x * s0;
      out[(ulong)row * k + g * 32u + 2u * j + 1u] = f0.y * s0;
      out[(ulong)row * k + g * 32u + 16u + 2u * j] = f1.x * s1;
      out[(ulong)row * k + g * 32u + 16u + 2u * j + 1u] = f1.y * s1;
    }
  }
}

// Diagnostic: the fp16 bits dec16 produces for a known code word, per k.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_probe_fp4(__global const uint *w, __global ushort *out) {
  const uint v = w[0];
  const int8 b = dec16(v, v);
  const uint lane = get_sub_group_local_id();
  for (uint i = 0; i < 8; i++) {
    out[lane * 16 + 2 * i] = (ushort)((uint)b[i] & 0xFFFFu);
    out[lane * 16 + 2 * i + 1] = (ushort)(((uint)b[i]) >> 16);
  }
}

// Flash-Next NVFP4 routed-expert decode, v1: one expert item per work-group set, N16 x k32 tiles
// of 272 B (S0's packer), fp16 DPAS m8n16k16 from zero per k16 with an fp32 scale fold.
//
// Block layout (nvfp4_tile.zig): [expert][cb][g] = 16 lanes x 16 code bytes (lane j = row j's 32
// nibbles of k32 group g) then 16 lanes x 1 nibble byte (16-blocks 2g, 2g+1, low nibble first).
// bases: [expert][n], one E4M3 base byte per output row; 0xff marks a row held verbatim in the
// absolute sidecar (abs_rows -> ordinal into abs_bytes, cols bytes of k/16 each).
//
// Arithmetic order per output row: k ascending; per k16 a DPAS partial from zero, then
// acc = fma(part, scale, acc) in fp32; the matrix's weight_scale_2 multiplies once at the end.
// The same order is used for every row count and for the PASSROWS=16 prompt tile, so the bits of
// a row do not depend on the number of rows or on the tiling (the 1,024-step logits byte for byte, 2026-11-23:
// PASSROWS 24/32, KS 128/640). KS must be a multiple of 128: stage() covers KS / 128 x 128 k of a slice, so the
// KS 320 builds were wrong (64 k of each slice stale), not a reordering.
//
// v1 knobs (all default to the v0 behaviour):
//   gscales != 0: per-N16-block weight_scale_2, gscales[e * nblk + cb]. Fused gate|up packs the
//     two matrices as cb 0..nblk/2-1 (gate) and cb nblk/2..nblk-1 (up) in one n=320 launch, so
//     every work-group is full instead of the second gate/up work-group idling 6 of 8 sub-groups.
//     A null gscales keeps the scalar gscale path (v0).
//   PASSROWS 1 or 4: the DPAS m8 tile is 8 rows whatever PASSROWS says, so the A slice keeps 8
//     row slots; rows beyond PASSROWS are zero, and only PASSROWS rows are written out. Saves the
//     activation gather at 1 row/expert (7/8 of the staged rows were dead).
//   KS 128 or 256: inputs staged per slice, i.e. 4 or 8 k32 tiles in flight per sub-group.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SG 16
#ifndef SGW
#define SGW 8                 // sub-groups per work-group
#endif
#define WGL (SG * SGW)        // 128 lanes at SGW=8, 64 at SGW=4, 32 at SGW=2
#ifndef KS
#define KS 128                // inputs staged per activation slice
#endif
#define ABS_BASE 0xff

#ifndef PASSROWS
#define PASSROWS 8            // rows per pass: 8 = decode tile, 16 = prompt tile, 1/4 = sparse items
#endif
#ifdef AROWS_PAD
#define AROWS AROWS_PAD                           // (attribution: a padded staging row against SLM bank conflicts)
#else
#define AROWS ((PASSROWS) < 8 ? 8 : (PASSROWS))   // DPAS A slice always holds 8 rows per m8 tile
#endif
#define NACC (((PASSROWS) + 7) / 8)               // float8 accumulators per pass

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
// Rows >= nr, or >= PASSROWS (a 1- or 4-row item in an 8-slot A tile), stage as zero.
inline void stage(__local ushort *dst, __global const ushort *x, uint x_stride, __global const uint *members,
                  uint first, uint r0, uint nr, uint slice, uint tid, uint k) {
  const uint kbase = slice * KS;
  const uint rows_per_pass = WGL / SG;   // 8 at SGW=8, 4 at SGW=4, 2 at SGW=2
  // 16 lanes cover 128 staged k; a KS of 256/512/640 stages 2/4/5 such halves per slice.
  for (uint kh = 0; kh < KS / 128; kh++) {
    const uint koff = kh * 128u + (tid % SG) * 8;
    for (uint row = tid / SG; row < AROWS; row += rows_per_pass) {
      ushort8 v;
      if (row < nr && row < PASSROWS) {
        const uint pr = members[first + r0 + row];
        v = vload8(0, x + (ulong)pr * x_stride + kbase + koff);
      } else {
        v = (ushort8)(0);
      }
      for (uint i = 0; i < 8; i++) dst[(koff + i) * AROWS + row] = v[i];  // dst[k][row]
    }
  }
}

// One expert item: `cnt` rows over all K, PASSROWS rows per pass.
// gscales: per-N16-block weight_scale_2 [expert * nblk + cb]; null keeps the scalar gscale.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gemm(__global const ushort *x, uint x_stride, __global const uint *members,
                           __global const uint *items, __global const uint *out_base,
                           __global const uchar *w, __global const uchar *bases,
                           __global const ushort *abs_rows, __global const uchar *abs_bytes,
                           __global const float *lut, __global float *out,
                           uint n, uint k, uint groups, uint wgs, float gscale,
                           __global const float *gscales, uint item_count) {
  __local float lut_s[256];
  __local ushort abuf[2][KS][AROWS];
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
  const float gs = (gscales == 0) ? gscale : gscales[(ulong)e * nblk + cb];

  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  uchar base = ABS_BASE;
  uint ord = 0;
  if (act) {
    base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
    if (base == ABS_BASE) ord = abs_rows[(ulong)e * n + cb * 16u + lane];
  }

  const uint nslice = k / KS;
  const uint tiles = KS / 32;
#ifdef PASS_SPLIT
  // a big item's passes over the y work-groups (the one-WG-per-item form ran a 142-row item's 5 passes in sequence)
  for (uint r0 = get_group_id(1) * PASSROWS; r0 < cnt; r0 += PASSROWS * get_num_groups(1)) {
#else
  for (uint r0 = 0; r0 < cnt; r0 += PASSROWS) {
#endif
    const uint nr = min((uint)PASSROWS, cnt - r0);
    float8 acc[NACC];
#pragma unroll
    for (uint h = 0; h < NACC; h++) acc[h] = 0.0f;
#ifndef ABL_NOSTAGE
    stage(&abuf[0][0][0], x, x_stride, members, first, r0, nr, 0, tid, k);
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 0; s < nslice; s++) {
#ifndef ABL_NOSTAGE
      if (s + 1 < nslice) stage(&abuf[(s + 1) & 1][0][0], x, x_stride, members, first, r0, nr, s + 1, tid, k);
#endif
      if (act) {
        __local ushort *ab = &abuf[s & 1][0][0];
        // every k32 tile of this slice in flight at once: one DRAM round-trip per slice
        // instead of four serialised ones (the serial form measured 142 GB/s on gate|up)
        const __global uchar *gbase = wp + (ulong)(s * tiles) * 272u;
        uint4 wv[KS / 32];
        uchar nb[KS / 32];
#pragma unroll
        for (uint gg = 0; gg < KS / 32; gg++) {
#ifdef ABL_NOW
          wv[gg] = (uint4)(0x12345678u * (s + gg + 1), 0x23456781u ^ lane, 0x34567812u + s, 0x45678123u);
          nb[gg] = (uchar)(lane + gg);
#else
          wv[gg] = vload4(0, (__global const uint *)(gbase + (ulong)gg * 272u + lane * 16u));
          nb[gg] = intel_sub_group_block_read_uc((__global uchar *)(gbase + (ulong)gg * 272u + 256u));
#endif
        }
#pragma unroll
        for (uint gg = 0; gg < KS / 32; gg++) {
          const uint g = s * tiles + gg;
          const uchar nib = nb[gg];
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
            const int8 b = t ? dec16(wv[gg].z, wv[gg].w) : dec16(wv[gg].x, wv[gg].y);
            const float sv = t ? s1 : s0;
#if defined(PRESCALE)
            // B scaled in fp16 (fp4 x e4m3 is exact there), the DPAS accumulating the running total
            const half2 sh = (half2)((half)sv, (half)sv);
            const int8 bs = (int8)(as_int(as_half2(b.s0) * sh), as_int(as_half2(b.s1) * sh), as_int(as_half2(b.s2) * sh), as_int(as_half2(b.s3) * sh),
                                   as_int(as_half2(b.s4) * sh), as_int(as_half2(b.s5) * sh), as_int(as_half2(b.s6) * sh), as_int(as_half2(b.s7) * sh));
#endif
#pragma unroll
            for (uint h = 0; h < NACC; h++) {
#if defined(ABL_NODPAS)
              acc[h] += (float8)(as_float(b.s0 ^ b.s5) * sv);
#elif defined(PRESCALE)
              const ushort8 av = vload8(0, &ab[(gg * 32u + 16u * t + lane) * AROWS + 8u * h]);
              acc[h] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(av), bs, acc[h]);
#else
              const ushort8 av = vload8(0, &ab[(gg * 32u + 16u * t + lane) * AROWS + 8u * h]);
              const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(av), b, (float8)(0.0f));
              acc[h] = fma(p, (float8)(sv), acc[h]);
#endif
            }
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (act) {
#pragma unroll
      for (uint h = 0; h < NACC; h++) {
        const float8 g = acc[h] * gs;
#pragma unroll
        for (uint i = 0; i < 8; i++) {
          const uint r = r0 + 8 * h + i;
          if (r < cnt && 8 * h + i < PASSROWS) out[(ulong)(ob + r) * n + cb * 16u + lane] = g[i];
        }
      }
    }
  }
}

// The vector fallback (moe.cl:85's qdot with the fp16 decode): one sub-group per (item, row, N16
// block range), lane j owns column cb*16 + j and sums k in ascending order in fp32.
// Grid: x = ceil(nblk/SGW), y = max rows per item, z = items.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gemm_qdot(__global const ushort *x, uint x_stride, __global const uint *members,
                                __global const uint *items, __global const uint *out_base,
                                __global const uchar *w, __global const uchar *bases,
                                __global const ushort *abs_rows, __global const uchar *abs_bytes,
                                __global const float *lut, __global float *out,
                                uint n, uint k, uint groups, uint wgs, float gscale,
                                __global const float *gscales, uint item_count) {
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
  const float gs = (gscales == 0) ? gscale : gscales[(ulong)e * nblk + cb];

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
  out[(ulong)(out_base[it] + r) * n + cb * 16u + lane] = acc * gs;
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

// fn_expert_gemv1: the decode form of fn_expert_gemm for items of one row (any cnt is looped). Same
// grid and arguments. No activation staging and no barriers: each sub-group reads its row's 16 k a
// half-tile straight from global into DPAS A row 0 (rows 1..7 zero) and keeps 20 k32 tiles of weight
// loads in flight. Per output: the same DPAS partial from zero per k16 and fma(part, scale, acc) in k
// order as fn_expert_gemm's row 0, so the same bits. K a multiple of 640 (20 tiles).
#define G1T 20
// One (item, 16-row block) of fn_expert_gemv1: the shared body of the one-matrix and the gate|up kernels.
static inline void gemv1_block(uint it, uint cb, __global const ushort *x, uint x_stride, __global const uint *members,
                               __global const uint *items, __global const uint *out_base,
                               __global const uchar *w, __global const uchar *bases,
                               __global const ushort *abs_rows, __global const uchar *abs_bytes,
                               __global const float *lut, __global float *out,
                               uint n, uint k, uint groups, float gscale,
                               __global const float *gscales, uint item_count) {
  const uint lane = get_sub_group_local_id();
  const uint nblk = n / 16u;
  if (it >= item_count || cb >= nblk) return;
  const uint cnt = items[3 * it + 2];
  if (cnt == 0) return;
  const uint e = items[3 * it];
  const uint first = items[3 * it + 1];
  const uint ob = out_base[it];
  const uint cols = k / 16u;
  const float gs = (gscales == 0) ? gscale : gscales[(ulong)e * nblk + cb];
  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  const uchar base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
  const uint ord = (base == ABS_BASE) ? abs_rows[(ulong)e * n + cb * 16u + lane] : 0u;
  for (uint r = 0; r < cnt; r++) {
    __global const ushort *xp = x + (ulong)members[first + r] * x_stride;
    float acc = 0.0f;
    for (uint g0 = 0; g0 < groups; g0 += G1T) {
      uint4 wv[G1T];
      uchar nb[G1T];
      ushort xv[G1T][2];
#pragma unroll
      for (uint gg = 0; gg < G1T; gg++) {
        const __global uchar *tp = wp + (ulong)(g0 + gg) * 272u;
        wv[gg] = vload4(0, (__global const uint *)(tp + lane * 16u));
        nb[gg] = intel_sub_group_block_read_uc((__global uchar *)(tp + 256u));
        xv[gg][0] = xp[(g0 + gg) * 32u + lane];
        xv[gg][1] = xp[(g0 + gg) * 32u + 16u + lane];
      }
#pragma unroll
      for (uint gg = 0; gg < G1T; gg++) {
        const uint g = g0 + gg;
        float s0, s1;
        if (base == ABS_BASE) {
          s0 = lut[abs_bytes[(ulong)ord * cols + 2u * g]];
          s1 = lut[abs_bytes[(ulong)ord * cols + 2u * g + 1u]];
        } else {
          s0 = lut[base + (nb[gg] & 15u)];
          s1 = lut[base + (nb[gg] >> 4)];
        }
#pragma unroll
        for (uint t = 0; t < 2; t++) {
          const int8 b = t ? dec16(wv[gg].z, wv[gg].w) : dec16(wv[gg].x, wv[gg].y);
          const short8 a = (short8)((short)xv[gg][t], 0, 0, 0, 0, 0, 0, 0);
          const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
          acc = fma(p.s0, t ? s1 : s0, acc);
        }
      }
    }
    out[(ulong)(ob + r) * n + cb * 16u + lane] = acc * gs;
  }
}

__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gemv1(__global const ushort *x, uint x_stride, __global const uint *members,
                            __global const uint *items, __global const uint *out_base,
                            __global const uchar *w, __global const uchar *bases,
                            __global const ushort *abs_rows, __global const uchar *abs_bytes,
                            __global const float *lut, __global float *out,
                            uint n, uint k, uint groups, uint wgs, float gscale,
                            __global const float *gscales, uint item_count) {
  const uint it = get_group_id(0) / wgs;
  const uint cb = (get_group_id(0) % wgs) * SGW + get_sub_group_id();
  gemv1_block(it, cb, x, x_stride, members, items, out_base, w, bases, abs_rows, abs_bytes, lut, out, n, k, groups,
              gscale, gscales, item_count);
}

// fn_expert_gemv1_gu: gate and up in one launch (they share x, the items and the shape): work-groups
// [0, wgs) of an item take gate, [wgs, 2 wgs) take up. Each output is gemv1_block's, so the same bits as
// two fn_expert_gemv1 launches, at twice the sub-groups a launch and one launch fewer a layer.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gemv1_gu(__global const ushort *x, uint x_stride, __global const uint *members,
                               __global const uint *items, __global const uint *out_base,
                               __global const uchar *wg, __global const uchar *bases_g,
                               __global const ushort *abs_rows_g, __global const uchar *abs_bytes_g, __global const float *gsc_g,
                               __global const uchar *wu, __global const uchar *bases_u,
                               __global const ushort *abs_rows_u, __global const uchar *abs_bytes_u, __global const float *gsc_u,
                               __global const float *lut, __global float *out_g, __global float *out_u,
                               uint n, uint k, uint groups, uint wgs, uint item_count) {
  const uint it = get_group_id(0) / (2u * wgs);
  const uint rem = get_group_id(0) % (2u * wgs);
  const uint up = rem / wgs;
  const uint cb = (rem % wgs) * SGW + get_sub_group_id();
  if (up)
    gemv1_block(it, cb, x, x_stride, members, items, out_base, wu, bases_u, abs_rows_u, abs_bytes_u, lut, out_u, n, k,
                groups, 0.0f, gsc_u, item_count);
  else
    gemv1_block(it, cb, x, x_stride, members, items, out_base, wg, bases_g, abs_rows_g, abs_bytes_g, lut, out_g, n, k,
                groups, 0.0f, gsc_g, item_count);
}

// fn_expert_ks: the decode row's expert GEMV with K split over sub-groups. A work-group of SGW = 8 sub-groups
// holds 8 / KS row blocks x KS slices of K; each sub-group runs gemv1's per-tile fma chain over its slice,
// then the KS partials of a block are added in slice order, ((p0 + p1) + p2) + p3, and scaled once. A
// launch covers `mats` matrices of the same shape (gate and up: 2, down: 1), mat-major. Not the bits of
// fn_expert_gemv1 (the K sum is split): the CPU reference gates it.
#define KSPLIT 4
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_ks(__global const ushort *x, uint x_stride, __global const uint *members,
                         __global const uint *items, __global const uint *out_base,
                         __global const uchar *w0, __global const uchar *bases0, __global const ushort *abs_rows0,
                         __global const uchar *abs_bytes0, __global const float *gsc0, __global float *out0,
                         __global const uchar *w1, __global const uchar *bases1, __global const ushort *abs_rows1,
                         __global const uchar *abs_bytes1, __global const float *gsc1, __global float *out1,
                         __global const float *lut, uint n, uint k, uint groups, uint wgs, uint mats, uint item_count) {
  local float part[SGW][SG];
  const uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const uint per_mat = item_count * wgs;
  const uint mat = get_group_id(0) / per_mat;
  const uint rest = get_group_id(0) % per_mat;
  const uint it = rest / wgs;
  const uint bpw = SGW / KSPLIT;                                          // row blocks a work-group
  const uint cb = (rest % wgs) * bpw + sg / KSPLIT, slice = sg % KSPLIT;
  const uint nblk = n / 16u;
  const bool live = mat < mats && it < item_count && cb < nblk && items[3 * it + 2] != 0u;
  __global const uchar *w = mat ? w1 : w0;
  __global const uchar *bases = mat ? bases1 : bases0;
  __global const ushort *abs_rows = mat ? abs_rows1 : abs_rows0;
  __global const uchar *abs_bytes = mat ? abs_bytes1 : abs_bytes0;
  __global const float *gscales = mat ? gsc1 : gsc0;
  __global float *out = mat ? out1 : out0;
  // the item's row count is the same for every sub-group of the work-group (same item, same matrix): the
  // loop below, and its barriers, run the same number of times on every lane
  const uint cnt_wg = (mat < mats && it < item_count) ? items[3 * it + 2] : 0u;
  const uint cnt = live ? cnt_wg : 0u;
  const uint e = live ? items[3 * it] : 0u, first = live ? items[3 * it + 1] : 0u;
  const uint cols = k / 16u;
  const uint gper = groups / KSPLIT, gbeg = slice * gper, gend = gbeg + gper;
  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  const uchar base = live ? intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u)) : 0;
  const uint ord = (live && base == ABS_BASE) ? abs_rows[(ulong)e * n + cb * 16u + lane] : 0u;
  for (uint r = 0; r < cnt_wg; r++) {
    float acc = 0.0f;
    if (r < cnt) {
      __global const ushort *xp = x + (ulong)members[first + r] * x_stride;
      for (uint g0 = gbeg; g0 < gend; g0 += G1T) {
        uint4 wv[G1T];
        uchar nb[G1T];
        ushort xv[G1T][2];
#pragma unroll
        for (uint gg = 0; gg < G1T; gg++) {
          if (g0 + gg < gend) {
            const __global uchar *tp = wp + (ulong)(g0 + gg) * 272u;
            wv[gg] = vload4(0, (__global const uint *)(tp + lane * 16u));
            nb[gg] = intel_sub_group_block_read_uc((__global uchar *)(tp + 256u));
            xv[gg][0] = xp[(g0 + gg) * 32u + lane];
            xv[gg][1] = xp[(g0 + gg) * 32u + 16u + lane];
          }
        }
#pragma unroll
        for (uint gg = 0; gg < G1T; gg++) {
          if (g0 + gg < gend) {
            const uint g = g0 + gg;
            float s0, s1;
            if (base == ABS_BASE) {
              s0 = lut[abs_bytes[(ulong)ord * cols + 2u * g]];
              s1 = lut[abs_bytes[(ulong)ord * cols + 2u * g + 1u]];
            } else {
              s0 = lut[base + (nb[gg] & 15u)];
              s1 = lut[base + (nb[gg] >> 4)];
            }
#pragma unroll
            for (uint t = 0; t < 2; t++) {
              const int8 b = t ? dec16(wv[gg].z, wv[gg].w) : dec16(wv[gg].x, wv[gg].y);
              const short8 a = (short8)((short)xv[gg][t], 0, 0, 0, 0, 0, 0, 0);
              const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
              acc = fma(p.s0, t ? s1 : s0, acc);
            }
          }
        }
      }
    }
    part[sg][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (slice == 0 && r < cnt) {
      const uint s0i = sg;
      float tot = part[s0i][lane];
      for (uint q = 1; q < KSPLIT; q++) tot += part[s0i + q][lane];
      const float gs = gscales[(ulong)e * nblk + cb];
      out[(ulong)(out_base[it] + r) * n + cb * 16u + lane] = tot * gs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}


// fn_expert_kx (v3, notes/flash-v3-design.md §2.4): fn_expert_ks with an item's rows on the XMX together. Each 16x32
// weight tile of the item's expert is decoded once and carries up to 8 member rows in one DPAS A tile (fn_expert_ks
// re-reads and re-decodes the tile for every row). Same arguments, grid and K split; rows past 8 take further
// passes. The per-(column, 16-k) e4m3 scale multiplies all 8 rows' partial at once.
// fn_expert_kx1: the same with the whole K a sub-group (no K split): each row's sum is fn_expert_gemv1's (a 16-k DPAS
// product, then fma with its scale, k ascending), the expert tile decoded once for all the rows.
#ifndef KXQ
#define KXQ 4 // k32 weight tiles loaded ahead a sub-group (fn_expert_kx*)
#endif
#define FN_EXPERT_KX(NAME, KS_) \
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1))) \
kernel void NAME(__global const ushort *x, uint x_stride, __global const uint *members, \
                         __global const uint *items, __global const uint *out_base, \
                         __global const uchar *w0, __global const uchar *bases0, __global const ushort *abs_rows0, \
                         __global const uchar *abs_bytes0, __global const float *gsc0, __global float *out0, \
                         __global const uchar *w1, __global const uchar *bases1, __global const ushort *abs_rows1, \
                         __global const uchar *abs_bytes1, __global const float *gsc1, __global float *out1, \
                         __global const float *lut, uint n, uint k, uint groups, uint wgs, uint mats, uint item_count) { \
  local float part[SGW][8][SG]; \
  const uint lane = get_sub_group_local_id(), sg = get_sub_group_id(); \
  const uint per_mat = item_count * wgs; \
  const uint mat = get_group_id(0) / per_mat; \
  const uint rest = get_group_id(0) % per_mat; \
  const uint it = rest / wgs; \
  const uint bpw = SGW / KS_; \
  const uint cb = (rest % wgs) * bpw + sg / KS_, slice = sg % KS_; \
  const uint nblk = n / 16u; \
  const bool live = mat < mats && it < item_count && cb < nblk && items[3 * it + 2] != 0u; \
  __global const uchar *w = mat ? w1 : w0; \
  __global const uchar *bases = mat ? bases1 : bases0; \
  __global const ushort *abs_rows = mat ? abs_rows1 : abs_rows0; \
  __global const uchar *abs_bytes = mat ? abs_bytes1 : abs_bytes0; \
  __global const float *gscales = mat ? gsc1 : gsc0; \
  __global float *out = mat ? out1 : out0; \
  const uint cnt_wg = (mat < mats && it < item_count) ? items[3 * it + 2] : 0u; \
  const uint cnt = live ? cnt_wg : 0u; \
  const uint e = live ? items[3 * it] : 0u, first = live ? items[3 * it + 1] : 0u; \
  const uint cols = k / 16u; \
  const uint gper = groups / KS_, gbeg = slice * gper, gend = gbeg + gper; \
  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u; \
  const uchar base = live ? intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u)) : 0; \
  const uint ord = (live && base == ABS_BASE) ? abs_rows[(ulong)e * n + cb * 16u + lane] : 0u; \
  for (uint r0 = 0; r0 < cnt_wg; r0 += 8u) { \
    const uint nr = min(8u, cnt_wg - r0); \
    float8 acc = (float8)(0.0f); \
    if (r0 < cnt) { \
      __global const ushort *xr[8]; \
_Pragma("unroll") \
      for (uint r = 0; r < 8; r++) xr[r] = x + (ulong)members[first + r0 + min(r, nr - 1u)] * x_stride; \
      for (uint g0 = gbeg; g0 < gend; g0 += KXQ) { \
        uint4 wv[KXQ]; \
        uchar nb[KXQ]; \
_Pragma("unroll") \
        for (uint q = 0; q < KXQ; q++) { \
          const __global uchar *tp = wp + (ulong)min(g0 + q, gend - 1u) * 272u; \
          wv[q] = vload4(0, (__global const uint *)(tp + lane * 16u)); \
          nb[q] = intel_sub_group_block_read_uc((__global uchar *)(tp + 256u)); \
        } \
_Pragma("unroll") \
        for (uint q = 0; q < KXQ; q++) { \
          const uint g = g0 + q; \
          if (g < gend) { \
            float s0, s1; \
            if (base == ABS_BASE) { \
              s0 = lut[abs_bytes[(ulong)ord * cols + 2u * g]]; \
              s1 = lut[abs_bytes[(ulong)ord * cols + 2u * g + 1u]]; \
            } else { \
              s0 = lut[base + (nb[q] & 15u)]; \
              s1 = lut[base + (nb[q] >> 4)]; \
            } \
_Pragma("unroll") \
            for (uint t = 0; t < 2; t++) { \
              const int8 b = t ? dec16(wv[q].z, wv[q].w) : dec16(wv[q].x, wv[q].y); \
              short8 a; \
_Pragma("unroll") \
              for (uint r = 0; r < 8; r++) a[r] = r < nr ? (short)xr[r][g * 32u + t * 16u + lane] : (short)0; \
              const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f)); \
              acc = fma(p, (float8)(t ? s1 : s0), acc); \
            } \
          } \
        } \
      } \
    } \
_Pragma("unroll") \
    for (uint r = 0; r < 8; r++) part[sg][r][lane] = acc[r]; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (slice == 0 && r0 < cnt) { \
      const float gs = gscales[(ulong)e * nblk + cb]; \
      for (uint r = 0; r < nr; r++) { \
        float tot = part[sg][r][lane]; \
        for (uint q = 1; q < KS_; q++) tot += part[sg + q][r][lane]; \
        out[(ulong)(out_base[it] + r0 + r) * n + cb * 16u + lane] = tot * gs; \
      } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
  } \
}
FN_EXPERT_KX(fn_expert_kx, KSPLIT)
FN_EXPERT_KX(fn_expert_kx1, 1)

// fn_expert_kxp (v3 prompt chunks, notes/flash-v3-design.md §4): launchExpert's arguments (a sub-group an (item,
// 16-row block), the whole K). The weight-group loop is outermost: each 16x32 tile is decoded once and carries up
// to 32 member rows (four DPAS A tiles of 8), so an expert's weights are read once a chunk for up to 32 rows
// (fn_expert_gemm re-reads and re-decodes them every 16-row pass). Further passes past 32 rows.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_kxp(__global const ushort *x, uint x_stride, __global const uint *members,
                          __global const uint *items, __global const uint *out_base,
                          __global const uchar *w, __global const uchar *bases,
                          __global const ushort *abs_rows, __global const uchar *abs_bytes,
                          __global const float *lut, __global float *out,
                          uint n, uint k, uint groups, uint wgs, float gscale,
                          __global const float *gscales, uint item_count) {
  const uint it = get_group_id(0) / wgs;
  const uint cb = (get_group_id(0) % wgs) * SGW + get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nblk = n / 16u;
  if (it >= item_count || cb >= nblk) return;
  const uint cnt = items[3 * it + 2];
  if (cnt == 0) return;
  const uint e = items[3 * it], first = items[3 * it + 1], ob = out_base[it];
  const uint cols = k / 16u;
  const float gs = (gscales == 0) ? gscale : gscales[(ulong)e * nblk + cb];
  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  const uchar base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
  const uint ord = (base == ABS_BASE) ? abs_rows[(ulong)e * n + cb * 16u + lane] : 0u;
  for (uint r0 = 0; r0 < cnt; r0 += 32u) {
    const uint nr = min(32u, cnt - r0);
    const uint nt = (nr + 7u) / 8u;
    uint xo[32];
#pragma unroll
    for (uint r = 0; r < 32; r++) xo[r] = members[first + r0 + min(r, nr - 1u)] * x_stride;
    float8 acc[4];
#pragma unroll
    for (uint q = 0; q < 4; q++) acc[q] = (float8)(0.0f);
    for (uint g = 0; g < groups; g++) {
      const __global uchar *tp = wp + (ulong)g * 272u;
      const uint4 wv = vload4(0, (__global const uint *)(tp + lane * 16u));
      const uchar nb = intel_sub_group_block_read_uc((__global uchar *)(tp + 256u));
      float s0, s1;
      if (base == ABS_BASE) {
        s0 = lut[abs_bytes[(ulong)ord * cols + 2u * g]];
        s1 = lut[abs_bytes[(ulong)ord * cols + 2u * g + 1u]];
      } else {
        s0 = lut[base + (nb & 15u)];
        s1 = lut[base + (nb >> 4)];
      }
#pragma unroll
      for (uint t = 0; t < 2; t++) {
        const int8 b = t ? dec16(wv.z, wv.w) : dec16(wv.x, wv.y);
        const uint kk = g * 32u + t * 16u + lane;
#pragma unroll
        for (uint q = 0; q < 4; q++) {
          if (q < nt) {
            short8 a;
#pragma unroll
            for (uint r = 0; r < 8; r++) a[r] = (q * 8u + r < nr) ? (short)x[xo[q * 8u + r] + kk] : (short)0;
            const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
            acc[q] = fma(p, (float8)(t ? s1 : s0), acc[q]);
          }
        }
      }
    }
#pragma unroll
    for (uint q = 0; q < 4; q++)
#pragma unroll
      for (uint r = 0; r < 8; r++) {
        const uint row = q * 8u + r;
        if (row < nr) out[(ulong)(ob + r0 + row) * n + cb * 16u + lane] = acc[q][r] * gs;
      }
  }
}

#ifdef PX
// fn_expert_px: a prompt chunk's experts in fn_expert_gemm's arithmetic, on a schedule without activation staging
// (notes/flash-expert-gemm-v2.md in the ops notes). A work-group is 4 sub-groups on one item, each owning PXNB N16
// blocks and all the item's rows, 32 a pass in ceil(rows / 8) m8 tiles (not a fixed 4). Its A tiles come straight
// from the activations by row: a block read of 32 k a row (lane j: k0 + j and k0 + 16 + j, the DPAS A layout),
// through the row offsets in SLM (one barrier, at the start); rows past the item read its last row and are not
// stored. Each block's B is decoded once a k16 and used by every tile. Per output element the order is
// fn_expert_gemm's: k ascending, a DPAS from zero a k16, acc = fma(partial, scale, acc), x weight_scale_2 at the
// end, so its bits are fn_expert_gemm's.
#ifndef PXNB
#define PXNB 2
#endif
#define PXSG 4
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(SG * PXSG, 1, 1)))
kernel void fn_expert_px(__global const ushort *x, uint x_stride, __global const uint *members,
                         __global const uint *items, __global const uint *out_base,
                         __global const uchar *w, __global const uchar *bases,
                         __global const ushort *abs_rows, __global const uchar *abs_bytes,
                         __global const float *lut, __global float *out,
                         uint n, uint k, uint groups, uint wgs, float gscale,
                         __global const float *gscales, uint item_count) {
  __local float lut_s[256];
  __local uint rowoff[1024];
  const uint tid = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  const uint it = get_group_id(0) / wgs;
  const uint e = items[3 * it];
  const uint first = items[3 * it + 1];
  const uint cnt = min(items[3 * it + 2], 1024u);
  for (uint i = tid; i < 256u; i += SG * PXSG) lut_s[i] = lut[i];
  for (uint i = tid; i < cnt; i += SG * PXSG) rowoff[i] = members[first + i] * x_stride;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (cnt == 0) return;
  const uint nblk = n / 16u;
  const uint cols = k / 16u;
  const uint ob = out_base[it];
  const uint cb0 = ((get_group_id(0) % wgs) * PXSG + sg) * PXNB;
  if (cb0 >= nblk) return;
  bool act[PXNB];
  float gs[PXNB];
  uchar base[PXNB];
  uint ord[PXNB];
  __global const uchar *wp[PXNB];
#pragma unroll
  for (uint j = 0; j < PXNB; j++) {
    const uint cb = cb0 + j;
    act[j] = cb < nblk;
    const uint cbc = act[j] ? cb : cb0;
    gs[j] = (gscales == 0) ? gscale : gscales[(ulong)e * nblk + cbc];
    wp[j] = w + ((ulong)e * nblk + cbc) * (ulong)groups * 272u;
    base[j] = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cbc * 16u));
    ord[j] = (base[j] == ABS_BASE) ? abs_rows[(ulong)e * n + cbc * 16u + lane] : 0;
  }
  for (uint r0 = 0; r0 < cnt; r0 += 32u) {
    const uint nr = min(32u, cnt - r0);
    const uint nt = (nr + 7u) / 8u;
    float8 acc[4][PXNB];
#pragma unroll
    for (uint q = 0; q < 4; q++)
#pragma unroll
      for (uint j = 0; j < PXNB; j++) acc[q][j] = 0.0f;
    for (uint g = 0; g < groups; g++) {
      uint4 wv[PXNB];
      uchar nb[PXNB];
#pragma unroll
      for (uint j = 0; j < PXNB; j++) {
        wv[j] = vload4(0, (__global const uint *)(wp[j] + (ulong)g * 272u + lane * 16u));
        nb[j] = intel_sub_group_block_read_uc((__global uchar *)(wp[j] + (ulong)g * 272u + 256u));
      }
      // the k32 group's A: a tile's 8 rows, two k16 halves each
      short8 a[4][2];
#pragma unroll
      for (uint q = 0; q < 4; q++) {
        if (q < nt) {
#pragma unroll
          for (uint r = 0; r < 8; r++) {
            const uint row = min(r0 + q * 8u + r, cnt - 1u);
            const ushort2 v = intel_sub_group_block_read_us2(x + rowoff[row] + g * 32u);
            a[q][0][r] = as_short(v.s0);
            a[q][1][r] = as_short(v.s1);
          }
        }
      }
#pragma unroll
      for (uint j = 0; j < PXNB; j++) {
        float s0, s1;
        if (base[j] == ABS_BASE) {
          s0 = lut_s[abs_bytes[(ulong)ord[j] * cols + 2u * g]];
          s1 = lut_s[abs_bytes[(ulong)ord[j] * cols + 2u * g + 1u]];
        } else {
          s0 = lut_s[base[j] + (nb[j] & 15u)];
          s1 = lut_s[base[j] + (nb[j] >> 4)];
        }
#pragma unroll
        for (uint t = 0; t < 2; t++) {
          const int8 b = t ? dec16(wv[j].z, wv[j].w) : dec16(wv[j].x, wv[j].y);
          const float sv = t ? s1 : s0;
#pragma unroll
          for (uint q = 0; q < 4; q++) {
            if (q < nt) {
              const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a[q][t], b, (float8)(0.0f));
              acc[q][j] = fma(p, (float8)(sv), acc[q][j]);
            }
          }
        }
      }
    }
#pragma unroll
    for (uint j = 0; j < PXNB; j++) {
      if (!act[j]) continue;
#pragma unroll
      for (uint q = 0; q < 4; q++) {
        if (q >= nt) continue;
        const float8 gv = acc[q][j] * gs[j];
#pragma unroll
        for (uint i = 0; i < 8; i++) {
          const uint r = r0 + q * 8u + i;
          if (r < cnt) out[(ulong)(ob + r) * n + (cb0 + j) * 16u + lane] = gv[i];
        }
      }
    }
  }
}
#endif

#ifdef GX
#ifndef GXR
#define GXR 32 // rows a pass (32 or 64): 64 decodes a big item's weights half as often, the same per-row sums
#endif
#define GXT (GXR / 8)
#if defined(GXTIER) && GXT != 4
#error "GXTIER: tiers 1 to 4 (GXR 32)"
#endif
// fn_expert_gx: fn_expert_gemm's arithmetic and pass split over a contiguous activation plane: an item's rows at
// X + first * x_stride (gate/up: exp_gather's copy of the routed rows; down: actd, already in pair order), so a 16-k
// step's four A tiles are one 2D block read (rows past the item read as zero, not stored). No SLM staging, no
// barriers in the k loop. Per output element: k ascending, a DPAS from zero a k16, acc = fma(partial, scale, acc),
// x weight_scale_2: fn_expert_gemm's bits.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gx(__global const ushort *x, uint x_stride, __global const uint *members,
                         __global const uint *items, __global const uint *out_base,
                         __global const uchar *w, __global const uchar *bases,
                         __global const ushort *abs_rows, __global const uchar *abs_bytes,
                         __global const float *lut, __global float *out,
                         uint n, uint k, uint groups, uint wgs, float gscale,
                         __global const float *gscales, uint item_count) {
  __local float lut_s[256];
  const uint tid = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  for (uint i = tid; i < 256u; i += WGL) lut_s[i] = lut[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint it = get_group_id(0) / wgs;
  const uint cb = (get_group_id(0) % wgs) * SGW + sg;
  const uint nblk = n / 16u;
  const uint cols = k / 16u;
  const uint e = items[3 * it];
  const uint first = items[3 * it + 1];
  const uint cnt = items[3 * it + 2];
  const uint ob = out_base[it];
  if (cb >= nblk || cnt == 0) return;
  const float gs = (gscales == 0) ? gscale : gscales[(ulong)e * nblk + cb];
  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  const uchar base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
  const uint ord = (base == ABS_BASE) ? abs_rows[(ulong)e * n + cb * 16u + lane] : 0;
  __global const ushort *xa = x + (ulong)first * x_stride;
  for (uint r0 = get_group_id(1) * GXR; r0 < cnt; r0 += GXR * get_num_groups(1)) {
    float8 acc[GXT];
#pragma unroll
    for (uint h = 0; h < GXT; h++) acc[h] = 0.0f;
    for (uint s = 0; s < k / 128u; s++) {
      uint4 wv[4];
      uchar nb[4];
#pragma unroll
      for (uint gg = 0; gg < 4; gg++) {
        const __global uchar *gb = wp + (ulong)(s * 4u + gg) * 272u;
        wv[gg] = vload4(0, (__global const uint *)(gb + lane * 16u));
        nb[gg] = intel_sub_group_block_read_uc((__global uchar *)(gb + 256u));
      }
#pragma unroll
      for (uint gg = 0; gg < 4; gg++) {
        const uint g = s * 4u + gg;
        float s0, s1;
        if (base == ABS_BASE) {
          s0 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g]];
          s1 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g + 1u]];
        } else {
          s0 = lut_s[base + (nb[gg] & 15u)];
          s1 = lut_s[base + (nb[gg] >> 4)];
        }
#pragma unroll
        for (uint t = 0; t < 2; t++) {
          const int8 b = t ? dec16(wv[gg].z, wv[gg].w) : dec16(wv[gg].x, wv[gg].y);
          const float sv = t ? s1 : s0;
          ushort a32[GXR];
#pragma unroll
          for (uint hb = 0; hb < GXR / 32; hb++)
            intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)xa, k * 2, cnt, x_stride * 2, (int2)(g * 32u + t * 16u, r0 + hb * 32u), a32 + hb * 32);
#pragma unroll
          for (uint h = 0; h < GXT; h++) {
            short8 a;
#pragma unroll
            for (uint q = 0; q < 8; q++) a[q] = as_short(a32[h * 8 + q]);
            const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
            acc[h] = fma(p, (float8)(sv), acc[h]);
          }
        }
      }
    }
#pragma unroll
    for (uint h = 0; h < GXT; h++) {
      const float8 gv = acc[h] * gs;
#pragma unroll
      for (uint i = 0; i < 8; i++) {
        const uint r = r0 + 8 * h + i;
        if (r < cnt) out[(ulong)(ob + r) * n + cb * 16u + lane] = gv[i];
      }
    }
  }
}

// exp_gather: an item's routed rows of x (members, pair order) into the contiguous plane XG [pairs][k], a work-group
// an item (the card's own experts' rows only), 8 halves a lane.
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void exp_gather(__global const ushort *x, __global const uint *members, __global ushort *xg, uint k,
                       __global const uint *items) {
  const uint it = get_group_id(0);
  const uint first = items[3 * it + 1], cnt = items[3 * it + 2];
  const uint per = k / 8u;
  for (uint i = get_local_id(0); i < cnt * per; i += 256u) {
    const uint p = first + i / per, c = (i % per) * 8u;
    vstore8(vload8(0, x + (ulong)members[p] * k + c), 0, xg + (ulong)p * k + c);
  }
}

// exp_gather_p (Q4_XGATHER_P): exp_gather's copy by pairs instead of items: a sub-group a (row, k) pair of the chunk
// copies the row of x to XG at the pair's global slot when this card owns its expert (rs[p] is that slot, ~0 when
// another card does), so an ~80-row item no longer runs on one work-group while the rest wait (226 us a layer at a
// 1,024-row chunk, ~115 GB/s). The same bytes at the same places. Grid: ceil(pairs / 16) work-groups of 16 sub-groups.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(256, 1, 1)))
kernel void exp_gather_p(__global const ushort *x, __global const uint *rs, __global ushort *xg, uint k, uint topk,
                         uint pairs) {
  const uint p = get_group_id(0) * 16u + get_sub_group_id();
  if (p >= pairs) return;
  const uint s = rs[p];
  if (s == 0xffffffffu) return;
  const uint lane = get_sub_group_local_id();
  __global const ushort *src = x + (ulong)(p / topk) * k;
  __global ushort *dst = xg + (ulong)s * k;
  for (uint c = lane * 8u; c < k; c += SG * 8u) vstore8(vload8(0, src + c), 0, dst + c);
}

// exp_gather_b (Q4_XGATHER_B): exp_gather_p's copy with a row's loads all in flight before its stores. exp_gather_p's
// loop is 20 dependent rounds of four 4-byte loads -> wait -> four stores (vload8 at an unknown alignment), so a live
// sub-group waits out 20 load latencies for 5 KB (148.6 us a layer at a 1,024-row chunk). Here a row is XGB_N
// sub-group block reads of 512 B (lane j: dwords j, 16 + j, ...) issued back to back, then the block writes of the
// same dwords to the same offsets: the same bytes at the same places. k a multiple of 256 (rows 64-B aligned).
// Grid: ceil(pairs / 8) work-groups of 8 sub-groups (fewer dead sub-groups holding a work-group's slots).
#ifndef XGB_N
#define XGB_N 10 // 512-B block reads a round: 10 = a 2,560-half row in one round
#endif
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void exp_gather_b(__global const ushort *x, __global const uint *rs, __global ushort *xg, uint k, uint topk,
                         uint pairs) {
  const uint p = get_group_id(0) * 8u + get_sub_group_id();
  if (p >= pairs) return;
  const uint s = rs[p];
  if (s == 0xffffffffu) return;
  __global const uint *src = (__global const uint *)(x + (ulong)(p / topk) * k);
  __global uint *dst = (__global uint *)(xg + (ulong)s * k);
  for (uint c0 = 0; c0 < k / 2u; c0 += XGB_N * 128u) {
    uint8 v[XGB_N];
#pragma unroll
    for (uint i = 0; i < XGB_N; i++)
      if (c0 + i * 128u < k / 2u) v[i] = as_uint8(intel_sub_group_block_read8(src + c0 + i * 128u));
#pragma unroll
    for (uint i = 0; i < XGB_N; i++)
      if (c0 + i * 128u < k / 2u) intel_sub_group_block_write8(dst + c0 + i * 128u, v[i]);
  }
}

// A k32 group's two 16-block scales (fn_expert_gx's lookup: the row's E4M3 base + nibble, or the verbatim sidecar).
inline float2 gx_scales(uchar base, uint ord, uchar nib, __local const float *lut_s, __global const uchar *abs_bytes,
                        uint cols, uint g) {
  if (base == ABS_BASE) return (float2)(lut_s[abs_bytes[(ulong)ord * cols + 2u * g]], lut_s[abs_bytes[(ulong)ord * cols + 2u * g + 1u]]);
  return (float2)(lut_s[base + (nib & 15u)], lut_s[base + (nib >> 4)]);
}

// GXB (the fn_expert_gxb image, Q4_GX_B; the same bits): the B operand of fn_expert_gx2 / fn_expert_gxgu from a
// 256-entry byte -> half2 table in SLM (fn_expert_kxv's b1 trick): the table is fp4pair() of every byte, filled before
// the work-group's first barrier, so a byte's entry is dec16's half2 for it by construction; a half2 costs a shift, a
// bit-op and one SLM gather in place of fp4pair's ~16 instructions (the gxgu slice loop: ~1,400 of its 3,203 were the
// decode). GXB_REP: the table held REP times, entry (byte, lane % REP) at byte * REP + lane % REP (fewer lanes of a
// gather in one bank) at 1 KB x REP of SLM.
#ifdef GXB
#ifndef GXB_REP
#define GXB_REP 1
#endif
#define GXB_T(v, sh) bt_s[((((v) >> (sh)) & 255u) * GXB_REP) | lb]
inline int8 gx_dec16(uint w0, uint w1, __local const uint *bt_s, uint lb) {
  return (int8)((int)GXB_T(w0, 0), (int)GXB_T(w0, 8), (int)GXB_T(w0, 16), (int)GXB_T(w0, 24),
                (int)GXB_T(w1, 0), (int)GXB_T(w1, 8), (int)GXB_T(w1, 16), (int)GXB_T(w1, 24));
}
#define GX_DEC16(w0, w1) gx_dec16(w0, w1, bt_s, lb)
#define GX_BT_PARAM , __local const uint *bt_s, uint lb
#define GX_BT_ARG , bt_s, lb
#define GX_BT_DECL                                                                                          \
  __local uint bt_s[256 * GXB_REP];                                                                         \
  const uint lb = get_sub_group_local_id() % GXB_REP;
#define GX_BT_FILL                                                                                          \
  for (uint i = tid; i < 256u; i += WGL) {                                                                  \
    const uint v = fp4pair(i);                                                                              \
    _Pragma("unroll") for (uint c = 0; c < GXB_REP; c++) bt_s[i * GXB_REP + c] = v;                         \
  }
#else
#define GX_DEC16(w0, w1) dec16(w0, w1)
#define GX_BT_PARAM
#define GX_BT_ARG
#define GX_BT_DECL
#define GX_BT_FILL
#endif

// B scaled by its 16-block scale in fp16 (GXPRE32): an E2M1 code (<= 2 significant bits) times an E4M3 scale (<= 4,
// 2^-9..480) has <= 6 significant bits and stays a normal fp16 (>= 2^-10), so every product is exact.
inline int8 gx_prescale(int8 b, float sv) {
  const half2 sh = (half2)((half)sv, (half)sv);
  return (int8)(as_int(as_half2(b.s0) * sh), as_int(as_half2(b.s1) * sh), as_int(as_half2(b.s2) * sh), as_int(as_half2(b.s3) * sh),
                as_int(as_half2(b.s4) * sh), as_int(as_half2(b.s5) * sh), as_int(as_half2(b.s6) * sh), as_int(as_half2(b.s7) * sh));
}

// A slice's four k32 weight groups of one 16-column block: 16 code bytes a lane and the nibble byte (fn_expert_gx's loads).
inline void gx_wload(__private uint4 *wv, __private uchar *nb, __global const uchar *wp, uint s, uint lane) {
#pragma unroll
  for (uint gg = 0; gg < 4; gg++) {
    const __global uchar *gb = wp + (ulong)(s * 4u + gg) * 272u;
    wv[gg] = vload4(0, (__global const uint *)(gb + lane * 16u));
    nb[gg] = intel_sub_group_block_read_uc((__global uchar *)(gb + 256u));
  }
}

// A pass's GXR rows x 16 k of the plane at column kc as DPAS A tiles (rows past the item read as zero).
inline void gx_aread(__private ushort *a32, __global const ushort *xa, uint k, uint cnt, uint x_stride, uint kc, uint r0) {
#pragma unroll
  for (uint hb = 0; hb < GXR / 32; hb++)
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)xa, k * 2, cnt, x_stride * 2, (int2)(kc, r0 + hb * 32u), a32 + hb * 32);
}

// GXU (Q4_GX_B=ua / w / w0; the same bits): a column block's scales with no per-lane branch when none of its 16 rows
// is held verbatim (anyabs = sub_group_any(base == ABS_BASE), once a block: fn_expert_kxv's test). gx_scales' branch
// on the lane's own base puts a goto / join pair (and the sidecar's 64-bit address math on its other side) around
// every k32 group's two lookups; the uniform test jumps over all of it, and the fast path reads the same lut_s entries.
#ifdef GXU
inline float2 gx_scales_u(bool anyabs, uchar base, uint ord, uchar nib, __local const float *lut_s,
                          __global const uchar *abs_bytes, uint cols, uint g) {
  if (!anyabs) return (float2)(lut_s[base + (nib & 15u)], lut_s[base + (nib >> 4)]);
  return gx_scales(base, ord, nib, lut_s, abs_bytes, cols, g);
}
#define GX_SCALES(any, base, ord, nib, ab, g) gx_scales_u(any, base, ord, nib, lut_s, ab, cols, g)
#define GX_ANY_PARAM , bool anyabs
#define GX_ANY_ARG , anyabs
#define GX_ANY2_PARAM , __private const bool *anyabs
#else
#define GX_SCALES(any, base, ord, nib, ab, g) gx_scales(base, ord, nib, lut_s, ab, cols, g)
#define GX_ANY_PARAM
#define GX_ANY_ARG
#define GX_ANY2_PARAM
#endif

// GXAP (Q4_GX_B=ua / w; the same bits): the next k32 group's A tiles (GXR rows x 32 k of the plane) into the cache by
// one 2D block prefetch a group, so the group's 2D reads (issued right before its first DPAS) hit L1 instead of
// waiting on L2: XG / actd were written by the kernel before and each item's 5 (gate/up) or 20 (down) work-groups
// run on different Xe cores. Rows past the item are outside the surface (height cnt): not fetched.
#ifdef GXAP
inline void gx_apref(__global const ushort *xa, uint k, uint cnt, uint x_stride, uint g, uint r0) {
  if (g < k / 32u) {
#pragma unroll
    for (uint hb = 0; hb < GXR / 32; hb++)
      intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)xa, k * 2, cnt, x_stride * 2, (int2)(g * 32u, r0 + hb * 32u));
  }
}
#define GX_APREF(xa, g) gx_apref(xa, k, cnt, x_stride, g, r0)
#else
#define GX_APREF(xa, g)
#endif

// GXP0 (Q4_GX_B=ua / w / w0; the same bits): the first slice's weights of the sub-group's block (both matrices in gxgu)
// into the cache before the work-group's LUT copy and barrier, so that DRAM latency overlaps the prologue instead of
// following it (a gx2 sub-group runs only 5 slices). gx_wpref: 3 sub-group block prefetches of 512 B from the 64-B
// line at or below slice s's first byte (4 x 272 B + up to 63 B of lead-in <= 1,536 B; the blocks are packed back to
// back, so not 64-B aligned: KXV_PREF's form). The window ends <= 448 B past slice s, inside the block's own tiles
// whenever slice s + 1 exists (gx_wpref is only called then).
#if defined(GXP0) || defined(GXW)
inline void gx_wpref(__global const uchar *wp, uint s) {
  const __global uint *pp = (const __global uint *)((ulong)(wp + (ulong)s * 1088u) & ~(ulong)63);
  intel_sub_group_block_prefetch_ui8(pp);
  intel_sub_group_block_prefetch_ui8(pp + 128);
  intel_sub_group_block_prefetch_ui8(pp + 256);
}
#endif

// fn_expert_gx2's pass: rows r0 .. r0 + 8 nt - 1 of the item (nt live m8 tiles); GXTIER as gxgu_pass.
__attribute__((always_inline)) inline void gx2_pass(const uint nt, uint r0, uint cnt, uint k, uint x_stride, uint n, uint cb,
                                                   uint lane, uint ob, uint cols, uchar base, uint ord, float gs,
                                                   __global const uchar *wp, __global const uchar *abs_bytes,
                                                   __global const ushort *xa, __local const float *lut_s,
                                                   __global float *out GX_BT_PARAM GX_ANY_PARAM) {
  float8 acc[GXT];
#pragma unroll
  for (uint h = 0; h < GXT; h++) acc[h] = 0.0f;
#ifdef GXPF
  uint4 wv[4];
  uchar nb[4];
  gx_wload(wv, nb, wp, 0, lane);
#endif
  for (uint s = 0; s < k / 128u; s++) {
#ifdef GXPF
    uint4 wn[4];
    uchar nn[4];
    if (s + 1u < k / 128u) gx_wload(wn, nn, wp, s + 1u, lane); // the next slice in flight under this one's math
#else
    uint4 wv[4];
    uchar nb[4];
    gx_wload(wv, nb, wp, s, lane);
#endif
#ifdef GXTIER
    float2 sc4[4]; // the slice's scales first: their per-lane branch (verbatim rows) then splits no k32 group's math
#pragma unroll
    for (uint gg = 0; gg < 4; gg++) sc4[gg] = GX_SCALES(anyabs, base, ord, nb[gg], abs_bytes, s * 4u + gg);
#endif
#pragma unroll
    for (uint gg = 0; gg < 4; gg++) {
      const uint g = s * 4u + gg;
#ifdef GXTIER
      const float2 sc = sc4[gg];
#else
      const float2 sc = GX_SCALES(anyabs, base, ord, nb[gg], abs_bytes, g);
#endif
      GX_APREF(xa, g + 1u);
#ifdef GXPRE32
      float8 ch[GXT];
#endif
#ifdef GXPF
      ushort a64[2][GXR]; // both k16 halves' A tiles issued before the first DPAS
#pragma unroll
      for (uint t = 0; t < 2; t++) gx_aread(a64[t], xa, k, cnt, x_stride, g * 32u + t * 16u, r0);
#endif
#pragma unroll
      for (uint t = 0; t < 2; t++) {
        const int8 b = t ? GX_DEC16(wv[gg].z, wv[gg].w) : GX_DEC16(wv[gg].x, wv[gg].y);
        const float sv = t ? sc.y : sc.x;
#ifdef GXPRE32
        const int8 bs = gx_prescale(b, sv);
#endif
#ifdef GXPF
        __private ushort *a32 = a64[t];
#else
        ushort a32[GXR];
        gx_aread(a32, xa, k, cnt, x_stride, g * 32u + t * 16u, r0);
#endif
#pragma unroll
        for (uint h = 0; h < GXT; h++) {
          if (h < nt) {
            short8 a;
#pragma unroll
            for (uint q = 0; q < 8; q++) a[q] = as_short(a32[h * 8 + q]);
#ifdef GXPRE32
            ch[h] = intel_sub_group_f16_f16_matrix_mad_k16(a, bs, t ? ch[h] : (float8)(0.0f));
#else
            const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
            acc[h] = fma(p, (float8)(sv), acc[h]);
#endif
          }
        }
      }
#ifdef GXPRE32
#pragma unroll
      for (uint h = 0; h < GXT; h++)
        if (h < nt) acc[h] += ch[h];
#endif
    }
#ifdef GXPF
#pragma unroll
    for (uint gg = 0; gg < 4; gg++) {
      wv[gg] = wn[gg];
      nb[gg] = nn[gg];
    }
#endif
  }
#pragma unroll
  for (uint h = 0; h < GXT; h++) {
    if (h >= nt) continue;
    const float8 gv = acc[h] * gs;
#pragma unroll
    for (uint i = 0; i < 8; i++) {
      const uint r = r0 + 8 * h + i;
      if (r < cnt) out[(ulong)(ob + r) * n + cb * 16u + lane] = gv[i];
    }
  }
}

#ifdef GXW
#ifndef GXU
#error "GXW: with GXU (gx_scales_w takes the block's anyabs)"
#endif
// GXW (Q4_GX_B=w; with GXB, GXTIER, GXU, GXAP, GXP0; the same bits): the weights one k32 group ahead in registers
// instead of GXPF's whole next slice (gxgu: wv + wn of both matrices, 64 GRF -> 16), the slice after this one into
// the cache (gx_wpref) for those loads to hit. In the default gxgu image the 64 GRF of slice buffers leave one 8-GRF
// DPAS destination for every tile (each dpas -> wait -> 8 folds -> the next dpas into the same registers: the tier-3
// slice loop's 48 DPAS serialized); the room goes to the DPAS destinations. Each group's scales are looked up from its
// own nibble byte just before its math (the same entries as the slice-first lookup). Per output: k ascending, a DPAS
// from zero a k16, acc = fma(partial, scale, acc), x weight_scale_2: gx2_pass's arithmetic op for op.
// The nibble byte and the row's base are held as 32-bit lanes: with uchar operands the two lookups' indices cost ~10
// byte moves (the ISA's b <-> w <-> ub conversions); base + (nib & 15) is the same integer either way.
inline void gx_wload1(__private uint4 *wv, __private uint *nb, __global const uchar *wp, uint g, uint lane) {
  const __global uchar *gb = wp + (ulong)g * 272u;
  *wv = vload4(0, (__global const uint *)(gb + lane * 16u));
  *nb = intel_sub_group_block_read_uc((__global uchar *)(gb + 256u));
}
inline float2 gx_scales_w(bool anyabs, uint base, uint ord, uint nib, __local const float *lut_s,
                          __global const uchar *abs_bytes, uint cols, uint g) {
  if (!anyabs) return (float2)(lut_s[base + (nib & 15u)], lut_s[base + (nib >> 4)]);
  return gx_scales((uchar)base, ord, (uchar)nib, lut_s, abs_bytes, cols, g);
}


__attribute__((always_inline)) inline void gx2_pass_w(const uint nt, uint r0, uint cnt, uint k, uint x_stride, uint n,
                                                     uint cb, uint lane, uint ob, uint cols, uchar base, uint ord,
                                                     float gs, __global const uchar *wp, __global const uchar *abs_bytes,
                                                     __global const ushort *xa, __local const float *lut_s,
                                                     __global float *out GX_BT_PARAM GX_ANY_PARAM) {
  float8 acc[GXT];
#pragma unroll
  for (uint h = 0; h < GXT; h++) acc[h] = 0.0f;
  const uint ns = k / 128u, groups = k / 32u;
  const uint bu = base;
  uint4 wq;
  uint nq;
  gx_wload1(&wq, &nq, wp, 0u, lane);
  for (uint s = 0; s < ns; s++) {
    if (s + 2u < ns) gx_wpref(wp, s + 1u); // never the last slice (gx_wpref's window)
#pragma unroll
    for (uint gg = 0; gg < 4; gg++) {
      const uint g = s * 4u + gg;
      uint4 wn;
      uint nn;
      if (g + 1u < groups) gx_wload1(&wn, &nn, wp, g + 1u, lane);
      const float2 sc = gx_scales_w(anyabs, bu, ord, nq, lut_s, abs_bytes, cols, g);
      ushort a64[2][GXR];
#pragma unroll
      for (uint t = 0; t < 2; t++) gx_aread(a64[t], xa, k, cnt, x_stride, g * 32u + t * 16u, r0);
      GX_APREF(xa, g + 1u);
#pragma unroll
      for (uint t = 0; t < 2; t++) {
        const int8 b = t ? GX_DEC16(wq.z, wq.w) : GX_DEC16(wq.x, wq.y);
        const float sv = t ? sc.y : sc.x;
#pragma unroll
        for (uint h = 0; h < GXT; h++) {
          if (h < nt) {
            short8 a;
#pragma unroll
            for (uint q = 0; q < 8; q++) a[q] = as_short(a64[t][h * 8 + q]);
            const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
            acc[h] = fma(p, (float8)(sv), acc[h]);
          }
        }
      }
      if (g + 1u < groups) {
        wq = wn;
        nq = nn;
      }
    }
  }
#pragma unroll
  for (uint h = 0; h < GXT; h++) {
    if (h >= nt) continue;
    const float8 gv = acc[h] * gs;
#pragma unroll
    for (uint i = 0; i < 8; i++) {
      const uint r = r0 + 8 * h + i;
      if (r < cnt) out[(ulong)(ob + r) * n + cb * 16u + lane] = gv[i];
    }
  }
}

#ifdef GX2N
#ifndef GXU
#error "GX2N: with GXW and GXU"
#endif
// GX2N (the fn_expert_gxbtw0n / w0na images, Q4_GX2V=n2 / n2a; with GXW; the same bits): fn_expert_gx2's sub-group
// owns two adjacent 16-column blocks cb0, cb0 + 1 (their weights are back to back: [e][cb][groups][272]) instead of
// one, so each k16's A tiles (one pair of 2D reads a k32 group) feed 2 x nt DPAS instead of nt, both blocks' next
// groups load together, and the grid is half the work-groups (half the dead y groups, half the LUT / table prologues).
// fn_expert_gxgu does the same with gate and up. Per output element (block m, row, column): k ascending, a DPAS from
// zero a k16, acc = fma(partial, scale, acc), x the block's weight_scale_2: gx2_pass_w's arithmetic op for op.
// acc 2 x GXT float8 = 64 GRF (gxgu's).
__attribute__((always_inline)) inline void gx2_pass_w2(const uint nt, uint r0, uint cnt, uint k, uint x_stride, uint n,
                                                      uint cb0, uint lane, uint ob, uint cols, __private const uint *bu,
                                                      __private const uint *ord, __private const float *gs,
                                                      __global const uchar *__private const *wp,
                                                      __global const uchar *abs_bytes, __global const ushort *xa,
                                                      __local const float *lut_s, __global float *out GX_BT_PARAM,
                                                      __private const bool *anyabs) {
  float8 acc[2][GXT];
#pragma unroll
  for (uint m = 0; m < 2; m++)
#pragma unroll
    for (uint h = 0; h < GXT; h++) acc[m][h] = 0.0f;
  const uint ns = k / 128u, groups = k / 32u;
  uint4 wq[2];
  uint nq[2];
#pragma unroll
  for (uint m = 0; m < 2; m++) gx_wload1(&wq[m], &nq[m], wp[m], 0u, lane);
  for (uint s = 0; s < ns; s++) {
    if (s + 2u < ns) {
#pragma unroll
      for (uint m = 0; m < 2; m++) gx_wpref(wp[m], s + 1u);
    }
#pragma unroll
    for (uint gg = 0; gg < 4; gg++) {
      const uint g = s * 4u + gg;
      uint4 wn[2];
      uint nn[2];
      if (g + 1u < groups) {
#pragma unroll
        for (uint m = 0; m < 2; m++) gx_wload1(&wn[m], &nn[m], wp[m], g + 1u, lane);
      }
      float2 sc[2];
#pragma unroll
      for (uint m = 0; m < 2; m++) sc[m] = gx_scales_w(anyabs[m], bu[m], ord[m], nq[m], lut_s, abs_bytes, cols, g);
      ushort a64[2][GXR];
#pragma unroll
      for (uint t = 0; t < 2; t++) gx_aread(a64[t], xa, k, cnt, x_stride, g * 32u + t * 16u, r0);
#pragma unroll
      for (uint t = 0; t < 2; t++) {
#pragma unroll
        for (uint m = 0; m < 2; m++) {
          const int8 b = t ? GX_DEC16(wq[m].z, wq[m].w) : GX_DEC16(wq[m].x, wq[m].y);
          const float sv = t ? sc[m].y : sc[m].x;
#pragma unroll
          for (uint h = 0; h < GXT; h++) {
            if (h < nt) {
              short8 a;
#pragma unroll
              for (uint q = 0; q < 8; q++) a[q] = as_short(a64[t][h * 8 + q]);
              const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
              acc[m][h] = fma(p, (float8)(sv), acc[m][h]);
            }
          }
        }
      }
      if (g + 1u < groups) {
#pragma unroll
        for (uint m = 0; m < 2; m++) {
          wq[m] = wn[m];
          nq[m] = nn[m];
        }
      }
    }
  }
#pragma unroll
  for (uint h = 0; h < GXT; h++) {
    if (h >= nt) continue;
#pragma unroll
    for (uint m = 0; m < 2; m++) {
      const float8 gv = acc[m][h] * gs[m];
#pragma unroll
      for (uint i = 0; i < 8; i++) {
        const uint r = r0 + 8 * h + i;
        if (r < cnt) out[(ulong)(ob + r) * n + (cb0 + m) * 16u + lane] = gv[i];
      }
    }
  }
}
#endif

#ifdef GXA1
#ifndef GXU
#error "GXA1: with GXW and GXU"
#endif
// GXA1 (the fn_expert_gxbtw0a / w0na / w0ag images, Q4_GX2V=a / n2a / ga; with GXW; the same bits): fn_expert_gx2's k32
// groups with their A tiles read one group ahead into registers, so the two 2D block reads' latency runs under the
// group before's decode, DPAS and folds. In w0 they issue right before the group's first DPAS and the sub-group waits
// on them every group (its ISA: one sync.allwr on both 2D reads and the 16 table gathers, then the DPAS). Two buffers
// alternate by name (gx2_pass_wa calls gx2_grp_a four times a slice: ab0 -> ab1, ab1 -> ab0, ...), so nothing is
// copied (an indexed / selected buffer compiled to ~190 more movs a tier-3 slice). nbk (1, or 2 with GX2N) blocks share
// the tiles as in gx2_pass_w2. Per output element: k ascending, a DPAS from zero a k16, acc = fma(partial, scale,
// acc), x weight_scale_2: gx2_pass_w's arithmetic op for op, on the same A values (rows past the item read as zero).
__attribute__((always_inline)) inline void gx2_grp_a(const uint nbk, const uint nt, const uint g, uint groups, uint k,
                                                    uint cnt, uint x_stride, uint r0, uint cols, uint lane,
                                                    __private float8 (*acc)[GXT], __private uint4 *wq, __private uint *nq,
                                                    __private const uint *bu, __private const uint *ord,
                                                    __global const uchar *__private const *wp,
                                                    __global const uchar *abs_bytes, __global const ushort *xa,
                                                    __local const float *lut_s, __private ushort (*cur)[GXR],
                                                    __private ushort (*nxt)[GXR] GX_BT_PARAM,
                                                    __private const bool *anyabs) {
  uint4 wn[2];
  uint nn[2];
  if (g + 1u < groups) {
#pragma unroll
    for (uint m = 0; m < nbk; m++) gx_wload1(&wn[m], &nn[m], wp[m], g + 1u, lane);
  }
  float2 sc[2];
#pragma unroll
  for (uint m = 0; m < nbk; m++) sc[m] = gx_scales_w(anyabs[m], bu[m], ord[m], nq[m], lut_s, abs_bytes, cols, g);
  if (g + 1u < groups) {
#pragma unroll
    for (uint t = 0; t < 2; t++) gx_aread(nxt[t], xa, k, cnt, x_stride, (g + 1u) * 32u + t * 16u, r0);
  }
#pragma unroll
  for (uint t = 0; t < 2; t++) {
#pragma unroll
    for (uint m = 0; m < nbk; m++) {
      const int8 b = t ? GX_DEC16(wq[m].z, wq[m].w) : GX_DEC16(wq[m].x, wq[m].y);
      const float sv = t ? sc[m].y : sc[m].x;
#pragma unroll
      for (uint h = 0; h < GXT; h++) {
        if (h < nt) {
          short8 a;
#pragma unroll
          for (uint q = 0; q < 8; q++) a[q] = as_short(cur[t][h * 8 + q]);
          const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
          acc[m][h] = fma(p, (float8)(sv), acc[m][h]);
        }
      }
    }
  }
  if (g + 1u < groups) {
#pragma unroll
    for (uint m = 0; m < nbk; m++) {
      wq[m] = wn[m];
      nq[m] = nn[m];
    }
  }
}

__attribute__((always_inline)) inline void gx2_pass_wa(const uint nbk, const uint nt, uint r0, uint cnt, uint k,
                                                      uint x_stride, uint n, uint cb0, uint lane, uint ob, uint cols,
                                                      __private const uint *bu, __private const uint *ord,
                                                      __private const float *gs,
                                                      __global const uchar *__private const *wp,
                                                      __global const uchar *abs_bytes, __global const ushort *xa,
                                                      __local const float *lut_s, __global float *out GX_BT_PARAM,
                                                      __private const bool *anyabs) {
  float8 acc[2][GXT];
#pragma unroll
  for (uint m = 0; m < 2; m++)
#pragma unroll
    for (uint h = 0; h < GXT; h++) acc[m][h] = 0.0f;
  const uint ns = k / 128u, groups = k / 32u;
  uint4 wq[2];
  uint nq[2];
#pragma unroll
  for (uint m = 0; m < nbk; m++) gx_wload1(&wq[m], &nq[m], wp[m], 0u, lane);
  ushort ab0[2][GXR], ab1[2][GXR];
#pragma unroll
  for (uint t = 0; t < 2; t++) gx_aread(ab0[t], xa, k, cnt, x_stride, t * 16u, r0);
  for (uint s = 0; s < ns; s++) {
    if (s + 2u < ns) {
#pragma unroll
      for (uint m = 0; m < nbk; m++) gx_wpref(wp[m], s + 1u);
    }
    gx2_grp_a(nbk, nt, s * 4u + 0u, groups, k, cnt, x_stride, r0, cols, lane, acc, wq, nq, bu, ord, wp, abs_bytes, xa, lut_s, ab0, ab1 GX_BT_ARG, anyabs);
    gx2_grp_a(nbk, nt, s * 4u + 1u, groups, k, cnt, x_stride, r0, cols, lane, acc, wq, nq, bu, ord, wp, abs_bytes, xa, lut_s, ab1, ab0 GX_BT_ARG, anyabs);
    gx2_grp_a(nbk, nt, s * 4u + 2u, groups, k, cnt, x_stride, r0, cols, lane, acc, wq, nq, bu, ord, wp, abs_bytes, xa, lut_s, ab0, ab1 GX_BT_ARG, anyabs);
    gx2_grp_a(nbk, nt, s * 4u + 3u, groups, k, cnt, x_stride, r0, cols, lane, acc, wq, nq, bu, ord, wp, abs_bytes, xa, lut_s, ab1, ab0 GX_BT_ARG, anyabs);
  }
#pragma unroll
  for (uint h = 0; h < GXT; h++) {
    if (h >= nt) continue;
#pragma unroll
    for (uint m = 0; m < nbk; m++) {
      const float8 gv = acc[m][h] * gs[m];
#pragma unroll
      for (uint i = 0; i < 8; i++) {
        const uint r = r0 + 8 * h + i;
        if (r < cnt) out[(ulong)(ob + r) * n + (cb0 + m) * 16u + lane] = gv[i];
      }
    }
  }
}

// gx2_pass_wa for one block with gx2_pass_w's arguments (the one-block fn_expert_gx2 entry's GX2_PASS)
__attribute__((always_inline)) inline void gx2_pass_wa1(const uint nt, uint r0, uint cnt, uint k, uint x_stride, uint n,
                                                       uint cb, uint lane, uint ob, uint cols, uchar base, uint ord,
                                                       float gs, __global const uchar *wp, __global const uchar *abs_bytes,
                                                       __global const ushort *xa, __local const float *lut_s,
                                                       __global float *out GX_BT_PARAM GX_ANY_PARAM) {
  const uint bu1[2] = {base, base}, ord1[2] = {ord, ord};
  const float gs1[2] = {gs, gs};
  __global const uchar *wp1[2] = {wp, wp};
  const bool any1[2] = {anyabs, anyabs};
  gx2_pass_wa(1u, nt, r0, cnt, k, x_stride, n, cb, lane, ob, cols, bu1, ord1, gs1, wp1, abs_bytes, xa, lut_s, out GX_BT_ARG, any1);
}
#endif
#endif

#ifdef GXA1
#define GX2_PASS gx2_pass_wa1
#elif defined(GXW)
#define GX2_PASS gx2_pass_w
#else
#define GX2_PASS gx2_pass
#endif

// fn_expert_gx2 (Q4_GX2): fn_expert_gx without the work whose results are never stored; every stored output's
// arithmetic is fn_expert_gx's (k ascending, a DPAS from zero a k16, acc = fma(partial, scale, acc), x weight_scale_2):
//  1. a y work-group past the item's passes returns before the LUT copy and its barrier (uniform over the group): at
//     the default 8 y groups an item and ~20-row items, 7 of 8 groups did only that;
//  2. a pass's m8 tiles past the item's rows skip their DPAS and fold (rows never stored: a 20-row item ran 4 tiles a
//     k16 for 3 live ones, ~1/4 of the chunk's expert DPAS on padding).
// GXPRE32 (the fn_expert_gxp32 image, Q4_GX_PRE32; a different rounding, so CPU-gated): B pre-scaled exactly in fp16
// (gx_prescale), a k32 group's two DPAS chained from zero, and the fp32 fold once a k32 group: acc += chain. (The
// older PRESCALE accumulated all of K inside the DPAS and failed the 4K gate on cos p01; this keeps fp32 between
// groups.)
// GXPF (the fn_expert_gxpf image, Q4_GX_PF; the same bits): the next slice's weights loaded under this slice's math, and
// both k16 halves' A tiles of a k32 group read before its first DPAS (fn_expert_gx waits on each load where it is used).
// GXB (the fn_expert_gxb / fn_expert_gxbr4 images, Q4_GX_B; with GXPF; the same bits): B from the SLM byte table above.
// GXU / GXP0 / GXAP / GXW (the fn_expert_gxbtua / gxbtw / gxbtw0 images, Q4_GX_B=ua / w / w0; the same bits): above.
// GX2N (Q4_GX2V=n2 / n2a): two blocks a sub-group (gx2_pass_w2); grid x = items * ceil(n / 16 / (2 SGW)).
#ifndef GX2N
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gx2(__global const ushort *x, uint x_stride, __global const uint *members,
                          __global const uint *items, __global const uint *out_base,
                          __global const uchar *w, __global const uchar *bases,
                          __global const ushort *abs_rows, __global const uchar *abs_bytes,
                          __global const float *lut, __global float *out,
                          uint n, uint k, uint groups, uint wgs, float gscale,
                          __global const float *gscales, uint item_count) {
  __local float lut_s[256];
  const uint tid = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  const uint it = get_group_id(0) / wgs;
  const uint cnt = items[3 * it + 2];
  GX_BT_DECL
  if (get_group_id(1) * GXR >= cnt) return; // no pass of this item here: the whole work-group, before its barrier
#ifdef GXP0
  {
    const uint cb0 = (get_group_id(0) % wgs) * SGW + sg;
    if (cb0 < n / 16u) gx_wpref(w + ((ulong)items[3 * it] * (n / 16u) + cb0) * (ulong)groups * 272u, 0u);
  }
#endif
  for (uint i = tid; i < 256u; i += WGL) lut_s[i] = lut[i];
  GX_BT_FILL
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cb = (get_group_id(0) % wgs) * SGW + sg;
  const uint nblk = n / 16u;
  const uint cols = k / 16u;
  const uint e = items[3 * it];
  const uint first = items[3 * it + 1];
  const uint ob = out_base[it];
  if (cb >= nblk) return;
  const float gs = (gscales == 0) ? gscale : gscales[(ulong)e * nblk + cb];
  __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  const uchar base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
  const uint ord = (base == ABS_BASE) ? abs_rows[(ulong)e * n + cb * 16u + lane] : 0;
#ifdef GXU
  const bool anyabs = sub_group_any(base == ABS_BASE);
#endif
  __global const ushort *xa = x + (ulong)first * x_stride;
  for (uint r0 = get_group_id(1) * GXR; r0 < cnt; r0 += GXR * get_num_groups(1)) {
    const uint nt = min((cnt - r0 + 7u) / 8u, (uint)GXT); // the pass's live m8 tiles
#ifdef GXTIER
    if (nt == 1u) GX2_PASS(1u, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG GX_ANY_ARG);
    else if (nt == 2u) GX2_PASS(2u, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG GX_ANY_ARG);
    else if (nt == 3u) GX2_PASS(3u, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG GX_ANY_ARG);
    else GX2_PASS((uint)GXT, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG GX_ANY_ARG);
#else
    GX2_PASS(nt, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG GX_ANY_ARG);
#endif
  }
}
#else
#ifndef GXTIER
#error "GX2N: with GXTIER"
#endif
// fn_expert_gx2 with GX2N: sub-group sg of work-group (it, j) owns blocks cb0 = 2 (j SGW + sg) and cb0 + 1; an odd last
// block (n / 16 odd) runs alone through gx2_pass_w. The same arguments as the one-block form (wgs is the caller's
// ceil(n / 16 / (2 SGW))).
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gx2(__global const ushort *x, uint x_stride, __global const uint *members,
                          __global const uint *items, __global const uint *out_base,
                          __global const uchar *w, __global const uchar *bases,
                          __global const ushort *abs_rows, __global const uchar *abs_bytes,
                          __global const float *lut, __global float *out,
                          uint n, uint k, uint groups, uint wgs, float gscale,
                          __global const float *gscales, uint item_count) {
  __local float lut_s[256];
  const uint tid = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  const uint it = get_group_id(0) / wgs;
  const uint cnt = items[3 * it + 2];
  GX_BT_DECL
  if (get_group_id(1) * GXR >= cnt) return; // no pass of this item here: the whole work-group, before its barrier
  const uint nblk = n / 16u;
  const uint cb0 = ((get_group_id(0) % wgs) * SGW + sg) * 2u;
  const uint nb2 = (cb0 + 1u < nblk) ? 2u : 1u; // blocks this sub-group owns (0 past the matrix: returns below)
#ifdef GXP0
  for (uint m = 0; m < nb2; m++)
    if (cb0 + m < nblk) gx_wpref(w + ((ulong)items[3 * it] * nblk + cb0 + m) * (ulong)groups * 272u, 0u);
#endif
  for (uint i = tid; i < 256u; i += WGL) lut_s[i] = lut[i];
  GX_BT_FILL
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cols = k / 16u;
  const uint e = items[3 * it];
  const uint first = items[3 * it + 1];
  const uint ob = out_base[it];
  if (cb0 >= nblk) return;
  float gs[2];
  uint bu[2], ord[2];
  bool anyabs[2];
  __global const uchar *wp[2];
#pragma unroll
  for (uint m = 0; m < 2; m++) {
    const uint cb = min(cb0 + m, nblk - 1u); // a lone last block: m = 1 mirrors it (never stored)
    gs[m] = (gscales == 0) ? gscale : gscales[(ulong)e * nblk + cb];
    wp[m] = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
    const uchar base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));
    bu[m] = base;
    ord[m] = (base == ABS_BASE) ? abs_rows[(ulong)e * n + cb * 16u + lane] : 0;
    anyabs[m] = sub_group_any(base == ABS_BASE);
  }
  __global const ushort *xa = x + (ulong)first * x_stride;
  for (uint r0 = get_group_id(1) * GXR; r0 < cnt; r0 += GXR * get_num_groups(1)) {
    const uint nt = min((cnt - r0 + 7u) / 8u, (uint)GXT); // the pass's live m8 tiles
    if (nb2 == 2u) {
#ifdef GXA1
      if (nt == 1u) gx2_pass_wa(2u, 1u, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, bu, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs);
      else if (nt == 2u) gx2_pass_wa(2u, 2u, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, bu, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs);
      else if (nt == 3u) gx2_pass_wa(2u, 3u, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, bu, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs);
      else gx2_pass_wa(2u, (uint)GXT, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, bu, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs);
#else
      if (nt == 1u) gx2_pass_w2(1u, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, bu, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs);
      else if (nt == 2u) gx2_pass_w2(2u, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, bu, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs);
      else if (nt == 3u) gx2_pass_w2(3u, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, bu, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs);
      else gx2_pass_w2((uint)GXT, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, bu, ord, gs, wp, abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs);
#endif
    } else {
      gx2_pass_w(nt, r0, cnt, k, x_stride, n, cb0, lane, ob, cols, (uchar)bu[0], ord[0], gs[0], wp[0], abs_bytes, xa, lut_s, out GX_BT_ARG, anyabs[0]);
    }
  }
}
#endif

// fn_expert_gxgu's pass: rows r0 .. r0 + 8 nt - 1 of the item (nt live m8 tiles), gate and up summed and the swiglu
// stored. GXTIER calls it with a constant nt (1 to GXT): the tile loops then hold no branch, so a k16's DPAS go out
// back to back and the folds overlap them (with the runtime nt every tile sits behind its own jump: DPAS -> wait ->
// fold -> next DPAS); the same operations on the same values either way.
__attribute__((always_inline)) inline void gxgu_pass(const uint nt, uint r0, uint cnt, uint k, uint x_stride, uint n, uint cb,
                                                    uint lane, uint ob, uint cols, __private const uchar *base,
                                                    __private const uint *ord, __private const float *gs,
                                                    __global const uchar *__private const *wp,
                                                    __global const uchar *__private const *ab, __global const ushort *xa,
                                                    __local const float *lut_s, __global half *act GX_BT_PARAM GX_ANY2_PARAM) {
  float8 acc[2][GXT];
#pragma unroll
  for (uint m = 0; m < 2; m++)
#pragma unroll
    for (uint h = 0; h < GXT; h++) acc[m][h] = 0.0f;
#ifdef GXPF
  uint4 wv[2][4];
  uchar nb[2][4];
#pragma unroll
  for (uint m = 0; m < 2; m++) gx_wload(wv[m], nb[m], wp[m], 0, lane);
#endif
  for (uint s = 0; s < k / 128u; s++) {
#ifdef GXPF
    uint4 wn[2][4];
    uchar nn[2][4];
    if (s + 1u < k / 128u) {
#pragma unroll
      for (uint m = 0; m < 2; m++) gx_wload(wn[m], nn[m], wp[m], s + 1u, lane);
    }
#else
    uint4 wv[2][4];
    uchar nb[2][4];
#pragma unroll
    for (uint m = 0; m < 2; m++) gx_wload(wv[m], nb[m], wp[m], s, lane);
#endif
#ifdef GXTIER
    float2 sc4[2][4]; // the slice's scales first (gx2_pass)
#pragma unroll
    for (uint gg = 0; gg < 4; gg++)
#pragma unroll
      for (uint m = 0; m < 2; m++) sc4[m][gg] = GX_SCALES(anyabs[m], base[m], ord[m], nb[m][gg], ab[m], s * 4u + gg);
#endif
#pragma unroll
    for (uint gg = 0; gg < 4; gg++) {
      const uint g = s * 4u + gg;
      float2 sc[2];
#pragma unroll
#ifdef GXTIER
      for (uint m = 0; m < 2; m++) sc[m] = sc4[m][gg];
#else
      for (uint m = 0; m < 2; m++) sc[m] = GX_SCALES(anyabs[m], base[m], ord[m], nb[m][gg], ab[m], g);
#endif
      GX_APREF(xa, g + 1u);
#ifdef GXPRE32
      float8 ch[2][GXT];
#endif
#ifdef GXPF
      ushort a64[2][GXR];
#pragma unroll
      for (uint t = 0; t < 2; t++) gx_aread(a64[t], xa, k, cnt, x_stride, g * 32u + t * 16u, r0);
#endif
#pragma unroll
      for (uint t = 0; t < 2; t++) {
#ifdef GXPF
        __private ushort *a32 = a64[t];
#else
        ushort a32[GXR];
        gx_aread(a32, xa, k, cnt, x_stride, g * 32u + t * 16u, r0);
#endif
#pragma unroll
        for (uint m = 0; m < 2; m++) {
          const int8 b = t ? GX_DEC16(wv[m][gg].z, wv[m][gg].w) : GX_DEC16(wv[m][gg].x, wv[m][gg].y);
          const float sv = t ? sc[m].y : sc[m].x;
#ifdef GXPRE32
          const int8 bs = gx_prescale(b, sv);
#endif
#pragma unroll
          for (uint h = 0; h < GXT; h++) {
            if (h < nt) {
              short8 a;
#pragma unroll
              for (uint q = 0; q < 8; q++) a[q] = as_short(a32[h * 8 + q]);
#ifdef GXPRE32
              ch[m][h] = intel_sub_group_f16_f16_matrix_mad_k16(a, bs, t ? ch[m][h] : (float8)(0.0f));
#else
              const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
              acc[m][h] = fma(p, (float8)(sv), acc[m][h]);
#endif
            }
          }
        }
      }
#ifdef GXPRE32
#pragma unroll
      for (uint m = 0; m < 2; m++)
#pragma unroll
        for (uint h = 0; h < GXT; h++)
          if (h < nt) acc[m][h] += ch[m][h];
#endif
    }
#ifdef GXPF
#pragma unroll
    for (uint m = 0; m < 2; m++)
#pragma unroll
      for (uint gg = 0; gg < 4; gg++) {
        wv[m][gg] = wn[m][gg];
        nb[m][gg] = nn[m][gg];
      }
#endif
  }
#pragma unroll
  for (uint h = 0; h < GXT; h++) {
    if (h >= nt) continue;
    const float8 gv8 = acc[0][h] * gs[0];
    const float8 uv8 = acc[1][h] * gs[1];
#pragma unroll
    for (uint i = 0; i < 8; i++) {
      const uint r = r0 + 8 * h + i;
      if (r < cnt) {
        const float gv = gv8[i]; // fn_swiglu16's expression on fn_expert_gx's stored gate and up
        act[(ulong)(ob + r) * n + cb * 16u + lane] = convert_half_rte((gv / (1.0f + exp(-gv))) * uv8[i]);
      }
    }
  }
}

#ifdef GXW
// gxgu_pass's sums and epilogue with GXW's loads (gx2_pass_w): each matrix's next k32 group in registers (2 x 4 GRF
// and its nibble byte), the slice after this one in the cache, the group's scales from its own nibble byte.
__attribute__((always_inline)) inline void gxgu_pass_w(const uint nt, uint r0, uint cnt, uint k, uint x_stride, uint n,
                                                      uint cb, uint lane, uint ob, uint cols, __private const uchar *base,
                                                      __private const uint *ord, __private const float *gs,
                                                      __global const uchar *__private const *wp,
                                                      __global const uchar *__private const *ab, __global const ushort *xa,
                                                      __local const float *lut_s, __global half *act GX_BT_PARAM GX_ANY2_PARAM) {
  float8 acc[2][GXT];
#pragma unroll
  for (uint m = 0; m < 2; m++)
#pragma unroll
    for (uint h = 0; h < GXT; h++) acc[m][h] = 0.0f;
  const uint ns = k / 128u, groups = k / 32u;
  uint bu[2];
  uint4 wq[2];
  uint nq[2];
#pragma unroll
  for (uint m = 0; m < 2; m++) {
    bu[m] = base[m];
    gx_wload1(&wq[m], &nq[m], wp[m], 0u, lane);
  }
  for (uint s = 0; s < ns; s++) {
    if (s + 2u < ns) {
#pragma unroll
      for (uint m = 0; m < 2; m++) gx_wpref(wp[m], s + 1u);
    }
#pragma unroll
    for (uint gg = 0; gg < 4; gg++) {
      const uint g = s * 4u + gg;
      uint4 wn[2];
      uint nn[2];
      if (g + 1u < groups) {
#pragma unroll
        for (uint m = 0; m < 2; m++) gx_wload1(&wn[m], &nn[m], wp[m], g + 1u, lane);
      }
      float2 sc[2];
#pragma unroll
      for (uint m = 0; m < 2; m++) sc[m] = gx_scales_w(anyabs[m], bu[m], ord[m], nq[m], lut_s, ab[m], cols, g);
      ushort a64[2][GXR];
#pragma unroll
      for (uint t = 0; t < 2; t++) gx_aread(a64[t], xa, k, cnt, x_stride, g * 32u + t * 16u, r0);
      GX_APREF(xa, g + 1u);
#pragma unroll
      for (uint t = 0; t < 2; t++) {
#pragma unroll
        for (uint m = 0; m < 2; m++) {
          const int8 b = t ? GX_DEC16(wq[m].z, wq[m].w) : GX_DEC16(wq[m].x, wq[m].y);
          const float sv = t ? sc[m].y : sc[m].x;
#pragma unroll
          for (uint h = 0; h < GXT; h++) {
            if (h < nt) {
              short8 a;
#pragma unroll
              for (uint q = 0; q < 8; q++) a[q] = as_short(a64[t][h * 8 + q]);
              const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
              acc[m][h] = fma(p, (float8)(sv), acc[m][h]);
            }
          }
        }
      }
      if (g + 1u < groups) {
#pragma unroll
        for (uint m = 0; m < 2; m++) {
          wq[m] = wn[m];
          nq[m] = nn[m];
        }
      }
    }
  }
#pragma unroll
  for (uint h = 0; h < GXT; h++) {
    if (h >= nt) continue;
    const float8 gv8 = acc[0][h] * gs[0];
    const float8 uv8 = acc[1][h] * gs[1];
#pragma unroll
    for (uint i = 0; i < 8; i++) {
      const uint r = r0 + 8 * h + i;
      if (r < cnt) {
        const float gv = gv8[i]; // fn_swiglu16's expression on fn_expert_gx's stored gate and up
        act[(ulong)(ob + r) * n + cb * 16u + lane] = convert_half_rte((gv / (1.0f + exp(-gv))) * uv8[i]);
      }
    }
  }
}
#define GXGU_PASS gxgu_pass_w
#else
#define GXGU_PASS gxgu_pass
#endif

// fn_expert_gxgu (Q4_GX_GU): gate and up of one item in one launch, fn_swiglu16 in the epilogue. A sub-group owns
// 16-column block cb of both matrices (n = 640 each), so each 16-k A tile read from XG feeds both, and the activation
// act = fp16(silu(g) * u) is written to actd at the pair's row (fn_swiglu16's index): the fp32 gate and up planes are
// never written or read back, and the swiglu runs on this card's pairs only (fn_swiglu16 covered the whole plane).
// g and u are fn_expert_gx2's sums (the same order, GXPRE32 included) and the activation fn_swiglu16's expression,
// so the same bits. Grid as fn_expert_gx: x = items * ceil(n / 16 / 8), y = the pass split.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))
kernel void fn_expert_gxgu(__global const ushort *x, uint x_stride, __global const uint *members,
                           __global const uint *items, __global const uint *out_base,
                           __global const uchar *gw, __global const uchar *gbases,
                           __global const ushort *gabs_rows, __global const uchar *gabs_bytes, __global const float *ggsc,
                           __global const uchar *uw, __global const uchar *ubases,
                           __global const ushort *uabs_rows, __global const uchar *uabs_bytes, __global const float *ugsc,
                           __global const float *lut, __global half *act,
                           uint n, uint k, uint groups, uint wgs, uint item_count) {
  __local float lut_s[256];
  const uint tid = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  const uint it = get_group_id(0) / wgs;
  const uint cnt = items[3 * it + 2];
  GX_BT_DECL
  if (get_group_id(1) * GXR >= cnt) return;
#ifdef GXP0
  {
    const uint cb0 = (get_group_id(0) % wgs) * SGW + sg;
    if (cb0 < n / 16u) {
      const ulong o = ((ulong)items[3 * it] * (n / 16u) + cb0) * (ulong)groups * 272u;
      gx_wpref(gw + o, 0u);
      gx_wpref(uw + o, 0u);
    }
  }
#endif
  for (uint i = tid; i < 256u; i += WGL) lut_s[i] = lut[i];
  GX_BT_FILL
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cb = (get_group_id(0) % wgs) * SGW + sg;
  const uint nblk = n / 16u;
  const uint cols = k / 16u;
  const uint e = items[3 * it];
  const uint first = items[3 * it + 1];
  const uint ob = out_base[it];
  if (cb >= nblk) return;
  float gs[2];
  uchar base[2];
  uint ord[2];
  __global const uchar *wp[2];
  __global const uchar *ab[2];
  gs[0] = ggsc[(ulong)e * nblk + cb];
  gs[1] = ugsc[(ulong)e * nblk + cb];
  wp[0] = gw + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  wp[1] = uw + ((ulong)e * nblk + cb) * (ulong)groups * 272u;
  ab[0] = gabs_bytes;
  ab[1] = uabs_bytes;
  base[0] = intel_sub_group_block_read_uc((__global uchar *)(gbases + (ulong)e * n + cb * 16u));
  base[1] = intel_sub_group_block_read_uc((__global uchar *)(ubases + (ulong)e * n + cb * 16u));
  ord[0] = (base[0] == ABS_BASE) ? gabs_rows[(ulong)e * n + cb * 16u + lane] : 0;
  ord[1] = (base[1] == ABS_BASE) ? uabs_rows[(ulong)e * n + cb * 16u + lane] : 0;
#ifdef GXU
  bool anyabs[2];
  anyabs[0] = sub_group_any(base[0] == ABS_BASE);
  anyabs[1] = sub_group_any(base[1] == ABS_BASE);
#endif
  __global const ushort *xa = x + (ulong)first * x_stride;
  for (uint r0 = get_group_id(1) * GXR; r0 < cnt; r0 += GXR * get_num_groups(1)) {
    const uint nt = min((cnt - r0 + 7u) / 8u, (uint)GXT);
#ifdef GXTIER
    if (nt == 1u) GXGU_PASS(1u, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, ab, xa, lut_s, act GX_BT_ARG GX_ANY_ARG);
    else if (nt == 2u) GXGU_PASS(2u, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, ab, xa, lut_s, act GX_BT_ARG GX_ANY_ARG);
    else if (nt == 3u) GXGU_PASS(3u, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, ab, xa, lut_s, act GX_BT_ARG GX_ANY_ARG);
    else GXGU_PASS((uint)GXT, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, ab, xa, lut_s, act GX_BT_ARG GX_ANY_ARG);
#else
    GXGU_PASS(nt, r0, cnt, k, x_stride, n, cb, lane, ob, cols, base, ord, gs, wp, ab, xa, lut_s, act GX_BT_ARG GX_ANY_ARG);
#endif
  }
}
#endif

#ifdef KXV
// fn_expert_kxv_gu / fn_expert_kxv_dn: fn_expert_kx1's sums at a fraction of its instructions (decode rows, 2..64 a
// step). Each output is the same arithmetic in the same order as fn_expert_kx1 (KS_ = 1): per k16 a DPAS m8n16k16
// partial from zero, acc = fma(part, scale, acc) in fp32, k ascending, x the block's weight_scale_2 at the end; the
// DPAS A rows past an item's count are zero or a copy of its last row and never written (a DPAS output row depends on
// its own A row only). Same arguments as fn_expert_kx1; gu and dn are the same body under two names (the kernel
// profile then splits gate|up from down).
// Why: fn_expert_kx1's loop is ~1,840 instructions for 8 DPAS (~230 a k16 for 136 B of weights): issue-bound, not
// DRAM-bound (~320 GB/s of ~590). ~1/3 of it is the A operand (8 rows x a 2-byte gather a k16, each behind its own
// jmpi into one register: the gathers serialize), ~2/3 the fp4 decode (each half2 fma split into two hf muls and
// four repacking movs) and the 8-row fold. Here:
//  - A by one sub-group block read a row and KXQ tiles (lane j, element i = row[g0 * 32 + 16 i + j] = step i's A
//    slot), issued with the weights; rows tiered 1 / 2 / 4 / 8 (uniform branch a pass): the fold and the A moves
//    for those rows only;
//  - the e4m3 scale table in SLM (32-bit addresses, no 64-bit address math a gather);
//  - KXV_B: the B operand from a 256-entry byte -> half2 table in SLM (1) or half the bytes from it (2); the table
//    is fp4pair() of every byte, filled at the start: the same B bits as dec16 by construction;
//  - no SLM partials / barriers at the end (KS_ = 1 had nothing to add);
//  - work units item-major (gate and up of an item adjacent, every live unit before every dead one) and looped
//    over the grid: the host can launch fewer work-groups than units (Q4_KXV_G), and a work-group stops at the
//    first dead item (the plan writes live items first, the rest with count 0);
//  - KXV_DB: the next KXQ tiles' weights and activations issued before this group's math (two register sets);
//  - KXV_PF: a cache prefetch of the weights KXV_PF groups ahead.
#ifndef KXV_B
#define KXV_B 0
#endif
#ifndef KXV_PF
#define KXV_PF 0
#endif
#define KXV_NS (2 * KXQ) // k16 steps a KXQ group
#if KXQ == 4
#define KXV_XREAD(p) intel_sub_group_block_read_us8(p)
#define KXV_XT ushort8
#elif KXQ == 2
#define KXV_XREAD(p) intel_sub_group_block_read_us4(p)
#define KXV_XT ushort4
#else
#error "KXV: KXQ 2 or 4"
#endif

// KXV_BREP: the byte table held BREP times, entry (byte, lane % BREP) at byte * BREP + lane % BREP, so the 16 lanes
// of a gather fall in BREP different banks (16: none share one) at 1 KB x BREP of SLM a work-group.
#ifndef KXV_BREP
#define KXV_BREP 1
#endif
#define KXV_BT(v, sh) bt[((((v) >> (sh)) & 255u) * KXV_BREP) | lb]
// The 16 codes of a k16 half (two words of 8 codes) as the DPAS B operand, the same bits as dec16(w0, w1).
inline int8 kxv_dec16(uint w0, uint w1, __local const uint *bt, uint lb) {
#if KXV_B == 1
  return (int8)((int)KXV_BT(w0, 0), (int)KXV_BT(w0, 8), (int)KXV_BT(w0, 16), (int)KXV_BT(w0, 24),
                (int)KXV_BT(w1, 0), (int)KXV_BT(w1, 8), (int)KXV_BT(w1, 16), (int)KXV_BT(w1, 24));
#elif KXV_B == 2
  return (int8)((int)fp4pair(w0), (int)fp4pair(w0 >> 8), (int)fp4pair(w0 >> 16), (int)fp4pair(w0 >> 24),
                (int)KXV_BT(w1, 0), (int)KXV_BT(w1, 8), (int)KXV_BT(w1, 16), (int)KXV_BT(w1, 24));
#else
  return dec16(w0, w1);
#endif
}

// One KXQ group's loads: weights (16 B a lane of each 272-B tile + its nibble byte) and NRT_ activation rows.
#define KXV_LOAD(NRT_, WV, NB, XA, g0_)                                                                     \
  {                                                                                                         \
    _Pragma("unroll") for (uint q = 0; q < KXQ; q++) {                                                      \
      const __global uchar *tp = wp + (ulong)((g0_) + q) * 272u;                                            \
      WV[q] = vload4(0, (__global const uint *)(tp + lane * 16u));                                          \
      NB[q] = intel_sub_group_block_read_uc((__global uchar *)(tp + 256u));                                 \
    }                                                                                                       \
    _Pragma("unroll") for (uint r = 0; r < (NRT_); r++) XA[r] = KXV_XREAD(xr[r] + (g0_) * 32u);             \
  }

// One KXQ group's math: per k32 tile its two scales, per k16 half the decode, the rows' A slots, one DPAS from zero
// and the fold of the tier's rows (today's acc = fma(p, scale, acc) element by element).
#define KXV_MATH(NRT_, WV, NB, XA, g0_)                                                                     \
  {                                                                                                         \
    _Pragma("unroll") for (uint q = 0; q < KXQ; q++) {                                                      \
      const uint g = (g0_) + q;                                                                             \
      float s0, s1;                                                                                         \
      if (anyabs && base == ABS_BASE) {                                                                     \
        s0 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g]];                                                  \
        s1 = lut_s[abs_bytes[(ulong)ord * cols + 2u * g + 1u]];                                             \
      } else {                                                                                              \
        s0 = lut_s[base + (NB[q] & 15u)];                                                                   \
        s1 = lut_s[base + (NB[q] >> 4)];                                                                    \
      }                                                                                                     \
      _Pragma("unroll") for (uint t = 0; t < 2; t++) {                                                      \
        const int8 b = t ? kxv_dec16(WV[q].z, WV[q].w, bt_s, lb) : kxv_dec16(WV[q].x, WV[q].y, bt_s, lb);           \
        _Pragma("unroll") for (uint r = 0; r < (NRT_); r++) a[2 * q + t][r] = (short)XA[r][2 * q + t];      \
        const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(a[2 * q + t], b, (float8)(0.0f));          \
        const float sv = t ? s1 : s0;                                                                       \
        _Pragma("unroll") for (uint r = 0; r < (NRT_); r++) acc[r] = fma(p[r], sv, acc[r]);                \
      }                                                                                                     \
    }                                                                                                       \
  }

#if KXV_PF > 0
// the weights of the KXQ tiles PF groups ahead into the cache: 3 sub-group block prefetches of 512 B from the 64-B
// line at or below the group's first byte (KXQ x 272 B + up to 63 B of lead-in <= 1,536 B). 1-D: the expert store's
// matrices are packed back to back (qwen4exp_pack.zig), so a block's base is not 64-B aligned as 2D prefetch needs.
// Never the last group: its window could run up to ~450 B past the sub-group's tiles (the head's matrices are
// their own allocations); for g0 <= groups - 2 KXQ the window ends >= 640 B inside them.
#define KXV_PREF(g0_)                                                                                       \
  if ((g0_) + KXQ < groups) {                                                                               \
    const __global uint *pp = (const __global uint *)((ulong)(wp + (ulong)(g0_) * 272u) & ~(ulong)63);      \
    intel_sub_group_block_prefetch_ui8(pp);                                                                 \
    intel_sub_group_block_prefetch_ui8(pp + 128);                                                           \
    if (KXQ * 272 + 63 > 1024) intel_sub_group_block_prefetch_ui8(pp + 256);                                \
  }
#else
#define KXV_PREF(g0_)
#endif

// One pass of up to 8 rows (r0 .. r0 + nr - 1) of the unit at tier NRT_ (nr <= NRT_).
#define KXV_PASS(NRT_)                                                                                      \
  {                                                                                                         \
    __global const ushort *xr[NRT_];                                                                        \
    _Pragma("unroll") for (uint r = 0; r < (NRT_); r++)                                                     \
      xr[r] = x + (ulong)members[first + r0 + min(r, nr - 1u)] * x_stride;                                 \
    float8 acc = (float8)(0.0f);                                                                            \
    short8 a[KXV_NS];                                                                                       \
    _Pragma("unroll") for (uint s = 0; s < KXV_NS; s++) a[s] = (short8)(0);                                 \
    _Pragma("unroll") for (uint pf = 0; pf < KXV_PF; pf++) KXV_PREF(pf * KXQ);                              \
    KXV_BODY_T##NRT_(NRT_)                                                                                  \
    _Pragma("unroll") for (uint r = 0; r < (NRT_); r++)                                                     \
      if (r < nr) out[(ulong)(ob + r0 + r) * n + cb * 16u + lane] = acc[r] * gs;                            \
  }

#define KXV_BODY_SB(NRT_)                                                                                   \
  for (uint g0 = 0; g0 < groups; g0 += KXQ) {                                                               \
    uint4 wv[KXQ];                                                                                          \
    uchar nb[KXQ];                                                                                          \
    KXV_XT xa[NRT_];                                                                                        \
    KXV_LOAD(NRT_, wv, nb, xa, g0)                                                                          \
    KXV_PREF(g0 + KXV_PF * KXQ);                                                                            \
    KXV_MATH(NRT_, wv, nb, xa, g0)                                                                          \
  }
#define KXV_BODY_DB(NRT_)                                                                                   \
  uint4 wva[KXQ], wvb[KXQ];                                                                                 \
  uchar nba[KXQ], nbb[KXQ];                                                                                 \
  KXV_XT xaa[NRT_], xab[NRT_];                                                                              \
  KXV_LOAD(NRT_, wva, nba, xaa, 0u)                                                                         \
  for (uint g0 = 0; g0 < groups; g0 += 2u * KXQ) {                                                          \
    const bool two = g0 + KXQ < groups;                                                                     \
    if (two) KXV_LOAD(NRT_, wvb, nbb, xab, g0 + KXQ)                                                        \
    KXV_PREF(g0 + KXV_PF * KXQ);                                                                            \
    KXV_MATH(NRT_, wva, nba, xaa, g0)                                                                       \
    if (two) {                                                                                              \
      if (g0 + 2u * KXQ < groups) KXV_LOAD(NRT_, wva, nba, xaa, g0 + 2u * KXQ)                              \
      KXV_PREF(g0 + (KXV_PF + 1u) * KXQ);                                                                   \
      KXV_MATH(NRT_, wvb, nbb, xab, g0 + KXQ)                                                               \
    }                                                                                                       \
  }
// KXV_DB: the double-buffered body for the 1- and 2-row tiers (4 / 8 rows spill with two register sets)
#ifdef KXV_DB
#define KXV_BODY_T1 KXV_BODY_DB
#define KXV_BODY_T2 KXV_BODY_DB
#else
#define KXV_BODY_T1 KXV_BODY_SB
#define KXV_BODY_T2 KXV_BODY_SB
#endif
#define KXV_BODY_T4 KXV_BODY_SB
#define KXV_BODY_T8 KXV_BODY_SB

// Units u = (item, matrix, 8-block group), item-major; a work-group runs units gid, gid + groups, ... and stops at
// the first dead item (count 0). groups % KXQ must be 0 (gate/up 80, down 20).
#define FN_EXPERT_KXV(NAME)                                                                                 \
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(WGL, 1, 1)))           \
kernel void NAME(__global const ushort *x, uint x_stride, __global const uint *members,                     \
                 __global const uint *items, __global const uint *out_base,                                 \
                 __global const uchar *w0, __global const uchar *bases0, __global const ushort *abs_rows0,   \
                 __global const uchar *abs_bytes0, __global const float *gsc0, __global float *out0,         \
                 __global const uchar *w1, __global const uchar *bases1, __global const ushort *abs_rows1,   \
                 __global const uchar *abs_bytes1, __global const float *gsc1, __global float *out1,         \
                 __global const float *lut, uint n, uint k, uint groups, uint wgs, uint mats, uint item_count) { \
  __local float lut_s[256];                                                                                 \
  __local uint bt_s[(KXV_B != 0) ? 256 * KXV_BREP : 1];                                                     \
  const uint lane = get_sub_group_local_id(), sg = get_sub_group_id(), tid = get_local_id(0);              \
  const uint lb = lane % KXV_BREP;                                                                          \
  const uint per_item = mats * wgs, units = item_count * per_item;                                         \
  const uint u0 = get_group_id(0);                                                                          \
  /* a work-group whose first unit is dead has nothing to do (the same for all its sub-groups) */            \
  if (u0 >= units || items[3u * (u0 / per_item) + 2u] == 0u) return;                                        \
  for (uint i = tid; i < 256u; i += WGL) lut_s[i] = lut[i];                                                 \
  if (KXV_B != 0)                                                                                           \
    for (uint i = tid; i < 256u; i += WGL) {                                                                \
      const uint v = fp4pair(i);                                                                            \
      _Pragma("unroll") for (uint c = 0; c < KXV_BREP; c++) bt_s[i * KXV_BREP + c] = v;                     \
    }                                                                                                       \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                             \
  const uint nblk = n / 16u, cols = k / 16u;                                                                \
  for (uint u = u0; u < units; u += get_num_groups(0)) {                                                    \
    const uint it = u / per_item, rem = u % per_item;                                                       \
    const uint cnt = items[3u * it + 2u];                                                                   \
    if (cnt == 0u) break;                                                                                   \
    const uint mat = rem / wgs, cb = (rem % wgs) * SGW + sg;                                                \
    if (cb >= nblk) continue;                                                                               \
    __global const uchar *w = mat ? w1 : w0;                                                                \
    __global const uchar *bases = mat ? bases1 : bases0;                                                    \
    __global const ushort *abs_rows = mat ? abs_rows1 : abs_rows0;                                          \
    __global const uchar *abs_bytes = mat ? abs_bytes1 : abs_bytes0;                                        \
    __global float *out = mat ? out1 : out0;                                                                \
    const uint e = items[3u * it], first = items[3u * it + 1u], ob = out_base[it];                         \
    const float gs = (mat ? gsc1 : gsc0)[(ulong)e * nblk + cb];                                             \
    __global const uchar *wp = w + ((ulong)e * nblk + cb) * (ulong)groups * 272u;                           \
    const uchar base = intel_sub_group_block_read_uc((__global uchar *)(bases + (ulong)e * n + cb * 16u));  \
    const bool anyabs = sub_group_any(base == ABS_BASE);                                                    \
    const uint ord = (base == ABS_BASE) ? abs_rows[(ulong)e * n + cb * 16u + lane] : 0u;                   \
    for (uint r0 = 0; r0 < cnt; r0 += 8u) {                                                                 \
      const uint nr = min(8u, cnt - r0);                                                                    \
      if (nr == 1u) KXV_PASS(1)                                                                             \
      else if (nr <= 2u) KXV_PASS(2)                                                                        \
      else if (nr <= 4u) KXV_PASS(4)                                                                        \
      else KXV_PASS(8)                                                                                      \
    }                                                                                                       \
  }                                                                                                         \
}
FN_EXPERT_KXV(fn_expert_kxv_gu)
FN_EXPERT_KXV(fn_expert_kxv_dn)
#endif

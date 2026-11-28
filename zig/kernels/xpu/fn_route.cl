// Flash-Next MoE stage S2: routing glue on Xe2 (B70).
//
//   fn_route_logits  x[rows,2560] fp16 x gate[ne_pad,2560] fp16 -> logits[rows,ne_pad] f32
//   fn_route_topk    softmax over the selected top-10 (fp32 renorm), slot 10 = shared sigmoid
//   moe_plan         512-bin counting sort -> items/members/counts (deterministic, no atomics)
//   fn_combine       11-slot fma chain + residual add + RMSNorm, one launch
//   fn_rmsnorm       the standalone norm the fused combine must match bit for bit
//   fn_bf16_gemm / fn_swiglu   the dequantized bf16 reference expert path (2-layer fixture)
//
// Routing semantics follow zig/kernels/cuda/route_rows.cu:134-175: logits are the fp32 dot of the
// bf16 router row, the top-k is the k largest with lower expert id on ties, the weights are
// exp(l_k - l_0) / sum in fp32 (renormalised over the SELECTED set, no bias, no scaling factor),
// and slot TOPK is the shared expert with weight sigmoid(shared_expert_gate . x).
//
// Determinism (hard contract, the router is replicated under TP4): every reduction is a fixed
// tree (sub-group reduce) followed by a fixed 8-entry scan, and every sum is in a fixed order.
// moe_plan uses counting sort with a stable in-pair-index rank instead of atomics, so the same
// input gives the same items/members/counts on every run and every rank.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SGL 16

inline float bf(ushort v) { return as_float((uint)v << 16); }
inline ushort to_bf(float f) {
  uint u = as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}

// ---------------------------------------------------------------- fn_route_logits
//
// 16 rows x 64 experts per work-group (128 lanes = 8 sub-groups): sub-groups 0-3 own rows
// r0..r0+7, sub-groups 4-7 own rows r0+8..r0+15, and each sub-group owns 16 experts. One DPAS
// m8n16k16 per (sub-group, k16): A is the column-major 8-row tile, B is lane j = expert j's 16
// k values. The gate tile is staged in SLM in KS=128-input slices, so the gate matrix is read
// once per work-group instead of once per (expert, row) as moe.cl:38 does.
//
// Arithmetic: k ascending; per k16 one DPAS partial from zero, then acc += partial in fp32.
// A row's bits do not depend on the row count or on the expert block (every DPAS row is
// independent and every lane sums the same k order).
#define KS 128
#define NEB 64

__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_route_logits(__global const ushort *x, uint x_stride, uint rows,
                            __global const ushort *gate, uint ne, uint ne_pad, uint k,
                            __global float *logits) {
  __local ushort gt[NEB * KS];
  __local ushort at[2][KS * 8];
  const uint tid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint gb = get_group_id(0);
  const uint r0 = get_group_id(1) * 16u;
  const uint rhalf = sg >> 2;               // 0: rows r0..r0+7, 1: rows r0+8..r0+15
  const uint ej = (sg & 3u) * SGL + lane;  // 0..63 within the block
  const uint e = gb * NEB + ej;
  float8 acc = (float8)(0.0f);
  const uint nslice = k / KS;

  for (uint s = 0; s < nslice; s++) {
    const uint kbase = s * KS;
    // gate tile: 64 experts x 128 inputs, one coalesced 128-half row per expert
    for (uint ee = 0; ee < NEB; ee++) {
      const uint ge = gb * NEB + ee;
      gt[ee * KS + tid] = (ge < ne_pad) ? gate[(ulong)ge * k + kbase + tid] : (ushort)0;
    }
    // A tiles, column-major dst[k][row] (the operand fn_probe_a showed DPAS reads): the 128
    // work-items stage one k column each, so a slice's 128 inputs are covered once
    for (uint h = 0; h < 2u; h++) {
      const uint base = r0 + 8u * h;
      for (uint r = 0; r < 8u; r++) {
        const uint row = base + r;
        const ushort v = (row < rows) ? x[(ulong)row * x_stride + kbase + tid] : (ushort)0;
        at[h][tid * 8u + r] = v;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint t = 0; t < KS / 16u; t++) {
      const int8 b = vload8(0, (__local const int *)&gt[ej * KS + t * 16u]);
      const ushort8 av = vload8(0, &at[rhalf][(t * 16u + lane) * 8u]);
      const float8 p = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(av), b, (float8)(0.0f));
      acc += p;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // every gate row is a logit, including the shared row at ne (topk's slot 10 reads L[r][ne])
  if (e < ne_pad) {
    for (uint i = 0; i < 8u; i++) {
      const uint row = r0 + 8u * rhalf + i;
      if (row < rows) logits[(ulong)row * ne_pad + e] = acc[i];
    }
  }
}

// ---------------------------------------------------------------- fn_route_topk
//
// One work-group of 128 work-items per row, MOST=4 logits per item (512 experts). The block best
// is a total-order key: (order-preserving float bits) << 32 | (0xffffffff - expert id), so one
// integer max picks the largest value and the lower id on ties. Reduction is a sub-group max
// (fixed tree) then a fixed 8-entry SLM scan -> identical bits on every rank.
//
// 10 iterations: iteration k's winner is recorded by work-item k, so PICK/WTS are written by
// work-items 0..9 in rank order. total is the sum of the 10 selected exp terms in iteration
// order (fp32), and each weight is ex/total in fp32 (no bf16 rounding: §4.2's dispatch buffer
// carries f32 weights; the combine rounds once at the residual).
inline uint ordk(float f) {
  const uint u = as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline float unordk(uint o) {
  return as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
}

#define MOST 4

__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_route_topk(__global const float *L, uint nl, uint ne, uint topk, uint slots,
                          __global ushort *pick, __global float *wts, uint shared) {
  __local ulong key[8];
  const uint r = get_group_id(0);
  const uint tid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  __global const float *row = L + (ulong)r * nl;

  float v[MOST];
#pragma unroll
  for (uint j = 0; j < MOST; j++) {
    const uint i = tid + j * 128u;
    v[j] = (i < ne) ? row[i] : -INFINITY;
  }

  float top = 0.0f, total = 0.0f, mine = 0.0f;
  uint pk = 0;
  for (uint kk = 0; kk < topk; kk++) {
    ulong bk = 0;
#pragma unroll
    for (uint j = 0; j < MOST; j++) {
      const uint i = tid + j * 128u;
      const ulong c = ((ulong)ordk(v[j]) << 32) | (ulong)(0xffffffffu - i);
      if (c > bk) bk = c;
    }
    bk = sub_group_reduce_max(bk);
    if (lane == 0) key[sg] = bk;
    barrier(CLK_LOCAL_MEM_FENCE);
    bk = key[0];
    for (uint w = 1; w < 8u; w++) if (key[w] > bk) bk = key[w];
    const float bv = unordk((uint)(bk >> 32));
    const uint bi = 0xffffffffu - (uint)(bk & 0xffffffffu);
    if (kk == 0) top = bv;
#pragma unroll
    for (uint j = 0; j < MOST; j++) if (tid + j * 128u == bi) v[j] = -INFINITY;
    const float ex = exp(bv - top);
    total += ex;
    if (tid == kk) { mine = ex; pk = bi; }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (tid < topk) {
    pick[(ulong)r * slots + tid] = (ushort)pk;
    wts[(ulong)r * slots + tid] = mine / total;
  }
  if (shared && tid == topk) {
    // slot 10: the shared expert, gated by sigmoid(shared_expert_gate . x) (route_rows.cu:113-116)
    pick[(ulong)r * slots + topk] = (ushort)ne;
    wts[(ulong)r * slots + topk] = 1.0f / (1.0f + exp(-row[ne]));
  }
}

// fn_route_topk_sg (Q4_TOPK_SG, prompt chunks): fn_route_topk with a sub-group a row, 8 rows a work-group and no
// barriers or SLM (fn_route_topk: 2 barriers a round, 20 a row). A lane holds 32 of the <= 512 logits (expert
// lane + 16 j); a round's best is one sub-group max of the same total-order key, so the same picks in the same order,
// and top, total and the weights are the same fp32 values in the same order. Grid: ceil(rows / 8).
__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_route_topk_sg(__global const float *L, uint nl, uint ne, uint topk, uint slots,
                             __global ushort *pick, __global float *wts, uint shared, uint rows) {
  const uint r = get_group_id(0) * 8u + get_sub_group_id();
  if (r >= rows) return;
  const uint lane = get_sub_group_local_id();
  __global const float *row = L + (ulong)r * nl;

  float v[32];
#pragma unroll
  for (uint j = 0; j < 32u; j++) {
    const uint i = lane + j * SGL;
    v[j] = (i < ne) ? row[i] : -INFINITY;
  }

  float top = 0.0f, total = 0.0f, mine = 0.0f;
  uint pk = 0;
  for (uint kk = 0; kk < topk; kk++) {
    ulong bk = 0;
#pragma unroll
    for (uint j = 0; j < 32u; j++) {
      const uint i = lane + j * SGL;
      const ulong c = ((ulong)ordk(v[j]) << 32) | (ulong)(0xffffffffu - i);
      if (c > bk) bk = c;
    }
    bk = sub_group_reduce_max(bk);
    const float bv = unordk((uint)(bk >> 32));
    const uint bi = 0xffffffffu - (uint)(bk & 0xffffffffu);
    if (kk == 0) top = bv;
#pragma unroll
    for (uint j = 0; j < 32u; j++) if (lane + j * SGL == bi) v[j] = -INFINITY;
    const float ex = exp(bv - top);
    total += ex;
    if (lane == kk) { mine = ex; pk = bi; }
  }

  if (lane < topk) {
    pick[(ulong)r * slots + lane] = (ushort)pk;
    wts[(ulong)r * slots + lane] = mine / total;
  }
  if (shared && lane == topk) {
    pick[(ulong)r * slots + topk] = (ushort)ne;
    wts[(ulong)r * slots + topk] = 1.0f / (1.0f + exp(-row[ne]));
  }
}

// fn_route_plan1: one decode row's fn_route_topk and this rank's moe_plan_rank in one kernel. The top-k is
// fn_route_topk's code; the plan is moe_plan_rank's for one row: a pick's global slot is the count of the row's
// picks with a smaller expert id (the counting sort's base), an owned item's index the count of owned picks with
// a smaller id, each item one pair. The same picks, weights and slots, so the same bits downstream.
__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_route_plan1(__global const float *L, uint nl, uint ne, uint topk, uint slots,
                           __global ushort *pick, __global float *wts, uint shared,
                           uint e0, uint nloc, uint maxitems, __global uint *items,
                           __global uint *members, __global uint *obd, __global uint *rs, __global float *rw) {
  __local uint spk[16];
  __local float sw[16];

  __local ulong key[8];
  const uint r = get_group_id(0);
  const uint tid = get_local_id(0);
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  __global const float *row = L + (ulong)r * nl;

  float v[MOST];
#pragma unroll
  for (uint j = 0; j < MOST; j++) {
    const uint i = tid + j * 128u;
    v[j] = (i < ne) ? row[i] : -INFINITY;
  }

  float top = 0.0f, total = 0.0f, mine = 0.0f;
  uint pk = 0;
  for (uint kk = 0; kk < topk; kk++) {
    ulong bk = 0;
#pragma unroll
    for (uint j = 0; j < MOST; j++) {
      const uint i = tid + j * 128u;
      const ulong c = ((ulong)ordk(v[j]) << 32) | (ulong)(0xffffffffu - i);
      if (c > bk) bk = c;
    }
    bk = sub_group_reduce_max(bk);
    if (lane == 0) key[sg] = bk;
    barrier(CLK_LOCAL_MEM_FENCE);
    bk = key[0];
    for (uint w = 1; w < 8u; w++) if (key[w] > bk) bk = key[w];
    const float bv = unordk((uint)(bk >> 32));
    const uint bi = 0xffffffffu - (uint)(bk & 0xffffffffu);
    if (kk == 0) top = bv;
#pragma unroll
    for (uint j = 0; j < MOST; j++) if (tid + j * 128u == bi) v[j] = -INFINITY;
    const float ex = exp(bv - top);
    total += ex;
    if (tid == kk) { mine = ex; pk = bi; }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (tid < topk) {
    pick[(ulong)r * slots + tid] = (ushort)pk;
    wts[(ulong)r * slots + tid] = mine / total;
    spk[tid] = pk;
    sw[tid] = mine / total;
  }
  if (shared && tid == topk) {
    // slot 10: the shared expert, gated by sigmoid(shared_expert_gate . x) (route_rows.cu:113-116)
    pick[(ulong)r * slots + topk] = (ushort)ne;
    wts[(ulong)r * slots + topk] = 1.0f / (1.0f + exp(-row[ne]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint nown = 0;
  for (uint j = 0; j < topk; j++) nown += (spk[j] >= e0 && spk[j] < e0 + nloc) ? 1u : 0u;
  if (tid < topk) {
    const uint e = spk[tid];
    uint gs = 0, at = 0;
    for (uint j = 0; j < topk; j++) {
      const uint o = spk[j];
      if (o < e) {
        gs++;
        if (o >= e0 && o < e0 + nloc) at++;
      }
    }
    const bool mine = e >= e0 && e < e0 + nloc;
    members[gs] = 0;
    rs[tid] = mine ? gs : 0xffffffffu;
    rw[tid] = mine ? sw[tid] : 0.0f;
    if (mine) {
      items[at * 3u] = e - e0;
      items[at * 3u + 1u] = gs;
      items[at * 3u + 2u] = 1u;
      obd[at] = gs;
    }
  }
  for (uint i = nown + tid; i < maxitems; i += 128u) {
    items[i * 3u] = 0;
    items[i * 3u + 1u] = 0;
    items[i * 3u + 2u] = 0;
    obd[i] = 0;
  }
}

// ---------------------------------------------------------------- moe_plan
//
// The XPU twin of zig/src/cuda/grouped.zig:24-30: a 512-bin counting sort over the rows*topk
// (row, slot) pairs. One work-group of 512 work-items (32 sub-groups), no atomics:
//   cnt[e]   how many pairs picked e
//   base[e]  the prefix sum (members offset)
//   nz[e]    how many non-empty experts precede e (items slot) -> items are expert-id sorted
//   rank(p)  how many earlier pairs picked the same expert -> members are pair-index sorted
// Both orders are functions of the input alone, so the plan is identical on every run and rank.
#define MAXE 512

__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(512, 1, 1)))
kernel void moe_plan(__global const ushort *picks, uint pairs,
                     __global uint *items, __global uint *members, __global uint *counts) {
  __local uint cnt[MAXE];
  __local uint base[MAXE];
  __local uint nz[MAXE];
  const uint tid = get_local_id(0);

  uint c = 0;
  for (uint p = 0; p < pairs; p++) if ((uint)picks[p] == tid) c++;
  cnt[tid] = c;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (tid == 0) {
    uint run = 0, n = 0;
    for (uint e = 0; e < MAXE; e++) {
      base[e] = run;
      nz[e] = n;
      run += cnt[e];
      if (cnt[e] != 0) n++;
    }
    counts[0] = n;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // One lane per pair only covers pairs < get_local_size(0); a real batch has rows*TOPK pairs
  // (640 here, tens of thousands in production), so stride over the whole range. The rank scan
  // keeps the same stable, atomic-free ordering.
  for (uint p = tid; p < pairs; p += get_local_size(0)) {
    const uint e = (uint)picks[p];
    uint rank = 0;
    for (uint q = 0; q < p; q++) if ((uint)picks[q] == e) rank++;
    members[base[e] + rank] = p;
  }
  if (cnt[tid] != 0) {
    const uint at = nz[tid] * 3u;
    items[at] = tid;
    items[at + 1] = base[tid];
    items[at + 2] = cnt[tid];
  }
}

// ---------------------------------------------------------------- fn_combine
//
// OUT[row] = residual + sum over the 11 slots (10 routed + shared) in slot order, then RMSNorm.
// acc is an fp32 fma chain in slot order; delta = bf16(acc); x = bf16(bf16(x) + bf16(delta));
// ss sums bf16(x)^2 in element order; scale = rsqrt(ss/n + eps); y = bf16(bf16(x)*scale*bf16(w)).
// Same arithmetic as moe.cl:214 with the shared expert folded into slot 10.
#define CSLOTS 11

__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_combine(__global ushort *x, __global const float *ey, __global const float *wts,
                       __global const ushort *w, __global ushort *y, uint n, uint slots, float eps) {
  __local float part[8];
  const uint row = get_group_id(0);
  const uint lid = get_local_id(0);
  float wt[CSLOTS];
#pragma unroll
  for (uint kk = 0; kk < CSLOTS; kk++) wt[kk] = wts[(ulong)row * slots + kk];
  float ss = 0.0f;
  for (uint i = lid; i < n; i += 128u) {
    float acc = 0.0f;
#pragma unroll
    for (uint kk = 0; kk < CSLOTS; kk++)
      acc = fma(ey[(ulong)(row * slots + kk) * n + i], wt[kk], acc);
    const ushort delta = to_bf(acc);
    const ushort s = to_bf(bf(x[(ulong)row * n + i]) + bf(delta));
    x[(ulong)row * n + i] = s;
    const float v = bf(s);
    ss += v * v;
  }
  ss = sub_group_reduce_add(ss);
  if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
  const float scale = rsqrt(total / (float)n + eps);
  for (uint i = lid; i < n; i += 128u)
    y[(ulong)row * n + i] = to_bf(bf(x[(ulong)row * n + i]) * scale * bf(w[i]));
}

// The standalone norm over an already-combined row: same 128-lane shape and the same summation
// order as fn_combine, so the two must agree bit for bit.
__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_rmsnorm(__global const ushort *x, __global const ushort *w, __global ushort *y,
                       uint n, float eps) {
  __local float part[8];
  const uint row = get_group_id(0);
  const uint lid = get_local_id(0);
  float ss = 0.0f;
  for (uint i = lid; i < n; i += 128u) {
    const float v = bf(x[(ulong)row * n + i]);
    ss += v * v;
  }
  ss = sub_group_reduce_add(ss);
  if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
  const float scale = rsqrt(total / (float)n + eps);
  for (uint i = lid; i < n; i += 128u)
    y[(ulong)row * n + i] = to_bf(bf(x[(ulong)row * n + i]) * scale * bf(w[i]));
}

// ---------------------------------------------------------------- bf16 reference expert path
//
// The dequantized weights (host: code * e4m3(scale) * weight_scale_2, rounded to bf16) in plain
// GEMV form: y[rmap[row]][col] = sum over k ascending of fma(bf16(x), bf16(w)). The activation
// row is staged in SLM once per work-group (128 columns), so x is read once per 128 columns.
// This is the correctness reference for the 2-layer fixture, not the fast path.
__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_bf16_gemm(__global const ushort *x, uint x_stride, __global const ushort *w,
                         __global const uint *rmap, __global float *y, uint n, uint k) {
  __local ushort xb[2560];
  const uint tid = get_local_id(0);
  const uint col = get_group_id(0) * 128u + tid;
  const uint row = get_group_id(1);
  for (uint i = tid; i < k; i += 128u) xb[i] = x[(ulong)row * x_stride + i];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (col >= n) return;
  __global const ushort *wp = w + (ulong)col * k;
  // fp64 accumulation: this path is the fixture's correctness reference, so the only rounding is
  // the final store (a plain fp32 chain over k=2560 sits at ~5e-6 of rms against an fp64 dot)
  double acc = 0.0;
  for (uint j = 0; j < k; j++) acc += (double)bf(xb[j]) * (double)bf(wp[j]);
  y[(ulong)rmap[row] * n + col] = (float)acc;
}

// act = bf16(silu(g) * u), silu as x/(1+e^-x) (one rounding fewer than x*sigmoid(x)).
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_swiglu(__global const float *g, __global const float *u, __global ushort *act,
                      uint total) {
  const uint i = get_group_id(0) * 128u + get_local_id(0);
  if (i >= total) return;
  const float gv = g[i];
  act[i] = to_bf((gv / (1.0f + exp(-gv))) * u[i]);
}

// ---------------------------------------------------------------- the device-resident decode round
//
// The production round keeps every stage on the cards: the router input converted on rank 0, each
// rank's SwiGLU and its own slots' weighted sum, rank 0 adding the four partials and the shared
// expert. Host work is the 640-pair plan only.

// y = fp16(bf16 x): the router and the NVFP4 DPAS A operand take fp16 (exact for bf16 values here).
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_bf16_to_f16(__global const ushort *x, __global half *y, uint total) {
  const uint i = get_group_id(0) * 128u + get_local_id(0);
  if (i < total) y[i] = convert_half_rte(bf(x[i]));
}

// act = fp16(silu(g) * u): the down projection's DPAS A operand (the host round's f32ToF16).
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_swiglu16(__global const float *g, __global const float *u, __global half *act, uint total) {
  const uint i = get_group_id(0) * 128u + get_local_id(0);
  if (i >= total) return;
  const float gv = g[i];
  act[i] = convert_half_rte((gv / (1.0f + exp(-gv))) * u[i]);
}

// part[row][c] = sum over k (slot order) of rw[row][k] * ey[rs[row][k]][c] for the slots this rank
// owns (rs = 0xffffffff elsewhere). One work-group a row.
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_moe_partial(__global const float *ey, __global const uint *rs, __global const float *rw,
                           __global float *part, uint n, uint topk) {
  const uint row = get_group_id(0);
  for (uint c = get_local_id(0); c < n; c += 128u) {
    float acc = 0.0f;
    for (uint kk = 0; kk < topk; kk++) {
      const uint s = rs[row * topk + kk];
      if (s != 0xffffffffu) acc = fma(rw[row * topk + kk], ey[(ulong)s * n + c], acc);
    }
    part[(ulong)row * n + c] = acc;
  }
}

// fn_moe_partial with one output a work-item, grid (rows, n / 128): the same fma chain a column, so the
// same bits, but 20 work-groups a decode row instead of one walking all 2560 columns.
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_moe_partial_w(__global const float *ey, __global const uint *rs, __global const float *rw,
                             __global float *part, uint n, uint topk) {
  const uint row = get_group_id(0);
  const uint c = get_group_id(1) * 128u + get_local_id(0);
  if (c >= n) return;
  float acc = 0.0f;
  for (uint kk = 0; kk < topk; kk++) {
    const uint s = rs[row * topk + kk];
    if (s != 0xffffffffu) acc = fma(rw[row * topk + kk], ey[(ulong)s * n + c], acc);
  }
  part[(ulong)row * n + c] = acc;
}

// fn_moe_partial_fold: fn_moe_partial_w then moe_fold in one pass: part = fma(wsh, SH, the experts' chain), wsh the
// shared slot's gate (WTS[row * slots + topk]). The same two roundings in the same order, one launch.
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_moe_partial_fold(__global const float *ey, __global const uint *rs, __global const float *rw,
                                __global float *part, uint n, uint topk, __global const float *sh,
                                __global const float *wts, uint slots) {
  const uint row = get_group_id(0);
  const uint c = get_group_id(1) * 128u + get_local_id(0);
  if (c >= n) return;
  float acc = 0.0f;
  for (uint kk = 0; kk < topk; kk++) {
    const uint s = rs[row * topk + kk];
    if (s != 0xffffffffu) acc = fma(rw[row * topk + kk], ey[(ulong)s * n + c], acc);
  }
  part[(ulong)row * n + c] = fma(wts[row * slots + topk], sh[(ulong)row * n + c], acc);
}

// fn_moe_partial_fold4 (Q4_PFOLD4, prompt chunks): fn_moe_partial_fold with 4 columns a work-item (16-byte loads and
// stores; a row's slots read by 5 work-groups, not 20), grid (rows, n / 512), n a multiple of 4. Each column's fma
// chain in slot order and the shared fold are fn_moe_partial_fold's, element for element: the same bits.
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_moe_partial_fold4(__global const float *ey, __global const uint *rs, __global const float *rw,
                                 __global float *part, uint n, uint topk, __global const float *sh,
                                 __global const float *wts, uint slots) {
  const uint row = get_group_id(0);
  const uint c = (get_group_id(1) * 128u + get_local_id(0)) * 4u;
  if (c >= n) return;
  float4 acc = 0.0f;
  for (uint kk = 0; kk < topk; kk++) {
    const uint s = rs[row * topk + kk];
    if (s != 0xffffffffu) acc = fma((float4)(rw[row * topk + kk]), vload4(0, ey + (ulong)s * n + c), acc);
  }
  vstore4(fma((float4)(wts[row * slots + topk]), vload4(0, sh + (ulong)row * n + c), acc), 0, part + (ulong)row * n + c);
}

// fn_moe_partial_fold4h (Q4_PFOLD_H, prompt chunks, topk <= PFH_K): fn_moe_partial_fold4 with the loads hoisted out of
// the chain. fold4's loop is topk rounds of rs load -> branch -> rw and ey loads -> fma, each round waiting on its own
// loads (~2.5 of a row's 10 slots live on a card). Here the row's rs / rw words, every live slot's ey quad and the
// shared row are issued first; then the same chain: acc = fma(rw[k], ey[rs[k]], acc) over the live slots in slot order
// from 0, part = fma(wsh, sh, acc). The same operations on the same values: fn_moe_partial_fold4's bits.
#define PFH_K 10
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_moe_partial_fold4h(__global const float *ey, __global const uint *rs, __global const float *rw,
                                  __global float *part, uint n, uint topk, __global const float *sh,
                                  __global const float *wts, uint slots) {
  const uint row = get_group_id(0);
  const uint c = (get_group_id(1) * 128u + get_local_id(0)) * 4u;
  if (c >= n) return;
  uint s[PFH_K];
  float w[PFH_K];
#pragma unroll
  for (uint kk = 0; kk < PFH_K; kk++) {
    s[kk] = kk < topk ? rs[row * topk + kk] : 0xffffffffu;
    w[kk] = kk < topk ? rw[row * topk + kk] : 0.0f;
  }
  float4 v[PFH_K];
#pragma unroll
  for (uint kk = 0; kk < PFH_K; kk++) {
    v[kk] = (float4)(0.0f);
    if (s[kk] != 0xffffffffu) v[kk] = vload4(0, ey + (ulong)s[kk] * n + c); // another card's slot: never read
  }
  const float4 shv = vload4(0, sh + (ulong)row * n + c);
  const float wsh = wts[row * slots + topk];
  float4 acc = 0.0f;
#pragma unroll
  for (uint kk = 0; kk < PFH_K; kk++)
    if (s[kk] != 0xffffffffu) acc = fma((float4)(w[kk]), v[kk], acc);
  vstore4(fma((float4)(wsh), shv, acc), 0, part + (ulong)row * n + c);
}

// br[row][c] = bf16-rounded (p0 + p1 + p2 + p3 + wsh * sh) as f32, the branch plane
// hc_writeback_norm reads. wsh is the shared slot's gate (wts[row * slots + topk]).
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void fn_moe_final(__global const float *p0, __global const float *p1, __global const float *p2,
                         __global const float *p3, __global const float *sh, __global const float *wts,
                         __global float *br, uint n, uint slots, uint topk) {
  const uint row = get_group_id(0);
  const float wsh = wts[row * slots + topk];
  for (uint c = get_local_id(0); c < n; c += 128u) {
    const ulong i = (ulong)row * n + c;
    const float acc = fma(wsh, sh[i], ((p0[i] + p1[i]) + p2[i]) + p3[i]);
    br[i] = bf(to_bf(acc));
  }
}

// moe_plan_rank: rank-local plan on the card, from rank 0's picks ([rows][slots] ushort, the first
// `topk` of each row routed) and weights. Slots are expert-sorted (counting sort over all 512);
// within an expert their order is the atomics' (each rank's own: no rank reads another's slots).
// Writes `maxitems` items (local expert, first global slot, count) - the ones past the rank's
// non-empty experts carry count 0, so the expert kernel can be launched at a fixed grid -, the
// plane-wide members (global slot -> x row), each item's out base, and the pair's (rs, rw): its
// global slot and weight when this rank owns the expert, else (~0, 0).
__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(512, 1, 1)))
kernel void moe_plan_rank(__global const ushort *pick, __global const float *wts, uint rows, uint topk,
                          uint slots, uint e0, uint nloc, uint maxitems, __global uint *items,
                          __global uint *members, __global uint *obd, __global uint *rs,
                          __global float *rw) {
  // Counts and slots by local atomics: a prompt chunk has rows * topk = 10,240 pairs, and the
  // stable rank scan was O(pairs^2). The order of an expert's rows then varies run to run, but every
  // row's result does not depend on it (each DPAS row and each k order is the row's own), and rs/rw
  // follow each pair to wherever it landed.
  __local uint cnt[MAXE];
  __local uint base[MAXE];
  __local uint nz[MAXE];
  __local uint cur[MAXE];
  __local uint nloc_items;
  const uint tid = get_local_id(0);
  const uint pairs = rows * topk;
  cnt[tid] = 0;
  cur[tid] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint p = tid; p < pairs; p += get_local_size(0)) atomic_inc(&cnt[(uint)pick[(p / topk) * slots + p % topk]]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    uint run = 0, n = 0;
    for (uint e = 0; e < MAXE; e++) {
      base[e] = run;
      nz[e] = n;
      run += cnt[e];
      if (cnt[e] != 0 && e >= e0 && e < e0 + nloc) n++;
    }
    nloc_items = n;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint p = tid; p < pairs; p += get_local_size(0)) {
    const uint row = p / topk, kk = p % topk;
    const uint e = (uint)pick[row * slots + kk];
    const uint gs = base[e] + atomic_inc(&cur[e]);
    members[gs] = row;
    const bool mine = e >= e0 && e < e0 + nloc;
    rs[p] = mine ? gs : 0xffffffffu;
    rw[p] = mine ? wts[row * slots + kk] : 0.0f;
  }
  if (tid >= e0 && tid < e0 + nloc && cnt[tid] != 0) {
    const uint at = nz[tid];
    items[at * 3u] = tid - e0;
    items[at * 3u + 1u] = base[tid];
    items[at * 3u + 2u] = cnt[tid];
    obd[at] = base[tid];
  }
  for (uint i = nloc_items + tid; i < maxitems; i += get_local_size(0)) {
    items[i * 3u] = 0;
    items[i * 3u + 1u] = 0;
    items[i * 3u + 2u] = 0;
    obd[i] = 0;
  }
}

// moe_plan_rank_s (Q4_PLAN_SCAN=1): moe_plan_rank with its serial 512-expert prefix scan (thread 0 alone, 512
// dependent SLM steps) as two work-group scans; every output the same integers (the same base, nz, items).
__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(512, 1, 1)))
kernel void moe_plan_rank_s(__global const ushort *pick, __global const float *wts, uint rows, uint topk,
                          uint slots, uint e0, uint nloc, uint maxitems, __global uint *items,
                          __global uint *members, __global uint *obd, __global uint *rs,
                          __global float *rw) {
  // Counts and slots by local atomics: a prompt chunk has rows * topk = 10,240 pairs, and the
  // stable rank scan was O(pairs^2). The order of an expert's rows then varies run to run, but every
  // row's result does not depend on it (each DPAS row and each k order is the row's own), and rs/rw
  // follow each pair to wherever it landed.
  __local uint cnt[MAXE];
  __local uint base[MAXE];
  __local uint nz[MAXE];
  __local uint cur[MAXE];
  __local uint nloc_items;
  const uint tid = get_local_id(0);
  const uint pairs = rows * topk;
  cnt[tid] = 0;
  cur[tid] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint p = tid; p < pairs; p += get_local_size(0)) atomic_inc(&cnt[(uint)pick[(p / topk) * slots + p % topk]]);
  barrier(CLK_LOCAL_MEM_FENCE);
  {
    // the same exclusive prefix sums as moe_plan_rank's thread-0 loop, as work-group scans (one expert a
    // work-item: the local size is MAXE); integer sums, so the same base / nz / nloc_items
    const uint c = cnt[tid];
    const uint f = (c != 0u && tid >= e0 && tid < e0 + nloc) ? 1u : 0u;
    const uint b = work_group_scan_exclusive_add(c);
    const uint z = work_group_scan_exclusive_add(f);
    base[tid] = b;
    nz[tid] = z;
    if (tid == MAXE - 1u) nloc_items = z + f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint p = tid; p < pairs; p += get_local_size(0)) {
    const uint row = p / topk, kk = p % topk;
    const uint e = (uint)pick[row * slots + kk];
    const uint gs = base[e] + atomic_inc(&cur[e]);
    members[gs] = row;
    const bool mine = e >= e0 && e < e0 + nloc;
    rs[p] = mine ? gs : 0xffffffffu;
    rw[p] = mine ? wts[row * slots + kk] : 0.0f;
  }
  if (tid >= e0 && tid < e0 + nloc && cnt[tid] != 0) {
    const uint at = nz[tid];
    items[at * 3u] = tid - e0;
    items[at * 3u + 1u] = base[tid];
    items[at * 3u + 2u] = cnt[tid];
    obd[at] = base[tid];
  }
  for (uint i = nloc_items + tid; i < maxitems; i += get_local_size(0)) {
    items[i * 3u] = 0;
    items[i * 3u + 1u] = 0;
    items[i * 3u + 2u] = 0;
    obd[i] = 0;
  }
}

// moe_union_stat (Q4_EXP_UNION=1, fn-memk; diagnostics, no output a forward reads): after a layer's plan, this card's
// distinct experts (the items with a count) and its pairs, added into ST[3 slot .. 3 slot + 2] with the call count.
// The decode experts' bytes a card a layer are the distinct count x an expert's bytes (the floor note's "union").
__attribute__((intel_reqd_sub_group_size(SGL))) __attribute__((reqd_work_group_size(16, 1, 1)))
kernel void moe_union_stat(__global const uint *items, uint maxitems, __global uint *st, uint slot) {
  if (get_local_id(0) != 0) return;
  uint n = 0u, pairs = 0u;
  for (uint i = 0; i < maxitems; i++) {
    const uint c = items[i * 3u + 2u];
    n += c != 0u ? 1u : 0u;
    pairs += c;
  }
  st[slot * 3u] += n;
  st[slot * 3u + 1u] += pairs;
  st[slot * 3u + 2u] += 1u;
}

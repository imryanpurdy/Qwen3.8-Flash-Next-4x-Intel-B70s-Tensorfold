// qwen4_exp (Qwen3.8-Flash-Next) geometry for the XPU kernels.
//
// One file, two consumers:
//   * the new kernels here (hc.cl) include it directly;
//   * the 27B sources (qwen27/glue.cl, qwen27/decode.cl) are recompiled against it by the build
//     passing the six base numbers below as -D, which qwen27/shape.h's #ifndef guards take first.
//     Every other Q27_* value there is derived from those six, and the asserts at the bottom of
//     this file pin the ones that matter, so a drift fails the build instead of the test.
//
// The GDN geometry is bit-identical to 27B (GK 16, GV 48, GVK 3, VD 6144, NCONV 10240, GDN_IN
// 16640), so gdn_chunk.cl is used as compiled for 27B and is not listed here.
#ifndef Q4_SHAPE_H
#define Q4_SHAPE_H

// ---- base numbers the 27B recompiles take as -D ----
#define Q4_D 2560     // hidden size (5 slices of 512)
#define Q4_D512 5
#define Q4_AQ 24      // attention query heads, 256 wide
#define Q4_AKV 2      // attention K/V heads, 256 wide
#define Q4_GQA 12     // Q4_AQ / Q4_AKV
#define Q4_QPG 6      // query heads one attn_decode subgroup holds
#define Q4_QPARTS 2   // Q4_GQA / Q4_QPG

// ---- attention, as the recompiled glue/decode see it ----
#define Q4_AH (Q4_AQ + 2 * Q4_AKV)         // 28
#define Q4_AK0 (Q4_AQ * 512)               // 12288: (q | gate) per query head
#define Q4_AV0C (Q4_AK0 + Q4_AKV * 256)    // 12800: k
#define Q4_ATT_IN (Q4_AV0C + Q4_AKV * 256) // 13312: q|gate, k, v
#define Q4_OD (Q4_AQ * 256)                // 6144
#define Q4_OB (Q4_OD / 128)                // 48
#define Q4_KVROW (Q4_AKV * 256)            // 512 bytes a position, bf16 cache and fp8 cache alike
// The fp8 path (decode.cl, cap != 0) keeps each head's f32 scale in a plane that begins at
// cap*Q27_KVROW, past the fp8 rows themselves, so the row stride stays AKV*256. A fused
// 256+8-bytes-a-head layout would need 528; this kernel does not use one.

// ---- hyper-connections: 4 streams of 2560, mixed through a rank-320 bottleneck ----
#define Q4_HC_S 4
#define Q4_HC_D 2560
#define Q4_HC_WIDE (Q4_HC_S * Q4_HC_D) // 10240
#define Q4_HC_LOW 320
#define Q4_HC_NDN (Q4_HC_LOW + Q4_HC_S) // 324: 320 act rows then 4 inject rows
#define Q4_HC_NC 10                     // 256-wide column slices of a stream
#define Q4_HC_XS 10                     // 32-wide groups of the activation
#define Q4_HC_EPS 1e-6f

// ---- routed experts and the dense stub ----
#define Q4_MOE_INTER 640
#define Q4_EXPERTS 512
#define Q4_TOPK 10

_Static_assert(Q4_ATT_IN == 13312, "attention input width");
_Static_assert(Q4_AK0 == 12288, "k column");
_Static_assert(Q4_AV0C == 12800, "v column");
_Static_assert(Q4_OD == 6144, "attention output width");
_Static_assert(Q4_OB == 48, "attention output blocks");
_Static_assert(Q4_KVROW == 512, "K/V cache row");
_Static_assert(Q4_AH == 28, "heads through attn_prep");
_Static_assert(Q4_HC_WIDE == 10240, "stream row width");
_Static_assert(Q4_HC_NDN == 324, "down rows plus inject rows");
_Static_assert(Q4_HC_NC * 256 == Q4_HC_D, "hyper-connection column slices");

// The recompiled 27B sources get these same numbers on their command line: hold the two together,
// so a drifted -D fails the build instead of the parity test.
#if defined(Q27_D)
_Static_assert(Q27_D == Q4_D, "recompile: hidden size");
_Static_assert(Q27_D512 == Q4_D512, "recompile: 512-slices");
_Static_assert(Q27_AQ == Q4_AQ, "recompile: query heads");
_Static_assert(Q27_AKV == Q4_AKV, "recompile: kv heads");
_Static_assert(Q27_GQA == Q4_GQA, "recompile: gqa");
_Static_assert(Q27_QPG == Q4_QPG, "recompile: qpg");
_Static_assert(Q27_QPARTS == Q4_QPARTS, "recompile: qparts");
#endif

#endif

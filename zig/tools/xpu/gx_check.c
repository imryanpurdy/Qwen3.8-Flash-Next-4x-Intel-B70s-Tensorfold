// fn_expert_gxgu / fn_expert_gx2 / exp_gather_* (fn_expert.cl's GX block) image against image, output word for word,
// on the Intel OpenCL CPU runtime: a logic check of a variant's loads, tiers, passes, scale paths and guards against
// the default (Q4_GX_B=t) image. Both images go through the same software stand-ins for the 2D block reads, the DPAS
// and the sub-group block reads (prefetches are no-ops), so this checks the plumbing, not the XMX arithmetic (the GPU
// byte-compare is the harness's). Opens no GPU: only the CPU ICD is listed.
//   mkdir -p /tmp/cpuicd && echo /opt/intel/oneapi/compiler/latest/lib/libintelocl.so > /tmp/cpuicd/cpu.icd
//   gcc -O1 -I/opt/intel/oneapi/compiler/latest/include zig/tools/xpu/gx_check.c -o gx_check -l:libOpenCL.so.1
//   export LD_LIBRARY_PATH=/opt/intel/oneapi/tbb/latest/lib:/opt/intel/oneapi/compiler/latest/lib
//   OCL_ICD_VENDORS=/tmp/cpuicd GX_CHECK_ROUTE=zig/kernels/xpu/fn_route.cl ./gx_check zig/kernels/xpu/fn_expert.cl
//     "-DGXPF -DGXB -DGXTIER -DGXU -DGXP0 -DGXAP" "-DGXB -DGXTIER -DGXU -DGXP0 -DGXAP -DGXW" "-DGXB -DGXTIER -DGXU -DGXP0 -DGXW"
// GX2N variants (two blocks a sub-group) get launchGx2's grid; GX_CHECK_ND=144 runs gx2 at 9 blocks (an odd last one).
// Shapes are cut down (gxgu n 64 k 2560, gx2 n 128 k 640: the same slice counts, fewer column blocks); items of 1 to 70
// rows cover tiers 1-4, split passes (y groups) and the verbatim-row (ABS) blocks. The stand-ins' loops stay rolled
// (unrolled at every DPAS site the CPU compiler took > 8 GB): run it under a memory cap, e.g. ulimit -v 4000000.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define CK(x) do { cl_int e_ = (x); if (e_) { fprintf(stderr, "%s: %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static uint16_t h16(float f) { // float -> half bits (round toward zero; any half will do)
  uint32_t u; memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000, e = (u >> 23) & 0xff, m = u & 0x7fffff;
  if (e < 113) return (uint16_t)s;
  return (uint16_t)(s | ((e - 112) << 10) | (m >> 13));
}
// stand-ins: lane j element i of a 32r16x1c 16-bit read = surface[y + i][x + j] (0 outside); the DPAS's lane j row i
// = acc[i] + sum over k of A[i][k] (lane k's a[i]) * B[k][j] (lane j's b[k / 2], half k % 2), k ascending
static const char *pre =
  "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
  "inline void shim_2dr32(__global void *b, int wb, int h, int pitch, int2 c, __private ushort *d) {\n"
  "  const int l = get_sub_group_local_id();\n"
  "  _Pragma(\"nounroll\") for (int i = 0; i < 32; i++) { const int r = c.y + i, x = c.x + l;\n"
  "    d[i] = (r < h && x * 2 < wb) ? ((__global const ushort *)((__global const uchar *)b + (long)r * pitch))[x] : (ushort)0; }\n"
  "}\n"
  "#define intel_sub_group_2d_block_read_16b_32r16x1c(b, w, h, p, c, d) shim_2dr32((__global void *)(b), w, h, p, c, d)\n"
  "#define intel_sub_group_2d_block_prefetch_16b_32r16x2c(b, w, h, p, c) ((void)0)\n"
  "#define intel_sub_group_block_prefetch_ui8(p) ((void)0)\n"
  "inline uchar shim_bruc(__global const uchar *p) { return p[get_sub_group_local_id()]; }\n"
  "#define intel_sub_group_block_read_uc(p) shim_bruc((__global const uchar *)(p))\n"
  "inline uint8 shim_br8(__global const uint *p) { const uint l = get_sub_group_local_id();\n"
  "  return (uint8)(p[l], p[16 + l], p[32 + l], p[48 + l], p[64 + l], p[80 + l], p[96 + l], p[112 + l]); }\n"
  "#define intel_sub_group_block_read8(p) shim_br8((__global const uint *)(p))\n"
  "inline void shim_bw8(__global uint *p, uint8 v) { const uint l = get_sub_group_local_id();\n"
  "  p[l] = v.s0; p[16 + l] = v.s1; p[32 + l] = v.s2; p[48 + l] = v.s3; p[64 + l] = v.s4; p[80 + l] = v.s5; p[96 + l] = v.s6; p[112 + l] = v.s7; }\n"
  "#define intel_sub_group_block_write8(p, v) shim_bw8((__global uint *)(p), v)\n"
  "inline float8 shim_mad(short8 a, int8 b, float8 acc) {\n"
  "  float8 r;\n"
  "  _Pragma(\"nounroll\") for (int i = 0; i < 8; i++) { float s = acc[i];\n"
  "    _Pragma(\"nounroll\") for (int k = 0; k < 16; k++) { const half av = as_half(intel_sub_group_shuffle(a[i], k));\n"
  "      const half2 bv = as_half2(b[k / 2]); s += (float)av * (float)(k & 1 ? bv.y : bv.x); }\n"
  "    r[i] = s; }\n"
  "  return r;\n"
  "}\n"
  "#define intel_sub_group_f16_f16_matrix_mad_k16(a, b, c) shim_mad(a, b, c)\n";

enum { NE = 16, NIT = 13, KG = 2560, NG = 64, KD = 640, NY = 8 };
// gx2's n: 128 (8 blocks); GX_CHECK_ND=144 gives 9, an odd count (GX2N's lone last block)
static int ND = 128;
static const int cnts[NIT] = {20, 1, 5, 8, 9, 16, 24, 31, 32, 33, 40, 64, 70};

typedef struct { uint8_t *w, *bases, *ab; uint16_t *ar; float *gsc; int n, k; } Mat;
static cl_context ctx;
static void *sv(size_t n) { void *p = clSVMAlloc(ctx, CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER, n, 64); if (!p) exit(3); return p; }
// one matrix of NE experts: random tiles, bases 0..200 with a verbatim row in every 3rd expert's blocks 0 and 2
static Mat mat(int n, int k) {
  Mat m; m.n = n; m.k = k;
  const int nblk = n / 16, groups = k / 32, cols = k / 16;
  m.w = sv((size_t)NE * nblk * groups * 272);
  for (size_t i = 0; i < (size_t)NE * nblk * groups * 272; i++) m.w[i] = (uint8_t)rnd();
  m.bases = sv((size_t)NE * n); m.ar = sv((size_t)NE * n * 2); m.ab = sv((size_t)NE * n * cols);
  m.gsc = sv((size_t)NE * nblk * 4);
  int ord = 0;
  for (int e = 0; e < NE; e++)
    for (int r = 0; r < n; r++) {
      const int blk = r / 16;
      const int abs = (e % 3 == 0) && (blk == 0 || blk == 2) && (r % 16 == 5 || r % 16 == 11);
      m.bases[e * n + r] = abs ? 0xff : (uint8_t)(rnd() % 200);
      m.ar[e * n + r] = abs ? (uint16_t)ord : 0;
      if (abs) { for (int c = 0; c < cols; c++) m.ab[(size_t)ord * cols + c] = (uint8_t)(rnd() % 250); ord++; }
    }
  for (int i = 0; i < NE * nblk; i++) m.gsc[i] = 0.5f + (rnd() % 1000) / 1000.0f;
  return m;
}
static void args(cl_kernel kk, int *ai, void *p) { CK(clSetKernelArgSVMPointer(kk, (*ai)++, p)); }
static void argu(cl_kernel kk, int *ai, uint32_t v) { CK(clSetKernelArg(kk, (*ai)++, 4, &v)); }
static void argf(cl_kernel kk, int *ai, float v) { CK(clSetKernelArg(kk, (*ai)++, 4, &v)); }

// GX_CHECK_ROUTE=<fn_route.cl>: fn_moe_partial_fold4 vs fn_moe_partial_fold4h on a 50-row chunk (topk 10, ~1/4 of
// the slots this card's), part word for word
static int fold_check(cl_device_id dev, cl_command_queue qu, const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); return 1; }
  fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  char *raw = malloc(n + 1);
  if (fread(raw, 1, n, f) != (size_t)n) return 1;
  raw[n] = 0; fclose(f);
  char *a = strstr(raw, "// fn_moe_partial_fold4 (Q4_PFOLD4"), *b = strstr(raw, "// br[row][c]");
  if (!a || !b || b < a) { fprintf(stderr, "fn_route.cl: markers not found\n"); return 1; }
  *b = 0;
  cl_int e;
  cl_program pr = clCreateProgramWithSource(ctx, 1, (const char **)&a, NULL, &e); CK(e);
  e = clBuildProgram(pr, 1, &dev, "-cl-std=CL3.0", NULL, NULL);
  if (e) { char log[65536]; clGetProgramBuildInfo(pr, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); fprintf(stderr, "%s\n", log); return 1; }
  enum { R_ = 50, K_ = 10, S_ = 11, N_ = 2560 };
  const int slots = R_ * K_;
  uint32_t *rsv = sv(R_ * K_ * 4);
  float *rw = sv(R_ * K_ * 4), *ey = sv((size_t)slots * N_ * 4), *sh = sv((size_t)R_ * N_ * 4), *wts = sv(R_ * S_ * 4);
  float *part[2] = {sv((size_t)R_ * N_ * 4), sv((size_t)R_ * N_ * 4)};
  for (int i = 0; i < R_ * K_; i++) { rsv[i] = (rnd() % 4 == 0) ? (uint32_t)(rnd() % slots) : 0xffffffffu; rw[i] = (rnd() % 1000) / 999.0f; }
  for (size_t i = 0; i < (size_t)slots * N_; i++) ey[i] = ((int)(rnd() % 20001) - 10000) / 3333.0f;
  for (size_t i = 0; i < (size_t)R_ * N_; i++) sh[i] = ((int)(rnd() % 20001) - 10000) / 7777.0f;
  for (int i = 0; i < R_ * S_; i++) wts[i] = (rnd() % 1000) / 999.0f;
  for (int t = 0; t < 2; t++) {
    memset(part[t], 0xa5, (size_t)R_ * N_ * 4);
    cl_kernel kk = clCreateKernel(pr, t ? "fn_moe_partial_fold4h" : "fn_moe_partial_fold4", &e); CK(e);
    int ai = 0;
    args(kk, &ai, ey); args(kk, &ai, rsv); args(kk, &ai, rw); args(kk, &ai, part[t]); argu(kk, &ai, N_); argu(kk, &ai, K_);
    args(kk, &ai, sh); args(kk, &ai, wts); argu(kk, &ai, S_);
    size_t gl[2] = {R_ * 128, N_ / 512}, lo[2] = {128, 1};
    CK(clEnqueueNDRangeKernel(qu, kk, 2, NULL, gl, lo, 0, NULL, NULL));
  }
  CK(clFinish(qu));
  const int same = memcmp(part[0], part[1], (size_t)R_ * N_ * 4) == 0;
  printf("fn_moe_partial_fold4h vs fold4: %s (%d x %d)\n", same ? "SAME" : "DIFF", R_, N_);
  return !same;
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: gx_check <fn_expert.cl> [variant defines...]\n"); return 2; }
  if (getenv("GX_CHECK_ND")) ND = atoi(getenv("GX_CHECK_ND"));
  if (ND <= 0 || ND % 16) { fprintf(stderr, "GX_CHECK_ND: a positive multiple of 16\n"); return 2; }
  cl_platform_id p; CK(clGetPlatformIDs(1, &p, NULL));
  cl_device_id dev; CK(clGetDeviceIDs(p, CL_DEVICE_TYPE_CPU, 1, &dev, NULL));
  cl_int e; ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &e); CK(e);
  cl_command_queue qu = clCreateCommandQueueWithProperties(ctx, dev, NULL, &e); CK(e);
  FILE *f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 2; }
  fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  char *raw = malloc(n + 1);
  if (fread(raw, 1, n, f) != (size_t)n) return 2;
  raw[n] = 0; fclose(f);
  // the head (fp4pair, dec16, SG, ABS_BASE) up to stage(), then the GX block up to the KXV block
  char *h_end = strstr(raw, "inline void stage("), *gx = strstr(raw, "#ifdef GX\n#ifndef GXR"), *gx_end = strstr(raw, "\n#ifdef KXV\n");
  if (!h_end || !gx || !gx_end) { fprintf(stderr, "fn_expert.cl: markers not found\n"); return 2; }
  size_t lh = h_end - raw, lg = gx_end - gx;
  char *src = malloc(strlen(pre) + lh + lg + 16);
  strcpy(src, pre); strncat(src, raw, lh); strncat(src, gx, lg); strcat(src, "\n");
  const char *vdef[8] = {"-DGXPF -DGXB -DGXTIER"}; // the default image first
  int nv = 1;
  for (int i = 2; i < argc && nv < 8; i++) vdef[nv++] = argv[i];
  // data: NIT items over NE experts, the gxgu plane [slots][KG], the gx2 plane [slots][KD]
  int first[NIT], slots = 0;
  for (int i = 0; i < NIT; i++) { first[i] = slots; slots += cnts[i]; }
  uint32_t *items = sv(NIT * 12), *obd = sv(NIT * 4), *members = sv((size_t)slots * 4);
  for (int i = 0; i < NIT; i++) { items[3 * i] = (i * 5) % NE; items[3 * i + 1] = first[i]; items[3 * i + 2] = cnts[i]; obd[i] = first[i]; }
  for (int s = 0; s < slots; s++) members[s] = s;
  uint16_t *xg = sv((size_t)slots * KG * 2), *xd = sv((size_t)slots * KD * 2);
  for (size_t i = 0; i < (size_t)slots * KG; i++) xg[i] = h16(((int)(rnd() % 2001) - 1000) / 500.0f);
  for (size_t i = 0; i < (size_t)slots * KD; i++) xd[i] = h16(((int)(rnd() % 2001) - 1000) / 500.0f);
  float *lut = sv(256 * 4);
  for (int i = 0; i < 256; i++) lut[i] = (1.0f + (i % 16) / 16.0f) * (float)(1 << (i / 32)) / 64.0f;
  Mat G = mat(NG, KG), U = mat(NG, KG), D = mat(ND, KD);
  // the gather check: x rows [rows][KG], pairs with every 3rd one owned
  const int rows = 37, topk = 4, pairs = rows * topk;
  uint16_t *x16 = sv((size_t)rows * KG * 2);
  for (size_t i = 0; i < (size_t)rows * KG; i++) x16[i] = (uint16_t)rnd();
  uint32_t *rsv = sv(pairs * 4);
  int own = 0;
  for (int q = 0; q < pairs; q++) rsv[q] = (q % 3 == 0) ? (uint32_t)(own++ * 2 + 1) : 0xffffffffu;
  const size_t na = (size_t)slots * NG, no = (size_t)slots * ND, nx = (size_t)(own * 2 + 2) * KG;
  uint16_t *act[8]; float *out[8]; uint16_t *xgo[2];
  int bad = 0;
  for (int v = 0; v < nv; v++) {
    char opts[1024];
    snprintf(opts, sizeof opts, "-cl-std=CL3.0 -cl-opt-disable -DPASSROWS=32 -DGX %s", vdef[v]); // -O0: the unrolled tiers compile in seconds
    cl_program pr = clCreateProgramWithSource(ctx, 1, (const char **)&src, NULL, &e); CK(e);
    e = clBuildProgram(pr, 1, &dev, opts, NULL, NULL);
    if (e) { char log[65536]; clGetProgramBuildInfo(pr, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); fprintf(stderr, "%s\n%s\n", opts, log); return 1; }
    act[v] = sv(na * 2); out[v] = sv(no * 4);
    memset(act[v], 0xa5, na * 2); memset(out[v], 0xa5, no * 4); // the sentinel: a store the default does not make shows
    cl_kernel kg = clCreateKernel(pr, "fn_expert_gxgu", &e); CK(e);
    int ai = 0;
    // GX2N images: two blocks a sub-group, so ceil(n / 16 / 16) work-groups an item (launchGx2)
    const uint32_t bpw = strstr(vdef[v], "GX2N") ? 16 : 8;
    const uint32_t wgu = (NG / 16 + 7) / 8, wgd = (ND / 16 + bpw - 1) / bpw;
    args(kg, &ai, xg); argu(kg, &ai, KG); args(kg, &ai, members); args(kg, &ai, items); args(kg, &ai, obd);
    args(kg, &ai, G.w); args(kg, &ai, G.bases); args(kg, &ai, G.ar); args(kg, &ai, G.ab); args(kg, &ai, G.gsc);
    args(kg, &ai, U.w); args(kg, &ai, U.bases); args(kg, &ai, U.ar); args(kg, &ai, U.ab); args(kg, &ai, U.gsc);
    args(kg, &ai, lut); args(kg, &ai, act[v]); argu(kg, &ai, NG); argu(kg, &ai, KG); argu(kg, &ai, KG / 32); argu(kg, &ai, wgu); argu(kg, &ai, NIT);
    size_t gl[2] = {NIT * wgu * 128, NY}, lo[2] = {128, 1};
    CK(clEnqueueNDRangeKernel(qu, kg, 2, NULL, gl, lo, 0, NULL, NULL));
    cl_kernel k2 = clCreateKernel(pr, "fn_expert_gx2", &e); CK(e);
    ai = 0;
    args(k2, &ai, xd); argu(k2, &ai, KD); args(k2, &ai, members); args(k2, &ai, items); args(k2, &ai, obd);
    args(k2, &ai, D.w); args(k2, &ai, D.bases); args(k2, &ai, D.ar); args(k2, &ai, D.ab); args(k2, &ai, lut); args(k2, &ai, out[v]);
    argu(k2, &ai, ND); argu(k2, &ai, KD); argu(k2, &ai, KD / 32); argu(k2, &ai, wgd); argf(k2, &ai, 1.0f); args(k2, &ai, D.gsc); argu(k2, &ai, NIT);
    size_t gl2[2] = {NIT * wgd * 128, NY};
    CK(clEnqueueNDRangeKernel(qu, k2, 2, NULL, gl2, lo, 0, NULL, NULL));
    if (v == 0) { // exp_gather_p vs exp_gather_b, once (the GX block's own kernels, the same in every image)
      for (int t = 0; t < 2; t++) {
        xgo[t] = sv(nx * 2);
        memset(xgo[t], 0x5a, nx * 2);
        cl_kernel kx = clCreateKernel(pr, t ? "exp_gather_b" : "exp_gather_p", &e); CK(e);
        ai = 0;
        args(kx, &ai, x16); args(kx, &ai, rsv); args(kx, &ai, xgo[t]); argu(kx, &ai, KG); argu(kx, &ai, topk); argu(kx, &ai, pairs);
        size_t gx_[1] = {t ? (size_t)(pairs + 7) / 8 * 128 : (size_t)(pairs + 15) / 16 * 256}, lx[1] = {t ? 128 : 256};
        CK(clEnqueueNDRangeKernel(qu, kx, 1, NULL, gx_, lx, 0, NULL, NULL));
      }
    }
    CK(clFinish(qu));
    if (v == 0) {
      // the default against the plain sums it stands for: every routed (item, row, column) written, nothing else
      size_t unw = 0;
      for (size_t i = 0; i < na; i++) unw += act[0][i] == 0xa5a5;
      size_t unw2 = 0;
      for (size_t i = 0; i < no; i++) { uint32_t u; memcpy(&u, &out[0][i], 4); unw2 += u == 0xa5a5a5a5u; }
      printf("default: %zu of %zu act and %zu of %zu out words left at the sentinel (want 0)\n", unw, na, unw2, no);
      bad += unw != 0 || unw2 != 0;
      const int same = memcmp(xgo[0], xgo[1], nx * 2) == 0;
      printf("exp_gather_b vs exp_gather_p: %s (%zu bytes)\n", same ? "SAME" : "DIFF", nx * 2);
      bad += !same;
    } else {
      size_t da = 0, dd = 0;
      for (size_t i = 0; i < na; i++) da += act[v][i] != act[0][i];
      for (size_t i = 0; i < no; i++) dd += memcmp(&out[v][i], &out[0][i], 4) != 0;
      printf("%s: gxgu act %zu of %zu differ, gx2 out %zu of %zu differ: %s\n", vdef[v], da, na, dd, no, (da || dd) ? "DIFF" : "SAME");
      bad += da || dd;
    }
  }
  if (getenv("GX_CHECK_ROUTE")) bad += fold_check(dev, qu, getenv("GX_CHECK_ROUTE"));
  return bad ? 1 : 0;
}

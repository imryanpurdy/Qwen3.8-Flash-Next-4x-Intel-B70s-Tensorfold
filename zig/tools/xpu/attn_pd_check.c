// attn_decode vs attn_decode_p<v> (decode.cl, Q4_ATTN_PD), PM / PL / PO word for word, on the Intel OpenCL CPU
// runtime: a logic check of the slot ring, the clamped refills, the remainder and the indexer lookahead (both kernels
// through one compiler; the GPU byte-compare is the harness's). Opens no GPU: only the CPU ICD is listed.
//   mkdir -p /tmp/cpuicd && echo /opt/intel/oneapi/compiler/latest/lib/libintelocl.so > /tmp/cpuicd/cpu.icd
//   gcc -O1 -I/opt/intel/oneapi/compiler/latest/include zig/tools/xpu/attn_pd_check.c -o attn_pd_check -l:libOpenCL.so.1
//   export LD_LIBRARY_PATH=/opt/intel/oneapi/tbb/latest/lib:/opt/intel/oneapi/compiler/latest/lib
//   OCL_ICD_VENDORS=/tmp/cpuicd ./attn_pd_check zig/kernels/xpu/qwen27
// The source is decode.cl up to the attn_decode_p kernels, with f2bf in software (the CPU has no bf16 conversion).
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define CK(x) do { cl_int e_ = (x); if (e_) { fprintf(stderr, "%s: %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static float frnd(void) { return ((rnd() & 0xffffff) / 16777216.0f) * 2.0f - 1.0f; }
static uint16_t bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
enum { NV = 8, AQ = 6, IDW = 2052, TOP = 512, C = 16384, NS = 9 };
int main(int argc, char **argv) {
  cl_platform_id p; CK(clGetPlatformIDs(1, &p, NULL));
  cl_device_id dev; CK(clGetDeviceIDs(p, CL_DEVICE_TYPE_CPU, 1, &dev, NULL));
  cl_int e; cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &e); CK(e);
  cl_command_queue qu = clCreateCommandQueueWithProperties(ctx, dev, NULL, &e); CK(e);
  if (argc < 2) { fprintf(stderr, "usage: attn_pd_check <dir of decode.cl and shape.h>\n"); return 2; }
  char path[4096], opts[8192];
  snprintf(path, sizeof path, "%s/decode.cl", argv[1]);
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); return 2; }
  fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  char *raw = malloc(n + 1);
  if (fread(raw, 1, n, f) != (size_t)n) return 2;
  raw[n] = 0; fclose(f);
  const char *cut = "#undef ATTN_DECODE_P\n#endif // Q27_QPG <= 2\n", *hw = "intel_convert_bfloat16_as_ushort(f);";
  char *end = strstr(raw, cut), *conv = strstr(raw, hw);
  if (!end || !conv) { fprintf(stderr, "decode.cl: markers not found\n"); return 2; }
  end[strlen(cut)] = 0;
  memcpy(conv, "(ushort)(as_uint(f) >> 16);         ", strlen(hw)); // the same length: blanks pad it
  const char *pre = "#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable\n";
  char *src = malloc(strlen(pre) + strlen(raw) + 1);
  strcpy(src, pre); strcat(src, raw);
  snprintf(opts, sizeof opts, "-cl-std=CL3.0 -I %s -DQ27_QSA -DQ27_SPLIT=256 -DQ27_TP=4 -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=6 "
           "-DQ27_AKV=1 -DQ27_GQA=6 -DQ27_QPG=2 -DQ27_QPARTS=3", argv[1]); // decode_q4tp4's shape
  cl_program pr = clCreateProgramWithSource(ctx, 1, (const char **)&src, NULL, &e); CK(e);
  e = clBuildProgram(pr, 1, &dev, opts, NULL, NULL);
  if (e) { char log[65536]; clGetProgramBuildInfo(pr, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); fprintf(stderr, "%s\n", log); return 1; }
  // rows: dense (SPR 0) at several lengths, sparse windows of 4 consecutive positions, scattered sparse rows
  int pos[] = {0, 1, 2, 3, 17, 255, 256, 257, 511, 1000, 2047, 2050, 2051, 2052, 2053, 2054, 4100, 4101, 4102, 4103, 8190, 8191, 8192, 8193, 16000, 16383, 3000};
  const int T = sizeof pos / sizeof pos[0];
  cl_svm_mem_flags fl = CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER;
  uint16_t *KC = clSVMAlloc(ctx, fl, (size_t)C * 256 * 2, 64), *VC = clSVMAlloc(ctx, fl, (size_t)C * 256 * 2, 64);
  uint16_t *Q = clSVMAlloc(ctx, fl, (size_t)T * AQ * 256 * 2, 64);
  uint64_t *MT = clSVMAlloc(ctx, fl, (size_t)T * 8 * 8, 64);
  int *POS = clSVMAlloc(ctx, fl, T * 4, 64), *IDS = clSVMAlloc(ctx, fl, (size_t)T * IDW * 4, 64);
  int *NKR = clSVMAlloc(ctx, fl, T * 4, 64), *SPR = clSVMAlloc(ctx, fl, T * 4, 64);
  size_t no = (size_t)T * AQ * NS;
  float *out[NV][3];
  for (int v = 0; v < NV; v++) for (int k = 0; k < 3; k++) out[v][k] = clSVMAlloc(ctx, fl, no * 4 * (k == 2 ? 256 : 1), 64);
  for (size_t i = 0; i < (size_t)C * 256; i++) { KC[i] = bf(frnd() * 3.0f); VC[i] = bf(frnd()); }
  for (size_t i = 0; i < (size_t)T * AQ * 256; i++) Q[i] = bf(frnd() * 2.0f);
  int sparse_n = 0;
  for (int t = 0; t < T; t++) {
    MT[t * 8] = (uint64_t)(uintptr_t)KC; MT[t * 8 + 1] = (uint64_t)(uintptr_t)VC; MT[t * 8 + 6] = 0;
    POS[t] = pos[t];
    int end = pos[t] + 1, complete = end / 4;
    for (int j = 0; j < IDW; j++) IDS[t * IDW + j] = -1000000; // never read by a correct kernel
    if (complete <= TOP) { NKR[t] = end; SPR[t] = 0; continue; }
    sparse_n++;
    // TOP of `complete` blocks, ascending: a window of rows shares most picks (seeded by position / 4)
    char *pick = calloc(complete, 1); int got = 0;
    uint64_t save = rs; rs = 0x9e3779b97f4a7c15ull ^ (uint64_t)(pos[t] / 8);
    while (got < TOP) { int b = rnd() % complete; if (!pick[b]) { pick[b] = 1; got++; } }
    rs = save;
    int k = 0;
    for (int b = 0; b < complete; b++) if (pick[b]) for (int r = 0; r < 4; r++) IDS[t * IDW + k++] = b * 4 + r;
    for (int x = 4 * complete; x < end; x++) IDS[t * IDW + TOP * 4 + (x - 4 * complete)] = x;
    NKR[t] = TOP * 4 + (end - 4 * complete); SPR[t] = 1;
    free(pick);
  }
  const char *names[NV] = {"attn_decode", "attn_decode_p1", "attn_decode_p2", "attn_decode_p3", "attn_decode_p1h", "attn_decode_p2h", "attn_decode_p3h", "attn_decode_p4h"};
  const size_t gy[NV] = {3, 3, 3, 3, 6, 6, 6, 6};
  for (int v = 0; v < NV; v++) {
    for (int k = 0; k < 3; k++) memset(out[v][k], 0x7f, no * 4 * (k == 2 ? 256 : 1));
    cl_kernel kk = clCreateKernel(pr, names[v], &e); CK(e);
    int p0 = 0, ns = NS, cap = 0; float scale = 1.0f / 16.0f;
    CK(clSetKernelArgSVMPointer(kk, 0, Q)); CK(clSetKernelArgSVMPointer(kk, 1, KC)); CK(clSetKernelArgSVMPointer(kk, 2, VC));
    for (int k = 0; k < 3; k++) CK(clSetKernelArgSVMPointer(kk, 3 + k, out[v][k]));
    CK(clSetKernelArg(kk, 6, 4, &p0)); CK(clSetKernelArg(kk, 7, 4, &ns)); CK(clSetKernelArg(kk, 8, 4, &scale));
    CK(clSetKernelArgSVMPointer(kk, 9, NULL)); CK(clSetKernelArgSVMPointer(kk, 10, MT)); CK(clSetKernelArgSVMPointer(kk, 11, POS));
    CK(clSetKernelArg(kk, 12, 4, &cap));
    CK(clSetKernelArgSVMPointer(kk, 13, IDS)); CK(clSetKernelArgSVMPointer(kk, 14, NKR)); CK(clSetKernelArgSVMPointer(kk, 15, SPR));
    void *ptrs[2] = {KC, VC};
    CK(clSetKernelExecInfo(kk, CL_KERNEL_EXEC_INFO_SVM_PTRS, sizeof ptrs, ptrs));
    size_t gl[3] = {NS * 16, gy[v], T}, lo[3] = {16, 1, 1};
    CK(clEnqueueNDRangeKernel(qu, kk, 3, NULL, gl, lo, 0, NULL, NULL));
    CK(clFinish(qu));
    clReleaseKernel(kk);
  }
  int bad = 0;
  for (int v = 1; v < NV; v++) {
    size_t d[3] = {0, 0, 0};
    for (int k = 0; k < 3; k++) { size_t m = no * (k == 2 ? 256 : 1); for (size_t i = 0; i < m; i++) if (memcmp(&out[0][k][i], &out[v][k][i], 4)) d[k]++; }
    printf("%s vs attn_decode: PM %zu PL %zu PO %zu words differ (of %zu / %zu / %zu)\n", names[v], d[0], d[1], d[2], no, no, no * 256);
    bad += d[0] + d[1] + d[2] != 0;
  }
  // sanity: the outputs were written and are not trivial
  size_t fin = 0; for (size_t i = 0; i < no; i++) fin += out[0][1][i] > 0.0f;
  printf("rows %d (sparse %d), (row, head, slice) with l > 0: %zu of %zu\n", T, sparse_n, fin, no);
  return bad;
}

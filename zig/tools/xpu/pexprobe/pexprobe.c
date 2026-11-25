// pexprobe: the prompt chunk's exchange pushes on their own (no model, no engine), to tell the PCIe fabric's cap from
// the push kernels' shape. hc.cl's own kernels (ar_rs_push3, ar_rs_push3_u4, ar_rs_push3_bf, ar_rs_push3_f24,
// ag_push3_u4, ar_fence_q) on the engine's sizes (a 1,024-row chunk: a quarter is 1024 x 2560 / 4 floats), plus
// single flows (one card to one peer: same root complex 0-1 / 2-3, across 0-2 ...), incast (three cards into one) and
// the copy engine (zeCommandListAppendMemoryCopy on the copy group) for the same shapes.
//   ./build.sh && ./pexprobe [reps=20] [nq=655360]       (from this directory: loads hc_q4.bin and pex_bmg.bin)
//   PEX_NO_CE=1: skip the copy-engine configs (no lists on the copy group)
// Per config: device time of the pushes on each sending card (kernel timestamps, the harness's KPROF time), the
// span with the read-backs, the host time of one round on all senders, and GB/s a sending card (its egress).
#include <level_zero/ze_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CK(x) do { ze_result_t _r = (x); if (_r) { printf("FAIL %s = 0x%x (line %d)\n", #x, _r, __LINE__); exit(1); } } while (0)
#define R 4
#define NOPS 6
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static ze_context_handle_t ctx;
static ze_device_handle_t dv[R];
static ze_command_list_handle_t lc[R], lb[R];
static int have_ce;
static uint64_t tres[R], tmask[R];
static void *src[R], *slot[R][R], *sink[R]; // slot[r][q]: card r's plane for rank q's data (rank q writes it)
static size_t plane;                          // bytes a plane: 4 quarters of nq floats
static ze_event_pool_handle_t pool;
static ze_event_handle_t ev[R][NOPS];
enum { RS, RS_ROT, RS_U4, RS_BF, RS_F24, AG_U4, CE_RS, CE_RS_ROT, ONE_U4, ONE_F32, ONE_CE, BLK_U4 };
static const char *kname[] = {"ar_rs_push3", "ar_rs_push3 rot", "ar_rs_push3_u4", "ar_rs_push3_bf", "ar_rs_push3_f24",
                              "ag_push3_u4", "copy engine", "copy engine rot", "one_u4", "one_f32", "copy engine 1", "3 x one_u4"};
typedef struct { ze_kernel_handle_t rs, rsu4, rsbf, rsf24, agu4, fq, one_f32, one_u4, fence1; } Ks;
static Ks ks[R];

static ze_command_list_handle_t mk(ze_device_handle_t d, uint32_t ord) {
  ze_command_queue_desc_t qd = {.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, .ordinal = ord, .index = 0, .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS};
  ze_command_list_handle_t l;
  CK(zeCommandListCreateImmediate(ctx, d, &qd, &l));
  return l;
}
static ze_module_handle_t load(ze_device_handle_t d, const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) { printf("cannot open %s (run ./build.sh first)\n", path); exit(1); }
  fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  unsigned char *b = malloc(n);
  if (fread(b, 1, n, f) != (size_t)n) exit(1);
  fclose(f);
  ze_module_desc_t md = {.stype = ZE_STRUCTURE_TYPE_MODULE_DESC, .format = ZE_MODULE_FORMAT_NATIVE, .inputSize = n, .pInputModule = b};
  ze_module_handle_t m;
  CK(zeModuleCreate(ctx, d, &md, &m, NULL));
  return m;
}
static ze_kernel_handle_t kern(ze_module_handle_t m, const char *name, uint32_t wg) {
  ze_kernel_desc_t kd = {.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = name};
  ze_kernel_handle_t k;
  CK(zeKernelCreate(m, &kd, &k));
  CK(zeKernelSetGroupSize(k, wg, 1, 1));
  return k;
}
// args: pointers and ints, in order ('p' / 'i')
static void launch(int r, ze_kernel_handle_t k, uint32_t groups, ze_event_handle_t e, const char *sig, ...) {
  __builtin_va_list ap;
  __builtin_va_start(ap, sig);
  for (uint32_t a = 0; sig[a]; a++) {
    if (sig[a] == 'p') { void *p = __builtin_va_arg(ap, void *); CK(zeKernelSetArgumentValue(k, a, sizeof(void *), &p)); }
    else { int v = __builtin_va_arg(ap, int); CK(zeKernelSetArgumentValue(k, a, 4, &v)); }
  }
  __builtin_va_end(ap);
  ze_group_count_t g = {groups, 1, 1};
  CK(zeCommandListAppendLaunchKernel(lc[r], k, &g, e, 0, NULL));
}
static char *at(void *p, size_t off) { return (char *)p + off; }
static void *hostbuf(size_t n) { // USM host memory for the copies to and from the host
  ze_host_mem_alloc_desc_t hd = {.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  void *p;
  CK(zeMemAllocHost(ctx, &hd, n, 64, &p));
  return p;
}
static int peer(int r, int k, int rot) { return rot ? (r + 1 + k) % R : k + (k >= r); }

typedef struct { const char *name; int kind; int senders; int nflow; int flow[4][2]; int nq; } Cfg;
// one round of cfg on every sender: the push(es) then the read-backs; nops[r]: events used, npush[r]: pushes among them
static void round1(const Cfg *c, int nops[R], int npush[R]) {
  const int nq = c->nq;
  for (int r = 0; r < R; r++) nops[r] = npush[r] = 0;
  if (c->kind == ONE_U4 || c->kind == ONE_F32 || c->kind == ONE_CE) {
    for (int f = 0; f < c->nflow; f++) {
      const int s = c->flow[f][0], d = c->flow[f][1];
      void *dst = slot[d][s];
      if (c->kind == ONE_CE) CK(zeCommandListAppendMemoryCopy(lb[s], dst, src[s], (size_t)nq * 4, ev[s][nops[s]++], 0, NULL));
      else if (c->kind == ONE_U4) launch(s, ks[s].one_u4, (nq / 4 + 255) / 256, ev[s][nops[s]++], "ppi", src[s], dst, nq / 4);
      else launch(s, ks[s].one_f32, (nq + 255) / 256, ev[s][nops[s]++], "ppi", src[s], dst, nq);
      npush[s] = nops[s];
    }
    for (int f = 0; f < c->nflow; f++) {
      const int s = c->flow[f][0], d = c->flow[f][1];
      if (c->kind == ONE_CE) CK(zeCommandListAppendMemoryCopy(lb[s], sink[s], at(slot[d][s], (size_t)nq * 4 - 4), 4, ev[s][nops[s]++], 0, NULL));
      else launch(s, ks[s].fence1, 1, ev[s][nops[s]++], "pip", slot[d][s], nq - 1, sink[s]);
    }
    return;
  }
  for (int r = 0; r < R; r++) {
    if (!(c->senders >> r & 1)) continue;
    const int rot = c->kind == RS_ROT || c->kind == CE_RS_ROT;
    int q[3];
    void *d[3];
    for (int k = 0; k < 3; k++) { q[k] = peer(r, k, rot); d[k] = slot[q[k]][r]; }
    int last[3];
    switch (c->kind) {
    case RS: case RS_ROT:
      launch(r, ks[r].rs, (3 * nq + 255) / 256, ev[r][0], "ppppiiii", src[r], d[0], d[1], d[2], q[0], q[1], q[2], nq);
      for (int k = 0; k < 3; k++) last[k] = q[k] * nq + nq - 1;
      break;
    case RS_U4:
      launch(r, ks[r].rsu4, (nq / 4 + 255) / 256, ev[r][0], "ppppiiii", src[r], d[0], d[1], d[2], q[0], q[1], q[2], nq / 4);
      for (int k = 0; k < 3; k++) last[k] = q[k] * nq + nq - 1;
      break;
    case RS_BF:
      launch(r, ks[r].rsbf, (nq / 8 + 255) / 256, ev[r][0], "ppppiiii", src[r], d[0], d[1], d[2], q[0], q[1], q[2], nq);
      for (int k = 0; k < 3; k++) last[k] = (q[k] * nq + nq - 1) / 2;
      break;
    case RS_F24:
      launch(r, ks[r].rsf24, (nq / 16 + 255) / 256, ev[r][0], "ppppiiii", src[r], d[0], d[1], d[2], q[0], q[1], q[2], nq);
      for (int k = 0; k < 3; k++) last[k] = 3 * (q[k] + 1) * nq / 4 - 1;
      break;
    case AG_U4: { // the mixed plane's all-gather at the same rows: nq / 8 16-byte units a quarter (bf16 rows)
      const int n4 = nq / 8;
      launch(r, ks[r].agu4, (n4 + 255) / 256, ev[r][0], "ppppii", src[r], d[0], d[1], d[2], r, n4);
      for (int k = 0; k < 3; k++) last[k] = (r * n4 + n4 - 1) * 4 + 3;
      break;
    }
    case BLK_U4: // three one-peer launches in rank order (each a whole quarter to one peer)
      for (int k = 0; k < 3; k++)
        launch(r, ks[r].one_u4, (nq / 4 + 255) / 256, ev[r][k], "ppi", at(src[r], (size_t)q[k] * nq * 4), at(d[k], (size_t)q[k] * nq * 4), nq / 4);
      for (int k = 0; k < 3; k++) last[k] = q[k] * nq + nq - 1;
      break;
    case CE_RS: case CE_RS_ROT:
      for (int k = 0; k < 3; k++)
        CK(zeCommandListAppendMemoryCopy(lb[r], at(d[k], (size_t)q[k] * nq * 4), at(src[r], (size_t)q[k] * nq * 4), (size_t)nq * 4, ev[r][k], 0, NULL));
      for (int k = 0; k < 3; k++)
        CK(zeCommandListAppendMemoryCopy(lb[r], sink[r], at(d[k], ((size_t)q[k] * nq + nq - 1) * 4), 4, ev[r][3 + k], 0, NULL));
      nops[r] = 6; npush[r] = 3;
      continue;
    }
    npush[r] = c->kind == BLK_U4 ? 3 : 1;
    launch(r, ks[r].fq, 1, ev[r][npush[r]], "pppiiip", d[0], d[1], d[2], last[0], last[1], last[2], sink[r]);
    nops[r] = npush[r] + 1;
  }
}
static double ts(int r, ze_event_handle_t e, int end) {
  ze_kernel_timestamp_result_t t;
  CK(zeEventQueryKernelTimestamp(e, &t));
  return (double)((end ? t.global.kernelEnd : t.global.kernelStart) & tmask[r]) / (double)tres[r] * 1e6;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double med(double *v, int n) { qsort(v, n, sizeof *v, cmpd); return n ? v[n / 2] : 0; }
static void sync_all(void) {
  for (int r = 0; r < R; r++) {
    CK(zeCommandListHostSynchronize(lc[r], UINT64_MAX));
    if (have_ce) CK(zeCommandListHostSynchronize(lb[r], UINT64_MAX));
  }
}
// the first flow's (or card 0's first peer's) landed bytes against the source: exact kinds equal, bf16 / f24 close
static const char *verify(const Cfg *c) {
  const int nq = c->nq;
  int s, d, q;
  if (c->kind >= ONE_U4 && c->kind <= ONE_CE) { s = c->flow[0][0]; d = c->flow[0][1]; q = 0; }
  else { s = __builtin_ctz(c->senders); d = peer(s, 0, c->kind == RS_ROT || c->kind == CE_RS_ROT); q = c->kind == AG_U4 ? s : d; }
  const size_t nb = c->kind == AG_U4 ? (size_t)nq * 2 : (size_t)nq * 4;
  float *a = hostbuf(nb), *b = hostbuf((size_t)nq * 4);
  const size_t qoff = c->kind == AG_U4 ? (size_t)q * nq * 2 : (size_t)q * nq * 4;
  CK(zeCommandListAppendMemoryCopy(lc[s], a, at(src[s], qoff), nb, NULL, 0, NULL));
  CK(zeCommandListHostSynchronize(lc[s], UINT64_MAX));
  static char msg[64];
  strcpy(msg, "ok");
  if (c->kind == RS_BF || c->kind == RS_F24) {
    const size_t wb = c->kind == RS_BF ? (size_t)nq * 2 : (size_t)nq * 3;
    CK(zeCommandListAppendMemoryCopy(lc[d], b, at(slot[d][s], (size_t)q * wb), wb, NULL, 0, NULL));
    CK(zeCommandListHostSynchronize(lc[d], UINT64_MAX));
    const unsigned char *w = (const unsigned char *)b;
    for (int i = 0; i < nq; i++) {
      uint32_t u = c->kind == RS_BF ? (uint32_t)(w[2 * i] | w[2 * i + 1] << 8) << 16
                                    : (uint32_t)(w[3 * i] | w[3 * i + 1] << 8 | w[3 * i + 2] << 16) << 8;
      float v; memcpy(&v, &u, 4);
      const float e = a[i] - v, tol = (c->kind == RS_BF ? 1.0f / 256 : 1.0f / 65536) * (a[i] < 0 ? -a[i] : a[i]);
      if ((e < 0 ? -e : e) > tol) { snprintf(msg, sizeof msg, "BAD at %d: %g vs %g", i, v, a[i]); break; }
    }
  } else {
    CK(zeCommandListAppendMemoryCopy(lc[d], b, at(slot[d][s], qoff), nb, NULL, 0, NULL));
    CK(zeCommandListHostSynchronize(lc[d], UINT64_MAX));
    if (memcmp(a, b, nb)) strcpy(msg, "BAD (bytes differ)");
  }
  CK(zeMemFree(ctx, a));
  CK(zeMemFree(ctx, b));
  return msg;
}
static void run(const Cfg *c, int reps) {
  if ((c->kind == CE_RS || c->kind == CE_RS_ROT || c->kind == ONE_CE) && !have_ce) { printf("%-34s skipped: no copy engine\n", c->name); return; }
  for (int r = 0; r < R; r++) for (int q = 0; q < R; q++) {
    const unsigned char z = 0;
    CK(zeCommandListAppendMemoryFill(lc[r], slot[r][q], &z, 1, plane, NULL, 0, NULL));
  }
  sync_all();
  double *host = malloc(sizeof(double) * reps), *pmax = malloc(sizeof(double) * reps), *pmean = malloc(sizeof(double) * reps),
         *span = malloc(sizeof(double) * reps);
  int nsend = 0, nops[R], npush[R];
  for (int i = -3; i < reps; i++) {
    for (int r = 0; r < R; r++) for (int k = 0; k < NOPS; k++) CK(zeEventHostReset(ev[r][k]));
    const double t0 = now();
    round1(c, nops, npush);
    sync_all();
    const double th = (now() - t0) * 1e6;
    if (i < 0) continue;
    double mx = 0, sm = 0, sp = 0;
    nsend = 0;
    for (int r = 0; r < R; r++) {
      if (!nops[r]) continue;
      const double a = ts(r, ev[r][0], 0), pe = ts(r, ev[r][npush[r] - 1], 1), e = ts(r, ev[r][nops[r] - 1], 1);
      const double p = pe - a, s = e - a;
      mx = p > mx ? p : mx; sm += p; sp = s > sp ? s : sp;
      nsend++;
    }
    host[i] = th; pmax[i] = mx; pmean[i] = sm / nsend; span[i] = sp;
  }
  // bytes a sending card puts on its link a round
  size_t per = (size_t)c->nq * 4;
  if (c->kind == RS_BF || c->kind == AG_U4) per = (size_t)c->nq * 2;
  if (c->kind == RS_F24) per = (size_t)c->nq * 3;
  int npeer = 3;
  if (c->kind >= ONE_U4 && c->kind <= ONE_CE) {
    npeer = 0;
    for (int f = 0; f < c->nflow; f++) npeer += c->flow[f][0] == c->flow[0][0];
  }
  const double mb = (double)per * npeer / 1e6;
  const double hm = med(host, reps), pm = med(pmax, reps), pa = med(pmean, reps), sm = med(span, reps);
  printf("%-34s %-16s %d snd %6.2f MB/card  push %7.1f us (mean %7.1f) %5.1f GB/s  span %7.1f  host %7.1f us %5.1f GB/s  %s\n",
         c->name, kname[c->kind], nsend, mb, pm, pa, mb * 1e3 / pm, sm, hm, mb * 1e3 / hm, verify(c));
  free(host); free(pmax); free(pmean); free(span);
}
int main(int argc, char **argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 20;
  const int nq = argc > 2 ? atoi(argv[2]) : 1024 * 2560 / 4; // a 1,024-row chunk's quarter (floats)
  if (nq <= 0 || nq % 16) { printf("nq must be a positive multiple of 16\n"); return 1; }
  CK(zeInit(0));
  uint32_t nd = 1;
  ze_driver_handle_t drv;
  CK(zeDriverGet(&nd, &drv));
  uint32_t ndev = R;
  CK(zeDeviceGet(drv, &ndev, dv));
  if (ndev < R) { printf("need 4 devices, found %u\n", ndev); return 1; }
  ze_context_desc_t cd = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
  CK(zeContextCreate(drv, &cd, &ctx));
  plane = (size_t)4 * nq * 4;
  ze_device_mem_alloc_desc_t dd = {.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
  float *pat = hostbuf(plane);
  have_ce = getenv("PEX_NO_CE") == NULL; // PEX_NO_CE=1: no copy-engine lists or configs
  for (int r = 0; r < R; r++) {
    ze_device_properties_t p = {.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2};
    CK(zeDeviceGetProperties(dv[r], &p));
    tres[r] = p.timerResolution; // cycles a second (1.2 properties)
    tmask[r] = p.kernelTimestampValidBits >= 64 ? ~0ull : (1ull << p.kernelTimestampValidBits) - 1;
    uint32_t ng = 0;
    CK(zeDeviceGetCommandQueueGroupProperties(dv[r], &ng, NULL));
    ze_command_queue_group_properties_t gp[16];
    for (uint32_t i = 0; i < ng && i < 16; i++) gp[i] = (ze_command_queue_group_properties_t){.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES};
    CK(zeDeviceGetCommandQueueGroupProperties(dv[r], &ng, gp));
    int oc = -1, ob = -1;
    for (uint32_t i = 0; i < ng && i < 16; i++) {
      if ((gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) && oc < 0) oc = i;
      if ((gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) && ob < 0) ob = i;
    }
    if (oc < 0) { printf("card %d: no compute group\n", r); return 1; }
    lc[r] = mk(dv[r], oc);
    if (ob >= 0 && have_ce) lb[r] = mk(dv[r], ob); else have_ce = 0;
    printf("card %d: %s, timer %lu Hz, compute group %d, copy group %d\n", r, p.name, (unsigned long)tres[r], oc, ob);
    CK(zeMemAllocDevice(ctx, &dd, plane, 64, dv[r], &src[r]));
    CK(zeMemAllocDevice(ctx, &dd, 64, 64, dv[r], &sink[r]));
    for (int q = 0; q < R; q++) CK(zeMemAllocDevice(ctx, &dd, plane, 64, dv[r], &slot[r][q]));
    for (size_t i = 0; i < plane / 4; i++) pat[i] = (float)((i * 2654435761u + r * 977) % 100003) * 1.37e-3f - 60.0f;
    CK(zeCommandListAppendMemoryCopy(lc[r], src[r], pat, plane, NULL, 0, NULL));
    CK(zeCommandListHostSynchronize(lc[r], UINT64_MAX));
    ze_module_handle_t mh = load(dv[r], "hc_q4.bin"), mp = load(dv[r], "pex_bmg.bin");
    ks[r] = (Ks){.rs = kern(mh, "ar_rs_push3", 256), .rsu4 = kern(mh, "ar_rs_push3_u4", 256), .rsbf = kern(mh, "ar_rs_push3_bf", 256),
                 .rsf24 = kern(mh, "ar_rs_push3_f24", 256), .agu4 = kern(mh, "ag_push3_u4", 256), .fq = kern(mh, "ar_fence_q", 16),
                 .one_f32 = kern(mp, "one_f32", 256), .one_u4 = kern(mp, "one_u4", 256), .fence1 = kern(mp, "fence1", 16)};
  }
  CK(zeMemFree(ctx, pat));
  for (int r = 0; r < R; r++) for (int q = 0; q < R; q++) if (q != r) for (int s = 0; s < R; s++) CK(zeContextMakeMemoryResident(ctx, dv[r], slot[q][s], plane));
  ze_event_pool_desc_t pd = {.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, .count = R * NOPS};
  CK(zeEventPoolCreate(ctx, &pd, R, dv, &pool));
  for (int r = 0; r < R; r++) for (int k = 0; k < NOPS; k++) {
    ze_event_desc_t ed = {.stype = ZE_STRUCTURE_TYPE_EVENT_DESC, .index = r * NOPS + k, .signal = ZE_EVENT_SCOPE_FLAG_HOST, .wait = ZE_EVENT_SCOPE_FLAG_HOST};
    CK(zeEventCreate(pool, &ed, &ev[r][k]));
  }
  printf("quarter %d floats (%.2f MB f32), %d reps a config (medians), GB/s = MB a sending card / time\n", nq, nq * 4 / 1e6, reps);
  const Cfg cfgs[] = {
      // single flows: one card to one peer (cards 0, 1 on one root complex, 2, 3 on the other)
      {"pair 0->1 (same RC)", ONE_U4, 0, 1, {{0, 1}}, nq},
      {"pair 1->0 (same RC)", ONE_U4, 0, 1, {{1, 0}}, nq},
      {"pair 2->3 (same RC)", ONE_U4, 0, 1, {{2, 3}}, nq},
      {"pair 0->2 (cross RC)", ONE_U4, 0, 1, {{0, 2}}, nq},
      {"pair 0->3 (cross RC)", ONE_U4, 0, 1, {{0, 3}}, nq},
      {"pair 2->0 (cross RC)", ONE_U4, 0, 1, {{2, 0}}, nq},
      {"pair 0->1 f32 stores", ONE_F32, 0, 1, {{0, 1}}, nq},
      {"pair 0->1 copy engine", ONE_CE, 0, 1, {{0, 1}}, nq},
      {"pair 0->2 copy engine", ONE_CE, 0, 1, {{0, 2}}, nq},
      {"pair 0<->1 both ways", ONE_U4, 0, 2, {{0, 1}, {1, 0}}, nq},
      {"pair 0<->2 both ways", ONE_U4, 0, 2, {{0, 2}, {2, 0}}, nq},
      {"pairs 0->1 2->3 (one per RC)", ONE_U4, 0, 2, {{0, 1}, {2, 3}}, nq},
      {"pairs 0->2 1->3 (both cross)", ONE_U4, 0, 2, {{0, 2}, {1, 3}}, nq},
      {"pairs 0->2 1->3 2->0 3->1", ONE_U4, 0, 4, {{0, 2}, {1, 3}, {2, 0}, {3, 1}}, nq},
      // incast: one card's ingress from several
      {"incast 1,2,3 -> 0", ONE_U4, 0, 3, {{1, 0}, {2, 0}, {3, 0}}, nq},
      {"incast 1,2 -> 0", ONE_U4, 0, 2, {{1, 0}, {2, 0}}, nq},
      // one card to its three peers (the reduce-scatter's shape from one sender)
      {"card 0 alone, RS f32 (engine)", RS, 1, 0, {{0}}, nq},
      {"card 0 alone, RS u4", RS_U4, 1, 0, {{0}}, nq},
      {"card 0 alone, 3 x one_u4", BLK_U4, 1, 0, {{0}}, nq},
      {"card 0 alone, copy engine", CE_RS, 1, 0, {{0}}, nq},
      // all four at once (the chunk's exchange)
      {"all 4, RS f32 (engine today)", RS, 15, 0, {{0}}, nq},
      {"all 4, RS f32 rotated peers", RS_ROT, 15, 0, {{0}}, nq},
      {"all 4, RS u4 (Q4_RS_PUSH=u4)", RS_U4, 15, 0, {{0}}, nq},
      {"all 4, 3 x one_u4 rank order", BLK_U4, 15, 0, {{0}}, nq},
      {"all 4, RS bf16 (Q4_RS_W=16)", RS_BF, 15, 0, {{0}}, nq},
      {"all 4, RS f24 (Q4_RS_W=24)", RS_F24, 15, 0, {{0}}, nq},
      {"all 4, AG mixed (engine today)", AG_U4, 15, 0, {{0}}, nq},
      {"all 4, copy engine", CE_RS, 15, 0, {{0}}, nq},
      {"all 4, copy engine rotated", CE_RS_ROT, 15, 0, {{0}}, nq},
      // the 256-row chunk's sizes (a quarter of the bytes)
      {"all 4, RS f32, nq/4", RS, 15, 0, {{0}}, nq / 4},
      {"all 4, RS u4, nq/4", RS_U4, 15, 0, {{0}}, nq / 4},
      {"all 4, copy engine, nq/4", CE_RS, 15, 0, {{0}}, nq / 4},
  };
  for (size_t i = 0; i < sizeof cfgs / sizeof cfgs[0]; i++) run(&cfgs[i], reps);
  return 0;
}

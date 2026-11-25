// pexprobe's own kernels (the exchange's kernels come from hc.cl itself, compiled by build.sh): one flow from one
// card to one peer, 4- or 16-byte stores, and its one-word read-back.
kernel void one_f32(global const float *SRC, global float *D, int n) {
  const int i = get_global_id(0);
  if (i < n) D[i] = SRC[i];
}
kernel void one_u4(global const uint4 *SRC, global uint4 *D, int n4) {
  const int i = get_global_id(0);
  if (i < n4) D[i] = SRC[i];
}
kernel void fence1(global const volatile float *D, int a, global float *SINK) {
  if (get_global_id(0) == 0) SINK[0] = D[a];
}

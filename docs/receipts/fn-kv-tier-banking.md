# fn-kv-tier banking receipt (lead)

The building session delivered the tier but exited WITHOUT committing and
with two compile errors in xpu-native; the lead banked the work:

- Session deliverables verified on this tree: snap_host.zig (Ledger,
  budget refusal, LRU, tier flag), the slot_states host tier
  (demoteSnap/promoteSnap), lane wiring + --prompt-cache-host-gib,
  snap_gates.zig GPU-gate stubs (XPU_KV_HOST_GATE=1; the session wrote
  this file to its LOCAL scratch by mistake and never scp'd it — the lead
  ported it in), 8/8 host unit tests PASS, memtester 4.5.1 PASS
  (12 GiB mlock-capped, 1 loop, 2001.7 s, 0 failing addresses).
- Lead fixes to make xpu-native compile (pointer-to-optional unwraps):
  slot_states.zig demoteSnap: slot_buf.? -> slot_buf.*.? (2 sites);
  promoteSnap: host_buf -> host_buf.*; xpu_lanes.zig restoreKept:
  k.snap -> @constCast(&k.snap).
- Both builds green: xpu-qwen27 -Doptimize=ReleaseFast and xpu-native
  (both with -Dngen-include). No device binary has been run.
- GPU gates still owed (cards were held by the PLE lane):
  XPU_KV_HOST_GATE=1 token-identical restore vs cache-off greedy at
  32K/131K/165K+/250K (165K+ mandatory; failure signature NaN state,
  argmax 0x7fffffff), follow-up latency 0.3-1.1 s to 131K / 1.1-1.6 s
  at 250K, host-budget accounting beside the PLE page cache.
- memtester limitation: RLIMIT_MEMLOCK caps a locked test at ~15.7 GiB,
  so only 12 GiB was lock-tested of 125 GiB. A fuller test needs a
  root-raised limit; noted for the lead.

- 2026-11-20 follow-up (lead): fuller locked test completed — memtester 4.5.1
  48 GiB, 1 loop, root-raised mlock (ulimit -l unlimited), all patterns OK,
  0 failing addresses (/tmp/memtest48g.log). Supersedes the 12 GiB partial.

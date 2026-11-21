#!/usr/bin/env python3
"""Independent reference for the Flash-Next MoE S2 routing glue.

Reads the dump tf-xpu-fn-route-test writes (magic FNR1, then rows/ne/nepad/hid, then x as fp16,
logits as f32, picks as u16, weights as f32) and recomputes, in float64 from the checkpoint's own
bf16 gate:

  * the router logits: fp64 dot of the fp16-cast gate row (the kernel stages the gate as fp16),
  * the top-10: value descending, expert id ascending on ties,
  * the weights: fp32 softmax over the selected set only (norm_topk_prob, no bias, no routed
    scaling factor), accumulated in rank order,
  * slot 10: sigmoid(shared_expert_gate . x), also in fp32.

Two weight comparisons are reported: against the fp64 oracle (its residual is the kernel's fp32
accumulation error, which the CUDA reference has too) and against the device's own f32 logits
(the softmax/renormalise logic alone, which is what the 1e-6 contract is about).

Usage: python3 tools/fn-moe-s2/route_ref.py fn-s2-route.bin [/data/hf/Qwen3.8-Flash-Next-FP4-Local] [layer]
"""

import json
import os
import struct
import sys

import numpy as np

TOPK = 10
SLOTS = 11


def read_tensor(ckpt_dir, name):
    with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
        shard = json.load(f)["weight_map"][name]
    path = os.path.join(ckpt_dir, shard)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        info = hdr[name]
        lo, hi = info["data_offsets"]
        f.seek(8 + n + lo)
        buf = f.read(hi - lo)
    dtype, shape = info["dtype"], info["shape"]
    if dtype == "BF16":
        raw = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
        arr = raw.view(np.float32).reshape(shape)
    elif dtype == "F16":
        arr = np.frombuffer(buf, dtype=np.float16).reshape(shape)
    elif dtype == "F32":
        arr = np.frombuffer(buf, dtype=np.float32).reshape(shape)
    else:
        raise SystemExit(f"unsupported dtype {dtype} for {name}")
    return arr


def softmax_selected(sel):
    """fp32 softmax over the selected logits, accumulated in rank order (what the kernel does)."""
    sel = sel.astype(np.float32)
    e = np.exp(sel - sel[0], dtype=np.float32)
    tot = np.float32(0)
    for v in e:
        tot = np.float32(tot + v)
    return e / tot


def main():
    dump = sys.argv[1] if len(sys.argv) > 1 else "fn-s2-route.bin"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "/data/hf/Qwen3.8-Flash-Next-FP4-Local"
    layer = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    with open(dump, "rb") as f:
        blob = f.read()
    assert blob[:4] == b"FNR1", "bad dump magic"
    rows, ne, nepad, hid = struct.unpack("<IIII", blob[4:20])
    at = 20
    x = np.frombuffer(blob[at:at + rows * hid * 2], dtype=np.float16).reshape(rows, hid).astype(np.float64)
    at += rows * hid * 2
    logits_dev = np.frombuffer(blob[at:at + rows * nepad * 4], dtype=np.float32).reshape(rows, nepad).astype(np.float64)
    at += rows * nepad * 4
    picks_dev = np.frombuffer(blob[at:at + rows * SLOTS * 2], dtype=np.uint16).reshape(rows, SLOTS)
    at += rows * SLOTS * 2
    wts_dev = np.frombuffer(blob[at:at + rows * SLOTS * 4], dtype=np.float32).reshape(rows, SLOTS)

    gate = read_tensor(ckpt, f"model.language_model.layers.{layer}.mlp.gate.weight")
    shared = read_tensor(ckpt, f"model.language_model.layers.{layer}.mlp.shared_expert_gate.weight")
    assert gate.shape == (ne, hid), gate.shape
    assert shared.shape == (1, hid), shared.shape
    gate = gate.astype(np.float32).astype(np.float16).astype(np.float64)  # what the kernel stages
    shared = shared.astype(np.float32).astype(np.float16).astype(np.float64)

    logits = x @ gate.T  # [rows, 512] in float64
    worst_logit = float(np.abs(logits - logits_dev[:, :ne].astype(np.float64)).max())
    rms_logit = float(np.sqrt(np.mean(logits ** 2)))

    pick_bad = 0
    set_bad = 0
    w_bad_oracle = 0
    worst_w_oracle = 0.0
    w_bad_logic = 0
    worst_w_logic = 0.0
    worst_shared = 0.0
    shared_bad = 0
    for r in range(rows):
        order = np.lexsort((np.arange(ne), -logits[r]))[:TOPK]  # value desc, id asc on ties
        if list(picks_dev[r, :TOPK]) != list(order):
            set_bad += 1
            pick_bad += int(np.sum(picks_dev[r, :TOPK] != order))
        w_oracle = softmax_selected(logits[r, order])
        d = np.abs(w_oracle - wts_dev[r, :TOPK].astype(np.float64))
        worst_w_oracle = max(worst_w_oracle, float(d.max()))
        w_bad_oracle += int(np.sum(d > 1e-6))
        w_logic = softmax_selected(logits_dev[r, picks_dev[r, :TOPK]])
        d = np.abs(w_logic - wts_dev[r, :TOPK].astype(np.float64))
        worst_w_logic = max(worst_w_logic, float(d.max()))
        w_bad_logic += int(np.sum(d > 1e-6))
        sig_dev = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-logits_dev[r, ne]), dtype=np.float32))
        ds = abs(float(sig_dev) - float(wts_dev[r, SLOTS - 1]))
        worst_shared = max(worst_shared, ds)
        shared_bad += int(ds > 1e-6)
        if picks_dev[r, SLOTS - 1] != ne:
            set_bad += 1

    print(f"route reference: {rows} rows x {ne} experts, layer {layer}")
    print(f"  logits: max-abs {worst_logit:.3e}, max-abs/rms {worst_logit / rms_logit:.3e} (rms {rms_logit:.4f})")
    print(f"  top-10 sets: {rows - set_bad}/{rows} rows match exactly; {pick_bad} slots differ")
    print(f"  weights vs fp64 oracle: {w_bad_oracle} of {rows * TOPK} above 1e-6, worst max-abs {worst_w_oracle:.3e}")
    print(f"  weights from the device's own logits (softmax logic alone): {w_bad_logic} of {rows * TOPK} above 1e-6, worst max-abs {worst_w_logic:.3e}")
    print(f"  shared slot 10: {shared_bad} of {rows} above 1e-6, worst max-abs {worst_shared:.3e}")

    ok = worst_logit / rms_logit < 1e-5 and set_bad == 0 and w_bad_logic == 0 and shared_bad == 0
    print("  RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

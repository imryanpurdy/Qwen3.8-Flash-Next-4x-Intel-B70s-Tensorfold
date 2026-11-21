#!/usr/bin/env python3
"""Real prompt activations for the Flash-Next MoE stage-1 harness (FNA1 container).

The checkpoint stores the routed experts in NVFP4 but keeps the token embedding and each
layer's hyper-connection norm in bf16/f32, so the activations this writes are the prompt's own
token embeddings pushed through the layer's own pre-MoE norm weight:

    x_L[t] = rmsnorm_bf16(embed[t]) * hc_norm_L[0:hidden]

rounded to bf16 (as the model does) and then widened exactly to fp16, which is what the decode
kernel consumes (bf16's 8-bit mantissa fits fp16's 10 bits, and post-norm magnitudes sit well
inside fp16's range). The 4-stream hyper-connection mix that produces the real MoE input needs
the layer forward, which is stage S2; this file is the S1 stand-in and says so in the receipt.

Container: "FNA1", u32 layer count, then per layer u32 layer, u32 rows, u32 dim, rows*dim f16 LE.
Standard library only (the rig has no numpy).
"""

import argparse
import json
import mmap
import os
import struct
import sys

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1, "U32": 4, "I32": 4, "F8_E4M3": 1}


class Checkpoint:
    def __init__(self, root):
        self.root = root
        idx = json.load(open(os.path.join(root, "model.safetensors.index.json")))
        self.weight_map = idx["weight_map"]
        self.shards = {}
        self.headers = {}

    def _shard(self, name):
        path = os.path.join(self.root, self.weight_map[name])  # weight_map already carries "tensors/"
        if path not in self.shards:
            fd = os.open(path, os.O_RDONLY)
            size = os.fstat(fd).st_size
            mm = mmap.mmap(fd, size, prot=mmap.PROT_READ)
            os.close(fd)
            n = struct.unpack("<Q", mm[0:8])[0]
            self.headers[path] = (json.loads(mm[8:8 + n]), 8 + n)
            self.shards[path] = mm
        return path

    def tensor(self, name):
        path = self._shard(name)
        hdr, base = self.headers[path]
        e = hdr[name]
        a, b = e["data_offsets"]
        return self.shards[path][base + a:base + b], e["dtype"], e["shape"]


def bf16_round(x):
    """float64 -> the nearest bf16 value, as float64 (ties to even)."""
    if x == 0.0 or x != x:
        return x
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u))[0]


def to_f16_bits(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/hf/Qwen3.8-Flash-Next-FP4-Local")
    ap.add_argument("--ids", default="tools/zig/prompts/prose.ids")
    ap.add_argument("--layers", default="0,24,47")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--out", default="fn-s1-acts.bin")
    a = ap.parse_args()

    ck = Checkpoint(a.ckpt)
    cfg = json.load(open(os.path.join(a.ckpt, "config.json")))
    tc = cfg.get("text_config", cfg)
    hidden = int(tc["hidden_size"])
    eps = float(tc.get("rms_norm_eps", 1e-6))
    layers = [int(s) for s in a.layers.split(",") if s != ""]

    raw = open(a.ids, "rb").read()
    text = raw.decode("ascii").strip()
    ids = [int(s) for s in text.split(",") if s.strip() != ""]
    if len(ids) < a.rows:
        sys.exit("prompt has %d tokens, need %d" % (len(ids), a.rows))
    ids = ids[:a.rows]
    print("prompt: %s, first %d ids: %s" % (a.ids, a.rows, ids[:8]))

    emb, edt, eshape = ck.tensor("model.language_model.embed_tokens.weight")
    assert edt == "BF16" and eshape[1] == hidden, (edt, eshape)
    # embeddings as float64 (bf16 -> exactly representable)
    emb_rows = []
    for tok in ids:
        off = tok * hidden * 2
        bits = struct.unpack("<%dH" % hidden, emb[off:off + hidden * 2])
        emb_rows.append([struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in bits])

    out = bytearray()
    out += b"FNA1" + struct.pack("<I", len(layers))
    for L in layers:
        nw, ndt, nshape = ck.tensor("model.language_model.layers.%d.mlp_hyper_connection.hc_norm.weight" % L)
        assert ndt == "F32", ndt
        norm = struct.unpack("<%df" % (len(nw) // 4), nw)
        w = norm[:hidden]  # stream 0 of the 4-stream hyper-connection norm
        print("layer %d: hc_norm %s, using stream 0 of %d" % (L, nshape, len(norm) // hidden))
        out += struct.pack("<III", L, len(emb_rows), hidden)
        for e in emb_rows:
            ms = sum(v * v for v in e) / hidden
            scale = 1.0 / (ms + eps) ** 0.5
            for v, wv in zip(e, w):
                x = bf16_round(bf16_round(v * scale) * wv)
                out += struct.pack("<H", to_f16_bits(x))
    with open(a.out, "wb") as f:
        f.write(out)
    print("wrote %s: %d layers x %d rows x %d dims, %d bytes" % (a.out, len(layers), a.rows, hidden, len(out)))


if __name__ == "__main__":
    main()

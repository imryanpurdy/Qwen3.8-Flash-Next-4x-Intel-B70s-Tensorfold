#!/usr/bin/env python3
"""Debug the S2 route dump against the checkpoint gate."""
import json, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_ref import read_tensor

dump = sys.argv[1]
ckpt = sys.argv[2] if len(sys.argv) > 2 else "/data/hf/Qwen3.8-Flash-Next-FP4-Local"
blob = open(dump, "rb").read()
rows, ne, nepad, hid = struct.unpack("<IIII", blob[4:20])
at = 20
x = np.frombuffer(blob[at:at+rows*hid*2], dtype=np.float16).reshape(rows, hid).astype(np.float64)
at += rows*hid*2
lg = np.frombuffer(blob[at:at+rows*nepad*4], dtype=np.float32).reshape(rows, nepad).astype(np.float64)
at += rows*nepad*4
pk = np.frombuffer(blob[at:at+rows*11*2], dtype=np.uint16).reshape(rows, 11)
at += rows*11*2
wt = np.frombuffer(blob[at:at+rows*11*4], dtype=np.float32).reshape(rows, 11)

gate = read_tensor(ckpt, "model.language_model.layers.0.mlp.gate.weight")
gate16 = gate.astype(np.float32).astype(np.float16).astype(np.float64)
ref = x @ gate16.T
dev = lg[:, :ne]
print("x rms", np.sqrt((x**2).mean()), "x[0,:8]", x[0, :8])
print("ref rms", np.sqrt((ref**2).mean()), "dev rms", np.sqrt((dev**2).mean()))
print("ref[0,:8]", ref[0, :8])
print("dev[0,:8]", dev[0, :8])
print("corr", np.corrcoef(ref.ravel(), dev.ravel())[0, 1])
print("dev[0] top5 idx", np.argsort(-dev[0])[:5], dev[0][np.argsort(-dev[0])[:5]])
print("ref[0] top5 idx", np.argsort(-ref[0])[:5], ref[0][np.argsort(-ref[0])[:5]])
print("dev[0,512]", lg[0, 512], "shared ref", float(read_tensor(ckpt, "model.language_model.layers.0.mlp.shared_expert_gate.weight").astype(np.float32).astype(np.float16).astype(np.float64)[0] @ x[0]))
print("dev[0,513:]", lg[0, 513:520])
# does dev equal a partial-k dot?
for frac in (0.25, 0.5):
    n = int(hid*frac)
    print(f"partial k={n}", np.abs(dev[0,:8] - x[0,:n] @ gate16[:8,:n].T).max())
# is dev a dot with a transposed/strided read?
print("dev[0,:4] vs ref of gate cols?", np.abs(dev[0,:4] - (gate16[:, :4].T @ x[0])).max())

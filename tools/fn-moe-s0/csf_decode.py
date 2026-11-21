#!/usr/bin/env python3
"""S0 reference: CSF scale decode (vLLM PR #64312 `_decode_csf` contract) + NVFP4 accounting.

Reads the NVFP4 checkpoint's safetensors headers directly (no torch), decodes
`weight_scale.nvfp4_csf_fixed` + `weight_scale.nvfp4_csf_exceptions` into the plain
E4M3 block-scale plane `[rows, cols]`, and dumps a fixture the Zig decoder/packer is
checked against byte-for-byte.

Usage:
  csf_decode.py --checkpoint DIR --out fixture.bin --manifest manifest.json [--codes-out full.bin]
  csf_decode.py --checkpoint DIR --account account.json
"""
import argparse
import hashlib
import json
import mmap
import os
import struct
import sys

LAYERS = (0, 47)
EXPERTS = (0, 1, 2)
MATRICES = ("gate_proj", "up_proj", "down_proj")
MATRIX_ID = {name: i for i, name in enumerate(MATRICES)}


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), n + 8


class Shards:
    """Lazy mmap of the 21 safetensors shards, keyed by tensor name."""

    def __init__(self, root):
        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json")) as fh:
            self.weight_map = json.load(fh)["weight_map"]
        self.headers = {}
        self.files = {}
        self.bases = {}

    def _shard(self, name):
        rel = self.weight_map[name]
        if rel not in self.files:
            path = os.path.join(self.root, rel)
            header, base = read_header(path)
            fh = open(path, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self.files[rel] = (fh, mm)
            self.headers[rel] = header
            self.bases[rel] = base
        return rel

    def tensor(self, name):
        rel = self._shard(name)
        meta = self.headers[rel][name]
        start, end = meta["data_offsets"]
        mm = self.files[rel][1]
        return meta["dtype"], list(meta["shape"]), mm[self.bases[rel] + start : self.bases[rel] + end]

    def bytes_of(self, name):
        meta = self.headers[self._shard(name)][name]
        start, end = meta["data_offsets"]
        return meta["dtype"], list(meta["shape"]), end - start


def decode_csf(fixed, exceptions, rows, cols):
    """Lossless CSF decode: per-16-row slab, one base byte per row then that row's
    cols/2 nibble bytes, low nibble first; `base + code` in E4M3 byte space; then the
    sorted u24-position/u8-value exception records overwrite absolute bytes."""
    stride = 16 + 8 * cols
    if len(fixed) != (rows // 16) * stride:
        raise ValueError(f"fixed {len(fixed)} != {(rows // 16) * stride}")
    out = bytearray(rows * cols)
    for slab in range(rows // 16):
        off = slab * stride
        bases = fixed[off : off + 16]
        for r in range(16):
            base = bases[r]
            row = slab * 16 + r
            dst = row * cols
            src = off + 16 + r * (cols // 2)
            for c in range(cols // 2):
                b = fixed[src + c]
                out[dst + 2 * c] = base + (b & 0x0F)
                out[dst + 2 * c + 1] = base + (b >> 4)
    positions = []
    for i in range(0, len(exceptions), 4):
        e = struct.unpack_from("<I", exceptions, i)[0]
        pos = e & 0xFFFFFF
        if pos >= rows * cols:
            raise ValueError(f"exception position {pos} out of range")
        out[pos] = (e >> 24) & 0xFF
        positions.append(pos)
    if positions != sorted(set(positions)):
        raise ValueError("exception positions not strictly sorted")
    return bytes(out), positions


def bases_of(fixed, rows, cols):
    stride = 16 + 8 * cols
    out = []
    for slab in range(rows // 16):
        out.extend(fixed[slab * stride : slab * stride + 16])
    return out


def matrix_name(layer, expert, matrix):
    return f"model.language_model.layers.{layer}.mlp.experts.{expert}.{matrix}"


def write_fixture(path, records, with_codes):
    with open(path, "wb") as fh:
        fh.write(b"FNS0R1\x00\x00")
        fh.write(struct.pack("<I", len(records)))
        for rec in records:
            codes = rec["codes"] if with_codes else b""
            fh.write(struct.pack("<IIBIIIII", rec["layer"], rec["expert"], MATRIX_ID[rec["matrix"]],
                                 rec["rows"], rec["cols"], len(rec["fixed"]), len(rec["exceptions"]) // 4,
                                 len(codes)))
            fh.write(rec["fixed"])
            fh.write(rec["exceptions"])
            fh.write(codes)
            fh.write(rec["decoded"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/data/hf/Qwen3.8-Flash-Next-FP4-Local")
    ap.add_argument("--out")
    ap.add_argument("--manifest")
    ap.add_argument("--codes-out", help="fixture with the real FP4 code bytes as well")
    ap.add_argument("--account", help="write the 48-layer VRAM accounting here")
    args = ap.parse_args()
    shards = Shards(args.checkpoint)

    if args.account:
        account(shards, args.account)
        return

    records, manifest = [], []
    for layer in LAYERS:
        for expert in EXPERTS:
            for matrix in MATRICES:
                base = matrix_name(layer, expert, matrix)
                _, wshape, weight = shards.tensor(base + ".weight")
                _, fshape, fixed = shards.tensor(base + ".weight_scale.nvfp4_csf_fixed")
                _, eshape, exceptions = shards.tensor(base + ".weight_scale.nvfp4_csf_exceptions")
                rows, half_k = wshape
                k = half_k * 2
                cols = k // 16
                decoded, positions = decode_csf(fixed, exceptions, rows, cols)
                bases = bases_of(fixed, rows, cols)
                span = 0
                for r in range(rows):
                    row = decoded[r * cols : (r + 1) * cols]
                    span = max(span, max(row) - min(row))
                exc_ok = all(decoded[p] == ((struct.unpack_from("<I", exceptions, 4 * i)[0] >> 24) & 0xFF)
                             for i, p in enumerate(positions))
                records.append({"layer": layer, "expert": expert, "matrix": matrix,
                                "rows": rows, "cols": cols, "fixed": fixed,
                                "exceptions": exceptions, "codes": weight, "decoded": decoded})
                manifest.append({
                    "tensor": base, "layer": layer, "expert": expert, "matrix": matrix,
                    "rows": rows, "cols": cols, "k": k,
                    "fixed_bytes": len(fixed), "fixed_shape": fshape,
                    "exceptions": len(exceptions) // 4, "exception_shape": eshape,
                    "codes_bytes": len(weight), "weight_shape": wshape,
                    "decoded_bytes": len(decoded),
                    "decoded_sha256": hashlib.sha256(decoded).hexdigest(),
                    "max_base": max(bases), "min_base": min(bases),
                    "max_row_span": span,
                    "exceptions_applied": len(positions),
                    "exception_values_match": exc_ok,
                })
    write_fixture(args.out, records, False)
    if args.codes_out:
        write_fixture(args.codes_out, records, True)
    with open(args.manifest, "w") as fh:
        json.dump({"checkpoint": args.checkpoint, "matrices": manifest}, fh, indent=1)
    worst = max(m["max_row_span"] for m in manifest)
    print(f"{len(records)} matrices, max base {max(m['max_base'] for m in manifest)}, "
          f"max row span {worst}, exceptions all match: {all(m['exception_values_match'] for m in manifest)}")
    print(f"fixture {args.out} {os.path.getsize(args.out)} B")


def account(shards, out_path):
    """Per-layer and per-card (TP4 column-parallel) bytes from every header, all 48 layers."""
    layers = sorted({int(n.split(".")[3]) for n in shards.weight_map
                     if n.startswith("model.language_model.layers.") and ".mlp.experts.0." in n})
    per_layer = []
    card_slices = {c: 0 for c in range(4)}
    card_exceptions = {c: 0 for c in range(4)}
    full_total = 0
    experts_seen = 0
    for layer in layers:
        layer_full = 0
        layer_card = 0
        for expert in range(512):
            experts_seen += 1
            for matrix in MATRICES:
                base = matrix_name(layer, expert, matrix)
                _, wshape, wbytes = shards.bytes_of(base + ".weight")
                _, fshape, fbytes = shards.bytes_of(base + ".weight_scale.nvfp4_csf_fixed")
                _, eshape, ebytes = shards.bytes_of(base + ".weight_scale.nvfp4_csf_exceptions")
                _, _, s2 = shards.bytes_of(base + ".weight_scale_2")
                layer_full += wbytes + fbytes + ebytes + s2
                rows = wshape[0]
                stride = 16 + 8 * (wshape[1] * 2 // 16)
                # exact per-card byte split
                for c in range(4):
                    r0, r1 = (160 * c, 160 * c + 160) if matrix != "down_proj" else (640 * c, 640 * c + 640)
                    n = r1 - r0
                    card_slices[c] += n * (wshape[1]) + (n // 16) * stride + s2
                # exceptions per card: read the records and count rows in each slice
                _, _, exc = shards.tensor(base + ".weight_scale.nvfp4_csf_exceptions")
                for c in range(4):
                    r0, r1 = (160 * c, 160 * c + 160) if matrix != "down_proj" else (640 * c, 640 * c + 640)
                    cols = wshape[1] * 2 // 16
                    cnt = 0
                    for i in range(0, len(exc), 4):
                        pos = struct.unpack_from("<I", exc, i)[0] & 0xFFFFFF
                        if r0 <= pos // cols < r1:
                            cnt += 1
                    card_exceptions[c] += cnt * 4
        full_total += layer_full
        per_layer.append({"layer": layer, "full_bytes": layer_full})
        layer_card = 0
    for c in range(4):
        card_slices[c] += card_exceptions[c]
    gib = 1 << 30
    result = {
        "layers": len(layers), "experts_per_layer": 512, "expert_instances": experts_seen,
        "full_bytes_all_layers": full_total,
        "full_gib": full_total / gib,
        "per_card_bytes": card_slices,
        "per_card_gib": {str(c): card_slices[c] / gib for c in range(4)},
        "per_card_exception_bytes": card_exceptions,
        "per_expert_full_bytes": full_total // (len(layers) * 512),
        "per_layer": per_layer,
    }
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: result[k] for k in ("layers", "expert_instances", "full_gib",
                                            "per_card_gib", "per_card_exception_bytes",
                                            "per_expert_full_bytes")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Per-case cosine between two embedding captures of capture.py (reference.json + embeddings.f32 each).

  python3 -I compare_embeddings.py --a <dir of the FP32 reference> --b <dir of another capture>

Prints one line per case id present in both (cosine of the two unit vectors), then the minimum and mean overall
and per kind (text, image, mixed, by the case id's first letter). Used to measure how far the official model
code itself moves when it runs in bfloat16 (the model scripts' default) instead of float32.
"""
import argparse
import json
import os
import sys

import numpy as np


def load(d):
    ref = json.load(open(os.path.join(d, "reference.json")))
    emb = ref["embeddings"]
    mat = np.fromfile(os.path.join(d, emb["file"]), dtype="<f4").reshape(emb["rows"], emb["dim"])
    return {cid: mat[i].astype(np.float64) for i, cid in enumerate(emb["order"])}, ref["meta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    args = ap.parse_args()
    a, ma = load(args.a)
    b, mb = load(args.b)
    print(f"a: dtype {ma.get('dtype')}  b: dtype {mb.get('dtype')}")
    kinds = {"t": "text", "i": "image", "m": "mixed"}
    rows = []
    for cid in a:
        if cid not in b:
            continue
        x, y = a[cid], b[cid]
        c = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
        rows.append((cid, c))
        print(f"{cid:24s} cosine {c:.6f}")
    if not rows:
        print("no common cases")
        return 1
    cs = np.array([c for _, c in rows])
    print(f"all  : {len(rows)} cases, min {cs.min():.6f} mean {cs.mean():.6f}")
    for k, name in kinds.items():
        sel = np.array([c for cid, c in rows if cid.startswith(k)])
        if sel.size:
            print(f"{name:5s}: {sel.size} cases, min {sel.min():.6f} mean {sel.mean():.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

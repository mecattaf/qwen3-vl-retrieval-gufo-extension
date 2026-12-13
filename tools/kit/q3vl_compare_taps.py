#!/usr/bin/env python3
"""Compare the engine's taps (golden test --taps DIR) with the FP32 reference taps (capture.py --taps-dir),
tap by tap in forward order, to find where a divergence starts. Needs numpy (the reference venv has it).

  python3 -I tools/kit/q3vl_compare_taps.py --engine <golden taps dir> --reference <capture taps dir>/embedding \
      --summary tests/fixtures/reference/embedding/taps_summary.json [--case t01_cat] [--case i02_shapes_448x320]

Engine taps: <engine>/<case>/<name>.f32 with <name>.shape ("rows cols"). Reference taps: <reference>/<case>/<name>.f32,
shapes from taps_summary.json. The engine's text.final is the last row only; it is compared with the reference's last
row. For every tap: cosine over all values, the worst per-row cosine, max abs difference and relative L2 error. The
first tap whose cosine drops below --threshold is reported as the first divergence. Exit 0 always (a diagnostic).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ORDER = (["vision.patch_embed", "vision.embedding"]
         + [f"vision.block.{n}" for n in range(27)]
         + [f"vision.deep.{k}" for k in range(3)]
         + ["vision.output", "text.embedding"]
         + [name for n in range(36) for name in (f"text.block.{n}", f"text.block.{n}.post_deepstack")]
         + ["text.final"])


def rank(name):
    try:
        return ORDER.index(name)
    except ValueError:
        return len(ORDER)


def tap_path(base, case, name):
    """<base>/<case>/<name>.f32; a rerank pair id has a slash (q1_text_text/d1): the reference tool writes the
    directory with the slash replaced by an underscore, the golden test keeps the slash. Both are tried."""
    for directory in (case, case.replace("/", "_")):
        path = base / directory / f"{name}.f32"
        if path.exists():
            return path
    return base / case / f"{name}.f32"


def load_engine(path):
    rows_cols = Path(str(path)[:-4] + ".shape").read_text().split()
    data = np.fromfile(path, dtype="<f4")
    return data.reshape(int(rows_cols[0]), int(rows_cols[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--summary", required=True, type=Path)
    ap.add_argument("--case", action="append")
    ap.add_argument("--threshold", type=float, default=0.999)
    args = ap.parse_args()
    summary = json.loads(args.summary.read_text())["cases"]
    cases = args.case or sorted(summary)
    for case in cases:
        print(f"== {case}")
        if case not in summary:
            print("   no reference taps for this case")
            continue
        first = None
        for name in sorted(summary[case], key=rank):
            ref_path = tap_path(args.reference, case, name)
            eng_path = tap_path(args.engine, case, name)
            if not ref_path.exists() or not eng_path.exists():
                print(f"   {name:32s} missing ({'reference' if not ref_path.exists() else 'engine'})")
                continue
            shape = summary[case][name]["shape"]
            ref = np.fromfile(ref_path, dtype="<f4").reshape(-1, shape[-1]).astype(np.float64)
            eng = load_engine(eng_path).astype(np.float64)
            if name == "text.final" and eng.shape[0] == 1:
                ref = ref[-1:]
            if ref.shape != eng.shape:
                print(f"   {name:32s} shape engine {eng.shape} reference {ref.shape}")
                continue
            dot = (ref * eng).sum(axis=1)
            norms = np.linalg.norm(ref, axis=1) * np.linalg.norm(eng, axis=1)
            row_cos = np.where(norms > 0, dot / np.maximum(norms, 1e-300), 0.0)
            cos = float((ref * eng).sum() / max(np.linalg.norm(ref) * np.linalg.norm(eng), 1e-300))
            rel = float(np.linalg.norm(eng - ref) / max(np.linalg.norm(ref), 1e-300))
            worst = int(np.argmin(row_cos))
            flag = ""
            if cos < args.threshold and first is None:
                first = name
                flag = "  <== first divergence"
            print(f"   {name:32s} cos {cos:.6f}  worst row {worst:5d} cos {row_cos[worst]:.6f}  "
                  f"max|d| {np.abs(eng - ref).max():.4g}  rel {rel:.3e}{flag}")
        print(f"   first tap below {args.threshold}: {first or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

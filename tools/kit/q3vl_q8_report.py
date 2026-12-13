#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reads the output of the Q8_0 steps of qwen3-vl-retrieval 0.2.0 and applies the gates of docs/QUALITY.md.

Run off the device lane (python3 -I). The golden test binaries print their planned gate (the filed one); this
tool decides with the gates written in docs/QUALITY.md before any result existed:

  emb-golden   --log golden.log [--ref DIR] [--q8round DIR] [--out report.json]
      per-case cosine against the FP32 reference, grouped text / image / mixed;
      G-emb        text min >= 0.999, inputs with images min >= 0.998, mean of all >= 0.9995
      G-emb-q8r    text min >= 0.998, inputs with images min >= 0.997, mean >= 0.999
      With --q8round (a capture.py --q8-text-linears output) and --ref (the FP32 reference): the cosine of
      the Q8-rounded official code against the FP32 reference per case, beside the device value (the part of
      the gap that is the rounding itself).
  rr-golden    --log golden.log [--ref DIR] [--q8round DIR] [--out report.json]
      per-pair score against the FP32 reference;
      G-rr         abs(score - reference) <= 0.02 on every pair, same order where the reference gap >= 0.05
      G-rr-q8r     <= 0.04, same order rule
      With --q8round: the device score against the Q8-rounded reference score as well.
  rr-diag      --ref DIR --q8round DIR
      the Q8-rounded official code against the FP32 reference, per pair (no device).
  memory       --q8 golden.log --bf16 golden.log [--q8-gpu gpu.txt --bf16-gpu gpu.txt]
      resident bytes, load seconds, tokens/s and peak GTT, Q8_0 beside BF16.

Exit 0 when the report was written (the verdict is in the text), 2 on unreadable input.
"""
import argparse
import json
import os
import re
import sys

GATES_EMB = {"G-emb": (0.999, 0.998, 0.9995), "G-emb-q8r": (0.998, 0.997, 0.999)}
GATES_RR = {"G-rr": 0.02, "G-rr-q8r": 0.04}
ORDER_GAP = 0.05

EMB_LINE = re.compile(r"^(\S+)\s+tier (\S+) (\S+)\s+tokens\s+(\d+) cosine ([0-9.]+)")
RR_LINE = re.compile(r"^(\S+)\s+tier (\S+) (\S+)\s+tokens\s+(\d+) device ([0-9.]+) reference ([0-9.]+) diff ([0-9.]+)")


def kind_of(case_id):
    return {"t": "text", "i": "image", "m": "mixed"}.get(case_id[0], "other")


def parse_emb(path):
    rows = {}
    for line in open(path, errors="replace"):
        m = EMB_LINE.match(line)
        if m:
            rows[m.group(1)] = {"tokens": int(m.group(4)), "cosine": float(m.group(5))}
    return rows


def parse_rr(path):
    rows = {}
    for line in open(path, errors="replace"):
        m = RR_LINE.match(line)
        if m:
            rows[m.group(1)] = {"tokens": int(m.group(4)), "device": float(m.group(5)),
                                "reference": float(m.group(6)), "diff": float(m.group(7))}
    return rows


def load_emb_dir(d):
    import numpy as np
    ref = json.load(open(os.path.join(d, "reference.json")))["embeddings"]
    mat = np.fromfile(os.path.join(d, ref["file"]), dtype="<f4").reshape(ref["rows"], ref["dim"])
    return {cid: mat[i].astype("float64") for i, cid in enumerate(ref["order"])}


def load_rr_dir(d):
    cases = json.load(open(os.path.join(d, "reference.json")))["cases"]
    return {c["id"]: c["score"] for c in cases}


def order_wrong(pairs):
    """pairs: id -> (device, reference). Documents of one query (id before '/') whose reference scores differ
    by at least ORDER_GAP must keep their order."""
    by_query = {}
    for cid, (dev, ref) in pairs.items():
        by_query.setdefault(cid.split("/")[0], []).append((cid, dev, ref))
    checked = wrong = 0
    bad = []
    for docs in by_query.values():
        for i in range(len(docs)):
            for j in range(i + 1, len(docs)):
                a, b = docs[i], docs[j]
                if abs(a[2] - b[2]) >= ORDER_GAP:
                    checked += 1
                    if (a[1] - b[1]) * (a[2] - b[2]) <= 0:
                        wrong += 1
                        bad.append([a[0], b[0]])
    return checked, wrong, bad


def stats(values):
    return {"n": len(values), "min": min(values) if values else None,
            "mean": sum(values) / len(values) if values else None}


def emb_golden(args):
    rows = parse_emb(args.log)
    if not rows:
        print("no per-case lines in", args.log)
        return 2
    report = {"cases": len(rows), "per_case": {k: dict(v) for k, v in rows.items()}}
    if args.ref and args.q8round:
        import numpy as np
        a, b = load_emb_dir(args.ref), load_emb_dir(args.q8round)
        for cid, row in report["per_case"].items():
            if cid in a and cid in b:
                row["q8round_vs_fp32"] = float(a[cid] @ b[cid] / (np.linalg.norm(a[cid]) * np.linalg.norm(b[cid])))
    allv = [r["cosine"] for r in rows.values()]
    text = [r["cosine"] for c, r in rows.items() if kind_of(c) == "text"]
    img = [r["cosine"] for c, r in rows.items() if kind_of(c) != "text"]
    report["all"], report["text"], report["with_images"] = stats(allv), stats(text), stats(img)
    complete = len(rows) == 24
    report["complete_24"] = complete
    for name, (tmin, imin, mean) in GATES_EMB.items():
        report[name] = bool(complete and text and img and min(text) >= tmin and min(img) >= imin
                            and sum(allv) / len(allv) >= mean)
    report["verdict"] = ("G-emb as filed: PASS (Q8 may be the default)" if report["G-emb"] else
                         "G-emb-q8r only: Q8 is opt-in (kQ8Default=false)" if report["G-emb-q8r"] else
                         "FAILS G-emb-q8r: the -q8 id is not released (kQ8Offered=false)")
    print(f"cases {len(rows)} (complete {complete}); all min {min(allv):.6f} mean {sum(allv) / len(allv):.6f}; "
          f"text min {min(text):.6f}; with images min {min(img):.6f}")
    for cid, row in report["per_case"].items():
        extra = f"  q8round_vs_fp32 {row['q8round_vs_fp32']:.6f}" if "q8round_vs_fp32" in row else ""
        print(f"  {cid:24s} cosine {row['cosine']:.6f}{extra}")
    print("G-emb", report["G-emb"], "| G-emb-q8r", report["G-emb-q8r"], "|", report["verdict"])
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
    return 0


def rr_golden(args):
    rows = parse_rr(args.log)
    if not rows:
        print("no per-pair lines in", args.log)
        return 2
    report = {"pairs": len(rows), "per_pair": {k: dict(v) for k, v in rows.items()}}
    q8 = load_rr_dir(args.q8round) if args.q8round else {}
    for cid, row in report["per_pair"].items():
        if cid in q8:
            row["q8round"] = q8[cid]
            row["device_vs_q8round"] = abs(row["device"] - q8[cid])
            row["q8round_vs_fp32"] = abs(q8[cid] - row["reference"])
    diffs = [r["diff"] for r in rows.values()]
    checked, wrong, bad = order_wrong({c: (r["device"], r["reference"]) for c, r in rows.items()})
    report.update({"max_diff": max(diffs), "mean_diff": sum(diffs) / len(diffs), "order_checked": checked,
                   "order_wrong": wrong, "order_wrong_pairs": bad, "complete_16": len(rows) == 16})
    for name, tol in GATES_RR.items():
        report[name] = bool(len(rows) == 16 and max(diffs) <= tol and wrong == 0)
    report["verdict"] = ("G-rr as filed: PASS (Q8 may be the default)" if report["G-rr"] else
                         "G-rr-q8r only: Q8 is opt-in (kQ8Default=false)" if report["G-rr-q8r"] else
                         "FAILS G-rr-q8r: the -q8 id is not released (kQ8Offered=false)")
    print(f"pairs {len(rows)}; max diff {max(diffs):.6f} mean {sum(diffs) / len(diffs):.6f}; "
          f"order {wrong} wrong of {checked}")
    for cid, row in report["per_pair"].items():
        extra = (f"  q8round {row['q8round']:.6f} device-vs-q8round {row['device_vs_q8round']:.6f} "
                 f"q8round-vs-fp32 {row['q8round_vs_fp32']:.6f}") if "q8round" in row else ""
        print(f"  {cid:20s} device {row['device']:.6f} reference {row['reference']:.6f} diff {row['diff']:.6f}{extra}")
    print("G-rr", report["G-rr"], "| G-rr-q8r", report["G-rr-q8r"], "|", report["verdict"])
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
    return 0


def rr_diag(args):
    ref, q8 = load_rr_dir(args.ref), load_rr_dir(args.q8round)
    diffs = []
    for cid in ref:
        if cid in q8:
            diffs.append(abs(ref[cid] - q8[cid]))
            print(f"  {cid:20s} fp32 {ref[cid]:.6f} q8round {q8[cid]:.6f} diff {diffs[-1]:.6f}")
    if not diffs:
        print("no common pairs")
        return 2
    checked, wrong, _ = order_wrong({c: (q8[c], ref[c]) for c in ref if c in q8})
    print(f"q8round vs fp32: {len(diffs)} pairs, max {max(diffs):.6f} mean {sum(diffs) / len(diffs):.6f}; "
          f"order {wrong} wrong of {checked}")
    return 0


def golden_figures(path):
    text = open(path, errors="replace").read()
    out = {}
    m = re.search(r"^RESULT (\{.*\})$", text, re.M)
    if m:
        out.update(json.loads(m.group(1)))
    m = re.search(r"peak gtt_used=(\d+) bytes", text)
    if m:
        out["peak_gtt_bytes"] = int(m.group(1))
    m = re.search(r"peak RSS\s+(\d+) kB", text)
    if m:
        out["peak_rss_kb"] = int(m.group(1))
    return out


def memory(args):
    q8, bf = golden_figures(args.q8), golden_figures(args.bf16)
    keys = ["weights", "resident_bytes", "load_s", "ms_per_case", "ms_per_pair", "tokens_per_s", "peak_gtt_bytes",
            "peak_rss_kb"]
    print(f"{'':16s} {'q8_0':>18s} {'bf16':>18s}")
    for k in keys:
        if k in q8 or k in bf:
            print(f"{k:16s} {str(q8.get(k, '-')):>18s} {str(bf.get(k, '-')):>18s}")
    if "resident_bytes" in q8 and "resident_bytes" in bf:
        print(f"resident ratio q8/bf16 {q8['resident_bytes'] / bf['resident_bytes']:.3f}")
    if "tokens_per_s" in q8 and "tokens_per_s" in bf:
        print(f"speed ratio q8/bf16 {q8['tokens_per_s'] / bf['tokens_per_s']:.3f}")
    if "load_s" in q8 and "load_s" in bf:
        print(f"load ratio q8/bf16 {q8['load_s'] / bf['load_s']:.2f} (Q8_0 includes the quantization)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("emb-golden", "rr-golden"):
        p = sub.add_parser(name)
        p.add_argument("--log", required=True)
        p.add_argument("--ref")
        p.add_argument("--q8round")
        p.add_argument("--out")
    p = sub.add_parser("rr-diag")
    p.add_argument("--ref", required=True)
    p.add_argument("--q8round", required=True)
    p = sub.add_parser("memory")
    p.add_argument("--q8", required=True)
    p.add_argument("--bf16", required=True)
    args = ap.parse_args()
    try:
        return {"emb-golden": emb_golden, "rr-golden": rr_golden, "rr-diag": rr_diag, "memory": memory}[args.cmd](args)
    except (OSError, KeyError, ValueError) as problem:
        print("cannot read input:", problem)
        return 2


if __name__ == "__main__":
    sys.exit(main())

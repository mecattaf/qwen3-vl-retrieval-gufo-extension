#!/usr/bin/env python3
"""POST /v1/embeddings to a running `gufo serve embedding` (qwen3-vl-embedding)
and compare the vectors with the FP32 reference (standard library only).

Gated requests (cosine with the reference row of the same case >= --min):
  text        case t01_cat           one string input
  image       case i01_grad_224x224  one image part as a data URL
  image+text  case m01_grad_text     image part then text part, one input
Reported, not gated:
  prompt_name the t01_cat text with "prompt_name": "default" (the checkpoint's
              only prompt, equal to the default instruction): cosine with the
              plain text request, expected ~1
  dimensions  the t01_cat text with "dimensions": 256 (the host's Matryoshka
              truncation): length 256 and unit norm
  batch       t01_cat and t03_markets in one request: each against its row

Writes --out (JSON) and exits 0 when every gated request passes.
"""
import argparse
import base64
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def post(url, body, timeout):
    data = json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
            status = response.status
    except urllib.error.HTTPError as error:
        payload = {"error_body": error.read().decode(errors="replace")}
        status = error.code
    return status, payload, (time.monotonic() - start) * 1000.0


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--min", type=float, default=0.999)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    reference = json.loads((args.fixtures / "reference/embedding/reference.json").read_text())
    order = reference["embeddings"]["order"]
    dim = reference["embeddings"]["dim"]
    raw = (args.fixtures / "reference/embedding/embeddings.f32").read_bytes()
    rows = {cid: struct.unpack_from(f"<{dim}f", raw, i * dim * 4) for i, cid in enumerate(order)}
    cases = {c["id"]: c for c in json.loads((args.fixtures / "cases/embedding_cases.json").read_text())["cases"]}

    def content(case_id):
        parts = []
        for part in cases[case_id]["parts"]:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            else:
                data = base64.b64encode((args.fixtures / "cases" / part["file"]).read_bytes()).decode()
                parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
        return {"content": parts}

    endpoint = args.url.rstrip("/") + "/v1/embeddings"
    results = []
    ok = True

    def run(name, body, expect, gated):
        nonlocal ok
        status, payload, ms = post(endpoint, body, args.timeout)
        entry = {"name": name, "http": status, "ms": round(ms, 1), "gated": gated}
        if status != 200 or "data" not in payload:
            entry["error"] = payload
            entry["pass"] = False
        else:
            vectors = [item["embedding"] for item in payload["data"]]
            entry["usage"] = payload.get("usage")
            entry["dims"] = [len(v) for v in vectors]
            entry["norms"] = [round(math.sqrt(sum(x * x for x in v)), 7) for v in vectors]
            entry["vectors"] = vectors
            entry.update(expect(vectors))
        if gated and not entry.get("pass", False):
            ok = False
        shown = {k: v for k, v in entry.items() if k != "vectors"}
        print(json.dumps(shown), flush=True)
        results.append(entry)
        return entry

    def against(*case_ids):
        def check(vectors):
            cosines = [cosine(v, rows[c]) for v, c in zip(vectors, case_ids)]
            return {"cases": list(case_ids), "cosines": [round(c, 6) for c in cosines],
                    "pass": len(vectors) == len(case_ids) and all(c >= args.min for c in cosines)}
        return check

    text = cases["t01_cat"]["parts"][0]["text"]
    plain = run("text", {"model": args.model, "input": text}, against("t01_cat"), True)
    run("image", {"model": args.model, "input": [content("i01_grad_224x224")]}, against("i01_grad_224x224"), True)
    run("image+text", {"model": args.model, "input": [content("m01_grad_text")]}, against("m01_grad_text"), True)

    def same_as_plain(vectors):
        if "vectors" not in plain:
            return {"pass": False}
        c = cosine(vectors[0], plain["vectors"][0])
        return {"cosine_vs_plain": round(c, 7), "pass": c >= 0.99999}
    run("prompt_name", {"model": args.model, "input": text, "prompt_name": "default"}, same_as_plain, False)

    def truncated(vectors):
        v = vectors[0]
        norm = math.sqrt(sum(x * x for x in v))
        c = cosine(v, rows["t01_cat"][:256])
        return {"cosine_vs_reference_prefix": round(c, 6), "pass": len(v) == 256 and abs(norm - 1) < 1e-4}
    run("dimensions", {"model": args.model, "input": text, "dimensions": 256}, truncated, False)
    second = cases["t03_markets"]["parts"][0]["text"]
    run("batch", {"model": args.model, "input": [text, second]}, against("t01_cat", "t03_markets"), False)

    for entry in results:
        entry.pop("vectors", None)
    args.out.write_text(json.dumps({"pass": ok, "min": args.min, "requests": results}, indent=1))
    print("serve_check:", "passed" if ok else "FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

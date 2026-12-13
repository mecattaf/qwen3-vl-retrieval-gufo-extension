#!/usr/bin/env python3
"""POST /v1/rerank to a running `gufo serve rerank` (qwen3-vl-reranker) and
compare the scores and the order with the FP32 reference (standard library
only).

Requests:
  text    query q1_text_text (text) against its four text documents, gated
  image   query q2_text_image (text) against its first document, an image
          sent as a data URL, gated
  images  the same query against all four image documents, reported only
          (scores, order and the reference's)

A gated request passes when every score is within --tolerance (0.02) of the
reference and the documents whose reference scores differ by at least --gap
(0.05) come out in the reference order.

Writes --out (JSON) and exits 0 when every gated request passes.
"""
import argparse
import base64
import json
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--gap", type=float, default=0.05)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    reference = json.loads((args.fixtures / "reference/rerank/reference.json").read_text())
    ref_score = {c["id"]: c["score"] for c in reference["cases"]}
    queries = {q["id"]: q for q in json.loads((args.fixtures / "cases/rerank_cases.json").read_text())["queries"]}

    def part(p):
        if p["type"] == "text":
            return {"type": "text", "text": p["text"]}
        data = base64.b64encode((args.fixtures / "cases" / p["file"]).read_bytes()).decode()
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}

    def content(parts):
        return {"content": [part(p) for p in parts]}

    endpoint = args.url.rstrip("/") + "/v1/rerank"
    results = []
    ok = True

    def run(name, query_id, doc_ids, gated):
        nonlocal ok
        query = queries[query_id]
        docs = {d["id"]: d for d in query["documents"]}
        body = {"model": args.model, "query": content(query["query"]["parts"]),
                "documents": [content(docs[d]["parts"]) for d in doc_ids]}
        if query.get("instruction"):
            body["instruction"] = query["instruction"]
        status, payload, ms = post(endpoint, body, args.timeout)
        entry = {"name": name, "query": query_id, "documents": doc_ids, "http": status,
                 "ms": round(ms, 1), "gated": gated}
        if status != 200 or "results" not in payload:
            entry["error"] = payload
            entry["pass"] = False
        else:
            device = {r["index"]: r["relevance_score"] for r in payload["results"]}
            expected = [ref_score[f"{query_id}/{d}"] for d in doc_ids]
            entry["usage"] = payload.get("usage")
            entry["device"] = [device.get(i) for i in range(len(doc_ids))]
            entry["reference"] = expected
            entry["order_device"] = [doc_ids[r["index"]] for r in payload["results"]]
            entry["order_reference"] = [doc_ids[i] for i in sorted(range(len(doc_ids)), key=lambda i: -expected[i])]
            diffs = [abs(a - b) for a, b in zip(entry["device"], expected) if a is not None]
            entry["max_diff"] = round(max(diffs), 6) if diffs else None
            wrong = []
            for a in range(len(doc_ids)):
                for b in range(a + 1, len(doc_ids)):
                    gap = expected[a] - expected[b]
                    if abs(gap) >= args.gap and device.get(a) is not None and device.get(b) is not None:
                        if (gap > 0) != (device[a] > device[b]):
                            wrong.append([doc_ids[a], doc_ids[b]])
            entry["order_wrong"] = wrong
            entry["pass"] = (len(diffs) == len(doc_ids) and max(diffs) <= args.tolerance and not wrong)
        if gated and not entry["pass"]:
            ok = False
        print(json.dumps(entry), flush=True)
        results.append(entry)

    run("text", "q1_text_text", ["d1", "d2", "d3", "d4"], True)
    run("image", "q2_text_image", ["d1"], True)
    run("images", "q2_text_image", ["d1", "d2", "d3", "d4"], False)

    args.out.write_text(json.dumps({"pass": ok, "tolerance": args.tolerance, "requests": results}, indent=1))
    print("rerank_check:", "passed" if ok else "FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

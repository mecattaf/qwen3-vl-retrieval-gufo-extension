# The qwen3-vl-reranker provider (branch `rerank`)

Labels: **written**, **compiled** (built with the Gufo v0.41.0 SDK, API 0.3.76, gfx1151), **cpu-tested**
(a CPU test passes; no GPU involved), **measured** (run on gfx1151 on 2026-12-13; `EVIDENCE.md` names the kit
output directories), **not run**.

## What the branch adds to `main`

Only new files and manifest entries; the engine, the front ends and the embedding provider are `main`'s.

| Area | Files | State |
|---|---|---|
| Yes/no head: rows 9693 and 2152 of `lm_head.weight` (BF16 to float32) read on the host, `w = row_true - row_false`, `score = sigmoid(w . h)` | `src/rerank/head.*` | cpu-tested on synthetic checkpoints (`rerank_head`: hand-computed score, missing or wrong `1_LogitScore/config.json`, missing or malformed `lm_head.weight`) and on the real checkpoint's two rows |
| Rerank runner | `src/rerank/runner.*` | cpu-tested with a stub encoder (`rerank_runner`); with the checkpoint's tokenizer files the token ids and image grids of all 16 reference pairs equal the reference's |
| Provider (probe, resolver, factory, `--qwen3-vl-max-image-tokens`, registration) | `src/rerank/provider.*`, `cmake/rerank.cmake` | compiled (HIP library and the SDK install route) |
| Golden test (gate G-rr) | `tests/rerank_golden_hip_test.cpp` | measured: G-rr passes (16 pairs, max score difference 0.011601, mean 0.002409, 0 of 18 ordered pairs wrong) |
| Kit payloads | `tools/kit/q3vl-gpu-rr-golden.sh`, `tools/kit/q3vl-gpu-rr-serve.sh`, `tools/kit/q3vl_rerank_check.py` | written and syntax-checked; the check script was exercised against a stub server returning the reference scores; not run on the device |
| Manifest | `extension.json` (provider `qwen3-vl-reranker`, model `qwen3-vl-reranker-8b`, targets, tests), `models.lock.json` | compiled |

## Behaviour

- `gufo serve rerank --model <dir>` serves `qwen3-vl-reranker` (model ids `qwen3-vl-reranker-8b`,
  `Qwen3-VL-Reranker-8B`) for a Qwen3-VL-Reranker-8B directory: the 8B `config.json`, `1_LogitScore/config.json`
  and `lm_head.weight` in the safetensors index.
- One forward per document. The prompt is the checkpoint script's: system line, `<Instruct>: {instruction}`,
  `<Query>:{query parts}`, `<Document>:{document parts}`, assistant turn; an empty query or document is `NULL`.
  The request's `instruction` replaces the default (`Given a search query, retrieve relevant candidates that
  answer the query.`); an empty one selects the default.
- Score: `sigmoid(w . h)` with `h` the engine's final-norm hidden state of the last token, in float32 (the dot
  product is summed in double), between 0 and 1. The engine never uploads `lm_head` (1.24 GB).
- Images in the query and in documents, as `main`'s front end reads them (data URLs or URLs the host's bounded
  reader fetches; alpha over white; pixel bounds 4096 to 1280 x 1024). `--qwen3-vl-max-image-tokens N` (4 to
  1280) lowers the bound for the served process; a request has no image knob. In a pair the query's images come
  first in the sequence, then the document's. At most 32 images per input.
- Limits and statuses: 8192 tokens per pair. Without `truncate` a longer pair is `kInputTooLong` with the
  document's `failed_index`; with it the script's cut keeps every special token and the last 5 ids (up to 8197
  ids). A query that alone leaves no room for a document is `kInvalidInput` with `truncate` and `kInputTooLong`
  (index 0) without it. Audio and video parts are `kUnsupportedInput` naming the kind, decided before anything
  is read. An unreadable image is `kInvalidInput` naming the query or the document. Text-only documents are
  checked before the first forward; a document with images is read just before its own forward, so an image
  refusal in document k comes after documents before k ran. `kCancelled` is checked between documents and inside
  a forward; `kDeviceLost` is sticky; an engine out-of-memory is `kFailed` and leaves the service usable.
- One forward at a time per process. No shared query prefix and no batching in 0.1.0.

## Hardware steps for the reranker (plan section 5, step 6), run on 2026-12-13 (results in `EVIDENCE.md`; the tapped smoke was not needed)

The staging directories, build trees, weights locations and launch commands are in `RECIPES.md` (the stage of this
branch is the one named `qwen3-vl-retrieval-rerank`).

1. `env WAIT=3600 GOLDEN_ARGS="--smoke --taps taps" bash $K/gpu_job.sh q3vl-gpu-rr-golden $K/payloads/q3vl-gpu-rr-golden.sh 1800 24`
   (q1_text_text/d1 and q3_image_text/d1, the pairs with reference taps; compare with
   `tools/kit/q3vl_compare_taps.py --case q1_text_text/d1 ...`).
2. `env WAIT=3600 bash $K/gpu_job.sh q3vl-gpu-rr-golden $K/payloads/q3vl-gpu-rr-golden.sh 900 24`
   (gate G-rr: every pair within 0.02 of the reference, the reference order wherever its gap is at least 0.05).
3. `env WAIT=3600 bash $K/gpu_job.sh q3vl-gpu-rr-serve $K/payloads/q3vl-gpu-rr-serve.sh 1500 24`
   (SDK-route install, `gufo serve rerank`, `POST /v1/rerank` with a text query and four text documents and with a
   text query and an image document as a data URL, scores and order printed against the reference).

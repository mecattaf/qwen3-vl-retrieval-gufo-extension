# Quality: gates, CPU results and device evidence

Labels: **cpu-tested** (a CPU test passes, no GPU involved), **measured** (run on the device, with numbers),
**not yet measured**. Nothing on the device has been measured so far.

## Reference

The reference is the official model class run in FP32 on the CPU (`tools/reference/capture.py`, transformers
4.57.1 = the checkpoints' own `transformers_version`, torch 2.9.1 CPU), with inputs built the way the model
repositories' `scripts/qwen3_vl_embedding.py` and `qwen3_vl_reranker.py` build them. It covers fixed cases that
are in this repository:

- `tests/fixtures/cases/embedding_cases.json`: 24 cases (12 text, 8 image, 4 image then text; default and custom
  instructions; one text of 1905 tokens; Chinese, Japanese and mixed-language text).
- `tests/fixtures/cases/rerank_cases.json`: 4 queries x 4 documents = 16 pairs (text/text, text/image,
  image/text, mixed).
- `tests/fixtures/cases/images/`: 8 generated PNGs. **Tier A** images are already a multiple of 32 pixels inside
  the pixel bounds, so neither side resizes them; **tier B** images (500x375, 1000x667, 50x40) need the resizer.
  A rerank pair has the tier of its query.
- `tests/fixtures/reference/{embedding,rerank}/`: `reference.json` (token ids, grids, mRoPE positions, pixel
  hashes, scores), `embeddings.f32` (24 x 4096 little-endian float32), `taps_summary.json` (summary of the layer
  taps kept for two cases per model), `capture.log`.

Reference sanity (cpu-measured at capture): every embedding has unit norm to 1.2e-7; 17 topic comparisons, 0
violations; every rerank score is in (0, 1) and in each query the lowest relevant score is above the highest
irrelevant one.

## Gates

| Gate | Where | Rule | Status |
|---|---|---|---|
| G-tok | CPU, `qwen3_vl_retrieval.reference` and the text tests | token ids of every case equal the reference `input_ids` exactly; mRoPE positions equal the reference's `get_rope_index`; image grids equal | cpu-tested, passes |
| G-pix | CPU, `qwen3_vl_retrieval.reference` and the image tests | tier A: the patch tensor has the reference sha256 (bit equal) and its first row equals the reference's; tier B: ids and grids only (the patch hash is reported) | cpu-tested, passes |
| G-emb | GPU, `qwen3_vl_retrieval.embedding_golden` | cosine(device, FP32 reference) over the 24 cases: minimum >= 0.999 and mean >= 0.9995 | not yet measured |
| G-rr | GPU, `qwen3_vl_retrieval.rerank_golden` (branch `rerank`) | abs(score_device - score_reference) <= 0.02 on every pair; the same document order for each query wherever the reference gap is >= 0.05 | not yet measured |
| Serve | GPU, kit payloads `q3vl-gpu-emb-serve.sh` (and `-rr-serve.sh`) | through `gufo serve`: text, image and image+text embeddings each with cosine >= 0.999 against the reference; reranking a text query with four text documents and with an image document within the G-rr rule | not yet measured |

Thresholds are those of the reviewed `qwen3_embedding` 0.1.0 extension and of the author's Qwen3-Embedding-8B
golden test. A cosine under 0.995 is a bug, not noise. If a gate has to be relaxed the result is reported with the
measured numbers and the gate used. BF16 activations against an FP32 reference may cost a little on long or
image-heavy inputs; that is the expected reason for a narrow miss.

## What is cpu-tested and its result

`ctest -L cpu -LE 'gpu|hip|npu' -R '^qwen3_vl_retrieval\.'` on the build host, GPU hidden, with the checkpoints'
tokenizer files available (10 of 10 pass). Without them the two text tests skip (exit 77), and `embedding_runner` and
`reference` run only the checks that need no tokenizer:

| Test | Checks | Result |
|---|---|---|
| `config` | `config.json` of both 8B checkpoints accepted; a 2B-shaped config and other families refused | pass |
| `probe` | embedding and reranker directories recognised by the right provider only | pass |
| `weights` | 749 / 750 tensor names, shapes and BF16 dtype of the real checkpoints | pass |
| `engine_tables` | vision and text rotary tables, patch-to-token order, weight-name map covers every tensor | pass |
| `text_tokenizer`, `text_prompt` | ids and positions of 40+ prompts (Unicode, CJK, emoji, long text, zero to two images, both templates, instruction punctuation rule) equal Hugging Face's; truncation | pass |
| `resize`, `patch` | smart-resize equals transformers' on 1000 random sizes; resized RGB bit-equal to Pillow on every fixture; patch tensor bit-equal to the processor's | pass |
| `embedding_runner` | part handling, limits, status mapping, instruction and image-budget rules, L2 normalisation, with a stub in place of the engine | pass |
| `reference` | G-tok and G-pix for the 24 embedding cases and 16 rerank pairs: 64 case checks, 0 failures; all 8 tier B patch hashes equal Pillow's as well | pass |

On the `rerank` branch also `rerank_head` (hand-computed score, wrong or missing head configuration rejected, the
real checkpoint's two `lm_head` rows) and `rerank_runner` (order, instruction choice, truncation, status mapping;
all 16 reference pairs through the runner have the reference's ids, grids and token counts), 12 of 12 with the
reference test.

The HIP library, the golden tests and the engine smoke test compile for gfx1151 and the module compiles through
the SDK install route; none of that has executed on a device.

## Device evidence (all rows: not yet measured)

| Evidence | Embedding | Reranker |
|---|---|---|
| Loads on gfx1151, resident bytes | not yet measured | not yet measured |
| Load time from the network weights mount | not yet measured | not yet measured |
| Parity gate (G-emb / G-rr), minimum and mean | not yet measured | not yet measured |
| Parity per tier (A, B) and per kind (text, image, image+text) | not yet measured | not yet measured |
| Taps of the two reference cases (first tap below 0.999) | not yet measured | not yet measured |
| One real request through `gufo serve` (text, image, image+text; text and image documents) | not yet measured | not yet measured |
| Peak GPU memory (GTT) while serving | not yet measured | not yet measured |
| Server peak RSS | not yet measured | not yet measured |
| Milliseconds per input at 30 to 1900 tokens, tokens per second | not yet measured | not yet measured |
| Image encoding time at 224x224 and 640x480 | not yet measured | not yet measured |
| Install by URL from the tagged commit into an empty store | not yet measured | not yet measured |

The device run records its numbers in this table (and says whether the CPU lane of the machine was busy during
a speed measurement).

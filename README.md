# qwen3-vl-retrieval-gufo-extension

A [Gufo](https://github.com/gufo-org/gufo) extension (`qwen3_vl_retrieval`) that serves the Qwen3-VL retrieval
models from the official BF16 safetensors on the GPU (HIP, gfx1151, for example AMD Strix Halo). Text and image
inputs, one forward pass per input, no CPU provider.

| Model | Served as | Command | Endpoint | Output |
|---|---|---|---|---|
| [Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) | `qwen3-vl-embedding-8b` | `gufo serve embedding` | `POST /v1/embeddings` | 4096-wide, L2-normalised vector: the last token's hidden state after the final norm |
| [Qwen3-VL-Reranker-8B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B) | `qwen3-vl-reranker-8b` | `gufo serve rerank` | `POST /v1/rerank` | one relevance score in (0, 1) per document: sigmoid of the yes/no logit difference |

This branch (`rerank`) is `main` plus the reranker provider (`docs/RERANK.md`). `main` carries the embedding
provider alone and is fileable without the reranker; the reranker joins it once it has been measured on the
device (see `docs/STATUS.md`).

**Status: measured on gfx1151 (2026-12-13).** Both models load (15.17 GiB of BF16 weights) and serve through
`gufo serve`. Against an FP32 reference captured with the official model code: the reranker's scores are within
0.0116 of the reference on 16 pairs, in the reference order; the embedding's text inputs reach cosine 0.99979 or more
and its image inputs 0.99862 or more (mean 0.99956 over 24 cases), closer to the FP32 reference than the official
model code in BF16. `docs/QUALITY.md` has the gates (the minimum for image inputs is 0.998, with the reason) and
every number, `docs/EVIDENCE.md` the runs behind them, `docs/STATUS.md` the state of each component.

## Weights

The weights are not part of this repository. Install them with Gufo's model installer, which pins the revision in
`models.lock.json` (Apache-2.0, not gated, about 16.3 GB):

```
gufo model install qwen3-vl-embedding-8b
```

or download `Qwen/Qwen3-VL-Embedding-8B` yourself (revision `2c4565515e0f265c6511776e7193b22c0968ddc7`) and pass
the directory to `--model`.

## Build and install

```
gufo extension install https://github.com/mecattaf/qwen3-vl-retrieval-gufo-extension
```

builds the module with your Gufo's own SDK (HIP, hipBLAS and hipBLASLt from the host ROCm installation are
required; configure stops with a message if one is missing). Gufo API 0.3.76 or newer.

## Serve

```
gufo serve embedding --model <Qwen3-VL-Embedding-8B directory> --served-model-name qwen3-vl-embedding-8b --host 127.0.0.1 --port 8000
```

A text input:

```
curl -s http://127.0.0.1:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-vl-embedding-8b", "input": "A cat is sleeping on the warm windowsill."}'
```

An image (a data URL here) with text:

```
curl -s http://127.0.0.1:8000/v1/embeddings -H 'Content-Type: application/json' -d '{
  "model": "qwen3-vl-embedding-8b",
  "input": [{"content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<base64 of the PNG>"}},
    {"type": "text", "text": "A house under a blue sky."}]}]}'
```

Options (`--qwen3-vl-instruction`, `--qwen3-vl-max-image-tokens`) and the request fields that work are in
`docs/qwen3-vl-retrieval.md`. The reranker (`gufo model install qwen3-vl-reranker-8b` fetches its weights, about
17.5 GB):

```
gufo serve rerank --model <Qwen3-VL-Reranker-8B directory> --served-model-name qwen3-vl-reranker-8b --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/v1/rerank -H 'Content-Type: application/json' -d '{
  "model": "qwen3-vl-reranker-8b",
  "query": "How do I bake sourdough bread at home?",
  "documents": ["Mix flour, water, salt and starter, let it rise overnight, then bake in a hot pot.",
                "The Roman Republic gave way to the Empire after the civil wars."]}'
```

## Limits

- GPU only (HIP, gfx1151). There is no CPU provider; without a supported GPU the provider does not register.
- 8B checkpoints only; the 2B checkpoints are refused with a clear message at probe time.
- 8192 tokens per input. Text and image parts; audio and video parts are refused.
- Images: at most 32 per input; sides are resized to multiples of 32 within 4096 to 1800 x 1024 pixels (reranker:
  1280 x 1024), alpha is composited over white.
- One forward at a time per process, no batching; the instruction of the embedding is a server option, not a
  request field (the host's request type has none at API 0.3.76).
- The result is BF16 activations (FP32 residual stream in the vision tower) with FP32 accumulation, compared against an
  FP32 reference by the gates in `docs/QUALITY.md`; the measured results are in `docs/EVIDENCE.md`.

## Layout

`src/engine` the Qwen3-VL forward on HIP; `src/text` tokenizer, prompts, truncation, mRoPE positions;
`src/image` decode, resize and patch layout; `src/embedding` runner and provider; `tests/` CPU tests and the
device golden test; `tests/fixtures/cases` the fixed inputs and `tests/fixtures/reference` the FP32 reference
outputs; `tools/reference` the tools that produced them, `tools/kit` the device check scripts. `docs/ENGINE.md` describes the engine.

## Gufo compatibility

Built and measured against Gufo v0.41.0 (`06aea4c`, API 0.3.76); `api_version` is `>= 0.3.76`. Four headers are
under `gufo/ext/experimental/` or `gufo/ext/families/` (no API promise); no promised equivalent exists in Gufo 0.41.0.

| Header | Used for | Files |
|---|---|---|
| `gufo/ext/experimental/weight_upload.hpp` | staging weights to the device | `src/engine/kernels.hip` |
| `gufo/ext/experimental/state_memory.hpp` | device memory accounting | `src/engine/memory.cpp` |
| `gufo/ext/families/qwen/text/tokenizer.hpp` | the Qwen BPE tokenizer | `src/text/tokenizer.cpp` |
| `gufo/ext/families/qwen/control_tokens/control_tokens.hpp` | the Qwen control tokens | `src/text/tokenizer.cpp` |

## Credits and licence

MIT for this code (`LICENSE`); the model files are Apache-2.0. The forward pass is adapted from Gufo's own
Qwen3-VL text encoder (MIT); the prompt formats, image bounds and truncation follow the Qwen3-VL-Embedding and
Qwen3-VL-Reranker scripts (Apache-2.0); the image resize follows Pillow's algorithm and the position and
preprocessing rules follow Hugging Face transformers. Details: `THIRD_PARTY_NOTICES.md` and `UPSTREAM.md`.

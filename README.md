# qwen3-vl-retrieval-gufo-extension

A [Gufo](https://github.com/gufo-org/gufo) extension (`qwen3_vl_retrieval`) that serves the Qwen3-VL retrieval
models from the official BF16 safetensors (optionally with the text trunk quantized to Q8_0 at load, below) on the GPU (HIP, gfx1151, for example AMD Ryzen AI Max APUs). Text and image
inputs, one forward pass per input, no CPU provider.

**0.2.4** declares only the API floor (`>= 0.3.111`), so later Gufo revisions accept it. There is no code change. It includes Gufo experimental or family headers, which Gufo may change; if so, a later release fixes the build. It was built and benchmarked against Gufo v0.46.0: [embedding](docs/embedding/BENCHMARKS.md), [reranker](docs/reranker/BENCHMARKS.md).

**0.2.2** shares the host image byte budget and deadline across the whole request. Each input still has
a 32-image limit. When upgrading from 0.1.0, use `--qwen3-vl-weights bf16` to preserve the earlier reranker
weights and model ID. The reranker defaults to Q8_0 and the embedding model defaults to BF16.

| Model | Served as | Command | Endpoint | Output |
|---|---|---|---|---|
| [Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) | `qwen3-vl-embedding-8b` | `gufo serve embedding` | `POST /v1/embeddings` | 4096-wide, L2-normalised vector: the last token's hidden state after the final norm |
| [Qwen3-VL-Reranker-8B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B) | `qwen3-vl-reranker-8b` | `gufo serve rerank` | `POST /v1/rerank` | one relevance score in (0, 1) per document: sigmoid of the yes/no logit difference |

**Status of the BF16 weights (0.1.0), measured on gfx1151 (2026-12-13).** Both models load (15.17 GiB of BF16 weights) and serve through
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

## Q8_0 (0.2.0)

`--qwen3-vl-weights q8_0|bf16` (both `serve embedding` and `serve rerank`) selects the weights of the text trunk.

- **Official weights, quantized at load; no third-party file.** With `q8_0` the 252 text-trunk linear weights
  (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` of the 36 layers) are converted to GGUF
  Q8_0 blocks while loading the same official BF16 safetensors, one tensor at a time. The token embedding table, all
  norms, the whole vision tower with its FP32 residual stream, and the reranker head stay BF16.
- **Ids.** A Q8_0 run answers as `qwen3-vl-embedding-8b-q8` / `qwen3-vl-reranker-8b-q8`; `bf16` answers under the
  0.1.0 ids `qwen3-vl-embedding-8b` / `qwen3-vl-reranker-8b`.
- **Defaults (decided on the device by the rule in `docs/QUALITY.md`, no gate moved).** A model's Q8_0 form is the
  default only if it passed its filed parity gate; if it passed only the pre-declared relaxation it is opt-in.
  - **Embedding: BF16 by default, Q8_0 opt-in.** Q8_0 scored cosine min 0.998066, mean 0.999073 over the 24 reference
    cases (text min 0.999382): the filed gate's mean (0.9995) fails, the relaxation (mean >= 0.999, text min >= 0.998,
    images min >= 0.997) passes. BF16 scores min 0.998624, mean 0.999560. The gap is the Q8_0 rounding itself added to
    the BF16 error, case by case.
  - **Reranker: Q8_0 by default.** Q8_0 is within 0.019824 of the FP32 reference scores on all 16 pairs (limit 0.02;
    BF16: 0.011601), reference order kept. `--qwen3-vl-weights bf16` gives the 0.1.0 behaviour.
  Any other value is an error naming `q8_0` and `bf16`.
- **Slower than BF16; the gain is memory** (measured on gfx1151, same job): 9.78 GB of resident weights instead of
  16.29 GB, peak GTT about 10.6 to 10.9 GiB instead of 15.7 to 16.1 GiB; 610 instead of 967 tokens/s (embedding set) and
  700 instead of 976 tokens/s (reranker set); the load takes about 1 s longer (2.6 s of quantization on the host). See
  `docs/QUALITY.md` ("Q8_0 results").

```
gufo serve embedding --model <Qwen3-VL-Embedding-8B directory> --qwen3-vl-weights q8_0 --served-model-name qwen3-vl-embedding-8b-q8
```

## Build and install

```
gufo extension install https://github.com/mecattaf/qwen3-vl-retrieval-gufo-extension
```

builds the module with your Gufo's own SDK (HIP, hipBLAS and hipBLASLt from the host ROCm installation are
required; configure stops with a message if one is missing). It needs a Gufo with extension API 0.3.111 or later; 0.2.4 was built and benchmarked on v0.46.0.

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

Options (`--qwen3-vl-instruction`, `--qwen3-vl-max-image-tokens`, `--qwen3-vl-weights`) and the request fields that work are in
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
- All inputs in a request share Gufo’s image byte limit and read deadline.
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

The manifest declares API 0.3.111 or later; later 0.3 Gufo revisions accept it. The benchmarks
([embedding](docs/embedding/BENCHMARKS.md), [reranker](docs/reranker/BENCHMARKS.md)) were measured with 0.2.4 on Gufo v0.46.0. The device
results in `docs/QUALITY.md` and `docs/EVIDENCE.md` are from earlier versions on Gufo v0.41.0. Four headers are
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

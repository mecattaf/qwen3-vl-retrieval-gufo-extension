# Status of qwen3_vl_retrieval 0.1.0 (branch `main`)

Labels: **written** (code exists), **compiled** (built with the Gufo v0.41.0 SDK, API 0.3.76, gfx1151),
**cpu-tested** (a CPU test passes; no GPU involved), **measured** (run on the device, with numbers),
**not run**. Nothing on this page has run on the GPU yet.

## What `main` holds

| Area | Files | State |
|---|---|---|
| Manifest, build, registration | `extension.json`, `extension.cmake`, `cmake/*.cmake`, `src/extension.cpp` | compiled |
| Config check, probes, weight index | `src/config.*`, `src/probe.*`, `src/weights.*` | cpu-tested (`config`, `probe`, `weights`; the weight test also checked every tensor of both real checkpoints) |
| Engine: Qwen3-VL-8B forward on HIP (port of Gufo's `qwen_image_21` text encoder) | `src/engine/**`, `docs/ENGINE.md` | compiled; host tables cpu-tested (`engine_tables`); forward not run |
| Text front end: tokenizer, prompts, truncation, mRoPE positions | `src/text/**` | cpu-tested against Hugging Face (`text_tokenizer`, `text_prompt`) |
| Image front end: decode, alpha, smart resize, Pillow bicubic, patchify | `src/image/**` | cpu-tested, bit-equal to Pillow and the processor on the fixtures (`resize`, `patch`) |
| Embedding runner | `src/embedding/runner.*` | cpu-tested with a stub encoder (`embedding_runner`) |
| Embedding provider (probe, resolver, factory, options, registration) | `src/embedding/provider.*` | compiled (HIP library and the SDK install route) |
| Cases and FP32 reference (official model class, CPU) | `tests/fixtures/cases/**`, `tests/fixtures/reference/**`, `tools/reference/**` | captured on the CPU (24 embedding cases, 16 rerank pairs) |
| Engine smoke test | `tests/engine_smoke_hip_test.cpp` | compiled, not run |
| Embedding golden test (gate G-emb) | `tests/embedding_golden_hip_test.cpp` | compiled, not run |
| Kit payloads and tools | `tools/kit/q3vl-gpu-emb-golden.sh`, `tools/kit/q3vl-gpu-emb-serve.sh`, `tools/kit/q3vl_serve_check.py`, `tools/kit/q3vl_compare_taps.py` | written and syntax-checked; the serve check was exercised against a stub server returning the reference vectors and the tap comparison on synthetic taps; not run on the device |
| Reranker provider | branch `rerank` (later) | not on `main` |

## Behaviour of the embedding provider

- `gufo serve embedding --model <dir>` serves `qwen3-vl-embedding` for a Qwen3-VL-Embedding-8B directory (the
  probe needs the 8B `config.json`, `1_Pooling` with `lasttoken` and no `lm_head.weight`).
- Each input becomes one prompt
  `<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{parts}<|im_end|>\n<|im_start|>assistant\n<|endoftext|>`
  and one forward; the final-norm hidden state of the last token is L2-normalised (4096 values).
- Instruction: `--qwen3-vl-instruction` for the served process, else the checkpoint's
  `config_sentence_transformers.json` default (`Represent the user's input.`). The request body has no
  instruction field at API 0.3.76.
- `prompt_name`: Gufo v0.41.0 reads the checkpoint's `prompts` itself (it does not call the provider's
  resolver) and applies a named prompt by inserting its text as a separate first text part. The runner treats
  such a part (a text part equal to one of the checkpoint's prompts, followed by at least one more part) as the
  instruction of that input, so `"prompt_name": "default"` gives the same vector as no prompt. An input whose
  first part is literally that text and that has further parts is read the same way.
- `dimensions` (Matryoshka): handled by the host, which truncates the 4096-wide vector and renormalises it. The
  runner always returns the full width.
- Images: data URLs, or URLs the host's own bounded reader fetches (public HTTPS); PNG, JPEG, WebP. Alpha is
  composited over white; sides are resized to multiples of 32 within 4096 to 1800 x 1024 pixels (Pillow bicubic).
  `--qwen3-vl-max-image-tokens N` (4 to 1800) lowers the bound for the served process; a request
  `mm_processor_kwargs.max_soft_tokens` other than the host default 280 lowers it for that request (never raises
  it). At most 32 images per input.
- Limits and statuses: 8192 tokens per prompt (`truncate` keeps the head and the closing token, but never cuts an
  image: such an input is refused as too long); audio parts are `invalid_audio_input`, video parts
  `invalid_video_input` (not supported in 0.1.0); a refused image is `invalid_image_input`; an engine
  out-of-memory is a 500 that leaves the service usable; a HIP failure is `device_lost` (sticky).
- One forward at a time per process; requests queue (the wait is reported as `queue_ms`).

## CPU tests on `main`

`ctest -L cpu -LE 'gpu|hip|npu' -R '^qwen3_vl_retrieval\.'`: `config`, `probe`, `weights`, `engine_tables`,
`text_tokenizer`, `text_prompt`, `resize`, `patch`, `embedding_runner`. The text tests and the runner part of
`embedding_runner` need `QWEN3_VL_EMBEDDING_MODEL` (and `QWEN3_VL_RERANKER_MODEL` for the text tests) to name
directories with the checkpoints' tokenizer files; without them the text tests skip (77) and
`embedding_runner` runs its rule checks only.

## Hardware steps for the embedding (plan section 5), not run

| Step | Payload | need_GiB | max s | Pass rule |
|---|---|---|---|---|
| 2 smoke | `q3vl-gpu-emb-golden.sh` with `GOLDEN_ARGS="--smoke --taps taps"` | 24 | 1800 (the first load reads 16.3 GB over the network mount) | both cases run, cosine >= 0.999 (the gate on two cases) |
| 3 gate G-emb | `q3vl-gpu-emb-golden.sh` | 24 | 900 | min cosine >= 0.999 and mean >= 0.9995 over 24 cases |
| 4 serve | `q3vl-gpu-emb-serve.sh` | 24 | 1500 | install by the SDK route, `gufo serve embedding`, text, image and image+text requests each >= 0.999 against the reference |

On a miss, compare the smoke run's taps with the reference taps off the lane (numpy; the reference venv has it):
`python3 -I tools/kit/q3vl_compare_taps.py --engine <kit out>/taps --reference <reference taps>/embedding
--summary tests/fixtures/reference/embedding/taps_summary.json`. It prints every tap in forward order with its
cosine, worst row, max difference and relative error, and names the first tap below 0.999.

The golden test prints per case the cosine, the milliseconds, tokens per second and whether its token ids and
image grids equal the reference's, then the minimum and mean (overall, per tier, per kind), load seconds,
resident bytes and peak RSS, and a `RESULT {...}` JSON line.

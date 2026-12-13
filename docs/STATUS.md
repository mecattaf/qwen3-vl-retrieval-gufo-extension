# Status of qwen3_vl_retrieval 0.2.0 (branch `q8`: both providers, BF16 and Q8_0 text linears)

Labels: **written** (code exists), **compiled** (built with the Gufo v0.41.0 SDK, API 0.3.76, gfx1151),
**cpu-tested** (a CPU test passes; no GPU involved), **measured** (run on the device, with numbers),
**not run**. The device columns were measured on gfx1151 on 2026-12-13 (`docs/EVIDENCE.md` names the kit output
directory of every number).

## What this branch holds

Per component. `yes` means done and observed; `no` means not done; `n/a` does not apply. "Reference" is the FP32
reference captured with the official model code on the CPU. "Device" is what ran on gfx1151 (nothing runs on the
NPU or the CPU in the shipped extension).

| Component | Files | Written | Compiled | CPU-tested | Reference | Device |
|---|---|---|---|---|---|---|
| Manifest, build, registration | `extension.json`, `extension.cmake`, `cmake/*.cmake`, `src/extension.cpp` | yes | yes (host and HIP libraries, SDK install route) | n/a | n/a | measured: the SDK-route store loads and registers both providers (`gufo serve`) |
| Config check, probes, weight index | `src/config.*`, `src/probe.*`, `src/weights.*` | yes | yes | yes (`config`, `probe`, `weights`, incl. every tensor of both real checkpoints) | n/a | measured: both checkpoints probed and loaded |
| Engine: Qwen3-VL-8B forward on HIP (port of Gufo's `qwen_image_21` text encoder) | `src/engine/**`, `docs/ENGINE.md` | yes | yes | tables only (`engine_tables`) | taps of 2 cases per model captured (summary in `taps_summary.json`) | measured: loads (15.17 GiB resident), G-emb as filed and G-rr, see `docs/QUALITY.md` |
| Text front end: tokenizer, prompts, truncation, mRoPE positions | `src/text/**` | yes | yes | yes (`text_tokenizer`, `text_prompt`; `reference`: G-tok on 24 + 16 cases) | yes | measured through the golden tests (0 id differences) |
| Image front end: decode, alpha, smart resize, Pillow bicubic, patchify | `src/image/**` | yes | yes | yes (`resize`, `patch`; `reference`: G-pix bit-equal on 20 + 12 tier A cases, tier B hashes equal too) | yes | measured through the golden tests (0 grid differences) |
| Embedding runner | `src/embedding/runner.*` | yes | yes | yes, with a stub engine (`embedding_runner`) | n/a | measured (golden test runs the served runner) |
| Embedding provider (probe, resolver, factory, options, registration) | `src/embedding/provider.*` | yes | yes (HIP library, SDK install route) | no (CPU has no provider) | n/a | measured (`gufo serve embedding`, `POST /v1/embeddings`) |
| Cases and FP32 reference | `tests/fixtures/cases/**`, `tests/fixtures/reference/**`, `tools/reference/**` | yes | n/a | the Python tools ran on the CPU | embedding: 24 cases captured; rerank: 16 pairs captured | n/a |
| Reference test (G-tok, G-pix) | `tests/reference_test.cpp` | yes | yes | yes (`reference`) | uses the captured files | n/a |
| Engine smoke test | `tests/engine_smoke_hip_test.cpp` | yes | yes | no (device test) | n/a | not run (the golden smoke covers load, text, image and taps) |
| Embedding golden test (gate G-emb) | `tests/embedding_golden_hip_test.cpp` | yes | yes | no (device test) | uses the captured files | measured |
| Device check tools | `tools/kit/*.py` | yes | n/a | the serve check ran against a stub server returning the reference vectors, the tap comparison on synthetic taps | n/a | measured (used on the device) |
| Reranker yes/no head | `src/rerank/head.*` | yes | yes | yes (`rerank_head`: hand-computed score, wrong or missing configuration rejected, the real checkpoint's two `lm_head` rows) | n/a | measured: scores of 16 pairs within 0.011601 of the reference |
| Reranker runner | `src/rerank/runner.*` | yes | yes | yes, with a stub engine (`rerank_runner`; all 16 reference pairs have the reference's ids, grids and token counts) | uses the 16 captured pairs | measured (golden test runs the served runner; 0 id/grid differences) |
| Reranker provider, `--qwen3-vl-max-image-tokens` for `serve rerank` | `src/rerank/provider.*`, `cmake/rerank.cmake` | yes | yes (HIP library, SDK install route) | no (needs the device) | n/a | measured (`gufo serve rerank`, `POST /v1/rerank`) |
| Reranker golden test (gate G-rr) and serve payloads | `tests/rerank_golden_hip_test.cpp`, `tools/kit/q3vl_rerank_check.py` | yes | yes (payloads syntax-checked; the check script ran against a stub server) | no (device test) | uses the captured files | measured: G-rr passes; the serve check passes |

## What 0.2.0 adds (Q8_0 text-trunk linears): state of each piece

Labels as above. **Nothing of 0.2.0 has run on a device**: every Q8_0 device cell is `not run`, and the memory
figures are estimates (assumed). The BF16 behaviour of 0.1.0 is unchanged in code outside the Q8 branches and the
option, and its measured results (rows above) are the ones of the 0.1.0 build.

| Component | Files | Written | Compiled | CPU-tested | Device |
|---|---|---|---|---|---|
| Q8_0 quantizer, device kernels (copied from the reranker extension, namespace `qwen3_vl_retrieval_q8`) | `src/q8/**` | yes | yes (HIP library, test binaries link) | `q8_quantize` (against the numpy twin) | not run (`q8_ops_hip_test`) |
| Q8_0 staging of the 252 text linears, `Runtime::MatmulQ8`, scratch | `src/engine/**` | yes | yes | tensor list only (`weights`: 252, none under `model.visual.`) | not run |
| `--qwen3-vl-weights` for both providers, per-model `kQ8Offered` / `kQ8Default` (all `true`), `-q8` ids | `src/config.*`, `src/embedding/runner.*`, `src/rerank/runner.*`, `*/provider.cpp`, `extension.json`, `models.lock.json` | yes | yes | yes (`config`, `embedding_runner`, `rerank_runner`) | not run (`gufo serve` with the option) |
| `--weights q8_0\|bf16` on the golden and smoke tests | `tests/*_golden_hip_test.cpp`, `tests/engine_smoke_hip_test.cpp` | yes | yes | no (device tests) | not run |
| FP32 reference with Q8_0 rounding (diagnostic) | `tools/reference/capture.py --q8-text-linears`, `q8_round.py` | yes | n/a | the numpy rounding is tested through `q8_quantize` | embedding: cpu-measured; reranker: see "Diagnostic" below; no device run |
| Device payloads and report tool | `tools/kit/q3vl-q8-*.sh`, `tools/kit/q3vl_q8_report.py` | yes | n/a (`bash -n`; the report tool ran on the 0.1.0 logs) | n/a | not run |
| Gates and the default rule | `docs/QUALITY.md` | written before any result | n/a | n/a | not run |

Diagnostic (FP32 official code with Q8_0-rounded text linears, `q8round`, CPU only): **embedding: run, cpu-measured**
(24 cases: min 0.999005, mean 0.999505 against the FP32 reference; `tests/fixtures/reference/embedding-q8round/`).
Reranker: **run, cpu-measured** (16 pairs: max score difference 0.011729, mean 0.002820, order kept) (`tests/fixtures/reference/rerank-q8round/`). Diagnostics, not gates.

Not run: everything on a device (ops test, both goldens, both serves, the BF16 side-by-side, the by-URL smoke of the
0.2.0 tag); the memory, load and speed of Q8_0; the engine smoke test with `--weights q8_0`.

Device numbers, gates and what was not run: `docs/QUALITY.md` and `docs/EVIDENCE.md`.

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

## CPU tests

`ctest -L cpu -LE 'gpu|hip|npu' -R '^qwen3_vl_retrieval\.'`: `config`, `probe`, `weights`, `engine_tables`,
`text_tokenizer`, `text_prompt`, `resize`, `patch`, `embedding_runner`, `reference`. The text tests and the runner part of
`embedding_runner` need `QWEN3_VL_EMBEDDING_MODEL` (and `QWEN3_VL_RERANKER_MODEL` for the text tests) to name
directories with the checkpoints' tokenizer files; without them the text tests skip (77) and
`embedding_runner` runs its rule checks only.

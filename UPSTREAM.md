# Upstream and provenance

This is a new extension. No history comes from another repository. Code and
structure are adapted from the files below (file at revision); licences are in
`THIRD_PARTY_NOTICES.md`.

| Part | Donor | File at revision | Licence |
| --- | --- | --- | --- |
| HIP runtime, kernels, attention, dense layers, hipBLASLt GEMM, memory helpers, BF16 | gufo-org/gufo v0.41.0 | `src/models/qwen_image_21/hip/{runtime.hpp, kernels.hip, attention.hip, dense.hip, blas.hpp, blas.cpp, memory.hpp, memory.cpp, bf16.hpp}` at `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | MIT |
| Vision tower, prompt layout, DeepStack injection, multi-axis rotary table, 36 text layers | gufo-org/gufo v0.41.0 | `src/models/qwen_image_21/hip/pipeline.cpp` lines 82-291 at `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | MIT |
| Qwen3-VL geometry and tensor naming | gufo-org/gufo v0.41.0 | `src/models/qwen_image_21/weights.{hpp,cpp}`, `model.hpp` at `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | MIT |
| Second reading of the same tower | gufo-org/gufo v0.41.0 | `src/models/minimax_h3/vision_tower.hip`, `prompt_encoder.hip` at `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | MIT |
| Image part handling | gufo-org/gufo v0.41.0 | `src/models/embedding_gemma2/provider.cpp` lines 190-230 and `image_processor.cpp` at `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | MIT |
| Pillow-style resize structure | gufo-org/gufo v0.41.0 | `src/models/qwen_image_21/image.cpp` lines 29-175 at `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | MIT |
| Yes/no readout | gufo-org/gufo v0.41.0 | `src/models/qwen3_reranker/engine.cpp` at `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | MIT |
| Safetensors on the public surface, Qwen tokenizer family | twstagg/qwen3-embedding-gufo-extension | `src/engine.cpp`, `src/runner.cpp`, `src/probe.cpp` at `7cd4a733` | MIT |
| Manifest layout, CMake test helpers, probe and config tests | mecattaf/qwen3-embedding-8b-gufo-extension | `extension.json`, `extension.cmake`, `tests/config_test.cpp`, `tests/probe_test.cpp` on `main` | MIT |
| Configure-time ROCm target check, HIP link set | mecattaf/unlimited-svg-gufo-extension | `extension.cmake` at `8770ca921f5744f0486aec249f1b583ea9cb4efd` | MIT |

| Pillow-compatible bicubic resize, alpha over white | Pillow `Resample.c` / `Image.convert` | algorithm re-implemented in `src/image/preprocess.cpp`, compared bit for bit with Pillow 12.2 on the fixtures | HPND |
| `smart_resize`, patch order, mRoPE rule | huggingface/transformers 4.57.1 | `image_processing_qwen2_vl.py`, `modeling_qwen3_vl.py` (`get_rope_index`), re-implemented | Apache-2.0 |
| Reference capture tools | Qwen3-VL-Embedding / Qwen3-VL-Reranker scripts | `tools/reference/capture.py` builds inputs the way `scripts/qwen3_vl_embedding.py` and `qwen3_vl_reranker.py` do (own code, same recipe) | Apache-2.0 |

Specifications followed, not copied: the `scripts/qwen3_vl_embedding.py` and
`scripts/qwen3_vl_reranker.py` of the two Hugging Face repositories at the
revisions pinned in `extension.json` (Apache-2.0).

## Engine files (`src/engine/`)

Ported from gufo-org/gufo v0.41.0 at `06aea4c2a05a199eb053e10a14ec6ee4b858673f`
(MIT), `src/models/qwen_image_21/`. Line ranges, what was kept and what was
removed are in `docs/ENGINE.md`.

| Engine file | Donor file at `06aea4c2` |
| --- | --- |
| `src/engine/bf16.hpp` | `hip/bf16.hpp` |
| `src/engine/blas.hpp`, `src/engine/blas.cpp` | `hip/blas.hpp`, `hip/blas.cpp` |
| `src/engine/memory.hpp`, `src/engine/memory.cpp` | `hip/memory.hpp`, `hip/memory.cpp` (Linux part) |
| `src/engine/attention.hip` | `hip/attention.hip` (contiguous variant) |
| `src/engine/dense.hip` | `hip/dense.hip` (packed projection) |
| `src/engine/kernels.hip`, `src/engine/runtime.hpp` | `hip/kernels.hip`, `hip/runtime.hpp` (text encoder and vision operators) |
| `src/engine/weights.hpp`, `src/engine/weights.cpp` | `weights.hpp`, `weights.cpp` lines 19-53, 104-115, 137-173, 242-262, 266-353 |
| `src/engine/forward.hpp`, `src/engine/forward.cpp` | `hip/pipeline.cpp` lines 72-154 and 231-285 |
| `src/engine/tables.hpp`, `src/engine/tables.cpp` | `hip/pipeline.cpp` lines 93-94, 112-119, 246-254 (plus new code) |
| `src/engine/engine.cpp` | `hip/pipeline.cpp` lines 880-1083 (error handling; new class) |
| `src/engine/engine.hpp` | new; the observer follows `model.hpp` `Observer` |
| `cmake/engine.cmake` | compile options of `extension.cmake` (`-O3`, `-ffp-contract=off`, the `attention.hip` scheduler flag) |


## Not part of the shipped module

`tools/`, `tests/` and `docs/` are outside the manifest's `production_paths`. `tools/reference` and
`tools/fixtures` run on the author's machines with Python, torch, transformers and Pillow to produce the committed
fixtures; the module itself never runs Python. `tools/kit` holds the device check scripts (serve check, tap comparison), which only talk to a running `gufo serve`.

## Q8_0 text linears (`src/q8/`)

Copied unchanged from the sibling reranker extension's `q8-shared` branch at
commit `43de242` (quantizer, device kernels, `tests/q8_quantize_test.cpp`,
`tests/q8_ops_hip_test.cpp`, `tests/fixtures/q8/`, `tools/reference/q8_round.py`),
except `src/q8/q8_namespace.hpp`, whose one line names this extension's
namespace (`qwen3_vl_retrieval_q8`). Origins are listed in `src/q8/README.md`
and `THIRD_PARTY_NOTICES.md`.

## 0.2.0: option, ids, diagnostics

The `--qwen3-vl-weights` option, the `kQ8Offered` / `kQ8Default` constants, the `-q8` ids and the report and
payload scripts are this extension's own code. `tools/reference/capture.py --q8-text-linears` applies the
copied `tools/reference/q8_round.py` to the official model classes (own code, no third-party source).

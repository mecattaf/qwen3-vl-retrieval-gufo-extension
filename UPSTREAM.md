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

Specifications followed, not copied: the `scripts/qwen3_vl_embedding.py` and
`scripts/qwen3_vl_reranker.py` of the two Hugging Face repositories at the
revisions pinned in `extension.json` (Apache-2.0).

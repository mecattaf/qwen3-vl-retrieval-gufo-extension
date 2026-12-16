# Third-party notices

The extension's own code is MIT licensed (see `LICENSE`). Parts are adapted
from the projects below, or restate the documented behaviour of a model
repository's own scripts. The SPDX expression for the extension is
`MIT AND Apache-2.0`: MIT for the adapted Gufo code and the extension's own
code, Apache-2.0 for the logic that follows Qwen's Apache-2.0 scripts (prompt
formatting, image resizing bounds, truncation) and for the model files. The
repository contains no model weights.

| Project | Used for | License | Revision | Source |
| --- | --- | --- | --- | --- |
| Gufo | The Qwen3-VL-8B forward pass (`src/models/qwen_image_21/`: HIP runtime and kernels, GEMM wrappers, vision tower, DeepStack injection, multi-axis rotary tables, text layers) is ported into `src/engine/`; the Qwen3-VL geometry checks of `src/config.*` follow `weights.cpp` there; in-tree `embedding_gemma2` and `qwen3_reranker` provide the provider, image-part and yes/no-readout structure | `MIT` | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` (v0.41.0) | [gufo-org/gufo](https://github.com/gufo-org/gufo) |
| qwen3_embedding extension | The use of `<gufo/ext/safetensors.hpp>`, the Qwen tokenizer family and the extension layout in `src/weights.*`, `src/extension.cpp` and the text frontend | `MIT` | `7cd4a733` | [twstagg/qwen3-embedding-gufo-extension](https://github.com/twstagg/qwen3-embedding-gufo-extension) |
| qwen3-embedding-8b-gufo-extension | Own work by the same author: the manifest layout, the CMake test helpers, the probe and config tests, the docs set | `MIT` | the repository's `main` when this one was created | [mecattaf/qwen3-embedding-8b-gufo-extension](https://github.com/mecattaf/qwen3-embedding-8b-gufo-extension) |
| unlimited-svg-gufo-extension | Own work by the same author: the configure-time check for `hip::host`, `roc::hipblas` and `roc::hipblaslt` and the HIP link set in `extension.cmake` | `MIT` | `8770ca921f5744f0486aec249f1b583ea9cb4efd` | [mecattaf/unlimited-svg-gufo-extension](https://github.com/mecattaf/unlimited-svg-gufo-extension) |
| Qwen3-VL-Embedding and Qwen3-VL-Reranker scripts | `scripts/qwen3_vl_embedding.py` and `scripts/qwen3_vl_reranker.py` are the specification of the prompts, image resizing bounds, pooling and truncation that the C++ and the reference tool follow; no code copied | `Apache-2.0` | `2c4565515e0f265c6511776e7193b22c0968ddc7` (embedding), `b212dc8c91a8164aef1ea2de9c1a867611e75c04` (reranker) | [Qwen/Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B), [Qwen/Qwen3-VL-Reranker-8B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B) |
| Pillow | `src/image/preprocess.cpp` re-implements Pillow's published bicubic resampling (22-bit fixed-point coefficients, two passes, antialiasing when shrinking) and its alpha compositing arithmetic so that resized pixels equal Pillow's; the reference tool calls Pillow. No Pillow source is copied | `HPND` (the Pillow licence) | 12.2 (reference run) | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) |
| Hugging Face transformers | The `smart_resize` rule (`image_processing_qwen2_vl`), the image-processor normalisation and patch order, and the mRoPE position rule (`Qwen3VLModel.get_rope_index`) are re-implemented in `src/image/` and `src/text/`; the reference tool runs the official model classes of 4.57.1 | `Apache-2.0` | 4.57.1 | [huggingface/transformers](https://github.com/huggingface/transformers) |
| Hugging Face tokenizers, Unicode data | The Qwen tokenizer files are read by Gufo's tokenizer; `src/text/unicode_punctuation.inc` is a table of Unicode punctuation code points generated from Python's `unicodedata` (Unicode 15.1) | `Apache-2.0` (tokenizers), Unicode terms of use (data) | n/a | [huggingface/tokenizers](https://github.com/huggingface/tokenizers) |
| ROCm HIP, hipBLAS, hipBLASLt | Linked from the Gufo SDK's ROCm; not vendored | `MIT` | the SDK's | [ROCm](https://github.com/ROCm) |

Model licence: both checkpoints declare `license: apache-2.0` in their model
cards at the pinned revisions, so `extension.json` lists `apache-2.0`.
Checked 2026-12-13. The files under `tests/fixtures/qwen3-vl/` (`config.json`,
`model.safetensors.index.json`, `1_Pooling/config.json`,
`1_LogitScore/config.json`) are copies of the checkpoints' own small files at
those revisions (Apache-2.0, Qwen); `tests/fixtures/qwen3-vl/shape-2b/config.json`
is the embedding `config.json` edited by hand to a 2B-like shape.

Gufo is distributed separately under its own MIT license. HIP, hipBLAS and
hipBLASLt are supplied by the host ROCm installation and found by the Gufo
SDK's HIP build; `extension.cmake` stops at configure if `hip::host`,
`roc::hipblas` or `roc::hipblaslt` is missing.

## Pillow (HPND)

Pillow is distributed under the HPND licence, the text of which is in the Pillow repository's `LICENSE`
(Copyright 1997-2011 by Secret Labs AB, 1995-2011 by Fredrik Lundh and contributors, 2010 by Jeffrey A. Clark and
contributors). This repository contains no Pillow code; its resampler is written from the algorithm Pillow
documents and publishes, and tested against Pillow's output.

## Gufo (MIT)

```
MIT License

Copyright (c) 2026 gufo contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Shared Q8_0 code (`src/q8/`)

`src/q8/ops.hip`, `ops.hpp` and `q8_prefill.hpp` come from the
qwen3-embedding-8b extension at v0.2.0 (`0b2f6e0`, MIT), which adapts
`gufo-org/lfm3-gufo-extension` at `23efc07` (MIT, Copyright (c) 2026 gufo
contributors); only namespace, include paths and header guards changed.
`src/q8/q8_quantize.{hpp,cpp}` come from `mecattaf/reax-gufo-extension` at
`ca57f02` (MIT); it follows ggml's `quantize_row_q8_0_ref` (MIT, Copyright (c)
2023-2026 The ggml authors). `src/q8/README.md` has the details.

## Q8_0 test data and generator

The files under `tests/fixtures/q8/` and the scripts `tools/reference/make_q8_fixture.py`
and `tools/reference/q8_round.py` match
[mecattaf/qwen3-reranker-8b-gufo-extension at 2a1bd07](https://github.com/mecattaf/qwen3-reranker-8b-gufo-extension/tree/2a1bd07507819a1a76dc84467fc971243502891f).
To reproduce the checked-in files with NumPy 2.4.4 and no gguf-py, run
`python3 tools/reference/make_q8_fixture.py /tmp/q8-rebuilt` and compare
that directory with `tests/fixtures/q8`.

> MIT License
>
> Copyright (c) 2026 gufo contributors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

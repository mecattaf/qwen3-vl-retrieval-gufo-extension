# Engine: the Qwen3-VL-8B forward on HIP

`src/engine/` runs the Qwen3-VL-8B network that both Qwen3-VL-Embedding-8B and
Qwen3-VL-Reranker-8B share: the vision tower with DeepStack, the 36 text
layers, and the final RMSNorm of the last row. It is a port of the Qwen3-VL-8B
text encoder that Gufo v0.41.0 runs for Qwen-Image 2.1
(`src/models/qwen_image_21`, commit `06aea4c2a05a199eb053e10a14ec6ee4b858673f`,
MIT, "gufo contributors"). Both target `config.json` files match the
architecture that donor pins (`weights.cpp:137-173`) value for value.

Status labels: **written**, **compiled**, **cpu-tested**, **measured**. As of
this branch the engine is compiled (in-tree build and the SDK install route,
public headers only), its host-side tables are cpu-tested, and it has run on
gfx1151 (2026-12-13) through the embedding and reranker golden tests and
`gufo serve`; `QUALITY.md` and `EVIDENCE.md` have the numbers.

## Interface (`engine.hpp`)

```cpp
static std::unique_ptr<Engine> Engine::Open(const std::filesystem::path& model_dir,
                                            const EngineOptions& options, std::string* error);
EncodeStatus Engine::Encode(const Sequence& sequence, const CancellationCheck& is_cancelled,
                            EncodeOutput* out, const Taps* taps, std::string* error);
std::size_t Engine::ResidentBytes() const;   // weights on the device
bool Engine::device_lost() const;
std::string Engine::MemoryReport() const;    // hipMemGetInfo, host, pool, upload path
```

- `Encoder` is the abstract base (`Encode`, `ResidentBytes`, `device_lost`) so
  runners can be CPU-tested against a stub; `engine.hpp` includes no HIP header.
- `Sequence` / `VisionInput` are `src/sequence.hpp`: token ids with one 151655 per
  merged vision token, one (t, h, w) position per row, `image_rows`, and images
  as 2x2-merge-block-major patch rows of 1536 floats. The engine does no
  decoding, resizing, tokenising or prompt building.
- `EncodeOutput::last_hidden`: 4096 float32, the last row after
  `model.language_model.norm.weight` (eps 1e-6), computed in FP32 on the host from
  the device's BF16 row (`RmsNormRow`). `tokens` is the row count; `vision_ms`
  and `text_ms` are wall times.
- `EncodeStatus`: `kOk`, `kInvalidInput` (contract or bounds, see
  `ValidateSequence`), `kCancelled`, `kOutOfMemory` (engine stays usable),
  `kDeviceLost` (a HIP or hipBLAS(Lt) failure; sticky, restart the process),
  `kFailed`. `EncodeStatusName()` gives a stable name.
- `EngineOptions`: `max_tokens` (16384; the frontends cut at 8192 and the
  reranker appends 5), `max_image_patches` (16384; the checkpoints' bound is
  7200), `cache_bytes` (2 GiB of freed device blocks kept between requests).
- Calls are serialised by a mutex; cancellation is polled before every vision
  block and every text layer.
- Taps (`Taps::write`, filtered by `Taps::include` before any copy):
  `vision.patch_embed`, `vision.embedding`, `vision.block.N` (0-26),
  `vision.deep.K` (0-2), `vision.output`, `text.embedding`, `text.block.N`
  (0-35, the decoder layer's output before the DeepStack add),
  `text.block.N.post_deepstack` (0-2, after it; image sequences only),
  `text.final` (1 x 4096, FP32, after the final norm; the reference's
  `text.final` holds every row, compare its last). The names and boundaries
  are the reference tool's (`tools/reference`, plan Deviations). Vision taps are reported once per
  request with all images' rows concatenated in prompt order, as the reference's
  batched vision forward lays them out.

## Donor map (file at revision `06aea4c2`)

| Engine file | From | What changed |
|---|---|---|
| `bf16.hpp` | `hip/bf16.hpp` (all) | namespace only |
| `blas.hpp`, `blas.cpp` | `hip/blas.{hpp,cpp}` (all) | namespace, error prefix |
| `memory.hpp`, `memory.cpp` | `hip/memory.{hpp,cpp}` | Windows DXGI segment query removed (Linux only) |
| `attention.hip` | `hip/attention.hip` | contiguous fused attention kept; the segmented variant for the DiT's cached condition rows removed (`HeadSegments`, `ForHead`, `Pick`, `SegmentRow`, `BlockRows`, `FusedAttentionSegmented`, `FusedAttention128Segmented`); the body is the donor's `Segmented == false` branch, otherwise identical |
| `dense.hip` | `hip/dense.hip` | packed WMMA projection kept; fused gate/up SwiGLU projection (`GatedProjection`, `DenseSwiGlu`) and the DiT's 64-channel tile removed; `DenseShape` covers 4096x4096, 12288x4096, 4096x12288 |
| `kernels.hip` | `hip/kernels.hip` 1-87, 136-153, 327-491, 566-621, 657-674, 697-902, 908-978, 1135-1182, 1184-1277, 1294-1302, 1341-1352, 1368-1535, 1640-1673 | kept verbatim except: norm kernels (89-134, 154-204, 623-646) keep only LayerNorm and RMSNorm (no SiLU epilogue, zero-centred or VAE norms); `Elementwise` (236-269) keeps SiLU, GELU tanh, GELU erf, SwiGLU, add; `Check` throws `DeviceOutOfMemory` for `hipErrorOutOfMemory`; `Weight` (865-891) loads `model.language_model.` / `model.visual.`; `UploadAll` is new (stream, else mapped, also after a streaming failure); `Store` (952-978) without LoRA and convolution packing; `VisionPosition` reads `model.visual.pos_embed.weight`. Removed: 206-234 (RMS+rotary fusion), 271-325 (DiT modulation), 493-564 (im2col, VAE shortcuts, latent scaling), 590-606 and 676-695 (DoRA, LoRA), 648-655, `MergeLoras`, `SetLoras`, `Evict`, `HeadLayout`, `SegmentedAttention`, `MissingBytes`, `CopyRows`, `GatedLinear`, modulation operators, `NormalizeRope`, `Conv` and shortcuts, `Euler`, `Guidance`, `NoiseMix`, `LatentScale`, `Observe` |
| `runtime.hpp` | `hip/runtime.hpp` | the declarations of what `kernels.hip` keeps; `DeviceOutOfMemory`, `kHipErrorPrefix`, `UploadAll`, `UploadNote` added |
| `weights.hpp`, `weights.cpp` | `weights.{hpp,cpp}` 19-53, 104-115, 137-173, 242-262, 266-353 | Diffusers components (DiT, VAE, scheduler, processor) removed; reads the root `config.json` and `model.safetensors.index.json`; indexes only `model.visual.*` / `model.language_model.*` (never `lm_head.weight`, whose shard is mapped only if it also holds engine tensors); checks every tensor of `ExpectedTensors()` with its shape |
| `forward.hpp`, `forward.cpp` | `hip/pipeline.cpp` 72-80 (`VisionMerge`), 82-154 (`EncodeVision`), 231-285 (encoder part of `EncodePrompt`) | image arrives as `VisionInput` (the donor decoded RGBA, composited alpha and patchified at 92-111); checkpoint prefixes; positions from `Sequence::positions` (the donor built its own prompt at 177-227); DeepStack mergers tapped; all rows returned (the donor dropped its system prefix and skipped the final norm, 286-289) |
| `tables.hpp`, `tables.cpp` | `hip/pipeline.cpp` 93-94 and 112-119 (patch order, vision rotary), 246-254 (text mRoPE) | host functions; plus the tensor map, `ValidateSequence`, `RmsNormRow` (new) |
| `engine.cpp` | `hip/pipeline.cpp` 880-1083 (`Model::Generate` error handling: stream sync on failure, sticky device loss) | new class around it |

Removed outright: `hip/convolution.hip`, `hip/pipeline.cpp` lines 156-170 and
293-770 (prompt text, VAE, diffusion), `image.cpp`, `lora.*`, `tokenizer.*`,
`provider.cpp`, `model.hpp` (its `Observer` became `Taps`).

## Arithmetic and where values round to BF16

Weights stay BF16 on the device; activations are BF16 tensors; every product
accumulates in FP32. Each runtime operator rounds its output to BF16 once
(round to nearest even), except where noted:

| Step | Arithmetic |
|---|---|
| Patch input | `VisionInput` floats rounded to BF16 on upload (the reference model in BF16 does the same; the FP32 reference does not) |
| Patch embedding (Conv3d as a 1536-wide GEMM) | FP32 accumulation; the product is rounded **before** the bias is added, then rounded again (PyTorch convolution order, `Bias<true>`) |
| Linear with bias (vision qkv, proj, fc1, fc2, mergers) | FP32 accumulation plus bias, one rounding (`addmm` order) |
| Linear without bias (text) | packed WMMA kernel for q/o/gate/up/down, hipBLASLt (or hipBLAS) for k/v; FP32 accumulation, one rounding |
| Position embedding | bilinear weights in FP32 from `py * 47 / (h - 1)`, four BF16 table rows summed in FP32, rounded, then added to the patch embedding and rounded |
| LayerNorm (vision, mergers) | reads the FP32 vision residual stream; FP32 mean and variance (fixed reduction tree), one rounding after weight and bias |
| RMSNorm (text input/post-attention, q_norm, k_norm) | FP32; the normalised value rounds to BF16 **before** the weight multiply, then rounds again (PyTorch `weight * x.to(bf16)`) |
| Vision rotary (mode 1) | FP32 cos/sin and FP32 rotation, one rounding |
| Text rotary (mode 2) | cos and sin rounded to BF16, each product rounded, then the sum rounded (PyTorch BF16 `q * cos + rotate_half(q) * sin`) |
| Attention, long rows (text, >= 512 keys and >= 128 queries) | fused WMMA kernel: BF16 QK products in FP32, online FP32 softmax, FP32 PV with BF16 V, one rounding |
| Attention, otherwise (vision, short text) | hipBLASLt/hipBLAS FP32 scores, FP32 softmax and probabilities, FP32 PV, one rounding |
| GELU tanh (vision MLP), GELU erf (mergers), SwiGLU | FP32 from BF16 inputs; SiLU rounds before the multiply (`SiluBf16`) |
| Residual add, vision tower | the stream is FP32: each block adds its BF16 attention and MLP outputs in FP32 with no rounding (a deliberate departure from PyTorch BF16, see below) |
| Residual add (text), DeepStack add | FP32 sum of two BF16 values, one rounding |
| Final RMSNorm | host, FP32 (double accumulation of the mean square) on the BF16 last row; no BF16 rounding |

### Why the vision residual stream is FP32

The donor rounds the vision residual stream to BF16 after every add, as PyTorch does in BF16. The last vision
blocks carry activations above 1e4 in a few channels (13803 in channel 514 after block 26 for the 448x320 fixture),
and the merged image features then lose agreement with the FP32 reference: the first device run measured
`vision.output` at cosine 0.998 and image embeddings at 0.9976 to 0.9995 (gate 0.999). The official model code in
BF16 behaves the same or worse (vision tower only, CPU: 0.9909 to 0.9998 on the eight fixture images; with an FP32
residual stream 0.9960 to 0.9999). The engine therefore keeps the stream in FP32 (`Runtime::ToFloat`, `AddFloat`,
`NormalizeFloat`); everything inside a block and the mergers' linear layers stay BF16. Cost: one FP32 copy of the
stream, 4.6 KB per patch. `docs/QUALITY.md` has the device numbers before and after.

## Q8_0 text linears (0.2.0, `--qwen3-vl-weights q8_0`)

One code path serves both models. What is Q8_0 and what stays BF16:

| Tensor | Precision with `q8_0` |
|---|---|
| `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` of the 36 text layers (252 tensors, 6.95e9 weights) | **Q8_0**, made at load from the official BF16 safetensors |
| Token embedding table | BF16 (a lookup; 1.245e9 B) |
| All norms (input, post-attention, q_norm, k_norm, final) | BF16 as before |
| The whole vision tower, its mergers and DeepStack mergers, with the FP32 vision residual stream | BF16 as before (the FP32 stream is unchanged) |
| Reranker yes/no head rows | host FP32 as before |

`engine::IsQ8TextLinear` (`src/engine/tables.hpp`) is the single list of the quantized names. `weights_test` checks it
against both checkpoint indexes (exactly 252, none under `model.visual.`).

**Staging** (`Runtime::UploadQ8`): each of the 252 tensors skips the file-streaming path. It is read from the mapped
safetensors, quantized with `QuantizeQ8MatrixFromBf16` on at most 8 host threads (BF16 widened to FP32; blocks of 32
values along the input dimension, `d = amax / 127` stored as binary16, `q = roundf(x / d)` with the unrounded `d`, 34
bytes per block, the rule of ggml's `quantize_row_q8_0_ref`; the result does not depend on the thread count),
uploaded, and dropped; one tensor at a time. After each tensor is quantized its mapped BF16 pages are released from
the process (Gufo's `gufo::platform::ReleaseMappedPages`, public header `platform/prefault.hpp`; the pages stay in the
page cache and the mapping stays valid). Without that the server kept 13.2 GB of file pages resident while serving
(measured, first device job). An F32 source is refused. Load is therefore slower than BF16: the same 16 GB are read,
plus the quantization (`quantize_s` in the load log; 2.6 s measured).

**The Q8 branch of `Runtime::Matmul`** is the first branch: `if (w.q8)` calls `MatmulQ8`. It throws on a bias (the text
linears have none), widens the BF16 input rows to FP32, calls the Q8_0 `Dense` kernels of `src/q8/ops.hip` (FP32
activations, FP32 accumulation; vector kernels below 32 rows, split-FP16 matrix kernels from 32 rows), and rounds the
FP32 result to BF16 with round to nearest even, the result type the BF16 GEMM paths produce. Rows are independent, so
inputs of more than 4096 rows run in 4096-row chunks; the FP32 input and output scratch and the Dense workspace are
allocated at load for min(max_tokens, 4096) rows (about 617 MB, `q8_scratch_mib=588`, fixed whatever the sequence
length). Attention, rotary, RMSNorm, SwiGLU, residuals, DeepStack and both heads are the BF16 code of the sections
above. The quantizer and kernels are copied from the sibling reranker extension (`UPSTREAM.md`, `src/q8/README.md`).

Memory (measured on gfx1151, `docs/QUALITY.md`): text linears 6.948e9 weights x 34/32 = 7.38e9 B, embedding table
1.245e9 B, vision tower about 1.16e9 B, norms and mergers small: 9,777,930,720 B (9.11 GiB) resident against
16,289,587,680 B in BF16, plus the 617 MB of Q8 scratch; peak GTT 10.6 to 10.9 GiB against 15.7 to 16.1 GiB. Slower
than BF16 per token (0.63x on the embedding set, 0.72x on the reranker set) and about 1 s slower to load; the gain is
memory.

## Memory plan

| Item | Bytes |
|---|---|
| Weights (749 tensors, 8,144,793,840 parameters, BF16) | 16,289,587,680 (15.17 GiB), resident after `Open`; packed text weights replace their unpacked copy |
| Reranker `lm_head.weight` | 0 on the device (the rerank head reads two rows on the host) |
| Text activations at 8192 tokens (estimate) | per layer, live at the MLP: residual 64 MiB, norm 64, its packed copy 64, q/k/v 96, gate 192, up 192, SwiGLU 192, its packed copy 192, output 64: about 1.1 GiB; attention adds 4 x 64 MiB head-major buffers; rotary table 4 MiB |
| Vision at the largest image (7200 patches) | about 0.3 GB (FP32 scores and probabilities 59 MB each per 128-query tile of 16 heads x 7200 keys, MLP hidden 62 MB, residual 17 MB), freed before the text layers except 4 merged feature sets of 15 MB (1800 x 4096 BF16) per image |
| Pool cache | freed blocks up to `cache_bytes` (2 GiB) kept between requests; `Trim` after `Open` and after an out-of-memory failure |
| Pinned host staging | 2 x 64 MiB (mapped upload) plus WeightUpload's own bounded buffers during `Open` |

Expected device total at 8192 tokens: about 17-18.5 GiB (estimate). Measured
on gfx1151 over the fixture cases (up to 1905 tokens, images up to 992x672): peak
GTT 15.50 to 15.73 GiB, pool cache about 0.6 GiB after the 24 cases (`EVIDENCE.md`).

## What to inspect first if a tap diverges

Run `qwen3_vl_retrieval_engine_smoke_hip_test --taps DIR` (or the golden test's
`--taps`) and compare tap by tap with the reference taps of the same case, in
this order; the first tap whose cosine drops is the place to look.

1. `vision.patch_embed`, then `vision.embedding`. Check the patch rows first (G-pix: the image frontend's
   rows must equal the processor's `pixel_values` in the same 2x2 order; the
   tables test pins the order). Then the conv bias order (`Bias<true>`) and the
   position interpolation (`Position` kernel, `47 / (h - 1)` steps vs
   `torch.linspace`; transformers 4.57.1 computes the bilinear weights in the
   table's dtype, FP32 in the FP32 reference).
2. `vision.block.0`. Rotary: pairs 0-17 rotate with the patch row, 18-35 with
   the column, rotate-half over 72 channels (mode 1). Attention is full
   (non-causal) inside one image; the engine runs one image per vision forward,
   which equals the reference's `cu_seqlens` split.
3. `vision.deep.K` against `deepstack_feature_lists[K]` (after blocks 8, 16,
   24, norm after the 2x2 shuffle, 4608 wide) and `vision.output` against the
   merged image embeddings (norm before the shuffle, 1152 wide). GELU here is
   erf, in the blocks tanh.
4. `text.embedding`: the rows at `image_rows` must equal `vision.output` rows in
   order; all other rows equal `embed_tokens`.
5. `text.block.0`, then `text.block.0.post_deepstack`: if only the second
   diverges, check the DeepStack add (layers 0-2, rows in `image_rows` order
   against `vision.deep.K`); if only image rows of the first diverge, check
   the mRoPE positions (`Sequence::positions` against the reference's
   `get_rope_index`) and `text.embedding`; if every row diverges, check q_norm/k_norm before rotary,
   the interleaved axis map (`TextRopeAxis`: pairs below 60 take `pair % 3`, the
   last 4 take t) and the causal limits.
6. Later `text.block.N` drift that grows slowly is BF16 accumulation, not a bug;
   a jump at one layer is a kernel path change (fused attention starts at 512
   keys and 128 queries; packed WMMA projections at the shapes in `DenseShape`;
   hipBLASLt algorithm choice in `blas.cpp`, donor policy measured on the DiT's
   shapes; falls back to `hipblasGemmEx`).
7. `text.final` against `last_hidden_state[:, -1]` of the reference (after the
   final norm). The engine computes this norm in FP32 on the host.

## Tests

- `qwen3_vl_retrieval.engine_tables` (cpu): patch order of the donor loop against
  the processor's flatten order and the `VisionInput` layout, element for
  element; vision rotary table against the Hugging Face formula; interleaved
  mRoPE axis map and table for a text-image-text position list and a position of
  8191; the tensor map against both staged `model.safetensors.index.json` files
  (all 749 tensors, no others but `lm_head.weight`, parameter totals);
  `ValidateSequence` accept cases and 14 reject cases; `RmsNormRow`.
- `qwen3_vl_retrieval.engine_smoke` (hip;gpu;gfx1151, **not run**; the golden tests
  cover loading, text, images and taps on the device): `Open` on
  `QWEN3_VL_EMBEDDING_MODEL` (or `--model`), a text and an image sequence twice
  each (finite, identical on repeat), cancellation after 5 polls, an invalid
  sequence, and a final run to prove the engine stayed usable; prints load time,
  resident bytes, per-case milliseconds and the memory report; `--taps DIR`.

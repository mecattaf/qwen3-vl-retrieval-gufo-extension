// Host-side tables of the Qwen3-VL-8B forward: the pinned architecture, the
// rotary tables, the patch order, the tensor map and the Sequence checks.
// No HIP; linked into the host library and tested on the CPU.
#ifndef QWEN3_VL_RETRIEVAL_ENGINE_TABLES_HPP_
#define QWEN3_VL_RETRIEVAL_ENGINE_TABLES_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/sequence.hpp"

namespace qwen3_vl_retrieval::engine {

// Text model (Qwen3-VL-8B language model).
inline constexpr int kTextLayers = 36;
inline constexpr int kTextHidden = 4096;
inline constexpr int kTextFfn = 12288;
inline constexpr int kTextHeads = 32;
inline constexpr int kTextKvHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kVocab = 151936;
inline constexpr float kRopeTheta = 5000000.0F;
inline constexpr float kRmsEpsilon = 1e-6F;
/// Interleaved mRoPE section [24, 20, 20]: of the 64 rotary pairs, pairs
/// below 60 take axis pair % 3 (t, h, w); pairs 60..63 take t.
inline constexpr int kMropeInterleavedPairs = 60;

// Vision tower.
inline constexpr int kVisionLayers = 27;
inline constexpr int kVisionHidden = 1152;
inline constexpr int kVisionFfn = 4304;
inline constexpr int kVisionHeads = 16;
inline constexpr int kVisionHeadDim = 72;
inline constexpr int kPatchSize = 16;
inline constexpr int kMergeSize = 2;
inline constexpr int kTemporalPatch = 2;
inline constexpr int kPositionEmbeddings = 2304;
/// Side of the learned position grid (sqrt(2304)).
inline constexpr int kPositionGrid = 48;
inline constexpr int kMergedHidden = kVisionHidden * kMergeSize * kMergeSize;
inline constexpr std::array<int, 3> kDeepStackLayers{8, 16, 24};
inline constexpr float kVisionRopeTheta = 10000.0F;

static_assert(kPatchFloats == 3 * kTemporalPatch * kPatchSize * kPatchSize);

/// Pixel-patch coordinate (row, column) of patch row `token` of a
/// VisionInput whose grid is `grid_w` patches wide: rows run 2x2
/// merge-block-major (the donor loop's order, and the processor's).
struct PatchCoordinate {
  int y{0};
  int x{0};
};
[[nodiscard]] PatchCoordinate PatchAt(int token, int grid_w);

/// Vision rotary table: per patch row, 36 (cos, sin) pairs in FP32; pairs
/// 0..17 rotate with the patch row y, pairs 18..35 with the column x, at
/// inverse frequency 10000^(-(pair % 18) / 18). grid_h * grid_w * 72 floats.
[[nodiscard]] std::vector<float> VisionRopeTable(int grid_h, int grid_w);

/// The mRoPE axis (0 t, 1 h, 2 w) of text rotary pair `pair` (0..63).
[[nodiscard]] int TextRopeAxis(int pair);

/// Text rotary table: per row, 64 (cos, sin) pairs in FP32 at angle
/// position[axis] / 5e6^(pair / 64). rows * 128 floats.
[[nodiscard]] std::vector<float> TextRopeTable(
    std::span<const std::array<std::int32_t, 3>> positions);

/// One tensor the engine uploads: its checkpoint name and shape.
struct TensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;
};
/// Every Qwen3-VL-8B tensor under `model.visual.` and
/// `model.language_model.` (749 tensors, 8,144,793,840 parameters), in a
/// fixed order. Both target checkpoints hold exactly these plus, for the
/// reranker, `lm_head.weight`, which the engine never uploads.
[[nodiscard]] const std::vector<TensorSpec>& ExpectedTensors();
/// True for the name prefixes the engine uploads.
[[nodiscard]] bool IsEngineTensor(std::string_view name);
/// True for exactly the tensors the Q8_0 weight mode quantizes: for layer
/// 0..35 of the text model, self_attn.{q,k,v,o}_proj.weight and
/// mlp.{gate,up,down}_proj.weight (252 tensors). The embedding table, every
/// norm and everything under `model.visual.` stay as stored.
[[nodiscard]] bool IsQ8TextLinear(std::string_view name);

struct SequenceLimits {
  std::size_t max_tokens{16384};
  std::size_t max_image_patches{16384};
};
/// Checks `sequence` against the Sequence contract (src/sequence.hpp) and
/// the limits: one position triple per id, ids below the vocabulary,
/// image_rows strictly increasing, naming exactly the 151655 rows, the
/// merged tokens of the images summing to their count, even grids of at
/// least 2x2 with grid_h * grid_w * 1536 finite patch values. False with
/// `error` set on the first violation.
[[nodiscard]] bool ValidateSequence(const Sequence& sequence,
                                    const SequenceLimits& limits,
                                    std::string* error);

/// FP32 RMSNorm of one row on the host: x * rsqrt(mean(x^2) + eps) * w.
void RmsNormRow(std::span<const float> x, std::span<const float> weight,
                float epsilon, std::span<float> out);

}  // namespace qwen3_vl_retrieval::engine

#endif  // QWEN3_VL_RETRIEVAL_ENGINE_TABLES_HPP_

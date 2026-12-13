#include "src/engine/tables.hpp"

#include <cmath>
#include <string>

#include "src/engine/engine.hpp"

namespace qwen3_vl_retrieval::engine {
namespace {

std::vector<TensorSpec> BuildExpectedTensors() {
  std::vector<TensorSpec> specs;
  const auto add = [&](std::string name, std::vector<std::int64_t> shape) {
    specs.push_back({std::move(name), std::move(shape)});
  };
  const std::string text = "model.language_model.";
  add(text + "embed_tokens.weight", {kVocab, kTextHidden});
  for (int layer = 0; layer < kTextLayers; ++layer) {
    const auto p = text + "layers." + std::to_string(layer) + ".";
    add(p + "input_layernorm.weight", {kTextHidden});
    add(p + "self_attn.q_proj.weight", {kTextHeads * kHeadDim, kTextHidden});
    add(p + "self_attn.k_proj.weight", {kTextKvHeads * kHeadDim, kTextHidden});
    add(p + "self_attn.v_proj.weight", {kTextKvHeads * kHeadDim, kTextHidden});
    add(p + "self_attn.o_proj.weight", {kTextHidden, kTextHeads * kHeadDim});
    add(p + "self_attn.q_norm.weight", {kHeadDim});
    add(p + "self_attn.k_norm.weight", {kHeadDim});
    add(p + "post_attention_layernorm.weight", {kTextHidden});
    add(p + "mlp.gate_proj.weight", {kTextFfn, kTextHidden});
    add(p + "mlp.up_proj.weight", {kTextFfn, kTextHidden});
    add(p + "mlp.down_proj.weight", {kTextHidden, kTextFfn});
  }
  add(text + "norm.weight", {kTextHidden});
  const std::string vision = "model.visual.";
  add(vision + "patch_embed.proj.weight",
      {kVisionHidden, 3, kTemporalPatch, kPatchSize, kPatchSize});
  add(vision + "patch_embed.proj.bias", {kVisionHidden});
  add(vision + "pos_embed.weight", {kPositionEmbeddings, kVisionHidden});
  for (int layer = 0; layer < kVisionLayers; ++layer) {
    const auto p = vision + "blocks." + std::to_string(layer) + ".";
    add(p + "norm1.weight", {kVisionHidden});
    add(p + "norm1.bias", {kVisionHidden});
    add(p + "attn.qkv.weight", {3 * kVisionHidden, kVisionHidden});
    add(p + "attn.qkv.bias", {3 * kVisionHidden});
    add(p + "attn.proj.weight", {kVisionHidden, kVisionHidden});
    add(p + "attn.proj.bias", {kVisionHidden});
    add(p + "norm2.weight", {kVisionHidden});
    add(p + "norm2.bias", {kVisionHidden});
    add(p + "mlp.linear_fc1.weight", {kVisionFfn, kVisionHidden});
    add(p + "mlp.linear_fc1.bias", {kVisionFfn});
    add(p + "mlp.linear_fc2.weight", {kVisionHidden, kVisionFfn});
    add(p + "mlp.linear_fc2.bias", {kVisionHidden});
  }
  // The final merger normalises before the 2x2 shuffle (1152 wide); the
  // DeepStack mergers after it (4608 wide).
  const auto merger = [&](const std::string& p, int norm_width) {
    add(p + "norm.weight", {norm_width});
    add(p + "norm.bias", {norm_width});
    add(p + "linear_fc1.weight", {kMergedHidden, kMergedHidden});
    add(p + "linear_fc1.bias", {kMergedHidden});
    add(p + "linear_fc2.weight", {kTextHidden, kMergedHidden});
    add(p + "linear_fc2.bias", {kTextHidden});
  };
  merger(vision + "merger.", kVisionHidden);
  for (std::size_t k = 0; k < kDeepStackLayers.size(); ++k)
    merger(vision + "deepstack_merger_list." + std::to_string(k) + ".",
           kMergedHidden);
  return specs;
}

bool Fail(std::string* error, std::string message) {
  if (error)
    *error = std::move(message);
  return false;
}

}  // namespace

PatchCoordinate PatchAt(int token, int grid_w) {
  // Donor: qwen_image_21/hip/pipeline.cpp:93-94 (and the Position kernel).
  return {(token / 4 / (grid_w / 2)) * 2 + (token / 2) % 2,
          ((token / 4) % (grid_w / 2)) * 2 + token % 2};
}

std::vector<float> VisionRopeTable(int grid_h, int grid_w) {
  const int tokens = grid_h * grid_w;
  std::vector<float> frequencies(static_cast<std::size_t>(tokens) * 72);
  for (int token = 0; token < tokens; ++token) {
    const auto [py, px] = PatchAt(token, grid_w);
    // Donor: qwen_image_21/hip/pipeline.cpp:112-119.
    for (int pair = 0; pair < 36; ++pair) {
      const int position = pair < 18 ? py : px;
      const float angle =
          position / std::pow(kVisionRopeTheta, (pair % 18) / 18.0F);
      frequencies[(static_cast<std::size_t>(token) * 36 + pair) * 2] =
          std::cos(angle);
      frequencies[(static_cast<std::size_t>(token) * 36 + pair) * 2 + 1] =
          std::sin(angle);
    }
  }
  return frequencies;
}

int TextRopeAxis(int pair) {
  return pair < kMropeInterleavedPairs ? pair % 3 : 0;
}

std::vector<float> TextRopeTable(
    std::span<const std::array<std::int32_t, 3>> positions) {
  std::vector<float> frequencies(positions.size() * 128);
  // Donor: qwen_image_21/hip/pipeline.cpp:246-254.
  for (std::size_t token = 0; token < positions.size(); ++token)
    for (int pair = 0; pair < 64; ++pair) {
      const float angle = positions[token][TextRopeAxis(pair)] /
                          std::pow(kRopeTheta, pair / 64.0F);
      frequencies[(token * 64 + pair) * 2] = std::cos(angle);
      frequencies[(token * 64 + pair) * 2 + 1] = std::sin(angle);
    }
  return frequencies;
}

const std::vector<TensorSpec>& ExpectedTensors() {
  static const std::vector<TensorSpec> specs = BuildExpectedTensors();
  return specs;
}

bool IsEngineTensor(std::string_view name) {
  return name.starts_with("model.visual.") ||
         name.starts_with("model.language_model.");
}

bool IsQ8TextLinear(std::string_view name) {
  constexpr std::string_view kPrefix = "model.language_model.layers.";
  if (!name.starts_with(kPrefix))
    return false;
  name.remove_prefix(kPrefix.size());
  // The layer index: 1 or 2 digits, no leading zero, 0..35.
  std::size_t digits = 0;
  int layer = 0;
  while (digits < name.size() && name[digits] >= '0' && name[digits] <= '9' &&
         digits < 3)
    layer = layer * 10 + (name[digits++] - '0');
  if (digits == 0 || digits > 2 || (digits == 2 && name[0] == '0') ||
      layer >= kTextLayers || digits >= name.size() || name[digits] != '.')
    return false;
  name.remove_prefix(digits + 1);
  for (const std::string_view kind :
       {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"})
    if (name == kind)
      return true;
  return false;
}

bool ValidateSequence(const Sequence& sequence, const SequenceLimits& limits,
                      std::string* error) {
  const auto rows = sequence.ids.size();
  if (rows == 0)
    return Fail(error, "empty sequence");
  if (rows > limits.max_tokens)
    return Fail(error, "sequence of " + std::to_string(rows) +
                           " tokens exceeds the engine bound of " +
                           std::to_string(limits.max_tokens));
  if (sequence.positions.size() != rows)
    return Fail(error, "sequence has " + std::to_string(rows) + " ids but " +
                           std::to_string(sequence.positions.size()) +
                           " position triples");
  // Positions stay exact in FP32 and inside what the model saw in training.
  for (const auto& p : sequence.positions)
    for (const auto v : p)
      if (v < 0 || v > (1 << 22))
        return Fail(error, "mRoPE position out of range: " + std::to_string(v));
  std::size_t next_image_row = 0;
  for (std::size_t row = 0; row < rows; ++row) {
    const auto id = sequence.ids[row];
    if (id >= static_cast<std::uint32_t>(kVocab))
      return Fail(error, "token id " + std::to_string(id) + " at row " +
                             std::to_string(row) + " is outside the vocabulary");
    const bool listed = next_image_row < sequence.image_rows.size() &&
                        sequence.image_rows[next_image_row] == row;
    if ((id == kImagePadId) != listed)
      return Fail(error, "row " + std::to_string(row) +
                             (listed ? " is listed in image_rows but is not "
                                       "<|image_pad|>"
                                     : " is <|image_pad|> but is not listed in "
                                       "image_rows"));
    if (listed)
      ++next_image_row;
  }
  if (next_image_row != sequence.image_rows.size())
    return Fail(error, "image_rows is not strictly increasing or names rows "
                       "past the sequence");
  std::size_t merged = 0;
  for (std::size_t i = 0; i < sequence.images.size(); ++i) {
    const auto& image = sequence.images[i];
    const auto at = " (image " + std::to_string(i) + ")";
    if (image.grid_h < 2 || image.grid_w < 2 || image.grid_h % 2 ||
        image.grid_w % 2)
      return Fail(error, "vision grid " + std::to_string(image.grid_h) + "x" +
                             std::to_string(image.grid_w) +
                             " is not even and at least 2x2" + at);
    if (image.PatchRows() > limits.max_image_patches)
      return Fail(error, "image of " + std::to_string(image.PatchRows()) +
                             " patches exceeds the engine bound of " +
                             std::to_string(limits.max_image_patches) + at);
    if (image.patches.size() != image.PatchRows() * kPatchFloats)
      return Fail(error, "image holds " +
                             std::to_string(image.patches.size()) +
                             " patch values, expected " +
                             std::to_string(image.PatchRows() * kPatchFloats) +
                             at);
    for (const float v : image.patches)
      if (!std::isfinite(v))
        return Fail(error, "image has a non-finite patch value" + at);
    merged += image.MergedTokens();
  }
  if (merged != sequence.image_rows.size())
    return Fail(error, "images give " + std::to_string(merged) +
                           " merged vision tokens but the sequence has " +
                           std::to_string(sequence.image_rows.size()) +
                           " <|image_pad|> rows");
  return true;
}

void RmsNormRow(std::span<const float> x, std::span<const float> weight,
                float epsilon, std::span<float> out) {
  double square = 0;
  for (const float v : x)
    square += static_cast<double>(v) * v;
  const float inverse = static_cast<float>(
      1.0 / std::sqrt(square / static_cast<double>(x.size()) + epsilon));
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] = x[i] * inverse * weight[i];
}

}  // namespace qwen3_vl_retrieval::engine

namespace qwen3_vl_retrieval {

std::string_view EncodeStatusName(EncodeStatus status) noexcept {
  switch (status) {
    case EncodeStatus::kOk:
      return "ok";
    case EncodeStatus::kInvalidInput:
      return "invalid_input";
    case EncodeStatus::kCancelled:
      return "cancelled";
    case EncodeStatus::kOutOfMemory:
      return "out_of_memory";
    case EncodeStatus::kDeviceLost:
      return "device_lost";
    case EncodeStatus::kFailed:
      return "failed";
  }
  return "unknown";
}

}  // namespace qwen3_vl_retrieval

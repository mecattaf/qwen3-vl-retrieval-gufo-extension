// Ported from Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/weights.hpp,
// MIT: the safetensors mapping without the Diffusers components (DiT, VAE,
// scheduler, processor) and with the checkpoint's own `model.` prefixes.
#ifndef QWEN3_VL_RETRIEVAL_ENGINE_WEIGHTS_HPP_
#define QWEN3_VL_RETRIEVAL_ENGINE_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwen3_vl_retrieval::engine {

struct Weight {
  std::vector<int> shape;
  const void* data{nullptr};
  std::size_t bytes{0};
  bool bf16{true};
  /// Index into Weights::Files() and byte offset of `data` in that file.
  std::uint32_t file{0};
  std::uint64_t offset{0};
};

[[nodiscard]] gufo::json::Value ReadJson(const std::filesystem::path& path);
/// Throws std::runtime_error unless `config` (a checkpoint's config.json) is
/// the Qwen3-VL-8B architecture both target checkpoints share. Donor:
/// qwen_image_21/weights.cpp:137-173.
void ValidateConfig(const gufo::json::Value& config);

/// The `model.visual.*` and `model.language_model.*` tensors of a
/// Qwen3-VL-8B safetensors directory, mapped read-only. Tensors outside
/// those prefixes (the reranker's `lm_head.weight`) are not indexed.
class Weights {
public:
  /// Reads config.json (ValidateConfig), then model.safetensors.index.json
  /// and its shards, or a single model.safetensors. Every tensor of
  /// ExpectedTensors() must be present with its shape, in BF16 or F32.
  explicit Weights(const std::filesystem::path& root);
  [[nodiscard]] const Weight& Get(std::string_view name) const;
  [[nodiscard]] bool Contains(std::string_view name) const;
  void Prefetch(std::string_view prefix) const;
  /// Every tensor whose name starts with `prefix`, in name order.
  [[nodiscard]] std::vector<std::pair<std::string_view, const Weight*>> Group(
      std::string_view prefix) const;
  /// The mapped safetensors files with readable handles, for WeightUpload.
  [[nodiscard]] std::span<const gufo::core::GgufMappedRegion> Files() const {
    return files_;
  }
  /// Bytes of the indexed tensors as stored (BF16: what the device holds).
  [[nodiscard]] std::size_t Bytes() const { return bytes_; }

private:
  void Load(const std::filesystem::path& file);
  std::vector<std::shared_ptr<void>> mappings_;
  std::vector<std::span<const std::byte>> regions_;
  std::vector<gufo::core::GgufMappedRegion> files_;
  std::map<std::string, Weight, std::less<>> weights_;
  std::size_t bytes_{0};
};

}  // namespace qwen3_vl_retrieval::engine
#endif  // QWEN3_VL_RETRIEVAL_ENGINE_WEIGHTS_HPP_

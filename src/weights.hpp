#ifndef QWEN3_VL_RETRIEVAL_WEIGHTS_HPP_
#define QWEN3_VL_RETRIEVAL_WEIGHTS_HPP_

#include <cstdint>
#include <filesystem>
#include <gufo/ext/safetensors.hpp>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen3_vl_retrieval {

/// Where one tensor lives: a shard file, the absolute byte offset of its data
/// in that file, its size, shape and dtype.
struct TensorLocation {
  std::string name;
  std::filesystem::path shard;
  std::uint64_t offset{0};
  std::uint64_t bytes{0};
  std::vector<std::uint64_t> shape;
  gufo::safetensors::Dtype dtype{gufo::safetensors::Dtype::kU8};
};

/// A tensor the model needs: its name and shape. All are BF16.
struct ExpectedTensor {
  std::string name;
  std::vector<std::uint64_t> shape;
};

/// Tensor name to shard, offset, shape and dtype over the shards named by
/// `model.safetensors.index.json` (or the single `model.safetensors`). Reads
/// only the shard headers, never the tensor data.
class WeightIndex {
 public:
  /// Fails, with the reason in `*error`, when a file is missing or malformed,
  /// when the index names a tensor its shard does not hold, or when a shard
  /// holds a tensor the index does not name. Never throws.
  [[nodiscard]] static bool Open(const std::filesystem::path& model_dir,
                                 WeightIndex* out, std::string* error) noexcept;

  [[nodiscard]] const TensorLocation* Find(std::string_view name) const;
  [[nodiscard]] std::size_t size() const { return tensors_.size(); }
  [[nodiscard]] const std::vector<TensorLocation>& tensors() const {
    return tensors_;
  }
  /// The shard files, in index order, without duplicates.
  [[nodiscard]] const std::vector<std::filesystem::path>& shards() const {
    return shards_;
  }

 private:
  std::vector<TensorLocation> tensors_;
  std::unordered_map<std::string, std::size_t> by_name_;
  std::vector<std::filesystem::path> shards_;
};

/// Every tensor of the Qwen3-VL-8B text and vision towers with its shape, in
/// the names of the checkpoints (`model.language_model.*`, `model.visual.*`).
/// With `with_lm_head` the reranker's `lm_head.weight` is added.
[[nodiscard]] std::vector<ExpectedTensor> ExpectedTensors(bool with_lm_head);

/// Empty when `index` holds every tensor of `expected`, as BF16, with the
/// expected shape (and no tensor of the model's namespaces beyond them), else
/// the first problem, naming the tensor.
[[nodiscard]] std::string CheckTensors(
    const WeightIndex& index, const std::vector<ExpectedTensor>& expected);

/// CheckTensors(index, ExpectedTensors(with_lm_head)).
[[nodiscard]] std::string CheckWeights(const WeightIndex& index,
                                       bool with_lm_head);

}  // namespace qwen3_vl_retrieval

#endif  // QWEN3_VL_RETRIEVAL_WEIGHTS_HPP_

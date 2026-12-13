// The reranker's yes/no readout: two rows of `lm_head.weight`, read on the
// host, and the score sigmoid((w_true - w_false) . h) for the engine's final
// hidden state h (the last row after the final RMSNorm).
//
// The engine never uploads lm_head (151936 x 4096 BF16, 1.24 GB): only the
// two rows named by 1_LogitScore/config.json are read from the safetensors
// through the weight index, once, at load.
#ifndef QWEN3_VL_RETRIEVAL_RERANK_HEAD_HPP_
#define QWEN3_VL_RETRIEVAL_RERANK_HEAD_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "src/probe.hpp"

namespace qwen3_vl_retrieval::rerank {

/// The token ids the checkpoint's 1_LogitScore/config.json holds.
inline constexpr std::uint32_t kExpectedTrueTokenId = 9693;   // "yes"
inline constexpr std::uint32_t kExpectedFalseTokenId = 2152;  // "no"

class Head {
 public:
  Head() = default;

  /// Reads `1_LogitScore/config.json` (it must exist and name exactly
  /// kExpectedTrueTokenId and kExpectedFalseTokenId) and the two rows of
  /// `lm_head.weight` from the checkpoint's safetensors. False, with
  /// `*error`, on any failure. Never throws.
  [[nodiscard]] static bool Load(const std::filesystem::path& model_dir,
                                 Head* out, std::string* error) noexcept;

  /// The same readout for explicit token ids: reads `lm_head.weight` (BF16,
  /// two dimensions, kHiddenSize columns, both ids below its row count)
  /// through the weight index of `model_dir`. Load uses it after the config
  /// check; tests use it on small synthetic checkpoints.
  [[nodiscard]] static bool LoadRows(const std::filesystem::path& model_dir,
                                     const LogitScore& ids, Head* out,
                                     std::string* error) noexcept;

  /// A head from two BF16 rows (raw 16-bit patterns), each kHiddenSize wide.
  [[nodiscard]] static bool FromBf16Rows(const LogitScore& ids,
                                         std::span<const std::uint16_t> true_row,
                                         std::span<const std::uint16_t> false_row,
                                         Head* out, std::string* error) noexcept;

  /// (w_true - w_false) . h with the sum in double; h must hold kHiddenSize
  /// values (otherwise NaN is returned).
  [[nodiscard]] float LogitDifference(std::span<const float> hidden) const;

  /// 1 / (1 + exp(-LogitDifference(hidden))), in float32 and stable for large
  /// magnitudes of either sign.
  [[nodiscard]] float Score(std::span<const float> hidden) const;

  [[nodiscard]] static float Sigmoid(float logit);

  [[nodiscard]] bool valid() const noexcept { return !direction_.empty(); }
  [[nodiscard]] const LogitScore& ids() const noexcept { return ids_; }
  /// w = row_true - row_false, kHiddenSize float32 values.
  [[nodiscard]] const std::vector<float>& direction() const noexcept {
    return direction_;
  }

 private:
  LogitScore ids_;
  std::vector<float> direction_;
};

/// BF16 bit pattern to float32 (exact).
[[nodiscard]] float Bf16ToFloat(std::uint16_t bits) noexcept;

}  // namespace qwen3_vl_retrieval::rerank

#endif  // QWEN3_VL_RETRIEVAL_RERANK_HEAD_HPP_

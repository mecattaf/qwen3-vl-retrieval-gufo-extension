#ifndef QWEN3_VL_RETRIEVAL_PROBE_HPP_
#define QWEN3_VL_RETRIEVAL_PROBE_HPP_

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace qwen3_vl_retrieval {

/// The sentence-transformers files of the checkpoints.
inline constexpr std::string_view kPoolingConfigPath = "1_Pooling/config.json";
inline constexpr std::string_view kLogitScoreConfigPath =
    "1_LogitScore/config.json";
inline constexpr std::string_view kIndexPath = "model.safetensors.index.json";

/// The reranker's yes/no rows of lm_head.weight.
struct LogitScore {
  std::uint32_t true_token_id{0};
  std::uint32_t false_token_id{0};
};

/// Empty when `model_root` is a Qwen3-VL-Embedding-8B directory this extension
/// runs, else why not, in words. An embedding directory has a config.json of
/// exactly the 8B shape, `1_Pooling/config.json` with pooling_mode
/// "lasttoken", and a safetensors index without `lm_head.weight`. GPU-free;
/// reads only small files. Never throws.
[[nodiscard]] std::string ExplainEmbedding(std::string_view model_root);

/// Empty when `model_root` is a Qwen3-VL-Reranker-8B directory, else why not.
/// A reranker directory has the same config.json, a
/// `1_LogitScore/config.json` with integer true_token_id and false_token_id,
/// and `lm_head.weight` in the safetensors index. Not registered by 0.1.0.
[[nodiscard]] std::string ExplainReranker(std::string_view model_root);

/// ExplainEmbedding(model_root).empty(). Never throws.
[[nodiscard]] bool ProbeEmbedding(std::string_view model_root) noexcept;

/// ExplainReranker(model_root).empty(). Never throws.
[[nodiscard]] bool ProbeReranker(std::string_view model_root) noexcept;

/// The embeddings resolver. Fails with ExplainEmbedding's reason for a model
/// this extension does not run. Leaves `prompts` empty: the instruction is
/// part of the prompt this extension builds, so the host must not prefix
/// text.
bool ResolveEmbedding(std::string_view model_root,
                      std::map<std::string, std::string>* prompts,
                      std::string* error);

/// Reads `1_LogitScore/config.json`. False, with a reason, when it is
/// missing or has no two integer ids.
[[nodiscard]] bool ReadLogitScore(std::string_view model_root, LogitScore* out,
                                  std::string* error) noexcept;

}  // namespace qwen3_vl_retrieval

#endif  // QWEN3_VL_RETRIEVAL_PROBE_HPP_

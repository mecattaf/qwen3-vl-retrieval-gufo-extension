#ifndef QWEN3_VL_RETRIEVAL_CONFIG_HPP_
#define QWEN3_VL_RETRIEVAL_CONFIG_HPP_

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace qwen3_vl_retrieval {

/// The one geometry this extension runs: the text and vision towers of
/// Qwen3-VL-Embedding-8B and Qwen3-VL-Reranker-8B (the 8B family; the 2B
/// checkpoints are refused).
inline constexpr std::uint32_t kLayers = 36;
inline constexpr std::uint32_t kHidden = 4096;
inline constexpr std::uint32_t kFeedForward = 12288;
inline constexpr std::uint32_t kHeads = 32;
inline constexpr std::uint32_t kKvHeads = 8;
inline constexpr std::uint32_t kHeadDim = 128;
inline constexpr std::uint32_t kVocab = 151936;
inline constexpr double kRopeTheta = 5000000.0;
inline constexpr double kRmsEps = 1e-6;
inline constexpr std::array<std::uint32_t, 3> kMropeSection{24, 20, 20};

inline constexpr std::uint32_t kVisionDepth = 27;
inline constexpr std::uint32_t kVisionHidden = 1152;
inline constexpr std::uint32_t kVisionFeedForward = 4304;
inline constexpr std::uint32_t kVisionHeads = 16;
inline constexpr std::uint32_t kPatchSize = 16;
inline constexpr std::uint32_t kMergeSize = 2;
inline constexpr std::uint32_t kTemporalPatch = 2;
inline constexpr std::uint32_t kPositionEmbeddings = 2304;
inline constexpr std::uint32_t kVisionOutHidden = 4096;
inline constexpr std::array<std::uint32_t, 3> kDeepstackLayers{8, 16, 24};

/// Token ids of config.json.
inline constexpr std::uint32_t kImageTokenId = 151655;
inline constexpr std::uint32_t kVideoTokenId = 151656;
inline constexpr std::uint32_t kVisionStartId = 151652;
inline constexpr std::uint32_t kVisionEndId = 151653;

/// Q8_0 text-trunk linears (made at load from the official BF16 weights).
/// Per model: whether the Q8 form is offered at all, and whether it is what
/// runs when no `--qwen3-vl-weights` is given. Changed only by the rule in
/// docs/QUALITY.md (default rule), after the device gates.
/// Embedding: Q8_0 passed only the pre-declared relaxation G-emb-q8r on the
/// device (mean cosine 0.999073 against the filed 0.9995), so it is offered
/// but opt-in.
inline constexpr bool kEmbeddingQ8Offered = true;
inline constexpr bool kEmbeddingQ8Default = false;
inline constexpr bool kRerankerQ8Offered = true;
inline constexpr bool kRerankerQ8Default = true;

/// The provider option of both providers: `q8_0` or `bf16`.
inline constexpr std::string_view kWeightsOption = "--qwen3-vl-weights";

/// Resolves the weights option for one model. `value` is the option's string
/// or null when it was not given: then the result is `q8_default` (and
/// `q8_default` must not be true when `q8_offered` is false). Any value but
/// "q8_0" and "bf16" is an error naming both; "q8_0" for a model that does
/// not offer it is a plain error. Sets `*q8` on success.
[[nodiscard]] bool ResolveWeights(const std::string* value, bool q8_offered,
                                  bool q8_default, bool* q8,
                                  std::string* error);

/// The values of a validated config.json. Only what ValidateConfig accepts
/// can be held here, so the fields repeat the constants above; they exist for
/// callers that want to log what was read.
struct Config {
  std::uint32_t layers{0};
  std::uint32_t hidden{0};
  std::uint32_t vocab{0};
  bool tie_word_embeddings{false};
  std::uint32_t image_token_id{0};
};

/// Parses `text` (the content of a config.json). Accepts only model_type
/// "qwen3_vl" whose text_config and vision_config hold exactly the values
/// above; anything else (the 2B checkpoints included) is refused. On failure
/// returns false with a message in `*error` that names the field and the
/// value found. Never throws.
[[nodiscard]] bool ParseConfig(std::string_view text, Config* config,
                               std::string* error) noexcept;

/// Reads `<model_dir>/config.json` and parses it. Never throws.
[[nodiscard]] bool ReadConfig(const std::filesystem::path& model_dir,
                              Config* config, std::string* error) noexcept;

}  // namespace qwen3_vl_retrieval

#endif  // QWEN3_VL_RETRIEVAL_CONFIG_HPP_

// The rerank runner of qwen3-vl-reranker: one forward per document through
// the text and image front ends and the engine, scored by the yes/no head.
//
// Host code only (no HIP): the engine is reached through the Encoder
// interface, so the CPU test runs this class with a stub encoder. The HIP
// library's provider (src/rerank/provider.cpp) opens the real engine.
#ifndef QWEN3_VL_RETRIEVAL_RERANK_RUNNER_HPP_
#define QWEN3_VL_RETRIEVAL_RERANK_RUNNER_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/options.hpp>
#include <gufo/ext/rerank.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/rerank/head.hpp"
#include "src/sequence.hpp"
#include "src/text/tokenizer.hpp"

namespace qwen3_vl_retrieval::rerank {

/// The id a client may send as `model`.
inline constexpr std::string_view kModelId = "qwen3-vl-reranker-8b";
inline constexpr std::string_view kModelIdQ8 = "qwen3-vl-reranker-8b-q8";

/// The one provider option of `serve rerank` (declared in extension.json).
inline constexpr std::string_view kMaxImageTokensOption =
    "--qwen3-vl-max-image-tokens";
/// The reranker checkpoint's own bound on merged vision tokens per image
/// (preprocessor max_pixels 1310720 = 1280 x 32 x 32).
inline constexpr std::uint32_t kCheckpointMaxImageTokens = 1280;
/// The smallest bound accepted: the processor's min_pixels (4096 = 4 tokens).
inline constexpr std::uint32_t kMinImageTokens = 4;

/// What the runner serves with, fixed at load.
struct Settings {
  /// Served bound on merged vision tokens per image.
  std::uint32_t max_image_tokens{kCheckpointMaxImageTokens};
  /// Text-trunk linears run as Q8_0 (--qwen3-vl-weights; the default follows
  /// kRerankerQ8Default).
  bool weights_q8{false};
};

/// Settings from the provider options. --qwen3-vl-max-image-tokens must lie
/// in [kMinImageTokens, kCheckpointMaxImageTokens]. --qwen3-vl-weights is
/// q8_0 or bf16 (absent: kRerankerQ8Default; q8_0 is refused when
/// kRerankerQ8Offered is false).
[[nodiscard]] bool SettingsFromOptions(const gufo::ext::ParsedOptions& options,
                                       Settings* out, std::string* error);

/// The rerank status for an engine status (kOutOfMemory is kFailed: the
/// engine stays usable).
[[nodiscard]] gufo::ext::RerankStatus ToRerankStatus(
    EncodeStatus status) noexcept;

/// Development and test hooks of one call (the golden test uses them; the
/// host's Rerank passes none).
struct CallOptions {
  /// Engine taps of every forward (see Taps).
  const Taps* taps{nullptr};
  /// Called after each successful forward with the document's index, its
  /// sequence (images included), the engine's output and the logit
  /// difference (w . h) before the sigmoid.
  std::function<void(std::size_t index, const Sequence& sequence,
                     const EncodeOutput& output, float logit_difference)>
      observe;
};

class Runner final : public gufo::ext::RerankRunner {
 public:
  Runner(std::unique_ptr<text::Tokenizer> tokenizer,
         std::unique_ptr<Encoder> encoder, Head head, Settings settings);
  ~Runner() override;
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;

  /// The host contract: one forward per document, in order. Statuses:
  /// kUnsupportedInput naming the kind for audio and video parts (text and
  /// images are served), kInvalidInput for no documents, an image the host
  /// reader or decoder refuses, more than 32 images in one input or a query
  /// that leaves no room for a document, kInputTooLong with failed_index
  /// when a pair exceeds 8192 tokens and `request.truncate` is false,
  /// kCancelled between documents (and inside a forward), kDeviceLost
  /// (sticky), kFailed otherwise. An empty `request.instruction` selects the
  /// default instruction.
  [[nodiscard]] gufo::ext::RerankStatus Rerank(
      const gufo::ext::RerankInput& query,
      std::span<const gufo::ext::RerankInput> documents,
      const std::function<bool()>& is_cancelled, gufo::ext::RerankScores* out,
      std::string* error = nullptr,
      const gufo::ext::RerankRequestOptions& request = {}) override;

  /// Rerank with the hooks of `call`.
  [[nodiscard]] gufo::ext::RerankStatus Score(
      const gufo::ext::RerankInput& query,
      std::span<const gufo::ext::RerankInput> documents,
      const std::function<bool()>& is_cancelled, gufo::ext::RerankScores* out,
      std::string* error, const gufo::ext::RerankRequestOptions& request,
      const CallOptions& call);

  [[nodiscard]] bool device_lost() const noexcept override;
  [[nodiscard]] std::string ModelId() const override {
    return std::string(settings_.weights_q8 ? kModelIdQ8 : kModelId);
  }

  [[nodiscard]] const Settings& settings() const noexcept { return settings_; }
  [[nodiscard]] const Head& head() const noexcept { return head_; }
  [[nodiscard]] Encoder& encoder() noexcept { return *encoder_; }
  [[nodiscard]] const text::Tokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }

 private:
  std::unique_ptr<text::Tokenizer> tokenizer_;
  std::unique_ptr<Encoder> encoder_;
  Head head_;
  Settings settings_;
  /// One forward at a time across concurrent requests.
  std::mutex forward_mutex_;
  std::atomic<bool> device_lost_{false};
};

}  // namespace qwen3_vl_retrieval::rerank

#endif  // QWEN3_VL_RETRIEVAL_RERANK_RUNNER_HPP_

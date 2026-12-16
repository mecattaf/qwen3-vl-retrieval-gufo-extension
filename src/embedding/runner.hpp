// The embeddings runner of qwen3-vl-embedding: one input at a time through
// the text and image front ends, one forward per input on the engine, the
// pooled last row L2-normalised.
//
// Host code only (no HIP): the engine is reached through the Encoder
// interface, so the CPU test runs this class with a stub encoder. The HIP
// library's provider (src/embedding/provider.cpp) opens the real engine.
#ifndef QWEN3_VL_RETRIEVAL_EMBEDDING_RUNNER_HPP_
#define QWEN3_VL_RETRIEVAL_EMBEDDING_RUNNER_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/options.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/sequence.hpp"
#include "src/text/tokenizer.hpp"

namespace qwen3_vl_retrieval::embedding {

/// Provider options (declared in extension.json for `serve embedding`).
inline constexpr std::string_view kInstructionOption = "--qwen3-vl-instruction";
inline constexpr std::string_view kMaxImageTokensOption =
    "--qwen3-vl-max-image-tokens";

/// The embedding checkpoint's own bound on merged vision tokens per image
/// (preprocessor max_pixels 1843200 = 1800 x 32 x 32).
inline constexpr std::uint32_t kCheckpointMaxImageTokens = 1800;

/// The ids a client may send as `model`: BF16 and Q8_0 weights.
inline constexpr std::string_view kModelId = "qwen3-vl-embedding-8b";
inline constexpr std::string_view kModelIdQ8 = "qwen3-vl-embedding-8b-q8";
/// The smallest bound accepted: the processor's min_pixels (4096 = 4 tokens).
inline constexpr std::uint32_t kMinImageTokens = 4;
/// Pixels per merged vision token (32 x 32).
inline constexpr std::int64_t kPixelsPerImageToken = 1024;

/// What the runner serves with, fixed at load.
struct Settings {
  /// The system instruction of every prompt, as given (the prompt builder
  /// strips it and appends "." unless it ends in punctuation).
  std::string instruction;
  /// The values of config_sentence_transformers.json `prompts`. The host
  /// applies `prompt_name` (or --default-prompt-name) by inserting the
  /// prompt's text as a separate first text part; such a part is taken as
  /// the instruction of that input instead of user content (see
  /// SplitHostPrompt).
  std::vector<std::string> checkpoint_prompts;
  /// Served bound on merged vision tokens per image.
  std::uint32_t max_image_tokens{kCheckpointMaxImageTokens};
  /// Text-trunk linears run as Q8_0 (--qwen3-vl-weights; the default follows
  /// kEmbeddingQ8Default).
  bool weights_q8{false};
};

/// The checkpoint's config_sentence_transformers.json: the prompt named by
/// default_prompt_name, and every prompt value.
struct CheckpointPrompts {
  std::string default_instruction;
  std::vector<std::string> values;
};

/// Reads `<model_dir>/config_sentence_transformers.json`. A missing file
/// gives text::kDefaultEmbeddingInstruction and no prompts; a malformed one
/// (not an object, a non-string prompt, a default_prompt_name that names no
/// prompt) is an error.
[[nodiscard]] bool ReadCheckpointPrompts(const std::filesystem::path& model_dir,
                                         CheckpointPrompts* out,
                                         std::string* error);

/// Settings from the provider options and the checkpoint prompts.
/// --qwen3-vl-instruction must hold a non-blank string; without it the
/// checkpoint's default prompt is used. --qwen3-vl-weights is q8_0 or bf16
/// (absent: kEmbeddingQ8Default; q8_0 is refused when kEmbeddingQ8Offered is
/// false). --qwen3-vl-max-image-tokens must lie
/// in [kMinImageTokens, kCheckpointMaxImageTokens].
[[nodiscard]] bool SettingsFromOptions(const gufo::ext::ParsedOptions& options,
                                       const CheckpointPrompts& prompts,
                                       Settings* out, std::string* error);

/// The pixel bound of one image in a request: the served token bound,
/// lowered to the request's `image_soft_tokens` when the request names a
/// budget other than the host default (280, which cannot be told apart from
/// no budget at all). Never raised above the served bound.
[[nodiscard]] std::int64_t ImageMaxPixels(std::uint32_t served_max_tokens,
                                          std::uint32_t request_soft_tokens);

/// The embeddings status for an engine status (kOutOfMemory is kFailed: the
/// engine stays usable).
[[nodiscard]] gufo::ext::EmbeddingStatus ToEmbeddingStatus(
    EncodeStatus status) noexcept;

/// When `content` starts with a text part equal to one of `prompts` and has
/// at least one more part, that is the host's prompt prefix: returns its
/// index (0). Otherwise returns nullopt. A one-part input is never split, so
/// an input whose whole text equals a prompt string stays content.
[[nodiscard]] std::optional<std::size_t> SplitHostPrompt(
    const std::vector<gufo::ext::EmbeddingPart>& content,
    const std::vector<std::string>& prompts);

/// L2-normalises `values` in place (sum in double). False when the vector
/// is empty, has a non-finite value or a zero norm.
[[nodiscard]] bool NormalizeL2(std::vector<float>* values);

/// Development and test hooks of one call (the golden test uses them; the
/// host's EmbedInputs passes none).
struct CallOptions {
  /// Replaces the served instruction for every input of the call.
  std::optional<std::string> instruction;
  /// Engine taps of every forward (see Taps).
  const Taps* taps{nullptr};
  /// Called after each successful forward with the input's index, its
  /// sequence (images included) and the engine's output.
  std::function<void(std::size_t index, const Sequence& sequence,
                     const EncodeOutput& output)>
      observe;
};

class Runner final : public gufo::ext::EmbeddingRunner {
public:
  Runner(std::unique_ptr<text::Tokenizer> tokenizer,
         std::unique_ptr<Encoder> encoder, Settings settings);
  ~Runner() override;
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;

  /// The host contract: every input in order, one forward each. Statuses:
  /// kInvalidAudioInput / kInvalidVideoInput for audio and video parts
  /// (0.1.0 accepts text and images), kInvalidInput for an image the host
  /// reader or decoder refuses (or the 33rd image of an input),
  /// kInputTooLong with failed_index when a prompt exceeds 8192 tokens and
  /// `request.truncate` is false (or truncation would cut an image),
  /// kCancelled, kDeviceLost (sticky), kFailed otherwise.
  [[nodiscard]] gufo::ext::EmbeddingStatus EmbedInputs(
      const std::vector<gufo::ext::EmbeddingInput>& inputs,
      const std::function<bool()>& is_cancelled,
      gufo::ext::EmbeddingBatch* batch, std::string* error = nullptr,
      const gufo::ext::EmbeddingRequestOptions& request = {}) override;

  /// EmbedInputs with the hooks of `call`.
  [[nodiscard]] gufo::ext::EmbeddingStatus Embed(
      const std::vector<gufo::ext::EmbeddingInput>& inputs,
      const std::function<bool()>& is_cancelled,
      gufo::ext::EmbeddingBatch* batch, std::string* error,
      const gufo::ext::EmbeddingRequestOptions& request,
      const CallOptions& call);

  /// Builds the engine sequence of one input (images read, resized and
  /// patchified) without running it. Returns kOk or the status EmbedInputs
  /// would return for this input.
  [[nodiscard]] gufo::ext::EmbeddingStatus Prepare(
      const gufo::ext::EmbeddingInput& input,
      const gufo::ext::EmbeddingRequestOptions& request,
      gufo::core::ImageReadBudget& budget,
      const std::optional<std::string>& instruction, Sequence* sequence,
      std::string* error) const;

  [[nodiscard]] bool device_lost() const noexcept override;

  /// The id this runner serves under: the -q8 id when it runs Q8_0.
  [[nodiscard]] std::string ModelId() const {
    return std::string(settings_.weights_q8 ? kModelIdQ8 : kModelId);
  }

  [[nodiscard]] const Settings& settings() const noexcept { return settings_; }
  [[nodiscard]] Encoder& encoder() noexcept { return *encoder_; }
  [[nodiscard]] const text::Tokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }

private:
  std::unique_ptr<text::Tokenizer> tokenizer_;
  std::unique_ptr<Encoder> encoder_;
  Settings settings_;
  /// One forward at a time; the wait is the request's queue_ms.
  std::mutex forward_mutex_;
  std::atomic<bool> device_lost_{false};
};

}  // namespace qwen3_vl_retrieval::embedding

#endif  // QWEN3_VL_RETRIEVAL_EMBEDDING_RUNNER_HPP_

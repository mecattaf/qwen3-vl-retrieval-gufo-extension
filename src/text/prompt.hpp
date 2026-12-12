// Prompt builders of the Qwen3-VL retrieval checkpoints: templates, default
// instructions, truncation and mRoPE positions, as the checkpoints' own
// scripts (scripts/qwen3_vl_embedding.py, scripts/qwen3_vl_reranker.py) and
// Qwen3VLModel.get_rope_index produce them. The images of the result are left
// empty: an image part is given by its patch grid and the caller attaches the
// preprocessed VisionInput in prompt order.
#ifndef QWEN3_VL_RETRIEVAL_TEXT_PROMPT_HPP_
#define QWEN3_VL_RETRIEVAL_TEXT_PROMPT_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/sequence.hpp"
#include "src/text/tokenizer.hpp"

namespace qwen3_vl_retrieval::text {

inline constexpr std::size_t kMaxTokens = 8192;
inline constexpr std::string_view kDefaultEmbeddingInstruction =
    "Represent the user's input.";
inline constexpr std::string_view kDefaultRerankInstruction =
    "Given a search query, retrieve relevant candidates that answer the query.";

/// One input part: text, or an image given as its patch grid (16x16 patches,
/// both even; the prompt gets (grid_h/2)*(grid_w/2) image pad tokens).
struct Part {
  enum class Kind { kText, kImage };
  Kind kind{Kind::kText};
  std::string text;
  std::uint32_t grid_h{0};
  std::uint32_t grid_w{0};

  static Part Text(std::string value) {
    Part part;
    part.text = std::move(value);
    return part;
  }
  static Part Image(std::uint32_t grid_h, std::uint32_t grid_w) {
    Part part;
    part.kind = Kind::kImage;
    part.grid_h = grid_h;
    part.grid_w = grid_w;
    return part;
  }
};

enum class BuildStatus {
  kOk,
  /// More than `max_tokens` and `truncate` is false, or the cut would touch a
  /// vision span (embedding): the input cannot be served as it is.
  kTooLong,
  /// An image grid that is zero or odd.
  kInvalidInput,
};

struct BuildOptions {
  /// Keep the head (embedding) or the special-preserving cut (reranker)
  /// instead of refusing an over-long input.
  bool truncate{false};
  std::size_t max_tokens{kMaxTokens};
};

struct BuildResult {
  BuildStatus status{BuildStatus::kOk};
  std::string error;
  /// ids, positions and image_rows; `images` stays empty.
  Sequence sequence;
  /// Token count before any cut, and whether a cut happened.
  std::size_t untruncated_tokens{0};
  bool truncated{false};
};

/// Embedding prompt. `instruction` is stripped and gets a final "." unless it
/// ends in Unicode punctuation (category P*); empty (after stripping) means
/// kDefaultEmbeddingInstruction. Parts keep the order given, adjacent text is
/// concatenated without a separator, no content at all becomes "NULL". The
/// sequence ends with `<|endoftext|>` (the tokenizer post-processor's token),
/// the position pooled by the checkpoint. Truncation: the first max_tokens-1
/// ids and that closing token; kTooLong if an image would be cut.
[[nodiscard]] BuildResult BuildEmbeddingSequence(
    const Tokenizer& tokenizer, std::string_view instruction,
    std::span<const Part> parts, const BuildOptions& options = {});

/// Reranker prompt for one (query, document) pair. `instruction` nullopt
/// means kDefaultRerankInstruction; any given string (even empty) is used
/// verbatim. An empty query or document side becomes "NULL". Truncation (the
/// script's): all but the last 5 ids are cut to max_tokens by dropping
/// non-special ids from the end while every special id is kept, then the last
/// 5 ids are appended (so the result can be max_tokens + 5 long).
[[nodiscard]] BuildResult BuildRerankSequence(
    const Tokenizer& tokenizer, std::optional<std::string_view> instruction,
    std::span<const Part> query_parts, std::span<const Part> document_parts,
    const BuildOptions& options = {});

/// mRoPE positions (t, h, w) of `ids`: a text row p gets (p,p,p); the merged
/// image token (y,x) of a block starting at p gets (p, p+y, p+x), after which
/// p advances by max(h,w) in merged units. `grids` are the image patch grids
/// in prompt order; each run of image pad ids must match one grid. Returns
/// false (with `error`) when they do not.
bool ComputePositions(std::span<const std::uint32_t> ids,
                      std::uint32_t image_pad_id,
                      std::span<const std::array<std::uint32_t, 2>> grids,
                      std::vector<std::array<std::int32_t, 3>>* positions,
                      std::string* error);

/// The reranker's truncation on ids (exposed for tests): `ids` without its
/// last `keep_tail` entries are cut to `max_tokens` keeping all `special`
/// ids, the tail is appended.
[[nodiscard]] std::vector<std::uint32_t> TruncateKeepingSpecial(
    std::span<const std::uint32_t> ids, std::size_t max_tokens,
    const Tokenizer& tokenizer, std::size_t keep_tail = 5);

}  // namespace qwen3_vl_retrieval::text

#endif  // QWEN3_VL_RETRIEVAL_TEXT_PROMPT_HPP_

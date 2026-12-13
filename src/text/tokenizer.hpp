// Tokenizer of the Qwen3-VL retrieval checkpoints: byte-level BPE from the
// checkpoint's tokenizer.json, through Gufo's public Qwen family tokenizer.
#ifndef QWEN3_VL_RETRIEVAL_TEXT_TOKENIZER_HPP_
#define QWEN3_VL_RETRIEVAL_TEXT_TOKENIZER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace qwen3_vl_retrieval::text {

/// Ids of the control tokens the prompt templates use.
struct SpecialIds {
  std::uint32_t im_start{0};
  std::uint32_t im_end{0};
  std::uint32_t vision_start{0};
  std::uint32_t vision_end{0};
  std::uint32_t image_pad{0};
  /// `<|endoftext|>`: the pad token, and the token the embedding checkpoint's
  /// tokenizer.json post-processor appends (it is the pooled position).
  std::uint32_t endoftext{0};
};

class Tokenizer {
 public:
  ~Tokenizer();
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  /// Reads tokenizer.json and tokenizer_config.json from a checkpoint
  /// directory. Returns null and sets `error` when either is missing or
  /// unusable, or a control token is absent.
  static std::unique_ptr<Tokenizer> Load(const std::string& model_dir,
                                         std::string* error);

  /// Same from the file contents.
  static std::unique_ptr<Tokenizer> FromJson(std::string_view tokenizer_json,
                                             std::string_view tokenizer_config,
                                             std::string* error);

  /// Encodes one run of text as plain text: no control-token parsing (text
  /// that spells `<|im_end|>` stays text), no BOS or EOS, NFC and the
  /// checkpoint's pre-tokenizer split.
  [[nodiscard]] std::vector<std::uint32_t> Encode(std::string_view text) const;

  [[nodiscard]] const SpecialIds& special() const noexcept { return special_; }

  /// The ids Hugging Face reports as `all_special_ids`: the config's
  /// additional special tokens plus the eos and pad tokens, sorted, unique.
  [[nodiscard]] const std::vector<std::uint32_t>& all_special_ids()
      const noexcept {
    return all_special_ids_;
  }

  /// True when the checkpoint's tokenizer.json post-processor closes every
  /// sequence with `<|endoftext|>` (the embedding checkpoint does, the
  /// reranker does not). The prompt builders write that token themselves.
  [[nodiscard]] bool appends_endoftext() const noexcept {
    return appends_endoftext_;
  }

  [[nodiscard]] bool IsSpecialId(std::uint32_t id) const;

  /// Vocabulary size the tokenizer table is padded to (config.json).
  static constexpr std::size_t kVocabSize = 151936;

 private:
  Tokenizer();
  struct Impl;
  std::unique_ptr<Impl> impl_;
  SpecialIds special_;
  bool appends_endoftext_{false};
  std::vector<std::uint32_t> all_special_ids_;
};

}  // namespace qwen3_vl_retrieval::text

#endif  // QWEN3_VL_RETRIEVAL_TEXT_TOKENIZER_HPP_

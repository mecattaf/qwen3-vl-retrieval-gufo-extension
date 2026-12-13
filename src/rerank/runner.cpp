#include "src/config.hpp"
#include "src/rerank/runner.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "src/image/preprocess.hpp"
#include "src/text/prompt.hpp"

namespace qwen3_vl_retrieval::rerank {
namespace {

namespace ext = gufo::ext;
using Status = ext::RerankStatus;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

const char* KindName(ext::EmbeddingPart::Type type) {
  switch (type) {
    case ext::EmbeddingPart::Type::kText:
      return "text";
    case ext::EmbeddingPart::Type::kImage:
      return "image";
    case ext::EmbeddingPart::Type::kAudio:
      return "audio";
    case ext::EmbeddingPart::Type::kVideo:
      return "video";
  }
  return "unknown";
}

/// kUnsupportedInput, naming the side and the kind, for the first audio or
/// video part of `input`; nullopt when every part is text or an image.
std::optional<std::string> UnsupportedKind(const ext::RerankInput& input,
                                           const std::string& what) {
  for (std::size_t i = 0; i < input.content.size(); ++i) {
    const auto type = input.content[i].type;
    if (type == ext::EmbeddingPart::Type::kAudio ||
        type == ext::EmbeddingPart::Type::kVideo) {
      return what + " part " + std::to_string(i) + " is " + KindName(type) +
             "; qwen3-vl-reranker scores text and image parts only (no " +
             KindName(type) + " in this release)";
    }
  }
  return std::nullopt;
}

std::size_t ImageCount(const ext::RerankInput& input) {
  return static_cast<std::size_t>(std::count_if(
      input.content.begin(), input.content.end(),
      [](const ext::EmbeddingPart& part) {
        return part.type == ext::EmbeddingPart::Type::kImage;
      }));
}

bool HasImage(const ext::RerankInput& input) { return ImageCount(input) != 0; }

/// Parts of one side, with its images read (host reader, one per input).
struct Side {
  std::vector<text::Part> parts;
  std::vector<VisionInput> vision;
};

/// kOk or kInvalidInput (an image the host reader or decoder refuses).
Status ReadSide(const ext::RerankInput& input, std::int64_t max_pixels,
                const std::string& what, Side* side, std::string* error) {
  side->parts.reserve(input.content.size());
  if (!HasImage(input)) {
    for (const auto& part : input.content) {
      side->parts.push_back(text::Part::Text(part.value));
    }
    return Status::kOk;
  }
  // One reader per input, created just before its images are read: the
  // host's read deadline starts with the reader.
  ImageInputReader reader(max_pixels);
  for (std::size_t i = 0; i < input.content.size(); ++i) {
    const auto& part = input.content[i];
    if (part.type != ext::EmbeddingPart::Type::kImage) {
      side->parts.push_back(text::Part::Text(part.value));
      continue;
    }
    VisionInput image;
    std::string why;
    if (!reader.Read(part.value, &image, &why)) {
      SetError(error, what + " image part " + std::to_string(i) + ": " + why);
      return Status::kInvalidInput;
    }
    side->parts.push_back(text::Part::Image(image.grid_h, image.grid_w));
    side->vision.push_back(std::move(image));
  }
  return Status::kOk;
}

}  // namespace

bool SettingsFromOptions(const ext::ParsedOptions& options, Settings* out,
                         std::string* error) {
  Settings settings;
  if (const std::int64_t* value =
          ext::FindOption<std::int64_t>(options, kMaxImageTokensOption);
      value != nullptr) {
    if (*value < static_cast<std::int64_t>(kMinImageTokens) ||
        *value > static_cast<std::int64_t>(kCheckpointMaxImageTokens)) {
      SetError(error, std::string(kMaxImageTokensOption) + " must be in [" +
                          std::to_string(kMinImageTokens) + ", " +
                          std::to_string(kCheckpointMaxImageTokens) +
                          "] for the reranker, not " + std::to_string(*value));
      return false;
    }
    settings.max_image_tokens = static_cast<std::uint32_t>(*value);
  }
  const std::string* weights =
      ext::FindOption<std::string>(options, kWeightsOption);
  std::string why;
  if (!ResolveWeights(weights, kRerankerQ8Offered, kRerankerQ8Default,
                      &settings.weights_q8, &why)) {
    SetError(error, why);
    return false;
  }
  *out = settings;
  return true;
}

ext::RerankStatus ToRerankStatus(EncodeStatus status) noexcept {
  switch (status) {
    case EncodeStatus::kOk:
      return Status::kOk;
    case EncodeStatus::kInvalidInput:
      return Status::kInvalidInput;
    case EncodeStatus::kCancelled:
      return Status::kCancelled;
    case EncodeStatus::kDeviceLost:
      return Status::kDeviceLost;
    case EncodeStatus::kOutOfMemory:
    case EncodeStatus::kFailed:
      return Status::kFailed;
  }
  return Status::kFailed;
}

Runner::Runner(std::unique_ptr<text::Tokenizer> tokenizer,
               std::unique_ptr<Encoder> encoder, Head head, Settings settings)
    : tokenizer_(std::move(tokenizer)),
      encoder_(std::move(encoder)),
      head_(std::move(head)),
      settings_(settings) {}

Runner::~Runner() = default;

bool Runner::device_lost() const noexcept {
  return device_lost_.load() || encoder_->device_lost();
}

ext::RerankStatus Runner::Rerank(const ext::RerankInput& query,
                                 std::span<const ext::RerankInput> documents,
                                 const std::function<bool()>& is_cancelled,
                                 ext::RerankScores* out, std::string* error,
                                 const ext::RerankRequestOptions& request) {
  return Score(query, documents, is_cancelled, out, error, request,
               CallOptions{});
}

ext::RerankStatus Runner::Score(const ext::RerankInput& query,
                                std::span<const ext::RerankInput> documents,
                                const std::function<bool()>& is_cancelled,
                                ext::RerankScores* out, std::string* error,
                                const ext::RerankRequestOptions& request,
                                const CallOptions& call) {
  out->scores.clear();
  out->token_counts.clear();
  out->failed_index = 0;
  // Part kinds first: nothing is read or decoded for a request that cannot
  // be served.
  if (auto why = UnsupportedKind(query, "the query")) {
    SetError(error, std::move(*why));
    return Status::kUnsupportedInput;
  }
  for (std::size_t i = 0; i < documents.size(); ++i) {
    if (auto why = UnsupportedKind(documents[i], "document " + std::to_string(i))) {
      SetError(error, std::move(*why));
      return Status::kUnsupportedInput;
    }
  }
  if (device_lost()) {
    SetError(error, "qwen3-vl-reranker: GPU device lost");
    return Status::kDeviceLost;
  }
  if (documents.empty()) {
    SetError(error, "no documents");
    return Status::kInvalidInput;
  }
  const auto cancelled = [&is_cancelled] {
    return is_cancelled && is_cancelled();
  };
  if (ImageCount(query) > kMaxImages) {
    SetError(error, "the query accepts at most " + std::to_string(kMaxImages) +
                        " images, this one has " +
                        std::to_string(ImageCount(query)));
    return Status::kInvalidInput;
  }
  for (std::size_t i = 0; i < documents.size(); ++i) {
    if (ImageCount(documents[i]) > kMaxImages) {
      SetError(error, "document " + std::to_string(i) + " accepts at most " +
                          std::to_string(kMaxImages) + " images, this one has " +
                          std::to_string(ImageCount(documents[i])));
      return Status::kInvalidInput;
    }
  }

  const std::int64_t max_pixels =
      static_cast<std::int64_t>(settings_.max_image_tokens) * 1024;
  std::optional<std::string_view> instruction;
  if (!request.instruction.empty()) {
    instruction = request.instruction;
  }
  text::BuildOptions build;
  build.truncate = request.truncate;

  // The query side, read once for the whole request.
  Side query_side;
  if (const Status status =
          ReadSide(query, max_pixels, "the query", &query_side, error);
      status != Status::kOk) {
    return status;
  }
  // A query and instruction that fill the pair leave no room for any
  // document: truncation would cut the document away and score the query
  // alone, so the request is refused whatever `truncate` says. Without
  // `truncate` every pair is too long.
  {
    const text::BuildResult head = text::BuildRerankSequence(
        *tokenizer_, instruction, query_side.parts, {}, build);
    if (head.status == text::BuildStatus::kTooLong) {
      out->failed_index = 0;
      SetError(error, "document 0: " + head.error);
      return Status::kInputTooLong;
    }
    if (head.status == text::BuildStatus::kInvalidInput) {
      SetError(error, "the query: " + head.error);
      return Status::kInvalidInput;
    }
    if (head.truncated) {
      SetError(error, "the query and instruction take " +
                          std::to_string(head.untruncated_tokens) +
                          " tokens, which with the template leaves no room "
                          "for a document within " +
                          std::to_string(build.max_tokens) + " tokens");
      return Status::kInvalidInput;
    }
  }

  // Builds the sequence of document `index`: its images are read here and
  // follow the query's in prompt order.
  const auto prepare = [&](std::size_t index, Sequence* sequence) -> Status {
    Side doc_side;
    if (const Status status =
            ReadSide(documents[index], max_pixels,
                     "document " + std::to_string(index), &doc_side, error);
        status != Status::kOk) {
      return status;
    }
    text::BuildResult built = text::BuildRerankSequence(
        *tokenizer_, instruction, query_side.parts, doc_side.parts, build);
    switch (built.status) {
      case text::BuildStatus::kOk:
        break;
      case text::BuildStatus::kTooLong:
        out->failed_index = index;
        SetError(error, "document " + std::to_string(index) + ": " +
                            std::move(built.error));
        return Status::kInputTooLong;
      case text::BuildStatus::kInvalidInput:
        SetError(error, "document " + std::to_string(index) + ": " +
                            std::move(built.error));
        return Status::kInvalidInput;
    }
    *sequence = std::move(built.sequence);
    sequence->images = query_side.vision;
    for (VisionInput& image : doc_side.vision) {
      sequence->images.push_back(std::move(image));
    }
    return Status::kOk;
  };

  // Pass 1: text-only documents are built in full (cheap), so most refusals
  // come before any forward. Documents with images are read and
  // preprocessed in pass 2, just before their forward, which keeps one
  // document's pixels in memory at a time.
  std::vector<std::optional<Sequence>> prepared(documents.size());
  for (std::size_t index = 0; index < documents.size(); ++index) {
    if (HasImage(documents[index])) {
      continue;
    }
    Sequence sequence;
    if (const Status status = prepare(index, &sequence); status != Status::kOk) {
      return status;
    }
    prepared[index] = std::move(sequence);
  }

  out->scores.assign(documents.size(), 0.0F);
  out->token_counts.assign(documents.size(), 0);
  for (std::size_t index = 0; index < documents.size(); ++index) {
    if (cancelled()) {
      return Status::kCancelled;
    }
    if (!prepared[index].has_value()) {
      Sequence sequence;
      if (const Status status = prepare(index, &sequence);
          status != Status::kOk) {
        return status;
      }
      prepared[index] = std::move(sequence);
    }
    const Sequence& sequence = *prepared[index];

    EncodeOutput output;
    std::string why;
    EncodeStatus encoded = EncodeStatus::kFailed;
    {
      std::unique_lock<std::mutex> lock(forward_mutex_);
      if (cancelled()) {
        return Status::kCancelled;
      }
      encoded =
          encoder_->Encode(sequence, is_cancelled, &output, call.taps, &why);
    }
    if (encoded != EncodeStatus::kOk) {
      if (encoded == EncodeStatus::kDeviceLost || encoder_->device_lost()) {
        device_lost_.store(true);
        SetError(error, "qwen3-vl-reranker: GPU device lost: " + why);
        return Status::kDeviceLost;
      }
      if (encoded == EncodeStatus::kCancelled || cancelled()) {
        return Status::kCancelled;
      }
      SetError(error, "document " + std::to_string(index) +
                          ": qwen3-vl-reranker forward " +
                          std::string(EncodeStatusName(encoded)) + ": " + why);
      return ToRerankStatus(encoded);
    }
    if (output.last_hidden.size() != kHiddenSize) {
      SetError(error, "document " + std::to_string(index) +
                          ": the engine returned a hidden state of " +
                          std::to_string(output.last_hidden.size()) +
                          " values");
      return Status::kFailed;
    }
    const float logit = head_.LogitDifference(output.last_hidden);
    if (!std::isfinite(logit)) {
      SetError(error, "document " + std::to_string(index) +
                          ": qwen3-vl-reranker: the yes/no logit difference "
                          "is not finite");
      return Status::kFailed;
    }
    if (call.observe) {
      call.observe(index, sequence, output, logit);
    }
    out->scores[index] = Head::Sigmoid(logit);
    out->token_counts[index] = sequence.ids.size();
    prepared[index].reset();
  }
  return Status::kOk;
}

}  // namespace qwen3_vl_retrieval::rerank

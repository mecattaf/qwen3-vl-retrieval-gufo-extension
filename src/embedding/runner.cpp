#include "src/config.hpp"
#include "src/embedding/runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <utility>

#include "src/image/preprocess.hpp"
#include "src/text/prompt.hpp"

namespace qwen3_vl_retrieval::embedding {
namespace {

namespace ext = gufo::ext;
namespace json = gufo::json;

constexpr std::string_view kSentenceTransformersConfig =
    "config_sentence_transformers.json";
constexpr std::size_t kMaxConfigBytes = 1 << 20;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsBlank(std::string_view text) {
  return std::all_of(text.begin(), text.end(), [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
  });
}

std::string InputLabel(std::size_t index) {
  return "input " + std::to_string(index) + ": ";
}

}  // namespace

bool ReadCheckpointPrompts(const std::filesystem::path& model_dir,
                           CheckpointPrompts* out, std::string* error) {
  CheckpointPrompts result;
  result.default_instruction = std::string(text::kDefaultEmbeddingInstruction);
  const std::filesystem::path path =
      model_dir / std::string(kSentenceTransformersConfig);
  std::error_code status_error;
  if (!std::filesystem::exists(path, status_error)) {
    *out = std::move(result);
    return true;
  }
  try {
    std::ifstream input(path, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(input)),
                        std::istreambuf_iterator<char>());
    if (!input.good() && !input.eof()) {
      SetError(error, "cannot read " + path.string());
      return false;
    }
    if (content.size() > kMaxConfigBytes) {
      SetError(error, path.string() + " is larger than 1 MiB");
      return false;
    }
    const json::Value root = json::parse(content);
    if (!root.is_object()) {
      SetError(error, path.string() + " is not a JSON object");
      return false;
    }
    const json::Value* prompts = root.find("prompts");
    if (prompts != nullptr && !prompts->is_null()) {
      if (!prompts->is_object()) {
        SetError(error, path.string() + ": 'prompts' must be an object");
        return false;
      }
    }
    const json::Value* default_name = root.find("default_prompt_name");
    std::string name;
    if (default_name != nullptr && !default_name->is_null()) {
      if (!default_name->is_string()) {
        SetError(error,
                 path.string() + ": 'default_prompt_name' must be a string");
        return false;
      }
      name = default_name->str();
    }
    if (prompts != nullptr && prompts->is_object()) {
      for (const auto& entry : prompts->members()) {
        if (!entry.second.is_string()) {
          SetError(error, path.string() + ": prompt '" + entry.first +
                              "' must be a string");
          return false;
        }
        result.values.push_back(entry.second.str());
      }
      if (!name.empty()) {
        const json::Value* chosen = prompts->find(name);
        if (chosen == nullptr) {
          SetError(error, path.string() + ": default_prompt_name '" + name +
                              "' is not one of its prompts");
          return false;
        }
        if (!IsBlank(chosen->str())) {
          result.default_instruction = chosen->str();
        }
      }
    } else if (!name.empty()) {
      SetError(error, path.string() + ": default_prompt_name '" + name +
                          "' but no prompts");
      return false;
    }
  } catch (const std::exception& problem) {
    SetError(error, path.string() + ": " + problem.what());
    return false;
  }
  *out = std::move(result);
  return true;
}

bool SettingsFromOptions(const ext::ParsedOptions& options,
                         const CheckpointPrompts& prompts, Settings* out,
                         std::string* error) {
  std::string why;
  Settings settings;
  settings.instruction = prompts.default_instruction;
  settings.checkpoint_prompts = prompts.values;
  if (const std::string* value =
          ext::FindOption<std::string>(options, kInstructionOption);
      value != nullptr) {
    if (IsBlank(*value)) {
      SetError(error, std::string(kInstructionOption) +
                          " must not be empty (omit it for the checkpoint's "
                          "default instruction)");
      return false;
    }
    settings.instruction = *value;
  }
  if (const std::int64_t* value =
          ext::FindOption<std::int64_t>(options, kMaxImageTokensOption);
      value != nullptr) {
    if (*value < static_cast<std::int64_t>(kMinImageTokens) ||
        *value > static_cast<std::int64_t>(kCheckpointMaxImageTokens)) {
      SetError(error, std::string(kMaxImageTokensOption) + " must be in [" +
                          std::to_string(kMinImageTokens) + ", " +
                          std::to_string(kCheckpointMaxImageTokens) +
                          "], not " + std::to_string(*value));
      return false;
    }
    settings.max_image_tokens = static_cast<std::uint32_t>(*value);
  }
  const std::string* weights =
      ext::FindOption<std::string>(options, kWeightsOption);
  if (!ResolveWeights(weights, kEmbeddingQ8Offered, kEmbeddingQ8Default,
                      &settings.weights_q8, &why)) {
    SetError(error, why);
    return false;
  }
  *out = std::move(settings);
  return true;
}

std::int64_t ImageMaxPixels(std::uint32_t served_max_tokens,
                            std::uint32_t request_soft_tokens) {
  std::uint32_t tokens =
      std::clamp(served_max_tokens, kMinImageTokens, kCheckpointMaxImageTokens);
  if (request_soft_tokens != ext::kDefaultImageSoftTokens &&
      request_soft_tokens != 0) {
    tokens = std::min(tokens, std::max(request_soft_tokens, kMinImageTokens));
  }
  return static_cast<std::int64_t>(tokens) * kPixelsPerImageToken;
}

ext::EmbeddingStatus ToEmbeddingStatus(EncodeStatus status) noexcept {
  switch (status) {
    case EncodeStatus::kOk:
      return ext::EmbeddingStatus::kOk;
    case EncodeStatus::kInvalidInput:
      return ext::EmbeddingStatus::kInvalidInput;
    case EncodeStatus::kCancelled:
      return ext::EmbeddingStatus::kCancelled;
    case EncodeStatus::kDeviceLost:
      return ext::EmbeddingStatus::kDeviceLost;
    case EncodeStatus::kOutOfMemory:
    case EncodeStatus::kFailed:
      return ext::EmbeddingStatus::kFailed;
  }
  return ext::EmbeddingStatus::kFailed;
}

std::optional<std::size_t> SplitHostPrompt(
    const std::vector<ext::EmbeddingPart>& content,
    const std::vector<std::string>& prompts) {
  if (content.size() < 2 || prompts.empty()) {
    return std::nullopt;
  }
  const ext::EmbeddingPart& first = content.front();
  if (first.type != ext::EmbeddingPart::Type::kText) {
    return std::nullopt;
  }
  if (std::find(prompts.begin(), prompts.end(), first.value) ==
      prompts.end()) {
    return std::nullopt;
  }
  return std::size_t{0};
}

bool NormalizeL2(std::vector<float>* values) {
  if (values->empty()) {
    return false;
  }
  double sum = 0.0;
  for (const float value : *values) {
    if (!std::isfinite(value)) {
      return false;
    }
    sum += static_cast<double>(value) * static_cast<double>(value);
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    return false;
  }
  const double scale = 1.0 / std::sqrt(sum);
  for (float& value : *values) {
    value = static_cast<float>(static_cast<double>(value) * scale);
  }
  return true;
}

Runner::Runner(std::unique_ptr<text::Tokenizer> tokenizer,
               std::unique_ptr<Encoder> encoder, Settings settings)
    : tokenizer_(std::move(tokenizer)),
      encoder_(std::move(encoder)),
      settings_(std::move(settings)) {}

Runner::~Runner() = default;

bool Runner::device_lost() const noexcept {
  return device_lost_.load() || encoder_->device_lost();
}

ext::EmbeddingStatus Runner::EmbedInputs(
    const std::vector<ext::EmbeddingInput>& inputs,
    const std::function<bool()>& is_cancelled, ext::EmbeddingBatch* batch,
    std::string* error, const ext::EmbeddingRequestOptions& request) {
  return Embed(inputs, is_cancelled, batch, error, request, CallOptions{});
}

ext::EmbeddingStatus Runner::Prepare(
    const ext::EmbeddingInput& input,
    const ext::EmbeddingRequestOptions& request,
    const std::optional<std::string>& instruction, Sequence* sequence,
    std::string* error) const {
  const std::vector<ext::EmbeddingPart>& content = input.content;
  std::string chosen = instruction.value_or(settings_.instruction);
  std::size_t first = 0;
  if (!instruction.has_value()) {
    if (const auto prefix =
            SplitHostPrompt(content, settings_.checkpoint_prompts);
        prefix.has_value()) {
      chosen = content[*prefix].value;
      first = *prefix + 1;
    }
  }
  // Part kinds first: nothing is read or decoded for an input that cannot
  // be served.
  std::size_t images = 0;
  for (std::size_t i = first; i < content.size(); ++i) {
    switch (content[i].type) {
      case ext::EmbeddingPart::Type::kText:
        break;
      case ext::EmbeddingPart::Type::kImage:
        ++images;
        break;
      case ext::EmbeddingPart::Type::kAudio:
        SetError(error,
                 "qwen3-vl-embedding takes text and image parts; audio parts "
                 "are not supported");
        return ext::EmbeddingStatus::kInvalidAudioInput;
      case ext::EmbeddingPart::Type::kVideo:
        SetError(error,
                 "qwen3-vl-embedding takes text and image parts; video parts "
                 "are not supported in this release");
        return ext::EmbeddingStatus::kInvalidVideoInput;
    }
  }
  if (images > kMaxImages) {
    SetError(error, "an input accepts at most " + std::to_string(kMaxImages) +
                        " images, this one has " + std::to_string(images));
    return ext::EmbeddingStatus::kInvalidInput;
  }

  std::vector<text::Part> parts;
  std::vector<VisionInput> vision;
  parts.reserve(content.size() - first);
  vision.reserve(images);
  if (images != 0) {
    // One reader per input, created just before its images are read: the
    // host's read deadline starts with the reader.
    ImageInputReader reader(
        ImageMaxPixels(settings_.max_image_tokens, request.image_soft_tokens));
    for (std::size_t i = first; i < content.size(); ++i) {
      if (content[i].type != ext::EmbeddingPart::Type::kImage) {
        parts.push_back(text::Part::Text(content[i].value));
        continue;
      }
      VisionInput image;
      std::string why;
      if (!reader.Read(content[i].value, &image, &why)) {
        SetError(error, "image part " + std::to_string(i - first) + ": " + why);
        return ext::EmbeddingStatus::kInvalidInput;
      }
      parts.push_back(text::Part::Image(image.grid_h, image.grid_w));
      vision.push_back(std::move(image));
    }
  } else {
    for (std::size_t i = first; i < content.size(); ++i) {
      parts.push_back(text::Part::Text(content[i].value));
    }
  }

  text::BuildOptions options;
  options.truncate = request.truncate;
  text::BuildResult built =
      text::BuildEmbeddingSequence(*tokenizer_, chosen, parts, options);
  switch (built.status) {
    case text::BuildStatus::kOk:
      break;
    case text::BuildStatus::kTooLong:
      SetError(error, std::move(built.error));
      return ext::EmbeddingStatus::kInputTooLong;
    case text::BuildStatus::kInvalidInput:
      SetError(error, std::move(built.error));
      return ext::EmbeddingStatus::kInvalidInput;
  }
  *sequence = std::move(built.sequence);
  sequence->images = std::move(vision);
  return ext::EmbeddingStatus::kOk;
}

ext::EmbeddingStatus Runner::Embed(
    const std::vector<ext::EmbeddingInput>& inputs,
    const std::function<bool()>& is_cancelled, ext::EmbeddingBatch* batch,
    std::string* error, const ext::EmbeddingRequestOptions& request,
    const CallOptions& call) {
  batch->embeddings.clear();
  batch->token_counts.clear();
  batch->failed_index = 0;
  batch->queue_ms = 0.0;
  if (device_lost()) {
    SetError(error, "qwen3-vl-embedding: GPU device lost");
    return ext::EmbeddingStatus::kDeviceLost;
  }
  const auto cancelled = [&is_cancelled] {
    return is_cancelled && is_cancelled();
  };

  // Pass 1: part kinds of every input, and the text-only inputs prepared
  // in full (cheap), so most refusals come before any forward. Inputs with
  // images are read and preprocessed in pass 2, just before their forward,
  // which keeps one input's pixels in memory at a time.
  std::vector<std::optional<Sequence>> prepared(inputs.size());
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    const auto& content = inputs[index].content;
    const bool has_media = std::any_of(
        content.begin(), content.end(), [](const ext::EmbeddingPart& part) {
          return part.type != ext::EmbeddingPart::Type::kText;
        });
    if (has_media) {
      const bool unsupported = std::any_of(
          content.begin(), content.end(), [](const ext::EmbeddingPart& part) {
            return part.type == ext::EmbeddingPart::Type::kAudio ||
                   part.type == ext::EmbeddingPart::Type::kVideo;
          });
      if (!unsupported) {
        continue;
      }
    }
    Sequence sequence;
    std::string why;
    const ext::EmbeddingStatus status =
        Prepare(inputs[index], request, call.instruction, &sequence, &why);
    if (status != ext::EmbeddingStatus::kOk) {
      if (status == ext::EmbeddingStatus::kInputTooLong) {
        batch->failed_index = index;
      }
      SetError(error, InputLabel(index) + why);
      return status;
    }
    prepared[index] = std::move(sequence);
  }

  batch->embeddings.resize(inputs.size());
  batch->token_counts.resize(inputs.size());
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    if (cancelled()) {
      return ext::EmbeddingStatus::kCancelled;
    }
    if (!prepared[index].has_value()) {
      Sequence sequence;
      std::string why;
      const ext::EmbeddingStatus status =
          Prepare(inputs[index], request, call.instruction, &sequence, &why);
      if (status != ext::EmbeddingStatus::kOk) {
        if (status == ext::EmbeddingStatus::kInputTooLong) {
          batch->failed_index = index;
        }
        SetError(error, InputLabel(index) + why);
        return status;
      }
      prepared[index] = std::move(sequence);
    }
    const Sequence& sequence = *prepared[index];

    EncodeOutput output;
    std::string why;
    EncodeStatus encoded = EncodeStatus::kFailed;
    {
      const auto queued = std::chrono::steady_clock::now();
      std::unique_lock<std::mutex> lock(forward_mutex_);
      batch->queue_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - queued)
                             .count();
      if (cancelled()) {
        return ext::EmbeddingStatus::kCancelled;
      }
      encoded = encoder_->Encode(sequence, is_cancelled, &output, call.taps,
                                 &why);
    }
    if (encoded != EncodeStatus::kOk) {
      if (encoded == EncodeStatus::kDeviceLost || encoder_->device_lost()) {
        device_lost_.store(true);
        SetError(error, "qwen3-vl-embedding: GPU device lost: " + why);
        return ext::EmbeddingStatus::kDeviceLost;
      }
      if (encoded == EncodeStatus::kCancelled || cancelled()) {
        return ext::EmbeddingStatus::kCancelled;
      }
      SetError(error, InputLabel(index) + "qwen3-vl-embedding forward " +
                          std::string(EncodeStatusName(encoded)) + ": " + why);
      return ToEmbeddingStatus(encoded);
    }
    if (output.last_hidden.size() != kHiddenSize ||
        !NormalizeL2(&output.last_hidden)) {
      SetError(error, InputLabel(index) +
                          "qwen3-vl-embedding: the pooled hidden state is not "
                          "finite or has no norm");
      return ext::EmbeddingStatus::kFailed;
    }
    if (call.observe) {
      call.observe(index, sequence, output);
    }
    batch->token_counts[index] = sequence.ids.size();
    batch->embeddings[index] = std::move(output.last_hidden);
    prepared[index].reset();
  }
  return ext::EmbeddingStatus::kOk;
}

}  // namespace qwen3_vl_retrieval::embedding

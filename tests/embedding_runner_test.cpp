// CPU test of the qwen3-vl-embedding runner with a stub in place of the
// engine: part handling, limits, status mapping, the instruction and the
// image-budget rules, L2 normalisation and the checkpoint prompt file.
//
// The rules that need no tokenizer always run. The runner itself needs the
// embedding checkpoint's tokenizer files: with QWEN3_VL_EMBEDDING_MODEL set
// to a directory holding them (the full checkpoint or only its small files)
// those checks run too; without it they are reported as skipped and the test
// still passes on the rest.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/options.hpp>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/config.hpp"
#include "src/embedding/runner.hpp"
#include "src/engine/engine.hpp"
#include "src/text/prompt.hpp"
#include "src/text/tokenizer.hpp"
#include "tests/support.hpp"

namespace {

using namespace qwen3_vl_retrieval;
using namespace qwen3_vl_retrieval::embedding;
using qwen3_vl_retrieval::testing::Check;
using qwen3_vl_retrieval::testing::FixtureDir;
using qwen3_vl_retrieval::testing::ReadFile;
using qwen3_vl_retrieval::testing::ScratchDir;
using qwen3_vl_retrieval::testing::WriteFile;
namespace ext = gufo::ext;
using Status = ext::EmbeddingStatus;

constexpr std::string_view kDefaultPrompt = "Represent the user's input.";

std::string Base64(const std::string& bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  std::size_t i = 0;
  for (; i + 2 < bytes.size(); i += 3) {
    const auto a = static_cast<unsigned char>(bytes[i]);
    const auto b = static_cast<unsigned char>(bytes[i + 1]);
    const auto c = static_cast<unsigned char>(bytes[i + 2]);
    out += kAlphabet[a >> 2];
    out += kAlphabet[((a & 3) << 4) | (b >> 4)];
    out += kAlphabet[((b & 15) << 2) | (c >> 6)];
    out += kAlphabet[c & 63];
  }
  if (i + 1 == bytes.size()) {
    const auto a = static_cast<unsigned char>(bytes[i]);
    out += kAlphabet[a >> 2];
    out += kAlphabet[(a & 3) << 4];
    out += "==";
  } else if (i + 2 == bytes.size()) {
    const auto a = static_cast<unsigned char>(bytes[i]);
    const auto b = static_cast<unsigned char>(bytes[i + 1]);
    out += kAlphabet[a >> 2];
    out += kAlphabet[((a & 3) << 4) | (b >> 4)];
    out += kAlphabet[(b & 15) << 2];
    out += '=';
  }
  return out;
}

std::string PngDataUrl(const std::string& name) {
  return "data:image/png;base64," +
         Base64(ReadFile(FixtureDir() / "cases" / "images" / name));
}

ext::EmbeddingPart TextPart(std::string value) {
  return {ext::EmbeddingPart::Type::kText, std::move(value)};
}
ext::EmbeddingPart ImagePart(std::string value) {
  return {ext::EmbeddingPart::Type::kImage, std::move(value)};
}
ext::EmbeddingInput Input(std::vector<ext::EmbeddingPart> parts) {
  return ext::EmbeddingInput{std::move(parts)};
}

/// Records every sequence and answers with a fixed vector or status.
class StubEncoder final : public Encoder {
public:
  EncodeStatus next_status{EncodeStatus::kOk};
  bool lose_device_on_failure{false};
  float fill{2.0F};
  std::vector<Sequence> seen;

  EncodeStatus Encode(const Sequence& sequence,
                      const CancellationCheck& is_cancelled, EncodeOutput* out,
                      const Taps* /*taps*/, std::string* error) override {
    seen.push_back(sequence);
    if (is_cancelled && is_cancelled()) {
      return EncodeStatus::kCancelled;
    }
    if (next_status != EncodeStatus::kOk) {
      if (error != nullptr) {
        *error = "stub failure";
      }
      if (lose_device_on_failure) {
        lost_ = true;
      }
      return next_status;
    }
    out->last_hidden.assign(kHiddenSize, fill);
    out->last_hidden[0] = fill * 3.0F;
    out->tokens = sequence.ids.size();
    return EncodeStatus::kOk;
  }
  [[nodiscard]] std::size_t ResidentBytes() const override { return 0; }
  [[nodiscard]] bool device_lost() const override { return lost_; }

private:
  bool lost_{false};
};

double Norm(const std::vector<float>& values) {
  double sum = 0;
  for (const float v : values) {
    sum += static_cast<double>(v) * v;
  }
  return std::sqrt(sum);
}

// ---- Rules that need no tokenizer -----------------------------------------

void TestImageBudget() {
  Check(ImageMaxPixels(1800, ext::kDefaultImageSoftTokens) == 1800 * 1024,
        "default budget is the checkpoint's 1800 tokens");
  Check(ImageMaxPixels(1800, 70) == 70 * 1024, "request 70 lowers the budget");
  Check(ImageMaxPixels(1800, 1120) == 1120 * 1024,
        "request 1120 lowers 1800");
  Check(ImageMaxPixels(100, 1120) == 100 * 1024,
        "a request never raises the served bound");
  Check(ImageMaxPixels(100, ext::kDefaultImageSoftTokens) == 100 * 1024,
        "the host default keeps the served bound");
  Check(ImageMaxPixels(100, 70) == 70 * 1024, "request below the served bound");
  Check(ImageMaxPixels(5000, 280) == 1800 * 1024,
        "the served bound is clamped to the checkpoint's");
  Check(ImageMaxPixels(1, 280) == 4 * 1024, "the bound is at least min_pixels");
}

void TestStatusMapping() {
  Check(ToEmbeddingStatus(EncodeStatus::kOk) == Status::kOk, "ok");
  Check(ToEmbeddingStatus(EncodeStatus::kInvalidInput) == Status::kInvalidInput,
        "invalid input");
  Check(ToEmbeddingStatus(EncodeStatus::kCancelled) == Status::kCancelled,
        "cancelled");
  Check(ToEmbeddingStatus(EncodeStatus::kDeviceLost) == Status::kDeviceLost,
        "device lost");
  Check(ToEmbeddingStatus(EncodeStatus::kOutOfMemory) == Status::kFailed,
        "out of memory is a failure, not a lost device");
  Check(ToEmbeddingStatus(EncodeStatus::kFailed) == Status::kFailed, "failed");
}

void TestHostPromptSplit() {
  const std::vector<std::string> prompts{std::string(kDefaultPrompt)};
  Check(SplitHostPrompt({TextPart(std::string(kDefaultPrompt)), TextPart("x")},
                        prompts) == std::optional<std::size_t>{0},
        "a prompt part followed by content is the host's prefix");
  Check(SplitHostPrompt(
            {TextPart(std::string(kDefaultPrompt)), ImagePart("data:")},
            prompts)
            .has_value(),
        "a prompt part before an image is the host's prefix");
  Check(!SplitHostPrompt({TextPart(std::string(kDefaultPrompt))}, prompts)
             .has_value(),
        "a one-part input equal to the prompt stays content");
  Check(!SplitHostPrompt({TextPart("other"), TextPart("x")}, prompts)
             .has_value(),
        "other text is content");
  Check(!SplitHostPrompt(
             {ImagePart(std::string(kDefaultPrompt)), TextPart("x")}, prompts)
             .has_value(),
        "an image part is never a prompt");
  Check(!SplitHostPrompt({TextPart(std::string(kDefaultPrompt)), TextPart("x")},
                         {})
             .has_value(),
        "no checkpoint prompts, no split");
}

void TestNormalize() {
  std::vector<float> v{3.0F, 4.0F};
  Check(NormalizeL2(&v) && std::abs(v[0] - 0.6F) < 1e-7F &&
            std::abs(v[1] - 0.8F) < 1e-7F,
        "3,4 normalises to 0.6,0.8");
  std::vector<float> zero(8, 0.0F);
  Check(!NormalizeL2(&zero), "a zero vector has no direction");
  std::vector<float> nan{1.0F, std::numeric_limits<float>::quiet_NaN()};
  Check(!NormalizeL2(&nan), "NaN is refused");
  std::vector<float> inf{1.0F, std::numeric_limits<float>::infinity()};
  Check(!NormalizeL2(&inf), "infinity is refused");
  std::vector<float> empty;
  Check(!NormalizeL2(&empty), "empty is refused");
}

void TestCheckpointPrompts() {
  ScratchDir dir;
  CheckpointPrompts prompts;
  std::string error;
  Check(ReadCheckpointPrompts(dir.path(), &prompts, &error),
        "missing file is fine: " + error);
  Check(prompts.default_instruction == text::kDefaultEmbeddingInstruction &&
            prompts.values.empty(),
        "missing file gives the built-in default");

  const auto file = dir.path() / "config_sentence_transformers.json";
  // The checkpoint's own file (pinned revision 2c456551).
  WriteFile(file, R"({"__version__": {"sentence_transformers": "5.4.0"},
    "default_prompt_name": "default", "model_type": "SentenceTransformer",
    "prompts": {"default": "Represent the user's input."},
    "similarity_fn_name": "cosine"})");
  Check(ReadCheckpointPrompts(dir.path(), &prompts, &error),
        "checkpoint file: " + error);
  Check(prompts.default_instruction == kDefaultPrompt &&
            prompts.values == std::vector<std::string>{std::string(kDefaultPrompt)},
        "checkpoint file gives its default prompt");

  WriteFile(file, R"({"default_prompt_name": "query",
    "prompts": {"default": "A.", "query": "Find the passage."}})");
  Check(ReadCheckpointPrompts(dir.path(), &prompts, &error) &&
            prompts.default_instruction == "Find the passage." &&
            prompts.values.size() == 2,
        "default_prompt_name picks its prompt");

  WriteFile(file, R"({"prompts": {"default": "A."}})");
  Check(ReadCheckpointPrompts(dir.path(), &prompts, &error) &&
            prompts.default_instruction == text::kDefaultEmbeddingInstruction,
        "no default_prompt_name keeps the built-in default");

  WriteFile(file, R"({"default_prompt_name": "x", "prompts": {"default": "A."}})");
  Check(!ReadCheckpointPrompts(dir.path(), &prompts, &error) &&
            testing::Contains(error, "'x'"),
        "an unknown default_prompt_name is an error");
  WriteFile(file, R"({"prompts": {"default": 3}})");
  Check(!ReadCheckpointPrompts(dir.path(), &prompts, &error),
        "a non-string prompt is an error");
  WriteFile(file, R"({"prompts": ["a"]})");
  Check(!ReadCheckpointPrompts(dir.path(), &prompts, &error),
        "prompts must be an object");
  WriteFile(file, R"([1, 2])");
  Check(!ReadCheckpointPrompts(dir.path(), &prompts, &error),
        "the file must hold an object");
  WriteFile(file, R"({"prompts": )");
  Check(!ReadCheckpointPrompts(dir.path(), &prompts, &error),
        "malformed JSON is an error");
}

void TestSettings() {
  CheckpointPrompts prompts;
  prompts.default_instruction = "From the checkpoint.";
  prompts.values = {"From the checkpoint."};
  Settings settings;
  std::string error;
  Check(SettingsFromOptions({}, prompts, &settings, &error),
        "no options: " + error);
  Check(settings.instruction == "From the checkpoint." &&
            settings.max_image_tokens == kCheckpointMaxImageTokens &&
            settings.checkpoint_prompts == prompts.values,
        "defaults come from the checkpoint");

  ext::ParsedOptions options;
  options.emplace(std::string(kInstructionOption),
                  ext::OptionValue{std::string("Find similar receipts")});
  options.emplace(std::string(kMaxImageTokensOption),
                  ext::OptionValue{std::int64_t{256}});
  Check(SettingsFromOptions(options, prompts, &settings, &error),
        "valid options: " + error);
  Check(settings.instruction == "Find similar receipts" &&
            settings.max_image_tokens == 256,
        "options override the defaults");

  for (const std::int64_t bad : {std::int64_t{0}, std::int64_t{3},
                                 std::int64_t{1801}, std::int64_t{-5}}) {
    ext::ParsedOptions wrong;
    wrong.emplace(std::string(kMaxImageTokensOption), ext::OptionValue{bad});
    Check(!SettingsFromOptions(wrong, prompts, &settings, &error) &&
              testing::Contains(error, std::string(kMaxImageTokensOption)),
          "max image tokens " + std::to_string(bad) + " is refused");
  }
  ext::ParsedOptions blank;
  blank.emplace(std::string(kInstructionOption),
                ext::OptionValue{std::string(" \t")});
  Check(!SettingsFromOptions(blank, prompts, &settings, &error),
        "a blank instruction is refused");

  // --qwen3-vl-weights: default follows the model's constant, both values,
  // a bad value names both, and the runner reports the id it serves under.
  {
    Settings by_default;
    Check(SettingsFromOptions({}, prompts, &by_default, &error), "weights default: " + error);
    Check(by_default.weights_q8 == qwen3_vl_retrieval::kEmbeddingQ8Default,
          "no option follows the default constant");
    for (const bool want : {true, false}) {
      ext::ParsedOptions weights;
      weights.emplace(std::string(kWeightsOption),
                      ext::OptionValue{std::string(want ? "q8_0" : "bf16")});
      Settings chosen;
      Check(SettingsFromOptions(weights, prompts, &chosen, &error), "weights option: " + error);
      Check(chosen.weights_q8 == want, "the option decides the weights");
    }
    ext::ParsedOptions bad;
    bad.emplace(std::string(kWeightsOption),
                ext::OptionValue{std::string("q4_0")});
    Settings refused;
    Check(!SettingsFromOptions(bad, prompts, &refused, &error) &&
              testing::Contains(error, "q8_0") &&
              testing::Contains(error, "bf16"),
          "a bad weights value names q8_0 and bf16: " + error);
  }
  {
    Settings q8;
    q8.weights_q8 = true;
    Settings bf;
    Check(Runner(nullptr, std::make_unique<StubEncoder>(), q8).ModelId() ==
              "qwen3-vl-embedding-8b-q8",
          "Q8 runner reports the -q8 id");
    Check(Runner(nullptr, std::make_unique<StubEncoder>(), bf).ModelId() ==
              "qwen3-vl-embedding-8b",
          "BF16 runner reports the 0.1.0 id");
  }
}

// ---- The runner (needs the tokenizer) -------------------------------------

struct Fixture {
  StubEncoder* stub{nullptr};
  std::unique_ptr<Runner> runner;
};

Fixture MakeRunner(const std::string& model_dir, Settings settings) {
  std::string error;
  auto tokenizer = text::Tokenizer::Load(model_dir, &error);
  Check(tokenizer != nullptr, "tokenizer: " + error);
  auto stub = std::make_unique<StubEncoder>();
  Fixture fixture;
  fixture.stub = stub.get();
  fixture.runner = std::make_unique<Runner>(std::move(tokenizer),
                                            std::move(stub), std::move(settings));
  return fixture;
}

Settings DefaultSettings() {
  Settings settings;
  settings.instruction = std::string(kDefaultPrompt);
  settings.checkpoint_prompts = {std::string(kDefaultPrompt)};
  return settings;
}

std::vector<std::uint32_t> ExpectedIds(const text::Tokenizer& tokenizer,
                                       std::string_view instruction,
                                       std::vector<text::Part> parts,
                                       bool truncate = false) {
  text::BuildOptions options;
  options.truncate = truncate;
  const auto built =
      text::BuildEmbeddingSequence(tokenizer, instruction, parts, options);
  Check(built.status == text::BuildStatus::kOk, "expected ids: " + built.error);
  return built.sequence.ids;
}

std::string LongText(std::size_t words) {
  std::string text;
  for (std::size_t i = 0; i < words; ++i) {
    text += " word";
    text += std::to_string(i % 97);
  }
  return text;
}

void TestRunnerText(const std::string& model_dir) {
  auto f = MakeRunner(model_dir, DefaultSettings());
  const auto& tokenizer = f.runner->tokenizer();
  ext::EmbeddingBatch batch;
  std::string error;
  const Status status = f.runner->EmbedInputs(
      {Input({TextPart("A cat is sleeping on the warm windowsill.")}),
       Input({TextPart("Stock "), TextPart("markets fell.")})},
      {}, &batch, &error);
  Check(status == Status::kOk, "two text inputs: " + error);
  Check(batch.embeddings.size() == 2 && batch.token_counts.size() == 2,
        "one embedding and one count per input");
  Check(f.stub->seen.size() == 2, "one forward per input");
  const auto first = ExpectedIds(
      tokenizer, kDefaultPrompt,
      {text::Part::Text("A cat is sleeping on the warm windowsill.")});
  Check(f.stub->seen[0].ids == first, "input 0 prompt ids");
  // Reference ids of case t01_cat (tests/fixtures/reference/embedding).
  Check(first.size() == 30 && first.front() == 151644 &&
            first.back() == 151643,
        "t01_cat: 30 ids from <|im_start|> to <|endoftext|>");
  Check(f.stub->seen[1].ids ==
            ExpectedIds(tokenizer, kDefaultPrompt,
                        {text::Part::Text("Stock markets fell.")}),
        "adjacent text parts are concatenated without a separator");
  Check(batch.token_counts[0] == first.size(), "token count is the sequence");
  for (const auto& embedding : batch.embeddings) {
    Check(embedding.size() == kHiddenSize &&
              std::abs(Norm(embedding) - 1.0) < 1e-6,
          "embeddings are 4096 wide and unit norm");
  }
  Check(batch.queue_ms >= 0.0, "queue time is reported");
  Check(f.stub->seen[0].images.empty() && f.stub->seen[0].image_rows.empty(),
        "text input has no images");

  // Empty input: the prompt says NULL.
  f.stub->seen.clear();
  Check(f.runner->EmbedInputs({Input({})}, {}, &batch, &error) == Status::kOk,
        "an empty input is served: " + error);
  Check(f.stub->seen[0].ids == ExpectedIds(tokenizer, kDefaultPrompt, {}),
        "empty input prompt");
}

void TestRunnerInstruction(const std::string& model_dir) {
  Settings settings = DefaultSettings();
  settings.instruction = "Retrieve code snippets that solve the problem";
  auto f = MakeRunner(model_dir, settings);
  const auto& tokenizer = f.runner->tokenizer();
  ext::EmbeddingBatch batch;
  std::string error;
  Check(f.runner->EmbedInputs({Input({TextPart("def add(a, b): return a + b")})},
                              {}, &batch, &error) == Status::kOk,
        "served instruction: " + error);
  Check(f.stub->seen.back().ids ==
            ExpectedIds(tokenizer, "Retrieve code snippets that solve the problem.",
                        {text::Part::Text("def add(a, b): return a + b")}),
        "the served instruction gets its final period");

  // The host's prompt_name prefix: the prompt becomes the instruction.
  Check(f.runner->EmbedInputs({Input({TextPart(std::string(kDefaultPrompt)),
                                      TextPart("hello")})},
                              {}, &batch, &error) == Status::kOk,
        "host prompt prefix: " + error);
  Check(f.stub->seen.back().ids ==
            ExpectedIds(tokenizer, kDefaultPrompt, {text::Part::Text("hello")}),
        "a prompt_name prefix is the instruction, not user text");
  Check(batch.token_counts[0] == f.stub->seen.back().ids.size(),
        "token count after the prefix is removed");

  // A call-level instruction (golden test hook) wins and is not split.
  CallOptions call;
  call.instruction = "Is this sentence a positive review?";
  Check(f.runner->Embed({Input({TextPart("Great film.")})}, {}, &batch, &error,
                        {}, call) == Status::kOk,
        "call instruction: " + error);
  Check(f.stub->seen.back().ids ==
            ExpectedIds(tokenizer, "Is this sentence a positive review?",
                        {text::Part::Text("Great film.")}),
        "the call instruction is used as given (ends in punctuation)");
}

void TestRunnerMedia(const std::string& model_dir) {
  auto f = MakeRunner(model_dir, DefaultSettings());
  ext::EmbeddingBatch batch;
  std::string error;

  Check(f.runner->EmbedInputs(
            {Input({TextPart("x")}),
             Input({{ext::EmbeddingPart::Type::kAudio, "data:audio/wav;base64,"}})},
            {}, &batch, &error) == Status::kInvalidAudioInput,
        "audio parts are refused");
  Check(f.stub->seen.empty(), "no forward runs for a refused request");
  Check(f.runner->EmbedInputs(
            {Input({{ext::EmbeddingPart::Type::kVideo, "data:video/mp4;base64,"}})},
            {}, &batch, &error) == Status::kInvalidVideoInput,
        "video parts are refused");
  Check(f.runner->EmbedInputs({Input({ImagePart("/etc/hostname")})}, {}, &batch,
                              &error) == Status::kInvalidInput,
        "a path is not an image source");
  Check(testing::Contains(error, "input 0"), "the error names the input");
  Check(f.runner->EmbedInputs({Input({ImagePart("data:image/png;base64,AAAA")})},
                              {}, &batch, &error) == Status::kInvalidInput,
        "undecodable bytes are refused");
  Check(f.runner->EmbedInputs({Input({ImagePart("")})}, {}, &batch, &error) ==
            Status::kInvalidInput,
        "an empty image part is refused");
  Check(f.stub->seen.empty(), "no forward ran for refused images");

  // Tier A image: 96x64 stays 96x64 -> grid 4x6 -> 2x3 = 6 tokens.
  const std::string checker = PngDataUrl("checker_96x64.png");
  Check(f.runner->EmbedInputs({Input({ImagePart(checker), TextPart("A checker.")})},
                              {}, &batch, &error) == Status::kOk,
        "image + text: " + error);
  const Sequence& seq = f.stub->seen.back();
  Check(seq.images.size() == 1 && seq.images[0].grid_h == 4 &&
            seq.images[0].grid_w == 6 && seq.image_rows.size() == 6 &&
            seq.images[0].patches.size() == 24 * kPatchFloats,
        "checker image: grid 4x6, 6 image tokens");
  Check(std::count(seq.ids.begin(), seq.ids.end(), kImagePadId) == 6,
        "six image pads");
  Check(seq.positions.size() == seq.ids.size(), "one position per id");
  Check(batch.token_counts[0] == seq.ids.size(), "image input token count");

  // Request budget: 640x480 is 300 tokens at full size; 70 lowers it.
  const std::string page = PngDataUrl("text_640x480.png");
  Check(f.runner->EmbedInputs({Input({ImagePart(page)})}, {}, &batch, &error) ==
            Status::kOk,
        "full-size page: " + error);
  Check(f.stub->seen.back().image_rows.size() == 300,
        "640x480 is 300 tokens at the default budget");
  ext::EmbeddingRequestOptions small;
  small.image_soft_tokens = 70;
  Check(f.runner->EmbedInputs({Input({ImagePart(page)})}, {}, &batch, &error,
                              small) == Status::kOk,
        "budget 70: " + error);
  Check(f.stub->seen.back().image_rows.size() <= 70 &&
            f.stub->seen.back().image_rows.size() >= 50,
        "a request budget of 70 lowers the image tokens to at most 70");

  // Served budget.
  Settings settings = DefaultSettings();
  settings.max_image_tokens = 16;
  auto g = MakeRunner(model_dir, settings);
  Check(g.runner->EmbedInputs({Input({ImagePart(page)})}, {}, &batch, &error) ==
            Status::kOk,
        "served budget 16: " + error);
  Check(g.stub->seen.back().image_rows.size() <= 16,
        "--qwen3-vl-max-image-tokens bounds every image");

  // 33 images in one input.
  std::vector<ext::EmbeddingPart> many(33, ImagePart(checker));
  f.stub->seen.clear();
  Check(f.runner->EmbedInputs({Input(many)}, {}, &batch, &error) ==
            Status::kInvalidInput,
        "33 images are refused");
  Check(f.stub->seen.empty(), "no forward for 33 images");
}

void TestRunnerLimits(const std::string& model_dir) {
  auto f = MakeRunner(model_dir, DefaultSettings());
  ext::EmbeddingBatch batch;
  std::string error;
  const std::string long_text = LongText(9000);
  Check(f.runner->EmbedInputs({Input({TextPart("short")}),
                               Input({TextPart(long_text)})},
                              {}, &batch, &error) == Status::kInputTooLong,
        "a prompt over 8192 tokens without truncate is too long");
  Check(batch.failed_index == 1, "failed_index names the long input");
  Check(f.stub->seen.empty(), "text inputs are checked before any forward");

  ext::EmbeddingRequestOptions truncate;
  truncate.truncate = true;
  Check(f.runner->EmbedInputs({Input({TextPart(long_text)})}, {}, &batch,
                              &error, truncate) == Status::kOk,
        "truncate keeps the head: " + error);
  Check(batch.token_counts[0] == text::kMaxTokens &&
            f.stub->seen.back().ids.back() == 151643,
        "truncated to 8192 ids ending with <|endoftext|>");

  // An image whose span the cut would touch is refused even with truncate.
  const std::string checker = PngDataUrl("checker_96x64.png");
  f.stub->seen.clear();
  Check(f.runner->EmbedInputs({Input({TextPart(long_text), ImagePart(checker)})},
                              {}, &batch, &error, truncate) ==
            Status::kInputTooLong,
        "truncation never cuts an image");
  Check(batch.failed_index == 0 && f.stub->seen.empty(),
        "image input refused before its forward");
}

void TestRunnerStatuses(const std::string& model_dir) {
  ext::EmbeddingBatch batch;
  std::string error;
  {
    auto f = MakeRunner(model_dir, DefaultSettings());
    Check(f.runner->EmbedInputs({Input({TextPart("x")})}, [] { return true; },
                                &batch, &error) == Status::kCancelled,
          "cancelled before the forward");
    Check(f.stub->seen.empty(), "no forward after cancellation");
    f.stub->next_status = EncodeStatus::kCancelled;
    Check(f.runner->EmbedInputs({Input({TextPart("x")})}, {}, &batch, &error) ==
              Status::kCancelled,
          "engine cancellation");
    f.stub->next_status = EncodeStatus::kOutOfMemory;
    Check(f.runner->EmbedInputs({Input({TextPart("x")})}, {}, &batch, &error) ==
              Status::kFailed,
          "out of memory is kFailed");
    Check(!f.runner->device_lost(), "out of memory keeps the device");
    f.stub->next_status = EncodeStatus::kInvalidInput;
    Check(f.runner->EmbedInputs({Input({TextPart("x")})}, {}, &batch, &error) ==
              Status::kInvalidInput,
          "engine refusal is invalid input");
    f.stub->next_status = EncodeStatus::kFailed;
    Check(f.runner->EmbedInputs({Input({TextPart("x")})}, {}, &batch, &error) ==
              Status::kFailed &&
              testing::Contains(error, "stub failure"),
          "engine failure is kFailed with its message");
    f.stub->next_status = EncodeStatus::kOk;
    f.stub->fill = std::numeric_limits<float>::quiet_NaN();
    Check(f.runner->EmbedInputs({Input({TextPart("x")})}, {}, &batch, &error) ==
              Status::kFailed,
          "a non-finite output is kFailed");
  }
  {
    auto f = MakeRunner(model_dir, DefaultSettings());
    f.stub->next_status = EncodeStatus::kDeviceLost;
    f.stub->lose_device_on_failure = true;
    Check(f.runner->EmbedInputs({Input({TextPart("x")})}, {}, &batch, &error) ==
              Status::kDeviceLost,
          "device lost");
    Check(f.runner->device_lost(), "device lost is sticky");
    f.stub->next_status = EncodeStatus::kOk;
    const std::size_t forwards = f.stub->seen.size();
    Check(f.runner->EmbedInputs({Input({TextPart("x")})}, {}, &batch, &error) ==
              Status::kDeviceLost,
          "a lost runner refuses at once");
    Check(f.stub->seen.size() == forwards, "no forward on a lost device");
  }
}

}  // namespace

int main() {
  qwen3_vl_retrieval::testing::TestName() = "embedding_runner";
  TestImageBudget();
  TestStatusMapping();
  TestHostPromptSplit();
  TestNormalize();
  TestCheckpointPrompts();
  TestSettings();
  const char* model = std::getenv("QWEN3_VL_EMBEDDING_MODEL");
  if (model == nullptr || *model == '\0' ||
      !std::filesystem::exists(std::filesystem::path(model) / "tokenizer.json")) {
    std::cout << "embedding_runner: rules passed; runner checks SKIPPED "
                 "(set QWEN3_VL_EMBEDDING_MODEL to a directory with the "
                 "checkpoint's tokenizer files)\n";
    return 0;
  }
  TestRunnerText(model);
  TestRunnerInstruction(model);
  TestRunnerMedia(model);
  TestRunnerLimits(model);
  TestRunnerStatuses(model);
  std::cout << "embedding_runner: passed (rules and runner)\n";
  return 0;
}

// CPU test of the qwen3-vl-reranker runner with a stub in place of the
// engine: part handling, instruction selection, truncation, status mapping,
// the order of results and the score from the yes/no head.
//
// The rules that need no tokenizer always run (they are decided before any
// text is tokenized). The rest needs the reranker checkpoint's tokenizer
// files: with QWEN3_VL_RERANKER_MODEL set to a directory holding them (the
// full checkpoint or only its small files) those checks run too; without it
// they are reported as skipped and the test still passes on the rest.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/rerank.hpp>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/config.hpp"
#include "src/engine/engine.hpp"
#include "src/image/preprocess.hpp"
#include "src/rerank/head.hpp"
#include "src/rerank/runner.hpp"
#include "src/text/prompt.hpp"
#include "src/text/tokenizer.hpp"
#include "tests/support.hpp"

namespace {

using namespace qwen3_vl_retrieval;
using namespace qwen3_vl_retrieval::rerank;
using qwen3_vl_retrieval::testing::Check;
using qwen3_vl_retrieval::testing::Contains;
using qwen3_vl_retrieval::testing::FixtureDir;
using qwen3_vl_retrieval::testing::ReadFile;
namespace ext = gufo::ext;
using Status = ext::RerankStatus;
using Part = ext::EmbeddingPart;

std::string Base64(const std::string& bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  std::uint32_t buffer = 0;
  int bits = 0;
  for (const char c : bytes) {
    buffer = (buffer << 8) | static_cast<unsigned char>(c);
    bits += 8;
    while (bits >= 6) {
      bits -= 6;
      out += kAlphabet[(buffer >> bits) & 63];
    }
  }
  if (bits > 0) {
    out += kAlphabet[(buffer << (6 - bits)) & 63];
  }
  while (out.size() % 4 != 0) {
    out += '=';
  }
  return out;
}

std::string PngDataUrl(const std::string& name) {
  return "data:image/png;base64," +
         Base64(ReadFile(FixtureDir() / "cases" / "images" / name));
}

Part TextPart(std::string value) { return {Part::Type::kText, std::move(value)}; }
Part ImagePart(std::string value) { return {Part::Type::kImage, std::move(value)}; }
ext::RerankInput Input(std::vector<Part> parts) {
  return ext::RerankInput{std::move(parts)};
}

/// The head of the tests: w = e0, so the score is sigmoid(hidden[0]).
Head UnitHead() {
  std::vector<std::uint16_t> yes(kHiddenSize, 0);
  std::vector<std::uint16_t> no(kHiddenSize, 0);
  yes[0] = 0x3F80;  // 1.0
  Head head;
  std::string error;
  Check(Head::FromBf16Rows(LogitScore{9693, 2152}, yes, no, &head, &error),
        "unit head: " + error);
  return head;
}

/// Records every sequence; hidden[0] is the next entry of `logits` (0 when
/// they run out), or a status.
class StubEncoder final : public Encoder {
 public:
  EncodeStatus next_status{EncodeStatus::kOk};
  bool lose_device_on_failure{false};
  std::vector<float> logits;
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
    out->last_hidden.assign(kHiddenSize, 0.0F);
    out->last_hidden[0] = seen.size() <= logits.size() ? logits[seen.size() - 1] : 0.0F;
    out->tokens = sequence.ids.size();
    return EncodeStatus::kOk;
  }
  [[nodiscard]] std::size_t ResidentBytes() const override { return 0; }
  [[nodiscard]] bool device_lost() const override { return lost_; }

 private:
  bool lost_{false};
};

struct Fixture {
  StubEncoder* stub{nullptr};
  std::unique_ptr<Runner> runner;
};

Fixture MakeRunner(std::unique_ptr<text::Tokenizer> tokenizer,
                   Settings settings = {}) {
  auto stub = std::make_unique<StubEncoder>();
  Fixture fixture;
  fixture.stub = stub.get();
  fixture.runner = std::make_unique<Runner>(std::move(tokenizer),
                                            std::move(stub), UnitHead(), settings);
  return fixture;
}

Fixture MakeRunner(const std::string& model_dir, Settings settings = {}) {
  std::string error;
  auto tokenizer = text::Tokenizer::Load(model_dir, &error);
  Check(tokenizer != nullptr, "tokenizer: " + error);
  return MakeRunner(std::move(tokenizer), settings);
}

float Sigmoid(float x) { return 1.0F / (1.0F + std::exp(-x)); }

// ---- Rules that need no tokenizer -----------------------------------------

void TestStatusMapping() {
  Check(ToRerankStatus(EncodeStatus::kOk) == Status::kOk, "ok");
  Check(ToRerankStatus(EncodeStatus::kInvalidInput) == Status::kInvalidInput,
        "invalid input");
  Check(ToRerankStatus(EncodeStatus::kCancelled) == Status::kCancelled,
        "cancelled");
  Check(ToRerankStatus(EncodeStatus::kDeviceLost) == Status::kDeviceLost,
        "device lost");
  Check(ToRerankStatus(EncodeStatus::kOutOfMemory) == Status::kFailed,
        "out of memory is a failure, not a lost device");
  Check(ToRerankStatus(EncodeStatus::kFailed) == Status::kFailed, "failed");
}

void TestSettings() {
  Settings settings;
  std::string error;
  Check(SettingsFromOptions({}, &settings, &error) &&
            settings.max_image_tokens == 1280,
        "the default is the reranker checkpoint's 1280: " + error);
  ext::ParsedOptions options;
  options.emplace(std::string(kMaxImageTokensOption),
                  ext::OptionValue{std::int64_t{256}});
  Check(SettingsFromOptions(options, &settings, &error) &&
            settings.max_image_tokens == 256,
        "the option sets the bound: " + error);
  for (const std::int64_t bad : {std::int64_t{0}, std::int64_t{3},
                                 std::int64_t{1281}, std::int64_t{1800},
                                 std::int64_t{-5}}) {
    ext::ParsedOptions wrong;
    wrong.emplace(std::string(kMaxImageTokensOption), ext::OptionValue{bad});
    Check(!SettingsFromOptions(wrong, &settings, &error) &&
              Contains(error, std::string(kMaxImageTokensOption)),
          "max image tokens " + std::to_string(bad) + " is refused");
  }
  for (const std::int64_t good : {std::int64_t{4}, std::int64_t{1280}}) {
    ext::ParsedOptions edge;
    edge.emplace(std::string(kMaxImageTokensOption), ext::OptionValue{good});
    Check(SettingsFromOptions(edge, &settings, &error) &&
              settings.max_image_tokens == good,
          "max image tokens " + std::to_string(good) + " is accepted");
  }

  // --qwen3-vl-weights: default follows the model's constant, both values,
  // a bad value names both, and the runner reports the id it serves under.
  {
    Settings by_default;
    Check(SettingsFromOptions({}, &by_default, &error), "weights default: " + error);
    Check(by_default.weights_q8 == qwen3_vl_retrieval::kRerankerQ8Default,
          "no option follows the default constant");
    for (const bool want : {true, false}) {
      ext::ParsedOptions weights;
      weights.emplace(std::string(kWeightsOption),
                      ext::OptionValue{std::string(want ? "q8_0" : "bf16")});
      Settings chosen;
      Check(SettingsFromOptions(weights, &chosen, &error), "weights option: " + error);
      Check(chosen.weights_q8 == want, "the option decides the weights");
    }
    ext::ParsedOptions bad;
    bad.emplace(std::string(kWeightsOption),
                ext::OptionValue{std::string("q4_0")});
    Settings refused;
    Check(!SettingsFromOptions(bad, &refused, &error) &&
              testing::Contains(error, "q8_0") &&
              testing::Contains(error, "bf16"),
          "a bad weights value names q8_0 and bf16: " + error);
  }
  {
    Settings q8;
    q8.weights_q8 = true;
    Check(MakeRunner(std::unique_ptr<text::Tokenizer>(), q8).runner->ModelId() ==
              "qwen3-vl-reranker-8b-q8",
          "Q8 runner reports the -q8 id");
    Check(MakeRunner(std::unique_ptr<text::Tokenizer>(), Settings{})
                  .runner->ModelId() == "qwen3-vl-reranker-8b",
          "BF16 runner reports the 0.1.0 id");
  }
}

// Decided before any tokenization: a runner without a tokenizer is enough.
void TestEarlyRules() {
  auto f = MakeRunner(std::unique_ptr<text::Tokenizer>());
  Check(f.runner->ModelId() == "qwen3-vl-reranker-8b", "model id");
  ext::RerankScores scores;
  std::string error;
  const ext::RerankInput query = Input({TextPart("q")});
  const std::vector<ext::RerankInput> docs{Input({TextPart("a")}),
                                           Input({TextPart("b")})};

  Check(f.runner->Rerank(Input({{Part::Type::kAudio, "x"}}), docs, {}, &scores,
                         &error) == Status::kUnsupportedInput &&
            Contains(error, "audio") && Contains(error, "query"),
        "an audio query part names the kind: " + error);
  Check(f.runner->Rerank(query,
                         std::vector<ext::RerankInput>{
                             Input({TextPart("a")}),
                             Input({TextPart("b"), {Part::Type::kVideo, "v"}})},
                         {}, &scores, &error) == Status::kUnsupportedInput &&
            Contains(error, "video") && Contains(error, "document 1"),
        "a video document part names the kind and the document: " + error);
  Check(f.runner->Rerank(query, std::vector<ext::RerankInput>{}, {}, &scores,
                         &error) == Status::kInvalidInput,
        "no documents");
  Check(f.stub->seen.empty(), "nothing ran");

  // More than 32 images in one input.
  std::vector<Part> many(33, ImagePart("data:image/png;base64,"));
  Check(f.runner->Rerank(Input(many), docs, {}, &scores, &error) ==
                Status::kInvalidInput &&
            Contains(error, "32"),
        "33 images in the query: " + error);
  Check(f.runner->Rerank(query, std::vector<ext::RerankInput>{Input(many)}, {},
                         &scores, &error) == Status::kInvalidInput &&
            Contains(error, "document 0"),
        "33 images in a document: " + error);
}

// ---- The runner (needs the tokenizer) -------------------------------------

std::vector<std::uint32_t> ExpectedIds(const text::Tokenizer& tokenizer,
                                       std::optional<std::string_view> instruction,
                                       std::vector<text::Part> query,
                                       std::vector<text::Part> document,
                                       bool truncate = false) {
  text::BuildOptions options;
  options.truncate = truncate;
  const auto built = text::BuildRerankSequence(tokenizer, instruction, query,
                                               document, options);
  Check(built.status == text::BuildStatus::kOk, "expected ids: " + built.error);
  return built.sequence.ids;
}

void TestOrderAndScores(const std::string& model_dir) {
  auto f = MakeRunner(model_dir);
  f.stub->logits = {2.0F, -1.0F, 0.5F};
  const ext::RerankInput query = Input({TextPart("How do I bake bread?")});
  const std::vector<ext::RerankInput> docs{
      Input({TextPart("Mix flour and water.")}),
      Input({TextPart("The Roman Republic.")}),
      Input({TextPart("")})};
  ext::RerankScores scores;
  std::string error;
  Check(f.runner->Rerank(query, docs, {}, &scores, &error) == Status::kOk,
        "rerank: " + error);
  Check(scores.scores.size() == 3 && scores.token_counts.size() == 3,
        "one score and one count per document");
  Check(std::fabs(scores.scores[0] - Sigmoid(2.0F)) < 1e-6F &&
            std::fabs(scores.scores[1] - Sigmoid(-1.0F)) < 1e-6F &&
            std::fabs(scores.scores[2] - Sigmoid(0.5F)) < 1e-6F,
        "scores are sigmoid of the logit, in document order");
  Check(f.stub->seen.size() == 3, "one forward per document");
  const text::Tokenizer& tokenizer = f.runner->tokenizer();
  for (std::size_t i = 0; i < docs.size(); ++i) {
    const auto expected = ExpectedIds(
        tokenizer, std::nullopt, {text::Part::Text("How do I bake bread?")},
        {text::Part::Text(docs[i].content[0].value)});
    Check(f.stub->seen[i].ids == expected,
          "document " + std::to_string(i) + " sequence is the built prompt");
    Check(scores.token_counts[i] == expected.size(),
          "token count is the sequence length");
    Check(f.stub->seen[i].positions.size() == expected.size() &&
              f.stub->seen[i].images.empty(),
          "text sequence has positions and no images");
  }
  Check(f.stub->seen[2].ids.size() < f.stub->seen[0].ids.size(),
        "an empty document is the short NULL prompt");
  // The default instruction is in the first prompt.
  const auto default_ids = ExpectedIds(
      tokenizer, std::string_view(text::kDefaultRerankInstruction),
      {text::Part::Text("How do I bake bread?")},
      {text::Part::Text("Mix flour and water.")});
  Check(default_ids == f.stub->seen[0].ids,
        "no instruction is the default instruction");
}

void TestInstruction(const std::string& model_dir) {
  auto f = MakeRunner(model_dir);
  const ext::RerankInput query = Input({TextPart("a question")});
  const std::vector<ext::RerankInput> docs{Input({TextPart("an answer")})};
  ext::RerankScores scores;
  std::string error;
  ext::RerankRequestOptions request;
  request.instruction = "Judge the answer.";
  Check(f.runner->Rerank(query, docs, {}, &scores, &error, request) ==
            Status::kOk,
        error);
  const text::Tokenizer& tokenizer = f.runner->tokenizer();
  const auto custom =
      ExpectedIds(tokenizer, std::string_view("Judge the answer."),
                  {text::Part::Text("a question")}, {text::Part::Text("an answer")});
  Check(f.stub->seen.back().ids == custom, "the request instruction is used");
  request.instruction.clear();
  Check(f.runner->Rerank(query, docs, {}, &scores, &error, request) ==
            Status::kOk,
        error);
  Check(f.stub->seen.back().ids != custom && f.stub->seen.back().ids.size() !=
                                                 custom.size(),
        "an empty instruction selects the default");
}

void TestImages(const std::string& model_dir) {
  ext::RerankScores scores;
  std::string error;
  const std::string grad = PngDataUrl("grad_224x224.png");
  const std::string checker = PngDataUrl("checker_96x64.png");
  {
    auto f = MakeRunner(model_dir);
    // Query image then text; one document with an image: the query's image
    // comes first in the sequence, the document's after it.
    const ext::RerankInput query = Input({ImagePart(grad), TextPart("what is this")});
    const std::vector<ext::RerankInput> docs{
        Input({TextPart("a gradient")}), Input({ImagePart(checker)}),
        Input({ImagePart(checker), TextPart("with text")})};
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) == Status::kOk,
          "images: " + error);
    Check(f.stub->seen.size() == 3, "three forwards");
    const Sequence& text_doc = f.stub->seen[0];
    const Sequence& image_doc = f.stub->seen[1];
    Check(text_doc.images.size() == 1 && text_doc.images[0].grid_h == 14 &&
              text_doc.images[0].grid_w == 14,
          "the 224x224 query image is a 14x14 patch grid");
    Check(image_doc.images.size() == 2 && image_doc.images[0].grid_h == 14 &&
              image_doc.images[1].grid_h == 4 && image_doc.images[1].grid_w == 6,
          "query image first, then the 96x64 document image (4x6 patches)");
    Check(image_doc.image_rows.size() == 49 + 6,
          "one pad row per merged token of both images");
    for (const Sequence& sequence : f.stub->seen) {
      std::size_t merged = 0;
      for (const VisionInput& image : sequence.images) {
        merged += image.MergedTokens();
      }
      Check(merged == sequence.image_rows.size(), "image rows match the grids");
    }
    Check(scores.token_counts[1] == image_doc.ids.size(), "count with images");
  }
  {
    // The served bound lowers the pixels of every image.
    Settings settings;
    settings.max_image_tokens = 16;
    auto f = MakeRunner(model_dir, settings);
    const ext::RerankInput query = Input({TextPart("scene")});
    const std::vector<ext::RerankInput> docs{
        Input({ImagePart(PngDataUrl("scene_500x375.png"))})};
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) == Status::kOk,
          error);
    Check(f.stub->seen.size() == 1 && f.stub->seen[0].images.size() == 1 &&
              f.stub->seen[0].images[0].MergedTokens() <= 16,
          "the served image bound applies");
  }
  {
    auto f = MakeRunner(model_dir);
    const ext::RerankInput query = Input({TextPart("q")});
    const std::vector<ext::RerankInput> docs{
        Input({TextPart("fine")}), Input({ImagePart("not an image")})};
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) ==
                  Status::kInvalidInput &&
              Contains(error, "document 1") && Contains(error, "image part"),
          "an unreadable document image names the document: " + error);
    // Documents with images are read just before their forward, so the
    // document before the refused one has run.
    Check(f.stub->seen.size() == 1, "documents before the refusal ran");
    f.stub->seen.clear();
    const ext::RerankInput bad_query = Input({ImagePart("data:image/png;base64,AAAA")});
    Check(f.runner->Rerank(bad_query, docs, {}, &scores, &error) ==
                  Status::kInvalidInput &&
              Contains(error, "the query"),
          "an unreadable query image names the query: " + error);
    Check(f.stub->seen.empty(), "no forward after a query image refusal");
  }
}

void TestLimits(const std::string& model_dir) {
  auto f = MakeRunner(model_dir);
  std::string long_text;
  for (int i = 0; i < 6000; ++i) {
    long_text += "alpha beta gamma delta ";
  }
  const ext::RerankInput query = Input({TextPart("short query")});
  const std::vector<ext::RerankInput> docs{Input({TextPart("short")}),
                                           Input({TextPart(long_text)})};
  ext::RerankScores scores;
  std::string error;
  Check(f.runner->Rerank(query, docs, {}, &scores, &error) ==
            Status::kInputTooLong,
        "an over-long document without truncate");
  Check(scores.failed_index == 1 && Contains(error, "document 1"),
        "failed_index names the document");
  Check(f.stub->seen.empty(), "text documents are checked before any forward");

  ext::RerankRequestOptions truncate;
  truncate.truncate = true;
  Check(f.runner->Rerank(query, docs, {}, &scores, &error, truncate) ==
            Status::kOk,
        "truncate: " + error);
  Check(scores.token_counts.size() == 2 && scores.token_counts[1] >= 8192 &&
            scores.token_counts[1] <= 8192 + 5,
        "a truncated pair is 8192 ids plus the 5-id tail at most");
  Check(f.stub->seen[1].ids.size() == scores.token_counts[1] &&
            f.stub->seen[1].ids.back() ==
                f.stub->seen[0].ids.back(),
        "the template tail is kept");

  // A query that fills the pair.
  const ext::RerankInput long_query = Input({TextPart(long_text)});
  f.stub->seen.clear();
  Check(f.runner->Rerank(long_query, docs, {}, &scores, &error, truncate) ==
                Status::kInvalidInput &&
            Contains(error, "no room"),
        "a query that leaves no room is invalid even with truncate: " + error);
  Check(f.runner->Rerank(long_query, docs, {}, &scores, &error) ==
                Status::kInputTooLong &&
            scores.failed_index == 0,
        "without truncate every pair is too long");
  Check(f.stub->seen.empty(), "no forward");
}

void TestStatuses(const std::string& model_dir) {
  ext::RerankScores scores;
  std::string error;
  const ext::RerankInput query = Input({TextPart("q")});
  const std::vector<ext::RerankInput> docs{Input({TextPart("a")}),
                                           Input({TextPart("b")}),
                                           Input({TextPart("c")})};
  {
    auto f = MakeRunner(model_dir);
    Check(f.runner->Rerank(query, docs, [] { return true; }, &scores, &error) ==
              Status::kCancelled,
          "cancelled before the first forward");
    Check(f.stub->seen.empty(), "no forward after cancellation");
    // Cancelled between documents: after the first forward.
    Check(f.runner->Rerank(query, docs,
                           [&f] { return !f.stub->seen.empty(); }, &scores,
                           &error) == Status::kCancelled,
          "cancelled between documents");
    Check(f.stub->seen.size() == 1, "one forward ran");
    f.stub->seen.clear();
    f.stub->next_status = EncodeStatus::kCancelled;
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) ==
              Status::kCancelled,
          "engine cancellation");
    f.stub->next_status = EncodeStatus::kOutOfMemory;
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) == Status::kFailed,
          "out of memory is kFailed");
    Check(!f.runner->device_lost(), "out of memory keeps the device");
    f.stub->next_status = EncodeStatus::kInvalidInput;
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) ==
              Status::kInvalidInput,
          "engine refusal is invalid input");
    f.stub->next_status = EncodeStatus::kFailed;
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) == Status::kFailed &&
              Contains(error, "stub failure") && Contains(error, "document 0"),
          "engine failure is kFailed with its message: " + error);
    f.stub->next_status = EncodeStatus::kOk;
    f.stub->seen.clear();  // the logits are consumed by forward number
    f.stub->logits = {std::numeric_limits<float>::infinity()};
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) == Status::kFailed &&
              Contains(error, "not finite"),
          "a non-finite logit is kFailed: " + error);
  }
  {
    auto f = MakeRunner(model_dir);
    f.stub->next_status = EncodeStatus::kDeviceLost;
    f.stub->lose_device_on_failure = true;
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) ==
              Status::kDeviceLost,
          "device lost");
    Check(f.runner->device_lost(), "device lost is sticky");
    f.stub->next_status = EncodeStatus::kOk;
    const std::size_t forwards = f.stub->seen.size();
    Check(f.runner->Rerank(query, docs, {}, &scores, &error) ==
              Status::kDeviceLost,
          "a lost runner refuses at once");
    Check(f.stub->seen.size() == forwards, "no forward on a lost device");
  }
}

// Gate G-tok for the reranker: every pair of the fixture cases, built through
// the runner with a stub engine, has the reference's token ids and image
// grids. Skipped when the reference files are absent.
void TestReferenceIds(const std::string& model_dir) {
  namespace json = gufo::json;
  const auto cases_path = FixtureDir() / "cases" / "rerank_cases.json";
  const auto reference_path = FixtureDir() / "reference" / "rerank" / "reference.json";
  if (!std::filesystem::exists(cases_path) ||
      !std::filesystem::exists(reference_path)) {
    std::cout << "rerank_runner: reference ids SKIPPED (no reference)\n";
    return;
  }
  const json::Value cases = json::parse(ReadFile(cases_path));
  const json::Value reference = json::parse(ReadFile(reference_path));
  std::map<std::string, const json::Value*> by_id;
  for (const json::Value& c : reference.find("cases")->items()) {
    by_id[c.member_str("id", "")] = &c;
  }
  const auto input_of = [](const json::Value& parts) {
    ext::RerankInput input;
    for (const json::Value& part : parts.items()) {
      if (part.member_str("type", "") == "text") {
        input.content.push_back(TextPart(part.member_str("text", "")));
      } else {
        input.content.push_back(ImagePart(
            "data:image/png;base64," +
            Base64(ReadFile(FixtureDir() / "cases" / part.member_str("file", "")))));
      }
    }
    return input;
  };
  std::size_t pairs = 0;
  for (const json::Value& q : cases.find("queries")->items()) {
    auto f = MakeRunner(model_dir);
    const ext::RerankInput query = input_of(*q.find("query")->find("parts"));
    std::vector<ext::RerankInput> docs;
    std::vector<std::string> ids;
    for (const json::Value& d : q.find("documents")->items()) {
      docs.push_back(input_of(*d.find("parts")));
      ids.push_back(q.member_str("id", "") + "/" + d.member_str("id", ""));
    }
    ext::RerankRequestOptions request;
    if (const json::Value* instruction = q.find("instruction");
        instruction != nullptr && instruction->is_string()) {
      request.instruction = instruction->str();
    }
    ext::RerankScores scores;
    std::string error;
    Check(f.runner->Rerank(query, docs, {}, &scores, &error, request) ==
              Status::kOk,
          "reference pairs of " + q.member_str("id", "") + ": " + error);
    Check(f.stub->seen.size() == docs.size(), "one forward per pair");
    for (std::size_t k = 0; k < docs.size(); ++k) {
      const json::Value& ref = *by_id.at(ids[k]);
      std::vector<std::uint32_t> expected;
      for (const json::Value& id : ref.find("input_ids")->items()) {
        expected.push_back(static_cast<std::uint32_t>(id.as_size()));
      }
      Check(f.stub->seen[k].ids == expected, ids[k] + ": token ids equal the reference");
      const auto& grids = ref.find("grids")->items();
      Check(f.stub->seen[k].images.size() == grids.size(), ids[k] + ": image count");
      for (std::size_t g = 0; g < grids.size(); ++g) {
        Check(f.stub->seen[k].images[g].grid_h == grids[g].items()[1].as_size() &&
                  f.stub->seen[k].images[g].grid_w == grids[g].items()[2].as_size(),
              ids[k] + ": image grid " + std::to_string(g));
      }
      Check(scores.token_counts[k] == ref.find("n_tokens")->as_size(),
            ids[k] + ": token count");
      ++pairs;
    }
  }
  Check(pairs == 16, "all 16 reference pairs were checked");
  std::cout << "rerank_runner: " << pairs
            << " pairs have the reference token ids and grids\n";
}

}  // namespace

int main() {
  qwen3_vl_retrieval::testing::TestName() = "rerank_runner";
  TestStatusMapping();
  TestSettings();
  TestEarlyRules();
  const char* model = std::getenv("QWEN3_VL_RERANKER_MODEL");
  if (model == nullptr || *model == '\0' ||
      !std::filesystem::exists(std::filesystem::path(model) / "tokenizer.json")) {
    std::cout << "rerank_runner: rules passed; runner checks SKIPPED "
                 "(set QWEN3_VL_RERANKER_MODEL to a directory with the "
                 "checkpoint's tokenizer files)\n";
    return 0;
  }
  TestOrderAndScores(model);
  TestInstruction(model);
  TestImages(model);
  TestLimits(model);
  TestStatuses(model);
  TestReferenceIds(model);
  std::cout << "rerank_runner: passed (rules and runner)\n";
  return 0;
}

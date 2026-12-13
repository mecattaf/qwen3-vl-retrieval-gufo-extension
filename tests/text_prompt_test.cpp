// Prompt builders against Hugging Face: for every case of
// tests/fixtures/text/{embedding,rerank}_prompts.json (made by
// tools/fixtures/make_text_fixtures.py from the checkpoints' own scripts, the
// Qwen3VLProcessor and Qwen3VLModel.get_rope_index) the ids, mRoPE positions
// and image rows are equal, truncation included. Also the punctuation rule,
// the refusal without `truncate`, and invalid grids. Needs
// QWEN3_VL_EMBEDDING_MODEL and QWEN3_VL_RERANKER_MODEL; exits 77 without.

#include <algorithm>
#include <iostream>
#include <optional>

#include "src/text/prompt.hpp"
#include "tests/text_support.hpp"

using namespace qwen3_vl_retrieval;
using qwen3_vl_retrieval::testing::Check;

namespace {

std::vector<text::Part> PartsOf(const gufo::json::Value& array) {
  std::vector<text::Part> parts;
  for (const gufo::json::Value& p : array.items()) {
    if (const gufo::json::Value* image = p.find("image"); image != nullptr) {
      parts.push_back(text::Part::Image(
          static_cast<std::uint32_t>(image->items()[0].as_double()),
          static_cast<std::uint32_t>(image->items()[1].as_double())));
    } else {
      parts.push_back(text::Part::Text(p.find("text")->str()));
    }
  }
  return parts;
}

void CompareSequence(const std::string& id, const text::BuildResult& got,
                     const gufo::json::Value& c) {
  const std::string status = c.find("status")->str();
  if (status == "too_long_vision_span") {
    Check(got.status == text::BuildStatus::kTooLong, id + ": expected too long");
    return;
  }
  if (!Check(got.status == text::BuildStatus::kOk, id + ": status ok (" + got.error + ")"))
    return;
  const auto ids = testing::Ids(*c.find("input_ids"));
  Check(got.sequence.ids == ids,
        id + ": ids differ (" + std::to_string(got.sequence.ids.size()) + " vs " +
            std::to_string(ids.size()) + ")");
  const auto& rows = c.find("positions")->items();
  bool same = rows.size() == got.sequence.positions.size();
  for (std::size_t i = 0; same && i < rows.size(); ++i) {
    for (int k = 0; k < 3; ++k) {
      if (static_cast<std::int32_t>(rows[i].items()[k].as_double()) !=
          got.sequence.positions[i][k]) {
        same = false;
        std::cerr << id << ": position row " << i << " component " << k << "\n";
        break;
      }
    }
  }
  Check(same, id + ": positions differ");
  const auto image_rows = testing::Ids(*c.find("image_rows"));
  Check(got.sequence.image_rows == image_rows, id + ": image_rows differ");
  Check(got.sequence.images.empty(), id + ": images left to the caller");
  Check(got.truncated == (status == "truncated"), id + ": truncated flag");
  Check(got.untruncated_tokens ==
            static_cast<std::size_t>(c.find("num_tokens_untruncated")->as_double()),
        id + ": untruncated token count");
}

}  // namespace

int main() {
  const std::string emb_dir = testing::ModelDir("QWEN3_VL_EMBEDDING_MODEL");
  const std::string rr_dir = testing::ModelDir("QWEN3_VL_RERANKER_MODEL");
  if (emb_dir.empty() || rr_dir.empty()) {
    std::cerr << "skip: set QWEN3_VL_EMBEDDING_MODEL and QWEN3_VL_RERANKER_MODEL\n";
    return 77;
  }
  try {
    auto emb_tok = testing::LoadTokenizer(emb_dir);
    auto rr_tok = testing::LoadTokenizer(rr_dir);
    if (!emb_tok || !rr_tok)
      return 1;

    const gufo::json::Value emb = testing::LoadFixture("embedding_prompts.json");
    std::size_t emb_count = 0;
    for (const gufo::json::Value& c : emb.find("cases")->items()) {
      // The *_special_text_literal cases are the one place where HF differs on
      // purpose: it turns control-token spellings in user text into control
      // tokens, this front end keeps them text (checked below).
      if (c.find("id")->str() == "special_text_literal")
        continue;
      const std::string id = "embedding/" + c.find("id")->str();
      const gufo::json::Value* instruction = c.find("instruction");
      const std::string instr = instruction != nullptr && instruction->is_string()
                                    ? instruction->str() : std::string();
      const auto parts = PartsOf(*c.find("parts"));
      text::BuildOptions options;
      options.truncate = true;
      const auto got = text::BuildEmbeddingSequence(*emb_tok, instr, parts, options);
      CompareSequence(id, got, c);
      // Without truncate an over-long input is refused, others are identical.
      const auto strict = text::BuildEmbeddingSequence(*emb_tok, instr, parts);
      if (c.find("num_tokens_untruncated")->as_double() > 8192) {
        Check(strict.status == text::BuildStatus::kTooLong, id + ": strict refuses");
      } else {
        Check(strict.status == text::BuildStatus::kOk &&
                  strict.sequence.ids == got.sequence.ids, id + ": strict equals");
      }
      ++emb_count;
    }

    const gufo::json::Value rr = testing::LoadFixture("rerank_prompts.json");
    Check(rr_tok->all_special_ids() == testing::Ids(*rr.find("special_ids")),
          "rerank special ids equal the reference's");
    std::size_t rr_count = 0;
    for (const gufo::json::Value& c : rr.find("cases")->items()) {
      if (c.find("id")->str() == "special_text_literal")
        continue;
      const std::string id = "rerank/" + c.find("id")->str();
      const gufo::json::Value* instruction = c.find("instruction");
      std::optional<std::string> instr;
      if (instruction != nullptr && instruction->is_string())
        instr = instruction->str();
      const auto q = PartsOf(*c.find("query"));
      const auto d = PartsOf(*c.find("document"));
      text::BuildOptions options;
      options.truncate = true;
      const auto got = text::BuildRerankSequence(
          *rr_tok, instr ? std::optional<std::string_view>(*instr) : std::nullopt, q, d, options);
      CompareSequence(id, got, c);
      const auto strict = text::BuildRerankSequence(
          *rr_tok, instr ? std::optional<std::string_view>(*instr) : std::nullopt, q, d);
      if (c.find("num_tokens_untruncated")->as_double() > 8192)
        Check(strict.status == text::BuildStatus::kTooLong, id + ": strict refuses");
      else
        Check(strict.status == text::BuildStatus::kOk &&
                  strict.sequence.ids == got.sequence.ids, id + ": strict equals");
      ++rr_count;
    }
    Check(emb_count + rr_count >= 40, "at least 40 prompts");

    // Control spellings in user text are plain text (HF would parse them as
    // control tokens; here they stay text, so a client cannot inject framing).
    const gufo::json::Value literal = testing::LoadFixture("literal_special.json");
    {
      const auto ids = testing::Ids(*literal.find("emb_text_ids_split"));
      const auto got = text::BuildEmbeddingSequence(
          *emb_tok, "", std::vector<text::Part>{text::Part::Text(literal.find("emb_text")->str())});
      const auto& g = got.sequence.ids;
      Check(std::search(g.begin(), g.end(), ids.begin(), ids.end()) != g.end(),
            "literal special spellings: embedding user text is plain");
      Check(std::count(g.begin(), g.end(), 151645u) == 2 &&
                std::count(g.begin(), g.end(), 151652u) == 0,
            "literal special spellings: framing only");
    }
    {
      const auto q = testing::Ids(*literal.find("rr_query_ids_split"));
      const auto d = testing::Ids(*literal.find("rr_doc_ids_split"));
      const auto got = text::BuildRerankSequence(
          *rr_tok, std::nullopt,
          std::vector<text::Part>{text::Part::Text(literal.find("rr_query")->str())},
          std::vector<text::Part>{text::Part::Text(literal.find("rr_doc")->str())});
      const auto& g = got.sequence.ids;
      Check(std::search(g.begin(), g.end(), q.begin(), q.end()) != g.end(), "rerank literal query");
      Check(std::search(g.begin(), g.end(), d.begin(), d.end()) != g.end(), "rerank literal doc");
      Check(std::count(g.begin(), g.end(), 151645u) == 2 &&
                std::count(g.begin(), g.end(), 151655u) == 0, "rerank literal: framing only");
    }

    // Invalid grids are refused.
    for (auto [h, w] : {std::pair{0u, 4u}, {3u, 4u}, {4u, 5u}}) {
      const auto bad = text::BuildEmbeddingSequence(
          *emb_tok, "", std::vector<text::Part>{text::Part::Image(h, w)});
      Check(bad.status == text::BuildStatus::kInvalidInput, "invalid grid refused");
    }
    // A smaller limit applies to both builders.
    {
      text::BuildOptions tiny;
      tiny.max_tokens = 30;
      const auto r = text::BuildEmbeddingSequence(
          *emb_tok, "", std::vector<text::Part>{text::Part::Text("a fairly long sentence about nothing in particular at all, going on and on and on for quite a while longer than before")}, tiny);
      Check(r.status == text::BuildStatus::kTooLong, "max_tokens honoured");
      tiny.truncate = true;
      const auto t = text::BuildEmbeddingSequence(
          *emb_tok, "", std::vector<text::Part>{text::Part::Text("a fairly long sentence about nothing in particular at all, going on and on and on for quite a while longer than before")}, tiny);
      Check(t.status == text::BuildStatus::kOk && t.sequence.ids.size() == 30 &&
                t.sequence.ids.back() == 151643, "truncate to max_tokens keeps the closing token");
    }
    // ComputePositions rejects mismatched runs.
    {
      std::vector<std::array<std::int32_t, 3>> out;
      std::string error;
      const std::vector<std::uint32_t> ids = {1, 151655, 151655, 2};
      const std::vector<std::array<std::uint32_t, 2>> grids = {{4, 4}};
      Check(!text::ComputePositions(ids, 151655, grids, &out, &error), "run shorter than grid");
    }
  } catch (const std::exception& e) {
    std::cerr << "exception: " << e.what() << "\n";
    return 1;
  }
  if (testing::g_failures != 0) {
    std::cerr << testing::g_failures << " failures\n";
    return 1;
  }
  std::cout << "text_prompt: ok\n";
  return 0;
}

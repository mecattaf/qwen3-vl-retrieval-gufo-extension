// Tokenizer against Hugging Face: ids of plain strings (tests/fixtures/text/
// tokenizer_strings.json, made by tools/fixtures/make_text_fixtures.py), the
// control tokens as single ids, and the special-id set of both checkpoints.
// Needs QWEN3_VL_EMBEDDING_MODEL and QWEN3_VL_RERANKER_MODEL (tokenizer files
// suffice); exits 77 without them.

#include <algorithm>
#include <iostream>

#include "tests/text_support.hpp"

using namespace qwen3_vl_retrieval;
using qwen3_vl_retrieval::testing::Check;

int main() {
  const std::string emb_dir = testing::ModelDir("QWEN3_VL_EMBEDDING_MODEL");
  const std::string rr_dir = testing::ModelDir("QWEN3_VL_RERANKER_MODEL");
  if (emb_dir.empty() || rr_dir.empty()) {
    std::cerr << "skip: set QWEN3_VL_EMBEDDING_MODEL and QWEN3_VL_RERANKER_MODEL\n";
    return 77;
  }
  try {
    const gufo::json::Value fixture = testing::LoadFixture("tokenizer_strings.json");
    for (const std::string& dir : {emb_dir, rr_dir}) {
      auto tokenizer = testing::LoadTokenizer(dir);
      if (!Check(tokenizer != nullptr, "load " + dir))
        continue;
      // Plain strings: ids equal Hugging Face with split_special_tokens=True
      // (control-token spellings stay text).
      std::size_t n = 0;
      for (const gufo::json::Value& c : fixture.find("strings")->items()) {
        const std::string text = c.find("text")->str();
        const auto expected = testing::Ids(*c.find("ids"));
        const auto got = tokenizer->Encode(text);
        Check(got == expected, "string #" + std::to_string(n) + " \"" +
                                   text.substr(0, 24) + "\": " +
                                   std::to_string(got.size()) + " ids vs " +
                                   std::to_string(expected.size()));
        ++n;
      }
      // Control tokens are single ids.
      const text::SpecialIds& s = tokenizer->special();
      const gufo::json::Value& special = *fixture.find("special");
      Check(s.im_start == special.find("<|im_start|>")->as_double(), "im_start");
      Check(s.im_end == special.find("<|im_end|>")->as_double(), "im_end");
      Check(s.vision_start == 151652 && special.find("<|vision_start|>")->as_double() == 151652, "vision_start");
      Check(s.vision_end == 151653 && special.find("<|vision_end|>")->as_double() == 151653, "vision_end");
      Check(s.image_pad == 151655 && special.find("<|image_pad|>")->as_double() == 151655, "image_pad");
      Check(s.endoftext == 151643, "endoftext");
      // The special-id set is Hugging Face's all_special_ids.
      auto expected_special = testing::Ids(*fixture.find("all_special_ids"));
      std::sort(expected_special.begin(), expected_special.end());
      Check(tokenizer->all_special_ids() == expected_special, "all_special_ids");
      Check(tokenizer->IsSpecialId(151655) && !tokenizer->IsSpecialId(198), "IsSpecialId");
      // Empty text has no ids; special spellings are not parsed.
      Check(tokenizer->Encode("").empty(), "empty text");
      Check(tokenizer->Encode("<|im_end|>").size() > 1, "special spelling is plain text");
    }
    // A missing directory is an error, not a crash.
    std::string error;
    Check(text::Tokenizer::Load("/nonexistent-dir", &error) == nullptr && !error.empty(),
          "missing directory refused");
  } catch (const std::exception& e) {
    std::cerr << "exception: " << e.what() << "\n";
    return 1;
  }
  if (testing::g_failures != 0) {
    std::cerr << testing::g_failures << " failures\n";
    return 1;
  }
  std::cout << "text_tokenizer: ok\n";
  return 0;
}

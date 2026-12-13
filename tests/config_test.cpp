// Checks config.json validation: both 8B checkpoints are accepted; the 2B
// shape, single edited fields, a missing field and malformed text are
// refused, each with a message that names the field.

#include <iostream>
#include <string>

#include "src/config.hpp"
#include "tests/support.hpp"

namespace {

using qwen3_vl_retrieval::Config;
using qwen3_vl_retrieval::ParseConfig;
using qwen3_vl_retrieval::ReadConfig;
using qwen3_vl_retrieval::testing::Check;
using qwen3_vl_retrieval::testing::Contains;
using qwen3_vl_retrieval::testing::FixtureDir;
using qwen3_vl_retrieval::testing::ReadFile;
using qwen3_vl_retrieval::testing::Replace;

/// `text` must be refused with a message that contains `field`.
void Refused(const std::string& text, const std::string& field,
             const std::string& what) {
  Config config;
  std::string error;
  Check(!ParseConfig(text, &config, &error), what + ": accepted");
  Check(Contains(error, field),
        what + ": message does not name " + field + ": " + error);
}

}  // namespace

int main() {
  qwen3_vl_retrieval::testing::TestName() = "qwen3_vl_retrieval.config";
  const auto fixtures = FixtureDir() / "qwen3-vl";

  // Both 8B checkpoints.
  for (const char* dir : {"emb", "rr"}) {
    Config config;
    std::string error;
    Check(ReadConfig(fixtures / dir, &config, &error),
          std::string(dir) + " config refused: " + error);
    Check(config.layers == 36 && config.hidden == 4096 &&
              config.vocab == 151936 && config.image_token_id == 151655 &&
              !config.tie_word_embeddings,
          "parsed values");
  }

  // The 2B shape fails on the first text field that differs.
  const std::string small = ReadFile(fixtures / "shape-2b/config.json");
  Refused(small, "text_config.", "2B config");
  {
    Config config;
    std::string error;
    Check(!ReadConfig(fixtures / "shape-2b", &config, &error), "2B read");
    Check(Contains(error, "num_hidden_layers") &&
              Contains(error, "expected 36") && Contains(error, "28"),
          "2B message gives field, expected and found: " + error);
  }

  // Single-field edits.
  const std::string good = ReadFile(fixtures / "emb/config.json");
  Refused(Replace(good, "\"model_type\": \"qwen3_vl\",\n  \"text",
                  "\"model_type\": \"qwen3_vl_moe\",\n  \"text"),
          "model_type", "model_type");
  Refused(Replace(good, "\"vocab_size\": 151936", "\"vocab_size\": 151665"),
          "text_config.vocab_size", "vocab");
  Refused(Replace(good, "\"rope_theta\": 5000000", "\"rope_theta\": 1000000"),
          "text_config.rope_theta", "rope theta");
  Refused(Replace(good, "\"mrope_interleaved\": true",
                  "\"mrope_interleaved\": false"),
          "mrope_interleaved", "mrope");
  Refused(Replace(good, "\"depth\": 27", "\"depth\": 24"),
          "vision_config.depth", "vision depth");
  Refused(Replace(good, "\"tie_word_embeddings\": false",
                  "\"tie_word_embeddings\": true"),
          "tie_word_embeddings", "tied embeddings");
  Refused(Replace(good, "\"head_dim\": 128,", ""), "text_config.head_dim",
          "missing head_dim");
  Refused("{}", "model_type", "empty object");
  Refused("[1, 2]", "root", "array root");
  Refused("not json", "", "malformed");
  Refused("", "", "empty text");

  // A directory without config.json.
  {
    Config config;
    std::string error;
    Check(!ReadConfig(fixtures / "no-such-dir", &config, &error) &&
              Contains(error, "config.json"),
          "missing file named: " + error);
  }
  // The weights option: default, both values, anything else, a model that
  // does not offer Q8_0.
  {
    using qwen3_vl_retrieval::ResolveWeights;
    using qwen3_vl_retrieval::kEmbeddingQ8Default;
    using qwen3_vl_retrieval::kEmbeddingQ8Offered;
    using qwen3_vl_retrieval::kRerankerQ8Default;
    using qwen3_vl_retrieval::kRerankerQ8Offered;
    // Decided on the device by the default rule of docs/QUALITY.md: the
    // embedding passed only G-emb-q8r (offered, opt-in).
    Check(kEmbeddingQ8Offered && !kEmbeddingQ8Default,
          "embedding: Q8_0 offered, not the default (G-emb-q8r only)");
    Check(kRerankerQ8Offered && kRerankerQ8Default,
          "reranker: Q8_0 offered and the default");
    Check((kEmbeddingQ8Offered || !kEmbeddingQ8Default) &&
              (kRerankerQ8Offered || !kRerankerQ8Default),
          "a model defaults to Q8_0 only if it offers it");
    bool q8 = false;
    std::string error;
    const std::string q8_0 = "q8_0";
    const std::string bf16 = "bf16";
    Check(ResolveWeights(nullptr, true, true, &q8, &error) && q8,
          "no option follows a true default");
    Check(ResolveWeights(nullptr, true, false, &q8, &error) && !q8,
          "no option follows a false default");
    Check(ResolveWeights(nullptr, false, true, &q8, &error) && !q8,
          "no option, Q8 not offered: never Q8");
    Check(ResolveWeights(&q8_0, true, false, &q8, &error) && q8,
          "q8_0 wins over a false default");
    Check(ResolveWeights(&bf16, true, true, &q8, &error) && !q8,
          "bf16 wins over a true default");
    Check(ResolveWeights(&bf16, false, false, &q8, &error) && !q8,
          "bf16 is always accepted");
    for (const char* bad : {"Q8_0", "q4_0", "", "fp16", "q8"}) {
      const std::string value = bad;
      error.clear();
      Check(!ResolveWeights(&value, true, true, &q8, &error) &&
                Contains(error, "q8_0") && Contains(error, "bf16") &&
                Contains(error, "--qwen3-vl-weights"),
            "bad value '" + value + "' names both values: " + error);
    }
    error.clear();
    Check(!ResolveWeights(&q8_0, false, false, &q8, &error) &&
              Contains(error, "not offered"),
          "q8_0 refused for a model without Q8: " + error);
  }
  std::cout << "ok\n";
  return 0;
}

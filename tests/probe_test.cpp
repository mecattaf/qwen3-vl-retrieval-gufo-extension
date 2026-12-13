// Checks the embedding and reranker probes on the checkpoints' small files:
// each fixture directory matches its own probe and not the other's; a 2B
// config, a mean-pooling config, a missing index and a missing head file are
// refused with a reason.

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>

#include "src/probe.hpp"
#include "tests/support.hpp"

namespace {

namespace fs = std::filesystem;
using namespace qwen3_vl_retrieval;
using testing::Check;
using testing::Contains;
using testing::FixtureDir;
using testing::ReadFile;
using testing::Replace;
using testing::ScratchDir;
using testing::WriteFile;

/// A copy of a fixture directory in scratch space.
void Copy(const fs::path& from, const fs::path& to) {
  fs::create_directories(to);
  fs::copy(from, to, fs::copy_options::recursive);
}

}  // namespace

int main() {
  testing::TestName() = "qwen3_vl_retrieval.probe";
  const fs::path fixtures = FixtureDir() / "qwen3-vl";
  const std::string emb = (fixtures / "emb").string();
  const std::string rr = (fixtures / "rr").string();

  // Each directory matches its own probe and not the other.
  Check(ExplainEmbedding(emb).empty(), "embedding fixture: " + ExplainEmbedding(emb));
  Check(ProbeEmbedding(emb), "ProbeEmbedding(emb)");
  Check(ExplainReranker(rr).empty(), "reranker fixture: " + ExplainReranker(rr));
  Check(ProbeReranker(rr), "ProbeReranker(rr)");
  Check(!ProbeEmbedding(rr), "reranker directory matched the embedding probe");
  Check(Contains(ExplainEmbedding(rr), "1_Pooling"),
        "embedding refusal names 1_Pooling: " + ExplainEmbedding(rr));
  Check(!ProbeReranker(emb), "embedding directory matched the reranker probe");
  Check(Contains(ExplainReranker(emb), "1_LogitScore"),
        "reranker refusal names 1_LogitScore: " + ExplainReranker(emb));

  // The reranker's yes/no ids.
  LogitScore score;
  std::string error;
  Check(ReadLogitScore(rr, &score, &error), "logit score: " + error);
  Check(score.true_token_id == 9693 && score.false_token_id == 2152,
        "yes/no token ids");
  Check(!ReadLogitScore(emb, &score, &error), "no logit score in embedding");

  // The resolver accepts the embedding directory with no prompts, and refuses
  // the reranker's.
  std::map<std::string, std::string> prompts{{"query", "stale"}};
  Check(ResolveEmbedding(emb, &prompts, &error) && prompts.empty(),
        "resolver: " + error);
  Check(!ResolveEmbedding(rr, &prompts, &error) && !error.empty(),
        "resolver refuses the reranker");

  // Not a directory, and a directory with nothing.
  Check(!ProbeEmbedding("/nonexistent/qwen3-vl"), "nonexistent path");
  {
    ScratchDir empty;
    Check(!ProbeEmbedding(empty.path().string()) &&
              !ProbeReranker(empty.path().string()),
          "empty directory");
    Check(Contains(ExplainEmbedding(empty.path().string()), "config.json"),
          "empty directory names config.json");
  }

  // A 2B-shaped config in an otherwise valid embedding directory.
  {
    ScratchDir scratch;
    const fs::path dir = scratch.path() / "small";
    Copy(fixtures / "emb", dir);
    fs::copy_file(fixtures / "shape-2b/config.json", dir / "config.json",
                  fs::copy_options::overwrite_existing);
    Check(!ProbeEmbedding(dir.string()), "2B config matched");
    Check(Contains(ExplainEmbedding(dir.string()), "num_hidden_layers"),
          "2B refusal names the field: " + ExplainEmbedding(dir.string()));
  }

  // Mean pooling, wrong width, missing index, missing pooling file.
  {
    ScratchDir scratch;
    const fs::path dir = scratch.path() / "variant";
    Copy(fixtures / "emb", dir);
    const std::string pooling = ReadFile(dir / "1_Pooling/config.json");
    WriteFile(dir / "1_Pooling/config.json",
              Replace(pooling, "lasttoken", "mean"));
    Check(!ProbeEmbedding(dir.string()) &&
              Contains(ExplainEmbedding(dir.string()), "lasttoken"),
          "mean pooling refused");
    WriteFile(dir / "1_Pooling/config.json",
              Replace(pooling, "4096", "1024"));
    Check(Contains(ExplainEmbedding(dir.string()), "embedding_dimension"),
          "wrong width refused");
    WriteFile(dir / "1_Pooling/config.json", pooling);
    Check(ProbeEmbedding(dir.string()), "restored directory matches");
    fs::remove(dir / "model.safetensors.index.json");
    Check(!ProbeEmbedding(dir.string()) &&
              Contains(ExplainEmbedding(dir.string()), "safetensors.index.json"),
          "missing index refused");
    Check(!ProbeReranker(dir.string()), "missing index refused (reranker)");
  }

  // An embedding directory whose index names lm_head.weight is a reranker
  // checkpoint; a reranker directory without it is not one.
  {
    ScratchDir scratch;
    const fs::path with_head = scratch.path() / "head";
    Copy(fixtures / "emb", with_head);
    const std::string index = ReadFile(with_head / "model.safetensors.index.json");
    WriteFile(with_head / "model.safetensors.index.json",
              Replace(index, "\"weight_map\": {",
                      "\"weight_map\": {\n    \"lm_head.weight\": "
                      "\"model-00004-of-00004.safetensors\","));
    Check(!ProbeEmbedding(with_head.string()) &&
              Contains(ExplainEmbedding(with_head.string()), "lm_head.weight"),
          "lm_head in the embedding index refused");
    const fs::path no_head = scratch.path() / "nohead";
    Copy(fixtures / "rr", no_head);
    const std::string rr_index = ReadFile(no_head / "model.safetensors.index.json");
    WriteFile(no_head / "model.safetensors.index.json",
              Replace(rr_index, "\"lm_head.weight\"", "\"other.weight\""));
    Check(!ProbeReranker(no_head.string()) &&
              Contains(ExplainReranker(no_head.string()), "lm_head.weight"),
          "reranker without lm_head refused");
    const std::string logit = ReadFile(no_head / "1_LogitScore/config.json");
    WriteFile(no_head / "1_LogitScore/config.json",
              Replace(logit, "9693", "\"yes\""));
    Check(!ReadLogitScore(no_head.string(), &score, &error) &&
              Contains(error, "true_token_id"),
          "non-integer token id refused");
  }

  // The real checkpoints, when their directories are given.
  if (const char* real = std::getenv("QWEN3_VL_EMBEDDING_MODEL");
      real != nullptr && *real != '\0') {
    Check(ExplainEmbedding(real).empty(), "real embedding: " + ExplainEmbedding(real));
    Check(!ProbeReranker(real), "real embedding matched the reranker probe");
  }
  if (const char* real = std::getenv("QWEN3_VL_RERANKER_MODEL");
      real != nullptr && *real != '\0') {
    Check(ExplainReranker(real).empty(), "real reranker: " + ExplainReranker(real));
    Check(!ProbeEmbedding(real), "real reranker matched the embedding probe");
  }
  std::cout << "ok\n";
  return 0;
}

// The embedding provider's factory (HIP library). Declared here so the GPU
// golden test builds the same runner `gufo serve embedding` does.
#ifndef QWEN3_VL_RETRIEVAL_EMBEDDING_PROVIDER_HPP_
#define QWEN3_VL_RETRIEVAL_EMBEDDING_PROVIDER_HPP_

#include "src/engine/engine.hpp"
#include <gufo/ext/options.hpp>
#include <memory>
#include <string>

#include "src/embedding/runner.hpp"

namespace qwen3_vl_retrieval::embedding {

/// What loading took, for logs and the golden test.
struct LoadReport {
  double seconds{0};
  std::size_t resident_bytes{0};
  std::string memory;
};

/// Checks `model_root` (ExplainEmbedding), loads the tokenizer and the
/// checkpoint prompts, applies the provider options and opens the engine.
/// Null with `error` set on any failure.
[[nodiscard]] std::unique_ptr<Runner> CreateRunner(
    const std::string& model_root, const gufo::ext::ParsedOptions& options,
    std::string* error, LoadReport* report = nullptr,
    const EngineOptions& engine_options = EngineOptions{});

}  // namespace qwen3_vl_retrieval::embedding

#endif  // QWEN3_VL_RETRIEVAL_EMBEDDING_PROVIDER_HPP_

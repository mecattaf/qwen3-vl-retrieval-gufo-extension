// The qwen3-vl-reranker provider (HIP library): probe, resolver, runner
// factory with the provider options, and the registration entry named in
// extension.json.
#include "src/rerank/provider.hpp"

#include <chrono>
#include <cstdio>
#include <gufo/ext/generated/qwen3_vl_retrieval_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/rerank.hpp>
#include <string_view>
#include <utility>

#include "src/engine/engine.hpp"
#include "src/probe.hpp"
#include "src/rerank/head.hpp"
#include "src/text/tokenizer.hpp"

namespace qwen3_vl_retrieval::rerank {

std::unique_ptr<Runner> CreateRunner(const std::string& model_root,
                                     const gufo::ext::ParsedOptions& options,
                                     std::string* error, LoadReport* report,
                                     const EngineOptions& engine_options) {
  const auto fail = [error](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return std::unique_ptr<Runner>();
  };
  const std::string problem = ExplainReranker(model_root);
  if (!problem.empty()) {
    return fail("qwen3-vl-reranker cannot serve " + model_root + ": " +
                problem);
  }
  std::string why;
  Settings settings;
  if (!SettingsFromOptions(options, &settings, &why)) {
    return fail("qwen3-vl-reranker: " + why);
  }
  Head head;
  if (!Head::Load(model_root, &head, &why)) {
    return fail("qwen3-vl-reranker head failed to load: " + why);
  }
  auto tokenizer = text::Tokenizer::Load(model_root, &why);
  if (!tokenizer) {
    return fail("qwen3-vl-reranker tokenizer failed to load: " + why);
  }
  // The runner's weights setting (option or default) decides the engine's.
  EngineOptions open_options = engine_options;
  open_options.weights_q8 = settings.weights_q8;
  const auto start = std::chrono::steady_clock::now();
  std::unique_ptr<Engine> engine =
      Engine::Open(model_root, open_options, &why);
  if (!engine) {
    return fail("qwen3-vl-reranker engine failed to load: " + why);
  }
  LoadReport loaded;
  loaded.seconds = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                       .count();
  loaded.resident_bytes = engine->ResidentBytes();
  loaded.memory = engine->MemoryReport();
  std::fprintf(stderr,
               "qwen3-vl-reranker: loaded %.2f GB of %s weights in %.1f s; "
               "yes/no rows %u/%u; max image tokens %u; %s\n",
               static_cast<double>(loaded.resident_bytes) / 1e9,
               settings.weights_q8 ? "Q8_0 text-linear" : "BF16",
               loaded.seconds, head.ids().true_token_id,
               head.ids().false_token_id, settings.max_image_tokens,
               loaded.memory.c_str());
  if (report != nullptr) {
    *report = std::move(loaded);
  }
  return std::make_unique<Runner>(std::move(tokenizer), std::move(engine),
                                  std::move(head), settings);
}

namespace {

std::unique_ptr<gufo::ext::RerankRunner> CreateWithOptions(
    const gufo::ext::RerankRunnerOptions& options, std::string* error) {
  return CreateRunner(options.model_root, options.provider_options, error);
}

bool Probe(std::string_view model_root) { return ProbeReranker(model_root); }

bool Resolve(std::string_view model_root, std::string* error) {
  const std::string why = ExplainReranker(model_root);
  if (!why.empty()) {
    if (error != nullptr) {
      *error = why;
    }
    return false;
  }
  return true;
}

}  // namespace
}  // namespace qwen3_vl_retrieval::rerank

void qwen3_vl_retrieval_reranker_provider_register(
    gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_qwen3_vl_retrieval::
                           kProvider_qwen3_vl_reranker);
  registry.AddRerankProvider({
      .id = "qwen3-vl-reranker",
      .probe = &qwen3_vl_retrieval::rerank::Probe,
      .resolve = &qwen3_vl_retrieval::rerank::Resolve,
      .create_with_options = &qwen3_vl_retrieval::rerank::CreateWithOptions,
  });
}

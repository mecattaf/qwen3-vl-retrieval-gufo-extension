// The qwen3-vl-embedding provider (HIP library): probe, resolver, runner
// factory with the provider options, and the registration entry named in
// extension.json.
//
// Prompts: Gufo v0.41.0's `serve embedding` reads the checkpoint's
// config_sentence_transformers.json `prompts` itself
// (LoadSentenceTransformerPrompts in embedding_serve_launch.cpp) and never
// calls the provider's resolver. A request's `prompt_name` (or the server's
// --default-prompt-name) makes the host insert that prompt's text as a
// separate first text part; the runner takes such a part as the
// instruction (SplitHostPrompt). The resolver below returns no prompts.
//
// Matryoshka `dimensions`: the host truncates and renormalises the full
// 4096-wide vector (TruncateAndNormalize in embeddings_api.cpp), so the
// runner always returns the full width.
#include "src/embedding/provider.hpp"

#include <chrono>
#include <cstdio>
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/generated/qwen3_vl_retrieval_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <map>
#include <string_view>
#include <utility>

#include "src/engine/engine.hpp"
#include "src/probe.hpp"
#include "src/text/tokenizer.hpp"

namespace qwen3_vl_retrieval::embedding {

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
  const std::string problem = ExplainEmbedding(model_root);
  if (!problem.empty()) {
    return fail("qwen3-vl-embedding cannot serve " + model_root + ": " +
                problem);
  }
  std::string why;
  CheckpointPrompts prompts;
  if (!ReadCheckpointPrompts(model_root, &prompts, &why)) {
    return fail("qwen3-vl-embedding: " + why);
  }
  Settings settings;
  if (!SettingsFromOptions(options, prompts, &settings, &why)) {
    return fail("qwen3-vl-embedding: " + why);
  }
  auto tokenizer = text::Tokenizer::Load(model_root, &why);
  if (!tokenizer) {
    return fail("qwen3-vl-embedding tokenizer failed to load: " + why);
  }
  if (!tokenizer->appends_endoftext()) {
    return fail(
        "qwen3-vl-embedding: tokenizer.json does not close sequences with "
        "<|endoftext|>, the position the checkpoint pools");
  }
  // The runner's weights setting (option or default) decides the engine's.
  EngineOptions open_options = engine_options;
  open_options.weights_q8 = settings.weights_q8;
  const auto start = std::chrono::steady_clock::now();
  std::unique_ptr<Engine> engine = Engine::Open(model_root, open_options, &why);
  if (!engine) {
    return fail("qwen3-vl-embedding engine failed to load: " + why);
  }
  LoadReport loaded;
  loaded.seconds = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                       .count();
  loaded.resident_bytes = engine->ResidentBytes();
  loaded.memory = engine->MemoryReport();
  std::fprintf(stderr,
               "qwen3-vl-embedding: loaded %.2f GB of %s weights in %.1f s; "
               "max image tokens %u; %s\n",
               static_cast<double>(loaded.resident_bytes) / 1e9,
               settings.weights_q8 ? "Q8_0 text-linear" : "BF16",
               loaded.seconds, settings.max_image_tokens,
               loaded.memory.c_str());
  if (report != nullptr) {
    *report = std::move(loaded);
  }
  return std::make_unique<Runner>(std::move(tokenizer), std::move(engine),
                                  std::move(settings));
}

namespace {

std::unique_ptr<gufo::ext::EmbeddingRunner> Create(
    const std::string& model_root, std::string* error) {
  return CreateRunner(model_root, gufo::ext::ParsedOptions{}, error);
}

std::unique_ptr<gufo::ext::EmbeddingRunner> CreateWithOptions(
    const gufo::ext::EmbeddingRunnerOptions& options, std::string* error) {
  return CreateRunner(options.model_root, options.provider_options, error);
}

bool Probe(std::string_view model_root) {
  return ProbeEmbedding(model_root);
}

bool Resolve(std::string_view model_root,
             std::map<std::string, std::string>* prompts, std::string* error) {
  return ResolveEmbedding(model_root, prompts, error);
}

}  // namespace
}  // namespace qwen3_vl_retrieval::embedding

void qwen3_vl_retrieval_embedding_provider_register(
    gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_qwen3_vl_retrieval::
                           kProvider_qwen3_vl_embedding);
  registry.AddEmbeddingProvider({
      .id = "qwen3-vl-embedding",
      .probe = &qwen3_vl_retrieval::embedding::Probe,
      .resolve = &qwen3_vl_retrieval::embedding::Resolve,
      .create = &qwen3_vl_retrieval::embedding::Create,
      .create_with_options = &qwen3_vl_retrieval::embedding::CreateWithOptions,
  });
}

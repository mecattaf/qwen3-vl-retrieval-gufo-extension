// GPU-free registration. A build without HIP still probes a model directory
// and lists the embedding provider, with no runner; the HIP build registers
// the runner from provider.cpp instead.
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/registry.hpp>

#include <map>
#include <string>
#include <string_view>

namespace {

// Replaced by the real probe (src/probe.hpp) in the next commit.
bool ProbeStub(std::string_view /*model_root*/) noexcept { return false; }

}  // namespace

void qwen3_vl_retrieval_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddEmbeddingProvider({
      .id = "qwen3-vl-embedding",
      .probe = &ProbeStub,
      .resolve = nullptr,
      .create = nullptr,
      .create_with_options = nullptr,
  });
#else
  (void)registry;
#endif
}

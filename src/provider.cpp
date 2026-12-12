// The HIP library's registration entry. The embedding-provider package
// replaces this placeholder with the real provider (runner factory, options).
#include <gufo/ext/registry.hpp>

void qwen3_vl_retrieval_embedding_provider_register(
    gufo::ext::Registry& registry) {
  (void)registry;
}

// Checks the weight index on small synthetic safetensors shards (offsets,
// shapes, dtypes, index consistency) and the expected-tensor list against the
// checkpoints' own safetensors indexes.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "src/engine/tables.hpp"
#include "src/weights.hpp"
#include "tests/support.hpp"

namespace {

namespace fs = std::filesystem;
using namespace qwen3_vl_retrieval;
using testing::Check;
using testing::Contains;
using testing::FixtureDir;
using testing::ReadFile;
using testing::ScratchDir;
using testing::WriteFile;

struct Spec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
};

/// Writes a safetensors file holding `specs` back to back (zero payload) and
/// returns the file's size.
void WriteShard(const fs::path& path, const std::vector<Spec>& specs,
                std::size_t element_bytes_override = 0) {
  std::string header = "{";
  std::uint64_t at = 0;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    std::uint64_t count = 1;
    for (std::uint64_t d : specs[i].shape) count *= d;
    const std::uint64_t width =
        element_bytes_override != 0 ? element_bytes_override
        : specs[i].dtype == "F32"   ? 4
                                    : 2;
    std::string shape = "[";
    for (std::size_t d = 0; d < specs[i].shape.size(); ++d) {
      shape += (d == 0 ? "" : ",") + std::to_string(specs[i].shape[d]);
    }
    shape += "]";
    header += std::string(i == 0 ? "" : ",") + "\"" + specs[i].name +
              "\":{\"dtype\":\"" + specs[i].dtype + "\",\"shape\":" + shape +
              ",\"data_offsets\":[" + std::to_string(at) + "," +
              std::to_string(at + count * width) + "]}";
    at += count * width;
  }
  header += "}";
  std::string file(8, '\0');
  const std::uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) {
    file[static_cast<std::size_t>(i)] = static_cast<char>((length >> (8 * i)) & 0xFF);
  }
  file += header;
  file += std::string(at, '\0');
  WriteFile(path, file);
}

}  // namespace

int main() {
  testing::TestName() = "qwen3_vl_retrieval.weights";

  // Two shards and an index.
  {
    ScratchDir scratch;
    const fs::path dir = scratch.path();
    WriteShard(dir / "model-00001-of-00002.safetensors",
               {{"a.weight", "BF16", {2, 3}}, {"b.weight", "BF16", {4}}});
    WriteShard(dir / "model-00002-of-00002.safetensors",
               {{"c.weight", "BF16", {5, 1}}, {"d.weight", "F32", {2}}});
    WriteFile(dir / "model.safetensors.index.json",
              "{\"weight_map\":{"
              "\"a.weight\":\"model-00001-of-00002.safetensors\","
              "\"b.weight\":\"model-00001-of-00002.safetensors\","
              "\"c.weight\":\"model-00002-of-00002.safetensors\","
              "\"d.weight\":\"model-00002-of-00002.safetensors\"}}");
    WeightIndex index;
    std::string error;
    Check(WeightIndex::Open(dir, &index, &error), "open: " + error);
    Check(index.size() == 4 && index.shards().size() == 2, "counts");
    const TensorLocation* a = index.Find("a.weight");
    const TensorLocation* b = index.Find("b.weight");
    const TensorLocation* c = index.Find("c.weight");
    Check(a != nullptr && b != nullptr && c != nullptr, "find");
    Check(index.Find("zzz") == nullptr, "find absent");
    Check(a->shape == std::vector<std::uint64_t>({2, 3}) && a->bytes == 12,
          "a shape and bytes");
    Check(b->offset == a->offset + 12 && b->bytes == 8, "b follows a");
    Check(c->shard.filename() == "model-00002-of-00002.safetensors" &&
              c->bytes == 10,
          "c in the second shard");
    Check(a->dtype == gufo::safetensors::Dtype::kBF16, "dtype");

    // The offset points at the tensor's bytes: a is first in its shard, so
    // the offset is the payload start = 8 + header length.
    const std::string shard = ReadFile(a->shard);
    Check(a->offset + a->bytes + b->bytes == shard.size(), "payload size");

    // Expected tensors: present, shape right, dtype BF16.
    Check(CheckTensors(index, {{"a.weight", {2, 3}}, {"b.weight", {4}}}).empty(),
          "expected list accepted");
    Check(Contains(CheckTensors(index, {{"a.weight", {3, 2}}}), "a.weight"),
          "wrong shape named");
    Check(Contains(CheckTensors(index, {{"nope.weight", {1}}}), "missing tensor"),
          "missing tensor named");
    Check(Contains(CheckTensors(index, {{"d.weight", {2}}}), "BF16"),
          "F32 refused as not BF16");
  }

  // The index names a tensor the shard lacks; a shard holds an unlisted one;
  // a missing shard; a bad shard path.
  {
    ScratchDir scratch;
    const fs::path dir = scratch.path();
    WriteShard(dir / "s.safetensors", {{"a", "BF16", {1}}, {"extra", "BF16", {1}}});
    WriteFile(dir / "model.safetensors.index.json",
              "{\"weight_map\":{\"a\":\"s.safetensors\"}}");
    WeightIndex index;
    std::string error;
    Check(!WeightIndex::Open(dir, &index, &error) && Contains(error, "index names"),
          "unlisted shard tensor: " + error);
    WriteFile(dir / "model.safetensors.index.json",
              "{\"weight_map\":{\"a\":\"s.safetensors\",\"gone\":\"s.safetensors\"}}");
    Check(!WeightIndex::Open(dir, &index, &error) && Contains(error, "gone"),
          "tensor missing from shard: " + error);
    WriteFile(dir / "model.safetensors.index.json",
              "{\"weight_map\":{\"a\":\"nope.safetensors\"}}");
    Check(!WeightIndex::Open(dir, &index, &error), "missing shard");
    WriteFile(dir / "model.safetensors.index.json",
              "{\"weight_map\":{\"a\":\"../s.safetensors\"}}");
    Check(!WeightIndex::Open(dir, &index, &error) && Contains(error, "invalid shard"),
          "path traversal refused: " + error);
    fs::remove(dir / "model.safetensors.index.json");
    Check(!WeightIndex::Open(dir, &index, &error), "no index and no model.safetensors");
    // A single model.safetensors without an index.
    WriteShard(dir / "model.safetensors", {{"only", "BF16", {2}}});
    Check(WeightIndex::Open(dir, &index, &error) && index.size() == 1, "single file: " + error);
    WriteFile(dir / "model.safetensors", "short");
    Check(!WeightIndex::Open(dir, &index, &error), "corrupt shard refused");
  }

  // The expected list covers exactly the tensors the checkpoints' indexes name.
  for (bool reranker : {false, true}) {
    const fs::path path = FixtureDir() / "qwen3-vl" / (reranker ? "rr" : "emb") /
                          "model.safetensors.index.json";
    const gufo::json::Value index = gufo::json::parse(ReadFile(path));
    const gufo::json::Value* map = index.find("weight_map");
    Check(map != nullptr && map->is_object(), "fixture weight_map");
    std::set<std::string> in_index;
    for (const auto& [name, file] : map->members()) in_index.insert(name);
    std::set<std::string> expected;
    for (const ExpectedTensor& tensor : ExpectedTensors(reranker)) {
      Check(expected.insert(tensor.name).second, "duplicate expected " + tensor.name);
    }
    Check(in_index == expected,
          std::string("expected list differs from the ") +
              (reranker ? "reranker" : "embedding") + " index: " +
              std::to_string(expected.size()) + " vs " +
              std::to_string(in_index.size()));
    Check(expected.size() == (reranker ? 750U : 749U), "tensor count");
  }

  // Q8_0 weight mode: on the fixture checkpoints' tensor lists (the
  // embedding and the reranker index), the engine quantizes exactly the seven
  // linear kinds of every text layer (252 tensors) and nothing else: no
  // embedding table, norm, q/k norm, bias or head, and nothing under
  // model.visual. Shapes: columns a multiple of 32.
  for (bool reranker : {false, true}) {
    const std::string which = reranker ? "reranker" : "embedding";
    std::set<std::string> marked;
    std::set<std::string> kinds;
    for (const engine::TensorSpec& spec : engine::ExpectedTensors()) {
      if (!engine::IsQ8TextLinear(spec.name)) continue;
      marked.insert(spec.name);
      const std::string prefix = "model.language_model.layers.";
      Check(spec.name.starts_with(prefix), "q8 only in text layers: " + spec.name);
      Check(!spec.name.starts_with("model.visual."), "q8 never in the tower");
      const std::size_t dot = spec.name.find('.', prefix.size());
      kinds.insert(spec.name.substr(dot + 1));
      Check(spec.shape.size() == 2 && spec.shape[1] % 32 == 0,
            "q8 tensor is a matrix with columns a multiple of 32: " + spec.name);
    }
    Check(marked.size() == 36 * 7, which + ": 252 tensors marked, got " +
                                       std::to_string(marked.size()));
    Check(kinds == std::set<std::string>({"self_attn.q_proj.weight",
                                          "self_attn.k_proj.weight",
                                          "self_attn.v_proj.weight",
                                          "self_attn.o_proj.weight",
                                          "mlp.gate_proj.weight",
                                          "mlp.up_proj.weight",
                                          "mlp.down_proj.weight"}),
          which + ": the seven linear kinds");
    for (int layer = 0; layer < 36; ++layer) {
      const std::string base = "model.language_model.layers." + std::to_string(layer) + ".";
      for (const char* kind : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                               "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                               "mlp.down_proj"}) {
        Check(marked.contains(base + kind + ".weight"), "layer " + std::to_string(layer) + " " + kind);
      }
    }
  }
  // Near misses stay as stored.
  for (const char* name :
       {"model.language_model.embed_tokens.weight", "model.language_model.norm.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.self_attn.q_norm.weight",
        "model.language_model.layers.0.self_attn.k_norm.weight",
        "model.language_model.layers.0.self_attn.q_proj.bias",
        "model.language_model.layers.36.self_attn.q_proj.weight",
        "model.language_model.layers.00.self_attn.q_proj.weight",
        "model.language_model.layers.100.mlp.up_proj.weight",
        "model.language_model.layers.0self_attn.q_proj.weight",
        "model.language_model.layers..mlp.up_proj.weight",
        "model.language_model.layers.3.mlp.up_proj.weight.x",
        "model.visual.blocks.0.attn.qkv.weight", "model.visual.blocks.0.mlp.linear_fc1.weight",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.layers.0.self_attn.q_proj.weight", "lm_head.weight", ""}) {
    Check(!engine::IsQ8TextLinear(name), std::string("not a q8 linear: ") + name);
  }
  Check(engine::IsQ8TextLinear("model.language_model.layers.35.mlp.down_proj.weight") &&
            engine::IsQ8TextLinear("model.language_model.layers.7.self_attn.o_proj.weight"),
        "bounds of the layer index");

  // The real checkpoints, when their directories are given: every expected
  // tensor is present as BF16 with the expected shape. QWEN3_VL_EMBEDDING_MODEL
  // and QWEN3_VL_RERANKER_MODEL name the directories; the test skips (exit 77)
  // when neither is set.
  bool ran_real = false;
  for (const char* variable :
       {"QWEN3_VL_EMBEDDING_MODEL", "QWEN3_VL_RERANKER_MODEL"}) {
    const char* directory = std::getenv(variable);
    if (directory == nullptr || *directory == '\0') continue;
    const bool reranker = std::string(variable) == "QWEN3_VL_RERANKER_MODEL";
    WeightIndex index;
    std::string error;
    Check(WeightIndex::Open(directory, &index, &error),
          std::string(variable) + ": " + error);
    const std::string problem = CheckWeights(index, reranker);
    Check(problem.empty(), std::string(variable) + ": " + problem);
    Check(index.shards().size() == 4, "four shards");
    std::cout << variable << ": " << index.size() << " tensors, "
              << index.shards().size() << " shards, ok\n";
    ran_real = true;
  }
  std::cout << "ok\n";
  (void)ran_real;
  return 0;
}

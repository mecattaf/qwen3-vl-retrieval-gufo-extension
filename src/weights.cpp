#include "src/weights.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <set>
#include <span>
#include <system_error>
#include <utility>

#include "src/config.hpp"

namespace qwen3_vl_retrieval {
namespace {

namespace fs = std::filesystem;
namespace st = gufo::safetensors;

constexpr std::size_t kMaxIndexBytes = 16 << 20;

bool Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return false;
}

bool ReadText(const fs::path& path, std::size_t limit, std::string* out) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return false;
  }
  out->assign((std::istreambuf_iterator<char>(input)),
              std::istreambuf_iterator<char>());
  return out->size() <= limit;
}

/// The header of one shard, read without mapping the file.
st::Header ReadShardHeader(const fs::path& path) {
  std::error_code size_error;
  const std::uint64_t file_size = fs::file_size(path, size_error);
  if (size_error) {
    throw std::runtime_error("cannot stat " + path.string());
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot read " + path.string());
  }
  std::vector<std::byte> prefix(st::kLengthBytes);
  input.read(reinterpret_cast<char*>(prefix.data()),
             static_cast<std::streamsize>(prefix.size()));
  if (!input) {
    throw std::runtime_error(path.string() + ": shorter than the length prefix");
  }
  const std::uint64_t length = st::HeaderLength(prefix, file_size);
  std::vector<std::byte> header(length);
  input.read(reinterpret_cast<char*>(header.data()),
            static_cast<std::streamsize>(header.size()));
  if (!input) {
    throw std::runtime_error(path.string() + ": truncated header");
  }
  return st::ParseHeader(header, file_size);
}

std::string ShapeText(const std::vector<std::uint64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  }
  return text + "]";
}

void Add(std::vector<ExpectedTensor>* list, std::string name,
         std::vector<std::uint64_t> shape) {
  list->push_back({std::move(name), std::move(shape)});
}

bool InModelNamespace(std::string_view name) {
  return name == "lm_head.weight" ||
         name.starts_with("model.language_model.") ||
         name.starts_with("model.visual.");
}

}  // namespace

bool WeightIndex::Open(const fs::path& model_dir, WeightIndex* out,
                       std::string* error) noexcept {
  try {
    WeightIndex index;
    // tensor name -> shard file name, in index order.
    std::vector<std::pair<std::string, std::string>> mapping;
    const fs::path index_path = model_dir / "model.safetensors.index.json";
    std::error_code exists_error;
    if (fs::exists(index_path, exists_error)) {
      std::string text;
      if (!ReadText(index_path, kMaxIndexBytes, &text)) {
        return Fail(error, "cannot read " + index_path.string());
      }
      const gufo::json::Value root = gufo::json::parse(text);
      const gufo::json::Value* map =
          root.is_object() ? root.find("weight_map") : nullptr;
      if (map == nullptr || !map->is_object()) {
        return Fail(error, index_path.string() + ": no weight_map object");
      }
      for (const auto& [name, file] : map->members()) {
        if (!file.is_string() ||
            fs::path(file.str()).filename().string() != file.str() ||
            fs::path(file.str()).extension() != ".safetensors") {
          return Fail(error, index_path.string() + ": invalid shard for '" +
                                 name + "'");
        }
        mapping.emplace_back(name, file.str());
      }
    } else if (fs::exists(model_dir / "model.safetensors", exists_error)) {
      // A single file: every tensor of its header.
      const fs::path single = model_dir / "model.safetensors";
      const st::Header header = ReadShardHeader(single);
      for (const st::Tensor& tensor : header.tensors) {
        mapping.emplace_back(tensor.name, "model.safetensors");
      }
    } else {
      return Fail(error, "no model.safetensors.index.json or model.safetensors in " +
                             model_dir.string());
    }

    // Read each shard once, in order of first use.
    std::unordered_map<std::string, st::Header> headers;
    for (const auto& [name, file] : mapping) {
      if (headers.find(file) == headers.end()) {
        const fs::path path = model_dir / file;
        headers.emplace(file, ReadShardHeader(path));
        index.shards_.push_back(path);
      }
    }

    for (const auto& [name, file] : mapping) {
      const st::Header& header = headers.at(file);
      const auto found = std::find_if(
          header.tensors.begin(), header.tensors.end(),
          [&name = name](const st::Tensor& tensor) {
            return tensor.name == name;
          });
      if (found == header.tensors.end()) {
        return Fail(error, "tensor '" + name + "' is named for " + file +
                               " but not in its header");
      }
      if (index.by_name_.count(name) != 0) {
        return Fail(error, "tensor '" + name + "' is listed twice");
      }
      TensorLocation location;
      location.name = name;
      location.shard = model_dir / file;
      location.offset = header.payload_offset + found->begin;
      location.bytes = found->end - found->begin;
      location.shape = found->shape;
      location.dtype = found->dtype;
      index.by_name_.emplace(name, index.tensors_.size());
      index.tensors_.push_back(std::move(location));
    }
    // A shard tensor the index does not name would be invisible to loaders.
    std::size_t in_shards = 0;
    for (const auto& [file, header] : headers) {
      in_shards += header.tensors.size();
    }
    if (in_shards != index.tensors_.size()) {
      return Fail(error, "the shards hold " + std::to_string(in_shards) +
                             " tensors but the index names " +
                             std::to_string(index.tensors_.size()));
    }
    if (out != nullptr) {
      *out = std::move(index);
    }
    return true;
  } catch (const std::exception& problem) {
    return Fail(error, problem.what());
  }
}

const TensorLocation* WeightIndex::Find(std::string_view name) const {
  const auto found = by_name_.find(std::string(name));
  return found == by_name_.end() ? nullptr : &tensors_[found->second];
}

std::vector<ExpectedTensor> ExpectedTensors(bool with_lm_head) {
  std::vector<ExpectedTensor> list;
  constexpr std::uint64_t H = kHidden;
  constexpr std::uint64_t Q = std::uint64_t{kHeads} * kHeadDim;
  constexpr std::uint64_t KV = std::uint64_t{kKvHeads} * kHeadDim;
  constexpr std::uint64_t F = kFeedForward;
  const std::string lm = "model.language_model.";
  Add(&list, lm + "embed_tokens.weight", {kVocab, H});
  for (std::uint32_t i = 0; i < kLayers; ++i) {
    const std::string p = lm + "layers." + std::to_string(i) + ".";
    Add(&list, p + "input_layernorm.weight", {H});
    Add(&list, p + "post_attention_layernorm.weight", {H});
    Add(&list, p + "self_attn.q_proj.weight", {Q, H});
    Add(&list, p + "self_attn.k_proj.weight", {KV, H});
    Add(&list, p + "self_attn.v_proj.weight", {KV, H});
    Add(&list, p + "self_attn.o_proj.weight", {H, Q});
    Add(&list, p + "self_attn.q_norm.weight", {kHeadDim});
    Add(&list, p + "self_attn.k_norm.weight", {kHeadDim});
    Add(&list, p + "mlp.gate_proj.weight", {F, H});
    Add(&list, p + "mlp.up_proj.weight", {F, H});
    Add(&list, p + "mlp.down_proj.weight", {H, F});
  }
  Add(&list, lm + "norm.weight", {H});

  constexpr std::uint64_t V = kVisionHidden;
  constexpr std::uint64_t VF = kVisionFeedForward;
  // The merger flattens the 2x2 block of tower rows into one.
  constexpr std::uint64_t M = V * kMergeSize * kMergeSize;
  const std::string vis = "model.visual.";
  Add(&list, vis + "patch_embed.proj.weight",
      {V, 3, kTemporalPatch, kPatchSize, kPatchSize});
  Add(&list, vis + "patch_embed.proj.bias", {V});
  Add(&list, vis + "pos_embed.weight", {kPositionEmbeddings, V});
  for (std::uint32_t i = 0; i < kVisionDepth; ++i) {
    const std::string p = vis + "blocks." + std::to_string(i) + ".";
    for (const char* norm : {"norm1", "norm2"}) {
      Add(&list, p + norm + ".weight", {V});
      Add(&list, p + norm + ".bias", {V});
    }
    Add(&list, p + "attn.qkv.weight", {3 * V, V});
    Add(&list, p + "attn.qkv.bias", {3 * V});
    Add(&list, p + "attn.proj.weight", {V, V});
    Add(&list, p + "attn.proj.bias", {V});
    Add(&list, p + "mlp.linear_fc1.weight", {VF, V});
    Add(&list, p + "mlp.linear_fc1.bias", {VF});
    Add(&list, p + "mlp.linear_fc2.weight", {V, VF});
    Add(&list, p + "mlp.linear_fc2.bias", {V});
  }
  // The final merger normalises per tower row; the DeepStack mergers
  // normalise after the 2x2 flatten.
  Add(&list, vis + "merger.norm.weight", {V});
  Add(&list, vis + "merger.norm.bias", {V});
  Add(&list, vis + "merger.linear_fc1.weight", {M, M});
  Add(&list, vis + "merger.linear_fc1.bias", {M});
  Add(&list, vis + "merger.linear_fc2.weight", {kVisionOutHidden, M});
  Add(&list, vis + "merger.linear_fc2.bias", {kVisionOutHidden});
  for (std::size_t i = 0; i < kDeepstackLayers.size(); ++i) {
    const std::string p = vis + "deepstack_merger_list." + std::to_string(i) + ".";
    Add(&list, p + "norm.weight", {M});
    Add(&list, p + "norm.bias", {M});
    Add(&list, p + "linear_fc1.weight", {M, M});
    Add(&list, p + "linear_fc1.bias", {M});
    Add(&list, p + "linear_fc2.weight", {kVisionOutHidden, M});
    Add(&list, p + "linear_fc2.bias", {kVisionOutHidden});
  }
  if (with_lm_head) {
    Add(&list, "lm_head.weight", {kVocab, H});
  }
  return list;
}

std::string CheckTensors(const WeightIndex& index,
                         const std::vector<ExpectedTensor>& expected) {
  std::set<std::string_view> wanted;
  for (const ExpectedTensor& want : expected) {
    wanted.insert(want.name);
    const TensorLocation* have = index.Find(want.name);
    if (have == nullptr) {
      return "missing tensor " + want.name;
    }
    if (have->dtype != st::Dtype::kBF16) {
      return "tensor " + want.name + " is " +
             std::string(st::Name(have->dtype)) + ", expected BF16";
    }
    if (have->shape != want.shape) {
      return "tensor " + want.name + " has shape " + ShapeText(have->shape) +
             ", expected " + ShapeText(want.shape);
    }
  }
  for (const TensorLocation& have : index.tensors()) {
    if (InModelNamespace(have.name) && wanted.count(have.name) == 0) {
      return "unexpected tensor " + have.name;
    }
  }
  return {};
}

std::string CheckWeights(const WeightIndex& index, bool with_lm_head) {
  return CheckTensors(index, ExpectedTensors(with_lm_head));
}

}  // namespace qwen3_vl_retrieval

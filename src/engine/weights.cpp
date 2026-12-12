// Ported from Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/weights.cpp,
// MIT: lines 19-53 (metadata checks), 104-115 (ReadJson), 137-173 (the
// Qwen3-VL text encoder configuration, here the root config.json),
// 242-262 (sharded index) and 266-353 (mapping, groups, lookup). The
// Diffusers components (DiT, VAE, scheduler, processor) are removed.
#include "src/engine/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <gufo/ext/mapped_prefetch.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>

#include "src/engine/tables.hpp"

namespace qwen3_vl_retrieval::engine {
namespace {

namespace json = gufo::json;
namespace safetensors = gufo::safetensors;

constexpr std::string_view kOnly8B =
    " (this extension runs the Qwen3-VL-8B checkpoints only)";

std::size_t Integer(const json::Value& value) {
  const double number = value.as_double(-1);
  if (!value.is_number() || !std::isfinite(number) || number < 0 ||
      number > (1ULL << 40) ||
      number != static_cast<double>(static_cast<std::uint64_t>(number)))
    throw std::runtime_error("invalid Qwen3-VL integer metadata");
  return static_cast<std::size_t>(number);
}

void Boolean(const json::Value& object, std::string_view key, bool expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_bool() || value->as_bool() != expected)
    throw std::runtime_error("unsupported Qwen3-VL configuration: " +
                             std::string(key) + std::string(kOnly8B));
}

void Equal(const json::Value& object, std::string_view key, double expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_number() || value->as_double() != expected)
    throw std::runtime_error("unsupported Qwen3-VL configuration: " +
                             std::string(key) + std::string(kOnly8B));
}

void ArrayEqual(const json::Value& object, std::string_view key,
                std::initializer_list<int> expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_array() || value->size() != expected.size())
    throw std::runtime_error("invalid Qwen3-VL array: " + std::string(key));
  std::size_t index = 0;
  for (int item : expected) {
    if (Integer(value->items()[index++]) != static_cast<std::size_t>(item))
      throw std::runtime_error("unsupported Qwen3-VL array: " +
                               std::string(key) + std::string(kOnly8B));
  }
}

}  // namespace

json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  if (!in || size <= 0 || size > (32 << 20))
    throw std::runtime_error("cannot read Qwen3-VL metadata: " +
                             path.string());
  std::string data(static_cast<std::size_t>(size), '\0');
  in.seekg(0);
  if (!in.read(data.data(), size))
    throw std::runtime_error("truncated Qwen3-VL metadata: " + path.string());
  return json::parse(data);
}

void ValidateConfig(const json::Value& config) {
  if (config.member_str("model_type") != "qwen3_vl")
    throw std::runtime_error("expected a Qwen3-VL checkpoint (model_type "
                             "qwen3_vl)");
  Equal(config, "image_token_id", kImagePadId);
  const auto* tc = config.find("text_config");
  const auto* vc = config.find("vision_config");
  if (!tc || !vc)
    throw std::runtime_error("missing Qwen3-VL configuration");
  for (auto [key, value] : {std::pair{"hidden_size", kTextHidden},
                            {"intermediate_size", kTextFfn},
                            {"num_hidden_layers", kTextLayers},
                            {"num_attention_heads", kTextHeads},
                            {"num_key_value_heads", kTextKvHeads},
                            {"head_dim", kHeadDim},
                            {"vocab_size", kVocab}})
    Equal(*tc, key, value);
  Equal(*tc, "rms_norm_eps", 1e-6);
  Equal(*tc, "rope_theta", 5000000);
  const auto* rope = tc->find("rope_scaling");
  if (!rope || rope->member_str("rope_type") != "default" ||
      !rope->find("mrope_interleaved") ||
      !rope->find("mrope_interleaved")->as_bool())
    throw std::runtime_error("unsupported Qwen3-VL rotary configuration");
  ArrayEqual(*rope, "mrope_section", {24, 20, 20});
  for (auto [key, value] : {std::pair{"hidden_size", kVisionHidden},
                            {"intermediate_size", kVisionFfn},
                            {"depth", kVisionLayers},
                            {"num_heads", kVisionHeads},
                            {"patch_size", kPatchSize},
                            {"spatial_merge_size", kMergeSize},
                            {"temporal_patch_size", kTemporalPatch},
                            {"num_position_embeddings", kPositionEmbeddings},
                            {"out_hidden_size", kTextHidden}})
    Equal(*vc, key, value);
  ArrayEqual(*vc, "deepstack_visual_indexes", {8, 16, 24});
  if (tc->member_str("hidden_act") != "silu" ||
      vc->member_str("hidden_act") != "gelu_pytorch_tanh")
    throw std::runtime_error("unsupported Qwen3-VL activation");
  Boolean(*tc, "attention_bias", false);
}

Weights::Weights(const std::filesystem::path& root) {
  ValidateConfig(ReadJson(root / "config.json"));
  const auto single = root / "model.safetensors";
  if (std::filesystem::exists(single)) {
    Load(single);
  } else {
    const auto manifest = ReadJson(root / "model.safetensors.index.json");
    const auto* weight_map = manifest.find("weight_map");
    if (!weight_map || !weight_map->is_object())
      throw std::runtime_error("missing safetensors weight map");
    std::set<std::string> shards;
    for (const auto& [name, file] : weight_map->members()) {
      if (!file.is_string() ||
          std::filesystem::path(file.str()).filename().string() != file.str())
        throw std::runtime_error("invalid safetensors shard path");
      // Shards that hold only tensors the engine never reads stay unmapped.
      if (IsEngineTensor(name))
        shards.insert(file.str());
    }
    for (const auto& shard : shards)
      Load(root / shard);
    for (const auto& [name, file] : weight_map->members()) {
      (void)file;
      if (IsEngineTensor(name) && !Contains(name))
        throw std::runtime_error("missing safetensors tensor " + name);
    }
  }
  for (const auto& spec : ExpectedTensors()) {
    const auto it = weights_.find(spec.name);
    if (it == weights_.end())
      throw std::runtime_error("missing Qwen3-VL tensor " + spec.name);
    if (!std::equal(it->second.shape.begin(), it->second.shape.end(),
                    spec.shape.begin(), spec.shape.end()))
      throw std::runtime_error("unexpected shape of Qwen3-VL tensor " +
                               spec.name + std::string(kOnly8B));
  }
  if (weights_.size() != ExpectedTensors().size())
    throw std::runtime_error("unexpected tensors in the Qwen3-VL checkpoint");
}

void Weights::Load(const std::filesystem::path& path) {
  std::string open_error;
  auto mapped = std::make_shared<gufo::platform::ReadOnlyMappedFile>(
      gufo::platform::ReadOnlyMappedFile::Open(path, &open_error));
  if (!mapped->valid())
    throw std::runtime_error("cannot open " + path.string() +
                             (open_error.empty() ? "" : ": " + open_error));
  const auto size = mapped->size();
  const void* data = mapped->data();
  // Retain the handle backing the mapping: reopening the pathname could read
  // a replacement file with different tensor contents or offsets.
  const auto file = mapped->PlatformHandle();
  safetensors::Header header;
  try {
    header = safetensors::Parse(
        std::span(static_cast<const std::byte*>(data), size));
  } catch (const safetensors::Error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
  for (const auto& entry : header.tensors) {
    const auto& name = entry.name;
    if (!IsEngineTensor(name))
      continue;
    if (entry.dtype != safetensors::Dtype::kBF16 &&
        entry.dtype != safetensors::Dtype::kF32)
      throw std::runtime_error("unsupported Qwen3-VL weight dtype " +
                               std::string(safetensors::Name(entry.dtype)));
    if (entry.begin == entry.end)
      throw std::runtime_error(path.string() + ": " + name +
                               ": tensor has no elements");
    Weight weight;
    weight.bf16 = entry.dtype == safetensors::Dtype::kBF16;
    // The reader bounds each dimension by the int range.
    for (const auto dim : entry.shape)
      weight.shape.push_back(static_cast<int>(dim));
    weight.offset = header.payload_offset + entry.begin;
    weight.data = static_cast<const char*>(data) + weight.offset;
    weight.bytes = entry.end - entry.begin;
    weight.file = static_cast<std::uint32_t>(files_.size());
    bytes_ += weight.bf16 ? weight.bytes : weight.bytes / 2;
    if (!weights_.emplace(name, std::move(weight)).second)
      throw std::runtime_error("duplicate tensor " + name);
  }
  mappings_.push_back(std::move(mapped));
  regions_.emplace_back(static_cast<const std::byte*>(data), size);
  files_.push_back({.data = data,
                    .size = size,
                    .file_descriptor = file,
                    .source_path = path});
}

void Weights::Prefetch(std::string_view prefix) const {
  for (const auto region : regions_) {
    const auto base = reinterpret_cast<std::uintptr_t>(region.data());
    std::size_t begin = region.size(), end = 0;
    for (auto it = weights_.lower_bound(prefix);
         it != weights_.end() && it->first.starts_with(prefix); ++it) {
      const auto address = reinterpret_cast<std::uintptr_t>(it->second.data);
      if (address < base || address - base >= region.size())
        continue;
      const auto offset = address - base;
      begin = std::min(begin, offset);
      end = std::max(end, offset + it->second.bytes);
    }
    if (end > begin)
      gufo::core::PrefaultMappedRange(region.data() + begin, end - begin);
  }
}

std::vector<std::pair<std::string_view, const Weight*>> Weights::Group(
    std::string_view prefix) const {
  std::vector<std::pair<std::string_view, const Weight*>> group;
  for (auto it = weights_.lower_bound(prefix);
       it != weights_.end() && it->first.starts_with(prefix); ++it)
    group.emplace_back(it->first, &it->second);
  return group;
}

const Weight& Weights::Get(std::string_view name) const {
  const auto it = weights_.find(name);
  if (it == weights_.end())
    throw std::runtime_error("missing Qwen3-VL tensor " + std::string(name));
  return it->second;
}

bool Weights::Contains(std::string_view name) const {
  return weights_.contains(name);
}

}  // namespace qwen3_vl_retrieval::engine

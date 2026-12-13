#include "src/config.hpp"

#include <cmath>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace qwen3_vl_retrieval {
namespace {

namespace json = gufo::json;

constexpr std::size_t kMaxConfigBytes = 1 << 20;

[[noreturn]] void Reject(const std::string& field, const std::string& why) {
  throw std::runtime_error("config.json: " + field + ": " + why);
}

std::string Describe(const json::Value& value) {
  if (value.is_number()) {
    std::ostringstream out;
    out << value.as_double();
    return out.str();
  }
  if (value.is_string()) {
    return "\"" + value.str() + "\"";
  }
  if (value.is_bool()) {
    return value.as_bool() ? "true" : "false";
  }
  if (value.is_null()) {
    return "null";
  }
  return value.is_array() ? "an array" : "an object";
}

const json::Value& Member(const json::Value& object, const std::string& path,
                          const char* key) {
  const json::Value* found = object.is_object() ? object.find(key) : nullptr;
  if (found == nullptr) {
    Reject(path + key, "missing");
  }
  return *found;
}

void ExpectNumber(const json::Value& object, const std::string& path,
                  const char* key, double want) {
  const json::Value& value = Member(object, path, key);
  if (!value.is_number() || value.as_double() != want) {
    std::ostringstream message;
    message << "expected " << want << ", found " << Describe(value);
    Reject(path + key, message.str());
  }
}

void ExpectString(const json::Value& object, const std::string& path,
                  const char* key, const std::string& want) {
  const json::Value& value = Member(object, path, key);
  if (!value.is_string() || value.str() != want) {
    Reject(path + key,
           "expected \"" + want + "\", found " + Describe(value));
  }
}

void ExpectBool(const json::Value& object, const std::string& path,
                const char* key, bool want) {
  const json::Value& value = Member(object, path, key);
  if (!value.is_bool() || value.as_bool() != want) {
    Reject(path + key, std::string("expected ") + (want ? "true" : "false") +
                           ", found " + Describe(value));
  }
}

void ExpectIntArray(const json::Value& object, const std::string& path,
                    const char* key, const std::array<std::uint32_t, 3>& want) {
  const json::Value& value = Member(object, path, key);
  bool ok = value.is_array() && value.items().size() == want.size();
  for (std::size_t i = 0; ok && i < want.size(); ++i) {
    const json::Value& item = value.items()[i];
    ok = item.is_number() && item.as_double() == static_cast<double>(want[i]);
  }
  if (!ok) {
    Reject(path + key, "expected [" + std::to_string(want[0]) + ", " +
                           std::to_string(want[1]) + ", " +
                           std::to_string(want[2]) + "]");
  }
}

}  // namespace

bool ParseConfig(std::string_view text, Config* config,
                 std::string* error) noexcept {
  try {
    if (text.size() > kMaxConfigBytes) {
      Reject("file", "larger than 1 MiB");
    }
    const json::Value root = json::parse(text);
    if (!root.is_object()) {
      Reject("(root)", "not an object");
    }
    ExpectString(root, "", "model_type", "qwen3_vl");
    (void)Member(root, "", "text_config");
    (void)Member(root, "", "vision_config");
    const json::Value& text_config = *root.find("text_config");
    const json::Value& vision = *root.find("vision_config");
    if (!text_config.is_object()) {
      Reject("text_config", "not an object");
    }
    if (!vision.is_object()) {
      Reject("vision_config", "not an object");
    }

    const std::string t = "text_config.";
    ExpectNumber(text_config, t, "num_hidden_layers", kLayers);
    ExpectNumber(text_config, t, "hidden_size", kHidden);
    ExpectNumber(text_config, t, "intermediate_size", kFeedForward);
    ExpectNumber(text_config, t, "num_attention_heads", kHeads);
    ExpectNumber(text_config, t, "num_key_value_heads", kKvHeads);
    ExpectNumber(text_config, t, "head_dim", kHeadDim);
    ExpectNumber(text_config, t, "vocab_size", kVocab);
    ExpectNumber(text_config, t, "rms_norm_eps", kRmsEps);
    ExpectNumber(text_config, t, "rope_theta", kRopeTheta);
    ExpectString(text_config, t, "hidden_act", "silu");
    ExpectBool(text_config, t, "attention_bias", false);
    const json::Value& rope = Member(text_config, t, "rope_scaling");
    if (!rope.is_object()) {
      Reject(t + "rope_scaling", "not an object");
    }
    const std::string r = t + "rope_scaling.";
    ExpectString(rope, r, "rope_type", "default");
    ExpectBool(rope, r, "mrope_interleaved", true);
    ExpectIntArray(rope, r, "mrope_section", kMropeSection);

    const std::string v = "vision_config.";
    ExpectNumber(vision, v, "depth", kVisionDepth);
    ExpectNumber(vision, v, "hidden_size", kVisionHidden);
    ExpectNumber(vision, v, "intermediate_size", kVisionFeedForward);
    ExpectNumber(vision, v, "num_heads", kVisionHeads);
    ExpectNumber(vision, v, "in_channels", 3);
    ExpectNumber(vision, v, "patch_size", kPatchSize);
    ExpectNumber(vision, v, "spatial_merge_size", kMergeSize);
    ExpectNumber(vision, v, "temporal_patch_size", kTemporalPatch);
    ExpectNumber(vision, v, "num_position_embeddings", kPositionEmbeddings);
    ExpectNumber(vision, v, "out_hidden_size", kVisionOutHidden);
    ExpectString(vision, v, "hidden_act", "gelu_pytorch_tanh");
    ExpectIntArray(vision, v, "deepstack_visual_indexes", kDeepstackLayers);

    ExpectNumber(root, "", "image_token_id", kImageTokenId);
    ExpectNumber(root, "", "vision_start_token_id", kVisionStartId);
    ExpectNumber(root, "", "vision_end_token_id", kVisionEndId);
    // Both checkpoints keep the output projection apart from the embedding
    // table; a tied one would drop lm_head and change the reranker head.
    ExpectBool(root, "", "tie_word_embeddings", false);

    if (config != nullptr) {
      config->layers = kLayers;
      config->hidden = kHidden;
      config->vocab = kVocab;
      config->tie_word_embeddings = false;
      config->image_token_id = kImageTokenId;
    }
    return true;
  } catch (const std::exception& problem) {
    if (error != nullptr) {
      *error = problem.what();
    }
    return false;
  }
}

bool ResolveWeights(const std::string* value, bool q8_offered, bool q8_default,
                    bool* q8, std::string* error) {
  bool result = q8_offered && q8_default;
  if (value != nullptr) {
    if (*value == "q8_0") {
      if (!q8_offered) {
        if (error != nullptr) {
          *error = std::string(kWeightsOption) +
                   " q8_0: this model is not offered in Q8_0; use bf16";
        }
        return false;
      }
      result = true;
    } else if (*value == "bf16") {
      result = false;
    } else {
      if (error != nullptr) {
        *error = std::string(kWeightsOption) + " must be q8_0 or bf16, not \"" +
                 *value + "\"";
      }
      return false;
    }
  }
  if (q8 != nullptr) {
    *q8 = result;
  }
  return true;
}

bool ReadConfig(const std::filesystem::path& model_dir, Config* config,
                std::string* error) noexcept {
  try {
    const std::filesystem::path path = model_dir / "config.json";
    std::ifstream input(path, std::ios::binary);
    if (!input) {
      if (error != nullptr) {
        *error = "cannot read " + path.string();
      }
      return false;
    }
    std::string text((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
    return ParseConfig(text, config, error);
  } catch (const std::exception& problem) {
    if (error != nullptr) {
      *error = problem.what();
    }
    return false;
  }
}

}  // namespace qwen3_vl_retrieval

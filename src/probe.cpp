#include "src/probe.hpp"

#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <utility>

#include "src/config.hpp"

namespace qwen3_vl_retrieval {
namespace {

namespace fs = std::filesystem;
namespace json = gufo::json;

constexpr std::size_t kMaxSmallFileBytes = 1 << 20;
constexpr std::size_t kMaxIndexBytes = 16 << 20;

bool Slurp(const fs::path& path, std::size_t limit, std::string* out) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return false;
  }
  out->assign((std::istreambuf_iterator<char>(input)),
              std::istreambuf_iterator<char>());
  return out->size() <= limit;
}

/// Whether the index names `lm_head.weight`; the reason in `*why` when the
/// index cannot be read.
bool IndexHasLmHead(const fs::path& root, bool* has, std::string* why) {
  const fs::path path = root / std::string(kIndexPath);
  std::string text;
  if (!Slurp(path, kMaxIndexBytes, &text)) {
    *why = "cannot read " + std::string(kIndexPath);
    return false;
  }
  const json::Value index = json::parse(text);
  const json::Value* map = index.is_object() ? index.find("weight_map") : nullptr;
  if (map == nullptr || !map->is_object()) {
    *why = std::string(kIndexPath) + " has no weight_map object";
    return false;
  }
  *has = map->find("lm_head.weight") != nullptr;
  return true;
}

/// The checks both probes share: the config and the index (lm_head decides).
std::string ExplainCommon(const fs::path& root, bool* has_lm_head) {
  std::error_code status_error;
  if (!fs::is_directory(root, status_error)) {
    return root.string() + " is not a directory";
  }
  std::string error;
  if (!ReadConfig(root, nullptr, &error)) {
    return error;
  }
  std::string why;
  if (!IndexHasLmHead(root, has_lm_head, &why)) {
    return why;
  }
  return {};
}

}  // namespace

std::string ExplainEmbedding(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    bool has_lm_head = false;
    if (std::string why = ExplainCommon(root, &has_lm_head); !why.empty()) {
      return why;
    }
    std::string text;
    if (!Slurp(root / std::string(kPoolingConfigPath), kMaxSmallFileBytes,
               &text)) {
      return "no " + std::string(kPoolingConfigPath) +
             ": not a Qwen3-VL embedding directory";
    }
    const json::Value pooling = json::parse(text);
    const json::Value* mode =
        pooling.is_object() ? pooling.find("pooling_mode") : nullptr;
    if (mode == nullptr || !mode->is_string() || mode->str() != "lasttoken") {
      return std::string(kPoolingConfigPath) +
             ": pooling_mode is not \"lasttoken\"";
    }
    const json::Value* width = pooling.find("embedding_dimension");
    if (width != nullptr &&
        (!width->is_number() || width->as_double() != kHidden)) {
      return std::string(kPoolingConfigPath) + ": embedding_dimension is not " +
             std::to_string(kHidden);
    }
    if (has_lm_head) {
      return "the safetensors index names lm_head.weight: a reranker "
             "checkpoint, not an embedding one";
    }
    return {};
  } catch (const std::exception& problem) {
    return problem.what();
  }
}

std::string ExplainReranker(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    bool has_lm_head = false;
    if (std::string why = ExplainCommon(root, &has_lm_head); !why.empty()) {
      return why;
    }
    LogitScore score;
    std::string error;
    if (!ReadLogitScore(model_root, &score, &error)) {
      return error;
    }
    if (!has_lm_head) {
      return "the safetensors index has no lm_head.weight: not a reranker "
             "checkpoint";
    }
    return {};
  } catch (const std::exception& problem) {
    return problem.what();
  }
}

bool ProbeEmbedding(std::string_view model_root) noexcept {
  return ExplainEmbedding(model_root).empty();
}

bool ProbeReranker(std::string_view model_root) noexcept {
  return ExplainReranker(model_root).empty();
}

bool ResolveEmbedding(std::string_view model_root,
                      std::map<std::string, std::string>* prompts,
                      std::string* error) {
  const std::string why = ExplainEmbedding(model_root);
  if (!why.empty()) {
    if (error != nullptr) {
      *error = why;
    }
    return false;
  }
  if (prompts != nullptr) {
    prompts->clear();
  }
  return true;
}

bool ReadLogitScore(std::string_view model_root, LogitScore* out,
                    std::string* error) noexcept {
  try {
    const fs::path path = fs::path(std::string(model_root)) /
                          std::string(kLogitScoreConfigPath);
    std::string text;
    if (!Slurp(path, kMaxSmallFileBytes, &text)) {
      if (error != nullptr) {
        *error = "no " + std::string(kLogitScoreConfigPath) +
                 ": not a Qwen3-VL reranker directory";
      }
      return false;
    }
    const json::Value root = json::parse(text);
    LogitScore score;
    for (auto [key, target] :
         {std::pair<const char*, std::uint32_t*>{"true_token_id",
                                                  &score.true_token_id},
          {"false_token_id", &score.false_token_id}}) {
      const json::Value* value = root.is_object() ? root.find(key) : nullptr;
      if (value == nullptr || !value->is_number() ||
          value->as_double() < 0 ||
          value->as_double() >= static_cast<double>(kVocab) ||
          value->as_double() != std::floor(value->as_double())) {
        if (error != nullptr) {
          *error = std::string(kLogitScoreConfigPath) + ": " + key +
                   " is missing or not a token id";
        }
        return false;
      }
      *target = static_cast<std::uint32_t>(value->as_double());
    }
    if (out != nullptr) {
      *out = score;
    }
    return true;
  } catch (const std::exception& problem) {
    if (error != nullptr) {
      *error = problem.what();
    }
    return false;
  }
}

}  // namespace qwen3_vl_retrieval

#include "src/rerank/head.hpp"

#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <utility>

#include "src/engine/engine.hpp"
#include "src/weights.hpp"

namespace qwen3_vl_retrieval::rerank {
namespace {

namespace st = gufo::safetensors;

bool Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return false;
}

constexpr std::string_view kLmHead = "lm_head.weight";

}  // namespace

float Bf16ToFloat(std::uint16_t bits) noexcept {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float value = 0;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

float Head::Sigmoid(float logit) {
  if (logit >= 0.0F) {
    return 1.0F / (1.0F + std::exp(-logit));
  }
  const float e = std::exp(logit);
  return e / (1.0F + e);
}

bool Head::FromBf16Rows(const LogitScore& ids,
                        std::span<const std::uint16_t> true_row,
                        std::span<const std::uint16_t> false_row, Head* out,
                        std::string* error) noexcept {
  try {
    if (true_row.size() != kHiddenSize || false_row.size() != kHiddenSize) {
      return Fail(error, "lm_head rows must be " + std::to_string(kHiddenSize) +
                             " values wide");
    }
    Head head;
    head.ids_ = ids;
    head.direction_.resize(kHiddenSize);
    for (std::size_t i = 0; i < kHiddenSize; ++i) {
      head.direction_[i] = Bf16ToFloat(true_row[i]) - Bf16ToFloat(false_row[i]);
      if (!std::isfinite(head.direction_[i])) {
        return Fail(error, "lm_head rows hold a non-finite value at column " +
                               std::to_string(i));
      }
    }
    if (out != nullptr) {
      *out = std::move(head);
    }
    return true;
  } catch (const std::exception& problem) {
    return Fail(error, problem.what());
  }
}

bool Head::LoadRows(const std::filesystem::path& model_dir,
                    const LogitScore& ids, Head* out,
                    std::string* error) noexcept {
  try {
    WeightIndex index;
    std::string why;
    if (!WeightIndex::Open(model_dir, &index, &why)) {
      return Fail(error, why);
    }
    const TensorLocation* lm_head = index.Find(kLmHead);
    if (lm_head == nullptr) {
      return Fail(error, "the checkpoint has no lm_head.weight (the reranker "
                         "head)");
    }
    if (lm_head->dtype != st::Dtype::kBF16) {
      return Fail(error, "lm_head.weight is not BF16");
    }
    if (lm_head->shape.size() != 2 || lm_head->shape[1] != kHiddenSize) {
      return Fail(error, "lm_head.weight must be [rows, " +
                             std::to_string(kHiddenSize) + "]");
    }
    const std::uint64_t rows = lm_head->shape[0];
    if (ids.true_token_id >= rows || ids.false_token_id >= rows) {
      return Fail(error, "token ids " + std::to_string(ids.true_token_id) +
                             " and " + std::to_string(ids.false_token_id) +
                             " are outside lm_head.weight's " +
                             std::to_string(rows) + " rows");
    }
    constexpr std::uint64_t kRowBytes = kHiddenSize * sizeof(std::uint16_t);
    if (lm_head->bytes != rows * kRowBytes) {
      return Fail(error, "lm_head.weight's byte size does not match its shape");
    }
    std::ifstream file(lm_head->shard, std::ios::binary);
    if (!file) {
      return Fail(error, "cannot read " + lm_head->shard.string());
    }
    const auto read_row = [&](std::uint32_t row,
                              std::vector<std::uint16_t>* values) {
      values->resize(kHiddenSize);
      file.seekg(static_cast<std::streamoff>(lm_head->offset +
                                             std::uint64_t{row} * kRowBytes));
      file.read(reinterpret_cast<char*>(values->data()),
                static_cast<std::streamsize>(kRowBytes));
      return static_cast<bool>(file);
    };
    // The file holds little-endian values; this extension builds for
    // little-endian Linux only, so the bytes are the BF16 patterns.
    std::vector<std::uint16_t> true_row;
    std::vector<std::uint16_t> false_row;
    if (!read_row(ids.true_token_id, &true_row) ||
        !read_row(ids.false_token_id, &false_row)) {
      return Fail(error, "cannot read lm_head.weight rows from " +
                             lm_head->shard.string());
    }
    return FromBf16Rows(ids, true_row, false_row, out, error);
  } catch (const std::exception& problem) {
    return Fail(error, problem.what());
  }
}

bool Head::Load(const std::filesystem::path& model_dir, Head* out,
                std::string* error) noexcept {
  try {
    LogitScore ids;
    std::string why;
    if (!ReadLogitScore(model_dir.string(), &ids, &why)) {
      return Fail(error, why);
    }
    if (ids.true_token_id != kExpectedTrueTokenId ||
        ids.false_token_id != kExpectedFalseTokenId) {
      return Fail(error,
                  std::string(kLogitScoreConfigPath) + " names token ids " +
                      std::to_string(ids.true_token_id) + " and " +
                      std::to_string(ids.false_token_id) + "; this extension "
                      "serves the checkpoint's " +
                      std::to_string(kExpectedTrueTokenId) + " (yes) and " +
                      std::to_string(kExpectedFalseTokenId) + " (no)");
    }
    return LoadRows(model_dir, ids, out, error);
  } catch (const std::exception& problem) {
    return Fail(error, problem.what());
  }
}

float Head::LogitDifference(std::span<const float> hidden) const {
  if (hidden.size() != direction_.size() || direction_.empty()) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  double sum = 0.0;
  for (std::size_t i = 0; i < direction_.size(); ++i) {
    sum += static_cast<double>(direction_[i]) * static_cast<double>(hidden[i]);
  }
  return static_cast<float>(sum);
}

float Head::Score(std::span<const float> hidden) const {
  return Sigmoid(LogitDifference(hidden));
}

}  // namespace qwen3_vl_retrieval::rerank

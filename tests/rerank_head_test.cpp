// CPU test of the reranker's yes/no head on synthetic checkpoints: the two
// lm_head rows are read through the weight index (BF16 to float32), the score
// matches a hand computation, and a missing or wrong 1_LogitScore config, a
// missing or malformed lm_head are rejected.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "src/config.hpp"
#include "src/engine/engine.hpp"
#include "src/rerank/head.hpp"
#include "tests/support.hpp"

namespace {

namespace fs = std::filesystem;
using namespace qwen3_vl_retrieval;
using qwen3_vl_retrieval::rerank::Head;
using testing::Check;
using testing::Contains;
using testing::ScratchDir;
using testing::WriteFile;

constexpr std::uint64_t kRowBytes = kHiddenSize * 2;

std::uint16_t Bf16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<std::uint16_t>(bits >> 16);
}

struct Patch {
  std::uint64_t row;
  std::vector<std::pair<std::size_t, float>> values;  // column, value
};

/// Writes `dir`/model.safetensors holding only lm_head.weight, `rows` x
/// `cols` of `dtype`, zero except for `patches` (BF16 values). The file is
/// sparse: its size is set, only the patched cells are written.
void WriteLmHead(const fs::path& dir, std::uint64_t rows, std::uint64_t cols,
                 const std::string& dtype, const std::vector<Patch>& patches) {
  const std::uint64_t width = dtype == "F32" ? 4 : 2;
  const std::uint64_t data_bytes = rows * cols * width;
  const std::string header =
      "{\"lm_head.weight\":{\"dtype\":\"" + dtype + "\",\"shape\":[" +
      std::to_string(rows) + "," + std::to_string(cols) +
      "],\"data_offsets\":[0," + std::to_string(data_bytes) + "]}}";
  std::string prefix(8, '\0');
  for (int i = 0; i < 8; ++i) {
    prefix[static_cast<std::size_t>(i)] =
        static_cast<char>((header.size() >> (8 * i)) & 0xFF);
  }
  prefix += header;
  const fs::path path = dir / "model.safetensors";
  WriteFile(path, prefix);
  fs::resize_file(path, prefix.size() + data_bytes);
  std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
  for (const Patch& patch : patches) {
    for (const auto& [column, value] : patch.values) {
      const std::uint16_t bits = Bf16(value);
      file.seekp(static_cast<std::streamoff>(prefix.size() +
                                             (patch.row * cols + column) * width));
      file.write(reinterpret_cast<const char*>(&bits), sizeof(bits));
    }
  }
  Check(static_cast<bool>(file), "write synthetic lm_head");
}

void WriteLogitScore(const fs::path& dir, const std::string& content) {
  WriteFile(dir / "1_LogitScore" / "config.json", content);
}

}  // namespace

int main() {
  testing::TestName() = "qwen3_vl_retrieval.rerank_head";

  // Two BF16 rows and a hand-computed score. w = row_true - row_false =
  // [1.0, -0.75, 3.0, 0...]; h = [2, 4, 0.5, 0...]; w.h = 2 - 3 + 1.5 = 0.5;
  // sigmoid(0.5) = 0.6224593312.
  {
    ScratchDir scratch;
    WriteLmHead(scratch.path(), 6, kHiddenSize, "BF16",
                {{4, {{0, 1.5F}, {1, -0.5F}, {2, 2.0F}}},
                 {1, {{0, 0.5F}, {1, 0.25F}, {2, -1.0F}}},
                 {3, {{0, 100.0F}}}});  // another row stays unread
    Head head;
    std::string error;
    Check(Head::LoadRows(scratch.path(), LogitScore{4, 1}, &head, &error),
          "LoadRows: " + error);
    Check(head.valid() && head.direction().size() == kHiddenSize, "head size");
    Check(head.ids().true_token_id == 4 && head.ids().false_token_id == 1,
          "ids kept");
    Check(head.direction()[0] == 1.0F && head.direction()[1] == -0.75F &&
              head.direction()[2] == 3.0F && head.direction()[3] == 0.0F,
          "direction is row_true - row_false");
    std::vector<float> hidden(kHiddenSize, 0.0F);
    hidden[0] = 2.0F;
    hidden[1] = 4.0F;
    hidden[2] = 0.5F;
    Check(head.LogitDifference(hidden) == 0.5F, "logit difference is 0.5");
    const float expected = 0.6224593312F;
    Check(std::fabs(head.Score(hidden) - expected) < 1e-6F,
          "score is sigmoid(0.5)");
    // Wrong width: no score.
    std::vector<float> short_hidden(kHiddenSize - 1, 1.0F);
    Check(std::isnan(head.LogitDifference(short_hidden)), "wrong width is NaN");

    // Large magnitudes of either sign stay finite and in [0, 1].
    hidden.assign(kHiddenSize, 0.0F);
    hidden[0] = 200.0F;
    Check(head.Score(hidden) == 1.0F, "logit 200 scores 1");
    hidden[0] = -200.0F;
    const float low = head.Score(hidden);
    Check(std::isfinite(low) && low >= 0.0F && low < 1e-30F,
          "logit -200 scores about 0, finite");
    // An id outside the matrix, and the same ids as rows 4 and 1 swapped.
    Check(!Head::LoadRows(scratch.path(), LogitScore{6, 1}, &head, &error) &&
              Contains(error, "outside"),
          "id beyond the rows rejected");
    Head swapped;
    Check(Head::LoadRows(scratch.path(), LogitScore{1, 4}, &swapped, &error),
          "swapped ids load");
    Check(swapped.direction()[0] == -1.0F, "swapped ids negate the direction");
  }

  // Sigmoid itself.
  {
    Check(Head::Sigmoid(0.0F) == 0.5F, "sigmoid(0)");
    Check(std::fabs(Head::Sigmoid(2.0F) + Head::Sigmoid(-2.0F) - 1.0F) < 1e-6F,
          "sigmoid symmetry");
    Check(Head::Sigmoid(std::numeric_limits<float>::infinity()) == 1.0F,
          "sigmoid(+inf)");
    Check(Head::Sigmoid(-std::numeric_limits<float>::infinity()) == 0.0F,
          "sigmoid(-inf)");
    Check(rerank::Bf16ToFloat(0x3FC0) == 1.5F, "bf16 1.5");
    Check(rerank::Bf16ToFloat(0xC000) == -2.0F, "bf16 -2");
  }

  // Load: the config names the pinned ids, then the rows of the real
  // matrix size are read (a sparse 151936 x 4096 file).
  {
    ScratchDir scratch;
    WriteLmHead(scratch.path(), kVocab, kHiddenSize, "BF16",
                {{rerank::kExpectedTrueTokenId, {{7, 3.0F}, {8, 1.0F}}},
                 {rerank::kExpectedFalseTokenId, {{7, 1.0F}, {9, 2.0F}}}});
    Head head;
    std::string error;
    Check(!Head::Load(scratch.path(), &head, &error) &&
              Contains(error, "1_LogitScore"),
          "a missing 1_LogitScore/config.json is rejected: " + error);
    WriteLogitScore(scratch.path(), "{\"true_token_id\": 9693}");
    Check(!Head::Load(scratch.path(), &head, &error) &&
              Contains(error, "false_token_id"),
          "a config without false_token_id is rejected: " + error);
    WriteLogitScore(scratch.path(),
                    "{\"true_token_id\": 9693, \"false_token_id\": \"no\"}");
    Check(!Head::Load(scratch.path(), &head, &error), "string id rejected");
    WriteLogitScore(scratch.path(),
                    "{\"true_token_id\": 2152, \"false_token_id\": 9693}");
    Check(!Head::Load(scratch.path(), &head, &error) &&
              Contains(error, "9693"),
          "swapped ids are rejected, naming the expected ones: " + error);
    WriteLogitScore(scratch.path(),
                    "{\"true_token_id\": 9693, \"false_token_id\": 200000}");
    Check(!Head::Load(scratch.path(), &head, &error),
          "an id beyond the vocabulary is rejected");
    WriteLogitScore(scratch.path(),
                    "{\"true_token_id\": 9693, \"false_token_id\": 2152}");
    Check(Head::Load(scratch.path(), &head, &error), "Load: " + error);
    Check(head.ids().true_token_id == 9693 && head.ids().false_token_id == 2152,
          "pinned ids");
    Check(head.direction()[7] == 2.0F && head.direction()[8] == 1.0F &&
              head.direction()[9] == -2.0F && head.direction()[10] == 0.0F,
          "rows 9693 and 2152 of the full-size matrix");
  }

  // lm_head problems.
  {
    ScratchDir scratch;
    WriteLogitScore(scratch.path(),
                    "{\"true_token_id\": 9693, \"false_token_id\": 2152}");
    Head head;
    std::string error;
    // No weights at all.
    Check(!Head::Load(scratch.path(), &head, &error), "no safetensors rejected");
    // F32 matrix.
    WriteLmHead(scratch.path(), kVocab, kHiddenSize, "F32", {});
    Check(!Head::Load(scratch.path(), &head, &error) && Contains(error, "BF16"),
          "F32 lm_head rejected: " + error);
    // Wrong width.
    WriteLmHead(scratch.path(), kVocab, 2048, "BF16", {});
    Check(!Head::Load(scratch.path(), &head, &error) &&
              Contains(error, "lm_head.weight must be"),
          "wrong width rejected: " + error);
    // Too few rows for the pinned ids.
    WriteLmHead(scratch.path(), 100, kHiddenSize, "BF16", {});
    Check(!Head::Load(scratch.path(), &head, &error) && Contains(error, "outside"),
          "too few rows rejected: " + error);
    // A tensor of another name instead of lm_head.
    const std::string header =
        "{\"other.weight\":{\"dtype\":\"BF16\",\"shape\":[1,2],"
        "\"data_offsets\":[0,4]}}";
    std::string file(8, '\0');
    file[0] = static_cast<char>(header.size());
    file += header + std::string(4, '\0');
    WriteFile(scratch.path() / "model.safetensors", file);
    Check(!Head::Load(scratch.path(), &head, &error) &&
              Contains(error, "lm_head.weight"),
          "no lm_head rejected: " + error);
  }
  // The real checkpoint, when QWEN3_VL_RERANKER_MODEL names one with its
  // shards (only two rows and the shard headers are read).
  if (const char* model = std::getenv("QWEN3_VL_RERANKER_MODEL");
      model != nullptr && *model != '\0' &&
      fs::exists(fs::path(model) / "model.safetensors.index.json") &&
      fs::exists(fs::path(model) / "1_LogitScore" / "config.json")) {
    Head head;
    std::string error;
    Check(Head::Load(model, &head, &error), "real checkpoint: " + error);
    double norm = 0;
    for (const float value : head.direction()) {
      Check(std::isfinite(value), "real direction is finite");
      norm += static_cast<double>(value) * value;
    }
    Check(norm > 0, "real direction is not zero");
    std::cout << "rerank_head: real checkpoint |w| = " << std::sqrt(norm)
              << "\n";
  } else {
    std::cout << "rerank_head: real-checkpoint check SKIPPED (set "
                 "QWEN3_VL_RERANKER_MODEL to the full checkpoint)\n";
  }
  std::cout << "rerank_head: passed\n";
  return 0;
}

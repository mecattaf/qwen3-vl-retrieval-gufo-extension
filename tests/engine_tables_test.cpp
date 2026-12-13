// CPU checks of the engine's host-side tables (no GPU, no weights):
//  - the vision rotary table and the patch order of the donor loop against
//    the VisionInput layout and the Hugging Face processor's flatten order;
//  - the interleaved mRoPE table for a mixed text and image position list;
//  - the tensor map against the staged safetensors index of both
//    checkpoints (every tensor but lm_head.weight, and the parameter count);
//  - the Sequence checks and the host RMSNorm.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/engine/tables.hpp"

namespace {

using namespace qwen3_vl_retrieval;
using namespace qwen3_vl_retrieval::engine;

int failures = 0;

#define EXPECT(condition, message)                                        \
  do {                                                                    \
    if (!(condition)) {                                                   \
      ++failures;                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,        \
                   std::string(message).c_str());                         \
    }                                                                     \
  } while (0)

std::string Fixture(const std::string& name) {
  return std::string(QWEN3_VL_RETRIEVAL_FIXTURE_DIR) + "/" + name;
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// The patch order the processor produces: Qwen2VLImageProcessor reshapes
// (t, tp, c, bh, m, ph, bw, m, pw) and transposes to (t, bh, bw, mh, mw, c,
// tp, ph, pw), so row r = ((bh * bw_count + bw) * 2 + mh) * 2 + mw.
PatchCoordinate ProcessorPatch(int row, int grid_w) {
  const int within = row % 4, block = row / 4, blocks_w = grid_w / 2;
  return {(block / blocks_w) * 2 + within / 2,
          (block % blocks_w) * 2 + within % 2};
}

void TestPatchOrder() {
  for (const auto [gh, gw] : {std::pair{2, 2}, {2, 4}, {4, 2}, {6, 10},
                              {14, 14}, {20, 2}, {2, 30}}) {
    std::set<std::pair<int, int>> seen;
    for (int row = 0; row < gh * gw; ++row) {
      const auto donor = PatchAt(row, gw);
      const auto processor = ProcessorPatch(row, gw);
      EXPECT(donor.y == processor.y && donor.x == processor.x,
             "patch order differs at row " + std::to_string(row) + " of " +
                 std::to_string(gh) + "x" + std::to_string(gw));
      EXPECT(donor.y >= 0 && donor.y < gh && donor.x >= 0 && donor.x < gw,
             "patch coordinate outside the grid");
      seen.insert({donor.y, donor.x});
    }
    EXPECT(static_cast<int>(seen.size()) == gh * gw,
           "patch order is not a permutation of the grid");
  }
}

// The donor read RGBA pixels into patch rows itself
// (qwen_image_21/hip/pipeline.cpp:92-111); the engine takes VisionInput rows.
// Both layouts must agree element for element on an opaque image.
void TestDonorLoopMatchesVisionInput() {
  const int gh = 4, gw = 6, width = gw * 16, height = gh * 16;
  std::vector<std::uint8_t> rgba(static_cast<std::size_t>(width) * height * 4);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 4; ++c)
        rgba[(static_cast<std::size_t>(y) * width + x) * 4 + c] =
            c == 3 ? 255 : static_cast<std::uint8_t>((y * 7 + x * 13 + c * 61) % 256);
  // Donor loop, transcribed.
  constexpr int patch_width = 3 * 2 * 16 * 16;
  std::vector<float> donor(static_cast<std::size_t>(gh) * gw * patch_width);
  for (int token = 0; token < gh * gw; ++token) {
    const int py = (token / 4 / (gw / 2)) * 2 + (token / 2) % 2;
    const int px = ((token / 4) % (gw / 2)) * 2 + token % 2;
    for (int c = 0; c < 3; ++c)
      for (int t = 0; t < 2; ++t)
        for (int y = 0; y < 16; ++y)
          for (int x = 0; x < 16; ++x) {
            const auto pixel =
                (static_cast<std::size_t>(py * 16 + y) * width + px * 16 + x) *
                4;
            const int alpha = rgba[pixel + 3];
            const int product =
                rgba[pixel + c] * alpha + 255 * (255 - alpha) + 128;
            const int color = (product + (product >> 8)) >> 8;
            donor[static_cast<std::size_t>(token) * patch_width +
                  ((c * 2 + t) * 16 + y) * 16 + x] =
                (static_cast<float>(color) / 255.0F - 0.5F) / 0.5F;
          }
  }
  // VisionInput as src/sequence.hpp defines it, built from the processor's
  // order.
  std::vector<float> input(donor.size());
  for (int row = 0; row < gh * gw; ++row) {
    const auto [py, px] = ProcessorPatch(row, gw);
    for (int c = 0; c < 3; ++c)
      for (int t = 0; t < 2; ++t)
        for (int y = 0; y < 16; ++y)
          for (int x = 0; x < 16; ++x) {
            const int value =
                rgba[(static_cast<std::size_t>(py * 16 + y) * width + px * 16 +
                      x) *
                         4 +
                     c];
            input[static_cast<std::size_t>(row) * kPatchFloats +
                  ((c * 2 + t) * 16 + y) * 16 + x] =
                (static_cast<float>(value) / 255.0F - 0.5F) / 0.5F;
          }
  }
  EXPECT(donor == input, "donor patch loop and VisionInput layout differ");
}

void TestVisionRope() {
  const int gh = 6, gw = 8;
  const auto table = VisionRopeTable(gh, gw);
  EXPECT(table.size() == static_cast<std::size_t>(gh) * gw * 72,
         "vision rotary table size");
  double worst = 0;
  for (int row = 0; row < gh * gw; ++row) {
    const auto [py, px] = ProcessorPatch(row, gw);
    // Hugging Face: inv_freq = 1 / 10000^(arange(0, 36, 2) / 36); the row
    // takes [freq(y), freq(x)] (rot_pos_emb), 36 values, then cat twice.
    for (int pair = 0; pair < 36; ++pair) {
      const int i = pair % 18;
      const double inv = 1.0 / std::pow(10000.0, (2.0 * i) / 36.0);
      const double angle = (pair < 18 ? py : px) * inv;
      const auto at = (static_cast<std::size_t>(row) * 36 + pair) * 2;
      worst = std::max(worst, std::abs(table[at] - std::cos(angle)));
      worst = std::max(worst, std::abs(table[at + 1] - std::sin(angle)));
    }
  }
  EXPECT(worst < 2e-6, "vision rotary table off by " + std::to_string(worst));
  // Row 0 of a 2x2 grid is at (0, 0): cos 1, sin 0 everywhere.
  const auto small = VisionRopeTable(2, 2);
  for (int pair = 0; pair < 36; ++pair)
    EXPECT(small[pair * 2] == 1.0F && small[pair * 2 + 1] == 0.0F,
           "vision rotary origin");
  // Row 3 is (1, 1).
  EXPECT(std::abs(small[(3 * 36 + 0) * 2] - std::cos(1.0)) < 1e-6,
         "vision rotary row 3 pair 0");
}

void TestTextRope() {
  // "ab" + an image of 2x3 merged tokens + "cd": text rows (p, p, p); the
  // image block at p = 2 takes (2, 2 + y, 2 + x); text resumes at
  // 2 + max(2, 3) = 5. A long-context row checks precision far out.
  std::vector<std::array<std::int32_t, 3>> positions = {{0, 0, 0}, {1, 1, 1}};
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 3; ++x)
      positions.push_back({2, 2 + y, 2 + x});
  positions.push_back({5, 5, 5});
  positions.push_back({6, 6, 6});
  positions.push_back({8191, 8191, 8191});
  const auto table = TextRopeTable(positions);
  EXPECT(table.size() == positions.size() * 128, "text rotary table size");
  for (int pair = 0; pair < 64; ++pair) {
    const int expected = pair >= 60 ? 0 : pair % 3;
    EXPECT(TextRopeAxis(pair) == expected,
           "mRoPE axis of pair " + std::to_string(pair));
  }
  // Hugging Face Qwen3-VL: freqs[axis] = position[axis] * inv_freq with
  // inv_freq = 1 / 5e6^(arange(0, 128, 2) / 128); apply_interleaved_mrope
  // starts from axis t and writes h at pairs 1, 4, ..., 58 and w at
  // 2, 5, ..., 59 (mrope_section [24, 20, 20]).
  std::array<int, 64> axis{};
  for (int dim = 1; dim <= 2; ++dim)
    for (int pair = dim; pair < 20 * 3; pair += 3)
      axis[pair] = dim;
  for (int pair = 0; pair < 64; ++pair)
    EXPECT(TextRopeAxis(pair) == axis[pair], "interleave of pair " +
                                                 std::to_string(pair));
  double worst_near = 0, worst_far = 0;
  for (std::size_t row = 0; row < positions.size(); ++row)
    for (int pair = 0; pair < 64; ++pair) {
      const double inv = 1.0 / std::pow(5000000.0, (2.0 * pair) / 128.0);
      const double angle = positions[row][axis[pair]] * inv;
      const double error =
          std::max(std::abs(table[(row * 64 + pair) * 2] - std::cos(angle)),
                   std::abs(table[(row * 64 + pair) * 2 + 1] - std::sin(angle)));
      (positions[row][0] > 1000 ? worst_far : worst_near) =
          std::max(positions[row][0] > 1000 ? worst_far : worst_near, error);
    }
  EXPECT(worst_near < 2e-6,
         "text rotary table near the origin off by " + std::to_string(worst_near));
  // FP32 angles of ~8e3 radians carry ~5e-4 absolute error; the device
  // rounds cos and sin to BF16 (step 2^-8) before use.
  EXPECT(worst_far < 2e-3,
         "text rotary table at position 8191 off by " + std::to_string(worst_far));
  // Rows (2, 2, 2) and (2, 2, 3) of the image block differ only in w pairs.
  for (int pair = 0; pair < 64; ++pair)
    if (axis[pair] != 2)
      EXPECT(table[(2 * 64 + pair) * 2] == table[(3 * 64 + pair) * 2] &&
                 table[(2 * 64 + pair) * 2 + 1] ==
                     table[(3 * 64 + pair) * 2 + 1],
             "t and h pairs of one image row must agree, pair " +
                 std::to_string(pair));
}

void TestTensorMap() {
  const auto& specs = ExpectedTensors();
  std::set<std::string> names;
  std::uint64_t parameters = 0;
  for (const auto& spec : specs) {
    EXPECT(names.insert(spec.name).second, "duplicate tensor " + spec.name);
    EXPECT(IsEngineTensor(spec.name), "tensor outside the engine groups: " +
                                          spec.name);
    std::uint64_t count = 1;
    for (const auto d : spec.shape)
      count *= static_cast<std::uint64_t>(d);
    parameters += count;
  }
  EXPECT(specs.size() == 749, "expected 749 tensors, have " +
                                  std::to_string(specs.size()));
  EXPECT(parameters == 8144793840ULL,
         "parameter count " + std::to_string(parameters));
  struct Checkpoint {
    std::string file;
    std::uint64_t total;
    bool reranker;
  };
  for (const auto& [file, total, reranker] :
       {Checkpoint{"qwen3-vl/emb/model.safetensors.index.json", 8144793840ULL,
                   false},
        Checkpoint{"qwen3-vl/rr/model.safetensors.index.json", 8767123696ULL,
                   true}}) {
    const auto text = ReadFile(Fixture(file));
    EXPECT(!text.empty(), "cannot read fixture " + file);
    if (text.empty())
      continue;
    const auto index = gufo::json::parse(text);
    const auto* map = index.find("weight_map");
    EXPECT(map && map->is_object(), file + ": no weight_map");
    if (!map || !map->is_object())
      continue;
    std::set<std::string> listed;
    bool head_listed = false;
    for (const auto& [name, shard] : map->members()) {
      (void)shard;
      if (name == "lm_head.weight") {
        head_listed = true;
        EXPECT(reranker, "lm_head.weight in the embedding checkpoint");
        EXPECT(!IsEngineTensor(name), "lm_head.weight must not be uploaded");
        continue;
      }
      listed.insert(name);
      EXPECT(names.contains(name), file + ": tensor not in the engine map: " +
                                       name);
    }
    EXPECT(head_listed == reranker, file + ": lm_head.weight presence");
    for (const auto& name : names)
      EXPECT(listed.contains(name), file + ": engine tensor missing: " + name);
    // total_parameters counts lm_head (151936 x 4096) for the reranker.
    const auto* metadata = index.find("metadata");
    const double declared =
        metadata ? metadata->member_double("total_parameters", -1) : -1;
    EXPECT(declared == static_cast<double>(total),
           file + ": total_parameters " + std::to_string(declared));
    const std::uint64_t head = reranker ? 151936ULL * 4096 : 0;
    EXPECT(parameters + head == total,
           file + ": engine parameters do not add up");
  }
}

Sequence ValidSequence() {
  // "<a><vision_start>" 2x2 merged image (a 4x4 patch grid) "<vision_end>".
  Sequence s;
  s.ids = {100, 151652, kImagePadId, kImagePadId, kImagePadId, kImagePadId,
           151653};
  s.positions = {{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {2, 2, 3},
                 {2, 3, 2}, {2, 3, 3}, {4, 4, 4}};
  s.image_rows = {2, 3, 4, 5};
  VisionInput image;
  image.grid_h = 4;
  image.grid_w = 4;
  image.patches.assign(16 * kPatchFloats, 0.25F);
  s.images.push_back(std::move(image));
  return s;
}

void TestValidateSequence() {
  const SequenceLimits limits{};
  std::string error;
  EXPECT(ValidateSequence(ValidSequence(), limits, &error),
         "valid sequence rejected: " + error);
  Sequence text;
  text.ids = {1, 2, 3};
  text.positions = {{0, 0, 0}, {1, 1, 1}, {2, 2, 2}};
  EXPECT(ValidateSequence(text, limits, &error), "text-only rejected: " + error);

  const auto rejects = [&](const char* what, auto mutate) {
    auto s = ValidSequence();
    mutate(s);
    std::string reason;
    EXPECT(!ValidateSequence(s, limits, &reason),
           std::string("accepted: ") + what);
    EXPECT(!reason.empty(), std::string("no reason for: ") + what);
  };
  rejects("empty", [](Sequence& s) {
    s = {};
  });
  rejects("positions short", [](Sequence& s) { s.positions.pop_back(); });
  rejects("id outside vocabulary", [](Sequence& s) { s.ids[0] = 151936; });
  rejects("pad not listed", [](Sequence& s) { s.image_rows.pop_back(); });
  rejects("listed row not pad", [](Sequence& s) { s.image_rows[0] = 1; });
  rejects("rows out of order",
          [](Sequence& s) { std::swap(s.image_rows[0], s.image_rows[1]); });
  rejects("odd grid", [](Sequence& s) { s.images[0].grid_w = 3; });
  rejects("grid of one block row too few", [](Sequence& s) {
    s.images[0].grid_h = 2;
    s.images[0].patches.resize(8 * kPatchFloats);
  });
  rejects("patch count", [](Sequence& s) { s.images[0].patches.pop_back(); });
  rejects("non-finite patch",
          [](Sequence& s) { s.images[0].patches[5] = std::nanf(""); });
  rejects("pads without image", [](Sequence& s) { s.images.clear(); });
  rejects("negative position", [](Sequence& s) { s.positions[0][1] = -1; });
  SequenceLimits tight;
  tight.max_tokens = 6;
  EXPECT(!ValidateSequence(ValidSequence(), tight, &error), "token bound");
  tight = {};
  tight.max_image_patches = 15;
  EXPECT(!ValidateSequence(ValidSequence(), tight, &error), "patch bound");
}

void TestRmsNorm() {
  const std::vector<float> x = {1, -2, 3, -4};
  const std::vector<float> w = {1, 0.5F, 2, 1};
  std::vector<float> out(4);
  RmsNormRow(x, w, 1e-6F, out);
  const double inv = 1.0 / std::sqrt((1 + 4 + 9 + 16) / 4.0 + 1e-6);
  for (int i = 0; i < 4; ++i)
    EXPECT(std::abs(out[i] - x[i] * inv * w[i]) < 1e-6, "rms norm value");
}

void TestStatusNames() {
  EXPECT(EncodeStatusName(EncodeStatus::kOk) == "ok", "status name");
  EXPECT(EncodeStatusName(EncodeStatus::kDeviceLost) == "device_lost",
         "status name");
}

}  // namespace

int main() {
  TestPatchOrder();
  TestDonorLoopMatchesVisionInput();
  TestVisionRope();
  TestTextRope();
  TestTensorMap();
  TestValidateSequence();
  TestRmsNorm();
  TestStatusNames();
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("engine_tables: all checks passed\n");
  return 0;
}

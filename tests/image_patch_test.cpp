// Image frontend, patch half: Patchify against the Qwen3-VL image
// processor's pixel_values (resize disabled), and the whole path from PNG
// bytes to VisionInput. Fixtures come from tools/fixtures/make_image_fixtures.py.
#include <cstdio>
#include <string>
#include <cstring>

#include "src/image/preprocess.hpp"
#include "tests/image_support.hpp"

namespace q = qwen3_vl_retrieval;
namespace t = qwen3_vl_retrieval::testing;

namespace {

const std::uint8_t* Bytes(const std::vector<float>& values) {
  return reinterpret_cast<const std::uint8_t*>(values.data());
}

std::size_t ByteSize(const std::vector<float>& values) { return values.size() * sizeof(float); }

void TestRamp() {
  // One image holding every byte value: the whole normalisation table.
  const auto png = t::ReadBytes(t::ImageFixtureDir() / "ramp_64x64.png");
  const auto expected = t::ReadBytes(t::ImageFixtureDir() / "ramp_64x64.pv");
  q::RgbImage image;
  std::string error;
  t::Check(q::DecodeImageBytes(png, &image, &error), "ramp decode: " + error);
  q::VisionInput vision;
  t::Check(q::Patchify(image.rgb, image.width, image.height, &vision, &error), error);
  t::Check(ByteSize(vision.patches) == expected.size(), "ramp tensor size");
  t::Check(std::memcmp(vision.patches.data(), expected.data(), expected.size()) == 0,
           "ramp patches differ from pixel_values");
  std::printf("patch: ramp_64x64 (all 256 byte values) bit-equal to pixel_values\n");
}

void TestCases() {
  int equal = 0, total = 0, aligned = 0;
  for (const auto& c : t::LoadCases()) {
    const auto png = t::ReadBytes(t::ImageFixtureDir() / (c.name + ".png"));
    q::RgbImage source;
    std::string error;
    t::Check(q::DecodeImageBytes(png, &source, &error), c.name + ": " + error);
    q::VisionInput vision;
    t::Check(q::PrepareVisionInput(source, c.min_pixels, c.max_pixels, &vision, &error),
             c.name + ": " + error);
    t::Check(static_cast<int>(vision.grid_h) == c.grid_h &&
                 static_cast<int>(vision.grid_w) == c.grid_w,
             c.name + ": grid");
    const std::string hash = t::Sha256(
        Bytes(vision.patches), ByteSize(vision.patches));
    const bool match = hash == c.pv_sha256;
    const bool is_aligned = c.src_w == c.resized_w && c.src_h == c.resized_h;
    ++total;
    equal += match ? 1 : 0;
    aligned += (match && is_aligned) ? 1 : 0;
    std::printf("patch  %-30s grid %dx%d %s%s\n", c.name.c_str(), c.grid_h, c.grid_w,
                match ? "bit-equal" : "DIFFERENT", is_aligned ? " (aligned)" : "");
    t::Check(match, c.name + ": pixel_values differ from the processor's");
    const std::size_t head_bytes = c.pv_head_hex.size() / 2;
    t::Check(t::Hex(Bytes(vision.patches), head_bytes) == c.pv_head_hex, c.name + ": head");
    if (c.has_pv) {
      const auto expected = t::ReadBytes(t::ImageFixtureDir() / (c.name + ".pv"));
      t::Check(expected.size() == ByteSize(vision.patches) &&
                   std::memcmp(expected.data(), vision.patches.data(), expected.size()) == 0,
               c.name + ": full tensor");
    }
  }
  std::printf("patch: %d/%d fixtures bit-equal (%d of them aligned, no resize)\n", equal, total,
              aligned);
}

void TestShapeErrors() {
  q::VisionInput vision;
  std::string error;
  const std::vector<std::uint8_t> small(48 * 48 * 3, 1);
  t::Check(!q::Patchify(small, 48, 48, &vision, &error) &&
               error.find("multiple of 32") != std::string::npos,
           "48x48 is not 32-aligned");
  const std::vector<std::uint8_t> wrong(10, 1);
  t::Check(!q::Patchify(wrong, 64, 64, &vision, &error), "buffer size mismatch");
  t::Check(!q::Patchify({}, 0, 0, &vision, &error), "zero size");
  const std::vector<std::uint8_t> grey(32 * 32 * 3, 255);
  t::Check(q::Patchify(grey, 32, 32, &vision, &error), error);
  t::Check(vision.grid_h == 2 && vision.grid_w == 2 && vision.MergedTokens() == 1, "32x32 grid");
  for (float v : vision.patches) {
    t::Check(v == 1.0F, "white maps to +1");
  }
  const std::vector<std::uint8_t> black(32 * 32 * 3, 0);
  t::Check(q::Patchify(black, 32, 32, &vision, &error), error);
  for (float v : vision.patches) {
    t::Check(v == -1.0F, "black maps to -1");
  }
}

}  // namespace

int main() {
  t::TestName() = "qwen3_vl_retrieval.patch";
  TestRamp();
  TestCases();
  TestShapeErrors();
  std::printf("PASS %s\n", t::TestName());
  return 0;
}

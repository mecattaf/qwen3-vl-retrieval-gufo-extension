// Image frontend, resize half: SmartResize against transformers' results,
// alpha compositing and the bicubic resize against Pillow, and the input
// limits. Fixtures come from tools/fixtures/make_image_fixtures.py.
#include <algorithm>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "src/image/preprocess.hpp"
#include "tests/image_support.hpp"

namespace q = qwen3_vl_retrieval;
namespace t = qwen3_vl_retrieval::testing;

namespace {

void TestSmartResize() {
  std::ifstream input(t::ImageFixtureDir() / "smart_resize.txt");
  t::Check(static_cast<bool>(input), "cannot open smart_resize.txt");
  std::string line;
  int rows = 0, errors = 0;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream fields(line);
    std::string kind, rh, rw;
    int h = 0, w = 0;
    std::int64_t min_pixels = 0, max_pixels = 0;
    fields >> kind >> h >> w >> min_pixels >> max_pixels >> rh >> rw;
    t::Check(!fields.fail(), "malformed smart_resize line: " + line);
    q::ImageSize size;
    std::string error;
    const bool ok = q::SmartResize(h, w, q::kImageFactor, min_pixels, max_pixels,
                                   &size, &error);
    if (rh == "error") {
      t::Check(!ok, "expected an aspect-ratio error for " + line);
      t::Check(error.find("aspect ratio") != std::string::npos,
               "error should name the aspect ratio: " + error);
      ++errors;
    } else {
      t::Check(ok, "SmartResize failed for " + line + ": " + error);
      t::Check(size.height == std::stoi(rh) && size.width == std::stoi(rw),
               "SmartResize mismatch for " + line + ": got " +
                   std::to_string(size.height) + "x" + std::to_string(size.width));
    }
    ++rows;
  }
  t::Check(rows >= 2000, "expected 1000 pairs for both the embedding and rerank bounds");
  std::printf("smart_resize: %d results equal transformers (%d aspect-ratio errors)\n",
              rows, errors);

  q::ImageSize size;
  std::string error;
  t::Check(!q::SmartResize(0, 10, 32, 4096, 1 << 20, &size, &error), "zero height");
  t::Check(!q::SmartResize(10, -1, 32, 4096, 1 << 20, &size, &error), "negative width");
  t::Check(!q::SmartResize(3000, 14, 32, 4096, 1 << 20, &size, &error) &&
               error.find("aspect ratio") != std::string::npos,
           "ratio above 200 is an error");
  t::Check(q::SmartResize(3000, 15, 32, 4096, 1 << 22, &size, &error), "ratio of exactly 200");
  // Documented values: 50x40 enlarges to 96x64 (width x height).
  t::Check(q::SmartResize(40, 50, 32, 4096, q::kEmbeddingMaxImagePixels, &size, &error) &&
               size.height == 64 && size.width == 96,
           "50x40 -> 96x64");
}

void TestAlphaTable() {
  std::ifstream index(t::ImageFixtureDir() / "alpha_table.txt");
  int w = 0, h = 0;
  std::string expected;
  index >> w >> h >> expected;
  t::Check(w == 256 && h == 256 && expected.size() == 64, "alpha_table.txt");
  const auto png = t::ReadBytes(t::ImageFixtureDir() / "alpha_table.png");
  q::RgbImage image;
  std::string error;
  t::Check(q::DecodeImageBytes(png, &image, &error), "decode alpha table: " + error);
  t::Check(image.width == 256 && image.height == 256, "alpha table size");
  const std::string got = t::Sha256(image.rgb.data(), image.rgb.size());
  t::Check(got == expected, "alpha compositing differs from Pillow: " + got + " vs " + expected);
  // Opaque and transparent endpoints, directly.
  const std::uint8_t px[8] = {10, 20, 30, 255, 10, 20, 30, 0};
  const auto two = q::CompositeOverWhite(px, 2, 1);
  t::Check(two.rgb[0] == 10 && two.rgb[1] == 20 && two.rgb[2] == 30, "opaque pixel unchanged");
  t::Check(two.rgb[3] == 255 && two.rgb[4] == 255 && two.rgb[5] == 255,
           "transparent pixel becomes white");
  std::printf("alpha: all 65536 (value, alpha) pairs bit-equal to Pillow's paste over white\n");
}

struct Diff {
  int max_abs{0};
  std::size_t differing{0};
};

Diff Compare(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
  Diff d;
  t::Check(a.size() == b.size(), "size mismatch in comparison");
  for (std::size_t i = 0; i < a.size(); ++i) {
    const int diff = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    if (diff != 0) {
      ++d.differing;
      d.max_abs = std::max(d.max_abs, diff);
    }
  }
  return d;
}

void TestCases() {
  int bit_equal = 0;
  int total = 0;
  int worst = 0;
  for (const auto& c : t::LoadCases()) {
    const auto png = t::ReadBytes(t::ImageFixtureDir() / (c.name + ".png"));
    q::RgbImage source;
    std::string error;
    t::Check(q::DecodeImageBytes(png, &source, &error), c.name + ": decode: " + error);
    t::Check(source.width == c.src_w && source.height == c.src_h, c.name + ": decoded size");
    q::ImageSize size;
    t::Check(q::SmartResize(source.height, source.width, q::kImageFactor, c.min_pixels,
                            c.max_pixels, &size, &error),
             c.name + ": " + error);
    t::Check(size.height == c.resized_h && size.width == c.resized_w,
             c.name + ": SmartResize size");
    const q::RgbImage resized = q::ResizeBicubic(source, size.width, size.height);
    t::Check(resized.rgb.size() == static_cast<std::size_t>(size.width) * size.height * 3,
             c.name + ": resized buffer size");
    const std::string hash = t::Sha256(resized.rgb.data(), resized.rgb.size());
    const std::string head =
        t::Hex(resized.rgb.data(), std::min<std::size_t>(resized.rgb.size(),
                                                        4u * size.width * 3));
    ++total;
    if (c.has_rgb) {
      const auto expected = t::ReadBytes(t::ImageFixtureDir() / (c.name + ".rgb"));
      const Diff d = Compare(resized.rgb, expected);
      worst = std::max(worst, d.max_abs);
      t::Check(d.max_abs <= 1, c.name + ": more than 1 LSB from Pillow (max " +
                                   std::to_string(d.max_abs) + ")");
      std::printf("resize %-30s %4dx%-4d -> %4dx%-4d max_diff=%d differing=%zu\n",
                  c.name.c_str(), c.src_w, c.src_h, size.width, size.height, d.max_abs,
                  d.differing);
    } else {
      std::printf("resize %-30s %4dx%-4d -> %4dx%-4d hash %s\n", c.name.c_str(), c.src_w,
                  c.src_h, size.width, size.height, hash == c.rgb_sha256 ? "equal" : "DIFFERENT");
      // Without the full bytes only bit equality can be asserted.
      t::Check(hash == c.rgb_sha256, c.name + ": resized RGB hash differs from Pillow");
    }
    if (hash == c.rgb_sha256) {
      ++bit_equal;
    }
    t::Check(head == c.rgb_head_hex || hash == c.rgb_sha256, c.name + ": first rows differ");
  }
  std::printf("resize: %d/%d fixtures bit-equal to Pillow, worst difference %d LSB\n",
              bit_equal, total, worst);
}

void TestLimitsAndInput() {
  q::RgbImage image;
  std::string error;
  t::Check(!q::DecodeImageBytes({}, &image, &error) && !error.empty(), "empty bytes");
  const std::vector<std::uint8_t> junk(64, 0x42);
  t::Check(!q::DecodeImageBytes(junk, &image, &error) &&
               error.find("invalid image") != std::string::npos,
           "undecodable bytes: " + error);

  const auto png = t::ReadBytes(t::ImageFixtureDir() / "aligned_64x64.png");
  const std::string url = t::PngDataUrl(png);
  gufo::core::ImageReadBudget budget;
  q::ImageInputReader reader(budget, q::kEmbeddingMaxImagePixels);
  q::VisionInput vision;
  t::Check(reader.Read(url, &vision, &error), "data URL read: " + error);
  t::Check(vision.grid_h == 4 && vision.grid_w == 4 && vision.patches.size() == 16 * q::kPatchFloats,
           "64x64 gives a 4x4 patch grid");
  t::Check(vision.MergedTokens() == 4, "64x64 gives 4 merged tokens");
  t::Check(!reader.Read("", &vision, &error), "empty value");
  t::Check(!reader.Read("data:image/png;base64,@@@@", &vision, &error), "bad base64");
  t::Check(!reader.Read("/etc/passwd", &vision, &error) && !error.empty(), "path is refused");
  t::Check(!reader.Read("http://example.com/x.png", &vision, &error), "plain http refused");
  t::Check(!reader.Read("data:image/png;base64," + t::Base64(junk), &vision, &error) &&
               error.find("invalid image") != std::string::npos,
           "junk image data: " + error);
  t::Check(reader.images_read() == 1, "failed reads do not count");
  for (std::size_t i = 1; i < q::kMaxImages; ++i) {
    t::Check(reader.Read(url, &vision, &error), "image " + std::to_string(i) + ": " + error);
  }
  t::Check(reader.images_read() == q::kMaxImages, "32 images accepted");
  t::Check(!reader.Read(url, &vision, &error) &&
               error.find("at most 32") != std::string::npos,
           "the 33rd image is refused: " + error);

  gufo::core::ImageReadBudget shared;
  shared.remaining_bytes = png.size();
  q::ImageInputReader first(shared, q::kEmbeddingMaxImagePixels);
  q::ImageInputReader next(shared, q::kEmbeddingMaxImagePixels);
  t::Check(first.Read(url, &vision, &error), "first input fits the request budget");
  t::Check(!next.Read(url, &vision, &error), "second input shares the request budget");
  t::Check(next.images_read() == 0, "input counters remain separate");

  // A tall sliver: aspect ratio above 200 is an error, not a crash.
  q::RgbImage sliver;
  sliver.width = 4;
  sliver.height = 1000;
  sliver.rgb.assign(4u * 1000u * 3u, 7);
  t::Check(!q::PrepareVisionInput(sliver, q::kMinImagePixels, q::kEmbeddingMaxImagePixels,
                                  &vision, &error) &&
               error.find("aspect ratio") != std::string::npos,
           "sliver: " + error);
  std::printf("limits: decode errors, 32-image cap, host-reader refusals ok\n");
}

}  // namespace

int main() {
  t::TestName() = "qwen3_vl_retrieval.resize";
  TestSmartResize();
  TestAlphaTable();
  TestCases();
  TestLimitsAndInput();
  std::printf("PASS %s\n", t::TestName());
  return 0;
}

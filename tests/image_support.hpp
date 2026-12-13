// Helpers shared by the image frontend tests: checks, fixture access, hex,
// base64 and the fixture index.
#ifndef QWEN3_VL_RETRIEVAL_TESTS_IMAGE_SUPPORT_HPP_
#define QWEN3_VL_RETRIEVAL_TESTS_IMAGE_SUPPORT_HPP_

#include <gufo/ext/sha256.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef QWEN3_VL_RETRIEVAL_FIXTURE_DIR
#define QWEN3_VL_RETRIEVAL_FIXTURE_DIR "tests/fixtures"
#endif

namespace qwen3_vl_retrieval::testing {

inline const char*& TestName() {
  static const char* name = "qwen3_vl_retrieval_image_test";
  return name;
}

inline void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL " << TestName() << ": " << message << '\n';
    std::exit(1);
  }
}

inline std::filesystem::path ImageFixtureDir() {
  if (const char* value = std::getenv("GUFO_FIXTURE_DIR");
      value != nullptr && *value != '\0') {
    return std::filesystem::path(value) / "image";
  }
  return std::filesystem::path(QWEN3_VL_RETRIEVAL_FIXTURE_DIR) / "image";
}

inline std::vector<std::uint8_t> ReadBytes(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  Check(static_cast<bool>(input), "cannot open fixture " + path.string());
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(input),
                                   std::istreambuf_iterator<char>());
}

inline std::string Sha256(const std::uint8_t* data, std::size_t size) {
  return gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(data, size));
}

inline std::string Hex(const std::uint8_t* data, std::size_t size) {
  static const char* digits = "0123456789abcdef";
  std::string out;
  out.reserve(size * 2);
  for (std::size_t i = 0; i < size; ++i) {
    out.push_back(digits[data[i] >> 4]);
    out.push_back(digits[data[i] & 15]);
  }
  return out;
}

inline std::string Base64(const std::vector<std::uint8_t>& bytes) {
  static const char* table =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (std::size_t i = 0; i < bytes.size(); i += 3) {
    const std::uint32_t a = bytes[i];
    const std::uint32_t b = i + 1 < bytes.size() ? bytes[i + 1] : 0;
    const std::uint32_t c = i + 2 < bytes.size() ? bytes[i + 2] : 0;
    const std::uint32_t triple = (a << 16) | (b << 8) | c;
    out.push_back(table[(triple >> 18) & 63]);
    out.push_back(table[(triple >> 12) & 63]);
    out.push_back(i + 1 < bytes.size() ? table[(triple >> 6) & 63] : '=');
    out.push_back(i + 2 < bytes.size() ? table[triple & 63] : '=');
  }
  return out;
}

inline std::string PngDataUrl(const std::vector<std::uint8_t>& png) {
  return "data:image/png;base64," + Base64(png);
}

/// One line of cases.txt.
struct ImageCase {
  std::string name;
  int src_w{0}, src_h{0};
  std::int64_t min_pixels{0}, max_pixels{0};
  int resized_h{0}, resized_w{0};
  bool has_rgb{false};
  std::string rgb_sha256;
  bool has_pv{false};
  std::string pv_sha256;
  int grid_h{0}, grid_w{0};
  std::string rgb_head_hex, pv_head_hex;
};

inline std::vector<ImageCase> LoadCases() {
  std::ifstream input(ImageFixtureDir() / "cases.txt");
  Check(static_cast<bool>(input), "cannot open cases.txt");
  std::vector<ImageCase> cases;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream fields(line);
    ImageCase c;
    int has_rgb = 0, has_pv = 0;
    fields >> c.name >> c.src_w >> c.src_h >> c.min_pixels >> c.max_pixels >>
        c.resized_h >> c.resized_w >> has_rgb >> c.rgb_sha256 >> has_pv >>
        c.pv_sha256 >> c.grid_h >> c.grid_w >> c.rgb_head_hex >> c.pv_head_hex;
    Check(!fields.fail(), "malformed cases.txt line: " + line.substr(0, 40));
    c.has_rgb = has_rgb != 0;
    c.has_pv = has_pv != 0;
    cases.push_back(std::move(c));
  }
  Check(cases.size() >= 10, "fewer than 10 image fixtures");
  return cases;
}

}  // namespace qwen3_vl_retrieval::testing

#endif  // QWEN3_VL_RETRIEVAL_TESTS_IMAGE_SUPPORT_HPP_

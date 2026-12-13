// Shared helpers for the host tests: checks, fixtures and scratch directories.
#ifndef QWEN3_VL_RETRIEVAL_TESTS_SUPPORT_HPP_
#define QWEN3_VL_RETRIEVAL_TESTS_SUPPORT_HPP_

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>

#ifndef QWEN3_VL_RETRIEVAL_FIXTURE_DIR
#define QWEN3_VL_RETRIEVAL_FIXTURE_DIR "tests/fixtures"
#endif

namespace qwen3_vl_retrieval::testing {

inline const char*& TestName() {
  static const char* name = "qwen3_vl_retrieval_test";
  return name;
}

inline void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL " << TestName() << ": " << message << '\n';
    std::exit(1);
  }
}

/// Fixture directory; GUFO_FIXTURE_DIR overrides the compiled-in path.
inline std::filesystem::path FixtureDir() {
  const char* override_dir = std::getenv("GUFO_FIXTURE_DIR");
  return (override_dir != nullptr && *override_dir != '\0')
             ? override_dir
             : QWEN3_VL_RETRIEVAL_FIXTURE_DIR;
}

inline std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  Check(static_cast<bool>(input), "cannot read " + path.string());
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

inline void WriteFile(const std::filesystem::path& path,
                      const std::string& content) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream output(path, std::ios::binary);
  output << content;
  Check(static_cast<bool>(output), "cannot write " + path.string());
}

/// A fresh scratch directory removed on destruction.
class ScratchDir {
 public:
  ScratchDir() {
    path_ = std::filesystem::temp_directory_path() /
            ("qwen3_vl_retrieval_test." + std::to_string(::getpid()) + "." +
             std::to_string(counter_++));
    std::filesystem::create_directories(path_);
  }
  ~ScratchDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  ScratchDir(const ScratchDir&) = delete;
  ScratchDir& operator=(const ScratchDir&) = delete;
  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
  static inline int counter_ = 0;
};

/// Replaces the first occurrence of `from` in `text` by `to`; fails the test
/// when `from` is absent, so an edit that no longer applies is noticed.
inline std::string Replace(std::string text, std::string_view from,
                           std::string_view to) {
  const std::size_t at = text.find(from);
  Check(at != std::string::npos, "fixture edit target missing: " + std::string(from));
  text.replace(at, from.size(), to);
  return text;
}

inline bool Contains(const std::string& text, std::string_view part) {
  return text.find(part) != std::string::npos;
}

}  // namespace qwen3_vl_retrieval::testing

#endif  // QWEN3_VL_RETRIEVAL_TESTS_SUPPORT_HPP_

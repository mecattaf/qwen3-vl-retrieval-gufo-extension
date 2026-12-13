// Small helpers shared by the text front-end tests.
#ifndef QWEN3_VL_RETRIEVAL_TESTS_TEXT_SUPPORT_HPP_
#define QWEN3_VL_RETRIEVAL_TESTS_TEXT_SUPPORT_HPP_

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <gufo/ext/json.hpp>

#include "src/text/tokenizer.hpp"

namespace qwen3_vl_retrieval::testing {

inline int g_failures = 0;

inline bool Check(bool ok, const std::string& what) {
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << what << "\n";
  }
  return ok;
}

inline std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

inline gufo::json::Value LoadFixture(const std::string& name) {
  return gufo::json::parse(ReadFile(std::string(QWEN3_VL_RETRIEVAL_FIXTURE_DIR) +
                              "/text/" + name));
}

inline std::vector<std::uint32_t> Ids(const gufo::json::Value& array) {
  std::vector<std::uint32_t> out;
  for (const gufo::json::Value& v : array.items())
    out.push_back(static_cast<std::uint32_t>(v.as_double()));
  return out;
}

/// Directory of a checkpoint's tokenizer files, from the environment; empty
/// when unset.
inline std::string ModelDir(const char* env) {
  const char* value = std::getenv(env);
  return value != nullptr ? std::string(value) : std::string();
}

inline std::unique_ptr<text::Tokenizer> LoadTokenizer(const std::string& dir) {
  std::string error;
  auto tokenizer = text::Tokenizer::Load(dir, &error);
  if (!tokenizer)
    std::cerr << "tokenizer load failed: " << error << "\n";
  return tokenizer;
}

}  // namespace qwen3_vl_retrieval::testing

#endif  // QWEN3_VL_RETRIEVAL_TESTS_TEXT_SUPPORT_HPP_

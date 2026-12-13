#include "src/text/tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

#include <gufo/ext/families/qwen/control_tokens/control_tokens.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/json.hpp>

namespace qwen3_vl_retrieval::text {

namespace gt = gufo::tokenization;

struct Tokenizer::Impl {
  std::unique_ptr<gt::QwenTokenizer> tokenizer;
};

Tokenizer::Tokenizer() : impl_(std::make_unique<Impl>()) {}
Tokenizer::~Tokenizer() = default;

namespace {

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  *out = ss.str();
  return true;
}

void Fail(std::string* error, const std::string& message) {
  if (error != nullptr)
    *error = message;
}

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::Load(const std::string& model_dir,
                                           std::string* error) {
  std::string tokenizer_json;
  std::string config;
  if (!ReadFile(model_dir + "/tokenizer.json", &tokenizer_json)) {
    Fail(error, "cannot read " + model_dir + "/tokenizer.json");
    return nullptr;
  }
  if (!ReadFile(model_dir + "/tokenizer_config.json", &config)) {
    Fail(error, "cannot read " + model_dir + "/tokenizer_config.json");
    return nullptr;
  }
  return FromJson(tokenizer_json, config, error);
}

std::unique_ptr<Tokenizer> Tokenizer::FromJson(std::string_view tokenizer_json,
                                               std::string_view tokenizer_config,
                                               std::string* error) {
  // The embedding checkpoint's post-processor is [ByteLevel, TemplateProcessing
  // "$A <|endoftext|>"]; the family tokenizer accepts a plain ByteLevel one
  // only. The closing token is the prompt builder's business (it is part of
  // the pooled position), so the template is removed here and recorded.
  std::string patched;
  bool appends_endoftext = false;
  try {
    gufo::json::Value root = gufo::json::parse(std::string(tokenizer_json));
    const gufo::json::Value* post = root.find("post_processor");
    if (post != nullptr && post->is_object() &&
        post->find("type") != nullptr && post->find("type")->str() == "Sequence") {
      const gufo::json::Value* list = post->find("processors");
      const gufo::json::Value* first =
          list != nullptr && list->is_array() && !list->items().empty()
              ? &list->items().front() : nullptr;
      const gufo::json::Value* last =
          first != nullptr ? &list->items().back() : nullptr;
      const gufo::json::Value* single =
          last != nullptr ? last->find("single") : nullptr;
      const bool template_closes_with_eos =
          last != nullptr && last->find("type") != nullptr &&
          last->find("type")->str() == "TemplateProcessing" &&
          single != nullptr && single->is_array() && single->items().size() == 2 &&
          single->items()[1].find("SpecialToken") != nullptr &&
          single->items()[1].find("SpecialToken")->find("id") != nullptr &&
          single->items()[1].find("SpecialToken")->find("id")->str() ==
              std::string(gt::kEndOfText) &&
          list->items().size() == 2;
      if (!template_closes_with_eos) {
        Fail(error, "tokenizer.json: unsupported post-processor sequence");
        return nullptr;
      }
      const gufo::json::Value byte_level = *first;
      root["post_processor"] = byte_level;
      appends_endoftext = true;
      patched = root.dump();
      tokenizer_json = patched;
    }
  } catch (const std::exception& e) {
    Fail(error, std::string("tokenizer.json: ") + e.what());
    return nullptr;
  }
  std::string message;
  auto family = gt::QwenTokenizer::CreateFromTokenizerJson(
      tokenizer_json, kVocabSize, &message);
  if (!family) {
    Fail(error, "tokenizer.json: " + message);
    return nullptr;
  }
  std::unique_ptr<Tokenizer> self(new Tokenizer());
  self->appends_endoftext_ = appends_endoftext;

  const auto find = [&](std::string_view name, std::uint32_t* id) {
    const auto found = family->FindSpecialToken(name);
    if (!found) {
      Fail(error, "tokenizer.json has no control token " + std::string(name));
      return false;
    }
    *id = *found;
    return true;
  };
  if (!find(gt::kImStart, &self->special_.im_start) ||
      !find(gt::kImEnd, &self->special_.im_end) ||
      !find(gt::kVisionStart, &self->special_.vision_start) ||
      !find(gt::kVisionEnd, &self->special_.vision_end) ||
      !find(gt::kImagePad, &self->special_.image_pad) ||
      !find(gt::kEndOfText, &self->special_.endoftext)) {
    return nullptr;
  }

  // all_special_ids: additional special tokens, eos and pad of the config.
  try {
    const gufo::json::Value config_json = gufo::json::parse(std::string(tokenizer_config));
    std::vector<std::string> names;
    if (const gufo::json::Value* extra = config_json.find("additional_special_tokens");
        extra != nullptr && extra->is_array()) {
      for (const gufo::json::Value& v : extra->items()) {
        if (v.is_string())
          names.push_back(v.str());
      }
    }
    for (const char* key : {"eos_token", "pad_token", "bos_token", "unk_token"}) {
      const gufo::json::Value* v = config_json.find(key);
      if (v != nullptr && v->is_string())
        names.push_back(v->str());
    }
    for (const std::string& name : names) {
      const auto id = family->FindSpecialToken(name);
      if (!id) {
        Fail(error, "tokenizer_config.json names " + name +
                        ", which tokenizer.json lacks");
        return nullptr;
      }
      self->all_special_ids_.push_back(*id);
    }
  } catch (const std::exception& e) {
    Fail(error, std::string("tokenizer_config.json: ") + e.what());
    return nullptr;
  }
  std::sort(self->all_special_ids_.begin(), self->all_special_ids_.end());
  self->all_special_ids_.erase(
      std::unique(self->all_special_ids_.begin(), self->all_special_ids_.end()),
      self->all_special_ids_.end());
  if (self->all_special_ids_.empty()) {
    Fail(error, "tokenizer_config.json lists no special tokens");
    return nullptr;
  }
  self->impl_->tokenizer = std::move(family);
  return self;
}

std::vector<std::uint32_t> Tokenizer::Encode(std::string_view text) const {
  gt::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = false;
  return impl_->tokenizer->Encode(text, options);
}

bool Tokenizer::IsSpecialId(std::uint32_t id) const {
  return std::binary_search(all_special_ids_.begin(), all_special_ids_.end(), id);
}

}  // namespace qwen3_vl_retrieval::text

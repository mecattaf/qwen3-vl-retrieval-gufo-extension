#include "src/text/prompt.hpp"

#include <algorithm>
#include <utility>

namespace qwen3_vl_retrieval::text {

namespace {

struct Range {
  std::uint32_t lo;
  std::uint32_t hi;
};

constexpr Range kPunctuation[] = {
#include "src/text/unicode_punctuation.inc"
};

bool IsPunctuation(std::uint32_t cp) {
  const auto* end = std::end(kPunctuation);
  const auto* it = std::upper_bound(
      std::begin(kPunctuation), end, cp,
      [](std::uint32_t value, const Range& r) { return value < r.lo; });
  if (it == std::begin(kPunctuation))
    return false;
  --it;
  return cp >= it->lo && cp <= it->hi;
}

// Python str.isspace() code points (what str.strip() removes).
bool IsPythonSpace(std::uint32_t cp) {
  return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) ||
         cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
         cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// Decodes the code point that ends at `end` (exclusive); sets `start`.
// Invalid or truncated UTF-8 decodes as the single byte, never as a
// space or punctuation.
std::uint32_t LastCodePoint(std::string_view s, std::size_t end,
                            std::size_t* start) {
  std::size_t i = end - 1;
  std::size_t back = 0;
  while (i > 0 && back < 3 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) {
    --i;
    ++back;
  }
  const auto b0 = static_cast<unsigned char>(s[i]);
  std::size_t len = b0 < 0x80 ? 1 : (b0 >> 5) == 0x6 ? 2 : (b0 >> 4) == 0xE ? 3
                    : (b0 >> 3) == 0x1E ? 4 : 0;
  if (len == 0 || i + len != end) {
    *start = end - 1;
    return 0xFFFFFFFFu;
  }
  std::uint32_t cp = len == 1 ? b0 : b0 & (0x7F >> len);
  for (std::size_t k = 1; k < len; ++k)
    cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
  *start = i;
  return cp;
}

std::uint32_t FirstCodePoint(std::string_view s, std::size_t begin,
                             std::size_t* next) {
  const auto b0 = static_cast<unsigned char>(s[begin]);
  std::size_t len = b0 < 0x80 ? 1 : (b0 >> 5) == 0x6 ? 2 : (b0 >> 4) == 0xE ? 3
                    : (b0 >> 3) == 0x1E ? 4 : 0;
  if (len == 0 || begin + len > s.size()) {
    *next = begin + 1;
    return 0xFFFFFFFFu;
  }
  std::uint32_t cp = len == 1 ? b0 : b0 & (0x7F >> len);
  for (std::size_t k = 1; k < len; ++k)
    cp = (cp << 6) | (static_cast<unsigned char>(s[begin + k]) & 0x3F);
  *next = begin + len;
  return cp;
}

std::string StripPython(std::string_view s) {
  std::size_t begin = 0;
  while (begin < s.size()) {
    std::size_t next = 0;
    if (!IsPythonSpace(FirstCodePoint(s, begin, &next)))
      break;
    begin = next;
  }
  std::size_t end = s.size();
  while (end > begin) {
    std::size_t start = 0;
    if (!IsPythonSpace(LastCodePoint(s, end, &start)))
      break;
    end = start;
  }
  return std::string(s.substr(begin, end - begin));
}

// The embedding script: strip, then add "." unless the last character is
// Unicode punctuation; empty falls back to the default.
std::string EmbeddingInstruction(std::string_view instruction) {
  std::string stripped = StripPython(instruction);
  if (stripped.empty())
    return std::string(kDefaultEmbeddingInstruction);
  std::size_t start = 0;
  const std::uint32_t last = LastCodePoint(stripped, stripped.size(), &start);
  if (last == 0xFFFFFFFFu || !IsPunctuation(last))
    stripped.push_back('.');
  return stripped;
}

bool HasContent(std::span<const Part> parts) {
  return std::any_of(parts.begin(), parts.end(), [](const Part& part) {
    return part.kind == Part::Kind::kImage || !part.text.empty();
  });
}

bool ValidGrid(const Part& part) {
  return part.grid_h > 0 && part.grid_w > 0 && part.grid_h % 2 == 0 &&
         part.grid_w % 2 == 0;
}

// Collects ids the way Hugging Face tokenizes the rendered prompt: the text
// between two control tokens is one run (so BPE sees "system\n" + the
// instruction, or adjacent text parts, as one string), control tokens are
// written as ids.
class Builder {
 public:
  explicit Builder(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {}

  void Text(std::string_view text) { pending_.append(text); }

  void Control(std::uint32_t id) {
    Flush();
    ids_.push_back(id);
  }

  void Image(std::uint32_t grid_h, std::uint32_t grid_w) {
    const SpecialIds& s = tokenizer_.special();
    Control(s.vision_start);
    ids_.insert(ids_.end(), static_cast<std::size_t>(grid_h / 2) * (grid_w / 2),
                s.image_pad);
    ids_.push_back(s.vision_end);
    grids_.push_back({grid_h, grid_w});
  }

  void Parts(std::span<const Part> parts) {
    if (!HasContent(parts)) {
      Text("NULL");
      return;
    }
    for (const Part& part : parts) {
      if (part.kind == Part::Kind::kImage)
        Image(part.grid_h, part.grid_w);
      else
        Text(part.text);
    }
  }

  std::vector<std::uint32_t> Finish() {
    Flush();
    return std::move(ids_);
  }
  const std::vector<std::array<std::uint32_t, 2>>& grids() const {
    return grids_;
  }

 private:
  void Flush() {
    if (pending_.empty())
      return;
    const std::vector<std::uint32_t> piece = tokenizer_.Encode(pending_);
    ids_.insert(ids_.end(), piece.begin(), piece.end());
    pending_.clear();
  }

  const Tokenizer& tokenizer_;
  std::string pending_;
  std::vector<std::uint32_t> ids_;
  std::vector<std::array<std::uint32_t, 2>> grids_;
};

bool Validate(std::span<const Part> parts, BuildResult* result) {
  for (const Part& part : parts) {
    if (part.kind == Part::Kind::kImage && !ValidGrid(part)) {
      result->status = BuildStatus::kInvalidInput;
      result->error = "image grid must be positive and even in both directions";
      return false;
    }
  }
  return true;
}

BuildResult Finalize(const Tokenizer& tokenizer, std::vector<std::uint32_t> ids,
                     const std::vector<std::array<std::uint32_t, 2>>& grids,
                     BuildResult result) {
  Sequence& sequence = result.sequence;
  sequence.ids = std::move(ids);
  std::string error;
  if (!ComputePositions(sequence.ids, tokenizer.special().image_pad, grids,
                        &sequence.positions, &error)) {
    result.status = BuildStatus::kInvalidInput;
    result.error = error;
    return result;
  }
  for (std::size_t row = 0; row < sequence.ids.size(); ++row) {
    if (sequence.ids[row] == tokenizer.special().image_pad)
      sequence.image_rows.push_back(static_cast<std::uint32_t>(row));
  }
  return result;
}

std::string TooLong(std::size_t tokens, std::size_t max_tokens, const char* why) {
  return "input has " + std::to_string(tokens) + " tokens, over the limit of " +
         std::to_string(max_tokens) + why;
}

}  // namespace

bool ComputePositions(std::span<const std::uint32_t> ids,
                      std::uint32_t image_pad_id,
                      std::span<const std::array<std::uint32_t, 2>> grids,
                      std::vector<std::array<std::int32_t, 3>>* positions,
                      std::string* error) {
  positions->clear();
  positions->reserve(ids.size());
  std::int32_t p = 0;
  std::size_t image = 0;
  std::size_t row = 0;
  while (row < ids.size()) {
    if (ids[row] != image_pad_id) {
      positions->push_back({p, p, p});
      ++p;
      ++row;
      continue;
    }
    if (image >= grids.size()) {
      if (error != nullptr)
        *error = "more image pad runs than image grids";
      return false;
    }
    const auto h = static_cast<std::int32_t>(grids[image][0] / 2);
    const auto w = static_cast<std::int32_t>(grids[image][1] / 2);
    const std::size_t count = static_cast<std::size_t>(h) * w;
    if (row + count > ids.size() ||
        !std::all_of(ids.begin() + row, ids.begin() + row + count,
                     [&](std::uint32_t id) { return id == image_pad_id; })) {
      if (error != nullptr)
        *error = "an image pad run is shorter than its grid";
      return false;
    }
    for (std::int32_t y = 0; y < h; ++y) {
      for (std::int32_t x = 0; x < w; ++x)
        positions->push_back({p, p + y, p + x});
    }
    p += std::max(h, w);
    row += count;
    ++image;
  }
  if (image != grids.size()) {
    if (error != nullptr)
      *error = "fewer image pad runs than image grids";
    return false;
  }
  return true;
}

std::vector<std::uint32_t> TruncateKeepingSpecial(
    std::span<const std::uint32_t> ids, std::size_t max_tokens,
    const Tokenizer& tokenizer, std::size_t keep_tail) {
  const std::size_t tail = std::min(keep_tail, ids.size());
  const std::span<const std::uint32_t> body = ids.first(ids.size() - tail);
  std::vector<std::uint32_t> out;
  out.reserve(std::min(ids.size(), max_tokens + tail));
  if (body.size() <= max_tokens) {
    out.assign(body.begin(), body.end());
  } else {
    std::size_t specials = 0;
    for (std::uint32_t id : body)
      specials += tokenizer.IsSpecialId(id) ? 1 : 0;
    // The script's budget can go negative: then no ordinary id survives.
    const std::int64_t budget =
        static_cast<std::int64_t>(max_tokens) - static_cast<std::int64_t>(specials);
    std::int64_t kept = 0;
    for (std::uint32_t id : body) {
      if (tokenizer.IsSpecialId(id)) {
        out.push_back(id);
      } else if (kept < budget) {
        out.push_back(id);
        ++kept;
      }
    }
  }
  out.insert(out.end(), ids.end() - tail, ids.end());
  return out;
}

BuildResult BuildEmbeddingSequence(const Tokenizer& tokenizer,
                                   std::string_view instruction,
                                   std::span<const Part> parts,
                                   const BuildOptions& options) {
  BuildResult result;
  if (!Validate(parts, &result))
    return result;
  const SpecialIds& s = tokenizer.special();
  Builder b(tokenizer);
  b.Control(s.im_start);
  b.Text("system\n");
  b.Text(EmbeddingInstruction(instruction));
  b.Control(s.im_end);
  b.Text("\n");
  b.Control(s.im_start);
  b.Text("user\n");
  b.Parts(parts);
  b.Control(s.im_end);
  b.Text("\n");
  b.Control(s.im_start);
  b.Text("assistant\n");
  if (tokenizer.appends_endoftext())
    b.Control(s.endoftext);  // the post-processor's closing token, pooled
  const auto grids = b.grids();
  std::vector<std::uint32_t> ids = b.Finish();

  result.untruncated_tokens = ids.size();
  if (ids.size() > options.max_tokens) {
    if (!options.truncate) {
      result.status = BuildStatus::kTooLong;
      result.error = TooLong(ids.size(), options.max_tokens,
                             "; set truncate to keep the head");
      return result;
    }
    // Hugging Face truncation=True: the head, with the closing token kept.
    const std::size_t closing = tokenizer.appends_endoftext() ? 1 : 0;
    const std::size_t head = options.max_tokens - closing;
    const std::size_t total_pads = static_cast<std::size_t>(
        std::count(ids.begin(), ids.end(), s.image_pad));
    const std::size_t kept_pads = static_cast<std::size_t>(
        std::count(ids.begin(), ids.begin() + head, s.image_pad));
    if (kept_pads != total_pads) {
      result.status = BuildStatus::kTooLong;
      result.error = TooLong(ids.size(), options.max_tokens,
                             "; the cut would remove part of an image");
      return result;
    }
    ids.erase(ids.begin() + head, ids.end() - closing);
    result.truncated = true;
  }
  return Finalize(tokenizer, std::move(ids), grids, std::move(result));
}

BuildResult BuildRerankSequence(const Tokenizer& tokenizer,
                                std::optional<std::string_view> instruction,
                                std::span<const Part> query_parts,
                                std::span<const Part> document_parts,
                                const BuildOptions& options) {
  BuildResult result;
  if (!Validate(query_parts, &result) || !Validate(document_parts, &result))
    return result;
  const SpecialIds& s = tokenizer.special();
  Builder b(tokenizer);
  b.Control(s.im_start);
  b.Text(
      "system\nJudge whether the Document meets the requirements based on the "
      "Query and the Instruct provided. Note that the answer can only be "
      "\"yes\" or \"no\".");
  b.Control(s.im_end);
  b.Text("\n");
  b.Control(s.im_start);
  b.Text("user\n<Instruct>: ");
  b.Text(instruction ? *instruction : kDefaultRerankInstruction);
  b.Text("<Query>:");
  b.Parts(query_parts);
  b.Text("\n<Document>:");
  b.Parts(document_parts);
  b.Control(s.im_end);
  b.Text("\n");
  b.Control(s.im_start);
  b.Text("assistant\n");
  const auto grids = b.grids();
  std::vector<std::uint32_t> ids = b.Finish();

  result.untruncated_tokens = ids.size();
  if (ids.size() > options.max_tokens) {
    if (!options.truncate) {
      result.status = BuildStatus::kTooLong;
      result.error = TooLong(ids.size(), options.max_tokens,
                             "; set truncate to cut the text");
      return result;
    }
    ids = TruncateKeepingSpecial(ids, options.max_tokens, tokenizer);
    result.truncated = true;
  }
  return Finalize(tokenizer, std::move(ids), grids, std::move(result));
}

}  // namespace qwen3_vl_retrieval::text

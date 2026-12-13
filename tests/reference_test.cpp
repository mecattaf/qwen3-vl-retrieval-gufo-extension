// CPU test of the gates G-tok and G-pix of docs/QUALITY.md against the FP32
// reference captured with the official model code (tests/fixtures/reference).
//
// For every embedding case and every rerank pair the test builds the Sequence
// with this extension's own front ends (tokenizer and prompt builder, image
// decoder, smart resize, Pillow-compatible resize, patchify) and requires:
//   G-tok  ids equal the reference input_ids, mRoPE positions equal the
//          reference positions, image grids equal the reference grids;
//   G-pix  tier A: the patch tensor (all images of the case, concatenated) has
//          the reference sha256 and its first row equals the reference's;
//          tier B (the reference resizes): ids and grids only, the patch hash
//          is reported but not required.
//
// The token checks need the checkpoint's tokenizer files: set
// QWEN3_VL_EMBEDDING_MODEL and QWEN3_VL_RERANKER_MODEL to directories that
// hold them (a full model directory or only its small files). Without one the
// matching token checks are reported as skipped; the pixel checks need only
// the committed images. When a reference file is absent, a notice is printed
// and the rest of the test still runs and passes.
#include <gufo/ext/json.hpp>
#include <gufo/ext/sha256.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/image/preprocess.hpp"
#include "src/sequence.hpp"
#include "src/text/prompt.hpp"
#include "tests/text_support.hpp"

namespace {

using namespace qwen3_vl_retrieval;
namespace fs = std::filesystem;
using Json = gufo::json::Value;

int g_failures_total = 0;
std::size_t g_checked = 0;

void Fail(const std::string& what) {
  ++g_failures_total;
  std::cerr << "FAIL: " << what << "\n";
}

fs::path FixtureRoot() {
  const char* override_dir = std::getenv("GUFO_FIXTURE_DIR");
  return (override_dir != nullptr && *override_dir != '\0')
             ? fs::path(override_dir)
             : fs::path(QWEN3_VL_RETRIEVAL_FIXTURE_DIR);
}

bool Exists(const fs::path& p) {
  std::error_code ec;
  return fs::exists(p, ec);
}

std::int64_t Int(const Json& v) {
  return static_cast<std::int64_t>(v.as_double());
}

/// One part of a case: text, or an image already turned into a VisionInput.
struct Built {
  std::vector<text::Part> parts;
  std::vector<VisionInput> images;
};

/// Reads the parts of a case in client order; images go through the same
/// functions the runner uses (decode, SmartResize, resize, patchify).
bool BuildParts(const Json& parts, std::int64_t max_pixels, const fs::path& cases_dir,
                const std::string& id, Built* out) {
  for (const Json& p : parts.items()) {
    const std::string type = p.find("type")->str();
    if (type == "text") {
      out->parts.push_back(text::Part::Text(p.find("text")->str()));
      continue;
    }
    const std::string raw = testing::ReadFile((cases_dir / p.find("file")->str()).string());
    RgbImage rgb;
    std::string error;
    if (!DecodeImageBytes(
            std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()),
            &rgb, &error)) {
      Fail(id + ": decode " + p.find("file")->str() + ": " + error);
      return false;
    }
    VisionInput vision;
    if (!PrepareVisionInput(rgb, kMinImagePixels, max_pixels, &vision, &error)) {
      Fail(id + ": prepare " + p.find("file")->str() + ": " + error);
      return false;
    }
    out->parts.push_back(text::Part::Image(vision.grid_h, vision.grid_w));
    out->images.push_back(std::move(vision));
  }
  return true;
}

std::string HashPatches(const std::vector<VisionInput>& images) {
  std::vector<std::uint8_t> bytes;
  for (const VisionInput& image : images) {
    const auto* begin = reinterpret_cast<const std::uint8_t*>(image.patches.data());
    bytes.insert(bytes.end(), begin, begin + image.patches.size() * sizeof(float));
  }
  return gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(bytes));
}

/// G-pix. `tier` is the reference's tier of the case.
void CheckPixels(const std::string& id, const Json& ref, const Built& built,
                 std::size_t* tier_b_hash_differs) {
  const std::string tier = ref.find("tier")->str();
  const Json* sha = ref.find("pixel_sha256");
  if (built.images.empty()) {
    if (sha != nullptr && sha->is_string())
      Fail(id + ": reference has pixels, the case produced no image");
    return;
  }
  if (sha == nullptr || !sha->is_string()) {
    Fail(id + ": reference has no pixel_sha256");
    return;
  }
  const std::string got = HashPatches(built.images);
  const bool equal = got == sha->str();
  if (tier == "A") {
    if (!equal)
      Fail(id + ": G-pix patch sha256 " + got + " != reference " + sha->str());
    const auto& first = built.images.front().patches;
    const auto& row = ref.find("pixel_first_row")->items();
    if (row.size() != kPatchFloats || first.size() < kPatchFloats) {
      Fail(id + ": G-pix first row length");
    } else {
      for (std::size_t i = 0; i < kPatchFloats; ++i) {
        // The reference stores float32 values as doubles: equal bits convert
        // to equal doubles.
        if (static_cast<double>(first[i]) != row[i].as_double()) {
          Fail(id + ": G-pix first row differs at element " + std::to_string(i));
          break;
        }
      }
    }
    const auto shape = ref.find("pixel_shape")->items();
    std::size_t rows = 0;
    for (const VisionInput& image : built.images)
      rows += image.PatchRows();
    if (shape.size() != 2 || static_cast<std::size_t>(Int(shape[0])) != rows ||
        static_cast<std::size_t>(Int(shape[1])) != kPatchFloats)
      Fail(id + ": G-pix patch tensor shape");
  } else if (!equal) {
    ++*tier_b_hash_differs;
  }
  ++g_checked;
}

/// G-tok and the grids.
void CheckTokens(const std::string& id, const Json& ref, const Built& built,
                 const text::BuildResult& got) {
  if (got.status != text::BuildStatus::kOk) {
    Fail(id + ": sequence build refused: " + got.error);
    return;
  }
  const auto ids = testing::Ids(*ref.find("input_ids"));
  if (got.sequence.ids != ids) {
    std::size_t at = 0;
    while (at < ids.size() && at < got.sequence.ids.size() && ids[at] == got.sequence.ids[at])
      ++at;
    Fail(id + ": G-tok ids differ (lengths " + std::to_string(got.sequence.ids.size()) +
         " vs reference " + std::to_string(ids.size()) + ", first difference at " +
         std::to_string(at) + ")");
  }
  // Reference positions are [3][L] (t, h, w); the sequence holds L rows of 3.
  // The reference stores them only for cases with images: a text-only prompt
  // has position p on all three axes of row p.
  const Json* position_json = ref.find("positions");
  bool positions_ok = true;
  if (position_json == nullptr) {
    positions_ok = built.images.empty() && got.sequence.positions.size() == ids.size();
    for (std::size_t i = 0; positions_ok && i < got.sequence.positions.size(); ++i) {
      const auto p = static_cast<std::int32_t>(i);
      positions_ok = got.sequence.positions[i] == std::array<std::int32_t, 3>{p, p, p};
    }
  } else {
    const auto& planes = position_json->items();
    positions_ok = planes.size() == 3;
    for (std::size_t axis = 0; axis < 3 && positions_ok; ++axis) {
      const auto& plane = planes[axis].items();
      if (plane.size() != got.sequence.positions.size()) {
        positions_ok = false;
        break;
      }
      for (std::size_t i = 0; i < plane.size(); ++i) {
        if (got.sequence.positions[i][axis] != static_cast<std::int32_t>(Int(plane[i]))) {
          positions_ok = false;
          break;
        }
      }
    }
  }
  if (!positions_ok)
    Fail(id + ": G-tok mRoPE positions differ");
  // Grids [t, h, w] per image, prompt order.
  const auto& grids = ref.find("grids")->items();
  bool grids_ok = grids.size() == built.images.size();
  for (std::size_t i = 0; grids_ok && i < grids.size(); ++i) {
    const auto& g = grids[i].items();
    grids_ok = g.size() == 3 && Int(g[0]) == 1 &&
               static_cast<std::uint32_t>(Int(g[1])) == built.images[i].grid_h &&
               static_cast<std::uint32_t>(Int(g[2])) == built.images[i].grid_w;
  }
  if (!grids_ok)
    Fail(id + ": image grids differ");
  ++g_checked;
}

const Json* FindCase(const Json& reference, const std::string& id) {
  for (const Json& c : reference.find("cases")->items())
    if (c.find("id")->str() == id)
      return &c;
  return nullptr;
}

struct Counts {
  std::size_t cases = 0;
  std::size_t tier_a = 0;
  std::size_t tier_b = 0;
  std::size_t tier_b_hash_differs = 0;
  bool token_checks = false;
};

void RunEmbedding(const fs::path& root, const text::Tokenizer* tokenizer, Counts* counts) {
  const fs::path reference_path = root / "reference" / "embedding" / "reference.json";
  if (!Exists(reference_path)) {
    std::cerr << "notice: " << reference_path.string()
              << " is absent; embedding G-tok and G-pix not checked\n";
    return;
  }
  const Json reference = gufo::json::parse(testing::ReadFile(reference_path.string()));
  const fs::path cases_dir = root / "cases";
  const Json cases = gufo::json::parse(testing::ReadFile((cases_dir / "embedding_cases.json").string()));
  counts->token_checks = counts->token_checks || tokenizer != nullptr;
  for (const Json& c : cases.find("cases")->items()) {
    const std::string id = "embedding/" + c.find("id")->str();
    const Json* ref = FindCase(reference, c.find("id")->str());
    if (ref == nullptr) {
      Fail(id + ": not in reference.json");
      continue;
    }
    Built built;
    if (!BuildParts(*c.find("parts"), kEmbeddingMaxImagePixels, cases_dir, id, &built))
      continue;
    ++counts->cases;
    (ref->find("tier")->str() == "A" ? counts->tier_a : counts->tier_b)++;
    CheckPixels(id, *ref, built, &counts->tier_b_hash_differs);
    if (tokenizer == nullptr)
      continue;
    const Json* instruction = c.find("instruction");
    const std::string instr = instruction != nullptr && instruction->is_string()
                                  ? instruction->str() : std::string();
    text::BuildResult got = text::BuildEmbeddingSequence(*tokenizer, instr, built.parts);
    CheckTokens(id, *ref, built, got);
  }
}

void RunRerank(const fs::path& root, const text::Tokenizer* tokenizer, Counts* counts) {
  const fs::path reference_path = root / "reference" / "rerank" / "reference.json";
  if (!Exists(reference_path)) {
    std::cerr << "notice: " << reference_path.string()
              << " is absent; rerank G-tok and G-pix not checked\n";
    return;
  }
  const Json reference = gufo::json::parse(testing::ReadFile(reference_path.string()));
  const fs::path cases_dir = root / "cases";
  const Json cases = gufo::json::parse(testing::ReadFile((cases_dir / "rerank_cases.json").string()));
  counts->token_checks = counts->token_checks || tokenizer != nullptr;
  for (const Json& q : cases.find("queries")->items()) {
    const Json* instruction = q.find("instruction");
    std::optional<std::string> instr;
    if (instruction != nullptr && instruction->is_string())
      instr = instruction->str();
    for (const Json& d : q.find("documents")->items()) {
      const std::string pair = q.find("id")->str() + "/" + d.find("id")->str();
      const std::string id = "rerank/" + pair;
      const Json* ref = FindCase(reference, pair);
      if (ref == nullptr) {
        Fail(id + ": not in reference.json");
        continue;
      }
      Built query;
      Built document;
      if (!BuildParts(*q.find("query")->find("parts"), kRerankMaxImagePixels, cases_dir, id, &query) ||
          !BuildParts(*d.find("parts"), kRerankMaxImagePixels, cases_dir, id, &document))
        continue;
      Built all;
      all.images = query.images;
      all.images.insert(all.images.end(), document.images.begin(), document.images.end());
      ++counts->cases;
      (ref->find("tier")->str() == "A" ? counts->tier_a : counts->tier_b)++;
      CheckPixels(id, *ref, all, &counts->tier_b_hash_differs);
      if (tokenizer == nullptr)
        continue;
      std::optional<std::string_view> view;
      if (instr)
        view = *instr;
      text::BuildResult got = text::BuildRerankSequence(*tokenizer, view, query.parts, document.parts);
      CheckTokens(id, *ref, all, got);
    }
  }
}

}  // namespace

int main() {
  try {
    const fs::path root = FixtureRoot();
    const std::string emb_dir = testing::ModelDir("QWEN3_VL_EMBEDDING_MODEL");
    const std::string rr_dir = testing::ModelDir("QWEN3_VL_RERANKER_MODEL");
    std::unique_ptr<text::Tokenizer> emb_tok;
    std::unique_ptr<text::Tokenizer> rr_tok;
    if (!emb_dir.empty()) {
      emb_tok = testing::LoadTokenizer(emb_dir);
      if (!emb_tok)
        return 1;
    } else {
      std::cerr << "notice: QWEN3_VL_EMBEDDING_MODEL is not set; embedding token checks skipped\n";
    }
    if (!rr_dir.empty()) {
      rr_tok = testing::LoadTokenizer(rr_dir);
      if (!rr_tok)
        return 1;
    } else {
      std::cerr << "notice: QWEN3_VL_RERANKER_MODEL is not set; rerank token checks skipped\n";
    }
    Counts emb;
    Counts rr;
    RunEmbedding(root, emb_tok.get(), &emb);
    RunRerank(root, rr_tok.get(), &rr);
    std::cout << "reference_test: embedding cases " << emb.cases << " (tier A " << emb.tier_a
              << ", tier B " << emb.tier_b << "), token checks "
              << (emb.token_checks ? "run" : "skipped") << "; rerank pairs " << rr.cases
              << " (tier A " << rr.tier_a << ", tier B " << rr.tier_b << "), token checks "
              << (rr.token_checks ? "run" : "skipped") << "; tier B patch hashes differing "
              << emb.tier_b_hash_differs + rr.tier_b_hash_differs
              << " (reported, not required)\n";
    if (g_failures_total != 0) {
      std::cerr << "reference_test: " << g_failures_total << " failure(s)\n";
      return 1;
    }
    std::cout << "reference_test: passed (" << g_checked << " case checks)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "exception: " << e.what() << "\n";
    return 1;
  }
}

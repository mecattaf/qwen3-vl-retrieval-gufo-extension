// Gate G-emb on the GPU: every case of tests/fixtures/cases/embedding_cases.json
// runs through the qwen3-vl-embedding runner (the same factory `gufo serve
// embedding` uses: tokenizer, image front end, engine, L2 normalisation) and
// is compared by cosine with the FP32 CPU reference of the official model
// class (tests/fixtures/reference/embedding/{reference.json,embeddings.f32},
// written by tools/reference/capture.py). Passes when the minimum cosine is
// at least 0.999 and the mean at least 0.9995 over the cases run.
//
// Also reported, not gated: whether the runner's token ids and image grids
// equal the reference's (gate G-tok is a CPU gate; a difference here means a
// front-end difference, not an engine one), per-tier and per-kind minima,
// load seconds, milliseconds per case, tokens per second, resident bytes and
// the process's peak RSS.
//
//   qwen3_vl_retrieval_embedding_golden_hip_test [--smoke] [--case ID]...
//       [--taps DIR] [--tap-filter PREFIX] [--model DIR]
//
//   --smoke          one text case (t01_cat) and one image case
//                    (i02_shapes_448x320): the two cases with reference
//                    taps (compare with tools/kit/q3vl_compare_taps.py)
//   --case ID        run only this case (repeatable)
//   --taps DIR       dump the engine taps of every case run as
//                    DIR/<case>/<name>.f32 (little-endian float32, row-major)
//                    and DIR/<case>/<name>.shape ("rows cols"), the layout of
//                    capture.py's taps. text.final is the last row only here.
//   --tap-filter P   only taps whose name starts with P
//   --model DIR      the checkpoint (default: QWEN3_VL_EMBEDDING_MODEL)
//
// Exit 77 (skipped) without a model directory or without the reference
// files; 2 on a bad argument (a flag without its value included); 1 when the
// gate fails or a case errors.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/json.hpp>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/config.hpp"
#include "src/embedding/provider.hpp"
#include "src/embedding/runner.hpp"
#include "src/engine/engine.hpp"
#include "tests/support.hpp"

namespace {

using namespace qwen3_vl_retrieval;
namespace ext = gufo::ext;
namespace json = gufo::json;
namespace fs = std::filesystem;

constexpr double kGateMin = 0.999;
constexpr double kGateMean = 0.9995;
constexpr std::size_t kDim = 4096;
// The two cases capture.py dumped reference taps for (TAP_CASES).
const std::vector<std::string> kSmokeCases{"t01_cat", "i02_shapes_448x320"};

std::string Base64(const std::string& bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  std::uint32_t buffer = 0;
  int bits = 0;
  for (const char c : bytes) {
    buffer = (buffer << 8) | static_cast<unsigned char>(c);
    bits += 8;
    while (bits >= 6) {
      bits -= 6;
      out += kAlphabet[(buffer >> bits) & 63];
    }
  }
  if (bits > 0) {
    out += kAlphabet[(buffer << (6 - bits)) & 63];
  }
  while (out.size() % 4 != 0) {
    out += '=';
  }
  return out;
}

std::optional<std::string> Slurp(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return std::nullopt;
  }
  std::ostringstream content;
  content << input.rdbuf();
  return content.str();
}

std::string MimeOf(const fs::path& path) {
  const std::string ext = path.extension().string();
  if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
  if (ext == ".webp") return "image/webp";
  return "image/png";
}

double Cosine(const std::vector<float>& a, const float* b, std::size_t n) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < n && i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

std::string PeakRss() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      return line.substr(6);
    }
  }
  return "?";
}

struct Case {
  std::string id;
  std::string tier;
  std::string kind;  // text, image, mixed
  std::string instruction;
  ext::EmbeddingInput input;
  std::vector<std::uint32_t> reference_ids;
  std::vector<std::array<std::uint32_t, 2>> reference_grids;
  std::size_t row{0};
};

struct Stats {
  double min{std::numeric_limits<double>::infinity()};
  double sum{0};
  std::size_t count{0};
  void Add(double value) {
    min = std::min(min, value);
    sum += value;
    ++count;
  }
  [[nodiscard]] double mean() const { return count ? sum / count : 0.0; }
};

Taps DumpTaps(const fs::path& dir, const std::string& label,
              const std::string& filter) {
  Taps taps;
  taps.include = [filter](std::string_view name) {
    return filter.empty() || name.starts_with(filter);
  };
  taps.write = [dir, label](std::string_view name, std::span<const float> values,
                            int rows, int cols) {
    fs::create_directories(dir / label);
    const fs::path base = dir / label / std::string(name);
    std::ofstream data(base.string() + ".f32", std::ios::binary);
    data.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
    std::ofstream(base.string() + ".shape") << rows << " " << cols << "\n";
  };
  return taps;
}

int Usage(const std::string& message) {
  std::fprintf(stderr,
               "error: %s\nusage: qwen3_vl_retrieval_embedding_golden_hip_test "
               "[--smoke] [--case ID]... [--taps DIR] [--tap-filter PREFIX] "
               "[--model DIR] [--weights q8_0|bf16]\n",
               message.c_str());
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  bool smoke = false;
  std::vector<std::string> only;
  std::string taps_dir, tap_filter, model, weights = "bf16";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&](std::string* out) {
      if (i + 1 >= argc || std::string_view(argv[i + 1]).starts_with("--")) {
        return false;
      }
      *out = argv[++i];
      return !out->empty();
    };
    std::string v;
    if (arg == "--smoke") {
      smoke = true;
    } else if (arg == "--case") {
      if (!value(&v)) return Usage("--case needs a case id");
      only.push_back(v);
    } else if (arg == "--taps") {
      if (!value(&taps_dir)) return Usage("--taps needs a directory");
    } else if (arg == "--tap-filter") {
      if (!value(&tap_filter)) return Usage("--tap-filter needs a prefix");
    } else if (arg == "--model") {
      if (!value(&model)) return Usage("--model needs a directory");
    } else if (arg == "--weights") {
      if (!value(&weights) || (weights != "q8_0" && weights != "bf16"))
        return Usage("--weights takes q8_0 or bf16");
    } else {
      return Usage("unknown argument " + arg);
    }
  }
  if (smoke) {
    only.insert(only.end(), kSmokeCases.begin(), kSmokeCases.end());
  }
  if (model.empty()) {
    if (const char* env = std::getenv("QWEN3_VL_EMBEDDING_MODEL")) {
      model = env;
    }
  }
  if (model.empty()) {
    std::printf("SKIP: no model (--model or QWEN3_VL_EMBEDDING_MODEL)\n");
    return 77;
  }
  const fs::path fixtures = testing::FixtureDir();
  const fs::path reference_dir = fixtures / "reference" / "embedding";
  const auto reference_text = Slurp(reference_dir / "reference.json");
  const auto reference_vectors = Slurp(reference_dir / "embeddings.f32");
  const auto cases_text = Slurp(fixtures / "cases" / "embedding_cases.json");
  if (!reference_text || !reference_vectors || !cases_text) {
    std::printf("SKIP: no reference (%s: reference.json, embeddings.f32; "
                "cases/embedding_cases.json)\n",
                reference_dir.string().c_str());
    return 77;
  }

  // ---- Cases and reference ------------------------------------------------
  const json::Value reference = json::parse(*reference_text);
  const json::Value cases_json = json::parse(*cases_text);
  const json::Value* order =
      reference.find("embeddings") ? reference.find("embeddings")->find("order")
                                   : nullptr;
  if (order == nullptr || !order->is_array()) {
    std::fprintf(stderr, "FAIL: reference.json has no embeddings.order\n");
    return 1;
  }
  const std::size_t rows = order->size();
  if (reference_vectors->size() != rows * kDim * sizeof(float)) {
    std::fprintf(stderr, "FAIL: embeddings.f32 holds %zu bytes, expected %zu "
                 "rows x %zu floats\n",
                 reference_vectors->size(), rows, kDim);
    return 1;
  }
  const auto* vectors = reinterpret_cast<const float*>(reference_vectors->data());
  std::map<std::string, std::size_t> row_of;
  for (std::size_t r = 0; r < rows; ++r) {
    row_of[order->items()[r].str()] = r;
  }
  std::map<std::string, const json::Value*> reference_case;
  if (const json::Value* list = reference.find("cases"); list && list->is_array()) {
    for (const json::Value& c : list->items()) {
      reference_case[c.member_str("id", "")] = &c;
    }
  }
  const std::string default_instruction =
      cases_json.member_str("default_instruction", "Represent the user's input.");

  std::vector<Case> cases;
  const std::set<std::string> wanted(only.begin(), only.end());
  for (const json::Value& c : cases_json.find("cases")->items()) {
    Case item;
    item.id = c.member_str("id", "");
    if (!wanted.empty() && !wanted.contains(item.id)) continue;
    item.tier = c.member_str("tier", "?");
    const json::Value* instruction = c.find("instruction");
    item.instruction = (instruction != nullptr && instruction->is_string())
                           ? instruction->str()
                           : default_instruction;
    bool has_text = false, has_image = false;
    for (const json::Value& part : c.find("parts")->items()) {
      const std::string type = part.member_str("type", "");
      if (type == "text") {
        has_text = true;
        item.input.content.push_back(
            {ext::EmbeddingPart::Type::kText, part.member_str("text", "")});
      } else if (type == "image") {
        has_image = true;
        const fs::path file = fixtures / "cases" / part.member_str("file", "");
        const auto bytes = Slurp(file);
        if (!bytes) {
          std::fprintf(stderr, "FAIL: cannot read %s\n", file.string().c_str());
          return 1;
        }
        item.input.content.push_back(
            {ext::EmbeddingPart::Type::kImage,
             "data:" + MimeOf(file) + ";base64," + Base64(*bytes)});
      } else {
        std::fprintf(stderr, "FAIL: case %s: part type %s\n", item.id.c_str(),
                     type.c_str());
        return 1;
      }
    }
    item.kind = has_image ? (has_text ? "mixed" : "image") : "text";
    const auto row = row_of.find(item.id);
    if (row == row_of.end()) {
      std::fprintf(stderr, "FAIL: case %s has no reference row\n",
                   item.id.c_str());
      return 1;
    }
    item.row = row->second;
    if (const auto found = reference_case.find(item.id);
        found != reference_case.end()) {
      if (const json::Value* ids = found->second->find("input_ids")) {
        for (const json::Value& id : ids->items()) {
          item.reference_ids.push_back(static_cast<std::uint32_t>(id.as_size()));
        }
      }
      if (const json::Value* grids = found->second->find("grids")) {
        for (const json::Value& g : grids->items()) {
          if (g.size() == 3) {
            item.reference_grids.push_back(
                {static_cast<std::uint32_t>(g.items()[1].as_size()),
                 static_cast<std::uint32_t>(g.items()[2].as_size())});
          }
        }
      }
    }
    cases.push_back(std::move(item));
  }
  for (const std::string& id : wanted) {
    if (std::none_of(cases.begin(), cases.end(),
                     [&](const Case& c) { return c.id == id; })) {
      return Usage("no case " + id);
    }
  }

  // ---- Load -----------------------------------------------------------------
  std::string error;
  EngineOptions engine_options;
  // The option is always passed explicitly: the default must not decide a
  // measurement.
  ext::ParsedOptions provider_options;
  provider_options.emplace(std::string(qwen3_vl_retrieval::kWeightsOption),
                           ext::OptionValue{weights});
  std::printf("weights: %s\n", weights.c_str());
  embedding::LoadReport report;
  const auto load_start = std::chrono::steady_clock::now();
  auto runner = embedding::CreateRunner(model, provider_options, &error, &report,
                                        engine_options);
  const double load_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - load_start)
                            .count();
  if (!runner) {
    std::fprintf(stderr, "FAIL load: %s\n", error.c_str());
    return 1;
  }
  std::printf("load: %.1f s (engine %.1f s), resident %zu bytes (%.2f GiB), %s\n",
              load_s, report.seconds, report.resident_bytes,
              static_cast<double>(report.resident_bytes) / (1ULL << 30),
              report.memory.c_str());
  if (!taps_dir.empty()) {
    fs::create_directories(taps_dir);
  }

  // ---- Run ------------------------------------------------------------------
  Stats all;
  std::map<std::string, Stats> by_tier, by_kind;
  double total_seconds = 0;
  std::size_t total_tokens = 0, id_mismatches = 0, errors = 0;
  for (const Case& c : cases) {
    Taps taps;
    if (!taps_dir.empty()) {
      taps = DumpTaps(taps_dir, c.id, tap_filter);
    }
    embedding::CallOptions call;
    call.instruction = c.instruction;
    call.taps = taps_dir.empty() ? nullptr : &taps;
    std::vector<std::uint32_t> ids;
    std::vector<std::array<std::uint32_t, 2>> grids;
    double vision_ms = 0, text_ms = 0;
    call.observe = [&](std::size_t, const Sequence& sequence,
                       const EncodeOutput& output) {
      ids = sequence.ids;
      for (const VisionInput& image : sequence.images) {
        grids.push_back({image.grid_h, image.grid_w});
      }
      vision_ms = output.vision_ms;
      text_ms = output.text_ms;
    };
    ext::EmbeddingBatch batch;
    const auto start = std::chrono::steady_clock::now();
    const ext::EmbeddingStatus status =
        runner->Embed({c.input}, {}, &batch, &error, {}, call);
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start)
                               .count();
    if (status != ext::EmbeddingStatus::kOk || batch.embeddings.size() != 1) {
      std::printf("%-22s ERROR status %d: %s\n", c.id.c_str(),
                  static_cast<int>(status), error.c_str());
      ++errors;
      if (runner->device_lost()) break;
      continue;
    }
    const double cosine =
        Cosine(batch.embeddings[0], vectors + c.row * kDim, kDim);
    std::string id_check = "ids=ref";
    if (!c.reference_ids.empty() && ids != c.reference_ids) {
      std::size_t at = 0;
      while (at < ids.size() && at < c.reference_ids.size() &&
             ids[at] == c.reference_ids[at]) {
        ++at;
      }
      id_check = "ids DIFFER at " + std::to_string(at) + " (" +
                 std::to_string(ids.size()) + " vs " +
                 std::to_string(c.reference_ids.size()) + ")";
      ++id_mismatches;
    }
    if (grids != c.reference_grids) {
      id_check += " grids DIFFER";
      ++id_mismatches;
    }
    const std::size_t tokens = batch.token_counts[0];
    total_seconds += seconds;
    total_tokens += tokens;
    all.Add(cosine);
    by_tier[c.tier].Add(cosine);
    by_kind[c.kind].Add(cosine);
    std::printf("%-22s tier %s %-5s tokens %5zu cosine %.6f  %8.1f ms "
                "(vision %.1f, text %.1f)  %8.1f tok/s  %s\n",
                c.id.c_str(), c.tier.c_str(), c.kind.c_str(), tokens, cosine,
                seconds * 1e3, vision_ms, text_ms,
                seconds > 0 ? tokens / seconds : 0.0, id_check.c_str());
    std::fflush(stdout);
  }

  // ---- Summary --------------------------------------------------------------
  const bool gate = errors == 0 && all.count == cases.size() &&
                    all.min >= kGateMin && all.mean() >= kGateMean;
  std::printf("\ncases %zu run, %zu errors, %zu id/grid differences\n",
              all.count, errors, id_mismatches);
  std::printf("cosine min %.6f mean %.6f (gate min >= %.4f, mean >= %.4f)\n",
              all.count ? all.min : 0.0, all.mean(), kGateMin, kGateMean);
  for (const auto& [tier, s] : by_tier) {
    std::printf("  tier %s: %zu cases, min %.6f mean %.6f\n", tier.c_str(),
                s.count, s.min, s.mean());
  }
  for (const auto& [kind, s] : by_kind) {
    std::printf("  %-5s: %zu cases, min %.6f mean %.6f\n", kind.c_str(),
                s.count, s.min, s.mean());
  }
  std::printf("load %.1f s; %.1f ms per case; %.1f tokens/s (%zu tokens); "
              "resident %zu bytes; peak RSS%s\n",
              load_s, all.count ? total_seconds * 1e3 / all.count : 0.0,
              total_seconds > 0 ? total_tokens / total_seconds : 0.0,
              total_tokens, report.resident_bytes, PeakRss().c_str());
  if (auto* engine = dynamic_cast<Engine*>(&runner->encoder())) {
    std::printf("after: %s\n", engine->MemoryReport().c_str());
  }
  std::printf("RESULT {\"cases\": %zu, \"errors\": %zu, \"id_differences\": %zu, "
              "\"cosine_min\": %.6f, \"cosine_mean\": %.6f, \"load_s\": %.1f, "
              "\"ms_per_case\": %.1f, \"tokens_per_s\": %.1f, "
              "\"resident_bytes\": %zu, \"weights\": \"%s\", \"pass\": %s}\n",
              all.count, errors, id_mismatches, all.count ? all.min : 0.0,
              all.mean(), load_s,
              all.count ? total_seconds * 1e3 / all.count : 0.0,
              total_seconds > 0 ? total_tokens / total_seconds : 0.0,
              report.resident_bytes, weights.c_str(), gate ? "true" : "false");
  std::printf("embedding_golden: %s\n", gate ? "passed" : "FAILED");
  return gate ? 0 : 1;
}

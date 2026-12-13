// Gate G-rr on the GPU: every pair of tests/fixtures/cases/rerank_cases.json
// runs through the qwen3-vl-reranker runner (the same factory `gufo serve
// rerank` uses: tokenizer, image front end, engine, yes/no head) and its
// score is compared with the FP32 CPU reference of the official model class
// (tests/fixtures/reference/rerank/reference.json, written by
// tools/reference/capture.py). Passes when every pair's score differs from
// the reference by at most 0.02 and, within each query, the documents whose
// reference scores differ by at least 0.05 come out in the reference order.
//
// Also reported, not gated: whether the runner's token ids and image grids
// equal the reference's (gate G-tok is a CPU gate; a difference here means a
// front-end difference, not an engine one), the logit difference, load
// seconds, milliseconds per pair, tokens per second, resident bytes and the
// process's peak RSS.
//
//   qwen3_vl_retrieval_rerank_golden_hip_test [--smoke] [--case ID]...
//       [--taps DIR] [--tap-filter PREFIX] [--model DIR]
//
//   --smoke          the two pairs with reference taps (q1_text_text/d1 and
//                    q3_image_text/d1), each as a one-document request
//   --case ID        run only this pair (`<query>/<document>`) or all pairs
//                    of this query (repeatable)
//   --taps DIR       dump the engine taps of every pair run as
//                    DIR/<query>/<document>/<name>.f32 (little-endian
//                    float32, row-major) and <name>.shape ("rows cols"),
//                    the layout of capture.py's taps. text.final is the
//                    last row only here.
//   --tap-filter P   only taps whose name starts with P
//   --model DIR      the checkpoint (default: QWEN3_VL_RERANKER_MODEL)
//
// Exit 77 (skipped) without a model directory or without the reference
// files; 2 on a bad argument (a flag without its value included); 1 when the
// gate fails or a pair errors.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/rerank.hpp>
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
#include "src/engine/engine.hpp"
#include "src/rerank/provider.hpp"
#include "src/rerank/runner.hpp"
#include "tests/support.hpp"

namespace {

using namespace qwen3_vl_retrieval;
namespace ext = gufo::ext;
namespace json = gufo::json;
namespace fs = std::filesystem;

constexpr double kGateScore = 0.02;
constexpr double kOrderGap = 0.05;
// The two pairs capture.py dumped reference taps for.
const std::vector<std::string> kSmokePairs{"q1_text_text/d1",
                                           "q3_image_text/d1"};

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
  const std::string extension = path.extension().string();
  if (extension == ".jpg" || extension == ".jpeg") return "image/jpeg";
  if (extension == ".webp") return "image/webp";
  return "image/png";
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

struct Pair {
  std::string id;  // <query>/<document>
  std::string tier;
  bool relevant{false};
  double reference_score{0};
  double reference_logit{0};
  std::vector<std::uint32_t> reference_ids;
  std::vector<std::array<std::uint32_t, 2>> reference_grids;
  std::size_t document{0};  // index in the query's selected documents
};

struct Query {
  std::string id;
  std::string instruction;  // empty: the model's default
  ext::RerankInput input;
  std::vector<ext::RerankInput> documents;
  std::vector<Pair> pairs;
  bool one_by_one{false};  // smoke: each pair is its own request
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
               "error: %s\nusage: qwen3_vl_retrieval_rerank_golden_hip_test "
               "[--smoke] [--case ID]... [--taps DIR] [--tap-filter PREFIX] "
               "[--model DIR] [--weights q8_0|bf16]\n",
               message.c_str());
  return 2;
}

/// Parts of a case (query or document) to host parts; false with a message
/// when an image file cannot be read.
bool PartsOf(const json::Value& parts, const fs::path& fixtures,
             ext::RerankInput* input, std::string* error) {
  for (const json::Value& part : parts.items()) {
    const std::string type = part.member_str("type", "");
    if (type == "text") {
      input->content.push_back(
          {ext::EmbeddingPart::Type::kText, part.member_str("text", "")});
    } else if (type == "image") {
      const fs::path file = fixtures / "cases" / part.member_str("file", "");
      const auto bytes = Slurp(file);
      if (!bytes) {
        *error = "cannot read " + file.string();
        return false;
      }
      input->content.push_back(
          {ext::EmbeddingPart::Type::kImage,
           "data:" + MimeOf(file) + ";base64," + Base64(*bytes)});
    } else {
      *error = "part type " + type;
      return false;
    }
  }
  return true;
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
      if (!value(&v)) return Usage("--case needs a pair or query id");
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
    only.insert(only.end(), kSmokePairs.begin(), kSmokePairs.end());
  }
  if (model.empty()) {
    if (const char* env = std::getenv("QWEN3_VL_RERANKER_MODEL")) {
      model = env;
    }
  }
  if (model.empty()) {
    std::printf("SKIP: no model (--model or QWEN3_VL_RERANKER_MODEL)\n");
    return 77;
  }
  const fs::path fixtures = testing::FixtureDir();
  const fs::path reference_dir = fixtures / "reference" / "rerank";
  const auto reference_text = Slurp(reference_dir / "reference.json");
  const auto cases_text = Slurp(fixtures / "cases" / "rerank_cases.json");
  if (!reference_text || !cases_text) {
    std::printf("SKIP: no reference (%s: reference.json; "
                "cases/rerank_cases.json)\n",
                reference_dir.string().c_str());
    return 77;
  }

  // ---- Cases and reference ------------------------------------------------
  const json::Value reference = json::parse(*reference_text);
  const json::Value cases_json = json::parse(*cases_text);
  std::map<std::string, const json::Value*> reference_case;
  if (const json::Value* list = reference.find("cases"); list && list->is_array()) {
    for (const json::Value& c : list->items()) {
      reference_case[c.member_str("id", "")] = &c;
    }
  }
  const std::set<std::string> wanted(only.begin(), only.end());
  std::set<std::string> matched;
  std::vector<Query> queries;
  for (const json::Value& q : cases_json.find("queries")->items()) {
    Query query;
    query.id = q.member_str("id", "");
    const json::Value* instruction = q.find("instruction");
    if (instruction != nullptr && instruction->is_string()) {
      query.instruction = instruction->str();
    }
    std::string why;
    if (!PartsOf(*q.find("query")->find("parts"), fixtures, &query.input, &why)) {
      std::fprintf(stderr, "FAIL: query %s: %s\n", query.id.c_str(), why.c_str());
      return 1;
    }
    for (const json::Value& d : q.find("documents")->items()) {
      Pair pair;
      pair.id = query.id + "/" + d.member_str("id", "");
      pair.tier = q.member_str("tier", "?");
      if (!wanted.empty() && !wanted.contains(pair.id) &&
          !wanted.contains(query.id)) {
        continue;
      }
      matched.insert(pair.id);
      matched.insert(query.id);
      const auto found = reference_case.find(pair.id);
      if (found == reference_case.end()) {
        std::fprintf(stderr, "FAIL: pair %s has no reference\n", pair.id.c_str());
        return 1;
      }
      const json::Value& ref = *found->second;
      pair.reference_score = ref.find("score")->as_double();
      pair.reference_logit = ref.find("logit_diff")->as_double();
      pair.relevant = ref.find("relevant") != nullptr &&
                      ref.find("relevant")->as_bool();
      if (const json::Value* ids = ref.find("input_ids")) {
        for (const json::Value& id : ids->items()) {
          pair.reference_ids.push_back(static_cast<std::uint32_t>(id.as_size()));
        }
      }
      if (const json::Value* grids = ref.find("grids")) {
        for (const json::Value& g : grids->items()) {
          if (g.size() == 3) {
            pair.reference_grids.push_back(
                {static_cast<std::uint32_t>(g.items()[1].as_size()),
                 static_cast<std::uint32_t>(g.items()[2].as_size())});
          }
        }
      }
      ext::RerankInput document;
      if (!PartsOf(*d.find("parts"), fixtures, &document, &why)) {
        std::fprintf(stderr, "FAIL: pair %s: %s\n", pair.id.c_str(), why.c_str());
        return 1;
      }
      pair.document = query.documents.size();
      query.documents.push_back(std::move(document));
      query.pairs.push_back(std::move(pair));
    }
    if (!query.pairs.empty()) {
      query.one_by_one = smoke;
      queries.push_back(std::move(query));
    }
  }
  for (const std::string& id : wanted) {
    if (!matched.contains(id)) {
      return Usage("no pair or query " + id);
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
  rerank::LoadReport report;
  const auto load_start = std::chrono::steady_clock::now();
  auto runner = rerank::CreateRunner(model, provider_options, &error, &report,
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
  double max_diff = 0;
  double sum_diff = 0;
  std::size_t count = 0, errors = 0, id_mismatches = 0;
  std::size_t order_checked = 0, order_wrong = 0, over_gate = 0;
  double total_seconds = 0;
  std::size_t total_tokens = 0;
  std::map<std::string, double> max_diff_by_tier;
  for (const Query& query : queries) {
    std::vector<double> device(query.pairs.size(),
                               std::numeric_limits<double>::quiet_NaN());
    // The requests of this query: all its documents at once, or each one
    // alone for a smoke run (so every pair has its own taps).
    std::vector<std::vector<std::size_t>> requests;
    if (query.one_by_one) {
      for (std::size_t i = 0; i < query.pairs.size(); ++i) requests.push_back({i});
    } else {
      std::vector<std::size_t> all(query.pairs.size());
      for (std::size_t i = 0; i < all.size(); ++i) all[i] = i;
      requests.push_back(std::move(all));
    }
    for (const std::vector<std::size_t>& request_pairs : requests) {
      std::vector<ext::RerankInput> documents;
      for (const std::size_t i : request_pairs) {
        documents.push_back(query.documents[query.pairs[i].document]);
      }
      Taps taps;
      rerank::CallOptions call;
      if (!taps_dir.empty() && request_pairs.size() == 1) {
        taps = DumpTaps(taps_dir, query.pairs[request_pairs[0]].id, tap_filter);
        call.taps = &taps;
      }
      std::vector<std::vector<std::uint32_t>> ids(documents.size());
      std::vector<std::vector<std::array<std::uint32_t, 2>>> grids(documents.size());
      std::vector<float> logits(documents.size(), 0.0F);
      double vision_ms = 0, text_ms = 0;
      call.observe = [&](std::size_t index, const Sequence& sequence,
                         const EncodeOutput& output, float logit) {
        ids[index] = sequence.ids;
        for (const VisionInput& image : sequence.images) {
          grids[index].push_back({image.grid_h, image.grid_w});
        }
        logits[index] = logit;
        vision_ms += output.vision_ms;
        text_ms += output.text_ms;
      };
      ext::RerankRequestOptions options;
      options.instruction = query.instruction;
      ext::RerankScores scores;
      const auto start = std::chrono::steady_clock::now();
      const ext::RerankStatus status = runner->Score(
          query.input, documents, {}, &scores, &error, options, call);
      const double seconds = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
      if (status != ext::RerankStatus::kOk ||
          scores.scores.size() != documents.size()) {
        std::printf("%-22s ERROR status %d: %s\n",
                    query.pairs[request_pairs[0]].id.c_str(),
                    static_cast<int>(status), error.c_str());
        errors += request_pairs.size();
        if (runner->device_lost()) break;
        continue;
      }
      std::size_t request_tokens = 0;
      for (const std::size_t n : scores.token_counts) request_tokens += n;
      total_seconds += seconds;
      total_tokens += request_tokens;
      for (std::size_t k = 0; k < request_pairs.size(); ++k) {
        const Pair& pair = query.pairs[request_pairs[k]];
        device[request_pairs[k]] = scores.scores[k];
        const double diff = std::fabs(scores.scores[k] - pair.reference_score);
        std::string check = "ids=ref";
        if (!pair.reference_ids.empty() && ids[k] != pair.reference_ids) {
          std::size_t at = 0;
          while (at < ids[k].size() && at < pair.reference_ids.size() &&
                 ids[k][at] == pair.reference_ids[at]) {
            ++at;
          }
          check = "ids DIFFER at " + std::to_string(at) + " (" +
                  std::to_string(ids[k].size()) + " vs " +
                  std::to_string(pair.reference_ids.size()) + ")";
          ++id_mismatches;
        }
        if (grids[k] != pair.reference_grids) {
          check += " grids DIFFER";
          ++id_mismatches;
        }
        ++count;
        sum_diff += diff;
        max_diff = std::max(max_diff, diff);
        double& tier_max = max_diff_by_tier[pair.tier];
        tier_max = std::max(tier_max, diff);
        if (diff > kGateScore) ++over_gate;
        std::printf("%-22s tier %s %s tokens %5zu device %.6f reference %.6f "
                    "diff %.6f (logit %.4f vs %.4f)  %s\n",
                    pair.id.c_str(), pair.tier.c_str(),
                    pair.relevant ? "rel  " : "irrel", scores.token_counts[k],
                    scores.scores[k], pair.reference_score, diff, logits[k],
                    pair.reference_logit, check.c_str());
      }
      std::printf("  request of %zu: %.1f ms (vision %.1f, text %.1f), %.1f tok/s\n",
                  documents.size(), seconds * 1e3, vision_ms, text_ms,
                  seconds > 0 ? request_tokens / seconds : 0.0);
      std::fflush(stdout);
    }
    // Order within the query, where the reference gap is large enough.
    for (std::size_t a = 0; a < query.pairs.size(); ++a) {
      for (std::size_t b = a + 1; b < query.pairs.size(); ++b) {
        if (std::isnan(device[a]) || std::isnan(device[b])) continue;
        const double reference_gap =
            query.pairs[a].reference_score - query.pairs[b].reference_score;
        if (std::fabs(reference_gap) < kOrderGap) continue;
        ++order_checked;
        const double device_gap = device[a] - device[b];
        if ((reference_gap > 0) != (device_gap > 0) || device_gap == 0) {
          ++order_wrong;
          std::printf("ORDER %s: %s vs %s reference %.6f vs %.6f, device "
                      "%.6f vs %.6f\n",
                      query.id.c_str(), query.pairs[a].id.c_str(),
                      query.pairs[b].id.c_str(), query.pairs[a].reference_score,
                      query.pairs[b].reference_score, device[a], device[b]);
        }
      }
    }
  }

  // ---- Summary --------------------------------------------------------------
  const bool gate = errors == 0 && count > 0 && over_gate == 0 && order_wrong == 0;
  std::printf("\npairs %zu run, %zu errors, %zu id/grid differences\n", count,
              errors, id_mismatches);
  std::printf("score difference max %.6f mean %.6f (gate every pair <= %.2f); "
              "%zu over the gate\n",
              max_diff, count ? sum_diff / count : 0.0, kGateScore, over_gate);
  for (const auto& [tier, d] : max_diff_by_tier) {
    std::printf("  tier %s: max difference %.6f\n", tier.c_str(), d);
  }
  std::printf("order: %zu pairs of documents with a reference gap >= %.2f, "
              "%zu in the wrong order\n",
              order_checked, kOrderGap, order_wrong);
  std::printf("load %.1f s; %.1f ms per pair; %.1f tokens/s (%zu tokens); "
              "resident %zu bytes; peak RSS%s\n",
              load_s, count ? total_seconds * 1e3 / count : 0.0,
              total_seconds > 0 ? total_tokens / total_seconds : 0.0,
              total_tokens, report.resident_bytes, PeakRss().c_str());
  if (auto* engine = dynamic_cast<Engine*>(&runner->encoder())) {
    std::printf("after: %s\n", engine->MemoryReport().c_str());
  }
  std::printf("RESULT {\"pairs\": %zu, \"errors\": %zu, \"id_differences\": %zu, "
              "\"max_diff\": %.6f, \"mean_diff\": %.6f, \"order_checked\": %zu, "
              "\"order_wrong\": %zu, \"load_s\": %.1f, \"ms_per_pair\": %.1f, "
              "\"tokens_per_s\": %.1f, \"resident_bytes\": %zu, \"weights\": \"%s\", \"pass\": %s}\n",
              count, errors, id_mismatches, max_diff,
              count ? sum_diff / count : 0.0, order_checked, order_wrong, load_s,
              count ? total_seconds * 1e3 / count : 0.0,
              total_seconds > 0 ? total_tokens / total_seconds : 0.0,
              report.resident_bytes, weights.c_str(), gate ? "true" : "false");
  std::printf("rerank_golden: %s\n", gate ? "passed" : "FAILED");
  return gate ? 0 : 1;
}

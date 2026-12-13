// Engine smoke on the device (GPU; labelled hip;gpu, never run in the CPU
// round). Opens the engine on a Qwen3-VL-8B checkpoint, runs a text-only and
// a one-image synthetic sequence, checks that the output is finite and
// deterministic, that cancellation and invalid input are reported without
// harming the engine, and optionally dumps the taps.
//
//   qwen3_vl_retrieval_engine_smoke_hip_test [--model DIR] [--case text|image|both]
//       [--taps DIR] [--tap-filter PREFIX] [--image-grid H W]
//       [--weights q8_0|bf16]
//
// The model directory comes from --model or QWEN3_VL_EMBEDDING_MODEL (the
// reranker's directory works too: the engine skips lm_head). Exit 77 without
// one. Taps are written as DIR/<case>/<name>.f32 (little-endian float32,
// row-major, the reference tool's layout) with DIR/<case>/<name>.shape
// ("rows cols").
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/engine/engine.hpp"

namespace {

using namespace qwen3_vl_retrieval;

// Qwen2 tokenizer ids: <|im_start|> user \n ... <|im_end|> \n <|im_start|>
// assistant \n, and the vision delimiters.
constexpr std::uint32_t kImStart = 151644, kImEnd = 151645, kUser = 872,
                        kAssistant = 77091, kNewline = 198,
                        kVisionStart = 151652, kVisionEnd = 151653;

struct Builder {
  Sequence s;
  std::int32_t position = 0;
  void Text(std::initializer_list<std::uint32_t> ids) {
    for (const auto id : ids) {
      s.ids.push_back(id);
      s.positions.push_back({position, position, position});
      ++position;
    }
  }
  void Image(VisionInput image) {
    const auto h = static_cast<std::int32_t>(image.grid_h / 2);
    const auto w = static_cast<std::int32_t>(image.grid_w / 2);
    for (std::int32_t y = 0; y < h; ++y)
      for (std::int32_t x = 0; x < w; ++x) {
        s.image_rows.push_back(static_cast<std::uint32_t>(s.ids.size()));
        s.ids.push_back(kImagePadId);
        s.positions.push_back({position, position + y, position + x});
      }
    position += std::max(h, w);
    s.images.push_back(std::move(image));
  }
};

VisionInput SyntheticImage(std::uint32_t grid_h, std::uint32_t grid_w) {
  VisionInput image;
  image.grid_h = grid_h;
  image.grid_w = grid_w;
  image.patches.resize(image.PatchRows() * kPatchFloats);
  for (std::size_t i = 0; i < image.patches.size(); ++i) {
    const auto u8 = static_cast<int>((i * 2654435761ULL >> 7) % 256);
    image.patches[i] = (static_cast<float>(u8) / 255.0F - 0.5F) / 0.5F;
  }
  return image;
}

Sequence TextCase() {
  Builder b;
  // "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n"
  b.Text({kImStart, kUser, kNewline, 14990, 1879, kImEnd, kNewline, kImStart,
          kAssistant, kNewline});
  return b.s;
}

Sequence ImageCase(std::uint32_t grid_h, std::uint32_t grid_w) {
  Builder b;
  b.Text({kImStart, kUser, kNewline, kVisionStart});
  b.Image(SyntheticImage(grid_h, grid_w));
  b.Text({kVisionEnd, kImEnd, kNewline, kImStart, kAssistant, kNewline});
  return b.s;
}

double Norm(const std::vector<float>& v) {
  double sum = 0;
  for (const float x : v)
    sum += static_cast<double>(x) * x;
  return std::sqrt(sum);
}

bool Finite(const std::vector<float>& v) {
  for (const float x : v)
    if (!std::isfinite(x))
      return false;
  return true;
}

Taps DumpTaps(const std::filesystem::path& dir, const std::string& label,
              const std::string& filter) {
  Taps taps;
  taps.include = [filter](std::string_view name) {
    return filter.empty() || name.starts_with(filter);
  };
  taps.write = [dir, label](std::string_view name,
                            std::span<const float> values, int rows,
                            int cols) {
    std::filesystem::create_directories(dir / label);
    const auto base = dir / label / std::string(name);
    std::ofstream data(base.string() + ".f32", std::ios::binary);
    data.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
    std::ofstream(base.string() + ".shape") << rows << " " << cols << "\n";
  };
  return taps;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, which = "both", taps_dir, filter, weights = "bf16";
  std::uint32_t grid_h = 8, grid_w = 12;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc)
      model = argv[++i];
    else if (arg == "--case" && i + 1 < argc)
      which = argv[++i];
    else if (arg == "--taps" && i + 1 < argc)
      taps_dir = argv[++i];
    else if (arg == "--weights" && i + 1 < argc) {
      weights = argv[++i];
      if (weights != "q8_0" && weights != "bf16") {
        std::fprintf(stderr, "--weights takes q8_0 or bf16\n");
        return 2;
      }
    } else if (arg == "--tap-filter" && i + 1 < argc)
      filter = argv[++i];
    else if (arg == "--image-grid" && i + 2 < argc) {
      grid_h = static_cast<std::uint32_t>(std::stoul(argv[++i]));
      grid_w = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (model.empty())
    if (const char* env = std::getenv("QWEN3_VL_EMBEDDING_MODEL"))
      model = env;
  if (model.empty()) {
    std::printf("SKIP: no model (--model or QWEN3_VL_EMBEDDING_MODEL)\n");
    return 77;
  }
  if (!taps_dir.empty())
    std::filesystem::create_directories(taps_dir);

  const auto start = std::chrono::steady_clock::now();
  std::string error;
  EngineOptions engine_options;
  engine_options.weights_q8 = weights == "q8_0";
  std::printf("weights: %s\n", weights.c_str());
  auto engine = Engine::Open(model, engine_options, &error);
  if (!engine) {
    std::fprintf(stderr, "FAIL open: %s\n", error.c_str());
    return 1;
  }
  const double load_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - start)
                            .count();
  std::printf("open: %.1f s, resident %.2f GiB, %s\n", load_s,
              static_cast<double>(engine->ResidentBytes()) / (1ULL << 30),
              engine->MemoryReport().c_str());

  int failures = 0;
  const auto run = [&](const std::string& label, const Sequence& sequence) {
    Taps taps;
    if (!taps_dir.empty())
      taps = DumpTaps(taps_dir, label, filter);
    EncodeOutput first, second;
    const auto status = engine->Encode(sequence, {}, &first,
                                       taps_dir.empty() ? nullptr : &taps,
                                       &error);
    if (status != EncodeStatus::kOk) {
      std::fprintf(stderr, "FAIL %s: %s: %s\n", label.c_str(),
                   std::string(EncodeStatusName(status)).c_str(),
                   error.c_str());
      ++failures;
      return;
    }
    const auto again = engine->Encode(sequence, {}, &second, nullptr, &error);
    const bool same = again == EncodeStatus::kOk &&
                      second.last_hidden == first.last_hidden;
    std::printf("%s: tokens %zu, vision %.1f ms, text %.1f ms, |h| %.4f, "
                "h[0..3] %.5f %.5f %.5f %.5f, repeat %s\n",
                label.c_str(), first.tokens, first.vision_ms, first.text_ms,
                Norm(first.last_hidden), first.last_hidden[0],
                first.last_hidden[1], first.last_hidden[2],
                first.last_hidden[3], same ? "identical" : "DIFFERS");
    if (first.last_hidden.size() != kHiddenSize || !Finite(first.last_hidden)) {
      std::fprintf(stderr, "FAIL %s: output not finite or wrong size\n",
                   label.c_str());
      ++failures;
    }
    if (!same) {
      std::fprintf(stderr, "FAIL %s: repeated forward differs\n",
                   label.c_str());
      ++failures;
    }
  };
  if (which == "text" || which == "both")
    run("text", TextCase());
  if (which == "image" || which == "both")
    run("image", ImageCase(grid_h, grid_w));

  // Cancellation after a few layers, then the engine must still work.
  int polls = 0;
  EncodeOutput out;
  const auto cancelled = engine->Encode(
      TextCase(), [&polls] { return ++polls > 5; }, &out, nullptr, &error);
  std::printf("cancel: %s after %d polls\n",
              std::string(EncodeStatusName(cancelled)).c_str(), polls);
  if (cancelled != EncodeStatus::kCancelled)
    ++failures;
  auto invalid = TextCase();
  invalid.positions.pop_back();
  const auto rejected = engine->Encode(invalid, {}, &out, nullptr, &error);
  std::printf("invalid: %s (%s)\n",
              std::string(EncodeStatusName(rejected)).c_str(), error.c_str());
  if (rejected != EncodeStatus::kInvalidInput)
    ++failures;
  if (engine->Encode(TextCase(), {}, &out, nullptr, &error) !=
          EncodeStatus::kOk ||
      engine->device_lost()) {
    std::fprintf(stderr, "FAIL: engine unusable after cancel/invalid: %s\n",
                 error.c_str());
    ++failures;
  }
  std::printf("after: %s\n", engine->MemoryReport().c_str());
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("engine_smoke: passed (weights %s)\n", weights.c_str());
  return 0;
}

// The HIP engine: weight residency, request serialisation, cancellation,
// device-lost detection and the host FP32 final norm. The error handling
// follows Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/hip/pipeline.cpp
// (Model::Generate, lines 880-1083), MIT.
#include <hip/hip_runtime_api.h>

#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>

#include "src/engine/engine.hpp"
#include "src/engine/forward.hpp"
#include "src/engine/memory.hpp"
#include "src/engine/runtime.hpp"
#include "src/engine/tables.hpp"
#include "src/engine/weights.hpp"

namespace qwen3_vl_retrieval {
namespace {

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

EncodeStatus Fail(std::string* error, EncodeStatus status,
                  std::string message) {
  if (error)
    *error = std::move(message);
  return status;
}

std::vector<float> HostFloats(const engine::Weight& w) {
  const std::size_t count = w.bytes / (w.bf16 ? 2 : 4);
  std::vector<float> values(count);
  if (!w.bf16) {
    std::memcpy(values.data(), w.data, w.bytes);
    return values;
  }
  const auto* bits = static_cast<const std::uint16_t*>(w.data);
  for (std::size_t i = 0; i < count; ++i)
    values[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits[i]) << 16);
  return values;
}

}  // namespace

struct Engine::Impl {
  EngineOptions options;
  // Declared before the runtime, which keeps a reference: destroyed after it.
  std::unique_ptr<engine::Weights> weights;
  std::unique_ptr<engine::Runtime> runtime;
  std::vector<float> norm_weight;
  std::mutex mutex;
  std::atomic<bool> lost{false};
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Open(const std::filesystem::path& model_dir,
                                     const EngineOptions& options,
                                     std::string* error) {
  try {
    auto impl = std::make_unique<Impl>();
    impl->options = options;
    impl->weights = std::make_unique<engine::Weights>(model_dir);
    impl->norm_weight =
        HostFloats(impl->weights->Get("model.language_model.norm.weight"));
    impl->runtime = std::make_unique<engine::Runtime>(
        *impl->weights, options.weights_q8, options.max_tokens);
    impl->runtime->SetCacheLimit(options.cache_bytes);
    // Every tensor the forward reads becomes resident now, so the first
    // request does not pay the upload and memory pressure shows at load.
    impl->runtime->UploadAll("model.language_model.");
    impl->runtime->UploadAll("model.visual.");
    impl->runtime->Trim();
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("cannot open the Qwen3-VL model in ") +
               model_dir.string() + ": " + e.what();
    return nullptr;
  }
}

EncodeStatus Engine::Encode(const Sequence& sequence,
                            const CancellationCheck& is_cancelled,
                            EncodeOutput* out, const Taps* taps,
                            std::string* error) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->lost.load(std::memory_order_acquire))
    return Fail(error, EncodeStatus::kDeviceLost,
                "the HIP context failed in an earlier request; restart the "
                "server");
  if (!out)
    return Fail(error, EncodeStatus::kInvalidInput, "no output buffer");
  const engine::SequenceLimits limits{impl_->options.max_tokens,
                                      impl_->options.max_image_patches};
  std::string reason;
  if (!engine::ValidateSequence(sequence, limits, &reason))
    return Fail(error, EncodeStatus::kInvalidInput, reason);
  if (is_cancelled && is_cancelled())
    return Fail(error, EncodeStatus::kCancelled, "request cancelled");
  auto& rt = *impl_->runtime;
  try {
    const auto vision_start = Clock::now();
    std::vector<engine::VisionFeatures> visuals;
    {
      engine::VisionTaps vision_taps(taps);
      for (const auto& image : sequence.images)
        visuals.push_back(
            engine::EncodeVision(rt, image, is_cancelled, vision_taps));
      vision_taps.Flush();
    }
    rt.Synchronize();
    out->vision_ms = Milliseconds(vision_start);
    const auto text_start = Clock::now();
    std::vector<float> last;
    {
      const auto hidden =
          engine::EncodeText(rt, sequence, visuals, is_cancelled, taps);
      visuals.clear();
      last = rt.Download(hidden.Slice(hidden.rows - 1, 1));
    }
    out->text_ms = Milliseconds(text_start);
    out->last_hidden.assign(kHiddenSize, 0.0F);
    engine::RmsNormRow(last, impl_->norm_weight, engine::kRmsEpsilon,
                       out->last_hidden);
    out->tokens = sequence.ids.size();
    if (taps && taps->Wants("text.final"))
      taps->write("text.final", out->last_hidden, 1,
                  static_cast<int>(kHiddenSize));
    return EncodeStatus::kOk;
  } catch (const engine::Cancelled&) {
    // Queued launches must finish before their buffers are reused.
    if (hipStreamSynchronize(rt.stream()) != hipSuccess) {
      impl_->lost.store(true, std::memory_order_release);
      return Fail(error, EncodeStatus::kDeviceLost,
                  "the HIP stream failed while cancelling");
    }
    return Fail(error, EncodeStatus::kCancelled, "request cancelled");
  } catch (const engine::DeviceOutOfMemory& e) {
    if (hipStreamSynchronize(rt.stream()) != hipSuccess) {
      impl_->lost.store(true, std::memory_order_release);
      return Fail(error, EncodeStatus::kDeviceLost, e.what());
    }
    try {
      rt.Trim();
    } catch (...) {
      // The request already failed; the next one reports its own error.
    }
    return Fail(error, EncodeStatus::kOutOfMemory, e.what());
  } catch (const std::exception& e) {
    // A failed HIP or hipBLAS(Lt) call leaves this process unable to run
    // later requests (they fail with "unspecified launch failure").
    const auto status = hipStreamSynchronize(rt.stream());
    const std::string_view what = e.what();
    if (status != hipSuccess || what.starts_with(engine::kHipErrorPrefix) ||
        what.starts_with(engine::kBlasErrorPrefix)) {
      impl_->lost.store(true, std::memory_order_release);
      return Fail(error, EncodeStatus::kDeviceLost, std::string(what));
    }
    return Fail(error, EncodeStatus::kFailed, std::string(what));
  } catch (...) {
    (void)hipStreamSynchronize(rt.stream());
    return Fail(error, EncodeStatus::kFailed, "unknown failure");
  }
}

std::size_t Engine::ResidentBytes() const {
  return impl_->runtime->WeightBytes();
}

bool Engine::device_lost() const {
  return impl_->lost.load(std::memory_order_acquire);
}

std::string Engine::MemoryReport() const {
  std::lock_guard lock(impl_->mutex);
  return engine::QueryDeviceMemory().Describe() +
         " weights_mib=" + std::to_string(impl_->runtime->WeightBytes() >> 20) +
         " pool_cached_mib=" +
         std::to_string(impl_->runtime->CachedBytes() >> 20) +
         " upload=" + impl_->runtime->UploadNote() +
         (impl_->options.weights_q8
              ? " weights=q8_0 quantize_s=" +
                    std::to_string(impl_->runtime->Q8QuantizeSeconds()) +
                    " q8_scratch_mib=" +
                    std::to_string(impl_->runtime->Q8ScratchBytes() >> 20)
              : std::string(" weights=bf16"));
}

}  // namespace qwen3_vl_retrieval

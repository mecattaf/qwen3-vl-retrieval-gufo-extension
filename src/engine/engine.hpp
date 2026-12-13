// The Qwen3-VL-8B forward on HIP (gfx1151): vision tower with DeepStack,
// 36 text layers, and the final RMSNorm of the last row.
//
// This header includes no HIP header: host code and CPU tests use the
// Encoder interface (and stub it); Engine::Open is defined in the HIP library.
#ifndef QWEN3_VL_RETRIEVAL_ENGINE_ENGINE_HPP_
#define QWEN3_VL_RETRIEVAL_ENGINE_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/sequence.hpp"

namespace qwen3_vl_retrieval {

/// Width of the text hidden state, and of EncodeOutput::last_hidden.
inline constexpr std::size_t kHiddenSize = 4096;

struct EngineOptions {
  /// Longest accepted sequence (rows of Sequence::ids). The frontends cut
  /// prompts at 8192 tokens (the reranker appends a 5-token suffix); this is
  /// the engine's own hard bound.
  std::size_t max_tokens{16384};
  /// Largest accepted image, in 16x16 patches (grid_h * grid_w). The
  /// checkpoints' own bound is 1800 merged tokens, 7200 patches.
  std::size_t max_image_patches{16384};
  /// Freed device temporaries kept for reuse between requests; the rest
  /// returns to HIP after each request.
  std::size_t cache_bytes{std::size_t{2} << 30};
  /// Run the 36 text layers' seven linear kinds on Q8_0 weights made at load
  /// from the BF16 safetensors (see engine::IsQ8TextLinear). The vision tower,
  /// the embedding table, the norms and the heads keep their stored precision.
  bool weights_q8{false};
};

struct EncodeOutput {
  /// The last row's hidden state after the final RMSNorm
  /// (model.language_model.norm.weight, eps 1e-6), computed in FP32 on the
  /// host from the device's BF16 row. kHiddenSize values.
  std::vector<float> last_hidden;
  /// Rows of the sequence that ran (Sequence::ids.size()).
  std::size_t tokens{0};
  /// Wall time of the vision tower (all images) and of the text layers.
  double vision_ms{0};
  double text_ms{0};
};

/// Development observer. Values are FP32 views of the BF16 tensors at the
/// named boundary, row-major `rows x cols`. Names:
///   vision.patch_embed  patch embedding, before the position embedding
///   vision.embedding    patch embedding plus interpolated position embedding
///   vision.block.N      output of vision block N (0..26)
///   vision.deep.K       DeepStack merger K (0..2, after blocks 8, 16, 24)
///   vision.output       final merger (the rows written into the text)
///   text.embedding      token embeddings with the vision rows in place
///   text.block.N        output of text layer N (0..35), before the DeepStack
///                       add of layers 0..2
///   text.block.N.post_deepstack  layers 0..2 after the DeepStack add (only
///                       with images)
///   text.final          the last row after the final RMSNorm (FP32, 1 x 4096;
///                       the reference tap holds every row)
/// Vision tensors are reported once per request with the rows of all images
/// concatenated in prompt order (as one batched vision forward lays them
/// out); they are absent for a text-only sequence. `include` filters names
/// before anything is copied off the device.
struct Taps {
  std::function<void(std::string_view name, std::span<const float> values,
                     int rows, int cols)>
      write;
  std::function<bool(std::string_view name)> include;
  [[nodiscard]] bool Wants(std::string_view name) const {
    return write && (!include || include(name));
  }
};

/// True when the caller wants the request abandoned; polled before every
/// vision block and text layer.
using CancellationCheck = std::function<bool()>;

enum class EncodeStatus {
  kOk,
  /// The sequence breaks the Sequence contract or the engine's bounds.
  kInvalidInput,
  kCancelled,
  /// A device allocation failed; the engine stays usable.
  kOutOfMemory,
  /// A HIP or hipBLAS(Lt) failure left the context unusable (now or
  /// earlier); only a new process recovers.
  kDeviceLost,
  /// Any other failure; the engine stays usable.
  kFailed,
};

[[nodiscard]] std::string_view EncodeStatusName(EncodeStatus status) noexcept;

/// One forward per call. The interface the runners depend on, so CPU tests
/// can substitute a stub.
class Encoder {
public:
  virtual ~Encoder() = default;
  /// Runs `sequence` and fills `out`. `taps` may be null. On any status
  /// other than kOk, `error` (if not null) says why and `out` is unspecified.
  virtual EncodeStatus Encode(const Sequence& sequence,
                              const CancellationCheck& is_cancelled,
                              EncodeOutput* out, const Taps* taps,
                              std::string* error) = 0;
  /// Bytes of weights resident on the device.
  [[nodiscard]] virtual std::size_t ResidentBytes() const = 0;
  /// True once a failure left the HIP context unusable.
  [[nodiscard]] virtual bool device_lost() const = 0;
};

/// The HIP engine. Calls to Encode are serialised inside.
class Engine final : public Encoder {
public:
  /// Validates `model_dir`/config.json against the pinned Qwen3-VL-8B
  /// architecture, maps the safetensors shards listed by
  /// model.safetensors.index.json (or model.safetensors), and uploads every
  /// `model.visual.*` and `model.language_model.*` tensor to the device.
  /// `lm_head.weight` (reranker) is never uploaded. Null on failure, with
  /// `error` set.
  static std::unique_ptr<Engine> Open(const std::filesystem::path& model_dir,
                                      const EngineOptions& options,
                                      std::string* error);
  ~Engine() override;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  EncodeStatus Encode(const Sequence& sequence,
                      const CancellationCheck& is_cancelled, EncodeOutput* out,
                      const Taps* taps, std::string* error) override;
  [[nodiscard]] std::size_t ResidentBytes() const override;
  [[nodiscard]] bool device_lost() const override;
  /// Device and host memory as HIP reports it now (for logs).
  [[nodiscard]] std::string MemoryReport() const;

private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwen3_vl_retrieval

#endif  // QWEN3_VL_RETRIEVAL_ENGINE_ENGINE_HPP_

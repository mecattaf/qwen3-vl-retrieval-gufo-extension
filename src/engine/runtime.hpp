// Ported from Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/hip/runtime.hpp,
// MIT. Kept: the BF16 matrix runtime the Qwen3-VL text encoder and vision
// tower use (pool, weight upload, GEMM, norms, rotary, attention, gather and
// scatter). Removed: DiT modulation, segmented attention, VAE convolution and
// shortcuts, LoRA/DoRA merging, sampling (Euler, guidance, noise), latent
// scaling, component eviction.
#ifndef QWEN3_VL_RETRIEVAL_ENGINE_RUNTIME_HPP_
#define QWEN3_VL_RETRIEVAL_ENGINE_RUNTIME_HPP_

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/engine/blas.hpp"
#include "src/engine/weights.hpp"

namespace qwen3_vl_retrieval::engine {

/// A device allocation failed (hipErrorOutOfMemory). The context stays
/// usable; every other HIP failure is treated as a lost device.
class DeviceOutOfMemory : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Prefix of every exception message from a failed HIP or hipBLAS(Lt) call.
inline constexpr std::string_view kHipErrorPrefix = "qwen3_vl_retrieval HIP";
inline constexpr std::string_view kBlasErrorPrefix =
    "qwen3_vl_retrieval hipBLAS";

void Check(hipError_t status);

// Model-private operators; callers supply validated dimensions and buffers.
bool DenseShape(int channels, int inner);
// Columns must be a multiple of 16.
void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream);
bool DenseBf16(const std::uint16_t* weights, const std::uint16_t* input,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream);
void ReorderHeads(const std::uint16_t* input, std::uint16_t* output, int rows,
                  int heads, int kv_heads, int dim, bool inverse,
                  hipStream_t stream);
void FusedAttention128(const std::uint16_t* queries, const std::uint16_t* keys,
                       const std::uint16_t* values, std::uint16_t* output,
                       int heads, int rows, int count, int query_start,
                       hipStream_t stream, int query_count = 128,
                       const int* limits = nullptr);

struct Matrix {
  std::shared_ptr<void> owner;
  std::uint16_t* data{nullptr};
  int rows{0};
  int cols{0};
  bool packed{false};
  /// Q8_0 blocks (34 bytes per 32 values of a row), not BF16 values. `rows`
  /// and `cols` stay the logical matrix shape; only Runtime::Matmul reads it.
  bool q8{false};
  std::size_t size() const { return static_cast<std::size_t>(rows) * cols; }
  Matrix Slice(int start, int count) const;
  Matrix Reshape(int r, int c) const;
};

enum class Norm { kLayer, kRms };
enum class Activation { kSilu, kGeluTanh, kGelu, kIdentity };
void NormalizeRows(const std::uint16_t* input, std::uint16_t* output,
                   const std::uint16_t* weight, const std::uint16_t* bias,
                   int rows, int cols, Norm kind, float epsilon,
                   hipStream_t stream);

/// LayerNorm/RMSNorm of float rows (the vision tower's FP32 residual
/// stream); the output is BF16 like NormalizeRows.
void NormalizeFloatRows(const float* input, std::uint16_t* output,
                        const std::uint16_t* weight, const std::uint16_t* bias,
                        int rows, int cols, Norm kind, float epsilon,
                        hipStream_t stream);

class Runtime {
public:
  /// With `weights_q8`, the text-trunk linears (IsQ8TextLinear) become Q8_0 at
  /// load, and the Q8 matmul scratch for sequences of up to `max_rows` rows
  /// is allocated here, so memory pressure shows at load.
  explicit Runtime(const Weights& weights, bool weights_q8 = false,
                   std::size_t max_rows = 0);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  Matrix New(int rows, int cols);
  Matrix Upload(std::span<const float> values, int rows, int cols);
  /// FP32 rotary tables; logical storage uses two BF16-sized slots per float.
  Matrix UploadFloat(std::span<const float> values, int rows, int cols);
  Matrix Weight(std::string_view name);
  /// Upload every weight under `prefix` that is not resident: through the
  /// bounded file-streaming path when the files can be streamed, else
  /// through the mapping, tensor by tensor.
  void UploadAll(std::string_view prefix);
  Matrix Linear(const Matrix& x, const std::string& name);
  Matrix Normalize(const Matrix& x, Norm kind, const std::string& weight = {},
                   float epsilon = 1e-6F);
  Matrix Activate(const Matrix& x, Activation activation);
  Matrix SwiGlu(const Matrix& gate, const Matrix& up);
  Matrix Add(const Matrix& a, const Matrix& b);
  /// FP32 matrices use UploadFloat's storage: `cols` counts BF16-sized slots,
  /// two per float, so a logical rows x c float matrix has cols == 2c.
  /// ToFloat widens BF16 to that storage; AddFloat returns residual + delta
  /// (delta BF16 rows x c) in FP32 without rounding; NormalizeFloat reads the
  /// float rows and writes BF16 rows x c; DownloadFloat copies the floats.
  Matrix ToFloat(const Matrix& x);
  Matrix AddFloat(const Matrix& residual, const Matrix& delta);
  Matrix NormalizeFloat(const Matrix& x, Norm kind,
                        const std::string& weight = {}, float epsilon = 1e-6F);
  std::vector<float> DownloadFloat(const Matrix& matrix);
  /// mode 0: adjacent pairs; mode 1: rotate-half in FP32 (vision); mode 2:
  /// rotate-half with BF16 cos/sin and BF16 products (text, as PyTorch BF16).
  Matrix Rope(const Matrix& x, int heads, int dim, const Matrix& frequencies,
              int mode);
  /// key_limits[i]: keys [0, limit) visible to query i (empty: all).
  Matrix Attention(const Matrix& q, const Matrix& k, const Matrix& v, int heads,
                   int kv_heads, int dim,
                   const std::vector<int>& key_limits = {});
  Matrix Concat(std::span<const Matrix> matrices);
  std::size_t CachedBytes() const;
  Matrix Columns(const Matrix& x, int start, int count);
  Matrix Embed(const Matrix& weights, std::span<const std::uint32_t> ids);
  Matrix ReplaceRows(const Matrix& x, const Matrix& values,
                     std::span<const int> positions, bool add);
  /// Adds the bilinearly interpolated 48x48 position table to a patch
  /// embedding laid out as VisionInput rows (2x2 merge-block-major).
  Matrix VisionPosition(const Matrix& x, int height, int width);
  std::vector<float> Download(const Matrix& matrix);
  void Synchronize();
  /// Return cached pool blocks to HIP. Freed tensors otherwise stay cached
  /// (up to the cache limit).
  void Trim();
  /// Upper bound of freed blocks kept for reuse.
  void SetCacheLimit(std::size_t bytes);
  std::size_t WeightBytes() const { return weight_bytes_; }
  /// Seconds spent quantizing text linears to Q8_0 (0 when not in Q8 mode).
  double Q8QuantizeSeconds() const { return q8_seconds_; }
  /// Device bytes of the Q8 matmul scratch and Dense workspace (0 otherwise).
  std::size_t Q8ScratchBytes() const { return q8_scratch_bytes_; }
  /// How the weights reached the device: "streamed" (bounded file reads),
  /// or "mapped" with the reason streaming was not used.
  const std::string& UploadNote() const { return upload_note_; }
  hipStream_t stream() const { return stream_; }

private:
  struct Pool;
  std::shared_ptr<Pool> pool_;
  const Weights& weights_;
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  Gemm gemm_;
  std::map<std::string, Matrix, std::less<>> device_weights_;
  std::vector<std::string_view> prefetched_groups_;
  Matrix packed_source_, packed_input_;
  std::size_t weight_bytes_{0};
  std::string upload_note_{"streamed"};
  // Q8_0 text linears. Rows run through Matmul in chunks of at most
  // q8_chunk_ so the FP32 scratch and the Dense workspace stay bounded.
  bool weights_q8_{false};
  int q8_chunk_{0};
  double q8_seconds_{0};
  std::size_t q8_scratch_bytes_{0};
  Matrix q8_x_, q8_y_, q8_split_, q8_row_max_, q8_partial_, q8_tickets_;
  // Pinned buffers for weight uploads; see Runtime::UploadMapped.
  std::array<void*, 2> staging_{};
  std::array<hipEvent_t, 2> staging_done_{};
  /// Device buffers for one weight: `m` in BF16, plus `raw` for F32 sources.
  struct StagedWeight {
    Matrix m, raw;
  };
  Matrix Raw(std::size_t bytes);
  Matrix PackedInput(const Matrix& x);
  void UploadMapped(void* device, const void* host, std::size_t bytes);
  StagedWeight Stage(const engine::Weight& w);
  bool UploadGroup(std::string_view prefix);
  Matrix UploadQ8(std::string_view name, const engine::Weight& w);
  void MatmulQ8(const Matrix& x, const Matrix& w, Matrix& output);
  Matrix Store(std::string_view name, const engine::Weight& w,
               StagedWeight target);
  void Matmul(const Matrix& x, const Matrix& w, Matrix& output,
              const Matrix* bias = nullptr, bool convolution = false);
};

}  // namespace qwen3_vl_retrieval::engine
#endif  // QWEN3_VL_RETRIEVAL_ENGINE_RUNTIME_HPP_

// Ported from Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/hip/kernels.hip,
// MIT. Kept verbatim: the reductions, conversions, bias epilogue, rotary,
// head layouts, softmax, column copy, embedding gather, row scatter and the
// vision position interpolation kernels; the buffer pool, pinned and
// streamed weight upload, GEMM dispatch and the runtime operators the
// Qwen3-VL text encoder and vision tower use. Changed: the norm kernels keep
// only LayerNorm and RMSNorm (no SiLU epilogue, zero-centred or VAE norms),
// the element-wise kernel keeps SiLU, GELU (tanh and erf), SwiGLU and the
// residual add, weights load under `model.visual.` and
// `model.language_model.`, and a failed allocation throws DeviceOutOfMemory.
// Removed: DiT modulation, RMS+rotary fusion, segmented attention, im2col
// convolution and VAE shortcuts, latent scaling, LoRA/DoRA merging and the
// sampling operators.
#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include "src/engine/bf16.hpp"
#include "src/engine/runtime.hpp"
#include "src/engine/tables.hpp"
#include "src/q8/ops.hpp"
#include "src/q8/q8_quantize.hpp"

namespace qwen3_vl_retrieval::engine {
namespace {

using B = hip_bfloat16;

__device__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}

template<bool Maximum>
__device__ float Reduce(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  if (tid < 128)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 128])
                          : shared[tid] + shared[tid + 128];
  __syncthreads();
  if (tid < 64)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 64])
                          : shared[tid] + shared[tid + 64];
  __syncthreads();
  value = tid < 32 ? (Maximum ? fmaxf(shared[tid], shared[tid + 32])
                              : shared[tid] + shared[tid + 32])
                   : 0;
  // Finish exactly the same descending tree within the first 32 lanes.
#pragma unroll
  for (int stride = 16; stride; stride /= 2) {
    const float peer = __shfl_down(value, stride, 32);
    if (tid < stride)
      value = Maximum ? fmaxf(value, peer) : value + peer;
  }
  if (tid == 0)
    shared[0] = value;
  __syncthreads();
  return shared[0];
}

__device__ float Sum(float value, float* shared) {
  return Reduce<false>(value, shared);
}

__global__ void FloatToBf16(const float* x, B* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = Bf16(x[i]);
}

__global__ void Bf16ToFloat(const B* x, float* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = float(x[i]);
}

template<bool Convolution>
__global__ void Bias(const float* x, const B* bias, B* y, int cols,
                     std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    // PyTorch/MIOpen adds convolution bias after rounding the BF16 product.
    // Linear/addmm instead includes bias before the output conversion.
    const float product = Convolution ? Round(x[i]) : x[i];
    y[i] = Bf16(product + float(bias[i % cols]));
  }
}

// T is the input type: BF16 activations, or float for the vision tower's FP32
// residual stream (the output is BF16 either way).
template<typename T>
__global__ void NormKernel(const T* x, B* y, const B* w, const B* bias,
                           int cols, int kind, float eps) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float mean = 0;
  if (kind == static_cast<int>(Norm::kLayer)) {
    float value = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
      value += float(x[offset + c]);
    mean = Sum(value, scratch) / cols;
    __syncthreads();
  }
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(x[offset + c]) - mean;
    square += v * v;
  }
  float sum = Sum(square, scratch);
  const float inv = rsqrtf(sum / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = (float(x[offset + c]) - mean) * inv;
    if (kind == static_cast<int>(Norm::kRms)) {
      v = Round(v);
      if (w)
        v *= float(w[c]);
    } else {
      if (w)
        v *= float(w[c]);
      if (bias)
        v += float(bias[c]);
    }
    y[offset + c] = Bf16(v);
  }
}

// One wave owns each short row. Fold the eight original 32-lane
// partials in the same 256-thread reduction order before the wave reduction.
__device__ float WaveTree(float* p) {
#pragma unroll
  for (int j = 0; j < 4; j++)
    p[j] += p[j + 4];
#pragma unroll
  for (int j = 0; j < 2; j++)
    p[j] += p[j + 2];
  float sum = p[0] + p[1];
#pragma unroll
  for (int d = 16; d; d /= 2) {
    float v = __shfl_down(sum, d, 32);
    if (int(threadIdx.x % 32) < d)
      sum += v;
  }
  return __shfl(sum, 0, 32);
}
template<typename T>
__global__ void WaveNorm(const T* x, B* y, const B* w, const B* bias, int rows,
                         int cols, int kind, float eps) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows)
    return;
  size_t offset = size_t(row) * cols;
  float mean = 0;
  if (kind == static_cast<int>(Norm::kLayer)) {
    float partial[8]{};
#pragma unroll
    for (int j = 0; j < 8; j++)
      for (int c = lane + j * 32; c < cols; c += 256)
        partial[j] += float(x[offset + c]);
    mean = WaveTree(partial) / cols;
  }
  float partial[8]{};
#pragma unroll
  for (int j = 0; j < 8; j++)
    for (int c = lane + j * 32; c < cols; c += 256) {
      float v = float(x[offset + c]) - mean;
      partial[j] += v * v;
    }
  float sum = WaveTree(partial);
  float inv = rsqrtf(sum / cols + eps);
  for (int c = lane; c < cols; c += 32) {
    float v = (float(x[offset + c]) - mean) * inv;
    if (kind == static_cast<int>(Norm::kRms)) {
      v = Round(v);
      if (w)
        v *= float(w[c]);
    } else {
      if (w)
        v *= float(w[c]);
      if (bias)
        v += float(bias[c]);
    }
    y[offset + c] = Bf16(v);
  }
}

__global__ void Elementwise(const B* x, const B* other, B* y, std::size_t n,
                            int op) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float a = float(x[i]);
  float value = a;
  if (op == 0)
    value = float(SiluBf16(x[i]));
  if (op == 1)
    value = 0.5F * a *
            (1.0F + tanhf(0.7978845608028654F * (a + 0.044715F * a * a * a)));
  if (op == 2)
    value = 0.5F * a * (1.0F + erff(a * 0.7071067811865475F));
  if (op == 4)
    value = float(SiluBf16(x[i])) * float(other[i]);
  if (op == 5)
    value = a + float(other[i]);
  y[i] = Bf16(value);
}

// Vision residual stream in FP32: y = x + delta, with no rounding of the sum.
__global__ void AddFloat(const float* x, const B* delta, float* y,
                         std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = x[i] + float(delta[i]);
}

__global__ void Rotary(const B* x, B* y, const float* frequencies, int rows,
                       int heads, int dim, int mode) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * heads * dim / 2)
    return;
  const int half = dim / 2;
  const int pair = i % half;
  const int row = i / (half * heads);
  const auto base = (i / half) * dim;
  const auto left = base + (mode == 0 ? pair * 2 : pair);
  const auto right = mode == 0 ? left + 1 : left + half;
  float c = frequencies[(static_cast<std::size_t>(row) * half + pair) * 2];
  float s = frequencies[(static_cast<std::size_t>(row) * half + pair) * 2 + 1];
  const float a = float(x[left]), b = float(x[right]);
  if (mode == 2) {
    c = Round(c);
    s = Round(s);
    y[left] = Bf16(Round(a * c) - Round(b * s));
    y[right] = Bf16(Round(b * c) + Round(a * s));
  } else {
    y[left] = Bf16(a * c - b * s);
    y[right] = Bf16(b * c + a * s);
  }
}

__global__ void HeadLayout(const B* x, B* y, int rows, int heads, int kv_heads,
                           int dim, bool inverse) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * heads * dim)
    return;
  const int d = i % dim, row = (i / dim) % rows, head = i / (dim * rows);
  if (inverse)
    y[(static_cast<std::size_t>(row) * heads + head) * dim + d] = x[i];
  else
    y[i] = x[(static_cast<std::size_t>(row) * kv_heads +
              head / (heads / kv_heads)) *
                 dim +
             d];
}

template<bool Inverse>
__global__ void HeadLayout128(const B* x, B* y, int rows, int heads,
                              int kv_heads) {
  __shared__ __align__(16) B tile[8 * 8 * 128];
  const int row_start = blockIdx.y * 8, head_start = blockIdx.x * 8;
#pragma unroll
  for (int i = threadIdx.x * 8; i < 8 * 8 * 128; i += 256 * 8) {
    const int major = i / (8 * 128), minor = i / 128 % 8, d = i % 128;
    const int row = row_start + (Inverse ? minor : major);
    const int head = head_start + (Inverse ? major : minor);
    uint4 value{};
    if (row < rows && head < heads) {
      const auto index =
          Inverse ? (static_cast<std::size_t>(head) * rows + row) * 128 + d
                  : (static_cast<std::size_t>(row) * kv_heads +
                     head / (heads / kv_heads)) *
                            128 +
                        d;
      value = *reinterpret_cast<const uint4*>(x + index);
    }
    *reinterpret_cast<uint4*>(tile + i) = value;
  }
  __syncthreads();
#pragma unroll
  for (int i = threadIdx.x * 8; i < 8 * 8 * 128; i += 256 * 8) {
    const int major = i / (8 * 128), minor = i / 128 % 8, d = i % 128;
    const int row = row_start + (Inverse ? major : minor);
    const int head = head_start + (Inverse ? minor : major);
    if (row < rows && head < heads) {
      const auto value =
          *reinterpret_cast<const uint4*>(tile + (minor * 8 + major) * 128 + d);
      const auto index =
          Inverse ? (static_cast<std::size_t>(row) * heads + head) * 128 + d
                  : (static_cast<std::size_t>(head) * rows + row) * 128 + d;
      *reinterpret_cast<uint4*>(y + index) = value;
    }
  }
}

__global__ void Softmax(const float* scores, float* probabilities, int kv_rows,
                        int query_count, int query_start, const int* limits,
                        float scale) {
  __shared__ float scratch[256];
  const auto row = blockIdx.x;
  const auto offset = static_cast<std::size_t>(row) * kv_rows;
  const int limit = limits ? limits[query_start + row % query_count] : kv_rows;
  float maximum = -INFINITY;
  for (int i = threadIdx.x; i < limit; i += blockDim.x)
    maximum = fmaxf(maximum, scores[offset + i] * scale);
  maximum = Reduce<true>(maximum, scratch);
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i < limit; i += blockDim.x)
    sum += expf(scores[offset + i] * scale - maximum);
  sum = Sum(sum, scratch);
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    probabilities[offset + i] =
        i < limit ? expf(scores[offset + i] * scale - maximum) / sum : 0.0F;
}

// Reuse each scaled score and exponential for ordinary image contexts. Keep
// the same per-thread additions and 256-thread reduction as the long-row path.
template<int Capacity>
__global__ void SoftmaxCached(const float* scores, float* probabilities,
                              int kv_rows, int query_count, int query_start,
                              const int* limits, float scale) {
  __shared__ float scratch[256];
  float values[Capacity];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * kv_rows;
  const int limit =
      limits ? limits[query_start + blockIdx.x % query_count] : kv_rows;
  float maximum = -INFINITY;
#pragma unroll
  for (int j = 0; j < Capacity; ++j) {
    const int index = threadIdx.x + j * 256;
    values[j] = index < limit ? scores[offset + index] * scale : -INFINITY;
    maximum = fmaxf(maximum, values[j]);
  }
  maximum = Reduce<true>(maximum, scratch);
  __syncthreads();
  float sum = 0;
#pragma unroll
  for (int j = 0; j < Capacity; ++j) {
    const int index = threadIdx.x + j * 256;
    values[j] = index < limit ? expf(values[j] - maximum) : 0.0F;
    if (index < limit)
      sum += values[j];
  }
  sum = Sum(sum, scratch);
#pragma unroll
  for (int j = 0; j < Capacity; ++j) {
    const int index = threadIdx.x + j * 256;
    if (index < kv_rows)
      probabilities[offset + index] = index < limit ? values[j] / sum : 0.0F;
  }
}

__global__ void CopyColumns(const B* x, B* y, int rows, int in_cols, int start,
                            int out_cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(rows) * out_cols)
    y[i] = x[(i / out_cols) * in_cols + start + i % out_cols];
}

__global__ void Embedding(const B* w, B* y, const std::uint32_t* ids, int rows,
                          int cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(rows) * cols)
    y[i] = w[static_cast<std::size_t>(ids[i / cols]) * cols + i % cols];
}

__global__ void Scatter(const B* values, B* y, const int* positions, int count,
                        int cols, bool add) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(count) * cols)
    return;
  const auto dst =
      static_cast<std::size_t>(positions[i / cols]) * cols + i % cols;
  y[dst] = add ? Bf16(float(y[dst]) + float(values[i])) : values[i];
}

__global__ void Position(const B* x, const B* table, B* y, int height,
                         int width) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(height) * width * 1152)
    return;
  const int token = i / 1152, c = i % 1152;
  const int py = (token / 4 / (width / 2)) * 2 + (token / 2) % 2;
  const int px = ((token / 4) % (width / 2)) * 2 + token % 2;
  const float fy = static_cast<float>(py) * 47.0F / (height - 1);
  const float fx = static_cast<float>(px) * 47.0F / (width - 1);
  const int y0 = static_cast<int>(fy), x0 = static_cast<int>(fx);
  const int y1 = min(y0 + 1, 47), x1 = min(x0 + 1, 47);
  const float dy = fy - y0, dx = fx - x0;
  // Transformers 5.17 interpolates the BF16 position table with FP32
  // coefficients and accumulates in FP32 before one final BF16 conversion.
  const float p0 =
      float(table[(y0 * 48 + x0) * 1152 + c]) * ((1 - dy) * (1 - dx));
  const float p1 = float(table[(y0 * 48 + x1) * 1152 + c]) * ((1 - dy) * dx);
  const float p2 = float(table[(y1 * 48 + x0) * 1152 + c]) * (dy * (1 - dx));
  const float p3 = float(table[(y1 * 48 + x1) * 1152 + c]) * (dy * dx);
  y[i] = Bf16(float(x[i]) + Round(p0 + p1 + p2 + p3));
}

void BlasCheck(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("qwen3_vl_retrieval hipBLAS failed: " +
                             std::to_string(status));
}

unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + 255) / 256);
}
B* Ptr(const Matrix& m) {
  return reinterpret_cast<B*>(m.data);
}

}  // namespace

namespace {
template<typename T>
void NormalizeRowsOf(const T* x, std::uint16_t* output,
                     const std::uint16_t* weight, const std::uint16_t* bias,
                     int rows, int cols, Norm kind, float epsilon,
                     hipStream_t stream) {
  auto* y = reinterpret_cast<B*>(output);
  const auto* w = reinterpret_cast<const B*>(weight);
  const auto* b = reinterpret_cast<const B*>(bias);
  if (cols <= 1152)
    WaveNorm<<<(rows + 7) / 8, 256, 0, stream>>>(
        x, y, w, b, rows, cols, static_cast<int>(kind), epsilon);
  else
    NormKernel<<<rows, 256, 0, stream>>>(x, y, w, b, cols,
                                         static_cast<int>(kind), epsilon);
}
}  // namespace

void NormalizeRows(const std::uint16_t* input, std::uint16_t* output,
                   const std::uint16_t* weight, const std::uint16_t* bias,
                   int rows, int cols, Norm kind, float epsilon,
                   hipStream_t stream) {
  NormalizeRowsOf(reinterpret_cast<const B*>(input), output, weight, bias,
                  rows, cols, kind, epsilon, stream);
}

void NormalizeFloatRows(const float* input, std::uint16_t* output,
                        const std::uint16_t* weight, const std::uint16_t* bias,
                        int rows, int cols, Norm kind, float epsilon,
                        hipStream_t stream) {
  NormalizeRowsOf(input, output, weight, bias, rows, cols, kind, epsilon,
                  stream);
}

void ReorderHeads(const std::uint16_t* input, std::uint16_t* output, int rows,
                  int heads, int kv_heads, int dim, bool inverse,
                  hipStream_t stream) {
  const auto* x = reinterpret_cast<const B*>(input);
  auto* y = reinterpret_cast<B*>(output);
  if (dim == 128 && rows >= 128) {
    const dim3 grid((heads + 7) / 8, (rows + 7) / 8);
    if (inverse)
      HeadLayout128<true>
          <<<grid, 256, 0, stream>>>(x, y, rows, heads, kv_heads);
    else
      HeadLayout128<false>
          <<<grid, 256, 0, stream>>>(x, y, rows, heads, kv_heads);
  } else {
    HeadLayout<<<Blocks(static_cast<std::size_t>(rows) * heads * dim), 256, 0,
                 stream>>>(x, y, rows, heads, kv_heads, dim, inverse);
  }
}

void Check(hipError_t status) {
  if (status == hipSuccess)
    return;
  if (status == hipErrorOutOfMemory) {
    // Not sticky: clear it so the next launch check does not report it again.
    (void)hipGetLastError();
    throw DeviceOutOfMemory(std::string(kHipErrorPrefix) +
                            ": out of device memory");
  }
  throw std::runtime_error(std::string(kHipErrorPrefix) + ": " +
                           hipGetErrorString(status));
}

Matrix Matrix::Slice(int start, int count) const {
  if (packed || q8 || start < 0 || count < 0 || start > rows - count)
    throw std::logic_error("invalid qwen3_vl_retrieval tensor slice");
  return {owner, data + static_cast<std::size_t>(start) * cols, count, cols};
}

Matrix Matrix::Reshape(int r, int c) const {
  if (packed || q8 || r <= 0 || c <= 0 || static_cast<std::size_t>(r) * c != size())
    throw std::logic_error("invalid qwen3_vl_retrieval tensor reshape");
  return {owner, data, r, c};
}

struct Runtime::Pool {
  std::size_t max_cached_bytes = 8ULL << 30;
  std::multimap<std::size_t, void*> free;
  std::size_t cached_bytes{0};
  ~Pool() { Clear(); }
  void Clear() noexcept {
    for (auto [size, p] : free) {
      (void)size;
      (void)hipFree(p);
    }
    free.clear();
    cached_bytes = 0;
  }
  void Release(void* p, std::size_t bytes) noexcept {
    if (cached_bytes <= max_cached_bytes &&
        bytes <= max_cached_bytes - cached_bytes) {
      try {
        free.emplace(bytes, p);
        cached_bytes += bytes;
        return;
      } catch (...) {
        // Returning a tensor during exception unwinding must not throw.
      }
    }
    (void)hipFree(p);
  }
  std::shared_ptr<void> Allocate(std::size_t bytes,
                                 const std::shared_ptr<Pool>& self) {
    void* p = nullptr;
    auto it = free.lower_bound(bytes);
    if (it != free.end() && it->first <= bytes * 2) {
      bytes = it->first;
      p = it->second;
      cached_bytes -= bytes;
      free.erase(it);
    } else {
      auto status = hipMalloc(&p, bytes);
      if (status == hipErrorOutOfMemory && !free.empty()) {
        Clear();
        (void)hipGetLastError();
        status = hipMalloc(&p, bytes);
      }
      Check(status);
    }
    return std::shared_ptr<void>(p, [self, bytes](void* value) noexcept {
      self->Release(value, bytes);
    });
  }
};

Runtime::Runtime(const Weights& weights, bool weights_q8, std::size_t max_rows)
    : pool_(std::make_shared<Pool>()), weights_(weights),
      weights_q8_(weights_q8) {
  Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  try {
    BlasCheck(hipblasCreate(&blas_));
    BlasCheck(hipblasSetStream(blas_, stream_));
    if (weights_q8_) {
      // One Dense call serves at most q8_chunk_ rows; longer inputs run in
      // chunks (rows are independent). Everything is allocated now.
      namespace q8 = qwen3_vl_retrieval_q8;
      constexpr std::size_t kChunk = 4096;
      q8_chunk_ = static_cast<int>(std::clamp<std::size_t>(max_rows, 1, kChunk));
      const std::size_t rows = static_cast<std::size_t>(q8_chunk_);
      q8_x_ = Raw(rows * kTextFfn * 4);
      q8_y_ = Raw(rows * kTextFfn * 4);
      q8_split_ = Raw(q8::gpu::DenseWorkspaceBytes(rows, kTextFfn));
      q8_row_max_ = Raw(rows * sizeof(unsigned));
      q8_partial_ = Raw(q8::gpu::SplitPartialBytes());
      q8_tickets_ = Raw(q8::gpu::kMaxSplitUnits * sizeof(unsigned));
      Check(hipMemsetAsync(q8_tickets_.data, 0,
                           q8::gpu::kMaxSplitUnits * sizeof(unsigned),
                           stream_));
      Check(hipStreamSynchronize(stream_));
      q8_scratch_bytes_ = rows * kTextFfn * 8 +
                          q8::gpu::DenseWorkspaceBytes(rows, kTextFfn) +
                          rows * sizeof(unsigned) +
                          q8::gpu::SplitPartialBytes() +
                          q8::gpu::kMaxSplitUnits * sizeof(unsigned);
    }
  } catch (...) {
    if (blas_)
      (void)hipblasDestroy(blas_);
    (void)hipStreamDestroy(stream_);
    throw;
  }
}

Runtime::~Runtime() {
  (void)hipStreamSynchronize(stream_);
  for (std::size_t i = 0; i < staging_.size(); ++i) {
    if (staging_[i])
      (void)hipHostFree(staging_[i]);
    if (staging_done_[i])
      (void)hipEventDestroy(staging_done_[i]);
  }
  device_weights_.clear();
  q8_x_ = q8_y_ = q8_split_ = q8_row_max_ = q8_partial_ = q8_tickets_ = {};
  packed_source_ = {};
  packed_input_ = {};
  pool_.reset();
  if (blas_)
    (void)hipblasDestroy(blas_);
  if (stream_)
    (void)hipStreamDestroy(stream_);
}

// Copy mapped weights through runtime-owned pinned buffers. A direct
// hipMemcpyAsync from the file mapping lets HIP pin the mapped page-cache
// pages for the transfer; when the host reclaims them, every invalidation
// evicts this process's GPU queues, and a 64 GB host stalls indefinitely.
void Runtime::UploadMapped(void* device, const void* host, std::size_t bytes) {
  constexpr std::size_t kStagingBytes = 64ULL << 20;
  for (std::size_t i = 0; i < staging_.size(); ++i) {
    if (!staging_[i])
      Check(hipHostMalloc(&staging_[i], kStagingBytes, hipHostMallocDefault));
    if (!staging_done_[i])
      Check(hipEventCreateWithFlags(&staging_done_[i], hipEventDisableTiming));
  }
  auto* target = static_cast<std::byte*>(device);
  const auto* source = static_cast<const std::byte*>(host);
  for (std::size_t offset = 0, slot = 0; offset < bytes;
       offset += kStagingBytes, slot ^= 1U) {
    const auto chunk = std::min(kStagingBytes, bytes - offset);
    // The buffer is reused only after its previous copy has completed.
    Check(hipEventSynchronize(staging_done_[slot]));
    std::memcpy(staging_[slot], source + offset, chunk);
    Check(hipMemcpyAsync(target + offset, staging_[slot], chunk,
                         hipMemcpyHostToDevice, stream_));
    Check(hipEventRecord(staging_done_[slot], stream_));
  }
}

Matrix Runtime::Raw(std::size_t bytes) {
  if (!bytes || bytes > (32ULL << 30))
    throw std::length_error("qwen3_vl_retrieval tensor exceeds memory limit");
  auto owner = pool_->Allocate(bytes, pool_);
  return {owner, static_cast<std::uint16_t*>(owner.get()), 1, 1};
}

Matrix Runtime::New(int rows, int cols) {
  if (rows <= 0 || cols <= 0)
    throw std::logic_error("empty qwen3_vl_retrieval tensor");
  auto m = Raw(static_cast<std::size_t>(rows) * cols * 2);
  m.rows = rows;
  m.cols = cols;
  return m;
}

Matrix Runtime::Upload(std::span<const float> values, int rows, int cols) {
  if (values.size() != static_cast<std::size_t>(rows) * cols)
    throw std::logic_error("qwen3_vl_retrieval upload size mismatch");
  Matrix result = New(rows, cols);
  std::vector<std::uint16_t> packed(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    auto bits = std::bit_cast<std::uint32_t>(values[i]);
    packed[i] = static_cast<std::uint16_t>(
        (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
  }
  Check(hipMemcpyAsync(result.data, packed.data(), packed.size() * 2,
                       hipMemcpyHostToDevice, stream_));
  Synchronize();
  return result;
}

Matrix Runtime::UploadFloat(std::span<const float> values, int rows, int cols) {
  if (values.size() != static_cast<std::size_t>(rows) * cols)
    throw std::logic_error("FP32 upload size mismatch");
  auto out = New(rows, cols * 2);
  Check(hipMemcpyAsync(out.data, values.data(), values.size() * 4,
                       hipMemcpyHostToDevice, stream_));
  Synchronize();
  return out;
}

namespace {
// The engine's two weight groups; every tensor it reads is under one.
constexpr std::string_view kGroups[] = {"model.language_model.",
                                        "model.visual."};
}  // namespace

Matrix Runtime::Weight(std::string_view name) {
  if (auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  // Load complete components at once.
  for (const std::string_view prefix : kGroups) {
    if (name.starts_with(prefix) &&
        std::ranges::find(prefetched_groups_, prefix) ==
            prefetched_groups_.end()) {
      UploadAll(prefix);
      break;
    }
  }
  if (auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  const auto& w = weights_.Get(name);
  if (weights_q8_ && IsQ8TextLinear(name))
    return UploadQ8(name, w);
  auto target = Stage(w);
  UploadMapped(target.raw.data ? target.raw.data : target.m.data, w.data,
               w.bytes);
  return Store(name, w, std::move(target));
}

void Runtime::UploadAll(std::string_view prefix) {
  if (std::ranges::find(prefetched_groups_, prefix) != prefetched_groups_.end())
    return;
  // Stream from the files; if they cannot be streamed (or a read fails, e.g.
  // on a network file system), fault the rest of the component in parallel
  // instead of serial faults during each HIP upload, then copy it through
  // the mapping. Tensors already resident stay.
  bool streamed = false;
  try {
    streamed = UploadGroup(prefix);
    if (!streamed)
      upload_note_ = "mapped (streaming unavailable)";
  } catch (const DeviceOutOfMemory&) {
    throw;
  } catch (const std::exception& e) {
    Synchronize();
    upload_note_ = std::string("mapped after a streaming failure: ") + e.what();
  }
  if (!streamed) {
    weights_.Prefetch(prefix);
    for (const auto& [name, w] : weights_.Group(prefix)) {
      if (device_weights_.contains(name) ||
          (weights_q8_ && IsQ8TextLinear(name)))
        continue;
      auto target = Stage(*w);
      UploadMapped(target.raw.data ? target.raw.data : target.m.data, w->data,
                   w->bytes);
      Store(name, *w, std::move(target));
    }
  }
  if (weights_q8_) {
    // The text linears never go through the file-streaming path: they are
    // read from the mapping, quantized and uploaded one tensor at a time.
    bool any = false;
    for (const auto& [name, w] : weights_.Group(prefix)) {
      if (!IsQ8TextLinear(name) || device_weights_.contains(name))
        continue;
      UploadQ8(name, *w);
      any = true;
    }
    if (any)
      upload_note_ += "; quantized q8_0 (text linears)";
  }
  prefetched_groups_.push_back(prefix);
}

// Quantizes one text linear from the mapped BF16 rows to GGUF Q8_0 blocks on
// the host (at most 8 threads; the bytes do not depend on the thread count),
// uploads the blocks and keeps the logical shape. The host buffer is dropped
// on return.
Matrix Runtime::UploadQ8(std::string_view name, const engine::Weight& w) {
  if (!w.bf16)
    throw std::runtime_error(
        "qwen3_vl_retrieval Q8_0 weights need a BF16 source, but " +
        std::string(name) + " is F32");
  if (w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[1] <= 0 ||
      w.shape[1] % 32 != 0 ||
      w.bytes != static_cast<std::size_t>(w.shape[0]) * w.shape[1] * 2 ||
      reinterpret_cast<std::uintptr_t>(w.data) % 2 != 0)
    throw std::runtime_error(
        "qwen3_vl_retrieval cannot quantize " + std::string(name) +
        " to Q8_0 (needs an aligned BF16 matrix with columns a multiple of 32)");
  namespace q8 = qwen3_vl_retrieval_q8;
  const int rows = w.shape[0], cols = w.shape[1];
  const auto begin = std::chrono::steady_clock::now();
  std::vector<std::uint8_t> blocks(static_cast<std::size_t>(rows) *
                                   q8::Q8RowBytes(static_cast<std::size_t>(cols)));
  q8::QuantizeQ8MatrixFromBf16(
      static_cast<const std::uint16_t*>(w.data), static_cast<std::size_t>(rows),
      static_cast<std::size_t>(cols), blocks.data(),
      std::clamp(std::thread::hardware_concurrency(), 1U, 8U));
  // The BF16 rows were read through the read-only file mapping. Drop them from
  // this process's resident set now that the Q8_0 copy exists; otherwise the
  // 252 text linears (13.9 GB) stay mapped in the server for its lifetime
  // (measured: VmRSS 13.2 GB while serving). Gufo's own helper: the pages stay
  // in the page cache and the mapping stays valid (a later read refaults).
  gufo::platform::ReleaseMappedPages(w.data, w.bytes);
  q8_seconds_ += std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - begin)
                     .count();
  auto raw = Raw(blocks.size());
  UploadMapped(raw.data, blocks.data(), blocks.size());
  Synchronize();
  Matrix m{raw.owner, raw.data, rows, cols};
  m.q8 = true;
  weight_bytes_ += blocks.size();
  device_weights_.emplace(std::string(name), m);
  return m;
}

Runtime::StagedWeight Runtime::Stage(const engine::Weight& w) {
  const int rows = w.shape.empty() ? 1 : w.shape[0];
  const auto count = w.bytes / (w.bf16 ? 2 : 4);
  if (count / rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error(
        "qwen3_vl_retrieval weight exceeds matrix dimensions");
  StagedWeight target{.m = New(rows, static_cast<int>(count / rows)), .raw = {}};
  if (!w.bf16)
    target.raw = Raw(w.bytes);
  return target;
}

// Streams a component from its safetensors files through WeightUpload's
// bounded pinned buffers. Copying through the mapping faults every page into
// the process working set first.
bool Runtime::UploadGroup(std::string_view prefix) {
  // Bound temporary device storage as well as pinned host storage. Keeping
  // an entire F32 component staged needs three times its final BF16 size.
  constexpr std::size_t kBatchBytes = 256ULL << 20;
  std::vector<
      std::tuple<std::string_view, const engine::Weight*, StagedWeight>>
      staged;
  std::string error;
  // Destroy the uploader before staged on every exit, including allocation
  // failures, so no worker can write to a destination returned to the pool.
  auto uploader = gufo::hip::WeightUpload::Create(weights_.Files(), &error);
  if (!uploader)
    return false;
  // Pool blocks handed out below may still be read by queued kernels, and the
  // uploader copies on its own streams.
  Synchronize();
  std::size_t staged_bytes = 0;
  const auto flush = [&] {
    if (!uploader->Finish(&error))
      throw std::runtime_error(std::string(kHipErrorPrefix) +
                               " weight upload failed: " + error);
    for (auto& [name, w, target] : staged)
      Store(name, *w, std::move(target));
    staged.clear();
    staged_bytes = 0;
  };
  for (const auto& [name, w] : weights_.Group(prefix)) {
    if (device_weights_.contains(name))
      continue;
    if (weights_q8_ && IsQ8TextLinear(name))
      continue;
    const auto bytes = w->bf16 ? w->bytes : w->bytes + w->bytes / 2;
    // A tensor larger than the budget is uploaded alone.
    if (!staged.empty() &&
        bytes > kBatchBytes - std::min(staged_bytes, kBatchBytes))
      flush();
    auto target = Stage(*w);
    void* destination = target.raw.data ? target.raw.data : target.m.data;
    staged.emplace_back(name, w, std::move(target));
    staged_bytes += bytes;
    if (!uploader->Copy(w->file, w->offset, w->bytes, destination, &error))
      break;
  }
  flush();
  return true;
}

Matrix Runtime::Store(std::string_view name, const engine::Weight& w,
                      StagedWeight target) {
  Matrix m = std::move(target.m);
  const int rows = m.rows, cols = m.cols;
  const auto count = static_cast<std::size_t>(rows) * cols;
  if (target.raw.data) {
    FloatToBf16<<<Blocks(count), 256, 0, stream_>>>(
        reinterpret_cast<const float*>(target.raw.data), Ptr(m), count);
    target.raw = {};
  }
  if (w.shape.size() == 2 && DenseShape(rows, cols) &&
      name.ends_with(".weight") &&
      !weights_.Contains(std::string(name.substr(0, name.size() - 7)) +
                         ".bias")) {
    auto packed = New(rows, cols);
    PackDense16(m.data, packed.data, rows, cols, stream_);
    packed.packed = true;
    m = std::move(packed);
  }
  Synchronize();
  weight_bytes_ += count * 2;
  device_weights_.emplace(std::string(name), m);
  return m;
}

std::size_t Runtime::CachedBytes() const {
  return pool_->cached_bytes;
}

void Runtime::SetCacheLimit(std::size_t bytes) {
  pool_->max_cached_bytes = bytes;
}

void Runtime::Trim() {
  Synchronize();
  packed_source_ = {};
  packed_input_ = {};
  pool_->Clear();
}

Matrix Runtime::PackedInput(const Matrix& x) {
  if (x.packed)
    return x;
  // Inputs are immutable. Retaining the source owner prevents pool reuse
  // from mistaking a new tensor for a cached QKV/gate-up input.
  if (packed_source_.data != x.data || packed_source_.rows != x.rows ||
      packed_source_.cols != x.cols) {
    auto packed = New(x.rows, x.cols);
    PackDense16(x.data, packed.data, x.rows, x.cols, stream_);
    packed.packed = true;
    packed_source_ = x;
    packed_input_ = std::move(packed);
  }
  return packed_input_;
}

// A Q8_0 text linear: widen the BF16 input rows to FP32, run the Q8_0 Dense
// kernels (FP32 in, FP32 accumulation, FP32 out) and round the result to BF16
// with round-to-nearest-even, the result type of the BF16 GEMM path. Rows are
// independent, so long inputs run in chunks that fit the scratch.
void Runtime::MatmulQ8(const Matrix& x, const Matrix& w, Matrix& output) {
  namespace q8 = qwen3_vl_retrieval_q8;
  if (x.packed || output.packed || !q8_chunk_)
    throw std::logic_error("qwen3_vl_retrieval Q8_0 projection contract mismatch");
  const q8::Tensor tensor{w.data, gufo::core::GgmlType::kQ8_0,
                          static_cast<std::uint32_t>(w.cols),
                          static_cast<std::uint32_t>(w.rows),
                          static_cast<std::size_t>(w.rows) *
                              q8::Q8RowBytes(static_cast<std::size_t>(w.cols))};
  const q8::gpu::DenseWorkspace workspace{
      q8_split_.data, static_cast<unsigned*>(static_cast<void*>(q8_row_max_.data)),
      static_cast<float*>(static_cast<void*>(q8_partial_.data)),
      static_cast<unsigned*>(static_cast<void*>(q8_tickets_.data))};
  auto* const scratch_x = reinterpret_cast<float*>(q8_x_.data);
  auto* const scratch_y = reinterpret_cast<float*>(q8_y_.data);
  if (w.cols > kTextFfn || w.rows > kTextFfn)
    throw std::logic_error("qwen3_vl_retrieval Q8_0 projection exceeds scratch");
  for (int start = 0; start < x.rows; start += q8_chunk_) {
    const int n = std::min(q8_chunk_, x.rows - start);
    const auto in_count = static_cast<std::size_t>(n) * w.cols;
    const auto out_count = static_cast<std::size_t>(n) * w.rows;
    Bf16ToFloat<<<Blocks(in_count), 256, 0, stream_>>>(
        reinterpret_cast<const B*>(x.data + static_cast<std::size_t>(start) * w.cols),
        scratch_x, in_count);
    q8::gpu::Dense(tensor, scratch_x, scratch_y, n, stream_, workspace);
    FloatToBf16<<<Blocks(out_count), 256, 0, stream_>>>(
        scratch_y,
        reinterpret_cast<B*>(output.data + static_cast<std::size_t>(start) * w.rows),
        out_count);
  }
  Check(hipGetLastError());
}

void Runtime::Matmul(const Matrix& x, const Matrix& w, Matrix& output,
                     const Matrix* bias, bool convolution) {
  if (x.cols != w.cols || output.cols != w.rows || output.rows != x.rows)
    throw std::logic_error("qwen3_vl_retrieval GEMM shape mismatch");
  if (bias && bias->size() != static_cast<std::size_t>(output.cols))
    throw std::logic_error("qwen3_vl_retrieval bias shape mismatch");
  if (w.q8) {
    if (bias)
      throw std::logic_error("qwen3_vl_retrieval Q8_0 projection takes no bias");
    MatmulQ8(x, w, output);
    return;
  }
  if (w.packed) {
    if (bias)
      throw std::logic_error("qwen3_vl_retrieval packed projection contract mismatch");
    const auto packed = PackedInput(x);
    if (!DenseBf16(w.data, packed.data, output.data, x.rows, w.rows, x.cols,
                   stream_))
      throw std::logic_error("unsupported qwen3_vl_retrieval packed projection");
    Check(hipGetLastError());
    return;
  }
  if (x.packed)
    throw std::logic_error(
        "qwen3_vl_retrieval packed input requires a packed projection");
  const float alpha = 1, beta = 0;
  Matrix accumulation;
  void* dst = output.data;
  if (bias) {
    accumulation = Raw(output.size() * 4);
    dst = accumulation.data;
  }
  if (!gemm_.Run(w.data, x.data, dst, x.rows, w.rows, x.cols, bias != nullptr,
                 stream_))
    BlasCheck(hipblasGemmEx(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, w.rows, x.rows,
                            x.cols, &alpha, w.data, HIP_R_16BF, w.cols, x.data,
                            HIP_R_16BF, x.cols, &beta, dst,
                            bias ? HIP_R_32F : HIP_R_16BF, output.cols,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  if (bias) {
    if (convolution)
      Bias<true><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), Ptr(*bias), Ptr(output),
          output.cols, output.size());
    else
      Bias<false><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), Ptr(*bias), Ptr(output),
          output.cols, output.size());
  }
  Check(hipGetLastError());
}

Matrix Runtime::Linear(const Matrix& x, const std::string& name) {
  const auto w = Weight(name + ".weight");
  auto out = New(x.rows, w.rows);
  Matrix bias;
  if (weights_.Contains(name + ".bias"))
    bias = Weight(name + ".bias");
  Matmul(x, w, out, bias.data ? &bias : nullptr,
         weights_.Get(name + ".weight").shape.size() > 2);
  return out;
}

Matrix Runtime::Normalize(const Matrix& x, Norm kind, const std::string& weight,
                          float epsilon) {
  Matrix w, bias;
  if (!weight.empty()) {
    w = Weight(weight + ".weight");
    if (weights_.Contains(weight + ".bias"))
      bias = Weight(weight + ".bias");
    if (w.size() != static_cast<std::size_t>(x.cols))
      throw std::logic_error("qwen3_vl_retrieval norm shape mismatch");
    if (bias.data && bias.size() != w.size())
      throw std::logic_error("qwen3_vl_retrieval norm bias shape mismatch");
  }
  auto out = New(x.rows, x.cols);
  NormalizeRows(x.data, out.data, w.data, bias.data, x.rows, x.cols, kind,
                epsilon, stream_);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Activate(const Matrix& x, Activation activation) {
  auto out = New(x.rows, x.cols);
  Elementwise<<<Blocks(x.size()), 256, 0, stream_>>>(
      Ptr(x), nullptr, Ptr(out), x.size(), static_cast<int>(activation));
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::SwiGlu(const Matrix& gate, const Matrix& up) {
  if (gate.rows != up.rows || gate.cols != up.cols)
    throw std::logic_error("SwiGLU shape");
  auto out = New(gate.rows, gate.cols);
  Elementwise<<<Blocks(gate.size()), 256, 0, stream_>>>(
      Ptr(gate), Ptr(up), Ptr(out), gate.size(), 4);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Add(const Matrix& a, const Matrix& b) {
  if (a.rows != b.rows || a.cols != b.cols)
    throw std::logic_error("residual shape");
  auto out = New(a.rows, a.cols);
  Elementwise<<<Blocks(a.size()), 256, 0, stream_>>>(Ptr(a), Ptr(b), Ptr(out),
                                                     a.size(), 5);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ToFloat(const Matrix& x) {
  auto out = New(x.rows, x.cols * 2);
  Bf16ToFloat<<<Blocks(x.size()), 256, 0, stream_>>>(
      Ptr(x), reinterpret_cast<float*>(out.data), x.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::AddFloat(const Matrix& residual, const Matrix& delta) {
  if (residual.rows != delta.rows || residual.cols != delta.cols * 2)
    throw std::logic_error("FP32 residual shape");
  auto out = New(residual.rows, residual.cols);
  engine::AddFloat<<<Blocks(delta.size()), 256, 0, stream_>>>(
      reinterpret_cast<const float*>(residual.data), Ptr(delta),
      reinterpret_cast<float*>(out.data), delta.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::NormalizeFloat(const Matrix& x, Norm kind,
                               const std::string& weight, float epsilon) {
  const int cols = x.cols / 2;
  Matrix w, bias;
  if (!weight.empty()) {
    w = Weight(weight + ".weight");
    if (weights_.Contains(weight + ".bias"))
      bias = Weight(weight + ".bias");
    if (w.size() != static_cast<std::size_t>(cols))
      throw std::logic_error("qwen3_vl_retrieval norm shape mismatch");
    if (bias.data && bias.size() != w.size())
      throw std::logic_error("qwen3_vl_retrieval norm bias shape mismatch");
  }
  auto out = New(x.rows, cols);
  NormalizeFloatRows(reinterpret_cast<const float*>(x.data), out.data, w.data,
                     bias.data, x.rows, cols, kind, epsilon, stream_);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Rope(const Matrix& x, int heads, int dim,
                     const Matrix& frequencies, int mode) {
  if (x.cols != heads * dim || frequencies.rows != x.rows ||
      frequencies.cols != dim * 2)
    throw std::logic_error("rotary shape mismatch");
  auto out = New(x.rows, x.cols);
  Rotary<<<Blocks(x.size() / 2), 256, 0, stream_>>>(
      Ptr(x), Ptr(out), reinterpret_cast<const float*>(frequencies.data),
      x.rows, heads, dim, mode);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Attention(const Matrix& q, const Matrix& k, const Matrix& v,
                          int heads, int kv_heads, int dim,
                          const std::vector<int>& key_limits) {
  if (q.cols != heads * dim || k.cols != kv_heads * dim || v.cols != k.cols ||
      v.rows != k.rows || heads % kv_heads ||
      (!key_limits.empty() &&
       key_limits.size() != static_cast<std::size_t>(q.rows)))
    throw std::logic_error("attention shape mismatch");
  auto qh = New(q.rows, heads * dim), kh = New(k.rows, heads * dim),
       vh = New(v.rows, heads * dim);
  auto out = New(q.rows, q.cols);
  ReorderHeads(q.data, qh.data, q.rows, heads, heads, dim, false, stream_);
  ReorderHeads(k.data, kh.data, k.rows, heads, kv_heads, dim, false, stream_);
  ReorderHeads(v.data, vh.data, v.rows, heads, kv_heads, dim, false, stream_);
  Matrix limits;
  if (!key_limits.empty()) {
    for (int n : key_limits)
      if (n < 1 || n > k.rows)
        throw std::logic_error("invalid attention key limit");
    limits = Raw(key_limits.size() * 4);
    Check(hipMemcpyAsync(limits.data, key_limits.data(), key_limits.size() * 4,
                         hipMemcpyHostToDevice, stream_));
    Synchronize();
  }
  if (dim == 128 && k.rows >= 512 && q.rows >= 128) {
    int masked_rows = q.rows;
    while (!key_limits.empty() && masked_rows > 0 &&
           key_limits[masked_rows - 1] == k.rows)
      --masked_rows;
    // First-step target image rows see every key. Separating this suffix
    // avoids per-query mask work and keeps short causal prefixes bounded.
    if (!key_limits.empty() && q.rows - masked_rows >= 128) {
      if (masked_rows)
        FusedAttention128(qh.data, kh.data, vh.data, out.data, heads, q.rows,
                          k.rows, 0, stream_, masked_rows,
                          reinterpret_cast<const int*>(limits.data));
      FusedAttention128(qh.data, kh.data, vh.data, out.data, heads, q.rows,
                        k.rows, masked_rows, stream_, q.rows - masked_rows);
    } else {
      FusedAttention128(qh.data, kh.data, vh.data, out.data, heads, q.rows,
                        k.rows, 0, stream_, q.rows,
                        reinterpret_cast<const int*>(limits.data));
    }
    Check(hipGetLastError());
    return out;
  }
  auto oh = New(q.rows, heads * dim);
  auto vf = Raw(vh.size() * 4), of = Raw(oh.size() * 4);
  Bf16ToFloat<<<Blocks(vh.size()), 256, 0, stream_>>>(
      Ptr(vh), reinterpret_cast<float*>(vf.data), vh.size());
  const int tile = std::min(128, q.rows);
  auto scores = Raw(static_cast<std::size_t>(heads) * tile * k.rows * 4);
  auto probabilities = Raw(static_cast<std::size_t>(heads) * tile * k.rows * 4);
  const float alpha = 1, beta = 0;
  for (int start = 0; start < q.rows; start += tile) {
    const int count = std::min(tile, q.rows - start);
    if (!gemm_.RunBatched(kh.data,
                          qh.data + static_cast<std::size_t>(start) * dim,
                          scores.data, count, k.rows, dim, heads,
                          static_cast<std::int64_t>(k.rows) * dim,
                          static_cast<std::int64_t>(q.rows) * dim,
                          static_cast<std::int64_t>(k.rows) * count, stream_))
      BlasCheck(hipblasGemmStridedBatchedEx(
          blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, k.rows, count, dim, &alpha,
          kh.data, HIP_R_16BF, dim, static_cast<hipblasStride>(k.rows) * dim,
          qh.data + static_cast<std::size_t>(start) * dim, HIP_R_16BF, dim,
          static_cast<hipblasStride>(q.rows) * dim, &beta, scores.data,
          HIP_R_32F, k.rows, static_cast<hipblasStride>(k.rows) * count, heads,
          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    if (k.rows >= 4096 && k.rows <= 4352)
      SoftmaxCached<17><<<heads * count, 256, 0, stream_>>>(
          reinterpret_cast<float*>(scores.data),
          reinterpret_cast<float*>(probabilities.data), k.rows, count, start,
          reinterpret_cast<int*>(limits.data), 1.0F / std::sqrt(float(dim)));
    else if (k.rows > 4352 && k.rows <= 8448)
      SoftmaxCached<33><<<heads * count, 256, 0, stream_>>>(
          reinterpret_cast<float*>(scores.data),
          reinterpret_cast<float*>(probabilities.data), k.rows, count, start,
          reinterpret_cast<int*>(limits.data), 1.0F / std::sqrt(float(dim)));
    else
      Softmax<<<heads * count, 256, 0, stream_>>>(
          reinterpret_cast<float*>(scores.data),
          reinterpret_cast<float*>(probabilities.data), k.rows, count, start,
          reinterpret_cast<int*>(limits.data), 1.0F / std::sqrt(float(dim)));
    BlasCheck(hipblasGemmStridedBatchedEx(
        blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, count, k.rows, &alpha, vf.data,
        HIP_R_32F, dim, static_cast<hipblasStride>(k.rows) * dim,
        probabilities.data, HIP_R_32F, k.rows,
        static_cast<hipblasStride>(k.rows) * count, &beta,
        reinterpret_cast<float*>(of.data) +
            static_cast<std::size_t>(start) * dim,
        HIP_R_32F, dim, static_cast<hipblasStride>(q.rows) * dim, heads,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  }
  FloatToBf16<<<Blocks(oh.size()), 256, 0, stream_>>>(
      reinterpret_cast<const float*>(of.data), Ptr(oh), oh.size());
  ReorderHeads(oh.data, out.data, q.rows, heads, heads, dim, true, stream_);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Concat(std::span<const Matrix> matrices) {
  if (matrices.empty())
    throw std::logic_error("empty tensor concatenation");
  int rows = 0;
  for (const auto& m : matrices) {
    if (m.cols != matrices[0].cols)
      throw std::logic_error("concat shape");
    rows += m.rows;
  }
  auto out = New(rows, matrices[0].cols);
  std::size_t offset = 0;
  for (const auto& m : matrices) {
    Check(hipMemcpyAsync(out.data + offset, m.data, m.size() * 2,
                         hipMemcpyDeviceToDevice, stream_));
    offset += m.size();
  }
  return out;
}

Matrix Runtime::Columns(const Matrix& x, int start, int count) {
  if (start < 0 || count <= 0 || start > x.cols - count)
    throw std::logic_error("column slice");
  auto out = New(x.rows, count);
  CopyColumns<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(out), x.rows,
                                                       x.cols, start, count);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Embed(const Matrix& weights,
                      std::span<const std::uint32_t> ids) {
  for (auto id : ids)
    if (id >= static_cast<unsigned>(weights.rows))
      throw std::logic_error("token ID range");
  auto indices = Raw(ids.size() * 4);
  Check(hipMemcpyAsync(indices.data, ids.data(), ids.size() * 4,
                       hipMemcpyHostToDevice, stream_));
  Synchronize();
  auto out = New(static_cast<int>(ids.size()), weights.cols);
  Embedding<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(weights), Ptr(out), reinterpret_cast<std::uint32_t*>(indices.data),
      out.rows, out.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ReplaceRows(const Matrix& x, const Matrix& values,
                            std::span<const int> positions, bool add) {
  if (values.rows != static_cast<int>(positions.size()) ||
      values.cols != x.cols)
    throw std::logic_error("image scatter shape");
  for (int i : positions)
    if (i < 0 || i >= x.rows)
      throw std::logic_error("image scatter index");
  auto indices = Raw(positions.size() * 4);
  Check(hipMemcpyAsync(indices.data, positions.data(), positions.size() * 4,
                       hipMemcpyHostToDevice, stream_));
  Synchronize();
  auto out = New(x.rows, x.cols);
  Check(hipMemcpyAsync(out.data, x.data, x.size() * 2, hipMemcpyDeviceToDevice,
                       stream_));
  Scatter<<<Blocks(values.size()), 256, 0, stream_>>>(
      Ptr(values), Ptr(out), reinterpret_cast<int*>(indices.data), values.rows,
      values.cols, add);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::VisionPosition(const Matrix& x, int height, int width) {
  const auto w = Weight("model.visual.pos_embed.weight");
  if (x.cols != 1152 || x.rows != height * width || w.rows != 2304 ||
      w.cols != 1152)
    throw std::logic_error("qwen3_vl_retrieval vision position shape mismatch");
  auto out = New(x.rows, x.cols);
  Position<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(w), Ptr(out),
                                                    height, width);
  Check(hipGetLastError());
  return out;
}

std::vector<float> Runtime::Download(const Matrix& matrix) {
  auto tmp = Raw(matrix.size() * 4);
  Bf16ToFloat<<<Blocks(matrix.size()), 256, 0, stream_>>>(
      Ptr(matrix), reinterpret_cast<float*>(tmp.data), matrix.size());
  std::vector<float> result(matrix.size());
  Check(hipMemcpyAsync(result.data(), tmp.data, result.size() * 4,
                       hipMemcpyDeviceToHost, stream_));
  Synchronize();
  return result;
}

std::vector<float> Runtime::DownloadFloat(const Matrix& matrix) {
  std::vector<float> result(matrix.size() / 2);
  Check(hipMemcpyAsync(result.data(), matrix.data, result.size() * 4,
                       hipMemcpyDeviceToHost, stream_));
  Synchronize();
  return result;
}

void Runtime::Synchronize() {
  Check(hipStreamSynchronize(stream_));
}

}  // namespace qwen3_vl_retrieval::engine

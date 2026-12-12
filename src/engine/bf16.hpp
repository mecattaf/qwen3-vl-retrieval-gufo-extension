// Ported from Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/hip/bf16.hpp, MIT.
#ifndef QWEN3_VL_RETRIEVAL_ENGINE_BF16_HPP_
#define QWEN3_VL_RETRIEVAL_ENGINE_BF16_HPP_

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace qwen3_vl_retrieval::engine {

// Match hip_bfloat16's round-to-nearest-even conversion, including infinities
// and NaN payloads, without divergent branches in a matrix epilogue.
__device__ __forceinline__ hip_bfloat16 Bf16(float value) {
  const unsigned bits = __float_as_uint(value);
  const unsigned special = 0U - unsigned((bits & 0x7f800000U) == 0x7f800000U);
  const unsigned rounded = bits + 32767U + ((bits >> 16) & 1U);
  const unsigned preserved = bits | (unsigned((bits & 65535U) != 0) << 16);
  hip_bfloat16 result;
  result.data = ((rounded & ~special) | (preserved & special)) >> 16;
  return result;
}

// The rounded result matches expf for every BF16 input bit pattern on gfx1151.
// Keep the BF16 input type: this equivalence does not hold for arbitrary FP32.
__device__ __forceinline__ hip_bfloat16 SiluBf16(hip_bfloat16 input) {
  const float value = float(input);
  return Bf16(value / (1.0F + __expf(-value)));
}

}  // namespace qwen3_vl_retrieval::engine

#endif

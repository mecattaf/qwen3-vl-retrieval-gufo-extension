// Ported from Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/hip/memory.hpp,
// MIT. Linux only: the Windows DXGI segment query is removed.
#ifndef QWEN3_VL_RETRIEVAL_ENGINE_MEMORY_HPP_
#define QWEN3_VL_RETRIEVAL_ENGINE_MEMORY_HPP_

#include <cstdint>
#include <string>

namespace qwen3_vl_retrieval::engine {

/// Device memory as seen by this process: hipMemGetInfo (less the state
/// Gufo sessions were promised) and the host's available memory.
struct DeviceMemory {
  bool hip_valid{false};
  std::uint64_t hip_free{0}, hip_total{0};
  std::uint64_t host_available{0};

  /// hipMemGetInfo free memory, or UINT64_MAX (no limit known) if that query
  /// failed.
  [[nodiscard]] std::uint64_t Available() const;
  [[nodiscard]] std::string Describe() const;
};

[[nodiscard]] DeviceMemory QueryDeviceMemory();

}  // namespace qwen3_vl_retrieval::engine
#endif  // QWEN3_VL_RETRIEVAL_ENGINE_MEMORY_HPP_

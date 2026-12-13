// Ported from Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/hip/memory.cpp,
// MIT. Linux only: the Windows DXGI segment query is removed.
#include "src/engine/memory.hpp"

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/platform/os_info.hpp>
#include <sstream>

namespace qwen3_vl_retrieval::engine {
namespace {

constexpr std::uint64_t kMiB = 1ULL << 20;

}  // namespace

std::uint64_t DeviceMemory::Available() const {
  return hip_valid ? hip_free : UINT64_MAX;
}

std::string DeviceMemory::Describe() const {
  std::ostringstream out;
  out << "hip_free_mib=" << hip_free / kMiB
      << " hip_total_mib=" << hip_total / kMiB
      << " host_available_mib=" << host_available / kMiB;
  return out.str();
}

DeviceMemory QueryDeviceMemory() {
  DeviceMemory memory;
  std::size_t free = 0, total = 0;
  if (gufo::mem::MemGetInfo(&free, &total) == hipSuccess) {
    memory.hip_valid = true;
    memory.hip_free = free;
    memory.hip_total = total;
  } else {
    (void)hipGetLastError();
  }
  memory.host_available = gufo::platform::AvailableMemoryBytes();
  return memory;
}

}  // namespace qwen3_vl_retrieval::engine

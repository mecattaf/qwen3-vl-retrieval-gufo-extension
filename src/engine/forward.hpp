// The Qwen3-VL-8B forward over the runtime: vision tower (one image per
// call) and the text layers with DeepStack. Ported from Gufo v0.41.0
// (06aea4c2) src/models/qwen_image_21/hip/pipeline.cpp:67-154 and 172-291,
// MIT; see forward.cpp for what changed.
#ifndef QWEN3_VL_RETRIEVAL_ENGINE_FORWARD_HPP_
#define QWEN3_VL_RETRIEVAL_ENGINE_FORWARD_HPP_

#include <array>
#include <exception>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/engine/runtime.hpp"
#include "src/sequence.hpp"

namespace qwen3_vl_retrieval::engine {

/// Thrown between layers when the request's cancellation check fires.
struct Cancelled : std::exception {
  const char* what() const noexcept override { return "request cancelled"; }
};

/// The merged outputs of one image: the rows written into the text
/// embedding and the three DeepStack features added after text layers 0-2.
struct VisionFeatures {
  Matrix embedded;
  std::array<Matrix, 3> deep;
};

/// Collects the vision taps of every image of a request and reports each
/// name once, rows concatenated in prompt order.
class VisionTaps {
public:
  explicit VisionTaps(const Taps* taps) : taps_(taps) {}
  void Add(Runtime& rt, std::string_view name, const Matrix& matrix);
  /// `matrix` in FP32 storage (Runtime::ToFloat).
  void AddFloat(Runtime& rt, std::string_view name, const Matrix& matrix);
  void Flush();

private:
  void Append(std::string_view name, const std::vector<float>& values, int rows,
              int cols);
  struct Entry {
    std::vector<float> values;
    int rows{0};
    int cols{0};
  };
  const Taps* taps_;
  std::vector<std::string> order_;
  std::map<std::string, Entry, std::less<>> entries_;
};

/// The vision tower for one preprocessed image (patch embedding, position
/// interpolation, 27 blocks, DeepStack mergers after blocks 8, 16, 24, and
/// the final merger). `image` must have passed ValidateSequence.
VisionFeatures EncodeVision(Runtime& rt, const VisionInput& image,
                            const CancellationCheck& cancelled,
                            VisionTaps& taps);

/// Token embeddings, vision rows, interleaved mRoPE from
/// `sequence.positions`, 36 causal layers with DeepStack injection into
/// layers 0-2. Returns the hidden states of every row before the final norm.
Matrix EncodeText(Runtime& rt, const Sequence& sequence,
                  std::span<const VisionFeatures> visuals,
                  const CancellationCheck& cancelled, const Taps* taps);

}  // namespace qwen3_vl_retrieval::engine
#endif  // QWEN3_VL_RETRIEVAL_ENGINE_FORWARD_HPP_

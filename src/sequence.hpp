// The contract between the frontends (text and image) and the engine.
#ifndef QWEN3_VL_RETRIEVAL_SEQUENCE_HPP_
#define QWEN3_VL_RETRIEVAL_SEQUENCE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen3_vl_retrieval {

/// Id of `<|image_pad|>`: one per merged vision token.
inline constexpr std::uint32_t kImagePadId = 151655;
/// Floats per patch row: 3 channels x 2 temporal x 16 x 16.
inline constexpr std::size_t kPatchFloats = 1536;

/// One image after preprocessing.
///
/// `grid_h` and `grid_w` count 16x16 patches and are both even. `patches`
/// holds grid_h * grid_w rows of kPatchFloats float32 values, in 2x2
/// merge-block-major order: the four patches that merge into one token are
/// adjacent, blocks follow in raster order of the (grid_h/2) x (grid_w/2)
/// merged grid, and within a block the order is (0,0), (0,1), (1,0), (1,1)
/// as (row, column). Element index inside a row is
/// ((c * 2 + t) * 16 + y) * 16 + x, c the RGB channel, t the temporal slot
/// (the frame is duplicated), y and x the pixel inside the patch. The value
/// is (u8 / 255 - 0.5) / 0.5.
struct VisionInput {
  std::uint32_t grid_h{0};
  std::uint32_t grid_w{0};
  std::vector<float> patches;

  [[nodiscard]] std::size_t PatchRows() const {
    return static_cast<std::size_t>(grid_h) * grid_w;
  }
  [[nodiscard]] std::size_t MergedTokens() const {
    return static_cast<std::size_t>(grid_h / 2) * (grid_w / 2);
  }
};

/// A tokenised prompt ready for the engine.
///
/// `ids` are token ids, one 151655 (`<|image_pad|>`) per merged vision
/// token. `positions` holds one (t, h, w) mRoPE triple per row of `ids`.
/// `image_rows` lists the row index of every 151655 in `ids`, in order; the
/// engine writes the vision tower's merged outputs there. `images` are the
/// preprocessed images in prompt order. The sum of MergedTokens() over
/// `images` equals `image_rows.size()`.
struct Sequence {
  std::vector<std::uint32_t> ids;
  std::vector<std::array<std::int32_t, 3>> positions;
  std::vector<std::uint32_t> image_rows;
  std::vector<VisionInput> images;
};

}  // namespace qwen3_vl_retrieval

#endif  // QWEN3_VL_RETRIEVAL_SEQUENCE_HPP_

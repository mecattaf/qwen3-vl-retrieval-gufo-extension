// Image part to VisionInput, as Pillow and the Qwen3-VL processor produce it.
//
// Pipeline: host reader (data URL or the host's resolved URL) -> decode to
// RGBA -> composite over white (Pillow's paste-with-mask arithmetic) -> smart
// resize to multiples of 32 -> Pillow-compatible bicubic resize -> patchify
// into the engine's 2x2 merge-block-major rows. Every step is plain CPU code
// with no device dependency.
#ifndef QWEN3_VL_RETRIEVAL_IMAGE_PREPROCESS_HPP_
#define QWEN3_VL_RETRIEVAL_IMAGE_PREPROCESS_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/image.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/sequence.hpp"

namespace qwen3_vl_retrieval {

/// Pixels per merged vision token side: patch 16 times merge 2.
inline constexpr int kImageFactor = 32;
/// Side of one patch in pixels.
inline constexpr int kImagePatchSize = 16;
/// Lower pixel bound of the processor config (`size.shortest_edge`).
inline constexpr std::int64_t kMinImagePixels = 4096;
/// Upper pixel bound: the embedding checkpoint's 1800 merged tokens.
inline constexpr std::int64_t kEmbeddingMaxImagePixels = 1800LL * 32 * 32;
/// Upper pixel bound: the reranker checkpoint's 1280 merged tokens.
inline constexpr std::int64_t kRerankMaxImagePixels = 1280LL * 32 * 32;
/// The processor refuses images with a longer/shorter side ratio above this.
inline constexpr int kMaxAspectRatio = 200;
/// Images accepted in one input (the host's own limit, ext::kMaxImages).
inline constexpr std::size_t kMaxImages = 32;

/// 8-bit RGB, rows top to bottom, 3 bytes per pixel.
struct RgbImage {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> rgb;
};

struct ImageSize {
  int height{0};
  int width{0};
};

/// transformers' qwen2_vl `smart_resize`: both sides become multiples of
/// `factor`, the area lands in [min_pixels, max_pixels] and the aspect ratio
/// is kept as well as the grid allows. Python's round (half to even) and
/// float arithmetic are reproduced. A longer/shorter ratio above 200, a
/// non-positive side or factor, or an inverted pixel range is an error.
[[nodiscard]] bool SmartResize(int height, int width, int factor,
                               std::int64_t min_pixels, std::int64_t max_pixels,
                               ImageSize* out, std::string* error);

/// Composites straight-alpha RGBA over white with Pillow's integer rounding
/// (`Image.paste(image, mask=alpha)` onto a white RGB canvas):
/// DIV255(255 * (255 - a) + c * a). `rgba` holds width * height * 4 bytes.
[[nodiscard]] RgbImage CompositeOverWhite(std::span<const std::uint8_t> rgba,
                                          int width, int height);

/// Pillow's `Image.resize((out_width, out_height))` for RGB: bicubic
/// (a = -0.5), horizontal then vertical pass, 22-bit fixed-point
/// coefficients, an 8-bit intermediate, filter support scaled when shrinking,
/// a pass skipped when its dimension is unchanged. Sizes must be positive.
[[nodiscard]] RgbImage ResizeBicubic(const RgbImage& image, int out_width,
                                     int out_height);

/// Fills `out` from RGB whose sides are positive multiples of 32: grid_h =
/// height / 16, grid_w = width / 16, patch rows in 2x2 merge-block-major
/// order, element ((c * 2 + t) * 16 + y) * 16 + x, the frame duplicated over
/// both temporal taps, value (u8 / 255 - 0.5) / 0.5 in float32.
[[nodiscard]] bool Patchify(std::span<const std::uint8_t> rgb, int width,
                            int height, VisionInput* out, std::string* error);

/// Decodes PNG, JPEG or WebP bytes (the host decoder) and composites any
/// alpha over white. Undecodable or oversized input is an error.
[[nodiscard]] bool DecodeImageBytes(std::span<const std::uint8_t> bytes,
                                    RgbImage* out, std::string* error);

/// RGB image to VisionInput: smart resize within [min_pixels, max_pixels],
/// bicubic resize when the size changes, then Patchify.
[[nodiscard]] bool PrepareVisionInput(const RgbImage& image,
                                      std::int64_t min_pixels,
                                      std::int64_t max_pixels, VisionInput* out,
                                      std::string* error);

/// Count images per input. All inputs in a request share the host's byte
/// budget and deadline, including the query and all reranked documents.
class ImageInputReader {
public:
  /// `max_pixels` is kEmbeddingMaxImagePixels or kRerankMaxImagePixels, or
  /// lower when a request asks for fewer image tokens.
  ImageInputReader(gufo::core::ImageReadBudget& budget, std::int64_t max_pixels,
                            std::int64_t min_pixels = kMinImagePixels);
  ImageInputReader(const ImageInputReader&) = delete;
  ImageInputReader& operator=(const ImageInputReader&) = delete;

  /// `value` is the part's string: a base64 data URL, or whatever URL the
  /// host's own bounded reader resolves (it does the fetching and its
  /// address checks; this code opens no sockets). Anything the host reader
  /// refuses, any undecodable image, and the 33rd image are errors.
  [[nodiscard]] bool Read(std::string_view value, VisionInput* out,
                          std::string* error);

  [[nodiscard]] std::size_t images_read() const { return images_read_; }

private:
  gufo::core::ImageReadBudget& budget_;
  std::int64_t min_pixels_;
  std::int64_t max_pixels_;
  std::size_t images_read_{0};
};

/// Image tokens (merged vision tokens) a VisionInput stands for.
[[nodiscard]] inline std::size_t ImageTokens(const VisionInput& image) {
  return image.MergedTokens();
}

}  // namespace qwen3_vl_retrieval

#endif  // QWEN3_VL_RETRIEVAL_IMAGE_PREPROCESS_HPP_

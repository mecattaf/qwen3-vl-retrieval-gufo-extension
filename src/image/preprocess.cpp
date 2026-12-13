#include "src/image/preprocess.hpp"

#include <gufo/ext/image.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <utility>
#include <limits>

namespace qwen3_vl_retrieval {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// ---- Pillow's bicubic resample (src/libImaging/Resample.c) -----------------
//
// The arithmetic order matters for bit equality, so the expressions follow
// Pillow's C source and the file is built with -ffp-contract=off.

constexpr int kPrecisionBits = 32 - 8 - 2;  // Pillow: PRECISION_BITS

double BicubicFilter(double x) {
  constexpr double a = -0.5;
  if (x < 0.0) {
    x = -x;
  }
  if (x < 1.0) {
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  }
  if (x < 2.0) {
    return (((x - 5) * x + 8) * x - 4) * a;
  }
  return 0.0;
}

struct Coefficients {
  int ksize{0};
  std::vector<int> bounds;         // per output: xmin, count
  std::vector<std::int32_t> taps;  // per output: ksize fixed-point weights
};

// precompute_coeffs + normalize_coeffs_8bpc for the whole input span.
Coefficients PrecomputeCoefficients(int in_size, int out_size) {
  const double scale = static_cast<double>(in_size) / out_size;
  const double filterscale = std::max(scale, 1.0);
  const double support = 2.0 * filterscale;  // bicubic support is 2
  Coefficients result;
  result.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  result.bounds.resize(static_cast<std::size_t>(out_size) * 2);
  result.taps.assign(static_cast<std::size_t>(out_size) * result.ksize, 0);
  std::vector<double> kk(static_cast<std::size_t>(result.ksize));
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = 0.0 + (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) {
      xmin = 0;
    }
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) {
      xmax = in_size;
    }
    xmax -= xmin;
    double ww = 0.0;
    std::fill(kk.begin(), kk.end(), 0.0);
    for (int x = 0; x < xmax; ++x) {
      const double w = BicubicFilter((x + xmin - center + 0.5) * ss);
      kk[x] = w;
      ww += w;
    }
    for (int x = 0; x < xmax; ++x) {
      if (ww != 0.0) {
        kk[x] /= ww;
      }
    }
    result.bounds[static_cast<std::size_t>(xx) * 2] = xmin;
    result.bounds[static_cast<std::size_t>(xx) * 2 + 1] = xmax;
    std::int32_t* out = &result.taps[static_cast<std::size_t>(xx) * result.ksize];
    for (int x = 0; x < result.ksize; ++x) {
      out[x] = kk[x] < 0
                   ? static_cast<std::int32_t>(-0.5 + kk[x] * (1 << kPrecisionBits))
                   : static_cast<std::int32_t>(0.5 + kk[x] * (1 << kPrecisionBits));
    }
  }
  return result;
}

inline std::uint8_t Clip8(std::int32_t sum) {
  const std::int32_t value = sum >> kPrecisionBits;  // arithmetic shift
  return static_cast<std::uint8_t>(value < 0 ? 0 : value > 255 ? 255 : value);
}

// ImagingResampleHorizontal_8bpc on a packed 3-channel image.
std::vector<std::uint8_t> ResampleHorizontal(const std::vector<std::uint8_t>& in,
                                             int in_width, int height,
                                             int out_width) {
  const Coefficients c = PrecomputeCoefficients(in_width, out_width);
  std::vector<std::uint8_t> out(static_cast<std::size_t>(out_width) * height * 3);
  for (int y = 0; y < height; ++y) {
    const std::uint8_t* row = &in[static_cast<std::size_t>(y) * in_width * 3];
    std::uint8_t* dst = &out[static_cast<std::size_t>(y) * out_width * 3];
    for (int xx = 0; xx < out_width; ++xx) {
      const int xmin = c.bounds[static_cast<std::size_t>(xx) * 2];
      const int xmax = c.bounds[static_cast<std::size_t>(xx) * 2 + 1];
      const std::int32_t* k = &c.taps[static_cast<std::size_t>(xx) * c.ksize];
      std::int32_t s0 = 1 << (kPrecisionBits - 1);
      std::int32_t s1 = s0;
      std::int32_t s2 = s0;
      for (int x = 0; x < xmax; ++x) {
        const std::uint8_t* p = row + static_cast<std::size_t>(x + xmin) * 3;
        s0 += p[0] * k[x];
        s1 += p[1] * k[x];
        s2 += p[2] * k[x];
      }
      dst[xx * 3 + 0] = Clip8(s0);
      dst[xx * 3 + 1] = Clip8(s1);
      dst[xx * 3 + 2] = Clip8(s2);
    }
  }
  return out;
}

// ImagingResampleVertical_8bpc.
std::vector<std::uint8_t> ResampleVertical(const std::vector<std::uint8_t>& in,
                                           int width, int in_height,
                                           int out_height) {
  const Coefficients c = PrecomputeCoefficients(in_height, out_height);
  const std::size_t stride = static_cast<std::size_t>(width) * 3;
  std::vector<std::uint8_t> out(stride * out_height);
  for (int yy = 0; yy < out_height; ++yy) {
    const int ymin = c.bounds[static_cast<std::size_t>(yy) * 2];
    const int ymax = c.bounds[static_cast<std::size_t>(yy) * 2 + 1];
    const std::int32_t* k = &c.taps[static_cast<std::size_t>(yy) * c.ksize];
    std::uint8_t* dst = &out[static_cast<std::size_t>(yy) * stride];
    for (std::size_t xx = 0; xx < stride; ++xx) {
      std::int32_t s = 1 << (kPrecisionBits - 1);
      for (int y = 0; y < ymax; ++y) {
        s += in[static_cast<std::size_t>(y + ymin) * stride + xx] * k[y];
      }
      dst[xx] = Clip8(s);
    }
  }
  return out;
}

// (u8 / 255 - 0.5) / 0.5 in float32, the value the processor's rescale and
// normalize give for every byte (checked against pixel_values in the tests).
const std::array<float, 256>& NormalizeTable() {
  static const std::array<float, 256> table = [] {
    std::array<float, 256> values{};
    for (int i = 0; i < 256; ++i) {
      values[static_cast<std::size_t>(i)] =
          (static_cast<float>(i) / 255.0F - 0.5F) / 0.5F;
    }
    return values;
  }();
  return table;
}

}  // namespace

bool SmartResize(int height, int width, int factor, std::int64_t min_pixels,
                 std::int64_t max_pixels, ImageSize* out, std::string* error) {
  if (height <= 0 || width <= 0) {
    SetError(error, "image dimensions must be positive, got " +
                        std::to_string(width) + "x" + std::to_string(height));
    return false;
  }
  if (factor <= 0 || min_pixels <= 0 || max_pixels < min_pixels) {
    SetError(error, "invalid smart_resize bounds");
    return false;
  }
  const double ratio = static_cast<double>(std::max(height, width)) /
                       static_cast<double>(std::min(height, width));
  if (ratio > kMaxAspectRatio) {
    SetError(error,
             "absolute aspect ratio must be at most 200, got " +
                 std::to_string(ratio) + " for a " + std::to_string(width) +
                 "x" + std::to_string(height) + " image");
    return false;
  }
  const double f = static_cast<double>(factor);
  // Python's round() is half-to-even, as nearbyint under the default mode.
  std::int64_t h_bar =
      static_cast<std::int64_t>(std::nearbyint(static_cast<double>(height) / f)) * factor;
  std::int64_t w_bar =
      static_cast<std::int64_t>(std::nearbyint(static_cast<double>(width) / f)) * factor;
  const std::int64_t area = static_cast<std::int64_t>(height) * width;
  if (h_bar * w_bar > max_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(area) / static_cast<double>(max_pixels));
    h_bar = std::max<std::int64_t>(
        factor, static_cast<std::int64_t>(std::floor(height / beta / f)) * factor);
    w_bar = std::max<std::int64_t>(
        factor, static_cast<std::int64_t>(std::floor(width / beta / f)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(min_pixels) / static_cast<double>(area));
    h_bar = static_cast<std::int64_t>(std::ceil(height * beta / f)) * factor;
    w_bar = static_cast<std::int64_t>(std::ceil(width * beta / f)) * factor;
  }
  if (h_bar <= 0 || w_bar <= 0 ||
      h_bar > std::numeric_limits<int>::max() ||
      w_bar > std::numeric_limits<int>::max()) {
    SetError(error, "smart_resize produced an unusable size for a " +
                        std::to_string(width) + "x" + std::to_string(height) +
                        " image");
    return false;
  }
  out->height = static_cast<int>(h_bar);
  out->width = static_cast<int>(w_bar);
  return true;
}

RgbImage CompositeOverWhite(std::span<const std::uint8_t> rgba, int width,
                            int height) {
  RgbImage image;
  image.width = width;
  image.height = height;
  const std::size_t pixels = static_cast<std::size_t>(width) * height;
  image.rgb.resize(pixels * 3);
  for (std::size_t i = 0; i < pixels; ++i) {
    const std::int32_t alpha = rgba[i * 4 + 3];
    for (int c = 0; c < 3; ++c) {
      // Pillow BLEND(mask, in1, in2) = DIV255(in1 * (255 - mask) + in2 * mask)
      // with in1 the white canvas and DIV255(a) = ((a + 128) + ((a + 128) >> 8)) >> 8.
      const std::int32_t product =
          255 * (255 - alpha) + rgba[i * 4 + static_cast<std::size_t>(c)] * alpha + 128;
      image.rgb[i * 3 + static_cast<std::size_t>(c)] =
          static_cast<std::uint8_t>((product + (product >> 8)) >> 8);
    }
  }
  return image;
}

RgbImage ResizeBicubic(const RgbImage& image, int out_width, int out_height) {
  RgbImage result;
  result.width = out_width;
  result.height = out_height;
  const bool horizontal = out_width != image.width;
  const bool vertical = out_height != image.height;
  if (!horizontal && !vertical) {
    result.rgb = image.rgb;
    return result;
  }
  if (horizontal) {
    auto wide = ResampleHorizontal(image.rgb, image.width, image.height, out_width);
    result.rgb = vertical ? ResampleVertical(wide, out_width, image.height, out_height)
                          : std::move(wide);
  } else {
    result.rgb = ResampleVertical(image.rgb, image.width, image.height, out_height);
  }
  return result;
}

bool Patchify(std::span<const std::uint8_t> rgb, int width, int height,
              VisionInput* out, std::string* error) {
  if (width < kImageFactor || height < kImageFactor || width % kImageFactor != 0 ||
      height % kImageFactor != 0) {
    SetError(error, "vision input must be a positive multiple of 32 pixels per side, got " +
                        std::to_string(width) + "x" + std::to_string(height));
    return false;
  }
  if (rgb.size() != static_cast<std::size_t>(width) * height * 3) {
    SetError(error, "RGB buffer does not match the image size");
    return false;
  }
  const int grid_h = height / kImagePatchSize;
  const int grid_w = width / kImagePatchSize;
  const auto& table = NormalizeTable();
  out->grid_h = static_cast<std::uint32_t>(grid_h);
  out->grid_w = static_cast<std::uint32_t>(grid_w);
  out->patches.assign(static_cast<std::size_t>(grid_h) * grid_w * kPatchFloats, 0.0F);
  const int blocks_per_row = grid_w / 2;
  for (int token = 0; token < grid_h * grid_w; ++token) {
    const int block = token / 4;
    const int py = (block / blocks_per_row) * 2 + (token / 2) % 2;
    const int px = (block % blocks_per_row) * 2 + token % 2;
    float* row = &out->patches[static_cast<std::size_t>(token) * kPatchFloats];
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < kImagePatchSize; ++y) {
        const std::uint8_t* src =
            &rgb[(static_cast<std::size_t>(py * kImagePatchSize + y) * width +
                  static_cast<std::size_t>(px) * kImagePatchSize) * 3 +
                 static_cast<std::size_t>(c)];
        float* first = row + (static_cast<std::size_t>(c) * 2 * kImagePatchSize + y) * kImagePatchSize;
        float* second = first + static_cast<std::size_t>(kImagePatchSize) * kImagePatchSize;
        for (int x = 0; x < kImagePatchSize; ++x) {
          const float value = table[src[static_cast<std::size_t>(x) * 3]];
          first[x] = value;
          second[x] = value;
        }
      }
    }
  }
  return true;
}

bool DecodeImageBytes(std::span<const std::uint8_t> bytes, RgbImage* out,
                      std::string* error) {
  try {
    if (bytes.size() < 8) {
      SetError(error, "invalid image: too short to be PNG, JPEG or WebP data");
      return false;
    }
    const auto decoded = gufo::core::DecodeImageRgba(bytes);
    if (decoded.width == 0 || decoded.height == 0 ||
        decoded.rgba.size() != static_cast<std::size_t>(decoded.width) * decoded.height * 4) {
      SetError(error, "invalid image: empty or inconsistent decode result");
      return false;
    }
    *out = CompositeOverWhite(decoded.rgba, static_cast<int>(decoded.width),
                              static_cast<int>(decoded.height));
    return true;
  } catch (const std::exception& failure) {
    SetError(error, std::string("invalid image: ") + failure.what());
    return false;
  }
}

bool PrepareVisionInput(const RgbImage& image, std::int64_t min_pixels,
                        std::int64_t max_pixels, VisionInput* out,
                        std::string* error) {
  ImageSize size;
  if (!SmartResize(image.height, image.width, kImageFactor, min_pixels, max_pixels,
                   &size, error)) {
    return false;
  }
  if (size.width == image.width && size.height == image.height) {
    return Patchify(image.rgb, image.width, image.height, out, error);
  }
  const RgbImage resized = ResizeBicubic(image, size.width, size.height);
  return Patchify(resized.rgb, resized.width, resized.height, out, error);
}

struct ImageInputReader::Budget {
  gufo::core::ImageReadBudget budget;
};

ImageInputReader::ImageInputReader(std::int64_t max_pixels, std::int64_t min_pixels)
    : budget_(std::make_unique<Budget>()),
      min_pixels_(min_pixels),
      max_pixels_(max_pixels) {}

ImageInputReader::~ImageInputReader() = default;

bool ImageInputReader::Read(std::string_view value, VisionInput* out,
                            std::string* error) {
  if (images_read_ >= kMaxImages) {
    SetError(error, "requests accept at most 32 images");
    return false;
  }
  if (value.empty()) {
    SetError(error, "image part is empty");
    return false;
  }
  std::vector<std::uint8_t> bytes;
  try {
    bytes = gufo::core::ReadImageUrl(value, budget_->budget);
  } catch (const std::exception& failure) {
    SetError(error, std::string("cannot read image: ") + failure.what());
    return false;
  }
  RgbImage image;
  if (!DecodeImageBytes(bytes, &image, error)) {
    return false;
  }
  if (!PrepareVisionInput(image, min_pixels_, max_pixels_, out, error)) {
    return false;
  }
  ++images_read_;
  return true;
}

}  // namespace qwen3_vl_retrieval

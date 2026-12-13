// Ported from Gufo v0.41.0 (06aea4c2) src/models/qwen_image_21/hip/pipeline.cpp,
// MIT: VisionMerge (lines 72-80), EncodeVision (82-154) and the encoder part
// of EncodePrompt (231-285). Changed: the image arrives as VisionInput patch
// rows (the donor decoded RGBA, composited alpha and patchified here; the
// rotary table is tables.cpp's copy of the donor loop), the tensor prefixes
// are the checkpoint's own (`model.visual.`, `model.language_model.`), the
// mRoPE positions come from Sequence::positions instead of the donor's own
// prompt layout, the DeepStack mergers are tapped, and the hidden states of
// every row are returned (the donor dropped its system prefix and returned
// pre-norm states for the DiT). Removed: prompt building and tokenisation,
// image resizing, the DiT, VAE, LoRA and sampling.
#include "src/engine/forward.hpp"

#include <numeric>
#include <string>

#include "src/engine/tables.hpp"

namespace qwen3_vl_retrieval::engine {
namespace {

void Cancel(const CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw Cancelled();
}

void Observe(Runtime& rt, const Taps* taps, std::string_view name,
             const Matrix& matrix) {
  if (taps && taps->Wants(name)) {
    const auto values = rt.Download(matrix);
    taps->write(name, values, matrix.rows, matrix.cols);
  }
}

// `x` is the vision residual stream in FP32 storage (see Runtime::ToFloat):
// x.cols counts two slots per float. The merger's LayerNorm reads the floats
// and writes BF16; the rest of the merger is unchanged.
Matrix VisionMerge(Runtime& rt, const Matrix& x, const std::string& name,
                   bool postshuffle) {
  const int cols = x.cols / 2;
  auto norm = rt.NormalizeFloat(
      postshuffle ? x.Reshape(x.rows / 4, x.cols * 4) : x, Norm::kLayer,
      name + ".norm");
  auto flat = norm.Reshape(x.rows / 4, cols * 4);
  return rt.Linear(
      rt.Activate(rt.Linear(flat, name + ".linear_fc1"), Activation::kGelu),
      name + ".linear_fc2");
}

}  // namespace

void VisionTaps::Add(Runtime& rt, std::string_view name, const Matrix& matrix) {
  if (!taps_ || !taps_->Wants(name))
    return;
  Append(name, rt.Download(matrix), matrix.rows, matrix.cols);
}

void VisionTaps::AddFloat(Runtime& rt, std::string_view name,
                          const Matrix& matrix) {
  if (!taps_ || !taps_->Wants(name))
    return;
  Append(name, rt.DownloadFloat(matrix), matrix.rows, matrix.cols / 2);
}

void VisionTaps::Append(std::string_view name, const std::vector<float>& values,
                        int rows, int cols) {
  auto it = entries_.find(name);
  if (it == entries_.end()) {
    order_.emplace_back(name);
    it = entries_.emplace(std::string(name), Entry{{}, 0, cols}).first;
  }
  auto& entry = it->second;
  if (entry.cols != cols)
    throw std::logic_error("vision tap width changed between images");
  entry.values.insert(entry.values.end(), values.begin(), values.end());
  entry.rows += rows;
}

void VisionTaps::Flush() {
  if (!taps_)
    return;
  for (const auto& name : order_) {
    const auto& entry = entries_.at(name);
    taps_->write(name, entry.values, entry.rows, entry.cols);
  }
  order_.clear();
  entries_.clear();
}

VisionFeatures EncodeVision(Runtime& rt, const VisionInput& image,
                            const CancellationCheck& cancelled,
                            VisionTaps& taps) {
  const int height = static_cast<int>(image.grid_h);
  const int width = static_cast<int>(image.grid_w);
  const int tokens = height * width;
  const std::string prefix = "model.visual.";
  auto x = rt.Linear(
      rt.Upload(image.patches, tokens, static_cast<int>(kPatchFloats)),
      prefix + "patch_embed.proj");
  taps.Add(rt, "vision.patch_embed", x);
  x = rt.VisionPosition(x, height, width);
  taps.Add(rt, "vision.embedding", x);
  const auto rope = rt.UploadFloat(VisionRopeTable(height, width), tokens, 72);
  // The residual stream of the 27 blocks stays in FP32 (the block internals
  // are BF16 as in the donor). The last blocks carry activations above 1e4 in
  // a few channels; rounding the stream to BF16 after every add cost the
  // merged image features most of their agreement with the FP32 reference
  // (docs/QUALITY.md, "Vision residual stream").
  x = rt.ToFloat(x);
  VisionFeatures output;
  for (int layer = 0; layer < kVisionLayers; ++layer) {
    Cancel(cancelled);
    const auto p = prefix + "blocks." + std::to_string(layer);
    const auto norm = rt.NormalizeFloat(x, Norm::kLayer, p + ".norm1");
    const auto qkv = rt.Linear(norm, p + ".attn.qkv");
    const auto q = rt.Rope(rt.Columns(qkv, 0, kVisionHidden), kVisionHeads,
                           kVisionHeadDim, rope, 1);
    const auto k = rt.Rope(rt.Columns(qkv, kVisionHidden, kVisionHidden),
                           kVisionHeads, kVisionHeadDim, rope, 1);
    const auto v = rt.Columns(qkv, 2 * kVisionHidden, kVisionHidden);
    x = rt.AddFloat(
        x, rt.Linear(rt.Attention(q, k, v, kVisionHeads, kVisionHeads,
                                  kVisionHeadDim),
                     p + ".attn.proj"));
    x = rt.AddFloat(
        x, rt.Linear(rt.Activate(rt.Linear(rt.NormalizeFloat(x, Norm::kLayer,
                                                             p + ".norm2"),
                                           p + ".mlp.linear_fc1"),
                                 Activation::kGeluTanh),
                     p + ".mlp.linear_fc2"));
    taps.AddFloat(rt, "vision.block." + std::to_string(layer), x);
    for (std::size_t index = 0; index < kDeepStackLayers.size(); ++index) {
      if (layer != kDeepStackLayers[index])
        continue;
      output.deep[index] = VisionMerge(
          rt, x, prefix + "deepstack_merger_list." + std::to_string(index),
          true);
      taps.Add(rt, "vision.deep." + std::to_string(index), output.deep[index]);
    }
  }
  output.embedded = VisionMerge(rt, x, prefix + "merger", false);
  taps.Add(rt, "vision.output", output.embedded);
  return output;
}

Matrix EncodeText(Runtime& rt, const Sequence& sequence,
                  std::span<const VisionFeatures> visuals,
                  const CancellationCheck& cancelled, const Taps* taps) {
  const std::string prefix = "model.language_model.";
  auto x = rt.Embed(rt.Weight(prefix + "embed_tokens.weight"), sequence.ids);
  const std::vector<int> image_positions(sequence.image_rows.begin(),
                                         sequence.image_rows.end());
  std::array<Matrix, 3> deep;
  if (!visuals.empty()) {
    std::vector<Matrix> embeds;
    for (const auto& v : visuals)
      embeds.push_back(v.embedded);
    x = rt.ReplaceRows(x, rt.Concat(embeds), image_positions, false);
    for (int i = 0; i < 3; ++i) {
      embeds.clear();
      for (const auto& v : visuals)
        embeds.push_back(v.deep[i]);
      deep[i] = rt.Concat(embeds);
    }
  }
  const auto rope =
      rt.UploadFloat(TextRopeTable(sequence.positions), x.rows, 128);
  // Causal: row i sees keys [0, i].
  std::vector<int> limits(x.rows);
  std::iota(limits.begin(), limits.end(), 1);
  Observe(rt, taps, "text.embedding", x);
  for (int layer = 0; layer < kTextLayers; ++layer) {
    Cancel(cancelled);
    const auto p = prefix + "layers." + std::to_string(layer);
    const auto norm = rt.Normalize(x, Norm::kRms, p + ".input_layernorm");
    const auto q = rt.Rope(rt.Normalize(rt.Linear(norm, p + ".self_attn.q_proj")
                                            .Reshape(x.rows * kTextHeads,
                                                     kHeadDim),
                                        Norm::kRms, p + ".self_attn.q_norm")
                               .Reshape(x.rows, kTextHeads * kHeadDim),
                           kTextHeads, kHeadDim, rope, 2);
    const auto k = rt.Rope(
        rt.Normalize(rt.Linear(norm, p + ".self_attn.k_proj")
                         .Reshape(x.rows * kTextKvHeads, kHeadDim),
                     Norm::kRms, p + ".self_attn.k_norm")
            .Reshape(x.rows, kTextKvHeads * kHeadDim),
        kTextKvHeads, kHeadDim, rope, 2);
    const auto v = rt.Linear(norm, p + ".self_attn.v_proj");
    x = rt.Add(x, rt.Linear(rt.Attention(q, k, v, kTextHeads, kTextKvHeads,
                                         kHeadDim, limits),
                            p + ".self_attn.o_proj"));
    const auto norm2 =
        rt.Normalize(x, Norm::kRms, p + ".post_attention_layernorm");
    x = rt.Add(x, rt.Linear(rt.SwiGlu(rt.Linear(norm2, p + ".mlp.gate_proj"),
                                      rt.Linear(norm2, p + ".mlp.up_proj")),
                            p + ".mlp.down_proj"));
    // Tap names follow the reference: text.block.N is the decoder layer's
    // output, the DeepStack add (layers 0-2, image rows) comes after it.
    Observe(rt, taps, "text.block." + std::to_string(layer), x);
    if (layer < 3 && !visuals.empty()) {
      x = rt.ReplaceRows(x, deep[layer], image_positions, true);
      Observe(rt, taps,
              "text.block." + std::to_string(layer) + ".post_deepstack", x);
    }
  }
  return x;
}

}  // namespace qwen3_vl_retrieval::engine

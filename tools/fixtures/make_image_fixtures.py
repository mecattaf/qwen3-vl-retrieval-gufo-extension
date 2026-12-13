#!/usr/bin/env python3
"""Generate the image-frontend fixtures for qwen3_vl_retrieval.

Run with the isolated interpreter of a Pillow 12.x / transformers 4.57.x
environment:

    python3 -I tools/fixtures/make_image_fixtures.py \
        --processor-dir <dir with preprocessor_config.json> \
        --out tests/fixtures/image

For every case it writes
  <name>.png     the source image
  <name>.rgb     the resized RGB bytes (Pillow, default bicubic) when small
  <name>.pv      pixel_values float32 LE (the processor with do_resize=False)
                 when small
and one line per case in cases.txt (fields documented below).  Large cases keep
only hashes and the first rows.  A second file, smart_resize.txt, holds 1000
random (height, width) pairs with transformers' smart_resize results.  A third,
alpha_table.txt, records the SHA-256 of the composited alpha table image.

Reference recipe (the model repository's qwen_vl_utils path):
  RGBA  -> white RGB image, paste(image, mask=alpha)      (Pillow integer blend)
  other -> convert("RGB")
  resize -> Image.resize((w, h)) with Pillow's default filter for RGB (bicubic)
  pixel_values -> Qwen3VLProcessor.image_processor(do_resize=False)
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

HEAD_ROWS = 4          # rows of resized RGB kept for large cases
PV_HEAD_FLOATS = 192   # leading pixel_values floats kept as hex
FULL_RGB_LIMIT = 80_000
FULL_PV_LIMIT = 100_000
FACTOR = 32


def round_by_factor(n, f):
    return round(n / f) * f


def smart_resize_reference(h, w, factor, min_pixels, max_pixels):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    return smart_resize(h, w, factor=factor, min_pixels=min_pixels,
                        max_pixels=max_pixels)


def to_rgb(img):
    if img.mode == "RGBA":
        white = Image.new("RGB", img.size, (255, 255, 255))
        white.paste(img, mask=img.split()[3])
        return white
    return img.convert("RGB")


def make_image(kind, w, h, rng):
    """Deterministic content: smooth fields, hard edges and a little noise."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    if kind == "noise":
        a = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    elif kind == "gradnoise":
        base = np.stack([xx / max(w - 1, 1) * 255, yy / max(h - 1, 1) * 255,
                         (xx + yy) / max(w + h - 2, 1) * 255], axis=-1)
        # sparse sparkle noise keeps the PNG small while still exercising rounding
        sparkle = (rng.random((h, w, 1)) < 0.05) * rng.normal(0, 40, size=(h, w, 3))
        a = np.clip(base + sparkle, 0, 255).astype(np.uint8)
    elif kind == "edges":
        a = np.zeros((h, w, 3), np.uint8)
        a[...] = (30, 60, 200)
        a[h // 5: 3 * h // 5, w // 7: 5 * w // 7] = (250, 240, 10)
        a[h // 2:, : w // 3] = (0, 0, 0)
        a[:, 3 * w // 4: 3 * w // 4 + max(1, w // 64)] = (255, 255, 255)
        for i in range(0, min(h, w), 7):
            a[min(i, h - 1), :] = (255, 0, 0)
    elif kind == "stripes":
        a = np.zeros((h, w, 3), np.uint8)
        a[(xx.astype(int) // 3) % 2 == 0] = (255, 255, 255)
        a[(yy.astype(int) // 5) % 2 == 0, 1] = 40
    else:
        raise ValueError(kind)
    return Image.fromarray(a, "RGB")


def make_rgba(w, h, rng):
    base = make_image("gradnoise", w, h, rng)
    alpha = np.clip(np.add.outer(np.arange(h) * 255 // max(h - 1, 1),
                                 np.arange(w) * 255 // max(w - 1, 1)) // 2, 0, 255)
    alpha[: h // 4, : w // 4] = 0
    alpha[h - h // 4:, w - w // 4:] = 255
    rgba = np.dstack([np.asarray(base), alpha.astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)

    from transformers import AutoProcessor
    try:
        proc = AutoProcessor.from_pretrained(args.processor_dir, local_files_only=True)
        ip = proc.image_processor
        ip_origin = "Qwen3VLProcessor.image_processor"
    except Exception as exc:  # processor needs the tokenizer files too
        from transformers import AutoImageProcessor
        ip = AutoImageProcessor.from_pretrained(args.processor_dir, local_files_only=True)
        ip_origin = "AutoImageProcessor (processor load failed: %s)" % type(exc).__name__
    print("image processor:", type(ip).__name__, ip_origin, file=sys.stderr)
    print("Pillow", Image.__version__, file=sys.stderr)

    rng = np.random.default_rng(20261213)
    EMB_MAX = 1800 * 32 * 32
    RR_MAX = 1280 * 32 * 32
    # name, kind or rgba, width, height, min_pixels, max_pixels
    cases = [
        ("aligned_64x64", "noise", 64, 64, 4096, EMB_MAX),
        ("aligned_128x96", "gradnoise", 128, 96, 4096, EMB_MAX),
        ("aligned_96x160_edges", "edges", 96, 160, 4096, EMB_MAX),
        ("enlarge_50x40", "gradnoise", 50, 40, 4096, EMB_MAX),
        ("enlarge_100x70_stripes", "stripes", 100, 70, 4096, EMB_MAX),
        ("enlarge_33x31", "noise", 33, 31, 4096, EMB_MAX),
        ("round_333x211", "gradnoise", 333, 211, 4096, EMB_MAX),
        ("shrink_640x480", "gradnoise", 640, 480, 4096, 24 * 1024),
        ("shrink_500x375_edges", "edges", 500, 375, 4096, 12 * 1024),
        ("shrink_300x900_sparkle", "gradnoise", 300, 900, 4096, 32 * 1024),
        ("shrink_1000x667_stripes", "stripes", 1000, 667, 4096, 40 * 1024),
        ("ratio_1024x128", "gradnoise", 1024, 128, 4096, EMB_MAX),
        ("ratio_128x1000", "edges", 128, 1000, 4096, EMB_MAX),
        ("ratio_1600x200", "gradnoise", 1600, 200, 4096, 30 * 1024),
        ("rgba_96x64", "rgba", 96, 64, 4096, EMB_MAX),
        ("rgba_shrink_400x300", "rgba", 400, 300, 4096, 16 * 1024),
        ("large_2200x1100_edges", "edges", 2200, 1100, 4096, EMB_MAX),
        ("large_rerank_3000x2000_edges", "edges", 3000, 2000, 4096, RR_MAX),
    ]

    lines = []
    for name, kind, w, h, minp, maxp in cases:
        img = make_rgba(w, h, rng) if kind == "rgba" else make_image(kind, w, h, rng)
        img.save(os.path.join(out, name + ".png"), optimize=True)
        # the PNG on disk is the source of truth: reload it
        src = Image.open(os.path.join(out, name + ".png"))
        src.load()
        rgb = to_rgb(src)
        rh, rw = smart_resize_reference(h, w, FACTOR, minp, maxp)
        resized = rgb if (rw, rh) == rgb.size else rgb.resize((rw, rh))
        rgb_bytes = resized.tobytes()
        if len(rgb_bytes) <= FULL_RGB_LIMIT:
            with open(os.path.join(out, name + ".rgb"), "wb") as f:
                f.write(rgb_bytes)
            has_rgb = 1
        else:
            has_rgb = 0
        head = rgb_bytes[: HEAD_ROWS * rw * 3].hex()
        # pixel_values from the processor, resize disabled
        res = ip(images=[resized], do_resize=False, return_tensors="np")
        pv = np.ascontiguousarray(res["pixel_values"], dtype="<f4")
        grid = [int(v) for v in res["image_grid_thw"][0]]
        assert grid == [1, rh // 16, rw // 16], (grid, rh, rw)
        assert pv.shape == (grid[1] * grid[2], 1536), pv.shape
        pv_bytes = pv.tobytes()
        if len(pv_bytes) <= FULL_PV_LIMIT:
            with open(os.path.join(out, name + ".pv"), "wb") as f:
                f.write(pv_bytes)
            has_pv = 1
        else:
            has_pv = 0
        pv_head = pv.reshape(-1)[:PV_HEAD_FLOATS].tobytes().hex()
        # fields: name src_w src_h min_pixels max_pixels resized_h resized_w
        # has_rgb rgb_sha256 has_pv pv_sha256 grid_h grid_w rgb_head pv_head
        lines.append(" ".join(str(v) for v in (
            name, w, h, minp, maxp, rh, rw, has_rgb, sha(rgb_bytes), has_pv,
            sha(pv_bytes), grid[1], grid[2], head, pv_head)))
        print("%-32s %5dx%-5d -> %4dx%-4d rgb=%d pv=%d" %
              (name, w, h, rw, rh, has_rgb, has_pv), file=sys.stderr)

    with open(os.path.join(out, "cases.txt"), "w") as f:
        f.write("# name src_w src_h min_pixels max_pixels resized_h resized_w has_rgb "
                "rgb_sha256 has_pv pv_sha256 grid_h grid_w rgb_head_hex pv_head_hex\n")
        f.write("\n".join(lines) + "\n")

    # Alpha table: every (colour value, alpha) pair on each channel.
    xs = np.arange(256, dtype=np.uint8)
    cols = np.stack([np.tile(xs, (256, 1)),
                     np.tile((xs.astype(int) + 85) % 256, (256, 1)),
                     np.tile((xs.astype(int) + 170) % 256, (256, 1))], axis=-1).astype(np.uint8)
    alpha = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 256, axis=1)
    rgba = Image.fromarray(np.dstack([cols, alpha]), "RGBA")
    rgba.save(os.path.join(out, "alpha_table.png"), optimize=True)
    comp = to_rgb(Image.open(os.path.join(out, "alpha_table.png")))
    with open(os.path.join(out, "alpha_table.txt"), "w") as f:
        f.write("256 256 %s\n" % sha(comp.tobytes()))

    # pixel_values mapping of every byte value (one 64x64 image holds all 256).
    # (covered by aligned_64x64 only when noise has every value; use a ramp)
    ramp = np.arange(64 * 64 * 3, dtype=np.uint32).reshape(64, 64, 3) % 256
    ramp_img = Image.fromarray(ramp.astype(np.uint8), "RGB")
    ramp_img.save(os.path.join(out, "ramp_64x64.png"), optimize=True)
    res = ip(images=[Image.open(os.path.join(out, "ramp_64x64.png")).convert("RGB")],
             do_resize=False, return_tensors="np")
    pv = np.ascontiguousarray(res["pixel_values"], dtype="<f4")
    with open(os.path.join(out, "ramp_64x64.pv"), "wb") as f:
        f.write(pv.tobytes())

    # smart_resize reference: 1000 random sizes (plus the fixed edge pairs).
    pairs = [(1, 1), (31, 31), (32, 32), (50, 40), (4096, 1), (1, 4096), (17, 3400),
             (3400, 17), (64, 64), (1000, 1000), (6000, 6000), (100, 20000), (20000, 100),
             (45, 45), (48, 16), (80, 48), (112, 48), (16, 48)]
    gen = np.random.default_rng(7)
    while len(pairs) < 1000:
        mode = gen.integers(0, 4)
        if mode == 0:
            h, w = (int(v) for v in gen.integers(1, 5000, size=2))
        elif mode == 1:
            h, w = (int(v) for v in gen.integers(1, 400, size=2))
        elif mode == 2:
            h = int(gen.integers(10, 3000))
            w = max(1, int(h * float(np.exp(gen.uniform(-5.3, 5.3)))))
        else:
            h, w = (int(v) * 32 + int(d) for v, d in
                    zip(gen.integers(1, 120, size=2), gen.integers(-1, 2, size=2)))
        pairs.append((max(h, 1), max(w, 1)))
    rows = []
    for (h, w) in pairs[:1000]:
        for label, minp, maxp in (("emb", 4096, 1800 * 1024), ("rr", 4096, 1280 * 1024)):
            try:
                rh, rw = smart_resize_reference(h, w, FACTOR, minp, maxp)
                rows.append("%s %d %d %d %d %d %d" % (label, h, w, minp, maxp, rh, rw))
            except ValueError:
                rows.append("%s %d %d %d %d error error" % (label, h, w, minp, maxp))
    with open(os.path.join(out, "smart_resize.txt"), "w") as f:
        f.write("# kind height width min_pixels max_pixels result_height result_width"
                " (error = ValueError, aspect ratio above 200)\n")
        f.write("\n".join(rows) + "\n")

    meta = {"pillow": Image.__version__, "numpy": np.__version__, "image_processor": ip_origin,
            "processor_class": type(ip).__name__}
    import transformers
    meta["transformers"] = transformers.__version__
    with open(os.path.join(out, "PROVENANCE.json"), "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()

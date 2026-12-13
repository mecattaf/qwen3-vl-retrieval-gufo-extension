#!/usr/bin/env python3
"""Draw the eight fixed test images, procedurally and deterministically.

No downloaded content: gradients, shapes, checkerboards and text in Pillow's
built-in font. Run with Pillow 12.x:

    python -I tools/reference/make_images.py [--out tests/fixtures/cases/images]

Tier A images are 32-pixel aligned and inside the pixel bounds (no resize on
either side). Tier B images need the resizer (smart_resize changes the size).
"""
import argparse
import hashlib
import os

from PIL import Image, ImageDraw, ImageFont

# name -> (width, height, mode, tier)
SPECS = {
    "grad_224x224": (224, 224, "RGB", "A"),
    "shapes_448x320": (448, 320, "RGB", "A"),
    "checker_96x64": (96, 64, "RGB", "A"),
    "text_640x480": (640, 480, "RGB", "A"),
    "alpha_256x256": (256, 256, "RGBA", "A"),
    "scene_500x375": (500, 375, "RGB", "B"),
    "stripes_1000x667": (1000, 667, "RGB", "B"),
    "tiny_50x40": (50, 40, "RGB", "B"),
}


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def gradient(w, h):
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = (x * 255 // (w - 1), y * 255 // (h - 1), (x + y) * 255 // (w + h - 2))
    d = ImageDraw.Draw(img)
    d.ellipse((w // 4, h // 4, 3 * w // 4, 3 * h // 4), outline=(255, 255, 255), width=4)
    return img


def shapes(w, h):
    img = Image.new("RGB", (w, h), (245, 240, 225))
    d = ImageDraw.Draw(img)
    d.rectangle((20, 20, 180, 140), fill=(200, 40, 40), outline=(0, 0, 0), width=3)
    d.ellipse((220, 30, 400, 200), fill=(40, 90, 200), outline=(0, 0, 0), width=3)
    d.polygon([(60, 300), (140, 170), (220, 300)], fill=(40, 160, 70), outline=(0, 0, 0))
    d.line((0, h - 1, w - 1, 0), fill=(20, 20, 20), width=5)
    d.arc((250, 200, 430, 310), 0, 270, fill=(120, 40, 160), width=6)
    return img


def checker(w, h, cell=8):
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            on = ((x // cell) + (y // cell)) % 2 == 0
            px[x, y] = (230, 230, 230) if on else (30, 30, 120)
    return img


def text_image(w, h):
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle((10, 10, w - 11, h - 11), outline=(0, 0, 0), width=3)
    d.text((40, 40), "QUARTERLY REPORT", fill=(0, 0, 0), font=font(48))
    d.text((40, 120), "Revenue grew 12 percent", fill=(180, 0, 0), font=font(32))
    d.text((40, 180), "Cats, dogs and birds", fill=(0, 0, 160), font=font(32))
    for i in range(5):
        d.rectangle((40 + i * 100, 400 - 40 * (i + 1), 120 + i * 100, 400), fill=(0, 100 + 30 * i, 80))
    return img


def alpha_image(w, h):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = (255, 64, 64, 255 * x // (w - 1))  # horizontal alpha ramp
    d = ImageDraw.Draw(img)
    d.ellipse((64, 64, 192, 192), fill=(30, 60, 220, 255))
    d.rectangle((0, 0, 40, 40), fill=(0, 200, 0, 0))  # fully transparent corner
    return img


def scene(w, h):
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h // 2):  # sky
        t = y / (h // 2)
        d.line((0, y, w, y), fill=(int(90 + 120 * t), int(150 + 80 * t), 255))
    d.rectangle((0, h // 2, w, h), fill=(60, 140, 60))
    d.ellipse((380, 30, 460, 110), fill=(255, 220, 40))
    d.rectangle((150, 170, 330, 300), fill=(170, 90, 50), outline=(0, 0, 0), width=3)
    d.polygon([(130, 170), (240, 90), (350, 170)], fill=(120, 30, 30), outline=(0, 0, 0))
    d.rectangle((220, 230, 262, 300), fill=(60, 40, 20))
    d.text((20, 340), "HOUSE", fill=(255, 255, 255), font=font(24))
    return img


def stripes(w, h):
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            band = ((x + y) // 40) % 3
            px[x, y] = ((220, 60, 60), (240, 200, 50), (50, 120, 220))[band]
    d = ImageDraw.Draw(img)
    d.text((300, 300), "STRIPES", fill=(255, 255, 255), font=font(64))
    return img


def tiny(w, h):
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle((5, 5, 44, 34), fill=(255, 140, 0), outline=(0, 0, 0))
    d.ellipse((15, 10, 35, 30), fill=(0, 0, 0))
    return img


DRAW = {
    "grad_224x224": gradient,
    "shapes_448x320": shapes,
    "checker_96x64": checker,
    "text_640x480": text_image,
    "alpha_256x256": alpha_image,
    "scene_500x375": scene,
    "stripes_1000x667": stripes,
    "tiny_50x40": tiny,
}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "tests", "fixtures", "cases", "images"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, (w, h, mode, tier) in SPECS.items():
        img = DRAW[name](w, h)
        assert img.size == (w, h) and img.mode == mode, name
        path = os.path.join(args.out, name + ".png")
        img.save(path, format="PNG", optimize=False, compress_level=9)
        print(f"{name}.png {w}x{h} {mode} tier {tier} sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()

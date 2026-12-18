"""Create a small synthetic dataset in the DeepSolarEye filename format.

Use it to check your setup end-to-end before downloading the real 45k-image dataset:
  python make_dummy_data.py --out data/dummy --n 400
  python train.py --data_dir data/dummy --arch baseline --epochs 2 --no_pretrained
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw


def make_panel(rng, w=192, h=128):
    img = Image.new("RGB", (w, h), (20, 35, 90))
    d = ImageDraw.Draw(img)
    for x in range(0, w, 24):   # cell grid
        d.line([(x, 0), (x, h)], fill=(160, 170, 190), width=1)
    for y in range(0, h, 24):
        d.line([(0, y), (w, y)], fill=(160, 170, 190), width=1)
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    colors = [(150, 90, 60), (130, 110, 80), (140, 140, 140)]  # red, brown, gray dust
    for _ in range(rng.integers(0, 10)):
        cx, cy, rx, ry = rng.integers(0, w), rng.integers(0, h), rng.integers(5, 40), rng.integers(5, 30)
        box = [cx - rx, cy - ry, cx + rx, cy + ry]
        d.ellipse(box, fill=colors[rng.integers(0, 3)])
        md.ellipse(box, fill=255)
    coverage = np.asarray(mask).mean() / 255
    return img, coverage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dummy")
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(args.n):
        img, cov = make_panel(rng)
        loss = float(np.clip(cov * 0.9 + rng.normal(0, 0.02), 0, 1))
        irr = float(rng.uniform(0.005, 0.02))
        day = 10 + i % 8                        # 8 different days -> day-wise split works
        hh, mm, ss = 9 + (i // 8) % 8, i % 60, (i * 5) % 60
        name = f"solar_Mon_Jun_{day}_{hh}__{mm}__{ss}_2017_L_{loss:.6f}_I_{irr:.6f}.jpg"
        img.save(os.path.join(args.out, name), quality=90)
    print(f"Wrote {args.n} synthetic images to {args.out}")


if __name__ == "__main__":
    main()

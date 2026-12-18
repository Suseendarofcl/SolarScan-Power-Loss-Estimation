"""Generate Grad-CAM soiling heatmaps.

  # one image
  python gradcam.py --ckpt runs/efficientnet_b0/best_model.pt --image path/to/panel.jpg

  # N test images spanning low to high loss (good for the report)
  python gradcam.py --ckpt runs/efficientnet_b0/best_model.pt --from_test 8
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.gradcam import GradCAM, overlay_heatmap
from src.inference import decision_label, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", help="Single image to explain")
    ap.add_argument("--irradiance", type=float, default=None, help="Optional irradiance for --image")
    ap.add_argument("--from_test", type=int, default=0, help="Explain N test images from low to high loss")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    model, meta = load_checkpoint(args.ckpt, "cpu")  # Grad-CAM is light, CPU is fine
    cam_fn = GradCAM(model)
    out = args.out_dir or os.path.join(os.path.dirname(args.ckpt), "gradcam")
    os.makedirs(out, exist_ok=True)

    if args.image:
        img = Image.open(args.image)
        cam, pred = cam_fn(img, meta, args.irradiance)
        path = os.path.join(out, "gradcam_" + os.path.splitext(os.path.basename(args.image))[0] + ".png")
        overlay_heatmap(img, cam).save(path)
        print(f"Predicted loss {pred:.1f}% -> {decision_label(pred)} | saved {path}")

    if args.from_test:
        test = pd.read_csv(os.path.join(os.path.dirname(args.ckpt), "test.csv")).sort_values("loss")
        picks = test.iloc[np.linspace(0, len(test) - 1, args.from_test).astype(int)]
        fig, axes = plt.subplots(2, len(picks), figsize=(3 * len(picks), 5.6))
        axes = np.array(axes).reshape(2, -1)
        for k, (_, row) in enumerate(picks.iterrows()):
            img = Image.open(row["path"]).convert("RGB")
            cam, pred = cam_fn(img, meta, row["irradiance"])
            axes[0, k].imshow(img); axes[0, k].set_title(f"Actual {row['loss']:.1f}%", fontsize=9)
            axes[1, k].imshow(overlay_heatmap(img, cam))
            axes[1, k].set_title(f"Pred {pred:.1f}%\n{decision_label(pred)}", fontsize=9)
            for a in axes[:, k]:
                a.axis("off")
        fig.suptitle("Grad-CAM: regions driving predicted power loss", fontsize=12)
        fig.tight_layout()
        path = os.path.join(out, "gradcam_grid.png")
        fig.savefig(path, dpi=150); plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()

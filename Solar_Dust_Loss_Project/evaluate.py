"""Evaluate one or more trained models on their held-out test set.

  python evaluate.py --ckpt runs/efficientnet_b0/best_model.pt
  python evaluate.py --ckpt runs/baseline/best_model.pt runs/efficientnet_b0/best_model.pt runs/mobilenet_v3/best_model.pt

Per model (saved next to the checkpoint):
  metrics.json, predictions.csv, pred_vs_actual.png, error_hist.png, decision_confusion.png
With several checkpoints, also: results/model_comparison.csv
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import DECISIONS
from src.dataset import SolarDataset
from src.inference import decision_index, load_checkpoint
from src.model import count_params
from src.utils import get_device


def regression_metrics(y, p):
    err = p - y
    ss_res, ss_tot = np.sum(err ** 2), np.sum((y - y.mean()) ** 2)
    return {"MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")}


@torch.no_grad()
def predict(model, meta, df, device, batch_size):
    ds = SolarDataset(df, meta["img_size"], False, meta["irr_mean"], meta["irr_std"])
    preds = []
    for img, irr, _ in tqdm(DataLoader(ds, batch_size=batch_size), desc="predict", leave=False):
        preds.append(model(img.to(device), irr.to(device)).clamp(0, 1).cpu().numpy().ravel())
    return np.concatenate(preds) * 100.0


def cpu_latency_ms(model, img_size, runs=20):
    """Single-image CPU inference time - shows suitability for low-power devices."""
    model = model.cpu().eval()
    x, irr = torch.randn(1, 3, img_size, img_size), torch.zeros(1, 1)
    with torch.no_grad():
        for _ in range(3):
            model(x, irr)
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x, irr)
    return (time.perf_counter() - t0) / runs * 1000


def plot_all(y, p, name, out):
    lim = max(y.max(), p.max()) * 1.05
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, p, s=4, alpha=0.3)
    ax.plot([0, lim], [0, lim], "r--", lw=1, label="perfect prediction")
    ax.set(xlabel="Actual power loss (%)", ylabel="Predicted power loss (%)",
           title=f"{name}: predicted vs actual", xlim=(0, lim), ylim=(0, lim))
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(out, "pred_vs_actual.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(p - y, bins=60)
    ax.axvline(0, color="r", ls="--", lw=1)
    ax.set(xlabel="Prediction error (% points)", ylabel="Count", title=f"{name}: error distribution")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(out, "error_hist.png"), dpi=150); plt.close(fig)


def plot_confusion(cm, name, out):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), DECISIONS, rotation=20); ax.set_yticks(range(3), DECISIONS)
    ax.set(xlabel="Predicted decision", ylabel="True decision", title=f"{name}: cleaning decisions")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(out, "decision_confusion.png"), dpi=150); plt.close(fig)


def evaluate(ckpt_path, device, batch_size, test_csv=None):
    out = os.path.dirname(ckpt_path)
    model, meta = load_checkpoint(ckpt_path, device)
    df = pd.read_csv(test_csv or os.path.join(out, "test.csv"))
    name = os.path.basename(os.path.normpath(out))  # run folder name, e.g. effnet_v2
    print(f"\nEvaluating {name} on {len(df):,} test images")

    y = df["loss"].to_numpy()
    p = predict(model, meta, df, device, batch_size)
    m = regression_metrics(y, p)

    true_d = np.array([decision_index(v) for v in y])
    pred_d = np.array([decision_index(v) for v in p])
    cm = np.zeros((3, 3), dtype=int)
    for t, q in zip(true_d, pred_d):
        cm[t, q] += 1
    m["decision_accuracy"] = float((true_d == pred_d).mean())
    m["params"] = count_params(model)
    m["size_mb"] = round(os.path.getsize(ckpt_path) / 1e6, 2)
    m["cpu_ms_per_image"] = round(cpu_latency_ms(model, meta["img_size"]), 1)

    df = df.assign(predicted_loss=p, true_decision=[DECISIONS[i] for i in true_d],
                   predicted_decision=[DECISIONS[i] for i in pred_d])
    df.to_csv(os.path.join(out, "predictions.csv"), index=False)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    plot_all(y, p, name, out)
    plot_confusion(cm, name, out)

    print(f"  MAE {m['MAE']:.2f}% | RMSE {m['RMSE']:.2f}% | R2 {m['R2']:.3f} | "
          f"decision acc {m['decision_accuracy'] * 100:.1f}% | "
          f"{m['size_mb']} MB | {m['cpu_ms_per_image']} ms/img on CPU")
    return {"model": name, "arch": meta["arch"], "irradiance": meta["use_irradiance"], **m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="One or more best_model.pt files")
    ap.add_argument("--test_csv", default=None, help="Override test set (default: test.csv beside ckpt)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
    args = ap.parse_args()

    device, device_name = get_device(args.device)
    print(f"Device: {device_name}")
    ckpts = [c for c in args.ckpt if os.path.exists(c) or print(f"[skip] not found: {c}")]
    rows = [evaluate(c, device, args.batch_size, args.test_csv) for c in ckpts]
    if len(rows) > 1:
        os.makedirs("results", exist_ok=True)
        comp = pd.DataFrame(rows)
        comp.to_csv("results/model_comparison.csv", index=False)
        print("\nModel comparison (saved to results/model_comparison.csv):")
        print(comp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()

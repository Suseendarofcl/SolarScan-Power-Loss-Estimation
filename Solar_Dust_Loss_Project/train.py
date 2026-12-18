"""Train a power-loss regressor on the DeepSolarEye dataset.

Examples
--------
  # main model (pretrained EfficientNet-B0 + irradiance)
  python train.py --data_dir data/PanelImages --arch efficientnet_b0

  # baseline CNN from scratch, for comparison
  python train.py --data_dir data/PanelImages --arch baseline

  # fast run on a laptop CPU (subset + smaller images)
  python train.py --data_dir data/PanelImages --arch mobilenet_v3 --quick
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import ARCHS
from src.dataset import SolarDataset, build_index, split_by_day
from src.model import SoilingRegressor, count_params
from src.utils import get_device, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train solar panel soiling power-loss regressor")
    p.add_argument("--data_dir", required=True, help="Folder containing the dataset images")
    p.add_argument("--arch", default="efficientnet_b0", choices=ARCHS)
    p.add_argument("--no_irradiance", action="store_true", help="Image-only model (ablation)")
    p.add_argument("--no_pretrained", action="store_true", help="Do not load ImageNet weights")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5, help="Early-stopping patience (epochs)")
    p.add_argument("--max_samples", type=int, default=None, help="Use at most N training images")
    p.add_argument("--quick", action="store_true", help="CPU-friendly: 3000 images, 160px, 5 epochs")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--run_name", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_abs_err, n = 0.0, 0.0, 0
    with torch.set_grad_enabled(training):
        for img, irr, y in tqdm(loader, desc="train" if training else "val", leave=False):
            img, irr, y = img.to(device), irr.to(device), y.to(device)
            pred = model(img, irr)
            loss = criterion(pred, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            b = y.size(0)
            total_loss += loss.item() * b
            total_abs_err += (pred.detach().clamp(0, 1) - y).abs().sum().item()
            n += b
    return total_loss / n, total_abs_err / n * 100.0  # (loss, MAE in % points)


def plot_history(hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["epoch"], hist["train_loss"], label="train")
    ax[0].plot(hist["epoch"], hist["val_loss"], label="validation")
    ax[0].set(title="Loss (Smooth L1)", xlabel="Epoch")
    ax[1].plot(hist["epoch"], hist["train_mae"], label="train")
    ax[1].plot(hist["epoch"], hist["val_mae"], label="validation")
    ax[1].set(title="MAE (% power loss)", xlabel="Epoch")
    for a in ax:
        a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    args = parse_args()
    if args.quick:
        args.max_samples = args.max_samples or 3000
        args.img_size = min(args.img_size, 160)
        args.epochs = min(args.epochs, 5)
    set_seed(args.seed)
    device, device_name = get_device(args.device)
    print(f"Device: {device_name}")

    # ---------- data ----------
    df = build_index(args.data_dir)
    print(f"Found {len(df):,} images | loss range {df.loss.min():.1f}-{df.loss.max():.1f}%")
    train_df, val_df, test_df = split_by_day(df, seed=args.seed)
    if args.max_samples:
        train_df = train_df.sample(min(len(train_df), args.max_samples), random_state=args.seed)
        val_df = val_df.sample(min(len(val_df), max(args.max_samples // 4, 200)), random_state=args.seed)
    print(f"Split (by day): train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}")

    irr_mean, irr_std = float(train_df.irradiance.mean()), float(train_df.irradiance.std())
    use_irr = not args.no_irradiance
    pin = device.type == "cuda"
    train_dl = DataLoader(SolarDataset(train_df, args.img_size, True, irr_mean, irr_std),
                          batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=pin)
    val_dl = DataLoader(SolarDataset(val_df, args.img_size, False, irr_mean, irr_std),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=pin)

    # ---------- model ----------
    model = SoilingRegressor(args.arch, pretrained=not args.no_pretrained, use_irradiance=use_irr).to(device)
    print(f"Model: {args.arch} | irradiance: {use_irr} | params: {count_params(model):,}")
    criterion = nn.SmoothL1Loss(beta=0.05)  # robust to the few extreme-loss samples
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay, foreach=False)  # foreach=False: DirectML-safe
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_name = args.run_name or f"{args.arch}{'' if use_irr else '_noirr'}"
    out = os.path.join(args.out_dir, run_name)
    os.makedirs(out, exist_ok=True)
    train_df.to_csv(os.path.join(out, "train.csv"), index=False)
    val_df.to_csv(os.path.join(out, "val.csv"), index=False)
    test_df.to_csv(os.path.join(out, "test.csv"), index=False)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(args), "device": device_name}, f, indent=2)

    # ---------- training loop ----------
    hist, best_mae, bad_epochs = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_mae = run_epoch(model, train_dl, device, criterion, optimizer)
        va_loss, va_mae = run_epoch(model, val_dl, device, criterion)
        scheduler.step()
        hist.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss, train_mae=tr_mae, val_mae=va_mae))
        print(f"Epoch {epoch:02d}/{args.epochs} | train MAE {tr_mae:5.2f}% | "
              f"val MAE {va_mae:5.2f}% | {time.time() - t0:.0f}s")

        if va_mae < best_mae:
            best_mae, bad_epochs = va_mae, 0
            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arch": args.arch, "use_irradiance": use_irr, "img_size": args.img_size,
                "irr_mean": irr_mean, "irr_std": irr_std,
                "best_val_mae": best_mae, "epoch": epoch,
            }, os.path.join(out, "best_model.pt"))
            print(f"  -> saved best model (val MAE {best_mae:.2f}%)")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping: no improvement for {args.patience} epochs.")
                break

    hist_df = pd.DataFrame(hist)
    hist_df.to_csv(os.path.join(out, "history.csv"), index=False)
    plot_history(hist_df, os.path.join(out, "training_curves.png"))
    print(f"\nDone. Best val MAE {best_mae:.2f}% | outputs in {out}")
    print(f"Next: python evaluate.py --ckpt {os.path.join(out, 'best_model.pt')}")


if __name__ == "__main__":
    main()

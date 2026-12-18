"""DeepSolarEye (PV-Net) dataset loading.

Each image filename encodes its labels, e.g.
    solar_Fri_Jun_16_10__0__11_2017_L_0.906153208302_I_0.0108333333333.jpg
      timestamp -> Fri Jun 16 2017 10:00:11
      L         -> power loss
      I         -> solar irradiance

Splitting is done by DAY, not randomly. Images are captured every 5 seconds,
so a random split would put near-identical frames in train and test and give
falsely high scores.
"""
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from src.config import IMAGENET_MEAN, IMAGENET_STD

LABEL_RE = re.compile(r"_L_([0-9.eE+-]+)_I_([0-9.eE+-]+)\.(?:jpe?g|png)$", re.IGNORECASE)
DATE_RE = re.compile(r"solar_\w{3}_(\w{3})_(\d{1,2})_(\d{1,2})__(\d{1,2})__(\d{1,2})_(\d{4})")


def parse_filename(name: str):
    """Return (loss, irradiance, timestamp|None) or None if not a dataset image."""
    m = LABEL_RE.search(name)
    if not m:
        return None
    ts = None
    d = DATE_RE.search(name)
    if d:
        mon, day, hh, mm, ss, yr = d.groups()
        try:
            ts = datetime.strptime(f"{mon} {day} {yr} {hh}:{mm}:{ss}", "%b %d %Y %H:%M:%S")
        except ValueError:
            ts = None
    return float(m.group(1)), float(m.group(2)), ts


def build_index(data_dir: str) -> pd.DataFrame:
    """Scan data_dir recursively and return a DataFrame of path / loss(%) / irradiance / timestamp."""
    rows = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            parsed = parse_filename(f)
            if parsed:
                loss, irr, ts = parsed
                rows.append({"path": os.path.join(root, f), "loss": loss,
                             "irradiance": irr, "timestamp": ts})
    if not rows:
        raise FileNotFoundError(
            f"No labelled images found in '{data_dir}'. Expected filenames like "
            "'solar_..._L_<loss>_I_<irradiance>.jpg'. Check the --data_dir path."
        )
    df = pd.DataFrame(rows)
    # The dataset stores loss as a fraction (0-1). Convert to percent.
    if df["loss"].max() <= 1.0:
        df["loss"] = df["loss"] * 100.0
    df["loss"] = df["loss"].clip(0, 100)
    return df.sort_values("path").reset_index(drop=True)


def split_by_day(df: pd.DataFrame, val_frac=0.15, test_frac=0.15, seed=42):
    """Assign whole days to train / val / test so no day appears in two splits."""
    if df["timestamp"].isna().any():
        print("[warning] Some filenames have no timestamp - falling back to a random split.")
        idx = np.random.default_rng(seed).permutation(len(df))
        n_test, n_val = int(len(df) * test_frac), int(len(df) * val_frac)
        return (df.iloc[idx[n_test + n_val:]].reset_index(drop=True),
                df.iloc[idx[n_test:n_test + n_val]].reset_index(drop=True),
                df.iloc[idx[:n_test]].reset_index(drop=True))

    days = df["timestamp"].dt.date
    unique_days = np.array(sorted(days.unique()))
    np.random.default_rng(seed).shuffle(unique_days)
    counts = days.value_counts()

    test_days, val_days, acc = set(), set(), 0
    for d in unique_days:
        if acc < test_frac * len(df):
            test_days.add(d)
        elif acc < (test_frac + val_frac) * len(df):
            val_days.add(d)
        else:
            break
        acc += counts[d]

    test = df[days.isin(test_days)]
    val = df[days.isin(val_days)]
    train = df[~days.isin(test_days | val_days)]
    return (train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))


def get_transforms(img_size: int, train: bool):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(5),
            T.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.1),  # simulate lighting changes
            *norm,
        ])
    return T.Compose([T.Resize((img_size, img_size)), *norm])


class SolarDataset(Dataset):
    """Returns (image, standardised irradiance [1], loss as fraction 0-1 [1])."""

    def __init__(self, df, img_size, train, irr_mean, irr_std):
        self.paths = df["path"].tolist()
        self.loss = df["loss"].to_numpy(np.float32) / 100.0
        self.irr = ((df["irradiance"].to_numpy(np.float32) - irr_mean) / (irr_std + 1e-8)).astype(np.float32)
        self.tf = get_transforms(img_size, train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return (self.tf(img),
                torch.tensor([self.irr[i]]),
                torch.tensor([self.loss[i]]))

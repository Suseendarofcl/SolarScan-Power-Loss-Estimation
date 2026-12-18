"""Loading a trained checkpoint and predicting on single images."""
import torch

from src.config import DECISION_THRESHOLDS, DECISIONS
from src.dataset import get_transforms
from src.model import SoilingRegressor


def decision_index(loss_pct, thresholds=DECISION_THRESHOLDS):
    low, high = thresholds
    return 0 if loss_pct < low else (1 if loss_pct < high else 2)


def decision_label(loss_pct):
    return DECISIONS[decision_index(loss_pct)]


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = SoilingRegressor(ckpt["arch"], pretrained=False, use_irradiance=ckpt["use_irradiance"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def prepare_inputs(pil_img, meta, irradiance=None, device="cpu"):
    x = get_transforms(meta["img_size"], train=False)(pil_img.convert("RGB")).unsqueeze(0).to(device)
    if irradiance is None or not meta["use_irradiance"]:
        irr_value = 0.0  # = training mean after standardising
    else:
        irr_value = (irradiance - meta["irr_mean"]) / (meta["irr_std"] + 1e-8)
    irr = torch.tensor([[irr_value]], dtype=torch.float32, device=device)
    return x, irr


@torch.no_grad()
def predict_image(model, meta, pil_img, irradiance=None, device="cpu"):
    """Return predicted power loss in percent (0-100)."""
    x, irr = prepare_inputs(pil_img, meta, irradiance, device)
    return float(model(x, irr).clamp(0, 1).item() * 100.0)

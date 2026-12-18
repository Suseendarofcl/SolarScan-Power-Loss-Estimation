"""Grad-CAM for the regression output.

Shows which regions of the panel image push the predicted power loss up,
i.e. a soiling heatmap learned without any hand-drawn masks.
"""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from src.inference import prepare_inputs


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.acts = None
        self.grads = None
        model.gradcam_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.acts = output
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.grads = grad

    def __call__(self, pil_img, meta, irradiance=None, device="cpu"):
        """Return (heatmap HxW in [0,1], predicted loss %)."""
        x, irr = prepare_inputs(pil_img, meta, irradiance, device)
        self.model.eval()
        self.model.zero_grad()
        with torch.enable_grad():
            out = self.model(x, irr)
            out.sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)           # importance of each channel
        cam = F.relu((weights * self.acts).sum(dim=1)).squeeze(0)     # weighted sum of feature maps
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, float(out.clamp(0, 1).item() * 100.0)


def overlay_heatmap(pil_img, cam, alpha=0.45):
    """Blend a [0,1] heatmap over the original image."""
    img = pil_img.convert("RGB")
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    colored = colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3]
    blended = (1 - alpha) * (np.asarray(img) / 255.0) + alpha * colored
    return Image.fromarray(np.uint8(np.clip(blended, 0, 1) * 255))

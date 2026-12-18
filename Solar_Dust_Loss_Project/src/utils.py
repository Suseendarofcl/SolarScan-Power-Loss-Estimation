"""Device selection and reproducibility helpers.

Device priority:
  1. torch.cuda  -> NVIDIA (CUDA) or AMD (ROCm builds also report as "cuda")
  2. DirectML    -> any DirectX 12 GPU on Windows (AMD / Intel / NVIDIA)
  3. Apple MPS
  4. CPU
Run `python -m src.utils` to see which device your machine will use.
"""
import random

import numpy as np
import torch


def get_device(prefer: str = "auto"):
    """Return (device, human_readable_name)."""
    if prefer == "cpu":
        return torch.device("cpu"), "CPU"

    if torch.cuda.is_available():
        backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        return torch.device("cuda"), f"{backend}: {torch.cuda.get_device_name(0)}"

    try:
        import torch_directml  # optional, Windows only

        if torch_directml.is_available():
            return torch_directml.device(), f"DirectML: {torch_directml.device_name(0)}"
    except Exception:
        pass

    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), "Apple MPS"

    return torch.device("cpu"), "CPU"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    device, name = get_device()
    print(f"PyTorch {torch.__version__}")
    print(f"Selected device: {name}")
    a = torch.randn(512, 512, device=device)
    print("Matrix multiply test OK:", tuple((a @ a).shape))

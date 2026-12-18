# Solar Panel Dust-Loss Estimation using Deep Learning

Predicts the **percentage of power lost to soiling** from a single RGB photo of a solar panel, highlights **where the dirt matters** with Grad-CAM, and turns the prediction into a **cleaning recommendation** (No action / Clean soon / Clean now).

Dataset: DeepSolarEye / PV-Net (45,754 labelled images).

---

## Project structure

```
solar-dust-loss/
├── src/
│   ├── config.py        # decision thresholds, constants
│   ├── dataset.py       # filename parsing, day-wise split, transforms
│   ├── model.py         # baseline CNN, EfficientNet-B0, MobileNetV3 + irradiance fusion
│   ├── inference.py     # load checkpoint, predict one image
│   ├── gradcam.py       # Grad-CAM for the regression output
│   └── utils.py         # auto device selection (ROCm / DirectML / CPU)
├── train.py             # training with early stopping
├── evaluate.py          # MAE, RMSE, R², decision accuracy, plots, model comparison
├── gradcam.py           # heatmaps for single images or a test-set grid
├── app.py               # Streamlit demo
├── make_dummy_data.py   # tiny synthetic dataset to test your setup
└── requirements.txt
```

---

## 1. Create a virtual environment (both machines)

Use **Python 3.11** (best compatibility with GPU builds of PyTorch). In VS Code, open the folder, then in the terminal:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

## 2. Install PyTorch

### PC (AMD Radeon GPU) — pick ONE

**Option A: AMD's ROCm PyTorch for Windows (fastest, if supported).**
Update to the latest AMD Adrenalin driver, then follow AMD's official "PyTorch on Windows" install guide for Radeon RX 9000 series GPUs. Once installed, `torch.cuda.is_available()` returns `True` and this project uses the GPU automatically.

**Option B: DirectML (simplest, works on any DirectX 12 GPU).**
```powershell
pip install torch-directml
```
This installs a compatible PyTorch version along with it.

### Laptop (no GPU) — CPU build
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Then, on both machines
```powershell
pip install torchvision          # skip if already installed in step above
pip install -r requirements.txt
python -m src.utils              # prints which device will be used
```
Expected on the PC: `Selected device: ROCm: ...` or `DirectML: ...`. On the laptop: `CPU`.

## 3. Test your setup with dummy data (2 minutes)

```powershell
python make_dummy_data.py --out data/dummy --n 400
python train.py --data_dir data/dummy --arch baseline --epochs 2 --no_pretrained --run_name smoke_test
python evaluate.py --ckpt runs/smoke_test/best_model.pt
```
If these run without errors, everything is installed correctly. Delete `runs/smoke_test` afterwards so it doesn't show up in the demo.

## 4. Download the real dataset

Download the **Solar Panel Soiling Image dataset** from the link on https://deep-solar-eye.github.io/ (Google Drive) and extract it into `data/`. Point `--data_dir` at the folder containing the `.jpg` files (it's searched recursively).

When training starts, check the printed line `loss range 0.0-xx%`. It should go up to roughly 90%. Labels are stored as fractions and converted to percent automatically.

## 5. Train (on the PC)

Run these four experiments. Together they give you a complete results table for the report:

```powershell
# 1. Baseline: simple CNN from scratch
python train.py --data_dir data/PanelImages --arch baseline

# 2. Proposed model: pretrained EfficientNet-B0 + irradiance
python train.py --data_dir data/PanelImages --arch efficientnet_b0

# 3. Lightweight model for phones / edge devices
python train.py --data_dir data/PanelImages --arch mobilenet_v3

# 4. Ablation: does irradiance help?
python train.py --data_dir data/PanelImages --arch efficientnet_b0 --no_irradiance
```

Each run saves to `runs/<name>/`: `best_model.pt`, `training_curves.png`, `history.csv`, the exact train/val/test splits, and `config.json`.

Useful flags: `--epochs 20`, `--batch_size 16` (if you run out of GPU memory), `--quick` (3,000 images at 160px, for CPU), `--num_workers 0` (if data loading errors occur on Windows).

## 6. Evaluate and compare

```powershell
python evaluate.py --ckpt runs/baseline/best_model.pt runs/efficientnet_b0/best_model.pt runs/mobilenet_v3/best_model.pt runs/efficientnet_b0_noirr/best_model.pt
```

Per model: `metrics.json`, `predictions.csv`, `pred_vs_actual.png`, `error_hist.png`, `decision_confusion.png`.
Combined: `results/model_comparison.csv` with MAE, RMSE, R², decision accuracy, parameter count, model size and CPU time per image.

## 7. Grad-CAM heatmaps

```powershell
python gradcam.py --ckpt runs/efficientnet_b0/best_model.pt --from_test 8
python gradcam.py --ckpt runs/efficientnet_b0/best_model.pt --image some_panel.jpg
```
`--from_test 8` makes a grid of 8 test images from low to high loss with their heatmaps, ready for your report.

## 8. Demo app (laptop or PC)

Copy the `runs/` folder from the PC to the laptop (only `best_model.pt` files are needed for the demo), then:

```powershell
streamlit run app.py
```
Upload a panel photo to see the predicted loss, the heatmap and the cleaning recommendation.

---

## Key design decisions (useful for the viva)

| Decision | Reason |
|---|---|
| **Split by day, not randomly** | Images are taken every 5 seconds. A random split puts near-identical frames in train and test and inflates scores. |
| **Regression, not classification** | Predicts the exact loss %, which is more useful for cost-based cleaning decisions than a category. |
| **Irradiance fusion** | The same dirt looks different in different light; irradiance helps separate real loss from lighting. Tested with an ablation run. |
| **Smooth L1 loss** | Less sensitive than MSE to the few very high-loss samples. |
| **Transfer learning** | ImageNet-pretrained features converge faster and generalise better than training from scratch (compared against the baseline). |
| **Grad-CAM** | Gives soiling localisation without any hand-drawn masks. |
| **MobileNetV3 option** | Small and fast enough for on-device use; CPU latency is measured in evaluation. |

Cleaning thresholds (5% and 15%) are set in `src/config.py`. Justify or adjust them in your report based on cleaning cost vs. the value of lost energy.

## Troubleshooting

- **DirectML error about an unsupported operator:** try `--num_workers 0` and a smaller `--batch_size`. If it persists, train with `--device cpu --quick`, or run the same commands on Google Colab (free GPU).
- **`No labelled images found`:** `--data_dir` points to the wrong folder.
- **Out of memory:** lower `--batch_size` to 16 or 8.

## Citation

S. Mehta, A. P. Azad, S. A. Chemmengath, V. Raykar and S. Kalyanaraman, "DeepSolarEye: Power Loss Prediction and Weakly Supervised Soiling Localization via Fully Convolutional Networks for Solar Panels," *2018 IEEE Winter Conference on Applications of Computer Vision (WACV)*, pp. 333–342.

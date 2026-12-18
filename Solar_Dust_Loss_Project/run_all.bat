@echo off
REM ==========================================================
REM  Overnight run: trains 4 tuned models, evaluates all of
REM  them, and makes Grad-CAM grids. Double-click or run:
REM      run_all.bat
REM  Logs go to the logs\ folder. Takes roughly 3-5 hours.
REM ==========================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
call .venv\Scripts\activate.bat
if not exist logs mkdir logs
if exist logs\ALL_DONE.txt del logs\ALL_DONE.txt

set DATA=data\solar\PanelImages
set OPTS=--data_dir %DATA% --weight_decay 1e-3 --epochs 10 --patience 3

echo [%date% %time%] Started > logs\progress.txt

echo [%time%] 1/4  EfficientNet-B0 v2 (main model)...
echo [%time%] 1/4 effnet_v2 started >> logs\progress.txt
python train.py --arch efficientnet_b0 %OPTS% --lr 1e-4 --run_name effnet_v2 > logs\effnet_v2.log 2>&1

echo [%time%] 2/4  Baseline CNN from scratch...
echo [%time%] 2/4 baseline_v2 started >> logs\progress.txt
python train.py --arch baseline %OPTS% --lr 3e-4 --run_name baseline_v2 > logs\baseline_v2.log 2>&1

echo [%time%] 3/4  MobileNetV3 (lightweight)...
echo [%time%] 3/4 mobilenet_v2 started >> logs\progress.txt
python train.py --arch mobilenet_v3 %OPTS% --lr 1e-4 --run_name mobilenet_v2 > logs\mobilenet_v2.log 2>&1

echo [%time%] 4/4  EfficientNet-B0 without irradiance (ablation)...
echo [%time%] 4/4 effnet_v2_noirr started >> logs\progress.txt
python train.py --arch efficientnet_b0 %OPTS% --lr 1e-4 --no_irradiance --run_name effnet_v2_noirr > logs\effnet_v2_noirr.log 2>&1

echo [%time%] Evaluating all models...
echo [%time%] evaluation started >> logs\progress.txt
set CKPTS=
for %%R in (efficientnet_b0 effnet_v2 baseline_v2 mobilenet_v2 effnet_v2_noirr) do (
    if exist runs\%%R\best_model.pt set CKPTS=!CKPTS! runs\%%R\best_model.pt
)
python evaluate.py --ckpt %CKPTS% > logs\evaluate.log 2>&1

echo [%time%] Making Grad-CAM grids...
for %%R in (efficientnet_b0 effnet_v2 baseline_v2 mobilenet_v2 effnet_v2_noirr) do (
    if exist runs\%%R\best_model.pt python gradcam.py --ckpt runs\%%R\best_model.pt --from_test 8 >> logs\gradcam.log 2>&1
)

echo [%date% %time%] ALL DONE >> logs\progress.txt
echo done > logs\ALL_DONE.txt
echo.
echo ===== ALL DONE. Results: results\model_comparison.csv =====
type logs\evaluate.log

"""Streamlit demo:  streamlit run app.py"""
import glob
import os

import streamlit as st
from PIL import Image

from src.config import DECISION_THRESHOLDS
from src.gradcam import GradCAM, overlay_heatmap
from src.inference import decision_index, load_checkpoint

st.set_page_config(page_title="Solar Dust-Loss Estimator", page_icon="☀️", layout="wide")


@st.cache_resource
def get_model(path):
    model, meta = load_checkpoint(path, "cpu")
    return model, meta, GradCAM(model)


st.title("☀️ Solar Panel Dust-Loss Estimator")
st.caption("Upload a photo of a solar panel to estimate power lost to soiling and see where the dirt matters most.")

ckpts = sorted(glob.glob(os.path.join("runs", "*", "best_model.pt")))
if not ckpts:
    st.error("No trained model found in runs/. Train one first: `python train.py --data_dir <dataset folder>`")
    st.stop()

with st.sidebar:
    st.header("Settings")
    ckpt = st.selectbox("Model", ckpts, format_func=lambda p: os.path.basename(os.path.dirname(p)))
    model, meta, cam_fn = get_model(ckpt)
    irradiance = None
    if meta["use_irradiance"]:
        if st.checkbox("I know the irradiance reading"):
            irradiance = st.number_input("Irradiance (same units as dataset)", value=float(meta["irr_mean"]),
                                         format="%.5f")
        else:
            st.caption("Irradiance unknown: the model uses the training average.")
    low, high = DECISION_THRESHOLDS
    st.markdown(f"**Decision rule**\n\n- below {low:.0f}% → No action\n- {low:.0f}–{high:.0f}% → Clean soon"
                f"\n- {high:.0f}% or more → Clean now")
    st.caption(f"Model: {meta['arch']} · best val MAE {meta['best_val_mae']:.2f}%")

uploaded = st.file_uploader("Panel image", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(uploaded).convert("RGB")
    with st.spinner("Analysing panel..."):
        cam, loss = cam_fn(img, meta, irradiance)

    c1, c2 = st.columns(2)
    c1.image(img, caption="Uploaded panel", use_container_width=True)
    c2.image(overlay_heatmap(img, cam), caption="Grad-CAM: red = regions driving the loss",
             use_container_width=True)

    m1, m2 = st.columns(2)
    m1.metric("Estimated power loss", f"{loss:.1f}%")
    d = decision_index(loss)
    with m2:
        [st.success, st.warning, st.error][d](
            ["✅ No action needed", "🟠 Clean soon", "🔴 Clean now"][d])
    st.progress(min(loss / 100, 1.0))
else:
    st.info("Upload an image to get started. Test images from the dataset work well.")

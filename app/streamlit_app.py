"""Streamlit demo for the pneumonia classifier with Grad-CAM."""
from __future__ import annotations

import io
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

# Make the project root importable when run from anywhere.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.gradcam import generate_gradcam, overlay_heatmap  # noqa: E402
from src.model import build_model, get_target_layer  # noqa: E402


st.set_page_config(
    page_title="Pneumonia Detection with Explainable AI",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading model…")
def load_model() -> tuple[torch.nn.Module, str, dict]:
    if not config.BEST_MODEL_PATH.exists():
        return None, "", {}
    ckpt = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE)
    model_name = ckpt.get("model_name", config.MODEL_NAME)
    model = build_model(model_name).to(config.DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, model_name, ckpt


def preprocess(image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    image = image.convert("RGB")
    eval_tf = transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])
    tensor = eval_tf(image)
    display = image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
    return display, tensor


def main() -> None:
    st.title("Pneumonia Detection with Explainable AI")
    st.error(
        ":warning:  **Research demo only. NOT for clinical use or medical diagnosis.**",
        icon="⚠️",
    )

    model, model_name, ckpt = load_model()

    with st.sidebar:
        st.header("Model card")
        if model is None:
            st.warning(
                "No checkpoint found at `models/best_model.pth`. "
                "Download trained weights from the GitHub Releases page "
                "and place the file there to enable inference."
            )
        else:
            val_auc = ckpt.get("val_auc", float("nan"))
            mtime = datetime.fromtimestamp(
                config.BEST_MODEL_PATH.stat().st_mtime
            ).strftime("%Y-%m-%d")
            st.markdown(
                f"""
                - **Backbone:** `{model_name}`
                - **Val AUC:** `{val_auc:.4f}`
                - **Dataset:** NIH ChestX-ray14
                - **Trained:** {mtime}
                - **Device:** `{config.DEVICE}`
                """
            )

        st.markdown("---")
        st.header("Examples")
        st.caption("Drop sample chest X-rays into `docs/images/examples/` "
                   "to surface them here.")
        examples_dir = ROOT / "docs" / "images" / "examples"
        if examples_dir.exists():
            for p in sorted(examples_dir.glob("*.png")):
                st.image(str(p), caption=p.name, use_container_width=True)

        st.markdown("---")
        st.markdown(
            "[About this project on GitHub »]"
            "(https://github.com/swayamnavle/pneumonia-detection)"
        )

    threshold = st.slider("Confidence threshold", 0.0, 1.0, config.DEFAULT_THRESHOLD, 0.01)
    upload = st.file_uploader(
        "Upload a chest X-ray (JPG or PNG)", type=["jpg", "jpeg", "png"]
    )

    if upload is None:
        st.info("Upload an X-ray to see a prediction with a Grad-CAM heatmap.")
        return

    pil = Image.open(io.BytesIO(upload.read()))
    display_pil, tensor = preprocess(pil)

    if model is None:
        col1, _ = st.columns(2)
        with col1:
            st.image(display_pil, caption="Uploaded image", use_container_width=True)
        st.warning("Place a trained checkpoint at `models/best_model.pth` to enable predictions.")
        return

    tensor_b = tensor.unsqueeze(0).to(config.DEVICE)
    with torch.no_grad():
        prob = torch.sigmoid(model(tensor_b).squeeze(1)).item()
    pred = int(prob >= threshold)
    label = config.CLASS_NAMES[pred]

    target_layer = get_target_layer(model, model_name)
    heatmap = generate_gradcam(model, tensor_b, target_layer)
    overlay = overlay_heatmap(display_pil, heatmap)

    col1, col2 = st.columns(2)
    with col1:
        st.image(display_pil, caption="Original X-ray", use_container_width=True)
    with col2:
        st.image(overlay, caption="Grad-CAM overlay", use_container_width=True)

    st.subheader(f"Prediction: **{label}**  ·  P(pneumonia) = {prob:.3f}")

    chart_df = pd.DataFrame({
        "class": config.CLASS_NAMES,
        "probability": [1 - prob, prob],
    })
    chart = alt.Chart(chart_df).mark_bar().encode(
        x=alt.X("class:N", title=None),
        y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("class:N", legend=None),
        tooltip=["class", "probability"],
    ).properties(height=240)
    st.altair_chart(chart, use_container_width=True)


if __name__ == "__main__":
    main()

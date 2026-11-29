"""Streamlit web application for real-time tomato leaf disease classification.

Provides an interactive UI supporting both user image uploads and pre-labeled
ground-truth samples. Includes out-of-distribution (OOD) rejection for
non-tomato leaves, Top-3 confidence visualization, and agronomic guidance.
"""

import base64
import io
import json
import sys
from pathlib import Path

import gdown
import numpy as np
import streamlit as st
import torch

# Ensure project root is importable when launched via `streamlit run app/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    CLASS_INDICES_PATH,
    CONFIDENCE_THRESHOLD,
    DISEASE_INFO,
    GDRIVE_FILE_ID,
    MODEL_PATH,
    MODELS_DIR,
)
from src.models import get_model
from src.preprocess import preprocess_single_image

st.set_page_config(
    page_title="Tomato Disease Classifier",
    page_icon="🍅",
    layout="centered",
)


@st.cache_resource
def load_model_and_labels() -> tuple[torch.nn.Module, dict[str, str], torch.device]:
    """Load and cache the trained PyTorch model checkpoint and class index map.

    Downloads the model artifact from Google Drive automatically on first run
    when deploying to stateless environments like Streamlit Cloud.

    Returns:
        tuple: (model in eval mode, index-to-label mapping dict, active torch.device)
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        with st.spinner("Downloading trained model weights (first run only)..."):
            gdown.download(id=GDRIVE_FILE_ID, output=str(MODEL_PATH), quiet=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)

    model = get_model(checkpoint["arch"], num_classes=checkpoint["num_classes"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        class_indices = json.load(f)

    return model, class_indices, device


def predict_top_k(
    model: torch.nn.Module,
    image_file: io.BytesIO,
    class_indices: dict[str, str],
    device: torch.device,
    k: int = 3,
) -> list[tuple[str, float]]:
    """Run forward inference and return the top-k predicted classes and probabilities.

    Args:
        model: Trained PyTorch classification model in eval mode.
        image_file: Byte stream of the input image.
        class_indices: Mapping from string class indices to raw directory labels.
        device: Torch device ('cuda' or 'cpu') for inference.
        k: Number of top predictions to return.

    Returns:
        list[tuple[str, float]]: Sorted list of (raw_class_label, probability) pairs.
    """
    tensor = preprocess_single_image(image_file).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    top_indices = np.argsort(probs)[::-1][:k]
    return [(class_indices[str(idx)], float(probs[idx])) for idx in top_indices]


# --- Application Header & Model Initialization ---
st.title("🍅 Tomato Disease Classifier")
st.markdown(
    "Upload a tomato leaf image to classify across **10 disease classes** "
    "and inspect model confidence scores."
)

model, class_indices, device = load_model_and_labels()

# --- Input Source Selection (User Upload vs. Built-in Sample Gallery) ---
SAMPLES_DIR = ROOT_DIR / "samples"
sample_files = sorted(SAMPLES_DIR.glob("*.jpg")) if SAMPLES_DIR.exists() else []

input_mode = st.radio(
    "Choose Image Source:",
    ["Upload an Image", "Use Labeled Sample Image"],
    horizontal=True,
)

image_bytes: bytes | None = None

if input_mode == "Upload an Image":
    uploaded_image = st.file_uploader(
        "Upload a tomato leaf image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded_image is not None:
        image_bytes = uploaded_image.getvalue()
else:
    if sample_files:
        selected_sample = st.selectbox(
            "Select a ground-truth sample:",
            sample_files,
            format_func=lambda p: p.stem.replace("Tomato___", "").replace("_", " "),
        )
        image_bytes = selected_sample.read_bytes()

# --- Image Preview & Classification Output ---
if image_bytes is not None:
    col1, col2 = st.columns([1, 1.3], gap="large")

    with col1:
        # Embed image via base64 data URI to bypass Streamlit media-endpoint restrictions
        b64 = base64.b64encode(image_bytes).decode()
        st.markdown(
            f'<img src="data:image/jpeg;base64,{b64}" width="250" alt="Uploaded Leaf Sample">',
            unsafe_allow_html=True,
        )

    with col2:
        if st.button("Classify Image", type="primary", use_container_width=True):
            top_predictions = predict_top_k(
                model, io.BytesIO(image_bytes), class_indices, device, k=3
            )
            best_raw_label, best_conf = top_predictions[0]

            # Out-of-distribution rejection guard (11th negative class)
            if best_raw_label == "Non_Tomato_Leaf":
                st.error(
                    f"❌ **Not a Tomato Leaf ({best_conf:.1%})** — This appears to be "
                    "another plant species. Please upload a clear tomato leaf image."
                )
                st.stop()

            info = DISEASE_INFO.get(
                best_raw_label,
                {"display_name": best_raw_label, "severity": "Unknown", "advice": []},
            )

            if best_conf < CONFIDENCE_THRESHOLD:
                st.warning(
                    f"⚠️ **Low Confidence ({best_conf:.1%})** — Ensure the leaf is well-lit, "
                    "centered, and against a plain background."
                )

            if best_raw_label == "Tomato___healthy":
                st.success(f"**Diagnosis:** {info['display_name']} ({best_conf:.1%})")
            else:
                st.error(f"**Diagnosis:** {info['display_name']} ({best_conf:.1%})")
                st.caption(f"**Estimated Risk Severity:** {info['severity']}")

            st.subheader("Top-3 Class Predictions")
            for raw_lbl, prob in top_predictions:
                clean_name = DISEASE_INFO.get(raw_lbl, {}).get("display_name", raw_lbl)
                st.progress(prob, text=f"{clean_name}: {prob:.1%}")

            if info["advice"]:
                st.subheader("Recommended Actions")
                for tip in info["advice"]:
                    st.markdown(f"- {tip}")

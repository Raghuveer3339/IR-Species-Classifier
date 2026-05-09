"""
modules/model_loader.py
-----------------------
Loads the trained EfficientNet-B0 IR model.
"""

import os
import torch
import torch.nn as nn
import streamlit as st

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class EfficientNetIR(nn.Module):
    """EfficientNet-B0 adapted for single-channel grayscale infrared input."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")

        self.model = timm.create_model("tf_efficientnet_b0", pretrained=False)

        # Replace first conv to accept 1-channel (grayscale) input instead of RGB
        self.model.conv_stem = nn.Conv2d(
            1, 32, kernel_size=3, stride=2, padding=1, bias=False
        )

        # Replace classifier head for 3 classes
        self.model.classifier = nn.Linear(
            self.model.classifier.in_features, num_classes
        )

    def forward(self, x):
        return self.model(x)


@st.cache_resource(show_spinner="Loading IR classification model…")
def load_model(model_path: str = "best_ir_model.pth"):
    """
    Load the trained EfficientNet-B0 IR model.

    The function searches several candidate paths for the weights file.
    Returns (model, device) or (None, 'cpu') if loading fails.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not TIMM_AVAILABLE:
        st.error(
            "❌ `timm` library is missing. "
            "Run: `pip install timm` and restart the app."
        )
        return None, device

    # Search for the weights file
    candidate_paths = [
        model_path,
        os.path.join(os.getcwd(), model_path),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", model_path),
    ]

    weights_path = None
    for p in candidate_paths:
        if os.path.exists(p):
            weights_path = p
            break

    if weights_path is None:
        st.warning(
            f"⚠️ Model weights `{model_path}` not found. "
            "The app will still run — train the model first using `train.py` "
            "or place your `best_ir_model.pth` in the project root.\n\n"
            "Tried:\n" + "\n".join(f"- {p}" for p in candidate_paths)
        )
        return None, device

    try:
        model = EfficientNetIR(num_classes=3)
        state = torch.load(weights_path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        st.success(f"✅ Model loaded from `{weights_path}`")
        return model, device

    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
        return None, device

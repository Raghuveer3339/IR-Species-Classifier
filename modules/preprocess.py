"""
modules/preprocess.py
---------------------
Image preprocessing for infrared wildlife classification.
Matches the pipeline used during training in New_Code_Minor.ipynb.
"""

import cv2
import numpy as np
import torch
from PIL import Image


def preprocess_ir(pil_image: Image.Image, train: bool = False) -> torch.Tensor:
    """
    Preprocess a PIL image for EfficientNet-B0 IR inference.

    Steps:
      1. Convert to grayscale
      2. Resize to 224×224
      3. Normalise to [0, 1]
      4. (Optional, train=True) Apply augmentations: flip, rotate, noise
      5. Return shape [1, 224, 224] float32 tensor

    Args:
        pil_image: Input PIL image (any mode).
        train:     If True, apply data augmentation (for training only).

    Returns:
        torch.Tensor of shape (1, 224, 224)
    """
    import random

    # Step 1 – Grayscale via OpenCV
    img_np = np.array(pil_image.convert("RGB"))
    img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # Step 2 – Resize
    img_resized = cv2.resize(img_gray, (224, 224))

    # Step 3 – Normalise
    img_float = img_resized.astype(np.float32) / 255.0

    # Step 4 – Augmentation (training only)
    if train:
        if random.random() < 0.5:
            img_float = np.fliplr(img_float)
        if random.random() < 0.5:
            img_float = np.flipud(img_float)
        if random.random() < 0.5:
            img_float = np.rot90(img_float)
        noise = np.random.normal(0, 0.02, img_float.shape).astype(np.float32)
        img_float = img_float + noise

    img_float = np.clip(img_float, 0.0, 1.0)

    # Step 5 – To tensor [1, H, W]
    return torch.tensor(img_float, dtype=torch.float32).unsqueeze(0)


def enhance_for_display(pil_image: Image.Image) -> Image.Image:
    """
    Apply a lightweight IR-style enhancement for visual display purposes.
    Converts to grayscale and applies CLAHE (contrast-limited adaptive equalisation)
    to simulate infrared camera output.

    Returns a PIL Image (RGB mode, grayscale tone).
    """
    img_np = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Stack to RGB so Streamlit can display
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb)

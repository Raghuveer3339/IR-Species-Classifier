"""
modules/predictor.py
--------------------
Runs EfficientNet-B0 inference and returns class probabilities.
"""

import torch
import torch.nn.functional as F
from PIL import Image
from typing import Tuple, Dict

from .preprocess import preprocess_ir

CLASSES = ["jaguar", "cheetah", "tiger"]


def predict_species(
    model,
    device: str,
    pil_image: Image.Image,
) -> Tuple[str, Dict[str, float], float]:
    """
    Run inference on a PIL image.

    Args:
        model:     Loaded EfficientNetIR model instance.
        device:    'cuda' or 'cpu'.
        pil_image: Input image.

    Returns:
        pred_class  (str):             Predicted species name.
        confidences (dict):            {class: probability_percent} for all classes.
        top_conf    (float):           Top class probability as a percentage.
    """
    model.eval()

    # Preprocess to tensor [1, 224, 224]
    tensor = preprocess_ir(pil_image, train=False)
    # Add batch dimension → [1, 1, 224, 224]
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)                         # [1, 3]
        probs = F.softmax(logits, dim=1)[0]            # [3]

    probs_np = probs.cpu().numpy()
    pred_idx = int(probs_np.argmax())
    pred_class = CLASSES[pred_idx]
    top_conf = float(probs_np[pred_idx]) * 100.0

    confidences = {
        cls: round(float(probs_np[i]) * 100.0, 2)
        for i, cls in enumerate(CLASSES)
    }

    return pred_class, confidences, top_conf

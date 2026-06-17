"""
Inference utilities shared by the Flask app and the CLI.

Loads the trained model + class_indices.json once, then exposes
predict_image() which takes a file path or in-memory image and returns
the predicted class, confidence, and the full probability distribution.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from model import IMG_SIZE

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "crop_disease_model.keras"
CLASS_INDEX_PATH = ROOT / "model" / "class_indices.json"

_model = None
_class_names = None


def load_model_and_classes():
    """Lazily loads the model and class index mapping (cached after first call)."""
    global _model, _class_names
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No trained model found at {MODEL_PATH}. Run `python src/train.py` first."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_INDEX_PATH) as f:
            raw = json.load(f)
        _class_names = {int(k): v for k, v in raw.items()}
    return _model, _class_names


def preprocess_image(image_bgr: np.ndarray) -> np.ndarray:
    """Takes an OpenCV BGR image array and returns a model-ready batch of shape (1, H, W, 3)."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, IMG_SIZE)
    batch = np.expand_dims(image_resized, axis=0).astype("float32")
    return batch


def predict_image(image_path: str, top_k: int = 3):
    """Runs inference on an image file path. Returns a dict with the top prediction
    and a ranked list of the top_k most likely classes with their confidence scores."""
    model, class_names = load_model_and_classes()

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Could not read image at {image_path}. Is it a valid image file?")

    batch = preprocess_image(image_bgr)
    probs = model.predict(batch, verbose=0)[0]

    ranked_indices = np.argsort(probs)[::-1][:top_k]
    top_predictions = [
        {"class_name": class_names[int(i)], "confidence": float(probs[i])} for i in ranked_indices
    ]

    return {
        "predicted_class": top_predictions[0]["class_name"],
        "confidence": top_predictions[0]["confidence"],
        "top_predictions": top_predictions,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python src/predict.py <path_to_image>")
        sys.exit(1)

    result = predict_image(sys.argv[1])
    print(json.dumps(result, indent=2))

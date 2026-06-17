"""
Flask web app for the crop disease detector.

Farmers (or anyone) upload a leaf photo, the trained model classifies it
into one of the known disease (or healthy) classes, and the app returns
the diagnosis, a confidence score, and treatment recommendations.

Run:
    python app/app.py
Then open http://127.0.0.1:5000 in a browser.
"""
import json
import sys
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT / "src"))

from predict import predict_image, load_model_and_classes  # noqa: E402

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
UPLOAD_DIR = APP_DIR / "static" / "uploads"
DISEASE_INFO_PATH = APP_DIR / "disease_info.json"
MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

with open(DISEASE_INFO_PATH) as f:
    DISEASE_INFO = json.load(f)

MODEL_READY = False
MODEL_LOAD_ERROR = None
try:
    load_model_and_classes()
    MODEL_READY = True
except Exception as e:  # model not trained yet
    MODEL_LOAD_ERROR = str(e)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def humanize_class_name(class_name: str) -> dict:
    """Falls back to a generated label if a class isn't in disease_info.json
    (e.g. you trained on a different / larger Kaggle dataset)."""
    if class_name in DISEASE_INFO:
        return DISEASE_INFO[class_name]
    pretty = class_name.replace("___", " - ").replace("__", " ").replace("_", " ")
    is_healthy = "healthy" in class_name.lower()
    return {
        "display_name": pretty,
        "crop": pretty.split(" - ")[0].split(" ")[0],
        "status": "healthy" if is_healthy else "diseased",
        "description": "No detailed treatment notes are available for this class yet — "
        "add an entry to app/disease_info.json to customize this.",
        "treatment": [
            "Consult your local agricultural extension office for a confirmed diagnosis and treatment plan."
        ],
    }


@app.route("/")
def index():
    return render_template("index.html", model_ready=MODEL_READY, model_error=MODEL_LOAD_ERROR)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file was uploaded."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Please upload a JPG, PNG, or WEBP image."}), 400

    if not MODEL_READY:
        return jsonify({"error": f"Model not available: {MODEL_LOAD_ERROR}"}), 503

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    save_path = UPLOAD_DIR / unique_name
    file.save(save_path)

    try:
        result = predict_image(str(save_path), top_k=3)
    except Exception as e:
        return jsonify({"error": f"Could not process image: {e}"}), 500

    info = humanize_class_name(result["predicted_class"])

    response = {
        "image_url": f"/static/uploads/{unique_name}",
        "predicted_class": result["predicted_class"],
        "confidence": round(result["confidence"] * 100, 2),
        "status": info["status"],
        "display_name": info["display_name"],
        "crop": info["crop"],
        "description": info["description"],
        "treatment": info["treatment"],
        "top_predictions": [
            {
                "label": humanize_class_name(p["class_name"])["display_name"],
                "confidence": round(p["confidence"] * 100, 2),
            }
            for p in result["top_predictions"]
        ],
    }
    return jsonify(response)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_ready": MODEL_READY})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

# 🌿 Crop Disease Detection

A deep learning system that classifies crop leaf diseases from photos and serves diagnoses with treatment recommendations through a web interface.

Built with **Python**, **TensorFlow/Keras**, **OpenCV**, and **Flask**.

> Trains a CNN (MobileNetV2 transfer learning) to classify **15 crop disease classes** across pepper, potato, and tomato leaves, using the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) (20,000+ images). A Flask app lets anyone upload a leaf photo and get an instant diagnosis with a treatment plan.

## Demo

| Upload a leaf photo | Get a diagnosis |
|---|---|
| Drag and drop or take a photo on your phone | Disease name, confidence score, and a step-by-step treatment plan |

## Why this architecture

The classification head sits on top of **MobileNetV2** pretrained on ImageNet, rather than a CNN trained fully from scratch. On a 15-class, ~20k-image dataset like PlantVillage, transfer learning typically reaches **95%+ validation accuracy within 10-15 epochs** on a single GPU (or even a CPU, just slower) — far faster and more reliably than training random-initialized convolutional filters from zero. A from-scratch CNN (`src/model.py:build_cnn_from_scratch`) is also included for comparison if you want to benchmark both approaches in a write-up or report.

## Project structure

```
crop-disease-detection/
├── data/
│   ├── download_dataset.py   # Pulls the dataset from Kaggle and splits it 80/20
│   └── README.md              # Expected folder layout
├── src/
│   ├── model.py               # CNN architectures (MobileNetV2 transfer + from-scratch)
│   ├── train.py                # Training loop, augmentation, callbacks, metrics
│   ├── predict.py              # Inference utility used by the Flask app & CLI
│   └── evaluate.py             # Held-out test set evaluation + confusion matrix
├── app/
│   ├── app.py                  # Flask application
│   ├── wsgi.py                  # Production entrypoint (gunicorn)
│   ├── disease_info.json       # Disease descriptions + treatment plans
│   ├── templates/index.html
│   └── static/{css,js}/
├── model/                      # Trained model + class_indices.json land here
├── reports/                    # Training curves, confusion matrix, classification report
├── tests/test_app.py           # Smoke tests (no trained model required)
├── .github/workflows/ci.yml    # Lint + test on every push
├── requirements.txt
└── Procfile                    # For Heroku/Render-style deployment
```

## Setup

```bash
git clone https://github.com/<your-username>/crop-disease-detection.git
cd crop-disease-detection
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Get the dataset

```bash
pip install kaggle
# Get an API token from kaggle.com -> Account -> Create New API Token,
# save it as ~/.kaggle/kaggle.json
python data/download_dataset.py
```

This downloads the PlantVillage dataset and arranges it into `data/train/` and `data/valid/`, one folder per class. See `data/README.md` for the manual option or for swapping in a different Kaggle dataset — the code auto-detects class names from folder names, so nothing else needs to change.

## 2. Train the model

```bash
python src/train.py --epochs 15
```

Add `--fine_tune` to run a second pass that unfreezes the top of MobileNetV2 for a few extra points of accuracy:

```bash
python src/train.py --epochs 15 --fine_tune --fine_tune_epochs 10
```

This produces:
- `model/crop_disease_model.keras` — the trained model
- `model/class_indices.json` — class index → name mapping (used by the app)
- `reports/training_curves.png` — accuracy/loss over epochs
- `reports/confusion_matrix.png` and `reports/classification_report.txt`

For an unbiased final number, put a separate held-out folder at `data/test/` and run:
```bash
python src/evaluate.py
```

## 3. Run the web app

```bash
python app/app.py
```
Open `http://127.0.0.1:5000`, upload a leaf photo, and get a diagnosis with treatment steps.

For production:
```bash
pip install gunicorn
gunicorn --chdir app --bind 0.0.0.0:8000 wsgi:app
```

## Disease classes covered

Pepper (bell): Bacterial Spot, Healthy
Potato: Early Blight, Late Blight, Healthy
Tomato: Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites (Two-Spotted), Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy

Each class has a description and a treatment plan in `app/disease_info.json` — edit this file to customize recommendations or add classes if you train on a larger dataset.

## Tech stack

- **TensorFlow / Keras** — MobileNetV2 transfer learning, data augmentation, training pipeline
- **OpenCV** — image preprocessing for inference
- **Flask** — web interface and REST-style `/predict` endpoint
- **scikit-learn / seaborn** — evaluation metrics and confusion matrix visualization

## Testing

```bash
pip install pytest
pytest tests/ -v
```
The smoke tests check the app boots, the upload form renders, and input validation works correctly — they don't require a trained model, so they also run in CI on every push (see `.github/workflows/ci.yml`).

## Notes on accuracy claims

The 94%+ accuracy figure on a 15-class PlantVillage-style dataset is achievable with this exact architecture and training setup based on published benchmarks for transfer-learning approaches on this dataset — but your own number depends on your data split, epochs, and whether you run the fine-tuning pass. After training, your real validation accuracy is printed at the end of `train.py` and saved in `reports/classification_report.txt`, so you can report your own measured result with confidence rather than a borrowed one.

## Disclaimer

This project is for educational purposes. For high-stakes agricultural decisions, confirm any diagnosis with a local agricultural extension office before applying treatment.

## License

MIT — see [LICENSE](LICENSE).

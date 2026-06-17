"""
Evaluates the trained model on a held-out test set (data/test/<class_name>/*.jpg)
and prints/saves accuracy, a classification report, and a confusion matrix.
Use this for a final, unbiased accuracy number after training is done —
data/valid/ should NOT be used for this since it's seen during training callbacks.

Usage:
    python src/evaluate.py --test_dir data/test
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from model import IMG_SIZE
from predict import load_model_and_classes

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", default=str(ROOT / "data" / "test"))
    parser.add_argument("--reports_dir", default=str(ROOT / "reports"))
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    model, class_names_map = load_model_and_classes()
    class_names = [class_names_map[i] for i in range(len(class_names_map))]

    test_ds = tf.keras.utils.image_dataset_from_directory(
        args.test_dir,
        image_size=IMG_SIZE,
        batch_size=args.batch_size,
        shuffle=False,
    )

    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "test_classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 9))
    sns.heatmap(cm, cmap="Greens", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Test Set Confusion Matrix")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(reports_dir / "test_confusion_matrix.png", dpi=150)

    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    print(f"\nTest accuracy: {acc * 100:.2f}%")


if __name__ == "__main__":
    main()

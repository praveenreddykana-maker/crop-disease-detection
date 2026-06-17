"""
Trains the crop disease classifier on data organized as:

    data/train/<class_name>/*.jpg
    data/valid/<class_name>/*.jpg

(Run data/download_dataset.py first to set this up from the Kaggle dataset.)

Usage:
    python src/train.py
    python src/train.py --epochs 25 --batch_size 32 --fine_tune

Outputs:
    model/crop_disease_model.keras   - the trained model
    model/class_indices.json         - {index: class_name} mapping used by the Flask app
    reports/training_curves.png      - accuracy/loss curves
    reports/confusion_matrix.png     - confusion matrix on the validation set
    reports/classification_report.txt
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from model import IMG_SIZE, build_transfer_model, unfreeze_for_fine_tuning

ROOT = Path(__file__).resolve().parent.parent


def load_datasets(data_dir: Path, batch_size: int):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    valid_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "valid",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )
    class_names = train_ds.class_names
    return train_ds, valid_ds, class_names


def build_augmentation():
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.15),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
        ],
        name="augmentation",
    )


def plot_training_curves(history, fine_tune_history, out_path: Path):
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    if fine_tune_history is not None:
        acc += fine_tune_history.history["accuracy"]
        val_acc += fine_tune_history.history["val_accuracy"]
        loss += fine_tune_history.history["loss"]
        val_loss += fine_tune_history.history["val_loss"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(acc, label="train")
    axes[0].plot(val_acc, label="validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(loss, label="train")
    axes[1].plot(val_loss, label="validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved training curves to {out_path}")


def evaluate_and_report(model, valid_ds, class_names, reports_dir: Path):
    y_true, y_pred = [], []
    for images, labels in valid_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    (reports_dir / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 9))
    sns.heatmap(cm, annot=False, cmap="Greens", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    print(f"Saved confusion matrix to {reports_dir / 'confusion_matrix.png'}")

    overall_acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    print(f"\nFinal validation accuracy: {overall_acc * 100:.2f}%")
    return overall_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=str(ROOT / "data"))
    parser.add_argument("--model_dir", default=str(ROOT / "model"))
    parser.add_argument("--reports_dir", default=str(ROOT / "reports"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fine_tune_epochs", type=int, default=10)
    parser.add_argument("--fine_tune", action="store_true", help="Run a second fine-tuning pass on the base model")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    reports_dir = Path(args.reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_ds, valid_ds, class_names = load_datasets(data_dir, args.batch_size)
    print(f"Classes ({len(class_names)}): {class_names}")

    with open(model_dir / "class_indices.json", "w") as f:
        json.dump({i: name for i, name in enumerate(class_names)}, f, indent=2)

    augmentation = build_augmentation()
    train_ds_aug = train_ds.map(lambda x, y: (augmentation(x, training=True), y))

    train_ds_aug = train_ds_aug.prefetch(tf.data.AUTOTUNE)
    valid_ds = valid_ds.prefetch(tf.data.AUTOTUNE)

    print("Building model (MobileNetV2 transfer learning)...")
    model, base_model = build_transfer_model(num_classes=len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    checkpoint_path = model_dir / "crop_disease_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path), save_best_only=True, monitor="val_accuracy"),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]

    print("Training classification head (base model frozen)...")
    history = model.fit(
        train_ds_aug,
        validation_data=valid_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    fine_tune_history = None
    if args.fine_tune:
        print("Fine-tuning top layers of the base model...")
        unfreeze_for_fine_tuning(base_model, fine_tune_at=100)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_tune_history = model.fit(
            train_ds_aug,
            validation_data=valid_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
        )

    model.save(checkpoint_path)
    print(f"Saved model to {checkpoint_path}")

    plot_training_curves(history, fine_tune_history, reports_dir / "training_curves.png")
    evaluate_and_report(model, valid_ds, class_names, reports_dir)


if __name__ == "__main__":
    main()

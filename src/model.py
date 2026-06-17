"""
Model architectures for crop disease classification.

Two options are provided:

1. build_transfer_model() — RECOMMENDED. Uses MobileNetV2 pretrained on
   ImageNet as a frozen feature extractor with a custom classification head.
   This converges faster and reaches higher accuracy (typically 95-99% on
   the 15-class PlantVillage subset) with far less training data and time
   than training a CNN from scratch.

2. build_cnn_from_scratch() — A custom CNN trained with no pretrained
   weights. Included for comparison / learning purposes, and as a fallback
   if you want a fully from-scratch model for a write-up. Needs more
   epochs and data augmentation to reach comparable accuracy.
"""
from tensorflow.keras import layers, models, applications


IMG_SIZE = (224, 224)


def build_transfer_model(num_classes: int, img_size=IMG_SIZE, fine_tune_at: int | None = 100):
    """MobileNetV2-based transfer learning model.

    fine_tune_at: if set, unfreezes layers from this index onward in the
    base model for a fine-tuning pass (call model.compile again after
    unfreezing, with a lower learning rate). Set to None to keep the base
    fully frozen.
    """
    base_model = applications.MobileNetV2(
        input_shape=img_size + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=img_size + (3,))
    x = applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="crop_disease_mobilenetv2")
    return model, base_model


def unfreeze_for_fine_tuning(base_model, fine_tune_at: int = 100):
    """Unfreeze the top layers of the base model for a fine-tuning pass."""
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    return base_model


def build_cnn_from_scratch(num_classes: int, img_size=IMG_SIZE):
    """A custom CNN with no pretrained weights."""
    model = models.Sequential(
        [
            layers.Input(shape=img_size + (3,)),
            layers.Rescaling(1.0 / 255),

            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            layers.Conv2D(256, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="crop_disease_cnn_scratch",
    )
    return model

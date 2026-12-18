import json
import numpy as np
import tensorflow as tf
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "pneumonia_model_v2.keras"

CONFIG_PATH = BASE_DIR / "model" / "model_config.json"


# Load configuration
with open(CONFIG_PATH, "r") as file:
    config = json.load(file)


# Load trained model
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)


THRESHOLD = float(config["threshold"])
CLASS_NAMES = config["class_names"]
MODEL_VERSION = config["model_version"]


print("Model loaded successfully!")
print("Model version:", MODEL_VERSION)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Threshold:", THRESHOLD)


def run_inference(image_array):

    x = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    for layer in model.layers:

        # Skip input layer
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        # Skip training-only data augmentation
        if layer.__class__.__name__.startswith("Random"):
            continue

        # Disable dropout
        if isinstance(layer, tf.keras.layers.Dropout):
            continue

        # Force BatchNorm inference mode
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            x = layer(x, training=False)

        else:
            x = layer(x)

    return x.numpy()


def predict_image(image_array):

    prediction = run_inference(image_array)

    score = float(prediction[0][0])

    predicted_class = int(score >= THRESHOLD)

    label = CLASS_NAMES[str(predicted_class)]

    return {
        "prediction": label,
        "class_id": predicted_class,
        "pneumonia_score": score,
        "threshold": THRESHOLD,
        "model_version": MODEL_VERSION
    }
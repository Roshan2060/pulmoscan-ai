import numpy as np
import tensorflow as tf

from inference import model


def manual_inference(images):

    x = tf.convert_to_tensor(
        images,
        dtype=tf.float32
    )

    for layer in model.layers:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        # Skip training-only augmentation
        if layer.__class__.__name__.startswith("Random"):
            continue

        # Dropout is not needed during inference
        if isinstance(layer, tf.keras.layers.Dropout):
            continue

        # Explicitly force BatchNorm inference mode
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            x = layer(x, training=False)

        else:
            x = layer(x)

    return x.numpy()



data = np.load("reference_test.npz")

images = data["images"]
labels = data["labels"]
expected = data["scores"]

batch_scores = manual_inference(images).ravel()

for i in range(len(images)):

    single_score = manual_inference(
        images[i:i + 1]
    )[0][0]

    print(
        f"Actual: {labels[i]} | "
        f"Kaggle: {expected[i]:.6f} | "
        f"Batch: {batch_scores[i]:.6f} | "
        f"Single: {single_score:.6f}"
    )
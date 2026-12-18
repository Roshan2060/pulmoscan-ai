import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image) -> np.ndarray:

    # Convert to grayscale
    image = image.convert("L")

    # Center crop to square
    w, h = image.size
    s = min(w, h)

    left = (w - s) // 2
    top = (h - s) // 2

    image = image.crop(
        (left, top, left + s, top + s)
    )

    # Resize using bilinear interpolation
    image = image.resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    # Convert to NumPy array and normalize
    image_array = np.array(image, dtype=np.float32) / 255.0

    # Add channel dimension: (224, 224, 1)
    image_array = np.expand_dims(image_array, axis=-1)

    # Add batch dimension: (1, 224, 224, 1)
    image_array = np.expand_dims(image_array, axis=0)

    return image_array
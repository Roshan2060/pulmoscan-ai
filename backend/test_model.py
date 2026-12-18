from pathlib import Path
from PIL import Image

from preprocessing import preprocess_image
from inference import predict_image


for path in Path("test_images").iterdir():

    if path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    with Image.open(path) as image:
        processed_image = preprocess_image(image)

    result = predict_image(processed_image)

    print(
        f"{path.name:30} | "
        f"{result['prediction']:12} | "
        f"Score: {result['pneumonia_score']:.4f}"
    )
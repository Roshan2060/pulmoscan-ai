# import numpy as np
# from inference import model

# data = np.load("reference_test.npz")

# images = data["images"]
# labels = data["labels"]
# expected_scores = data["scores"]

# local_scores = model(
#     images,
#     training=False
# ).numpy().ravel()

# for i in range(len(images)):

#     print(
#         f"Actual: {labels[i]} | "
#         f"Kaggle: {expected_scores[i]:.6f} | "
#         f"Local: {local_scores[i]:.6f}"
#     )

# print("\nInput shape:", images.shape)
# print("Input dtype:", images.dtype)
# print("Min pixel:", images.min())
# print("Max pixel:", images.max())


import numpy as np
from inference import model

data = np.load("reference_test.npz")

images = data["images"]
labels = data["labels"]

batch_scores = model(
    images, training=False
).numpy().ravel()

for i in range(len(images)):

    single_score = model(
        images[i:i + 1],
        training=False
    ).numpy()[0][0]

    print(
        f"Actual: {labels[i]} | "
        f"Batch: {batch_scores[i]:.6f} | "
        f"Single: {single_score:.6f}"
    )
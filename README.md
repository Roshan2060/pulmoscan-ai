# PulmoScan AI

PulmoScan AI classifies a paediatric chest X-ray as **NORMAL** or **PNEUMONIA**. A React interface sends one image to a FastAPI service, which preprocesses it and runs a custom four-block convolutional neural network (CNN). The interface shows the predicted class, model score and decision threshold.

> **Educational use only.** Use de-identified images. The model has no clinical validation, cannot distinguish viral from bacterial pneumonia and cannot confirm that an upload is a chest X-ray. A NORMAL prediction does not rule out disease.

[Architecture](#cnn-architecture) · [Training](#training-recipe) · [Results](#evaluation-and-decision-threshold) · [Reproduction](#reproduce-the-experiment) · [API](#prediction-api) · [Render](#deploy-the-api-on-render) · [Vercel](#deploy-the-ui-on-vercel) · [Local setup](#local-checks)

## Model at a glance

| Property | Version 2.0 |
| --- | --- |
| Input | One 224 × 224 grayscale image, float32 |
| Output | One sigmoid score for PNEUMONIA |
| Parameters | 249,633 total · 248,929 trainable · 704 non-trainable |
| Decision rule | Predict PNEUMONIA when the score is at least 0.6801884174346924 |
| Recorded test performance | 90% accuracy · 0.9662 ROC-AUC · 98% pneumonia recall |
| Files | [Training notebook](ai_model/pneumonia_detection.ipynb) · [Keras checkpoint](backend/model/pneumonia_model_v2.keras) · [Model configuration](backend/model/model_config.json) |

## Dataset and split

The [Kaggle Labeled Chest X-Ray Images dataset](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) supplies separate training and test folders. Each contains `NORMAL` (class 0) and `PNEUMONIA` (class 1) subfolders. The notebook derives labels from these directory names.

| Split | Images | Purpose |
| --- | ---: | --- |
| Training | 4,185 | Fit network weights and compute class weights |
| Validation | 1,047 | Monitor loss, select the checkpoint and choose the threshold |
| Test | 624 | Evaluate the selected checkpoint and fixed threshold |
| **Total** | **5,856** | **5,232 supplied training images plus 624 test images** |

The notebook uses the first split from `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on the supplied training folder. It trains one model, so the reported metrics describe a single split. The grouping function recognizes prefixes such as `person123`, `IM-0115` and `NORMAL2-IM-0123`. Unrecognized filenames become individual groups. This reduces leakage when filenames identify the same patient reliably. Patient independence across all folders remains unverified.

## Image preprocessing

The [backend preprocessing function](backend/preprocessing.py) follows the notebook's crop mode. For an input of width W and height H, the steps are:

1. Convert to 8-bit grayscale with Pillow's `L` mode.
2. Set the square side to `min(W, H)`. Start the crop at `((W - side) // 2, (H - side) // 2)`.
3. Resize the square to 224 × 224 with bilinear interpolation.
4. Cast to `float32` and divide by 255 to map pixel intensities into [0, 1].
5. Add channel and batch axes to produce `(1, 224, 224, 1)` in channels-last order.

The square crop preserves proportions and avoids adding black borders. It can remove peripheral anatomy. The convolution layers use internal zero padding to preserve feature-map size, independently of this input crop.

## CNN architecture

The network learns its filters from scratch. Each block applies a **3 × 3 convolution → batch normalization → ReLU → 2 × 2 max pooling**. Convolutions use stride 1, same padding, no bias and an L2 kernel penalty of 0.0001. Batch normalization uses momentum 0.99 and epsilon 0.001. Pooling uses stride 2 and valid padding.

### Feature extraction

Shapes omit the batch dimension. Each block's convolution, normalization and ReLU share the pre-pooling shape. The parameter counts include batch normalization statistics.

| Block | Filters | Before pooling | After pooling | Conv weights | Batch norm | Total |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| 1 | 32 | 224 × 224 × 32 | 112 × 112 × 32 | 288 | 128 | 416 |
| 2 | 64 | 112 × 112 × 64 | 56 × 56 × 64 | 18,432 | 256 | 18,688 |
| 3 | 128 | 56 × 56 × 128 | 28 × 28 × 128 | 73,728 | 512 | 74,240 |
| 4 | 128 | 28 × 28 × 128 | 14 × 14 × 128 | 147,456 | 512 | 147,968 |
| **Total** | | | | **239,904** | **1,408** | **241,312** |

For example, block 2 learns 3 × 3 × 32 × 64 = 18,432 convolution weights. Each batch normalization channel adds two trainable values (scale and offset) and two moving statistics (mean and variance). Across 352 channels this gives 704 trainable and 704 non-trainable values.

### Classification head

| Layer | Output per image | Parameters | Function |
| --- | --- | ---: | --- |
| Global average pooling | 128 | 0 | Average each 14 × 14 feature map |
| Dropout | 128 | 0 | Drop 40% of activations during training |
| Dense + ReLU | 64 | 8,256 | Combine features with an L2 kernel penalty of 0.0001 |
| Dropout | 64 | 0 | Drop 30% of activations during training |
| Dense + sigmoid | 1 | 65 | Map the final logit to a score between 0 and 1 |
| **Total** | | **8,321** | |

Global average pooling reduces 25,088 spatial activations to 128 features. The first dense layer consequently needs only 128 × 64 weights and 64 biases. The feature extractor and classification head together account for **241,312 + 8,321 = 249,633 parameters**, excluding optimizer state.

## Training recipe

### Augmentation

The model applies these Keras layers in order during training. They preserve the input shape and have no trainable weights.

| Layer | Setting | Effect |
| --- | --- | --- |
| RandomRotation | 0.05 of a turn | Rotate up to 18° in either direction |
| RandomZoom | 0.10 | Zoom in or out by up to 10% |
| RandomTranslation | 0.05 on both axes | Shift by up to 5% of the height and width |
| RandomContrast | 0.10 | Scale contrast around the image mean by a factor from 0.9 to 1.1 |

The geometric transforms use bilinear interpolation and reflected borders. The pipeline omits horizontal flips. The serialized contrast layer uses Keras's default clipping range of [0, 255] even though inputs are normalized to [0, 1]. Preserve this setting when reproducing the recorded run.

### Optimization and checkpoint selection

| Setting | Recorded configuration |
| --- | --- |
| Random seed | 42 for Keras and the grouped split |
| Optimizer | Adam with initial learning rate 0.0003, β₁ = 0.9, β₂ = 0.999 and ε = 0.0000001 |
| Objective | Binary cross-entropy with training class weights and L2 kernel penalties |
| Class weights | scikit-learn balanced weighting on the training fold, giving each class weight `4185 / (2 × class_count)` |
| Batch size | 32 |
| Epochs | 50 maximum, 50 completed in the recorded run |
| Metrics | Binary accuracy, precision, recall, ROC-AUC and precision-recall AUC |
| Learning-rate schedule | Halve the rate after 3 epochs without qualifying validation-loss improvement, with a floor of 0.0000001 |
| Early stopping | Monitor validation loss with patience 10 and minimum improvement 0.001, then restore the best weights |
| Checkpoint | Save the full model whenever validation loss reaches a new minimum. Reload it before choosing the threshold |
| Best recorded epoch | 44, with validation loss approximately 0.13306 |

## Evaluation and decision threshold

The notebook computes a validation ROC curve and selects the threshold that maximizes **Youden's J = sensitivity + specificity − 1**. This gives sensitivity and specificity equal weight. The selected threshold is stored at full precision in the model configuration. Training accuracy uses the default cutoff, so it can differ from accuracy at the selected threshold.

| Recorded measure | Value |
| --- | ---: |
| Validation ROC-AUC | 0.9914 |
| Test ROC-AUC | 0.9662 |
| Test accuracy | 0.90 |
| Test macro F1 | 0.89 |
| Test weighted F1 | 0.90 |

| Test class | Precision | Recall | F1 | Images |
| --- | ---: | ---: | ---: | ---: |
| NORMAL | 0.96 | 0.76 | 0.85 | 234 |
| PNEUMONIA | 0.87 | 0.98 | 0.93 | 390 |

The model detected about 98% of pneumonia cases. It also flagged about 24% of normal images as pneumonia. A score of 0.60 falls below the selected threshold and therefore produces NORMAL. The score has no demonstrated calibration as a patient-level probability.

These rounded results come from the recorded notebook run. The repository omits the full dataset and saved cell outputs. The 624-image evaluation has not been repeated against the deployed API.

### Grad-CAM and limitations

The notebook computes Grad-CAM from `activation_3`, the last ReLU before pooling, with shape 28 × 28 × 128. It averages score gradients across spatial positions, weights the feature maps, applies ReLU, normalizes and resizes the heatmap to 224 × 224. It samples up to four images from each of the true-positive, true-negative, false-positive and false-negative groups. Heatmaps show regions associated with a score. They cannot establish causation or localize disease reliably.

Image aspect ratio alone achieved ROC-AUC of 0.866 on the supplied training folder and 0.808 on the test folder. Acquisition differences may therefore correlate with labels. The single run gives no estimate of variation across seeds, and performance on other hospitals, adult populations or imaging protocols remains unknown.

## Reproduce the experiment

1. Open the [notebook](ai_model/pneumonia_detection.ipynb) in Kaggle and attach the linked dataset. Check that `base_dir` points to the directory containing `train/` and `test/`. For a local run, replace the Kaggle input and working paths.
2. Use TensorFlow 2.21.0 and Keras 3.13.2 to match the recorded export. The notebook also imports NumPy, pandas, Pillow, scikit-learn, Matplotlib, seaborn, tqdm and IPython. The backend requirements cover serving only.
3. Run all cells in order. Record the split sizes, class weights, best epoch, validation threshold and test report. File enumeration order, library versions and hardware can affect repeatability even with the same seed.
4. Export `pneumonia_model_v2.keras`, `model_config.json` and `reference_test.npz`. Keep the checkpoint and configuration together under `backend/model/`. Keep the reference archive private because it contains ten preprocessed images, five per class.
5. Check the exported model against the reference scores before changing the serving runtime. If you change the crop, input size or normalization, update the [preprocessing code](backend/preprocessing.py) too. These settings are hard-coded there.

### Inference compatibility

The [inference module](backend/inference.py) loads the checkpoint with `compile=False`. It skips input, random augmentation and dropout layers, runs batch normalization with stored statistics and applies the remaining layers in order. This works for the current single-path network. A future architecture with branches or skip connections will require a different implementation.

With the [serving dependencies](backend/requirements.txt) (TensorFlow 2.22.0 and Keras 3.16.0), this path reproduced the ten local reference scores within 0.000001. A direct `model(x, training=False)` call differed by as much as 0.7004 in the same check. The cause remains unverified. Recheck compatibility after changing TensorFlow, Keras or the checkpoint. This small test checks numerical agreement only.

Run the following from `backend/` with the reference archive available locally and the virtual environment activated.

```python
import numpy as np
from inference import run_inference

with np.load("reference_test.npz") as reference:
    scores = run_inference(reference["images"]).ravel()
    np.testing.assert_allclose(scores, reference["scores"], atol=1e-6, rtol=0)
```

Checkpoint SHA-256 for the documented version:

```text
4b68617fbfe330dcf60eaa57d755a4db14ddcaa0f1691f93c2b4514d76541899
```

## Prediction API

The [FastAPI service](backend/main.py) accepts a multipart field named `file`. Use a JPEG or PNG up to 5 MiB and 16 million pixels. POST requests require Content-Length and allow up to 64 KiB of multipart overhead.

| Method | Path | Response |
| --- | --- | --- |
| GET | `/health` | Service status after startup |
| POST | `/upload` | Filename, dimensions and image mode |
| POST | `/preprocess` | Tensor shape, data type and pixel range |
| POST | `/predict` | Filename, prediction, class ID, score, threshold, model version and disclaimer |

```sh
curl -F "file=@sample.png" http://localhost:8000/predict
```

A malformed image returns HTTP 400, a missing length 411, an oversized upload 413, an unsupported media type 415 and a missing file field 422. The service allows two concurrent image-processing operations per process and can return 503 when busy.

## Deploy the API on Render

Create a Blueprint from the repository's render.yaml. For manual setup choose a Python web service with root directory `backend`, Python 3.13.5 and these settings.

- Build with `pip install -r requirements.txt`.
- Start with `uvicorn main:app --host 0.0.0.0 --port $PORT --limit-concurrency 32`.
- Set the health check path to `/health`.
- Set `ALLOWED_ORIGINS` to the exact Vercel production origin, such as `https://your-project.vercel.app`. If the domain is pending, use `http://localhost:5173` temporarily and update it after deploying Vercel. Separate additional trusted origins with commas.

Include both files in backend/model when committing. Choose a plan with sufficient RAM for TensorFlow and check startup logs and memory usage. Verify that GET /health returns HTTP 200.

## Deploy the UI on Vercel

Import the same repository with root directory `frontend` and the Vite preset. Set `VITE_API_URL` to your actual Render HTTPS origin, such as `https://your-service.onrender.com`, without /predict. Deploy again whenever this build-time variable changes. Add any preview domain you intend to use to Render's allowed origins.

Test a de-identified image from the deployed page. The browser should POST directly to the Render /predict endpoint. The public API requires no login. CORS only controls browser access. Apply rate limits at the hosting edge and avoid logging request bodies.

## Local checks

With Python 3.13 and Node 24, run these commands from the project root in separate terminals.

```sh
cd backend
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python smoke_test.py
.venv/bin/python -m uvicorn main:app --port 8000
```

```sh
cd frontend
npm ci
npm run lint
npm run build
npm run dev
```

The local UI defaults to http://localhost:8000 for API requests.

import os
from contextlib import ExitStack, contextmanager
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from inference import predict_image
from preprocessing import preprocess_image

app = FastAPI(title="Pneumonia Detection API", version="1.0.0")
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000
slots = BoundedSemaphore(2)


@app.middleware("http")
async def limit_uploads(request, call_next):
    if request.method != "POST":
        return await call_next(request)
    # Bound multipart data before FastAPI spools files to disk.
    length = request.headers.get("content-length", "")
    if not length.isdecimal() or "transfer-encoding" in request.headers:
        return JSONResponse({"detail": "Content-Length required"}, status_code=411)
    if len(length) > 10 or int(length) > MAX_BYTES + 65536:
        return JSONResponse({"detail": "Maximum file size is 5 MB"}, status_code=413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[item.strip().rstrip("/") for item in origins.split(",") if item.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@contextmanager
def validated_image(file):
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "Only JPEG and PNG images are supported")
    if file.size is None or file.size > MAX_BYTES:
        raise HTTPException(413, "Maximum file size is 5 MB")
    if not slots.acquire(blocking=False):
        raise HTTPException(503, "Server busy. Please retry shortly.")
    try:
        with ExitStack() as stack:
            try:
                image = stack.enter_context(Image.open(file.file, formats=("JPEG", "PNG")))
                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(413, "Maximum resolution is 16 megapixels")
                image.load()
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                raise HTTPException(400, "Invalid image file") from None
            yield image
    finally:
        slots.release()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload_image(file: UploadFile):
    with validated_image(file) as image:
        return {"filename": file.filename, "width": image.width, "height": image.height,
                "mode": image.mode, "message": "Image uploaded successfully"}


@app.post("/preprocess")
def preprocess(file: UploadFile):
    with validated_image(file) as image:
        data = preprocess_image(image)
    return {"filename": file.filename, "shape": list(data.shape), "dtype": str(data.dtype),
            "min_pixel": float(data.min()), "max_pixel": float(data.max()),
            "message": "Image preprocessed successfully"}


@app.post("/predict")
def predict(file: UploadFile):
    with validated_image(file) as image:
        data = preprocess_image(image)
        result = predict_image(data)
    return {"filename": file.filename, **result,
            "disclaimer": "Educational prototype. Not a medical diagnosis."}


@app.get("/")
def home():
    return {"message": "Pneumonia Detection API is running"}

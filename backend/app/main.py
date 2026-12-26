
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from backend.app.inference.predictor import predictor


app = FastAPI(
    title="PlantDiseaseAI API",
    description="AI-powered plant disease detection API",
    version="1.0.0",
)


# Allow requests from the React development server.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@app.get("/")
def root():
    return {
        "message": "Welcome to PlantDiseaseAI API",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": predictor.model is not None,
        "model_version": predictor.model_version,
        "num_classes": predictor.num_classes,
    }


@app.post("/api/v1/predict")
async def predict_disease(file: UploadFile = File(...)):

    # Validate filename.
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided.",
        )

    # Read at most 10 MB plus one byte to detect oversized uploads.
    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB size limit.",
        )

    # Decode and validate the actual image.
    try:
        image = Image.open(BytesIO(contents))
        image.verify()

        # Reopen after verify, then decode.
        image = Image.open(BytesIO(contents))
        image.load()
        image = image.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image. Upload a valid JPG or PNG.",
        )

    # Run actual ResNet50 inference.
    try:
        result = predictor.predict(image)

    except Exception as exc:
        print("Prediction error:", repr(exc))
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again.",
        )

    return {
        "success": True,
        "prediction": result,
    }

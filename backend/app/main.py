
import os
import uuid
import sqlite3
from datetime import datetime, timezone
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from backend.app.inference.predictor import predictor
from backend.app.database import (
    get_connection,
    initialize_database,
    IMAGE_DIR,
)


MAX_FILE_SIZE = 10 * 1024 * 1024


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="PlantDiseaseAI API",
    description="AI-powered plant disease detection API",
    version="1.0.0",
)


# --------------------------------------------------
# Feedback request schema
# --------------------------------------------------

class FeedbackRequest(BaseModel):
    prediction_id: str

    feedback_type: str

    corrected_class: str | None = Field(
        default=None,
        max_length=200,
    )

    comment: str | None = Field(
        default=None,
        max_length=1000,
    )


# --------------------------------------------------
# Database initialization
# --------------------------------------------------

@app.on_event("startup")
def startup_event():
    initialize_database()


# --------------------------------------------------
# CORS configuration
# --------------------------------------------------

frontend_urls = os.getenv("FRONTEND_URL", "")

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# Add production frontend URLs from environment variable.
if frontend_urls:
    allowed_origins.extend(
        url.strip().rstrip("/")
        for url in frontend_urls.split(",")
        if url.strip()
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Welcome to PlantDiseaseAI API",
        "docs": "/docs",
    }


# --------------------------------------------------
# Health check endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": predictor.model is not None,
        "model_version": predictor.model_version,
        "num_classes": predictor.num_classes,
    }


# --------------------------------------------------
# Plant disease prediction endpoint
# --------------------------------------------------

@app.post("/api/v1/predict")
async def predict_disease(file: UploadFile = File(...)):

    # Validate filename.
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided.",
        )

    # Read at most 10 MB plus one byte.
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
    image_path = None

    try:
        result = predictor.predict(image)

        # Generate a unique ID for this prediction.
        prediction_id = str(uuid.uuid4())

        # Save a normalized JPEG copy of the uploaded image.
        image_filename = f"{prediction_id}.jpg"
        image_path = IMAGE_DIR / image_filename

        image.save(
            image_path,
            format="JPEG",
            quality=95,
        )

        # Store prediction metadata in SQLite.
        created_at = datetime.now(timezone.utc).isoformat()

        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO predictions (
                    prediction_id,
                    image_path,
                    predicted_class,
                    confidence,
                    model_version,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    f"data/feedback/images/{image_filename}",
                    result["predicted_class"],
                    result["confidence"],
                    result["model_version"],
                    created_at,
                ),
            )

        result["prediction_id"] = prediction_id

    except Exception as exc:
        print("Prediction error:", repr(exc))

        # Remove an image saved before a database failure.
        if image_path is not None and image_path.exists():
            image_path.unlink()

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again.",
        )

    return {
        "success": True,
        "prediction": result,
    }


# --------------------------------------------------
# Farmer feedback submission endpoint
# --------------------------------------------------

@app.post("/api/v1/feedback")
def submit_feedback(feedback: FeedbackRequest):

    # Validate feedback type.
    if feedback.feedback_type not in {"agree", "disagree"}:
        raise HTTPException(
            status_code=400,
            detail="Feedback type must be 'agree' or 'disagree'.",
        )

    # Normalize optional text fields.
    corrected_class = (
        feedback.corrected_class.strip()
        if feedback.corrected_class
        else None
    )

    comment = (
        feedback.comment.strip()
        if feedback.comment
        else None
    )

    # Validate prediction ID.
    try:
        uuid.UUID(feedback.prediction_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid prediction ID.",
        )

    # Require a corrected label when farmer disagrees.
    if feedback.feedback_type == "disagree" and not corrected_class:
        raise HTTPException(
            status_code=400,
            detail="Please provide the corrected disease label when disagreeing.",
        )

    # Agreement must not include a corrected class.
    if feedback.feedback_type == "agree" and corrected_class:
        raise HTTPException(
            status_code=400,
            detail="Corrected class should not be provided when agreeing.",
        )

    feedback_id = str(uuid.uuid4())
    submitted_at = datetime.now(timezone.utc).isoformat()

    try:
        with get_connection() as connection:

            # Confirm that the prediction exists.
            prediction = connection.execute(
                """
                SELECT prediction_id, predicted_class
                FROM predictions
                WHERE prediction_id = ?
                """,
                (feedback.prediction_id,),
            ).fetchone()

            if prediction is None:
                raise HTTPException(
                    status_code=404,
                    detail="Prediction not found.",
                )

            # Validate the farmer's corrected class.
            if feedback.feedback_type == "disagree":

                # Check whether the corrected class exists.
                if corrected_class not in predictor.class_to_idx:
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid corrected class. Please select a supported class.",
                    )

                # Corrected class must differ from original prediction.
                if corrected_class == prediction["predicted_class"]:
                    raise HTTPException(
                        status_code=400,
                        detail="Corrected class must differ from the original prediction.",
                    )

            # Save feedback as pending verification.
            connection.execute(
                """
                INSERT INTO feedback (
                    feedback_id,
                    prediction_id,
                    feedback_type,
                    corrected_class,
                    comment,
                    verification_status,
                    submitted_at
                )
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    feedback_id,
                    feedback.prediction_id,
                    feedback.feedback_type,
                    corrected_class,
                    comment,
                    submitted_at,
                ),
            )

    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409,
            detail="Feedback has already been submitted for this prediction.",
        )

    return {
        "success": True,
        "message": "Feedback submitted successfully.",
        "feedback": {
            "feedback_id": feedback_id,
            "prediction_id": feedback.prediction_id,
            "feedback_type": feedback.feedback_type,
            "verification_status": "pending",
            "submitted_at": submitted_at,
        },
    }

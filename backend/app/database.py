
import sqlite3
from pathlib import Path


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEEDBACK_DIR = PROJECT_ROOT / "data" / "feedback"
DATABASE_PATH = FEEDBACK_DIR / "plantdiseaseai.db"
IMAGE_DIR = FEEDBACK_DIR / "images"


def get_connection():
    """Create a connection to the PlantDiseaseAI SQLite database."""

    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database():
    """Create the prediction and feedback tables if they do not exist."""

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                image_path TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                feedback_id TEXT PRIMARY KEY,
                prediction_id TEXT NOT NULL UNIQUE,
                feedback_type TEXT NOT NULL
                    CHECK (feedback_type IN ('agree', 'disagree')),
                corrected_class TEXT,
                comment TEXT,
                verification_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (
                        verification_status IN (
                            'pending',
                            'verified',
                            'rejected',
                            'needs_review'
                        )
                    ),
                submitted_at TEXT NOT NULL,

                FOREIGN KEY (prediction_id)
                    REFERENCES predictions(prediction_id)
                    ON DELETE CASCADE
            )
        """)

    print("PlantDiseaseAI database initialized successfully.")

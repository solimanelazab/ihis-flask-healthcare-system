import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
UPLOAD_ROOT = INSTANCE_DIR / "uploads"


def _database_uri():
    database_url = os.getenv("DATABASE_URL")
    if database_url and database_url.startswith("postgres://"):
        database_url = database_url.replace("postgres://", "postgresql://", 1)

    return database_url or f"sqlite:///{BASE_DIR / 'database' / 'ihis.sqlite3'}"


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "change-this-development-secret")

    SQLALCHEMY_DATABASE_URI = _database_uri()
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    MAX_CONTENT_LENGTH = 16 * 1024 * 1024

    UPLOAD_FOLDER = UPLOAD_ROOT
    ORTHOPEDIC_UPLOAD_FOLDER = UPLOAD_ROOT / "orthopedics"
    ORTHOPEDIC_ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

    ORTHOPEDIC_MODEL_PATH = Path(
        os.getenv(
            "ORTHOPEDIC_MODEL_PATH",
            BASE_DIR / "model" / "best.pt",
        )
    )
    ORTHOPEDIC_AI_CONFIDENCE = float(
        os.getenv("ORTHOPEDIC_AI_CONFIDENCE", "0.25")
    )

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
    APP_ENV = os.getenv("APP_ENV", "development").lower()

    SQLALCHEMY_DATABASE_URI = _database_uri()
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        "pool_pre_ping": True,
        "pool_recycle": 280,
    }
    DATABASE_FOLDER = BASE_DIR / "database"

    MAX_CONTENT_LENGTH = 16 * 1024 * 1024

    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = APP_ENV == "production"
    RATELIMIT_STORAGE_URI = os.getenv("RATELIMIT_STORAGE_URI", "memory://")

    UPLOAD_FOLDER = UPLOAD_ROOT
    DENTAL_UPLOAD_FOLDER = UPLOAD_ROOT / "dental"
    ORTHOPEDIC_UPLOAD_FOLDER = UPLOAD_ROOT / "orthopedics"
    ORTHOPEDIC_ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

    ORTHOPEDIC_MODEL_PATH = Path(
        os.getenv(
            "ORTHOPEDIC_MODEL_PATH",
            BASE_DIR / "model" / "best.onnx",
        )
    )
    ORTHOPEDIC_AI_CONFIDENCE = float(
        os.getenv("ORTHOPEDIC_AI_CONFIDENCE", "0.25")
    )

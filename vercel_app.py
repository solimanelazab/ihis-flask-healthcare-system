"""iHIS entry point for synthetic-data Vercel previews."""

import fcntl
from os import environ
from pathlib import Path
from tempfile import gettempdir

from app import create_app
from app.deployment import prepare_render_database
from config import Config


if environ.get("VERCEL_ENV") != "preview":
    raise RuntimeError("The SQLite iHIS deployment is limited to Vercel previews.")

runtime_dir = Path(gettempdir()) / "ihis-demo"
upload_dir = runtime_dir / "uploads"


class PreviewConfig(Config):
    DATABASE_FOLDER = runtime_dir
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{runtime_dir / 'ihis.sqlite3'}"
    UPLOAD_FOLDER = upload_dir
    DENTAL_UPLOAD_FOLDER = upload_dir / "dental"
    ORTHOPEDIC_UPLOAD_FOLDER = upload_dir / "orthopedics"


app = create_app(PreviewConfig)
with (runtime_dir / "bootstrap.lock").open("a") as bootstrap_lock:
    fcntl.flock(bootstrap_lock, fcntl.LOCK_EX)
    prepare_render_database(app, force=True)

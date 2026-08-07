from pathlib import Path

from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_login import LoginManager
from flask_migrate import Migrate
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import CSRFProtect
from sqlalchemy import inspect, text
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config


db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()
migrate = Migrate()
limiter = Limiter(key_func=get_remote_address)


def create_app(config_object=Config):
    app = Flask(__name__)
    app.config.from_object(config_object)
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    if (
        app.config.get("APP_ENV") == "production"
        and app.config.get("SECRET_KEY") == "change-this-development-secret"
    ):
        raise RuntimeError("SECRET_KEY must be configured in production.")

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
    migrate.init_app(app, db)
    limiter.init_app(app)

    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please sign in to continue."
    login_manager.login_message_category = "warning"

    _create_runtime_directories(app)
    _register_blueprints(app)
    _register_security_headers(app)
    _register_platform_routes(app)
    _register_error_handlers(app)
    from app.commands import register_commands

    register_commands(app)

    return app


def _register_security_headers(app):
    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=()",
        )
        return response


def _register_platform_routes(app):
    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/ready")
    def ready():
        try:
            db.session.execute(text("SELECT 1"))
            dental_columns = {
                column["name"]
                for column in inspect(db.engine).get_columns("dental_imaging")
            }
            required_columns = {
                "clinician_finding",
                "reviewed_by_id",
                "reviewed_at",
            }
            if not required_columns <= dental_columns:
                raise RuntimeError("Pending database migration detected")
        except Exception:
            app.logger.exception("Readiness database check failed")
            return jsonify({"status": "unavailable"}), 503
        return jsonify({"schema": "current", "status": "ready"})


def _register_error_handlers(app):
    for status_code in (400, 401, 403, 404, 413, 429, 500):
        def handler(error, code=status_code):
            if request.path.startswith(("/api/", "/ai-layer/")):
                return jsonify({"error": getattr(error, "description", "Request failed")}), code
            return render_template("errors/error.html", status_code=code), code
        app.register_error_handler(status_code, handler)


def _create_runtime_directories(app):
    directory_keys = (
        "DATABASE_FOLDER",
        "UPLOAD_FOLDER",
        "DENTAL_UPLOAD_FOLDER",
        "ORTHOPEDIC_UPLOAD_FOLDER",
    )

    for key in directory_keys:
        directory = app.config.get(key)
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)


def _register_blueprints(app):
    from app.auth.routes import auth_bp
    from app.dashboard.routes import dashboard_bp
    from app.routes.ai_layer import ai_layer_bp
    from app.routes.api import api_bp
    from app.routes.appointments import appointments_bp
    from app.routes.dental import dental_bp
    from app.routes.emr import emr_bp
    from app.routes.laboratory import laboratory_bp
    from app.routes.orthopedics import orthopedics_bp
    from app.routes.pharmacy import pharmacy_bp
    from app.routes.radiology import radiology_bp
    from app.routes.rehabilitation import rehabilitation_bp

    blueprints = (
        auth_bp,
        dashboard_bp,
        api_bp,
        emr_bp,
        ai_layer_bp,
        appointments_bp,
        laboratory_bp,
        radiology_bp,
        pharmacy_bp,
        dental_bp,
        rehabilitation_bp,
        orthopedics_bp,
    )

    for blueprint in blueprints:
        app.register_blueprint(blueprint)


@login_manager.user_loader
def load_user(user_id):
    from app.models import User

    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None

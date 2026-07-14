from pathlib import Path

from flask import Flask
from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import CSRFProtect

from config import Config


db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()


def create_app(config_object=Config):
    app = Flask(__name__)
    app.config.from_object(config_object)

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please sign in to continue."
    login_manager.login_message_category = "warning"

    _create_runtime_directories(app)
    _register_blueprints(app)

    return app


def _create_runtime_directories(app):
    directory_keys = (
        "UPLOAD_FOLDER",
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

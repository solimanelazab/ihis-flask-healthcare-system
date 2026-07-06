from flask import Flask
from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import CSRFProtect

from config import Config


db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    login_manager.login_view = "auth.login"
    login_manager.login_message_category = "warning"

    from app.auth.routes import auth_bp
    from app.dashboard.routes import dashboard_bp
    from app.routes.api import api_bp
    from app.routes.emr import emr_bp
    from app.routes.ai_layer import ai_layer_bp

    from app.routes.appointments import appointments_bp
    from app.routes.laboratory import laboratory_bp
    from app.routes.radiology import radiology_bp
    from app.routes.pharmacy import pharmacy_bp
    from app.routes.dental import dental_bp
    from app.routes.rehabilitation import rehabilitation_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(emr_bp)
    app.register_blueprint(ai_layer_bp)

    app.register_blueprint(appointments_bp)
    app.register_blueprint(laboratory_bp)
    app.register_blueprint(radiology_bp)
    app.register_blueprint(pharmacy_bp)
    app.register_blueprint(dental_bp)
    app.register_blueprint(rehabilitation_bp)

    return app


@login_manager.user_loader
def load_user(user_id):
    from app.models import User

    return User.query.get(int(user_id))
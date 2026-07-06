from app import create_app, db
from app.models import Role, User, seed_reference_data


class TestConfig:
    SECRET_KEY = "test"
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    WTF_CSRF_ENABLED = False


def test_app_creates_and_seeds_reference_data():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        assert Role.query.filter_by(name="doctor").first() is not None
        assert User.query.filter_by(email="admin@ihis.local").first() is not None


def test_login_page_loads():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()

    client = app.test_client()
    response = client.get("/auth/login")
    assert response.status_code == 200
    assert b"Intelligent Health Information System" in response.data


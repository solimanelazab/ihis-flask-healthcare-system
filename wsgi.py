from app import create_app, db
from app.models import seed_reference_data


app = create_app()


with app.app_context():
    db.create_all()
    seed_reference_data()


if __name__ == "__main__":
    app.run()
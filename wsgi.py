import os

from app import create_app, db
from app.models import seed_reference_data


# Create required local folders on the cloud server.
# Render does not keep empty folders from GitHub, so we create them at runtime.
os.makedirs("database", exist_ok=True)
os.makedirs("instance", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

app = create_app()


with app.app_context():
    db.create_all()
    seed_reference_data()


if __name__ == "__main__":
    app.run()
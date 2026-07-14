from app import create_app, db
from app.models import seed_reference_data


app = create_app()


@app.cli.command("init-db")
def init_db():
    """
    Create missing database tables and insert reference data.

    Run with:
        flask --app app.py init-db
    """

    with app.app_context():
        db.create_all()
        seed_reference_data()
        print("iHIS database initialized successfully.")


if __name__ == "__main__":
    app.run(debug=True)

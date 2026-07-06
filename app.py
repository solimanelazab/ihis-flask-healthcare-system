from app import create_app, db
from app.models import (
    Appointment,
    Patient,
    Role,
    User,
    seed_reference_data,
)


app = create_app()


@app.cli.command("init-db")
def init_db():
    """Create database tables and seed demo data."""
    db.create_all()
    seed_reference_data()
    print("iHIS database initialized.")


@app.shell_context_processor
def make_shell_context():
    return {
        "db": db,
        "User": User,
        "Role": Role,
        "Patient": Patient,
        "Appointment": Appointment,
    }


if __name__ == "__main__":
    app.run(debug=True)


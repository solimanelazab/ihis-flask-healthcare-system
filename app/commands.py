import click
from sqlalchemy.exc import IntegrityError

from app import db
from app.models import Role, User, seed_reference_data


def register_commands(app):
    @app.cli.command("init-db")
    def init_db():
        """Create missing tables and seed non-sensitive reference data."""
        db.create_all()
        seed_reference_data()
        click.echo("iHIS database initialized successfully.")

    @app.cli.command("create-admin")
    @click.option("--email", envvar="IHIS_ADMIN_EMAIL", prompt=True)
    @click.option("--full-name", envvar="IHIS_ADMIN_FULL_NAME", prompt=True)
    @click.option(
        "--password",
        envvar="IHIS_ADMIN_PASSWORD",
        prompt=True,
        hide_input=True,
        confirmation_prompt=True,
    )
    def create_admin(email, full_name, password):
        """Create an administrator without embedding credentials in code."""
        normalized_email = email.strip().lower()
        if len(password) < 12:
            raise click.ClickException(
                "Administrator password must be at least 12 characters."
            )

        seed_reference_data()
        if User.query.filter_by(email=normalized_email).first():
            raise click.ClickException("A user with that email already exists.")

        role = Role.query.filter_by(name="super_admin").one()
        user = User(
            email=normalized_email,
            full_name=full_name.strip(),
            role=role,
        )
        user.set_password(password)
        db.session.add(user)
        try:
            db.session.commit()
        except IntegrityError as exc:
            db.session.rollback()
            raise click.ClickException(
                "Administrator could not be created."
            ) from exc
        click.echo(f"Administrator {normalized_email} created successfully.")

    @app.cli.command("provision-admin")
    @click.option("--email", envvar="IHIS_ADMIN_EMAIL", prompt=True)
    @click.option("--full-name", envvar="IHIS_ADMIN_FULL_NAME", prompt=True)
    @click.option(
        "--password",
        envvar="IHIS_ADMIN_PASSWORD",
        prompt=True,
        hide_input=True,
        confirmation_prompt=True,
    )
    def provision_admin(email, full_name, password):
        """Create or securely recover one administrator account."""
        normalized_email = email.strip().lower()
        normalized_name = full_name.strip()
        if not normalized_email or not normalized_name:
            raise click.ClickException("Email and full name are required.")
        if len(password) < 12:
            raise click.ClickException(
                "Administrator password must be at least 12 characters."
            )

        seed_reference_data()
        role = Role.query.filter_by(name="super_admin").one()
        user = User.query.filter_by(email=normalized_email).first()
        action = "recovered"
        if user is None:
            user = User(email=normalized_email)
            db.session.add(user)
            action = "created"

        user.full_name = normalized_name
        user.role = role
        user.is_active_account = True
        user.deleted_at = None
        user.set_password(password)

        try:
            db.session.commit()
        except IntegrityError as exc:
            db.session.rollback()
            raise click.ClickException(
                "Administrator could not be provisioned."
            ) from exc
        click.echo(f"Administrator {normalized_email} {action} successfully.")

import os

from flask_migrate import stamp, upgrade
from sqlalchemy import inspect

from app import db
from app.models import seed_reference_data
from app.services.admin_accounts import provision_administrator


LEGACY_BASELINE_REVISION = "006ad6672c56"


def prepare_render_database(app, *, force=False):
    """Bring a legacy Render database under Alembic management safely.

    The original deployment created the current baseline tables with
    ``db.create_all()`` and therefore has no ``alembic_version`` table.  Such a
    database must be stamped at the baseline before pending migrations can be
    applied.  Fresh databases are upgraded normally.
    """
    startup_setting = os.getenv("AUTO_MIGRATE_ON_STARTUP")
    if startup_setting is None:
        startup_setting = os.getenv("RENDER", "false")
    if not force and startup_setting.lower() != "true":
        return

    with app.app_context():
        table_names = set(inspect(db.engine).get_table_names())

        if table_names and "alembic_version" not in table_names:
            expected_legacy_tables = {
                name for name in db.metadata.tables if name != "alembic_version"
            }
            missing_tables = expected_legacy_tables - table_names
            if missing_tables:
                missing = ", ".join(sorted(missing_tables))
                raise RuntimeError(
                    "Legacy database is incomplete; refusing to stamp it. "
                    f"Missing tables: {missing}"
                )

            app.logger.info(
                "Stamping the verified legacy database at migration %s",
                LEGACY_BASELINE_REVISION,
            )
            stamp(revision=LEGACY_BASELINE_REVISION)

        upgrade()
        seed_reference_data()
        _provision_bootstrap_administrator(app)
        app.logger.info("Database migrations and reference data are current")


def _provision_bootstrap_administrator(app):
    variable_names = (
        "IHIS_BOOTSTRAP_ADMIN_EMAIL",
        "IHIS_BOOTSTRAP_ADMIN_FULL_NAME",
        "IHIS_BOOTSTRAP_ADMIN_PASSWORD",
    )
    values = [os.getenv(name) for name in variable_names]
    if not any(values):
        return
    if not all(values):
        raise RuntimeError(
            "All IHIS_BOOTSTRAP_ADMIN_* variables must be configured together."
        )

    user, action = provision_administrator(*values)
    app.logger.info(
        "Bootstrap administrator %s %s successfully; remove the three "
        "IHIS_BOOTSTRAP_ADMIN_* variables now",
        user.email,
        action,
    )

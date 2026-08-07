from sqlalchemy.exc import IntegrityError

from app import db
from app.models import Role, User, seed_reference_data


def provision_administrator(email, full_name, password):
    """Create or recover an administrator without logging its credentials."""
    normalized_email = (email or "").strip().lower()
    normalized_name = (full_name or "").strip()
    if not normalized_email or not normalized_name:
        raise ValueError("Email and full name are required.")
    if len(password or "") < 12:
        raise ValueError("Administrator password must be at least 12 characters.")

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
    except IntegrityError:
        db.session.rollback()
        raise
    return user, action

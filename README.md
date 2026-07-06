# iHIS

Phase 1 scaffold for an Intelligent Health Information System based on the provided PDF prompt.

## Run Locally

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
flask --app app:create_app init-db
flask --app app:create_app run
```

Demo login:

- Email: `admin@ihis.local`
- Password: `ChangeMe123!`

## What Is Included

- Flask application factory.
- SQLAlchemy models for core EMR, appointments, lab, radiology, pharmacy, dental, rehabilitation, notifications, messages, audit logs, and AI recommendations.
- Flask-Login authentication.
- CSRF protection.
- Role-aware dashboard.
- AI service placeholders.
- Architecture notes in `docs/ihis_architecture.md`.

## Clinical Principle

Treat the EMR as the source of clinical truth. Every portal should either create validated clinical data, consume validated clinical data, or support operational tasks around that data.

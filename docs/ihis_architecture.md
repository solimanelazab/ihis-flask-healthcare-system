# Intelligent Health Information System Architecture

This project is a phase 1 foundation for the iHIS described in the PDF. The goal is a centralized clinical platform where the patient journey moves cleanly through registration, appointment booking, consultation, orders, results, treatment, follow-up, and administration.

## Medical View

The EMR is the clinical center of the system. Every module should either add information to the EMR or act on information already in it.

- Reception creates or confirms the patient and appointment.
- Nursing records vital signs and monitoring notes.
- Doctors document SOAP notes, diagnoses, prescriptions, lab orders, radiology orders, and care plans.
- Laboratory and radiology complete orders and return validated results.
- Pharmacy verifies prescriptions, checks inventory, and records dispensing.
- Dentistry and rehabilitation keep specialty records linked to the same patient identity.
- Administration and super administrators manage staff, departments, permissions, audit logs, and system health.

## Programmer View

The application uses Flask blueprints so each domain can grow independently:

- `app/auth`: login and logout.
- `app/dashboard`: role-aware dashboards.
- `app/routes`: EMR and REST API endpoints.
- `app/models`: SQLAlchemy schema.
- `app/services/ai`: placeholder interfaces for future AI modules.
- `docs`: architecture and learning notes.
- `tests`: automated checks.

The database starts with SQLite but uses SQLAlchemy models to keep a later PostgreSQL or MySQL migration realistic.

## Security Baseline

The current foundation includes password hashing, Flask-Login session management, role records, CSRF protection for forms, soft-delete fields, timestamps, and an audit-log table. Production deployment still needs HTTPS, strong secret management, encrypted backups, formal access policies, file scanning, and compliance review.

## Suggested Phases

1. Finish patient registration, staff registration, and role-permission screens.
2. Build appointment CRUD and queue management.
3. Expand EMR workflows: SOAP notes, ICD-10 diagnoses, vitals, allergies, documents.
4. Add lab, radiology, pharmacy, dental, and rehabilitation workflows.
5. Add reporting, PDF generation, and audit dashboards.
6. Add AI modules only after the clinical data is structured and validated.


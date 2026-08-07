# iHIS — Integrated Health Information System

iHIS is a Flask-based academic healthcare information system connecting patient registration, EMR documentation, appointments, laboratory, radiology, pharmacy, dental care, orthopedics, rehabilitation, and clinician-reviewed AI assistance.

> Medical disclaimer: iHIS and its AI components are research and documentation-support tools. AI output is not a diagnosis and must be reviewed by a qualified clinician before it enters the medical record. Do not use this project with identifiable patient data until local privacy, security, regulatory, backup, and clinical-governance requirements have been formally satisfied.

## Main capabilities

- Role-restricted authentication and patient-centered EMR.
- Patient registration, duplicate protection, editing, search, and non-destructive archival.
- SOAP notes, diagnoses, vital signs, prescriptions, appointments, laboratory results, radiology reports, and rehabilitation assessments.
- Dental records with FDI clinician findings and private individual-tooth ONNX segmentation output.
- Orthopedic cases, protected radiographs, real ONNX fracture detection, and clinician review.
- OpenAI-assisted SOAP parsing with preview, edit, explicit clinician approval, audit logging, and optional ICD-10 suggestions.
- CSRF protection, login throttling, secure-cookie production defaults, security headers, health/readiness endpoints, and versioned database migrations.

## Architecture

- `app/__init__.py`: Flask factory and extensions.
- `app/models/`: SQLAlchemy clinical and operational data model.
- `app/routes/`: module blueprints.
- `app/services/`: authorization and AI/inference services.
- `app/templates/`, `app/static/`: server-rendered interface.
- `migrations/`: Alembic/Flask-Migrate schema history.
- `models/`, `model/`: production ONNX inference artifacts.
- `tests/`: synthetic-data regression suite.

SQLite is supported for local demonstration. PostgreSQL is required for durable multi-user deployment. Medical files are stored privately under `instance/uploads`; production requires a persistent disk or an object-storage integration. The Render web filesystem alone is not durable.

## Local setup

Requires Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
flask --app app:create_app db upgrade
flask --app app:create_app init-db
flask --app app:create_app create-admin
flask --app app:create_app run
```

`create-admin` prompts for a unique email, name, and password of at least 12 characters. No default password is embedded or automatically deployed.

To recover an administrator on an existing deployment, run
`flask --app app:create_app provision-admin`. It securely prompts for the
account details, creates the account when missing, or resets and reactivates
the matching administrator account.

## Environment variables

Copy `.env.example` and configure at minimum `SECRET_KEY`. Production also requires `APP_ENV=production` and a PostgreSQL `DATABASE_URL`. `OPENAI_API_KEY` is required only for clinical-note parsing. Model paths and thresholds are configurable; confidence thresholds must never be changed merely to make results look better.

## Database changes

Create a migration after an intentional model change:

```bash
flask --app app:create_app db migrate -m "Describe schema change"
flask --app app:create_app db upgrade
```

Always back up and inspect an existing database before upgrading. Never delete or recreate a production clinical database to resolve schema drift. A legacy database created before Alembic must be inspected and deliberately stamped or migrated by an operator; do not blindly run the initial baseline over populated tables.

## AI models

Dental segmentation uses the 640px `models/dental_tooth_yolo_640.onnx`
instance-segmentation model from the Dental Tooth Segmentation project at
source commit `6395fd3`. Input radiographs are decoded as BGR, letterboxed to
640×640, converted to RGB/NCHW float32, and normalized to 0–1. ONNX outputs are
decoded from 300 detections and 32 mask prototypes, filtered at the verified
0.25 detection confidence, reconstructed at original resolution, and binarized
at 0.5. The model produces individual display masks and internal T01-style
instance labels; these are not FDI or Universal clinical tooth numbers.

Orthopedic fracture detection uses `model/best.onnx`. In production, set
`DENTAL_AI_SERVICE_URL` to the separately deployed Dental service and configure
the same long `DENTAL_AI_SERVICE_TOKEN` secret on both services. iHIS then does
not load the Dental model into its own process, avoiding combined-model memory
pressure. When the URL is absent, lazy local ONNX inference remains available
as an offline fallback. TensorFlow, LiteRT, PyTorch, and Ultralytics are
excluded from production because they are not needed for inference. Never
commit the service token. Local Dental model settings can
be overridden with `DENTAL_MODEL_PATH`, `DENTAL_MODEL_INPUT_SIZE`,
`DENTAL_CONFIDENCE_THRESHOLD`, `DENTAL_IOU_THRESHOLD`,
`DENTAL_MAX_DETECTIONS`, and `DENTAL_OVERLAY_ALPHA`; the defaults reproduce the
standalone deployment pipeline.

Supported Dental and Orthopedic uploads are JPEG/PNG with size and image-content validation. Results are stored outside the public static tree and served only through authenticated, role-restricted routes. A missing model, invalid image, or inference error returns a controlled failure and does not crash the application.

## Testing

All tests use synthetic identities and in-memory databases:

```bash
python -m pytest -q
python -m compileall app tests app.py wsgi.py
```

The suite covers startup/seeding, authentication, role denial, patient lifecycle, appointments, laboratory, radiology, rehabilitation, protected Dental files, FDI findings, AI clinician approval, migrations/configuration assumptions, readiness, security headers, and error handling.

## Render deployment

`render.yaml` defines a one-worker, threaded Gunicorn service and PostgreSQL database. The pre-deploy command applies migrations and seeds only non-sensitive reference data. After the first successful deployment, open a Render shell and run:

```bash
flask --app app:create_app create-admin
```

Use `provision-admin` instead when the administrator may already exist.

On a Render plan without Shell access, temporarily configure
`IHIS_BOOTSTRAP_ADMIN_EMAIL`, `IHIS_BOOTSTRAP_ADMIN_FULL_NAME`, and
`IHIS_BOOTSTRAP_ADMIN_PASSWORD`, then deploy. With persistent PostgreSQL,
remove all three variables after the first successful sign-in and redeploy.
When using Render's ephemeral filesystem with SQLite, retain the variables so
the demonstration administrator is recreated after instance replacement; do
not store clinical or other durable data in that configuration.

Configure a persistent disk mounted for `instance/uploads`, or replace local medical-file storage with private object storage before production use. A free/ephemeral filesystem is suitable only for synthetic demonstrations. Use `/health` for liveness and `/ready` for database readiness.

## Known limitations

- This is not a certified medical device or production EHR.
- Formal consent, privacy, retention, encryption-at-rest, disaster recovery, vulnerability scanning, and jurisdiction-specific compliance remain deployment-owner responsibilities.
- DICOM/PACS, terminology-server validation, e-prescribing, billing, and interoperability standards such as FHIR are not fully implemented.
- In-memory rate limiting is appropriate for the configured single worker; horizontally scaled deployment should use Redis via `RATELIMIT_STORAGE_URI`.

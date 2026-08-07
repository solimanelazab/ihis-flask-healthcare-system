import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import inspect, text

from app import create_app, db
from app.deployment import prepare_render_database
from app.models import (
    Appointment,
    DentalImaging,
    DentalChart,
    DentalRecord,
    Diagnosis,
    Doctor,
    LabOrder,
    LabResult,
    MedicalRecord,
    Patient,
    RadiologyOrder,
    RadiologyReport,
    Role,
    TherapyAssessment,
    User,
    seed_reference_data,
)


class TestConfig:
    SECRET_KEY = "test"
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    WTF_CSRF_ENABLED = False
    RATELIMIT_ENABLED = False


def test_app_creates_and_seeds_reference_data():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        assert Role.query.filter_by(name="doctor").first() is not None
        assert User.query.count() == 0

    response = app.test_client().get("/ready")
    assert response.status_code == 200
    assert response.get_json() == {"schema": "current", "status": "ready"}


def test_render_startup_migrates_legacy_database_without_data_loss(tmp_path):
    database_path = tmp_path / "legacy.sqlite3"

    class LegacyConfig(TestConfig):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{database_path}"

    app = create_app(LegacyConfig)
    with app.app_context():
        db.create_all()
        db.session.execute(text("DROP TABLE dental_imaging"))
        db.session.execute(
            text(
                """
                CREATE TABLE dental_imaging (
                    id INTEGER PRIMARY KEY,
                    patient_id INTEGER,
                    image_path VARCHAR(255) NOT NULL,
                    segmentation_results TEXT,
                    created_at DATETIME NOT NULL,
                    FOREIGN KEY(patient_id) REFERENCES patients (id)
                )
                """
            )
        )
        db.session.execute(
            text(
                """
                INSERT INTO dental_imaging
                    (id, image_path, segmentation_results, created_at)
                VALUES
                    (41, 'legacy/original.png', '{}', '2026-08-07 00:00:00')
                """
            )
        )
        db.session.commit()

    prepare_render_database(app, force=True)

    with app.app_context():
        columns = {
            column["name"]
            for column in inspect(db.engine).get_columns("dental_imaging")
        }
        assert {"clinician_finding", "reviewed_by_id", "reviewed_at"} <= columns
        preserved = db.session.execute(
            text("SELECT image_path FROM dental_imaging WHERE id = 41")
        ).scalar_one()
        assert preserved == "legacy/original.png"
        revision = db.session.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one()
        assert revision == "fd2352e81481"


def test_render_bootstrap_environment_provisions_admin(tmp_path, monkeypatch):
    database_path = tmp_path / "bootstrap.sqlite3"

    class BootstrapConfig(TestConfig):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{database_path}"

    monkeypatch.setenv("IHIS_BOOTSTRAP_ADMIN_EMAIL", "owner@example.test")
    monkeypatch.setenv("IHIS_BOOTSTRAP_ADMIN_FULL_NAME", "Bootstrap Owner")
    monkeypatch.setenv(
        "IHIS_BOOTSTRAP_ADMIN_PASSWORD",
        "SyntheticBootstrapPassword123!",
    )

    app = create_app(BootstrapConfig)
    prepare_render_database(app, force=True)

    with app.app_context():
        user = User.query.filter_by(email="owner@example.test").one()
        assert user.full_name == "Bootstrap Owner"
        assert user.role.name == "super_admin"
        assert user.check_password("SyntheticBootstrapPassword123!")


def test_login_page_loads():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        role = Role.query.filter_by(name="super_admin").one()
        user = User(
            email="admin@ihis.local",
            full_name="Test Administrator",
            role=role,
        )
        user.set_password("SyntheticPassword123!")
        db.session.add(user)
        db.session.commit()

    client = app.test_client()
    response = client.get("/auth/login")
    assert response.status_code == 200
    assert b"Intelligent Health Information System" in response.data


def test_provision_admin_creates_and_recovers_account():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()

    runner = app.test_cli_runner()
    created = runner.invoke(
        args=[
            "provision-admin",
            "--email",
            "owner@example.test",
            "--full-name",
            "Test Owner",
            "--password",
            "SyntheticPassword123!",
        ]
    )
    assert created.exit_code == 0
    assert "created successfully" in created.output

    recovered = runner.invoke(
        args=[
            "provision-admin",
            "--email",
            "owner@example.test",
            "--full-name",
            "Recovered Owner",
            "--password",
            "DifferentSyntheticPassword456!",
        ]
    )
    assert recovered.exit_code == 0
    assert "recovered successfully" in recovered.output

    with app.app_context():
        user = User.query.filter_by(email="owner@example.test").one()
        assert user.full_name == "Recovered Owner"
        assert user.role.name == "super_admin"
        assert user.is_active
        assert user.check_password("DifferentSyntheticPassword456!")


def _clinical_client():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        role = Role.query.filter_by(name="super_admin").one()
        user = User(
            email="admin@ihis.local",
            full_name="Synthetic Administrator",
            role=role,
        )
        user.set_password("SyntheticPassword123!")
        db.session.add(user)
        db.session.flush()
        doctor = Doctor(user_id=user.id, license_number="TEST-DOCTOR")
        patient = Patient(
            full_name="Test Patient",
            medical_record_number="MRN-TEST-001",
        )
        db.session.add_all([doctor, patient])
        db.session.commit()
        doctor_id = doctor.id
        patient_id = patient.id

    client = app.test_client()
    response = client.post(
        "/auth/login",
        data={
            "email": "admin@ihis.local",
            "password": "SyntheticPassword123!",
        },
    )
    assert response.status_code == 302
    return app, client, patient_id, doctor_id


def test_appointment_creation_uses_scheduled_at():
    app, client, patient_id, _ = _clinical_client()

    response = client.post(
        "/appointments/new",
        data={
            "patient_id": patient_id,
            "appointment_date": "2026-08-10T09:30",
            "reason": "Follow-up",
            "status": "scheduled",
        },
    )

    assert response.status_code == 302
    with app.app_context():
        appointment = Appointment.query.one()
        assert appointment.scheduled_at.isoformat() == "2026-08-10T09:30:00"


def test_laboratory_order_and_result_match_schema():
    app, client, patient_id, doctor_id = _clinical_client()
    response = client.post(
        "/laboratory/orders/new",
        data={
            "patient_id": patient_id,
            "doctor_id": doctor_id,
            "test_name": "CBC",
            "priority": "urgent",
        },
    )
    assert response.status_code == 302

    with app.app_context():
        order = LabOrder.query.one()
        order_id = order.id
        assert order.doctor_id == doctor_id
        assert order.status == "ordered"

    response = client.post(
        f"/laboratory/orders/{order_id}/result",
        data={
            "result_value": "13.5",
            "reference_range": "12-16",
            "interpretation": "normal",
        },
    )
    assert response.status_code == 302
    with app.app_context():
        result = LabResult.query.one()
        assert result.result_value == "13.5"
        assert result.interpretation == "normal"
        assert result.validated_by_id is not None


def test_radiology_order_and_report_match_schema():
    app, client, patient_id, doctor_id = _clinical_client()
    response = client.post(
        "/radiology/orders/new",
        data={
            "patient_id": patient_id,
            "doctor_id": doctor_id,
            "modality": "X-ray",
            "body_part": "Chest",
        },
    )
    assert response.status_code == 302

    with app.app_context():
        order = RadiologyOrder.query.one()
        order_id = order.id
        assert order.modality == "X-ray"
        assert order.doctor_id == doctor_id

    response = client.post(
        f"/radiology/orders/{order_id}/report",
        data={
            "findings": "No acute finding",
            "impression": "Normal study",
            "image_link": "study://test",
        },
    )
    assert response.status_code == 302
    with app.app_context():
        report = RadiologyReport.query.one()
        assert report.impression == "Normal study"


def test_patient_role_cannot_access_staff_clinical_queues():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        role = Role.query.filter_by(name="patient").one()
        user = User(
            email="synthetic.patient@example.test",
            full_name="Synthetic Patient User",
            role=role,
        )
        user.set_password("SyntheticPassword123!")
        db.session.add(user)
        db.session.commit()

    client = app.test_client()
    client.post(
        "/auth/login",
        data={
            "email": "synthetic.patient@example.test",
            "password": "SyntheticPassword123!",
        },
    )

    for path in (
        "/emr/patients",
        "/laboratory/",
        "/radiology/",
        "/pharmacy/",
        "/dental/",
        "/orthopedics/",
        "/patients",
        "/ai/clinical/1",
    ):
        assert client.get(path).status_code == 403


def test_dental_ai_files_require_authorized_access(tmp_path):
    class DentalTestConfig(TestConfig):
        DENTAL_UPLOAD_FOLDER = tmp_path / "dental"

    app = create_app(DentalTestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        admin_role = Role.query.filter_by(name="super_admin").one()
        admin = User(
            email="dental.admin@example.test",
            full_name="Dental Test Administrator",
            role=admin_role,
        )
        admin.set_password("SyntheticPassword123!")
        imaging = DentalImaging(
            image_path="request-id/original.png",
            segmentation_results=json.dumps(
                {"result_files": {"original": "original.png"}}
            ),
        )
        db.session.add_all([admin, imaging])
        db.session.commit()
        imaging_id = imaging.id

    result_directory = tmp_path / "dental" / "request-id"
    result_directory.mkdir(parents=True)
    (result_directory / "original.png").write_bytes(b"synthetic-image")

    anonymous = app.test_client()
    assert (
        anonymous.get(f"/dental/imaging/{imaging_id}/file/original").status_code
        == 302
    )

    client = app.test_client()
    client.post(
        "/auth/login",
        data={
            "email": "dental.admin@example.test",
            "password": "SyntheticPassword123!",
        },
    )
    response = client.get(f"/dental/imaging/{imaging_id}/file/original")
    assert response.status_code == 200
    assert response.data == b"synthetic-image"
    assert response.headers["Cache-Control"].startswith("private")


def test_new_dental_yolo_upload_patient_history_and_validation(tmp_path):
    model_path = Path(__file__).parents[1] / "models" / "dental_tooth_yolo_640.onnx"

    class DentalInferenceConfig(TestConfig):
        DENTAL_UPLOAD_FOLDER = tmp_path / "dental"
        DENTAL_MODEL_PATH = model_path

    app = create_app(DentalInferenceConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        role = Role.query.filter_by(name="super_admin").one()
        user = User(
            email="dental.inference@example.test",
            full_name="Dental Inference Tester",
            role=role,
        )
        user.set_password("SyntheticPassword123!")
        patient = Patient(
            full_name="Dental AI Patient",
            medical_record_number="DENTAL-AI-001",
        )
        db.session.add_all([user, patient])
        db.session.commit()
        patient_id = patient.id

    client = app.test_client()
    client.post(
        "/auth/login",
        data={
            "email": "dental.inference@example.test",
            "password": "SyntheticPassword123!",
        },
    )

    no_file = client.post("/dental/upload", data={"patient_id": patient_id})
    assert no_file.status_code == 400

    invalid = client.post(
        "/dental/upload",
        data={
            "patient_id": patient_id,
            "xray_image": (BytesIO(b"not-an-image"), "invalid.png"),
        },
        content_type="multipart/form-data",
    )
    assert invalid.status_code == 422

    horizontal_gradient = np.tile(
        np.linspace(20, 230, 640, dtype=np.uint8),
        (320, 1),
    )
    synthetic_radiograph = cv2.cvtColor(horizontal_gradient, cv2.COLOR_GRAY2BGR)
    encoded, png = cv2.imencode(".png", synthetic_radiograph)
    assert encoded

    response = client.post(
        "/dental/upload",
        data={
            "patient_id": patient_id,
            "xray_image": (BytesIO(png.tobytes()), "synthetic-panorama.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    result = payload["segmentation_results"]
    assert result["model_name"] == "Dental YOLO individual-tooth segmentation 640"
    assert result["input_shape"] == [1, 3, 640, 640]
    assert result["review_status"] == "needs_review"
    assert set(result["result_urls"]) == {
        "original",
        "instance_mask",
        "colored_teeth",
        "instance_contours",
    }

    with app.app_context():
        imaging = DentalImaging.query.one()
        assert imaging.patient_id == patient_id
        assert imaging.reviewed_at is None
        stored = json.loads(imaging.segmentation_results)
        assert stored["numbering_system"] is None
        assert stored["model_source_commit"] == "6395fd3"

    history = client.get(f"/emr/patients/{patient_id}")
    assert history.status_code == 200
    assert b"Dental AI History" in history.data
    assert b"Needs review" in history.data


def test_patient_create_edit_duplicate_protection_and_archive():
    app, client, _, _ = _clinical_client()
    patient_data = {
        "full_name": "Synthetic Patient Two",
        "medical_record_number": "test002",
        "national_id": "SYNTHETIC-ID-002",
        "date_of_birth": "1990-01-02",
        "sex": "Female",
        "blood_type": "O+",
    }
    response = client.post("/emr/patients/new", data=patient_data)
    assert response.status_code == 302

    with app.app_context():
        patient = Patient.query.filter_by(medical_record_number="TEST002").one()
        patient_id = patient.id

    duplicate = client.post("/emr/patients/new", data=patient_data)
    assert duplicate.status_code == 409

    edited = dict(patient_data)
    edited["full_name"] = "Synthetic Patient Updated"
    response = client.post(f"/emr/patients/{patient_id}/edit", data=edited)
    assert response.status_code == 302
    assert client.get(f"/emr/patients/{patient_id}").status_code == 200

    response = client.post(f"/emr/patients/{patient_id}/archive")
    assert response.status_code == 302
    assert client.get(f"/emr/patients/{patient_id}").status_code == 404
    with app.app_context():
        archived = db.session.get(Patient, patient_id)
        assert archived.deleted_at is not None


def test_clinician_must_explicitly_approve_ai_note_before_emr_save():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        role = Role.query.filter_by(name="doctor").one()
        user = User(
            email="synthetic.doctor@example.test",
            full_name="Synthetic Doctor",
            role=role,
        )
        user.set_password("SyntheticPassword123!")
        patient = Patient(full_name="AI Test Patient", medical_record_number="AI-001")
        db.session.add_all([user, patient])
        db.session.flush()
        doctor = Doctor(user_id=user.id, license_number="SYNTHETIC-AI-DOCTOR")
        db.session.add(doctor)
        db.session.commit()
        patient_id = patient.id

    client = app.test_client()
    client.post(
        "/auth/login",
        data={
            "email": "synthetic.doctor@example.test",
            "password": "SyntheticPassword123!",
        },
    )
    response = client.post(
        f"/ai-layer/patients/{patient_id}/approve-soap",
        json={
            "soap": {
                "subjective": "Reviewed subjective",
                "objective": "Reviewed objective",
                "assessment": "Reviewed assessment",
                "plan": "Reviewed plan",
            },
            "icd10_codes": [
                {"code": "Z00.0", "description": "Synthetic test code"}
            ],
        },
    )
    assert response.status_code == 201
    with app.app_context():
        record = MedicalRecord.query.one()
        diagnosis = Diagnosis.query.one()
        assert record.visit_type == "Clinician-approved AI SOAP Note"
        assert diagnosis.medical_record_id == record.id


def test_appointment_status_and_rehabilitation_workflows():
    app, client, patient_id, _ = _clinical_client()
    client.post(
        "/appointments/new",
        data={
            "patient_id": patient_id,
            "appointment_date": "2026-08-11T10:00",
            "status": "scheduled",
        },
    )
    with app.app_context():
        appointment_id = Appointment.query.one().id

    response = client.post(
        f"/appointments/{appointment_id}/status",
        data={"status": "checked_in"},
    )
    assert response.status_code == 302

    response = client.post(
        "/rehabilitation/",
        data={
            "patient_id": patient_id,
            "pain_score": "4",
            "mobility_score": "70",
            "strength_summary": "Synthetic strength assessment",
            "goals": "Synthetic mobility goal",
        },
    )
    assert response.status_code == 302
    with app.app_context():
        assert Appointment.query.one().status == "checked_in"
        assessment = TherapyAssessment.query.one()
        assert assessment.patient_id == patient_id
        assert assessment.mobility_score == 70


def test_dental_fdi_record_and_clinician_ai_review():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        seed_reference_data()
        role = Role.query.filter_by(name="doctor").one()
        user = User(email="dentist@example.test", full_name="Synthetic Dentist", role=role)
        user.set_password("SyntheticPassword123!")
        patient = Patient(full_name="Dental Patient", medical_record_number="DEN-001")
        imaging = DentalImaging(image_path="request/original.png", segmentation_results="{}")
        db.session.add_all([user, patient, imaging])
        db.session.commit()
        patient_id, imaging_id = patient.id, imaging.id

    client = app.test_client()
    client.post("/auth/login", data={"email": "dentist@example.test", "password": "SyntheticPassword123!"})
    response = client.post(
        "/dental/records",
        data={"patient_id": patient_id, "history": "Synthetic dental history"},
    )
    assert response.status_code == 201
    record_id = response.get_json()["record_id"]
    response = client.post(
        f"/dental/records/{record_id}/findings",
        data={"tooth_code": "11", "condition": "Synthetic restoration"},
    )
    assert response.status_code == 201
    response = client.post(
        f"/dental/imaging/{imaging_id}/review",
        data={"clinician_finding": "Clinician-confirmed synthetic finding"},
    )
    assert response.status_code == 200
    with app.app_context():
        assert DentalRecord.query.one().numbering_system == "FDI"
        assert DentalChart.query.one().tooth_code == "11"
        assert DentalImaging.query.one().reviewed_by_id is not None


def test_health_readiness_security_headers_and_error_pages():
    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
    client = app.test_client()
    health = client.get("/health")
    ready = client.get("/ready")
    missing = client.get("/missing-page")
    assert health.get_json() == {"status": "ok"}
    assert ready.get_json() == {"schema": "current", "status": "ready"}
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert missing.status_code == 404
    assert b"No clinical data was changed" in missing.data


def test_production_rejects_default_secret():
    class UnsafeProductionConfig(TestConfig):
        APP_ENV = "production"
        SECRET_KEY = "change-this-development-secret"

    try:
        create_app(UnsafeProductionConfig)
    except RuntimeError as exc:
        assert "SECRET_KEY" in str(exc)
    else:
        raise AssertionError("Production accepted the development secret")


def test_dashboard_uses_database_counts_not_fabricated_financial_metrics():
    _, client, _, _ = _clinical_client()
    response = client.get("/")
    assert response.status_code == 200
    assert b"Not configured" in response.data
    assert b"SAR 84,250" not in response.data
    assert b"99.9%" not in response.data

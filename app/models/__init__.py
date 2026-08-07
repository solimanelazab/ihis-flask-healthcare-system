from datetime import UTC, datetime

from flask_login import UserMixin
from sqlalchemy import CheckConstraint, Index
from werkzeug.security import check_password_hash, generate_password_hash

from app import db


def utcnow():
    """Return naive UTC for compatibility with existing DateTime columns."""
    return datetime.now(UTC).replace(tzinfo=None)


role_permissions = db.Table(
    "role_permissions",
    db.Column(
        "role_id",
        db.Integer,
        db.ForeignKey("roles.id"),
        primary_key=True,
    ),
    db.Column(
        "permission_id",
        db.Integer,
        db.ForeignKey("permissions.id"),
        primary_key=True,
    ),
)


class TimestampMixin:
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    updated_at = db.Column(
        db.DateTime,
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )
    deleted_at = db.Column(db.DateTime)


class Role(db.Model, TimestampMixin):
    __tablename__ = "roles"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), unique=True, nullable=False, index=True)
    label = db.Column(db.String(120), nullable=False)
    permissions = db.relationship(
        "Permission",
        secondary=role_permissions,
        lazy="subquery",
    )


class Permission(db.Model, TimestampMixin):
    __tablename__ = "permissions"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), unique=True, nullable=False)
    description = db.Column(db.String(255))


class User(UserMixin, db.Model, TimestampMixin):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    full_name = db.Column(db.String(160), nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    is_active_account = db.Column(db.Boolean, default=True, nullable=False)
    role_id = db.Column(db.Integer, db.ForeignKey("roles.id"), nullable=False)
    role = db.relationship("Role")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    @property
    def is_active(self):
        return self.is_active_account and self.deleted_at is None


class Department(db.Model, TimestampMixin):
    __tablename__ = "departments"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), unique=True, nullable=False)


class Specialty(db.Model, TimestampMixin):
    __tablename__ = "specialties"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), unique=True, nullable=False)
    department_id = db.Column(db.Integer, db.ForeignKey("departments.id"))
    department = db.relationship("Department")


class Patient(db.Model, TimestampMixin):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        unique=True,
        nullable=True,
    )
    full_name = db.Column(
        db.String(160),
        nullable=False,
        default="Unnamed Patient",
    )
    national_id = db.Column(
        db.String(80),
        unique=True,
        nullable=True,
        index=True,
    )
    medical_record_number = db.Column(
        db.String(40),
        unique=True,
        nullable=False,
        index=True,
    )
    date_of_birth = db.Column(db.Date, nullable=True)
    sex = db.Column(db.String(20), nullable=True)
    phone = db.Column(db.String(40), nullable=True)
    address = db.Column(db.String(255), nullable=True)
    blood_type = db.Column(db.String(8), nullable=True)
    allergies = db.Column(db.Text, nullable=True)
    chronic_diseases = db.Column(db.Text, nullable=True)

    user = db.relationship("User")


class DentalImaging(db.Model):
    __tablename__ = "dental_imaging"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=True,
        index=True,
    )
    image_path = db.Column(db.String(255), nullable=False)
    segmentation_results = db.Column(db.Text, nullable=True)
    clinician_finding = db.Column(db.Text, nullable=True)
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    reviewed_at = db.Column(db.DateTime)
    created_at = db.Column(
        db.DateTime,
        default=utcnow,
        nullable=False,
    )

    patient = db.relationship("Patient")
    reviewed_by = db.relationship("User")


class Doctor(db.Model, TimestampMixin):
    __tablename__ = "doctors"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        unique=True,
        nullable=False,
    )
    specialty_id = db.Column(db.Integer, db.ForeignKey("specialties.id"))
    license_number = db.Column(db.String(80), unique=True)

    user = db.relationship("User")
    specialty = db.relationship("Specialty")


class Appointment(db.Model, TimestampMixin):
    __tablename__ = "appointments"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    doctor_id = db.Column(db.Integer, db.ForeignKey("doctors.id"), index=True)
    scheduled_at = db.Column(db.DateTime, nullable=False, index=True)
    status = db.Column(db.String(40), default="scheduled", nullable=False)
    reason = db.Column(db.String(255))

    patient = db.relationship("Patient")
    doctor = db.relationship("Doctor")


class MedicalRecord(db.Model, TimestampMixin):
    __tablename__ = "medical_records"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    doctor_id = db.Column(db.Integer, db.ForeignKey("doctors.id"))
    visit_type = db.Column(db.String(80))
    subjective = db.Column(db.Text)
    objective = db.Column(db.Text)
    assessment = db.Column(db.Text)
    plan = db.Column(db.Text)
    signed_at = db.Column(db.DateTime)

    patient = db.relationship("Patient")
    doctor = db.relationship("Doctor")


class Diagnosis(db.Model, TimestampMixin):
    __tablename__ = "diagnoses"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    medical_record_id = db.Column(
        db.Integer,
        db.ForeignKey("medical_records.id"),
    )
    icd10_code = db.Column(db.String(20), index=True)
    description = db.Column(db.String(255), nullable=False)
    status = db.Column(db.String(40), default="active")


class Medication(db.Model, TimestampMixin):
    __tablename__ = "medications"

    id = db.Column(db.Integer, primary_key=True)
    generic_name = db.Column(db.String(160), nullable=False, index=True)
    brand_name = db.Column(db.String(160))
    form = db.Column(db.String(80))
    strength = db.Column(db.String(80))


class Prescription(db.Model, TimestampMixin):
    __tablename__ = "prescriptions"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    doctor_id = db.Column(
        db.Integer,
        db.ForeignKey("doctors.id"),
        nullable=False,
    )
    medication_id = db.Column(
        db.Integer,
        db.ForeignKey("medications.id"),
        nullable=False,
    )
    dose = db.Column(db.String(120), nullable=False)
    frequency = db.Column(db.String(120), nullable=False)
    duration = db.Column(db.String(120))
    status = db.Column(db.String(40), default="active")

    medication = db.relationship("Medication")


class VitalSign(db.Model, TimestampMixin):
    __tablename__ = "vital_signs"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    recorded_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    temperature_c = db.Column(db.Float)
    heart_rate = db.Column(db.Integer)
    respiratory_rate = db.Column(db.Integer)
    systolic_bp = db.Column(db.Integer)
    diastolic_bp = db.Column(db.Integer)
    oxygen_saturation = db.Column(db.Float)
    pain_score = db.Column(db.Integer)


class LabOrder(db.Model, TimestampMixin):
    __tablename__ = "lab_orders"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    doctor_id = db.Column(
        db.Integer,
        db.ForeignKey("doctors.id"),
        nullable=False,
    )
    test_name = db.Column(db.String(160), nullable=False)
    priority = db.Column(db.String(40), default="routine")
    status = db.Column(db.String(40), default="ordered", index=True)

    patient = db.relationship("Patient")
    doctor = db.relationship("Doctor")


class LabResult(db.Model, TimestampMixin):
    __tablename__ = "lab_results"

    id = db.Column(db.Integer, primary_key=True)
    order_id = db.Column(
        db.Integer,
        db.ForeignKey("lab_orders.id"),
        nullable=False,
    )
    result_value = db.Column(db.String(120))
    unit = db.Column(db.String(40))
    reference_range = db.Column(db.String(120))
    interpretation = db.Column(db.String(80))
    validated_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))

    order = db.relationship("LabOrder")


class RadiologyOrder(db.Model, TimestampMixin):
    __tablename__ = "radiology_orders"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    doctor_id = db.Column(
        db.Integer,
        db.ForeignKey("doctors.id"),
        nullable=False,
    )
    modality = db.Column(db.String(80), nullable=False)
    body_part = db.Column(db.String(120))
    status = db.Column(db.String(40), default="requested", index=True)

    patient = db.relationship("Patient")
    doctor = db.relationship("Doctor")


class RadiologyReport(db.Model, TimestampMixin):
    __tablename__ = "radiology_reports"

    id = db.Column(db.Integer, primary_key=True)
    order_id = db.Column(
        db.Integer,
        db.ForeignKey("radiology_orders.id"),
        nullable=False,
    )
    findings = db.Column(db.Text)
    impression = db.Column(db.Text)
    image_link = db.Column(db.String(500))

    order = db.relationship("RadiologyOrder")


class PharmacyInventory(db.Model, TimestampMixin):
    __tablename__ = "pharmacy_inventory"

    id = db.Column(db.Integer, primary_key=True)
    medication_id = db.Column(
        db.Integer,
        db.ForeignKey("medications.id"),
        nullable=False,
    )
    quantity_on_hand = db.Column(db.Integer, default=0, nullable=False)
    reorder_level = db.Column(db.Integer, default=10, nullable=False)

    medication = db.relationship("Medication")


class DentalRecord(db.Model, TimestampMixin):
    __tablename__ = "dental_records"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    numbering_system = db.Column(db.String(40), default="FDI")
    history = db.Column(db.Text)
    periodontal_summary = db.Column(db.Text)

    patient = db.relationship("Patient")
    findings = db.relationship(
        "DentalChart", back_populates="dental_record", cascade="all, delete-orphan"
    )


class DentalChart(db.Model, TimestampMixin):
    __tablename__ = "dental_charts"

    id = db.Column(db.Integer, primary_key=True)
    dental_record_id = db.Column(
        db.Integer,
        db.ForeignKey("dental_records.id"),
        nullable=False,
    )
    tooth_code = db.Column(db.String(20), nullable=False, index=True)
    condition = db.Column(db.String(120), nullable=False)
    notes = db.Column(db.Text)

    dental_record = db.relationship("DentalRecord", back_populates="findings")


class TherapyAssessment(db.Model, TimestampMixin):
    __tablename__ = "therapy_assessments"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    therapist_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    pain_score = db.Column(db.Integer)
    mobility_score = db.Column(db.Integer)
    strength_summary = db.Column(db.Text)
    goals = db.Column(db.Text)

    patient = db.relationship("Patient")
    therapist = db.relationship("User")


class ExerciseLibrary(db.Model, TimestampMixin):
    __tablename__ = "exercise_library"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(160), nullable=False, index=True)
    instructions = db.Column(db.Text, nullable=False)
    default_repetitions = db.Column(db.String(80))
    default_duration = db.Column(db.String(80))
    media_url = db.Column(db.String(500))


class OrthopedicCase(db.Model, TimestampMixin):
    __tablename__ = "orthopedic_cases"
    __table_args__ = (
        CheckConstraint(
            "pain_score IS NULL OR (pain_score >= 0 AND pain_score <= 10)",
            name="ck_orthopedic_case_pain_score",
        ),
        Index(
            "ix_orthopedic_cases_patient_status",
            "patient_id",
            "status",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    case_number = db.Column(
        db.String(40),
        unique=True,
        nullable=False,
        index=True,
    )
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    doctor_id = db.Column(
        db.Integer,
        db.ForeignKey("doctors.id"),
        nullable=True,
        index=True,
    )
    created_by_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=False,
    )
    encounter_date = db.Column(
        db.DateTime,
        default=utcnow,
        nullable=False,
        index=True,
    )
    status = db.Column(
        db.String(40),
        default="active",
        nullable=False,
        index=True,
    )

    affected_region = db.Column(db.String(120), nullable=False, index=True)
    laterality = db.Column(db.String(20), nullable=False, default="not_applicable")
    injury_type = db.Column(db.String(120), nullable=False)
    fracture_classification = db.Column(db.String(120))
    mechanism_of_injury = db.Column(db.Text)
    chief_complaint = db.Column(db.Text)
    clinical_findings = db.Column(db.Text)
    neurovascular_status = db.Column(db.Text)
    pain_score = db.Column(db.Integer)

    flexion_degrees = db.Column(db.Float)
    extension_degrees = db.Column(db.Float)
    abduction_degrees = db.Column(db.Float)
    rotation_degrees = db.Column(db.Float)

    treatment_type = db.Column(db.String(80), nullable=False)
    treatment_plan = db.Column(db.Text, nullable=False)
    surgery_required = db.Column(db.Boolean, default=False, nullable=False)
    follow_up_date = db.Column(db.Date, index=True)
    notes = db.Column(db.Text)

    patient = db.relationship("Patient", backref="orthopedic_cases")
    doctor = db.relationship("Doctor", backref="orthopedic_cases")
    created_by = db.relationship("User", foreign_keys=[created_by_id])
    radiographs = db.relationship(
        "OrthopedicRadiograph",
        back_populates="case",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class OrthopedicRadiograph(db.Model, TimestampMixin):
    __tablename__ = "orthopedic_radiographs"
    __table_args__ = (
        CheckConstraint(
            "ai_confidence IS NULL OR "
            "(ai_confidence >= 0 AND ai_confidence <= 1)",
            name="ck_orthopedic_radiograph_ai_confidence",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    case_id = db.Column(
        db.Integer,
        db.ForeignKey("orthopedic_cases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )
    uploaded_by_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=False,
    )

    original_filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), unique=True, nullable=False)
    storage_subpath = db.Column(db.String(500), nullable=False)
    annotated_storage_subpath = db.Column(db.String(500))
    mime_type = db.Column(db.String(120), nullable=False)
    size_bytes = db.Column(db.Integer, nullable=False)
    anatomical_region = db.Column(db.String(120))
    view_position = db.Column(db.String(80))

    ai_status = db.Column(
        db.String(40),
        default="not_run",
        nullable=False,
        index=True,
    )
    ai_model_name = db.Column(db.String(160))
    ai_summary = db.Column(db.Text)
    ai_confidence = db.Column(db.Float)
    ai_result_json = db.Column(db.Text)

    clinician_impression = db.Column(db.Text)
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    reviewed_at = db.Column(db.DateTime)

    case = db.relationship("OrthopedicCase", back_populates="radiographs")
    patient = db.relationship("Patient")
    uploaded_by = db.relationship("User", foreign_keys=[uploaded_by_id])
    reviewed_by = db.relationship("User", foreign_keys=[reviewed_by_id])


class Notification(db.Model, TimestampMixin):
    __tablename__ = "notifications"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=False,
        index=True,
    )
    title = db.Column(db.String(160), nullable=False)
    body = db.Column(db.Text)
    read_at = db.Column(db.DateTime)


class Message(db.Model, TimestampMixin):
    __tablename__ = "messages"

    id = db.Column(db.Integer, primary_key=True)
    sender_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=False,
    )
    recipient_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=False,
    )
    body = db.Column(db.Text, nullable=False)


class AuditLog(db.Model, TimestampMixin):
    __tablename__ = "audit_logs"

    id = db.Column(db.Integer, primary_key=True)
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    action = db.Column(db.String(120), nullable=False, index=True)
    entity_type = db.Column(db.String(120))
    entity_id = db.Column(db.Integer)
    ip_address = db.Column(db.String(80))


class AIRecommendation(db.Model, TimestampMixin):
    __tablename__ = "ai_recommendations"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), index=True)
    module = db.Column(db.String(120), nullable=False)
    summary = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(40), default="placeholder")


def seed_reference_data():
    roles = {
        "patient": "Patient",
        "doctor": "Doctor",
        "lab": "Laboratory",
        "radiology": "Radiology",
        "pharmacy": "Pharmacy",
        "nurse": "Nurse",
        "reception": "Reception",
        "admin": "Administration",
        "super_admin": "Super Admin",
    }

    for name, label in roles.items():
        if not Role.query.filter_by(name=name).first():
            db.session.add(Role(name=name, label=label))

    department_names = [
        "Medicine",
        "Laboratory",
        "Radiology",
        "Dental",
        "Rehabilitation",
        "Orthopedics & Trauma",
    ]

    for department_name in department_names:
        if not Department.query.filter_by(name=department_name).first():
            db.session.add(Department(name=department_name))

    db.session.flush()

    medicine = Department.query.filter_by(name="Medicine").first()
    orthopedic_department = Department.query.filter_by(
        name="Orthopedics & Trauma"
    ).first()

    medicine_specialties = [
        "Internal Medicine",
        "Cardiology",
        "Pediatrics",
        "Family Medicine",
    ]
    orthopedic_specialties = [
        "Orthopedic Surgery",
        "Trauma Surgery",
        "Sports Medicine",
    ]

    for specialty_name in medicine_specialties:
        if not Specialty.query.filter_by(name=specialty_name).first():
            db.session.add(
                Specialty(name=specialty_name, department=medicine)
            )

    for specialty_name in orthopedic_specialties:
        if not Specialty.query.filter_by(name=specialty_name).first():
            db.session.add(
                Specialty(
                    name=specialty_name,
                    department=orthopedic_department,
                )
            )

    db.session.commit()

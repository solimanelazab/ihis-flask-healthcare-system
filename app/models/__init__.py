from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from app import db, login_manager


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
    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
    )

    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    deleted_at = db.Column(
        db.DateTime,
        nullable=True,
    )


class Role(db.Model, TimestampMixin):
    __tablename__ = "roles"

    id = db.Column(db.Integer, primary_key=True)

    name = db.Column(
        db.String(80),
        unique=True,
        nullable=False,
        index=True,
    )

    label = db.Column(
        db.String(120),
        nullable=False,
    )

    permissions = db.relationship(
        "Permission",
        secondary=role_permissions,
        lazy="subquery",
    )


class Permission(db.Model, TimestampMixin):
    __tablename__ = "permissions"

    id = db.Column(db.Integer, primary_key=True)

    name = db.Column(
        db.String(120),
        unique=True,
        nullable=False,
    )

    description = db.Column(
        db.String(255),
        nullable=True,
    )


class User(UserMixin, db.Model, TimestampMixin):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)

    email = db.Column(
        db.String(255),
        unique=True,
        nullable=False,
        index=True,
    )

    full_name = db.Column(
        db.String(160),
        nullable=False,
    )

    password_hash = db.Column(
        db.String(255),
        nullable=False,
    )

    is_active_account = db.Column(
        db.Boolean,
        default=True,
        nullable=False,
    )

    role_id = db.Column(
        db.Integer,
        db.ForeignKey("roles.id"),
        nullable=False,
    )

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

    name = db.Column(
        db.String(120),
        unique=True,
        nullable=False,
    )


class Specialty(db.Model, TimestampMixin):
    __tablename__ = "specialties"

    id = db.Column(db.Integer, primary_key=True)

    name = db.Column(
        db.String(120),
        unique=True,
        nullable=False,
    )

    department_id = db.Column(
        db.Integer,
        db.ForeignKey("departments.id"),
        nullable=True,
    )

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

    date_of_birth = db.Column(
        db.Date,
        nullable=True,
    )

    sex = db.Column(
        db.String(20),
        nullable=True,
    )

    phone = db.Column(
        db.String(40),
        nullable=True,
    )

    address = db.Column(
        db.String(255),
        nullable=True,
    )

    blood_type = db.Column(
        db.String(8),
        nullable=True,
    )

    allergies = db.Column(
        db.Text,
        nullable=True,
    )

    chronic_diseases = db.Column(
        db.Text,
        nullable=True,
    )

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

    image_path = db.Column(
        db.String(255),
        nullable=False,
    )

    segmentation_results = db.Column(
        db.Text,
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
    )

    patient = db.relationship("Patient")


class Doctor(db.Model, TimestampMixin):
    __tablename__ = "doctors"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        unique=True,
        nullable=False,
    )

    specialty_id = db.Column(
        db.Integer,
        db.ForeignKey("specialties.id"),
        nullable=True,
    )

    license_number = db.Column(
        db.String(80),
        unique=True,
        nullable=True,
    )

    user = db.relationship("User")
    specialty = db.relationship("Specialty")


class OrthopedicCase(db.Model, TimestampMixin):
    __tablename__ = "orthopedic_cases"

    id = db.Column(
        db.Integer,
        primary_key=True,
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

    affected_region = db.Column(
        db.String(120),
        nullable=False,
    )

    injury_type = db.Column(
        db.String(160),
        nullable=False,
    )

    fracture_classification = db.Column(
        db.String(160),
        nullable=True,
    )

    flexion_degrees = db.Column(
        db.Integer,
        nullable=True,
    )

    extension_degrees = db.Column(
        db.Integer,
        nullable=True,
    )

    weight_bearing_status = db.Column(
        db.String(120),
        nullable=True,
    )

    neurovascular_status = db.Column(
        db.String(255),
        nullable=True,
    )

    treatment_plan = db.Column(
        db.String(160),
        nullable=False,
    )

    clinical_notes = db.Column(
        db.Text,
        nullable=True,
    )

    radiograph_path = db.Column(
        db.String(255),
        nullable=True,
    )

    ai_detection_results = db.Column(
        db.Text,
        nullable=True,
    )

    status = db.Column(
        db.String(40),
        default="active",
        nullable=False,
        index=True,
    )

    patient = db.relationship("Patient")
    doctor = db.relationship("Doctor")


class Appointment(db.Model, TimestampMixin):
    __tablename__ = "appointments"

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
        nullable=True,
        index=True,
    )

    scheduled_at = db.Column(
        db.DateTime,
        nullable=False,
        index=True,
    )

    status = db.Column(
        db.String(40),
        default="scheduled",
        nullable=False,
    )

    reason = db.Column(
        db.String(255),
        nullable=True,
    )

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

    doctor_id = db.Column(
        db.Integer,
        db.ForeignKey("doctors.id"),
        nullable=True,
    )

    visit_type = db.Column(
        db.String(80),
        nullable=True,
    )

    subjective = db.Column(
        db.Text,
        nullable=True,
    )

    objective = db.Column(
        db.Text,
        nullable=True,
    )

    assessment = db.Column(
        db.Text,
        nullable=True,
    )

    plan = db.Column(
        db.Text,
        nullable=True,
    )

    signed_at = db.Column(
        db.DateTime,
        nullable=True,
    )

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
        nullable=True,
    )

    icd10_code = db.Column(
        db.String(20),
        nullable=True,
        index=True,
    )

    description = db.Column(
        db.String(255),
        nullable=False,
    )

    status = db.Column(
        db.String(40),
        default="active",
    )


class Medication(db.Model, TimestampMixin):
    __tablename__ = "medications"

    id = db.Column(db.Integer, primary_key=True)

    generic_name = db.Column(
        db.String(160),
        nullable=False,
        index=True,
    )

    brand_name = db.Column(
        db.String(160),
        nullable=True,
    )

    form = db.Column(
        db.String(80),
        nullable=True,
    )

    strength = db.Column(
        db.String(80),
        nullable=True,
    )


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

    dose = db.Column(
        db.String(120),
        nullable=False,
    )

    frequency = db.Column(
        db.String(120),
        nullable=False,
    )

    duration = db.Column(
        db.String(120),
        nullable=True,
    )

    status = db.Column(
        db.String(40),
        default="active",
    )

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

    recorded_by_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=True,
    )

    temperature_c = db.Column(
        db.Float,
        nullable=True,
    )

    heart_rate = db.Column(
        db.Integer,
        nullable=True,
    )

    respiratory_rate = db.Column(
        db.Integer,
        nullable=True,
    )

    systolic_bp = db.Column(
        db.Integer,
        nullable=True,
    )

    diastolic_bp = db.Column(
        db.Integer,
        nullable=True,
    )

    oxygen_saturation = db.Column(
        db.Float,
        nullable=True,
    )

    pain_score = db.Column(
        db.Integer,
        nullable=True,
    )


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

    test_name = db.Column(
        db.String(160),
        nullable=False,
    )

    priority = db.Column(
        db.String(40),
        default="routine",
    )

    status = db.Column(
        db.String(40),
        default="ordered",
        index=True,
    )


class LabResult(db.Model, TimestampMixin):
    __tablename__ = "lab_results"

    id = db.Column(db.Integer, primary_key=True)

    order_id = db.Column(
        db.Integer,
        db.ForeignKey("lab_orders.id"),
        nullable=False,
    )

    result_value = db.Column(
        db.String(120),
        nullable=True,
    )

    unit = db.Column(
        db.String(40),
        nullable=True,
    )

    reference_range = db.Column(
        db.String(120),
        nullable=True,
    )

    interpretation = db.Column(
        db.String(80),
        nullable=True,
    )

    validated_by_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=True,
    )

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

    modality = db.Column(
        db.String(80),
        nullable=False,
    )

    body_part = db.Column(
        db.String(120),
        nullable=True,
    )

    status = db.Column(
        db.String(40),
        default="requested",
        index=True,
    )


class RadiologyReport(db.Model, TimestampMixin):
    __tablename__ = "radiology_reports"

    id = db.Column(db.Integer, primary_key=True)

    order_id = db.Column(
        db.Integer,
        db.ForeignKey("radiology_orders.id"),
        nullable=False,
    )

    findings = db.Column(
        db.Text,
        nullable=True,
    )

    impression = db.Column(
        db.Text,
        nullable=True,
    )

    image_link = db.Column(
        db.String(500),
        nullable=True,
    )

    order = db.relationship("RadiologyOrder")


class PharmacyInventory(db.Model, TimestampMixin):
    __tablename__ = "pharmacy_inventory"

    id = db.Column(db.Integer, primary_key=True)

    medication_id = db.Column(
        db.Integer,
        db.ForeignKey("medications.id"),
        nullable=False,
    )

    quantity_on_hand = db.Column(
        db.Integer,
        default=0,
        nullable=False,
    )

    reorder_level = db.Column(
        db.Integer,
        default=10,
        nullable=False,
    )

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

    numbering_system = db.Column(
        db.String(40),
        default="FDI",
    )

    history = db.Column(
        db.Text,
        nullable=True,
    )

    periodontal_summary = db.Column(
        db.Text,
        nullable=True,
    )


class DentalChart(db.Model, TimestampMixin):
    __tablename__ = "dental_charts"

    id = db.Column(db.Integer, primary_key=True)

    dental_record_id = db.Column(
        db.Integer,
        db.ForeignKey("dental_records.id"),
        nullable=False,
    )

    tooth_code = db.Column(
        db.String(20),
        nullable=False,
        index=True,
    )

    condition = db.Column(
        db.String(120),
        nullable=False,
    )

    notes = db.Column(
        db.Text,
        nullable=True,
    )


class TherapyAssessment(db.Model, TimestampMixin):
    __tablename__ = "therapy_assessments"

    id = db.Column(db.Integer, primary_key=True)

    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )

    therapist_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=True,
    )

    pain_score = db.Column(
        db.Integer,
        nullable=True,
    )

    mobility_score = db.Column(
        db.Integer,
        nullable=True,
    )

    strength_summary = db.Column(
        db.Text,
        nullable=True,
    )

    goals = db.Column(
        db.Text,
        nullable=True,
    )


class ExerciseLibrary(db.Model, TimestampMixin):
    __tablename__ = "exercise_library"

    id = db.Column(db.Integer, primary_key=True)

    name = db.Column(
        db.String(160),
        nullable=False,
        index=True,
    )

    instructions = db.Column(
        db.Text,
        nullable=False,
    )

    default_repetitions = db.Column(
        db.String(80),
        nullable=True,
    )

    default_duration = db.Column(
        db.String(80),
        nullable=True,
    )

    media_url = db.Column(
        db.String(500),
        nullable=True,
    )


class Notification(db.Model, TimestampMixin):
    __tablename__ = "notifications"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=False,
        index=True,
    )

    title = db.Column(
        db.String(160),
        nullable=False,
    )

    body = db.Column(
        db.Text,
        nullable=True,
    )

    read_at = db.Column(
        db.DateTime,
        nullable=True,
    )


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

    body = db.Column(
        db.Text,
        nullable=False,
    )


class AuditLog(db.Model, TimestampMixin):
    __tablename__ = "audit_logs"

    id = db.Column(db.Integer, primary_key=True)

    actor_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id"),
        nullable=True,
    )

    action = db.Column(
        db.String(120),
        nullable=False,
        index=True,
    )

    entity_type = db.Column(
        db.String(120),
        nullable=True,
    )

    entity_id = db.Column(
        db.Integer,
        nullable=True,
    )

    ip_address = db.Column(
        db.String(80),
        nullable=True,
    )


class AIRecommendation(db.Model, TimestampMixin):
    __tablename__ = "ai_recommendations"

    id = db.Column(db.Integer, primary_key=True)

    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=True,
        index=True,
    )

    module = db.Column(
        db.String(120),
        nullable=False,
    )

    summary = db.Column(
        db.Text,
        nullable=False,
    )

    status = db.Column(
        db.String(40),
        default="placeholder",
    )


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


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
            db.session.add(
                Role(
                    name=name,
                    label=label,
                )
            )

    department_names = [
        "Medicine",
        "Laboratory",
        "Radiology",
        "Dental",
        "Rehabilitation",
        "Orthopedics",
    ]

    for department_name in department_names:
        if not Department.query.filter_by(name=department_name).first():
            db.session.add(
                Department(
                    name=department_name,
                )
            )

    db.session.flush()

    medicine_department = Department.query.filter_by(
        name="Medicine"
    ).first()

    orthopedic_department = Department.query.filter_by(
        name="Orthopedics"
    ).first()

    medicine_specialties = [
        "Internal Medicine",
        "Cardiology",
        "Pediatrics",
        "Family Medicine",
    ]

    for specialty_name in medicine_specialties:
        if not Specialty.query.filter_by(name=specialty_name).first():
            db.session.add(
                Specialty(
                    name=specialty_name,
                    department=medicine_department,
                )
            )

    orthopedic_specialties = [
        "Orthopedic Surgery",
        "Trauma Surgery",
        "Sports Medicine",
    ]

    for specialty_name in orthopedic_specialties:
        if not Specialty.query.filter_by(name=specialty_name).first():
            db.session.add(
                Specialty(
                    name=specialty_name,
                    department=orthopedic_department,
                )
            )

    if not User.query.filter_by(email="admin@ihis.local").first():
        super_admin_role = Role.query.filter_by(
            name="super_admin"
        ).first()

        user = User(
            email="admin@ihis.local",
            full_name="iHIS Super Admin",
            role=super_admin_role,
        )

        user.set_password("ChangeMe123!")
        db.session.add(user)

    db.session.commit()
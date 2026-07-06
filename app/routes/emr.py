from datetime import datetime

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required, current_user

from app import db
from app.models import (
    Diagnosis,
    Doctor,
    LabResult,
    MedicalRecord,
    Medication,
    Patient,
    Prescription,
    RadiologyReport,
    VitalSign,
)

emr_bp = Blueprint("emr", __name__, url_prefix="/emr")


def get_or_create_doctor_for_current_user():
    """
    Temporary helper for this prototype.
    If the logged-in user does not have a doctor profile, create one.
    This allows prescriptions and clinical records to have a valid doctor_id.
    """
    doctor = Doctor.query.filter_by(user_id=current_user.id).first()

    if doctor:
        return doctor

    doctor = Doctor(
        user_id=current_user.id,
        specialty_id=None,
        license_number="DEMO-DOCTOR"
    )

    db.session.add(doctor)
    db.session.commit()

    return doctor


@emr_bp.route("/patients")
@login_required
def patients_list():
    patients = Patient.query.order_by(Patient.created_at.desc()).all()
    return render_template("emr/patients.html", patients=patients)


@emr_bp.route("/patients/new", methods=["GET", "POST"])
@login_required
def new_patient():
    if request.method == "POST":
        dob_text = request.form.get("date_of_birth")
        date_of_birth = None

        if dob_text:
            date_of_birth = datetime.strptime(dob_text, "%Y-%m-%d").date()

        patient = Patient(
            full_name=request.form.get("full_name"),
            national_id=request.form.get("national_id") or None,
            medical_record_number=request.form.get("medical_record_number"),
            date_of_birth=date_of_birth,
            sex=request.form.get("sex"),
            phone=request.form.get("phone"),
            address=request.form.get("address"),
            blood_type=request.form.get("blood_type"),
            allergies=request.form.get("allergies"),
            chronic_diseases=request.form.get("chronic_diseases"),
        )

        db.session.add(patient)
        db.session.commit()

        flash("Patient registered successfully.", "success")
        return redirect(url_for("emr.patient_record", patient_id=patient.id))

    return render_template("emr/new_patient.html")

@emr_bp.route("/patients/<int:patient_id>")
@login_required
def patient_record(patient_id):
    patient = Patient.query.get_or_404(patient_id)

    context = {
        "patient": patient,
        "records": MedicalRecord.query.filter_by(patient_id=patient_id)
        .order_by(MedicalRecord.created_at.desc())
        .all(),
        "diagnoses": Diagnosis.query.filter_by(patient_id=patient_id)
        .order_by(Diagnosis.created_at.desc())
        .all(),
        "prescriptions": Prescription.query.filter_by(patient_id=patient_id)
        .order_by(Prescription.created_at.desc())
        .all(),
        "vitals": VitalSign.query.filter_by(patient_id=patient_id)
        .order_by(VitalSign.created_at.desc())
        .all(),
        "lab_results": LabResult.query.join(LabResult.order)
        .filter_by(patient_id=patient_id)
        .all(),
        "radiology_reports": RadiologyReport.query.join(RadiologyReport.order)
        .filter_by(patient_id=patient_id)
        .all(),
    }

    return render_template("emr/patient.html", **context)


@emr_bp.route("/patients/<int:patient_id>/notes/new", methods=["GET", "POST"])
@login_required
def new_note(patient_id):
    patient = Patient.query.get_or_404(patient_id)
    doctor = get_or_create_doctor_for_current_user()

    if request.method == "POST":
        note = MedicalRecord(
            patient_id=patient.id,
            doctor_id=doctor.id,
            visit_type="SOAP Note",
            subjective=request.form.get("subjective"),
            objective=request.form.get("objective"),
            assessment=request.form.get("assessment"),
            plan=request.form.get("plan"),
        )

        db.session.add(note)
        db.session.commit()

        flash("SOAP note added successfully.", "success")
        return redirect(url_for("emr.patient_record", patient_id=patient.id))

    return render_template("emr/new_note.html", patient=patient)


@emr_bp.route("/patients/<int:patient_id>/vitals/new", methods=["GET", "POST"])
@login_required
def new_vital(patient_id):
    patient = Patient.query.get_or_404(patient_id)

    if request.method == "POST":
        vital = VitalSign(
            patient_id=patient.id,
            recorded_by_id=current_user.id,
            temperature_c=float(request.form.get("temperature_c")) if request.form.get("temperature_c") else None,
            heart_rate=int(request.form.get("heart_rate")) if request.form.get("heart_rate") else None,
            respiratory_rate=int(request.form.get("respiratory_rate")) if request.form.get("respiratory_rate") else None,
            systolic_bp=int(request.form.get("systolic_bp")) if request.form.get("systolic_bp") else None,
            diastolic_bp=int(request.form.get("diastolic_bp")) if request.form.get("diastolic_bp") else None,
            oxygen_saturation=float(request.form.get("oxygen_saturation")) if request.form.get("oxygen_saturation") else None,
            pain_score=int(request.form.get("pain_score")) if request.form.get("pain_score") else None,
        )

        db.session.add(vital)
        db.session.commit()

        flash("Vital signs added successfully.", "success")
        return redirect(url_for("emr.patient_record", patient_id=patient.id))

    return render_template("emr/new_vital.html", patient=patient)


@emr_bp.route("/patients/<int:patient_id>/diagnoses/new", methods=["GET", "POST"])
@login_required
def new_diagnosis(patient_id):
    patient = Patient.query.get_or_404(patient_id)

    if request.method == "POST":
        diagnosis = Diagnosis(
            patient_id=patient.id,
            description=request.form.get("description"),
            icd10_code=request.form.get("icd10_code"),
        )

        db.session.add(diagnosis)
        db.session.commit()

        flash("Diagnosis added successfully.", "success")
        return redirect(url_for("emr.patient_record", patient_id=patient.id))

    return render_template("emr/new_diagnosis.html", patient=patient)


@emr_bp.route("/patients/<int:patient_id>/prescriptions/new", methods=["GET", "POST"])
@login_required
def new_prescription(patient_id):
    patient = Patient.query.get_or_404(patient_id)
    doctor = get_or_create_doctor_for_current_user()

    if request.method == "POST":
        medication = Medication(
            generic_name=request.form.get("generic_name"),
            brand_name=request.form.get("brand_name"),
            form=request.form.get("form"),
            strength=request.form.get("strength"),
        )

        db.session.add(medication)
        db.session.flush()

        prescription = Prescription(
            patient_id=patient.id,
            doctor_id=doctor.id,
            medication_id=medication.id,
            dose=request.form.get("dose"),
            frequency=request.form.get("frequency"),
            duration=request.form.get("duration"),
            status=request.form.get("status") or "active",
        )

        db.session.add(prescription)
        db.session.commit()

        flash("Prescription added successfully.", "success")
        return redirect(url_for("emr.patient_record", patient_id=patient.id))

    return render_template("emr/new_prescription.html", patient=patient)
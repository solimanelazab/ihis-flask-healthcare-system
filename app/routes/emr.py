import json
from datetime import UTC, datetime

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import login_required, current_user
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError

from app import db
from app.models import (
    Appointment,
    DentalImaging,
    Diagnosis,
    Doctor,
    LabResult,
    MedicalRecord,
    Medication,
    OrthopedicCase,
    Patient,
    Prescription,
    RadiologyReport,
    TherapyAssessment,
    VitalSign,
)
from app.services.security import role_required

emr_bp = Blueprint("emr", __name__, url_prefix="/emr")


def current_doctor_or_403():
    doctor = Doctor.query.filter_by(user_id=current_user.id).first()
    if not doctor or doctor.deleted_at is not None:
        abort(403, description="A clinician profile is required for this action.")
    return doctor


def _patient_form_values(patient):
    full_name = (request.form.get("full_name") or "").strip()
    mrn = (request.form.get("medical_record_number") or "").strip().upper()
    if not full_name or not mrn:
        raise ValueError("Full name and medical record number are required.")

    dob_text = request.form.get("date_of_birth")
    try:
        date_of_birth = (
            datetime.strptime(dob_text, "%Y-%m-%d").date() if dob_text else None
        )
    except ValueError as exc:
        raise ValueError("Date of birth must be a valid date.") from exc
    if date_of_birth and date_of_birth > datetime.now(UTC).date():
        raise ValueError("Date of birth cannot be in the future.")

    patient.full_name = full_name[:160]
    patient.national_id = (request.form.get("national_id") or "").strip() or None
    patient.medical_record_number = mrn[:40]
    patient.date_of_birth = date_of_birth
    patient.sex = (request.form.get("sex") or "").strip() or None
    patient.phone = (request.form.get("phone") or "").strip() or None
    patient.address = (request.form.get("address") or "").strip() or None
    patient.blood_type = (request.form.get("blood_type") or "").strip() or None
    patient.allergies = (request.form.get("allergies") or "").strip() or None
    patient.chronic_diseases = (
        request.form.get("chronic_diseases") or ""
    ).strip() or None


@emr_bp.route("/patients")
@login_required
@role_required("doctor", "nurse", "reception", "admin", "super_admin")
def patients_list():
    search = (request.args.get("q") or "").strip()
    query = Patient.query.filter(Patient.deleted_at.is_(None))
    if search:
        pattern = f"%{search}%"
        query = query.filter(
            or_(
                Patient.full_name.ilike(pattern),
                Patient.medical_record_number.ilike(pattern),
                Patient.national_id.ilike(pattern),
                Patient.phone.ilike(pattern),
            )
        )
    patients = query.order_by(Patient.created_at.desc()).all()
    return render_template("emr/patients.html", patients=patients, search=search)


@emr_bp.route("/patients/new", methods=["GET", "POST"])
@login_required
@role_required("doctor", "nurse", "reception", "admin", "super_admin")
def new_patient():
    if request.method == "POST":
        patient = Patient()
        try:
            _patient_form_values(patient)
            db.session.add(patient)
            db.session.commit()
        except ValueError as exc:
            db.session.rollback()
            flash(str(exc), "danger")
            return render_template("emr/new_patient.html", patient=None), 400
        except IntegrityError:
            db.session.rollback()
            flash("MRN or national ID already belongs to another patient.", "danger")
            return render_template("emr/new_patient.html", patient=None), 409

        flash("Patient registered successfully.", "success")
        return redirect(url_for("emr.patient_record", patient_id=patient.id))

    return render_template("emr/new_patient.html", patient=None)


@emr_bp.route("/patients/<int:patient_id>/edit", methods=["GET", "POST"])
@login_required
@role_required("doctor", "nurse", "reception", "admin", "super_admin")
def edit_patient(patient_id):
    patient = Patient.query.filter_by(id=patient_id, deleted_at=None).first_or_404()
    if request.method == "POST":
        try:
            _patient_form_values(patient)
            db.session.commit()
        except ValueError as exc:
            db.session.rollback()
            flash(str(exc), "danger")
            return render_template("emr/new_patient.html", patient=patient), 400
        except IntegrityError:
            db.session.rollback()
            flash("MRN or national ID already belongs to another patient.", "danger")
            return render_template("emr/new_patient.html", patient=patient), 409
        flash("Patient profile updated successfully.", "success")
        return redirect(url_for("emr.patient_record", patient_id=patient.id))
    return render_template("emr/new_patient.html", patient=patient)


@emr_bp.post("/patients/<int:patient_id>/archive")
@login_required
@role_required("admin", "super_admin")
def archive_patient(patient_id):
    patient = Patient.query.filter_by(id=patient_id, deleted_at=None).first_or_404()
    patient.deleted_at = datetime.now(UTC).replace(tzinfo=None)
    db.session.commit()
    flash("Patient archived. Clinical history was preserved.", "success")
    return redirect(url_for("emr.patients_list"))

@emr_bp.route("/patients/<int:patient_id>")
@login_required
@role_required("doctor", "nurse", "admin", "super_admin")
def patient_record(patient_id):
    patient = Patient.query.filter_by(id=patient_id, deleted_at=None).first_or_404()
    dental_imaging = DentalImaging.query.filter_by(patient_id=patient_id).order_by(
        DentalImaging.created_at.desc()
    ).all()
    dental_history = []
    for imaging in dental_imaging:
        try:
            result = json.loads(imaging.segmentation_results or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            result = {}
        files = result.get("result_files", {})
        preferred_variant = next(
            (
                variant
                for variant in ("instance_contours", "colored_teeth", "overlay", "original")
                if files.get(variant)
            ),
            None,
        )
        dental_history.append(
            {
                "imaging": imaging,
                "result": result,
                "view_url": (
                    url_for(
                        "dental.imaging_file",
                        imaging_id=imaging.id,
                        variant=preferred_variant,
                    )
                    if preferred_variant
                    else None
                ),
            }
        )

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
        "appointments": Appointment.query.filter_by(patient_id=patient_id)
        .order_by(Appointment.scheduled_at.desc())
        .all(),
        "dental_imaging": dental_imaging,
        "dental_history": dental_history,
        "orthopedic_cases": OrthopedicCase.query.filter_by(
            patient_id=patient_id, deleted_at=None
        ).order_by(OrthopedicCase.encounter_date.desc()).all(),
        "therapy_assessments": TherapyAssessment.query.filter_by(
            patient_id=patient_id, deleted_at=None
        ).order_by(TherapyAssessment.created_at.desc()).all(),
    }

    return render_template("emr/patient.html", **context)


@emr_bp.route("/patients/<int:patient_id>/notes/new", methods=["GET", "POST"])
@login_required
@role_required("doctor")
def new_note(patient_id):
    patient = db.get_or_404(Patient, patient_id)
    doctor = current_doctor_or_403()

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
@role_required("doctor", "nurse", "admin", "super_admin")
def new_vital(patient_id):
    patient = db.get_or_404(Patient, patient_id)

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
@role_required("doctor", "admin", "super_admin")
def new_diagnosis(patient_id):
    patient = db.get_or_404(Patient, patient_id)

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
@role_required("doctor")
def new_prescription(patient_id):
    patient = db.get_or_404(Patient, patient_id)
    doctor = current_doctor_or_403()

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
    Appointment,
    DentalImaging,
    OrthopedicCase,

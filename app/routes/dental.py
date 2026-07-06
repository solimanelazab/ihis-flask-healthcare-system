from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import current_user, login_required

from app import db
from app.models import DentalRecord, Patient


dental_bp = Blueprint("dental", __name__, url_prefix="/dental")


@dental_bp.route("/")
@login_required
def index():
    records = DentalRecord.query.order_by(DentalRecord.created_at.desc()).all()
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()

    return render_template(
        "dental.html",
        records=records,
        patients=patients,
    )


@dental_bp.route("/records/new", methods=["POST"])
@login_required
def create_record():
    record = DentalRecord(
        patient_id=request.form.get("patient_id"),
        dentist_id=current_user.id,
        chief_complaint=request.form.get("chief_complaint"),
        dental_history=request.form.get("dental_history"),
        clinical_notes=request.form.get("clinical_notes"),
        status="active",
    )

    db.session.add(record)
    db.session.commit()

    flash("Dental record created successfully.", "success")
    return redirect(url_for("dental.index"))
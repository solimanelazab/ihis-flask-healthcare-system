from datetime import datetime

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from app import db
from app.models import Appointment, Doctor, Patient
from app.services.security import role_required


appointments_bp = Blueprint("appointments", __name__, url_prefix="/appointments")
APPOINTMENT_STATUSES = {
    "scheduled", "confirmed", "checked_in", "in_progress", "completed",
    "cancelled", "no_show",
}


@appointments_bp.route("/")
@login_required
@role_required("doctor", "nurse", "reception", "admin", "super_admin")
def index():
    appointments = Appointment.query.order_by(Appointment.created_at.desc()).all()
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()
    doctors = Doctor.query.filter_by(deleted_at=None).order_by(Doctor.id).all()

    return render_template(
        "appointments.html",
        appointments=appointments,
        patients=patients,
        doctors=doctors,
        appointment_statuses=sorted(APPOINTMENT_STATUSES),
    )


@appointments_bp.route("/new", methods=["POST"])
@login_required
@role_required("doctor", "nurse", "reception", "admin", "super_admin")
def create():
    patient_id = request.form.get("patient_id")
    appointment_date = request.form.get("appointment_date")
    reason = request.form.get("reason")
    status = (request.form.get("status") or "scheduled").strip()
    if status not in APPOINTMENT_STATUSES:
        flash("Invalid appointment status.", "danger")
        return redirect(url_for("appointments.index"))
    patient = db.session.get(Patient, int(patient_id)) if patient_id and patient_id.isdigit() else None
    if not patient or patient.deleted_at is not None:
        flash("Select a valid patient.", "danger")
        return redirect(url_for("appointments.index"))
    try:
        scheduled_at = datetime.strptime(appointment_date, "%Y-%m-%dT%H:%M")
    except (TypeError, ValueError):
        flash("Enter a valid appointment date and time.", "danger")
        return redirect(url_for("appointments.index"))

    appointment = Appointment(
        patient_id=patient_id,
        doctor_id=request.form.get("doctor_id") or None,
        scheduled_at=scheduled_at,
        reason=reason,
        status=status,
    )

    db.session.add(appointment)
    db.session.commit()

    flash("Appointment created successfully.", "success")
    return redirect(url_for("appointments.index"))


@appointments_bp.post("/<int:appointment_id>/status")
@login_required
@role_required("doctor", "nurse", "reception", "admin", "super_admin")
def update_status(appointment_id):
    appointment = db.get_or_404(Appointment, appointment_id)
    status = (request.form.get("status") or "").strip()
    if status not in APPOINTMENT_STATUSES:
        flash("Invalid appointment status.", "danger")
    else:
        appointment.status = status
        db.session.commit()
        flash("Appointment status updated.", "success")
    return redirect(url_for("appointments.index"))

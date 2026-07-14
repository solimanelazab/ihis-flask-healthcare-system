from datetime import datetime

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from app import db
from app.models import Appointment, Patient


appointments_bp = Blueprint("appointments", __name__, url_prefix="/appointments")


@appointments_bp.route("/")
@login_required
def index():
    appointments = Appointment.query.order_by(Appointment.created_at.desc()).all()
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()

    return render_template(
        "appointments.html",
        appointments=appointments,
        patients=patients,
    )


@appointments_bp.route("/new", methods=["POST"])
@login_required
def create():
    patient_id = request.form.get("patient_id")
    appointment_date = request.form.get("appointment_date")
    reason = request.form.get("reason")
    status = request.form.get("status") or "scheduled"

    appointment = Appointment(
        patient_id=patient_id,
        appointment_date=datetime.strptime(appointment_date, "%Y-%m-%dT%H:%M"),
        reason=reason,
        status=status,
    )

    db.session.add(appointment)
    db.session.commit()

    flash("Appointment created successfully.", "success")
    return redirect(url_for("appointments.index"))
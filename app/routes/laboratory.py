from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import current_user, login_required

from app import db
from app.models import Doctor, LabOrder, LabResult, Patient
from app.services.security import role_required


laboratory_bp = Blueprint("laboratory", __name__, url_prefix="/laboratory")
PRIORITIES = {"routine", "urgent", "critical"}
INTERPRETATIONS = {"normal", "high", "low", "critical"}


@laboratory_bp.route("/")
@login_required
@role_required("doctor", "nurse", "lab", "admin", "super_admin")
def index():
    orders = LabOrder.query.order_by(LabOrder.created_at.desc()).all()
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()
    doctors = Doctor.query.order_by(Doctor.id.asc()).all()

    return render_template(
        "laboratory.html",
        orders=orders,
        patients=patients,
        doctors=doctors,
    )


@laboratory_bp.route("/orders/new", methods=["POST"])
@login_required
@role_required("doctor", "nurse", "lab", "admin", "super_admin")
def create_order():
    patient = db.session.get(Patient, request.form.get("patient_id"))
    doctor = db.session.get(Doctor, request.form.get("doctor_id"))
    test_name = (request.form.get("test_name") or "").strip()
    priority = (request.form.get("priority") or "routine").strip()
    if not patient or patient.deleted_at is not None or not doctor or not test_name:
        flash("Patient, clinician, and test name are required.", "danger")
        return redirect(url_for("laboratory.index"))
    if priority not in PRIORITIES:
        flash("Invalid laboratory priority.", "danger")
        return redirect(url_for("laboratory.index"))
    order = LabOrder(
        patient_id=patient.id,
        doctor_id=doctor.id,
        test_name=test_name[:160],
        priority=priority,
        status="ordered",
    )

    db.session.add(order)
    db.session.commit()

    flash("Lab order created successfully.", "success")
    return redirect(url_for("laboratory.index"))


@laboratory_bp.route("/orders/<int:order_id>/result", methods=["POST"])
@login_required
@role_required("doctor", "lab", "admin", "super_admin")
def add_result(order_id):
    order = db.get_or_404(LabOrder, order_id)
    value = (request.form.get("result_value") or "").strip()
    interpretation = (request.form.get("interpretation") or "normal").strip()
    if not value or interpretation not in INTERPRETATIONS:
        flash("Result value and a valid interpretation are required.", "danger")
        return redirect(url_for("laboratory.index"))

    result = LabResult.query.filter_by(order_id=order.id).first() or LabResult(order_id=order.id)
    result.result_value = value[:120]
    result.reference_range = (request.form.get("reference_range") or "").strip()[:120] or None
    result.interpretation = interpretation
    result.validated_by_id = current_user.id

    order.status = "completed"

    db.session.add(result)
    db.session.commit()

    flash("Lab result saved successfully.", "success")
    return redirect(url_for("laboratory.index"))

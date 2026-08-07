from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from app import db
from app.models import Doctor, Patient, RadiologyOrder, RadiologyReport
from app.services.security import role_required


radiology_bp = Blueprint("radiology", __name__, url_prefix="/radiology")


@radiology_bp.route("/")
@login_required
@role_required("doctor", "nurse", "radiology", "admin", "super_admin")
def index():
    orders = RadiologyOrder.query.order_by(RadiologyOrder.created_at.desc()).all()
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()
    doctors = Doctor.query.order_by(Doctor.id.asc()).all()

    return render_template(
        "radiology.html",
        orders=orders,
        patients=patients,
        doctors=doctors,
    )


@radiology_bp.route("/orders/new", methods=["POST"])
@login_required
@role_required("doctor", "nurse", "radiology", "admin", "super_admin")
def create_order():
    patient = db.session.get(Patient, request.form.get("patient_id"))
    doctor = db.session.get(Doctor, request.form.get("doctor_id"))
    modality = (request.form.get("modality") or "").strip()
    if not patient or patient.deleted_at is not None or not doctor or not modality:
        flash("Patient, clinician, and modality are required.", "danger")
        return redirect(url_for("radiology.index"))
    order = RadiologyOrder(
        patient_id=patient.id,
        doctor_id=doctor.id,
        modality=modality[:80],
        body_part=request.form.get("body_part"),
        status="requested",
    )

    db.session.add(order)
    db.session.commit()

    flash("Radiology order created successfully.", "success")
    return redirect(url_for("radiology.index"))


@radiology_bp.route("/orders/<int:order_id>/report", methods=["POST"])
@login_required
@role_required("doctor", "radiology", "admin", "super_admin")
def add_report(order_id):
    order = db.get_or_404(RadiologyOrder, order_id)
    findings = (request.form.get("findings") or "").strip()
    impression = (request.form.get("impression") or "").strip()
    if not findings or not impression:
        flash("Findings and impression are required.", "danger")
        return redirect(url_for("radiology.index"))

    report = RadiologyReport.query.filter_by(order_id=order.id).first() or RadiologyReport(order_id=order.id)
    report.findings = findings
    report.impression = impression
    report.image_link = (request.form.get("image_link") or "").strip() or None

    order.status = "completed"

    db.session.add(report)
    db.session.commit()

    flash("Radiology report saved successfully.", "success")
    return redirect(url_for("radiology.index"))

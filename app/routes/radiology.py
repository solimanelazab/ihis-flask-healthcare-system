from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from app import db
from app.models import Patient, RadiologyOrder, RadiologyReport


radiology_bp = Blueprint("radiology", __name__, url_prefix="/radiology")


@radiology_bp.route("/")
@login_required
def index():
    orders = RadiologyOrder.query.order_by(RadiologyOrder.created_at.desc()).all()
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()

    return render_template(
        "radiology.html",
        orders=orders,
        patients=patients,
    )


@radiology_bp.route("/orders/new", methods=["POST"])
@login_required
def create_order():
    order = RadiologyOrder(
        patient_id=request.form.get("patient_id"),
        study_type=request.form.get("study_type"),
        body_part=request.form.get("body_part"),
        priority=request.form.get("priority") or "routine",
        status="pending",
    )

    db.session.add(order)
    db.session.commit()

    flash("Radiology order created successfully.", "success")
    return redirect(url_for("radiology.index"))


@radiology_bp.route("/orders/<int:order_id>/report", methods=["POST"])
@login_required
def add_report(order_id):
    order = RadiologyOrder.query.get_or_404(order_id)

    report = RadiologyReport(
        order_id=order.id,
        findings=request.form.get("findings"),
        impression=request.form.get("impression"),
        image_link=request.form.get("image_link"),
        validated=True,
    )

    order.status = "completed"

    db.session.add(report)
    db.session.commit()

    flash("Radiology report saved successfully.", "success")
    return redirect(url_for("radiology.index"))
from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from app import db
from app.models import LabOrder, LabResult, Patient


laboratory_bp = Blueprint("laboratory", __name__, url_prefix="/laboratory")


@laboratory_bp.route("/")
@login_required
def index():
    orders = LabOrder.query.order_by(LabOrder.created_at.desc()).all()
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()

    return render_template(
        "laboratory.html",
        orders=orders,
        patients=patients,
    )


@laboratory_bp.route("/orders/new", methods=["POST"])
@login_required
def create_order():
    order = LabOrder(
        patient_id=request.form.get("patient_id"),
        test_name=request.form.get("test_name"),
        priority=request.form.get("priority") or "routine",
        status="pending",
    )

    db.session.add(order)
    db.session.commit()

    flash("Lab order created successfully.", "success")
    return redirect(url_for("laboratory.index"))


@laboratory_bp.route("/orders/<int:order_id>/result", methods=["POST"])
@login_required
def add_result(order_id):
    order = LabOrder.query.get_or_404(order_id)

    result = LabResult(
        order_id=order.id,
        result_text=request.form.get("result_text"),
        reference_range=request.form.get("reference_range"),
        abnormal_flag=True if request.form.get("abnormal_flag") == "yes" else False,
        validated=True,
    )

    order.status = "completed"

    db.session.add(result)
    db.session.commit()

    flash("Lab result saved successfully.", "success")
    return redirect(url_for("laboratory.index"))
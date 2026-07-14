from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from app import db
from app.models import Prescription


pharmacy_bp = Blueprint("pharmacy", __name__, url_prefix="/pharmacy")


@pharmacy_bp.route("/")
@login_required
def index():
    prescriptions = Prescription.query.order_by(Prescription.created_at.desc()).all()

    return render_template(
        "pharmacy.html",
        prescriptions=prescriptions,
    )


@pharmacy_bp.route("/dispense/<int:prescription_id>", methods=["POST"])
@login_required
def dispense(prescription_id):
    prescription = Prescription.query.get_or_404(prescription_id)

    status = request.form.get("status") or "dispensed"

    prescription.status = status

    db.session.commit()

    flash("Prescription status updated successfully.", "success")
    return redirect(url_for("pharmacy.index"))
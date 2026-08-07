from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from app import db
from app.models import Prescription
from app.services.security import role_required


pharmacy_bp = Blueprint("pharmacy", __name__, url_prefix="/pharmacy")
PRESCRIPTION_STATUSES = {"active", "pending", "dispensed", "completed", "cancelled"}


@pharmacy_bp.route("/")
@login_required
@role_required("doctor", "nurse", "pharmacy", "admin", "super_admin")
def index():
    prescriptions = Prescription.query.order_by(Prescription.created_at.desc()).all()

    return render_template(
        "pharmacy.html",
        prescriptions=prescriptions,
    )


@pharmacy_bp.route("/dispense/<int:prescription_id>", methods=["POST"])
@login_required
@role_required("pharmacy", "admin", "super_admin")
def dispense(prescription_id):
    prescription = db.get_or_404(Prescription, prescription_id)

    status = (request.form.get("status") or "dispensed").strip()
    if status not in PRESCRIPTION_STATUSES:
        flash("Invalid prescription status.", "danger")
        return redirect(url_for("pharmacy.index"))

    prescription.status = status

    db.session.commit()

    flash("Prescription status updated successfully.", "success")
    return redirect(url_for("pharmacy.index"))

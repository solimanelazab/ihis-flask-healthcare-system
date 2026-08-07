from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from app import db
from app.models import Patient, TherapyAssessment
from app.services.security import role_required


rehabilitation_bp = Blueprint(
    "rehabilitation",
    __name__,
    url_prefix="/rehabilitation"
)


@rehabilitation_bp.route("/", methods=["GET", "POST"])
@login_required
@role_required("doctor", "nurse", "admin", "super_admin")
def index():
    patients = Patient.query.filter_by(deleted_at=None).order_by(Patient.full_name).all()
    if request.method == "POST":
        patient = db.session.get(Patient, request.form.get("patient_id"))
        try:
            pain_score = int(request.form.get("pain_score"))
            mobility_score = int(request.form.get("mobility_score"))
        except (TypeError, ValueError):
            pain_score = mobility_score = -1
        if not patient or not 0 <= pain_score <= 10 or not 0 <= mobility_score <= 100:
            flash("Select a patient and enter valid pain (0-10) and mobility (0-100) scores.", "danger")
            return redirect(url_for("rehabilitation.index"))
        assessment = TherapyAssessment(
            patient_id=patient.id,
            therapist_id=current_user.id,
            pain_score=pain_score,
            mobility_score=mobility_score,
            strength_summary=(request.form.get("strength_summary") or "").strip() or None,
            goals=(request.form.get("goals") or "").strip() or None,
        )
        db.session.add(assessment)
        db.session.commit()
        flash("Rehabilitation assessment saved.", "success")
        return redirect(url_for("rehabilitation.index"))

    assessments = TherapyAssessment.query.filter_by(deleted_at=None).order_by(
        TherapyAssessment.created_at.desc()
    ).all()
    rehab_stats = {
        "active_plans": len({item.patient_id for item in assessments}),
        "today_sessions": 0,
        "progress_logs": len(assessments),
        "completed_plans": 0,
    }

    return render_template(
        "rehabilitation.html",
        rehab_stats=rehab_stats,
        assessments=assessments,
        patients=patients,
    )

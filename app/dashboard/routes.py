from flask import Blueprint, render_template
from flask_login import current_user, login_required

from app.models import Appointment, LabOrder, Patient, RadiologyOrder
from app.services.ai.clinical import AIClinicalAssistant


dashboard_bp = Blueprint("dashboard", __name__)


ROLE_WIDGETS = {
    "patient": ["Upcoming appointments", "Recent lab results", "Active medications", "Health alerts"],
    "doctor": ["Today's appointments", "Pending reports", "Follow-up reminders", "Critical patients"],
    "lab": ["Pending samples", "Completed tests", "Critical values"],
    "radiology": ["Pending studies", "Reporting queue", "Critical findings"],
    "pharmacy": ["Pending prescriptions", "Low stock alerts", "Dispensed medications"],
    "nurse": ["Assigned patients", "Medication schedules", "Critical alerts"],
    "reception": ["Daily appointments", "Waiting patients", "Check-in status"],
    "admin": ["Patient volumes", "Revenue overview", "Department performance"],
    "super_admin": ["Active users", "System health", "Security alerts", "Audit logs"],
}


@dashboard_bp.route("/")
@login_required
def index():
    role_name = current_user.role.name
    stats = {
        "patients": Patient.query.count(),
        "appointments": Appointment.query.count(),
        "lab_orders": LabOrder.query.filter_by(status="ordered").count(),
        "radiology_orders": RadiologyOrder.query.filter_by(status="requested").count(),
    }
    ai_summary = AIClinicalAssistant().analyze_patient(patient_id=None)["summary"]
    return render_template(
        "dashboard/index.html",
        widgets=ROLE_WIDGETS.get(role_name, []),
        stats=stats,
        ai_summary=ai_summary,
    )


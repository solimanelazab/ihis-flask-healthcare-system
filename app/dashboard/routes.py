from datetime import date, timedelta

from flask import Blueprint, render_template
from flask_login import current_user, login_required

from app.models import (
    Appointment,
    AuditLog,
    DentalImaging,
    LabOrder,
    Patient,
    Prescription,
    RadiologyOrder,
    User,
)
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
        "users": User.query.filter_by(deleted_at=None, is_active_account=True).count(),
        "audit_logs": AuditLog.query.count(),
        "dental_cases": DentalImaging.query.count(),
        "prescriptions": Prescription.query.count(),
    }
    start_day = date.today() - timedelta(days=6)
    days = [start_day + timedelta(days=offset) for offset in range(7)]
    patient_counts = {day: 0 for day in days}
    for created_at, in Patient.query.with_entities(Patient.created_at).filter(
        Patient.created_at >= start_day
    ):
        if created_at and created_at.date() in patient_counts:
            patient_counts[created_at.date()] += 1
    analytics = {
        "patient_labels": [day.strftime("%a") for day in days],
        "patient_values": [patient_counts[day] for day in days],
        "workload_labels": ["Dental", "Pharmacy", "Laboratory", "Radiology"],
        "workload_values": [
            stats["dental_cases"],
            stats["prescriptions"],
            stats["lab_orders"],
            stats["radiology_orders"],
        ],
    }
    ai_summary = AIClinicalAssistant().analyze_patient(patient_id=None)["summary"]
    return render_template(
        "dashboard/index.html",
        widgets=ROLE_WIDGETS.get(role_name, []),
        stats=stats,
        ai_summary=ai_summary,
        analytics=analytics,
    )

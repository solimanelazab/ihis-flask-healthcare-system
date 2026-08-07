from datetime import datetime

from flask import Blueprint, jsonify, request
from flask_login import login_required

from app import db
from app.models import Appointment, Patient
from app.services.ai.clinical import AIClinicalAssistant
from app.services.security import role_required


api_bp = Blueprint("api", __name__)


@api_bp.get("/patients")
@login_required
@role_required("doctor", "nurse", "reception", "admin", "super_admin")
def patients():
    rows = Patient.query.order_by(Patient.medical_record_number).limit(50).all()
    return jsonify(
        [
            {
                "id": patient.id,
                "mrn": patient.medical_record_number,
                "name": patient.full_name,
                "blood_type": patient.blood_type,
            }
            for patient in rows
        ]
    )


@api_bp.post("/appointments")
@login_required
@role_required("doctor", "nurse", "reception", "admin", "super_admin")
def create_appointment():
    data = request.get_json(silent=True) or {}
    try:
        patient_id = int(data["patient_id"])
        scheduled_at = datetime.fromisoformat(data["scheduled_at"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid patient_id and scheduled_at are required."}), 400
    patient = db.session.get(Patient, patient_id)
    if not patient or patient.deleted_at is not None:
        return jsonify({"error": "Patient not found."}), 404
    appointment = Appointment(
        patient_id=patient.id,
        doctor_id=data.get("doctor_id"),
        scheduled_at=scheduled_at,
        reason=data.get("reason"),
    )
    db.session.add(appointment)
    db.session.commit()
    return jsonify({"id": appointment.id, "status": appointment.status}), 201


@api_bp.get("/ai/clinical/<int:patient_id>")
@login_required
@role_required("doctor", "admin", "super_admin")
def clinical_ai(patient_id):
    db.get_or_404(Patient, patient_id)
    return jsonify(AIClinicalAssistant().analyze_patient(patient_id))

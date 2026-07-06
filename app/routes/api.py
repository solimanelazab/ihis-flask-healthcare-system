from datetime import datetime

from flask import Blueprint, jsonify, request
from flask_login import login_required

from app import db
from app.models import Appointment, Patient
from app.services.ai.clinical import AIClinicalAssistant


api_bp = Blueprint("api", __name__)


@api_bp.get("/patients")
@login_required
def patients():
    rows = Patient.query.order_by(Patient.medical_record_number).limit(50).all()
    return jsonify(
        [
            {
                "id": patient.id,
                "mrn": patient.medical_record_number,
                "name": patient.user.full_name if patient.user else "Unlinked patient",
                "blood_type": patient.blood_type,
            }
            for patient in rows
        ]
    )


@api_bp.post("/appointments")
@login_required
def create_appointment():
    data = request.get_json(force=True)
    scheduled_at = datetime.fromisoformat(data["scheduled_at"])
    appointment = Appointment(
        patient_id=data["patient_id"],
        doctor_id=data.get("doctor_id"),
        scheduled_at=scheduled_at,
        reason=data.get("reason"),
    )
    db.session.add(appointment)
    db.session.commit()
    return jsonify({"id": appointment.id, "status": appointment.status}), 201


@api_bp.get("/ai/clinical/<int:patient_id>")
@login_required
def clinical_ai(patient_id):
    return jsonify(AIClinicalAssistant().analyze_patient(patient_id))

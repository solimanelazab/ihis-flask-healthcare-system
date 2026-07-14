from flask import Blueprint, jsonify, request
from flask_login import current_user, login_required

from app import db
from app.models import Diagnosis, Doctor, MedicalRecord, Patient
from app.services.ai.clinical_parser import AIClinicalParser, ClinicalParserError


ai_layer_bp = Blueprint("ai_layer", __name__, url_prefix="/ai-layer")


def get_or_create_doctor_for_current_user():
    """
    Temporary prototype helper.
    It ensures every saved AI-generated clinical note has a valid doctor_id.
    In production, replace this with strict role validation.
    """
    doctor = Doctor.query.filter_by(user_id=current_user.id).first()

    if doctor:
        return doctor

    doctor = Doctor(
        user_id=current_user.id,
        specialty_id=None,
        license_number="AI-DEMO-DOCTOR",
    )

    db.session.add(doctor)
    db.session.commit()

    return doctor


@ai_layer_bp.post("/patients/<int:patient_id>/parse-soap")
@login_required
def parse_soap_note(patient_id):
    patient = Patient.query.get_or_404(patient_id)
    doctor = get_or_create_doctor_for_current_user()

    payload = request.get_json(silent=True) or {}
    raw_text = (payload.get("raw_text") or "").strip()
    save_to_emr = bool(payload.get("save_to_emr", True))

    if not raw_text:
        return jsonify(
            {
                "success": False,
                "error": "Raw clinical note is required.",
            }
        ), 400

    try:
        parser = AIClinicalParser()
        parsed = parser.parse_to_soap(raw_text)

        medical_record = None
        saved_diagnoses = []

        if save_to_emr:
            medical_record = MedicalRecord(
                patient_id=patient.id,
                doctor_id=doctor.id,
                visit_type="AI Parsed SOAP Note",
                subjective=parsed["subjective"],
                objective=parsed["objective"],
                assessment=parsed["assessment"],
                plan=parsed["plan"],
            )

            db.session.add(medical_record)
            db.session.flush()

            for item in parsed.get("icd10_codes", []):
                diagnosis = Diagnosis(
                    patient_id=patient.id,
                    description=item.get("description"),
                    icd10_code=item.get("code"),
                )

                db.session.add(diagnosis)
                saved_diagnoses.append(
                    {
                        "description": diagnosis.description,
                        "icd10_code": diagnosis.icd10_code,
                        "confidence": item.get("confidence", "low"),
                    }
                )

            db.session.commit()

        return jsonify(
            {
                "success": True,
                "message": "AI clinical note parsed successfully.",
                "patient_id": patient.id,
                "medical_record_id": medical_record.id if medical_record else None,
                "soap": {
                    "subjective": parsed["subjective"],
                    "objective": parsed["objective"],
                    "assessment": parsed["assessment"],
                    "plan": parsed["plan"],
                },
                "icd10_codes": parsed.get("icd10_codes", []),
                "saved_diagnoses": saved_diagnoses,
                "safety_flags": parsed.get("safety_flags", []),
                "clinician_review_required": True,
            }
        ), 200

    except ClinicalParserError as exc:
        db.session.rollback()

        return jsonify(
            {
                "success": False,
                "error": str(exc),
            }
        ), 500

    except Exception as exc:
        db.session.rollback()

        return jsonify(
            {
                "success": False,
                "error": f"Unexpected server error: {str(exc)}",
            }
        ), 500
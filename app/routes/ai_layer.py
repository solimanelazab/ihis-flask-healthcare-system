from flask import Blueprint, jsonify, request
from flask_login import current_user, login_required

from app import db
from app.models import AIRecommendation, AuditLog, Diagnosis, Doctor, MedicalRecord, Patient
from app.services.ai.clinical_parser import AIClinicalParser, ClinicalParserError
from app.services.security import role_required


ai_layer_bp = Blueprint("ai_layer", __name__, url_prefix="/ai-layer")


@ai_layer_bp.post("/patients/<int:patient_id>/parse-soap")
@login_required
@role_required("doctor", "admin", "super_admin")
def parse_soap_note(patient_id):
    patient = db.get_or_404(Patient, patient_id)
    payload = request.get_json(silent=True) or {}
    raw_text = (payload.get("raw_text") or "").strip()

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

        return jsonify(
            {
                "success": True,
                "message": "AI clinical note parsed for clinician review.",
                "patient_id": patient.id,
                "medical_record_id": None,
                "soap": {
                    "subjective": parsed["subjective"],
                    "objective": parsed["objective"],
                    "assessment": parsed["assessment"],
                    "plan": parsed["plan"],
                },
                "icd10_codes": parsed.get("icd10_codes", []),
                "saved_diagnoses": [],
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


@ai_layer_bp.post("/patients/<int:patient_id>/approve-soap")
@login_required
@role_required("doctor")
def approve_soap_note(patient_id):
    patient = db.get_or_404(Patient, patient_id)
    doctor = Doctor.query.filter_by(user_id=current_user.id, deleted_at=None).first()
    if not doctor:
        return jsonify({"success": False, "error": "Clinician profile required."}), 403

    payload = request.get_json(silent=True) or {}
    soap = payload.get("soap") or {}
    fields = {}
    for name in ("subjective", "objective", "assessment", "plan"):
        value = str(soap.get(name) or "").strip()
        if not value or len(value) > 10000:
            return jsonify(
                {"success": False, "error": f"Reviewed {name} is required."}
            ), 400
        fields[name] = value

    record = MedicalRecord(
        patient_id=patient.id,
        doctor_id=doctor.id,
        visit_type="Clinician-approved AI SOAP Note",
        **fields,
    )
    db.session.add(record)
    db.session.flush()

    saved_codes = []
    for item in payload.get("icd10_codes") or []:
        code = str(item.get("code") or "").strip()[:20]
        description = str(item.get("description") or "").strip()[:255]
        if not code or not description:
            continue
        diagnosis = Diagnosis(
            patient_id=patient.id,
            medical_record_id=record.id,
            description=description,
            icd10_code=code,
            status="active",
        )
        db.session.add(diagnosis)
        saved_codes.append(code)

    db.session.add(
        AIRecommendation(
            patient_id=patient.id,
            module="clinical_note_parser",
            summary="AI-generated SOAP output reviewed and approved by clinician.",
            status="approved",
        )
    )
    db.session.add(
        AuditLog(
            actor_id=current_user.id,
            action="ai_soap_note_approved",
            entity_type="MedicalRecord",
            entity_id=record.id,
            ip_address=request.remote_addr,
        )
    )
    db.session.commit()
    return jsonify(
        {
            "success": True,
            "medical_record_id": record.id,
            "saved_icd10_codes": saved_codes,
            "clinician_review_required": False,
        }
    ), 201

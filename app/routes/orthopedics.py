import json
import os
from datetime import datetime

from flask import Blueprint, current_app, jsonify, render_template, request, url_for
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from app import db
from app.models import Doctor, OrthopedicCase, Patient


orthopedics_bp = Blueprint(
    "orthopedics",
    __name__,
    url_prefix="/orthopedics",
)


ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    """
    Check whether uploaded radiograph file is allowed.
    """
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


def get_or_create_doctor_for_current_user():
    """
    Creates a doctor profile for the logged-in user if one does not exist.

    This keeps the orthopedic workflow working even if the current user
    is an admin/test doctor.
    """
    doctor = Doctor.query.filter_by(user_id=current_user.id).first()

    if doctor:
        return doctor

    doctor = Doctor(
        user_id=current_user.id,
        specialty_id=None,
        license_number=f"ORTHO-DEMO-{current_user.id}",
    )

    db.session.add(doctor)
    db.session.commit()

    return doctor


def detect_orthopedic_fracture(image_path):
    """
    Placeholder AI function for orthopedic fracture detection.

    Later, this can be replaced with your real YOLO orthopedic fracture model.
    For now, it returns a mock fracture detection so the full UI works.
    """
    return {
        "model": "mock-orthopedic-fracture-detector",
        "processed_at": datetime.utcnow().isoformat(),
        "diagnosis": "Right Distal Radius Fracture",
        "fracture_type": "Closed extra-articular fracture",
        "confidence": 0.94,
        "severity": "Moderate",
        "recommendation": "Immobilization and orthopedic specialist review.",
        "bbox": {
            "x": 42,
            "y": 32,
            "width": 30,
            "height": 26,
        },
        "clinical_note": (
            "This is a simulated AI result for workflow testing only. "
            "Final diagnosis must be confirmed by a licensed clinician."
        ),
    }


@orthopedics_bp.route("/")
@login_required
def index():
    """
    Main Orthopedic & Trauma Care page.
    """
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()

    cases = (
        OrthopedicCase.query
        .order_by(OrthopedicCase.created_at.desc())
        .limit(20)
        .all()
    )

    return render_template(
        "orthopedics.html",
        patients=patients,
        cases=cases,
        selected_patient=None,
    )


@orthopedics_bp.route("/patients/<int:patient_id>")
@login_required
def patient_history(patient_id):
    """
    View orthopedic history for a specific patient.
    """
    patient = Patient.query.get_or_404(patient_id)

    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()

    cases = (
        OrthopedicCase.query
        .filter_by(patient_id=patient.id)
        .order_by(OrthopedicCase.created_at.desc())
        .all()
    )

    return render_template(
        "orthopedics.html",
        patients=patients,
        cases=cases,
        selected_patient=patient,
    )


@orthopedics_bp.route("/cases", methods=["POST"])
@login_required
def create_case():
    """
    Submit a new orthopedic clinical assessment.
    """
    patient_id = request.form.get("patient_id")

    if not patient_id:
        return jsonify(
            {
                "success": False,
                "message": "Please select a patient before saving the orthopedic assessment.",
            }
        ), 400

    patient = Patient.query.get_or_404(int(patient_id))
    doctor = get_or_create_doctor_for_current_user()

    flexion_raw = request.form.get("flexion_degrees")
    extension_raw = request.form.get("extension_degrees")

    orthopedic_case = OrthopedicCase(
        patient_id=patient.id,
        doctor_id=doctor.id,
        affected_region=request.form.get("affected_region") or "Not specified",
        injury_type=request.form.get("injury_type") or "Not specified",
        fracture_classification=request.form.get("fracture_classification"),
        flexion_degrees=int(flexion_raw) if flexion_raw else None,
        extension_degrees=int(extension_raw) if extension_raw else None,
        weight_bearing_status=request.form.get("weight_bearing_status"),
        neurovascular_status=request.form.get("neurovascular_status"),
        treatment_plan=request.form.get("treatment_plan") or "Clinical review required",
        clinical_notes=request.form.get("clinical_notes"),
        status="active",
    )

    db.session.add(orthopedic_case)
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "message": "Orthopedic assessment saved successfully.",
            "case_id": orthopedic_case.id,
            "patient_id": patient.id,
            "patient_name": patient.full_name,
            "affected_region": orthopedic_case.affected_region,
            "injury_type": orthopedic_case.injury_type,
            "treatment_plan": orthopedic_case.treatment_plan,
        }
    ), 200


@orthopedics_bp.route("/upload-radiograph", methods=["POST"])
@login_required
def upload_radiograph():
    """
    Upload orthopedic radiograph, save it, run mock AI fracture detection,
    optionally attach the result to the most recent orthopedic case.
    """
    if "radiograph" not in request.files:
        return jsonify(
            {
                "success": False,
                "message": "No radiograph file found. Please upload an X-ray image.",
            }
        ), 400

    file = request.files["radiograph"]

    if file.filename == "":
        return jsonify(
            {
                "success": False,
                "message": "No selected file. Please choose an X-ray image first.",
            }
        ), 400

    if not allowed_file(file.filename):
        return jsonify(
            {
                "success": False,
                "message": "Invalid file type. Please upload JPG, JPEG, or PNG only.",
            }
        ), 400

    patient_id = request.form.get("patient_id") or None

    upload_folder = os.path.join(
        current_app.root_path,
        "static",
        "uploads",
        "orthopedics",
    )

    os.makedirs(upload_folder, exist_ok=True)

    original_filename = secure_filename(file.filename)
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    filename = f"ortho_xray_{timestamp}_{original_filename}"

    saved_path = os.path.join(upload_folder, filename)
    file.save(saved_path)

    relative_image_path = f"uploads/orthopedics/{filename}"

    detection_result = detect_orthopedic_fracture(saved_path)

    attached_case_id = None

    if patient_id:
        patient = Patient.query.get(int(patient_id))

        if patient:
            recent_case = (
                OrthopedicCase.query
                .filter_by(patient_id=patient.id)
                .order_by(OrthopedicCase.created_at.desc())
                .first()
            )

            if recent_case:
                recent_case.radiograph_path = relative_image_path
                recent_case.ai_detection_results = json.dumps(detection_result)
                db.session.commit()
                attached_case_id = recent_case.id

    return jsonify(
        {
            "success": True,
            "message": "Orthopedic radiograph uploaded and analyzed successfully.",
            "image_url": url_for("static", filename=relative_image_path),
            "detection": detection_result,
            "attached_case_id": attached_case_id,
        }
    ), 200
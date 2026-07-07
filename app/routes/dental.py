import json
import os
import random
from datetime import datetime

from flask import Blueprint, current_app, jsonify, render_template, request, url_for
from flask_login import login_required
from werkzeug.utils import secure_filename

from app import db
from app.models import DentalImaging, Patient


dental_bp = Blueprint("dental", __name__, url_prefix="/dental")


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    """
    Check if uploaded file extension is allowed.
    """
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def process_tooth_segmentation(image_path):
    """
    Mock AI tooth segmentation function.

    This is a placeholder that simulates the future U-Net / YOLO / Mask R-CNN pipeline.
    Later, this function can be replaced with real model inference.

    It returns a JSON-compatible dictionary:
    - detected_teeth: list of teeth with tooth number, condition, confidence, and bounding box.
    - summary: basic counts.
    """

    fdi_teeth = [
        18, 17, 16, 15, 14, 13, 12, 11,
        21, 22, 23, 24, 25, 26, 27, 28,
        48, 47, 46, 45, 44, 43, 42, 41,
        31, 32, 33, 34, 35, 36, 37, 38,
    ]

    selected_teeth = random.sample(fdi_teeth, k=random.randint(18, 28))

    possible_conditions = [
        "healthy",
        "healthy",
        "healthy",
        "healthy",
        "caries_suspected",
        "restoration",
        "missing",
    ]

    detected_teeth = []

    for tooth_number in selected_teeth:
        condition = random.choice(possible_conditions)

        if condition == "healthy":
            confidence = round(random.uniform(0.88, 0.98), 2)
        elif condition == "caries_suspected":
            confidence = round(random.uniform(0.72, 0.91), 2)
        elif condition == "restoration":
            confidence = round(random.uniform(0.75, 0.94), 2)
        else:
            confidence = round(random.uniform(0.70, 0.88), 2)

        detected_teeth.append(
            {
                "tooth_number": tooth_number,
                "condition": condition,
                "confidence": confidence,
                "bbox": {
                    "x": random.randint(40, 720),
                    "y": random.randint(40, 420),
                    "width": random.randint(35, 90),
                    "height": random.randint(45, 110),
                },
            }
        )

    result = {
        "model": "mock-dental-segmentation-v1",
        "processed_at": datetime.utcnow().isoformat(),
        "image_path": image_path,
        "detected_teeth": detected_teeth,
        "summary": {
            "total_detected": len(detected_teeth),
            "healthy": len([t for t in detected_teeth if t["condition"] == "healthy"]),
            "caries_suspected": len([t for t in detected_teeth if t["condition"] == "caries_suspected"]),
            "restoration": len([t for t in detected_teeth if t["condition"] == "restoration"]),
            "missing": len([t for t in detected_teeth if t["condition"] == "missing"]),
        },
        "clinical_note": (
            "This is a simulated AI result for development. "
            "Final diagnosis must be reviewed by a licensed clinician."
        ),
    }

    return result


@dental_bp.route("/")
@login_required
def index():
    """
    Dental module main page.
    Shows upload interface, patient selector, odontogram, and previous imaging records.
    """
    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()
    imaging_records = DentalImaging.query.order_by(DentalImaging.created_at.desc()).limit(10).all()

    return render_template(
        "dental.html",
        patients=patients,
        imaging_records=imaging_records,
    )


@dental_bp.route("/upload", methods=["POST"])
@login_required
def upload_xray():
    """
    Upload dental X-ray image, save it, run mock segmentation,
    store results in database, and return JSON to frontend.
    """
    if "xray_image" not in request.files:
        return jsonify(
            {
                "success": False,
                "message": "No file part found. Please upload an X-ray image.",
            }
        ), 400

    file = request.files["xray_image"]

    if file.filename == "":
        return jsonify(
            {
                "success": False,
                "message": "No selected file. Please choose an image first.",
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

    if patient_id == "":
        patient_id = None

    upload_folder = os.path.join(
        current_app.root_path,
        "static",
        "uploads",
        "xrays",
    )

    os.makedirs(upload_folder, exist_ok=True)

    original_filename = secure_filename(file.filename)
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    filename = f"xray_{timestamp}_{original_filename}"

    saved_path = os.path.join(upload_folder, filename)
    file.save(saved_path)

    relative_image_path = f"uploads/xrays/{filename}"

    segmentation_results = process_tooth_segmentation(relative_image_path)

    imaging_record = DentalImaging(
        patient_id=int(patient_id) if patient_id else None,
        image_path=relative_image_path,
        segmentation_results=json.dumps(segmentation_results),
    )

    db.session.add(imaging_record)
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "message": "Dental X-ray uploaded and analyzed successfully.",
            "imaging_id": imaging_record.id,
            "image_url": url_for(
                "static",
                filename=relative_image_path,
            ),
            "segmentation_results": segmentation_results,
        }
    ), 200
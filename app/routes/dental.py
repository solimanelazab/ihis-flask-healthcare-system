import json
import os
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


@dental_bp.route("/")
@login_required
def index():
    """
    Dental module main page.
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
    Upload dental X-ray image, save it, run real Kaggle model segmentation,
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

    from app.ai.dental_segmentation import run_real_tooth_segmentation

    segmentation_results = run_real_tooth_segmentation(saved_path)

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
            "message": "Dental X-ray uploaded and segmented successfully.",
            "imaging_id": imaging_record.id,
            "image_url": url_for(
                "static",
                filename=relative_image_path,
            ),
            "segmentation_results": segmentation_results,
        }
    ), 200
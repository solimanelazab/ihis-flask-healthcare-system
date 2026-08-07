import json
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from app import db
from app.services.dental.imaging import (
    analyze_dental_image,
    DentalModelUnavailable,
    DentalSegmentationError,
    dental_model_status,
)
from app.models import AuditLog, DentalChart, DentalImaging, DentalRecord, Patient
from app.services.security import role_required


dental_bp = Blueprint("dental", __name__, url_prefix="/dental")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
DEFAULT_MAX_UPLOAD_BYTES = 12 * 1024 * 1024
FDI_TOOTH_CODES = {
    f"{quadrant}{tooth}" for quadrant in range(1, 5) for tooth in range(1, 9)
}


def allowed_file(filename):
    """Return True only for supported dental radiograph extensions."""

    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _maximum_upload_bytes():
    configured = current_app.config.get("DENTAL_MAX_UPLOAD_BYTES")
    if configured is None:
        configured = os.getenv("DENTAL_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)

    try:
        return int(configured)
    except (TypeError, ValueError):
        return DEFAULT_MAX_UPLOAD_BYTES


def _result_urls(imaging_id, filenames):
    return {
        name: url_for(
            "dental.imaging_file",
            imaging_id=imaging_id,
            variant=name,
        )
        for name, filename in filenames.items()
    }


def _history_items(records):
    items = []
    for record in records:
        try:
            result = json.loads(record.segmentation_results or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            result = {}
        files = result.get("result_files", {})
        items.append(
            {
                "record": record,
                "result": result,
                "urls": _result_urls(record.id, files),
            }
        )
    return items


@dental_bp.get("/imaging/<int:imaging_id>/file/<variant>")
@login_required
@role_required("doctor", "radiology", "admin", "super_admin")
def imaging_file(imaging_id, variant):
    imaging = db.get_or_404(DentalImaging, imaging_id)
    try:
        stored = json.loads(imaging.segmentation_results or "{}")
        filename = stored.get("result_files", {}).get(variant)
    except (TypeError, ValueError, json.JSONDecodeError):
        filename = None
    if not filename or Path(filename).name != filename:
        abort(404)

    request_directory = Path(imaging.image_path).parent
    if request_directory.is_absolute() or ".." in request_directory.parts:
        abort(404)
    storage_root = Path(current_app.config["DENTAL_UPLOAD_FOLDER"])
    response = send_from_directory(
        storage_root / request_directory,
        filename,
        conditional=True,
    )
    response.headers["Cache-Control"] = "private, max-age=300"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@dental_bp.route("/")
@login_required
@role_required("doctor", "radiology", "admin", "super_admin")
def index():
    """Dedicated Dental AI segmentation workspace."""

    patients = Patient.query.order_by(Patient.medical_record_number.asc()).all()
    imaging_records = (
        DentalImaging.query.order_by(DentalImaging.created_at.desc()).limit(10).all()
    )
    dental_records = DentalRecord.query.filter_by(deleted_at=None).order_by(
        DentalRecord.created_at.desc()
    ).limit(20).all()

    return render_template(
        "dental.html",
        patients=patients,
        imaging_records=imaging_records,
        imaging_history=_history_items(imaging_records),
        dental_records=dental_records,
        model_status=dental_model_status(),
        maximum_upload_mb=round(_maximum_upload_bytes() / (1024 * 1024)),
    )


@dental_bp.post("/records")
@login_required
@role_required("doctor", "admin", "super_admin")
def create_record():
    patient = db.session.get(Patient, request.form.get("patient_id"))
    if not patient or patient.deleted_at is not None:
        return jsonify({"success": False, "message": "Valid patient required."}), 400
    record = DentalRecord(
        patient_id=patient.id,
        numbering_system="FDI",
        history=(request.form.get("history") or "").strip() or None,
        periodontal_summary=(request.form.get("periodontal_summary") or "").strip() or None,
    )
    db.session.add(record)
    db.session.commit()
    return jsonify({"success": True, "record_id": record.id}), 201


@dental_bp.post("/records/<int:record_id>/findings")
@login_required
@role_required("doctor", "admin", "super_admin")
def add_finding(record_id):
    record = DentalRecord.query.filter_by(id=record_id, deleted_at=None).first_or_404()
    tooth_code = (request.form.get("tooth_code") or "").strip()
    condition = (request.form.get("condition") or "").strip()
    if tooth_code not in FDI_TOOTH_CODES or not condition:
        return jsonify(
            {"success": False, "message": "Valid FDI tooth and condition required."}
        ), 400
    finding = DentalChart(
        dental_record_id=record.id,
        tooth_code=tooth_code,
        condition=condition[:120],
        notes=(request.form.get("notes") or "").strip() or None,
    )
    db.session.add(finding)
    db.session.commit()
    return jsonify({"success": True, "finding_id": finding.id}), 201


@dental_bp.post("/imaging/<int:imaging_id>/review")
@login_required
@role_required("doctor")
def review_imaging(imaging_id):
    imaging = db.get_or_404(DentalImaging, imaging_id)
    finding = (request.form.get("clinician_finding") or "").strip()
    if not finding:
        return jsonify({"success": False, "message": "Clinician finding required."}), 400
    imaging.clinician_finding = finding
    imaging.reviewed_by_id = current_user.id
    imaging.reviewed_at = datetime.now(UTC).replace(tzinfo=None)
    db.session.add(
        AuditLog(
            actor_id=current_user.id,
            action="dental_ai_reviewed",
            entity_type="DentalImaging",
            entity_id=imaging.id,
            ip_address=request.remote_addr,
        )
    )
    db.session.commit()
    return jsonify({"success": True, "reviewed": True}), 200


@dental_bp.get("/model-status")
@login_required
@role_required("doctor", "radiology", "admin", "super_admin")
def model_status():
    """Lightweight status check that does not load ONNX Runtime."""

    return jsonify(dental_model_status())


@dental_bp.route("/upload", methods=["POST"])
@login_required
@role_required("doctor", "radiology", "admin", "super_admin")
def upload_xray():
    """Upload one radiograph and run individual-tooth ONNX segmentation."""

    maximum_bytes = _maximum_upload_bytes()
    if request.content_length and request.content_length > maximum_bytes:
        return jsonify(
            {
                "success": False,
                "message": (
                    "The uploaded file is too large. "
                    f"Maximum size is {round(maximum_bytes / (1024 * 1024))} MB."
                ),
            }
        ), 413

    uploaded_file = request.files.get("xray_image")
    if uploaded_file is None:
        return jsonify(
            {
                "success": False,
                "message": "No file was received. Please choose a dental X-ray.",
            }
        ), 400

    if not uploaded_file.filename:
        return jsonify(
            {
                "success": False,
                "message": "No dental X-ray was selected.",
            }
        ), 400

    if not allowed_file(uploaded_file.filename):
        return jsonify(
            {
                "success": False,
                "message": "Unsupported file type. Upload a JPG, JPEG, or PNG image.",
            }
        ), 400

    patient = None
    patient_id = request.form.get("patient_id", "").strip()
    if patient_id:
        try:
            patient = db.session.get(Patient, int(patient_id))
        except (TypeError, ValueError):
            patient = None

        if patient is None or patient.deleted_at is not None:
            return jsonify(
                {
                    "success": False,
                    "message": "The selected patient record does not exist.",
                }
            ), 400

    safe_filename = secure_filename(uploaded_file.filename)
    extension = Path(safe_filename).suffix.lower() or ".png"
    request_id = uuid.uuid4().hex
    temporary_directory = Path(current_app.instance_path) / "dental_uploads"
    temporary_directory.mkdir(parents=True, exist_ok=True)
    source_path = temporary_directory / f"{request_id}{extension}"

    storage_root = Path(current_app.config["DENTAL_UPLOAD_FOLDER"])
    result_directory = storage_root / request_id

    try:
        uploaded_file.save(source_path)

        if source_path.stat().st_size > maximum_bytes:
            raise DentalSegmentationError(
                "The uploaded file exceeds the allowed size limit."
            )

        segmentation = analyze_dental_image(
            image_path=source_path,
            output_directory=result_directory,
        )
        relative_original_path = str(
            Path(request_id) / segmentation["result_files"]["original"]
        )
        stored_result = dict(segmentation)
        stored_result["result_paths"] = {
            name: str(Path(request_id) / filename)
            for name, filename in segmentation["result_files"].items()
        }

        imaging_record = DentalImaging(
            patient_id=patient.id if patient else None,
            image_path=relative_original_path,
            segmentation_results=json.dumps(stored_result),
        )
        db.session.add(imaging_record)
        db.session.flush()
        db.session.add(
            AuditLog(
                actor_id=current_user.id,
                action="dental_ai_analyzed",
                entity_type="DentalImaging",
                entity_id=imaging_record.id,
                ip_address=request.remote_addr,
            )
        )
        result_urls = _result_urls(
            imaging_record.id,
            segmentation["result_files"],
        )
        db.session.commit()

        response_result = dict(segmentation)
        response_result["result_urls"] = result_urls

        return jsonify(
            {
                "success": True,
                "message": (
                    "Individual tooth segmentation completed. "
                    "Review all AI output before clinical use."
                ),
                "imaging_id": imaging_record.id,
                "image_url": result_urls["original"],
                "segmentation_results": response_result,
            }
        ), 200

    except DentalModelUnavailable as exc:
        db.session.rollback()
        shutil.rmtree(result_directory, ignore_errors=True)
        current_app.logger.warning("Dental model unavailable: %s", exc)
        return jsonify(
            {
                "success": False,
                "message": (
                    "The Dental YOLO model is not available. Place it at "
                    "models/dental_tooth_yolo_640.onnx or configure "
                    "DENTAL_MODEL_PATH."
                ),
            }
        ), 503
    except DentalSegmentationError as exc:
        db.session.rollback()
        shutil.rmtree(result_directory, ignore_errors=True)
        current_app.logger.warning("Dental segmentation rejected: %s", exc)
        return jsonify({"success": False, "message": str(exc)}), 422
    except Exception:
        db.session.rollback()
        shutil.rmtree(result_directory, ignore_errors=True)
        current_app.logger.exception("Unexpected dental segmentation failure")
        return jsonify(
            {
                "success": False,
                "message": (
                    "The dental radiograph could not be processed. "
                    "Please verify the image and try again."
                ),
            }
        ), 500
    finally:
        try:
            source_path.unlink(missing_ok=True)
        except OSError:
            current_app.logger.warning(
                "Unable to remove temporary dental upload %s",
                source_path,
            )

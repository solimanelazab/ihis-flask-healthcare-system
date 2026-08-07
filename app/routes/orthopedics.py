import json
import mimetypes
import uuid
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_login import current_user, login_required
from PIL import Image, UnidentifiedImageError
from sqlalchemy import func, or_
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.utils import secure_filename

from app import db
from app.models import (
    AuditLog,
    Doctor,
    OrthopedicCase,
    OrthopedicRadiograph,
    Patient,
    User,
)
from app.services.orthopedics import analyze_fracture_image


orthopedics_bp = Blueprint(
    "orthopedics",
    __name__,
    url_prefix="/orthopedics",
)


ALLOWED_STAFF_ROLES = {
    "doctor",
    "radiology",
    "nurse",
    "admin",
    "super_admin",
}

CASE_STATUSES = {
    "active",
    "under_review",
    "treatment_planned",
    "postoperative",
    "follow_up",
    "closed",
}

LATERALITY_OPTIONS = {
    "left",
    "right",
    "bilateral",
    "midline",
    "not_applicable",
}

TREATMENT_TYPES = {
    "conservative",
    "casting",
    "splinting",
    "surgical_fixation",
    "arthroplasty",
    "rehabilitation",
    "observation",
    "other",
}


def orthopedic_staff_required(view_function):
    @wraps(view_function)
    @login_required
    def wrapped_view(*args, **kwargs):
        role_name = getattr(getattr(current_user, "role", None), "name", None)
        if role_name not in ALLOWED_STAFF_ROLES:
            abort(403)

        return view_function(*args, **kwargs)

    return wrapped_view


def _clean_text(value, max_length=None):
    cleaned = (value or "").strip()
    if max_length:
        cleaned = cleaned[:max_length]
    return cleaned or None


def _parse_integer(value, field_name, minimum=None, maximum=None):
    if value in (None, ""):
        return None

    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a whole number.") from exc

    if minimum is not None and parsed < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}.")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{field_name} must not exceed {maximum}.")

    return parsed


def _parse_float(value, field_name, minimum=None, maximum=None):
    if value in (None, ""):
        return None

    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number.") from exc

    if minimum is not None and parsed < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}.")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{field_name} must not exceed {maximum}.")

    return parsed


def _parse_date(value, field_name):
    if not value:
        return None

    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid date.") from exc


def _generate_case_number():
    while True:
        candidate = (
            f"ORT-{datetime.now(UTC):%Y%m%d}-"
            f"{uuid.uuid4().hex[:6].upper()}"
        )
        if not OrthopedicCase.query.filter_by(case_number=candidate).first():
            return candidate


def _current_doctor():
    return Doctor.query.filter_by(user_id=current_user.id).first()


def _audit(action, entity_type, entity_id):
    db.session.add(
        AuditLog(
            actor_id=current_user.id,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            ip_address=request.headers.get(
                "X-Forwarded-For",
                request.remote_addr,
            ),
        )
    )


def _get_case_or_404(case_id):
    case = OrthopedicCase.query.filter_by(
        id=case_id,
        deleted_at=None,
    ).first_or_404()
    return case


def _form_reference_data():
    patients = (
        Patient.query.filter_by(deleted_at=None)
        .order_by(Patient.full_name.asc())
        .all()
    )
    doctors = (
        Doctor.query.join(User, Doctor.user_id == User.id)
        .filter(Doctor.deleted_at.is_(None))
        .order_by(func.lower(User.full_name))
        .all()
    )
    return patients, doctors


def _apply_case_form(case):
    patient_id = _parse_integer(
        request.form.get("patient_id"),
        "Patient",
        minimum=1,
    )
    patient = db.session.get(Patient, patient_id)
    if not patient or patient.deleted_at is not None:
        raise ValueError("Please select a valid patient.")

    doctor_id = _parse_integer(
        request.form.get("doctor_id"),
        "Responsible doctor",
        minimum=1,
    )
    if doctor_id is not None:
        doctor = db.session.get(Doctor, doctor_id)
        if not doctor or doctor.deleted_at is not None:
            raise ValueError("Please select a valid responsible doctor.")
    else:
        doctor = _current_doctor()
        doctor_id = doctor.id if doctor else None

    affected_region = _clean_text(
        request.form.get("affected_region"),
        120,
    )
    injury_type = _clean_text(request.form.get("injury_type"), 120)
    treatment_type = _clean_text(
        request.form.get("treatment_type"),
        80,
    )
    treatment_plan = _clean_text(request.form.get("treatment_plan"))

    if not affected_region:
        raise ValueError("Affected region is required.")
    if not injury_type:
        raise ValueError("Injury type is required.")
    if treatment_type not in TREATMENT_TYPES:
        raise ValueError("Please select a valid treatment type.")
    if not treatment_plan:
        raise ValueError("Treatment plan is required.")

    laterality = _clean_text(request.form.get("laterality"), 20)
    if laterality not in LATERALITY_OPTIONS:
        raise ValueError("Please select a valid laterality.")

    status = _clean_text(request.form.get("status"), 40) or "active"
    if status not in CASE_STATUSES:
        raise ValueError("Please select a valid case status.")

    case.patient_id = patient_id
    case.doctor_id = doctor_id
    case.status = status
    case.affected_region = affected_region
    case.laterality = laterality
    case.injury_type = injury_type
    case.fracture_classification = _clean_text(
        request.form.get("fracture_classification"),
        120,
    )
    case.mechanism_of_injury = _clean_text(
        request.form.get("mechanism_of_injury")
    )
    case.chief_complaint = _clean_text(
        request.form.get("chief_complaint")
    )
    case.clinical_findings = _clean_text(
        request.form.get("clinical_findings")
    )
    case.neurovascular_status = _clean_text(
        request.form.get("neurovascular_status")
    )
    case.pain_score = _parse_integer(
        request.form.get("pain_score"),
        "Pain score",
        minimum=0,
        maximum=10,
    )
    case.flexion_degrees = _parse_float(
        request.form.get("flexion_degrees"),
        "Flexion",
        minimum=-30,
        maximum=360,
    )
    case.extension_degrees = _parse_float(
        request.form.get("extension_degrees"),
        "Extension",
        minimum=-30,
        maximum=360,
    )
    case.abduction_degrees = _parse_float(
        request.form.get("abduction_degrees"),
        "Abduction",
        minimum=-30,
        maximum=360,
    )
    case.rotation_degrees = _parse_float(
        request.form.get("rotation_degrees"),
        "Rotation",
        minimum=-30,
        maximum=360,
    )
    case.treatment_type = treatment_type
    case.treatment_plan = treatment_plan
    case.surgery_required = request.form.get("surgery_required") == "1"
    case.follow_up_date = _parse_date(
        request.form.get("follow_up_date"),
        "Follow-up date",
    )
    case.notes = _clean_text(request.form.get("notes"))


def _allowed_extension(filename):
    extension = Path(filename).suffix.lower().lstrip(".")
    allowed = current_app.config.get(
        "ORTHOPEDIC_ALLOWED_EXTENSIONS",
        {"png", "jpg", "jpeg"},
    )
    return extension in allowed


def _validate_image(file_storage):
    if not file_storage or not file_storage.filename:
        raise ValueError("Please select a radiograph image.")

    original_filename = secure_filename(file_storage.filename)
    if not original_filename:
        raise ValueError("The uploaded filename is invalid.")
    if not _allowed_extension(original_filename):
        raise ValueError("Only PNG, JPG, and JPEG images are allowed.")

    try:
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as image:
            image.verify()
        file_storage.stream.seek(0)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

    return original_filename


def _standalone_ai_directory():
    upload_root = Path(current_app.config["ORTHOPEDIC_UPLOAD_FOLDER"])
    return upload_root / "_standalone_ai" / f"user_{current_user.id}"


def _prepare_standalone_ai_directory():
    """Create a private workspace and remove the user's previous quick test."""
    workspace = _standalone_ai_directory()
    workspace.mkdir(parents=True, exist_ok=True)

    for child in workspace.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink()

    return workspace


@orthopedics_bp.route("/fracture-ai", methods=["GET", "POST"])
@orthopedic_staff_required
def fracture_ai_workspace():
    result = None
    original_image_url = None
    annotated_image_url = None
    original_filename = None

    if request.method == "POST":
        uploaded_file = request.files.get("radiograph")

        try:
            original_filename = _validate_image(uploaded_file)
            extension = Path(original_filename).suffix.lower()
            workspace = _prepare_standalone_ai_directory()
            stored_filename = f"original{extension}"
            annotated_filename = "annotated.jpg"
            source_path = workspace / stored_filename
            annotated_path = workspace / annotated_filename

            uploaded_file.save(source_path)
            result = analyze_fracture_image(source_path, annotated_path)

            original_image_url = url_for(
                "orthopedics.fracture_ai_file",
                filename=stored_filename,
            )
            if result.get("annotated_created"):
                annotated_image_url = url_for(
                    "orthopedics.fracture_ai_file",
                    filename=annotated_filename,
                )

            category = "success"
            if result["status"] in {"unavailable", "error"}:
                category = (
                    "warning"
                    if result["status"] == "unavailable"
                    else "danger"
                )
            flash(result["summary"], category)
        except ValueError as exc:
            flash(str(exc), "danger")
        except OSError:
            current_app.logger.exception(
                "Unable to save standalone orthopedic radiograph"
            )
            flash("The radiograph could not be saved for analysis.", "danger")

    return render_template(
        "orthopedics/fracture_ai.html",
        page_title="Fracture AI Workspace",
        header_title="Fracture AI Workspace",
        result=result,
        original_image_url=original_image_url,
        annotated_image_url=annotated_image_url,
        original_filename=original_filename,
    )


@orthopedics_bp.get("/fracture-ai/file/<filename>")
@orthopedic_staff_required
def fracture_ai_file(filename):
    allowed_filenames = {
        "original.jpg",
        "original.jpeg",
        "original.png",
        "annotated.jpg",
    }
    if filename not in allowed_filenames:
        abort(404)

    workspace = _standalone_ai_directory()
    response = send_from_directory(
        workspace,
        filename,
        as_attachment=False,
        conditional=True,
    )
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@orthopedics_bp.route("/")
@orthopedic_staff_required
def index():
    search_term = _clean_text(request.args.get("q"), 120)
    status = _clean_text(request.args.get("status"), 40)
    region = _clean_text(request.args.get("region"), 120)
    page = request.args.get("page", 1, type=int)

    query = (
        OrthopedicCase.query.join(Patient)
        .filter(OrthopedicCase.deleted_at.is_(None))
    )

    if search_term:
        like_term = f"%{search_term}%"
        query = query.filter(
            or_(
                OrthopedicCase.case_number.ilike(like_term),
                Patient.full_name.ilike(like_term),
                Patient.medical_record_number.ilike(like_term),
                OrthopedicCase.affected_region.ilike(like_term),
            )
        )

    if status in CASE_STATUSES:
        query = query.filter(OrthopedicCase.status == status)
    if region:
        query = query.filter(OrthopedicCase.affected_region == region)

    pagination = query.order_by(
        OrthopedicCase.encounter_date.desc()
    ).paginate(
        page=page,
        per_page=12,
        max_per_page=50,
        error_out=False,
    )

    active_count = OrthopedicCase.query.filter_by(
        status="active",
        deleted_at=None,
    ).count()
    follow_up_count = OrthopedicCase.query.filter_by(
        status="follow_up",
        deleted_at=None,
    ).count()
    total_cases = OrthopedicCase.query.filter_by(deleted_at=None).count()
    radiograph_count = OrthopedicRadiograph.query.filter_by(
        deleted_at=None
    ).count()
    regions = [
        row[0]
        for row in db.session.query(OrthopedicCase.affected_region)
        .filter(OrthopedicCase.deleted_at.is_(None))
        .distinct()
        .order_by(OrthopedicCase.affected_region.asc())
        .all()
    ]

    return render_template(
        "orthopedics/index.html",
        page_title="Orthopedic & Trauma Care",
        header_title="Orthopedic & Trauma Care",
        pagination=pagination,
        cases=pagination.items,
        search_term=search_term or "",
        selected_status=status or "",
        selected_region=region or "",
        case_statuses=sorted(CASE_STATUSES),
        regions=regions,
        stats={
            "total_cases": total_cases,
            "active_count": active_count,
            "follow_up_count": follow_up_count,
            "radiograph_count": radiograph_count,
        },
    )


@orthopedics_bp.route("/cases/new", methods=["GET", "POST"])
@orthopedic_staff_required
def new_case():
    patients, doctors = _form_reference_data()

    if request.method == "POST":
        case = OrthopedicCase(
            case_number=_generate_case_number(),
            created_by_id=current_user.id,
        )

        try:
            _apply_case_form(case)
            db.session.add(case)
            db.session.flush()
            _audit("orthopedic_case_created", "OrthopedicCase", case.id)
            db.session.commit()
        except ValueError as exc:
            db.session.rollback()
            flash(str(exc), "danger")
        except SQLAlchemyError:
            db.session.rollback()
            current_app.logger.exception("Unable to create orthopedic case")
            flash(
                "The orthopedic case could not be saved. Please try again.",
                "danger",
            )
        else:
            flash("Orthopedic case created successfully.", "success")
            return redirect(
                url_for("orthopedics.case_detail", case_id=case.id)
            )

    return render_template(
        "orthopedics/case_form.html",
        page_title="New Orthopedic Case",
        header_title="New Orthopedic Case",
        case=None,
        patients=patients,
        doctors=doctors,
        case_statuses=sorted(CASE_STATUSES),
        laterality_options=sorted(LATERALITY_OPTIONS),
        treatment_types=sorted(TREATMENT_TYPES),
    )


@orthopedics_bp.route("/cases/<int:case_id>")
@orthopedic_staff_required
def case_detail(case_id):
    case = _get_case_or_404(case_id)

    return render_template(
        "orthopedics/case_detail.html",
        page_title=f"Orthopedic Case {case.case_number}",
        header_title=f"Case {case.case_number}",
        case=case,
        case_statuses=sorted(CASE_STATUSES),
    )


@orthopedics_bp.route(
    "/cases/<int:case_id>/edit",
    methods=["GET", "POST"],
)
@orthopedic_staff_required
def edit_case(case_id):
    case = _get_case_or_404(case_id)
    patients, doctors = _form_reference_data()

    if request.method == "POST":
        try:
            _apply_case_form(case)
            _audit("orthopedic_case_updated", "OrthopedicCase", case.id)
            db.session.commit()
        except ValueError as exc:
            db.session.rollback()
            flash(str(exc), "danger")
        except SQLAlchemyError:
            db.session.rollback()
            current_app.logger.exception("Unable to update orthopedic case")
            flash(
                "The orthopedic case could not be updated. Please try again.",
                "danger",
            )
        else:
            flash("Orthopedic case updated successfully.", "success")
            return redirect(
                url_for("orthopedics.case_detail", case_id=case.id)
            )

    return render_template(
        "orthopedics/case_form.html",
        page_title=f"Edit {case.case_number}",
        header_title=f"Edit {case.case_number}",
        case=case,
        patients=patients,
        doctors=doctors,
        case_statuses=sorted(CASE_STATUSES),
        laterality_options=sorted(LATERALITY_OPTIONS),
        treatment_types=sorted(TREATMENT_TYPES),
    )


@orthopedics_bp.post("/cases/<int:case_id>/status")
@orthopedic_staff_required
def update_status(case_id):
    case = _get_case_or_404(case_id)
    status = _clean_text(request.form.get("status"), 40)

    if status not in CASE_STATUSES:
        flash("Please select a valid case status.", "danger")
        return redirect(url_for("orthopedics.case_detail", case_id=case.id))

    try:
        case.status = status
        _audit("orthopedic_case_status_updated", "OrthopedicCase", case.id)
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception("Unable to update orthopedic status")
        flash("The case status could not be updated.", "danger")
    else:
        flash("Case status updated successfully.", "success")

    return redirect(url_for("orthopedics.case_detail", case_id=case.id))


@orthopedics_bp.post("/cases/<int:case_id>/radiographs")
@orthopedic_staff_required
def upload_radiograph(case_id):
    case = _get_case_or_404(case_id)
    uploaded_file = request.files.get("radiograph")

    try:
        original_filename = _validate_image(uploaded_file)
        extension = Path(original_filename).suffix.lower()
        stored_filename = f"{uuid.uuid4().hex}{extension}"
        subdirectory = Path(str(case.patient_id)) / str(case.id)
        upload_root = Path(current_app.config["ORTHOPEDIC_UPLOAD_FOLDER"])
        destination_directory = upload_root / subdirectory
        destination_directory.mkdir(parents=True, exist_ok=True)
        destination_path = destination_directory / stored_filename

        uploaded_file.save(destination_path)
        size_bytes = destination_path.stat().st_size
        mime_type = (
            uploaded_file.mimetype
            or mimetypes.guess_type(original_filename)[0]
            or "application/octet-stream"
        )

        radiograph = OrthopedicRadiograph(
            case_id=case.id,
            patient_id=case.patient_id,
            uploaded_by_id=current_user.id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            storage_subpath=str(subdirectory / stored_filename),
            mime_type=mime_type,
            size_bytes=size_bytes,
            anatomical_region=_clean_text(
                request.form.get("anatomical_region"),
                120,
            )
            or case.affected_region,
            view_position=_clean_text(
                request.form.get("view_position"),
                80,
            ),
        )
        db.session.add(radiograph)
        db.session.flush()
        _audit(
            "orthopedic_radiograph_uploaded",
            "OrthopedicRadiograph",
            radiograph.id,
        )
        db.session.commit()
    except ValueError as exc:
        db.session.rollback()
        flash(str(exc), "danger")
    except (OSError, SQLAlchemyError):
        db.session.rollback()
        current_app.logger.exception("Unable to upload orthopedic radiograph")
        flash("The radiograph could not be uploaded.", "danger")
    else:
        flash("Radiograph uploaded successfully.", "success")

    return redirect(url_for("orthopedics.case_detail", case_id=case.id))


@orthopedics_bp.get("/radiographs/<int:radiograph_id>/file")
@orthopedic_staff_required
def radiograph_file(radiograph_id):
    radiograph = OrthopedicRadiograph.query.filter_by(
        id=radiograph_id,
        deleted_at=None,
    ).first_or_404()
    variant = request.args.get("variant", "original")

    if variant == "annotated":
        subpath = radiograph.annotated_storage_subpath
        if not subpath:
            abort(404)
    else:
        subpath = radiograph.storage_subpath

    upload_root = Path(current_app.config["ORTHOPEDIC_UPLOAD_FOLDER"])
    relative_path = Path(subpath)
    directory = upload_root / relative_path.parent

    response = send_from_directory(
        directory,
        relative_path.name,
        as_attachment=False,
        conditional=True,
    )
    response.headers["Cache-Control"] = "private, max-age=300"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@orthopedics_bp.post("/radiographs/<int:radiograph_id>/analyze")
@orthopedic_staff_required
def analyze_radiograph(radiograph_id):
    radiograph = OrthopedicRadiograph.query.filter_by(
        id=radiograph_id,
        deleted_at=None,
    ).first_or_404()
    upload_root = Path(current_app.config["ORTHOPEDIC_UPLOAD_FOLDER"])
    source_path = upload_root / radiograph.storage_subpath
    source_relative = Path(radiograph.storage_subpath)
    annotated_name = f"{Path(radiograph.stored_filename).stem}_annotated.jpg"
    annotated_relative = source_relative.parent / annotated_name
    annotated_path = upload_root / annotated_relative

    if not source_path.is_file():
        flash("The original radiograph file is missing.", "danger")
        return redirect(
            url_for(
                "orthopedics.case_detail",
                case_id=radiograph.case_id,
            )
        )

    radiograph.ai_status = "processing"
    db.session.commit()

    result = analyze_fracture_image(source_path, annotated_path)

    try:
        radiograph.ai_status = result["status"]
        radiograph.ai_model_name = result.get("model_name")
        radiograph.ai_summary = result.get("summary")
        radiograph.ai_confidence = result.get("highest_confidence")
        radiograph.ai_result_json = result.get("result_json") or json.dumps(
            {"detections": result.get("detections", [])}
        )
        radiograph.annotated_storage_subpath = (
            str(annotated_relative)
            if result.get("annotated_created")
            else None
        )
        _audit(
            "orthopedic_ai_analysis_completed",
            "OrthopedicRadiograph",
            radiograph.id,
        )
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception("Unable to save orthopedic AI result")
        flash("The AI result could not be saved.", "danger")
    else:
        category = "success"
        if result["status"] in {"unavailable", "error"}:
            category = "warning" if result["status"] == "unavailable" else "danger"
        flash(result["summary"], category)

    return redirect(
        url_for(
            "orthopedics.case_detail",
            case_id=radiograph.case_id,
        )
    )


@orthopedics_bp.post("/radiographs/<int:radiograph_id>/review")
@orthopedic_staff_required
def review_radiograph(radiograph_id):
    radiograph = OrthopedicRadiograph.query.filter_by(
        id=radiograph_id,
        deleted_at=None,
    ).first_or_404()
    impression = _clean_text(request.form.get("clinician_impression"))

    if not impression:
        flash("Clinical impression is required.", "danger")
        return redirect(
            url_for(
                "orthopedics.case_detail",
                case_id=radiograph.case_id,
            )
        )

    try:
        radiograph.clinician_impression = impression
        radiograph.reviewed_by_id = current_user.id
        radiograph.reviewed_at = datetime.now(UTC).replace(tzinfo=None)
        _audit(
            "orthopedic_radiograph_reviewed",
            "OrthopedicRadiograph",
            radiograph.id,
        )
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception("Unable to save radiograph review")
        flash("The clinical review could not be saved.", "danger")
    else:
        flash("Clinical review saved successfully.", "success")

    return redirect(
        url_for(
            "orthopedics.case_detail",
            case_id=radiograph.case_id,
        )
    )

"""Native iHIS integration for the 640px Dental YOLO ONNX model."""

from __future__ import annotations

import colorsys
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from flask import current_app

from .client import DentalAIServiceError, analyze_via_service

from .yolo_model_service import (
    YoloModelService,
    YoloModelServiceError,
    YoloPrediction,
)


MODEL_DISPLAY_NAME = "Dental YOLO individual-tooth segmentation 640"
MODEL_SOURCE_COMMIT = "6395fd3"
DEFAULT_MODEL_PATH = "models/dental_tooth_yolo_640.onnx"
DEFAULT_INPUT_SIZE = 640
DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.70
DEFAULT_MAX_DETECTIONS = 64
DEFAULT_OVERLAY_ALPHA = 0.45


class DentalSegmentationError(RuntimeError):
    """Base exception for Dental instance-segmentation failures."""


class DentalModelUnavailable(DentalSegmentationError):
    """Raised when the configured model cannot be found or loaded."""


@dataclass(frozen=True, slots=True)
class ToothInstanceMetadata:
    instance_id: int
    confidence: float
    class_id: int
    bbox_xyxy: tuple[int, int, int, int]
    area_pixels: int


@dataclass(frozen=True, slots=True)
class InstanceArtifacts:
    instance_mask_bgr: np.ndarray
    colored_teeth_bgr: np.ndarray
    instance_contours_bgr: np.ndarray
    instances: tuple[ToothInstanceMetadata, ...]


_service_lock = Lock()
_service: YoloModelService | None = None
_service_configuration: tuple[Any, ...] | None = None


def _project_path(raw_path: str | Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = Path(current_app.root_path).parent / path
    return path.resolve()


def _configuration() -> dict[str, Any]:
    model_path = _project_path(
        current_app.config.get("DENTAL_MODEL_PATH")
        or os.getenv("DENTAL_MODEL_PATH", DEFAULT_MODEL_PATH)
    )
    return {
        "model_path": model_path,
        "input_size": int(
            current_app.config.get("DENTAL_MODEL_INPUT_SIZE")
            or os.getenv("DENTAL_MODEL_INPUT_SIZE", DEFAULT_INPUT_SIZE)
        ),
        "confidence_threshold": float(
            current_app.config.get("DENTAL_CONFIDENCE_THRESHOLD")
            or os.getenv(
                "DENTAL_CONFIDENCE_THRESHOLD",
                DEFAULT_CONFIDENCE_THRESHOLD,
            )
        ),
        "iou_threshold": float(
            current_app.config.get("DENTAL_IOU_THRESHOLD")
            or os.getenv("DENTAL_IOU_THRESHOLD", DEFAULT_IOU_THRESHOLD)
        ),
        "max_detections": int(
            current_app.config.get("DENTAL_MAX_DETECTIONS")
            or os.getenv("DENTAL_MAX_DETECTIONS", DEFAULT_MAX_DETECTIONS)
        ),
        "overlay_alpha": float(
            current_app.config.get("DENTAL_OVERLAY_ALPHA")
            or os.getenv("DENTAL_OVERLAY_ALPHA", DEFAULT_OVERLAY_ALPHA)
        ),
    }


def _get_service(configuration: dict[str, Any]) -> YoloModelService:
    global _service, _service_configuration
    service_key = (
        configuration["model_path"],
        configuration["input_size"],
        configuration["confidence_threshold"],
        configuration["iou_threshold"],
        configuration["max_detections"],
    )
    if _service is not None and _service_configuration == service_key:
        return _service

    with _service_lock:
        if _service is None or _service_configuration != service_key:
            _service = YoloModelService(
                model_path=configuration["model_path"],
                input_size=configuration["input_size"],
                confidence_threshold=configuration["confidence_threshold"],
                iou_threshold=configuration["iou_threshold"],
                max_detections=configuration["max_detections"],
                device="cpu",
            )
            _service_configuration = service_key
    return _service


def dental_model_status() -> dict[str, Any]:
    configuration = _configuration()
    model_path = configuration["model_path"]
    service_url = str(current_app.config.get("DENTAL_AI_SERVICE_URL", "")).strip()
    return {
        "available": bool(service_url) or model_path.is_file(),
        "model_name": MODEL_DISPLAY_NAME,
        "model_file": model_path.name,
        "model_format": "onnx",
        "model_source_commit": MODEL_SOURCE_COMMIT,
        "input_shape": [1, 3, configuration["input_size"], configuration["input_size"]],
        "capability": "individual_tooth_instance_segmentation",
        "provider": "dedicated_service" if service_url else "local_onnx",
    }


def analyze_dental_image(
    image_path: str | Path,
    output_directory: str | Path,
) -> dict[str, Any]:
    service_url = str(current_app.config.get("DENTAL_AI_SERVICE_URL", "")).strip()
    if service_url:
        try:
            return analyze_via_service(
                Path(image_path),
                Path(output_directory),
                service_url=service_url,
                token=str(current_app.config.get("DENTAL_AI_SERVICE_TOKEN", "")),
                timeout_seconds=float(
                    current_app.config.get("DENTAL_AI_SERVICE_TIMEOUT", 180)
                ),
                max_response_bytes=int(
                    current_app.config.get("DENTAL_AI_MAX_RESPONSE_BYTES", 64 * 1024 * 1024)
                ),
            )
        except DentalAIServiceError as exc:
            raise DentalSegmentationError(str(exc)) from exc

    configuration = _configuration()
    model_path = configuration["model_path"]
    if not model_path.is_file():
        raise DentalModelUnavailable(
            f"Dental instance-segmentation model was not found at {model_path}."
        )

    original_bgr = _read_radiograph(Path(image_path))
    try:
        prediction = _get_service(configuration).predict(original_bgr)
    except YoloModelServiceError as exc:
        message = str(exc)
        if "missing" in message.lower() or "load" in message.lower():
            raise DentalModelUnavailable(message) from exc
        raise DentalSegmentationError(message) from exc

    artifacts = _create_artifacts(
        original_bgr,
        prediction,
        overlay_alpha=configuration["overlay_alpha"],
    )
    result_files = _save_artifacts(
        original_bgr,
        artifacts,
        Path(output_directory),
    )
    confidences = prediction.confidences
    height, width = original_bgr.shape[:2]
    model_sha256 = _sha256(model_path)
    instances = [
        {
            "instance_id": item.instance_id,
            "display_label": f"T{item.instance_id:02d}",
            "confidence": round(item.confidence, 6),
            "class_id": item.class_id,
            "bbox_xyxy": list(item.bbox_xyxy),
            "area_pixels": item.area_pixels,
        }
        for item in artifacts.instances
    ]
    result = {
        "status": "ai_analysis_completed",
        "review_status": "needs_review",
        "model_name": MODEL_DISPLAY_NAME,
        "model_file": model_path.name,
        "model_format": "onnx",
        "model_source_commit": MODEL_SOURCE_COMMIT,
        "model_sha256": model_sha256,
        "backend": "onnxruntime-cpu",
        "input_shape": [1, 3, configuration["input_size"], configuration["input_size"]],
        "confidence_threshold": configuration["confidence_threshold"],
        "mask_threshold": 0.5,
        "numbering_system": None,
        "instances": instances,
        "metrics": {
            "tooth_instance_count": prediction.count,
            "mean_detection_confidence": round(
                float(np.mean(confidences)) if confidences.size else 0.0,
                4,
            ),
            "inference_time_ms": round(prediction.inference_time_ms, 2),
            "image_width": int(width),
            "image_height": int(height),
        },
        "result_files": result_files,
        "clinical_disclaimer": (
            "AI-assisted dental image segmentation — clinician review required. "
            "T01, T02, and similar labels are internal instance identifiers, "
            "not FDI or Universal tooth numbers."
        ),
    }
    (Path(output_directory) / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def _read_radiograph(path: Path) -> np.ndarray:
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except Exception as exc:
        raise DentalSegmentationError(
            "The uploaded dental radiograph could not be decoded."
        ) from exc
    if image is None or image.size == 0:
        raise DentalSegmentationError(
            "The uploaded file is not a readable dental radiograph."
        )
    height, width = image.shape[:2]
    if height < 64 or width < 64:
        raise DentalSegmentationError(
            "The dental radiograph is too small. Minimum size is 64 × 64 pixels."
        )
    return image


def _create_artifacts(
    original_bgr: np.ndarray,
    prediction: YoloPrediction,
    overlay_alpha: float,
) -> InstanceArtifacts:
    instance_mask = np.zeros_like(original_bgr, dtype=np.uint8)
    colored_overlay = original_bgr.copy()
    contour_overlay = original_bgr.copy()
    height, width = original_bgr.shape[:2]
    contour_thickness = max(1, int(round(min(height, width) / 500.0)))
    text_scale = max(0.35, min(0.65, min(height, width) / 2200.0))
    used_labels: list[tuple[int, int, int, int]] = []
    metadata: list[ToothInstanceMetadata] = []

    for index in range(prediction.count):
        instance_id = index + 1
        binary_mask = prediction.masks[index] > 0
        color = _instance_color(instance_id)
        instance_mask[binary_mask] = color
        colored_overlay = _blend_color(
            colored_overlay,
            binary_mask,
            color,
            overlay_alpha,
        )
        contours, _ = cv2.findContours(
            binary_mask.astype(np.uint8) * 255,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(
            contour_overlay,
            contours,
            -1,
            color,
            contour_thickness,
            cv2.LINE_AA,
        )
        box = prediction.boxes_xyxy[index]
        x1, y1, x2, y2 = (
            int(np.clip(round(float(box[0])), 0, max(width - 1, 0))),
            int(np.clip(round(float(box[1])), 0, max(height - 1, 0))),
            int(np.clip(round(float(box[2])), 0, max(width - 1, 0))),
            int(np.clip(round(float(box[3])), 0, max(height - 1, 0))),
        )
        confidence = float(prediction.confidences[index])
        _draw_label(
            contour_overlay,
            f"T{instance_id:02d} {confidence:.2f}",
            (x1, y1, x2, y2),
            color,
            text_scale,
            used_labels,
        )
        metadata.append(
            ToothInstanceMetadata(
                instance_id=instance_id,
                confidence=confidence,
                class_id=int(prediction.class_ids[index]),
                bbox_xyxy=(x1, y1, x2, y2),
                area_pixels=int(np.count_nonzero(binary_mask)),
            )
        )
    return InstanceArtifacts(
        instance_mask_bgr=instance_mask,
        colored_teeth_bgr=colored_overlay,
        instance_contours_bgr=contour_overlay,
        instances=tuple(metadata),
    )


def _save_artifacts(
    original_bgr: np.ndarray,
    artifacts: InstanceArtifacts,
    directory: Path,
) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {
        "original": ("original.png", original_bgr),
        "instance_mask": ("instance_mask.png", artifacts.instance_mask_bgr),
        "colored_teeth": ("colored_teeth.png", artifacts.colored_teeth_bgr),
        "instance_contours": (
            "instance_contours.png",
            artifacts.instance_contours_bgr,
        ),
    }
    for _, (filename, image) in outputs.items():
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise DentalSegmentationError(f"Unable to encode {filename}.")
        encoded.tofile(str(directory / filename))
    return {name: filename for name, (filename, _) in outputs.items()}


def _instance_color(instance_id: int) -> tuple[int, int, int]:
    red, green, blue = colorsys.hsv_to_rgb(
        (instance_id * 0.618033988749895) % 1.0,
        0.72,
        1.0,
    )
    return (
        int(round(blue * 255)),
        int(round(green * 255)),
        int(round(red * 255)),
    )


def _blend_color(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float,
) -> np.ndarray:
    if not np.any(mask):
        return image
    output = image.copy()
    blended = (
        output[mask].astype(np.float32) * np.float32(1.0 - alpha)
        + np.asarray(color, dtype=np.float32) * np.float32(alpha)
    )
    output[mask] = np.clip(blended, 0, 255).astype(np.uint8)
    return output


def _draw_label(
    image: np.ndarray,
    label: str,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    font_scale: float,
    used: list[tuple[int, int, int, int]],
) -> None:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness,
    )
    padding = 3
    label_width = text_width + padding * 2
    label_height = text_height + baseline + padding * 2
    center_x = int(round((x1 + x2) / 2.0))
    positions = [
        (x1, y1 - label_height - 2),
        (x1, y1 + 2),
        (center_x - label_width // 2, y1 - label_height - 2),
        (x1, y2 + 2),
        (x2 - label_width, y1 + 2),
    ]
    selected = None
    for candidate_x, candidate_y in positions:
        left = int(np.clip(candidate_x, 0, max(width - label_width, 0)))
        top = int(np.clip(candidate_y, 0, max(height - label_height, 0)))
        rectangle = (left, top, left + label_width, top + label_height)
        if not any(_overlaps(rectangle, existing) for existing in used):
            selected = rectangle
            break
    if selected is None:
        return
    left, top, right, bottom = selected
    cv2.rectangle(image, (left, top), (right, bottom), color, -1)
    text_color = (0, 0, 0) if sum(color) > 390 else (255, 255, 255)
    cv2.putText(
        image,
        label,
        (left + padding, bottom - baseline - padding),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    used.append(selected)


def _overlaps(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> bool:
    return not (
        first[2] <= second[0]
        or second[2] <= first[0]
        or first[3] <= second[1]
        or second[3] <= first[1]
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

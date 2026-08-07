"""Authenticated client for the independently deployed Dental AI service."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import requests


EXPECTED_FILES = {
    "original.png",
    "instance_mask.png",
    "colored_teeth.png",
    "instance_contours.png",
    "results.json",
}


class DentalAIServiceError(RuntimeError):
    """Raised when the remote Dental AI service cannot return a safe result."""


def analyze_via_service(
    image_path: Path,
    output_directory: Path,
    *,
    service_url: str,
    token: str,
    timeout_seconds: float,
    max_response_bytes: int,
) -> dict[str, Any]:
    if not token:
        raise DentalAIServiceError("Dental AI service credentials are not configured.")

    endpoint = f"{service_url.rstrip('/')}/api/v1/predict"
    try:
        with image_path.open("rb") as image_file:
            response = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {token}"},
                files={"file": (image_path.name, image_file, "application/octet-stream")},
                timeout=timeout_seconds,
            )
    except (OSError, requests.RequestException) as exc:
        raise DentalAIServiceError(
            "The Dental AI service is temporarily unavailable. Please try again."
        ) from exc

    if response.status_code != 200:
        raise DentalAIServiceError(
            "The Dental AI service could not process this radiograph."
        )
    if len(response.content) > max_response_bytes:
        raise DentalAIServiceError("The Dental AI service returned an oversized result.")

    try:
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = set(archive.namelist())
            if names != EXPECTED_FILES or any(
                Path(name).name != name for name in names
            ):
                raise DentalAIServiceError("The Dental AI result archive is invalid.")
            output_directory.mkdir(parents=True, exist_ok=True)
            for name in sorted(EXPECTED_FILES):
                (output_directory / name).write_bytes(archive.read(name))
        metadata = json.loads(
            (output_directory / "results.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        raise DentalAIServiceError("The Dental AI result archive is invalid.") from exc

    instances = metadata.get("instances")
    if not isinstance(instances, list):
        raise DentalAIServiceError("The Dental AI result metadata is invalid.")
    confidences = [
        float(item.get("confidence", 0.0))
        for item in instances
        if isinstance(item, dict)
    ]
    result = {
        "status": "ai_analysis_completed",
        "review_status": "needs_review",
        "model_name": "Dental YOLO individual-tooth segmentation 640",
        "model_file": metadata.get("model_file", "dental_tooth_yolo_640.onnx"),
        "model_format": "onnx",
        "model_source_commit": metadata.get("model_source_commit", "6395fd3"),
        "backend": "dedicated-dental-ai-service",
        "input_shape": metadata.get("input_shape", [1, 3, 640, 640]),
        "confidence_threshold": metadata.get("confidence_threshold", 0.25),
        "mask_threshold": metadata.get("mask_threshold", 0.5),
        "numbering_system": None,
        "instances": instances,
        "metrics": {
            "tooth_instance_count": int(metadata.get("tooth_count", len(instances))),
            "mean_detection_confidence": round(
                sum(confidences) / len(confidences) if confidences else 0.0, 4
            ),
            "inference_time_ms": round(float(metadata.get("inference_time_ms", 0.0)), 2),
            "image_width": int(metadata.get("image_width", 0)),
            "image_height": int(metadata.get("image_height", 0)),
        },
        "result_files": {
            "original": "original.png",
            "instance_mask": "instance_mask.png",
            "colored_teeth": "colored_teeth.png",
            "instance_contours": "instance_contours.png",
        },
        "clinical_disclaimer": (
            "AI-assisted dental image segmentation — clinician review required. "
            "T01, T02, and similar labels are internal instance identifiers, "
            "not FDI or Universal tooth numbers."
        ),
    }
    (output_directory / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result

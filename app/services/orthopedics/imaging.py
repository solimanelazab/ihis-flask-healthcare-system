from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Lock
from typing import Any


CLINICAL_WARNING = (
    "AI-generated findings are research decision-support information only. "
    "They must be reviewed alongside the complete radiograph and clinical "
    "findings by a qualified radiologist or orthopedic clinician."
)


class FractureDetector:
    """Memory-conscious YOLO ONNX inference service for radiographs."""

    def __init__(self, model_path: Path, model_name: str) -> None:
        self.model_path = Path(model_path)
        self.model_name = model_name
        self._session: Any | None = None
        self._input_name: str | None = None
        self._input_width = 640
        self._input_height = 640
        self._load_lock = Lock()
        self._predict_lock = Lock()

    def _load_session(self) -> Any:
        if self._session is not None:
            return self._session

        with self._load_lock:
            if self._session is not None:
                return self._session
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Fracture model was not found at {self.model_path}."
                )

            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError(
                    "The onnxruntime package is not installed."
                ) from exc

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
            options.enable_mem_reuse = True
            options.add_session_config_entry(
                "session.intra_op.allow_spinning",
                "0",
            )
            options.add_session_config_entry(
                "session.inter_op.allow_spinning",
                "0",
            )

            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            model_input = self._session.get_inputs()[0]
            self._input_name = model_input.name

            shape = model_input.shape
            if len(shape) == 4:
                if isinstance(shape[2], int) and shape[2] > 0:
                    self._input_height = shape[2]
                if isinstance(shape[3], int) and shape[3] > 0:
                    self._input_width = shape[3]

        return self._session

    @staticmethod
    def _prepare_image(
        image_path: Path,
        input_width: int,
        input_height: int,
    ) -> tuple[Any, Any, float, int, int]:
        import numpy as np
        from PIL import Image, ImageOps, UnidentifiedImageError

        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                "The uploaded file is not a valid readable image."
            ) from exc

        original_width, original_height = image.size
        if original_width < 32 or original_height < 32:
            raise ValueError("The uploaded image is too small for analysis.")

        scale = min(
            input_width / original_width,
            input_height / original_height,
        )
        resized_width = max(1, int(round(original_width * scale)))
        resized_height = max(1, int(round(original_height * scale)))
        resized = image.resize(
            (resized_width, resized_height),
            Image.Resampling.LANCZOS,
        )

        pad_x = (input_width - resized_width) // 2
        pad_y = (input_height - resized_height) // 2
        canvas = Image.new("RGB", (input_width, input_height), (114, 114, 114))
        canvas.paste(resized, (pad_x, pad_y))

        tensor = np.asarray(canvas, dtype=np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        return image, tensor, scale, pad_x, pad_y

    @staticmethod
    def _box_iou(box: Any, boxes: Any) -> Any:
        import numpy as np

        left = np.maximum(box[0], boxes[:, 0])
        top = np.maximum(box[1], boxes[:, 1])
        right = np.minimum(box[2], boxes[:, 2])
        bottom = np.minimum(box[3], boxes[:, 3])
        intersection = np.maximum(0.0, right - left) * np.maximum(
            0.0, bottom - top
        )
        box_area = max(0.0, box[2] - box[0]) * max(
            0.0, box[3] - box[1]
        )
        boxes_area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
            0.0, boxes[:, 3] - boxes[:, 1]
        )
        union = box_area + boxes_area - intersection
        return intersection / np.maximum(union, 1e-7)

    @classmethod
    def _non_max_suppression(
        cls,
        boxes: Any,
        scores: Any,
        iou_threshold: float,
        maximum_detections: int = 100,
    ) -> list[int]:
        import numpy as np

        order = np.argsort(scores)[::-1]
        kept: list[int] = []

        while order.size and len(kept) < maximum_detections:
            current = int(order[0])
            kept.append(current)
            if order.size == 1:
                break

            remaining = order[1:]
            overlaps = cls._box_iou(boxes[current], boxes[remaining])
            order = remaining[overlaps <= iou_threshold]

        return kept

    @classmethod
    def _decode_output(
        cls,
        raw_output: Any,
        scale: float,
        pad_x: int,
        pad_y: int,
        original_width: int,
        original_height: int,
        confidence_threshold: float,
        iou_threshold: float,
    ) -> list[dict[str, Any]]:
        import numpy as np

        predictions = np.asarray(raw_output)
        predictions = np.squeeze(predictions)
        if predictions.ndim != 2:
            raise RuntimeError(
                f"Unexpected ONNX output shape: {predictions.shape}."
            )

        # Standard YOLOv8 ONNX detection output is [4 + classes, anchors].
        if predictions.shape[0] >= 5 and (
            predictions.shape[1] < 5
            or (
                predictions.shape[0] <= 512
                and predictions.shape[0] < predictions.shape[1]
            )
        ):
            predictions = predictions.T
        if predictions.shape[1] < 5:
            raise RuntimeError(
                f"Unexpected ONNX detection width: {predictions.shape}."
            )

        class_scores = predictions[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[
            np.arange(class_scores.shape[0]),
            class_ids,
        ]
        selected = confidences >= confidence_threshold
        if not np.any(selected):
            return []

        xywh = predictions[selected, :4].astype(np.float32)
        confidences = confidences[selected].astype(np.float32)
        class_ids = class_ids[selected].astype(np.int64)

        boxes = np.empty_like(xywh)
        boxes[:, 0] = (xywh[:, 0] - (xywh[:, 2] / 2) - pad_x) / scale
        boxes[:, 1] = (xywh[:, 1] - (xywh[:, 3] / 2) - pad_y) / scale
        boxes[:, 2] = (xywh[:, 0] + (xywh[:, 2] / 2) - pad_x) / scale
        boxes[:, 3] = (xywh[:, 1] + (xywh[:, 3] / 2) - pad_y) / scale
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, original_width - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, original_height - 1)

        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[valid]
        confidences = confidences[valid]
        class_ids = class_ids[valid]
        if boxes.size == 0:
            return []

        kept = cls._non_max_suppression(
            boxes,
            confidences,
            iou_threshold,
        )
        detections: list[dict[str, Any]] = []
        for region_number, index in enumerate(kept, start=1):
            confidence = float(confidences[index])
            box = [round(float(value), 2) for value in boxes[index]]
            detections.append(
                {
                    "region_number": region_number,
                    "class_id": int(class_ids[index]),
                    "class_name": "Suspected fracture",
                    "confidence": round(confidence, 4),
                    "confidence_percent": round(confidence * 100, 2),
                    "bbox_xyxy": box,
                }
            )
        return detections

    @staticmethod
    def _risk_level(confidence: float, suspected: bool) -> dict[str, str]:
        if not suspected:
            return {
                "label": "No alert generated",
                "severity": "clear",
                "recommendation": (
                    "No bounding box exceeded the selected threshold. Review "
                    "the complete radiograph and clinical findings because a "
                    "negative AI result does not exclude a fracture."
                ),
            }
        if confidence >= 0.75:
            return {
                "label": "High AI suspicion",
                "severity": "high",
                "recommendation": (
                    "Prompt orthopedic or radiology review is recommended. "
                    "Correlate with the complete study and examination findings."
                ),
            }
        if confidence >= 0.50:
            return {
                "label": "Moderate AI suspicion",
                "severity": "moderate",
                "recommendation": (
                    "Focused clinical review is recommended. Confirm highlighted "
                    "regions on the original image."
                ),
            }
        return {
            "label": "Low AI suspicion",
            "severity": "low",
            "recommendation": (
                "The model generated a low-confidence alert. Treat it as a review "
                "prompt, not as confirmation of fracture."
            ),
        }

    @staticmethod
    def _draw_annotations(
        image: Any,
        annotated_path: Path,
        detections: list[dict[str, Any]],
    ) -> None:
        from PIL import ImageDraw, ImageFont

        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        image_width, image_height = image.size
        line_width = max(3, min(7, round(min(image.size) / 250)))
        occupied_labels: list[tuple[int, int, int, int]] = []

        for detection in detections:
            x1, y1, x2, y2 = [
                int(round(value)) for value in detection["bbox_xyxy"]
            ]
            confidence = float(detection["confidence"])
            if confidence >= 0.75:
                color = (220, 38, 38)
            elif confidence >= 0.50:
                color = (234, 88, 12)
            else:
                color = (202, 138, 4)

            label = (
                f"Region {detection['region_number']} | "
                f"{detection['confidence_percent']:.0f}%"
            )
            text_box = draw.textbbox((0, 0), label, font=font, stroke_width=0)
            label_width = text_box[2] - text_box[0] + 16
            label_height = text_box[3] - text_box[1] + 12
            candidates = [
                (x1, y1 - label_height - 5),
                (x1, y2 + 5),
                (x2 + 5, y1),
            ]
            candidates.extend(
                (5, 5 + row * (label_height + 5))
                for row in range(len(detections) + 1)
            )

            selected_label = None
            for left, top in candidates:
                left = max(0, min(image_width - label_width, left))
                top = max(0, min(image_height - label_height, top))
                rectangle = (
                    left,
                    top,
                    left + label_width,
                    top + label_height,
                )
                overlaps = any(
                    rectangle[0] < used[2]
                    and rectangle[2] > used[0]
                    and rectangle[1] < used[3]
                    and rectangle[3] > used[1]
                    for used in occupied_labels
                )
                if not overlaps:
                    selected_label = rectangle
                    break

            if selected_label is None:
                selected_label = (0, 0, label_width, label_height)
            occupied_labels.append(selected_label)

            for offset in range(line_width):
                draw.rectangle(
                    (x1 - offset, y1 - offset, x2 + offset, y2 + offset),
                    outline=color,
                )
            draw.rounded_rectangle(selected_label, radius=5, fill=color)
            draw.text(
                (selected_label[0] + 8, selected_label[1] + 6),
                label,
                fill=(255, 255, 255),
                font=font,
            )

        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(annotated_path, format="JPEG", quality=92, optimize=True)

    def predict(
        self,
        image_path: Path,
        annotated_path: Path,
        confidence_threshold: float,
        iou_threshold: float,
    ) -> dict[str, Any]:
        session = self._load_session()
        image, tensor, scale, pad_x, pad_y = self._prepare_image(
            Path(image_path),
            self._input_width,
            self._input_height,
        )

        started = time.perf_counter()
        with self._predict_lock:
            outputs = session.run(None, {self._input_name: tensor})
        inference_seconds = time.perf_counter() - started
        if not outputs:
            raise RuntimeError("The ONNX model returned no output.")

        detections = self._decode_output(
            outputs[0],
            scale,
            pad_x,
            pad_y,
            image.width,
            image.height,
            confidence_threshold,
            iou_threshold,
        )
        self._draw_annotations(image, Path(annotated_path), detections)

        highest_confidence = (
            max(item["confidence"] for item in detections)
            if detections
            else 0.0
        )
        suspected = bool(detections)
        risk = self._risk_level(highest_confidence, suspected)
        return {
            "status": "completed" if suspected else "no_detection",
            "model_name": self.model_name,
            "fracture_suspected": suspected,
            "highest_confidence": round(highest_confidence, 4),
            "detection_count": len(detections),
            "detections": detections,
            "risk_level": risk["label"],
            "risk_severity": risk["severity"],
            "recommendation": risk["recommendation"],
            "summary": (
                f"The AI highlighted {len(detections)} suspected fracture "
                f"region{'s' if len(detections) != 1 else ''}. Highest "
                f"confidence: {highest_confidence * 100:.1f}%. "
                f"{risk['label']}. Clinician review is required."
                if suspected
                else "No fracture region exceeded the configured confidence "
                "threshold. A negative AI result does not exclude a fracture; "
                "clinician review is required."
            ),
            "image_dimensions": {
                "width": image.width,
                "height": image.height,
            },
            "model_input_dimensions": {
                "width": self._input_width,
                "height": self._input_height,
            },
            "inference_seconds": round(inference_seconds, 3),
            "confidence_threshold": confidence_threshold,
            "iou_threshold": iou_threshold,
            "clinical_warning": CLINICAL_WARNING,
            "annotated_created": Path(annotated_path).is_file(),
        }


_detectors: dict[tuple[str, str], FractureDetector] = {}
_detectors_lock = Lock()


def _get_detector(model_path: Path, model_name: str) -> FractureDetector:
    key = (str(model_path.resolve()), model_name)
    detector = _detectors.get(key)
    if detector is not None:
        return detector

    with _detectors_lock:
        detector = _detectors.get(key)
        if detector is None:
            detector = FractureDetector(model_path, model_name)
            _detectors[key] = detector
    return detector


def _failure_result(status: str, summary: str) -> dict[str, Any]:
    return {
        "status": status,
        "model_name": None,
        "summary": summary,
        "highest_confidence": None,
        "detections": [],
        "annotated_created": False,
        "result_json": json.dumps(
            {
                "status": status,
                "summary": summary,
                "clinical_warning": CLINICAL_WARNING,
            }
        ),
    }


def analyze_fracture_image(
    image_path: str | Path,
    annotated_path: str | Path,
) -> dict[str, Any]:
    """Run fracture inference and return the schema expected by the route."""
    from flask import current_app

    project_root = Path(current_app.root_path).parent
    configured_model_path = current_app.config.get("ORTHOPEDIC_MODEL_PATH")
    model_candidates: list[Path] = []
    if configured_model_path:
        configured_path = Path(configured_model_path)
        if configured_path.suffix.lower() == ".onnx":
            model_candidates.append(configured_path)
        else:
            model_candidates.append(configured_path.with_suffix(".onnx"))
    model_candidates.extend(
        [
            project_root / "model" / "best.onnx",
            Path(current_app.root_path)
            / "ai_models"
            / "fracture"
            / "best.onnx",
        ]
    )
    model_path = next(
        (candidate for candidate in model_candidates if candidate.is_file()),
        model_candidates[0],
    )
    model_name = current_app.config.get(
        "ORTHOPEDIC_MODEL_NAME",
        "fracture-mixed-yolov8s-v3-onnx",
    )
    confidence_threshold = float(
        current_app.config.get("ORTHOPEDIC_AI_CONFIDENCE", 0.25)
    )
    iou_threshold = float(
        current_app.config.get("ORTHOPEDIC_AI_IOU", 0.50)
    )

    if not 0.0 < confidence_threshold <= 1.0:
        return _failure_result(
            "error",
            "Fracture AI confidence threshold must be greater than 0 and at most 1.",
        )
    if not 0.0 < iou_threshold <= 1.0:
        return _failure_result(
            "error",
            "Fracture AI IoU threshold must be greater than 0 and at most 1.",
        )

    try:
        detector = _get_detector(model_path, model_name)
        result = detector.predict(
            Path(image_path),
            Path(annotated_path),
            confidence_threshold,
            iou_threshold,
        )
    except FileNotFoundError:
        current_app.logger.exception("Fracture ONNX model is unavailable")
        return _failure_result(
            "unavailable",
            "The fracture AI model is not installed. The original radiograph "
            "remains available for clinical review.",
        )
    except RuntimeError as exc:
        current_app.logger.exception("Fracture AI runtime is unavailable")
        if "onnxruntime" in str(exc).lower():
            return _failure_result(
                "unavailable",
                "The fracture AI runtime is not installed. Install the integration "
                "dependencies and try again.",
            )
        return _failure_result(
            "error",
            "The fracture AI analysis could not be completed. The original "
            "radiograph remains available for clinical review.",
        )
    except (OSError, ValueError):
        current_app.logger.exception("Fracture radiograph could not be analyzed")
        return _failure_result(
            "error",
            "The uploaded radiograph could not be analyzed. Confirm that it is a "
            "valid JPG, JPEG, or PNG image.",
        )
    except Exception:
        current_app.logger.exception("Unexpected fracture AI analysis failure")
        return _failure_result(
            "error",
            "An unexpected fracture AI error occurred. The original radiograph "
            "remains available for clinical review.",
        )

    result["result_json"] = json.dumps(result)
    return result

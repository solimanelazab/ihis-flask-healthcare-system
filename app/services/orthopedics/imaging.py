import json
from pathlib import Path
from threading import Lock

from flask import current_app


_MODEL_CACHE = {}
_MODEL_LOCK = Lock()


def _get_model(model_path):
    cache_key = str(model_path.resolve())

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        from ultralytics import YOLO

        model = YOLO(str(model_path))
        _MODEL_CACHE[cache_key] = model
        return model


def analyze_fracture_image(image_path, annotated_path):
    """
    Run optional YOLO fracture detection.

    The function fails safely when the model file or Ultralytics package is
    unavailable. AI output is advisory and must be reviewed by a clinician.
    """

    image_path = Path(image_path)
    annotated_path = Path(annotated_path)
    model_path = Path(current_app.config["ORTHOPEDIC_MODEL_PATH"])
    confidence_threshold = float(
        current_app.config.get("ORTHOPEDIC_AI_CONFIDENCE", 0.25)
    )

    if not model_path.is_file():
        return {
            "status": "unavailable",
            "model_name": None,
            "summary": (
                "AI model is not installed. Add best.pt to the configured "
                "ORTHOPEDIC_MODEL_PATH before running fracture detection."
            ),
            "highest_confidence": None,
            "detections": [],
            "annotated_created": False,
        }

    try:
        model = _get_model(model_path)
    except ImportError:
        return {
            "status": "unavailable",
            "model_name": model_path.name,
            "summary": (
                "The Ultralytics package is not installed. Install it before "
                "running the orthopedic AI model."
            ),
            "highest_confidence": None,
            "detections": [],
            "annotated_created": False,
        }
    except Exception as exc:
        current_app.logger.exception("Unable to load orthopedic AI model")
        return {
            "status": "error",
            "model_name": model_path.name,
            "summary": f"The AI model could not be loaded: {exc}",
            "highest_confidence": None,
            "detections": [],
            "annotated_created": False,
        }

    try:
        results = model.predict(
            source=str(image_path),
            conf=confidence_threshold,
            save=False,
            verbose=False,
        )
        result = results[0]
        detections = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = [
                    round(float(value), 2)
                    for value in box.xyxy[0].tolist()
                ]
                class_name = result.names.get(class_id, str(class_id))

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(confidence, 6),
                        "box": {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                        },
                    }
                )

        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        annotated_image = result.plot()

        try:
            import cv2

            annotated_created = bool(
                cv2.imwrite(str(annotated_path), annotated_image)
            )
        except Exception:
            current_app.logger.exception(
                "Unable to save orthopedic AI annotation"
            )
            annotated_created = False

        highest_confidence = max(
            (item["confidence"] for item in detections),
            default=None,
        )

        if detections:
            summary = (
                f"AI detected {len(detections)} suspected fracture region(s). "
                "Clinical and radiological confirmation is required."
            )
            status = "completed"
        else:
            summary = (
                "AI did not detect a fracture above the configured confidence "
                "threshold. A negative AI result does not exclude fracture."
            )
            status = "no_detection"

        return {
            "status": status,
            "model_name": model_path.name,
            "summary": summary,
            "highest_confidence": highest_confidence,
            "detections": detections,
            "annotated_created": annotated_created,
            "result_json": json.dumps(
                {
                    "confidence_threshold": confidence_threshold,
                    "detections": detections,
                }
            ),
        }
    except Exception as exc:
        current_app.logger.exception("Orthopedic AI inference failed")
        return {
            "status": "error",
            "model_name": model_path.name,
            "summary": f"AI analysis failed: {exc}",
            "highest_confidence": None,
            "detections": [],
            "annotated_created": False,
        }

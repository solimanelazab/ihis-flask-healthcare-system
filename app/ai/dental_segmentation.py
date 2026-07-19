"""Real dental radiograph segmentation for the iHIS Dental module.

The service supports the current Keras U-Net model and an optional ONNX export.
Heavy inference libraries are imported only when the dental model is used so
the orthopedic ONNX model can continue to run without eagerly loading
TensorFlow at application startup.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import current_app


MODEL_HEIGHT = 128
MODEL_WIDTH = 128
MODEL_CHANNELS = 3
DEFAULT_THRESHOLD = 0.58


class DentalSegmentationError(RuntimeError):
    """Base exception for a dental segmentation failure."""


class DentalModelUnavailable(DentalSegmentationError):
    """Raised when the configured model cannot be found or loaded."""


class _DentalModelService:
    """Load one model lazily and serialize predictions safely."""

    def __init__(self) -> None:
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self._model: Any | None = None
        self._model_path: Path | None = None
        self._backend: str | None = None
        self._onnx_input_name: str | None = None
        self._onnx_channels_first = False

    @property
    def backend(self) -> str:
        return self._backend or "unknown"

    def _load(self, model_path: Path) -> None:
        resolved_path = model_path.resolve()

        if self._model is not None and self._model_path == resolved_path:
            return

        with self._load_lock:
            if self._model is not None and self._model_path == resolved_path:
                return

            if not resolved_path.is_file():
                raise DentalModelUnavailable(
                    f"Dental segmentation model was not found at {resolved_path}."
                )

            try:
                if resolved_path.suffix.lower() == ".onnx":
                    self._load_onnx(resolved_path)
                elif resolved_path.suffix.lower() in {".keras", ".h5", ".hdf5"}:
                    self._load_keras(resolved_path)
                else:
                    raise DentalModelUnavailable(
                        "Unsupported dental model format. Use .keras, .h5, or .onnx."
                    )
            except DentalModelUnavailable:
                raise
            except Exception as exc:
                raise DentalModelUnavailable(
                    f"The dental segmentation model could not be loaded: {exc}"
                ) from exc

            self._model_path = resolved_path

    def _load_keras(self, model_path: Path) -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

        from tensorflow.keras.models import load_model

        model = load_model(model_path, compile=False)
        input_shape = getattr(model, "input_shape", None)

        if isinstance(input_shape, list):
            input_shape = input_shape[0]

        if input_shape and len(input_shape) == 4:
            expected = tuple(input_shape[1:])
            accepted = (MODEL_HEIGHT, MODEL_WIDTH, MODEL_CHANNELS)
            if all(value is not None for value in expected) and expected != accepted:
                raise DentalModelUnavailable(
                    f"Model input shape is {expected}; expected {accepted}."
                )

        self._model = model
        self._backend = "keras"
        self._onnx_input_name = None
        self._onnx_channels_first = False

    def _load_onnx(self, model_path: Path) -> None:
        import onnxruntime as ort

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        input_metadata = session.get_inputs()[0]
        input_shape = input_metadata.shape

        channels_first = (
            len(input_shape) == 4
            and input_shape[1] in {1, 3}
            and input_shape[-1] not in {1, 3}
        )

        self._model = session
        self._backend = "onnx"
        self._onnx_input_name = input_metadata.name
        self._onnx_channels_first = channels_first

    def predict(self, batch: np.ndarray, model_path: Path) -> np.ndarray:
        self._load(model_path)

        with self._predict_lock:
            try:
                if self._backend == "onnx":
                    onnx_batch = batch
                    if self._onnx_channels_first:
                        onnx_batch = np.transpose(batch, (0, 3, 1, 2))

                    outputs = self._model.run(
                        None,
                        {self._onnx_input_name: onnx_batch.astype(np.float32)},
                    )
                    prediction = outputs[0]
                else:
                    prediction = self._model.predict(batch, verbose=0)
            except Exception as exc:
                raise DentalSegmentationError(
                    f"Dental model prediction failed: {exc}"
                ) from exc

        if isinstance(prediction, (list, tuple)):
            prediction = prediction[0]

        return np.asarray(prediction, dtype=np.float32)


_MODEL_SERVICE = _DentalModelService()


def _configured_model_path() -> Path:
    configured = current_app.config.get("DENTAL_MODEL_PATH") or os.getenv(
        "DENTAL_MODEL_PATH",
        "models/tooth_segmentation_small.keras",
    )
    path = Path(configured).expanduser()

    if not path.is_absolute():
        project_root = Path(current_app.root_path).parent
        path = project_root / path

    return path


def _configured_threshold() -> float:
    raw_value = current_app.config.get("DENTAL_SEGMENTATION_THRESHOLD")
    if raw_value is None:
        raw_value = os.getenv("DENTAL_SEGMENTATION_THRESHOLD", str(DEFAULT_THRESHOLD))

    try:
        threshold = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise DentalSegmentationError(
            "DENTAL_SEGMENTATION_THRESHOLD must be a number."
        ) from exc

    if not 0.0 < threshold < 1.0:
        raise DentalSegmentationError(
            "DENTAL_SEGMENTATION_THRESHOLD must be between 0 and 1."
        )

    return threshold


def _brightness_gate_enabled() -> bool:
    raw_value = current_app.config.get("DENTAL_ENABLE_BRIGHTNESS_GATE")
    if raw_value is None:
        raw_value = os.getenv("DENTAL_ENABLE_BRIGHTNESS_GATE", "1")
    return str(raw_value).strip().lower() not in {"0", "false", "no", "off"}


def dental_model_status() -> dict[str, Any]:
    """Return model configuration without loading the heavy runtime."""

    model_path = _configured_model_path()
    return {
        "available": model_path.is_file(),
        "model_name": model_path.name,
        "model_format": model_path.suffix.lower().lstrip(".") or "unknown",
    }


def _read_radiograph(image_path: Path) -> np.ndarray:
    try:
        encoded = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except Exception as exc:
        raise DentalSegmentationError(
            "The uploaded dental radiograph could not be decoded."
        ) from exc

    if image is None or image.size == 0:
        raise DentalSegmentationError(
            "The uploaded file is not a readable PNG or JPEG image."
        )

    height, width = image.shape[:2]
    if height < 64 or width < 64:
        raise DentalSegmentationError(
            "The dental radiograph is too small. Minimum size is 64 x 64 pixels."
        )

    return image


def _prepare_model_input(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(gray)
    enhanced_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
    resized = cv2.resize(
        enhanced_rgb,
        (MODEL_WIDTH, MODEL_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    batch = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
    return batch, enhanced_gray


def _probability_map(prediction: np.ndarray) -> np.ndarray:
    probability = np.squeeze(prediction)

    if probability.ndim == 3:
        if probability.shape[-1] == 1:
            probability = probability[..., 0]
        elif probability.shape[0] == 1:
            probability = probability[0]
        else:
            raise DentalSegmentationError(
                f"Unexpected dental model output shape: {prediction.shape}."
            )

    if probability.ndim != 2:
        raise DentalSegmentationError(
            f"Unexpected dental model output shape: {prediction.shape}."
        )

    probability = np.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0)

    if probability.min() < 0.0 or probability.max() > 1.0:
        clipped = np.clip(probability, -30.0, 30.0)
        probability = 1.0 / (1.0 + np.exp(-clipped))

    return np.clip(probability.astype(np.float32), 0.0, 1.0)


def _remove_small_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    binary = (mask > 0).astype(np.uint8)
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    minimum_area = max(40, int(binary.shape[0] * binary.shape[1] * 0.0008))
    cleaned = np.zeros_like(binary)
    component_count = 0

    for label_index in range(1, count):
        area = int(statistics[label_index, cv2.CC_STAT_AREA])
        if area >= minimum_area:
            cleaned[labels == label_index] = 1
            component_count += 1

    return cleaned, component_count


def _postprocess(
    probability: np.ndarray,
    enhanced_gray: np.ndarray,
    output_size: tuple[int, int],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], int]:
    width, height = output_size
    full_probability = cv2.resize(
        probability,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    full_probability = cv2.GaussianBlur(full_probability, (5, 5), 0)
    mask = (full_probability >= threshold).astype(np.uint8)

    if _brightness_gate_enabled():
        candidate_threshold = max(18.0, float(np.percentile(enhanced_gray, 28.0)))
        candidate = (enhanced_gray >= candidate_threshold).astype(np.uint8)
        candidate = cv2.dilate(
            candidate,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            iterations=1,
        )
        mask = cv2.bitwise_and(mask, candidate)

    opening_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closing_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, opening_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, closing_kernel)
    mask, component_count = _remove_small_components(mask)

    contours, _ = cv2.findContours(
        (mask * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    smoothed_contours = []
    for contour in contours:
        epsilon = 0.0025 * cv2.arcLength(contour, True)
        smoothed_contours.append(cv2.approxPolyDP(contour, epsilon, True))

    return full_probability, mask, smoothed_contours, component_count


def _write_png(destination: Path, image: np.ndarray) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise DentalSegmentationError(
            f"Unable to encode segmentation output {destination.name}."
        )

    try:
        encoded.tofile(str(destination))
    except OSError as exc:
        raise DentalSegmentationError(
            f"Unable to save segmentation output {destination.name}."
        ) from exc


def _save_visualizations(
    image_bgr: np.ndarray,
    probability: np.ndarray,
    mask: np.ndarray,
    contours: list[np.ndarray],
    output_directory: Path,
) -> dict[str, str]:
    output_directory.mkdir(parents=True, exist_ok=True)
    mask_bool = mask.astype(bool)
    mask_image = (mask * 255).astype(np.uint8)

    overlay = image_bgr.copy()
    if np.any(mask_bool):
        green = np.zeros_like(image_bgr)
        green[:, :] = (45, 210, 95)
        blended = cv2.addWeighted(image_bgr, 0.62, green, 0.38, 0.0)
        overlay[mask_bool] = blended[mask_bool]

    contour_overlay = image_bgr.copy()
    cv2.drawContours(
        contour_overlay,
        contours,
        contourIdx=-1,
        color=(0, 215, 255),
        thickness=max(2, int(round(min(image_bgr.shape[:2]) / 450))),
        lineType=cv2.LINE_AA,
    )

    heatmap = cv2.applyColorMap(
        np.clip(probability * 255.0, 0, 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    heatmap_overlay = cv2.addWeighted(image_bgr, 0.55, heatmap, 0.45, 0.0)

    filenames = {
        "original": "original.png",
        "mask": "mask.png",
        "overlay": "overlay.png",
        "contour_overlay": "contour_overlay.png",
        "heatmap": "heatmap.png",
    }

    _write_png(output_directory / filenames["original"], image_bgr)
    _write_png(output_directory / filenames["mask"], mask_image)
    _write_png(output_directory / filenames["overlay"], overlay)
    _write_png(output_directory / filenames["contour_overlay"], contour_overlay)
    _write_png(output_directory / filenames["heatmap"], heatmap_overlay)

    return filenames


def run_real_tooth_segmentation(
    image_path: str | Path,
    output_directory: str | Path,
) -> dict[str, Any]:
    """Run the configured dental model and save five visualization outputs."""

    source_path = Path(image_path)
    destination = Path(output_directory)
    model_path = _configured_model_path()
    threshold = _configured_threshold()
    image_bgr = _read_radiograph(source_path)
    batch, enhanced_gray = _prepare_model_input(image_bgr)
    prediction = _MODEL_SERVICE.predict(batch, model_path)
    probability = _probability_map(prediction)
    height, width = image_bgr.shape[:2]
    full_probability, mask, contours, component_count = _postprocess(
        probability,
        enhanced_gray,
        (width, height),
        threshold,
    )
    filenames = _save_visualizations(
        image_bgr,
        full_probability,
        mask,
        contours,
        destination,
    )

    selected_probabilities = full_probability[mask.astype(bool)]
    mean_confidence = (
        float(np.mean(selected_probabilities)) if selected_probabilities.size else 0.0
    )
    coverage_percent = float(np.mean(mask) * 100.0)

    return {
        "status": "completed",
        "model_name": model_path.name,
        "backend": _MODEL_SERVICE.backend,
        "threshold": round(threshold, 3),
        "input_shape": [1, MODEL_HEIGHT, MODEL_WIDTH, MODEL_CHANNELS],
        "metrics": {
            "segmented_area_percent": round(coverage_percent, 2),
            "mean_mask_probability": round(mean_confidence, 4),
            "connected_regions": int(component_count),
            "image_width": int(width),
            "image_height": int(height),
        },
        "result_files": filenames,
        "clinical_disclaimer": (
            "Research decision-support output only. A qualified dentist must "
            "review the original radiograph and segmentation before clinical use."
        ),
    }


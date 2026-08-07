"""Thread-safe ONNX Runtime tooth instance-segmentation service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


class YoloModelServiceError(RuntimeError):
    """Raised when the ONNX segmentation model cannot load or execute."""


@dataclass(frozen=True, slots=True)
class YoloPrediction:
    """Structured result from one tooth instance-segmentation request.

    Attributes:
        masks: Full-resolution binary masks with shape
            ``(instance_count, height, width)`` and values 0 or 255.
        boxes_xyxy: Full-resolution boxes with shape
            ``(instance_count, 4)``.
        confidences: Detection confidence values.
        class_ids: Predicted class IDs.
        inference_time_ms: ONNX Runtime inference time.
        device: Execution device. This service uses CPU.
    """

    masks: NDArray[np.uint8]
    boxes_xyxy: NDArray[np.float32]
    confidences: NDArray[np.float32]
    class_ids: NDArray[np.int32]
    inference_time_ms: float
    device: str

    @property
    def count(self) -> int:
        """Return the number of retained tooth instances."""

        return int(self.masks.shape[0])


@dataclass(frozen=True, slots=True)
class _LetterboxTransform:
    """Information required to reverse image letterboxing."""

    original_height: int
    original_width: int
    resized_height: int
    resized_width: int
    padding_top: int
    padding_left: int
    scale: float


class YoloModelService:
    """Load and execute one ONNX segmentation session per process."""

    def __init__(
        self,
        model_path: Path,
        input_size: int = 1024,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.70,
        max_detections: int = 64,
        device: str | int = "cpu",
    ) -> None:
        """Initialize the CPU-only ONNX tooth segmentation service.

        The ``iou_threshold`` argument is retained for compatibility with
        the previous service. The exported YOLO26 one-to-one head already
        produces end-to-end predictions and does not require external NMS.
        """

        self.model_path = Path(model_path)
        self.input_size = self._validate_input_size(input_size)

        self.confidence_threshold = self._validate_probability(
            confidence_threshold,
            name="confidence threshold",
        )

        self.iou_threshold = self._validate_probability(
            iou_threshold,
            name="IoU threshold",
        )

        if int(max_detections) < 1:
            raise ValueError(
                "Maximum detections must be at least one."
            )

        self.max_detections = int(max_detections)

        requested_device = str(device).strip().lower()

        if requested_device not in {
            "",
            "auto",
            "cpu",
        }:
            raise ValueError(
                "The ONNX deployment service supports CPU inference only."
            )

        self.requested_device = "cpu"

        self._session: Any | None = None
        self._input_name: str | None = None

        self._load_lock = Lock()
        self._inference_lock = Lock()

    @property
    def is_loaded(self) -> bool:
        """Return whether the ONNX Runtime session has loaded."""

        return self._session is not None

    @property
    def active_device(self) -> str:
        """Return the active ONNX Runtime execution device."""

        return "cpu"

    def load(self) -> str:
        """Load and validate the ONNX model without inference."""

        self._get_or_load_session()
        return self.active_device

    def predict(
        self,
        original_bgr: NDArray[np.uint8],
    ) -> YoloPrediction:
        """Run full-resolution individual-tooth segmentation."""

        self._validate_input_image(
            original_bgr
        )

        session = self._get_or_load_session()

        (
            input_tensor,
            transform,
        ) = self._prepare_input(
            original_bgr
        )

        if self._input_name is None:
            raise YoloModelServiceError(
                "The ONNX model input is not configured."
            )

        try:
            with self._inference_lock:
                start_time = perf_counter()

                outputs = session.run(
                    None,
                    {
                        self._input_name: input_tensor,
                    },
                )

                inference_time_ms = (
                    perf_counter() - start_time
                ) * 1000.0

        except Exception as error:
            raise YoloModelServiceError(
                "The ONNX tooth model could not complete the prediction."
            ) from error

        return self._parse_outputs(
            outputs=outputs,
            transform=transform,
            inference_time_ms=inference_time_ms,
        )

    def _prepare_input(
        self,
        original_bgr: NDArray[np.uint8],
    ) -> tuple[
        NDArray[np.float32],
        _LetterboxTransform,
    ]:
        """Letterbox, normalize and convert BGR to NCHW RGB."""

        original_height, original_width = (
            original_bgr.shape[:2]
        )

        scale = min(
            self.input_size / original_width,
            self.input_size / original_height,
        )

        resized_width = max(
            1,
            int(round(original_width * scale)),
        )

        resized_height = max(
            1,
            int(round(original_height * scale)),
        )

        try:
            resized_bgr = cv2.resize(
                original_bgr,
                (
                    resized_width,
                    resized_height,
                ),
                interpolation=cv2.INTER_LINEAR,
            )
        except cv2.error as error:
            raise YoloModelServiceError(
                "The radiograph could not be prepared for ONNX inference."
            ) from error

        horizontal_padding = (
            self.input_size - resized_width
        )

        vertical_padding = (
            self.input_size - resized_height
        )

        padding_left = int(
            round(
                horizontal_padding / 2.0 - 0.1
            )
        )

        padding_right = int(
            round(
                horizontal_padding / 2.0 + 0.1
            )
        )

        padding_top = int(
            round(
                vertical_padding / 2.0 - 0.1
            )
        )

        padding_bottom = int(
            round(
                vertical_padding / 2.0 + 0.1
            )
        )

        letterboxed_bgr = cv2.copyMakeBorder(
            resized_bgr,
            padding_top,
            padding_bottom,
            padding_left,
            padding_right,
            cv2.BORDER_CONSTANT,
            value=(
                114,
                114,
                114,
            ),
        )

        if letterboxed_bgr.shape[:2] != (
            self.input_size,
            self.input_size,
        ):
            letterboxed_bgr = cv2.resize(
                letterboxed_bgr,
                (
                    self.input_size,
                    self.input_size,
                ),
                interpolation=cv2.INTER_LINEAR,
            )

        rgb_image = cv2.cvtColor(
            letterboxed_bgr,
            cv2.COLOR_BGR2RGB,
        )

        chw_image = np.transpose(
            rgb_image,
            (
                2,
                0,
                1,
            ),
        )

        input_tensor = (
            chw_image.astype(np.float32)
            / np.float32(255.0)
        )

        input_tensor = np.expand_dims(
            input_tensor,
            axis=0,
        )

        input_tensor = np.ascontiguousarray(
            input_tensor,
            dtype=np.float32,
        )

        transform = _LetterboxTransform(
            original_height=original_height,
            original_width=original_width,
            resized_height=resized_height,
            resized_width=resized_width,
            padding_top=padding_top,
            padding_left=padding_left,
            scale=float(scale),
        )

        return input_tensor, transform

    def _parse_outputs(
        self,
        outputs: list[NDArray[np.float32]],
        transform: _LetterboxTransform,
        inference_time_ms: float,
    ) -> YoloPrediction:
        """Convert YOLO26 ONNX outputs into full-resolution masks."""

        (
            detections,
            prototypes,
        ) = self._identify_outputs(
            outputs
        )

        mask_dimension = int(
            prototypes.shape[0]
        )

        expected_detection_width = (
            6 + mask_dimension
        )

        if detections.shape[1] != expected_detection_width:
            raise YoloModelServiceError(
                "The ONNX detection output has an unexpected shape. "
                f"Expected {expected_detection_width} values per prediction, "
                f"received {detections.shape[1]}."
            )

        finite_rows = np.all(
            np.isfinite(detections),
            axis=1,
        )

        detections = detections[
            finite_rows
        ]

        if detections.size == 0:
            return self._empty_prediction(
                transform=transform,
                inference_time_ms=inference_time_ms,
            )

        boxes_input = detections[
            :,
            0:4,
        ].astype(np.float32)

        confidences = detections[
            :,
            4,
        ].astype(np.float32)

        class_values = detections[
            :,
            5,
        ].astype(np.float32)

        mask_coefficients = detections[
            :,
            6:6 + mask_dimension,
        ].astype(np.float32)

        # Support a normalized-box export if encountered.
        if (
            boxes_input.size > 0
            and float(
                np.max(
                    np.abs(boxes_input)
                )
            ) <= 2.0
        ):
            boxes_input *= np.float32(
                self.input_size
            )

        valid_rows = (
            (confidences >= self.confidence_threshold)
            & (confidences <= 1.0001)
            & (boxes_input[:, 2] > boxes_input[:, 0])
            & (boxes_input[:, 3] > boxes_input[:, 1])
        )

        boxes_input = boxes_input[
            valid_rows
        ]

        confidences = confidences[
            valid_rows
        ]

        class_values = class_values[
            valid_rows
        ]

        mask_coefficients = mask_coefficients[
            valid_rows
        ]

        if confidences.size == 0:
            return self._empty_prediction(
                transform=transform,
                inference_time_ms=inference_time_ms,
            )

        confidence_order = np.argsort(
            -confidences
        )

        confidence_order = confidence_order[
            :self.max_detections
        ]

        boxes_input = boxes_input[
            confidence_order
        ]

        confidences = confidences[
            confidence_order
        ]

        class_values = class_values[
            confidence_order
        ]

        mask_coefficients = mask_coefficients[
            confidence_order
        ]

        masks: list[
            NDArray[np.uint8]
        ] = []

        boxes_original: list[
            NDArray[np.float32]
        ] = []

        retained_confidences: list[
            float
        ] = []

        retained_class_ids: list[
            int
        ] = []

        prototype_height = int(
            prototypes.shape[1]
        )

        prototype_width = int(
            prototypes.shape[2]
        )

        flattened_prototypes = prototypes.reshape(
            mask_dimension,
            -1,
        ).astype(np.float32)

        mask_logits = (
            mask_coefficients
            @ flattened_prototypes
        )

        mask_logits = np.clip(
            mask_logits,
            -30.0,
            30.0,
        )

        mask_probabilities = (
            np.float32(1.0)
            / (
                np.float32(1.0)
                + np.exp(
                    -mask_logits
                )
            )
        )

        mask_probabilities = mask_probabilities.reshape(
            -1,
            prototype_height,
            prototype_width,
        )

        for index in range(
            int(confidences.shape[0])
        ):
            box_input = boxes_input[
                index
            ].copy()

            box_input[0] = np.clip(
                box_input[0],
                0,
                self.input_size,
            )

            box_input[1] = np.clip(
                box_input[1],
                0,
                self.input_size,
            )

            box_input[2] = np.clip(
                box_input[2],
                0,
                self.input_size,
            )

            box_input[3] = np.clip(
                box_input[3],
                0,
                self.input_size,
            )

            probability_mask = mask_probabilities[
                index
            ].copy()

            self._crop_prototype_mask(
                probability_mask=probability_mask,
                box_input=box_input,
                prototype_width=prototype_width,
                prototype_height=prototype_height,
            )

            full_mask = self._restore_mask_to_original(
                probability_mask=probability_mask,
                transform=transform,
            )

            binary_mask = (
                full_mask >= np.float32(0.5)
            ).astype(np.uint8) * np.uint8(255)

            if int(
                np.count_nonzero(
                    binary_mask
                )
            ) == 0:
                continue

            original_box = self._restore_box_to_original(
                box_input=box_input,
                transform=transform,
            )

            masks.append(
                binary_mask
            )

            boxes_original.append(
                original_box
            )

            retained_confidences.append(
                float(
                    confidences[index]
                )
            )

            retained_class_ids.append(
                int(
                    round(
                        float(
                            class_values[index]
                        )
                    )
                )
            )

        if not masks:
            return self._empty_prediction(
                transform=transform,
                inference_time_ms=inference_time_ms,
            )

        masks_array = np.stack(
            masks,
            axis=0,
        ).astype(np.uint8)

        boxes_array = np.asarray(
            boxes_original,
            dtype=np.float32,
        )

        confidences_array = np.asarray(
            retained_confidences,
            dtype=np.float32,
        )

        class_ids_array = np.asarray(
            retained_class_ids,
            dtype=np.int32,
        )

        spatial_order = self._stable_spatial_order(
            boxes_array
        )

        return YoloPrediction(
            masks=np.ascontiguousarray(
                masks_array[
                    spatial_order
                ],
                dtype=np.uint8,
            ),
            boxes_xyxy=np.ascontiguousarray(
                boxes_array[
                    spatial_order
                ],
                dtype=np.float32,
            ),
            confidences=np.ascontiguousarray(
                confidences_array[
                    spatial_order
                ],
                dtype=np.float32,
            ),
            class_ids=np.ascontiguousarray(
                class_ids_array[
                    spatial_order
                ],
                dtype=np.int32,
            ),
            inference_time_ms=float(
                inference_time_ms
            ),
            device="cpu",
        )

    def _identify_outputs(
        self,
        outputs: list[NDArray[np.float32]],
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        """Identify detection and mask-prototype arrays by shape."""

        detection_output: (
            NDArray[np.float32]
            | None
        ) = None

        prototype_output: (
            NDArray[np.float32]
            | None
        ) = None

        for output in outputs:
            array = np.asarray(
                output,
                dtype=np.float32,
            )

            if (
                array.ndim == 4
                and array.shape[0] == 1
                and array.shape[1] > 0
            ):
                prototype_output = array[0]
                continue

            if (
                array.ndim == 3
                and array.shape[0] == 1
            ):
                candidate = array[0]

                # Current model: (300, 38).
                if candidate.shape[1] >= 6:
                    detection_output = candidate

                # Compatibility with channel-first detection output.
                elif candidate.shape[0] >= 6:
                    detection_output = candidate.T

        if detection_output is None:
            raise YoloModelServiceError(
                "The ONNX detection output could not be identified."
            )

        if prototype_output is None:
            raise YoloModelServiceError(
                "The ONNX mask-prototype output could not be identified."
            )

        if not np.all(
            np.isfinite(
                prototype_output
            )
        ):
            raise YoloModelServiceError(
                "The ONNX mask prototypes contain invalid values."
            )

        return (
            np.ascontiguousarray(
                detection_output,
                dtype=np.float32,
            ),
            np.ascontiguousarray(
                prototype_output,
                dtype=np.float32,
            ),
        )

    def _crop_prototype_mask(
        self,
        probability_mask: NDArray[np.float32],
        box_input: NDArray[np.float32],
        prototype_width: int,
        prototype_height: int,
    ) -> None:
        """Crop one prototype-space mask to its detection box."""

        width_ratio = (
            prototype_width
            / self.input_size
        )

        height_ratio = (
            prototype_height
            / self.input_size
        )

        x1 = int(
            np.floor(
                box_input[0]
                * width_ratio
            )
        )

        y1 = int(
            np.floor(
                box_input[1]
                * height_ratio
            )
        )

        x2 = int(
            np.ceil(
                box_input[2]
                * width_ratio
            )
        )

        y2 = int(
            np.ceil(
                box_input[3]
                * height_ratio
            )
        )

        x1 = int(
            np.clip(
                x1,
                0,
                prototype_width,
            )
        )

        y1 = int(
            np.clip(
                y1,
                0,
                prototype_height,
            )
        )

        x2 = int(
            np.clip(
                x2,
                0,
                prototype_width,
            )
        )

        y2 = int(
            np.clip(
                y2,
                0,
                prototype_height,
            )
        )

        probability_mask[
            :y1,
            :
        ] = 0.0

        probability_mask[
            y2:,
            :
        ] = 0.0

        probability_mask[
            :,
            :x1
        ] = 0.0

        probability_mask[
            :,
            x2:
        ] = 0.0

    def _restore_mask_to_original(
        self,
        probability_mask: NDArray[np.float32],
        transform: _LetterboxTransform,
    ) -> NDArray[np.float32]:
        """Reverse prototype scaling and image letterboxing."""

        mask_on_input = cv2.resize(
            probability_mask,
            (
                self.input_size,
                self.input_size,
            ),
            interpolation=cv2.INTER_LINEAR,
        )

        top = transform.padding_top
        left = transform.padding_left

        bottom = min(
            top + transform.resized_height,
            self.input_size,
        )

        right = min(
            left + transform.resized_width,
            self.input_size,
        )

        unpadded_mask = mask_on_input[
            top:bottom,
            left:right,
        ]

        if unpadded_mask.size == 0:
            return np.zeros(
                (
                    transform.original_height,
                    transform.original_width,
                ),
                dtype=np.float32,
            )

        restored_mask = cv2.resize(
            unpadded_mask,
            (
                transform.original_width,
                transform.original_height,
            ),
            interpolation=cv2.INTER_LINEAR,
        )

        return np.clip(
            restored_mask,
            0.0,
            1.0,
        ).astype(np.float32)

    def _restore_box_to_original(
        self,
        box_input: NDArray[np.float32],
        transform: _LetterboxTransform,
    ) -> NDArray[np.float32]:
        """Convert one input-space box to original image coordinates."""

        restored = box_input.astype(
            np.float32
        ).copy()

        restored[
            [
                0,
                2,
            ]
        ] -= np.float32(
            transform.padding_left
        )

        restored[
            [
                1,
                3,
            ]
        ] -= np.float32(
            transform.padding_top
        )

        restored /= np.float32(
            transform.scale
        )

        restored[0] = np.clip(
            restored[0],
            0,
            max(
                transform.original_width - 1,
                0,
            ),
        )

        restored[1] = np.clip(
            restored[1],
            0,
            max(
                transform.original_height - 1,
                0,
            ),
        )

        restored[2] = np.clip(
            restored[2],
            0,
            max(
                transform.original_width - 1,
                0,
            ),
        )

        restored[3] = np.clip(
            restored[3],
            0,
            max(
                transform.original_height - 1,
                0,
            ),
        )

        return restored

    def _empty_prediction(
        self,
        transform: _LetterboxTransform,
        inference_time_ms: float,
    ) -> YoloPrediction:
        """Create a valid result containing no tooth detections."""

        return YoloPrediction(
            masks=np.empty(
                (
                    0,
                    transform.original_height,
                    transform.original_width,
                ),
                dtype=np.uint8,
            ),
            boxes_xyxy=np.empty(
                (
                    0,
                    4,
                ),
                dtype=np.float32,
            ),
            confidences=np.empty(
                (
                    0,
                ),
                dtype=np.float32,
            ),
            class_ids=np.empty(
                (
                    0,
                ),
                dtype=np.int32,
            ),
            inference_time_ms=float(
                inference_time_ms
            ),
            device="cpu",
        )

    def _get_or_load_session(
        self,
    ) -> Any:
        """Load the ONNX Runtime CPU session once."""

        if self._session is not None:
            return self._session

        with self._load_lock:
            if self._session is not None:
                return self._session

            if not self.model_path.is_file():
                raise YoloModelServiceError(
                    "The ONNX tooth model file is missing. "
                    f"Expected location: {self.model_path}"
                )

            try:
                import onnxruntime as ort

                session_options = ort.SessionOptions()

                session_options.intra_op_num_threads = 1
                session_options.inter_op_num_threads = 1

                session_options.execution_mode = (
                    ort.ExecutionMode.ORT_SEQUENTIAL
                )

                session_options.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )
                # Reduce peak and retained memory for limited-memory deployment.
                session_options.enable_cpu_mem_arena = False
                session_options.enable_mem_pattern = False
                session_options.enable_mem_reuse = True

                session_options.add_session_config_entry(
                    "session.intra_op.allow_spinning",
                    "0",
                )

                session_options.add_session_config_entry(
                    "session.inter_op.allow_spinning",
                    "0",
                )

                session = ort.InferenceSession(
                    str(
                        self.model_path
                    ),
                    sess_options=session_options,
                    providers=[
                        "CPUExecutionProvider",
                    ],
                )

            except Exception as error:
                raise YoloModelServiceError(
                    "The ONNX tooth model could not be loaded."
                ) from error

            if session.get_providers() != [
                "CPUExecutionProvider"
            ]:
                raise YoloModelServiceError(
                    "The ONNX model is not using the CPU provider."
                )

            model_inputs = session.get_inputs()

            if len(model_inputs) != 1:
                raise YoloModelServiceError(
                    "The ONNX tooth model must have exactly one input."
                )

            input_metadata = model_inputs[0]
            input_shape = input_metadata.shape

            if (
                len(input_shape) != 4
                or input_shape[0] != 1
                or input_shape[1] != 3
                or input_shape[2] != self.input_size
                or input_shape[3] != self.input_size
            ):
                raise YoloModelServiceError(
                    "The ONNX model input shape does not match "
                    f"(1, 3, {self.input_size}, {self.input_size}). "
                    f"Received: {input_shape}"
                )

            if len(
                session.get_outputs()
            ) < 2:
                raise YoloModelServiceError(
                    "The ONNX segmentation model must return "
                    "detections and mask prototypes."
                )

            self._input_name = str(
                input_metadata.name
            )

            self._session = session

            return self._session

    def _stable_spatial_order(
        self,
        boxes_xyxy: NDArray[np.float32],
    ) -> NDArray[np.int64]:
        """Order instances consistently by vertical and horizontal position.

        These are display instance IDs only and are not FDI numbers.
        """

        center_x = (
            boxes_xyxy[:, 0]
            + boxes_xyxy[:, 2]
        ) * np.float32(0.5)

        center_y = (
            boxes_xyxy[:, 1]
            + boxes_xyxy[:, 3]
        ) * np.float32(0.5)

        return np.lexsort(
            (
                center_x,
                center_y,
            )
        ).astype(np.int64)

    def _validate_input_image(
        self,
        original_bgr: NDArray[np.uint8],
    ) -> None:
        """Validate one OpenCV BGR image."""

        if not isinstance(
            original_bgr,
            np.ndarray,
        ):
            raise YoloModelServiceError(
                "The ONNX input must be a NumPy image."
            )

        if (
            original_bgr.ndim != 3
            or original_bgr.shape[2] != 3
        ):
            raise YoloModelServiceError(
                "The ONNX input must be a three-channel BGR image."
            )

        if (
            original_bgr.size == 0
            or original_bgr.dtype != np.uint8
        ):
            raise YoloModelServiceError(
                "The ONNX input image must contain uint8 pixel data."
            )

    def _validate_input_size(
        self,
        value: int,
    ) -> int:
        """Validate the configured square ONNX input size."""

        normalized = int(
            value
        )

        if normalized < 32:
            raise ValueError(
                "The ONNX input size must be at least 32 pixels."
            )

        return normalized

    def _validate_probability(
        self,
        value: float,
        name: str,
    ) -> float:
        """Validate a probability configuration value."""

        normalized = float(
            value
        )

        if not 0.0 <= normalized <= 1.0:
            raise ValueError(
                f"The {name} must be between zero and one."
            )

        return normalized
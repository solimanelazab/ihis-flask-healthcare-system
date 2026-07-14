import os
import uuid
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf
from flask import current_app, url_for


MODEL = None


def get_model_path():
    """
    Returns the local path of the trained Kaggle Keras model.

    Expected local path:
        IHIS/model/tooth_segmentation_kaggle_fixed.keras
    """
    project_root = os.path.abspath(os.path.join(current_app.root_path, ".."))

    return os.path.join(
        project_root,
        "model",
        "tooth_segmentation_kaggle_fixed.keras",
    )


def load_tooth_segmentation_model():
    """
    Lazy-load the Keras model once.

    This prevents reloading the model on every request.
    """
    global MODEL

    if MODEL is not None:
        return MODEL

    model_path = get_model_path()

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Tooth segmentation model not found at: {model_path}. "
            "Please place tooth_segmentation_kaggle_fixed.keras inside the model folder."
        )

    MODEL = tf.keras.models.load_model(model_path, compile=False)

    return MODEL


def preprocess_xray_image(image_path, image_size=128):
    """
    Preprocess uploaded X-ray for the Kaggle U-Net model.

    The notebook trained the model using:
        - OpenCV image loading
        - RGB conversion
        - Resize to 128 x 128
        - Normalize by /255.0
    """
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Could not read image file: {image_path}")

    original_height, original_width = image.shape[:2]

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (image_size, image_size))
    normalized = resized.astype(np.float32) / 255.0

    model_input = np.expand_dims(normalized, axis=0)

    return model_input, image_rgb, original_width, original_height


def create_mask_overlay(original_rgb, mask_resized):
    """
    Create a red transparent overlay on the original X-ray image.
    """
    overlay = original_rgb.copy()

    red_layer = np.zeros_like(overlay)
    red_layer[:, :, 0] = 255

    mask_3d = np.stack([mask_resized] * 3, axis=-1).astype(bool)

    blended = cv2.addWeighted(overlay, 0.75, red_layer, 0.25, 0)
    overlay[mask_3d] = blended[mask_3d]

    return overlay


def extract_detected_regions(mask_binary):
    """
    Extract connected regions from the predicted mask.

    This does not truly identify tooth number yet.
    It finds segmented areas and assigns approximate FDI tooth numbers for display.
    """
    contours, _ = cv2.findContours(
        mask_binary.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    possible_teeth = [
        18, 17, 16, 15, 14, 13, 12, 11,
        21, 22, 23, 24, 25, 26, 27, 28,
        48, 47, 46, 45, 44, 43, 42, 41,
        31, 32, 33, 34, 35, 36, 37, 38,
    ]

    regions = []

    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for index, contour in enumerate(sorted_contours[:32]):
        area = float(cv2.contourArea(contour))

        if area < 20:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        tooth_number = possible_teeth[index] if index < len(possible_teeth) else None

        regions.append(
            {
                "tooth_number": tooth_number,
                "condition": "segmented",
                "confidence": 0.90,
                "bbox": {
                    "x": int(x),
                    "y": int(y),
                    "width": int(w),
                    "height": int(h),
                },
                "area": int(area),
            }
        )

    return regions


def run_real_tooth_segmentation(image_path):
    """
    Run the real Kaggle Keras model on an uploaded dental X-ray.

    Returns:
        Dictionary containing:
        - mask image URL
        - overlay image URL
        - detected regions
        - summary
    """
    model = load_tooth_segmentation_model()

    model_input, original_rgb, original_width, original_height = preprocess_xray_image(
        image_path=image_path,
        image_size=128,
    )

    prediction = model.predict(model_input, verbose=0)[0]

    mask_small = prediction.squeeze()
    mask_binary_small = (mask_small > 0.5).astype(np.uint8)

    mask_original_size = cv2.resize(
        mask_binary_small,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )

    overlay_rgb = create_mask_overlay(original_rgb, mask_original_size)

    result_folder = os.path.join(
        current_app.root_path,
        "static",
        "results",
        "dental_segmentation",
    )

    os.makedirs(result_folder, exist_ok=True)

    result_id = uuid.uuid4().hex

    mask_filename = f"mask_{result_id}.png"
    overlay_filename = f"overlay_{result_id}.png"

    mask_path = os.path.join(result_folder, mask_filename)
    overlay_path = os.path.join(result_folder, overlay_filename)

    mask_visual = (mask_original_size * 255).astype(np.uint8)
    cv2.imwrite(mask_path, mask_visual)

    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(overlay_path, overlay_bgr)

    detected_regions = extract_detected_regions(mask_original_size)

    result = {
        "model": "kaggle-u-net-tooth-segmentation",
        "processed_at": datetime.utcnow().isoformat(),
        "input_size": "128x128x3",
        "mask_threshold": 0.5,
        "mask_url": url_for(
            "static",
            filename=f"results/dental_segmentation/{mask_filename}",
        ),
        "overlay_url": url_for(
            "static",
            filename=f"results/dental_segmentation/{overlay_filename}",
        ),
        "detected_teeth": detected_regions,
        "summary": {
            "total_detected": len(detected_regions),
            "segmented_regions": len(detected_regions),
            "healthy": 0,
            "caries_suspected": 0,
            "restoration": 0,
            "missing": 0,
        },
        "clinical_note": (
            "This model generates a tooth segmentation mask. "
            "It does not yet provide final diagnosis or true tooth numbering. "
            "Dentist review is required."
        ),
    }

    return result
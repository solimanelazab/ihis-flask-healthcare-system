"""Convert the iHIS dental Keras U-Net to a lightweight ONNX model.

Run this script from the iHIS project root after activating the local virtual
environment. It compares one deterministic Keras prediction with ONNX Runtime
before reporting success.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DEFAULT_SOURCE = Path("models/tooth_segmentation_small.keras")
DEFAULT_DESTINATION = Path("models/tooth_segmentation_small.onnx")
INPUT_HEIGHT = 128
INPUT_WIDTH = 128
INPUT_CHANNELS = 3


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Convert the dental segmentation Keras model to ONNX.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"Keras model path (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DESTINATION,
        help=f"ONNX output path (default: {DEFAULT_DESTINATION})",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    return parser.parse_args()


def convert_model(source: Path, destination: Path, opset: int):
    try:
        import tensorflow as tf
        import tf2onnx
    except ImportError as exc:
        raise RuntimeError(
            "Conversion dependencies are missing. Run: "
            "python -m pip install -r requirements-conversion.txt"
        ) from exc

    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(f"Keras model was not found: {source}")

    if source.suffix.lower() not in {".keras", ".h5", ".hdf5"}:
        raise ValueError("The source model must be a .keras or .h5 file.")

    if destination.suffix.lower() != ".onnx":
        raise ValueError("The output filename must end with .onnx.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(source, compile=False)
    input_signature = [
        tf.TensorSpec(
            shape=[None, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS],
            dtype=tf.float32,
            name="dental_radiograph",
        )
    ]

    @tf.function(input_signature=input_signature)
    def serving_function(dental_radiograph):
        return model(dental_radiograph, training=False)

    tf2onnx.convert.from_function(
        serving_function,
        input_signature=input_signature,
        opset=opset,
        output_path=str(destination),
    )

    return model, destination


def validate_conversion(keras_model, onnx_path: Path):
    import onnxruntime as ort

    rng = np.random.default_rng(seed=20260719)
    sample = rng.random(
        (1, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS),
        dtype=np.float32,
    )
    keras_output = np.asarray(
        keras_model(sample, training=False),
        dtype=np.float32,
    )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    input_metadata = session.get_inputs()[0]
    onnx_sample = sample

    if (
        len(input_metadata.shape) == 4
        and input_metadata.shape[1] in {1, 3}
        and input_metadata.shape[-1] not in {1, 3}
    ):
        onnx_sample = np.transpose(sample, (0, 3, 1, 2))

    onnx_output = np.asarray(
        session.run(None, {input_metadata.name: onnx_sample})[0],
        dtype=np.float32,
    )
    keras_flat = np.squeeze(keras_output)
    onnx_flat = np.squeeze(onnx_output)

    if keras_flat.shape != onnx_flat.shape:
        raise RuntimeError(
            "Validation failed because output shapes differ: "
            f"Keras {keras_output.shape}, ONNX {onnx_output.shape}."
        )

    maximum_difference = float(np.max(np.abs(keras_flat - onnx_flat)))
    if maximum_difference > 1e-4:
        raise RuntimeError(
            "ONNX validation failed. Maximum prediction difference was "
            f"{maximum_difference:.8f}."
        )

    return maximum_difference


def main():
    arguments = parse_arguments()
    model, output_path = convert_model(
        arguments.source,
        arguments.output,
        arguments.opset,
    )
    maximum_difference = validate_conversion(model, output_path)
    output_size_mb = output_path.stat().st_size / (1024 * 1024)
    print("Dental ONNX conversion completed successfully.")
    print(f"Output: {output_path}")
    print(f"Size: {output_size_mb:.2f} MB")
    print(f"Maximum Keras/ONNX difference: {maximum_difference:.8f}")


if __name__ == "__main__":
    main()


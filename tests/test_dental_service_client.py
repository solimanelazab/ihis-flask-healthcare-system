import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

from app import create_app
from app.services.dental import imaging


class RemoteDentalConfig:
    TESTING = True
    SECRET_KEY = "test"
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    WTF_CSRF_ENABLED = False
    RATELIMIT_ENABLED = False
    DENTAL_AI_SERVICE_URL = "https://dental.example.test"
    DENTAL_AI_SERVICE_TOKEN = "synthetic-test-token"
    DENTAL_AI_SERVICE_TIMEOUT = 30
    DENTAL_AI_MAX_RESPONSE_BYTES = 1024 * 1024


def _archive() -> bytes:
    metadata = {
        "tooth_count": 1,
        "inference_time_ms": 25.5,
        "image_width": 800,
        "image_height": 400,
        "numbering_system": None,
        "instances": [{"instance_id": 1, "confidence": 0.9}],
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in (
            "original.png",
            "instance_mask.png",
            "colored_teeth.png",
            "instance_contours.png",
        ):
            archive.writestr(name, b"synthetic-image")
        archive.writestr("results.json", json.dumps(metadata))
    return buffer.getvalue()


def test_remote_dental_service_is_authenticated_and_does_not_load_local_model(tmp_path):
    class Response:
        status_code = 200
        content = _archive()

    app = create_app(RemoteDentalConfig)
    image_path = tmp_path / "radiograph.png"
    image_path.write_bytes(b"synthetic-upload")
    output_directory = tmp_path / "results"
    imaging._service = None

    with app.app_context(), patch(
        "app.services.dental.client.requests.post", return_value=Response()
    ) as request:
        result = imaging.analyze_dental_image(image_path, output_directory)

    assert request.call_args.kwargs["headers"] == {
        "Authorization": "Bearer synthetic-test-token"
    }
    assert result["backend"] == "dedicated-dental-ai-service"
    assert result["review_status"] == "needs_review"
    assert result["numbering_system"] is None
    assert result["metrics"]["tooth_instance_count"] == 1
    assert imaging._service is None
    assert {path.name for path in output_directory.iterdir()} == {
        "original.png",
        "instance_mask.png",
        "colored_teeth.png",
        "instance_contours.png",
        "results.json",
    }

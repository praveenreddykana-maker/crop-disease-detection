"""
Basic smoke tests for the Flask app.

These don't require a trained model — they verify the app boots, routes
respond, and input validation works. Run with:

    pytest tests/test_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import pytest
from app import app as flask_app


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        yield client


def test_index_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"AgriScan" in response.data


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_predict_without_image_returns_400(client):
    response = client.post("/predict", data={})
    assert response.status_code == 400


def test_predict_rejects_bad_file_type(client):
    import io

    data = {"image": (io.BytesIO(b"not an image"), "leaf.txt")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 400

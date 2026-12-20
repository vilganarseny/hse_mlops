"""Тесты FastAPI через TestClient."""

import pytest
from fastapi.testclient import TestClient

from ml_project.api import create_app


def test_health_and_ready(client):
    assert client.get("/health").status_code == 200
    assert client.get("/ready").json() == {"status": "ready"}


def test_predict_returns_price(client, valid_row):
    response = client.post("/predict", json=valid_row)

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["prediction"], float)
    assert body["model_version"] == "listing-price-1"


def test_predict_rejects_extra_field(client, valid_row):
    response = client.post("/predict", json={**valid_row, "unknown": 1})

    assert response.status_code == 422


def test_predict_rejects_missing_fields(client, valid_row):
    incomplete = {key: valid_row[key] for key in ["accommodates", "bathrooms"]}

    response = client.post("/predict", json=incomplete)

    assert response.status_code == 422


def test_app_fails_to_start_without_model(tmp_path):
    app = create_app(tmp_path / "missing.pkl")

    with pytest.raises(FileNotFoundError), TestClient(app):
        pass

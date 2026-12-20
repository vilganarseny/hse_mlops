"""Общие фикстуры для тестов."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_project.api import create_app
from ml_project.model import FEATURES, build_pipeline, save_pipeline


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """Небольшая таблица с повторными снимками четырёх объявлений."""
    rows = [
        ("1001", "2026-03-21", 51.5111, -0.19825, 2, 1.0, 1.0, 1.0, 2,
         "Kensington and Chelsea", "Entire rental unit", "Entire home/apt", 250.0),
        ("1001", "2026-09-17", 51.5111, -0.19825, 2, 1.0, 1.0, 1.0, 3,
         "Kensington and Chelsea", "Entire rental unit", "Entire home/apt", 265.0),
        ("1002", "2026-03-21", 51.5033, -0.11960, 4, 2.0, 2.0, 3.0, 2,
         "Southwark", "Entire home", "Entire home/apt", 380.0),
        ("1002", "2026-09-17", 51.5033, -0.11960, 4, None, 2.0, 3.0, 2,
         "Southwark", "Entire home", "Entire home/apt", 400.0),
        ("1003", "2026-03-21", 51.5300, -0.10500, 1, 1.0, None, 1.0, 5,
         "Camden", "Private room in rental unit", "Private room", 120.0),
        ("1003", "2026-09-17", 51.5300, -0.10500, 1, 1.0, 1.0, 1.0, 5,
         "Camden", "Private room in rental unit", "Private room", 130.0),
        ("1004", "2026-03-21", 51.4800, -0.01000, 2, 1.0, 1.0, 2.0, 1,
         "Greenwich", "Entire condo", "Entire home/apt", 90.0),
        ("1004", "2026-09-17", 51.4800, -0.01000, 2, 1.0, 1.0, None, 1,
         "Greenwich", "Entire condo", "Entire home/apt", 95.0),
    ]
    columns = [
        "listing_id",
        "snapshot_date",
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
        "neighbourhood_cleansed",
        "property_type",
        "room_type",
        "price",
    ]
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def fitted_pipeline(sample_frame):
    pipeline = build_pipeline(alpha=1.0)
    pipeline.fit(sample_frame[FEATURES], sample_frame["price"])
    return pipeline


@pytest.fixture
def model_path(tmp_path: Path, fitted_pipeline) -> Path:
    return save_pipeline(fitted_pipeline, tmp_path / "model.pkl")


@pytest.fixture
def client(model_path: Path):
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


@pytest.fixture
def valid_row() -> dict:
    return {
        "latitude": 51.5111,
        "longitude": -0.19825,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Kensington and Chelsea",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }

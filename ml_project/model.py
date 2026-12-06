"""Сборка, сохранение и загрузка sklearn Pipeline."""

import pickle
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_pipeline(alpha: float = 1.0) -> Pipeline:
    """Собирает preprocessing и Ridge в один Pipeline.

    Все обучаемые шаги находятся внутри Pipeline, поэтому fit видит только train.
    """
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, NUMERIC_FEATURES),
        ("categories", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", Ridge(alpha=alpha)),
    ])


def save_pipeline(pipeline: Pipeline, path: str | Path) -> Path:
    """Сохраняет Pipeline в pickle и возвращает путь."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)
    return path


def load_pipeline(path: str | Path) -> Pipeline:
    """Загружает Pipeline из pickle. Файл должен быть получен из доверенного источника."""
    with Path(path).open("rb") as file:
        return pickle.load(file)

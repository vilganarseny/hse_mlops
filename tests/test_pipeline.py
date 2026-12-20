"""Тесты Pipeline и сохранения модели."""

import numpy as np

from ml_project.model import FEATURES, load_pipeline, save_pipeline


def test_pipeline_predicts_one_value_per_row(fitted_pipeline, sample_frame):
    predictions = fitted_pipeline.predict(sample_frame[FEATURES])

    assert predictions.shape == (len(sample_frame),)
    assert np.isfinite(predictions).all()


def test_pipeline_handles_missing_values_and_unseen_category(fitted_pipeline, sample_frame):
    frame = sample_frame[FEATURES].head(3).copy()
    frame.loc[frame.index[0], "bathrooms"] = np.nan
    frame.loc[frame.index[1], "neighbourhood_cleansed"] = "Unknown area"

    predictions = fitted_pipeline.predict(frame)

    assert predictions.shape == (3,)
    assert np.isfinite(predictions).all()


def test_pipeline_has_expected_steps(fitted_pipeline):
    assert list(fitted_pipeline.named_steps) == ["preprocess", "model"]


def test_pickle_roundtrip_keeps_predictions(fitted_pipeline, sample_frame, tmp_path):
    path = save_pipeline(fitted_pipeline, tmp_path / "model.pkl")
    restored = load_pipeline(path)

    expected = fitted_pipeline.predict(sample_frame[FEATURES])
    actual = restored.predict(sample_frame[FEATURES])

    assert np.allclose(actual, expected)

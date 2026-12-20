"""Тесты чтения данных и split без обращения к S3."""

import io

import pandas as pd
import pytest

from ml_project import data


class FakeS3Client:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.calls = []

    def get_object(self, Bucket: str, Key: str) -> dict:
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.payload)}


def test_read_s3_csv_reads_stream(monkeypatch):
    client = FakeS3Client(b"listing_id,price\n001,100\n002,200\n")
    monkeypatch.setattr(data.boto3, "client", lambda *args, **kwargs: client)

    frame = data.read_s3_csv("bucket", "prepared/listings.csv")

    assert len(frame) == 2
    assert frame["listing_id"].tolist() == ["001", "002"]
    assert str(frame["listing_id"].dtype) == "string"
    assert client.calls == [("bucket", "prepared/listings.csv")]


def test_read_data_uses_environment_defaults(monkeypatch):
    captured = {}

    def fake_read(bucket: str, key: str) -> pd.DataFrame:
        captured["bucket"] = bucket
        captured["key"] = key
        return pd.DataFrame()

    monkeypatch.setenv("S3_BUCKET", "bucket-from-env")
    monkeypatch.setenv("S3_KEY", "key-from-env")
    monkeypatch.setattr(data, "read_s3_csv", fake_read)

    data.read_data()

    assert captured == {"bucket": "bucket-from-env", "key": "key-from-env"}


def test_fallback_reads_local_copy(monkeypatch, tmp_path):
    def fail(bucket: str, key: str) -> pd.DataFrame:
        raise OSError("network is down")

    monkeypatch.setattr(data, "read_s3_csv", fail)
    local = tmp_path / "listings.csv"
    local.write_text("listing_id,price\n1,10\n", encoding="utf-8")

    frame = data.read_data_with_fallback("bucket", "key", local)

    assert len(frame) == 1
    assert frame.loc[0, "price"] == 10


def test_fallback_raises_without_local_copy(monkeypatch):
    def fail(bucket: str, key: str) -> pd.DataFrame:
        raise OSError("network is down")

    monkeypatch.setattr(data, "read_s3_csv", fail)

    with pytest.raises(OSError):
        data.read_data_with_fallback("bucket", "key")


def test_split_by_listing_keeps_listings_in_one_part(sample_frame):
    train, test, y_train, y_test = data.split_by_listing(
        sample_frame,
        test_size=0.25,
        random_state=42,
    )

    assert len(train) + len(test) == len(sample_frame)
    assert set(train["listing_id"]).isdisjoint(set(test["listing_id"]))
    assert len(y_train) == len(train)
    assert len(y_test) == len(test)

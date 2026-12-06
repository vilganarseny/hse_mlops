"""Чтение данных из S3 и подготовка train/test."""

import os
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.model_selection import GroupShuffleSplit

RANDOM_STATE = 42
DEFAULT_BUCKET = "mlops26-course-bucket"
DEFAULT_KEY = "prepared/listings.csv"


def read_s3_csv(bucket: str, key: str) -> pd.DataFrame:
    """Читает CSV из S3-совместимого хранилища.

    `endpoint_url` обязателен для Yandex Cloud, иначе boto3 обращается к AWS.
    """
    client = boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT_URL"),
        region_name=os.environ.get("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = client.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def read_data(bucket: str | None = None, key: str | None = None) -> pd.DataFrame:
    """Читает данные из S3, параметры берёт из аргументов или окружения."""
    return read_s3_csv(
        bucket or os.environ.get("S3_BUCKET", DEFAULT_BUCKET),
        key or os.environ.get("S3_KEY", DEFAULT_KEY),
    )


def read_data_with_fallback(
    bucket: str,
    key: str,
    local_path: str | Path | None = None,
) -> pd.DataFrame:
    """Читает S3, при ошибке доступа берёт локальную копию, если она задана."""
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None:
            raise
        print(f"S3 unavailable: {type(error).__name__}: {error}")
        print(f"Reading local copy: {local_path}")
        return pd.read_csv(local_path, dtype={"listing_id": "string"})


def split_by_listing(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Делит строки по `listing_id`, чтобы снимки объявления не попали в обе части."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_index, test_index = next(splitter.split(frame, groups=frame["listing_id"]))
    return (
        frame.iloc[train_index],
        frame.iloc[test_index],
        frame["price"].iloc[train_index],
        frame["price"].iloc[test_index],
    )

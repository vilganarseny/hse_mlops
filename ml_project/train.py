"""Обучение Pipeline на данных из S3 и сохранение model.pkl."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ml_project.data import RANDOM_STATE, read_data, split_by_listing
from ml_project.model import FEATURES, build_pipeline, save_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train listing price pipeline")
    parser.add_argument("--bucket", default=None, help="S3 bucket, по умолчанию S3_BUCKET")
    parser.add_argument("--key", default=None, help="S3 key, по умолчанию S3_KEY")
    parser.add_argument("--output-dir", default="artifacts", help="куда сохранить model.pkl")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = read_data(args.bucket, args.key)

    train_frame, test_frame, y_train, y_test = split_by_listing(
        frame,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    pipeline = build_pipeline(alpha=args.alpha)
    pipeline.fit(train_frame[FEATURES], y_train)

    prediction = pipeline.predict(test_frame[FEATURES])
    metrics = {
        "mae": mean_absolute_error(y_test, prediction),
        "rmse": mean_squared_error(y_test, prediction) ** 0.5,
        "r2": r2_score(y_test, prediction),
        "train_rows": len(train_frame),
        "test_rows": len(test_frame),
    }
    print(json.dumps(metrics, indent=2))

    model_path = save_pipeline(pipeline, Path(args.output_dir) / "model.pkl")
    print(f"model saved to {model_path}")


if __name__ == "__main__":
    load_dotenv()
    main()

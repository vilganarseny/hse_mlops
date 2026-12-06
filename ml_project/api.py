"""FastAPI-приложение для предсказания цены объявления."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ml_project.model import FEATURES, load_pipeline

MODEL_VERSION = "listing-price-1"


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(gt=0)
    bathrooms: float = Field(gt=0)
    bedrooms: float = Field(gt=0)
    beds: float = Field(gt=0)
    minimum_nights: int = Field(gt=0)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class PredictionOutput(BaseModel):
    prediction: float
    model_version: str


def create_app(model_path: str | Path | None = None) -> FastAPI:
    """Создаёт приложение с путём к модели из аргумента или MODEL_PATH."""
    path = Path(model_path or os.environ.get("MODEL_PATH", "artifacts/model.pkl"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = load_pipeline(path)
        yield
        app.state.model = None

    app = FastAPI(title="Listing price API", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        if getattr(app.state, "model", None) is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        return {"status": "ready"}

    @app.post("/predict", response_model=PredictionOutput)
    def predict(item: ListingInput) -> PredictionOutput:
        if getattr(app.state, "model", None) is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        frame = pd.DataFrame([item.model_dump()], columns=FEATURES)
        value = float(app.state.model.predict(frame)[0])
        return PredictionOutput(prediction=value, model_version=MODEL_VERSION)

    return app


app = create_app()

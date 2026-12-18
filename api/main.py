import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient

from api.schemas import BookingInput, PredictionOutput

MODEL_NAME = os.getenv("MODEL_NAME", "hotel_cancellation_model")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
LOG_PATH = Path("logs/predictions.jsonl")

app = FastAPI(title="Hotel Cancellation Prediction API")
_model = None
_model_version = "unknown"


def get_model():
    global _model, _model_version
    if _model is None:
        uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        mlflow.set_tracking_uri(uri)
        client = MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        _model_version = f"v{mv.version} (@{MODEL_ALIAS})"
        _model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    return _model, _model_version


@app.get("/health")
def health() -> dict[str, str]:
    try:
        _, version = get_model()
        return {"status": "ok", "model_version": version}
    except Exception as exc:
        return {"status": "degraded", "model_version": f"unavailable ({exc})"}


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: BookingInput) -> PredictionOutput:
    try:
        model, version = get_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model not ready: {exc}") from exc

    df = pd.DataFrame([payload.model_dump()])
    raw_model = getattr(model, "_model_impl", model)
    if hasattr(raw_model, "sklearn_model"):
        prob = float(raw_model.sklearn_model.predict_proba(df)[0, 1])
        pred = int(prob >= 0.5)
    else:
        pred = int(model.predict(df)[0])
        prob = float(pred)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": version,
        "input": payload.model_dump(),
        "prediction": pred,
        "probability": prob,
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return PredictionOutput(
        is_canceled=pred,
        cancel_probability=prob,
        model_version=version,
    )

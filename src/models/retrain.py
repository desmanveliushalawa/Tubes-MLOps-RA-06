"""Evaluasi champion dan XGBoost baru pada bagian batch yang disisihkan."""

import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import build_preprocessor, split_xy

MODEL_NAME = os.getenv("MODEL_NAME", "hotel_cancellation_model")


def main() -> None:
    cfg = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    seed = cfg["data"]["random_state"]
    threshold = cfg["promotion"]["min_f1"]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    baseline = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{champion.version}")

    train = pd.read_parquet("data/processed/train.parquet")
    batch = pd.read_parquet("data/processed/batch_new.parquet")
    extra, holdout = train_test_split(
        batch, test_size=0.3, random_state=seed, stratify=batch["is_canceled"]
    )
    x_train, y_train = split_xy(pd.concat([train, extra], ignore_index=True))
    x_eval, y_eval = split_xy(holdout)
    params = dict(
        n_estimators=220, max_depth=8, learning_rate=0.08, random_state=seed, eval_metric="logloss"
    )
    model = Pipeline([("prep", build_preprocessor()), ("clf", XGBClassifier(**params))])
    experiment = "hotel-cancellation-retrain-v2"
    if mlflow.get_tracking_uri().startswith("sqlite:") and not client.get_experiment_by_name(
        experiment
    ):
        client.create_experiment(
            experiment, artifact_location=Path("mlartifacts/retrain").resolve().as_uri()
        )
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="xgb_retrain_v2") as run:
        mlflow.log_params(
            dict(
                params,
                baseline_version=champion.version,
                min_f1=threshold,
                train_rows=len(train),
                extra_rows=len(extra),
                eval_rows=len(holdout),
            )
        )
        model.fit(x_train, y_train)
        metrics = {}
        for label, pipe in [("v1", baseline), ("v2", model)]:
            metrics[f"eval_f1_{label}"] = float(f1_score(y_eval, pipe.predict(x_eval)))
            metrics[f"eval_roc_auc_{label}"] = float(
                roc_auc_score(y_eval, pipe.predict_proba(x_eval)[:, 1])
            )
        mlflow.log_metrics(metrics)
        print(run.info.run_id, len(extra), len(holdout), metrics, flush=True)
        info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        reg = mlflow.register_model(info.model_uri, MODEL_NAME)
        client.set_registered_model_alias(MODEL_NAME, "challenger", reg.version)
        promote = (
            metrics["eval_f1_v2"] >= threshold and metrics["eval_f1_v2"] > metrics["eval_f1_v1"]
        )
        if (
            promote
            and client.get_model_version_by_alias(MODEL_NAME, "champion").version
            == champion.version
        ):
            client.set_registered_model_alias(MODEL_NAME, "champion", reg.version)
        current = client.get_model_version_by_alias(MODEL_NAME, "champion")
        mlflow.set_tag("champion_after", current.version)
        print(f"@challenger v{reg.version}, @champion v{current.version}")


if __name__ == "__main__":
    main()

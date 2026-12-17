import hashlib
import os
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import optuna
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import build_preprocessor, split_xy

MODEL_NAME = os.getenv("MODEL_NAME", "hotel_cancellation_model")


def get_git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()


def get_data_hash(path: str = "data/raw/hotel_bookings.csv.dvc") -> str:
    if not Path(path).exists():
        return "unknown"
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:8]


def eval_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    return {
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def log_confusion_matrix(y_true, y_pred, name: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax)
    out = Path("reports/figures") / f"cm_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(out))


def main() -> None:
    with open("params.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("hotel-cancellation-v1")

    train_df = pd.read_parquet("data/processed/train.parquet")
    val_df = pd.read_parquet("data/processed/val.parquet")
    test_df = pd.read_parquet("data/processed/test.parquet")
    X_train, y_train = split_xy(train_df)
    X_val, y_val = split_xy(val_df)
    X_test, y_test = split_xy(test_df)

    git_hash = get_git_commit()
    data_hash = get_data_hash()
    rs = cfg["data"]["random_state"]

    candidates = {
        "logreg_baseline": LogisticRegression(max_iter=500, random_state=rs),
        "rf_base": RandomForestClassifier(
            n_estimators=100, max_depth=12, random_state=rs, n_jobs=-1
        ),
        "rf_deep": RandomForestClassifier(
            n_estimators=150, max_depth=18, random_state=rs, n_jobs=-1
        ),
        "xgb_base": XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            random_state=rs,
            eval_metric="logloss",
        ),
        "xgb_tuned_manual": XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.08,
            random_state=rs,
            eval_metric="logloss",
        ),
    }

    best_f1 = -1.0
    best_run_id = ""

    for name, clf in candidates.items():
        with mlflow.start_run(run_name=name) as run:
            pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
            pipe.fit(X_train, y_train)
            val_pred = pipe.predict(X_val)
            val_prob = pipe.predict_proba(X_val)[:, 1]
            metrics = eval_metrics(y_val, val_pred, val_prob)

            mlflow.log_params({"model": name, "git_commit": git_hash, "data_hash": data_hash})
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
            log_confusion_matrix(y_val, val_pred, name)
            mlflow.sklearn.log_model(
                pipe, artifact_path="model", serialization_format="cloudpickle"
            )

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_run_id = run.info.run_id

    # Optuna tuning dengan nested runs (5 trial -> total >= 10 run)
    with mlflow.start_run(run_name="xgb_optuna_study"):

        def objective(trial: optuna.Trial) -> float:
            with mlflow.start_run(run_name=f"optuna_trial_{trial.number}", nested=True) as child:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 120, 260),
                    "max_depth": trial.suggest_int("max_depth", 5, 10),
                    "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2),
                }
                clf = XGBClassifier(**params, random_state=rs, eval_metric="logloss")
                pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
                pipe.fit(X_train, y_train)
                val_pred = pipe.predict(X_val)
                val_prob = pipe.predict_proba(X_val)[:, 1]
                metrics = eval_metrics(y_val, val_pred, val_prob)

                mlflow.log_params({**params, "git_commit": git_hash, "data_hash": data_hash})
                mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
                mlflow.sklearn.log_model(
                    pipe, artifact_path="model", serialization_format="cloudpickle"
                )

                nonlocal best_f1, best_run_id
                if metrics["f1"] > best_f1:
                    best_f1 = metrics["f1"]
                    best_run_id = child.info.run_id
                return metrics["f1"]

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=cfg["train"]["n_trials"])

    # Evaluasi test set & daftarkan model terbaik sebagai @champion
    best_pipe = mlflow.sklearn.load_model(f"runs:/{best_run_id}/model")
    test_pred = best_pipe.predict(X_test)
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = eval_metrics(y_test, test_pred, test_prob)
    print("Best test metrics:", test_metrics)

    if test_metrics["f1"] >= cfg["promotion"]["min_f1"]:
        reg = mlflow.register_model(f"runs:/{best_run_id}/model", MODEL_NAME)
        client = MlflowClient()
        client.set_registered_model_alias(MODEL_NAME, "champion", reg.version)
        print(f"Registered {MODEL_NAME} v{reg.version} as @champion")


if __name__ == "__main__":
    main()

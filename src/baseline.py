"""Prepare Adult v2 and initialize the original Production model once."""

import json

import mlflow
import numpy as np
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_NAME, REPORTS_DIR, SEED, write_json
from src.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, fingerprint, prepare_data, read_split
from src.registry import BASELINE_EXPERIMENT, add_version, client, set_tracking, stage_version, tagged_version, transition


def model_metrics(model, rows):
    features, actual = rows[FEATURES], rows[TARGET]
    predicted = model.predict(features)
    positive = list(model.classes_).index(1)
    probability = model.predict_proba(features)[:, positive]
    return {
        "n": len(rows),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
    }


def build_baseline():
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         NUMERIC_FEATURES),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("classifier", LogisticRegression(max_iter=1000, random_state=SEED))])


def log_validation(metrics):
    mlflow.log_metrics({f"validation_{key}": value for key, value in metrics.items() if isinstance(value, (int, float))})
    mlflow.log_dict(metrics, "validation_metrics.json")


def bootstrap():
    prepare_data()
    set_tracking()
    tracking = client()
    version = tagged_version(tracking, "baseline")
    data_fingerprint = fingerprint("initial")
    if version is None:
        initial, validation = read_split("initial"), read_split("validation")
        model = build_baseline().fit(initial[FEATURES], initial[TARGET])
        metrics = model_metrics(model, validation)
        mlflow.set_experiment(BASELINE_EXPERIMENT)
        with mlflow.start_run(run_name="Logistic regression baseline", tags={"data_fingerprint": data_fingerprint}) as run:
            mlflow.log_params(model.named_steps["classifier"].get_params())
            mlflow.log_params({"seed": SEED, "training_rows": len(initial), "algorithm": "LogisticRegression"})
            log_validation(metrics)
            example = initial[FEATURES].head(5)
            mlflow.sklearn.log_model(
                model, "model", signature=infer_signature(example, np.asarray(model.predict(example))),
                pip_requirements=mlflow.sklearn.get_default_pip_requirements(),
            )
        version = add_version(tracking, run.info.run_id, {"kind": "baseline", "data_fingerprint": data_fingerprint})

    if version.tags.get("data_fingerprint") != data_fingerprint:
        raise RuntimeError("The registered baseline references another initial data version")
    if version.current_stage == "None" and stage_version("Production") is None:
        version = transition(tracking, version.version, "Production")
    with open(tracking.download_artifacts(version.run_id, "validation_metrics.json"), encoding="utf-8") as file:
        metrics = json.load(file)
    report = {
        "model_name": MODEL_NAME,
        "model_version": int(version.version),
        "current_stage": version.current_stage,
        "run_id": version.run_id,
        "algorithm": "LogisticRegression",
        "data_fingerprint": data_fingerprint,
        "metrics": metrics,
    }
    write_json(REPORTS_DIR / "baseline.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(bootstrap(), ensure_ascii=False))

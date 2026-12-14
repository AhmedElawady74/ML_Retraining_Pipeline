"""CLI task boundaries for Airflow's isolated ML environment."""

import argparse
import json
import re

import mlflow

from src.baseline import log_validation, model_metrics
from src.config import CANDIDATE_MIN_F1, MODEL_NAME, REPORTS_DIR, read_json, write_json
from src.data import fingerprint, read_split
from src.drift import check_drift
from src.registry import AUTOML_EXPERIMENT, add_version, client, set_tracking, stage_version, tagged_version, transition
from src.train_automl import train_candidate


def drift_task(scenario):
    result = check_drift(scenario)
    result.update(should_retrain=False, reason="below_or_equal_threshold")
    if result["drift_detected"]:
        tracking = client()
        data_fingerprint = result["fingerprint"]
        prior = tagged_version(tracking, "candidate", data_fingerprint)
        experiment = tracking.get_experiment_by_name(AUTOML_EXPERIMENT)
        failed_validation = []
        if experiment:
            failed_validation = tracking.search_runs(
                [experiment.experiment_id],
                f"tags.data_fingerprint = '{data_fingerprint}' AND "
                f"tags.validation_rejected = '{CANDIDATE_MIN_F1}'",
                max_results=1,
            )
        if prior and prior.current_stage != "None":
            result.update(reason="data_version_already_registered", prior_version=int(prior.version))
        elif failed_validation:
            result.update(reason="data_version_already_failed_validation")
        else:
            result.update(should_retrain=True, reason="threshold_exceeded")
    return result


def train_task(scenario, run_folder):
    drift = read_json(run_folder / "drift.json")
    if not drift["should_retrain"] or drift["scenario"] != scenario or drift["fingerprint"] != fingerprint(scenario):
        raise RuntimeError("The drift report does not authorize training on the current data version")
    return train_candidate(scenario, drift["fingerprint"], run_folder)


def validate_task(run_folder):
    if not 0 <= CANDIDATE_MIN_F1 <= 1:
        raise ValueError("CANDIDATE_MIN_F1 must be in [0, 1]")
    set_tracking()
    training = read_json(run_folder / "training.json")
    run_id = training["training_run_id"]
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    metrics = model_metrics(model, read_split("validation"))
    passed = metrics["f1"] >= CANDIDATE_MIN_F1
    with mlflow.start_run(run_id=run_id):
        log_validation(metrics)
        mlflow.set_tag("validation_passed", str(passed).lower())
        if not passed:
            mlflow.set_tag("validation_rejected", str(CANDIDATE_MIN_F1))
    return {
        "passed": passed, "f1_minimum": CANDIDATE_MIN_F1, "metrics": metrics,
        "training_run_id": run_id, "fingerprint": training["fingerprint"],
    }


def register_task(run_folder):
    validation = read_json(run_folder / "validation.json")
    baseline = stage_version("Production")
    if baseline is None:
        raise RuntimeError("Initialize the baseline before registering a candidate")
    data_fingerprint, run_id = validation["fingerprint"], validation["training_run_id"]
    report = {
        "model_name": MODEL_NAME,
        "baseline_version": baseline,
        "candidate_version": None,
        "version": None,
        "candidate_stage": None,
        "eligible": validation["passed"],
        "registered": False,
        "training_run_id": run_id,
        "fingerprint": data_fingerprint,
    }
    if validation["passed"]:
        tracking = client()
        existing = tagged_version(tracking, "candidate", data_fingerprint)
        version = existing or add_version(tracking, run_id, {
            "kind": "candidate", "data_fingerprint": data_fingerprint,
            "validation_passed": "true", "validation_f1": str(validation["metrics"]["f1"]),
        })
        if version.current_stage == "None":
            version = transition(tracking, version.version, "Staging")
        report.update(
            candidate_version=int(version.version), version=int(version.version), candidate_stage=version.current_stage,
            registered=True, new_version=existing is None, training_run_id=version.run_id,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("check-drift", "train-automl", "validate-candidate", "register-candidate"))
    parser.add_argument("--scenario", choices=("no_drift", "drift"), required=True)
    parser.add_argument("--run-key", required=True)
    args = parser.parse_args()
    if args.run_key in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_key):
        parser.error("--run-key must contain only letters, digits, dots, underscores or hyphens")
    run_folder = REPORTS_DIR / "runs" / args.run_key
    run_folder.mkdir(parents=True, exist_ok=True)
    if args.task == "check-drift":
        result, report_name = drift_task(args.scenario), "drift.json"
    elif args.task == "train-automl":
        result, report_name = train_task(args.scenario, run_folder), "training.json"
    elif args.task == "validate-candidate":
        result, report_name = validate_task(run_folder), "validation.json"
    else:
        result, report_name = register_task(run_folder), "registry.json"
    write_json(run_folder / report_name, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

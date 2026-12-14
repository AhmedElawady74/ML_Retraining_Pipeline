"""Check the current Adult Income dataset, then evaluate an eligible challenger."""

import hashlib
import json
import logging
import os
import re
import subprocess
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.decorators import dag, task
from airflow.operators.python import get_current_context


LOG = logging.getLogger(__name__)
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", "/workspace"))
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
ML_PYTHON = os.getenv("ML_PYTHON", "/opt/ml/bin/python")


def _run_key():
    run_id = get_current_context()["run_id"]
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) and not run_id.endswith("."):
        return run_id
    prefix = re.sub(r"[^A-Za-z0-9._-]", "_", run_id).lstrip("._-")[:116] or "run"
    digest = hashlib.sha256(run_id.encode()).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _ml_command(*args, timeout=14 * 60):
    result = subprocess.run(
        [ML_PYTHON, "-m", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.stdout.strip():
        LOG.info("%s", result.stdout.strip())
    if result.stderr.strip():
        LOG.info("%s", result.stderr.strip())
    result.check_returncode()
    return json.loads(result.stdout.strip().splitlines()[-1])


def _workflow(command, scenario):
    return _ml_command(
        "src.workflow", command, "--scenario", scenario, "--run-key", _run_key()
    )


@dag(
    dag_id="ml_retraining_pipeline",
    description="Adult Income: KS drift, PyCaret, MLflow and offline HTTP A/B",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={"execution_timeout": timedelta(minutes=16)},
    tags=["adult-income", "retraining"],
)
def retraining_pipeline():
    @task
    def check_drift():
        context = get_current_context()
        conf = context["dag_run"].conf or {}
        scenario = conf.get("scenario", os.getenv("CURRENT_DATA_SCENARIO", "no_drift"))
        if scenario not in {"no_drift", "drift"}:
            raise ValueError("scenario must be no_drift or drift")
        # A first scheduled run can precede the manual baseline bootstrap.
        if not (DATA_DIR / "manifest.json").is_file():
            if context["dag_run"].run_type != "scheduled":
                raise FileNotFoundError("Run python -m src.baseline before triggering the DAG")
            return {"scenario": scenario, "should_retrain": False, "reason": "Run baseline bootstrap first"}
        result = _workflow("check-drift", scenario)
        return result | {"scenario": scenario}

    @task.branch
    def decide_retraining(drift_result):
        return "train_automl" if drift_result["should_retrain"] else "no_retraining_needed"

    @task
    def no_retraining_needed(drift_result):
        LOG.info("No retraining: %s", drift_result)

    @task
    def train_automl(drift_result):
        _workflow("train-automl", drift_result["scenario"])

    @task
    def validate_candidate(drift_result):
        _workflow("validate-candidate", drift_result["scenario"])

    @task
    def register_candidate(drift_result):
        return _workflow("register-candidate", drift_result["scenario"])

    @task.branch
    def decide_ab_test(registration):
        if registration["eligible"] and registration["candidate_version"] is not None:
            return "run_ab_test"
        return "candidate_ineligible"

    @task
    def candidate_ineligible(registration):
        LOG.info("Candidate will not enter A/B: %s", registration)

    @task(execution_timeout=timedelta(minutes=26))
    def run_ab_test(registration):
        model_args = [
            "--candidate", str(registration["candidate_version"]),
            "--production", str(registration["baseline_version"]),
            "--run-key", _run_key(),
        ]
        _ml_command("src.ab_test", "smoke", *model_args)
        _ml_command("src.ab_test", "run", *model_args, timeout=24 * 60)

    @task
    def analyze_ab_results():
        _ml_command("src.evaluate", "analyze", "--run-key", _run_key())

    @task
    def promote_or_keep_production():
        _ml_command("src.evaluate", "decide", "--run-key", _run_key())

    drift_result = check_drift()
    branch = decide_retraining(drift_result)
    train = train_automl(drift_result)
    branch >> [no_retraining_needed(drift_result), train]
    validation = validate_candidate(drift_result)
    registration = register_candidate(drift_result)
    train >> validation >> registration
    replay_branch = decide_ab_test(registration)
    replay = run_ab_test(registration)
    replay_branch >> [candidate_ineligible(registration), replay]
    replay >> analyze_ab_results() >> promote_or_keep_production()


retraining_pipeline()

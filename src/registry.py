import warnings

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import MLFLOW_TRACKING_URI, MODEL_NAME


BASELINE_EXPERIMENT = "adult_income_baseline"
AUTOML_EXPERIMENT = "adult_income_pycaret_automl"


def client():
    return MlflowClient(tracking_uri=MLFLOW_TRACKING_URI, registry_uri=MLFLOW_TRACKING_URI)


def model_versions(tracking):
    return sorted(tracking.search_model_versions(f"name = '{MODEL_NAME}'"), key=lambda row: int(row.version))


def stage_version(stage):
    versions = [int(row.version) for row in model_versions(client()) if row.current_stage == stage]
    if len(versions) > 1:
        raise RuntimeError(f"Expected a single {stage} version of {MODEL_NAME}, found {versions}")
    return versions[0] if versions else None


def tagged_version(tracking, kind, data_fingerprint=None):
    for row in model_versions(tracking):
        if row.tags.get("kind") == kind and (
            data_fingerprint is None or row.tags.get("data_fingerprint") == data_fingerprint
        ):
            return row
    return None


def add_version(tracking, run_id, tags):
    try:
        tracking.create_registered_model(MODEL_NAME)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise

    artifact_uri = tracking.get_run(run_id).info.artifact_uri
    return tracking.create_model_version(MODEL_NAME, f"{artifact_uri}/model", run_id, tags=tags)


def transition(tracking, version, stage):
    with warnings.catch_warnings():
        # The assignment explicitly demonstrates the MLflow 2.x stage API.
        warnings.filterwarnings("ignore", category=FutureWarning, message=".*transition_model_version_stage.*")
        return tracking.transition_model_version_stage(
            MODEL_NAME, str(version), stage, archive_existing_versions=True
        )


def set_tracking():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(MLFLOW_TRACKING_URI)

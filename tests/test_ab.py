"""Synthetic unit-test fixtures for routing, statistics and both registry decisions."""

from types import SimpleNamespace

import numpy as np
import pytest

import app as router
from src import evaluate, serving
from src.data import FEATURES, NUMERIC_FEATURES


class StubModel:
    classes_ = [1, 0]

    def predict(self, frame):
        assert list(frame.columns) == list(FEATURES)
        assert frame[NUMERIC_FEATURES[0]].isna().all()
        return [1]

    def predict_proba(self, frame):
        return np.array([[0.7, 0.3]])


@pytest.fixture
def api(monkeypatch, tmp_path):
    stages = {"Production": 1, "Staging": None}
    monkeypatch.setattr(router, "stage_version", stages.get)
    monkeypatch.setattr(router, "load_model", lambda version: StubModel())
    monkeypatch.setattr(router, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(serving, "LOGS_DIR", tmp_path)
    monkeypatch.setitem(router.app.config, "TESTING", True)
    return router.app.test_client(), stages


def test_traffic_validation_and_fallback(api):
    http, stages = api
    assert http.get("/health").json["status"] == "ready"
    assert http.get("/traffic").json["a_percent"] == 100
    assert http.post("/traffic", json={"a_percent": 70, "b_percent": 20}).status_code == 400
    assert http.post("/traffic", json={"a_percent": 70, "b_percent": 30}).status_code == 409
    stages["Staging"] = 2
    for a_percent in (50, 70):
        result = http.post("/traffic", json={"a_percent": a_percent, "b_percent": 100 - a_percent})
        assert result.status_code == 200 and result.json["a_percent"] == a_percent
    stages["Staging"] = None
    config = http.get("/traffic").json
    assert config["configured_a_percent"] == 70 and config["a_percent"] == 100


def test_locked_versions_and_idempotent_prediction(api):
    http, stages = api
    stages["Staging"] = 2
    config = {
        "experiment_id": "ab-unit", "a_percent": 0, "b_percent": 100, "locked": True,
        "production_version": 1, "candidate_version": 2,
    }
    assert http.post("/traffic", json=config).status_code == 200
    assert http.post("/traffic", json={**config, "a_percent": 50, "b_percent": 50}).status_code == 409
    stages.update(Production=2, Staging=None)
    assert http.post("/traffic", json=config).status_code == 200
    features = {name: None for name in FEATURES}
    payload = {"user_id": "unit-1", "request_id": "req-1", "experiment_id": "ab-unit", "features": features}
    result = http.post("/predict", json=payload)
    assert result.status_code == 200
    assert result.json["model_version"] == 2 and result.json["group"] == "B"
    assert result.json["positive_probability"] == 0.7
    assert http.post("/predict", json=payload).json == result.json
    assert http.post("/predict", json={**payload, "user_id": "other"}).status_code == 409
    assert http.post("/predict", json={**payload, "features": {**features, "income": 1}}).status_code == 400
    with serving.database(serving.prediction_log("ab-unit")) as connection:
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1


def test_significance_uses_expected_cell_counts():
    common = evaluate.accuracy_significance({"n": 100, "correct": 70}, {"n": 100, "correct": 90}, 0.05)
    sparse = evaluate.accuracy_significance({"n": 5, "correct": 2}, {"n": 5, "correct": 5}, 0.05)
    assert common["test"] == "chi-square" and common["significant"]
    assert sparse["test"] == "fisher_exact" and not sparse["significant"]


@pytest.mark.parametrize("p_value, expected_stages, promoted", [
    (0.01, {"A": "Archived", "B": "Production"}, True),
    (0.25, {"A": "Production", "B": "Archived"}, False),
])
def test_registry_decision_fixture(monkeypatch, tmp_path, p_value, expected_stages, promoted):
    stages = {"1": "Production", "2": "Staging"}
    transitions = []

    def get_model_version(name, version):
        return SimpleNamespace(current_stage=stages[version], tags={"validation_passed": "true"}, run_id=version)

    def transition_model_version_stage(name, version, stage, archive_existing_versions):
        transitions.append((version, stage, archive_existing_versions))
        stages[version] = stage
        if archive_existing_versions:
            stages["1"] = "Archived"

    registry = SimpleNamespace(
        get_model_version=get_model_version, transition_model_version_stage=transition_model_version_stage,
    )
    monkeypatch.setattr(evaluate, "client", lambda: registry)
    monkeypatch.setattr(evaluate, "stage_version", lambda stage: 1)
    monkeypatch.setattr(serving, "REPORTS_DIR", tmp_path)
    criteria = {"alpha": 0.05, "max_f1_drop": 0.02, "max_recall_drop": 0.02}
    groups = {
        "A": {"accuracy": 0.8, "recall": 0.7, "f1": 0.7, "model_version": 1},
        "B": {"accuracy": 0.85, "recall": 0.69, "f1": 0.69, "model_version": 2},
    }
    significance = {"p_value": p_value}
    serving.write_report("ab_manifest.json", {
        "experiment_id": "ab-unit", "model_versions": {"A": 1, "B": 2},
        "candidate_validation_passed": True, "promotion_criteria": criteria,
    }, "unit")
    serving.write_report("ab_results.json", {
        "experiment_id": "ab-unit", "groups": groups, "significance": significance,
        "promotion": evaluate.promotion_rule(groups, significance, True, criteria),
    }, "unit")
    result = evaluate.promote_or_keep_production("unit")
    assert result["promote"] is promoted and result["final_stages"] == expected_stages
    assert evaluate.promote_or_keep_production("unit") == result
    assert transitions == [("2", expected_stages["B"], promoted)]

"""Local Flask router for the two registered Adult Income models."""

import json
import math
import os
from datetime import datetime, timezone
from functools import lru_cache
from time import perf_counter
from uuid import uuid4

import mlflow.sklearn
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request
from mlflow.exceptions import MlflowException

from src.config import LOGS_DIR, MODEL_NAME
from src.data import FEATURES, NUMERIC_FEATURES
from src.registry import set_tracking, stage_version
from src.serving import (
    DEFAULT_EXPERIMENT,
    assignment,
    database,
    identifier,
    prediction_log,
    predictions_table,
    routing_table,
)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32_768


class Conflict(Exception):
    pass


@app.errorhandler(Conflict)
def conflict(error):
    return {"error": str(error)}, 409


@app.errorhandler(MlflowException)
def registry_error(error):
    app.logger.warning("MLflow registry request failed: %s", error)
    return {"error": "MLflow registry or model artifact is unavailable"}, 503


@lru_cache(maxsize=4)
def load_model(version):
    set_tracking()
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")


def live_models():
    return {"production_version": stage_version("Production"), "candidate_version": stage_version("Staging")}


def routing_record(experiment_id, options=None):
    with database(LOGS_DIR / "routing.sqlite3") as connection:
        routing_table(connection)
        if options is not None:
            connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM traffic WHERE experiment_id = ?", (experiment_id,)).fetchone()
        if options is None:
            return dict(row) if row is not None else None
        if row is not None and row["locked"]:
            if any(row[key] != value for key, value in options.items()):
                raise Conflict("Traffic and versions for this experiment are locked")
            return dict(row)

        models = live_models()
        if models["production_version"] is None:
            raise Conflict("Bootstrap a Production model first")
        if options["a_percent"] < 100 and models["candidate_version"] is None:
            raise Conflict("Traffic to B requires a Staging model")
        if options["locked"] and any(models[key] != options[key] for key in models):
            raise Conflict("The supplied versions must match the current Production and Staging stages")

        row = {"experiment_id": experiment_id, **options}
        connection.execute(
            """INSERT OR REPLACE INTO traffic VALUES
               (:experiment_id, :a_percent, :production_version, :candidate_version, :locked)""",
            row,
        )
        return row


def effective_traffic(experiment_id, row):
    if row is None:
        if experiment_id != DEFAULT_EXPERIMENT:
            return None
        row = {"experiment_id": experiment_id, "a_percent": 100, "locked": False}
    models = (
        {key: row[key] for key in ("production_version", "candidate_version")}
        if row["locked"]
        else live_models()
    )
    a_percent = row["a_percent"] if models["candidate_version"] is not None else 100
    return {
        "experiment_id": experiment_id,
        **models,
        "a_percent": a_percent,
        "b_percent": 100 - a_percent,
        "configured_a_percent": row["a_percent"],
        "locked": bool(row["locked"]),
    }


def traffic_options(body):
    a_percent = body.get("a_percent")
    b_percent = body.get("b_percent")
    if (
        type(a_percent) is not int or type(b_percent) is not int
        or not 0 <= a_percent <= 100 or not 0 <= b_percent <= 100
        or a_percent + b_percent != 100
    ):
        raise ValueError("a_percent and b_percent must be integers between 0 and 100 that sum to 100")
    locked = body.get("locked", False)
    production_version = body.get("production_version")
    candidate_version = body.get("candidate_version")
    if type(locked) is not bool:
        raise ValueError("locked must be a boolean")
    if locked:
        if body.get("experiment_id", DEFAULT_EXPERIMENT) == DEFAULT_EXPERIMENT:
            raise ValueError("Use a dedicated experiment ID for locked traffic")
        if any(type(version) is not int or version < 1 for version in (production_version, candidate_version)):
            raise ValueError("Locked traffic requires positive Production and Staging model versions")
    elif production_version is not None or candidate_version is not None:
        raise ValueError("Explicit versions require locked traffic")
    return {
        "a_percent": a_percent,
        "locked": locked,
        "production_version": production_version,
        "candidate_version": candidate_version,
    }


def feature_frame(features):
    if not isinstance(features, dict) or set(features) != set(FEATURES):
        raise ValueError("features must contain exactly these fields: " + ", ".join(FEATURES))
    for name in FEATURES:
        value = features[name]
        if value is None:
            continue
        if name in NUMERIC_FEATURES:
            try:
                valid = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"{name} must be a finite number or null")
        elif not isinstance(value, str):
            raise ValueError(f"{name} must be a string or null")

    return pd.DataFrame({
        name: pd.Series(
            [np.nan if features[name] is None else features[name]],
            dtype="float64" if name in NUMERIC_FEATURES else "object",
        )
        for name in FEATURES
    })


def prediction_response(row, user_id, features_json):
    if row["user_id"] != user_id or row["features_json"] != features_json:
        raise Conflict("This request_id already has a different user or feature payload")
    return {
        "request_id": row["request_id"],
        "experiment_id": row["experiment_id"],
        "group": row["group_name"],
        "model_version": row["model_version"],
        "prediction": row["prediction"],
        "positive_probability": row["positive_probability"],
        "latency_ms": row["latency_ms"],
    }


@app.get("/health")
def health():
    models = live_models()
    return {
        "status": "ready" if models["production_version"] is not None else "waiting_for_baseline",
        "production_version": models["production_version"],
        "staging_version": models["candidate_version"],
    }


@app.route("/traffic", methods=["GET", "POST"])
def traffic():
    try:
        if request.method == "POST":
            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                raise ValueError("A JSON object is required")
            experiment_id = identifier(body.get("experiment_id", DEFAULT_EXPERIMENT))
            row = routing_record(experiment_id, traffic_options(body))
        else:
            experiment_id = identifier(request.args.get("experiment_id", DEFAULT_EXPERIMENT))
            row = routing_record(experiment_id)
    except ValueError as error:
        return {"error": str(error)}, 400
    config = effective_traffic(experiment_id, row)
    return config if config is not None else ({"error": "Unknown experiment"}, 404)


@app.post("/predict")
def predict():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValueError("A JSON object is required")
        if set(body) - {"request_id", "experiment_id", "user_id", "features"}:
            raise ValueError("Unexpected request fields")
        experiment_id = identifier(body.get("experiment_id", DEFAULT_EXPERIMENT))
        request_id = identifier(body.get("request_id", uuid4().hex))
        user_id = identifier(body.get("user_id"))
        features = body.get("features")
        frame = feature_frame(features)
    except ValueError as error:
        return {"error": str(error)}, 400

    config = effective_traffic(experiment_id, routing_record(experiment_id))
    if config is None:
        return {"error": "Unknown experiment"}, 404
    features_json = json.dumps(features, sort_keys=True, ensure_ascii=False, allow_nan=False)
    log_path = prediction_log(experiment_id)
    with database(log_path) as connection:
        predictions_table(connection)
        previous = connection.execute("SELECT * FROM predictions WHERE request_id = ?", (request_id,)).fetchone()
    if previous is not None:
        return prediction_response(previous, user_id, features_json)

    group = assignment(user_id, config["a_percent"])
    version = config["production_version"] if group == "A" else config["candidate_version"]
    if version is None:
        return {"error": "No serving model has been registered"}, 503

    model = load_model(version)
    start = perf_counter()
    prediction = int(model.predict(frame)[0])
    positive_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(frame)[0, positive_index])
    latency_ms = (perf_counter() - start) * 1000
    timestamp = datetime.now(timezone.utc).isoformat()
    with database(log_path) as connection:
        connection.execute(
            """INSERT OR IGNORE INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (request_id, user_id, timestamp, experiment_id, group, version,
             features_json, prediction, probability, latency_ms),
        )
        row = connection.execute("SELECT * FROM predictions WHERE request_id = ?", (request_id,)).fetchone()
        return prediction_response(row, user_id, features_json)


@app.get("/")
def home():
    experiment_id = request.args.get("experiment_id", DEFAULT_EXPERIMENT)
    try:
        identifier(experiment_id)
    except ValueError as error:
        return {"error": str(error)}, 400
    config = effective_traffic(experiment_id, routing_record(experiment_id))
    if config is None:
        return {"error": "Unknown experiment"}, 404
    recent = None
    if prediction_log(experiment_id).exists():
        with database(prediction_log(experiment_id)) as connection:
            predictions_table(connection)
            recent = connection.execute("SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 1").fetchone()
    return render_template_string("""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Flask A/B · Adult Income</title>
<style>
body{font:18px system-ui;color:#17233a;background:#edf2f7;max-width:760px;margin:6vh auto;padding:0 20px}
main{background:white;border:1px solid #d5dfeb;border-radius:12px;padding:24px 32px}
table{width:100%;border-collapse:collapse;text-align:left}th,td{padding:10px;border-bottom:1px solid #e3eaf3}
code{overflow-wrap:anywhere} button{padding:8px 12px;color:#0b2947;background:#e1edf9;border:1px solid #aec5dd;border-radius:6px;cursor:pointer}
</style>
<main><h1>Маршрутизация Flask A/B</h1><p>Эксперимент <code>{{ config.experiment_id }}</code></p>
<table><thead><tr><th>Группа</th><th>Версия MLflow</th><th>Трафик</th></tr></thead>
<tbody><tr><td>A</td><td>{{ config.production_version or '—' }}</td><td>{{ config.a_percent }}%</td></tr>
<tr><td>B</td><td>{{ config.candidate_version or '—' }}</td><td>{{ config.b_percent }}%</td></tr></tbody></table>
{% if config.locked %}<p>Версии и доли зафиксированы.</p>
{% else %}<p><button onclick="split(50)">50 / 50</button> <button onclick="split(70)">70 / 30</button></p><p id="status" role="status"></p>{% endif %}
{% if recent %}<h2>Последний прогноз</h2><p><code>{{ recent.request_id }}</code></p>
<p>Группа {{ recent.group_name }} · версия {{ recent.model_version }} · класс {{ recent.prediction }} · P(class=1) {{ '%.4f'|format(recent.positive_probability) }}</p>{% endif %}
<p><a href="/traffic?experiment_id={{ config.experiment_id }}">Конфигурация API</a></p></main>
<script>
async function split(a) {
  const res = await fetch('/traffic', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({experiment_id:{{ config.experiment_id|tojson }}, a_percent:a, b_percent:100-a})});
  if (res.ok) location.reload();
  else document.getElementById('status').textContent = (await res.json()).error;
}
</script></html>""", config=config, recent=recent)


if __name__ == "__main__":
    app.run(host=os.getenv("FLASK_HOST", "127.0.0.1"), port=int(os.getenv("FLASK_PORT", "8000")))

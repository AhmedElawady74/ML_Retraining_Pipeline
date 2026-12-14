"""Send the held-out Adult Income rows to the running Flask API."""

import argparse
import hashlib
import json
import os
from uuid import uuid4

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.stats import binomtest
from urllib3.util.retry import Retry

from src.config import MODEL_NAME, SEED, read_json, write_json
from src.data import FEATURES, ROW_ID, TARGET, fingerprint, read_split
from src.registry import client
from src.serving import assignment, prediction_log, report_path, truth_log, write_atomic, write_report


FLASK_API_URL = os.getenv("FLASK_API_URL", "http://127.0.0.1:8000").rstrip("/")
SMOKE_SAMPLE_SIZE = 120


def promotion_criteria():
    tolerance = float(os.getenv("AB_MAX_METRIC_DROP", "0.02"))
    if not 0 <= tolerance <= 1:
        raise ValueError("AB_MAX_METRIC_DROP must be between 0 and 1")
    return {"alpha": 0.05, "max_f1_drop": tolerance, "max_recall_drop": tolerance}


def http_session():
    session = requests.Session()
    retry = Retry(
        total=2, backoff_factor=0.25, status_forcelist=(502, 503, 504),
        allowed_methods={"GET", "POST"},
    )
    session.mount(FLASK_API_URL + "/", HTTPAdapter(max_retries=retry))
    return session


def api_json(session, method, endpoint, payload=None):
    response = session.request(method, FLASK_API_URL + endpoint, json=payload, timeout=(5, 120))
    if not response.ok:
        raise RuntimeError(f"Flask {method} {endpoint} returned {response.status_code}: {response.text[:400]}")
    return response.json()


def version_pair(session, production_version, candidate_version):
    if production_version is None or candidate_version is None:
        health = api_json(session, "GET", "/health")
        if production_version is None:
            production_version = health["production_version"]
        if candidate_version is None:
            candidate_version = health["staging_version"]
    if production_version is None or candidate_version is None or production_version == candidate_version:
        raise RuntimeError("The replay needs two distinct registered versions in Production and Staging")
    return {"A": int(production_version), "B": int(candidate_version)}


def feature_rows(frame):
    values = frame[FEATURES].astype(object)
    return values.where(pd.notna(values), None).to_dict(orient="records")


def send_record(session, experiment_id, request_id, user_id, features, a_percent, versions):
    result = api_json(session, "POST", "/predict", {
        "experiment_id": experiment_id,
        "request_id": request_id,
        "user_id": user_id,
        "features": features,
    })
    expected_group = assignment(user_id, a_percent)
    if (
        result["request_id"] != request_id or result["experiment_id"] != experiment_id
        or result["group"] != expected_group or result["model_version"] != versions[expected_group]
    ):
        raise RuntimeError(f"Flask returned an unexpected assignment for {request_id}: {result}")
    return result


def smoke_test(candidate_version=None, production_version=None, run_key=None):
    existing = report_path("traffic_smoke.json", run_key)
    if run_key is not None and existing.exists():
        previous = read_json(existing)
        if previous["model_versions"] == {"A": production_version, "B": candidate_version}:
            return previous

    frame = read_split("validation").head(SMOKE_SAMPLE_SIZE)
    records = feature_rows(frame)
    smoke_key = hashlib.sha256(f"{run_key or uuid4().hex}".encode()).hexdigest()[:16]
    experiment_id = f"smoke-{smoke_key}"
    splits = []
    with http_session() as session:
        versions = version_pair(session, production_version, candidate_version)
        for a_percent in (50, 70):
            traffic = api_json(session, "POST", "/traffic", {
                "experiment_id": experiment_id, "a_percent": a_percent, "b_percent": 100 - a_percent,
            })
            counts = {"A": 0, "B": 0}
            example = None
            for index, features in enumerate(records):
                result = send_record(
                    session, experiment_id, f"{experiment_id}-{a_percent}-{index}", f"smoke-user-{index}",
                    features, a_percent, versions,
                )
                counts[result["group"]] += 1
                if example is None or example["group"] != "B":
                    example = result
            p_value = float(binomtest(counts["A"], len(records), p=a_percent / 100).pvalue)
            if p_value < 0.001:
                raise RuntimeError(f"Traffic counts are inconsistent with the requested split: {counts}")
            splits.append({"traffic": traffic, "counts": counts, "binomial_p_value": p_value, "example": example})
    result = {"experiment_id": experiment_id, "model_versions": versions, "splits": splits}
    write_report("traffic_smoke.json", result, run_key)
    return result


def run_ab_test(candidate_version=None, production_version=None, run_key=None):
    criteria = promotion_criteria()
    frame = read_split("ab")
    data_sha256 = fingerprint("ab")
    with http_session() as session:
        versions = version_pair(session, production_version, candidate_version)
        experiment_key = f"{run_key}:{SEED}:{versions['A']}:{versions['B']}:{data_sha256}"
        experiment_id = "ab-" + hashlib.sha256(experiment_key.encode()).hexdigest()[:20]
        existing = report_path("ab_manifest.json", run_key)
        if existing.exists():
            previous = read_json(existing)
            if previous["experiment_id"] == experiment_id:
                if previous["promotion_criteria"] != criteria:
                    raise RuntimeError("The replay already has fixed promotion criteria")
                if prediction_log(experiment_id).exists() and truth_log(experiment_id).exists():
                    return previous
        candidate = client().get_model_version(MODEL_NAME, str(versions["B"]))
        if str(candidate.tags.get("validation_passed", "")).lower() != "true":
            raise RuntimeError("The registered candidate has no passing validation tag")

        policy_path = truth_log(experiment_id).with_suffix(".policy.json")
        if policy_path.exists() and read_json(policy_path) != criteria:
            raise RuntimeError("A previously started replay has fixed promotion criteria")
        write_json(policy_path, criteria)
        traffic = api_json(session, "POST", "/traffic", {
            "experiment_id": experiment_id, "a_percent": 50, "b_percent": 50,
            "locked": True, "production_version": versions["A"], "candidate_version": versions["B"],
        })
        labels = []
        for row_id, label, features in zip(frame[ROW_ID], frame[TARGET], feature_rows(frame), strict=True):
            user_id = f"row-{row_id}"
            request_id = f"{experiment_id}-{user_id}"
            send_record(session, experiment_id, request_id, user_id, features, traffic["a_percent"], versions)
            labels.append({"request_id": request_id, "ground_truth": int(label)})

    write_atomic(truth_log(experiment_id), pd.DataFrame(labels).to_csv(index=False).encode())
    manifest = {
        "experiment_id": experiment_id,
        "data_sha256": data_sha256,
        "seed": SEED,
        "assignment": "blake2b-64(seed:user_id)",
        "n": len(labels),
        "model_versions": versions,
        "candidate_validation_passed": True,
        "promotion_criteria": criteria,
        "traffic": traffic,
    }
    write_report("ab_manifest.json", manifest, run_key)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "smoke"))
    parser.add_argument("--candidate", type=int)
    parser.add_argument("--production", type=int)
    parser.add_argument("--run-key")
    args = parser.parse_args()
    action = run_ab_test if args.action == "run" else smoke_test
    print(json.dumps(action(args.candidate, args.production, args.run_key)))


if __name__ == "__main__":
    main()

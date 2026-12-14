"""Traffic configuration and prediction logs shared by Flask and replay."""

import hashlib
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.config import LOGS_DIR, REPORTS_DIR, SEED, write_json


DEFAULT_EXPERIMENT = "demo"


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise ValueError("IDs must contain 1–128 letters, digits, dots, underscores or dashes")
    return value


def assignment(user_id, a_percent):
    token = f"{SEED}:{user_id}".encode()
    bucket = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "big")
    return "A" if bucket * 100 < a_percent * 2**64 else "B"


@contextmanager
def database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as connection, connection:
        connection.row_factory = sqlite3.Row
        yield connection


def routing_table(connection):
    connection.execute(
        """CREATE TABLE IF NOT EXISTS traffic (
            experiment_id TEXT PRIMARY KEY, a_percent INTEGER NOT NULL,
            production_version INTEGER, candidate_version INTEGER, locked INTEGER NOT NULL
        )"""
    )


def predictions_table(connection):
    connection.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
            request_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, timestamp TEXT NOT NULL,
            experiment_id TEXT NOT NULL, group_name TEXT NOT NULL, model_version INTEGER NOT NULL,
            features_json TEXT NOT NULL, prediction INTEGER NOT NULL,
            positive_probability REAL NOT NULL, latency_ms REAL NOT NULL
        )"""
    )


def prediction_log(experiment_id):
    return LOGS_DIR / f"predictions-{identifier(experiment_id)}.sqlite3"


def truth_log(experiment_id):
    return LOGS_DIR / f"truth-{identifier(experiment_id)}.csv"


def report_path(filename, run_key=None):
    if run_key is None:
        return REPORTS_DIR / filename
    return REPORTS_DIR / "runs" / identifier(run_key) / filename


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        pending.write(data)
    temporary = Path(pending.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_report(filename, data, run_key=None):
    paths = [report_path(filename, run_key)]
    if run_key is not None:
        paths.append(report_path(filename))
    if isinstance(data, dict):
        for path in paths:
            write_json(path, data)
        return
    if isinstance(data, str):
        data = data.encode("utf-8")
    for path in paths:
        write_atomic(path, data)

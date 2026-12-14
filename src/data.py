"""Fetch OpenML Adult v2 and sample disjoint splits by source row ID."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from src.config import DATA_DIR, REPORTS_DIR, SEED, read_json, write_json


ROW_ID = "row_id"
TARGET = "income"
LABELS = {"<=50K": 0, ">50K": 1}
FEATURES = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country",
]
NUMERIC_FEATURES = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_FEATURES = [name for name in FEATURES if name not in NUMERIC_FEATURES]
SPLIT_SIZES = {"initial": 8000, "no_drift": 4000, "validation": 4000, "ab": 10000, "drift": 6000}
FEATURE_DTYPES = dict.fromkeys(NUMERIC_FEATURES, "float64") | dict.fromkeys(CATEGORICAL_FEATURES, "object")
MANIFEST_PATH = DATA_DIR / "manifest.json"


def split_path(name):
    if name not in SPLIT_SIZES:
        raise ValueError(f"Unknown split {name!r}")
    return DATA_DIR / "splits" / f"{name}.csv"


def read_split(name):
    return pd.read_csv(split_path(name), dtype=FEATURE_DTYPES | {ROW_ID: "int64", TARGET: "int64"})


def fingerprint(name):
    # Hash records in canonical source-ID order, so a reordered file remains the same data version.
    rows = read_split(name).sort_values(ROW_ID)
    contents = rows[[ROW_ID, *FEATURES, TARGET]].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(contents.encode("utf-8")).hexdigest()


def download_adult():
    data = fetch_openml("adult", version=2, as_frame=True, data_home=DATA_DIR / "openml")
    if list(data.data.columns) != FEATURES or len(data.data) != 48_842:
        raise ValueError("OpenML returned unexpected Adult v2 columns or row count")
    labels = data.target.astype(str).str.strip().str.rstrip(".").map(LABELS)
    if labels.isna().any():
        raise ValueError(f"Unexpected Adult labels: {list(data.target.unique())}")

    rows = data.data.astype(FEATURE_DTYPES)
    rows[CATEGORICAL_FEATURES] = rows[CATEGORICAL_FEATURES].replace("?", np.nan)
    rows.insert(0, ROW_ID, np.arange(len(rows)))
    rows[TARGET] = labels.astype("int64")
    return rows, {name: str(dtype) for name, dtype in data.frame.dtypes.items()}


def split_adult(rows):
    rng = np.random.default_rng(SEED)
    shuffled = rows.iloc[rng.permutation(len(rows))]
    splits = {}
    start = 0
    for name in ("initial", "no_drift", "validation", "ab"):
        stop = start + SPLIT_SIZES[name]
        splits[name] = shuffled.iloc[start:stop]
        start = stop

    pool = shuffled.iloc[start:]
    older, younger = pool[pool["age"] >= 50].head(4000), pool[pool["age"] < 50].head(2000)
    drift = pd.concat([older, younger])
    splits["drift"] = drift.iloc[rng.permutation(len(drift))]

    selected_ids = pd.concat(splits.values())[ROW_ID]
    if selected_ids.duplicated().any() or {name: len(split) for name, split in splits.items()} != SPLIT_SIZES:
        raise ValueError("Adult split sizes or disjointness do not match the fixed sampling policy")
    return splits


def prepare_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists() and all(split_path(name).exists() for name in SPLIT_SIZES):
        manifest = read_json(MANIFEST_PATH)
        if manifest.get("seed") != SEED:
            raise ValueError("Existing data were generated with another SEED. Use a fresh DATA_DIR.")
    else:
        rows, source_dtypes = download_adult()
        splits = split_adult(rows)
        manifest = {
            "dataset": "OpenML Adult version 2 (1590)",
            "source_rows": len(rows),
            "seed": SEED,
            "labels": LABELS,
            "source_dtypes": source_dtypes,
            "feature_dtypes": FEATURE_DTYPES,
            "disjoint_source_row_ids": True,
            "drift_sampling": {"age_gte_50": 4000, "age_lt_50": 2000},
            "splits": {},
        }
        for name, split in splits.items():
            path = split_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            split.to_csv(path, index=False)
            manifest["splits"][name] = {
                "rows": len(split),
                "positive_count": int(split[TARGET].sum()),
                "age_mean": float(split["age"].mean()),
                "age_median": float(split["age"].median()),
                "fingerprint": fingerprint(name),
            }
        write_json(MANIFEST_PATH, manifest)
    write_json(REPORTS_DIR / "data_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(prepare_data(), ensure_ascii=False))

from scipy.stats import ks_2samp

from src.config import KS_THRESHOLD
from src.data import fingerprint, read_split


def compare_age(reference, current, threshold=KS_THRESHOLD):
    if not 0 < threshold < 1:
        raise ValueError("KS threshold must be between 0 and 1")
    reference, current = reference.dropna(), current.dropna()
    if reference.empty or current.empty:
        raise ValueError("KS test requires observed ages in both samples")
    test = ks_2samp(reference, current, alternative="two-sided", method="asymp")
    return {
        "feature": "age",
        "ks_statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "reference_n": len(reference),
        "current_n": len(current),
        "reference_age_mean": float(reference.mean()),
        "current_age_mean": float(current.mean()),
        "reference_age_median": float(reference.median()),
        "current_age_median": float(current.median()),
        "threshold": threshold,
        "drift_detected": bool(test.statistic > threshold),
    }


def check_drift(scenario):
    if scenario not in ("no_drift", "drift"):
        raise ValueError(f"Unknown monitoring scenario {scenario!r}")
    return {
        "scenario": scenario,
        "fingerprint": fingerprint(scenario),
        **compare_age(read_split("initial")["age"], read_split(scenario)["age"]),
    }

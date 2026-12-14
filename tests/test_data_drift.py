import numpy as np
import pandas as pd

from src.data import ROW_ID, SPLIT_SIZES, TARGET, split_adult
from src.drift import compare_age


def test_split_policy_preserves_source_records_and_labels():
    # Synthetic fixture to check sampling invariants without downloading data in pytest.
    rows = pd.DataFrame({ROW_ID: np.arange(48_842)})
    rows["age"] = 18 + rows[ROW_ID] % 60
    rows[TARGET] = rows[ROW_ID] % 2
    splits = split_adult(rows)

    assert {name: len(split) for name, split in splits.items()} == SPLIT_SIZES
    selected = pd.concat(splits.values())
    assert selected[ROW_ID].is_unique
    assert selected[TARGET].equals(rows.loc[selected[ROW_ID], TARGET])
    assert int((splits["drift"]["age"] >= 50).sum()) == 4000
    for name, split in split_adult(rows).items():
        assert split.equals(splits[name])


def test_ks_branch_compares_statistic_to_threshold():
    reference = pd.Series(np.arange(2000, dtype=float))
    shifted = reference + 100
    small_change = compare_age(reference, shifted, threshold=0.15)
    assert 0.04 < small_change["ks_statistic"] < 0.06
    assert small_change["p_value"] < 0.05
    assert not small_change["drift_detected"]

    large_change = compare_age(reference, reference + 400, threshold=0.15)
    assert large_change["ks_statistic"] > 0.15
    assert large_change["drift_detected"]

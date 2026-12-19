"""Leakage tests for src/features/build_features.py.

Method: build the gold frame on a slice of real silver data, then rebuild on
the same slice cut off at several timestamps (including one just after a
weekend gap). Every non-label column must be identical for rows up to the cut —
leak-free features depend only on past/current bars. Labels (target_*) are
compared only for rows whose t+4 exists in the truncated data. A deliberately
leaky feature must fail, proving the test can catch leakage.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.build_features import build_features

SILVER = "data/clean/eurusd_m15.parquet"
SLICE_N = 20_000
LABELS = ("target_ret_4", "target_z", "target_class", "target_dir")

pytestmark = pytest.mark.skipif(
    not Path(SILVER).exists(),
    reason="silver data not present (gitignored): run "
           "src/ingestion/download_dukascopy.py then src/validation/merge_raw.py")


def load_slice() -> pd.DataFrame:
    """First SLICE_N rows of the silver file, prepped exactly like main()."""
    return pd.read_parquet(SILVER).iloc[:SLICE_N].dropna().reset_index(drop=True)


@pytest.fixture(scope="module")
def full_gold():
    """(silver slice, gold frame) built once for the whole test module."""
    df = load_slice()
    return df, build_features(df)


@pytest.fixture(scope="module")
def cutoffs(full_gold):
    """Cut-off row positions: one right after the first weekend gap, a few more."""
    df, _ = full_gold
    dt = df["timestamp"] - df["timestamp"].shift()
    gap_idx = np.flatnonzero(dt.notna().values & (dt != pd.Timedelta(minutes=15)).values)
    assert len(gap_idx) >= 1, "the slice contains no gap bar"
    g = int(gap_idx[0])
    picks = {g + 2, g + 50, g + 200, 12_000, len(df) - 5}
    return sorted(p for p in picks if 0 <= p < len(df))


def cut_at(df: pd.DataFrame, idx: int) -> pd.DataFrame:
    """Slice truncated at the timestamp of row idx, prepped exactly like main()."""
    ts = df["timestamp"].iloc[idx]
    return df[df["timestamp"] <= ts].dropna().reset_index(drop=True)


def diff_cols(full, part, cols):
    """Columns where the truncated build differs from the full build."""
    n = len(part)
    return [c for c in cols if not part[c].equals(full[c].iloc[:n])]


def test_features_identical_up_to_each_cutoff(full_gold, cutoffs):
    df, gold = full_gold
    compare_cols = [c for c in gold.columns if c not in LABELS]  # features + timestamp
    for idx in cutoffs:
        part = build_features(cut_at(df, idx))
        n = len(part)
        bad = diff_cols(gold, part, compare_cols)
        assert bad == [], (
            f"cutoff at {df['timestamp'].iloc[idx]} changes these columns: {bad}")
        n_lab = max(n - 4, 0)  # rows whose t+4 exists in the truncated data
        for lab in LABELS:
            assert part[lab].iloc[:n_lab].equals(gold[lab].iloc[:n_lab]), (
                f"cutoff at {df['timestamp'].iloc[idx]} changes label {lab}")


def test_leaky_feature_is_caught(full_gold, cutoffs):
    """Sanity check: a deliberately leaky feature must make the comparison fail."""
    df, gold = full_gold
    leaky_full = gold.copy()
    leaky_full["leaky_ret1"] = np.log(df["bid_close"].shift(-1) / df["bid_close"])
    idx = cutoffs[0]
    part_df = cut_at(df, idx)
    leaky_part = build_features(part_df)
    leaky_part["leaky_ret1"] = np.log(part_df["bid_close"].shift(-1) / part_df["bid_close"])
    bad = diff_cols(leaky_full, leaky_part, ["leaky_ret1"])
    assert "leaky_ret1" in bad, "the deliberately leaky feature was NOT caught"


@pytest.fixture(scope="module")
def slice2_gold():
    """Second slice: 2021-10-01 .. 2022-03-01, crossing the 2022-01-01 boundary."""
    df = pd.read_parquet(SILVER)
    m = ((df["timestamp"] >= pd.Timestamp("2021-10-01", tz="UTC"))
         & (df["timestamp"] <= pd.Timestamp("2022-03-01", tz="UTC")))
    df = df[m].dropna().reset_index(drop=True)
    return df, build_features(df)


@pytest.fixture(scope="module")
def slice2_cutoffs(slice2_gold):
    df, _ = slice2_gold
    t = df["timestamp"]
    dt = t - t.shift()
    gap_idx = np.flatnonzero(dt.notna().values & (dt != pd.Timedelta(minutes=15)).values)
    assert len(gap_idx) >= 1, "second slice contains no gap bar"
    b = int(np.flatnonzero((t < pd.Timestamp("2022-01-01", tz="UTC")).to_numpy())[-1])
    picks = {b, b + 1, int(gap_idx[0]) + 2, len(df) // 2}
    return sorted(p for p in picks if 0 <= p < len(df))


def test_no_lookahead_slice2(slice2_gold, slice2_cutoffs):
    """Same no-look-ahead check on a slice crossing 2022-01-01."""
    df, gold = slice2_gold
    compare_cols = [c for c in gold.columns if c not in LABELS]
    for idx in slice2_cutoffs:
        part = build_features(cut_at(df, idx))
        n = len(part)
        bad = diff_cols(gold, part, compare_cols)
        assert bad == [], f"cutoff at {df['timestamp'].iloc[idx]} changes: {bad}"
        n_lab = max(n - 4, 0)
        for lab in LABELS:
            assert part[lab].iloc[:n_lab].equals(gold[lab].iloc[:n_lab]), (
                f"cutoff at {df['timestamp'].iloc[idx]} changes label {lab}")

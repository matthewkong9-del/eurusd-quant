"""Tests for the timestamp-based split (DECISIONS.md Section 3)."""
from pathlib import Path

import pandas as pd
import pytest

from datasets.split import PERIODS, PURGE, timestamp_split

GOLD = "data/features/eurusd_m15_gold.parquet"

pytestmark = pytest.mark.skipif(
    not Path(GOLD).exists(),
    reason="gold data not present (gitignored): run the ingestion, validation "
           "and src/features/build_features.py steps first")


@pytest.fixture(scope="module")
def split():
    df = pd.read_parquet(GOLD)
    parts, purge_counts = timestamp_split(df)
    return df, parts, purge_counts


def test_periods_disjoint(split):
    _, parts, _ = split
    names = [n for n, _, _ in PERIODS]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (set(parts[names[i]].index) & set(parts[names[j]].index)), (
                f"{names[i]} and {names[j]} share rows")


def test_periods_chronological(split):
    _, parts, _ = split
    names = [n for n, _, _ in PERIODS]
    for i in range(len(names) - 1):
        assert parts[names[i]]["timestamp"].max() < parts[names[i + 1]]["timestamp"].min(), (
            f"{names[i]} is not entirely before {names[i + 1]}")


def test_periods_respect_boundary_dates(split):
    _, parts, _ = split
    for name, start, end in PERIODS:
        p = parts[name]
        if start is not None:
            assert (p["timestamp"] >= start).all(), f"{name} contains rows before {start}"
        if end is not None:
            assert (p["timestamp"] <= end).all(), f"{name} contains rows after {end}"


def test_no_label_crosses_boundary(split):
    _, parts, _ = split
    for (name_a, _, _), (name_b, start_b, _) in zip(PERIODS, PERIODS[1:]):
        label_ends = parts[name_a]["timestamp"] + pd.Timedelta(minutes=60)
        n_cross = int((label_ends >= start_b).sum())
        assert n_cross == 0, f"{n_cross} {name_a} labels look into {name_b}"


def test_purge_counts_reported_and_match(split):
    df, _, purge_counts = split
    ts = df["timestamp"]
    keys = set()
    for (name_a, start_a, end_a), (name_b, start_b, _) in zip(PERIODS, PERIODS[1:]):
        m = pd.Series(True, index=df.index)
        if start_a is not None:
            m &= ts >= start_a
        if end_a is not None:
            m &= ts <= end_a
        expected = int((m & (ts + PURGE >= start_b)).sum())
        key = f"{name_a}->{name_b}"
        keys.add(key)
        assert purge_counts[key] == expected, f"{key}: got {purge_counts[key]}, expected {expected}"
    assert set(purge_counts) == keys, "purge_counts has unexpected keys"


def test_union_of_periods_and_purged_equals_all_rows(split):
    df, parts, _ = split
    assigned = set()
    for p in parts.values():
        assigned |= set(p.index)
    missing = df.index.difference(pd.Index(assigned))
    # every unassigned row must satisfy the purge condition for its period
    ts = df["timestamp"]
    expected_purged = pd.Series(False, index=df.index)
    for (name_a, start_a, end_a), (name_b, start_b, _) in zip(PERIODS, PERIODS[1:]):
        m = pd.Series(True, index=df.index)
        if start_a is not None:
            m &= ts >= start_a
        if end_a is not None:
            m &= ts <= end_a
        expected_purged |= m & (ts + PURGE >= start_b)
    assert set(missing) == set(df.index[expected_purged]), (
        f"{len(missing)} rows are neither in a period nor purged")

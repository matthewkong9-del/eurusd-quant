"""Timestamp-based chronological splits with purging for the 4-bar label horizon.

Dates from DECISIONS.md Section 3 (UTC, rows assigned by timestamp, never by
row count).
"""
import pandas as pd

PERIODS = [
    ("train",       None,                                         pd.Timestamp("2021-12-31 23:45", tz="UTC")),
    ("validation",  pd.Timestamp("2022-01-01 00:00", tz="UTC"),   pd.Timestamp("2023-12-31 23:45", tz="UTC")),
    ("calibration", pd.Timestamp("2024-01-01 00:00", tz="UTC"),   pd.Timestamp("2024-12-31 23:45", tz="UTC")),
    ("test",        pd.Timestamp("2025-01-01 00:00", tz="UTC"),   None),
]

PURGE = pd.Timedelta(minutes=75)  # 60-min label horizon + one 15-min bar margin


def timestamp_split(df: pd.DataFrame):
    """Return (parts, purge_counts).

    parts maps each period name to its rows, assigned by timestamp (UTC).
    At every boundary followed by another period, rows whose timestamp + 75
    minutes reaches the next period's start are purged: their 4-bar label
    would look across the boundary. Purged rows belong to no period.
    """
    ts = df["timestamp"]
    in_period = {}
    for name, start, end in PERIODS:
        m = pd.Series(True, index=df.index)
        if start is not None:
            m &= ts >= start
        if end is not None:
            m &= ts <= end
        in_period[name] = m

    purge_counts = {}
    for (name_a, _, _), (name_b, start_b, _) in zip(PERIODS, PERIODS[1:]):
        cross = in_period[name_a] & (ts + PURGE >= start_b)
        purge_counts[f"{name_a}->{name_b}"] = int(cross.sum())
        in_period[name_a] &= ~cross

    parts = {name: df[in_period[name]] for name, _, _ in PERIODS}
    return parts, purge_counts

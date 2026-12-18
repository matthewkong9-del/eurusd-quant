"""Chronological splits with purging for the 4-bar label horizon."""
import pandas as pd

HORIZON = 4
PURGE_BARS = HORIZON + 1  # 5 bars gap to prevent overlapping-label leakage


def chronological_split(df: pd.DataFrame, train_frac=0.6, val_frac=0.2):
    """Return (train, val, calib, test) index ranges with purge gaps between blocks."""
    n = len(df)
    t_end = int(n * train_frac)
    v_end = int(n * (train_frac + val_frac))
    c_end = int(n * (train_frac + val_frac + 0.1))
    p = PURGE_BARS
    return {
        "train": df.iloc[:t_end],
        "val":   df.iloc[t_end + p : v_end],
        "calib": df.iloc[v_end + p : c_end],
        "test":  df.iloc[c_end + p :],
    }

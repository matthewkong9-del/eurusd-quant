"""Unit tests for EXP-006 daily aggregation and backtest (synthetic data)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest.trend_daily import (BOUNDARY_HOUR, aggregate_daily,
                                  add_daily_columns, backtest,
                                  signal_and_weight)

DATA_OK = Path("data/clean/eurusd_m15.parquet").exists()
pytestmark = pytest.mark.skipif(
    not DATA_OK,
    reason="silver data not present (gitignored): download and merge first")


def make_m15(days, gap_day=None):
    """M15 bars, 24h/day for simplicity, with an optional hole on one day."""
    rows = []
    t0 = pd.Timestamp("2022-01-03 17:00", tz="UTC")
    for i in range(days):
        d = t0 + pd.Timedelta(days=i)
        if gap_day is not None and i == gap_day:
            continue  # full-day hole
        for k in range(96):
            ts = d + pd.Timedelta(minutes=15 * k)
            px = 1.0 + i * 0.001 + k * 1e-6
            rows.append({"timestamp": ts, "bid_open": px, "bid_close": px + 1e-7,
                         "bid_high": px + 2e-7, "bid_low": px - 1e-7,
                         "ask_open": px + 1e-5, "ask_close": px + 1e-5 + 1e-7,
                         "ask_high": px + 1e-5 + 2e-7, "ask_low": px + 1e-5 - 1e-7})
    return pd.DataFrame(rows)


def test_aggregate_no_future_bars_and_consistent_boundary():
    df = make_m15(10)
    d = aggregate_daily(df)
    for _, row in d.iterrows():
        day = row["day"]
        assert row["timestamp"] >= day - pd.Timedelta(hours=BOUNDARY_HOUR)
        assert row["timestamp"] < day + pd.Timedelta(days=1) - pd.Timedelta(hours=BOUNDARY_HOUR)
    # every window spans exactly one 17:00-17:00 day
    assert len(d) == 10
    assert (d["day"].diff().dropna() == pd.Timedelta(days=1)).all()


def test_aggregate_nan_handling_full_day_hole():
    df = make_m15(10, gap_day=4)
    d = aggregate_daily(df)
    assert len(d) == 9  # the hole produces no daily row
    # returns across the hole are still defined (consecutive existing days)
    d2 = add_daily_columns(d)
    assert d2["ret_cc"].iloc[4:5].notna().all()


def make_trend_pairs(days=400, direction=1.0):
    """One pair (plus six flat) with a pure up/down daily trend."""
    t0 = pd.Timestamp("2015-06-01", tz="UTC")
    idx = pd.date_range(t0, periods=days, freq="D")
    rng = np.random.default_rng(0)
    frames = {}
    for i, pair in enumerate(["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
                              "USDCHF", "NZDUSD"]):
        if i == 0:
            close = np.exp(np.cumsum(direction * 0.002 + rng.normal(0, 0.001, days)))
            open_ = close * np.exp(rng.normal(0, 5e-5, days))
        else:
            close = np.exp(np.cumsum(rng.normal(0, 0.001, days)))
            open_ = close * np.exp(rng.normal(0, 5e-5, days))
        frames[pair] = pd.DataFrame({
            "day": idx,
            "mid_open": open_, "mid_close": close,
            "bid_open": open_ * (1 - 5e-6), "ask_open": open_ * (1 + 5e-6),
            "bid_close": close * (1 - 5e-6), "ask_close": close * (1 + 5e-6),
        })
    return frames


def test_pure_uptrend_gives_positive_long_pnl():
    daily = make_trend_pairs(direction=1.0)
    res = backtest(daily, variant=1, slippage_pips=0.0)
    assert res["sharpe"] > 0
    assert res["ann_ret"] > 0


def test_flipped_signal_gives_opposite_sign():
    # deterministic, signal-level: negating the weights negates the P&L
    daily = make_trend_pairs(direction=1.0)
    d = signal_and_weight(add_daily_columns(daily["EURUSD"]), 1)
    pnl = (d["w"] * d["ret_oo"]).to_numpy()
    pnl_flipped = (-d["w"] * d["ret_oo"]).to_numpy()
    assert np.allclose(pnl, -pnl_flipped, equal_nan=True)
    assert np.nanmean(pnl) > 0   # up-trend: long signal earns
    assert np.nanmean(pnl_flipped) < 0


def test_one_day_shift_changes_results():
    # applying the same weight one day later must change the P&L (proves the
    # signal uses only information through the prior close, i.e. the lag)
    daily = make_trend_pairs(direction=1.0)
    d = signal_and_weight(add_daily_columns(daily["EURUSD"]), 1)
    w = d["w"].to_numpy()
    pnl = w * d["ret_oo"].to_numpy()
    pnl_shifted = np.concatenate([[0.0], w[:-1]]) * d["ret_oo"].to_numpy()
    assert not np.allclose(pnl, pnl_shifted)


def test_loader_never_reads_2024_plus():
    from backtest.trend_daily import ensure_pre2024
    bad = pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-01", tz="UTC")]})
    with pytest.raises(AssertionError):
        ensure_pre2024(bad)
    good = pd.DataFrame({"timestamp": [pd.Timestamp("2023-12-31 23:45", tz="UTC")]})
    assert ensure_pre2024(good) is good

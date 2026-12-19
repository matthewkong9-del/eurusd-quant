"""Unit tests for the EXP-005 volatility target."""
import numpy as np
import pandas as pd

from labels.vol_target import vol_target


def make_frame(times, closes):
    return pd.DataFrame({"timestamp": pd.DatetimeIndex(times, tz="UTC"),
                         "bid_close": closes})


def test_correct_values():
    ts = pd.date_range("2022-01-03 00:00", periods=6, freq="15min", tz="UTC")
    c = np.array([1.0, 1.01, 1.02, 1.03, 1.04, 1.05])
    r = np.diff(np.log(c))
    y = vol_target(make_frame(ts, c))
    assert np.isclose(y.iloc[0], np.log((r ** 2)[:4].sum()))
    assert np.isclose(y.iloc[1], np.log((r ** 2)[1:].sum()))
    # no future for the last 4 bars
    assert y.iloc[-4:].isna().all()


def test_nan_across_gap():
    ts1 = pd.date_range("2022-01-03 00:00", periods=4, freq="15min", tz="UTC")
    ts2 = pd.date_range("2022-01-03 01:15", periods=9, freq="15min", tz="UTC")
    ts = ts1.append(ts2)
    c = np.linspace(1.0, 1.5, len(ts))
    y = vol_target(make_frame(ts, c))
    assert np.isnan(y.iloc[0])  # window t..t+4 crosses the gap
    assert np.isnan(y.iloc[3])  # t+1 is 30 minutes after t
    assert np.isfinite(y.iloc[4])  # first clean post-gap label


def test_uses_only_bars_from_t_onward():
    # Convention: y(t) uses returns of bars t+1..t+4; bar t's close is the base
    # of r(t+1) (same convention as the direction label). Bars before t must
    # not matter.
    ts = pd.date_range("2022-01-03 00:00", periods=10, freq="15min", tz="UTC")
    df = make_frame(ts, np.linspace(1.0, 1.5, 10))
    y0 = vol_target(df)

    df_before = df.copy()
    df_before.loc[:2, "bid_close"] *= 1.05  # bars strictly before t=3
    assert np.isclose(vol_target(df_before).iloc[3], y0.iloc[3])

    df_at_t = df.copy()
    df_at_t.loc[3, "bid_close"] *= 1.02  # bar t itself: base of r(t+1)
    assert not np.isclose(vol_target(df_at_t).iloc[3], y0.iloc[3])

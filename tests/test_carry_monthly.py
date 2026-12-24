"""Unit tests for EXP-007 carry backtest on synthetic data (no real data).

Pre-registered properties:
(a) a currency with a constant higher rate, flat spot, must earn positive
    net carry;
(b) swapping the rate ranking must flip the sign of the carry component;
(c) using the same-month rate instead of the previous month must change the
    results (proves the lag);
(d) with zero rates, strategy P&L equals pure spot P&L less costs.
"""
import numpy as np
import pandas as pd
import pytest

from backtest.carry_monthly import (CURRENCIES, backtest, build_weights,
                                    interest_by_pair, prepare)

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]
BASE = {"AUD": 4.0, "CAD": 5.0, "CHF": 6.0, "EUR": 7.0, "GBP": 1.0,
        "JPY": 2.0, "NZD": 8.0, "USD": 0.0}


def make_rates(months, overrides=None):
    """Rates DataFrame indexed by month (PeriodIndex), percent/yr."""
    idx = pd.PeriodIndex(months, freq="M")
    df = pd.DataFrame([BASE.copy() for _ in idx], index=idx)[CURRENCIES + ["USD"]]
    if overrides:
        for m, r in overrides.items():
            for c, v in r.items():
                df.loc[m, c] = v
    return df.astype(float)


def make_daily(n_days=130, seed=0, flat=True):
    """7 pairs of synthetic daily bars; flat mids (tiny noise) by default."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2015-06-01", tz="UTC")
    idx = pd.date_range(t0, periods=n_days, freq="D")
    frames = {}
    for i, p in enumerate(PAIRS):
        if flat:
            close = np.ones(n_days) + rng.normal(0, 1e-6, n_days)
        else:
            close = np.exp(np.cumsum(rng.normal(0, 0.004, n_days)))
        open_ = close * (1 + rng.normal(0, 1e-6, n_days))
        frames[p] = pd.DataFrame({
            "day": idx, "mid_open": open_, "mid_close": close,
            "bid_open": open_ * (1 - 5e-6), "ask_open": open_ * (1 + 5e-6),
            "bid_close": close * (1 - 5e-6), "ask_close": close * (1 + 5e-6),
        })
    return frames


MONTHS = pd.period_range("2015-05", "2016-03", freq="M")


def test_a_constant_higher_rate_flat_spot_positive_net_carry():
    daily = make_daily()
    rates = make_rates(MONTHS)  # NZD=8 top, GBP=1/JPY=2 bottom, USD=0
    res = backtest(daily, rates, markup=0.0, slippage_pips=0.0)
    assert res["interest_total"] > 0, "carry accrual must be positive"
    assert res["ann_ret"] > 0, "net P&L must be positive"
    assert abs(res["spot_total"]) < 1e-3, "flat spot must contribute ~0 P&L"
    assert res["interest_total"] > 20 * abs(res["spot_total"]), \
        "carry must dominate the flat-spot P&L"
    # long side is the 2 highest-rate currencies (NZD, EUR), short the 2 lowest
    w = res["w"]
    assert (w["NZDUSD"] > 0).any() and (w["EURUSD"] > 0).any()
    assert (w["GBPUSD"] < 0).any(), "short GBP = short GBPUSD"
    assert (w["USDJPY"] > 0).any(), "short JPY = LONG USDJPY (USD-quoted pair)"
    # decomposition holds exactly
    assert np.allclose(res["ret"].sum(),
                       res["spot_total"] - res["cost_total"] + res["interest_total"])


def test_b_swapped_ranking_flips_carry_sign():
    daily = make_daily()
    r1 = make_rates(MONTHS)                                   # NZD long
    r2 = make_rates(MONTHS, {m: {"NZD": 0.5, "EUR": 1.0} for m in MONTHS})
    # r2: NZD/EUR become the two lowest -> short NZD/EUR, long GBP/JPY
    days = pd.DatetimeIndex(sorted(set().union(*[set(d["day"]) for d in daily.values()])))
    w1 = build_weights(prepare(daily), r1)
    w2 = build_weights(prepare(daily), r2)
    _, pp1 = interest_by_pair(w1, days, r1, markup=0.0)
    _, pp2 = interest_by_pair(w2, days, r2, markup=0.0)
    assert pp1["NZDUSD"].sum() > 0 and pp2["NZDUSD"].sum() < 0, \
        "NZD carry must flip sign when its rank flips"
    # magnitudes scale with the rate differential: 8% long vs 0.5% short
    assert np.isclose(pp1["NZDUSD"].sum(), -16 * pp2["NZDUSD"].sum(), rtol=0.05), \
        "carry magnitude must scale with the rate differential"


def test_c_same_month_rate_changes_results():
    daily = make_daily()
    # NZD rate changes every month so same-month vs previous-month differs
    over = {}
    for i, m in enumerate(MONTHS):
        over[m] = {"NZD": 8.0 if i % 2 == 0 else 0.5}
    rates = make_rates(MONTHS, over)
    # emulate look-ahead: shift the index back one month so the lookup
    # rates.loc[month-1] returns the SAME month's observation
    shifted = rates.copy()
    shifted.index = shifted.index - 1
    days = pd.DatetimeIndex(sorted(set().union(*[set(d["day"]) for d in daily.values()])))
    w_lagged = build_weights(prepare(daily), rates)
    w_lookahead = build_weights(prepare(daily), shifted)
    assert not np.allclose(w_lagged.to_numpy(), w_lookahead.to_numpy()), \
        "same-month rates must change the weights (proves the lag)"


def test_d_zero_rates_pure_spot_less_costs():
    daily = make_daily(flat=False)
    rates = make_rates(MONTHS, {m: {c: 0.0 for c in CURRENCIES + ["USD"]}
                                for m in MONTHS})
    res = backtest(daily, rates, markup=0.0, slippage_pips=0.2)
    assert res["interest_total"] == 0.0, "zero rates -> zero accrual at markup 0"
    assert np.allclose(res["ret"].sum(),
                       res["spot_total"] - res["cost_total"]), \
        "P&L must equal pure spot P&L less costs"
    # with markup 0.5 the only accrual is the markup drag on absolute notional
    res2 = backtest(daily, rates, markup=0.5, slippage_pips=0.2)
    assert res2["interest_total"] < 0, "markup on absolute notional is a drag"


def test_loader_never_reads_2024_plus():
    from backtest.trend_daily import ensure_pre2024
    bad = pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-01", tz="UTC")]})
    with pytest.raises(AssertionError):
        ensure_pre2024(bad)

"""EXP-007: monthly FX carry (rate-differential) backtest.

Pre-registered design (DECISIONS.md EXP-007, committed before any spot
download):
- Universe: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, NZDUSD.
- Daily bars from M15 on the fixed 17:00 UTC boundary (reuses
  backtest.trend_daily.aggregate_daily).
- Signal: on the first trading day of month M, rank the 7 non-USD currencies
  by policy rate observed at month-end M-1 (no look-ahead). Long the 2
  highest, short the 2 lowest against USD; middle 3 flat. Ties broken
  alphabetically by currency code.
- Sizing: raw weight = direction / sigma60 (trailing 60-day daily-return
  std, info through day d-1); the portfolio is then scaled so the trailing
  60-day estimated portfolio volatility (sample covariance) is 10%/yr;
  cap 3x notional per pair.
- Execution: rebalance at the OPEN of the first trading day of the month,
  real bid/ask (long: buy ask, sell bid; short: sell bid, buy ask), slippage
  per side; monthly rebalancing only.
- Returns: spot P&L + daily interest accrual = |w| x (r_long - r_short)/365
  per calendar day held (USD leg uses the USD rate) minus swap markup pct/yr
  of absolute notional. Interest is attributed to trading days by the number
  of calendar days between consecutive daily opens. The rate used on day d
  is the previous month-end observation (same lag as the signal).

Hard rule: research data is always < 2024-01-01 UTC (load_silver asserts).
"""
import numpy as np
import pandas as pd

from backtest.trend_daily import (PAIRS, add_daily_columns, load_silver,
                                  pip_size)

CURRENCIES = ["AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "NZD"]
USDXXX = {"USDJPY": "JPY", "USDCAD": "CAD", "USDCHF": "CHF"}
XXXUSD = {"EURUSD": "EUR", "GBPUSD": "GBP", "AUDUSD": "AUD", "NZDUSD": "NZD"}
SIGMA_WINDOW = 60
VOL_TARGET = 0.10
LEVERAGE_CAP = 3.0
BASELINE_MARKUP = 0.5  # percent per year of absolute notional
BASELINE_SLIPPAGE = 0.2  # pips per side
BIS_COLUMN = {"AUD": "AU", "CAD": "CA", "CHF": "CH", "EUR": "XM",
              "GBP": "GB", "JPY": "JP", "NZD": "NZ", "USD": "US"}


def pair_currency(pair: str) -> str:
    return XXXUSD[pair] if pair in XXXUSD else USDXXX[pair]


def load_rates(path="data/raw/rates/bis_policy_rates_monthly.csv") -> pd.DataFrame:
    """Monthly policy rates (percent/yr), indexed by month, cols AUD..USD.

    Only months <= 2023-12 are ever loaded (asserted) - nothing from 2024+.
    """
    r = pd.read_csv(path, parse_dates=["month"])
    r = r.rename(columns={v: k for k, v in BIS_COLUMN.items() if v in r.columns})
    r = r.set_index("month")
    r.index = pd.PeriodIndex(r.index, freq="M")
    assert (r.index.year <= 2023).all(), "rates must not include 2024+"
    return r.sort_index()[CURRENCIES + ["USD"]]


def selection(prev_rates: pd.Series) -> dict:
    """Top-2 long / bottom-2 short / middle flat. Ties: alphabetical by code."""
    order = sorted(CURRENCIES, key=lambda c: (-prev_rates[c], c))
    return {"long": set(order[:2]), "short": set(order[-2:])}


def direction(pair: str, sel: dict) -> int:
    """+1 long the non-USD currency vs USD, -1 short, 0 flat."""
    ccy = pair_currency(pair)
    if ccy in sel["long"]:
        return 1 if pair in XXXUSD else -1
    if ccy in sel["short"]:
        return -1 if pair in XXXUSD else 1
    return 0


def prepare(daily: dict) -> dict:
    """Per-pair daily series + per-rebalance-day sigma60/cov60 (rate-free)."""
    days_all = pd.DatetimeIndex(sorted(set().union(*[set(d["day"]) for d in daily.values()])))
    months = pd.Series(days_all).dt.to_period("M")
    rebal_days = days_all[(months != months.shift(1)).to_numpy()]
    rets, sigmas, opens, aug = {}, {}, {}, {}
    for p in PAIRS:
        d = add_daily_columns(daily[p]).set_index("day")
        aug[p] = d
        rets[p] = d["ret_cc"].reindex(days_all)
        sigmas[p] = d["ret_cc"].rolling(SIGMA_WINDOW).std().shift(1).reindex(days_all)
        opens[p] = d["mid_open"].reindex(days_all)
    covs = {}
    for day in rebal_days:
        lo = day - pd.Timedelta(days=SIGMA_WINDOW)
        hi = day - pd.Timedelta(days=1)
        ret60 = pd.DataFrame({p: rets[p].loc[lo:hi] for p in PAIRS})
        covs[day] = ret60.cov().to_numpy()
    return dict(days=days_all, rebal=rebal_days, rets=rets, sigmas=sigmas,
                covs=covs, opens=opens, daily=aug)


def _lagged_rates(rates: pd.DataFrame, month: pd.Period) -> pd.Series:
    """Month-end observation of the month BEFORE `month` (the signal lag)."""
    prev = month - 1
    if prev not in rates.index:
        raise KeyError(f"no rate observation for {prev}")
    return rates.loc[prev, CURRENCIES]


def build_weights(prep: dict, rates: pd.DataFrame,
                  perm_seed: int | None = None) -> pd.DataFrame:
    """Weight series per pair per day (rebalanced monthly, forward-filled).

    perm_seed enables the placebo: per-month permutation of the 7 rate
    values among the currencies, seeded.
    """
    days_all, rebal = prep["days"], prep["rebal"]
    rng = np.random.default_rng(perm_seed) if perm_seed is not None else None
    out = pd.DataFrame(0.0, index=days_all, columns=PAIRS)
    for day in rebal:
        month = pd.Period(day, freq="M")
        try:
            prev = _lagged_rates(rates, month)
        except KeyError:
            continue
        prev = prev.copy()
        if rng is not None:
            perm = prev.to_numpy().copy()
            rng.shuffle(perm)
            prev = pd.Series(perm, index=prev.index)
        if prev.isna().any():
            continue  # e.g. 2006-03 rebalance: Feb-2006 observation lacks JPY
        sel = selection(prev)
        w_raw = np.zeros(len(PAIRS))
        for j, p in enumerate(PAIRS):
            sigma = prep["sigmas"][p].get(day)
            if sigma is None or not np.isfinite(sigma) or sigma <= 0:
                continue
            w_raw[j] = direction(p, sel) / sigma
        if np.all(w_raw == 0):
            continue
        cov = prep["covs"][day]
        if np.isnan(cov).any():
            continue
        var = float(w_raw @ cov @ w_raw)
        if var <= 0 or not np.isfinite(var):
            continue
        k = (VOL_TARGET / np.sqrt(252)) / np.sqrt(var)
        out.loc[day, PAIRS] = np.clip(k * w_raw, -LEVERAGE_CAP, LEVERAGE_CAP)
    return out.ffill().fillna(0.0)


def interest_by_pair(w_df: pd.DataFrame, days_all: pd.DatetimeIndex,
                     rates: pd.DataFrame, markup: float) -> tuple:
    """Total daily interest accrual (array) and per-pair daily interest (df).

    Accrual = |w| x (r_long - r_short)/365 per calendar day held, minus swap
    markup pct/yr of absolute notional. The rate on day d is the previous
    month-end observation (same lag as the signal).
    """
    n = len(days_all)
    prev = days_all.to_period("M") - 1
    days_held = np.concatenate([
        np.array([(days_all[i + 1] - days_all[i]).days for i in range(n - 1)]),
        [1.0]])
    total = np.zeros(n)
    per_pair = pd.DataFrame(0.0, index=days_all, columns=PAIRS)
    for p in PAIRS:
        w = w_df[p].to_numpy()
        ccy = pair_currency(p)
        sign = np.sign(w) * (1.0 if p in XXXUSD else -1.0)  # +1 = long ccy
        r_long = np.where(sign > 0, rates[ccy].reindex(prev).to_numpy(),
                          rates["USD"].reindex(prev).to_numpy())
        r_short = np.where(sign > 0, rates["USD"].reindex(prev).to_numpy(),
                           rates[ccy].reindex(prev).to_numpy())
        arr = np.nan_to_num(
            np.abs(w) * ((r_long - r_short) / 100.0 / 365.0 * days_held
                         - markup / 100.0 * days_held / 365.0), nan=0.0)
        total += arr
        per_pair[p] = arr
    return total, per_pair


def pnl_from_weights(prep: dict, w_df: pd.DataFrame, rates: pd.DataFrame,
                     markup: float, slippage_pips: float) -> dict:
    """Daily return series (and components) for a given weight series."""
    days_all = prep["days"]
    n = len(days_all)
    spot = np.zeros(n)
    cost = np.zeros(n)
    ret_oo = {}
    for j, p in enumerate(PAIRS):
        d = prep["daily"][p]  # already indexed by day (augmented in prepare)
        ret_oo[p] = d["ret_oo"].reindex(days_all).to_numpy()
        w = w_df[p].to_numpy()
        spot += np.nan_to_num(w * ret_oo[p], nan=0.0)
        spread_frac = ((d["ask_open"] - d["bid_open"]) / d["mid_open"]
                       ).reindex(days_all).fillna(0.0).to_numpy()
        slip = 2.0 * slippage_pips * pip_size(p) / d["mid_open"].reindex(days_all)
        slip = slip.fillna(0.0).to_numpy()
        dw = np.abs(np.diff(np.concatenate([[0.0], w])))
        cost += dw * (spread_frac + slip)
    interest, per_pair = interest_by_pair(w_df, days_all, rates, markup)
    ret = spot - cost + interest
    return dict(ret=ret, spot=spot, cost=cost, interest=interest,
                per_pair=per_pair, ret_oo=ret_oo, w=w_df)


def summarize(prep: dict, pnl: dict) -> dict:
    """Standard metrics for one run (Sharpe, drawdown, years, turnover...)."""
    ret, days = pnl["ret"], prep["days"]
    valid = ~np.isnan(ret)
    ret, days = ret[valid], np.asarray(days)[valid]
    n = len(ret)
    tot = float((1 + ret).prod())
    ann_ret = tot ** (252 / n) - 1 if tot > 0 else -1.0
    ann_vol = float(np.std(ret, ddof=1) * np.sqrt(252))
    sharpe = float(np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(252))
    cum = np.cumprod(1 + ret)
    dd = 1 - cum / np.maximum.accumulate(cum)
    max_dd = float(dd.max())
    trough = int(np.argmax(dd))
    peak = int(np.argmax(cum[:trough + 1])) if trough > 0 else 0
    monthly = pd.Series(ret, index=pd.DatetimeIndex(days)).resample("ME").apply(
        lambda x: (1 + x).prod() - 1)
    yearly = pd.Series(ret, index=pd.DatetimeIndex(days)).resample("YE").apply(
        lambda x: (1 + x).prod() - 1)
    contrib = {}
    for j, p in enumerate(PAIRS):
        contrib[p] = float(np.nan_to_num(
            pnl["w"][p].to_numpy() * pnl["ret_oo"][p], nan=0.0)[valid].mean() * 252)
    wcols = np.vstack([np.zeros((1, len(PAIRS))), pnl["w"].to_numpy()])
    turnover = float(np.mean(np.sum(np.abs(np.diff(wcols, axis=0)), axis=1)))
    cost_per_year = float(pnl["cost"][valid].sum() / (n / 252))
    return dict(ret=ret, days=days, sharpe=sharpe, ann_ret=ann_ret, ann_vol=ann_vol,
                max_dd=max_dd, dd_dates=(pd.Timestamp(days[peak]),
                                         pd.Timestamp(days[trough])),
                worst_month=float(monthly.min()), yearly=yearly, contrib=contrib,
                turnover=turnover, cost_per_year=cost_per_year,
                spot_total=float(pnl["spot"][valid].sum()),
                interest_total=float(pnl["interest"][valid].sum()),
                cost_total=float(pnl["cost"][valid].sum()),
                w=pnl["w"])


def backtest(daily: dict, rates: pd.DataFrame, markup: float = BASELINE_MARKUP,
             slippage_pips: float = BASELINE_SLIPPAGE,
             perm_seed: int | None = None) -> dict:
    prep = prepare(daily)
    w_df = build_weights(prep, rates, perm_seed=perm_seed)
    pnl = pnl_from_weights(prep, w_df, rates, markup, slippage_pips)
    return summarize(prep, pnl)


def sub_sharpe(ret, days, start, end):
    m = (pd.DatetimeIndex(days) >= start) & (pd.DatetimeIndex(days) <= end)
    r = ret[m]
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(252)) if len(r) > 10 else np.nan

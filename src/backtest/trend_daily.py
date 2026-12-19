"""Daily aggregation and time-series momentum backtest (EXP-006).

Hard rule: research code never reads data on or after 2024-01-01 UTC
(2024 = calibration, 2025+ = test). load_silver() filters and asserts.
"""
import numpy as np
import pandas as pd

CALIB_START = pd.Timestamp("2024-01-01", tz="UTC")
BOUNDARY_HOUR = 17  # fixed UTC day boundary, identical for all pairs
PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]
LOOKBACK = {1: 126, 2: 252}
VOL_TARGET = 0.10
SIGMA_WINDOW = 60
LEVERAGE_CAP = 3.0
PAIR_SCALE = 1.0 / 7.0
SLIPPAGE_BASE = 0.2  # pips per side


def pip_size(pair: str) -> float:
    return 0.01 if "JPY" in pair else 0.0001


def ensure_pre2024(df: pd.DataFrame, name: str = "dataframe") -> pd.DataFrame:
    assert (df["timestamp"] < CALIB_START).all(), (
        f"{name} contains data on or after 2024-01-01 (calibration/test period)")
    return df


def load_silver(pair: str) -> pd.DataFrame:
    """Silver M15 for one pair, filtered to < 2024-01-01 UTC, asserted."""
    df = pd.read_parquet(f"data/clean/{pair.lower()}_m15.parquet",
                         filters=[("timestamp", "<", CALIB_START)])
    return ensure_pre2024(df, pair)


def aggregate_daily(m15: pd.DataFrame) -> pd.DataFrame:
    """Daily bars on the fixed 17:00 UTC boundary.

    A bar belongs to day d if 17:00(d-1) <= ts < 17:00(d). open/close are the
    first/last M15 values in the window; high/low are max/min. Days with zero
    M15 bars get no row (weekends, full-day outages).
    """
    ts = m15["timestamp"]
    day = (ts - pd.Timedelta(hours=BOUNDARY_HOUR)).dt.floor("D") + pd.Timedelta(days=1)
    g = m15.assign(day=day).groupby("day")
    agg = {"bid_open": "first", "bid_close": "last", "bid_high": "max", "bid_low": "min",
           "ask_open": "first", "ask_close": "last", "ask_high": "max", "ask_low": "min",
           "timestamp": "min"}
    out = g.agg(agg).reset_index()
    out["mid_open"] = (out["bid_open"] + out["ask_open"]) / 2
    out["mid_close"] = (out["bid_close"] + out["ask_close"]) / 2
    return out.sort_values("day").reset_index(drop=True)


def add_daily_columns(d: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close log returns and open-to-open holding returns."""
    d = d.copy()
    d["ret_cc"] = np.log(d["mid_close"] / d["mid_close"].shift(1))
    d["ret_oo"] = np.log(d["mid_open"].shift(-1) / d["mid_open"])  # P&L of day d
    return d


def signal_and_weight(d: pd.DataFrame, variant: int) -> pd.DataFrame:
    """Signal = sign of trailing-L return sum through day d-1; weight with
    sigma60 scaling, 1/7 pair scale, 3x leverage cap."""
    L = LOOKBACK[variant]
    d = d.copy()
    s = np.sign(d["ret_cc"].rolling(L).sum().shift(1))  # info <= close d-1
    sigma = d["ret_cc"].rolling(SIGMA_WINDOW).std().shift(1)
    w = s * (VOL_TARGET / np.sqrt(252)) / sigma * PAIR_SCALE
    w = w.clip(-LEVERAGE_CAP, LEVERAGE_CAP).fillna(0.0)
    # rebalance = first trading day of each ISO week
    d["week"] = d["day"].dt.isocalendar().week.astype(int)
    d["year"] = d["day"].dt.isocalendar().year.astype(int)
    reb = ~d.duplicated(subset=["year", "week"])
    d["w"] = w.where(reb).ffill().fillna(0.0)
    d["reb"] = reb
    return d


def backtest(daily: dict, variant: int, slippage_pips: float = SLIPPAGE_BASE,
             flip_seed=None) -> dict:
    """Portfolio backtest over the 7 pairs, aligned on the union of trading days.

    P&L of day d = sum_i w_i(d) * ln(open(d+1)/open(d)) on mids; costs at
    rebalances use the real bid/ask open spread plus slippage. A pair missing
    a day contributes 0 P&L and keeps its position (weights forward-filled).
    Flip_seed (optional) flips each pair's signal independently for placebos.
    """
    rng = np.random.default_rng(flip_seed) if flip_seed is not None else None
    days_all = pd.DatetimeIndex(sorted(set().union(*[set(d["day"]) for d in daily.values()])))
    pnl_mat = np.zeros((len(days_all), len(PAIRS)))
    w_mat = np.zeros((len(days_all), len(PAIRS)))
    cost = np.zeros(len(days_all))

    for j, pair in enumerate(PAIRS):
        d = signal_and_weight(add_daily_columns(daily[pair]), variant)
        if rng is not None:
            # placebo: flip the pair's whole SIGNAL with one coin flip per pair
            d["w"] = d["w"] * (1.0 if rng.random() < 0.5 else -1.0)
        d = d.set_index("day")
        w = d["w"].reindex(days_all).ffill().fillna(0.0).to_numpy()
        pnl = (d["w"] * d["ret_oo"]).reindex(days_all).fillna(0.0).to_numpy()
        spread_frac = (((d["ask_open"] - d["bid_open"]) / d["mid_open"])
                       .reindex(days_all).fillna(0.0).to_numpy())
        slip = (2.0 * slippage_pips * pip_size(pair) / d["mid_open"].reindex(days_all)).fillna(0.0).to_numpy()
        dw = np.abs(np.diff(np.concatenate([[0.0], w])))
        cost += dw * (spread_frac + slip)
        w_mat[:, j] = w
        pnl_mat[:, j] = pnl

    ret = pnl_mat.sum(axis=1) - cost
    valid = ~np.isnan(ret)
    ret, days = ret[valid], np.asarray(days_all)[valid]

    n = len(ret)
    tot = float((1 + ret).prod())
    ann_ret = tot ** (252 / n) - 1 if tot > 0 else -1.0
    ann_vol = float(np.std(ret, ddof=1) * np.sqrt(252))
    sharpe = float(np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(252))
    cum = np.cumprod(1 + ret)
    dd = 1 - cum / np.maximum.accumulate(cum)
    max_dd = float(dd.max())
    monthly = pd.Series(ret, index=pd.DatetimeIndex(days)).resample("ME").apply(
        lambda x: (1 + x).prod() - 1)
    worst_month = float(monthly.min())
    yearly = pd.Series(ret, index=pd.DatetimeIndex(days)).resample("YE").apply(
        lambda x: (1 + x).prod() - 1)
    contrib = {p: float(pnl_mat[:, j].mean() * 252) for j, p in enumerate(PAIRS)}
    wcols = np.vstack([np.zeros((1, len(PAIRS))), w_mat])
    turnover = float(np.mean(np.sum(np.abs(np.diff(wcols, axis=0)), axis=1)))
    cost_per_year = float(cost.sum() / (n / 252))
    return dict(ret=ret, days=days, sharpe=sharpe, ann_ret=ann_ret, ann_vol=ann_vol,
                max_dd=max_dd, worst_month=worst_month, yearly=yearly,
                contrib=contrib, turnover=turnover, cost_per_year=cost_per_year,
                total_cost=float(cost.sum()))


def sharpe_ci(ret, block=20, n_resamples=5000, level=99, seed=42):
    """Moving-block bootstrap CI for the annualised Sharpe."""
    rng = np.random.default_rng(seed)
    r = np.asarray(ret)
    n = len(r)
    n_blk = int(np.ceil(n / block))
    blocks = [np.arange(i * block, min((i + 1) * block, n)) for i in range(n_blk)]
    out = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
        s = r[idx]
        out[i] = np.mean(s) / np.std(s, ddof=1) * np.sqrt(252)
    lo = np.percentile(out, (100 - level) / 2)
    hi = np.percentile(out, 100 - (100 - level) / 2)
    return out, lo, hi

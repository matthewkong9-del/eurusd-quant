"""Build ~40 leak-free features + labels -> data/features/eurusd_m15_gold.parquet."""
import numpy as np
import pandas as pd

IN_FILE = "data/clean/eurusd_m15.parquet"
OUT_FILE = "data/features/eurusd_m15_gold.parquet"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features + labels for a clean, chronologically sorted silver frame."""
    c = df["bid_close"]
    o, h, l = df["bid_open"], df["bid_high"], df["bid_low"]
    logc = np.log(c)
    F = pd.DataFrame(index=df.index)
    F["timestamp"] = df["timestamp"]

    # --- Price / momentum ---
    for k in [1, 2, 4, 8, 16, 32, 64, 96]:
        F[f"ret_{k}"] = logc.diff(k)
    F["mom_16"] = (c > c.shift(16)).astype(float) - (c < c.shift(16)).astype(float)
    F["roc_96_pct"] = (c / c.shift(96) - 1) * 100
    hh = h.rolling(96).max()
    ll = l.rolling(96).min()
    F["dist_high_96"] = (hh - c) / c
    F["dist_low_96"] = (c - ll) / c
    F["pos_in_range_96"] = (c - ll) / (hh - ll).replace(0, np.nan)

    # --- Volatility ---
    r1 = logc.diff()
    # Edit B: the "1-bar" return of the first bar after a gap actually spans the
    # gap (weekend / missing bars). Exclude it from volatility windows, and only
    # compute rv when ~80% of the window's bars are present.
    ok15 = (F["timestamp"] - F["timestamp"].shift()) == pd.Timedelta(minutes=15)
    r1v = r1.where(ok15)
    for k, mp in [(16, 13), (32, 26), (96, 80)]:
        F[f"rv_{k}"] = r1v.rolling(k, min_periods=mp).std()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    tr = tr.where(ok15)  # B: a gap bar's "true range" spans the gap, not one bar
    atr = tr.rolling(14, min_periods=11).mean()
    F["atr_rel"] = atr / c
    F["range_rel_rv96"] = (h - l) / (c * F["rv_96"]).replace(0, np.nan)
    F["vol_ratio_16_96"] = F["rv_16"] / F["rv_96"]

    # --- Trend ---
    for span in [16, 48, 96, 192]:
        ema = c.ewm(span=span, adjust=False).mean()
        F[f"c_minus_ema{span}"] = (c - ema) / ema
        F[f"ema{span}_slope"] = ema.pct_change(8)
    F["ema_cross_16_96"] = ((c.ewm(span=16, adjust=False).mean()
                             - c.ewm(span=96, adjust=False).mean()) / c)

    # --- Candle structure ---
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    F["body_size"] = body / c
    F["upper_wick"] = (h - pd.concat([o, c], axis=1).max(axis=1)) / c
    F["lower_wick"] = (pd.concat([o, c], axis=1).min(axis=1) - l) / c
    F["body_ratio"] = body / rng
    F["close_pos"] = (c - l) / rng
    F["gap_open"] = (o - c.shift()) / c.shift()
    # Edit C: bars since the most recent gap bar (previous candle not exactly
    # 15 min earlier), capped at 96. First rows (no gap seen yet) get 96.
    dt1 = F["timestamp"] - F["timestamp"].shift()
    gap_bar = dt1.notna() & (dt1 != pd.Timedelta(minutes=15))
    pos = np.arange(len(F))
    last_gap = np.maximum.accumulate(np.where(gap_bar.values, pos, -1))
    F["bars_since_gap"] = np.minimum(np.where(last_gap >= 0, pos - last_gap, 96), 96)
    F["prev_ret"] = r1.shift(1)
    sign = np.sign(r1)
    F["streak"] = sign * (sign.eq(sign.shift())
                          .groupby((sign != sign.shift()).cumsum()).cumcount() + 1)

    # --- Time ---
    t = df["timestamp"]
    F["hour"] = t.dt.hour
    F["dow"] = t.dt.day_of_week
    F["hour_sin"] = np.sin(2 * np.pi * F["hour"] / 24)
    F["hour_cos"] = np.cos(2 * np.pi * F["hour"] / 24)
    F["dow_sin"] = np.sin(2 * np.pi * F["dow"] / 5)
    F["dow_cos"] = np.cos(2 * np.pi * F["dow"] / 5)
    F["sess_asia"] = ((F["hour"] >= 0) & (F["hour"] < 7)).astype(int)
    F["sess_london"] = ((F["hour"] >= 7) & (F["hour"] < 13)).astype(int)
    F["sess_ny"] = ((F["hour"] >= 13) & (F["hour"] < 21)).astype(int)

    # --- Spread (execution-relevant, known at time t) ---
    F["spread_pips"] = (df["ask_close"] - df["bid_close"]) * 1e4
    F["spread_ma96"] = F["spread_pips"].rolling(96).mean()

    # --- Labels ---
    sigma = F["rv_96"]
    R4 = np.log(c.shift(-4) / c)
    # Edit A: accept the 4-bar label only when it spans exactly 60 minutes.
    # Rows where a bar is missing inside [t, t+4] get NaN labels.
    ok4 = (t.shift(-4) - t) == pd.Timedelta(minutes=60)
    R4 = R4.where(ok4)
    F["target_ret_4"] = R4
    F["target_z"] = R4 / (sigma * np.sqrt(4))
    z = F["target_z"]
    F["target_class"] = pd.cut(z, [-np.inf, -1, -0.25, 0.25, 1, np.inf],
                               labels=[0, 1, 2, 3, 4], right=False).astype("float")
    F["target_dir"] = np.where(R4 > 0, 1, np.where(R4 < 0, 0, np.nan))

    return F


def main():
    df = pd.read_parquet(IN_FILE).dropna().reset_index(drop=True)
    F = build_features(df)
    F.to_parquet(OUT_FILE, index=False)
    print(f"Features: {len([x for x in F.columns if x not in ('timestamp',)]) - 4}")
    print(f"Rows: {len(F)}")
    print(F.tail(3).iloc[:, :8])
    print(f"Saved -> {OUT_FILE}")


if __name__ == "__main__":
    main()

"""Volatility target for EXP-005.

y(t) = ln( sum_{k=1..4} r(t+k)^2 ), where r(t+k) is the 1-bar bid-close log
return of bar t+k. y(t) is NaN unless every consecutive timestamp pair in
[t, t+4] is exactly 15 minutes apart (same exact-time rule as the direction
label).
"""
import numpy as np
import pandas as pd


def vol_target(df: pd.DataFrame) -> pd.Series:
    """Log 4-bar realised variance target from bid closes.

    Uses only the bars from t onward (returns of bars t+1..t+4; bar t's close
    is the base of r(t+1), the same convention as the direction label).
    """
    t = df["timestamp"]
    c = df["bid_close"]
    r1 = np.log(c).diff()  # r(t) per row; only used via forward shifts

    rv4 = sum(r1.shift(-k) ** 2 for k in range(1, 5))
    y = np.log(rv4)

    ok = pd.Series(True, index=df.index)
    for k in range(1, 5):
        ok &= (t.shift(-k) - t.shift(-(k - 1))) == pd.Timedelta(minutes=15)
    return y.where(ok)

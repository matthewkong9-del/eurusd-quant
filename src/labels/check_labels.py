"""Prototype label definition: verify sigma scaling gives sensible class balance."""
import numpy as np
import pandas as pd

df = pd.read_parquet("data/clean/eurusd_m15.parquet").dropna()
c = df["bid_close"]

r1 = np.log(c).diff()
sigma = r1.rolling(96).std()          # trailing, ends at t inclusive
R4 = np.log(c.shift(-4) / c)          # future 4-bar return
Z = R4 / (sigma * np.sqrt(4))

valid = Z.dropna()
print(f"Valid labeled rows: {len(valid)}")
print(f"Z stats: mean={valid.mean():.4f}, std={valid.std():.4f}")

bins = [-np.inf, -1, -0.25, 0.25, 1, np.inf]
names = ["strong_bear", "weak_bear", "neutral", "weak_bull", "strong_bull"]
cls = pd.cut(valid, bins=bins, labels=names, right=False)
print("\nClass distribution:")
print((cls.value_counts(normalize=True)[names] * 100).round(2))

# Direction balance
R = R4.dropna()
print(f"\nP(R>0): {(R > 0).mean()*100:.2f}%  P(R<0): {(R < 0).mean()*100:.2f}%")

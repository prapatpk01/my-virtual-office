"""Deterministic indicators used by the strategy research library."""
import numpy as np
import pandas as pd

def wma(s: pd.Series, n: int) -> pd.Series:
    weights = np.arange(1, n + 1, dtype=float)
    return s.astype(float).rolling(n, min_periods=n).apply(lambda x: float(np.dot(x, weights) / weights.sum()), raw=True)

def hma(s: pd.Series, n: int = 16) -> pd.Series:
    half = max(1, n // 2)
    root = max(1, int(np.sqrt(n)))
    return wma(2.0 * wma(s, half) - wma(s, n), root)

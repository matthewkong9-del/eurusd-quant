"""Evaluation metrics shared by experiments."""
import numpy as np


def qlike(realised, forecast):
    """Patton (2011) QLIKE loss, realised over forecast.

    L = mean(realised/forecast - ln(realised/forecast) - 1).
    Lower is better; zero iff forecast == realised everywhere. Both inputs
    must be positive and on the same (variance) scale.
    """
    realised = np.asarray(realised, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    r = realised / forecast
    return float(np.mean(r - np.log(r) - 1.0))

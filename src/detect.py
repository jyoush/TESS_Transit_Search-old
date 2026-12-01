from dataclasses import dataclass

import numpy as np
from astropy.timeseries import BoxLeastSquares

from config import DURATIONS, FREQUENCY_FACTOR, MAX_PERIOD, MIN_PERIOD


@dataclass(frozen=True)
class Detection:
    period: float
    depth: float
    duration: float
    epoch: float
    score: float
    periodogram: object


def detect(t, flux, flux_err):
    t, flux, flux_err = (np.asarray(x, dtype=float) for x in (t, flux, flux_err))
    if (any(x.ndim != 1 for x in (t, flux, flux_err))
            or not (t.size == flux.size == flux_err.size) or t.size < 3):
        raise ValueError("three matching one-dimensional arrays with >=3 points required")
    if (not all(np.all(np.isfinite(x)) for x in (t, flux, flux_err))
            or np.any(flux_err <= 0) or np.any(np.diff(t) <= 0)):
        raise ValueError("finite data, positive errors and increasing times required")
    model = BoxLeastSquares(t, flux, dy=flux_err)
    result = model.autopower(DURATIONS, objective="snr", minimum_period=MIN_PERIOD,
                             maximum_period=MAX_PERIOD, frequency_factor=FREQUENCY_FACTOR)
    i = int(np.argmax(result.power))
    return Detection(float(result.period[i]), float(result.depth[i]),
                     float(result.duration[i]), float(result.transit_time[i]),
                     float(result.power[i]), result)

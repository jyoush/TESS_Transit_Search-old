import numpy as np
import pandas as pd

from config import PERIOD_TOLERANCE


def period_metrics(period, true_period):
    error = abs(period - true_period) / true_period
    alias = "none"
    for factor, name in ((0.5, "half"), (2.0, "double")):
        if abs(period - factor * true_period) / (factor * true_period) < PERIOD_TOLERANCE:
            alias = name
    return error, error < PERIOD_TOLERANCE, alias


def theoretical_snr(depth, sigma, n_in_transit):
    return depth / sigma * np.sqrt(n_in_transit)


def summarise(planets, nulls):
    rows = []
    for sigma, group in planets[planets.experiment == "planet_evaluation"].groupby("sigma"):
        null = nulls[(nulls.sigma == sigma) & (nulls.experiment == "null_evaluation")]
        rows.append(dict(sigma=sigma, trials=len(group), threshold=group.threshold.iloc[0],
                         recovery_rate=group.recovered.mean(),
                         detection_rate=group.detected.mean(), fpr=null.exceeds_threshold.mean(),
                         half_aliases=(group.alias == "half").sum(),
                         double_aliases=(group.alias == "double").sum(),
                         theoretical_snr=group.theoretical_snr.mean(),
                         mean_bls_score=group.score.mean()))
    return pd.DataFrame(rows)

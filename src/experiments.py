from dataclasses import asdict

import numpy as np
import pandas as pd

from config import (BASELINE_NOISE, BASELINE_SEED, CALIBRATION_TRIALS, DEFAULT,
                    EVALUATION_TRIALS, NOISE_LEVELS, SENSITIVITY_TRIALS)
from src.analysis import period_metrics, summarise, theoretical_snr
from src.detect import detect
from src.simulate import simulate, transit_mask


def trial(experiment, sigma, seed, planet):
    t, flux, err = simulate(sigma, seed, planet)
    candidate = detect(t, flux, err)
    row = dict(experiment=experiment, sigma=sigma, seed=seed, planet=planet,
               **asdict(DEFAULT), detected_period=candidate.period,
               detected_depth=candidate.depth, detected_duration=candidate.duration,
               detected_epoch=candidate.epoch, score=candidate.score)
    if planet:
        error, recovered, alias = period_metrics(candidate.period, DEFAULT.period)
        n = int(transit_mask(t, DEFAULT.period, DEFAULT.duration, DEFAULT.epoch).sum())
        row.update(relative_error=error, recovered=recovered, alias=alias,
                   n_in_transit=n, theoretical_snr=theoretical_snr(DEFAULT.depth, sigma, n))
    return row, (t, flux, err, candidate)


def run_experiments(output):
    baseline, demo = trial("baseline", BASELINE_NOISE, BASELINE_SEED, True)
    planets, nulls = [baseline], []
    for index, sigma in enumerate(NOISE_LEVELS):
        base = 100000 + index * 10000
        for i in range(SENSITIVITY_TRIALS):
            row, _ = trial("sensitivity", sigma, base + i, True)
            planets.append(row)
        calibration = [trial("null_calibration", sigma, base + 1000 + i, False)[0]
                       for i in range(CALIBRATION_TRIALS)]
        threshold = float(np.percentile([r["score"] for r in calibration], 95))
        for i in range(EVALUATION_TRIALS):
            row, _ = trial("planet_evaluation", sigma, base + 2000 + i, True)
            planets.append(row)
            row, _ = trial("null_evaluation", sigma, base + 3000 + i, False)
            nulls.append(row)
        nulls.extend(calibration)
        for row in planets + nulls:
            if row["sigma"] == sigma:
                row["threshold"] = threshold
                row["exceeds_threshold"] = row["score"] > threshold
                if row["planet"]:
                    row["detected"] = row["recovered"] and row["exceeds_threshold"]
        print(f"Completed sigma={sigma:.3f}; threshold={threshold:.4f}", flush=True)
    planets, nulls = pd.DataFrame(planets), pd.DataFrame(nulls)
    summary = summarise(planets, nulls)
    planets.to_csv(output / "experiment_results.csv", index=False)
    nulls.to_csv(output / "null_scores.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    return planets, nulls, summary, demo

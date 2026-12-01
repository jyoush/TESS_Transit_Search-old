import inspect

import numpy as np
import pandas as pd
import pytest

from src.analysis import period_metrics, summarise, theoretical_snr
from src.detect import detect
from src.simulate import simulate


def test_blind_recovery():
    assert list(inspect.signature(detect).parameters) == ["t", "flux", "flux_err"]
    candidate = detect(*simulate(sigma=0.001))
    assert abs(candidate.period - 3.7) / 3.7 < 0.05
    assert abs(candidate.depth - 0.01) < 0.002
    assert candidate.score == np.max(candidate.periodogram.power)
    assert candidate.duration > 0


def test_null_returns_candidate_not_claim():
    candidate = detect(*simulate(planet=False))
    assert 1 <= candidate.period <= 8.01
    assert np.isfinite(candidate.score)


@pytest.mark.parametrize("data", [([], [], []), ([1, 2], [1], [1, 1]),
                                      ([0, 1, 2], [1, 1, 1], [0, 1, 1]),
                                      ([0, 0, 2], [1, 1, 1], [1, 1, 1]),
                                      ([0, 1, 2], [1, np.nan, 1], [1, 1, 1])])
def test_invalid_data(data):
    with pytest.raises(ValueError):
        detect(*data)


def test_evaluation_metrics():
    assert period_metrics(1.85, 3.7) == (0.5, False, "half")
    assert period_metrics(7.4, 3.7) == (1.0, False, "double")
    assert period_metrics(3.7, 3.7) == (0, True, "none")
    assert theoretical_snr(0.01, 0.01, 64) == 8
    planets = pd.DataFrame([dict(experiment="planet_evaluation", sigma=0.01,
        threshold=5, recovered=True, detected=False, alias="none", theoretical_snr=8, score=4)])
    nulls = pd.DataFrame([dict(experiment="null_evaluation", sigma=0.01, exceeds_threshold=True)])
    result = summarise(planets, nulls).iloc[0]
    assert result.recovery_rate == 1 and result.detection_rate == 0 and result.fpr == 1

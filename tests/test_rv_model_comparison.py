import numpy as np
import pandas as pd
import pytest

pytest.importorskip("radvel")
from analysis.toi266.rv_model_comparison import KNOWN, compare, radvel_k, velocities

THIRD = (5.84, 2301.0)


def synthetic(k3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(1700, 2900, 120))
    rv = sum(-k * np.sin(2 * np.pi * (t - epoch) / period)
             for k, (period, epoch) in zip((2.4, 2.4, k3), (*KNOWN.values(), THIRD)))
    tel = np.where(np.arange(120) < 90, "hires", "espresso")
    rv = rv + rng.normal(0, 1.0, 120) + np.where(tel == "hires", 3.0, -5.0)
    return pd.DataFrame({"t": t, "rv": rv, "err": 1.0, "tel": tel})


def test_the_public_velocities_load_as_two_instruments():
    data = velocities()
    assert (data.tel == "hires").sum() == 94 and (data.tel == "espresso").sum() == 26
    assert data.t.between(1700, 3000).all() and abs(data.rv.median()) < 1


def test_a_real_third_planet_is_preferred_and_its_amplitude_recovered():
    result = compare(synthetic(3.0), THIRD)
    assert abs(result["three"]["values"]["k3"] - 3.0) < 0.4
    assert result["change"]["bic"] < -10 and result["change"]["aic"] < -10
    assert result["three"]["free"] == result["two"]["free"] + 1 == 7


def test_no_third_planet_leaves_two_planets_preferred():
    result = compare(synthetic(0.0), THIRD)
    assert abs(result["three"]["values"]["k3"]) < 0.4
    assert 0 < result["change"]["bic"] <= np.log(120) + 1e-6


def test_an_earth_like_candidate_would_give_about_one_metre_per_second():
    assert abs(radvel_k(3.0, 5.839278) - 1.1) < 0.1

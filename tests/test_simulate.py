from dataclasses import replace

import numpy as np
import pytest

from config import DEFAULT
from src.noise import gaussian_noise
from src.simulate import ideal_flux, simulate, transit_mask


def test_phase_and_depth():
    times = DEFAULT.epoch + np.arange(5) * DEFAULT.period
    np.testing.assert_allclose(ideal_flux(times), 0.99)
    assert not transit_mask(times + 0.2, DEFAULT.period, DEFAULT.duration, DEFAULT.epoch).any()
    assert transit_mask(np.array([]), 3.7, 0.16, 0.7).size == 0
    np.testing.assert_array_equal(ideal_flux(times, planet=False), np.ones(5))


def test_seed_and_sampling():
    first, second = simulate(), simulate()
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert len(first[0]) == 1440
    assert first[0][-1] < 30
    np.testing.assert_allclose(np.diff(first[0]), 1 / 48)
    np.testing.assert_array_equal(first[2], np.full(1440, 0.003))
    assert not np.array_equal(first[1], simulate(seed=43)[1])


def test_planet_free_same_noise():
    t, flux, _ = simulate(planet=False)
    np.testing.assert_allclose(flux - 1, gaussian_noise(t.size, 0.003, 42))


@pytest.mark.parametrize("sigma", [0, -1, np.nan])
def test_invalid_noise(sigma):
    with pytest.raises(ValueError):
        simulate(sigma=sigma)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        simulate(params=replace(DEFAULT, period=0))

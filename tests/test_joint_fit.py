import numpy as np
import pytest

pytest.importorskip("batman")
celerite2 = pytest.importorskip("celerite2")

from analysis.toi266 import joint_fit as jf  # noqa: E402

PLANETS = ("b", "c", "candidate")
SIGNAL = (5.839278, 3139.0411, 0.02, 0.3, 1.06)
NOISE = (0.0, 0.0, np.log(2e-4), np.log(2.0), np.log(1e-4), np.log(0.1))


@pytest.fixture
def light_curve():
    """Two 27-day stretches with b, c, a deep 5.84-day signal and correlated noise."""
    time = np.concatenate([np.arange(2835, 2862, 0.005), np.arange(3125, 3152, 0.005)])
    sector = np.where(time < 3000, 1, 2)
    err = np.full(len(time), 3e-4)
    jf.use(time, np.ones(len(time)), err, sector)
    theta = jf.start(PLANETS)
    theta[10:15] = SIGNAL
    theta[15:] = NOISE * 2
    assert len(theta) == len(jf.names(PLANETS)) == 15 + 2 * 6
    flux = np.ones(len(time))
    for s, rows in enumerate([sector == 1, sector == 2]):
        gp = celerite2.GaussianProcess(jf.kernel(NOISE), mean=0.0)
        gp.compute(time[rows], diag=err[rows] ** 2)
        np.random.seed(s)
        flux[rows] = 1 - jf.residual(theta, PLANETS, s) + gp.sample()
    jf.use(time, flux, err, sector)
    yield theta
    jf.use(*[np.array([])] * 4)


def test_depth_and_duration_match_the_transit_model(light_curve):
    period, t0, k, b, density = SIGNAL
    dip = jf.transit(1, *SIGNAL)
    assert np.isclose(-dip.min() * 1e6, jf.depth_ppm(k, b), rtol=0.02)
    dimmed = jf.TIME[1][dip < 0]
    one = dimmed[np.abs(dimmed - t0) < 0.5]
    assert abs((one.max() - one.min()) * 24 - jf.duration_hours(period, k, b, density)) < 0.3


def test_three_planets_beat_two_only_when_the_signal_is_in_the_data(light_curve):
    two = np.delete(light_curve, slice(10, 15))
    gain = jf.log_likelihood(light_curve, PLANETS) - jf.log_likelihood(two, ("b", "c"))
    assert gain > 20
    absent = light_curve.copy()
    absent[11] += 0.5 * SIGNAL[0]  # half an orbit away: no dip there
    assert jf.log_likelihood(absent, PLANETS) < jf.log_likelihood(two, ("b", "c"))


def test_prior_keeps_planets_near_their_start_and_noise_in_range(light_curve):
    assert np.isfinite(jf.log_prior(light_curve, PLANETS))
    moved = light_curve.copy()
    moved[10] += 0.05
    assert jf.log_prior(moved, PLANETS) == -np.inf
    loud = light_curve.copy()
    loud[17] = 0.0
    assert jf.log_posterior(loud, PLANETS) == -np.inf
    swapped = light_curve.copy()
    swapped[[18, 20]] = swapped[[20, 18]]  # the fast term slower than the slow one
    assert jf.log_prior(swapped, PLANETS) == -np.inf


def test_single_term_noise_models_take_four_numbers_a_sector(light_curve):
    time = np.concatenate(jf.TIME)
    sector = np.repeat(jf.SECTORS, [len(t) for t in jf.TIME])
    for name in ("sho", "matern"):
        jf.use(time, np.concatenate(jf.FLUX), np.concatenate(jf.ERR), sector, name)
        theta = jf.start(PLANETS)
        assert len(theta) == len(jf.names(PLANETS)) == 15 + 2 * 4
        assert np.isfinite(jf.log_posterior(theta, PLANETS))


def test_box_test_finds_the_dip_with_b_and_c_taken_out_and_nothing_elsewhere(light_curve):
    two = np.delete(light_curve, slice(10, 15))
    period, t0, k, b, density = SIGNAL
    width = 3 / 24  # about the transit's own length; a box of another width reads shallower
    found = jf.calibrated(two, ("b", "c"), period, t0, width, np.linspace(0.1, 0.9, 9))
    assert found["snr"] > 5 and found["sigma"] > 3
    assert abs(found["depth_ppm"] - 0.85 * jf.depth_ppm(k, b)) < 3 * found["error_ppm"]
    assert abs(found["other_phases_max"]) < 4
    flipped = jf.box_depth(two, ("b", "c"), period, t0, width, sign=-1)
    assert np.isclose(flipped[0], -found["depth_ppm"]) and np.isclose(flipped[1], found["error_ppm"])

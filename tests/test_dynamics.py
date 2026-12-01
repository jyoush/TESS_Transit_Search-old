import numpy as np
import pytest

from analysis.toi266 import dynamics, timing_fold

PERIOD, EPOCH, HOURS, DEPTH = 5.0, 2.0, 3.0, 1e-3


def test_timing_shifts_are_what_a_constant_period_leaves():
    number = np.arange(60)
    wobble = 4 * np.sin(number / 5)  # minutes
    shifts, period = dynamics.timing_shifts(100 + 5.84 * number + wobble / 1440)
    assert abs(period - 5.84) < 1e-4 and abs(shifts.mean()) < 1e-6
    assert np.allclose(shifts, wobble - np.polyval(np.polyfit(number, wobble, 1), number),
                       atol=1e-5)


def test_each_planet_starts_on_its_measured_period_and_transit_time():
    pytest.importorskip("rebound")
    sim = dynamics.system(mass=dict.fromkeys(dynamics.PLANETS, 1e-6),  # no pull on each other
                          ecc=dict(candidate=0.2, c=0.1), peri=dict(candidate=70, c=200))
    assert np.allclose([orbit.P for orbit in dynamics.orbits(sim)],
                       [planet["period"] for planet in dynamics.PLANETS.values()])
    times = dynamics.transit_times(sim, until=dynamics.START + 45)
    for name, planet in dynamics.PLANETS.items():
        ahead = (planet["epoch"] - dynamics.START) % planet["period"]
        assert abs(times[name][0] - dynamics.START - ahead) < 1e-4
        assert np.allclose(np.diff(times[name]), planet["period"], atol=1e-6)


def test_measured_orbits_hold_and_a_candidate_beside_planet_b_does_not():
    pytest.importorskip("rebound")
    held = dynamics.survival({}, years=30, megno=True, samples=10)
    assert held["stable"] and not held["crossed"] and max(held["max_ecc"]) < 0.01
    assert min(held["hill_spacing"]) > 10 and abs(held["megno"] - 2) < 0.2
    again = dynamics.survival({}, years=30, megno=True, samples=10)
    assert again["megno"] == held["megno"]  # the same starting displacement each time
    lost = dynamics.survival(dict(period=dict(candidate=10.0)), years=30, samples=10)
    assert not lost["stable"] and lost["ended"] == "close encounter" and lost["years"] < 30
    assert dynamics.survival(dict(ecc=dict(candidate=0.55)), years=0.1, samples=2)["crossed"]


def test_a_drawn_system_stays_within_what_was_asked():
    setup = dynamics.draw(np.random.default_rng(1))
    assert 2 <= setup["mass"]["candidate"] <= 4
    assert set(setup["ecc"]) == set(dynamics.PLANETS) and max(setup["ecc"].values()) <= 0.5


def light_curve(minutes=0.0, cycle=300.0):
    time = np.arange(0, 400, 0.002)
    number = np.round((time - EPOCH) / PERIOD)
    late = timing_fold.wave(number, PERIOD, minutes, cycle, 1.0)
    inside = np.abs(time - EPOCH - number * PERIOD - late) < HOURS / 48
    flux = 1 - DEPTH * inside + np.random.default_rng(0).normal(0, 2e-4, len(time))
    return timing_fold.cut(time, flux, np.full(len(time), 2e-4), PERIOD, EPOCH)


@pytest.fixture
def few_cycles(monkeypatch):
    monkeypatch.setattr(timing_fold, "CYCLES", (60.0, 300.0, 1500.0))  # the full 40 take 20 s


def test_dip_measures_the_depth_and_its_significance(few_cycles):
    sample = light_curve()
    depth, gain = timing_fold.dip(*sample, HOURS)
    assert abs(depth - DEPTH) < 2e-5 and gain > 1000
    assert timing_fold.dip(sample[0], sample[1], 2 - sample[2], sample[3], HOURS)[1] < -1000
    assert timing_fold.best_wave(sample, PERIOD, HOURS)[0] < 15  # nothing to find
    assert np.allclose(timing_fold.settled(sample, HOURS), 0)


def test_many_timings_at_once_score_as_they_do_one_by_one():
    sample = light_curve(minutes=30)
    number, which = timing_fold.transits(sample)
    late = np.random.default_rng(1).uniform(-0.1, 0.1, (5, len(number)))
    together = timing_fold.scorer(sample, HOURS)(late)
    assert together.shape == (5,)
    assert np.allclose(together, [timing_fold.dip(*sample, HOURS, one[which])[1] for one in late])


def test_a_timing_shift_is_found_and_deepens_the_dip(few_cycles):
    sample = light_curve(minutes=30)
    number, which = timing_fold.transits(sample)
    shallow = timing_fold.dip(*sample, HOURS)
    true = timing_fold.dip(*sample, HOURS, timing_fold.wave(sample[0], PERIOD, 30, 300.0, 1.0))
    assert true[0] > shallow[0] + 5e-5
    constant = timing_fold.dip(*sample, HOURS, timing_fold.settled(sample, HOURS)[which])[1]
    gain, minutes, cycle, _, late = timing_fold.best_wave(sample, PERIOD, HOURS)
    assert minutes == 30 and cycle == 300
    assert timing_fold.dip(*sample, HOURS, late[which])[0] > 0.9 * DEPTH
    # whatever constant period the dip had settled on, the search gets what the true timing gives
    assert gain + constant > 0.97 * true[1] and gain > 100


def test_a_shift_a_constant_period_absorbs_is_not_counted_as_a_timing_shift(few_cycles):
    sample = light_curve(minutes=45, cycle=3000.0)  # over these 400 days, nearly constant
    line = timing_fold.settled(sample, HOURS)
    assert line.min() > 30 / 1440  # the shift is 38 to 45 minutes late throughout
    which = timing_fold.transits(sample)[1]
    taken = timing_fold.dip(*sample, HOURS, line[which])[1] - timing_fold.dip(*sample, HOURS)[1]
    assert timing_fold.best_wave(sample, PERIOD, HOURS)[0] < 0.05 * taken


def test_predicted_shifts_lose_what_a_constant_period_absorbs():
    sample = light_curve()
    number = np.arange(-2, 90)
    times = EPOCH + PERIOD * number
    assert np.allclose(timing_fold.watched(sample, times, 3.0 + 0.1 * number, PERIOD, EPOCH), 0)
    late = timing_fold.watched(sample, times, 10.0 * (number == 40), PERIOD, EPOCH)
    assert len(late) == len(sample[0]) and late[sample[0] == 40].min() > 9 / 1440

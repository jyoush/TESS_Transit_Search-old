import numpy as np
import pandas as pd

from analysis.toi266 import injection_recovery as ir
from src import search

FIT = dict(k=[0.013, 0.001, 0.001], b=[0.3, 0.2, 0.2], rho=[1.0, 0.1, 0.1], Rp=[1.34, 0.1, 0.1])


def quiet_star(noise=3e-4, days=27.0):
    rng = np.random.default_rng(0)
    time = np.arange(0, days, 2 / 1440)
    return dict(time=time, flux=(1 + rng.normal(0, noise, len(time))).astype(np.float32),
                sector=np.ones(len(time), dtype=np.int16),
                column=np.zeros(len(time), dtype=np.float32),
                row=np.zeros(len(time), dtype=np.float32))


def test_fake_planets_take_the_candidates_shape_and_repeat():
    planets = ir.fake_planets(100.0, FIT, {None: 20, 2.0: 20})
    for radius, planet in planets:
        assert ir.PERIODS[0] <= planet["period"] <= ir.PERIODS[1]
        assert 100 <= planet["epoch"] <= 100 + planet["period"]
        assert planet["impact"] == 0.3 and planet["density"] == 1.0
        assert planet["ratio"] == (0.013 if radius is None else 2.0 * ir.EARTH / ir.RSTAR)
    assert planets == ir.fake_planets(100.0, FIT, {None: 20, 2.0: 20})
    assert len({planet["period"] for _, planet in planets}) == 40


def test_kept_is_the_share_of_the_dip_left_with_the_noise_cancelled():
    noise = np.random.default_rng(1).normal(0, 1, 50)
    expected = np.where(np.arange(50) < 10, 2e-4, 0.0)
    inside = np.arange(50) < 10
    assert np.isclose(ir.kept(noise - 0.7 * expected, noise, expected, inside), 0.7)
    assert np.isnan(ir.kept(noise, noise, expected, ~inside))


def test_covered_counts_transits_with_half_their_length_observed():
    target = quiet_star(days=20.0)
    planet = dict(period=5.0, epoch=2.0, duration=0.1)
    assert ir.covered(target, planet) == 4
    gap = np.abs(target["time"] - 7.0) > 0.03  # leaves 0.04 of the 0.1 days of one transit
    assert ir.covered({key: value[gap] for key, value in target.items()}, planet) == 3


def test_a_deep_planet_is_recovered_and_a_tiny_one_is_missed():
    target = quiet_star()
    clean = search.prepare(target, [])
    deep, tiny = (ir.fake_planet(np.random.default_rng(2), 0.0, FIT, radius)
                  for radius in (4.0, 0.3))
    found = ir.trial(target, [], deep, clean)
    assert found["outcome"] == "recovered" and found["passes_if_picked"]
    assert abs(found["period"] / deep["period"] - 1) < 0.01
    assert 0.8 < found["depth_ppm"] / found["injected_box_ppm"] < 1.2
    # Masked, the dip is left whole; unmasked, the search's trend takes part of it.
    assert abs(found["kept_by_vetting"] - 1) < 0.02
    assert 0.4 < found["kept_by_search"] < 0.98
    lost = ir.trial(target, [], tiny, clean)
    assert lost["outcome"] == "missed" and not lost["passes_if_picked"]
    assert found["first_at_planet_period"] and found["first_period"] == found["period"]
    assert "period" not in lost


def trials_table():
    return pd.DataFrame(dict(
        radius_earth=[1.34] * 4 + [2.0] * 2, candidate_size=[True] * 4 + [False] * 2,
        outcome=["recovered", "missed", "missed", "below thresholds", "recovered", "recovered"],
        passes_if_picked=[True, True, False, False, True, True],
        first_at_planet_period=[True, False, False, True, True, True],
        first_period=[4.5, 8.61, 8.58, 7.5, 5.0, 5.0], first_epoch=[1.0] * 6,
        first_duration_hours=[4.8] * 6,
        injected_period=[4.5, 4.6, 6.5, 7.5, 5.0, 5.0], transits=[10, 10, 8, 7, 9, 9],
        kept_by_search=[0.7] * 6, kept_by_vetting=[1.0] * 6,
        snr_if_picked=[9.5, 9.2, 6.0, 6.5, 15.0, 15.0],
        depth_ppm=[220.0, np.nan, np.nan, 150.0, 400.0, 400.0],
        injected_box_ppm=[200.0, np.nan, np.nan, 200.0, 400.0, 400.0],
        snr=[9.0, np.nan, np.nan, 6.0, 15.0, 15.0]))


def test_summary_counts_recoveries_by_size_and_period():
    table = trials_table()
    out = ir.summary(table)
    # The signal a miss went to has to share its transits, not only be near in period.
    t = np.arange(0, 27, 0.01)
    assert ir.lost_to(table, t, (8.6, 1.0, 0.2)) == 1
    assert ir.lost_to(table, t, (8.84, 1.0, 0.2)) == 0
    assert ir.lost_to(table, t, (8.6, 3.0, 0.2)) == 0
    assert out["candidate_size"]["recovered"] == 1 and out["candidate_size"]["share"] == 0.25
    assert out["candidate_size"]["missed_by_periodogram"] == 1
    assert out["candidate_size"]["missed_at_planet_period"] == 0
    assert out["first_period_when_missed"] == {"8.6": 1}
    assert out["candidate_size"]["below_thresholds"] == 1
    assert out["by_period"]["4 to 5 d"]["planets"] == 2
    assert out["by_period"]["5 to 6 d"]["share"] is None
    assert out["by_radius"]["2.00"]["share"] == 1.0
    assert out["by_snr_if_picked"]["9 to 10"]["recovered"] == 1
    assert out["by_snr_if_picked"]["0 to 7"]["planets"] == 2
    assert out["by_snr_if_picked"]["10 to inf"]["planets"] == 0
    assert out["depth"]["reported_over_injected_when_recovered"]["median"] == 1.1
    low, high = out["candidate_size"]["interval95"]
    assert 0 < low < 0.25 < high < 1


def test_figure_is_drawn_when_a_period_bin_has_no_fake_planet(tmp_path):
    ir.figure({"one set": trials_table()}, tmp_path / "figure.png")
    assert (tmp_path / "figure.png").stat().st_size > 0

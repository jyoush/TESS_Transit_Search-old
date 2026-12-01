import pytest

from analysis.toi266 import follow_up_windows
from analysis.toi266.follow_up_windows import predicted, runs, velocities_needed


def test_predicted_adds_cycles_and_grows_the_error_with_them():
    mid, err = predicted(100, 2458387.25, 0.003, 5.84, 0.00004)
    assert mid == pytest.approx(2458971.25)
    assert err == pytest.approx(0.005)
    assert predicted(0, 2458387.25, 0.003, 5.84, 0.00004)[1] == pytest.approx(0.003)


def test_runs_gives_the_ends_of_each_stretch():
    assert runs([True, True, False, True, False, False, True]) == [(0, 1), (3, 3), (6, 6)]
    assert runs([False, False]) == []
    assert runs([True, True]) == [(0, 1)]


def test_velocities_needed_scales_with_the_square_of_scatter_over_amplitude():
    assert velocities_needed(1.0, 1.0, 3) == 18
    assert velocities_needed(1.0, 2.0, 3) == 72
    assert velocities_needed(2.0, 1.0, 3) == 5


def test_transits_arrive_at_earth_early_at_opposition_and_the_last_day_counts(monkeypatch):
    pytest.importorskip("astropy")
    from astropy.time import Time

    # the star is opposite the Sun in late October, so Earth is on its side of the barycentre
    bary = Time("2027-10-20 23:58:00", scale="tdb")
    early = (bary - follow_up_windows.at_earth(bary.jd)).sec / 60
    assert 6.5 < early < 8.4
    monkeypatch.setattr(follow_up_windows, "ephemeris", lambda: (bary.jd, 0.003, 5.0, 0.00001))
    assert [n for n, _, _ in follow_up_windows.transits("2027-10-20", "2027-10-20")] == [0]
    assert [n for n, _, _ in follow_up_windows.transits("2027-10-21", "2027-10-25")] == [1]

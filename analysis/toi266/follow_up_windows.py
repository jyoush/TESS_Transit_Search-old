"""When the 5.84-day signal could next be tested: CHEOPS windows, nights at Paranal, velocities needed.

Predicts mid-transit times from the joint-fit ephemeris (`output/joint_fit.json`), moves them from the
solar-system barycentre to their arrival at Earth (up to 7 minutes earlier for this star), keeps those
where the star is further from the Sun than CHEOPS allows, and those that fall in a dark night at
Paranal (NGTS, ESPRESSO). The CHEOPS windows are a Sun-angle estimate only, not the mission's Visibility Tool:
Earth occultations and the South Atlantic Anomaly are ignored. Needs `astropy`; writes
`output/follow_up_windows.json`.
"""

import json
import math
from pathlib import Path

import numpy as np

RA, DEC = 26.2096483310017, -18.4009077127299
HERE = Path(__file__).parent
DURATION_H = 3.09  # first to last contact, README transit fit
SUN_EXCLUSION_DEG = 115.0  # CHEOPS Observers Manual (Running Call): 115 deg since 25 October 2025
PARANAL = dict(lat=-24.6157, lon=-70.3976, height=2400.0)
MIN_ALTITUDE_DEG = 30.0  # airmass 2
SUN_BELOW_DEG = -12.0  # nautical darkness
BASELINE_H = 1.0  # out-of-transit time wanted on each side
K_ROCKY = 1.13  # m/s, a 3 Earth-mass planet at this period (README velocity section)


def predicted(n, t0, t0_err, period, period_err):
    """Mid-transit time of cycle `n` and its 1-sigma error, with the two errors taken as independent."""
    return t0 + n * period, math.hypot(t0_err, n * period_err)


def runs(flags):
    """(first, last) index of every run of True in `flags`."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(flags, int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def velocities_needed(k, scatter, sigma):
    """Velocities, spread evenly in phase, for a circular-orbit amplitude `k` to reach `sigma`."""
    return math.ceil(2 * (sigma * scatter / k) ** 2)


def ephemeris():
    post = json.loads((HERE / "output" / "joint_fit.json").read_text())["posterior"]
    t0, *t0_err = post["candidate_t0_first"]
    period, *period_err = post["candidate_period"]
    return 2457000 + t0, max(t0_err), period, max(period_err)


def site():
    import astropy.units as u
    from astropy.coordinates import EarthLocation

    return EarthLocation(
        lat=PARANAL["lat"] * u.deg, lon=PARANAL["lon"] * u.deg, height=PARANAL["height"] * u.m
    )


def at_earth(bjd_tdb):
    """When light that passes the barycentre at `bjd_tdb` reaches Earth, as an astropy Time (TDB)."""
    from astropy.time import Time

    passing = Time(bjd_tdb, format="jd", scale="tdb", location=site())
    return passing - passing.light_travel_time(star(), "barycentric")


def transits(start, end):
    """Cycle number, arrival at Earth (astropy Time) and 1-sigma error in minutes of each transit
    from the start of the day `start` to the end of the day `end`."""
    import astropy.units as u
    from astropy.time import Time

    eph = ephemeris()
    first = math.ceil((Time(start).jd - 1 - eph[0]) / eph[2])
    last = math.floor((Time(end).jd + 2 - eph[0]) / eph[2])
    out = []
    for n in range(first, last + 1):
        mid, err = predicted(n, *eph)
        mid = at_earth(mid)
        if Time(start) <= mid < Time(end) + 1 * u.day:
            out.append((n, mid, err * 1440))
    return out


def star():
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    return SkyCoord(RA * u.deg, DEC * u.deg)


def cheops_windows(start, end):
    """Date ranges in which the star is more than the Sun exclusion angle from the Sun."""
    import astropy.units as u
    from astropy.coordinates import get_sun
    from astropy.time import Time

    days = Time(start) + np.arange(int(Time(end).jd - Time(start).jd) + 1) * u.day
    apart = get_sun(days).separation(star()).deg > SUN_EXCLUSION_DEG
    return [(days[a].iso[:10], days[b].iso[:10]) for a, b in runs(apart)]


def cheops_can_point(mid):
    """Whether the star is outside the Sun exclusion angle from first to last contact."""
    import astropy.units as u
    from astropy.coordinates import get_sun

    ends = mid + np.array([-1, 1]) * DURATION_H / 2 / 24 * u.day
    return bool(np.all(get_sun(ends).separation(star()).deg > SUN_EXCLUSION_DEG))


def night_fraction(mid, pad_h):
    """Fraction of the transit, widened by `pad_h` hours each side, with the star up in a dark Paranal sky."""
    import astropy.units as u
    from astropy.coordinates import AltAz, get_sun

    half = DURATION_H / 2 + pad_h
    times = mid + np.linspace(-half, half, 61) / 24 * u.day
    frame = AltAz(obstime=times, location=site())
    up = star().transform_to(frame).alt.deg > MIN_ALTITUDE_DEG
    dark = get_sun(times).transform_to(frame).alt.deg < SUN_BELOW_DEG
    return float(np.mean(up & dark))


def paranal(start, end):
    rows = transits(start, end)
    full = [t.utc.iso[:16] for _, t, _ in rows if night_fraction(t, BASELINE_H) == 1]
    bare = [t.utc.iso[:16] for _, t, _ in rows if night_fraction(t, 0) == 1]
    half = [t.utc.iso[:16] for _, t, _ in rows if night_fraction(t, 0) >= 0.5]
    return dict(
        transits=len(rows),
        whole_transit_with_baseline=full,
        whole_transit_only=bare,
        half_or_more_of_transit=len(half),
    )


def main(today="2026-11-23"):
    import warnings

    warnings.simplefilter("ignore")  # astropy warns about leap seconds for future dates
    windows = cheops_windows(today, "2029-12-31")
    out = dict(
        computed_from=today,
        ephemeris=dict(zip(("t0_bjd_tdb", "t0_err_d", "period_d", "period_err_d"), ephemeris())),
        cheops=dict(sun_exclusion_deg=SUN_EXCLUSION_DEG, windows=[]),
        paranal=dict(
            min_altitude_deg=MIN_ALTITUDE_DEG,
            sun_below_deg=SUN_BELOW_DEG,
            baseline_h=BASELINE_H,
            season_2026_27=paranal(today, "2027-03-31"),
            season_2027_28=paranal("2027-06-01", "2028-03-31"),
        ),
        velocities_for_k_1p13=[
            dict(
                scatter_ms=s,
                three_sigma=velocities_needed(K_ROCKY, s, 3),
                five_sigma=velocities_needed(K_ROCKY, s, 5),
            )
            for s in (1.0, 1.5, 2.0, 3.0)
        ],
    )
    for a, b in windows:
        rows = [row for row in transits(a, b) if cheops_can_point(row[1])]
        out["cheops"]["windows"].append(
            dict(
                start=a,
                end=b,
                transits=len(rows),
                first_utc=rows[0][1].utc.iso[:16],
                last_utc=rows[-1][1].utc.iso[:16],
                one_sigma_minutes=[round(rows[0][2], 1), round(rows[-1][2], 1)],
            )
        )
    (HERE / "output" / "follow_up_windows.json").write_text(
        json.dumps(out, indent=1, allow_nan=False) + "\n", newline="\n"
    )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

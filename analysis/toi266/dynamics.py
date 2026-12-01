"""Can a third planet at 5.84 days keep its orbit around HIP 8152, and how far would
planets b and c move its transits? N-body runs with REBOUND (Rein & Liu 2012).

The model is the star, the two confirmed planets and the unconfirmed 5.84-day candidate,
each placed so that it transits at its measured time. An orbit that survives shows the
candidate is allowed there. It is not evidence that the candidate exists.
"""

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

G = 2.9591220828559e-4  # AU^3 / (solar mass day^2)
EARTH = 3.0034896e-6  # solar masses
YEAR = 365.25
STAR_MASS = (0.91, 0.06)  # Akana Murphy et al. 2023, the star of the transit fit
# Period (d), a transit time (BTJD), mass and its error (Earth masses), inclination (deg).
# b and c: Hobson et al. 2026. Candidate: output/fit.json, with the mass of a rocky planet
# of its radius, which the velocities allow (README).
PLANETS = {
    "candidate": dict(period=5.839278, epoch=1387.2577, mass=3.0, mass_err=0.0, inc=88.82),
    "b": dict(period=10.751014, epoch=1393.0855, mass=7.39, mass_err=0.92, inc=88.35),
    "c": dict(period=19.6055, epoch=1398.2917, mass=9.00, mass_err=1.20, inc=89.33),
}
START, TESS_END = 1380.0, 4320.0  # BTJD: before sector 3, after sector 108
OUTPUT = Path(__file__).parent / "output" / "dynamics.json"


def system(mass=None, ecc=None, peri=None, node=None, period=None, star=STAR_MASS[0]):
    """The star and the three planets at START, each placed to transit at its epoch.

    The observer looks down the z axis, so a planet transits where its orbit comes nearest
    to +z. Each argument is a dictionary by planet name (Earth masses, degrees, days); a
    planet left out has its measured mass, period and inclination, a circular orbit, and
    no twist of its orbit about the line of sight.
    """
    import rebound

    sim = rebound.Simulation()
    sim.G, sim.t = G, START
    sim.add(m=star)
    for name, planet in PLANETS.items():
        e = (ecc or {}).get(name, 0.0)
        w = np.radians((peri or {}).get(name, 0.0))
        days = (period or {}).get(name, planet["period"])
        f = np.pi / 2 - w  # true anomaly at mid-transit
        E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f / 2), np.sqrt(1 + e) * np.cos(f / 2))
        sim.add(
            m=(mass or {}).get(name, planet["mass"]) * EARTH,
            P=days,
            e=e,
            omega=w,
            inc=np.radians(planet["inc"]),
            Omega=np.radians((node or {}).get(name, 0.0)),
            M=E - e * np.sin(E) + 2 * np.pi * (START - planet["epoch"]) / days,
            primary=sim.particles[0],
        )
    sim.move_to_com()
    return sim


def orbits(sim):
    """The orbit of each planet about the star."""
    return [sim.particles[i].orbit(primary=sim.particles[0]) for i in range(1, len(PLANETS) + 1)]


def hill_spacing(sim):
    """The gap between neighbouring orbits in mutual Hill radii, and the smallest such
    radius in AU."""
    star, found = sim.particles[0].m, orbits(sim)
    gaps, radii = [], []
    for i in range(len(found) - 1):
        inner, outer = found[i], found[i + 1]
        pair = sim.particles[i + 1].m + sim.particles[i + 2].m
        radii.append((pair / (3 * star)) ** (1 / 3) * (inner.a + outer.a) / 2)
        gaps.append((outer.a - inner.a) / radii[-1])
    return gaps, min(radii)


def overlap(found):
    """Whether any orbit reaches out to where the next one reaches in."""
    return any(a.a * (1 + a.e) > b.a * (1 - b.e) for a, b in zip(found, found[1:]))


def approach(sim, i):
    """Negative while planet i closes on the star in the sky, positive while it recedes."""
    star, planet = sim.particles[0], sim.particles[i]
    return (planet.x - star.x) * (planet.vx - star.vx) + (planet.y - star.y) * (
        planet.vy - star.vy
    )


def transit_times(sim, until=TESS_END, step=0.1):
    """Mid-transit times of every planet up to `until`, found by bisection (IAS15)."""
    sim.integrator = "ias15"
    names = list(PLANETS)
    times = {name: [] for name in names}
    before = [approach(sim, i + 1) for i in range(len(names))]
    while sim.t < until:
        left = sim.t
        sim.integrate(left + step)
        right = sim.t
        after = [approach(sim, i + 1) for i in range(len(names))]
        for i, name in enumerate(names):
            in_front = sim.particles[i + 1].z > sim.particles[0].z
            if before[i] < 0 <= after[i] and in_front:
                low, high = left, right
                while high - low > 1e-8:
                    middle = (low + high) / 2
                    sim.integrate(middle)
                    if approach(sim, i + 1) < 0:
                        low = middle
                    else:
                        high = middle
                times[name].append((low + high) / 2)
                sim.integrate(right)
        before = after
    return {name: np.array(found) for name, found in times.items()}


def timing_shifts(times):
    """Minutes by which each transit departs from the best constant period, and that period."""
    number = np.arange(len(times))
    period, first = np.polyfit(number, times, 1)
    return (times - first - period * number) * 1440, float(period)


def matched(setup, rounds=2):
    """The setup with starting periods nudged until the simulated transits keep the
    measured periods: the planets' pulls shift the average period by about 1 part in
    10,000, which is days of drift by 2026."""
    setup = dict(setup, period=dict(setup.get("period") or {}))
    for _ in range(rounds):
        times = transit_times(system(**setup))
        for name, planet in PLANETS.items():
            start = setup["period"].get(name, planet["period"])
            setup["period"][name] = start * planet["period"] / timing_shifts(times[name])[1]
    return setup


def predicted_shifts(setup):
    """Transit timing shifts of each planet over the TESS years, in minutes."""
    times = transit_times(system(**matched(setup)))
    out = {}
    for name, found in times.items():
        shifts, _ = timing_shifts(found)
        out[name] = dict(
            rms=float(shifts.std()),
            peak_to_peak=float(np.ptp(shifts)),
            times=found.round(5).tolist(),
            shifts=shifts.round(4).tolist(),
        )
    return out


def survival(setup, years, megno=False, samples=200, step=40, seed=266):
    """Run the system for `years` with WHFast, `step` steps to an orbit of the candidate,
    and say whether the orbits hold.

    A run ends early, and counts as unstable, when two planets pass within a mutual Hill
    radius or one goes beyond 1 AU. `crossed` records orbits that overlapped at the start
    or at any of the sampled times, `megno` the chaos indicator (2 for regular motion),
    which follows a small displacement of the system drawn with `seed`.
    """
    import rebound

    sim = system(**setup)
    sim.integrator = "whfast"
    start = orbits(sim)
    sim.dt = start[0].P / step
    spacing, radius = hill_spacing(sim)
    sim.exit_min_distance, sim.exit_max_distance = radius, 1.0
    if megno:
        sim.init_megno(seed=seed)
    ecc = np.array([orbit.e for orbit in start])
    drift, crossed, ended = np.zeros(len(start)), overlap(start), ""
    began = time.time()
    for when in START + np.linspace(0, years * YEAR, samples + 1)[1:]:
        try:
            sim.integrate(when)
        except rebound.Encounter:
            ended = "close encounter"
        except rebound.Escape:
            ended = "escape"
        if ended:
            break
        now = orbits(sim)
        ecc = np.maximum(ecc, [orbit.e for orbit in now])
        drift = np.maximum(drift, [abs(o.P / s.P - 1) for o, s in zip(now, start)])
        crossed |= overlap(now)
    return dict(
        stable=not ended,
        ended=ended,
        years=float((sim.t - START) / YEAR),
        hill_spacing=[round(float(g), 2) for g in spacing],
        crossed=bool(crossed),
        max_ecc=ecc.round(5).tolist(),
        period_drift=drift.tolist(),
        megno=float(sim.megno()) if megno else None,
        seconds=round(time.time() - began),
    )


def held(result, drift=0.01):
    """Whether a run kept all three planets, each within 1% of its starting period."""
    return result["stable"] and max(result["period_drift"]) < drift


def draw(rng, ecc_scale=0.05, node_scale=2.0):
    """One system the measurements allow: b, c and the star within their errors, the
    candidate between 2 and 4 Earth masses, small eccentricities (Rayleigh), any
    orientation of each ellipse, and orbits twisted a few degrees about the line of sight."""
    names = list(PLANETS)
    mass = {n: max(0.5, rng.normal(PLANETS[n]["mass"], PLANETS[n]["mass_err"])) for n in names}
    mass["candidate"] = rng.uniform(2, 4)
    return dict(
        mass=mass,
        star=float(rng.normal(*STAR_MASS)),
        ecc={n: float(min(rng.rayleigh(ecc_scale), 0.5)) for n in names},
        peri={n: float(rng.uniform(0, 360)) for n in names},
        node={n: float(rng.normal(0, node_scale)) for n in names},
    )


def eccentric(rng, candidate, c):
    """The measured masses with the candidate and planet c at set eccentricities, ellipses
    pointing anywhere."""
    return dict(
        ecc=dict(candidate=candidate, c=c), peri={n: float(rng.uniform(0, 360)) for n in PLANETS}
    )


def run(setups, processes, **options):
    """`survival` of each setup, on several cores, with its setup attached."""
    with Pool(processes) as pool:
        results = pool.map(partial(survival, **options), setups)
    return [dict(result, setup=setup) for result, setup in zip(results, setups)]


def write(data, path):
    """JSON with one run to a line."""
    with open(path, "w") as file:
        print("{", file=file)
        for i, (key, value) in enumerate(data.items()):
            comma = "," if i < len(data) - 1 else ""
            if isinstance(value, list):
                print(f" {json.dumps(key)}: [", file=file)
                for j, run in enumerate(value):
                    print(
                        "  "
                        + json.dumps(run, allow_nan=False)
                        + ("," if j < len(value) - 1 else ""),
                        file=file,
                    )
                print(" ]" + comma, file=file)
            else:
                print(
                    f" {json.dumps(key)}: {json.dumps(value, allow_nan=False)}{comma}", file=file
                )
        print("}", file=file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "steps",
        nargs="*",
        default=["timing", "nominal", "step", "draws", "eccentricity", "periods"],
    )
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--nominal-years", type=float, default=1e6)
    parser.add_argument("--years", type=float, default=1e5)
    parser.add_argument("--map-years", type=float, default=3e3)
    parser.add_argument("--draws", type=int, default=40)
    parser.add_argument("--orientations", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    import rebound

    out = dict(rebound=rebound.__version__, star_mass=STAR_MASS[0], planets=PLANETS)

    def save():
        kept = json.loads(args.output.read_text()) if args.output.exists() else {}
        write({**kept, **out}, args.output)

    rng = np.random.default_rng(266)
    drawn = [draw(rng) for _ in range(max(args.draws, 200))]
    if "timing" in args.steps:
        with Pool(args.processes) as pool:
            shifts = pool.map(predicted_shifts, [{}] + drawn[:200])
        strongest = max(shifts[1:], key=lambda s: s["candidate"]["peak_to_peak"])
        summary = {
            name: dict(
                nominal_rms=shifts[0][name]["rms"],
                nominal_peak_to_peak=shifts[0][name]["peak_to_peak"],
                draws_peak_to_peak=np.percentile(
                    [s[name]["peak_to_peak"] for s in shifts[1:]], [50, 95, 100]
                ).tolist(),
            )
            for name in PLANETS
        }
        out["timing"] = dict(
            minutes=summary,
            draws=len(shifts) - 1,
            nominal=shifts[0]["candidate"],
            strongest=strongest["candidate"],
        )
        print(json.dumps(summary, indent=1), flush=True)
        save()
    if "nominal" in args.steps:
        out["nominal"] = run([{}], 1, years=args.nominal_years, megno=True)[0]
        print("nominal", out["nominal"], flush=True)
        save()
    if "step" in args.steps:  # is the slow rise of MEGNO in the long run the integrator's?
        tries = [(step, years, 266) for step in (40, 87.3) for years in (4e4, 1e5)]
        tries.append((40, 1e5, 267))  # the same run with another starting displacement
        with Pool(args.processes) as pool:
            found = [
                pool.apply_async(survival, ({}, years), dict(megno=True, step=step, seed=seed))
                for step, years, seed in tries
            ]
            out["step"] = [
                dict(step=step, years=years, seed=seed, megno=result.get()["megno"])
                for (step, years, seed), result in zip(tries, found)
            ]
        print("step", out["step"], flush=True)
        save()
    if "draws" in args.steps:
        out["draws"] = run(drawn[: args.draws], args.processes, years=args.years)
        print(
            "draws: kept all three planets",
            sum(r["stable"] for r in out["draws"]),
            "and their periods",
            sum(map(held, out["draws"])),
            "of",
            len(out["draws"]),
            flush=True,
        )
        save()
    if "eccentricity" in args.steps:
        grid = [(e, c) for c in (0.0, 0.2) for e in np.arange(0, 0.41, 0.05).round(2)]
        setups = [eccentric(rng, e, c) for e, c in grid for _ in range(args.orientations)]
        out["eccentricity"] = run(setups, args.processes, years=args.years)
        for e, c in grid:
            runs = [
                r
                for r in out["eccentricity"]
                if (r["setup"]["ecc"]["candidate"], r["setup"]["ecc"]["c"]) == (e, c)
            ]
            print(
                "candidate e %.2f, c e %.1f: kept all three planets %d and their periods %d"
                " of %d" % (e, c, sum(r["stable"] for r in runs), sum(map(held, runs)), len(runs)),
                flush=True,
            )
        save()
    if "periods" in args.steps:
        setups = [
            dict(period=dict(candidate=float(p)), ecc=dict(candidate=float(e)))
            for e in (0.0, 0.05, 0.1, 0.2)
            for p in np.arange(3.0, 9.51, 0.1).round(2)
        ]
        out["periods"] = run(setups, args.processes, years=args.map_years, megno=True)
        save()


if __name__ == "__main__":
    main()

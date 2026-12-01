"""How often the search finds a planet the size of the 5.84-day candidate on HIP 8152.

Fake planets are added to the star's own light curves at other periods (4 to 8 days), with
the candidate masked, and the survey's search is run on each exactly as it ran on the star:
`src.search.search` with planets b and c masked at their catalogued times. A fake planet
counts as recovered by the survey's own rule (`src.survey.same_transits` on a signal that
passes the detection thresholds). Each trial also measures how much of the dip the two
detrending steps keep. Reads toi266.npz and output/fit.json; writes
output/injection_recovery.csv, .json and .png.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src import inject, search, survey, tess  # noqa: E402
from config import SEARCH_DURATIONS  # noqa: E402
from src.features import flatten, phase_time, signal_features  # noqa: E402

TIC = 164767175
RSTAR = 0.95  # solar radii, Akana Murphy et al. 2023
EARTH = 0.0091577  # Earth radii in a solar radius
PERIODS = (4.0, 8.0)
OTHER_RADII = (1.0, 1.15, 1.5, 1.75, 2.0)  # Earth radii, besides the candidate's
SEARCHED = (3, 30, 97)  # the sectors the survey had when it found the signal
SEED = 266
MASK_SHIFTS = (5, 20)  # minutes, rms: how far the masks of b and c are moved
MASK_TRIALS = 48
SNR_EDGES = (0, 7, 8, 9, 10, np.inf)  # of a fake planet measured at its true times


def star():
    """The five-sector light curves, the catalogued planets the survey masks, and the
    fitted candidate."""
    data = np.load(HERE / "toi266.npz")
    target = dict(
        time=data["time"],
        flux=data["flux"].astype(np.float32),
        sector=data["sector"],
        column=data["column"].astype(np.float32),
        row=data["row"].astype(np.float32),
    )
    catalogue = pd.read_csv(HERE.parents[1] / "data" / "toi_catalogue.csv")
    known = survey.toi_inputs(tess.tidy_tois(catalogue))[0][TIC]
    with open(HERE / "output" / "fit.json") as file:
        fit = json.load(file)["density prior"]
    return target, list(known), fit


def sectors_of(target, sectors):
    keep = np.isin(target["sector"], sectors)
    return {name: values[keep] for name, values in target.items()}


def fake_planet(rng, start, fit, radius=None):
    """A planet with the candidate's fitted shape at a random period and phase.

    `radius` is in Earth radii; None is the candidate's own fitted radius ratio.
    """
    period = float(rng.uniform(*PERIODS))
    planet = dict(
        period=period,
        epoch=float(start + rng.uniform(0, period)),
        ratio=fit["k"] if radius is None else radius * EARTH / RSTAR,
        impact=fit["b"],
        density=fit["rho"],
    )
    planet = {key: value[0] if isinstance(value, list) else value for key, value in planet.items()}
    planet["duration"] = float(
        inject.duration(planet["period"], planet["ratio"], planet["impact"], planet["density"])
    )
    return planet


def model(planet, t):
    return inject.transit_model(
        t, *(planet[key] for key in ("period", "epoch", "ratio", "impact", "density"))
    )


def kept(with_planet, without, expected, inside):
    """Share of a planet's dip left by a detrending step: the flux the planet removed in
    transit, over what it removed before detrending. The same light curve without the
    planet is subtracted, so the star's noise cancels."""
    if not inside.any() or not expected[inside].sum() > 0:
        return np.nan
    return float((without[inside] - with_planet[inside]).sum() / expected[inside].sum())


def detrending(target, masked, planet, clean):
    """Share of the dip kept by the search's detrending, which does not know where the
    transits are, and by the vetting's, which masks them once the signal is found."""
    injected = inject.inject(target, planet)
    signal = (planet["period"], planet["epoch"], planet["duration"])
    out = {}
    series = search.prepare(injected, masked)
    if series is not None and len(series[0]) == len(clean[0]):
        t = series[0]
        inside = np.abs(phase_time(t, *signal[:2])) < signal[2] / 2
        out["kept_by_search"] = kept(series[1], clean[1], 1 - model(planet, t), inside)
    flat, bare = flatten(injected, [signal] + masked), flatten(target, [signal] + masked)
    if len(flat["time"]) == len(bare["time"]):
        t = flat["time"]
        inside = np.abs(phase_time(t, *signal[:2])) < signal[2] / 2
        out["kept_by_vetting"] = kept(flat["flux"], bare["flux"], 1 - model(planet, t), inside)
    return out


def if_picked(injected, masked, planet):
    """What the detection thresholds make of the planet at its true period and times, at
    the one of the search's box lengths with the highest signal-to-noise (the search too
    keeps one box length per signal, see `search.refine`): a miss with a signal that passes
    them is a miss of the periodogram, which put another peak first."""
    best = None
    for duration in SEARCH_DURATIONS:
        signal = (planet["period"], planet["epoch"], duration)
        lc = flatten(injected, [signal] + masked)
        row = signal_features(lc, *signal)
        row["repeat_snr"], row["deepest_share"], _ = search.repeat_test(lc, *signal)
        if best is None or row.get("snr", 0) > best.get("snr", 0):
            best = row
    return dict(
        snr_if_picked=float(best.get("snr", np.nan)), passes_if_picked=bool(search.passes(best))
    )


def covered(target, planet):
    """Transits of the planet with at least half their length observed."""
    t = target["time"]
    inside = np.abs(phase_time(t, planet["period"], planet["epoch"])) < planet["duration"] / 2
    number = np.round((t[inside] - planet["epoch"]) / planet["period"]).astype(int)
    count = np.unique(number, return_counts=True)[1]
    return int((count >= 0.5 * planet["duration"] / np.median(np.diff(t))).sum())


def trial(target, masked, planet, clean):
    """Search the star with one fake planet added and say what became of it.

    `outcome` is "recovered" (a detection with the planet's period and transit times),
    "below thresholds" (the search's signal is the planet but fails the detection
    thresholds) or "missed" (the search's strongest signal is something else). The
    search's first signal is kept either way, so a miss says which peak it took instead.
    """
    out = dict(
        outcome="missed",
        transits=covered(target, planet),
        **{f"injected_{key}": value for key, value in planet.items()},
    )
    injected = inject.inject(target, planet)
    rows = search.search(injected, masked)
    out["first_at_planet_period"] = bool(
        rows and survey.same_period(rows[0]["period"], planet["period"]) is not None
    )
    if rows:
        out.update(
            first_period=rows[0]["period"],
            first_epoch=rows[0]["epoch"],
            first_duration_hours=rows[0]["duration_hours"],
            first_snr=rows[0].get("snr", np.nan),
        )
    for row in rows:
        if not survey.same_transits(row, planet):
            continue
        # The cadences the reported depth is measured on: the masked ones are left out.
        t = flatten(
            injected, [(row["period"], row["epoch"], row["duration_hours"] / 24)] + masked
        )["time"]
        box = np.abs(phase_time(t, row["period"], row["epoch"])) < row["duration_hours"] / 48
        out.update(
            outcome="recovered" if row["detected"] else "below thresholds",
            rank=row["rank"],
            period=row["period"],
            epoch=row["epoch"],
            duration_hours=row["duration_hours"],
            snr=row["snr"],
            n_transits=row.get("n_transits"),
            depth_ppm=row["depth_ppm"],
            # What the same box holds of the planet alone, before noise and detrending.
            injected_box_ppm=float((1 - model(planet, t[box])).mean() * 1e6),
        )
        break
    out.update(if_picked(injected, masked, planet))
    out.update(detrending(target, masked, planet, clean))
    return out


def fake_planets(start, fit, counts):
    """(radius, planet) pairs: `counts` maps a radius (None is the candidate's) to its
    number of fake planets."""
    return [
        (
            radius,
            fake_planet(
                np.random.default_rng([SEED, i, round(1000 * (radius or 0))]), start, fit, radius
            ),
        )
        for radius, count in counts.items()
        for i in range(count)
    ]


def trials(target, masked, fit, planets, jobs):
    """Every trial on one set of sectors, one row per fake planet."""
    clean = search.prepare(target, masked)
    rows = Parallel(n_jobs=jobs)(
        delayed(trial)(target, masked, planet, clean) for _, planet in planets
    )
    table = pd.DataFrame(rows)
    table.insert(
        0, "radius_earth", [fit["Rp"][0] if radius is None else radius for radius, _ in planets]
    )
    table.insert(1, "candidate_size", [radius is None for radius, _ in planets])
    return table


def interval(found, total, z=1.96):
    """Wilson 95% interval of a share."""
    if not total:
        return [None, None]
    share = found / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = (
        z
        * np.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
        / (1 + z * z / total)
    )
    return [round(float(centre - half), 4), round(float(centre + half), 4)]


def recovery(table):
    found = int((table.outcome == "recovered").sum())
    return dict(
        planets=len(table),
        recovered=found,
        share=round(found / len(table), 4) if len(table) else None,
        interval95=interval(found, len(table)),
        below_thresholds=int((table.outcome == "below thresholds").sum()),
        # Missed although the planet passes the thresholds at its true times: the
        # search's first signal was at another period, or at the planet's period
        # (or a harmonic) with other transit times.
        missed_by_periodogram=int(
            (
                (table.outcome == "missed")
                & table.passes_if_picked
                & ~table.first_at_planet_period
            ).sum()
        ),
        missed_at_planet_period=int(
            (
                (table.outcome == "missed") & table.passes_if_picked & table.first_at_planet_period
            ).sum()
        ),
        passes_if_picked=int(table.passes_if_picked.sum()),
    )


def spread(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    low, middle, high = np.percentile(values, [16, 50, 84])
    return dict(
        median=round(float(middle), 4),
        low16=round(float(low), 4),
        high84=round(float(high), 4),
        count=len(values),
    )


def summary(table):
    """Recovery by size and by period, and what happens to the depth, for one set of sectors."""
    same = table[table.candidate_size]
    found = same[same.outcome == "recovered"]
    edges = np.arange(PERIODS[0], PERIODS[1] + 1)
    missed = same[(same.outcome == "missed") & same.passes_if_picked]
    return dict(
        candidate_size=recovery(same),
        # Periods (to 0.1 day) the search returned most often in place of a fake planet
        # that passes the thresholds at its true times.
        first_period_when_missed={
            f"{period:.1f}": int(count)
            for period, count in missed.first_period.round(1).value_counts().head(5).items()
        },
        by_period={
            f"{low:g} to {low + 1:g} d": recovery(
                same[(same.injected_period >= low) & (same.injected_period < low + 1)]
            )
            for low in edges[:-1]
        },
        by_transits={
            str(int(n)): recovery(same[same.transits == n]) for n in sorted(same.transits.unique())
        },
        by_radius={
            f"{radius:.2f}": recovery(group) for radius, group in table.groupby("radius_earth")
        },
        by_snr_if_picked={
            f"{low:g} to {high:g}": recovery(
                same[(same.snr_if_picked >= low) & (same.snr_if_picked < high)]
            )
            for low, high in zip(SNR_EDGES[:-1], SNR_EDGES[1:])
        },
        depth=dict(
            kept_by_search_detrending=spread(same.kept_by_search),
            kept_by_vetting_detrending=spread(same.kept_by_vetting),
            reported_over_injected_when_recovered=spread(found.depth_ppm / found.injected_box_ppm)
            if len(found)
            else None,
            snr_when_recovered=spread(found.snr) if len(found) else None,
            snr_if_picked=spread(same.snr_if_picked),
        ),
    )


def same_dips(t, signal, other):
    """Share of the in-transit samples of one (period, epoch, duration) that lie in the
    transits of the other, over whichever has fewer."""
    inside = [
        np.abs(phase_time(t, period, epoch)) < duration / 2
        for period, epoch, duration in (signal, other)
    ]
    return (inside[0] & inside[1]).sum() / max(min(inside[0].sum(), inside[1].sum()), 1)


def lost_to(table, t, signal):
    """Fake planets of the candidate's size that pass the thresholds at their true times
    and were missed because the search returned `signal` instead: its first signal has
    more than half of its transits in common with it."""
    same = table[table.candidate_size]
    missed = same[(same.outcome == "missed") & same.passes_if_picked]
    return int(
        sum(
            same_dips(
                t, signal, (row.first_period, row.first_epoch, row.first_duration_hours / 24)
            )
            > 0.5
            for row in missed.itertuples()
        )
    )


def as_found(target, known):
    """The search on the star as it is, nothing injected: its signals, strongest first."""
    keys = (
        "rank",
        "period",
        "epoch",
        "duration_hours",
        "depth_ppm",
        "snr",
        "n_transits",
        "detected",
    )
    return [
        {
            key: (bool(row[key]) if key == "detected" else round(float(row[key]), 5))
            for key in keys
            if key in row
        }
        for row in search.search(target, known)
    ]


def first_signal(target, masked):
    row = search.search(target, masked)[0]
    return float(row["period"]), bool(row["detected"])


def with_masks_moved(target, known, candidate, jobs):
    """How often the search still returns the candidate, nothing injected, when the masks
    of planets b and c are moved in time by a few minutes: a detection that depends on
    which samples the masks happen to remove is at the search's limit."""
    rng, out = np.random.default_rng(SEED), {}
    for minutes in MASK_SHIFTS:
        masks = [
            [
                (period, epoch + rng.normal(0, minutes / 1440), duration)
                for period, epoch, duration in known
            ]
            for _ in range(MASK_TRIALS)
        ]
        first = Parallel(n_jobs=jobs)(delayed(first_signal)(target, m) for m in masks)
        found = sum(
            detected and survey.same_period(period, candidate[0]) == 1
            for period, detected in first
        )
        out[f"{minutes} min"] = dict(
            searches=len(first),
            candidate_found=int(found),
            other_periods=sorted(
                {
                    round(period, 2)
                    for period, detected in first
                    if survey.same_period(period, candidate[0]) != 1
                }
            ),
        )
    return out


def figure(tables, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    edges = np.arange(PERIODS[0], PERIODS[1] + 1)
    for (name, table), colour in zip(tables.items(), ("tab:blue", "tab:orange")):
        groups = [(radius, recovery(group)) for radius, group in table.groupby("radius_earth")]
        share = np.array([r["share"] for _, r in groups])
        low, high = np.array([r["interval95"] for _, r in groups]).T
        axes[0].errorbar(
            [radius for radius, _ in groups],
            100 * share,
            100 * np.array([share - low, high - share]),
            marker="o",
            capsize=3,
            color=colour,
            label=name,
        )
        same = table[table.candidate_size]
        bins = [
            (a + 0.5, recovery(same[(same.injected_period >= a) & (same.injected_period < a + 1)]))
            for a in edges[:-1]
        ]
        bins = [(middle, r) for middle, r in bins if r["planets"]]
        share = np.array([r["share"] for _, r in bins])
        low, high = np.array([r["interval95"] for _, r in bins]).T.reshape(2, -1)
        axes[1].errorbar(
            [middle for middle, _ in bins],
            100 * share,
            100 * np.array([share - low, high - share]),
            marker="o",
            capsize=3,
            color=colour,
            label=name,
        )
        found = same[same.outcome == "recovered"]
        axes[2].hist(
            found.depth_ppm / found.injected_box_ppm,
            bins=np.arange(0.4, 2.01, 0.1),
            histtype="step",
            color=colour,
            label=f"{name}, recovered",
        )
    axes[0].set(
        xlabel="Planet radius (Earth radii)",
        ylabel="Recovered (%)",
        ylim=(0, 100),
        title="Recovery by size, periods 4 to 8 days",
    )
    axes[1].set(
        xlabel="Injected period (days)",
        ylabel="Recovered (%)",
        ylim=(0, 100),
        title="Recovery of the candidate's size by period",
    )
    axes[2].set(
        xlabel="Depth the search reports / depth injected",
        ylabel="Fake planets",
        title="Depth of the candidate's size when recovered",
    )
    axes[2].axvline(1, color="grey", linewidth=0.8)
    axes[2].set_ylim(0, 1.4 * axes[2].get_ylim()[1])
    for axis, place in zip(axes, ("upper left", "upper right", "upper left")):
        axis.legend(fontsize=8, loc=place)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--planets", type=int, default=500, help="fake planets of the candidate's size"
    )
    parser.add_argument(
        "--others", type=int, default=150, help="fake planets at each of the other sizes"
    )
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--output", default="output/injection_recovery")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="summarise the trials already saved instead of running them",
    )
    args = parser.parse_args()
    target, known, fit = star()
    candidate = (fit["P"][0], fit["T0_first"][0], fit["T14_h"][0] / 24)
    planets = fake_planets(
        float(target["time"].min()),
        fit,
        {None: args.planets, **{radius: args.others for radius in OTHER_RADII}},
    )
    sets = {
        "sectors 3, 30, 97 (as searched)": sectors_of(target, SEARCHED),
        "all five sectors": target,
    }
    out = dict(
        candidate=dict(
            period=candidate[0],
            epoch=candidate[1],
            duration_hours=candidate[2] * 24,
            radius_ratio=fit["k"][0],
            radius_earth=fit["Rp"][0],
            depth_ppm=fit["depth_ppm"],
        ),
        periods_days=PERIODS,
        masked=[list(map(float, k)) for k in known],
        sets={},
    )
    saved = None
    if args.reuse:
        # Saved trials belong to the fit and masks they were run with.
        with open(HERE / f"{args.output}.json") as file:
            before = json.load(file)
        if before["candidate"] != out["candidate"] or before["masked"] != out["masked"]:
            sys.exit(
                "the saved trials were run with another fit or other masks: run without --reuse"
            )
        saved = pd.read_csv(HERE / f"{args.output}.csv")
    tables = {}
    for name, lc in sets.items():
        if saved is None:
            table = trials(lc, known + [candidate], fit, planets, args.jobs)
            table.insert(0, "sectors", name)
        else:
            table = saved[saved.sectors == name]
        tables[name] = table
        left = as_found(lc, known + [candidate])
        out["sets"][name] = dict(
            nothing_injected=as_found(lc, known),
            nothing_injected_candidate_masked=left,
            # Misses in which the search returned what it returns with nothing injected.
            missed_for_the_signal_already_there=lost_to(
                table,
                lc["time"],
                (left[0]["period"], left[0]["epoch"], left[0]["duration_hours"] / 24),
            )
            if left
            else 0,
            nothing_injected_masks_moved=with_masks_moved(lc, known, candidate, args.jobs),
            **summary(table),
        )
        print(name, json.dumps(out["sets"][name]["candidate_size"]), flush=True)
    pd.concat(tables.values()).round(6).to_csv(HERE / f"{args.output}.csv", index=False)
    with open(HERE / f"{args.output}.json", "w") as file:
        json.dump(out, file, indent=1)
    figure(tables, HERE / f"{args.output}.png")


if __name__ == "__main__":
    main()

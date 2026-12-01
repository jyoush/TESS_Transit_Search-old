"""Does letting the 5.84-day candidate's transits arrive early or late deepen its folded dip?

Three checks on the detrended TESS data (transit_tests.py writes detrended.npz):
the timing shifts REBOUND predicts (dynamics.py), a free search for a sinusoidal shift,
and the same search on strictly periodic dips injected at other phases, which says how
much a search this free gains from noise alone and how large a shift it could find.
For every dip, real or injected, each shift is tried together with a refitted constant
period and transit time, and scored against the best constant period on its own, so a
shift counts only for what a constant period cannot take up.
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
INFLATE = 1.21  # red noise, as in transit_fit.py
WINDOW = 0.35  # days kept either side of each transit
AMPLITUDES = (5, 10, 15, 20, 30, 45, 60)  # minutes
CYCLES = np.geomspace(20, 3000, 40)  # days per timing cycle; 68 d is the 2:1 beat with b
PHASES = np.arange(12) * np.pi / 6
REACH = np.arange(-70, 71, 5) / 1440  # days a refitted transit time or period may move a transit


def cut(time, flux, err, period, epoch, window=WINDOW):
    """The samples near each transit, in time order: transit number, days from its centre
    on a constant period, flux and weight."""
    number = np.round((time - epoch) / period).astype(int)
    offset = time - epoch - number * period
    near = np.flatnonzero(np.abs(offset) < window)
    near = near[np.argsort(time[near])]
    return number[near], offset[near], flux[near], err[near] ** -2


def dip(number, offset, flux, weight, hours, late=0.0):
    """Depth of a box `hours` long and its chi-squared gain over no dip (negative for a
    brightening). `late` is the days each sample's transit arrives after its constant-period
    time."""
    inside = np.abs(offset - late) < hours / 48
    win, wout = weight[inside].sum(), weight[~inside].sum()
    depth = flux[~inside] @ weight[~inside] / wout - flux[inside] @ weight[inside] / win
    return float(depth), float(np.sign(depth) * depth**2 / (1 / win + 1 / wout))


def transits(sample):
    """The number of each transit that has samples, and which of them each sample is near."""
    return np.unique(sample[0], return_inverse=True)


def scorer(sample, hours):
    """`dip`'s chi-squared gain for many timings at once: a function of the days late of
    each transit (last axis, in the order of `transits`). It adds up running sums between
    the two edges of each box instead of going through the samples."""
    number, offset, flux, weight = sample
    count, which = transits(sample)
    key = which * 10.0 + offset  # rising, as the samples are in time order
    centre = np.arange(len(count)) * 10.0
    weights = np.concatenate([[0.0], np.cumsum(weight)])
    fluxes = np.concatenate([[0.0], np.cumsum(weight * flux)])

    def gain(late):
        first = np.searchsorted(key, centre + late - hours / 48, "right")
        last = np.searchsorted(key, centre + late + hours / 48, "left")
        win = (weights[last] - weights[first]).sum(-1)
        inside = (fluxes[last] - fluxes[first]).sum(-1)
        wout = weights[-1] - win
        depth = (fluxes[-1] - inside) / wout - inside / win
        return np.sign(depth) * depth**2 / (1 / win + 1 / wout)

    return gain


def wave(number, period, minutes, cycle, phase):
    """A sinusoidal timing shift in days for each transit number given."""
    return minutes / 1440 * np.sin(2 * np.pi * number * period / cycle + phase)


def lines(number):
    """Days late for each transit on every other constant period tried: the transit time
    moved by up to 70 minutes and the period by up to 70 minutes at either end of the data."""
    middle, half = (number.max() + number.min()) / 2, (number.max() - number.min()) / 2
    tilt = (number - middle) / half
    return (REACH[:, None, None] + REACH[:, None] * tilt).reshape(-1, len(number))


def settled(sample, hours):
    """Days late for each transit on the constant period that most deepens the dip. It is
    what a fit of the period and transit time would take up of any timing shift."""
    tries = lines(transits(sample)[0])
    return tries[np.argmax(scorer(sample, hours)(tries))]


def best_wave(sample, period, hours):
    """The sinusoidal shift that most deepens the dip: its gain in chi-squared over the best
    constant period, then minutes, days per cycle, phase and the days late of each transit.
    Every sinusoid is tried on every constant period of `lines`, the one the dip had settled
    on included, so that the period and transit time are fitted together with the shift."""
    gain, number = scorer(sample, hours), transits(sample)[0]
    tries = lines(number)
    constant = gain(tries)
    best = (0.0, 0.0, 0.0, 0.0, tries[np.argmax(constant)])
    for cycle in CYCLES:
        for phase in PHASES:
            unit = wave(number, period, 1, cycle, phase)
            for minutes in AMPLITUDES:
                found = gain(tries + minutes * unit)
                if found.max() - constant.max() > best[0]:
                    best = (
                        float(found.max() - constant.max()),
                        float(minutes),
                        float(cycle),
                        float(phase),
                        tries[np.argmax(found)] + minutes * unit,
                    )
    return best


def watched(sample, times, shifts, period, epoch):
    """Predicted shifts (minutes) as days late for each sample, measured from the straight
    line through the transits the data cover, since a constant period absorbs the rest."""
    number = np.round((np.asarray(times) - epoch) / period).astype(int)
    seen = np.isin(number, sample[0])
    line = np.polyfit(number[seen], np.asarray(shifts)[seen], 1)
    late = dict(zip(number, (shifts - np.polyval(line, number)) / 1440))
    return np.array([late[n] for n in sample[0]])


def control(job):
    """A dip of the candidate's depth put into the dip-free data at another phase, with a
    sinusoidal shift of `minutes` (0 for strictly periodic), then searched like the real one.
    Its constant period is refitted, which takes up the part of the shift that looks like
    another transit time or period over the sectors observed."""
    time, clean, err, period, epoch, hours, depth, minutes, cycle, phase = job
    number = np.round((time - epoch) / period).astype(int)
    late = wave(number, period, minutes, cycle, phase)
    inside = np.abs(time - epoch - number * period - late) < hours / 48
    sample = cut(time, clean - depth * inside, err, period, epoch)
    return best_wave(sample, period, hours)[0]


def main(controls=200, draws=200):
    from dynamics import draw, predicted_shifts

    data = np.load(HERE / "detrended.npz")
    time, flux, err = data["t"], data["f"], data["err"] * INFLATE
    fit = json.load(open(HERE / "output" / "fit.json"))["density prior"]
    period, epoch, hours = fit["P"][0], fit["T0_first"][0], fit["T14_h"][0]
    sample = cut(time, flux, err, period, epoch)
    depth, constant = dip(*sample, hours)
    count, which = transits(sample)
    out = dict(
        transit_windows=len(count),
        hours=hours,
        constant_period=dict(depth_ppm=depth * 1e6, chi2_gain=constant),
    )

    rng = np.random.default_rng(266)
    setups = [{}] + [draw(rng) for _ in range(draws)]
    with Pool(8) as pool:
        predicted = pool.map(predicted_shifts, setups)
    gains, swing = [], []
    for model in predicted:
        late = watched(
            sample, model["candidate"]["times"], model["candidate"]["shifts"], period, epoch
        )
        gains.append(dip(*sample, hours, late)[1] - constant)
        swing.append(float(np.ptp(np.unique(late)) * 1440))
    out["predicted"] = dict(
        nominal_gain=gains[0],
        nominal_swing_minutes=swing[0],
        draws=draws,
        gain_percentiles=dict(
            zip(
                ("min", "5", "50", "95", "max"),
                np.percentile(gains[1:], [0, 5, 50, 95, 100]).tolist(),
            )
        ),
        swing_of_best_minutes=swing[int(np.argmax(gains[1:])) + 1],
    )

    line = settled(sample, hours)
    out["refitted_constant_period"] = dict(
        chi2_gain=dip(*sample, hours, line[which])[1] - constant,
        depth_ppm=dip(*sample, hours, line[which])[0] * 1e6,
        minutes_late_first_transit=float(line[0] * 1440),
        minutes_late_last_transit=float(line[-1] * 1440),
    )
    gain, minutes, cycle, phase, late = best_wave(sample, period, hours)
    number = np.round((time - epoch) / period)
    clean = flux + depth * (np.abs(time - epoch - number * period) < hours / 48)
    phases = rng.uniform(0.1, 0.9, controls)

    def jobs(minutes):
        return [
            (
                time,
                clean,
                err,
                period,
                epoch + p * period,
                hours,
                depth,
                minutes,
                float(np.exp(rng.uniform(np.log(30), np.log(2000)))),
                float(rng.uniform(0, 2 * np.pi)),
            )
            for p in phases
        ]

    with Pool(8) as pool:
        periodic = np.array(pool.map(control, jobs(0)))
        found = {m: np.array(pool.map(control, jobs(m))) for m in (10, 20, 30, 45, 60)}
    limit = float(np.percentile(periodic, 95))
    out["free_sinusoid"] = dict(
        gain=gain,
        minutes=minutes,
        cycle_days=cycle,
        phase=phase,
        depth_ppm=dip(*sample, hours, late[which])[0] * 1e6,
        swing_minutes=float(np.ptp(late - np.polyval(np.polyfit(count, late, 1), count)) * 1440),
        periodic_controls=dict(
            n=controls,
            median=float(np.median(periodic)),
            p95=limit,
            max=float(periodic.max()),
            share_at_least_observed=float((periodic >= gain).mean()),
        ),
        shifted_controls={
            str(m): dict(
                median_gain=float(np.median(g)), share_above_p95=float((g > limit).mean())
            )
            for m, g in found.items()
        },
    )
    json.dump(out, open(HERE / "output" / "timing_fold.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

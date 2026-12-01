"""Calibrate each rival peak against its own phase-shifted null (same period, duration and masking)."""

import numpy as np
from common import D, T, detrend, phase_time, window
import json

B = (10.75111, 3962.6010, 2.9 / 24)
C = (19.60535, 3966.5919, 4.3 / 24)
other = window(*B, 1.0) | window(*C, 1.0)


def snr(P, E, dur, sign=1):
    y = 1 + sign * (D["flux"] - 1)
    hide = other | window(P, E, dur, 1.5)
    base = detrend(y, hide)
    ok = np.isfinite(base) & ~other
    f = y / base
    ph = phase_time(T, P, E)
    ins = ok & (np.abs(ph) < dur / 2)
    out = ok & (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 3 * dur)
    if ins.sum() < 30:
        return np.nan
    d = np.mean(f[out]) - np.mean(f[ins])
    return d / np.sqrt(np.var(f[ins]) / ins.sum() + np.var(f[out]) / out.sum())


r = json.load(open("output/null.json"))
out = []
for name, sign in (("real", 1), ("inverted", -1)):
    for pp, hours, _, s0, nt, ee in sorted(r[name], key=lambda x: -x[3])[:4]:
        dd = hours / 24  # the ephemeris fitted in rival_peaks.py, not a new search
        nl = np.array([snr(pp, ee + x * pp, dd, sign) for x in np.linspace(0.1, 0.9, 17)])
        nl = nl[np.isfinite(nl)]
        out.append(
            (
                name,
                round(pp, 3),
                round(hours, 1),
                nt,
                round(float(s0), 1),
                round(float(nl.std()), 2),
                round(float(s0 / nl.std()), 1),
            )
        )
        print(out[-1], flush=True)
json.dump(out, open("output/null2.json", "w"))

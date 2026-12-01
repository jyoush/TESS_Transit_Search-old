import sys
import numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from src.features import phase_time, trend, robust_sigma  # noqa: F401 (re-exported to transit_fit.py)

D = dict(np.load(Path(__file__).parent / "toi266.npz"))
T = D["time"]
SEC = D["sector"]
CAND = (5.83924, 1387.27, 2.208 / 24)
# Published ephemerides (Akana Murphy et al. 2023): period, epoch BTJD, duration d
KNOWN = {"b": (10.75101, 1758.620, 2.9 / 24), "c": (19.6053, 1751.195, 4.3 / 24)}


def refine(P, E, dur, span=0.004, n=161, shift=0.08, m=81, flux=None):
    """Linear ephemeris that maximises the box depth significance on all sectors."""
    f = D["flux"] if flux is None else flux
    best = (-np.inf, P, E)
    tm = np.median(T)
    k = np.round((tm - E) / P)
    Em = E + k * P
    for p in np.linspace(P - span, P + span, n):
        for e in np.linspace(Em - shift, Em + shift, m):
            ins = np.abs(phase_time(T, p, e)) < dur / 2
            near = (np.abs(phase_time(T, p, e)) < 2.5 * dur) & ~ins
            if ins.sum() < 50:
                continue
            s = (np.median(f[near]) - np.mean(f[ins])) * np.sqrt(ins.sum())
            if s > best[0]:
                best = (s, p, e)
    return best[1], best[2]


def window(P, E, dur, width):
    return np.abs(phase_time(T, P, E)) < width * dur


def detrend(y, hide, win=1.0):
    return trend(T, y, hide, win)

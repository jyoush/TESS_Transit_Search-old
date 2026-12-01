"""Like-for-like significance: every trial ephemeris gets the same treatment as the candidate
(its own transits masked while detrending, depth measured against the local baseline)."""

import numpy as np
from common import CAND, D, SEC, T, detrend, phase_time, window
from src.search import prepare, refine as srefine, periodogram, trial_frequencies
from config import SEARCH_MAX_PERIOD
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
        return np.nan, np.nan
    d = np.mean(f[out]) - np.mean(f[ins])
    return d * 1e6, d / np.sqrt(np.var(f[ins]) / ins.sum() + np.var(f[out]) / out.sum())


res = {"candidate": snr(*CAND)}
print("candidate", res["candidate"], flush=True)
ph = [snr(CAND[0], CAND[1] + x * CAND[0], CAND[2])[1] for x in np.linspace(0.06, 0.94, 45)]
ph = np.array(ph)
res["phase_null"] = ph.tolist()
print(
    "same period, 45 other phases, matched masking: mean %.2f sd %.2f max %.2f min %.2f"
    % (ph.mean(), ph.std(), ph.max(), ph.min()),
    flush=True,
)
for name, sign in (("real", 1), ("inverted", -1)):
    tg = dict(time=T, flux=(1 + sign * (D["flux"] - 1)).astype(np.float32), sector=SEC)
    tb, fb, sb, noise = prepare(tg, [B, C])
    fr = trial_frequencies(SEARCH_MAX_PERIOD)
    pw = periodogram(tb, fb, sb, noise, 1 / fr)
    per = 1 / fr
    order = np.argsort(pw)[::-1]
    picked = []
    for i in order:
        if all(abs(per[i] / p - 1) > 0.02 for p in picked) and abs(per[i] / CAND[0] - 1) > 0.02:
            picked.append(per[i])
        if len(picked) == 25:
            break
    base = max(np.ptp(tb[sb == s]) for s in np.unique(sb))
    rows = []
    for p in picked:
        pp, ee, dd = srefine(tb, fb, noise, p, base)
        d, s = snr(pp, ee, dd, sign)
        nt = len(np.unique(np.round((T[np.abs(phase_time(T, pp, ee)) < dd / 2] - ee) / pp)))
        rows.append((float(pp), float(dd * 24), float(d), float(s), int(nt), float(ee)))
    res[name] = rows
    a = np.array([r[3] for r in rows])
    a3 = np.array([r[3] for r in rows if r[4] >= 5])
    print(
        name,
        "25 highest other peaks: SNR max %.1f, median %.1f; with >=5 transits max %.1f"
        % (np.nanmax(a), np.nanmedian(a), np.nanmax(a3)),
        "| top5:",
        sorted(
            [(round(r[3], 1), round(r[0], 3), round(r[1], 1), r[4]) for r in rows], reverse=True
        )[:5],
        flush=True,
    )
json.dump(res, open("output/null.json", "w"))

import numpy as np
from common import CAND, D, SEC, T, phase_time
from src.search import prepare, refine as srefine, periodogram, trial_frequencies
from src import check
from config import SEARCH_MAX_PERIOD

B = (10.75111, 3962.6010, 2.9 / 24)
C = (19.60535, 3966.5919, 4.3 / 24)
for name, sign in (("real", 1), ("inverted", -1)):
    tg = dict(
        time=T,
        flux=(1 + sign * (D["flux"] - 1)).astype(np.float32),
        sector=SEC,
        column=D["column"].astype(np.float32),
        row=D["row"].astype(np.float32),
    )
    ser = prepare(tg, [B, C])
    tb, fb, sb, noise = ser
    fr = trial_frequencies(SEARCH_MAX_PERIOD)
    pw = periodogram(tb, fb, sb, noise, 1 / fr)
    per = 1 / fr
    order = np.argsort(pw)[::-1]
    picked = []
    for i in order:
        if all(abs(per[i] / p - 1) > 0.02 for p in picked):
            picked.append(per[i])
        if len(picked) == 12:
            break
    base = max(np.ptp(tb[sb == s]) for s in np.unique(sb))
    coh = []
    for p in picked:
        pp, ee, dd = srefine(tb, fb, noise, p, base)
        dep, snr = check.box_snr(ser, pp, ee, dd)
        ph = phase_time(tb, pp, ee)
        nt = len(np.unique(np.round((tb[np.abs(ph) < dd / 2] - ee) / pp)))
        coh.append((round(float(pp), 4), round(dd * 24, 1), round(dep), round(snr, 1), nt))
    print(
        name,
        "coherent box (period, dur h, depth ppm, SNR, transits) of the 12 highest periodogram peaks:\n  ",
        coh,
    )
    if name == "real":
        print(
            "  candidate at fixed ephemeris:",
            tuple(round(x, 1) for x in check.box_snr(ser, *CAND)),
            "refined:",
            (
                lambda r: (
                    round(r[0], 5),
                    round(r[1], 3),
                    round(r[2] * 24, 2),
                    tuple(round(x, 1) for x in check.box_snr(ser, *r)),
                )
            )(srefine(tb, fb, noise, CAND[0], base)),
        )

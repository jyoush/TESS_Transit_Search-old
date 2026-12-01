"""Does the star's measured position move during transit? Shifts are measured per sector in
detector pixels, turned into sky offsets with that sector's own orientation, then combined."""

import numpy as np
from common import CAND, D, SEC, T, detrend, phase_time, window
from src.features import robust_sigma
from astropy.io import fits
from astropy.wcs import WCS

B = (10.75111, 3962.6010, 2.9 / 24)
C = (19.60535, 3966.5919, 4.3 / 24)
P, E, dur = CAND
DEPTH = 221e-6
hide = window(*B, 1.0) | window(*C, 1.0) | window(P, E, dur, 1.5)
other = window(*B, 1.0) | window(*C, 1.0)
S = {}
for name in ("column", "row"):
    y = D[name].astype(float)
    base = detrend(y, hide)
    good = np.isfinite(base) & ~other
    c = y - base
    for s in np.unique(SEC):
        q = good & (SEC == s)
        good[q] &= np.abs(c[q] - np.median(c[q])) < 5 * robust_sigma(c[q])
    S[name] = (good, c)


def diff(name, epoch, mask):
    """In-transit minus out-of-transit position, using only transits observed on both sides
    (the same rule as difference_image.py), so a pointing jump at a data gap is not counted."""
    ok, c = S[name]
    ph = phase_time(T, P, epoch)
    m = ok & mask
    n = np.round((T - epoch) / P).astype(int)
    ins = m & (np.abs(ph) < dur / 2)
    pre = m & (ph < -0.75 * dur) & (ph > -3 * dur)
    post = m & (ph > 0.75 * dur) & (ph < 3 * dur)
    full = [
        k
        for k in np.unique(n[ins])
        if (ins & (n == k)).sum() >= 40
        and (pre & (n == k)).sum() >= 60
        and (post & (n == k)).sum() >= 60
    ]
    keep = np.isin(n, full)
    ins &= keep
    out = (pre | post) & keep
    return np.mean(c[ins]) - np.mean(c[out]) if ins.sum() > 10 else np.nan


def sky_matrix(sector):
    """Arcseconds east and north per pixel of column and row, at the target, for one sector."""
    with fits.open(f"tp_s{sector:04d}.fits") as h:
        w = WCS(h[2].header)
        ny, nx = h[2].data.shape
    x, y = nx / 2, ny / 2
    r0, d0 = w.all_pix2world(x, y, 0)
    r1, d1 = w.all_pix2world(x + 1, y, 0)
    r2, d2 = w.all_pix2world(x, y + 1, 0)
    return (
        np.array(
            [
                [(r1 - r0) * np.cos(np.deg2rad(d0)), (r2 - r0) * np.cos(np.deg2rad(d0))],
                [d1 - d0, d2 - d0],
            ]
        )
        * 3600
    )


shifts = np.linspace(0.06, 0.94, 177)
rows = []
for s in np.unique(SEC):
    J = sky_matrix(int(s))
    m = SEC == s
    # A source that dims pushes the photocentre away from itself, hence the minus sign.
    v = -J @ np.array([diff("column", E, m), diff("row", E, m)]) / DEPTH
    null = np.array([[diff("column", E + x * P, m), diff("row", E + x * P, m)] for x in shifts])
    null = -(J @ null[np.isfinite(null).all(1)].T).T / DEPTH
    rows.append((v[0], v[1], null[:, 0].std(), null[:, 1].std()))
    print(
        "sector %3d: source offset east %+6.1f +- %5.1f, north %+6.1f +- %5.1f arcsec"
        % (s, v[0], null[:, 0].std(), v[1], null[:, 1].std())
    )
r = np.array(rows)
we, wn = 1 / r[:, 2] ** 2, 1 / r[:, 3] ** 2
e, n = np.sum(we * r[:, 0]) / we.sum(), np.sum(wn * r[:, 1]) / wn.sum()
ee, en = 1 / np.sqrt(we.sum()), 1 / np.sqrt(wn.sum())
print(
    "combined on the sky: east %+.1f +- %.1f, north %+.1f +- %.1f arcsec; offset %.1f arcsec (%.1f sigma); sources beyond %.0f arcsec from the star excluded at 3 sigma"
    % (
        e,
        ee,
        n,
        en,
        np.hypot(e, n),
        np.sqrt((e / ee) ** 2 + (n / en) ** 2),
        np.hypot(e, n) + 3 * max(ee, en),
    )
)

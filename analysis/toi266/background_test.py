import numpy as np
from common import CAND, D, SEC, T, detrend, phase_time, window

B = (10.75111, 3962.6010, 2.9 / 24)
C = (19.60535, 3966.5919, 4.3 / 24)
P, E, dur = CAND
hide = window(*B, 1.0) | window(*C, 1.0) | window(P, E, dur, 1.5)
other = window(*B, 1.0) | window(*C, 1.0)


def series(name):
    y = D[name].astype(float)
    base = detrend(y, hide)
    ok = np.isfinite(base) & ~other
    return ok, (y / base if name in ("flux", "sap") else y - base)


S = {k: series(k) for k in ("flux", "column", "row", "bkg")}


def diff(name, epoch, mask=None):
    ok, c = S[name]
    ph = phase_time(T, P, epoch)
    m = ok if mask is None else ok & mask
    ins = m & (np.abs(ph) < dur / 2)
    out = m & (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 3 * dur)
    return np.mean(c[ins]) - np.mean(c[out]) if ins.sum() > 10 and out.sum() > 10 else np.nan


shifts = np.linspace(0.06, 0.94, 89)
for name in ("flux", "column", "row", "bkg"):
    for label, mask in [("all", None)] + [(f"s{s}", SEC == s) for s in np.unique(SEC)]:
        v = diff(name, E, mask)
        null = np.array([diff(name, E + s * P, mask) for s in shifts])
        null = null[np.isfinite(null)]
        z = (v - null.mean()) / null.std()
        frac = np.mean(np.abs(null - null.mean()) >= abs(v - null.mean()))
        print(
            "%-6s %-5s value %10.3e null sd %9.3e z %+5.1f  frac of null as extreme %.2f"
            % (name, label, v, null.std(), z, frac)
        )
ok, b = S["bkg"]
ph = phase_time(T, P, E)
n = np.round((T - E) / P).astype(int)
print("per-transit background excess, sector 97 (e-/s) and flux depth:")
okf, f = S["flux"]
for k in np.unique(n[(SEC == 97) & (np.abs(ph) < dur / 2)]):
    m = n == k
    ins = m & ok & (np.abs(ph) < dur / 2)
    out = m & ok & (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 3 * dur)
    print(
        "  n=%d bkg in-out %+6.1f (bkg level %.0f) depth %.0f"
        % (
            k,
            np.mean(b[ins]) - np.mean(b[out]),
            np.mean(D["bkg"][ins]),
            (np.mean(f[out & okf]) - np.mean(f[ins & okf])) * 1e6,
        )
    )
# does flux correlate with detrended background out of transit?
m = ok & okf & (np.abs(ph) > 1.5 * dur)
for s in np.unique(SEC):
    q = m & (SEC == s)
    c = np.polyfit(b[q], f[q], 1)[0]
    print(
        "sector %d: flux change per e-/s of background %.2e ppm=%.1f; corr %.3f"
        % (s, c, c * 1e6, np.corrcoef(b[q], f[q])[0, 1])
    )

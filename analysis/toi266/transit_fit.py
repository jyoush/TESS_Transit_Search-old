"""Transit model fit of the 5.84 d signal on all five sectors (emcee)."""

import numpy as np
import emcee
import json
from common import phase_time, robust_sigma, CAND

d = np.load("detrended.npz")
t, f, sec = d["t"], d["f"], d["sec"]
P0, E0, dur = CAND
N0 = 300
T00 = E0 + N0 * P0
m = np.abs(phase_time(t, P0, E0)) < 0.35
t, f, sec = t[m], f[m], sec[m]
INFL = 1.21  # red-noise inflation measured from the same box test at other phases
err = np.zeros_like(f)
for s in np.unique(sec):
    err[sec == s] = robust_sigma(f[sec == s]) * INFL
U1, U2 = 0.40, 0.22  # quadratic limb darkening, TESS band, Teff 5530 K (Claret 2017, approximate)


def overlap(z, k):
    """Fraction of the planet's disc that lies on the stellar disc."""
    out = np.zeros_like(z)
    out[z <= 1 - k] = 1.0
    mid = (z > 1 - k) & (z < 1 + k)
    zz = z[mid]
    a1 = np.arccos(np.clip((zz**2 + k**2 - 1) / (2 * zz * k), -1, 1))
    a2 = np.arccos(np.clip((zz**2 + 1 - k**2) / (2 * zz), -1, 1))
    area = (
        k**2 * a1
        + a2
        - 0.5
        * np.sqrt(np.clip((-zz + k + 1) * (zz + k - 1) * (zz - k + 1) * (zz + k + 1), 0, None))
    )
    out[mid] = area / (np.pi * k**2)
    return out


def model(theta, tt=None):
    P, T0, k, b, rho = theta
    tt = t if tt is None else tt
    aR = 4.2066 * P ** (2 / 3) * rho ** (1 / 3)
    x = 2 * np.pi * (tt - T0) / P
    z = np.sqrt((aR * np.sin(x)) ** 2 + (b * np.cos(x)) ** 2)
    z[np.cos(x) < 0] = 99
    mu = np.sqrt(np.clip(1 - np.minimum(z, 1 - 1e-6) ** 2, 0, 1))
    I = (1 - U1 * (1 - mu) - U2 * (1 - mu) ** 2) / (1 - U1 / 3 - U2 / 6)
    return 1 - k**2 * I * overlap(z, k)


def lnp(theta, prior):
    P, T0, k, b, rho = theta
    if not (
        5.82 < P < 5.86
        and abs(T0 - T00) < 0.3
        and 0 < k < 0.05
        and 0 <= b < 1 + k
        and 0.02 < rho < 30
    ):
        return -np.inf
    lp = -0.5 * ((rho - 1.06) / 0.15) ** 2 if prior else -np.log(rho)
    return lp - 0.5 * np.sum(((f - model(theta)) / err) ** 2)


flat = -0.5 * np.sum(((f - 1) / err) ** 2)
out = {}
for name, prior in (("density prior", True), ("density free", False)):
    rng = np.random.default_rng(42)
    nw = 40
    p0 = np.array([P0, T00, 0.0145, 0.4, 1.06]) + rng.normal(0, 1, (nw, 5)) * np.array(
        [2e-5, 2e-3, 1e-3, 0.15, 0.1]
    )
    p0[:, 3] = np.abs(p0[:, 3]) % 0.9
    p0[:, 4] = np.abs(p0[:, 4]) + 0.05
    s = emcee.EnsembleSampler(nw, 5, lnp, args=(prior,))
    s.run_mcmc(p0, 6000, progress=False)
    c = s.get_chain(discard=2000, thin=10, flat=True)
    lp = s.get_log_prob(discard=2000, thin=10, flat=True)
    try:
        tau = s.get_autocorr_time(tol=0).max()
    except Exception:
        tau = np.nan
    P, T0, k, b, rho = c.T
    aR = 4.2066 * P ** (2 / 3) * rho ** (1 / 3)
    T14 = (
        P
        / np.pi
        * np.arcsin(
            np.clip(
                np.sqrt(np.clip((1 + k) ** 2 - b**2, 0, None))
                / aR
                / np.sqrt(np.clip(1 - (b / aR) ** 2, 1e-9, None)),
                -1,
                1,
            )
        )
        * 24
    )
    rs = np.random.default_rng(1).normal(0.95, 0.04, len(k))
    rp = k * rs * 109.2
    depth = np.array([1 - model(th, np.array([th[1]])).min() for th in c[::20]]) * 1e6

    def q(x):
        a, b_, c_ = np.percentile(x, [16, 50, 84])
        return (float(b_), float(b_ - a), float(c_ - b_))

    best = c[np.argmax(lp)]
    chi = np.sum(((f - model(best)) / err) ** 2)
    out[name] = dict(
        P=q(P),
        T0=q(T0),
        T0_first=q(T0 - N0 * P),
        k=q(k),
        b=q(b),
        rho=q(rho),
        aR=q(aR),
        T14_h=q(T14),
        Rp=q(rp),
        depth_ppm=q(depth),
        b_upper95=float(np.percentile(b, 95)),
        dchi2=float(-2 * flat - chi),
        chi2=float(chi),
        n=len(f),
        tau=float(tau),
        cov_PT0=float(np.corrcoef(P, T0)[0, 1]),
        k_over_err=float(np.median(k) / np.std(k)),
    )
    print(name, json.dumps(out[name], default=float)[:1500], flush=True)
    if prior:
        np.save("chain.npy", c[::5])
json.dump(out, open("output/fit.json", "w"), indent=1)

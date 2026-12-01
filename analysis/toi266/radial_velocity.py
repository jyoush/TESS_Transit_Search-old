"""Does a third planet at the candidate's period and phase show in the public velocities?"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

h = pd.read_csv("rv/hires_polanski2024.csv")
th, rh, eh = h.bjd.to_numpy() - 2457000, h.rv_ms.to_numpy(), h.rv_err_ms.to_numpy()
e = pd.read_csv("rv/espresso_dace.csv")
te, re, ee = e.bjd.to_numpy() - 2457000, e.rv_ms.to_numpy(), e.rv_err_ms.to_numpy()
re = re - np.median(re)
print(
    "HIRES",
    len(th),
    "ESPRESSO",
    len(te),
    "span %.0f-%.0f" % (te.min(), te.max()),
    "median err %.2f rms %.2f" % (np.median(ee), re.std()),
)
t = np.r_[th, te]
rv = np.r_[rh, re]
err = np.r_[eh, ee]
ins = np.r_[np.zeros(len(th), int), np.ones(len(te), int)]
PL = dict(b=(10.751014, 1393.0855), c=(19.60562, 1398.2869), d=(5.83924, 1387.27))


def fit(names, use=(0, 1), free=None, y=None):
    m = np.isin(ins, use)
    y = (rv if y is None else y)[m]
    tt, ii, ss = t[m], ins[m], err[m]
    cols = [(ii == k).astype(float) for k in use]
    for n in names:
        P, T = PL[n]
        ph = 2 * np.pi * (tt - T) / P
        cols.append(-np.sin(ph))
        if n == free:
            cols.append(np.cos(ph))
    A = np.column_stack(cols)

    def solve(j):
        w = 1 / (ss**2 + np.array(j)[[list(use).index(k) for k in ii]] ** 2)
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        c = cov @ (A.T @ (w * y))
        r = y - A @ c
        return 0.5 * np.sum(w * r**2 - np.log(w)), c, np.sqrt(np.diag(cov))

    j = minimize(lambda j: solve(np.abs(j))[0], [2.0] * len(use), method="Nelder-Mead").x
    nll, c, s = solve(np.abs(j))
    k = len(c) + len(use)
    return c[len(use) :], s[len(use) :], np.abs(j), k * np.log(len(y)) + 2 * nll


for label, use in (("HIRES", (0,)), ("ESPRESSO", (1,)), ("both", (0, 1))):
    c2, s2, j2, b2 = fit(["b", "c"], use)
    c3, s3, j3, b3 = fit(["b", "c", "d"], use)
    cf, sf, _, _ = fit(["b", "c", "d"], use, free="d")
    print(
        f"{label}: 2pl Kb {c2[0]:.2f}+-{s2[0]:.2f} Kc {c2[1]:.2f}+-{s2[1]:.2f} BIC {b2:.1f} | 3pl Kb {c3[0]:.2f}+-{s3[0]:.2f} Kc {c3[1]:.2f}+-{s3[1]:.2f} Kd {c3[2]:.2f}+-{s3[2]:.2f} ({c3[2] / s3[2]:.1f} sig) jit {np.round(j3, 2)} BIC {b3:.1f} | 95% UL {max(c3[2], 0) + 1.645 * s3[2]:.2f} 99.7% UL {max(c3[2], 0) + 3 * s3[2]:.2f} | free phase sin {cf[2]:.2f} cos {cf[3]:.2f}"
    )
P, T = PL["d"]
out = []
for K in (1.1, 1.7):
    c, s, _, _ = fit(["b", "c", "d"], y=rv - K * np.sin(2 * np.pi * (t - T) / P))
    out.append((K, round(c[2], 2), round(s[2], 2)))
print("inject K -> fitted", out)
c, s, j, _ = fit(["b", "c"])
amps = []
for Pt in np.linspace(5, 7, 401):
    PL["x"] = (Pt, T)
    cf, _, _, _ = fit(["b", "c", "x"], free="x")
    amps.append(np.hypot(cf[2], cf[3]))
amps = np.array(amps)
print(
    "free-phase amp 5-7 d: median %.2f 95th %.2f max %.2f at %.3f d; at 5.84 d %.2f"
    % (
        np.median(amps),
        np.percentile(amps, 95),
        amps.max(),
        np.linspace(5, 7, 401)[amps.argmax()],
        amps[np.argmin(abs(np.linspace(5, 7, 401) - 5.839))],
    )
)

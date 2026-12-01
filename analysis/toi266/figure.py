import numpy as np
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import phase_time
import sys

d = np.load("detrended.npz")
t, f = d["t"], d["f"]
fit = json.load(open("output/fit.json"))["density prior"]
P, T0 = fit["P"][0], fit["T0_first"][0]
ch = np.load("chain.npy")
best = np.median(ch, 0)
sys.argv = ["x"]
src = open("transit_fit.py").read().split("flat = -0.5")[0]
ns = {}
exec(src, ns)
ph = phase_time(t, P, T0) * 24
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
a = ax[0, 0]
edges = np.linspace(-8, 8, 49)
c = (edges[:-1] + edges[1:]) / 2
y = []
e = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (ph >= lo) & (ph < hi)
    y.append(np.mean(f[m]))
    e.append(np.std(f[m]) / np.sqrt(m.sum()))
a.errorbar(
    c, (np.array(y) - 1) * 1e6, yerr=np.array(e) * 1e6, fmt="o", ms=4, color="#1d3557", lw=1
)
xx = np.linspace(-8, 8, 600)
a.plot(xx, (ns["model"](best, best[1] + xx / 24) - 1) * 1e6, color="#e63946", lw=2)
a.set(
    xlabel="Hours from mid-transit",
    ylabel="Brightness change (ppm)",
    title="All 22 transits folded at 5.8393 d (20-min bins) with fitted model",
)
a.axhline(0, color="0.7", lw=0.8)
a = ax[0, 1]
rows = [l.split() for l in open("output/transit_tests.txt") if l.strip().startswith("n=")]
dep = (
    np.array(
        [
            float(r[5].split("+-")[0].replace("depth=", ""))
            if "depth=" in r[5]
            else float(r[6].split("+-")[0])
            for r in rows
        ]
    )
    if False
    else None
)
import re

txt = open("output/transit_tests.txt").read()
M = re.findall(r"n=\s*(\d+) tc=([\d.]+) s\s*(\d+) pts=\s*\d+ depth=\s*(-?\d+)\+-\s*(\d+)", txt)
M = np.array(M, float)
cols = {3: "#457b9d", 30: "#2a9d8f", 97: "#e9c46a", 107: "#f4a261", 108: "#e76f51"}
for s in cols:
    q = M[:, 2] == s
    a.errorbar(
        np.where(q)[0] + 1, M[q, 3], yerr=M[q, 4], fmt="o", color=cols[s], label=f"Sector {s}"
    )
a.axhline(0, color="0.5", lw=0.8)
a.axhline(fit["depth_ppm"][0], color="#e63946", ls="--", lw=1)
a.set(
    xlabel="Transit (in time order)",
    ylabel="Depth (ppm)",
    title="Depth of each transit: 21 of 22 are dips",
)
a.legend(fontsize=8, ncol=2)
a = ax[1, 0]
import ast

rv = [
    ast.literal_eval(l.replace("np.float64", ""))
    for l in open("output/rival_peaks_calibrated.txt")
    if l.startswith("(")
]
lab = [f"{r[1]:.2f} d" for r in rv]
z = [r[6] for r in rv]
col = ["#457b9d" if r[0] == "real" else "#f4a261" for r in rv]
a.barh(range(len(rv)), z, color=col)
a.barh(len(rv), 6.8, color="#e63946")
a.set_yticks(range(len(rv) + 1))
a.set_yticklabels(lab + ["5.84 d candidate"], fontsize=8)
a.barh([], [], color="#457b9d", label="Strongest other peaks, same data")
a.barh([], [], color="#f4a261", label="Strongest peaks, light curve flipped")
a.legend(fontsize=8, loc="lower right")
a.set(
    xlabel="Significance against its own shuffled-phase test (sigma)",
    title="The candidate barely tops the best noise peaks",
)
a = ax[1, 1]
di = json.load(open("output/diffimg.json"))
for s in ("3", "30", "97", "107", "108"):
    a.errorbar(
        di[s]["east_arcsec"],
        di[s]["north_arcsec"],
        xerr=di[s]["sim_sd_east"],
        yerr=di[s]["sim_sd_north"],
        fmt="o",
        color=cols[int(s)],
        alpha=0.7,
        label=f"Sector {s}",
    )
c_ = di["combined"]
a.errorbar(
    c_["east_arcsec"],
    c_["north_arcsec"],
    xerr=c_["err_east"],
    yerr=c_["err_north"],
    fmt="s",
    color="k",
    ms=8,
    label="Combined",
)
a.plot(0, 0, "*", color="#e63946", ms=18, label="TOI-266")
a.add_patch(plt.Circle((0, 0), 21, fill=False, ls=":", color="0.5"))
a.set(
    xlim=(-75, 75),
    ylim=(-75, 75),
    xlabel="East offset (arcsec)",
    ylabel="North offset (arcsec)",
    title="Where the dip comes from (dotted circle = one TESS pixel)",
)
a.set_aspect("equal")
a.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig("output/toi266_vetting.png", dpi=150)
print("ok")

"""Folded light curves of the signals examined by examine.py: the whole orbit and the dip."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from examine import OUTPUT, flatten, load, phase_time


def folded(axis, x, flux, lo, hi, bins):
    edges = np.linspace(lo, hi, bins + 1)
    index = np.digitize(x, edges) - 1
    mean = np.array(
        [flux[index == i].mean() if (index == i).any() else np.nan for i in range(bins)]
    )
    axis.plot(x, (flux - 1) * 1e6, ".", color="0.8", markersize=1, rasterized=True)
    axis.plot((edges[:-1] + edges[1:]) / 2, (mean - 1) * 1e6, "o-", color="C0", markersize=3)
    spread = np.nanstd(mean) * 1e6
    axis.set(xlim=(lo, hi), ylim=(np.nanmin(mean - 1) * 1e6 - 2 * spread, 4 * spread))


def main():
    results = [json.loads(path.read_text()) for path in sorted(OUTPUT.glob("*.json"))]
    figure, axes = plt.subplots(len(results), 2, figsize=(11, 2.6 * len(results)))
    for (whole, dip), result in zip(axes, results):
        masked = [tuple(other) for other in result["masked"]]
        result = result.get("twice_the_period", result) | dict(tic=result["tic"])
        signal = (result["period"], result["epoch"], result["duration_hours"] / 24)
        lc = flatten(load(result["tic"]), [signal] + masked)  # the samples the depth is of
        hours = phase_time(lc["time"], signal[0], signal[1]) * 24
        folded(whole, hours / 24 / signal[0], lc["flux"], -0.5, 0.5, 100)
        folded(
            dip, hours, lc["flux"], -3 * result["duration_hours"], 3 * result["duration_hours"], 30
        )
        whole.set(
            ylabel="ppm", title=f"TIC {result['tic']}, {signal[0]:.4f} days", xlabel="orbits"
        )
        dip.set(
            title=f"{result['depth_ppm']:.0f} ppm in {result['transits']} transits",
            xlabel="hours from mid-dip",
        )
    figure.tight_layout()
    figure.savefig(OUTPUT / "folded.png", dpi=110)


if __name__ == "__main__":
    main()

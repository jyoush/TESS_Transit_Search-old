"""False-positive probability of the 5.84-day signal with TRICERATOPS (Giacalone et al. 2021).

TRICERATOPS takes the dip as real and asks what made it: a planet on the target, or an
eclipsing binary on the target, a companion, a background star or a neighbour. It says
nothing on whether the dip is noise. Needs its own environment (see README); reads
detrended.npz, output/fit.json and the pixel files the other steps write.
"""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from astropy.io import fits

TIC = 164767175
SECTORS = [3, 30, 97, 107, 108]
STAR = dict(mass=0.91, rad=0.95, Teff=5530)  # Akana Murphy et al. 2023
WINDOW = 0.3  # days either side of mid-transit
PLANET_ON_TARGET = ("TP", "PTP", "DTP")  # what TRICERATOPS does not count as a false positive


def folded(t, f, period, epoch, hours, bins):
    """The binned, folded light curve: days from mid-transit, flux, the scatter of a bin."""
    x = (t - epoch + period / 2) % period - period / 2
    edges = np.linspace(-WINDOW, WINDOW, bins + 1)
    which = np.digitize(x, edges) - 1
    flux = np.array([f[which == b].mean() for b in range(bins)])
    middle = (edges[:-1] + edges[1:]) / 2
    outside = np.abs(middle) > 0.75 * hours / 24
    flux = flux / flux[outside].mean()
    return middle, flux, float(flux[outside].std())


def aperture(sector):
    """Columns and rows of the pixels SPOC summed in one sector."""
    with fits.open(f"tp_s{sector:04d}.fits") as hdus:
        header, mask = hdus["APERTURE"].header, hdus["APERTURE"].data
    rows, columns = np.nonzero(mask & 2)
    return np.column_stack([columns + header["CRVAL1P"], rows + header["CRVAL2P"]])


def summary(runs):
    """Mean and scatter of the runs, and the mean probability of each kind of scenario."""
    out = {}
    for name in ("fpp", "nfpp"):
        values = np.array([r[name] for r in runs])
        out[name], out[name + "_std"] = float(values.mean()), float(values.std())
    out["scenarios"] = {
        n: float(np.mean([r["scenarios"][n] for r in runs])) for n in runs[0]["scenarios"]
    }
    kinds = {"planet on the target": 0.0, "planet on another star": 0.0, "eclipsing stars": 0.0}
    for name, prob in out["scenarios"].items():
        star, scenario = name.split()
        if int(star) == TIC and scenario in PLANET_ON_TARGET:
            kinds["planet on the target"] += prob
        elif scenario.endswith("TP"):
            kinds["planet on another star"] += prob
        else:
            kinds["eclipsing stars"] += prob
    out["kinds"] = kinds
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--draws", type=int, default=1_000_000)
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument(
        "--contrast", nargs="*", default=[], help="contrast curve files: arcseconds, magnitudes"
    )
    parser.add_argument(
        "--filters",
        nargs="*",
        default=[],
        help="band of each contrast curve: TESS, Vis, J, H or K",
    )
    parser.add_argument(
        "--phase",
        type=float,
        default=0,
        help="fold this fraction of a period away from the dip, as a control",
    )
    parser.add_argument("--output", default="output/validation.json")
    args = parser.parse_args()
    for curve in map(Path, args.contrast):
        if not curve.is_file():
            if curve.name in {"gemini_832nm.csv", "palomar_brgamma.csv"}:
                parser.error(
                    "Download the contrast curve from ExoFOP "
                    f"(https://exofop.ipac.caltech.edu/tess/target.php?id={TIC}) "
                    f"and place the prepared CSV at {curve.as_posix()} (see the TOI-266 README)."
                )
            parser.error(f"Contrast curve not found: {curve.as_posix()}")
    import triceratops.triceratops as tr

    fit = json.load(open("output/fit.json"))["density prior"]
    period, depth = fit["P"][0], fit["depth_ppm"][0] * 1e-6
    data = np.load("detrended.npz")
    epoch = fit["T0_first"][0] + args.phase * period
    x, flux, scatter = folded(data["t"], data["f"], period, epoch, fit["T14_h"][0], args.bins)
    target = tr.target(ID=TIC, sectors=np.array(SECTORS))
    for name, value in STAR.items():
        target.update_star(TIC, name, value)
    target.calc_depths(tdepth=depth, all_ap_pixels=[aperture(s) for s in SECTORS])
    stars = target.stars
    out = dict(
        triceratops=version("triceratops"),
        period=period,
        epoch=epoch,
        depth_ppm=depth * 1e6,
        scatter_ppm=scatter * 1e6,
        bins=args.bins,
        draws=args.draws,
        contrast=args.contrast,
        filters=args.filters,
        stars=len(stars),
        target_share_of_light=float(stars["fluxratio"][0]),
        # neighbours with enough light in the aperture to make the dip by eclipsing
        neighbours_able=int((stars["tdepth"][1:] > 0).sum()),
        runs=[],
    )
    for run in range(args.runs):
        np.random.seed(run)
        start = time.time()
        target.calc_probs(
            time=x,
            flux_0=flux,
            flux_err_0=scatter,
            P_orb=period,
            contrast_curve_file=args.contrast or None,
            filt=args.filters or "TESS",
            N=args.draws,
            exptime=2 * WINDOW / args.bins,
            verbose=0,
        )
        scenarios = target.probs.assign(ID=target.probs["ID"].astype(int))
        out["runs"].append(
            dict(
                fpp=float(target.FPP),
                nfpp=float(target.NFPP),
                degenerate=bool(target.FPP_degenerate),
                seconds=round(time.time() - start),
                scenarios={f"{r.ID} {r.scenario}": float(r.prob) for r in scenarios.itertuples()},
            )
        )
        print(
            run,
            "FPP %.4f NFPP %.2e, %.0f s" % (target.FPP, target.NFPP, time.time() - start),
            flush=True,
        )
    out.update(summary(out["runs"]))
    json.dump(out, open(args.output, "w"), indent=1, allow_nan=False)
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()

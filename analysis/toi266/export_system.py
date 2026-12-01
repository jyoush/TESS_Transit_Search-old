"""Export HIP 8152 for the console simulator without refitting the observations."""

import argparse
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
FIT = "analysis/toi266/output/fit.json (density prior; 16th/50th/84th percentiles)"
PAPER = "Akana Murphy et al. (2023), https://ui.adsabs.harvard.edu/abs/2023AJ....166..153A"
ARCHIVE = "NASA Exoplanet Archive Planetary Systems, HIP 8152, https://exoplanetarchive.ipac.caltech.edu/"
SPOC = "MAST TESS SPOC sector 3 light-curve FITS primary header, TIC 164767175"
ASSUMPTION = "Illustrative orbit; eccentricity and orientation are not fit by this model"
BTJD_OFFSET = 2457000.0
SECTORS = (3, 30, 97, 107, 108)


def measurement(value, unit, source=PAPER, status="confirmed", errors=None, **metadata):
    uncertainty = None if errors is None else dict(minus=errors[0], plus=errors[-1])
    return dict(
        value=value, unit=unit, source=source, status=status, uncertainty=uncertainty, **metadata
    )


def published(value, unit, error, **metadata):
    return measurement(value, unit, errors=(error,), **metadata)


def illustrative_orientation():
    return dict(
        eccentricity=measurement(0, "dimensionless", ASSUMPTION, "assumed"),
        argumentOfPeriapsis=measurement(0, "deg", ASSUMPTION, "assumed"),
        ascendingNode=measurement(0, "deg", ASSUMPTION, "assumed"),
    )


def known_planet(letter, toi, period, epoch, duration, ratio, impact, scaled_axis, radius):
    return dict(
        id=letter,
        name=f"HIP 8152 {letter}",
        toi=toi,
        status="confirmed",
        source=PAPER,
        period=published(period[0], "d", period[1]),
        transitEpoch=published(epoch[0], "d", epoch[1], timeStandard="BJD_TDB"),
        transitDuration=published(duration[0], "h", duration[1]),
        radiusRatio=published(ratio[0], "dimensionless", ratio[1]),
        impactParameter=published(impact[0], "dimensionless", impact[1]),
        scaledSemimajorAxis=published(scaled_axis[0], "dimensionless", scaled_axis[1]),
        radius=published(radius[0], "R_earth", radius[1]),
        **illustrative_orientation(),
    )


def build_system(fit_path=HERE / "output" / "fit.json"):
    fit = json.loads(fit_path.read_text(encoding="utf-8"))["density prior"]

    def fitted(key, unit, offset=0, **metadata):
        value, minus, plus = fit[key]
        return measurement(value + offset, unit, FIT, "candidate", (minus, plus), **metadata)

    return dict(
        schemaVersion=1,
        timeStandard="BJD_TDB",
        star=dict(
            name="HIP 8152",
            tic=164767175,
            toi=266,
            status="confirmed",
            source=PAPER,
            mass=published(0.91, "M_sun", 0.06),
            radius=published(0.95, "R_sun", 0.04),
            effectiveTemperature=published(5530, "K", 110),
            rightAscension=measurement(26.2096483310017, "deg", SPOC, frame="ICRS"),
            declination=measurement(-18.4009077127299, "deg", SPOC, frame="ICRS"),
            distance=measurement(101.694, "pc", ARCHIVE, errors=(0.417, 0.421)),
        ),
        planets=[
            known_planet(
                "b",
                "266.01",
                (10.75101, 0.00006),
                (2458758.620, 0.002),
                (2.9, 0.1),
                (0.025, 0.001),
                (0.67, 0.07),
                (20.9, 1),
                (2.56, 0.19),
            ),
            known_planet(
                "c",
                "266.02",
                (19.6053, 0.0003),
                (2458751.195, 0.005),
                (4.3, 0.3),
                (0.024, 0.001),
                (0.35, 0.19),
                (31.2, 1.5),
                (2.48, 0.19),
            ),
            dict(
                id="candidate",
                name="HIP 8152 5.84-day candidate",
                toi=None,
                status="candidate",
                source=FIT,
                period=fitted("P", "d"),
                transitEpoch=fitted("T0_first", "d", BTJD_OFFSET, timeStandard="BJD_TDB"),
                transitDuration=fitted("T14_h", "h"),
                transitDepth=fitted("depth_ppm", "ppm"),
                radiusRatio=fitted("k", "dimensionless"),
                impactParameter=fitted("b", "dimensionless"),
                scaledSemimajorAxis=fitted("aR", "dimensionless"),
                radius=fitted("Rp", "R_earth"),
                **illustrative_orientation(),
            ),
        ],
    )


def export_light_curve(fits_paths, output):
    import numpy as np
    from astropy.io import fits

    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "flux", "flux_err", "sector"))
        for path in fits_paths:
            with fits.open(path) as hdul:
                sector = hdul[0].header["SECTOR"]
                data, header = hdul[1].data, hdul[1].header
                if header["TIMESYS"].upper() != "TDB":
                    raise ValueError(f"Expected TDB times in {path}")
                reference = header["BJDREFI"] + header.get("BJDREFF", 0)
                time, flux, error = (
                    data[key] for key in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR")
                )
                good = (
                    (data["QUALITY"] == 0)
                    & np.isfinite(time)
                    & np.isfinite(flux)
                    & np.isfinite(error)
                    & (error > 0)
                )
                scale = np.median(flux[good]) if good.any() else np.nan
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError(f"No usable positive flux baseline in {path}")
                writer.writerows(
                    (t + reference, f / scale, e / scale, sector)
                    for t, f, e in zip(time[good], flux[good], error[good])
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "system.json")
    parser.add_argument("--light-curve", type=Path, help="also export a BJD_TDB cadence CSV")
    parser.add_argument(
        "--fits-dir", type=Path, default=HERE, help="directory of SPOC light-curve FITS"
    )
    args = parser.parse_args()
    if args.light_curve:
        paths = [args.fits_dir / f"lc_s{sector:04d}.fits" for sector in SECTORS]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            parser.error(
                "missing FITS; run analysis/toi266/download_light_curves.py "
                "from the FITS directory first: " + ", ".join(missing)
            )
        if args.output.resolve() == args.light_curve.resolve():
            parser.error("--output and --light-curve must be different files")
        export_light_curve(paths, args.light_curve)
    args.output.write_text(
        json.dumps(build_system(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

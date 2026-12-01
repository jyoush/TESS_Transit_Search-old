"""What public data on HIP 8152 exists beyond the five TESS sectors used, and when TESS returns.

Asks MAST for every light curve of the star, the published TESS pointings (tess-point) for every
sector that covers it, the ESO archive for science exposures, and ExoFOP for ground-based light
curves. Needs `lightkurve`, `tess-point` and `requests`; writes `output/other_data.json`.
"""

import io
import json
from pathlib import Path

import pandas as pd

TIC = 164767175
RA, DEC = 26.2096483310017, -18.4009077127299
USED = [3, 30, 97, 107, 108]
HERE = Path(__file__).parent
ESO = "https://archive.eso.org/tap_obs/sync"
EXOFOP = f"https://exofop.ipac.caltech.edu/tess/target.php?id={TIC}&json"


def new_sectors(sectors, used=USED):
    """The sectors in `sectors` that the analysis has not used, in order."""
    return sorted(set(int(s) for s in sectors) - set(used))


def tess_light_curves():
    import lightkurve

    table = lightkurve.search_lightcurve(f"TIC {TIC}").table
    sector = [int(str(m).split()[-1]) for m in table["mission"]]
    rows = sorted(set(zip(sector, map(str, table["author"]), (int(e) for e in table["exptime"]))))
    return [dict(sector=s, author=a, seconds=e) for s, a, e in rows]


def tess_pointings():
    from tess_stars2px import TESS_Spacecraft_Pointing_Data, tess_stars2px_function_entry

    sectors = tess_stars2px_function_entry(TIC, RA, DEC)[3]
    return [int(s) for s in sectors], int(TESS_Spacecraft_Pointing_Data().sectors[-2])


def eso_exposures():
    import requests

    query = (
        "SELECT instrument, COUNT(*) AS n, MIN(mjd_obs) AS first_mjd, MAX(mjd_obs) AS last_mjd "
        f"FROM dbo.raw WHERE dp_cat='SCIENCE' AND ra BETWEEN {RA - 0.02} AND {RA + 0.02} "
        f"AND dec BETWEEN {DEC - 0.02} AND {DEC + 0.02} GROUP BY instrument"
    )
    reply = requests.get(
        ESO, params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query), timeout=120
    )
    reply.raise_for_status()
    return pd.read_csv(io.StringIO(reply.text)).to_dict("records")


def exofop_light_curves():
    import requests

    reply = requests.get(EXOFOP, timeout=120)
    reply.raise_for_status()
    keep = dict(tstel="telescope", tsfilt="filter", tsdate="date", tstoi="for", tsnotes="notes")
    return [
        {name: row.get(key) for key, name in keep.items()} for row in reply.json()["time_series"]
    ]


def main():
    curves = tess_light_curves()
    pointed, last = tess_pointings()
    out = dict(
        tess_light_curves=curves,
        tess_sectors_with_data_not_used=new_sectors(row["sector"] for row in curves),
        tess_pointings_published_to_sector=last,
        tess_sectors_pointed_at_the_star=pointed,
        tess_sectors_still_to_come=new_sectors(pointed),
        eso_science_exposures=eso_exposures(),
        exofop_ground_light_curves=exofop_light_curves(),
    )
    (HERE / "output" / "other_data.json").write_text(
        json.dumps(out, indent=1, allow_nan=False) + "\n", newline="\n"
    )
    print(json.dumps({k: v for k, v in out.items() if k != "tess_light_curves"}, indent=1))


if __name__ == "__main__":
    main()

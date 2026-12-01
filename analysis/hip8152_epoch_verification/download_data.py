"""Download ORIGINAL 120-second SPOC products from MAST; no repository data used."""

from pathlib import Path
import hashlib
import json
import numpy as np
from astropy.io import fits
from astroquery.mast import Observations

ROOT = Path(__file__).resolve().parent
SECTORS = [3, 30, 97, 107, 108]


def main():
    obs = Observations.query_criteria(
        target_name='164767175', obs_collection='TESS', provenance_name='SPOC'
    )
    obs.write(ROOT / 'mast_observations.ecsv', overwrite=True)
    obs = obs[(obs['t_exptime'] == 120) & np.isin(obs['sequence_number'], SECTORS)]
    products = Observations.get_product_list(obs)
    products = products[
        (products['productSubGroupDescription'] == 'LC')
        & np.array(
            [
                str(n).endswith('_lc.fits') and 'fast-lc' not in str(n)
                for n in products['productFilename']
            ]
        )
    ]
    products.write(ROOT / 'mast_products.ecsv', overwrite=True)
    manifest = Observations.download_products(
        products, download_dir=str(ROOT / 'data'), mrp_only=False
    )
    manifest.write(ROOT / 'download_manifest.ecsv', overwrite=True)
    records = []
    for row in manifest:
        path = Path(row['Local Path'])
        with fits.open(path, checksum=True) as hdus:
            p, h, d = hdus[0].header, hdus[1].header, hdus[1].data
            assert p['TICID'] == 164767175
            assert h['TIMESYS'].strip() == 'TDB'
            assert h['BJDREFI'] + h['BJDREFF'] == 2457000
            dt = np.nanmedian(np.diff(d['TIME'])) * 86400
            assert 119 < dt < 121
            records.append(
                dict(
                    sector=int(p['SECTOR']),
                    file=path.relative_to(ROOT).as_posix(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    bytes=path.stat().st_size,
                    rows=len(d),
                    quality_zero=int((d['QUALITY'] == 0).sum()),
                    cadence_seconds=float(dt),
                    time_system=h['TIMESYS'],
                    time_reference=h['TIMEREF'],
                    bjd_reference=h['BJDREFI'] + h['BJDREFF'],
                    tstart_btjd=float(h['TSTART']),
                    tstop_btjd=float(h['TSTOP']),
                    data_release=p.get('DATA_REL'),
                    pipeline=p.get('PROCVER'),
                    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/'
                    + path.name,
                )
            )
    records.sort(key=lambda x: x['sector'])
    assert [r['sector'] for r in records] == SECTORS
    (ROOT / 'data_manifest.json').write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()

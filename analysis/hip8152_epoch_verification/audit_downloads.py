"""Compare the MAST API downloads with the archive's direct mission URLs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import requests
from astropy.io import fits

ROOT = Path(__file__).resolve().parent


def check(r):
    name = Path(r['file']).name
    s = r['sector']
    url = f'https://archive.stsci.edu/missions/tess/tid/s{s:04d}/0000/0001/6476/7175/{name}'
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    assert digest == r['sha256'], (s, digest, r['sha256'])
    with fits.open(ROOT / r['file']) as hdus:
        checksum = [
            dict(hdu=h.name, checksum=int(h.verify_checksum()), datasum=int(h.verify_datasum()))
            for h in hdus
        ]
    return dict(sector=s, mirror_url=url, sha256=digest, identical=True, header_checksums=checksum)


if __name__ == '__main__':
    records = json.loads((ROOT / 'data_manifest.json').read_text())
    with ThreadPoolExecutor(max_workers=5) as pool:
        result = list(pool.map(check, records))
    (ROOT / 'download_audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

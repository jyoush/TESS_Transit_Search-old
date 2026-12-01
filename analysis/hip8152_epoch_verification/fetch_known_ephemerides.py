"""Verify the known-planet masks against NASA's primary Planetary Systems table."""

import json
from pathlib import Path
import requests
import numpy as np

query = (
    "select pl_name,pl_orbper,pl_tranmid,pl_trandur,pl_refname from ps where hostname='HIP 8152'"
)
response = requests.get(
    'https://exoplanetarchive.ipac.caltech.edu/TAP/sync',
    params={'query': query, 'format': 'json'},
    timeout=120,
)
response.raise_for_status()
records = response.json()
expected = {'HIP 8152 b': (10.75101, 2458758.620, 2.9), 'HIP 8152 c': (19.6053, 2458751.195, 4.3)}
for name, values in expected.items():
    matches = [
        r
        for r in records
        if r['pl_name'] == name and 'AKANA_MURPHY_ET_AL__2023' in r['pl_refname']
    ]
    assert len(matches) == 1
    r = matches[0]
    np.testing.assert_allclose(
        [r['pl_orbper'], r['pl_tranmid'], r['pl_trandur']], values, rtol=0, atol=1e-7
    )
(Path(__file__).resolve().parent / 'known_ephemerides.json').write_text(
    json.dumps(records, indent=2)
)
print('Published known-planet masks verified against NASA Exoplanet Archive.')

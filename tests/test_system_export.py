import csv
import json
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits

from analysis.toi266.export_system import HERE, export_light_curve


def test_system_export_matches_snapshot(tmp_path):
    output = tmp_path / "system.json"
    subprocess.run([sys.executable, str(HERE / "export_system.py"), "--output", str(output)],
                   cwd=tmp_path, check=True)
    assert output.read_bytes() == (HERE / "system.json").read_bytes()
    data = json.loads(output.read_text())
    assert data["schemaVersion"] == 1
    assert data["star"]["tic"] == 164767175
    b, c, candidate = data["planets"]
    assert [(p["toi"], p["status"]) for p in (b, c, candidate)] == [
        ("266.01", "confirmed"), ("266.02", "confirmed"), (None, "candidate")]
    assert b["transitEpoch"]["value"] == 2458758.620
    assert c["transitEpoch"]["value"] == 2458751.195
    assert candidate["period"]["value"] == pytest.approx(5.839278)
    assert candidate["transitEpoch"]["value"] == pytest.approx(2458387.258, abs=0.001)
    assert candidate["transitEpoch"]["timeStandard"] == "BJD_TDB"
    assert candidate["transitEpoch"]["uncertainty"]["minus"] > 0
    assert candidate["eccentricity"]["status"] == "assumed"


def test_export_light_curve(tmp_path):
    path = tmp_path / "lc.fits"
    primary = fits.PrimaryHDU(header=fits.Header({"SECTOR": 3}))
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", format="D", array=[1.25, 1.5, 1.75, 2.0]),
        fits.Column(name="PDCSAP_FLUX", format="D", array=[80, 120, 800, np.nan]),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=[2, 3, 3, 3]),
        fits.Column(name="QUALITY", format="J", array=[0, 0, 1, 0]),
    ], header=fits.Header({"TIMESYS": "TDB", "BJDREFI": 2457000, "BJDREFF": 0.0}))
    fits.HDUList([primary, table]).writeto(path)
    output = tmp_path / "cadences.csv"
    export_light_curve([path], output)
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        dict(time="2457001.25", flux="0.8", flux_err="0.02", sector="3"),
        dict(time="2457001.5", flux="1.2", flux_err="0.03", sector="3"),
    ]

"""Package code, original FITS, results and diagnostics; exclude the environment."""

from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parent
required = [
    'REPORT.md',
    'output/summary.json',
    'output/fit_result.json',
    'output/robustness.json',
    'output/phase_fold.png',
    'output/epoch_posterior.png',
    'output/sector_folds.png',
    'output/robustness.png',
    'output/mcmc_traces.png',
    'output/fitted_cadences.csv',
    'data_manifest.json',
    'download_audit.json',
]
for name in required:
    assert (ROOT / name).is_file(), name
summary = json.loads((ROOT / 'output/summary.json').read_text())
assert 1387.20 < summary['epoch_btjd']['median'] < 1387.32
assert 5.838 < summary['period']['median'] < 5.840
audit = json.loads((ROOT / 'download_audit.json').read_text())
assert len(audit) == 5 and all(x['identical'] for x in audit)
files = [
    p
    for p in ROOT.iterdir()
    if p.is_file()
    and p.suffix in {'.py', '.md', '.json', '.ecsv', '.txt'}
    and p.name != 'bundle_inventory.json'
]
files += list((ROOT / 'output').rglob('*'))
files += list((ROOT / 'data').rglob('*.fits'))
files = sorted({p for p in files if p.is_file()})
inventory = [
    dict(
        file=p.relative_to(ROOT).as_posix(),
        bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    )
    for p in files
]
(ROOT / 'bundle_inventory.json').write_text(json.dumps(inventory, indent=2))
files.append(ROOT / 'bundle_inventory.json')
bundle = ROOT / 'HIP8152-verification.zip'
with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in files:
        z.write(p, arcname='HIP8152-verification/' + p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
print(
    json.dumps(
        dict(
            bundle=str(bundle),
            bytes=bundle.stat().st_size,
            files=len(files),
            sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
        ),
        indent=2,
    )
)

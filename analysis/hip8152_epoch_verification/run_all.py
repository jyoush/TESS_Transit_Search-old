"""Reproduce the complete download, independent fit, checks and report."""

from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
env = os.environ.copy()
env['OPENBLAS_NUM_THREADS'] = '1'
env['OMP_NUM_THREADS'] = '1'
steps = [
    ['download_data.py'],
    ['audit_downloads.py'],
    ['fetch_known_ephemerides.py'],
    ['search_signal.py'],
    ['validate_numerics.py'],
    ['fit_epoch.py', '--steps', '9000'],
    ['robustness.py', '--bootstrap', '300'],
    ['sector_diagnostics.py'],
    ['finalize.py'],
]
for args in steps:
    print('Running:', *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)

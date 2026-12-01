# HIP 8152 independent transit epoch

Open [the verification report](REPORT.md) for the fitted epoch, uncertainty, limitations, provenance,
and diagnostic plots. `output/summary.json` contains the numerical summary.

The download script retrieves the five original NASA TESS two-minute SPOC FITS files into `data/`. The product URLs and SHA-256 hashes are in [the data manifest](data_manifest.json).
The analysis does not use the reference repository's flattened light curves,
posterior samples, candidate epoch, or noise-inflation factor as fit inputs.
The period search is targeted to 5.80--5.88 days, with transit phase free.

To reproduce with Python 3.12:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt
.venv/Scripts/python.exe run_all.py
```

Use `.venv/bin/python` on Linux/macOS. The first step requires network access;
the sampling and resampling steps take several minutes. Scripts can also be
run separately; see REPORT.md for commands and methods.

Files:

- `download_data.py`: MAST discovery, original FITS download and header checks.
- `audit_downloads.py`: independent direct-archive SHA-256 comparison.
- `search_signal.py`: independent detrending and phase-free targeted BLS.
- `fit_epoch.py`: joint unbinned transit/baseline fit and MCMC.
- `validate_numerics.py`: compare exposure integration against dense evaluation.
- `robustness.py`: alternative reductions, sector timings and block bootstrap.
- `sector_diagnostics.py`: full sector phase posteriors with uncertain depth.
- `finalize.py`: written report and additional diagnostics from saved samples.
- `data_manifest.json`: original product URLs, versions and SHA-256 hashes.
- `reference_fit.json`: reference-only repository snapshot and reported fit.
- `requirements-lock.txt`: complete tested package versions.

All uncertainties are conditional on a transit-like signal at the selected
period alias. This analysis verifies its fitted timing; it does not establish
that the candidate is a planet.

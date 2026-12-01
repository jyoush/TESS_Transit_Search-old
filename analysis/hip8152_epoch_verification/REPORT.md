# Independent HIP 8152 reference-epoch verification

Analysis date: 21 November 2026. Target: HIP 8152 / TOI-266 / TIC 164767175.

The independent fit recovers **T0 = 2458387.255798 -0.008621 / +0.006439 BJD_TDB**, equivalent to **1387.255798 -0.008621 / +0.006439 BTJD**. Intervals are the 16th/50th/84th posterior percentiles, approximately one sigma. The independent period is **5.83928069 -0.00002095 / +0.00002439 days**. The reference event is cycle zero; `T(n) = T0 + n P`.

The epoch differs from the reported 2458387.258 by **-3.17 minutes**, versus the reported uncertainty of 11.52 minutes. It is consistent with the reported reference epoch. These estimates use the same telescope data, so their errors must not be combined as independent measurements. This is a verification of the timing of a candidate signal, conditional on the recovered period alias and transit interpretation; it does not validate or confirm a planet.

## Data and provenance

I downloaded the mission's original SPOC 120-second light-curve FITS products from MAST, rather than using the repository's flattened arrays or posterior samples. The product IDs, download URLs, headers, processing versions and SHA-256 hashes are in `data_manifest.json`. `mast_observations.ecsv`, `mast_products.ecsv` and `download_manifest.ecsv` preserve the archive selections.

| Sector | Original cadences | QUALITY = 0 | Data release | Measured cadence (s) |
|---|---:|---:|---:|---:|
| 3 | 19,692 | 12,836 | 42 | 120.0012 |
| 30 | 19,687 | 15,797 | 45 | 120.0006 |
| 97 | 39,335 | 28,898 | 132 | 119.9991 |
| 107 | 20,656 | 14,087 | 145 | 120.0071 |
| 108 | 19,702 | 12,342 | 146 | 120.0027 |

There are 83,539 finite quality-zero PDCSAP cadences. All five requested sectors were available, including sector 108. These are calibrated telescope photometry products, not uncalibrated detector counts. PDCSAP removes common instrumental trends; SAP is also present in each original file. [MAST product definitions](https://outerspace.stsci.edu/spaces/TESS/pages/14563420/2.0+-+Data+Product+Overview).

Every light-curve header states `TIMESYS = TDB`, `TIMEREF = SOLARSYSTEM`, `BJDREFI = 2457000`, `BJDREFF = 0`, and midpoint time stamps (`TIMEPIXR = 0.5`). Thus `BJD_TDB = TIME + 2457000` directly. `TIMECORR` is already applied and is not added again. The relative timing header accuracy is about one second, negligible here. [NASA TESS time/data-product specification](https://archive.stsci.edu/files/live/sites/mast/files/home/missions-and-data/active-missions/tess/_documents/EXP-TESS-ARC-ICD-TM-0014-Rev-F.pdf).

Four older products have invalid internal extension CHECKSUM cards and no DATASUM cards under the installed Astropy. I independently downloaded the direct mission-archive versions of **all five files**: each is byte-for-byte identical to the MAST API copy (SHA-256). Sector 108 passes all internal checks. `download_audit.json` records this upstream checksum caveat and the mirror verification; no data were repaired or altered.

## Independent detection and fitting

1. Keep finite `QUALITY == 0` measurements and normalize each sector by its median. Mask the two published planets using `(P, epoch BTJD, duration hours)` = `(10.75101, 1758.620, 2.9)` and `(19.6053, 1751.195, 4.3)`, with mask half-width 0.9 duration. These published-planet ephemerides were independently checked against the NASA Exoplanet Archive Planetary Systems table (known_ephemerides.json; rerun `fetch_known_ephemerides.py`). They are reference inputs, not fitted candidate results.
2. For detection only, remove a 1.5-day running-median trend, split at gaps longer than 0.3 days, and reject symmetric 7-sigma outliers. The candidate epoch is **not supplied or masked**. A [phase-blind Astropy BLS search](https://docs.astropy.org/en/stable/timeseries/bls.html) over 5.80--5.88 days recovers P = 5.83926667 d, epoch 1387.26039 BTJD, duration 3.00 h and mean box depth about 198 ppm. Ten-minute bins accelerate only this search. It is a targeted period search prompted by the question, not a new global blind-discovery or false-alarm analysis.
3. Fit the **original, unbinned, median-normalized PDCSAP flux**, not the running-median residuals. Use +/-0.40-day local windows, each with its own additive linear intercept and slope. Windows require at least 20 in-transit cadences and at least 25 baseline points on each flank. This retains 22 events and 11,979 original two-minute measurements. The event list, cycles, counts and excluded windows are in `output/fit_result.json`.
4. Use a circular, quadratic-limb-darkened [batman transit model](https://lkreidberg.github.io/batman/docs/html/tutorial.html), with free period, pivot midpoint, radius ratio, impact parameter and total duration. Fix limb darkening to (0.40, 0.22), and test alternatives below. **No informative prior from the reported candidate epoch or period, stellar-density prior, radius prior from the repository, or imported red-noise inflation is used.** Broad uniform bounds isolate the BLS-recovered alias: pivot offset +/-0.12 d, period offset +/-0.0004 d, radius ratio 0.002--0.04, impact 0--0.97, duration 0.045--0.25 d. Nonzero depth and physical shape bounds mean all timing intervals are conditional on a transit-like signal existing.
5. Profile the local baseline coefficients analytically at every likelihood evaluation. With a fixed design matrix and estimated noise, this has the same parameter dependence as marginalizing those coefficients under flat priors. Estimate sector white noise from adjacent-cadence flux differences. Independently measure time-binning noise inflation over 10--60 minutes; factors are 1.000--1.079. Correlated noise can otherwise make transit precision optimistic ([Pont, Zucker & Queloz 2006](https://arxiv.org/abs/astro-ph/0608597)).
6. Integrate every original 120-second exposure numerically using a 5-second instantaneous template. This is model interpolation, not photometry binning. Twenty-one numerical comparisons with 301-fold direct integration show maximum discrepancy below 0.04 ppm, versus roughly 700--800 ppm scatter per measurement (`output/numerical_validation.json`).
7. Sample with 40 emcee walkers, 9000 steps, burn 3000, and retain every tenth sample. Fit the pivot time and period jointly and transform **each paired sample** to `T0 = Tpivot - 339 P`. The covariance is retained, not ignored. Random seeds and package versions are saved.

The central model depth is 212.1 -23.3 / +22.9 ppm, and total duration is 3.222 -0.240 / +0.284 hours. The candidate-template likelihood improvement over locally flat baselines is Delta chi-square = 103.43; this and the BLS box S/N are **not global detection significances**.

## Uncertainty and sensitivity

The main 68% posterior interval is [1387.2471766, 1387.2622368] BTJD, and the 95% interval is [1387.2405425, 1387.2695471]. The period--reference-epoch correlation is -0.865. Autocorrelation times, effective chain lengths and acceptance are in `output/fit_result.json`; first/second-half posterior checks are in `output/summary.json`, with traces in `mcmc_traces.png`.

A moving-block residual bootstrap independently refits the measurements, sampling only within contiguous local-window segments and never across a data gap. These are empirical residual-resampling intervals, not additional independent observations. They include the last optimization iterates for occasional runs that reached the optimizer iteration limit; the converged counts are shown. The full MCMC posterior is the primary uncertainty estimate:

| Residual block | Converged/total refits | T0 BTJD: median -lower / +upper | Sample SD (days) |
|---|---:|---|---:|
| 10 min | 298/300 | 1387.257483 -0.003904 / +0.003572 | 0.004081 |
| 30 min | 294/300 | 1387.257817 -0.003214 / +0.003673 | 0.004047 |
| 60 min | 297/300 | 1387.257638 -0.003141 / +0.003425 | 0.004126 |

Best-fit analysis-choice checks (optimization points, not new uncertainty estimates):

| Analysis | T0 BTJD | Difference from reported (min) | Period (d) |
|---|---:|---:|---:|
| main | 1387.2576492 | -0.51 | 5.839276918 |
| window_0.30d | 1387.2576281 | -0.54 | 5.839276980 |
| window_0.50d | 1387.2576615 | -0.49 | 5.839276824 |
| quadratic_baseline | 1387.2576781 | -0.46 | 5.839277065 |
| ld_0.25_0.15 | 1387.2577033 | -0.43 | 5.839277000 |
| ld_0.55_0.25 | 1387.2574906 | -0.73 | 5.839276036 |
| SAP_local_linear | 1387.2461601 | -17.05 | 5.839302524 |

PDCSAP timing is stable to the local-window, baseline and limb-darkening choices tested. The SAP-only local-linear fit shifts the reference epoch by about 17 minutes. SAP retains instrumental trends that PDCSAP corrects, so this is a useful systematic-sensitivity check rather than a replacement primary fit. The primary quoted uncertainty describes the specified PDCSAP model and noise treatment; it is **not a universal bound on all photometric reduction choices**. Approximate fixed limb darkening, the assumed circular symmetric shape, a linear ephemeris without TTVs, and unmodeled systematics remain limitations.

Individual sectors have weak or multimodal timing information. In particular, sector 107 has a competing phase peak near +56 minutes, while its amplitude-marginalized central 68% timing interval spans roughly -29 to +60 minutes. A narrow local error at that peak would be misleading. `sector_diagnostics.py` therefore marginalizes a nonnegative depth amplitude independently in each sector and saves the **full phase posterior**, conditional on the common period and shape. The earlier fixed-amplitude local-curvature results are retained for audit under `sector_fixed_amplitude_timing`, not used as reliable timing intervals. These diagnostics do not establish an absence or presence of transit-timing variations.

## Reproduce

Use Python 3.12 (tested 3.12.13). From this directory:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.venv/Scripts/python.exe download_data.py
.venv/Scripts/python.exe audit_downloads.py
.venv/Scripts/python.exe fetch_known_ephemerides.py
.venv/Scripts/python.exe search_signal.py
.venv/Scripts/python.exe validate_numerics.py
.venv/Scripts/python.exe fit_epoch.py --steps 9000
.venv/Scripts/python.exe robustness.py --bootstrap 300
.venv/Scripts/python.exe sector_diagnostics.py
.venv/Scripts/python.exe finalize.py
```

On Linux/macOS, use `.venv/bin/python` and the corresponding shell environment syntax. Network access is required for the first download; subsequent downloads use the cache. Posterior sampling and bootstrap refits take several minutes. `requirements.txt` lists direct dependencies; `requirements-lock.txt` pins the full tested environment. `setuptools` supplies the distutils compatibility needed by this batman version on Python 3.12. All numerical outputs, samples, search grid and masks are preserved in `output/`. The reproducible scripts contain no GitHub credentials and need no access to the reference repository to rerun.

## Diagnostics

![Phase-folded original measurements and fitted model](output/phase_fold.png)
![Epoch posterior and period covariance](output/epoch_posterior.png)
![Targeted independent period search](output/periodogram.png)
![Sector folds](output/sector_folds.png)
![Bootstrap and sector timing checks](output/robustness.png)
![Full sector phase posteriors](output/sector_timing_profiles.png)
![Original independently flattened light curves](output/light_curves.png)
![Posterior traces](output/mcmc_traces.png)

## Repository reference

Reference repository: [TESS Transit Search](https://github.com/jyoush/TESS_Transit_Search-) and [candidate analysis](../toi266/README.md). `reference_fit.json` preserves its reported numerical fit for comparison only. The repository uses a stellar-density prior and an approximate small-planet transit calculation; this analysis independently uses an exact transit intensity model, free duration, local fitted baselines and independently estimated noise. The resulting reference epoch agrees within the quoted uncertainty. The original discovery analysis is preserved alongside this timing verification.

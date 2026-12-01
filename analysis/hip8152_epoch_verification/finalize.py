"""Generate the written audit and additional diagnostic figures from saved results."""

import json
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import batman
from fit_epoch import TransitFit, quant, OUT, ROOT
from search_signal import phase


def main():
    r = json.loads((OUT / 'fit_result.json').read_text())
    robust = json.loads((OUT / 'robustness.json').read_text())
    manifest = json.loads((ROOT / 'data_manifest.json').read_text())
    z = np.load(OUT / 'posterior.npz')
    f = TransitFit()
    chain = z['chain']
    best = z['best']
    f.err = z['err']
    f.make_projection()
    dd = f.derived(chain)
    stats = {k: quant(v) for k, v in dd.items()}
    central = float(np.median(dd['epoch_btjd']))
    sigma = float(np.std(dd['epoch_btjd'], ddof=1))
    delta = (central - 1387.258) * 1440
    # The two estimates share the same telescope data: do not combine their
    # errors in quadrature as if the measurements were independent.
    flatdiff = f.y - 1
    flatres = (flatdiff - f.baseline(flatdiff)) / f.err
    dchi2 = float(flatres @ flatres - np.sum(f.residual(best) ** 2))
    fitted_model = f.transit(best)
    fitted_baseline = f.baseline(f.y - fitted_model)
    fitted_period = f.p0 + best[1] * 1e-4
    fitted_pivot = f.tguess + best[0]
    np.savetxt(
        OUT / 'fitted_cadences.csv',
        np.column_stack(
            (
                f.t,
                f.sec,
                f.cycles,
                f.y,
                f.err,
                fitted_baseline,
                fitted_model,
                phase(f.t, fitted_period, fitted_pivot) * 24,
            )
        ),
        delimiter=',',
        header='btjd,sector,cycle,normalized_pdcsap,modeled_sigma,additive_baseline,transit_model,phase_hours',
        comments='',
        fmt=['%.9f', '%d', '%d', '%.10f', '%.10f', '%.10f', '%.10f', '%.8f'],
    )
    depths = []
    for th in chain[::10]:
        f.transit(th)
        f.params.t0 = 0.0
        m = batman.TransitModel(f.params, np.array([0.0]))
        depths.append((1 - m.light_curve(f.params)[0]) * 1e6)
    summary = dict(
        epoch_btjd=stats['epoch_btjd'],
        epoch_bjd_tdb=quant(dd['epoch_btjd'] + 2457000),
        period=stats['period'],
        depth_ppm=quant(depths),
        duration_hours=stats['duration_hours'],
        delta_minutes=delta,
        epoch_std_days=sigma,
        posterior_95_btjd=np.percentile(dd['epoch_btjd'], [2.5, 97.5]).tolist(),
        delta_chi2=dchi2,
        reference_covariance=r['covariance_period_epoch'],
        posterior_half_checks={},
    )
    full = z['full_chain']
    half = len(full) // 2
    for name, part in [('first', full[:half]), ('second', full[half:])]:
        d = f.derived(part.reshape(-1, 5))
        summary['posterior_half_checks'][name] = {
            'epoch_btjd': quant(d['epoch_btjd']),
            'period': quant(d['period']),
        }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    # Traces: a subset of walkers, with all posterior draws retained on disk.
    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout='constrained')
    for j, ax in enumerate(axs):
        idx = [0, 1, 3][j]
        ax.plot(np.arange(len(full)) + r['mcmc']['burn'], full[:, ::4, idx], alpha=0.5, lw=0.4)
        ax.set_ylabel(['Pivot time offset (d)', 'Period offset / 1e-4 d', 'Impact parameter'][j])
    axs[-1].set_xlabel('MCMC step (post burn-in)')
    fig.suptitle('Posterior traces: 10 of 40 ensemble walkers')
    fig.savefig(OUT / 'mcmc_traces.png', dpi=150)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    axs[0].hist(
        (dd['epoch_btjd'] - 1387.258) * 1440,
        bins=55,
        density=True,
        histtype='step',
        lw=2,
        label='MCMC: measured beta noise',
    )
    for minutes in [10, 30, 60]:
        bs = np.load(OUT / f'bootstrap_{minutes}min.npy')
        axs[0].hist(
            (bs[:, 1] - 1387.258) * 1440,
            bins=30,
            density=True,
            histtype='step',
            label=f'{minutes}-min block bootstrap',
        )
    axs[0].axvspan(-0.008 * 1440, 0.008 * 1440, color='#059669', alpha=0.12)
    axs[0].set(
        xlabel='T0 - reported 1387.258 (minutes)',
        ylabel='Density',
        title='Independent uncertainty checks',
    )
    axs[0].legend(fontsize=8)
    st = robust['sector_timing']
    ss = [x['sector'] for x in st]
    axs[1].errorbar(
        range(5),
        [v['oc_minutes'] for v in st],
        yerr=np.array([[v['minus_minutes'] for v in st], [v['plus_minutes'] for v in st]]),
        fmt='o',
        color='#1d4ed8',
        capsize=3,
    )
    axs[1].set_xticks(range(5), [f'S{s}' for s in ss])
    axs[1].axhline(0, color='k', lw=1)
    axs[1].set(
        ylabel='Sector phase offset (minutes)', title='Sector timing: amplitude marginalized'
    )
    fig.savefig(OUT / 'robustness.png', dpi=180)
    plt.close(fig)

    def pm(q, dec=7):
        return f"{q['median']:.{dec}f} -{q['minus']:.{dec}f} / +{q['plus']:.{dec}f}"

    rows = '\n'.join(
        f"| {v['sector']} | {v['rows']:,} | {v['quality_zero']:,} | {v['data_release']} | {v['cadence_seconds']:.4f} |"
        for v in manifest
    )
    variants = '\n'.join(
        f"| {v['name']} | {v['epoch_btjd']:.7f} | {(v['epoch_btjd'] - 1387.258) * 1440:+.2f} | {v['period']:.9f} |"
        for v in robust['variants']
    )
    boots = '\n'.join(
        f"| {k} min | {v['successes']}/{v['n']} | {pm(v['epoch_btjd'], 6)} | {v['epoch_std_days']:.6f} |"
        for k, v in robust['bootstrap'].items()
    )
    ref = json.loads((ROOT / 'reference_fit.json').read_text())
    text = f'''# Independent HIP 8152 reference-epoch verification

Analysis date: 21 November 2026. Target: HIP 8152 / TOI-266 / TIC 164767175.

The independent fit recovers **T0 = {pm(summary['epoch_bjd_tdb'], 6)} BJD_TDB**, equivalent to **{pm(stats['epoch_btjd'], 6)} BTJD**. Intervals are the 16th/50th/84th posterior percentiles, approximately one sigma. The independent period is **{pm(stats['period'], 8)} days**. The reference event is cycle zero; `T(n) = T0 + n P`.

The epoch differs from the reported 2458387.258 by **{delta:+.2f} minutes**, versus the reported uncertainty of 11.52 minutes. It is consistent with the reported reference epoch. These estimates use the same telescope data, so their errors must not be combined as independent measurements. This is a verification of the timing of a candidate signal, conditional on the recovered period alias and transit interpretation; it does not validate or confirm a planet.

## Data and provenance

I downloaded the mission's original SPOC 120-second light-curve FITS products from MAST, rather than using the repository's flattened arrays or posterior samples. The product IDs, download URLs, headers, processing versions and SHA-256 hashes are in `data_manifest.json`. `mast_observations.ecsv`, `mast_products.ecsv` and `download_manifest.ecsv` preserve the archive selections.

| Sector | Original cadences | QUALITY = 0 | Data release | Measured cadence (s) |
|---|---:|---:|---:|---:|
{rows}

There are 83,539 finite quality-zero PDCSAP cadences. All five requested sectors were available, including sector 108. These are calibrated telescope photometry products, not uncalibrated detector counts. PDCSAP removes common instrumental trends; SAP is also present in each original file. [MAST product definitions](https://outerspace.stsci.edu/spaces/TESS/pages/14563420/2.0+-+Data+Product+Overview).

Every light-curve header states `TIMESYS = TDB`, `TIMEREF = SOLARSYSTEM`, `BJDREFI = 2457000`, `BJDREFF = 0`, and midpoint time stamps (`TIMEPIXR = 0.5`). Thus `BJD_TDB = TIME + 2457000` directly. `TIMECORR` is already applied and is not added again. The relative timing header accuracy is about one second, negligible here. [NASA TESS time/data-product specification](https://archive.stsci.edu/files/live/sites/mast/files/home/missions-and-data/active-missions/tess/_documents/EXP-TESS-ARC-ICD-TM-0014-Rev-F.pdf).

Four older products have invalid internal extension CHECKSUM cards and no DATASUM cards under the installed Astropy. I independently downloaded the direct mission-archive versions of **all five files**: each is byte-for-byte identical to the MAST API copy (SHA-256). Sector 108 passes all internal checks. `download_audit.json` records this upstream checksum caveat and the mirror verification; no data were repaired or altered.

## Independent detection and fitting

1. Keep finite `QUALITY == 0` measurements and normalize each sector by its median. Mask the two published planets using `(P, epoch BTJD, duration hours)` = `(10.75101, 1758.620, 2.9)` and `(19.6053, 1751.195, 4.3)`, with mask half-width 0.9 duration. These published-planet ephemerides were independently checked against the NASA Exoplanet Archive Planetary Systems table (known_ephemerides.json; rerun `fetch_known_ephemerides.py`). They are reference inputs, not fitted candidate results.
2. For detection only, remove a 1.5-day running-median trend, split at gaps longer than 0.3 days, and reject symmetric 7-sigma outliers. The candidate epoch is **not supplied or masked**. A [phase-blind Astropy BLS search](https://docs.astropy.org/en/stable/timeseries/bls.html) over 5.80--5.88 days recovers P = 5.83926667 d, epoch 1387.26039 BTJD, duration 3.00 h and mean box depth about 198 ppm. Ten-minute bins accelerate only this search. It is a targeted period search prompted by the question, not a new global blind-discovery or false-alarm analysis.
3. Fit the **original, unbinned, median-normalized PDCSAP flux**, not the running-median residuals. Use +/-0.40-day local windows, each with its own additive linear intercept and slope. Windows require at least 20 in-transit cadences and at least 25 baseline points on each flank. This retains {r['n_events']} events and {r['n_points']:,} original two-minute measurements. The event list, cycles, counts and excluded windows are in `output/fit_result.json`.
4. Use a circular, quadratic-limb-darkened [batman transit model](https://lkreidberg.github.io/batman/docs/html/tutorial.html), with free period, pivot midpoint, radius ratio, impact parameter and total duration. Fix limb darkening to (0.40, 0.22), and test alternatives below. **No informative prior from the reported candidate epoch or period, stellar-density prior, radius prior from the repository, or imported red-noise inflation is used.** Broad uniform bounds isolate the BLS-recovered alias: pivot offset +/-0.12 d, period offset +/-0.0004 d, radius ratio 0.002--0.04, impact 0--0.97, duration 0.045--0.25 d. Nonzero depth and physical shape bounds mean all timing intervals are conditional on a transit-like signal existing.
5. Profile the local baseline coefficients analytically at every likelihood evaluation. With a fixed design matrix and estimated noise, this has the same parameter dependence as marginalizing those coefficients under flat priors. Estimate sector white noise from adjacent-cadence flux differences. Independently measure time-binning noise inflation over 10--60 minutes; factors are 1.000--1.079. Correlated noise can otherwise make transit precision optimistic ([Pont, Zucker & Queloz 2006](https://arxiv.org/abs/astro-ph/0608597)).
6. Integrate every original 120-second exposure numerically using a 5-second instantaneous template. This is model interpolation, not photometry binning. Twenty-one numerical comparisons with 301-fold direct integration show maximum discrepancy below 0.04 ppm, versus roughly 700--800 ppm scatter per measurement (`output/numerical_validation.json`).
7. Sample with {r['mcmc']['walkers']} emcee walkers, {r['mcmc']['steps']} steps, burn {r['mcmc']['burn']}, and retain every tenth sample. Fit the pivot time and period jointly and transform **each paired sample** to `T0 = Tpivot - {r['pivot_cycle']} P`. The covariance is retained, not ignored. Random seeds and package versions are saved.

The central model depth is {pm(summary['depth_ppm'], 1)} ppm, and total duration is {pm(stats['duration_hours'], 3)} hours. The candidate-template likelihood improvement over locally flat baselines is Delta chi-square = {dchi2:.2f}; this and the BLS box S/N are **not global detection significances**.

## Uncertainty and sensitivity

The main 68% posterior interval is [{central - stats['epoch_btjd']['minus']:.7f}, {central + stats['epoch_btjd']['plus']:.7f}] BTJD, and the 95% interval is [{summary['posterior_95_btjd'][0]:.7f}, {summary['posterior_95_btjd'][1]:.7f}]. The period--reference-epoch correlation is {r['correlation_period_epoch']:.3f}. Autocorrelation times, effective chain lengths and acceptance are in `output/fit_result.json`; first/second-half posterior checks are in `output/summary.json`, with traces in `mcmc_traces.png`.

A moving-block residual bootstrap independently refits the measurements, sampling only within contiguous local-window segments and never across a data gap. These are empirical residual-resampling intervals, not additional independent observations. They include the last optimization iterates for occasional runs that reached the optimizer iteration limit; the converged counts are shown. The full MCMC posterior is the primary uncertainty estimate:

| Residual block | Converged/total refits | T0 BTJD: median -lower / +upper | Sample SD (days) |
|---|---:|---|---:|
{boots}

Best-fit analysis-choice checks (optimization points, not new uncertainty estimates):

| Analysis | T0 BTJD | Difference from reported (min) | Period (d) |
|---|---:|---:|---:|
{variants}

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

Reference repository: [TESS Transit Search]({ref['repository']}) and [candidate analysis](../toi266/README.md). `reference_fit.json` preserves its reported numerical fit for comparison only. The repository uses a stellar-density prior and an approximate small-planet transit calculation; this analysis independently uses an exact transit intensity model, free duration, local fitted baselines and independently estimated noise. The resulting reference epoch agrees within the quoted uncertainty. The original discovery analysis is preserved alongside this timing verification.
'''
    (ROOT / 'REPORT.md').write_text(text, encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

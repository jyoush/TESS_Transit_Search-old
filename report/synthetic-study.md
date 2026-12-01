# Synthetic study: method and measured results

How increasing observational noise affects the reliability of transit detection, on synthetic light curves only (`python main.py`).

## Model and method

Rectangular transits use depth δ = (Rp/Rs)² and
`phase = ((t - t0 + P/2) % P) - P/2`, with `abs(phase) < duration/2`.
Defaults: 30 days, 30-minute cadence (1,440 points), P=3.7 days,
duration=0.16 days, epoch=0.7 days, depth=0.01, baseline=1.
Independent Gaussian noise has known σ; every sample's error equals σ.
The detector takes **only time, flux, flux_err**, searching 1–8 days and
durations 0.12/0.16/0.20 days with Astropy BoxLeastSquares, objective `snr`.
`autopower` uses frequency_factor=1; its duration/epoch binning can return
slightly different fitted durations than the nominal search values.

1. Baseline: σ=0.003, seed 42; detected P=**3.699316 days**,
   relative error **0.01849%**, BLS score **24.4524**.
2. Noise sensitivity: exactly 10 seeded planet trials per σ (50 total).
3. Independently per σ: 100 null calibration trials → empirical 95th-percentile
   maximum-score threshold; 100 fresh planet evaluations and 100 fresh null
   evaluations. A thresholded detection requires score > threshold **and**
   period error <5%. Null FPR counts score exceedances only.

Seeds never overlap: baseline 42; noise index j=0…4 has base=100000+10000j;
sensitivity uses base+i (i=0…9), calibration base+1000+i,
planet evaluation base+2000+i and null evaluation base+3000+i (i=0…99).
Each CSV row records seed, simulation parameters and candidate results.
Search settings and counts are in `config.py`. Version ranges are in requirements;
reference versions: NumPy 2.2.6, Astropy 6.1.7, Matplotlib 3.10.9, Pandas 2.3.3,
pytest 9.2.0. Exact numerical reproduction may depend on dependency versions.

## Measured results

Independent experiment 3 evaluations (100 planets + 100 nulls per row):

| Noise σ | Period recovery | Null threshold | Thresholded detection | Null FPR |
|---|---:|---:|---:|---:|
| 0.001 | 100% | 5.110599 | 100% | 4% |
| 0.003 | 100% | 4.992301 | 100% | 7% |
| 0.006 | 100% | 5.140034 | 100% | 4% |
| 0.010 | 99% | 5.184810 | 99% | 5% |
| 0.015 | 82% | 5.170844 | 68% | 1% |

The separate 10-trial sensitivity recovery rates were 100%, 100%, 100%,
100%, 70%. At σ=0.015, averaging repeated in-transit measurements still helps,
but recovery alone overstates thresholded success. These are exploratory,
simulation-specific thresholds, **not universal detection significances**.

![Light curves](../results/light_curve.png)
![BLS search](../results/periodogram.png)
![Detected fold](../results/folded_transit.png)
![Reliability](../results/detection_rate.png)

## Output files

`results/experiment_results.csv` contains 551 planet rows (1+50+500);
`null_scores.csv` contains 1,000 null rows (500 calibration, 500 evaluation);
`summary.csv` summarises independent evaluations. Rates are fractions in CSVs.
Null rows retain the configured potential planet parameters but `planet=False`
means no transit is injected. The light-curve figure's two illustrative panels
reuse seed 42 to compare noise amplitudes; they are not additional trial results.

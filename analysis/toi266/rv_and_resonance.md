# Radial velocities and orbital period ratios for the 5.84-day TOI-266 candidate

The 5.84-day signal remains an unconfirmed candidate. The analysis uses 94 Keck-HIRES measurements (Polanski et al. 2024) and 26 public ESPRESSO measurements from DACE. The candidate's transit period is 5.839278 d, and its reference mid-transit time is BJD_TDB 2458387.257679 (from the TESS fit).

## Radial velocities

The generalized Lomb–Scargle search fits sine and cosine terms over 2–100 days. Both searches allow a separate velocity zero point for each instrument and add its fitted jitter (extra scatter) in quadrature with the measurement errors. The second search also fits the b and c amplitudes at their fixed circular-orbit ephemerides. The false-alarm probabilities are global over the searched periods, not single-period probabilities: they count how often the strongest peak in 10,000 white-noise simulations on the same observing dates is at least as strong. They are conditional on the fitted jitter and do not account for correlated stellar activity.

| Joint RV search | Power at 5.3 d | Power at 5.84 d | Global false-alarm probability at 5.84 d | Strongest peak |
|---|---:|---:|---:|---|
| Before subtracting b and c | 0.0014 | 0.0147 | 100% | 10.751 d (b); no noise trial reached its power |
| After subtracting b and c | 0.0170 | 0.0364 | 100% | 26.051 d; 0.96% false-alarm probability |

Neither 5.3 d nor 5.84 d stands out in the joint search. A global false-alarm probability of 100% here means every simulated noise search had a stronger peak; it is not the probability that the TESS candidate is false. The 26.051-day peak is separate from the candidate and is examined below.

[Periodogram PDF](output/rv_candidate_periodograms.pdf) · [PNG](output/rv_candidate_periodograms.png)

**Figure 1.** Period search of the combined HIRES and ESPRESSO velocities (top) and after removing the two known planets (bottom). Vertical lines show 5.3 days, the candidate period and the periods of b and c. Horizontal lines show the heights that the highest noise peak would reach in 10%, 5% or 1% of the simulations.

## Phase fold and mass limit

The RadVel MCMC fits b, c and a circular candidate orbit at fixed transit periods and times, with separate offsets and jitter for each instrument. For the upper limits the candidate semi-amplitude `K` has a uniform prior between 0 and 20 m/s. The mass conversion uses a stellar mass of 0.91 ± 0.06 solar masses and gives minimum mass (`M sin i`). Because the proposed geometry is nearly edge-on, this is close to the true mass if the candidate is real.

| Quantity (nonnegative-amplitude fit) | Median | 95% upper limit | 99.7% upper limit |
|---|---:|---:|---:|
| `K` (m/s) | 0.69 | 1.25 | 1.64 |
| `M sin i` (Earth masses) | 1.81 | 3.31 | 4.38 |

The fit that allows either sign gives `K` = 0.68 ± 0.35 m/s, about a 2σ hint, not a detection. At the transit-derived radius of 1.34 ± 0.11 Earth radii, an Earth-like composition would correspond to about 3 Earth masses (`K` ≈ 1.13 m/s), which the upper limit allows. The RVs are consistent with a real signal too weak to detect reliably in these observations, or with no signal. They do not establish why the dip was missed in earlier transit searches; the earlier TESS sectors had only about 3σ per sector.

[Phase-fold PDF](output/rv_candidate_phase.pdf) · [PNG](output/rv_candidate_phase.png) · [Numerical RV results](output/rv_candidate.json)

**Figure 2.** Velocities after subtracting b and c, aligned on the candidate's predicted transit at phase zero. Symbols show the two instruments and black squares show weighted averages within phase bins. The solid curve is the median from the fit that allows either sign of the candidate amplitude; the dashed curve shows the 95% upper limit from the fit constrained to nonnegative amplitude.

## Orbital period ratios

The ratios below divide each known planet's period by the candidate's. The fractional offset is `Δ = (P_outer/P_candidate)/(p/q) − 1`; the beat time is `1/|p/P_outer − q/P_candidate|`. For each pair the table gives the nearest first- and second-order ratios, plus a closer high-order comparison. A small offset alone does not show that the orbits are in resonance.

| Pair | Period ratio | Comparison | Order | Fractional offset | Beat time (days) |
|---|---:|---:|---:|---:|---:|
| b / candidate | 1.841155 | 2:1 | 1 | −7.942% | 67.7 |
| | | 5:3 | 2 | +10.469% | 20.5 |
| | | 11:6 | 5 | +0.427% | 229.1 |
| c / candidate | 3.357521 | 2:1 | 1 | +67.876% | 14.4 |
| | | 3:1 | 2 | +11.917% | 54.8 |
| | | 10:3 | 7 | +0.726% | 270.2 |

In the 2,702-day REBOUND run, all tested critical angles circulated (went all the way around), rather than staying near one angle. For 11:6 and 10:3 every angle made at least 12 and 10 net turns, respectively. The angles tested were `pλ_outer − qλ_inner − jϖ_inner − (p−q−j)ϖ_outer` for all integers `j` from 0 to `p−q`, where λ is mean longitude and ϖ is longitude of periapse. The beat time estimates the circulation period without precession. This is one illustrative run using the existing dynamics setup, a 3 Earth-mass candidate, initial eccentricities of 0.02, and zero initial nodes and periapse arguments; it does not exclude resonance in every possible configuration. [Numerical output](output/candidate_resonance.json)

## How often would the RV search recover a signal?

We added circular signals to the actual joint RVs, covering periods from 1 to 100 days and minimum masses from 0.5 to 30 Earth masses. We tried 64 random phases per grid cell (seed 267). For every trial the periodogram refit the two instrument zero points and the amplitudes of b and c at their fixed ephemerides, keeping each instrument's jitter fixed. A signal counted as recovered when its strongest peak had an empirical global false-alarm probability of at most 1% and its frequency was within one inverse observing baseline (0.00082 cycles/day) of the injected frequency. For the probability we counted how many of 5,000 white-noise searches produced a peak at least as strong, then added one to both the count and trial total before dividing. This is an RVSearch-style calculation with a generalized Lomb–Scargle search, not a transit-phase-targeted fit.

At 5.839278 days, estimated recovery was **50% at 4.87 Earth masses** and **90% at 6.28 Earth masses**. At the 95% RV upper limit of 3.31 Earth masses, the interpolated recovery rate was about **27%**. Thus the RV fit can set a useful mass limit at the transit ephemeris even though a blind search would often miss a signal this small. These fractions are conditional on the real observing dates and residuals, and on circular signals; they are not probabilities that the candidate exists.

[Recovery figure PDF](output/rv_completeness.pdf) · [PNG](output/rv_completeness.png) · [Numerical output](output/rv_completeness.json)

**Figure 3.** How often a circular signal added to the measured velocities was recovered. Brighter colors mark higher recovery, and the white curves show 50% and 90%. The diamond marks the candidate's period and 95% RV mass upper limit. The right panel shows recovery at that period alone.

## What produces the 26-day RV peak?

- **Instrument and date checks.** At 26.05 days the joint false-alarm probability was 0.92% in the 2–100 day follow-up search. The same period was not significant on its own in HIRES (26%) or ESPRESSO (91%), or in either 60-point date half (84% early, 28% late). At the fixed period the early and late amplitudes were 1.96 ± 0.60 and 1.56 ± 0.40 m/s, with no significant difference in their fitted phases and amplitudes taken together (p = 0.70). The early half is HIRES-only, so the date and instrument checks are not independent. The wider 1–100 day completeness search gave the nearby peak a 2.34% false-alarm probability.
- **Sampling aliases.** The weighted window had strong daily and annual features, but window power was only 0.025 at 26.05 days. None of the first solar-day, sidereal-day, lunar-month, or annual aliases of b or c landed within one inverse observing baseline of 26.05 days. A noiseless sampling test gave powers of 0.045 and 0.014 at 26.05 days when only the signal of b or c was sampled, respectively, compared with 0.194 in the actual residuals. These checks do not support a simple alias of b or c.
- **Stellar activity.** The 26.05-day period lies within the **33 ± 9 day** activity-based rotation estimate from [Hobson et al. (2026)](https://doi.org/10.1051/0004-6361/202659915). No measured indicator showed a significant peak at 26.05 days or a significant rank correlation with the corresponding residual RVs (all unadjusted p ≥ 0.057). ESPRESSO line width (FWHM) did show a nearby **29.30-day** peak (4.2% global white-noise FAP for that indicator before accounting for the five indicators tested). This makes rotation plausible but does not identify the cause. The activity tables are matched to all RV observations: HIRES S-index from [Akana Murphy et al. (2023), Table 5](https://doi.org/10.3847/1538-3881/ace2ca), and ESPRESSO S-index, Hα, FWHM and BIS from [DACE](https://dace.unige.ch/), matched by both observing time and RV (DRS 3.3.10).
- **Keplerian check.** A local RadVel fit around the strongest peak gave **26.058 days and K = 1.55 m/s** for a circular component. Relative to b and c alone, it changed BIC/AIC by **−11.74/−20.11**; allowing eccentricity gave **−5.53/−19.46**. Negative changes favor the extra component under the fitted white-noise model. Because the period was selected after searching the data and the fit does not model correlated activity, this is not evidence for a specific origin.

The 26-day peak is worth following up, but the current data do not distinguish stellar activity from another RV source.

[26-day diagnostics PDF](output/rv_residual_peak.pdf) · [PNG](output/rv_residual_peak.png) · [Numerical output](output/rv_residual_peak.json)

**Figure 4.** Residual RV period searches by instrument (top left) and by early or late observing date (top right), the sampling window (bottom left), and five activity-indicator searches (bottom right). Dashed lines mark 26.05 days. Shading shows the published range around the estimated stellar rotation period.

## Reproduce

From the repository root, with the dependencies in [the analysis README](README.md):

```sh
python -m analysis.toi266.rv_candidate
python -m analysis.toi266.candidate_resonance
python -m analysis.toi266.rv_completeness
python -m analysis.toi266.rv_residual_peak
```

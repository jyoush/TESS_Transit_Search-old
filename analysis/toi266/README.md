# A candidate third transiting planet in the HIP 8152 (TOI-266) system at 5.84 days

*Draft, 2026-11-19; false-positive probability added 2026-11-22, three-planet velocity fit, joint light-curve fit, injection and recovery, orbital stability and transit timing 2026-11-23. Not peer reviewed. The signal is a candidate; nothing here confirms a planet.*

## Summary
A blind box-least-squares search of TESS two-minute light curves, with the two known planets of HIP 8152 masked, finds a 5.839-day transit-like signal of about 200 ppm. It is present in all five available sectors (2018 to 2026), including two that were not used to find it, comes from the target's position as far as TESS can tell, and has a shape consistent with a 1.3 Earth-radius planet on this star. Its statistical significance is marginal: on a like-for-like scale it scores 6.8 sigma, while the strongest noise peaks in the same data score up to 6.5. A joint fit of all three planets with a noise model, with nothing masked, keeps the dip (217 +- 21 ppm) and puts it at 7.5 sigma against 6.6 for the strongest noise peak. Public radial velocities neither detect nor exclude it. If the dip is real, an eclipsing star is a very unlikely cause (false-positive probability 0.07% with the published imaging), but that calculation does not test whether the dip is real and the signal is weaker than the calculation is calibrated for, so the signal is not validated. The search that found it recovers only about 1 in 10 fake planets of this size added to the same light curves, so the detection sits at the limit of what the search can find on this star. N-body runs find a rocky planet on this orbit stable for a million years, as it would be at most periods inside planet b, and predict timing shifts of a few minutes, too small for these data to show.

## Data
- TESS SPOC two-minute PDCSAP light curves and target pixel files, sectors 3, 30, 97, 107, 108 (83,539 good cadences).
- 94 Keck-HIRES velocities (Polanski et al. 2024) and 26 ESPRESSO velocities (DACE; Hobson et al. 2026).
- Star: 0.91 +- 0.06 solar masses, 0.95 +- 0.04 solar radii, 5530 K (Akana Murphy et al. 2023).

## Detection
The [TESS Transit Search](https://github.com/jyoush/TESS_Transit_Search-) ran on sectors 3, 30 and 97 with planets b (10.751 d) and c (19.605 d) masked, and returned P = 5.83924 d at SNR 9.5. No catalogue (TOI, confirmed planets, community candidates, eclipsing binaries, SPOC TCEs) and none of the six papers on this star lists it. The published transit search (Akana Murphy et al. 2023) used sectors 3 and 30 only, where the signal reaches about 3 sigma per sector.

## Transit fit (all five sectors, 22 transits)
- **Reference epoch (T₀):** The fitted midpoint of the first candidate transit covered by TESS (sector 3) is **BJD_TDB 2458387.2577** (BTJD 1387.2577), with a 68% credible interval of −0.0081/+0.0074 d from the [joint fit](output/fit.json).

| Parameter | Value |
|---|---:|
| Period | 5.839278 +- 0.000025 d |
| Depth | 196 +- 25 ppm |
| Duration (first to last contact) | 3.09 +0.17 -0.20 h |
| Radius ratio | 0.0130 +- 0.0009 |
| Impact parameter | 0.29 +- 0.19 (< 0.58 at 95%) |
| Planet radius, if a planet | 1.34 +- 0.11 Earth radii |
| Scaled distance a/R | 13.9 +- 0.6 |
| Stellar density from the transit alone | 0.74 +- 0.53 solar (star: 1.06 +- 0.15) |

For follow-up, the linear ephemeris predicts midpoints at `Tₙ = T₀ + nP`, with `n` the integer cycle number and `P` the period above. Account for both epoch and period uncertainty when scheduling a transit window.

Quadratic limb darkening fixed at (0.40, 0.22); errors inflated by 1.21 for correlated noise; stellar-density prior from the published mass and radius; 40 walkers, 6000 steps (emcee).

An independent fit to the same five TESS sectors recovered the reference transit 3.2 minutes earlier, within the reported timing uncertainty. [Epoch verification, diagnostic plots and reproducible code](../hip8152_epoch_verification/REPORT.md)

## Tests
| Test | Result | Reading |
|---|---|---|
| Each transit on its own | 21 of 22 are dips, 19 by more than 1 sigma; deepest carries 11% of the signal; chi-square 30.5 for 21 | Repeats; not a few glitches |
| Per sector | 222, 220, 273, 85, 219 ppm (sectors 3, 30, 97, 107, 108) | Consistent, sector 107 low |
| Sectors not used in the search | 107 and 108 together: 2.8 sigma at the predicted times | Persists |
| Odd against even transits | 194 +- 31 vs 249 +- 32 ppm (1.2 sigma) | No sign of an eclipsing binary at twice the period |
| Secondary eclipse at phase 0.5 | -33 +- 24 ppm | None |
| Simple aperture photometry | 202 +- 25 ppm | Not made by the pipeline's corrections |
| Background flux, momentum dumps | No excess against shuffled phases; transits are not tied to dumps | Not an obvious instrument effect |
| Centroid shift in transit | 8.3 arcsec from the star (1.1 sigma), sectors combined on the sky; excludes sources beyond 31 arcsec. One transit cut by a data gap, where the pointing jumps, is left out | On target within errors |
| Difference imaging (pixel files) | 8.7 +- 8 arcsec from the star (1.1 sigma); excludes sources beyond 34 arcsec | On target within errors |
| Neighbouring stars (TESS Input Catalog) | None within 69 arcsec; the two within 90 arcsec are 7.8 and 9.2 mag fainter | No known star can make the dip |
| High-resolution imaging (ExoFOP) | No companion to 6.5 mag at 0.5 arcsec (Gemini), 7.4 mag at 1 arcsec (SOAR) | Leaves only a faint, close companion |
| Radial velocity at the transit period and phase | 0.65 +- 0.32 m/s (2.0 sigma); 95% limit 1.17 m/s | Under about 3.1 Earth masses. An Earth-like 1.34 Earth-radius planet (about 3 Earth masses) would give about 1.1 m/s, so it is allowed. A RadVel comparison of two and three planets prefers neither (section below) |
| Period spacing | 10.751 / 5.839 = 1.84; 19.605 / 10.751 = 1.82 | Fits the system's spacing; about 18 mutual Hill radii from planet b, taking 3 Earth masses |

## Significance (the weak point)
- Against the same test at 45 other phases of the same period, with the same masking: 6.8 sigma.
- The strongest other peaks in the same periodogram, calibrated the same way: 6.1, 5.1, 3.3, 3.2 sigma (the four with the highest raw signal-to-noise).
- The strongest peaks when the light curve is flipped (so no transit can be real): 6.5, 3.9, 3.9, 3.4 sigma.
- Without masking the signal during detrending (as in the blind search): 8.1, against 6.9 and 7.0 for the best real and flipped peaks.

The candidate is the highest in every comparison, by a small margin. Noise alone can produce a peak nearly this strong on this star. What noise would not usually do is also reappear in two unused sectors (2.8 sigma) and line up with a 2.0 sigma velocity signal of the right phase; those two independent checks together are roughly a 1-in-1000 coincidence, before allowing for this being the best of seven candidates (author's estimate).

## Joint fit of all three planets with a noise model
Everything above hides the transits of b and c and divides out a smooth trend before measuring the signal. `joint_fit.py` does neither. It fits b, c and the 5.84-day signal together to all 83,539 PDCSAP cadences, with a flux level, a factor on the quoted errors and a Gaussian-process noise model for each sector. The noise model is two damped oscillators: a slow one for rotation and what the pipeline's correction leaves (it settles at 0.5 to 9 days and 90 to 290 ppm, and sector 3 needs none), and a fast one for granulation and other noise of hours (1 to 13 hours, 50 to 90 ppm). Limb darkening, the stellar-density prior and circular orbits are as in the transit fit; the periods and times of b and c are free.

| | Masked and detrended (above) | Joint fit |
|---|---:|---:|
| Period | 5.839278 +- 0.000025 d | 5.839273 +- 0.000011 d |
| Midpoint of the first transit (BTJD) | 1387.2577 -0.0081 +0.0074 | 1387.2581 +- 0.0031 |
| Depth | 196 +- 25 ppm | 217 +- 21 ppm |
| Radius ratio | 0.0130 +- 0.0009 | 0.0136 +- 0.0007 |
| Duration (first to last contact) | 3.09 +0.17 -0.20 h | 3.09 +0.09 -0.12 h |
| Impact parameter | 0.29 +- 0.19 (< 0.58 at 95%) | 0.28 +- 0.15 (< 0.50 at 95%) |
| Planet radius, if a planet | 1.34 +- 0.11 Earth radii | 1.40 +- 0.09 Earth radii |
| Fit improvement from adding the signal (chi-square) | 76.4 | 84.2 |
| Box test at the search's period and time | 221 +- 22 ppm | 193 +- 24 ppm |
| Scatter of the same test at 45 other phases (1 if the errors are right) | 1.46 | 1.07 |
| Significance on the like-for-like scale | 6.8 sigma | 7.5 sigma |
| Strongest other peaks, real / flipped light curve | 6.1 / 6.5 sigma | 6.6 / 5.0 sigma |

- **Reading.** The signal does not shrink or go away when nothing is masked and the noise is modelled: the fitted dip is a little deeper (217 against 196 ppm, within the errors), and on the like-for-like scale it goes from 6.8 to 7.5 sigma. Its lead over the strongest other peak grows from 0.3 to 0.9 sigma. So the dip is not made by the masking or the detrending.
- **Still a candidate.** This does not show that the dip is a planet. With the same noise model a rival at 14.925 days (three dips) scores 6.6 sigma, so noise on this star still gets close. The box test reads shallower than the fitted depth because a 2.2-hour box is shorter than the 3.1-hour transit.
- **Two planets against three.** Adding the signal raises the log-likelihood by 42.1 for five more numbers: BIC lower by 27.6, AIC by 74.2. Both take the noise model as right and the period as known beforehand, and the period came from a search over many periods, so they overstate the case. The like-for-like scale above is the fairer number.
- **Planets b and c** come out of the same fit close to the published values: b 10.751137 +- 0.000012 d and 2.48 +- 0.12 Earth radii, c 19.60517 +- 0.00003 d and 2.39 +- 0.12 Earth radii (Akana Murphy et al. 2023: 10.75101 +- 0.00006 d, 2.56 +- 0.19; 19.6053 +- 0.0003 d, 2.48 +- 0.19).
- **Choice of noise model.** With one oscillator instead of two (`--kernel sho`), or one Matern-3/2 term (`--kernel matern`), the significance is the same, 7.5 sigma, and the strongest rivals are 6.3 and 5.6. Those models underestimate the noise on transit timescales (scatter at other phases 1.21 and 1.18), which makes their chi-square gain look larger (101 and 98). The second oscillator raises the log-likelihood by 27 for ten more numbers and brings the scatter to 1.07.
- **Limits.** The rivals are the peaks of the masked search, re-measured here; no new blind search was run under the noise model. The posterior is 96 walkers and 6000 steps (emcee, first 2000 dropped, acceptance 0.16). The longest autocorrelation is 262 steps, so the kept part is about 15 of them, short of the 50 emcee recommends: the errors in the joint-fit column are approximate. The signal's own numbers were steady over the kept part; the noise amplitudes of sector 3, which has almost no correlated noise, are loosely pinned and were still spreading. Orbits are circular and transit times strictly periodic.

![Joint fit](output/joint_fit.png)

## Injection and recovery on this star
Fake planets with the candidate's fitted shape (radius ratio 0.0130, impact parameter 0.29, the star's density) were added to the star's own light curves at random periods of 4 to 8 days and random phases, with the candidate masked, and searched exactly as the survey searched this star: the same detrending and box search, planets b and c masked at their catalogued times, the same detection thresholds. A fake planet counts as recovered when a detection has its period and transit times, and the signal the search returns first is kept for every fake planet, so a miss says what was found instead ([injection_recovery.py](injection_recovery.py), results in [output/injection_recovery.json](output/injection_recovery.json), one row per fake planet in [output/injection_recovery.csv](output/injection_recovery.csv)). The same 500 planets of the candidate's size, and 150 at each other size, were tried on the three sectors the survey had and on all five.

| Fake planets recovered | Sectors 3, 30, 97 (as searched) | All five sectors |
|---|---:|---:|
| Candidate's size, 1.34 Earth radii, 4 to 8 days | 10.6% (8.2 to 13.6), 53 of 500 | 7.2% (5.3 to 9.8), 36 of 500 |
| The same, 4 to 5 days | 24.4% (30 of 123) | 20.3% (25 of 123) |
| The same, 5 to 6 days | 10.7% (16 of 149) | 3.4% (5 of 149) |
| The same, 6 to 7 days | 3.8% (4 of 105) | 3.8% (4 of 105) |
| The same, 7 to 8 days | 2.4% (3 of 123) | 1.6% (2 of 123) |
| 1.0 Earth radii | 0% (0 of 150) | 0% (0 of 150) |
| 1.15 Earth radii | 1.3% (2 of 150) | 0% (0 of 150) |
| 1.5 Earth radii | 34.7% (52 of 150) | 40.7% (61 of 150) |
| 1.75 Earth radii | 90.7% (136 of 150) | 93.3% (140 of 150) |
| 2.0 Earth radii | 99.3% (149 of 150) | 100% (150 of 150) |

Ranges are 95% intervals. ![Recovery by size and period, and the depth of recovered fake planets](output/injection_recovery.png)

- **The search is not reliable at this size on this star.** It finds about 1 in 10 planets like the candidate and more than 9 in 10 from 1.75 Earth radii up.
- **They are lost in the periodogram, not at the thresholds.** Measured at their true times with whichever of the search's box lengths suits them best, 396 of the 500 (466 on five sectors) pass the detection thresholds. For 342 (429) of those the search returned something else first and stopped there. In 251 (386) of them it was the signal the search returns on this star with nothing injected and the candidate masked, at 8.60 days (11.13 days on five sectors), which has a signal-to-noise of 5.7 (5.8) and fails the thresholds, counted when more than half of the transits are shared; in 22 (19) it was the fake planet's own period or twice it with other transit times, and in the rest another period. The periodogram adds the stretches of data in quadrature, each at its own best phase, so a peak with no planet behind it grows with every stretch: five sectors recover no more than three.
- **The candidate's strength is ordinary for its fitted size.** Measured at its true times, a fake planet of its size reaches a signal-to-noise of 8.9 on the three sectors (6.8 to 11.0 for 68% of them); the candidate reached 9.5 in the search. Of the fake planets that reach 9 to 10, 12% are recovered, and of those above 10, 25%.
- **Its own detection is stable on three sectors and not on five.** With nothing injected, moving the masks of planets b and c in time by 5 minutes (rms) still returns the candidate in 48 of 48 searches of the three sectors (47 of 48 at 20 minutes), but in 33 of 48 searches of all five (19 of 48 at 20 minutes); the others return a noise peak near 11 to 13 days that fails the thresholds.

What the detrending does to a dip this shallow, measured on each fake planet against the same light curve without it, so that the star's noise cancels:

| Step | Share of the dip kept |
|---|---:|
| The search's detrending (1-day window, transits not masked) | 69% (66 to 72) |
| The vetting's detrending and this write-up's fit (transits masked) | 100% |
| Depth the search reports for the fake planets it recovers, over the depth injected | 128% (116 to 146) on three sectors, 122% (113 to 141) on five |

So the detrending does not shrink or inflate the depths reported here, but selection does: at this size the search finds only the planets that noise happened to deepen. If the candidate is real, the 196 ppm of the fit, three of whose five sectors are the ones it was found in, is more likely too deep than too shallow; the two sectors that played no part in finding it give 85 and 219 ppm.

None of this says whether the dip is real. A low recovery rate is about the planets the search misses; that noise peaks on this star outrank most planets of this size is the same weakness as in the significance section above. The fake planets were added to the SPOC light curves, so the SPOC pipeline's own corrections are not part of the test (the simple-aperture depth in the table of tests covers those), and the model that ranks detections afterwards was not run on them.

## False-positive probability (TRICERATOPS)
TRICERATOPS ([Giacalone et al. 2021](https://arxiv.org/abs/2002.00691)) takes the dip as real and asks what made it: a planet on HIP 8152, a planet on another star in the aperture, or eclipsing stars on the target, a companion, the background or a neighbour. `validation.py` gives it the folded light curve of all five sectors (100 bins within 0.3 days of mid-transit), the five SPOC apertures, the star above and the 28 catalogued stars within 10 pixels. Each row is the mean and scatter of 20 runs of a million draws.

| Input | False-positive probability | From a neighbouring star | Planet on HIP 8152 | Planet on another star | Eclipsing stars |
|---|---:|---:|---:|---:|---:|
| TESS light curve alone | 2.8 +- 0.2% | 0 | 97.2% | 2.8% | 0.003% |
| With the Gemini 832 nm and Palomar Br-gamma imaging limits | 0.07 +- 0.01% | 0 | 99.93% | 0.07% | 0.0003% |

- **What is left** is a planet on an unseen bound companion of HIP 8152, which the imaging then all but removes. No catalogued neighbour has enough light in the aperture to make a 196 ppm dip, so the neighbour probability is exactly zero.
- **Not validated.** The authors call a signal validated below 1.5%, with under 0.1% from neighbours, and the second row is under that line. It does not apply here, for two reasons:
  1. The calculation does not test whether the dip is real, which is this signal's weak point (previous section). As a control, the same calculation on the flat light curve half a period from the dip still prefers a planet on HIP 8152: 62% (73% with the imaging), a false-positive probability of 38% (27%).
  2. The authors find the tool performs best above a signal-to-noise of 15 and that below it false positives often get low probabilities. This signal is at about 8 to 10.
- **How much it moves** (3 runs each, light curve alone unless said): 50 bins 3.6%, 200 bins 2.7%; Gemini limit alone 0.07%, Palomar limit alone 0.9%.
- **Choices.** The unseen background stars are drawn from Gaia DR3, the default of TRICERATOPS 1.1.0; its other source, the TRILEGAL server, could not be reached. The boost usually given to candidates in systems with known planets is not applied. The 832 nm limit is used as if in the TESS band and the Br-gamma limit as K.

## Two planets against three in the velocities (RadVel)
`rv_model_comparison.py` fits the same 94 HIRES and 26 ESPRESSO velocities with RadVel 1.6.7 ([Fulton et al. 2018](https://arxiv.org/abs/1801.01947)), once with planets b and c and once with the candidate added at the period and transit time of the TESS fit above, so the third planet costs one free parameter, its amplitude K. Orbits are circular, the ephemerides of b and c are fixed, and each instrument has its own zero point and jitter. Negative changes favour three planets.

| Model | Candidate K (m/s) | BIC change | AIC change | Scatter of residuals, two to three planets (m/s) |
|---|---:|---:|---:|---:|
| Circular orbits (main fit) | 0.65 | +0.65 | -2.13 | 3.09 to 3.04 |
| With a linear trend | 0.68 | +0.35 | -2.43 | 3.07 to 3.02 |
| b and c eccentric | 0.72 | -0.09 | -2.88 | 3.05 to 2.98 |
| HIRES alone | 0.99 | +0.71 | -1.84 | 3.40 to 3.34 |
| ESPRESSO alone | 0.43 | +2.17 | +0.91 | 1.51 to 1.48 |

- **Neither model is preferred.** The main fit gives BIC 620.0 for two planets and 620.7 for three, AIC 603.3 and 601.1 (small-sample AIC change -1.88). Differences under 2 are usually read as no preference, and the two criteria point opposite ways. The residuals improve by 0.05 m/s out of 3.09.
- **Amplitude.** K = 0.68 +- 0.35 m/s from RadVel's MCMC (210,000 samples, chains well mixed); 97.7% of the posterior is above zero, which is the 2.0 sigma hint already in the table above and not a detection. The same fit gives b 8.0 +- 1.1 and c 9.2 +- 1.4 Earth masses.
- **Mass limit.** Requiring K >= 0, K < 1.25 m/s and the mass is under 3.3 Earth masses at 95% (1.65 m/s and 4.4 at 99.7%), with the stellar mass uncertainty included. A 1.34 Earth-radius planet of Earth's composition is about 3 Earth masses (K = 1.13 m/s), so a rocky planet is allowed. So is no planet: the limit is what the noise permits, not a measured mass.
- **How often chance does as well.** The same test at 1,000 other periods between 4 and 8 days with random transit times gives a BIC change as good as the candidate's, with a positive K, 2.5% of the time.
- **What a real planet would give.** With a signal of K = 1.13 m/s (a 3 Earth-mass planet at the candidate's period) added to the data at those 1,000 trial periods and phases, BIC prefers three planets 88% of the time (median change -6.1, by more than 10 in 32%) and comes out as weak as the candidate's or weaker in 9%. The velocities are therefore somewhat weaker than a 3 Earth-mass planet would usually give, and consistent with one or with none.
- **Free transit time.** Letting the velocities choose the candidate's phase puts it 0.05 cycles (0.28 days) before the transit time with K = 0.61 m/s, and costs two parameters: BIC change +5.1 against two planets.
- **Not done.** No model of stellar activity (the public tables have velocities only, no activity indicators, and HIRES jitter is 3.0 m/s), and no fit of the periods and transit times of b and c within their errors.

![Velocities folded on the candidate, and the BIC change against controls](output/rv_model_comparison.png)

See [the joint RV search, mass limit and resonance results](rv_and_resonance.md) for paper figures, false-alarm levels and a check of nearby orbital period ratios.

## Orbital stability and transit timing (REBOUND)
`dynamics.py` puts the star, planets b and c and the candidate into the N-body code REBOUND ([Rein & Liu 2012](https://arxiv.org/abs/1110.4876)), each on its measured period and placed to transit at its measured time. Planets b and c have the masses of Hobson et al. 2026 (7.39 +- 0.92 and 9.00 +- 1.20 Earth masses). The candidate has no measured mass and is given 3 Earth masses, about that of a rocky planet of its radius. Neighbouring orbits are 17.8 and 15.1 mutual Hill radii apart.

**Stability.** Runs use the WHFast integrator with a step of 1/40 of the candidate's period (3.5 hours) and end when two planets pass within one mutual Hill radius or one goes beyond 1 AU.

| Run | Length | Outcome |
|---|---|---|
| Measured periods and masses, circular orbits | 1 million years (63 million orbits of the candidate) | All three planets stay. No eccentricity passes 0.001 and each period stays within 0.02% |
| 40 systems drawn within the errors: star, b and c masses from their measurements, candidate 2 to 4 Earth masses, eccentricities of typically 0.05, orbits twisted about 2 degrees from each other | 100,000 years each | All 40 keep three planets, and 39 keep each period within 0.13%. In one (b at eccentricity 0.19, star 0.83 solar masses) the candidate's period wanders by 4% and its eccentricity reaches 0.37: chaotic, and not to be counted on for longer |

How eccentric the orbits can be, at the measured masses, six orientations of the ellipses each, 100,000 years. Hobson et al. 2026 list circular orbits for b and c; Polanski et al. 2024 fit 0.20 +- 0.10 for c.

| Candidate's eccentricity | Runs that keep all three planets, c circular | The same, c at 0.2 |
|---|---:|---:|
| 0 to 0.05 | 6 of 6 | 6 of 6 |
| 0.10 | 6 | 5 |
| 0.15 | 6 | 6 |
| 0.20 | 6 | 5 |
| 0.25 | 6 | 0 |
| 0.30 | 6 (in one the periods wander by 2%) | 0 |
| 0.35 | 2 (both wander) | 0 |
| 0.40 | 0 | 0 |

- **Where else a planet could sit.** On a circular orbit a 3 Earth-mass planet is as stable at every period from 3.0 to 8.2 days as at 5.84 (3,000-year runs every 0.1 day; the chaos indicator MEGNO stays within 0.5 of 2, its value for regular motion). It is 2.8 at 8.3 days, and from 8.5 days, close to planet b, the motion is chaotic. Stability does not single out 5.84 days.
- **Chaos indicator of the long run.** MEGNO does not settle the question at these lengths. It follows a small displacement of the system, whose direction is arbitrary. With one displacement it is 2.00 at 40,000 years for steps of 1/40 and 1/87 of the candidate's period, and 2.10 and 2.03 at 100,000 years, so the step matters little. With another displacement and the same step it is 1.77 at 100,000 years, and the million-year run ends at 8.5. A value that moves by tenths with an arbitrary choice cannot tell slow chaos from numerical error. What the run does show is that no orbit changed in a million years.
- **The period ratios** are 1.841 (b to the candidate) and 1.824 (c to b), 8% short of 2:1. The nearest simple ratio is 11:6 = 1.833, too high an order to pull hard.

**Predicted timing shifts.** Transit times from 2018 to 2026 (IAS15 integrator), with the starting periods adjusted so the simulated transits keep the measured periods. A shift is the departure from the best constant period, in minutes, peak to peak.

| Planet | Measured masses, circular orbits | 200 drawn systems: median | 95% are below | Largest |
|---|---:|---:|---:|---:|
| Candidate | 1.9 | 3.5 | 18 | 91 |
| b | 4.2 | 8.3 | 42 | 88 |
| c | 2.3 | 6.7 | 46 | 76 |

One transit of the candidate has a signal-to-noise of about 2, so no single transit can be timed, and the fitted transit time is itself uncertain by 11 minutes. The shifts can only be looked for in the fold.

**Does allowing shifts sharpen the dip?** `timing_fold.py` measures a box dip of the fitted 3.09-hour duration on the 22 transits in the detrended data, with each transit moved by a timing model.

| Timing of the transits | Depth | Chi-squared gained over a constant period |
|---|---:|---:|
| Constant period | 197 ppm | (75.3 over no dip) |
| Shifts predicted for the measured masses and circular orbits (1.8 minutes across the observed transits) | | +1.1 |
| Shifts predicted for each of the 200 drawn systems | | -10.0 to +3.8, median +0.3 |
| Best of 3,360 sinusoidal shifts (5 to 60 minutes, cycles of 20 to 3,000 days), each with the period and transit time refitted | 205 ppm | +5.4 (30 minutes, 178-day cycle) |
| The same search on 200 strictly periodic dips of the same depth injected at other phases | | median +6.0, 95% below +10.6 |

- **No timing shift is seen, and none sharpens the dip.** The best free shift gains no more than a search this free gains from noise on a strictly periodic dip: 58% of the controls gain as much or more. Every shift is tried on 841 constant periods (the transit time and the period each moved by up to 70 minutes) and scored against the best of those alone, so a shift counts only for what a constant period cannot take up. Refitting the real dip's constant period alone does not move it.
- **What the data could have shown.** Large shifts only. The same search picks out an injected sinusoidal shift (a gain above 95% of the periodic controls) in 13% of trials at 10 minutes, 37% at 20, 47% at 30, 71% at 45 and 83% at 60. The few minutes predicted are far below that. Part of the loss is the search's own: its 40 cycle lengths are too far apart to keep a cycle shorter than about 100 days in step across the years between sectors, and it can then gain less than the injected shift itself would.

**What this says.** A rocky third planet at 5.84 days is dynamically allowed if its eccentricity is below about 0.3 (0.2 if c is as eccentric as 0.2). That is permission, not evidence: a planet would be as stable anywhere from 3.0 to 8.2 days. The timing check is uninformative: the expected shifts are too small to see or to sharpen the fold, and these data would miss much larger ones. Neither result changes the standing of the signal as an unconfirmed candidate. The candidate's mass and every eccentricity are assumptions, the runs leave out general relativity and tides, and the longest is short beside the age of the star.

## Other data on the star (looked for on 22 November 2026)
There is no other public data in which the dip can be tested. `other_data.py` repeats the search; `output/other_data.json` holds what it found.

| Where | What is there | Use for this signal |
|---|---|---|
| TESS, data at MAST | Sectors 3, 30, 97, 107 and 108 only. The 20-second and full-frame light curves of those sectors are the same photons | None new |
| TESS, published pointings (tess-point 0.9.5, to sector 134) | The star is in no sector after 108, which ended on 4 October 2026 | No new TESS data is scheduled |
| Other missions at MAST | No Kepler, K2, Hubble or JWST observation; only GALEX, Pan-STARRS and SDSS images | None |
| ExoFOP ground-based light curves | One: PEST 0.3 m, 2 October 2019, taken to check neighbours for planet b and marked "Do not use target LC" | None: cannot reach 200 ppm |
| ESO archive | The 26 ESPRESSO spectra already used, and 2 UVES spectra from 2025 | UVES is not precise enough for a 1 m/s signal |
| CHEOPS archive | **Not checked**: the archive in Geneva did not answer from the machine used, and the mirror in Italy was down for maintenance. Akana Murphy et al. 2023 and Hobson et al. 2026 use only TESS photometry of this star | Unknown |

## What would settle it
1. Precise photometry of predicted transits from another telescope. CHEOPS is the realistic one: its design requirement (20 ppm in 6 hours on a V = 9 star) suggests one visit would see a 200 ppm, 3-hour dip on this V = 10.1 star at several sigma, and the star lies 27 degrees from the ecliptic, inside the part of the sky CHEOPS reaches. This is an estimate from the mission's published figures, not from its exposure-time calculator. The star is far enough from the Sun for CHEOPS from 9 August to 11 December each year, so the first possible data is August 2027.
2. A velocity fit that includes the third period and models stellar activity, by the teams holding the HIRES and ESPRESSO spectra, or about 30 more ESPRESSO-quality velocities. The public velocities alone do not decide between two and three planets (section above).
3. More TESS sectors of this star, each adding about 4 transits; none is in the published pointings.

## Not done
The limb darkening is approximate. The pixel-level test uses raw pixel fluxes without a pointing model. One 2022 conference abstract on this star was not read.

## Rerunning the tests
Run from this folder, with the repository's environment plus `pip install -r requirements.txt`. The downloads need network access and about 300 MB.

| Step | Command | Output |
|---|---|---|
| Get the five light curves and pixel files | `python download_light_curves.py`, `python download_pixels.py`, `python prepare.py` | `toi266.npz` |
| Per-transit, per-sector, odd/even, secondary tests | `python transit_tests.py` | `output/transit_tests.txt`, `detrended.npz` |
| Background and centroid tests | `python background_test.py`, `python centroid_test.py` | printed, `output/centroid_test.txt` |
| Transit model fit | `python transit_fit.py` | `output/fit.json` |
| Difference imaging | `python difference_image.py` | `output/diffimg.json` |
| Joint fit of b, c and the signal with a noise model | `python joint_fit.py best`, `python joint_fit.py sample` (about 90 minutes on 8 cores), `python joint_fit.py figure`; `best` again with `--kernel sho --output output/joint_fit_sho.json` and `--kernel matern --output output/joint_fit_matern.json` | `output/joint_fit.json`, `output/joint_fit.png`, `output/joint_fit_sho.json`, `output/joint_fit_matern.json` |
| Rival peaks, raw and calibrated | `python blind_periodogram.py`, `python rival_peaks.py`, `python rival_peaks_calibrated.py` | `output/null.json`, `output/rival_peaks_calibrated.txt` |
| Radial velocities | `python radial_velocity.py` | printed |
| Two planets against three (RadVel) | `python rv_model_comparison.py` (about 5 minutes) | `output/rv_model_comparison.json`, `output/rv_model_comparison.png` |
| Injection and recovery | `python injection_recovery.py` (about an hour on 8 cores; `--reuse` rebuilds the summary and figure from the saved trials) | `output/injection_recovery.csv`, `.json`, `.png` |
| False-positive probability | `python validation.py`, and again with `--contrast imaging/gemini_832nm.csv imaging/palomar_brgamma.csv --filters TESS K --output output/validation_imaging.json` | `output/validation.json`, `output/validation_imaging.json` |
| Orbital stability and predicted timing shifts | `python dynamics.py` (about 100 minutes on 8 cores; `python dynamics.py timing` alone takes 2) | `output/dynamics.json` |
| Timing shifts in the fold | `python timing_fold.py` (about 25 minutes) | `output/timing_fold.json` |
| Other data on the star | `python other_data.py` (needs `lightkurve` and `tess-point`) | `output/other_data.json` |
| Follow-up windows (CHEOPS, Paranal) and velocities needed | `python follow_up_windows.py` (needs `astropy`) | `output/follow_up_windows.json` |
| Figure | `python figure.py` | `output/toi266_vetting.png` |

`rv/hires_polanski2024.csv` selects the HIP 8152 times, velocities and uncertainties from the data table in Alex S. Polanski et al. (2024), *The TESS-Keck Survey. XX. 15 New TESS Planets and a Uniform RV Analysis of All Survey Targets*, ApJS 272, 32 ([DOI: 10.3847/1538-4365/ad4484](https://doi.org/10.3847/1538-4365/ad4484), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). `rv/espresso_dace.csv` is the public ESPRESSO series for TOI-266 from [DACE](https://dace.unige.ch/). The scripts write text output to the screen; the files in `output/` are the runs behind the numbers above.

`dynamics.py` needs `rebound` (5.2.3 here, in `requirements.txt`). Its steps are `timing`, `nominal`, `step`, `draws`, `eccentricity` and `periods`; name some to run only those, and `--years`, `--nominal-years`, `--draws` and `--orientations` shorten them. The random draws are seeded, so a rerun repeats the same systems. `timing_fold.py` needs `detrended.npz` and `output/fit.json`.

`validation.py` was run in an environment of its own with `triceratops==1.1.0`. On Windows with Python 3.13 its `celerite` requirement does not build; `pip install --no-deps triceratops==1.1.0 pytransit==2.2`, then `pip install mechanicalsoup seaborn numba pyrr arviz corner beautifulsoup4 xarray tables semantic-version lightkurve "setuptools<81"` works, and the calculation runs without `celerite`. `setuptools<81` is needed because `pytransit` imports `pkg_resources`, which setuptools 81 removed. It needs the downloaded pixel files, `detrended.npz` and network access (MAST and Gaia). The other `output/validation_*.json` files are the control (`--phase 0.5`, with and without the imaging), `--bins 50`, `--bins 200` and each imaging limit alone, all with `--runs 3`.

To repeat the imaging check, follow the [ExoFOP data-use policy](https://exofop.ipac.caltech.edu/tess/pcp.php) and obtain the two sensitivity curves from the [TOI-266 page](https://exofop.ipac.caltech.edu/tess/target.php?id=164767175). Create an `imaging/` folder here and save each as a two-column CSV (separation in arcseconds, contrast in magnitudes, no header):

- `imaging/gemini_832nm.csv`: the fitted Gemini 'Alopeke 832 nm curve (ExoFOP file 79275), dropping rows of zero contrast.
- `imaging/palomar_brgamma.csv`: the Palomar PHARO Br-gamma curve (ExoFOP file 6142). To make the limit rise with separation, use the smallest limit measured at or beyond each separation; where limits are equal, keep the widest separation.

The light-curve-only run does not need either file.

The RV analyses need `radvel==1.6.7`. On Windows with Python 3.13 a plain install fails on its `ultranest` requirement, which these scripts do not use; `pip install --no-deps radvel==1.6.7`, then `pip install emcee corner h5py dill multiprocess nbsphinx==0.9.3 jupyter_client ipykernel jinja2 ipython tables cython windows-curses` works. The model comparison is seeded (`--seed 266`), with 1,000 control and 1,000 injected ephemerides (`--trials`).

![Vetting figure](output/toi266_vetting.png)

## System export and orbit simulator

Run `python analysis/toi266/export_system.py` from the repository root to
regenerate the checked-in `system.json`; pass `--output PATH` to write
elsewhere. Version 1 uses BJD_TDB (TESS BTJD + 2457000), days for periods,
hours for durations, and explicit units, provenance and status for each
measurement. Uncertainty bounds are magnitudes below and above the central
value; `null` means not supplied, not zero.

The stellar properties and the ephemerides of b and c are from
[Akana Murphy et al. (2023)](https://ui.adsabs.harvard.edu/abs/2023AJ....166..153A)
as tabulated in the NASA Exoplanet Archive (the same published ephemerides
used in `common.py`). ICRS coordinates are from the sector 3 SPOC light-curve
FITS, and the distance is from the Archive's Planetary Systems table. The
candidate uses the density-prior fit in `output/fit.json` (16th/50th/84th
percentiles). It has no assigned TOI suffix and remains unconfirmed.

To include cadences, install the root Python requirements, then download the
SPOC files with `python download_light_curves.py` from this directory. From
the repository root, run:

```text
python analysis/toi266/export_system.py --light-curve hip8152-cadences.csv
dotnet run --project sim/ExoSystem.Console -- check --lightcurve hip8152-cadences.csv
```

Use `--fits-dir PATH` if the five light-curve FITS are stored elsewhere. The
CSV has `time,flux,flux_err,sector`: BJD_TDB days and quality-zero PDCSAP flux
and errors divided by the sector median flux. `check` compares
inverse-variance-weighted flux inside each predicted transit window against
nearby baseline cadences, by sector. It does not detrend, mask other planets,
or establish significance. Keep the downloaded FITS and CSV out of git.

`sim/ExoSystem.Core` is a .NET 8 class library: load the dataset with
`SystemDefinition.Load(path)`, then create an `Orbit(system.Star, planet)`
for each planet. `PositionAt(bjdTdb)` returns star-centered AU with +Z
toward the observer. `Transits(fromBjdTdb, toBjdTdb)` returns inclusive
linear ephemeris predictions, with no transit-timing variations or
uncertainty propagation. The console uses the bundled JSON by default; any
command accepts `--system PATH` to use another version-1 file.

The model uses independent Kepler orbits, neglects planet masses, and
computes inclinations from the impact parameters and fitted `a/R*` (or the
stellar radius and Keplerian semimajor axis when `a/R*` is absent). The
checked-in orbits are circular with assumed common nodes, not a measured
3D orientation. Optional eccentricity and orientation values can be
supplied; the eccentric epoch phase uses the near-edge-on inferior
conjunction approximation. These are modeled positions, not direct images
or measured planet locations.

# Machine-learning vetting of real TESS signals

A transit search returns many periodic dips that are not planets: eclipsing
binaries, blended background stars and instrument artefacts. `vet.py` trains a
classifier to tell them apart, using TESS Objects of Interest (TOIs) that the
TESS follow-up working group has already ruled on, then scores the TOIs that are
still unresolved.

```text
python vet.py train
python vet.py download
```

`train` works offline from the committed `data/toi_features.csv` and
`data/toi_views.npz` and takes about 30 seconds; it rewrites the `vetting_*` and
`candidate_scores.csv` files in `results/`. `download` rebuilds those two data
files from scratch: it fetches the current ExoFOP TOI table and up to four
sectors of two-minute SPOC light curves per star from MAST (7,744 stars, about
2 GB in `data/cache`, roughly 15 minutes of download plus 2 minutes of feature
extraction on the reference machine). `--cache FOLDER` puts the light curves
elsewhere; a repeat run reuses it and fetches only stars with newly listed sectors.
The catalogue changes daily, so a fresh download will not reproduce
the numbers below exactly; the committed data were downloaded on 2026-11-19.
Reference versions: scikit-learn 1.9.1, SciPy 1.18.1 (Windows, Python 3.13.12).

**Data.** Labels come from the TFOPWG disposition: confirmed and known planets
(CP, KP) are positives, false positives and false alarms (FP, FA) are negatives;
planet candidates (PC, APC) stay unlabelled. 4,501 TOIs on 4,209 stars had
two-minute data: 2,074 labelled (1,311 planets, 763 false positives) and
2,427 unresolved. Only samples with quality flag 0 are used.

**Features.** Each light curve is detrended per continuous segment with every
catalogued transit on that star masked, then folded at the catalogued period.
30 numbers describe the signal: depth, SNR, in-transit shape, consistency between
individual transits, odd/even depth difference, secondary eclipse, the deepest
other dip in the fold, red noise, out-of-transit harmonics, in-transit centroid
shift, plus catalogued star properties and two quantities derived from them
(implied planet radius, and duration relative to a central transit of a circular
orbit).

**Evaluation.** Five-fold cross-validation, stratified by label and grouped by
star, so no star contributes signals to both training and test folds. Seed 42.

| Model | ROC AUC | Average precision | Planets kept | False positives kept |
|---|---:|---:|---:|---:|
| SNR only (the detector's score) | 0.583 | 0.703 | 96.9% | 93.1% |
| Logistic regression, all features | 0.883 | 0.910 | 89.6% | 28.6% |
| Gradient boosting, light curve only | 0.904 | 0.934 | 90.3% | 27.9% |
| **Gradient boosting, all features** | **0.951** | **0.968** | **92.9%** | **18.9%** |
| Gradient boosting + folded views | 0.941 | 0.961 | 92.3% | 20.8% |

"Kept" means scored at or above 0.5. Per-fold AUC of the best model ranged from
0.937 to 0.961. SNR alone barely separates the classes because every TOI already
passed a detection threshold. Adding the 323-bin folded views did not help at
this sample size.

**Unresolved candidates.** `results/candidate_scores.csv` ranks the 2,427
unresolved TOIs by `planet_probability`; `light_curve_probability` is the score
of the model that ignores star properties. 1,018 score at least 0.9 on the full
model, and 622 of those also score at least 0.9 without star properties. As a
check the model was never trained on, candidates the working group marks
ambiguous (APC, 286) average 0.30 against 0.66 for ordinary candidates (PC, 2,139).

**Limits.** These are rankings of signals NASA has already catalogued, not new
detections, and a high score is not a confirmation: that needs follow-up
observations. Labelled TOIs are the ones that were easiest to resolve, so
accuracy on the unresolved ones is probably lower than the held-out figures.
Star properties carry some follow-up selection effects (which stars were
observed first) as well as physics; the light-curve-only model is the
conservative comparison. The model uses the catalogued period, epoch and
duration; the [blind search](search.md) is the part that looks for uncatalogued signals.

![Held-out ROC curves](../results/vetting_roc.png)
![Feature importance](../results/vetting_importance.png)
![Score distributions](../results/vetting_scores.png)

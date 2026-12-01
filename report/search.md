# Blind search for uncatalogued signals

The [vetter](vetting.md) scores signals NASA has already listed. The search looks for
periodic dips with no period, epoch or duration given, then keeps the ones that
no catalogue holds. Everything it returns is a candidate signal; none is a
confirmed planet.

```text
python vet.py rank
python vet.py search
python vet.py check
```

`rank` works offline from the committed `data/search_signals.csv.gz` and
`data/network_scores.csv.gz` and takes about 14 minutes; it rewrites the
`search_*` files in `results/`. `python vet.py network` rebuilds the second
file, the neural network's score of every signal (see below), and `rank`
refuses scores made from another signals file. `search`
rebuilds the signals file and needs `python vet.py download` first: it downloads the
two-minute light curves of every star without a TOI in `--sectors` (default 100
to 108: 61,876 stars, 19 GB more in the cache), five published catalogues, and
searches every star seven ways (see below; about 12 hours on the 8-core
reference machine). Each pass is saved in the cache as it finishes, and
`python vet.py search --resume` continues an interrupted run on the same light
curves. Several machines can
share the work: on machine K of N, `python vet.py search --share K N` downloads
and searches every N-th star and leaves `data/shares/share_K_of_N.csv.gz`; with
all N files in `data/shares/`, `python vet.py search --combine` builds the same
signals table as one machine would. The shares must not run `download`, which
would replace the committed TOI catalogue they all mask with (the committed
table was made this way on four machines, about five hours each with the
download). `check` downloads
the sectors the search did not use for each candidate and tests the signal
there, then does the same for 40 detections the search rejected, as a control
(7 minutes). `rank` also draws a diagnostic page per candidate in
`results/candidates/` when the light curves are in the cache.

**Method.** Each light curve is detrended with a one-day window and binned to
10 minutes. A box search (astropy BLS, periods 0.5 to 15 days, six durations
from 1 to 6.7 hours) runs on each stretch of data separately, a stretch being
sectors that follow one another with no gap longer than 5 days; the
signal-to-noise ratios of the stretches are added in quadrature, so sectors
years apart need no finer period grid, and the best period is then refined on
all sectors together. Folding consecutive sectors together matters: it finds
37.4% of the 57,684 fake planets described below and 87.0% of the catalogued
signals, against 33.4% and 84.5% when every sector is searched on its own.
A detection needs SNR of at least 7, three transits, and no single transit
carrying more than half of the dip; an isolated deep event is masked as a glitch
and the star searched again. Each detection is masked and the search repeated,
up to three signals per star.

**Which stars are searched.** Of the 61,876 stars without a TOI, 132 have no
usable light curve and 16,672 are targets too faint for TESS: their flux
scatters from one two-minute point to the next by more than 20% of the star's
brightness in at least one sector (98% of the targets fainter than TESS
magnitude 17 are like this). No transit could be seen in such a light curve, so
they are left out, as are 5 of the 4,209 TOI host stars
(`results/search_stars.csv`). That leaves 45,072 other stars and 4,204 hosts.
An earlier version of this search, on sectors 106 to 108 only, counted 25,250
other stars; 8,064 of them were noise-only targets of this kind.

**Does it find known signals?** Run on the TOI host stars with nothing
masked, it finds 87.0% of the 3,770 catalogued signals with periods in range,
matching the period or a harmonic (2, 1/2, 3, 1/3) within 1%:

| Catalogued SNR | <7 | 7-10 | 10-15 | 15-25 | 25-50 | >50 |
|---|---:|---:|---:|---:|---:|---:|
| Signals | 216 | 256 | 523 | 746 | 837 | 1,192 |
| Found | 20% | 63% | 85% | 92% | 94% | 97% |

**Follow-up tests on every detection.** The tests first run by hand on the
TOI-266 signal (below) now run on each detection (`src/signal_tests.py`): the
share of individual transits that are dips, the signal's strength against the
same measurement at other phases of the same period, how many sectors show
the dip and how well their depths agree, and whether the star's image shifts
during transit, sector by sector.

**Fake planets.** A transit of a planet with a random period, size and impact
parameter is added to the real light curve of every star, three different ones
for each host star (`src/inject.py`), and the star is searched again. A fake
planet counts as found when a detection has its period (or a harmonic) and its
transit times. The answer is known, so this measures what the search can find and gives the model
below 21,586 signals known to be real, many of them weak:

| Injected SNR | 5-6 | 6-7 | 7-8 | 8-10 | 10-12 | 12-15 | 15-20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Other stars: fake planets | 5,927 | 4,996 | 4,491 | 7,212 | 6,010 | 7,307 | 9,129 |
| Found by the search | 5% | 10% | 19% | 32% | 42% | 51% | 57% |
| Found and kept by the model | 1% | 4% | 9% | 20% | 32% | 43% | 51% |
| Host stars: fake planets | 1,624 | 1,382 | 1,231 | 2,016 | 1,684 | 2,053 | 2,622 |
| Found by the search | 4% | 9% | 22% | 42% | 64% | 77% | 86% |
| Found and kept by the model | 1% | 3% | 10% | 27% | 51% | 68% | 82% |

The search still misses more than four in ten of the fake planets on the other
stars at SNR 15 to 20. Those stars have fewer sectors than the hosts and many
are strongly variable. Three other changes were measured on a 2,049-star sample
and not adopted, because each let in more inverted-curve detections than it
gained fake planets once the model had cut both: following the three strongest
peaks instead of one, an SNR threshold of 6, and a transit-shaped search
(Transit Least Squares, on 301 stars). Five other ways of removing the star's
variability made no real difference.

**Real signal or false alarm?** The SNR threshold alone is not enough: with the
known signals masked, 2,306 detections remain on the host stars, and the same
search on *inverted* light curves, where a real transit cannot appear, gives
2,467. A second classifier is therefore trained to separate real signals (the
3,725 blind detections that match a catalogued TOI and the 21,586 fake planets
the search found, each group given the same total weight) from the 44,747
detections on inverted light curves. Its inputs are the light-curve features,
three search statistics, the follow-up tests and the score a neural network
gives the folded light curve (next section). The classifier is three boosting
libraries blended, the best of those compared below. Every model is cut where
it lets through 0.1% of the inverted detections, held out by star:

| Model | ROC AUC | Catalogued signals kept | Fake planets kept | Fake planets below SNR 10 kept |
|---|---:|---:|---:|---:|
| Tests, fake planets and the network's score (used) | 0.992 | 87.2% | 81.5% | 61.6% |
| Tests and fake planets, no network score | 0.991 | 82.5% | 76.6% | 54.5% |
| Fake planets, no tests or network score | 0.991 | 81.4% | 74.9% | 52.4% |
| None of the three | 0.977 | 85.6% | 57.5% | 27.6% |
| Fake planets only, no catalogued signals or network score | 0.985 | 33.5% | 79.1% | 59.6% |

Training on fake planets is what helps most: at the same false-alarm rate the
model keeps nearly twice as many weak fake planets and loses four points on the
catalogued signals. The follow-up tests add 1 point on catalogued signals and
2 on weak fake planets, and the network's score 5 and 7 more.

With scikit-learn's gradient boosting and no network score, the model of the
time, these shares were lower than when every sector was searched on its own
(80.8% and 73.1% against 84.5% and 77.5%), because the search now hands the
model more signals, most of them weak. In numbers, search and model together kept 15,782
of the 57,684 fake planets (27.4%) against 14,918 (25.9%) before, and 3,009
catalogued signals against 2,988: a gain of 6% in fake planets and none in
catalogued signals at this cut.

**Neural networks on the same signals.** `python vet.py neural` first trains
a second model on its own, not on top of the first: a small convolutional network
that sees only the folded flux of each signal (the 201-bin global view, the
61-bin view of the dip and the 61-bin view half a period later), with none of
the features, search statistics or follow-up tests gradient boosting gets and
none of its scores. A second network, in the style of ExoMiner, reads four more
61-bin views of the dip (the odd transits, the even transits, and where the
star's light sat on the detector along its columns and rows) and five numbers
(period, duration, depth, transits and sectors). The command then gives gradient
boosting the score of either network as one more input. All five models are
trained on the same 70,058 signals with the same weights, scored on the same
five sets of held-out stars, and cut where each lets through 0.1% of the
inverted detections (45 of 44,747):

| Model | ROC AUC | Catalogued signals kept | Fake planets kept | Fake planets below SNR 10 kept |
|---|---:|---:|---:|---:|
| Gradient boosting | 0.989 | 80.8% (3,009) | 73.1% (15,782) | 47.7% |
| Neural network | 0.973 | 66.0% (2,460) | 33.1% (7,142) | 4.6% |
| Network with diagnostic views | 0.983 | 74.9% (2,789) | 54.9% (11,848) | 22.0% |
| Gradient boosting with the network score | 0.990 | 86.1% (3,207) | 78.6% (16,960) | 55.4% |
| Gradient boosting with the diagnostic network score | 0.990 | 85.6% (3,188) | 77.1% (16,647) | 52.1% |

Gradient boosting is better than either network on every measure, and most on
the weak signals the search is after. As a second vote the first network adds
little: of the 716 catalogued signals gradient boosting drops, the network
keeps 183, and of the 5,804 fake planets, 457 (`results/neural_agreement.csv`).
The two let through different false alarms (5 of the 45 in common). A likely
reason for the gap is what each model is given: a folded curve does not hold
how strong the detection was against the other periods, whether the single
transits agree or how many sectors there are, and the three search statistics
and the follow-up tests say exactly that. Training the network for longer does
not close it.

The diagnostic views close part of it. The second network keeps 8.8 more
catalogued signals in a hundred than the first (95% interval 6.5 to 12.9), 21.8
more fake planets (17.2 to 28.2) and 17.4 more of those below SNR 10 (12.8 to
23.5), and is still 5.9 (2.4 to 8.4), 18.2 (12.9 to 22.7) and 25.6 (19.5 to
30.9) behind gradient boosting. It still does not see the search statistics or
the tests made sector by sector.

As an input a network's score is worth more. Gradient boosting given the first
network's score keeps 5.3 more catalogued signals in a hundred (3.3 to 7.0),
5.5 more fake planets (2.8 to 7.9) and 7.8 more of the fake planets below SNR
10 (3.1 to 11.7) at the same share of false alarms
(`results/neural_gain.csv`). The better network is not the better input: given
the second network's score instead, gradient boosting keeps 0.5 fewer
catalogued signals (from 1.7 fewer to 1.1 more), 1.5 fewer fake planets (3.4
fewer to 1.1 more) and 3.3 fewer below SNR 10 (7.2 fewer to 1.3 more) than
given the first's, which is no difference these stars can show. What the second
network reads beyond the first, gradient boosting already has as features. The
intervals come from drawing the stars again 1,000 times and setting both cuts
again each time; they do not cover how a network would differ if trained again.
A combined model only learns from network scores of stars that network had not
seen, so it cannot lean on a score the network has memorised: inside each
training set five more networks score the fifth of the stars each was not
shown.

`python vet.py rank` gives its model the first network's score, the input
that helped most here. `python vet.py network` writes that score for every
signal the model learns from or ranks (`data/network_scores.csv.gz`, 114,552
signals), each from a network that never saw the signal's star: the stars are
split in the same five parts, a signal is scored by the network trained without
its part, and the 4,634 detections on stars with no training signal by a sixth
network trained on all of them. It folds the 44,494 detections on real light
curves the same way as the training signals (15 more minutes) and trains six
networks (6 minutes). This is simpler than the measurement above, which
trains five more networks inside each training set: here the network that
scores a training signal has seen other stars of the held-out part, though
never the signal's own. Measured the same way, gradient boosting with that score keeps 85.7% of
catalogued signals, 78.0% of fake planets and 54.0% of the weak ones, against
86.1%, 78.6% and 55.4% above, so the shortcut does not flatter it.

Fitted on every signal, the models score the uncatalogued TOI-266 signal
(5.839 days), in the order of the table, 0.939 (cut 0.979), 0.888 (cut 0.989),
0.895 (cut 0.991), 0.985 (cut 0.977) and 0.972 (cut 0.980); the models that
never saw that star give 0.950, 0.897, 0.931, 0.975 and 0.970
(`results/neural_candidates.csv`). Of these five, only the combined model with
the first network's score puts it above its cut, and not when that star is held out. It
stays an unconfirmed candidate whatever any of them scores.

The command downloads the light curves of the 38,926 stars behind those signals
(12 GB, about 35 minutes with `--processes 4 --workers 24`), builds the inputs
of each signal at the period, epoch and duration the search wrote down (17
minutes on 7 processes) and trains the models (89 minutes on 8 processor cores,
72 networks in all); `--cache`
says where the light curves go, and `python vet.py download` is not needed. It does not repeat the
search: fake planets are put back with their committed parameters, inverted
curves are flipped the same way, and the catalogued signals and those the
search had already found on the star are masked before detrending, but the
light curve is detrended again here, so a view is not bit for bit what the
search saw. The networks are seeded; their numbers can move in the last digits with
the PyTorch version. `results/neural_predictions.csv.gz` holds the five held-out
scores and the fold of every signal.

**Newer classifiers on the same signals.** `python vet.py methods` swaps the
classifier of the real-signal model, scikit-learn's gradient boosting, for three
boosting libraries (XGBoost, LightGBM and CatBoost, each with more and larger
trees; the first two grow every tree on a random 80% of the rows and of the
inputs), for the three blended (the mean of their log-odds), and for TabM (Gorishniy et al. 2025), a deep network
for tables that trains 32 small networks at once and averages them. Each reads
exactly what the model reads, the network's score included, on the same
held-out stars, cut at the same 0.1% of inverted detections:

| Model | ROC AUC | Catalogued signals kept | Fake planets kept | Fake planets below SNR 10 kept |
|---|---:|---:|---:|---:|
| Gradient boosting (used before) | 0.990 | 85.7% (3,193) | 78.0% (16,833) | 54.0% |
| XGBoost | 0.991 | 86.1% (3,208) | 79.9% (17,252) | 57.9% |
| LightGBM | 0.991 | 86.2% (3,212) | 80.4% (17,349) | 59.0% |
| CatBoost | 0.991 | 86.3% (3,215) | 80.4% (17,347) | 60.3% |
| TabM | 0.991 | 86.5% (3,223) | 79.0% (17,052) | 56.5% |
| XGBoost, LightGBM and CatBoost together (used) | 0.992 | 87.2% (3,247) | 81.5% (17,600) | 61.6% |
| The three libraries and TabM together | 0.992 | 87.4% (3,255) | 81.5% (17,602) | 61.2% |

The blend of the three libraries is the best. Over gradient boosting it keeps 3.6
more fake planets in a hundred (95% interval 1.4 to 6.2 when the stars are
drawn again, as above) and 7.6 more of the weak ones (3.2 to 11.8); on
catalogued signals the gain is 1.4 (-0.1 to 2.8), which does not exclude none
(`results/methods_gain.csv`). Each library alone gains less (1.9 to 2.4 on fake
planets) and nothing measurable on catalogued signals. TabM alone is not
measurably better than gradient boosting on any of the three (weak fake planets:
2.5, -1.8 to 7.3), and adding it to the blend changes nothing, at about 8
minutes a fit against 20 seconds for the three libraries. Seven models were compared on the same held-out
stars, so the best of them looks a little better than it is; the intervals do
not cover that.

The blend scores the uncatalogued TOI-266 signal 0.989 against a cut of 0.980,
and 0.988 from the fold that never saw that star: the first model here to put
it above its cut with the star held out (gradient boosting: 0.984 against
0.978, and 0.974 with the star held out; `results/methods_candidates.csv`). A
higher score does not make the dip more real, and it stays an unconfirmed
candidate.

The command works offline from the committed signals and network scores and
took 62 minutes on 8 processor cores with other work running, nearly all of
it TabM; `--fast` leaves TabM out (4 minutes). XGBoost draws its random rows per thread, so its thread count
is fixed at 8 in `src/methods.py`; TabM is seeded and its numbers can move in
the last digits with the PyTorch version. `rank` uses the blend of the three
libraries (`methods.Blend`), which it fits 30 times; TabM at 8 minutes a fit
would add four hours for no gain. `results/methods_predictions.csv.gz` holds
the seven held-out scores of every signal.

**What is left.**

| Stars searched | Detections | Judged real | Already catalogued | Not catalogued | Inverted detections passing the same cuts |
|---|---:|---:|---:|---:|---:|
| 4,204 TOI hosts, known signals masked | 2,306 | 133 | 124 | 9 | 5 |
| 45,072 other stars, sectors 100-108 | 42,188 | 493 | 459 | 34 | 40 |

The catalogues are the TOI list, NASA's confirmed planets, ExoFOP community
candidates, the TESS eclipsing-binary catalogue (sectors 1-26) and every
threshold-crossing event of NASA's SPOC pipeline (310,271 entries, sectors 1 to
108). Of the 583 catalogued signals, 264 are pipeline detections that were
never made TOIs, 151 are eclipsing binaries, 94 repeat the period of a TOI on
the same star (for example its secondary eclipse), 64 are community candidates
and 10 are confirmed planets. Gradient boosting judged 424 detections real
without the network's score and 608 with it; the blend judges 626. It adds 70,
59 of them already catalogued, and drops 50, 43 of them catalogued.

**The 43 uncatalogued signals** (`results/search_candidates.csv`), ordered by
real-signal probability times planet probability. "False alarms" is the number
of inverted-curve detections in the same group of stars that score at least as
high. Each signal is tested in sectors the search never used
(`results/search_checks.csv`): the test measures the dip exactly where the
search's ephemeris puts it, with nothing fitted; its p-value is the share of
2,000 random ephemerides that do as well.

| Star | Period (d) | Depth (ppm) | Transits | Planet probability | False alarms | Unseen sectors | Dip where predicted | p-value | Reading |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TIC 1441057 | 2.093 | 1,924 | 26 | 0.99 | 5 | 1 | 415 ppm, SNR 2.5 | 0.15 | Not at the predicted times; a 2.093-day signal is there at another phase |
| TIC 142868052 | 11.749 | 1,062 | 4 | 0.99 | 20 | 2 | none | 0.84 | Not seen again |
| TIC 468983280 (TOI-5489) | 8.967 | 1,112 | 11 | 0.99 | 3 | 1 | 532 ppm, SNR 1.6 | 0.054 | Inconclusive: half the depth at SNR 1.6 in one sector |
| TIC 165598669 (TOI-7393) | 8.492 | 4,143 | 4 | 0.99 | 4 | 0 | - | - | Untested |
| TIC 68952448 (WASP-67) | 3.221 | 1,279 | 6 | 0.98 | 2 | 0 | - | - | Untested |
| TIC 353782445 (TOI-1664) | 4.656 | 187 | 16 | 0.98 | 5 | 36 | 0 ppm, SNR 0.0 | 0.49 | False alarm |
| TIC 164767175 (TOI-266) | 5.839 | 225 | 15 | 0.96 | 4 | 2 | 139 ppm, SNR 3.7 | 0.0035 | Dips again where predicted; see below |
| TIC 34265435 | 1.244 | 6,987 | 18 | 0.95 | 7 | 1 | none | 0.64 | Not seen again |
| TIC 150271680 (TOI-735) | 5.941 | 410 | 4 | 0.90 | 2 | 30 | 9 ppm, SNR 1.0 | 0.18 | False alarm |
| TIC 350957089 | 7.671 | 2,772 | 12 | 0.88 | 5 | 0 | - | - | Untested |
| TIC 350957089 | 7.672 | 3,359 | 12 | 0.88 | 38 | 0 | - | - | Untested; a second dip 0.52 of an orbit after the 7.671-day one above, as an eclipsing binary gives |
| TIC 316937669 | 0.624 | 894 | 98 | 0.73 | 5 | 0 | - | - | Untested |
| TIC 406378155 | 0.798 | 702 | 29 | 0.71 | 27 | 3 | none | 0.70 | Not at the predicted times; a 0.798-day signal is there at another phase |
| TIC 65011095 | 1.324 | 3,961 | 16 | 0.67 | 13 | 0 | - | - | Untested |
| TIC 119226450 | 12.581 | 2,940 | 4 | 0.57 | 37 | 0 | - | - | Untested |
| TIC 268472260 | 3.000 | 206 | 6 | 0.46 | 4 | 2 | 23 ppm, SNR 1.3 | 0.29 | Not seen again |
| TIC 33576608 | 2.077 | 738 | 38 | 0.45 | 33 | 1 | none | 0.93 | Not seen again |
| TIC 403191781 | 12.642 | 1,148 | 6 | 0.43 | 4 | 2 | 335 ppm, SNR 4.4 | 0.011 | Persists at a third of the depth |
| TIC 448547498 | 1.280 | 1,857 | 56 | 0.38 | 33 | 1 | none | 0.56 | Not seen again |
| TIC 144225167 | 1.044 | 673 | 19 | 0.37 | 11 | 0 | - | - | Untested |
| TIC 67418624 (TOI-1598) | 3.075 | 128 | 15 | 0.20 | 4 | 1 | none | 0.90 | Not seen again |
| TIC 258791348 | 7.282 | 36,950 | 7 | 0.16 | 27 | 0 | - | - | Untested; the planet model says no |
| TIC 122615220 | 9.650 | 1,347 | 3 | 0.16 | 33 | 0 | - | - | Untested; the planet model says no |
| TIC 122609547 | 1.248 | 429 | 31 | 0.13 | 20 | 0 | - | - | Untested; the planet model says no |
| TIC 408259050 | 2.346 | 5,385 | 14 | 0.11 | 13 | 0 | - | - | Untested; the planet model says no |
| TIC 253502871 | 9.918 | 508 | 5 | 0.08 | 6 | 1 | none | 0.51 | Not seen again |
| TIC 88570982 | 6.837 | 2,192 | 3 | 0.07 | 33 | 0 | - | - | Untested; the planet model says no |
| TIC 67772767 (TOI-939) | 7.452 | 1,163 | 4 | 0.06 | 5 | 0 | - | - | Untested; the planet model says no |
| TIC 437786834 (TOI-5463) | 0.746 | 2,296 | 50 | 0.05 | 2 | 0 | - | - | Untested; the planet model says no |
| TIC 259784884 | 14.319 | 988 | 7 | 0.05 | 27 | 3 | 108 ppm, SNR 0.8 | 0.26 | Not at the predicted times; a 14.317-day signal six times as deep is there at another phase |
| TIC 141261906 | 10.571 | 405 | 3 | 0.04 | 27 | 2 | none | 0.92 | Not seen again |
| TIC 330525458 | 0.648 | 1,077 | 34 | 0.03 | 33 | 0 | - | - | Untested; the planet model says no |
| TIC 447325479 | 5.000 | 125 | 18 | 0.03 | 22 | 0 | - | - | Untested; the planet model says no |
| TIC 466095211 | 6.880 | 213 | 12 | 0.02 | 27 | 0 | - | - | Untested; the planet model says no |
| TIC 451134562 | 12.060 | 1,769 | 3 | 0.02 | 22 | 1 | 1,052 ppm, SNR 12.7 | 0.0017 | Persists at three fifths of the depth; the planet model says no |
| TIC 425934616 | 0.608 | 84 | 107 | 0.02 | 26 | 6 | none | 0.54 | Not seen again |
| TIC 116880230 | 12.842 | 30,334 | 7 | 0.02 | 20 | 2 | 2,511 ppm, SNR 20.5 | 0.0096 | Persists at a twelfth of the depth; a 3% dip, not planet-like |
| TIC 438689941 | 0.889 | 1,633 | 50 | 0.01 | 33 | 1 | 31 ppm, SNR 0.1 | 0.46 | Not at the predicted times; a 0.888-day signal is there at another phase |
| TIC 446403723 | 0.705 | 150 | 33 | 0.01 | 26 | 2 | 69 ppm, SNR 4.8 | 0.0005 | Persists at half the depth; the planet model says no |
| TIC 300031791 | 0.892 | 305 | 38 | 0.01 | 5 | 2 | none | 0.99 | Not seen again |
| TIC 261693614 | 0.693 | 134 | 95 | 0.01 | 22 | 1 | 92 ppm, SNR 3.0 | 0.002 | Persists weakly; the planet model says no |
| TIC 340883614 | 10.411 | 375 | 7 | 0.01 | 27 | 0 | - | - | Untested; the planet model says no |
| TIC 365435722 | 3.005 | 185 | 29 | 0.00 | 30 | 2 | none | 0.62 | Not seen again |

Thirty-two of the 43 were in the list gradient boosting made and eleven are
new. Seven of that list are gone, all scored under the new cut of 0.980 (0.878
to 0.978): TOI-1940 at 6.68 days, TIC 44679783, TIC 278516355, TIC 441130425,
TIC 65451563, TIC 209285254 and TIC 176776443; five of them had an unseen
sector and none was seen again where predicted. Of the 24 with an unseen
sector, eleven are not seen again, two are false alarms, four are periodic but
not where predicted, one is inconclusive and six persist: the TOI-266 signal
(below), one at a third of its depth (TIC 403191781, SNR 4.4) and four the
planet model rejects. Nineteen have no unseen sector yet. One star is now in
the list twice: TIC 350957089 dips by 2,772 and 3,359 ppm every 7.671 days,
0.52 of an orbit apart, as the two eclipses of a binary star would. The TOI-266
signal is the only one that both reappears in unseen sectors and looks like a
planet to the model. The 34 on other stars are fewer than the inverted
detections passing the same cuts there (40), so their number is no evidence of
anything real.

**The six that persist.** Each was then examined on every sector TESS has of its
star ([`analysis/persisting/`](../analysis/persisting/README.md)). None of the five
besides the TOI-266 signal holds up: the dips on TIC 403191781 come from the
direction of a fainter star 31 arcseconds away (8.2 sigma, the same way in all
five sectors), TIC 116880230 is an eclipsing binary with a 5.2% eclipse every
25.68 days, and the two 0.7-day signals are weak (3.6 and 4.4 sigma), in crowded
fields and lean off their star. TIC 451134562, the one the blend added, dips by
2,473 ppm every 24.12 days for two hours, where a planet crossing the middle of
this large, hot star would take about ten; the star's position moves in transit
in one sector and not in the other two, and the background rises with the dip
(4.8 sigma). It is a grazing eclipse by a companion of unknown size or an
eclipse of a fainter star in the aperture, not a planet candidate as it stands.

Of the list made before the search was improved, two signals are no longer
detected (TOI-1237 at 6.06 days and TIC 178953404 at 0.74 days) and three are
detected as before but score under the cut: TOI-5697 at 12.98 days,
TIC 254558403 and TIC 453923245, the last at 0.9779 against 0.9798 with the
blend.

**The TOI-266 signal** (TIC 164767175, HIP 8152, 5.839 days, 225 ppm) had
dropped out with those three and is back in the list. Its three sectors are
years apart, so the search finds it exactly as before; what changes is the
model. Its real-signal probability was 0.984 against a cut of 0.977 before the
search was improved, 0.939 against 0.979 after, 0.984 against 0.978 once the
model had the network's score (0.897 for this signal), and is 0.989 against
0.980 with the blend. The blend fitted without that star gives 0.988, above the
cut, where gradient boosting gave 0.974, just under. Which side it falls on has
depended on the training set and on the classifier, and a higher score does not
make the dip more real; it is an unconfirmed candidate either way. It would be a planet of about 1.5 Earth radii
inside the two confirmed ones (10.75 and 19.61 days). It was found in sectors
3, 30 and 97; no published multi-sector run of NASA's pipeline includes sector
97. It dips again at the predicted times in sectors 107 and 108 (6 of 7
transits; 139 ppm at SNR 3.7, p-value 0.0035), and all five sectors together
give 206 ppm at SNR 10.4 over 22 transits.

A follow-up on this one signal is in [`analysis/toi266/`](../analysis/toi266/README.md):
a transit fit (5.839278 d, 196 ppm, 1.34 Earth radii rather than 1.5), false-positive
tests, the published papers on the star and its public radial velocities. It passes
every false-positive test and no paper or catalogue reports it, but its significance
is marginal: 6.8 sigma on a scale where the best noise peak of the flipped light curve
reaches 6.5, and the velocities (0.65 +- 0.32 m/s) neither detect nor exclude it.
A RadVel fit of the public velocities prefers neither two planets nor three (BIC change
+0.65, AIC change -2.13) and limits the candidate to 3.3 Earth masses at 95%.
A TRICERATOPS false-positive probability is 2.8% from the TESS light curve alone and
0.07% with the published high-resolution imaging, and none of it comes from a
neighbouring star. That calculation takes the dip as real (on the flat light curve half
a period away it still gives a planet 62% to 73%), and its authors find it reliable above
a signal-to-noise of 15 where this signal has 8 to 10, so the signal is not validated.
Fake planets of the candidate's size added to this star's light curves at 4 to 8 days are
recovered by the search 10.6% of the time (53 of 500; over 90% from 1.75 Earth radii up),
because the periodogram puts a peak the star's light curves already have (at 8.60 days,
failing the thresholds) ahead of most of them: the detection is at the limit of what
the search finds here, and the ones it does find are reported about a quarter deeper
than they are.

**How much the re-test proves.** It shows that a dip persists at the predicted
times, not that it is a transit. As a control (`results/search_check_controls.csv`)
the same test was run on 40 detections the real-signal model rejected: 2 (5%)
reached the smallest p-value 200 random ephemerides allow (0.005) and 4 fell
below 0.05, most likely stable stellar variability. Of the candidates, 6 of
the 24 tested fall below 0.05, which samples this small cannot tell from the
controls' rate (Fisher exact p = 0.16). Persistence alone is therefore weak evidence; the
shape tests (planet probability) and follow-up have to do the rest.

**Limits.** Nothing here is a confirmed or announced planet. The signals are
weak, and the inverted-light-curve test lets through more false alarms (45)
than there are candidates (43), so the count alone proves nothing. Only the five
catalogues above were checked, not the published papers on each star
(except TOI-266 and TOI-5697, where none reports the signal). Inversion
is an imperfect null: it also turns flares and pulsation peaks into dips. The
fake planets are model transits on circular orbits; whatever else makes the
search miss real planets is not counted. The
planet model was trained on signals that had already passed NASA's vetting, not
on raw detections, so its probabilities are less reliable here. The search
covers two-minute targets, periods of 0.5 to 15 days and at most four sectors
per star, which is where professional pipelines are most complete: 93% of what
it judged real was already listed. Confirmation needs independent follow-up
observations.

![Blind recovery of catalogued signals](../results/search_recovery.png)
![Real-signal probabilities](../results/search_reliability.png)
![Fake planets found and kept](../results/search_injections.png)
![Follow-up tests of the TOI-266 signal](../analysis/toi266/output/toi266_vetting.png)

# TESS Transit Search

A search of NASA TESS observations for planets that no catalogue lists yet. When a planet
crosses in front of its star, the star dims slightly, and the dip repeats every orbit. This
project looks for those repeating dips around about 49,000 stars, tests how much it can
trust what it finds, and follows up the best candidate.

## How it works

![System design](report/system-design.png)

1. **Measure the limits first.** Fake light curves with known planets and growing noise
   show when a dip becomes too faint to find.
2. **Search.** Each star's light curve is cleaned up and searched for dips that repeat at a
   steady period.
3. **Learn what real planets look like.** A classifier trained on signals that NASA has
   already resolved learns to tell planets from look-alikes such as eclipsing
   binary stars.
4. **Keep the planet-like signals.** Every new signal the search finds is scored, and the
   ones that look most like planets are kept.
5. **Re-test.** The candidates are checked again in observations the search never used.

Fake planets added to real stars, and light curves flipped upside down, go through the same
search to measure how often it finds a planet that is there and how often noise fools it.

## Findings

- **The search works on known planets.** It finds 87% of 3,770 signals already in NASA's
  catalogue, and 97% of the strongest.
- **The classifier beats a simple strength cut.** It separates planets from false
  positives with a score of 0.95 out of 1, against 0.58 for signal strength alone.
- **43 new signals.** The search found 43 repeating dips that no catalogue lists. Six of
  them still show up in observations the search never saw.
- **One looks like a planet: TOI-266.** Of those six, only one also looks like a planet
  to the classifier: a dip every 5.84 days around a star that already has two known
  planets. It would be a planet about 1.3 times the size of Earth. It passes every
  false-positive test: if the dip is real, an eclipsing star is a very unlikely cause.
- **But it is weak.** The dip is only slightly stronger than the strongest noise in the same
  data, and a planet this small is recovered only about one time in ten.

![The 5.84-day candidate next to the two known planets of TOI-266](analysis/toi266/output/joint_fit.png)

*The two known planets of TOI-266 (left, centre) and the new 5.84-day signal (right), with
the star's light folded on each period.*

## Conclusion

The search found one plausible new planet but could not prove it. It
reliably recovers planets that are already known, and its best new signal, around
TOI-266, passes every test available in the TESS data. That signal sits so close to the
noise that only new observations of its predicted transits, most realistically with the
CHEOPS space telescope from August 2027, can show whether it is a real planet. The
small planets still hiding in this data are, by nature, the ones hardest to tell from noise.

Detailed methods and every result are in the [reports](report/).

## Data not included

The Gemini North speckle and Palomar adaptive-optics sensitivity curves for TOI-266
are available from [ExoFOP](https://exofop.ipac.caltech.edu/tess/target.php?id=164767175).
They are left out to respect the uploaders and [ExoFOP's data-use policy](https://exofop.ipac.caltech.edu/tess/pcp.php).
They are only needed to repeat the false-positive check that uses imaging.

## Licence

Code and text in this repository are released under the [MIT Licence](LICENSE).
The included Keck-HIRES radial velocities for HIP 8152 are from Polanski et al. (2024, ApJS 272, 32) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

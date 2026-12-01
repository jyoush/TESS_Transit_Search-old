"""Marginal sector phase checks, allowing weak sectors to have uncertain depth.

These checks replace narrow local-curvature errors at a noise-selected timing
peak with full phase posteriors, marginalized over a nonnegative amplitude.
They are conditional diagnostics, not a TTV detection or independent ephemeris.
"""

import json
import numpy as np
from scipy.special import ndtr
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from robustness import make_fit
from fit_epoch import OUT


def main():
    f, b = make_fit()
    period = f.p0 + b.x[1] * 1e-4
    epoch = f.tguess + b.x[0] - f.pivot * period
    grid = np.linspace(-0.15, 0.15, 1201)
    results = []
    fig, axs = plt.subplots(5, 1, figsize=(10, 10), sharex=True, layout='constrained')
    for ax, s in zip(axs, [3, 30, 97, 107, 108]):
        ff, _ = make_fit(sectors=[s])
        th = b.x.copy()
        th[0] = epoch + ff.pivot * period - ff.tguess
        yy = ff.y - 1
        yp = yy - ff.baseline(yy)
        c = float(np.sum(yp * yp * ff.w))
        loglikes = []
        amplitudes = []
        for shift in grid:
            theta = th.copy()
            theta[0] += shift
            template = ff.transit(theta) - 1
            template -= ff.baseline(template)
            d = float(np.sum(template * template * ff.w))
            bb = float(np.sum(yp * template * ff.w))
            ahat = bb / d
            sd = 1 / np.sqrt(d)
            probability = max(float(ndtr((4 - ahat) / sd) - ndtr(-ahat / sd)), 1e-300)
            loglikes.append(-0.5 * (c - bb * bb / d) - 0.5 * np.log(d) + np.log(probability))
            amplitudes.append(float(np.clip(ahat, 0, 4)))
        loglikes = np.array(loglikes)
        weights = np.exp(loglikes - loglikes.max())
        weights /= weights.sum()
        cdf = np.cumsum(weights)
        lo, mid, hi = np.interp([0.16, 0.5, 0.84], cdf, grid)
        interval95 = np.interp([0.025, 0.975], cdf, grid) * 1440
        record = dict(
            sector=s,
            pivot_cycle=ff.pivot,
            oc_minutes=float(mid * 1440),
            minus_minutes=float((mid - lo) * 1440),
            plus_minutes=float((hi - mid) * 1440),
            map_minutes=float(grid[np.argmax(loglikes)] * 1440),
            interval95_minutes=interval95.tolist(),
            amplitude_at_map=amplitudes[np.argmax(loglikes)],
            epoch_at_fixed_period_btjd=float(epoch + mid),
            note='Phase posterior marginalized over amplitude uniform 0--4; fixed period and shape. Not an independent epoch or TTV constraint.',
        )
        results.append(record)
        np.savez(
            OUT / f'sector_{s}_timing_profile.npz',
            shift_days=grid,
            log_marginal_likelihood=loglikes - loglikes.max(),
            posterior_probability=weights,
            fitted_amplitude=amplitudes,
        )
        ax.plot(grid * 1440, weights / (grid[1] - grid[0]) / 1440, color='#1d4ed8')
        ax.axvline(0, color='k', lw=0.7)
        ax.axvspan(lo * 1440, hi * 1440, color='#1d4ed8', alpha=0.12)
        ax.set(ylabel=f'S{s} density')
    axs[-1].set_xlabel('Sector phase offset from common ephemeris (minutes)')
    fig.suptitle(
        'Sector timing diagnostics: uncertain nonnegative amplitude marginalized\nShading: central 68%; period and transit shape fixed'
    )
    fig.savefig(OUT / 'sector_timing_profiles.png', dpi=170)
    plt.close(fig)
    path = OUT / 'robustness.json'
    robust = json.loads(path.read_text())
    if 'sector_fixed_amplitude_timing' not in robust:
        robust['sector_fixed_amplitude_timing'] = robust['sector_timing']
    robust['sector_timing'] = results
    path.write_text(json.dumps(robust, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

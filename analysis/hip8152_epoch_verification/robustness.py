"""Independent noise/analysis-choice checks; run after fit_epoch.py."""

import argparse
import json
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from fit_epoch import TransitFit, estimate_beta, quant, OUT


def make_fit(**kwargs):
    f = TransitFit(**kwargs)
    b = f.optimize()
    noise = estimate_beta(f, b.x)
    for s, r in noise.items():
        f.err[f.sec == s] *= r['beta']
    f.make_projection()
    b = f.optimize(b.x)
    return f, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bootstrap', type=int, default=250)
    args = ap.parse_args()
    f, b = make_fit()
    results = []
    variants = [
        ('main', {}),
        ('window_0.30d', dict(half_window=0.30)),
        ('window_0.50d', dict(half_window=0.50)),
        ('quadratic_baseline', dict(quadratic=True)),
        ('ld_0.25_0.15', dict(ld=(0.25, 0.15))),
        ('ld_0.55_0.25', dict(ld=(0.55, 0.25))),
        ('SAP_local_linear', dict(flux='sap')),
    ]
    for name, kw in variants:
        ff, bb = (f, b) if not kw else make_fit(**kw)
        d = {k: float(v[0]) for k, v in ff.derived(bb.x[None, :]).items()}
        d.update(name=name, n_points=len(ff.t), n_events=ff.ng, chi2=float(2 * bb.cost))
        results.append(d)
        print('VARIANT', d, flush=True)
    # Fit the same template phase independently to each sector, with baseline
    # slopes/intercepts profiled out. Error bars are Delta chi-square=1.
    sectors = []
    for ss in [3, 30, 97, 107, 108]:
        ff, _ = make_fit(sectors=[ss])
        # Transfer the full fit physical ephemeris to the sector's pivot.
        actual_p = f.p0 + b.x[1] * 1e-4
        actual_e = f.tguess + b.x[0] - f.pivot * actual_p
        theta = b.x.copy()
        theta[0] = actual_e + ff.pivot * actual_p - ff.tguess

        def objective(shift):
            th = theta.copy()
            th[0] += shift
            rr = ff.residual(th)
            return float(rr @ rr)

        grid = np.linspace(-0.15, 0.15, 301)
        costs = np.array([objective(v) for v in grid])
        j = costs.argmin()
        lo = grid[max(0, j - 2)]
        hi = grid[min(len(grid) - 1, j + 2)]
        opt = minimize_scalar(
            objective, bounds=(lo, hi), method='bounded', options={'xatol': 1e-9}
        )
        dt = opt.x
        minimum = opt.fun

        # First crossing on either side; other modes retained in profile file.
        def crossing(direction):
            gg = np.arange(dt, dt + direction * 0.3, direction * 0.0005)
            for u, v in zip(gg[:-1], gg[1:]):
                if objective(v) > minimum + 1:
                    return float(
                        brentq(lambda z: objective(z) - minimum - 1, min(u, v), max(u, v))
                    )
            return None

        lower = crossing(-1)
        upper = crossing(1)
        sectors.append(
            dict(
                sector=ss,
                pivot_cycle=ff.pivot,
                oc_minutes=float(dt * 1440),
                minus_minutes=None if lower is None else (dt - lower) * 1440,
                plus_minutes=None if upper is None else (upper - dt) * 1440,
                epoch_at_fixed_period_btjd=float(actual_e + dt),
                note='Conditional common-shape timing; NOT independent global epoch precision',
            )
        )
        np.savez(
            OUT / f'sector_{ss}_timing_profile.npz', shift_days=grid, delta_chi2=costs - minimum
        )
    # Moving-block residual bootstrap: keep gaps and transit windows separate.
    # Resample contiguous runs in each segment; never interpolate across a gap.
    rng = np.random.default_rng(2668152)
    model = f.transit(b.x)
    base = f.baseline(f.y - model)
    residual = f.y - model - base
    prediction = model + base
    split = np.flatnonzero((np.diff(f.t) > 0.003) | (np.diff(f.group) != 0)) + 1
    segments = np.split(np.arange(len(f.t)), split)
    boot = {}
    for minutes in [10, 30, 60]:
        block = max(1, round(minutes / 2))
        draws = []
        for iteration in range(args.bootstrap):
            rr = np.empty_like(residual)
            for ii in segments:
                n = len(ii)
                selected = []
                while len(selected) < n:
                    start = int(rng.integers(n))
                    selected.extend(((start + np.arange(block)) % n).tolist())
                rr[ii] = residual[ii][np.array(selected[:n])]
            bb = f.optimize(b.x, y=prediction + rr)
            dd = f.derived(bb.x[None, :])
            draws.append([dd['period'][0], dd['epoch_btjd'][0], bb.success])
            if (iteration + 1) % 50 == 0:
                print(f'BOOTSTRAP {minutes} min: {iteration + 1}/{args.bootstrap}', flush=True)
        draws = np.array(draws)
        np.save(OUT / f'bootstrap_{minutes}min.npy', draws)
        boot[str(minutes)] = dict(
            block_cadences=block,
            n=args.bootstrap,
            successes=int(draws[:, 2].sum()),
            period=quant(draws[:, 0]),
            epoch_btjd=quant(draws[:, 1]),
            epoch_std_days=float(np.std(draws[:, 1], ddof=1)),
            covariance=np.cov(draws[:, :2].T).tolist(),
        )
        print('BOOTSTRAP RESULT', minutes, boot[str(minutes)], flush=True)
    result = dict(
        variants=results,
        sector_timing=sectors,
        bootstrap=boot,
        bootstrap_note='Conditional on recovered alias and transit model. Residual moving blocks within contiguous local-window segments; no search false-alarm probability.',
    )
    (OUT / 'robustness.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

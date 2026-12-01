"""Joint exact transit fit to original unbinned PDCSAP and local baselines.

No informative prior from the reported candidate epoch or period; broad flat
bounds isolate the recovered BLS alias. No stellar-density prior. Limb darkening
is fixed and sensitivity tested.
Baseline coefficients are eliminated analytically (equivalently marginalized
under flat priors, since the design matrix and weights are fixed).
"""

import argparse
import json
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid
import batman
import emcee
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from search_signal import ROOT, OUT, phase, sigma  # noqa: F401 (ROOT re-exported to finalize.py)


class TransitFit:
    def __init__(
        self, half_window=0.40, quadratic=False, flux='flux', ld=(0.40, 0.22), sectors=None
    ):
        z = np.load(OUT / 'photometry.npz')
        search = json.loads((OUT / 'search.json').read_text())
        self.p0 = search['period']
        self.e0 = search['epoch_btjd']
        t = z['t']
        s = z['sector']
        y = z[flux]
        keep = z['keep'].copy()
        if flux == 'sap':
            keep &= np.isfinite(y) & np.isfinite(z['sap_err'])
        if sectors is not None:
            keep &= np.isin(s, sectors)
        nn = np.rint((t - self.e0) / self.p0).astype(int)
        centers = self.e0 + nn * self.p0
        x = t - centers
        use = keep & (np.abs(x) < half_window)
        counts = []
        # Reject events without both baseline sides; retain partial transit coverage
        # only if at least 20 in-transit cadences and 25 points on each flank exist.
        for n in np.unique(nn[use]):
            m = use & (nn == n)
            entry = dict(
                cycle=int(n),
                sector=int(np.median(s[m])),
                n=int(m.sum()),
                inside=int((m & (np.abs(x) < 0.065)).sum()),
                left=int((m & (x < -0.12)).sum()),
                right=int((m & (x > 0.12)).sum()),
            )
            entry['used'] = entry['inside'] >= 20 and entry['left'] >= 25 and entry['right'] >= 25
            counts.append(entry)
            if not entry['used']:
                use[m] = False
        self.events = counts
        self.t = t[use]
        self.y = y[use]
        self.sec = s[use]
        self.cycles = nn[use]
        self.x = x[use]
        unique, self.group = np.unique(self.cycles, return_inverse=True)
        self.ng = len(unique)
        self.pivot = int(np.rint(np.mean(self.cycles)))
        self.tguess = self.e0 + self.pivot * self.p0
        self.tr = self.t - self.tguess
        self.bounds = (
            np.array([-0.12, -4.0, 0.002, 0.0, 0.045]),
            np.array([0.12, 4.0, 0.04, 0.97, 0.25]),
        )
        self.ld = ld
        self.params = batman.TransitParams()
        p = self.params
        p.t0 = 0.0
        p.per = self.p0
        p.rp = 0.013
        p.a = 14.0
        p.inc = 89.0
        p.ecc = 0.0
        p.w = 90.0
        p.u = list(ld)
        p.limb_dark = 'quadratic'
        # Evaluate an exact instantaneous batman template every 5 seconds, then
        # integrate its piecewise-linear deficit over each original exposure.
        # This accelerates repeated evaluations without binning observations.
        # validate_numerics.py compares it with dense direct supersampling.
        self.grid = np.linspace(-0.14, 0.14, 4841)
        self.bmodel = batman.TransitModel(p, self.grid)
        # Noise estimated from adjacent-cadence differences in each sector,
        # avoiding assumptions that SPOC formal errors describe the residuals.
        self.noise = {}
        self.err = np.empty(len(self.y))
        for ss in np.unique(self.sec):
            m = self.sec == ss
            adjacent = np.diff(self.t[m]) < 0.002
            sig = sigma(np.diff(self.y[m])[adjacent]) / np.sqrt(2)
            self.noise[int(ss)] = float(sig)
            self.err[m] = sig
        self.degree = 2 if quadratic else 1
        self.make_projection()

    def make_projection(self):
        self.w = 1 / self.err**2
        self.design = np.column_stack([self.x**k for k in range(self.degree + 1)])
        self.normal = np.empty((self.ng, self.degree + 1, self.degree + 1))
        for i in range(self.degree + 1):
            for j in range(self.degree + 1):
                self.normal[:, i, j] = np.bincount(
                    self.group,
                    weights=self.w * self.design[:, i] * self.design[:, j],
                    minlength=self.ng,
                )
        self.inv = np.linalg.inv(self.normal)

    def transit(self, theta):
        dt, dp, k, b, dur = theta
        p = self.params
        per = self.p0 + dp * 1e-4
        # Exact circular-orbit relation from first-to-fourth-contact duration.
        a = np.sqrt(b * b + ((1 + k) ** 2 - b * b) / np.sin(np.pi * dur / per) ** 2)
        p.t0 = 0.0
        p.per = per
        p.rp = k
        p.a = a
        p.inc = np.degrees(np.arccos(b / a))
        deficit = 1 - self.bmodel.light_curve(p)
        integral = cumulative_trapezoid(deficit, self.grid, initial=0.0)
        xx = phase(self.tr, per, dt)
        exposure = 120 / 86400
        return (
            1
            - (
                np.interp(xx + exposure / 2, self.grid, integral)
                - np.interp(xx - exposure / 2, self.grid, integral)
            )
            / exposure
        )

    def baseline(self, difference):
        rhs = np.column_stack(
            [
                np.bincount(
                    self.group, weights=self.w * difference * self.design[:, k], minlength=self.ng
                )
                for k in range(self.degree + 1)
            ]
        )
        coeff = np.einsum('nij,nj->ni', self.inv, rhs)
        return np.sum(coeff[self.group] * self.design, axis=1)

    def residual(self, theta, y=None):
        d = (self.y if y is None else y) - self.transit(theta)
        return (d - self.baseline(d)) / self.err

    def optimize(self, start=None, y=None):
        if start is None:
            start = np.array([0.0, 0.0, 0.013, 0.3, 0.13])

        # Absolute central differences avoid poor relative steps near dt=0.
        def jacobian(theta, yy):
            step = np.array([1e-5, 0.003, 1e-5, 0.001, 1e-5])
            cols = []
            for j in range(5):
                delta = np.eye(5)[j] * step[j]
                cols.append(
                    (self.residual(theta + delta, yy) - self.residual(theta - delta, yy))
                    / (2 * step[j])
                )
            return np.column_stack(cols)

        return least_squares(
            self.residual,
            start,
            args=(y,),
            bounds=self.bounds,
            jac=jacobian,
            x_scale=np.array([0.01, 0.2, 0.005, 0.3, 0.05]),
            max_nfev=300,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-6,
        )

    def logp(self, theta):
        if np.any(theta <= self.bounds[0]) or np.any(theta >= self.bounds[1]):
            return -np.inf
        r = self.residual(theta)
        return -0.5 * np.dot(r, r)

    def derived(self, chain):
        dt, dp, k, b, dur = chain.T
        per = self.p0 + dp * 1e-4
        tref = self.tguess + dt
        return dict(
            period=per,
            epoch_btjd=tref - self.pivot * per,
            tref_btjd=tref,
            radius_ratio=k,
            impact=b,
            duration_hours=dur * 24,
        )


def quant(x):
    lo, mid, hi = np.percentile(x, [16, 50, 84])
    return dict(median=float(mid), minus=float(mid - lo), plus=float(hi - mid))


def estimate_beta(fit, best):
    residual = fit.residual(best) * fit.err
    records = {}
    for s in np.unique(fit.sec):
        m = fit.sec == s
        rr = residual[m]
        tt = fit.t[m]
        gg = fit.group[m]
        white = np.std(rr, ddof=1)
        vals = []
        for minutes in [10, 20, 30, 45, 60]:
            means = []
            sizes = []
            for g in np.unique(gg):
                j = gg == g
                ids = np.floor((tt[j] - tt[j].min()) / (minutes / 1440)).astype(int)
                for k in np.unique(ids):
                    q = rr[j][ids == k]
                    if len(q) >= max(3, int(minutes / 2 * 0.75)):
                        means.append(q.mean())
                        sizes.append(len(q))
            if len(means) > 3:
                expected = white * np.sqrt(np.mean(1 / np.array(sizes)))
                vals.append((minutes, float(np.std(means, ddof=1) / expected), len(means)))
        # Conservative maximum on timescales relevant to ingress/midpoint.
        beta = max([1.0] + [v[1] for v in vals])
        records[int(s)] = dict(beta=beta, binned_ratios=vals, white_ppm=float(white * 1e6))
    return records


def plot_fit(fit, best, chain):
    model = fit.transit(best)
    base = fit.baseline(fit.y - model)
    p = fit.p0 + best[1] * 1e-4
    tref = fit.tguess + best[0]
    x = phase(fit.t, p, tref) * 24
    y = (fit.y - base - 1) * 1e6
    fig, axs = plt.subplots(
        2, 1, figsize=(11, 7), height_ratios=[3, 1], sharex=True, layout='constrained'
    )
    axs[0].scatter(x, y, s=3, alpha=0.13, color='#64748b', rasterized=True)
    edges = np.arange(-9.6, 9.61, 1 / 6)
    xx = []
    yy = []
    ee = []
    res = []
    for l, r in zip(edges[:-1], edges[1:]):
        m = (x >= l) & (x < r)
        if m.sum() < 3:
            continue
        w = 1 / fit.err[m] ** 2
        sw = w.sum()
        xx.append(np.average(x[m], weights=w))
        yy.append(np.average(y[m], weights=w))
        ee.append(1e6 / np.sqrt(sw))
        res.append(np.average((fit.y - base - model)[m] * 1e6, weights=w))
    axs[0].errorbar(
        xx, yy, yerr=ee, fmt='o', ms=4, color='#1d4ed8', label='10-minute bins (display only)'
    )
    order = np.argsort(x)
    axs[0].plot(
        x[order],
        (model[order] - 1) * 1e6,
        color='#dc2626',
        lw=2,
        label='Exact integrated transit model',
    )
    axs[0].axvline(0, color='#d97706', ls='--', lw=1)
    delta = phase(np.array([1387.258]), p, tref)[0] * 24
    axs[0].axvline(delta, color='#059669', ls=':', label='Reported reference epoch phase')
    axs[0].set(
        ylabel='Normalized flux (ppm)',
        ylim=(-700, 500),
        title='HIP 8152: independent fit to original two-minute measurements',
    )
    axs[0].legend(loc='lower left', fontsize=9)
    axs[1].errorbar(xx, res, yerr=ee, fmt='o', ms=3, color='#1d4ed8')
    axs[1].axhline(0, color='k', lw=0.8)
    axs[1].set(
        xlabel='Hours from fitted transit midpoint',
        ylabel='Residual (ppm)',
        xlim=(-7, 7),
        ylim=(-300, 300),
    )
    fig.savefig(OUT / 'phase_fold.png', dpi=200)
    plt.close(fig)
    if chain is None:
        return
    dd = fit.derived(chain)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    axs[0].hist(dd['epoch_btjd'], bins=60, color='#1d4ed8', alpha=0.8, density=True)
    axs[0].axvspan(
        1387.250, 1387.266, color='#059669', alpha=0.15, label='Reported 1-sigma interval'
    )
    axs[0].axvline(1387.258, color='#059669', label='Reported 1387.258')
    axs[0].set(
        xlabel='Reference epoch T0 (BTJD, TDB)',
        ylabel='Posterior density',
        title='Independent epoch posterior',
    )
    axs[0].ticklabel_format(useOffset=False, axis='x')
    axs[0].legend(fontsize=8)
    axs[1].scatter(
        (dd['period'][::5] - 5.839278) * 86400,
        (dd['epoch_btjd'][::5] - 1387.258) * 1440,
        s=2,
        alpha=0.15,
    )
    axs[1].set(
        xlabel='Period - 5.839278 d (seconds)',
        ylabel='T0 - 1387.258 (minutes)',
        title='Period-epoch covariance',
    )
    fig.savefig(OUT / 'epoch_posterior.png', dpi=180)
    plt.close(fig)
    fig, axs = plt.subplots(5, 1, figsize=(10, 11), sharex=True, layout='constrained')
    for ax, ss in zip(axs, [3, 30, 97, 107, 108]):
        m = fit.sec == ss
        for l, r in zip(np.arange(-7, 7, 0.3333)[:-1], np.arange(-7, 7, 0.3333)[1:]):
            q = m & (x >= l) & (x < r)
            if q.sum() < 3:
                continue
            w = 1 / fit.err[q] ** 2
            ax.errorbar(
                np.average(x[q], weights=w),
                np.average(y[q], weights=w),
                yerr=1e6 / np.sqrt(w.sum()),
                fmt='o',
                color='#1d4ed8',
                ms=4,
            )
        ax.plot(x[order], (model[order] - 1) * 1e6, color='#dc2626')
        ax.axhline(0, color='k', lw=0.5)
        ax.set(ylabel=f'S{ss} (ppm)', ylim=(-650, 500))
    axs[-1].set(xlabel='Hours from common fitted midpoint', xlim=(-5, 5))
    fig.suptitle('Independent phase folds by sector (20-minute display bins)')
    fig.savefig(OUT / 'sector_folds.png', dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=7000)
    args = ap.parse_args()
    fit = TransitFit()
    best = fit.optimize()
    print(
        'WHITE FIT', best.x, 'chi2', 2 * best.cost, 'n', len(fit.t), 'events', fit.ng, flush=True
    )
    noise = estimate_beta(fit, best.x)
    for s, r in noise.items():
        fit.err[fit.sec == s] *= r['beta']
    fit.make_projection()
    best = fit.optimize(best.x)
    print('BETA', json.dumps(noise), flush=True)
    print('INFLATED FIT', best.x, fit.derived(best.x[None, :]), flush=True)
    rng = np.random.default_rng(20261121)
    nw = 40
    scales = np.array([0.003, 0.06, 0.0007, 0.10, 0.007])
    starts = best.x + rng.normal(size=(nw, 5)) * scales
    starts = np.clip(starts, fit.bounds[0] + 1e-5, fit.bounds[1] - 1e-5)
    sampler = emcee.EnsembleSampler(nw, 5, fit.logp)
    sampler.random_state = np.random.RandomState(20261121).get_state()
    began = time.time()
    for i, _ in enumerate(sampler.sample(starts, iterations=args.steps)):
        if (i + 1) % 1000 == 0:
            print(f'MCMC {i + 1}/{args.steps}; {time.time() - began:.1f} s', flush=True)
    burn = args.steps // 3
    chain = sampler.get_chain(discard=burn, thin=10, flat=True)
    full = sampler.get_chain(discard=burn)
    derived = fit.derived(chain)
    tau = sampler.get_autocorr_time(tol=0)
    np.savez_compressed(
        OUT / 'posterior.npz',
        chain=chain,
        full_chain=full,
        best=best.x,
        err=fit.err,
        t=fit.t,
        flux=fit.y,
        sector=fit.sec,
        cycles=fit.cycles,
    )
    report = dict(
        method='Exact batman circular transit, free duration and impact; local additive linear baselines; empirical sector white noise with measured time-binning beta',
        limb_darkening=fit.ld,
        pivot_cycle=fit.pivot,
        pivot_guess_btjd=fit.tguess,
        parameters={k: quant(v) for k, v in derived.items()},
        epoch_bjd_tdb=quant(derived['epoch_btjd'] + 2457000),
        correlation_period_epoch=float(
            np.corrcoef(derived['period'], derived['epoch_btjd'])[0, 1]
        ),
        covariance_period_epoch=np.cov(
            np.array([derived['period'], derived['epoch_btjd']])
        ).tolist(),
        white_sigma=fit.noise,
        noise_inflation=noise,
        n_points=len(fit.t),
        n_events=fit.ng,
        events=fit.events,
        chi2=float(2 * best.cost),
        mcmc=dict(
            walkers=nw,
            steps=args.steps,
            burn=burn,
            thin=10,
            acceptance=float(np.mean(sampler.acceptance_fraction)),
            tau=tau.tolist(),
            postburn_lengths_in_tau=((args.steps - burn) / tau).tolist(),
        ),
        comparison=dict(
            reported_btjd=1387.258,
            reported_sigma_days=0.008,
            difference_minutes=float((np.median(derived['epoch_btjd']) - 1387.258) * 1440),
        ),
        bounds=tuple(v.tolist() for v in fit.bounds),
    )
    (OUT / 'fit_result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report['parameters'], indent=2), flush=True)
    plot_fit(fit, best.x, chain)


if __name__ == '__main__':
    main()

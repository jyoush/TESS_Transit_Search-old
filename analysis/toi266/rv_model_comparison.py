"""Two planets against three in the public velocities, with RadVel (Fulton et al. 2018).

Fits the 94 HIRES and 26 ESPRESSO velocities with planets b and c, then again with the
5.84-day candidate added at the period and transit time of the TESS fit (output/fit.json),
and compares the fits by BIC and AIC. Says how often the same comparison at other periods
and phases does as well, what a signal of the K a 3 Earth-mass planet has at the candidate's
period would give, and what mass the velocities allow. Reads rv/*.csv and output/fit.json; needs radvel (see README).
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import radvel
from radvel.mcmc import mcmc
from radvel.utils import Msini

HERE = Path(__file__).parent
BTJD = 2457000.0
TIME_BASE = 2300.0  # BTJD, near the middle of the velocities
STAR_MASS = (0.91, 0.06)  # solar masses, Akana Murphy et al. 2023
EARTHLIKE_MASS = 3.0  # Earth masses, a 1.34 Earth-radius planet of Earth's composition
# Period (d) and transit time (BTJD) of b and c, the ephemerides radial_velocity.py uses
KNOWN = {"b": (10.751014, 1393.0855), "c": (19.60562, 1398.2869)}
INSTRUMENTS = ("hires", "espresso")
CONTROL_PERIODS = (4.0, 8.0)  # days
CONTROL_GAP = 0.1  # days either side of the candidate left out of the controls


def candidate():
    """Period and first transit time (BTJD) of the candidate from the TESS fit."""
    fit = json.loads((HERE / "output" / "fit.json").read_text())["density prior"]
    return fit["P"][0], fit["T0_first"][0]


def velocities():
    """Times (BTJD), velocities and errors (m/s) and the instrument of each point."""
    frames = []
    for name, file in zip(INSTRUMENTS, ("hires_polanski2024.csv", "espresso_dace.csv")):
        frame = pd.read_csv(HERE / "rv" / file)
        frames.append(
            pd.DataFrame(
                {
                    "t": frame.bjd - BTJD,
                    "rv": frame.rv_ms - frame.rv_ms.median(),
                    "err": frame.rv_err_ms,
                    "tel": name,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def posterior(
    data, planets, trend=False, eccentric=(), free_time=(), positive=(), period_bounds=None
):
    """A RadVel posterior for planets given as (period, transit time) in order.

    Periods and transit times are held fixed and orbits circular, except the planets
    (numbered from 1) in `free_time`, `period_bounds` and `eccentric`;
    `positive` keeps their K above zero.
    """
    period_bounds = period_bounds or {}
    params = radvel.Parameters(len(planets), basis="per tc secosw sesinw k")
    for i, (period, epoch) in enumerate(planets, 1):
        epoch += round((TIME_BASE - epoch) / period) * period
        params[f"per{i}"] = radvel.Parameter(value=period, vary=i in period_bounds)
        params[f"tc{i}"] = radvel.Parameter(value=epoch, vary=i in free_time)
        params[f"secosw{i}"] = radvel.Parameter(value=0.0, vary=i in eccentric)
        params[f"sesinw{i}"] = radvel.Parameter(value=0.0, vary=i in eccentric)
        params[f"k{i}"] = radvel.Parameter(value=1.0)
    params["dvdt"] = radvel.Parameter(value=0.0, vary=trend)
    params["curv"] = radvel.Parameter(value=0.0, vary=False)
    model = radvel.RVModel(params, time_base=TIME_BASE)
    likes = []
    for tel in data.tel.unique():
        d = data[data.tel == tel]
        like = radvel.likelihood.RVLikelihood(
            model, d.t.to_numpy(), d.rv.to_numpy(), d.err.to_numpy(), suffix="_" + tel
        )
        like.params["gamma_" + tel] = radvel.Parameter(value=0.0)
        like.params["jit_" + tel] = radvel.Parameter(value=2.0)
        likes.append(like)
    post = radvel.posterior.Posterior(radvel.likelihood.CompositeLikelihood(likes))
    for tel in data.tel.unique():
        post.priors.append(radvel.prior.HardBounds("jit_" + tel, 0.0, 20.0))
    for i in eccentric:
        post.priors.append(radvel.prior.EccentricityPrior([i], upperlims=0.6))
    for i, bounds in period_bounds.items():
        post.priors.append(radvel.prior.HardBounds(f"per{i}", *bounds))
    for i in free_time:
        period, epoch = planets[i - 1][0], params[f"tc{i}"].value
        post.priors.append(
            radvel.prior.HardBounds(f"tc{i}", epoch - period / 2, epoch + period / 2)
        )
    for i in positive:
        post.priors.append(radvel.prior.HardBounds(f"k{i}", 0.0, 20.0))
    return post


def best(post):
    """The maximum-likelihood fit and its information criteria."""
    post = radvel.fitting.maxlike_fitting(post, verbose=False)
    like = post.likelihood
    n, k, lnl = len(like.y), len(like.get_vary_params()), like.logprob()
    values = {name: float(post.params[name].value) for name in post.name_vary_params()}
    for name in values:
        if name.startswith("jit"):
            values[name] = abs(values[name])
    return dict(
        n=n,
        free=k,
        lnL=float(lnl),
        bic=float(like.bic()),
        aic=float(2 * k - 2 * lnl),
        aicc=float(like.aic()),
        rms=float(np.std(like.residuals())),
        values=values,
    )


def compare(data, third, **options):
    """Two-planet and three-planet fits and the change the third planet makes."""
    two = best(posterior(data, list(KNOWN.values()), **options))
    three = best(posterior(data, [*KNOWN.values(), third], **options))
    change = {name: three[name] - two[name] for name in ("bic", "aic", "aicc", "lnL", "rms")}
    return dict(two=two, three=three, change=change)


def trials(data, rng, count, inject=0.0):
    """The BIC change and fitted K of a third planet at random other periods and phases.

    With `inject`, a circular signal of that K (m/s) is first added at the trial ephemeris.
    K is the same at every trial period: the periods stand in for other samplings of the
    noise, not for other planets, so the mass it corresponds to is that at the candidate's period.
    """
    out = []
    while len(out) < count:
        period = rng.uniform(*CONTROL_PERIODS)
        if abs(period - candidate()[0]) < CONTROL_GAP:
            continue
        epoch = TIME_BASE + rng.uniform(0, period)
        d = data.copy()
        d["rv"] = d.rv - inject * np.sin(2 * np.pi * (d.t - epoch) / period)
        result = compare(d, (period, epoch))
        out.append(
            (result["change"]["bic"], result["change"]["aic"], result["three"]["values"]["k3"])
        )
    return np.array(out)


def chains(post, steps, seed):
    """Posterior samples from RadVel's MCMC."""
    np.random.seed(seed)
    post = radvel.fitting.maxlike_fitting(post, verbose=False)
    return mcmc(post, nwalkers=50, nrun=steps, ensembles=4, serial=True, headless=True)


def interval(x):
    low, mid, high = np.percentile(x, [15.87, 50, 84.13])
    return [float(mid), float(mid - low), float(high - mid)]


def mass(k, period, rng):
    """Mass in Earth masses for K draws, with the stellar mass uncertainty; sin i is 1 to 0.1%."""
    return Msini(k, period, rng.normal(*STAR_MASS, len(k)), 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--trials", type=int, default=1000, help="control and injected ephemerides"
    )
    parser.add_argument("--steps", type=int, default=10000, help="MCMC steps per walker")
    parser.add_argument("--seed", type=int, default=266)
    parser.add_argument(
        "--output",
        default=str(HERE / "output" / "rv_model_comparison.json"),
        help="JSON report; the figure goes beside it with the suffix .png",
    )
    args = parser.parse_args()
    report = Path(args.output)
    if report.suffix.lower() == ".png":
        parser.error("--output is the JSON report and cannot end in .png, the figure's suffix")
    rng = np.random.default_rng(args.seed)
    data, third = velocities(), candidate()
    planets = [*KNOWN.values(), third]
    out = dict(
        radvel=version("radvel"),
        candidate=dict(period=third[0], transit_time_btjd=third[1]),
        points={tel: int((data.tel == tel).sum()) for tel in INSTRUMENTS},
    )

    out["fits"] = {
        "circular": compare(data, third),
        "linear trend": compare(data, third, trend=True),
        "b and c eccentric": compare(data, third, eccentric=(1, 2)),
        "HIRES alone": compare(data[data.tel == "hires"], third),
        "ESPRESSO alone": compare(data[data.tel == "espresso"], third),
    }
    main_fit = out["fits"]["circular"]
    free = best(posterior(data, planets, free_time=(3,)))
    out["free transit time"] = dict(
        fit=free,
        change={n: free[n] - main_fit["two"][n] for n in ("bic", "aic", "aicc")},
        phase_offset_cycles=float((free["values"]["tc3"] - third[1]) / third[0] % 1),
    )
    for name, fit in out["fits"].items():
        c = fit["change"]
        print(
            f"{name}: K3 {fit['three']['values']['k3']:.2f} m/s, BIC {c['bic']:+.2f}, "
            f"AIC {c['aic']:+.2f}, AICc {c['aicc']:+.2f} (three minus two planets)"
        )

    control = trials(data, rng, args.trials)
    seen = main_fit["change"]["bic"]
    good = (control[:, 0] <= seen) & (control[:, 2] > 0)
    injected = trials(data, rng, args.trials, inject=radvel_k(EARTHLIKE_MASS, third[0]))
    out["controls"] = dict(
        count=args.trials,
        periods=CONTROL_PERIODS,
        as_good_as_candidate=float(good.mean()),
        bic_change_percentiles=dict(
            zip(("5", "50", "95"), np.percentile(control[:, 0], [5, 50, 95]).tolist())
        ),
    )
    out["injected"] = dict(
        count=args.trials,
        mass_earth=EARTHLIKE_MASS,
        k=radvel_k(EARTHLIKE_MASS, third[0]),
        bic_change_percentiles=dict(
            zip(("5", "50", "95"), np.percentile(injected[:, 0], [5, 50, 95]).tolist())
        ),
        bic_prefers_three=float((injected[:, 0] < 0).mean()),
        bic_strongly_prefers_three=float((injected[:, 0] < -10).mean()),
        aic_prefers_three=float((injected[:, 1] < 0).mean()),
        as_weak_as_candidate=float((injected[:, 0] >= seen).mean()),
    )
    print(
        f"controls: {good.mean():.1%} of {args.trials} do as well as the candidate; "
        f"injected K {out['injected']['k']:.2f} m/s ({EARTHLIKE_MASS:g} Earth masses at the "
        f"candidate's period): BIC prefers three planets in "
        f"{out['injected']['bic_prefers_three']:.1%}"
    )

    signed = chains(posterior(data, planets), args.steps, args.seed)
    limited = chains(posterior(data, planets, positive=(3,)), args.steps, args.seed + 1)
    k = limited["k3"].to_numpy()
    m = mass(k, third[0], rng)
    out["posterior"] = dict(
        samples=len(limited),
        k_any_sign=interval(signed["k3"]),
        k_above_zero=float((signed["k3"] > 0).mean()),
        k_b=interval(signed["k1"]),
        k_c=interval(signed["k2"]),
        mass_b=interval(mass(signed["k1"].to_numpy(), KNOWN["b"][0], rng)),
        mass_c=interval(mass(signed["k2"].to_numpy(), KNOWN["c"][0], rng)),
        k_limit_95=float(np.percentile(k, 95)),
        k_limit_997=float(np.percentile(k, 99.73)),
        mass_limit_95=float(np.percentile(m, 95)),
        mass_limit_997=float(np.percentile(m, 99.73)),
        mass_positive_k=interval(m),
    )
    p = out["posterior"]
    print(
        f"K3 {p['k_any_sign'][0]:.2f} -{p['k_any_sign'][1]:.2f} +{p['k_any_sign'][2]:.2f} m/s; "
        f"with K3 >= 0: K < {p['k_limit_95']:.2f} m/s and mass < {p['mass_limit_95']:.1f} Earth (95%)"
    )
    report.write_text(json.dumps(out, indent=1))
    figure(data, third, out, control, injected, report.with_suffix(".png"))


def figure(data, third, out, control, injected, path):
    """Residuals of the two-planet fit folded on the candidate, and the BIC changes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    post = radvel.fitting.maxlike_fitting(posterior(data, list(KNOWN.values())), verbose=False)
    resid = post.likelihood.residuals()
    jitter = data.tel.map(lambda tel: post.params["jit_" + tel].value).to_numpy()
    sigma = np.hypot(data.err.to_numpy(), jitter)
    phase = ((data.t.to_numpy() - third[1]) / third[0] + 0.5) % 1 - 0.5
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for tel, colour in zip(INSTRUMENTS, ("0.7", "tab:blue")):
        m = (data.tel == tel).to_numpy()
        left.errorbar(
            phase[m],
            resid[m],
            sigma[m],
            fmt=".",
            color=colour,
            alpha=0.6,
            lw=0.6,
            label=f"{tel.upper()} ({m.sum()})",
        )
    edges = np.linspace(-0.5, 0.5, 9)
    which = np.digitize(phase, edges) - 1
    w = 1 / sigma**2
    mean = [np.sum(w[which == b] * resid[which == b]) / w[which == b].sum() for b in range(8)]
    error = [w[which == b].sum() ** -0.5 for b in range(8)]
    left.errorbar((edges[:-1] + edges[1:]) / 2, mean, error, fmt="ks", capsize=3, label="binned")
    x = np.linspace(-0.5, 0.5, 200)
    p = out["posterior"]
    for k, style, label in (
        (p["k_any_sign"][0], "r-", "best fit"),
        (p["k_limit_95"], "r--", "95% limit"),
        (out["injected"]["k"], "g:", f"{EARTHLIKE_MASS:g} Earth masses"),
    ):
        left.plot(x, -k * np.sin(2 * np.pi * x), style, label=f"{label}, K = {k:.2f} m/s")
    left.set(
        xlabel=f"Phase at {third[0]:.4f} d (0 = predicted transit)",
        ylim=(-8, 8),
        ylabel="Velocity after removing b and c (m/s)",
        title="Unconfirmed 5.84-day candidate",
    )
    left.legend(fontsize=7, ncol=2)
    bins = np.linspace(-30, 6, 37)
    right.hist(control[:, 0], bins, alpha=0.6, label="other periods and phases (no planet added)")
    right.hist(
        injected[:, 0],
        bins,
        alpha=0.6,
        label=f"same, with K = {out['injected']['k']:.2f} m/s added "
        f"({EARTHLIKE_MASS:g} Earth masses at {third[0]:.2f} d)",
    )
    right.axvline(out["fits"]["circular"]["change"]["bic"], color="r", label="candidate")
    right.set(xlabel="BIC, three planets minus two (negative favours three)", ylabel="Trials")
    right.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def radvel_k(mass_earth, period):
    """K in m/s of a circular, edge-on planet of this mass on this star."""
    return float(mass_earth / Msini(1.0, period, STAR_MASS[0], 0.0))


if __name__ == "__main__":
    main()

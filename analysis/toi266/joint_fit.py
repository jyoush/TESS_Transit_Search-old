"""Joint fit of planets b and c and the 5.84-day signal with a Gaussian-process noise model.

The other steps hide the transits of b and c and divide out a smooth trend before measuring the
5.84-day signal. Here nothing is hidden and nothing is divided out: the three transit models, a
flux level for each sector and a correlated-noise model for each sector are fitted together to
all the PDCSAP cadences in toi266.npz. Run the steps in this order:

  python joint_fit.py best      best fits with and without the signal, tests at other phases
  python joint_fit.py sample    posterior of the three-planet fit (emcee, 90 minutes on 8 cores)
  python joint_fit.py figure    output/joint_fit.png

--output names the fit's JSON file; its samples and figure take their names from it.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import batman
import celerite2
import numpy as np
from celerite2 import terms
from scipy.optimize import minimize

HERE = Path(__file__).parent
SECTORS, TIME, FLUX, ERR = [], [], [], []  # one entry per sector, filled by use()

U = [0.40, 0.22]  # quadratic limb darkening, as in transit_fit.py
DENSITY = (1.06, 0.15)  # solar; from the published mass and radius, as in transit_fit.py
# Starting ephemerides: period, a mid-transit time near the middle of the data (BTJD),
# radius ratio. b and c from transit_tests.py, the signal from output/fit.json.
START = {
    "b": (10.75111, 2844.4856, 0.024),
    "c": (19.60535, 2849.0870, 0.024),
    "candidate": (5.839278, 3139.0411, 0.0130),
}
BOX = (5.83924, 1387.27, 2.208 / 24)  # period, epoch and width of the search's box (common.py)
HALF_WIDTH = {"b": (0.01, 0.3, 0.1), "c": (0.02, 0.3, 0.1), "candidate": (0.02, 0.3, 0.05)}
PLANET = ("period", "t0", "k", "b", "density")
# Each sector has a flux level, a factor on the quoted errors, and one or two correlated-noise
# terms, each with an amplitude (sigma, in flux) and a timescale (rho, in days).
NOISE = ("level", "ln_error_scale", "ln_sigma", "ln_rho", "ln_sigma_short", "ln_rho_short")
NOISE_START = (0.0, 0.0, np.log(1.5e-4), np.log(1.0), np.log(5e-5), np.log(0.1))
NOISE_LOW = (-5e-3, np.log(0.5), np.log(1e-6), np.log(0.01), np.log(1e-6), np.log(0.01))
NOISE_HIGH = (5e-3, np.log(2.0), np.log(5e-3), np.log(30.0), np.log(5e-3), np.log(30.0))
KERNEL = "two"  # "two": a slow and a fast term; "sho" and "matern": a single term

_shapes = {}


def use(time, flux, err, sector, kernel="two"):
    """Set the light curve and the noise model that every function below works on."""
    global KERNEL
    KERNEL = kernel
    _shapes.clear()
    SECTORS[:] = [int(s) for s in np.unique(sector)]
    rows = [sector == s for s in SECTORS]
    TIME[:] = [np.asarray(time[m], dtype=float) for m in rows]
    FLUX[:] = [np.asarray(flux[m], dtype=float) for m in rows]
    ERR[:] = [np.asarray(err[m], dtype=float) for m in rows]


def load(kernel="two"):
    """Read toi266.npz. Also run once in each worker process of the sampler."""
    data = np.load(HERE / "toi266.npz")
    use(data["time"], data["flux"], data["err"], data["sector"], kernel)


def noise_size():
    return 6 if KERNEL == "two" else 4


def noise_of(theta, planets, sector):
    first = 5 * len(planets) + noise_size() * sector
    return theta[first : first + noise_size()]


def names(planets):
    return [f"{p}_{n}" for p in planets for n in PLANET] + [
        f"s{s}_{n}" for s in SECTORS for n in NOISE[: noise_size()]
    ]


def start(planets):
    theta = []
    for p in planets:
        theta += [START[p][0], START[p][1], START[p][2], 0.3, DENSITY[0]]
    return np.array(theta + list(NOISE_START[: noise_size()]) * len(SECTORS))


def transit(sector, period, t0, k, b, density):
    """Flux of the star during the transits of one planet on a circular orbit, minus one."""
    a = 4.2066 * period ** (2 / 3) * density ** (1 / 3)
    p = batman.TransitParams()
    p.per, p.t0, p.rp, p.a, p.inc = period, t0, k, a, np.degrees(np.arccos(b / a))
    p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, U, "quadratic"
    if sector not in _shapes:
        _shapes[sector] = batman.TransitModel(p, TIME[sector])
    return _shapes[sector].light_curve(p) - 1


def kernel(noise):
    """Covariance of the correlated noise from one sector's noise parameters.

    "two" adds two critically damped oscillators: a slow one (rotation, and what the PDCSAP
    correction leaves) and a fast one (granulation and other noise of hours).
    """
    sigma, rho = np.exp(noise[2:])[0::2], np.exp(noise[2:])[1::2]
    if KERNEL == "matern":
        return terms.Matern32Term(sigma=sigma[0], rho=rho[0])
    slow = terms.SHOTerm(sigma=sigma[0], rho=rho[0], Q=1 / np.sqrt(2))
    if KERNEL == "sho":
        return slow
    return slow + terms.SHOTerm(sigma=sigma[1], rho=rho[1], Q=1 / np.sqrt(2))


def noise_model(sector, noise):
    gp = celerite2.GaussianProcess(kernel(noise), mean=0.0)
    gp.compute(TIME[sector], diag=(ERR[sector] * np.exp(noise[1])) ** 2, quiet=True)
    return gp


def log_prior(theta, planets):
    lp = 0.0
    for i, p in enumerate(planets):
        period, t0, k, b, density = theta[5 * i : 5 * i + 5]
        dp, dt, kmax = HALF_WIDTH[p]
        if not (
            abs(period - START[p][0]) < dp
            and abs(t0 - START[p][1]) < dt
            and 0 < k < kmax
            and 0 <= b < 1 + k
            and 0.02 < density < 30
        ):
            return -np.inf
        lp += -0.5 * ((density - DENSITY[0]) / DENSITY[1]) ** 2
    size = noise_size()
    noise = theta[5 * len(planets) :].reshape(len(SECTORS), size)
    if np.any(noise <= NOISE_LOW[:size]) or np.any(noise >= NOISE_HIGH[:size]):
        return -np.inf
    if size == 6 and np.any(noise[:, 5] >= noise[:, 3]):  # the fast term is the faster one
        return -np.inf
    return lp


def residual(theta, planets, sector):
    """Flux of one sector minus the transits and its level."""
    out = FLUX[sector] - 1 - noise_of(theta, planets, sector)[0]
    for i in range(len(planets)):
        out = out - transit(sector, *theta[5 * i : 5 * i + 5])
    return out


def log_likelihood(theta, planets, sectors=None):
    total = 0.0
    for s in range(len(SECTORS)) if sectors is None else sectors:
        total += noise_model(s, noise_of(theta, planets, s)).log_likelihood(
            residual(theta, planets, s)
        )
    return total


def log_posterior(theta, planets, sectors=None):
    lp = log_prior(theta, planets)
    if not np.isfinite(lp):
        return -np.inf
    value = lp + log_likelihood(theta, planets, sectors)
    return value if np.isfinite(value) else -np.inf


def best_fit(planets, theta=None, rounds=12):
    """Highest posterior point, found a block at a time: each sector's noise, each planet."""
    theta = start(planets) if theta is None else np.array(theta, dtype=float)
    size = noise_size()
    scale = np.array(
        [2e-5, 3e-3, 1e-3, 0.1, 0.05] * len(planets)
        + [3e-5, 0.02, 0.2, 0.3, 0.2, 0.3][:size] * len(SECTORS)
    )
    blocks = [
        (slice(5 * len(planets) + size * s, 5 * len(planets) + size * (s + 1)), [s])
        for s in range(len(SECTORS))
    ]
    blocks += [(slice(5 * i, 5 * i + 5), None) for i in range(len(planets))]
    last = -np.inf
    for round_ in range(rounds):
        for block, sectors in blocks:

            def cost(x):
                trial = theta.copy()
                trial[block] = theta[block] + x * scale[block]
                return -log_posterior(trial, planets, sectors)

            if round_ == 0 and sectors is None:
                # A planet's period and time can have more than one peak: look around first.
                grid = [
                    (cost(np.array([i, j, 0, 0, 0])), i, j)
                    for i in range(-15, 16)
                    for j in np.arange(-5, 5.1, 0.5)
                ]
                _, i, j = min(grid)
                theta[block] = theta[block] + np.array([i, j, 0, 0, 0]) * scale[block]
            n = block.stop - block.start
            found = minimize(
                cost,
                np.zeros(n),
                method="Nelder-Mead",
                options=dict(
                    xatol=1e-3,
                    fatol=1e-3,
                    maxiter=3000,
                    initial_simplex=np.vstack([np.zeros(n), np.eye(n)]),
                ),
            )
            theta[block] = theta[block] + found.x * scale[block]
        value = log_posterior(theta, planets)
        print(planets, "log posterior %.3f" % value, flush=True)
        if value - last < 0.02:
            break
        last = value
    return theta


def depth_ppm(k, b):
    """Dip at mid-transit of a limb-darkened star (small planet), in ppm."""
    mu = np.sqrt(np.clip(1 - np.minimum(b, 1 - 1e-6) ** 2, 0, 1))
    return 1e6 * k**2 * (1 - U[0] * (1 - mu) - U[1] * (1 - mu) ** 2) / (1 - U[0] / 3 - U[1] / 6)


def duration_hours(period, k, b, density):
    a = 4.2066 * period ** (2 / 3) * density ** (1 / 3)
    chord = np.sqrt(np.clip((1 + k) ** 2 - b**2, 0, None))
    x = chord / a / np.sqrt(np.clip(1 - (b / a) ** 2, 1e-9, None))
    return 24 * period / np.pi * np.arcsin(np.clip(x, -1, 1))


def box_depth(theta, planets, period, epoch, duration, sign=1):
    """Depth of a box-shaped dip and its error under the fitted noise model.

    Generalised least squares on what is left after the fitted planets: the box and a level
    for each sector are solved together, with the noise model's covariance for each sector.
    """
    top, bottom = 0.0, 0.0
    for s in range(len(SECTORS)):
        gp = noise_model(s, noise_of(theta, planets, s))
        inside = np.abs((TIME[s] - epoch + period / 2) % period - period / 2) < duration / 2
        if not inside.any():
            continue
        columns = np.column_stack([-inside.astype(float), np.ones(len(inside))])
        weighted = gp.apply_inverse(columns)
        y = sign * residual(theta, planets, s)
        normal, right = columns.T @ weighted, weighted.T @ y
        # take the level out of the box column
        top += right[0] - normal[0, 1] * right[1] / normal[1, 1]
        bottom += normal[0, 0] - normal[0, 1] ** 2 / normal[1, 1]
    return 1e6 * top / bottom, 1e6 / np.sqrt(bottom)


def calibrated(theta, planets, period, epoch, duration, shifts, sign=1):
    """A dip's depth over its error, and the scatter of the same number at other phases."""
    depth, error = box_depth(theta, planets, period, epoch, duration, sign)
    other = []
    for x in shifts:
        d, e = box_depth(theta, planets, period, epoch + x * period, duration, sign)
        other.append(d / e)
    other = np.array(other)
    return dict(
        period=period,
        hours=duration * 24,
        depth_ppm=depth,
        error_ppm=error,
        snr=depth / error,
        other_phases_sd=float(other.std()),
        other_phases_max=float(other.max()),
        sigma=depth / error / float(other.std()),
    )


def run_best(args):
    out = {"kernel": KERNEL, "cadences": int(sum(len(t) for t in TIME))}
    fits = {}
    for label, planets in (
        ("three planets", ("b", "c", "candidate")),
        ("two planets", ("b", "c")),
    ):
        theta = best_fit(planets)
        if label == "two planets":
            # A sector's noise model can have two peaks. Start again from the three-planet
            # answer too, so that the model without the signal is not held back by its start.
            again = best_fit(planets, np.delete(fits["three planets"], slice(10, 15)))
            theta = max(theta, again, key=lambda x: log_posterior(x, planets))
        fits[label] = theta
        out[label] = dict(
            parameters=dict(zip(names(planets), theta.tolist())),
            log_likelihood=float(log_likelihood(theta, planets)),
            log_posterior=float(log_posterior(theta, planets)),
            free_parameters=len(theta),
        )
    two, three = out["two planets"], out["three planets"]
    gain = three["log_likelihood"] - two["log_likelihood"]
    extra = three["free_parameters"] - two["free_parameters"]
    cand = fits["three planets"][10:15]
    out["comparison"] = dict(
        log_likelihood_gain=gain,
        delta_chi2_equivalent=2 * gain,
        delta_bic=extra * np.log(out["cadences"]) - 2 * gain,
        delta_aic=2 * extra - 2 * gain,
        depth_ppm=float(depth_ppm(cand[2], cand[3])),
        duration_hours=float(duration_hours(cand[0], cand[2], cand[3], cand[4])),
    )
    # The same box test the README applies to the detrended light curve, here on the light
    # curve minus b and c with the noise model of the two-planet fit.
    theta, planets = fits["two planets"], ("b", "c")
    rivals = json.load(open(HERE / "output/null.json"))
    tests = {"candidate": calibrated(theta, planets, *BOX, np.linspace(0.06, 0.94, 45))}
    for name, sign in (("real", 1), ("inverted", -1)):
        rows = sorted(rivals[name], key=lambda r: -r[3])[:4]
        tests[name] = [
            calibrated(theta, planets, r[0], r[5], r[1] / 24, np.linspace(0.1, 0.9, 17), sign)
            for r in rows
        ]
    out["box_tests"] = tests
    json.dump(out, open(HERE / args.output, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("comparison", "box_tests")}, indent=1))


def chain_file(args, ending):
    """Samples go beside this script, named after the fit they belong to."""
    return HERE / (Path(args.output).stem + ending)


def run_sample(args):
    import emcee

    planets = ("b", "c", "candidate")
    saved = json.load(open(HERE / args.output))
    centre = np.array(list(saved["three planets"]["parameters"].values()))
    spread = np.array(
        [1e-5, 1e-3, 5e-4, 0.05, 0.03] * 3
        + [5e-6, 0.003, 0.05, 0.05, 0.05, 0.05][: noise_size()] * len(SECTORS)
    )
    rng = np.random.default_rng(42)
    p0 = np.empty((args.walkers, len(centre)))
    for w in range(args.walkers):  # a noise parameter can sit at the edge of its range
        while True:
            p0[w] = centre + rng.normal(0, 1, len(centre)) * spread
            p0[w, 3:15:5] = np.abs(p0[w, 3:15:5])
            if np.isfinite(log_prior(p0[w], planets)):
                break
    with Pool(args.processes, initializer=load, initargs=(KERNEL,)) as pool:
        sampler = emcee.EnsembleSampler(
            args.walkers,
            len(centre),
            log_posterior,
            args=(planets,),
            pool=pool,
            moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)],
        )
        for _ in sampler.sample(p0, iterations=args.steps):
            if sampler.iteration % 250 == 0:
                print(
                    sampler.iteration,
                    "acceptance %.2f" % sampler.acceptance_fraction.mean(),
                    "best %.2f" % sampler.get_log_prob()[-1].max(),
                    flush=True,
                )
                np.save(chain_file(args, "_chain_full.npy"), sampler.get_chain())
    burn = args.steps // 3
    tau = sampler.get_autocorr_time(discard=burn, tol=0)
    chain = sampler.get_chain(discard=burn, thin=10, flat=True)
    np.save(chain_file(args, "_chain.npy"), chain)

    def quantiles(x):
        low, mid, high = np.percentile(x, [16, 50, 84])
        return [float(mid), float(mid - low), float(high - mid)]

    posterior = {n: quantiles(chain[:, i]) for i, n in enumerate(names(planets))}
    rng = np.random.default_rng(1)
    for i, p in enumerate(planets):
        period, t0, k, b, density = chain[:, 5 * i : 5 * i + 5].T
        depth = depth_ppm(k, b)
        posterior[p + "_depth_ppm"] = quantiles(depth)
        posterior[p + "_duration_hours"] = quantiles(duration_hours(period, k, b, density))
        posterior[p + "_radius_earth"] = quantiles(k * rng.normal(0.95, 0.04, len(k)) * 109.2)
        posterior[p + "_k_over_error"] = float(np.median(k) / np.std(k))
        posterior[p + "_depth_over_error"] = float(np.median(depth) / np.std(depth))
    posterior["candidate_t0_first"] = quantiles(chain[:, 11] - 300 * chain[:, 10])
    posterior["candidate_b_upper95"] = float(np.percentile(chain[:, 13], 95))
    saved["posterior"] = posterior
    saved["sampling"] = dict(
        walkers=args.walkers,
        steps=args.steps,
        discarded=burn,
        autocorrelation_max=float(np.nanmax(tau)),
        acceptance=float(sampler.acceptance_fraction.mean()),
    )
    json.dump(saved, open(HERE / args.output, "w"), indent=1)
    print(json.dumps({k: v for k, v in posterior.items() if not k.startswith("s")}, indent=1))
    print(saved["sampling"])


def run_figure(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved = json.load(open(HERE / args.output))
    planets = ("b", "c", "candidate")
    theta = np.array(list(saved["three planets"]["parameters"].values()))
    left = [residual(theta, planets, s) for s in range(len(SECTORS))]
    smooth = [
        noise_model(s, noise_of(theta, planets, s)).predict(left[s]) for s in range(len(SECTORS))
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for i, (ax, p) in enumerate(zip(axes, planets)):
        period, t0 = theta[5 * i], theta[5 * i + 1]
        hours = np.concatenate([((t - t0 + period / 2) % period - period / 2) * 24 for t in TIME])
        flux = np.concatenate(
            [
                left[s] - smooth[s] + transit(s, *theta[5 * i : 5 * i + 5])
                for s in range(len(SECTORS))
            ]
        )
        model = np.concatenate(
            [transit(s, *theta[5 * i : 5 * i + 5]) for s in range(len(SECTORS))]
        )
        edges = np.linspace(-9, 9, 37)
        which = np.digitize(hours, edges) - 1
        bins = [which == j for j in range(len(edges) - 1)]
        ax.errorbar(
            (edges[:-1] + edges[1:]) / 2,
            [flux[m].mean() * 1e6 for m in bins],
            yerr=[flux[m].std() / np.sqrt(m.sum()) * 1e6 for m in bins],
            fmt="o",
            ms=4,
            color="#1d3557",
            lw=1,
        )
        near = np.abs(hours) < 9
        order = np.argsort(hours[near])
        ax.plot(hours[near][order], model[near][order] * 1e6, color="#e63946", lw=2)
        ax.axhline(0, color="0.7", lw=0.8)
        label = "5.84-day candidate" if p == "candidate" else f"Planet {p}"
        ax.set(xlabel="Hours from mid-transit", ylabel="Brightness change (ppm)")
        ax.set_title(
            f"{label}, {period:.3f} d: joint fit (30-min bins),\n"
            "noise model and the other two signals taken out",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig((HERE / args.output).with_suffix(".png"), dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("best", "sample", "figure"))
    parser.add_argument(
        "--kernel",
        choices=("two", "sho", "matern"),
        help="noise model of best: two damped oscillators (slow and fast, "
        "the default), one, or one Matern-3/2 term",
    )
    parser.add_argument("--output", default="output/joint_fit.json")
    parser.add_argument("--walkers", type=int, default=96)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    if Path(args.output).suffix != ".json":  # the figure is the same name ending in .png
        parser.error("--output must end in .json")
    if args.step == "best":
        kernel_name = args.kernel or "two"
    else:  # sample and figure go on from a saved fit, with the noise model it was made with
        kernel_name = json.load(open(HERE / args.output))["kernel"]
        if args.kernel not in (None, kernel_name):
            parser.error(f"{args.output} was fitted with --kernel {kernel_name}")
    load(kernel_name)
    {"best": run_best, "sample": run_sample, "figure": run_figure}[args.step](args)


if __name__ == "__main__":
    main()

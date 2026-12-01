import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import DEFAULT, NOISE_LEVELS
from src.simulate import ideal_flux, simulate


def save(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / name, dpi=180)
    plt.close(fig)


def make_figures(output, demo, summary):
    t, flux, err, candidate = demo
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, sigma in zip(axes, (0.003, NOISE_LEVELS[-1])):
        times, values, _ = simulate(sigma, seed=42)
        ax.scatter(times, values, s=3, alpha=0.5, label=f"Gaussian noise σ={sigma}")
        ax.plot(times, ideal_flux(times), color="black", lw=1, label="Ideal transit")
        ax.set_ylabel("Normalised brightness")
        ax.legend(loc="lower right")
    axes[-1].set_xlabel("Time (days)")
    fig.suptitle("Repeated 1% transits in 30 days of observations (seed 42)")
    save(fig, output, "light_curve.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(candidate.periodogram.period, candidate.periodogram.power, lw=0.8)
    ax.axvline(DEFAULT.period, color="black", ls="--", label="True period (evaluation only)")
    ax.axvline(candidate.period, color="tab:red", ls=":", label=f"Detected {candidate.period:.4f} d")
    ax.set(xlabel="Candidate period (days)", ylabel="BLS SNR score", title="Blind BLS search, σ=0.003")
    ax.legend()
    save(fig, output, "periodogram.png")

    phase = ((t - candidate.epoch + candidate.period / 2) % candidate.period) - candidate.period / 2
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(phase, flux, s=7, alpha=0.45)
    ax.set(xlabel="Time relative to predicted mid-transit (days)", ylabel="Normalised brightness",
           title="Folded using detected period and epoch only")
    save(fig, output, "folded_transit.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    for column, label in (("recovery_rate", "Period recovery"), ("detection_rate", "Thresholded detection"),
                          ("fpr", "Independent null false positives")):
        ax.plot(summary.sigma, 100 * summary[column], "o-", label=label)
    ax.set(xlabel="Noise standard deviation", ylabel="Rate (%)", ylim=(-3, 103),
           title="100 independent planet and 100 null evaluations per noise level")
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, output, "detection_rate.png")


def make_vetting_figures(output, predictions, importance, ranked):
    from sklearn.metrics import roc_auc_score, roc_curve
    y = predictions.label.to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in predictions.columns[4:]:
        fpr, tpr, _ = roc_curve(y, predictions[name])
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, predictions[name]):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    ax.set(xlabel="False positives kept (fraction)", ylabel="Planets kept (fraction)",
           title=f"Held-out vetting of {len(y)} labelled TESS signals")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    save(fig, output, "vetting_roc.png")

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.feature, top.auc_drop, xerr=top.auc_drop_std, color="tab:blue")
    ax.set(xlabel="Drop in held-out ROC AUC when the feature is shuffled",
           title="Most informative vetting features (gradient boosting)")
    ax.grid(alpha=0.2, axis="x")
    save(fig, output, "vetting_importance.png")

    bins = np.linspace(0, 1, 26)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    p = predictions["gradient boosting"].to_numpy()
    axes[0].hist(p[y == 0], bins, alpha=0.6, label=f"False positives ({(y == 0).sum()})")
    axes[0].hist(p[y == 1], bins, alpha=0.6, label=f"Confirmed or known planets ({(y == 1).sum()})")
    axes[0].set(ylabel="Labelled signals", title="Held-out scores of labelled signals")
    axes[0].legend()
    axes[1].hist(ranked.planet_probability, bins, color="tab:green", alpha=0.7)
    axes[1].set(xlabel="Model planet probability", ylabel="Open candidates",
                title=f"Scores of {len(ranked)} unresolved TESS candidates")
    save(fig, output, "vetting_scores.png")


def make_search_figures(output, recovery, predictions, scored, found, injections=None):
    edges = [-np.inf, 7, 10, 15, 25, 50, np.inf]
    names = ["<7", "7-10", "10-15", "15-25", "25-50", ">50"]
    index = np.digitize(recovery.snr, edges[1:-1])
    share = [recovery.recovered[index == i].mean() for i in range(len(names))]
    count = [int((index == i).sum()) for i in range(len(names))]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, share, color="tab:blue")
    ax.bar_label(bars, [f"{s:.0%}\nof {n}" for s, n in zip(share, count)], padding=2)
    ax.set(xlabel="Signal-to-noise ratio of the catalogued signal", ylim=(0, 1.15),
           ylabel="Fraction found by the blind search",
           title=f"Blind recovery of {len(recovery)} catalogued TESS signals "
                 f"({recovery.recovered.mean():.0%} overall)")
    ax.grid(alpha=0.2, axis="y")
    save(fig, output, "search_recovery.png")

    bins = np.linspace(0, 1, 26)
    known = predictions.label == 1
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].hist(predictions.real_probability[~known], bins, alpha=0.6,
                 label=f"Inverted light curves ({(~known).sum()})")
    fake = (predictions.kind == "injected") if "kind" in predictions else ~known & known
    axes[0].hist(predictions.real_probability[known & ~fake], bins, alpha=0.6,
                 label=f"Catalogued signals found blind ({(known & ~fake).sum()})")
    if fake.any():
        axes[0].hist(predictions.real_probability[fake], bins, histtype="step", color="k",
                     label=f"Fake planets found blind ({fake.sum()})")
    axes[0].set(ylabel="Detections", yscale="log",
                title="Held-out real-signal probability: known signals against the null test")
    axes[0].legend()
    new = scored[scored.catalogue == ""]
    axes[1].hist(new.real_probability, bins, color="tab:green", alpha=0.7)
    axes[1].set(xlabel="Real-signal probability", ylabel="Detections", yscale="log",
                title=f"{len(new)} detections that match no catalogue; "
                      f"{len(found)} kept as candidates")
    save(fig, output, "search_reliability.png")

    if injections is None or injections.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (sample, part) in zip(axes, injections.groupby("sample")):
        x = np.arange(len(part))
        ax.bar(x - 0.2, part.found, 0.4, label="Found by the search")
        ax.bar(x + 0.2, part.found_and_kept, 0.4, label="Found and kept by the model")
        ax.set_xticks(x, [str(b).strip("(]").replace(", ", "-") for b in part.snr_injected])
        ax.set(xlabel="Signal-to-noise ratio the fake planet was injected with",
               title=f"{sample.replace('injected ', '').capitalize()} stars: "
                     f"{int(part.planets.sum())} fake planets")
        ax.grid(alpha=0.2, axis="y")
    axes[0].set(ylabel="Share of fake planets", ylim=(0, 1))
    axes[0].legend()
    save(fig, output, "search_injections.png")


def make_candidate_sheets(output, found, cache, raw_tois):
    """One diagnostic page per candidate, drawn from the cached light curves."""
    from src import tess
    from src.features import binned, flatten, phase_time
    output.mkdir(parents=True, exist_ok=True)
    known = {tic: [(r.period, r.epoch, r.duration) for r in group.itertuples()]
             for tic, group in tess.tidy_tois(raw_tois).groupby("tic")}
    for place, row in enumerate(found.itertuples(), 1):
        target = tess.load_target(cache / "field" if row.sample == "field" else cache, row.tic)
        if target is None:
            continue
        period, epoch, duration = row.period, row.epoch, row.duration_hours / 24
        lc = flatten(target, [(period, epoch, duration)] + known.get(row.tic, []))
        t, ppm = lc["time"], (lc["flux"] - 1) * 1e6
        x, half = phase_time(t, period, epoch), min(3 * duration, period / 2)
        odd = np.round((t - epoch) / period).astype(int) % 2 == 1
        centres = (np.arange(41) + 0.5) / 41 * 2 * half - half
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes[0, 0].plot(np.linspace(-0.5, 0.5, 201),
                        binned(x / period, ppm, -0.5, 0.5, 201), "k.", ms=3)
        axes[0, 0].set(title="Whole orbit, folded", xlabel="Orbital phase")
        near = np.abs(x) < half
        axes[0, 1].plot(x[near] * 24, ppm[near], ".", color="0.75", ms=2)
        axes[0, 1].plot(centres * 24, binned(x, ppm, -half, half, 41, fill=False), "ko", ms=4)
        axes[0, 1].plot(np.array([-half, -duration / 2, -duration / 2, duration / 2,
                                  duration / 2, half]) * 24,
                        [0, 0, -row.depth_ppm, -row.depth_ppm, 0, 0], color="tab:red")
        axes[0, 1].set(title="Transit", xlabel="Hours from mid-transit")
        for mask, colour, label in ((odd, "tab:orange", "odd"), (~odd, "tab:blue", "even")):
            axes[1, 0].plot(centres * 24, binned(x[mask], ppm[mask], -half, half, 41,
                                                 fill=False), "o", color=colour, ms=4,
                            label=label)
        axes[1, 0].set(title="Odd and even transits", xlabel="Hours from mid-transit")
        axes[1, 0].legend()
        x2 = phase_time(t, period, epoch, 0.5)
        axes[1, 1].plot(centres * 24, binned(x2, ppm, -half, half, 41, fill=False), "ko", ms=4)
        axes[1, 1].set(title="Half an orbit later (secondary eclipse?)",
                       xlabel="Hours from phase 0.5")
        scale = 3 * max(row.depth_ppm, 1)
        for ax in axes.flat:
            ax.axhline(0, color="grey", lw=0.5)
            ax.set(ylabel="Brightness change (ppm)", ylim=(-scale, scale))
            ax.grid(alpha=0.2)
        fig.suptitle(f"#{place}  TIC {row.tic}   period {period:.4f} d   "
                     f"depth {row.depth_ppm:.0f} ppm   SNR {row.snr:.1f}   "
                     f"{row.n_transits:.0f} transits\nreal-signal probability "
                     f"{row.real_probability:.2f}   planet probability "
                     f"{row.planet_probability:.2f}   radius "
                     f"{row.planet_radius_earth:.1f} Earth")
        save(fig, output, f"{place:02d}_TIC{row.tic}.png")

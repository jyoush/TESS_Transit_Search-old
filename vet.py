"""Machine-learning vetting of real TESS transit signals.

python vet.py download   fetch the TOI catalogue and light curves, rebuild data/ (network)
python vet.py train      cross-validate, rank open candidates, write results/ (offline)
python vet.py search     search light curves for signals with no ephemeris given (network)
python vet.py rank       keep real, uncatalogued signals and rank them (offline; needs
                         xgboost, lightgbm, catboost)
python vet.py check      test each candidate in sectors the search never used (network)
python vet.py neural     compare a neural network with gradient boosting on the search
                         signals (network: downloads their light curves; needs torch)
python vet.py network    score every search signal with the neural network, for `rank`
                         (network: downloads their light curves; needs torch)
python vet.py methods    try newer classifiers in place of gradient boosting on the same
                         signals (offline; needs xgboost, lightgbm, catboost, tabm, torch)
"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from config import SEARCH_SECTORS

ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
FEATURES, VIEWS = DATA / "toi_features.csv", DATA / "toi_views.npz"
CATALOGUE, SIGNALS = DATA / "toi_catalogue.csv", DATA / "search_signals.csv.gz"
NETWORK_SCORES = DATA / "network_scores.csv.gz"


def download(args):
    from src import tess
    from src.dataset import build
    DATA.mkdir(exist_ok=True)
    cache = cache_folder(args)
    tois = tess.tidy_tois(tess.download_tois(CATALOGUE))
    print(f"{len(tois)} TOIs on {tois.tic.nunique()} stars", flush=True)
    tess.fetch_all(tess.toi_sectors(tois), tess.sector_map(DATA / "tess_sectors.json"), cache)
    table, matrix = build(tois, cache)
    table.to_csv(FEATURES, index=False, float_format="%.6g")
    np.savez_compressed(VIEWS, toi=table.toi.to_numpy(), views=matrix.astype(np.float16))
    print(f"{len(table)} TOIs with two-minute data; {int(table.label.notna().sum())} labelled")


def train(args):
    from src import vetting
    from src.visualise import make_vetting_figures
    RESULTS.mkdir(exist_ok=True)
    table = pd.read_csv(FEATURES)
    with np.load(VIEWS) as data:
        matrix = data["views"].astype(np.float32)
    known = table.label.notna().to_numpy()
    labelled, open_ = table[known].reset_index(drop=True), table[~known].reset_index(drop=True)
    predictions, importance = vetting.cross_validate_with_importance(labelled, matrix[known])
    summary = vetting.metrics(predictions)
    predictions.to_csv(RESULTS / "vetting_predictions.csv", index=False, float_format="%.6g")
    summary.to_csv(RESULTS / "vetting_metrics.csv", index=False, float_format="%.6g")
    model = vetting.fit(labelled)
    importance.to_csv(RESULTS / "vetting_importance.csv", index=False, float_format="%.6g")
    ranked = open_[["toi", "tic", "disposition", "period", "depth_ppm", "snr",
                    "planet_radius_earth", "tmag"]].copy()
    ranked.insert(3, "planet_probability", vetting.score(model, open_))
    light = "gradient boosting, light curve only"
    ranked.insert(4, "light_curve_probability",
                  vetting.score(vetting.fit(labelled, model=light), open_, model=light))
    ranked = ranked.sort_values("planet_probability", ascending=False)
    ranked.to_csv(RESULTS / "candidate_scores.csv", index=False, float_format="%.6g")
    make_vetting_figures(RESULTS, predictions, importance, ranked)
    print(summary.to_string(index=False))
    print(f"{len(labelled)} labelled signals; {len(ranked)} open candidates scored")


def search(args):
    """Search the TOI host stars and every other star of the chosen sectors.

    Host stars as they are (do known signals come back?), host stars with the known
    signals masked, the stars of `--sectors` that have no TOI, the last two again with the
    light curves inverted, where nothing real can be found, and the last two once more
    with a fake planet added to every star, where the answer is known. Stars whose light
    curve is only noise (see SEARCH_MAX_SCATTER) are left out. Every pass is saved in the
    cache as it finishes; `--resume` picks an interrupted run up from there.

    `--share K N` searches every N-th star, starting with the K-th, so that N machines can
    each take a share; it downloads the light curves it needs and leaves its detections in
    `data/shares/`. `--combine` joins the N shares into the signals table.
    """
    from config import CV_SEED, INJECTIONS_PER_HOST, SEARCH_MAX_SCATTER
    from src import survey, tess
    cache = cache_folder(args)
    raw = pd.read_csv(CATALOGUE)
    if args.combine:
        return finish(*survey.combine_shares(DATA / "shares", sorted(args.sectors)), raw, cache)
    share, shares = args.share
    if not 1 <= share <= shares:
        raise SystemExit("--share K N needs 1 <= K <= N")
    tois = tess.tidy_tois(raw)
    known, stars = survey.toi_inputs(tois)
    hosts = sorted(pd.read_csv(FEATURES).tic.unique())[share - 1::shares]
    listed, field = set(raw["TIC ID"]), {}
    for sector in args.sectors:
        for tic in tess.sector_targets(sector):
            if tic not in listed:
                field.setdefault(tic, []).append(sector)
    field = {tic: field[tic] for tic in sorted(field)[share - 1::shares]}
    print(f"{len(hosts)} TOI host stars, {len(field)} other stars", flush=True)
    stamps, listed_sectors = tess.sector_map(DATA / "tess_sectors.json"), tess.toi_sectors(tois)
    tess.fetch_all({tic: listed_sectors[tic] for tic in hosts if tic in listed_sectors},
                   stamps, cache)
    tess.fetch_all(field, stamps, cache / "field")
    counts = []
    for name, folder, tics in (("hosts", cache, hosts), ("field", cache / "field", field)):
        stars_read = survey.scatter(folder, tics)
        quiet = stars_read[stars_read.scatter <= SEARCH_MAX_SCATTER]
        counts.append(dict(sample=name, stars=len(stars_read), searched=len(quiet),
                           with_light_curve=int(stars_read.scatter.notna().sum()),
                           points=int(quiet.points.sum())))
        searched = sorted(quiet.index)
        hosts, field = (searched, field) if name == "hosts" else (hosts, searched)
    counts = pd.DataFrame(counts)
    print(f"{len(hosts)} host stars and {len(field)} other stars are searched", flush=True)
    # Saved passes belong to one set of light curves: a different set starts again.
    run = dict(sectors=sorted(args.sectors), share=[share, shares],
               stars=counts.searched.tolist(), points=counts.points.tolist())
    passes = cache / ("passes" if shares == 1 else f"passes_{share}_of_{shares}")
    note = passes / "run.json"
    note.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume or not note.exists() or json.loads(note.read_text()) != run:
        if args.resume and any(note.parent.glob("*.csv")):
            raise SystemExit(f"The passes in {note.parent} are from a search of other light "
                             "curves; run without --resume to replace them.")
        for saved in note.parent.glob("*.csv"):
            saved.unlink()
        note.write_text(json.dumps(run))
    counts = counts[["sample", "stars", "with_light_curve", "searched"]]
    searches = [("recovery", cache, hosts, dict(stars=stars)),
              ("hosts", cache, hosts, dict(stars=stars, known=known)),
              ("hosts", cache, hosts, dict(stars=stars, known=known, inverted=True)),
              ("field", cache / "field", field, dict()),
              ("field", cache / "field", field, dict(inverted=True))]
    jobs = [(name + (" inverted" if options.get("inverted") else ""), name, survey.run,
             (folder, tics), options) for name, folder, tics, options in searches]
    # Fake planets: one per star, and INJECTIONS_PER_HOST different ones per host star.
    for name, folder, tics, options in searches[1::2]:
        for i in range(INJECTIONS_PER_HOST if name == "hosts" else 1):
            jobs.append((f"injected {name} {i + 1}", f"injected {name}", survey.run_injected,
                         (folder, tics), dict(options, seed=CV_SEED + i)))
    frames = []
    for label, sample, function, inputs, options in jobs:
        saved = passes / f"{label}.csv"
        if args.resume and saved.exists():
            frame = pd.read_csv(saved)
        else:
            frame = function(*inputs, **options)
            frame.insert(0, "sample", sample)
            frame.to_csv(saved, index=False)
        frames.append(frame)
        print(f"{label}: {int(frame.detected.sum()) if len(frame) else 0} found", flush=True)
    found = pd.concat(frames, ignore_index=True)
    if shares > 1:
        survey.save_share(DATA / "shares", share, shares, sorted(args.sectors), found, counts)
        print(f"Share {share} of {shares} saved in {DATA / 'shares'}")
    else:
        finish(found, counts, raw, cache)


def finish(found, counts, raw, cache):
    """Match the detections of a whole search to the catalogues and save them."""
    from src import catalogues
    RESULTS.mkdir(exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    counts.to_csv(RESULTS / "search_stars.csv", index=False)
    found = found.sort_values(["sample", "inverted", "tic"], kind="stable", ignore_index=True)
    signals = catalogues.match(found, catalogues.download(raw, cache / "catalogues.csv"))
    signals.to_csv(SIGNALS, index=False, float_format="%.6g")


def cache_folder(args):
    return Path(args.cache) if args.cache else DATA / "cache"


def ranking_inputs():
    """The search signals with the network's score where `network` has written it, the
    TOI feature table and its labelled rows."""
    from src import candidates
    signals = candidates.read_signals(SIGNALS)
    if NETWORK_SCORES.exists():  # without it the model ranks on the features alone
        signals[candidates.NETWORK] = read_scores(NETWORK_SCORES, SIGNALS)[candidates.NETWORK]
    table = pd.read_csv(FEATURES)
    return signals, table, table[table.label.notna()].reset_index(drop=True)


def rank(args):
    from src import candidates
    from src.visualise import make_candidate_sheets, make_search_figures
    RESULTS.mkdir(exist_ok=True)
    signals, table, labelled = ranking_inputs()
    scored, found, summary, predictions, injections = candidates.rank(signals, labelled)
    recovery = candidates.recovery(table, signals[signals["sample"] == "recovery"])
    columns = ["tic", "sample", "period", "epoch", "duration_hours", "depth_ppm", "snr",
               "n_transits", "sectors_used", "real_probability", "planet_probability",
               "light_curve_probability", "score", "expected_false_alarms", "network_score",
               "calibrated_snr", "dip_share", "sectors_with_dip", "sectors_with_transits",
               "centroid_sector_sigma", "planet_radius_earth", "tmag", "star_lists"]
    found.reindex(columns=columns).to_csv(RESULTS / "search_candidates.csv", index=False,
                                          float_format="%.6g")
    scored.reindex(columns=columns[:15] + ["catalogue", "catalogue_name"]).to_csv(
        RESULTS / "search_detections.csv", index=False, float_format="%.6g")
    recovery.to_csv(RESULTS / "search_recovery.csv", index=False, float_format="%.6g")
    summary.to_csv(RESULTS / "search_metrics.csv", index=False, float_format="%.6g")
    injections.to_csv(RESULTS / "search_injections.csv", index=False, float_format="%.3g")
    make_search_figures(RESULTS, recovery, predictions, scored, found, injections)
    cache = cache_folder(args)
    if CATALOGUE.exists() and cache.exists():
        for sheet in (RESULTS / "candidates").glob("*.png"):  # pages of an earlier list
            sheet.unlink()
        make_candidate_sheets(RESULTS / "candidates", found.head(args.sheets), cache,
                              pd.read_csv(CATALOGUE))
    print(summary.to_string(index=False))
    print(f"{recovery.recovered.mean():.1%} of {len(recovery)} catalogued signals recovered; "
          f"{len(found)} uncatalogued candidates")


def check(args):
    """Test each candidate in unseen sectors, and rejected detections as a control."""
    from config import CHECK_TRIALS, CV_SEED
    from src import tess
    from src.check import box_snr, held_out, unseen_sectors
    from src.search import prepare
    cache = cache_folder(args)
    stamps = tess.sector_map(DATA / "tess_sectors.json")
    tois = tess.tidy_tois(pd.read_csv(CATALOGUE))

    listed, field = tess.toi_sectors(tois), {}

    def searched(row):
        """The light curve the search used; fetched if another machine searched the star."""
        folder = cache / "field" if row.sample == "field" else cache
        if tess.load_target(folder, row.tic) is None:
            if row.sample == "field" and not field:
                for sector in args.sectors:
                    for tic in tess.sector_targets(sector):
                        field.setdefault(tic, []).append(sector)
            sectors = (field if row.sample == "field" else listed).get(row.tic, [])
            tess.fetch_all({row.tic: sectors}, stamps, folder)
        return tess.load_target(folder, row.tic)

    def measure(row, trials):
        used = searched(row)
        if used is None:
            print(f"TIC {row.tic}: no light curve", flush=True)
            return {}
        target = unseen_sectors(row.tic, np.unique(used["sector"]), stamps)
        signal = (row.period, row.epoch, row.duration_hours / 24)
        known = [(r.period, r.epoch, r.duration) for r in tois[tois.tic == row.tic].itertuples()]
        depth, snr = box_snr(prepare(used, known), *signal)
        result = dict(tic=row.tic, period=row.period,
                      search_sectors=len(np.unique(used["sector"])),
                      search_depth_ppm=depth, search_snr=snr, new_sectors=0)
        if target is not None:
            result.update(held_out(target, signal, known, trials))
        print(f"TIC {row.tic}: {result['new_sectors']} unseen sectors", flush=True)
        return result

    found = pd.read_csv(RESULTS / "search_candidates.csv")
    rows = [measure(row, CHECK_TRIALS) for row in found.itertuples()]
    pd.DataFrame([row for row in rows if row]).to_csv(
        RESULTS / "search_checks.csv", index=False, float_format="%.6g")
    # Control: detections the real-signal model rejected should not pass the same test.
    scored = pd.read_csv(RESULTS / "search_detections.csv")
    rejected = scored[(scored.real_probability < 0.1) & scored.catalogue.isna()
                      & (scored["sample"] == "hosts")].sample(frac=1, random_state=CV_SEED)
    rows = []
    for row in rejected.itertuples():
        if len(rows) == args.controls:
            break
        result = measure(row, CHECK_TRIALS // 10)
        if np.isfinite(result.get("predicted_p_value", np.nan)):
            rows.append(result)
    pd.DataFrame(rows).to_csv(RESULTS / "search_check_controls.csv", index=False,
                              float_format="%.6g")


def neural(args):
    """Train a network on the folded flux of the signals the real-signal model learns from
    and compare it, gradient boosting, a network that also reads the odd, even and
    centroid views, and gradient boosting given the score of either network, on the same
    held-out stars at the same share of null signals."""
    from src import neural as network
    from src.neural_data import comparison_rows, prepare_views
    training, candidate = comparison_rows(SIGNALS)
    cache = cache_folder(args)
    views = prepare_views(training, candidate, SIGNALS, CATALOGUE, DATA / "tess_sectors.json",
                          cache, args.workers, args.processes)
    table = pd.read_csv(FEATURES)
    metrics, predictions, scores = network.compare(
        training, views[:-1], candidate, views[-1:], table[table.label.notna()])
    RESULTS.mkdir(exist_ok=True)
    metrics.to_csv(RESULTS / "neural_metrics.csv", index=False, float_format="%.6g")
    predictions.to_csv(RESULTS / "neural_predictions.csv.gz", index=False, float_format="%.6g")
    scores.to_csv(RESULTS / "neural_candidates.csv", index=False, float_format="%.6g")
    kept = network.agreement(predictions, metrics)
    kept.to_csv(RESULTS / "neural_agreement.csv", index=False)
    gained = pd.concat([network.gain(predictions, model, over).assign(model=model, over=over)
                        for model, over in network.GAINS], ignore_index=True)
    gained.to_csv(RESULTS / "neural_gain.csv", index=False, float_format="%.4f")
    for frame in (metrics, kept, gained, scores):
        print(frame.to_string(index=False))


def methods(args):
    """Try newer classifiers in place of the real-signal model's gradient boosting: three
    boosting libraries, their blend and TabM, on the same signals, inputs, held-out stars
    and share of null signals."""
    from src import candidates, neural, vetting
    from src import methods as newer
    from src.neural_data import toi_266_signal
    signals, _, labelled = ranking_inputs()
    training = candidates.real_training(signals)
    names = candidates.input_names(training, labelled)
    target = toi_266_signal(signals)
    held_out, final, unseen = newer.compare(
        candidates.real_inputs(training, names), training.label.to_numpy(dtype=int),
        candidates.signal_weights(training), training.tic.to_numpy(), vetting.folds(training),
        candidates.real_inputs(target, names), target.tic.to_numpy(), deep=not args.fast)
    metrics = pd.DataFrame([candidates.model_row(name, training, scores)
                            for name, scores in held_out.items()])
    metrics = metrics.rename(columns={"sample": "model"})
    predictions = training[["tic", "sample", "kind", "period", "snr"]].assign(**held_out)
    gained = pd.concat([neural.gain(predictions, name, newer.USED).assign(model=name)
                        for name in held_out if name != newer.USED], ignore_index=True)
    scores = pd.DataFrame([dict(
        tic=star, period=period, model=name, threshold=cut, real_probability=final[name][i],
        passes=bool(final[name][i] >= cut), star_held_out_probability=unseen[name][i])
        for name, cut in zip(metrics.model, metrics.threshold)
        for i, (star, period) in enumerate(zip(target.tic, target.period))])
    RESULTS.mkdir(exist_ok=True)
    metrics.to_csv(RESULTS / "methods_metrics.csv", index=False, float_format="%.6g")
    predictions.to_csv(RESULTS / "methods_predictions.csv.gz", index=False, float_format="%.6g")
    gained.to_csv(RESULTS / "methods_gain.csv", index=False, float_format="%.4f")
    scores.to_csv(RESULTS / "methods_candidates.csv", index=False, float_format="%.6g")
    for frame in (metrics, gained, scores):
        print(frame.to_string(index=False))


def write_scores(scores, path, signals_path):
    """Save the network's scores under the digest of the signals file they were made from."""
    with gzip.open(path, "wt", newline="") as out:
        out.write(f"# sha256 of the signals: {sha256(signals_path.read_bytes()).hexdigest()}\n")
        scores.to_csv(out, index=False, float_format="%.6g", lineterminator="\n")


def read_scores(path, signals_path):
    """The network's scores, refused if the signals file changed since they were made: a
    score is of one signal's folded flux, so it is stale once any ephemeris moves."""
    with gzip.open(path, "rt") as lines:
        if sha256(signals_path.read_bytes()).hexdigest() not in lines.readline():
            raise ValueError(f"{path} is not for the signals in {signals_path}: "
                             "run `python vet.py network`")
    return pd.read_csv(path, comment="#")


def network(args):
    """Score every signal the real-signal model learns from or ranks with the network that
    reads its folded flux, each from a network that never saw its star, for `rank`."""
    from src import candidates, neural
    from src.neural_data import prepare_views, ranking_rows
    training, ranked = ranking_rows(SIGNALS)
    cache = cache_folder(args)
    views = prepare_views(training, ranked, SIGNALS, CATALOGUE, DATA / "tess_sectors.json",
                          cache, args.workers, args.processes, name="neural_ranking_inputs.npz")
    views = views[:, :sum(neural.SECTIONS)]
    held_out, scores = neural.star_unseen_scores(training, views[:len(training)], ranked,
                                                 views[len(training):])
    signals = pd.read_csv(SIGNALS, usecols=["sample", "tic", "inverted", "period"])
    signals[candidates.NETWORK] = np.nan
    column = signals.columns.get_loc(candidates.NETWORK)
    signals.iloc[training.row.to_numpy(), column] = held_out
    signals.iloc[ranked.row.to_numpy(), column] = scores
    write_scores(signals, NETWORK_SCORES, SIGNALS)
    print(f"{signals[candidates.NETWORK].notna().sum()} of {len(signals)} signals scored")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("download", "train", "search", "rank", "check",
                                            "neural", "network", "methods"))
    parser.add_argument("--sectors", type=int, nargs="+", default=list(SEARCH_SECTORS),
                        help="sectors whose stars without a TOI are searched")
    parser.add_argument("--share", type=int, nargs=2, default=[1, 1], metavar=("K", "N"),
                        help="`search`: take the K-th of N equal shares of the stars")
    parser.add_argument("--combine", action="store_true",
                        help="`search`: join the shares in data/shares into the signals table")
    parser.add_argument("--resume", action="store_true",
                        help="`search`: reuse the passes an interrupted run saved in the cache")
    parser.add_argument("--controls", type=int, default=40,
                        help="number of rejected detections `check` tests as a control")
    parser.add_argument("--sheets", type=int, default=12,
                        help="number of top candidates to draw (needs the light curves)")
    parser.add_argument("--workers", type=int, default=16,
                        help="`neural`, `network`: download threads per process")
    parser.add_argument("--processes", type=int, default=4,
                        help="`neural`, `network`: processes that download and fold")
    parser.add_argument("--fast", action="store_true",
                        help="`methods`: leave out TabM, which takes about an hour")
    parser.add_argument("--cache", help="folder for downloaded light curves (default data/cache)")
    args = parser.parse_args()
    start = perf_counter()
    {"download": download, "train": train, "search": search, "rank": rank,
     "check": check, "neural": neural, "network": network,
     "methods": methods}[args.command](args)
    print(f"Runtime: {perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()

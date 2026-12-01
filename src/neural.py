"""Neural networks that tell real search signals from null ones by the folded light curve."""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from config import CV_SEED, GLOBAL_BINS, LOCAL_BINS, REAL_SIGNAL_NULL_RATE
from src import candidates, vetting

NAME = "neural network"
STACKED = "gradient boosting with the network score"
DIAGNOSTIC = "network with diagnostic views"
STACKED_DIAGNOSTIC = "gradient boosting with the diagnostic network score"
SECTIONS = (GLOBAL_BINS, LOCAL_BINS, LOCAL_BINS)  # global, local and secondary views
# ExoMiner style: then the odd and even transits and the centroid column and row; the
# numbers of `features.diagnostic_views` follow the views.
DIAGNOSTIC_SECTIONS = SECTIONS + (LOCAL_BINS,) * 4
# What `gain` is measured for: each model over gradient boosting, and what the diagnostic
# views add to the network and to the combined model.
GAINS = ((STACKED, vetting.BEST), (DIAGNOSTIC, vetting.BEST), (STACKED_DIAGNOSTIC, vetting.BEST),
         (DIAGNOSTIC, NAME), (STACKED_DIAGNOSTIC, STACKED))
CLIP = 5.0  # the views are in units of the transit depth; noisier bins say nothing more


def branch(bins):
    """Convolutions over one view; the global view is longer and gets one more."""
    layers = [nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
              nn.Conv1d(16, 32, 5, padding=2), nn.ReLU()]
    if bins > 100:
        layers += [nn.MaxPool1d(2), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU()]
    return nn.Sequential(*layers, nn.AdaptiveMaxPool1d(8), nn.Flatten())


class Network(nn.Module):
    """One convolutional branch per view; `numbers` inputs after the views join the head."""

    def __init__(self, sections=SECTIONS, numbers=0):
        super().__init__()
        self.sections = tuple(sections)
        self.branches = nn.ModuleList([branch(bins) for bins in sections])
        self.numbers = nn.BatchNorm1d(numbers) if numbers else None
        self.head = nn.Sequential(nn.Linear(256 * len(sections) + numbers, 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        flux, numbers = torch.split(x, [sum(self.sections), x.shape[1] - sum(self.sections)], 1)
        parts = torch.split(flux.clamp(-CLIP, CLIP)[:, None, :], self.sections, dim=2)
        found = [b(p) for b, p in zip(self.branches, parts)]
        if self.numbers is not None:
            found.append(self.numbers(numbers))
        return self.head(torch.cat(found, 1)).squeeze(1)


def mirrored(x, sections=SECTIONS):
    """Each view reversed in phase, which a transit looks the same under; any numbers after
    the views are left as they are."""
    width = sum(sections)
    return torch.cat([*(part.flip(1) for part in torch.split(x[:, :width], sections, dim=1)),
                      x[:, width:]], dim=1)


def fit(x, y, weight, groups, seed=CV_SEED, epochs=40, patience=6, batch=256,
        sections=SECTIONS):
    """Train on folded views (`sections`, then any numbers). A tenth of the stars is set
    aside to pick the epoch to keep."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, check = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed)
                        .split(x, y, groups))
    x, y, weight = (torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in (x, y, weight))
    flipped = mirrored(x, sections)
    model = Network(sections, x.shape[1] - sum(sections))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss = nn.BCEWithLogitsLoss(reduction="none")

    def cost(rows, inputs):
        return (loss(model(inputs), y[rows]) * weight[rows]).sum() / weight[rows].sum()

    best, kept, waited = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train)
        for rows in np.array_split(order, max(1, len(order) // batch)):
            flip = torch.as_tensor(rng.random(len(rows)) < 0.5)[:, None]
            optimizer.zero_grad()
            cost(rows, torch.where(flip, flipped[rows], x[rows])).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            now = float(cost(check, x[check]))
        if now < best:
            best, waited = now, 0
            kept = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited == patience:
                break
    model.load_state_dict(kept)
    return model.eval()


def score(model, x):
    """Real-signal probability of each row of folded views."""
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    with torch.inference_mode():
        logits = torch.cat([(model(part) + model(mirrored(part, model.sections))) / 2
                            for part in torch.split(x, 4096)])
    return torch.sigmoid(logits.double()).numpy()


def unseen_scores(views, y, weight, tic, table, sections=SECTIONS):
    """The network's score of every row from a network that never saw that row's star."""
    out = np.zeros(len(y))
    for train, test in vetting.folds(table):
        out[test] = score(fit(views[train], y[train], weight[train], tic[train],
                              sections=sections), views[test])
    return out


def star_unseen_scores(training, views, rows, row_views, log=print):
    """The first network's score of every training signal and of every signal in `rows`,
    each from a network that never saw its star.

    Training signals get the network of the fold their star is held out of, and so do
    `rows` on those stars; `rows` on stars no training signal is on get the network
    fitted on everything. Returns (training scores, scores of `rows`).
    """
    y = training.label.to_numpy(dtype=int)
    tic = training.tic.to_numpy()
    weight = candidates.signal_weights(training)
    held_out, scores = np.zeros(len(y)), np.full(len(rows), np.nan)
    for number, (train, test) in enumerate(vetting.folds(training), 1):
        away = rows.tic.isin(tic[test]).to_numpy()
        network = fit(views[train], y[train], weight[train], tic[train])
        both = score(network, np.concatenate([views[test], row_views[away]]))
        held_out[test], scores[away] = both[:len(test)], both[len(test):]
        log(f"Fold {number}: {away.sum()} more signals scored")
    new = np.isnan(scores)
    if new.any():
        scores[new] = score(fit(views, y, weight, tic), row_views[new])
    return held_out, scores


def compare(training, inputs, candidate, candidate_inputs, labelled, log=print):
    """Gradient boosting, the network, the network with diagnostic views, and gradient
    boosting given the score of either network, on the same signals, folds and null rate.

    `inputs` are the network inputs of the rows of `training` (`neural_data.WIDTH` each);
    the first network reads only the three views they start with. `candidate` rows are
    scored by the models fitted on everything, and by the fold models that never saw their
    star.
    The combined model learns from network scores of stars that network had not seen
    either, so it cannot lean on a score the network has memorised.
    Returns (metrics, held-out predictions, candidate scores).
    """
    y = training.label.to_numpy(dtype=int)
    tic = training.tic.to_numpy()
    weight = candidates.signal_weights(training)
    names = candidates.input_names(training, labelled)
    x, target = candidates.real_inputs(training, names), candidates.real_inputs(candidate, names)
    held_out = {name: np.zeros(len(y)) for name in (vetting.BEST, NAME, STACKED, DIAGNOSTIC,
                                                    STACKED_DIAGNOSTIC)}
    unseen = {name: np.full(len(candidate), np.nan) for name in held_out}
    final = {}
    fold = np.zeros(len(y), dtype=int)

    def models(train, rows, number):
        """Scores of the network inputs `rows` by the models trained on `train`."""
        boosted = vetting.boosted().fit(x[train], y[train], sample_weight=weight[train])

        def with_network(sections):
            """A network's scores of `rows`, and gradient boosting given that score."""
            width = sum(sections) if sections == SECTIONS else inputs.shape[1]
            seen = inputs[train, :width]
            network = score(fit(seen, y[train], weight[train], tic[train], sections=sections),
                            rows[:, :width])
            learned = unseen_scores(seen, y[train], weight[train], tic[train],
                                    training.iloc[train], sections)
            stacked = vetting.boosted().fit(np.column_stack([x[train], learned]), y[train],
                                            sample_weight=weight[train])
            return (lambda features: network,
                    lambda features: stacked.predict_proba(
                        np.column_stack([features, network]))[:, 1])

        plain, stacked = with_network(SECTIONS)
        diagnostic, stacked_diagnostic = with_network(DIAGNOSTIC_SECTIONS)
        log(f"{number}: {len(train)} signals to train on")
        return {vetting.BEST: lambda features: boosted.predict_proba(features)[:, 1],
                NAME: plain, STACKED: stacked, DIAGNOSTIC: diagnostic,
                STACKED_DIAGNOSTIC: stacked_diagnostic}

    for number, (train, test) in enumerate(vetting.folds(training), 1):
        fold[test] = number
        away = ~candidate.tic.isin(tic[train]).to_numpy()
        rows = np.concatenate([inputs[test], candidate_inputs[away]])
        features = np.concatenate([x[test], target[away]])
        for name, model in models(train, rows, f"Fold {number}").items():
            scores = model(features)
            held_out[name][test] = scores[:len(test)]
            unseen[name][away] = scores[len(test):]
    for name, model in models(np.arange(len(y)), candidate_inputs, "All").items():
        final[name] = model(target)
    metrics = pd.DataFrame([candidates.model_row(name, training, scores)
                            for name, scores in held_out.items()])
    metrics = metrics.rename(columns={"sample": "model"})
    predictions = training[["tic", "sample", "kind", "period", "snr"]].assign(
        fold=fold, **{name: scores for name, scores in held_out.items()})
    rows = []
    for name, cut in zip(metrics.model, metrics.threshold):
        for i, (star, period) in enumerate(zip(candidate.tic, candidate.period)):
            rows.append(dict(tic=star, period=period, model=name, threshold=cut,
                             real_probability=final[name][i],
                             passes=bool(final[name][i] >= cut),
                             star_held_out_probability=unseen[name][i]))
    return metrics, predictions, pd.DataFrame(rows)


def agreement(predictions, metrics):
    """Per kind of signal: how many each model keeps at its own threshold, and how many
    gradient boosting and the network both keep, or neither."""
    cut = metrics.set_index("model").threshold
    keep = pd.DataFrame({name: predictions[name] >= cut[name] for name in cut.index})
    keep["both"] = keep[vetting.BEST] & keep[NAME]
    keep["neither"] = ~keep[vetting.BEST] & ~keep[NAME]
    out = keep.groupby(predictions.kind.to_numpy()).sum()
    out.insert(0, "signals", predictions.groupby("kind").size())
    return out.rename_axis("kind").reset_index()


def gain(predictions, model=STACKED, over=vetting.BEST, draws=1000, seed=CV_SEED):
    """Share of signals `model` keeps beyond `over` at the same null rate, with the 95%
    interval from drawing the stars again (both thresholds are set again in every draw).

    It covers which stars were observed, not how the network would differ if trained again.
    """
    kind = predictions.kind.to_numpy()
    scores = predictions[[over, model]].to_numpy()
    groups = {"catalogued": kind == "catalogued", "injected": kind == "injected",
              "weak injected": (kind == "injected") & (predictions.snr.to_numpy() < candidates.WEAK_SNR)}
    order = np.argsort(predictions.tic.to_numpy(), kind="stable")
    edges = np.flatnonzero(np.diff(predictions.tic.to_numpy()[order])) + 1
    stars = np.split(order, edges)

    def gains(rows):
        null = kind[rows] == "null"
        kept = scores[rows] >= np.quantile(scores[rows][null], 1 - REAL_SIGNAL_NULL_RATE, axis=0)
        return [float(np.diff(kept[which[rows]].mean(0))[0]) for which in groups.values()]

    rng = np.random.default_rng(seed)
    drawn = np.array([gains(np.concatenate([stars[i] for i in rng.integers(0, len(stars),
                                                                           len(stars))]))
                      for _ in range(draws)])
    low, high = np.percentile(drawn, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(signals=list(groups), gain=gains(np.arange(len(kind))),
                             low=low, high=high))

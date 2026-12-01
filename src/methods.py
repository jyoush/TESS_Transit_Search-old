"""Newer classifiers for the real-signal model, tried on the same signals, folds and null rate.

Three boosting libraries (XGBoost, LightGBM, CatBoost), their blend, and TabM, a deep
network for tables (Gorishniy et al. 2025). Each reads exactly what the model in
`src.candidates` reads. The libraries are imported where they are used.
"""
import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import QuantileTransformer

from config import CV_SEED
from src import vetting

USED = vetting.BEST  # scikit-learn's gradient boosting, which `rank` used before the blend
BLEND = "XGBoost, LightGBM and CatBoost together"
TABM = "TabM"
EVERYTHING = "the three libraries and TabM together"
MEMBERS = 32  # predictions TabM makes per row, averaged
THREADS = 8


def xgboost():
    """XGBoost draws its row samples per thread, so the thread count is part of the model."""
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                         tree_method="hist", n_jobs=THREADS, random_state=CV_SEED)


def lightgbm():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                          reg_lambda=1.0, random_state=CV_SEED, verbose=-1)


def catboost():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=1500, learning_rate=0.05, depth=6,
                              random_seed=CV_SEED, verbose=0, allow_writing_files=False)


LIBRARIES = {"XGBoost": xgboost, "LightGBM": lightgbm, "CatBoost": catboost}


def blended(scores):
    """One probability from several: the mean of their log-odds."""
    return expit(np.mean([logit(np.clip(s, 1e-9, 1 - 1e-9)) for s in scores], axis=0))


BLENDED = tuple(LIBRARIES.values())


class Blend:
    """Classifiers fitted on the same rows and blended; stands in for one estimator."""

    def __init__(self, factories=BLENDED):
        self.factories = factories

    def fit(self, x, y, sample_weight=None):
        self.models = [make().fit(x, y, sample_weight=sample_weight) for make in self.factories]
        return self

    def predict_proba(self, x):
        real = blended([model.predict_proba(x)[:, 1] for model in self.models])
        return np.column_stack([1 - real, real])


def table_scaler(x):
    """TabM takes no gaps: fill each with the column's median, flag it in a column of its
    own, and map every input to a normal distribution. Returns the function that does so."""
    gaps = np.isnan(x).any(0)
    middle = np.where(np.isnan(x).all(0), 0.0, np.nanmedian(x, 0))
    scale = QuantileTransformer(n_quantiles=min(1000, len(x)), output_distribution="normal",
                                subsample=len(x), random_state=CV_SEED)  # every row
    scale.fit(np.where(np.isnan(x), middle, x))

    def apply(rows):
        filled = scale.transform(np.where(np.isnan(rows), middle, rows))
        return np.hstack([filled, np.isnan(rows)[:, gaps]]).astype(np.float32)
    return apply


def fit_tabm(x, y, weight, groups, seed=CV_SEED, epochs=60, patience=8, batch=256):
    """Train TabM with the settings its authors suggest; a tenth of the stars is set aside
    to pick the epoch to keep. Returns the function that scores rows."""
    import tabm
    import torch
    from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    apply = table_scaler(x)
    train, check = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed)
                        .split(x, y, groups))
    x = torch.as_tensor(apply(x))
    y, weight = (torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in (y, weight))
    bins = compute_bins(x[train], n_bins=48)
    model = tabm.TabM.make(n_num_features=x.shape[1], d_out=1, k=MEMBERS,
                           num_embeddings=PiecewiseLinearEmbeddings(
                               bins, d_embedding=16, activation=False, version="B"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-4)
    loss = nn.BCEWithLogitsLoss(reduction="none")

    def cost(rows):  # every member is trained on its own
        each = loss(model(x[rows]).squeeze(-1), y[rows][:, None].expand(-1, MEMBERS))
        return (each * weight[rows][:, None]).sum() / (weight[rows].sum() * MEMBERS)

    def probability(rows):
        with torch.inference_mode():
            return torch.cat([torch.sigmoid(model(part).squeeze(-1)).mean(1)
                              for part in torch.split(rows, 4096)])

    best, kept, waited = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train)
        for rows in np.array_split(order, max(1, len(order) // batch)):
            optimizer.zero_grad()
            cost(rows).backward()
            optimizer.step()
        model.eval()
        wrong = nn.functional.binary_cross_entropy(
            probability(x[check]).clamp(1e-7, 1 - 1e-7), y[check], reduction="none")
        now = float((wrong * weight[check]).sum() / weight[check].sum())
        if now < best:
            best, waited = now, 0
            kept = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited == patience:
                break
    model.load_state_dict(kept)
    model.eval()
    return lambda rows: probability(torch.as_tensor(apply(rows))).double().numpy()


def fitted(x, y, weight, groups, deep=True):
    """{model: function that scores rows}, each model fitted on these rows."""
    out = {}
    for name, make in ((USED, vetting.boosted), *LIBRARIES.items()):
        model = make().fit(x, y, sample_weight=weight)
        out[name] = lambda rows, model=model: model.predict_proba(rows)[:, 1]
    if deep:
        out[TABM] = fit_tabm(x, y, weight, groups)
    return out


def scores(models, rows):
    """Every model's score of `rows`, and the blends of those scores."""
    out = {name: model(rows) for name, model in models.items()}
    out[BLEND] = blended([out[name] for name in LIBRARIES])
    if TABM in out:
        out[EVERYTHING] = blended([out[name] for name in (*LIBRARIES, TABM)])
    return out


def compare(x, y, weight, groups, folds, target, target_groups, deep=True, log=print):
    """Each model on the same folds, and its scores of the `target` rows.

    Returns three {model: scores}: of every row, from the fold model that never saw its
    star; of `target`, from the model fitted on every row; and of `target`, from the fold
    model that never saw the target's star (NaN where no fold holds it out). With no
    `target` rows nothing is fitted on every row.
    `deep` adds TabM, which takes minutes per fit where a boosting library takes seconds.
    """
    held_out, unseen = {}, {}
    for number, (train, test) in enumerate(folds, 1):
        away = np.isin(target_groups, groups[test])
        models = fitted(x[train], y[train], weight[train], groups[train], deep)
        for name, found in scores(models, np.concatenate([x[test], target[away]])).items():
            held_out.setdefault(name, np.zeros(len(y)))[test] = found[:len(test)]
            unseen.setdefault(name, np.full(len(target), np.nan))[away] = found[len(test):]
        log(f"Fold {number} of {len(folds)} scored")
    if not len(target):
        return held_out, {name: np.empty(0) for name in held_out}, unseen
    return held_out, scores(fitted(x, y, weight, groups, deep), target), unseen

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from config import CV_FOLDS, CV_SEED

IDENTIFIERS = ("toi", "tic", "disposition", "label", "sectors_used")
# Features that depend on the catalogued star rather than on the light curve alone
STELLAR = ("tmag", "teff", "logg", "rstar", "crowding", "planet_radius_earth", "duration_ratio")
BEST = "gradient boosting"


def feature_names(table, stellar=True):
    skip = IDENTIFIERS if stellar else IDENTIFIERS + STELLAR
    return [c for c in table.columns if c not in skip]


def inputs(table, stellar=True):
    x = table[feature_names(table, stellar)].to_numpy(dtype=float)
    x[~np.isfinite(x)] = np.nan
    return x


def boosted():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          random_state=CV_SEED)


def linear():
    return make_pipeline(SimpleImputer(strategy="median"),
                         QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                             random_state=CV_SEED),
                         LogisticRegression(max_iter=2000))


def models(table, matrix=None):
    """Model name -> (estimator factory, input matrix). `snr only` is the detector baseline."""
    scalars = inputs(table)
    out = {"snr only": (linear, table[["snr"]].to_numpy(dtype=float)),
           "logistic regression": (linear, scalars),
           "gradient boosting, light curve only": (boosted, inputs(table, stellar=False)),
           BEST: (boosted, scalars)}
    if matrix is not None:
        out["gradient boosting + folded views"] = (boosted, np.hstack([scalars, matrix]))
    return out


def folds(table):
    """Train/test row indices; every signal of a star lands on the same side."""
    y = table.label.to_numpy(dtype=int)
    splitter = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=CV_SEED)
    return list(splitter.split(y, y, table.tic.to_numpy()))


def cross_validate(table, matrix=None):
    """Out-of-fold planet probabilities with stars never shared between train and test."""
    return _cross_validate(table, matrix)[0]


def cross_validate_with_importance(table, matrix=None, repeats=5):
    """Out-of-fold probabilities and importance using the same fitted models."""
    predictions, drops = _cross_validate(table, matrix, repeats)
    return predictions, _importance_table(table, drops)


def _cross_validate(table, matrix, repeats=None):
    y = table.label.to_numpy(dtype=int)
    splits = folds(table)
    predictions = table[["toi", "tic", "disposition", "label"]].copy()
    drops = []
    for name, (factory, x) in models(table, matrix).items():
        score = np.zeros(len(y))
        for train, test in splits:
            estimator = factory().fit(x[train], y[train])
            score[test] = estimator.predict_proba(x[test])[:, 1]
            if name == BEST and repeats is not None:
                drops.append(_importance_drop(estimator, x[test], y[test], repeats))
        predictions[name] = score
    return predictions, drops


def metrics(predictions):
    y = predictions.label.to_numpy(dtype=int)
    rows = []
    for name in predictions.columns[4:]:
        p, call = predictions[name].to_numpy(), predictions[name].to_numpy() >= 0.5
        rows.append(dict(model=name, roc_auc=roc_auc_score(y, p),
                         average_precision=average_precision_score(y, p),
                         accuracy=float(np.mean(call == y)),
                         precision=precision_score(y, call), recall=recall_score(y, call),
                         false_positive_rate=float(np.mean(call[y == 0]))))
    return pd.DataFrame(rows)


def fit(table, matrix=None, model=BEST):
    factory, x = models(table, matrix)[model]
    return factory().fit(x, table.label.to_numpy(dtype=int))


def score(estimator, table, matrix=None, model=BEST):
    return estimator.predict_proba(models(table, matrix)[model][1])[:, 1]


def importance(table, repeats=5):
    """Mean drop in held-out ROC AUC when one feature is shuffled (grouped cross-validation)."""
    factory, x = models(table)[BEST]
    y = table.label.to_numpy(dtype=int)
    drops = [_importance_drop(factory().fit(x[train], y[train]), x[test], y[test], repeats)
             for train, test in folds(table)]
    return _importance_table(table, drops)


def _importance_drop(estimator, x, y, repeats):
    result = permutation_importance(estimator, x, y, scoring="roc_auc", n_repeats=repeats,
                                    random_state=CV_SEED)
    return result.importances_mean


def _importance_table(table, drops):
    out = pd.DataFrame(dict(feature=feature_names(table), auc_drop=np.mean(drops, axis=0),
                            auc_drop_std=np.std(drops, axis=0)))
    return out.sort_values("auc_drop", ascending=False).reset_index(drop=True)

import numpy as np
import pandas as pd

from config import GLOBAL_BINS, LOCAL_BINS
from src import vetting
from src.dataset import build
from tests.test_features import DURATION, EPOCH, PERIOD, star


def catalogue(rows):
    columns = ["toi", "tic", "disposition", "label", "period", "epoch", "duration"]
    tois = pd.DataFrame(rows, columns=columns)
    return tois.assign(tmag=10.0, teff=5700.0, logg=4.4, rstar=1.0, mstar=1.0)


def test_build_reads_cached_stars(tmp_path):
    np.savez_compressed(tmp_path / "7.npz", **star())
    np.savez_compressed(tmp_path / "8.npz", time=np.array([]), flux=np.array([]),
                        column=np.array([]), row=np.array([]), sector=np.array([]),
                        crowding=np.array([]))
    tois = catalogue([(102.01, 8, "PC", np.nan, 2.0, 0.5, 0.1),
                      (101.02, 7, "PC", np.nan, 5.0, 0.3, 0.1),
                      (101.01, 7, "KP", 1.0, PERIOD, EPOCH, DURATION),
                      (103.01, 9, "FP", 0.0, 2.0, 0.5, 0.1)])
    table, matrix = build(tois, tmp_path, jobs=1)
    assert table.toi.tolist() == [101.01, 101.02]
    assert matrix.shape == (2, GLOBAL_BINS + 2 * LOCAL_BINS) and np.isfinite(matrix).all()
    assert table.sectors_used.tolist() == [2, 2]
    assert table.snr[0] > 100 > 5 > table.snr[1]
    assert table.crowding[0] == np.float64(0.975)


def labelled(n=400, seed=0):
    """SNR says nothing about the label; `secondary_snr` and `rstar` do."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    return pd.DataFrame(dict(
        toi=np.arange(n) + 0.01, tic=np.arange(n) // 2, disposition=np.where(label, "CP", "FP"),
        label=label.astype(float), sectors_used=1, snr=rng.normal(30, 5, n),
        noise=rng.normal(0, 1, n), secondary_snr=rng.normal(4 * (1 - label), 1, n),
        rstar=rng.normal(1 + label, 1, n)))


def test_cross_validation_beats_snr_and_keeps_stars_together():
    table = labelled()
    table.loc[::7, "secondary_snr"] = np.nan
    for train, test in vetting.folds(table):
        assert not set(table.tic[train]) & set(table.tic[test])
    assert sorted(np.concatenate([test for _, test in vetting.folds(table)])) == list(range(400))
    predictions = vetting.cross_validate(table)
    summary = vetting.metrics(predictions).set_index("model")
    assert list(predictions.columns[:4]) == ["toi", "tic", "disposition", "label"]
    assert predictions.iloc[:, 4:].to_numpy().min() >= 0
    assert predictions.iloc[:, 4:].to_numpy().max() <= 1
    assert summary.roc_auc["snr only"] < 0.6
    assert summary.roc_auc["gradient boosting, light curve only"] > 0.9
    assert summary.roc_auc["gradient boosting"] > summary.roc_auc["snr only"] + 0.3
    assert 0 <= summary.false_positive_rate["gradient boosting"] < 0.2


def test_importance_and_scores():
    table = labelled()
    ranking = vetting.importance(table, repeats=2)
    assert ranking.feature.tolist()[0] == "secondary_snr"
    assert set(ranking.feature) == {"snr", "noise", "secondary_snr", "rstar"}
    assert "rstar" not in vetting.feature_names(table, stellar=False)
    fresh = labelled(50, seed=1)
    scores = vetting.score(vetting.fit(table), fresh)
    assert scores.shape == (50,)
    assert scores[fresh.label == 1].mean() > scores[fresh.label == 0].mean() + 0.5


def test_joint_validation_and_importance_match_separate_runs():
    table = labelled(n=160)
    views = np.random.default_rng(42).normal(size=(len(table), 3))
    predictions, importance = vetting.cross_validate_with_importance(table, views, repeats=2)
    pd.testing.assert_frame_equal(predictions, vetting.cross_validate(table, views),
                                  check_exact=True)
    pd.testing.assert_frame_equal(importance, vetting.importance(table, repeats=2),
                                  check_exact=True)

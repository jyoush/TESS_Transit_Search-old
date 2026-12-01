import numpy as np
import pytest
from sklearn.model_selection import GroupKFold

from src import methods

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("catboost")


def table(n=600, seed=0):
    """Rows of 200 stars; the first input tells real from null, the second has gaps."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = np.column_stack([y + rng.normal(0, 0.3, n), rng.normal(0, 1, n), rng.normal(0, 1, n)])
    x[rng.random(n) < 0.2, 1] = np.nan
    return x, y, np.where(y == 1, 2.0, 1.0), np.arange(n) % 200


def test_blend_is_the_mean_of_the_log_odds():
    assert np.allclose(methods.blended([np.array([0.5, 0.9]), np.array([0.5, 0.1])]), 0.5)
    assert methods.blended([np.array([0.0]), np.array([1.0])])[0] == pytest.approx(0.5)
    x, y, weight, _ = table()
    model = methods.Blend().fit(x, y, sample_weight=weight)
    odds = model.predict_proba(x)
    assert odds.shape == (len(y), 2) and np.allclose(odds.sum(1), 1)
    assert np.mean((odds[:, 1] > 0.5) == y) > 0.9
    alone = [m.predict_proba(x)[:, 1] for m in model.models]
    assert len(alone) == 3 and np.allclose(odds[:, 1], methods.blended(alone))


def test_models_are_scored_on_the_same_held_out_stars():
    x, y, weight, stars = table()
    folds = list(GroupKFold(3).split(x, y, stars))
    seen = []
    held_out, final, unseen = methods.compare(
        x, y, weight, stars, folds, x[:2], stars[:2], deep=False, log=seen.append)
    assert list(held_out) == [methods.USED, *methods.LIBRARIES, methods.BLEND]
    assert len(seen) == 3
    for name, found in held_out.items():
        assert np.mean((found > 0.5) == y) > 0.85, name
        assert np.isfinite(unseen[name]).all() and final[name].shape == (2,)
    assert np.allclose(held_out[methods.BLEND],
                       methods.blended([held_out[name] for name in methods.LIBRARIES]))
    # The target rows are training rows: the model that never saw their star scores them
    # as it scores that star's rows in the fold that holds it out.
    assert np.allclose(unseen[methods.USED], held_out[methods.USED][:2])


def test_comparison_runs_without_a_target_signal():
    x, y, weight, stars = table()
    folds = list(GroupKFold(3).split(x, y, stars))
    held_out, final, unseen = methods.compare(
        x, y, weight, stars, folds, x[:0], stars[:0], deep=False, log=lambda line: None)
    assert list(final) == list(unseen) == list(held_out)
    assert all(len(final[name]) == len(unseen[name]) == 0 for name in held_out)
    assert np.mean((held_out[methods.BLEND] > 0.5) == y) > 0.85


def test_gaps_are_filled_and_flagged_for_tabm():
    x, _, _, _ = table()
    out = methods.table_scaler(x)(x[:50])
    assert out.shape == (50, 4) and np.isfinite(out).all() and out.dtype == np.float32
    assert np.array_equal(out[:, 3] == 1, np.isnan(x[:50, 1]))


def test_tabm_learns_and_joins_the_blend():
    pytest.importorskip("tabm")
    x, y, weight, stars = table()
    score = methods.fit_tabm(x, y, weight, stars, epochs=4, batch=32)
    again = methods.fit_tabm(x, y, weight, stars, epochs=4, batch=32)
    assert np.mean((score(x) > 0.5) == y) > 0.9 and np.allclose(score(x), again(x))
    found = methods.scores({**{name: (lambda rows: np.full(len(rows), 0.5))
                               for name in methods.LIBRARIES}, methods.TABM: score}, x)
    assert methods.EVERYTHING in found and found[methods.BLEND][0] == pytest.approx(0.5)

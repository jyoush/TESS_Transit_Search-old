import numpy as np
import pandas as pd
import pytest

from config import GLOBAL_BINS, LOCAL_BINS
from src import candidates, vetting
from src.features import DIAGNOSTIC_NUMBERS
from src.neural_data import TOI_266_TIC, earlier_signals, fold_star, star_groups
from src.neural_data import WIDTH as FULL
from tests.test_features import DURATION, EPOCH, PERIOD, star

torch = pytest.importorskip("torch")
from src import neural  # noqa: E402  (needs torch)

WIDTH = GLOBAL_BINS + 2 * LOCAL_BINS


def signals(n=600, seed=0):
    """Real signals dip at the centre of the local view; null ones are noise, and so is
    everything after the three views."""
    rng = np.random.default_rng(seed)
    kind = np.repeat(["catalogued", "injected", "null"], [n // 6, n // 3, n // 2])
    views = rng.normal(0, 0.3, (n, FULL))
    middle = GLOBAL_BINS + LOCAL_BINS // 2
    for view in (0, 2, 3):  # the local view, and the odd and even transits after the three
        start = middle + view * LOCAL_BINS
        views[kind != "null", start - 4:start + 5] -= 1
    views[kind != "null", GLOBAL_BINS // 2] -= 1
    table = pd.DataFrame(dict(
        tic=rng.integers(0, n // 3, n), sample=np.where(kind == "null", "field", "recovery"),
        kind=kind, label=(kind != "null").astype(float), period=rng.uniform(1, 10, n),
        snr=rng.uniform(7, 30, n), sde=rng.normal(8 + 6 * (kind != "null"), 2, n),
        repeat_snr=rng.normal(5, 1, n), deepest_share=rng.uniform(0, 1, n)))
    return table, views.astype(np.float32)


def test_network_reads_the_three_views_and_mirroring_keeps_their_order():
    x = torch.arange(2.0 * WIDTH).reshape(2, WIDTH)
    flipped = neural.mirrored(x)
    assert flipped[0, 0] == GLOBAL_BINS - 1 and flipped[0, GLOBAL_BINS] == GLOBAL_BINS + 60
    assert torch.equal(neural.mirrored(flipped), x)
    assert neural.Network()(x).shape == (2,)


def test_diagnostic_network_reads_seven_views_and_the_numbers_after_them():
    sections = neural.DIAGNOSTIC_SECTIONS
    assert sum(sections) + DIAGNOSTIC_NUMBERS == FULL and sections[:3] == neural.SECTIONS
    x = torch.arange(2.0 * FULL).reshape(2, FULL)
    flipped = neural.mirrored(x, sections)
    assert flipped[0, WIDTH] == WIDTH + LOCAL_BINS - 1  # the odd view, reversed
    assert torch.equal(flipped[:, -DIAGNOSTIC_NUMBERS:], x[:, -DIAGNOSTIC_NUMBERS:])
    assert torch.equal(neural.mirrored(flipped, sections), x)
    model = neural.Network(sections, DIAGNOSTIC_NUMBERS).eval()
    changed = x.clone()
    changed[:, -1] += 1
    assert model(x).shape == (2,) and not torch.equal(model(x), model(changed))


def test_network_learns_the_dip_and_is_reproducible():
    table, views = signals()
    views = views[:, :WIDTH]
    y, weight = table.label.to_numpy(), candidates.signal_weights(table)
    train, test = vetting.folds(table)[0]
    first = neural.score(neural.fit(views[train], y[train], weight[train], table.tic[train],
                                    epochs=6), views[test])
    again = neural.score(neural.fit(views[train], y[train], weight[train], table.tic[train],
                                    epochs=6), views[test])
    assert np.array_equal(first, again) and first.min() >= 0 and first.max() <= 1
    assert first[y[test] == 1].min() > first[y[test] == 0].max()


def test_both_models_are_scored_on_the_same_held_out_stars(monkeypatch):
    table, views = signals()
    seen = []
    fit = neural.fit

    def recorded(x, y, weight, groups, **kwargs):
        seen.append(set(groups))
        return fit(x, y, weight, groups, epochs=3, **kwargs)

    monkeypatch.setattr(neural, "fit", recorded)
    labelled = pd.DataFrame(dict(toi=[1.01], tic=[1], disposition=["CP"], label=[1.0],
                                 sectors_used=[1], snr=[10.0]))
    candidate = table.iloc[[0]].assign(sample="hosts")
    metrics, predictions, scores = neural.compare(table, views, candidate, views[[0]], labelled,
                                                  log=lambda *_: None)
    assert metrics.model.tolist() == [vetting.BEST, neural.NAME, neural.STACKED,
                                      neural.DIAGNOSTIC, neural.STACKED_DIAGNOSTIC]
    assert (metrics.null_kept <= 0.01).all() and (metrics.roc_auc > 0.9).all()
    # Per fold and for the final models, for each of the two networks: one on all training
    # stars, then five that score the training stars they did not see, for the combined
    # model to learn from.
    assert len(seen) == 72
    for number, (train, test) in enumerate(vetting.folds(table), 1):
        for start in (12 * (number - 1), 12 * (number - 1) + 6):
            outer, *inner = seen[start:start + 6]
            assert outer == set(table.tic[train]) and not outer & set(table.tic[test])
            assert all(stars < outer for stars in inner)
            assert set.intersection(*inner) == set() and set.union(*inner) == outer
        assert predictions.fold[test].eq(number).all()
    assert seen[60] == seen[66] == set(table.tic)  # candidates: models fitted on everything
    held = predictions.fold[predictions.tic == candidate.tic.iloc[0]].iloc[0]
    assert scores.model.tolist() == metrics.model.tolist()
    assert scores.star_held_out_probability.notna().all() and held in range(1, 6)
    kept = neural.agreement(predictions, metrics).set_index("kind")
    assert kept.signals.sum() == len(table)
    assert (kept.both <= kept[neural.NAME]).all() and kept.loc["null", "both"] <= 3


def test_every_signal_is_scored_by_a_network_that_never_saw_its_star(monkeypatch):
    table, views = signals(240)
    rows = pd.DataFrame(dict(tic=[*table.tic[:30], 10_000, 10_001]))
    row_views = np.concatenate([views[:30], views[:2]])
    fitted = []

    def fit(x, y, weight, groups, **kwargs):
        fitted.append(set(groups))
        return len(fitted) - 1

    scored = {}
    monkeypatch.setattr(neural, "fit", fit)
    monkeypatch.setattr(neural, "score", lambda model, x: scored.setdefault(
        model, len(x)) * 0 + np.full(len(x), float(model)))
    held_out, scores = neural.star_unseen_scores(table, views, rows, row_views,
                                                 log=lambda *_: None)
    assert len(fitted) == 6 and fitted[5] == set(table.tic)
    for network, tic in zip(held_out, table.tic):
        assert tic not in fitted[int(network)]
    for network, tic in zip(scores[:30], rows.tic):  # the network that left its star out
        assert tic not in fitted[int(network)]
    assert (scores[30:] == 5).all() and scored[5] == 2  # new stars: the network of all
    assert (held_out[:30] == scores[:30]).all()


def test_gain_is_measured_at_the_same_null_rate_with_an_interval_over_stars():
    rng = np.random.default_rng(0)
    kind = np.repeat(["null", "catalogued", "injected"], [4000, 300, 300])
    real = kind != "null"
    table = pd.DataFrame({"tic": np.arange(len(kind)) // 2, "kind": kind,
                          "snr": np.where(rng.random(len(kind)) < 0.5, 8.0, 20.0),
                          "worse": rng.normal(real * 3.0), "better": rng.normal(real * 4.5)})
    gained = neural.gain(table, "better", "worse", draws=200).set_index("signals")
    assert gained.index.tolist() == ["catalogued", "injected", "weak injected"]
    assert (gained.low < gained.gain).all() and (gained.gain < gained.high).all()
    assert (gained.low > 0).all()  # a clearly better model gains beyond the resampling noise
    same = neural.gain(table, "worse", "worse", draws=20)
    assert (same[["gain", "low", "high"]] == 0).all().all()
    pd.testing.assert_frame_equal(gained.reset_index(),
                                  neural.gain(table, "better", "worse", draws=200))


def detections(rows):
    columns = ["tic", "sample", "inverted", "rank", "sectors_used", "period", "epoch",
               "duration_hours"]
    table = pd.DataFrame(rows, columns=columns)
    for key in ("period", "epoch", "ratio", "impact", "density"):
        table["injected_" + key] = np.nan
    return table


def test_views_are_folded_at_the_search_ephemeris_with_earlier_signals_masked(tmp_path):
    np.savez_compressed(tmp_path / "7.npz", **star())
    table = detections([(7, "recovery", False, 1, 2, PERIOD, EPOCH, DURATION * 24),
                        (7, "recovery", False, 2, 2, 4.1, 0.7, 2.0),
                        (7, "hosts", True, 1, 2, 2.3, 0.2, 2.0),
                        (7, "injected hosts", False, 1, 2, 5.0, 2.0, 3.0)])
    table.loc[3, ["injected_" + k for k in ("period", "epoch", "ratio", "impact", "density")]] = [
        5.0, 2.0, 0.08, 0.2, 1.4]
    table["earlier"] = earlier_signals(table)
    assert table.earlier.tolist() == [(), ((PERIOD, EPOCH, DURATION),), (), ()]
    (key, rows), = star_groups(table).items()
    assert key == (False, 7)
    out = dict(fold_star((tmp_path, 7, rows, [(PERIOD, EPOCH, DURATION)])))
    assert all(curve.shape == (FULL,) and np.isfinite(curve).all() for curve in out.values())
    odd, even, column, row = (out[0][WIDTH + i * LOCAL_BINS:][:LOCAL_BINS] for i in range(4))
    assert odd[LOCAL_BINS // 2] < -0.8 and even[LOCAL_BINS // 2] < -0.8  # both halves dip
    assert 0.5 < column.std() < 2 and 0.5 < row.std() < 2  # in units of their own scatter
    assert out[0][-DIAGNOSTIC_NUMBERS:] == pytest.approx(
        [np.log10(PERIOD), np.log10(DURATION * 24), out[0][-3], out[0][-2], np.log10(2)])
    assert -3 < out[0][-3] < -1.5 and 10 ** out[0][-2] - 1 == pytest.approx(
        54 / PERIOD, abs=2)  # two 27-day sectors
    local = slice(GLOBAL_BINS, GLOBAL_BINS + LOCAL_BINS)
    middle = GLOBAL_BINS + LOCAL_BINS // 2
    assert out[0][middle] < -0.8 and out[3][middle] < -0.8  # the transit and the fake planet
    assert abs(out[2][local]).max() == pytest.approx(1) and abs(out[2][middle]) < 1
    with pytest.raises(ValueError, match="expected 3 sectors"):
        fold_star((tmp_path, 7, [(0, "hosts", False, 3, (), 2.3, 0.2, 2.0)], []))
    assert TOI_266_TIC == 164767175

import numpy as np
import pytest

from analysis.toi266.validation import TIC, folded, main, summary

PERIOD, EPOCH, HOURS = 5.0, 2.0, 3.0


@pytest.mark.parametrize("filename", ["gemini_832nm.csv", "palomar_brgamma.csv"])
def test_missing_exofop_curve_lists_source_and_expected_path(
    filename, tmp_path, monkeypatch, capsys
):
    curve = tmp_path / "imaging" / filename
    monkeypatch.setattr("sys.argv", ["validation.py", "--contrast", str(curve)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert f"https://exofop.ipac.caltech.edu/tess/target.php?id={TIC}" in message
    assert curve.as_posix() in message


def test_folded_light_curve_keeps_the_dip_and_its_depth():
    time = np.arange(0, 100, 0.002)
    dimmed = np.abs((time - EPOCH + PERIOD / 2) % PERIOD - PERIOD / 2) < HOURS / 48
    noise = np.random.default_rng(0).normal(0, 1e-4, len(time))
    x, flux, scatter = folded(time, 3 * (1 - 0.001 * dimmed + noise), PERIOD, EPOCH, HOURS, 60)
    assert len(x) == len(flux) == 60 and np.allclose(x, -x[::-1])
    assert abs(flux[np.abs(x) < HOURS / 60].mean() - 0.999) < 2e-5
    assert abs(flux[np.abs(x) > 0.75 * HOURS / 24].mean() - 1) < 1e-9  # flat part set to 1
    assert 2e-6 < scatter < 2e-5  # 1e-4 a sample, about 170 samples a bin


def test_summary_splits_planet_on_the_target_from_every_false_positive():
    runs = [dict(fpp=0.04, nfpp=0.01, scenarios={f"{TIC} TP": 0.9, f"{TIC} PTP": 0.06,
                                                 f"{TIC} STP": 0.02, f"{TIC} EB": 0.01,
                                                 "7 NTP": 0.004, "7 NEB": 0.006}),
            dict(fpp=0.02, nfpp=0.03, scenarios={f"{TIC} TP": 0.9, f"{TIC} PTP": 0.08,
                                                 f"{TIC} STP": 0.0, f"{TIC} EB": 0.0,
                                                 "7 NTP": 0.006, "7 NEB": 0.014})]
    out = summary(runs)
    assert np.isclose(out["fpp"], 0.03) and np.isclose(out["fpp_std"], 0.01)
    assert np.isclose(out["nfpp"], 0.02)
    assert np.isclose(out["kinds"]["planet on the target"], 1 - out["fpp"])
    assert np.isclose(out["kinds"]["planet on another star"], 0.015)
    assert np.isclose(out["kinds"]["eclipsing stars"], 0.015)

"""Hand-computed cases for the decider metrics. Each expected value is worked out by hand, not taken from the code."""

import math

import pytest

from metrics import (
    accuracy,
    all_metrics,
    apply_temperature,
    brier,
    expected_calibration_error,
    fit_temperature,
    selective_accuracy,
)


def test_accuracy_counts_threshold_hits():
    # p >= 0.5 predicts 1. Hits: (0.9,1) yes, (0.2,0) yes, (0.6,0) no, (0.3,1) no.
    assert accuracy([0.9, 0.2, 0.6, 0.3], [1, 0, 0, 1]) == pytest.approx(0.5)


def test_perfect_predictions_have_zero_ece_and_brier():
    probs, labels = [1.0, 0.0, 1.0, 0.0], [1, 0, 1, 0]
    assert accuracy(probs, labels) == 1.0
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)
    assert brier(probs, labels) == pytest.approx(0.0)


def test_constant_half_is_calibrated_on_a_balanced_split():
    # All rows fall in the bin [0.5, 0.6): mean p = 0.5, mean label = 0.5, so ECE = 0. Brier = 0.25.
    probs, labels = [0.5] * 4, [1, 0, 1, 0]
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)
    assert brier(probs, labels) == pytest.approx(0.25)


def test_overconfident_wrong_predictions_hit_ece_and_brier():
    # p = 0.9 on label 0, four times: bin mean p = 0.9, mean label = 0, so ECE = 0.9. Brier = 0.81.
    probs, labels = [0.9] * 4, [0] * 4
    assert expected_calibration_error(probs, labels) == pytest.approx(0.9)
    assert brier(probs, labels) == pytest.approx(0.81)


def test_brier_by_hand():
    # ((0.2-0)^2 + (0.8-1)^2) / 2 = (0.04 + 0.04) / 2 = 0.04
    assert brier([0.2, 0.8], [0, 1]) == pytest.approx(0.04)


def test_ece_weights_bins_by_population():
    # Bin 9 holds 3 rows, all label 1 at p = 0.95 (gap 0.05). Bin 1 holds 1 row at p = 0.15 with label 1 (gap 0.85).
    # ECE = 3/4 * 0.05 + 1/4 * 0.85 = 0.0375 + 0.2125 = 0.25
    probs, labels = [0.95, 0.95, 0.95, 0.15], [1, 1, 1, 1]
    assert expected_calibration_error(probs, labels) == pytest.approx(0.25)


def test_selective_accuracy_keeps_the_most_confident_half():
    # Rows: (0.95, 1) right, conf 0.95; (0.9, 1) right, conf 0.9; (0.4, 1) wrong, conf 0.6; (0.45, 0) right, conf 0.55.
    # The top half by confidence is the first two rows, both right.
    probs, labels = [0.95, 0.9, 0.4, 0.45], [1, 1, 1, 0]
    assert selective_accuracy(probs, labels, coverage=0.5) == pytest.approx(1.0)
    # Over all four rows the accuracy is 3/4, so the selective number is a different measurement.
    assert accuracy(probs, labels) == pytest.approx(0.75)


def test_selective_accuracy_full_coverage_equals_accuracy():
    probs, labels = [0.9, 0.2, 0.6, 0.3], [1, 0, 0, 1]
    assert selective_accuracy(probs, labels, coverage=1.0) == pytest.approx(accuracy(probs, labels))


def test_temperature_one_is_identity():
    probs = [0.1, 0.4, 0.7, 0.93]
    out = apply_temperature(probs, 1.0)
    assert out == pytest.approx(probs, abs=1e-9)


def test_temperature_fit_softens_overconfident_predictions():
    # Every row says 0.99 but only 60% are resolved: the fitted T must be > 1 (soften), and NLL must drop.
    probs = [0.99] * 10
    labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    t = fit_temperature(probs, labels)
    assert t > 1.0
    before = all_metrics(probs, labels)["nll"]
    after = all_metrics(apply_temperature(probs, t), labels)["nll"]
    assert after < before


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        accuracy([0.5], [1, 0])
    with pytest.raises(ValueError):
        brier([1.2], [1])
    with pytest.raises(ValueError):
        accuracy([0.5], [2])
    assert math.isfinite(all_metrics([0.3, 0.7], [0, 1])["nll"])


def test_cli_reports_raw_and_calibrated_from_separate_files(tmp_path, capsys):
    import json

    from run_eval import main

    evalf, calf = tmp_path / "eval.jsonl", tmp_path / "cal.jsonl"
    evalf.write_text("".join(json.dumps({"p": 0.99, "y": y}) + "\n" for y in [1, 1, 1, 0, 0]))
    calf.write_text("".join(json.dumps({"p": 0.99, "y": y}) + "\n" for y in [1, 1, 1, 0, 0, 0, 0, 0, 1, 0]))
    main(["--predictions", str(evalf), "--calibration", str(calf)])
    report = json.loads(capsys.readouterr().out)
    assert report["raw"]["n"] == 5
    assert report["raw"]["accuracy"] == pytest.approx(0.6)
    assert report["temperature"] > 1.0  # the calibration file is overconfident: 4 of 10 resolved at p = 0.99
    assert report["calibrated"]["ece"] < report["raw"]["ece"]

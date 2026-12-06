"""Unit tests for the deterministic logit scorer (pure Python, no GPU or model downloads)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from run_eval import main as run_eval_main
from score_model import (
    load_jsonl,
    logits_to_prob,
    main,
    resolve_label_ids,
    run_length_sorted_batches,
    sigmoid,
    sorted_batch_indices,
)


def test_logits_to_prob_hand_computed():
    assert logits_to_prob(0.0, 0.0) == pytest.approx(0.5)
    assert logits_to_prob(3.0, 3.0) == pytest.approx(0.5)
    assert logits_to_prob(2.0, 0.0) == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert logits_to_prob(0.0, 2.0) == pytest.approx(1.0 / (1.0 + math.exp(2.0)))
    assert logits_to_prob(1.7, -0.4) + logits_to_prob(-0.4, 1.7) == pytest.approx(1.0)


def test_sigmoid_and_logits_to_prob_extreme_values_are_stable():
    assert sigmoid(10000.0) == 1.0
    assert sigmoid(-10000.0) == 0.0
    assert logits_to_prob(5000.0, -5000.0) == 1.0
    assert logits_to_prob(-5000.0, 5000.0) == 0.0
    for val in (-1000.0, -50.0, 0.0, 50.0, 1000.0):
        p = sigmoid(val)
        assert math.isfinite(p)
        assert 0.0 <= p <= 1.0


def test_resolve_label_ids_requires_single_token():
    class GoodTok:
        def __call__(self, text: str, add_special_tokens: bool = False):
            assert add_special_tokens is False
            return SimpleNamespace(input_ids=[101] if text == "yes" else [202])

    assert resolve_label_ids(GoodTok()) == (101, 202)

    class BadTok:
        def __call__(self, text: str, add_special_tokens: bool = False):
            return SimpleNamespace(input_ids=[1, 2] if text == "yes" else [3])

    with pytest.raises(ValueError, match="single-token"):
        resolve_label_ids(BadTok())


def test_length_sorted_batching_sorts_descending_and_restores_order():
    texts = ["aa", "bbbbbb", "c", "dddd", "eeee"]
    batches = sorted_batch_indices([len(t) for t in texts], batch_size=2)
    # Lengths: 0->2, 1->6, 2->1, 3->4, 4->4. Descending with stable tie-break: [1, 3, 4, 0, 2]
    assert batches == [[1, 3], [4, 0], [2]]

    seen_batches: list[list[str]] = []

    def fake_score(batch: list[str]) -> list[str]:
        seen_batches.append(list(batch))
        return [f"scored:{t}" for t in batch]

    out = run_length_sorted_batches(texts, batch_size=2, score_batch_fn=fake_score)
    assert seen_batches == [["bbbbbb", "dddd"], ["eeee", "aa"], ["c"]]
    assert out == [f"scored:{t}" for t in texts]


def test_sorted_batch_indices_rejects_nonpositive_batch_size():
    with pytest.raises(ValueError):
        sorted_batch_indices([1, 2], batch_size=0)


def test_load_jsonl_reads_normalizes_and_slices(tmp_path):
    path = tmp_path / "items.jsonl"
    rows = [
        {"prompt": "p0", "y": 1, "instance_id": "id0"},
        {"prompt": "p1", "y": 0, "instance_id": "id1"},
        {"prompt": "p2", "y": 1, "instance_id": "id2"},
    ]
    path.write_text("\n" + "\n".join(json.dumps(r) for r in rows) + "\n\n")

    loaded = load_jsonl(str(path))
    assert loaded == rows

    sliced = load_jsonl(str(path), max_samples=2)
    assert sliced == rows[:2]


def test_load_jsonl_rejects_bad_rows(tmp_path):
    bad_keys = tmp_path / "bad_keys.jsonl"
    bad_keys.write_text(json.dumps({"prompt": "hi"}) + "\n")
    with pytest.raises(ValueError, match="keys 'prompt' and 'y'"):
        load_jsonl(str(bad_keys))

    bad_label = tmp_path / "bad_label.jsonl"
    bad_label.write_text(json.dumps({"prompt": "hi", "y": 2}) + "\n")
    with pytest.raises(ValueError, match="0 or 1"):
        load_jsonl(str(bad_label))

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n   \n")
    with pytest.raises(ValueError, match="no rows"):
        load_jsonl(str(empty))


def test_end_to_end_calibration_wiring_and_artifacts(tmp_path, capsys):
    eval_path = tmp_path / "eval.jsonl"
    cal_path = tmp_path / "cal.jsonl"
    out_dir = tmp_path / "out"

    eval_rows = [
        {"prompt": f"eval-{i}", "y": y, "instance_id": f"e{i}"}
        for i, y in enumerate([1, 1, 1, 0, 0])
    ]
    # Overconfident calibration split (4/10 positive at p ~= 0.99) so fitted T > 1.
    cal_rows = [
        {"prompt": f"cal-{i}", "y": y, "instance_id": f"c{i}"}
        for i, y in enumerate([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
    ]
    eval_path.write_text("".join(json.dumps(r) + "\n" for r in eval_rows))
    cal_path.write_text("".join(json.dumps(r) + "\n" for r in cal_rows))

    logit_yes, logit_no = 4.59511985013459, 0.0  # sigmoid ~= 0.99

    def mock_scorer(items):
        return [
            {
                "instance_id": it["instance_id"],
                "y": it["y"],
                "p": logits_to_prob(logit_yes, logit_no),
                "logit_yes": logit_yes,
                "logit_no": logit_no,
                "yes_no_mass": 0.92,
            }
            for it in items
        ]

    summary = main(
        [
            "--model",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--adapter",
            "org/fake-lora",
            "--dataset",
            str(eval_path),
            "--cal-file",
            str(cal_path),
            "--seed",
            "7",
            "--output-dir",
            str(out_dir),
        ],
        scorer=mock_scorer,
    )

    stdout_report = json.loads(capsys.readouterr().out)
    assert stdout_report == summary
    assert stdout_report["model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert stdout_report["adapter"] == "org/fake-lora"
    assert stdout_report["seed"] == 7
    assert stdout_report["eval_split"] is None
    assert stdout_report["cal_split"] is None
    assert stdout_report["mean_yes_no_mass"] == pytest.approx(0.92)
    assert stdout_report["raw"]["n"] == 5
    assert stdout_report["raw"]["accuracy"] == pytest.approx(0.6)
    assert stdout_report["temperature"] > 1.0
    assert stdout_report["calibrated"]["ece"] < stdout_report["raw"]["ece"]

    eval_preds_file = out_dir / "eval_preds.jsonl"
    cal_preds_file = out_dir / "cal_preds.jsonl"
    metrics_file = out_dir / "metrics.json"
    assert eval_preds_file.is_file()
    assert cal_preds_file.is_file()
    assert metrics_file.is_file()
    assert json.loads(metrics_file.read_text()) == summary

    # Output JSONLs must be directly compatible with run_eval.py and yield identical metrics.
    run_eval_main(["--predictions", str(eval_preds_file), "--calibration", str(cal_preds_file)])
    from_run_eval = json.loads(capsys.readouterr().out)
    assert from_run_eval["raw"] == pytest.approx(summary["raw"])
    assert from_run_eval["temperature"] == pytest.approx(summary["temperature"])
    assert from_run_eval["calibrated"] == pytest.approx(summary["calibrated"])


def test_main_without_calibration_omits_cal_fields(tmp_path, capsys):
    eval_path = tmp_path / "eval.jsonl"
    out_dir = tmp_path / "out_no_cal"
    eval_path.write_text(
        json.dumps({"prompt": "a", "y": 1, "instance_id": "id0"}) + "\n"
        + json.dumps({"prompt": "b", "y": 0, "instance_id": "id1"}) + "\n"
    )

    def mock_scorer(items):
        return [
            {
                "instance_id": it["instance_id"],
                "y": it["y"],
                "p": 0.8 if it["y"] == 1 else 0.2,
                "logit_yes": 1.0,
                "logit_no": 0.0,
                "yes_no_mass": 0.95,
            }
            for it in items
        ]

    summary = main(["--dataset", str(eval_path), "--output-dir", str(out_dir)], scorer=mock_scorer)
    assert "temperature" not in summary
    assert "calibrated" not in summary
    assert summary["raw"]["accuracy"] == pytest.approx(1.0)
    assert (out_dir / "eval_preds.jsonl").is_file()
    assert not (out_dir / "cal_preds.jsonl").exists()


def test_main_rejects_conflicting_calibration_flags(tmp_path):
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(json.dumps({"prompt": "a", "y": 1, "instance_id": "id0"}) + "\n")

    with pytest.raises(ValueError, match="only one"):
        main(["--dataset", str(eval_path), "--cal-split", "cal", "--cal-file", str(eval_path)])

    with pytest.raises(ValueError, match="--cal-file"):
        main(["--dataset", str(eval_path), "--cal-split", "cal"])

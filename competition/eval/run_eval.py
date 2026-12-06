"""Score a decider's predictions against gold labels. Deterministic, no keys, no network, no LLM judge.

Input: JSON Lines, one row per item: {"p": <P(resolved) in [0, 1]>, "y": <0 or 1>}.

    python run_eval.py --predictions eval_preds.jsonl [--calibration cal_preds.jsonl]

Prints one JSON object. ``raw`` holds the metrics of the predictions as given. When ``--calibration`` is set,
``calibrated`` holds the metrics after temperature scaling, with T fitted on the calibration file only, so the eval
rows never inform the fit.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metrics import all_metrics, apply_temperature, fit_temperature  # noqa: E402


def read_rows(path: str) -> tuple[list[float], list[int]]:
    probs, labels = [], []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "p" not in row or "y" not in row:
                raise ValueError(f"{path}:{lineno}: each row needs keys 'p' and 'y'")
            probs.append(float(row["p"]))
            labels.append(int(row["y"]))
    return probs, labels


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--calibration", help="held-out split used only to fit temperature")
    args = ap.parse_args(argv)

    probs, labels = read_rows(args.predictions)
    out = {"raw": all_metrics(probs, labels)}
    if args.calibration:
        cal_p, cal_y = read_rows(args.calibration)
        t = fit_temperature(cal_p, cal_y)
        out["temperature"] = t
        out["calibrated"] = all_metrics(apply_temperature(probs, t), labels)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

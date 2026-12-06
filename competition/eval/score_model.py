"""Deterministic logit scorer for the P(resolved) decider. No API keys, no LLM judge.

Scores each item by formatting its prompt with the model's chat template (single user turn + generation prompt) and
reading the next-token logits for ``"yes"`` and ``"no"`` with left-padding. Computes:

    p = sigmoid(logit_yes - logit_no)   (in float64)
    yes_no_mass = softmax(logits)[yes_id] + softmax(logits)[no_id]

Standalone usage (HF Hub dataset or local JSONL):

    python score_model.py \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --dataset olanigan/halo-decider-swe-n5-eval \
        --eval-split eval \
        --cal-split cal \
        --output-dir /tmp/eval_out
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections.abc import Callable
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metrics import all_metrics, apply_temperature, fit_temperature  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid in float64."""
    x = float(x)
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logits_to_prob(logit_yes: float, logit_no: float) -> float:
    """Return P(yes | {yes, no}) = sigmoid(logit_yes - logit_no) in float64."""
    return sigmoid(float(logit_yes) - float(logit_no))


def resolve_label_ids(tok: Any) -> tuple[int, int]:
    """Dynamically resolve single-token IDs for 'yes' and 'no'."""
    yes_ids = tok("yes", add_special_tokens=False).input_ids
    no_ids = tok("no", add_special_tokens=False).input_ids
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError(f"Expected single-token labels, got yes={yes_ids}, no={no_ids}")
    return int(yes_ids[0]), int(no_ids[0])


def format_prompt(tok: Any, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def sorted_batch_indices(lengths: list[int], batch_size: int) -> list[list[int]]:
    """Return batches of original indices sorted by length descending (ties broken by original index)."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def run_length_sorted_batches(
    texts: list[str],
    batch_size: int,
    score_batch_fn: Callable[[list[str]], list[Any]],
    lengths: list[int] | None = None,
) -> list[Any]:
    """Run ``score_batch_fn`` over length-sorted batches and restore the original item order."""
    if not texts:
        return []
    if lengths is None:
        lengths = [len(t) for t in texts]
    batches = sorted_batch_indices(lengths, batch_size)
    results: list[Any] = [None] * len(texts)
    for idxs in batches:
        batch_texts = [texts[i] for i in idxs]
        batch_out = score_batch_fn(batch_texts)
        if len(batch_out) != len(idxs):
            raise RuntimeError(f"Expected {len(idxs)} outputs from batch, got {len(batch_out)}")
        for i, out in zip(idxs, batch_out):
            results[i] = out
    return results


def _normalize_row(row: dict[str, Any], source: str, lineno: int) -> dict[str, Any]:
    if "prompt" not in row or "y" not in row:
        raise ValueError(f"{source}:{lineno}: each row needs keys 'prompt' and 'y'")
    y = int(row["y"])
    if y not in (0, 1):
        raise ValueError(f"{source}:{lineno}: label 'y' must be 0 or 1, got {row['y']}")
    return {
        "instance_id": str(row.get("instance_id", "")),
        "prompt": str(row["prompt"]),
        "y": y,
    }


def load_jsonl(path: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    rows: list[dict[str, Any]] = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            rows.append(_normalize_row(json.loads(line), path, lineno))
            if max_samples is not None and len(rows) >= max_samples:
                break
    if not rows:
        raise ValueError(f"{path}: no rows loaded")
    return rows


def load_hf_split(dataset: str, split: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    from datasets import load_dataset

    ds = load_dataset(dataset, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    rows = [_normalize_row(dict(row), f"{dataset}:{split}", idx + 1) for idx, row in enumerate(ds)]
    if not rows:
        raise ValueError(f"{dataset}:{split}: no rows loaded")
    return rows


def load_model_and_tokenizer(
    model_name: str,
    adapter: str | None = None,
    attn_implementation: str | None = None,
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def score_items(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    batch_size: int = 8,
    max_length: int = 4096,
) -> list[dict[str, Any]]:
    import torch

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    yes_id, no_id = resolve_label_ids(tok)
    formatted = [format_prompt(tok, item["prompt"]) for item in items]
    device = next(model.parameters()).device

    def _score_batch(batch_texts: list[str]) -> list[tuple[float, float, float, float]]:
        enc = tok(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        inputs = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            outputs = model(**inputs, use_cache=False)
            last_logits = outputs.logits[:, -1, :].float()
            probs_full = torch.softmax(last_logits, dim=-1)
            yes_logits = last_logits[:, yes_id].tolist()
            no_logits = last_logits[:, no_id].tolist()
            masses = (probs_full[:, yes_id] + probs_full[:, no_id]).tolist()
        return [
            (logits_to_prob(ly, ln), float(ly), float(ln), float(mass))
            for ly, ln, mass in zip(yes_logits, no_logits, masses)
        ]

    scored = run_length_sorted_batches(formatted, batch_size, _score_batch)
    preds: list[dict[str, Any]] = []
    for item, (p, ly, ln, mass) in zip(items, scored):
        preds.append(
            {
                "instance_id": item["instance_id"],
                "y": item["y"],
                "p": p,
                "logit_yes": ly,
                "logit_no": ln,
                "yes_no_mass": mass,
            }
        )
    return preds


def _write_jsonl_atomic(path: str, rows: list[dict[str, Any]]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def _write_json_atomic(path: str, obj: dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HF model ID or local path")
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter path or HF Hub repo ID")
    ap.add_argument("--dataset", required=True, help="HF Hub dataset ID or local JSONL path")
    ap.add_argument("--eval-split", default="eval", help="HF dataset split to evaluate (ignored for local files)")
    ap.add_argument("--cal-split", default=None, help="optional HF dataset split for temperature calibration")
    ap.add_argument("--cal-file", default=None, help="optional local JSONL path for temperature calibration")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--max-samples", type=int, default=None, help="optional deterministic head slice for smoke tests")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attn-implementation", default=None, help="e.g. sdpa or flash_attention_2")
    ap.add_argument("--output-dir", default=None, help="optional directory for eval_preds.jsonl and metrics.json")
    return ap


def main(
    argv: list[str] | None = None,
    scorer: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    if args.cal_split and args.cal_file:
        raise ValueError("Specify only one of --cal-split or --cal-file")

    set_seed(args.seed)

    is_local = os.path.isfile(args.dataset)
    if is_local:
        if args.cal_split:
            raise ValueError("--cal-split requires an HF Hub --dataset; use --cal-file for local JSONL")
        eval_items = load_jsonl(args.dataset, max_samples=args.max_samples)
        eval_split_out: str | None = None
    else:
        eval_items = load_hf_split(args.dataset, args.eval_split, max_samples=args.max_samples)
        eval_split_out = args.eval_split

    cal_items: list[dict[str, Any]] | None = None
    if args.cal_file:
        cal_items = load_jsonl(args.cal_file, max_samples=args.max_samples)
    elif args.cal_split:
        cal_items = load_hf_split(args.dataset, args.cal_split, max_samples=args.max_samples)

    if scorer is None:
        model, tok = load_model_and_tokenizer(
            args.model,
            adapter=args.adapter,
            attn_implementation=args.attn_implementation,
        )

        def _score(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return score_items(model, tok, items, batch_size=args.batch_size, max_length=args.max_length)

        scorer = _score

    eval_preds = scorer(eval_items)
    eval_probs = [r["p"] for r in eval_preds]
    eval_labels = [r["y"] for r in eval_preds]
    mean_yes_no_mass = sum(r["yes_no_mass"] for r in eval_preds) / len(eval_preds)

    summary: dict[str, Any] = {
        "model": args.model,
        "adapter": args.adapter,
        "seed": args.seed,
        "dataset": args.dataset,
        "eval_split": eval_split_out,
        "cal_split": args.cal_split,
        "raw": all_metrics(eval_probs, eval_labels),
        "mean_yes_no_mass": mean_yes_no_mass,
    }
    if args.cal_file:
        summary["cal_file"] = args.cal_file

    cal_preds: list[dict[str, Any]] | None = None
    if cal_items is not None:
        cal_preds = scorer(cal_items)
        cal_probs = [r["p"] for r in cal_preds]
        cal_labels = [r["y"] for r in cal_preds]
        t = fit_temperature(cal_probs, cal_labels)
        summary["temperature"] = t
        summary["calibrated"] = all_metrics(apply_temperature(eval_probs, t), eval_labels)

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        _write_jsonl_atomic(os.path.join(args.output_dir, "eval_preds.jsonl"), eval_preds)
        if cal_preds is not None:
            _write_jsonl_atomic(os.path.join(args.output_dir, "cal_preds.jsonl"), cal_preds)
        _write_json_atomic(os.path.join(args.output_dir, "metrics.json"), summary)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()

"""Build the decider's SFT rows, calibration items, and eval items in Halo's format (D9).

Each example is ONE user turn holding the first N agent steps as a transcript, then ONE assistant turn: "yes" or "no"
(the gold label). The session sits in a single user turn so the only assistant turn in the row is the label:
Halo's completion-only loss matches ``<|im_start|>assistant\\n`` on every assistant turn, so agent turns in the chat
would be trained as well.

Rows longer than ``max_length`` are dropped HERE, with counts per class in build_report.json, so the drop is visible
and not left to Halo's silent drop. Rows containing ChatML control tokens (``<|im_start|>`` or ``<|im_end|>``) in the
user prompt are also dropped and counted in ``build_report.json``.

Outputs (local only, written atomically):
- train.jsonl          SFT rows, from the train split only. Format: {"messages": [user, assistant]}
- cal_items.jsonl      calibration items, from the cal split only. Format: {"prompt": str, "y": 0|1, "instance_id": str}
- eval_items.jsonl     eval items, from the eval split only. Format: {"prompt": str, "y": 0|1, "instance_id": str}
- build_report.json    counts, ChatML token audit, template check results, and settings used

Run from the repo's data/ folder:
    uv run --python 3.12 --with huggingface_hub --with pyarrow --with transformers --with jinja2 python -I halo-format/build.py --n 5 --max-length 4096
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from transformers import AutoTokenizer  # noqa: E402

try:
    from traj import PERMISSIVE, iter_trajectories, license_map, prefix_messages  # noqa: E402
except ImportError:
    from common.traj import PERMISSIVE, iter_trajectories, license_map, prefix_messages  # noqa: E402

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MARKER = "<|im_start|>assistant\n"  # assistant_message_template in the Halo recipe
CHATML_TOKENS = ("<|im_start|>", "<|im_end|>")
SPEAKER = {"system": "system", "user": "environment", "ai": "agent"}
SIDES = ("train", "cal", "eval")

PROMPT = (
    "Below are the first {n} agent steps of a software-engineering session on a GitHub issue, "
    "ending immediately after the {n}-th agent step (before its environment reply).\n\n"
    "{transcript}\n\n"
    "Will this agent resolve the task, so that the repository's tests pass at the end? Answer yes or no."
)


def transcript(messages: list[dict]) -> str:
    """Format non-empty trajectory messages with clean sequential [0], [1], ... indices."""
    kept = []
    for m in messages:
        text = (m.get("text") or "").strip()
        if text:
            kept.append((m["role"], text))
    return "\n\n".join(f"[{i}] {SPEAKER[role]}: {text}" for i, (role, text) in enumerate(kept))


def prompt_text(messages: list[dict], n: int) -> str:
    return PROMPT.format(n=n, transcript=transcript(messages))


def default_split_path() -> str:
    local = os.path.join(HERE, "split.json")
    if os.path.exists(local):
        return local
    return os.path.join(HERE, "..", "split", "split.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="agent steps in the prompt (D9)")
    ap.add_argument("--max-length", type=int, required=True, help="Halo max_length (D9)")
    ap.add_argument("--check-rows", type=int, default=200, help="rows to byte-check against the chat template")
    ap.add_argument("--batch-size", type=int, default=256, help="batch size for fast tokenization")
    ap.add_argument("--split", default=default_split_path(), help="path to 3-way split.json")
    ap.add_argument("--out-dir", default=HERE, help="output directory for jsonl and build_report.json")
    args = ap.parse_args()

    with open(args.split) as f:
        split = json.load(f)

    side_ids = {s: set(split["instances"][s]) for s in SIDES}
    for a, b in (("train", "cal"), ("train", "eval"), ("cal", "eval")):
        assert not (side_ids[a] & side_ids[b]), f"split overlaps between {a} and {b}"
    id_to_side = {iid: s for s in SIDES for iid in side_ids[s]}

    tok = AutoTokenizer.from_pretrained(MODEL)
    label_ids = {lab: tok(lab, add_special_tokens=False).input_ids for lab in ("yes", "no")}
    assert all(len(v) == 1 for v in label_ids.values()), f"label is not one token: {label_ids}"

    lic = license_map()

    stats = {side: Counter() for side in (*SIDES, "unassigned")}
    chatml_audit = {
        "checked_candidates": 0,
        "dropped_total": 0,
        "im_start_hits": 0,
        "im_end_hits": 0,
        "by_side": {s: 0 for s in SIDES},
        "kept_rows_with_chatml_tokens": 0,
        "sample_dropped_instance_ids": [],
    }
    check = {"checked": 0, "marker_count_ok": 0, "label_span_ok": 0, "inference_prefix_ok": 0, "failures": []}

    os.makedirs(args.out_dir, exist_ok=True)
    out_paths = {
        "train": os.path.join(args.out_dir, "train.jsonl"),
        "cal": os.path.join(args.out_dir, "cal_items.jsonl"),
        "eval": os.path.join(args.out_dir, "eval_items.jsonl"),
    }
    tmp_paths = {s: p + ".tmp" for s, p in out_paths.items()}

    def flush_batch(batch: list[tuple[str, str, int, str, str, list[dict], str]], handles: dict) -> None:
        if not batch:
            return
        full_texts = [item[6] for item in batch]
        encodings = tok(full_texts, add_special_tokens=False)
        for (side, iid, y, label, prompt, user, full), ids in zip(batch, encodings["input_ids"]):
            if len(ids) > args.max_length:
                stats[side]["over_max_length_dropped"] += 1
                stats[side][f"over_max_length_dropped_y{y}"] += 1
                continue

            # Audit EVERY kept candidate across all 3 splits for ChatML control tokens.
            chatml_audit["checked_candidates"] += 1
            has_im_start = CHATML_TOKENS[0] in prompt
            has_im_end = CHATML_TOKENS[1] in prompt
            if has_im_start or has_im_end:
                chatml_audit["dropped_total"] += 1
                chatml_audit["by_side"][side] += 1
                if has_im_start:
                    chatml_audit["im_start_hits"] += 1
                if has_im_end:
                    chatml_audit["im_end_hits"] += 1
                if len(chatml_audit["sample_dropped_instance_ids"]) < 20:
                    chatml_audit["sample_dropped_instance_ids"].append(iid)
                stats[side]["chatml_token_dropped"] += 1
                stats[side][f"chatml_token_dropped_y{y}"] += 1
                continue

            if check["checked"] < args.check_rows:
                check["checked"] += 1
                ok = True
                if full.count(MARKER) == 1:
                    check["marker_count_ok"] += 1
                else:
                    ok = False
                if full.count(MARKER) == 1 and full.split(MARKER)[1] == f"{label}<|im_end|>\n":
                    check["label_span_ok"] += 1
                else:
                    ok = False
                inf = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
                if full.count(MARKER) == 1 and inf == full.split(MARKER)[0] + MARKER:
                    check["inference_prefix_ok"] += 1
                else:
                    ok = False
                if not ok:
                    check["failures"].append(iid)

            if side == "train":
                handles[side].write(json.dumps({"messages": user + [{"role": "assistant", "content": label}]}) + "\n")
            else:
                handles[side].write(json.dumps({"prompt": prompt, "y": y, "instance_id": iid}) + "\n")
            stats[side]["kept"] += 1
            stats[side][f"kept_y{y}"] += 1

    handles = {s: open(tmp_paths[s], "w") for s in SIDES}
    try:
        pending: list[tuple[str, str, int, str, str, list[dict], str]] = []
        for row in iter_trajectories(["instance_id", "target", "trajectory"]):
            iid = row["instance_id"]
            if lic.get(iid) not in PERMISSIVE:
                continue
            side = id_to_side.get(iid)
            if side is None:
                stats["unassigned"]["rows"] += 1
                continue
            msgs = prefix_messages(row["trajectory"], args.n)
            if msgs is None:
                stats[side]["short_of_n_steps"] += 1
                continue
            y = int(bool(row["target"]))
            label = "yes" if y else "no"
            prompt = prompt_text(msgs, args.n)
            user = [{"role": "user", "content": prompt}]
            full = tok.apply_chat_template(user + [{"role": "assistant", "content": label}], tokenize=False)
            pending.append((side, iid, y, label, prompt, user, full))
            if len(pending) >= args.batch_size:
                flush_batch(pending, handles)
                pending.clear()
        flush_batch(pending, handles)
        pending.clear()
    except Exception:
        for h in handles.values():
            h.close()
        for p in tmp_paths.values():
            if os.path.exists(p):
                os.remove(p)
        raise
    else:
        for h in handles.values():
            h.close()

    assert check["checked"] == args.check_rows, f"Expected {args.check_rows} checked rows, got {check['checked']}"
    assert check["marker_count_ok"] == check["checked"], f"marker_count_ok failed: {check}"
    assert check["label_span_ok"] == check["checked"], f"label_span_ok failed: {check}"
    assert check["inference_prefix_ok"] == check["checked"], f"inference_prefix_ok failed: {check}"
    assert not check["failures"], f"template check failures: {check['failures'][:10]}"

    for s in SIDES:
        os.replace(tmp_paths[s], out_paths[s])

    report = {
        "model": MODEL,
        "n_steps": args.n,
        "max_length": args.max_length,
        "marker": MARKER,
        "labels": label_ids,
        "split_sha256": split["sha256"],
        "counts": {k: dict(v) for k, v in stats.items()},
        "chatml_audit": chatml_audit,
        "template_check": {k: v for k, v in check.items() if k != "failures"}
        | {"failure_instance_ids": check["failures"][:20]},
        "output_files_bytes": {os.path.basename(p): os.path.getsize(p) for p in out_paths.values()},
    }
    report_path = os.path.join(args.out_dir, "build_report.json")
    report_tmp = report_path + ".tmp"
    with open(report_tmp, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(report_tmp, report_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

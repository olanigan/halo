"""3-way repo-level train / cal / eval split (D9).

Every repository (and therefore every instance and trajectory of that repository) goes to exactly one side:
  - ``cal``   (10%): buckets 0..1 mod 20  (held-out calibration split for temperature scaling)
  - ``eval``  (15%): buckets 2..4 mod 20  (held-out evaluation split)
  - ``train`` (75%): buckets 5..19 mod 20 (SFT training split)

The side is set by a hash of ``repo`` with a fixed salt, so the split is deterministic and independent of row order.
Writes ``split.json`` with canonical repo/instance lists, per-side counts, and a sha256 of the canonical content.
Exits non-zero if any repository or instance appears in more than one split.

Run from the repo's data/ folder:
    uv run --python 3.12 --with huggingface_hub --with pyarrow python -I split/make_split.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

try:
    from traj import PERMISSIVE, instance_metadata, iter_trajectories  # noqa: E402
except ImportError:
    from common.traj import PERMISSIVE, instance_metadata, iter_trajectories  # noqa: E402

SALT = "halo-decider-repo-split-v2"
MOD = 20
SIDES = ("train", "cal", "eval")


def side_of(repo: str) -> str:
    bucket = int(hashlib.sha256(f"{SALT}:{repo}".encode()).hexdigest()[:8], 16) % MOD
    if bucket < 2:
        return "cal"
    if bucket < 5:
        return "eval"
    return "train"


def main() -> None:
    meta = instance_metadata()
    permissive = {iid: repo for iid, (lic, repo) in meta.items() if lic in PERMISSIVE}

    sides = {
        s: {"repos": set(), "instances": set(), "trajectories": 0, "resolved": 0}
        for s in SIDES
    }
    seen_instances: set[str] = set()
    seen_repos: set[str] = set()

    for row in iter_trajectories(["instance_id", "target"]):
        iid = row["instance_id"]
        repo = permissive.get(iid)
        if repo is None:
            continue
        s = side_of(repo)
        seen_instances.add(iid)
        seen_repos.add(repo)
        sides[s]["repos"].add(repo)
        sides[s]["instances"].add(iid)
        sides[s]["trajectories"] += 1
        sides[s]["resolved"] += int(bool(row["target"]))

    pairs = [("train", "cal"), ("train", "eval"), ("cal", "eval")]
    for a, b in pairs:
        repo_overlap = sides[a]["repos"] & sides[b]["repos"]
        inst_overlap = sides[a]["instances"] & sides[b]["instances"]
        if repo_overlap:
            sys.exit(f"repos overlap between {a} and {b}: {len(repo_overlap)}")
        if inst_overlap:
            sys.exit(f"instances overlap between {a} and {b}: {len(inst_overlap)}")

    rule = (
        f"bucket = int(sha256('{SALT}:' + repo)[:8], 16) % {MOD}; "
        "0..1 -> cal (10%), 2..4 -> eval (15%), 5..19 -> train (75%)"
    )
    canonical = {
        "salt": SALT,
        "rule": rule,
        "repos": {s: sorted(sides[s]["repos"]) for s in SIDES},
        "instances": {s: sorted(sides[s]["instances"]) for s in SIDES},
    }
    blob = json.dumps(canonical, sort_keys=True).encode()
    out = {
        "salt": SALT,
        "rule": rule,
        "permissive_instances_in_license_map": len(permissive),
        "permissive_instances_with_trajectories": len(seen_instances),
        "permissive_repos_with_trajectories": len(seen_repos),
        "overlap_repos": 0,
        "overlap_instances": 0,
        "sides": {
            s: {
                "repos": len(sides[s]["repos"]),
                "instances": len(sides[s]["instances"]),
                "trajectories": sides[s]["trajectories"],
                "resolved": sides[s]["resolved"],
                "resolved_rate": round(sides[s]["resolved"] / sides[s]["trajectories"], 4)
                if sides[s]["trajectories"]
                else None,
            }
            for s in SIDES
        },
        "sha256": hashlib.sha256(blob).hexdigest(),
        "repos": canonical["repos"],
        "instances": {
            "salt": SALT,
            "rule": rule,
            **canonical["instances"],
        },
    }

    out_path = os.path.join(HERE, "split.json")
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp_path, out_path)

    summary = {k: v for k, v in out.items() if k not in ("repos", "instances")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

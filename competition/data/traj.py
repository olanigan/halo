"""Shared access to the Nebius SWE-agent trajectories joined to per-instance licenses and repos.

Permissive set D8 (owner decision 2026-12-05). A decider row is the first N ``ai`` steps of a session, rendered as
chat messages. Roles in the dataset: ``system``, ``user``, ``ai``; ``ai`` maps to ``assistant``.

Uses ``huggingface_hub`` + ``pyarrow.parquet`` shard-by-shard with retries instead of unauthenticated streaming,
keeping disk usage bounded (~1.0 GB for all 12 parquet shards) and preventing mid-stream disconnects.
"""

from __future__ import annotations

import os
import time
from typing import Iterator

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

PERMISSIVE = frozenset({"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "cc0-1.0"})
ROLE_TO_CHAT = {"system": "system", "user": "user", "ai": "assistant"}

EXTRA_REPO = "nebius/SWE-bench-extra"
TRAJ_REPO = "nebius/SWE-agent-trajectories"


def _download_with_retry(repo_id: str, filename: str, max_retries: int = 5) -> str:
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        except Exception as err:  # noqa: BLE001
            last_err = err
            if attempt == max_retries:
                raise
            wait = min(30, 2 ** attempt)
            print(f"[retry {attempt}/{max_retries}] {repo_id}/{filename}: {err} (sleeping {wait}s)", flush=True)
            time.sleep(wait)
    assert last_err is not None
    raise last_err


def _parquet_shards(repo_id: str) -> list[str]:
    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=False)
    shards = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
    if not shards:
        raise RuntimeError(f"No parquet shards found in {repo_id}")
    return shards


def instance_metadata() -> dict[str, tuple[str | None, str]]:
    """Return ``{instance_id: (license, repo)}`` from ``nebius/SWE-bench-extra``.

    Verifies that every row's ``instance_id.rsplit('-', 1)[0]`` matches ``repo.replace('/', '__')``.
    """
    meta: dict[str, tuple[str | None, str]] = {}
    for shard in _parquet_shards(EXTRA_REPO):
        path = _download_with_retry(EXTRA_REPO, shard)
        table = pq.read_table(path, columns=["instance_id", "license", "repo"])
        iids = table["instance_id"].to_pylist()
        lics = table["license"].to_pylist()
        repos = table["repo"].to_pylist()
        for iid, lic, repo in zip(iids, lics, repos):
            if not repo:
                raise ValueError(f"Missing repo for instance_id={iid}")
            expected = repo.replace("/", "__")
            derived = iid.rsplit("-", 1)[0]
            if derived != expected:
                raise ValueError(f"Repo mismatch for {iid}: derived={derived!r} vs repo={repo!r}")
            meta[iid] = (lic, repo)
    return meta


def license_map() -> dict[str, str | None]:
    return {iid: lic for iid, (lic, _) in instance_metadata().items()}


def iter_trajectories(columns: list[str], batch_size: int = 512) -> Iterator[dict]:
    """Yield trajectory rows shard-by-shard from ``nebius/SWE-agent-trajectories``."""
    shards = _parquet_shards(TRAJ_REPO)
    for idx, shard in enumerate(shards, 1):
        print(f"[shard {idx}/{len(shards)}] downloading/reading {shard}", flush=True)
        path = _download_with_retry(TRAJ_REPO, shard)
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()


def permissive_rows():
    """Yield every trajectory whose instance carries a permissive license."""
    lic = license_map()
    for row in iter_trajectories(["instance_id", "model_name", "target", "trajectory"]):
        if lic.get(row["instance_id"]) in PERMISSIVE:
            yield row


def prefix_messages(trajectory: list[dict], n: int) -> list[dict] | None:
    """Messages up to and including the n-th ``ai`` step. None when the session has fewer than n steps."""
    out, steps = [], 0
    for m in trajectory:
        out.append(m)
        if m["role"] == "ai":
            steps += 1
            if steps == n:
                return out
    return None


def to_chat(messages: list[dict]) -> list[dict]:
    """Map dataset messages to chat messages. An unknown role raises KeyError (fail loud)."""
    return [{"role": ROLE_TO_CHAT[m["role"]], "content": m.get("text") or ""} for m in messages]

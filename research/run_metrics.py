"""Per-query metrics computation engine for TITAN research.

For every (repository, protocol, split, model, query) tuple, computes:
    - P@1, P@5, P@10
    - R@5, R@10
    - MRR (reciprocal rank within top-50)
    - NDCG@5, NDCG@10

Stores raw per-query results in JSON for downstream statistical analysis.
All aggregate metrics derived programmatically from per-query data.

NO MANUALLY TYPED NUMBERS.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def precision_at_k(predictions: list[str], ground_truth: set[str], k: int) -> float:
    if k <= 0 or not predictions:
        return 0.0
    top_k = predictions[:k]
    return len(set(top_k) & ground_truth) / k


def recall_at_k(predictions: list[str], ground_truth: set[str], k: int) -> float:
    if not ground_truth or k <= 0 or not predictions:
        return 0.0
    top_k = predictions[:k]
    return len(set(top_k) & ground_truth) / len(ground_truth)


def reciprocal_rank(predictions: list[str], ground_truth: set[str], max_rank: int = 50) -> float:
    for rank, f in enumerate(predictions[:max_rank], 1):
        if f in ground_truth:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(predictions: list[str], ground_truth: set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, f in enumerate(predictions[:k], 1)
        if f in ground_truth
    )
    n_rel = min(len(ground_truth), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, n_rel + 1))
    return dcg / idcg if idcg > 0 else 0.0


def compute_metrics(predictions: list[str], ground_truth: set[str]) -> dict[str, float]:
    """Compute the full metric suite for a single (query, prediction) pair."""
    return {
        "p1": precision_at_k(predictions, ground_truth, 1),
        "p5": precision_at_k(predictions, ground_truth, 5),
        "p10": precision_at_k(predictions, ground_truth, 10),
        "r5": recall_at_k(predictions, ground_truth, 5),
        "r10": recall_at_k(predictions, ground_truth, 10),
        "mrr": reciprocal_rank(predictions, ground_truth, max_rank=50),
        "ndcg5": ndcg_at_k(predictions, ground_truth, 5),
        "ndcg10": ndcg_at_k(predictions, ground_truth, 10),
    }


# ---------------------------------------------------------------------------
# Aggregate statistics
# ---------------------------------------------------------------------------

METRIC_KEYS = ["p1", "p5", "p10", "r5", "r10", "mrr", "ndcg5", "ndcg10"]


def aggregate_per_query(per_query_rows: list[dict]) -> dict:
    """Aggregate per-query metric rows into summary statistics.

    Returns dict with mean, median, std, min, max for each metric.
    """
    import statistics

    if not per_query_rows:
        return {"n_queries": 0}

    n = len(per_query_rows)
    result: dict[str, Any] = {"n_queries": n}

    for key in METRIC_KEYS:
        vals = [row["metrics"][key] for row in per_query_rows if "metrics" in row]
        if vals:
            result[key] = {
                "mean": sum(vals) / len(vals),
                "median": statistics.median(vals),
                "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                "min": min(vals),
                "max": max(vals),
                "n": len(vals),
            }

    return result


# ---------------------------------------------------------------------------
# Git commit parsing (shared with evaluation scripts)
# ---------------------------------------------------------------------------

def parse_commits(repo_path: Path) -> list[dict]:
    """Parse chronological git commit history."""
    cmd = ["git", "-C", str(repo_path), "log", "--no-merges", "--numstat",
           "--format=COMMIT %H %ct %an"]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        return []

    commits = []
    curr = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("COMMIT "):
            if curr:
                commits.append(curr)
            parts = line.split(" ", 3)
            curr = {
                "sha": parts[1],
                "time": int(parts[2]),
                "author": parts[3] if len(parts) > 3 else "",
                "files": [],
            }
        elif curr is not None:
            cols = line.split("\t")
            if len(cols) == 3:
                curr["files"].append(cols[2].replace("\\", "/"))

    if curr:
        commits.append(curr)
    commits.reverse()
    return commits


# ---------------------------------------------------------------------------
# Core evaluation engine
# ---------------------------------------------------------------------------

def evaluate_split(
    repo_path: Path,
    titan_instance: Any,
    train_commits: list[dict],
    test_commits: list[dict],
    known_files: set[str],
    models_dict: dict,           # {model_id: rank_fn}
    cochange_matrices: dict,     # {model_id: cochange_matrix}
    static_graph: dict,          # {file: {neighbour: distance}}
    repo_sha: str,
    protocol_id: str,
    split_index: int,
    max_query_files: int = 25,
    min_co_files: int = 2,
) -> dict[str, list[dict]]:
    """Evaluate all models on a single train/test split.

    Returns:
        {model_id: [per_query_row, ...]}
    """
    ref_time = train_commits[-1]["time"] if train_commits else 0
    per_query: dict[str, list[dict]] = {m: [] for m in models_dict}

    for commit in test_commits:
        c_files = [f for f in commit["files"] if f in known_files]
        if len(c_files) < min_co_files:
            continue
        if len(c_files) > max_query_files:
            continue

        for query_file in c_files:
            ground_truth = set(c_files) - {query_file}
            if not ground_truth:
                continue

            for model_id, rank_fn in models_dict.items():
                cm = cochange_matrices.get(model_id, {})

                if model_id == "H":
                    # Production model uses titan directly
                    from research.baselines.models import rank_model_H
                    predictions = rank_model_H(
                        query_file, titan_instance, known_files, limit=100
                    )
                else:
                    predictions = rank_fn(
                        query=query_file,
                        static_graph=static_graph,
                        cochange_matrix=cm,
                        known_files=known_files,
                    )

                metrics = compute_metrics(predictions, ground_truth)

                per_query[model_id].append({
                    "repo": repo_path.name,
                    "repo_sha": repo_sha,
                    "protocol": protocol_id,
                    "split_index": split_index,
                    "train_cutoff_ts": ref_time,
                    "test_commit_sha": commit["sha"],
                    "query_file": query_file,
                    "ground_truth": sorted(ground_truth),
                    "n_ground_truth": len(ground_truth),
                    "predictions_top10": predictions[:10],
                    "n_predictions": len(predictions),
                    "metrics": metrics,
                })

    return per_query


def save_per_query(
    per_query: dict[str, list[dict]],
    output_dir: Path,
    repo_name: str,
    protocol_id: str,
    split_index: int,
) -> dict[str, Path]:
    """Save per-query results for each model to JSON files."""
    out_paths = {}
    for model_id, rows in per_query.items():
        subdir = output_dir / repo_name / f"protocol_{protocol_id}" / f"split_{split_index}"
        subdir.mkdir(parents=True, exist_ok=True)
        out_path = subdir / f"model_{model_id}_per_query.json"
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        out_paths[model_id] = out_path
    return out_paths

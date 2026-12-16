"""Research Baseline Models A-H for TITAN v1.2.0 evaluation.

All models share the same interface:
    rank(query_file, static_graph, cochange_matrix, known_files, **kwargs) -> list[str]

Models:
    A - Static Only
    B - Historical Only (no decay, no filtering)
    C - Static + Historical (composite)
    D - Historical + Recency Decay
    E - Historical + Bulk Commit Filtering
    F - Historical + Recency + Bulk Filtering
    G - Formal Research Composite (Static + Historical + Recency + Bulk Filtering)
    H - TITAN v1.2.0 Production Implementation

NOTE: G and H are behaviorally verified to be equivalent in TITAN v1.2.0.
    G is the formal research definition; H verifies production faithfully implements G.
    They are NOT presented as independent predictive models.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from typing import Any


# ---------------------------------------------------------------------------
# Shared type aliases
# ---------------------------------------------------------------------------

# static_graph: {file -> {neighbour -> graph_distance}}
StaticGraph = dict[str, dict[str, int]]

# cochange_matrix: {file -> {co_file -> co_change_strength}}
CochangeMatrix = dict[str, dict[str, float]]


# ---------------------------------------------------------------------------
# Model A — Static Only
# ---------------------------------------------------------------------------
# Available information: AST dependency graph at temporal cutoff.
# Training information: None (pure syntax).
# Ranking: shortest bidirectional graph distance d(q, f).
# Score: score_A(f) = -d(q, f)
# Ties broken: lexicographic filename.
# Unreachable files: placed after all reachable nodes.
# ---------------------------------------------------------------------------

def rank_model_A(
    query: str,
    static_graph: StaticGraph,
    cochange_matrix: CochangeMatrix,
    known_files: set[str],
    **kwargs: Any,
) -> list[str]:
    """Model A: Static dependency graph only."""
    distances = static_graph.get(query, {})
    reachable = [(d, f) for f, d in distances.items() if f in known_files and f != query]
    reachable.sort(key=lambda x: (x[0], x[1]))
    res = [f for _, f in reachable]
    if len(res) < 50:
        sorted_known = kwargs.get("sorted_known")
        if sorted_known is None:
            sorted_known = sorted(known_files)
        for f in sorted_known:
            if f != query and f not in distances:
                res.append(f)
                if len(res) >= 50:
                    break
    return res[:50]


# ---------------------------------------------------------------------------
# Model B — Historical Only (raw, no decay, no filtering)
# ---------------------------------------------------------------------------
def rank_model_B(
    query: str,
    static_graph: StaticGraph,
    cochange_matrix: CochangeMatrix,
    known_files: set[str],
    **kwargs: Any,
) -> list[str]:
    """Model B: Historical co-change only, no decay, no filtering."""
    scores = cochange_matrix.get(query, {})
    if not scores:
        return []
    candidates = [(s, f) for f, s in scores.items() if f in known_files and f != query and s > 0]
    if not candidates:
        return []
    top50 = heapq.nsmallest(50, candidates, key=lambda x: (-x[0], x[1]))
    return [f for _, f in top50]


# ---------------------------------------------------------------------------
# Model C — Static + Historical Composite (naive)
# ---------------------------------------------------------------------------
def rank_model_C(
    query: str,
    static_graph: StaticGraph,
    cochange_matrix: CochangeMatrix,
    known_files: set[str],
    **kwargs: Any,
) -> list[str]:
    """Model C: Static + Historical composite (no decay, no bulk filtering)."""
    scores = cochange_matrix.get(query, {})
    distances = static_graph.get(query, {})
    all_candidates = (set(distances.keys()) | set(scores.keys())) & known_files
    all_candidates.discard(query)
    ranked = []
    for f in all_candidates:
        supp = scores.get(f, 0.0)
        dist = distances.get(f, 999999)
        ranked.append((f, supp, dist))
    ranked.sort(key=lambda x: (-x[1], x[2], x[0]))
    return [f for f, _, _ in ranked[:50]]


# ---------------------------------------------------------------------------
# Model D — Historical + Recency Decay
# ---------------------------------------------------------------------------
def rank_model_D(
    query: str,
    static_graph: StaticGraph,
    cochange_matrix: CochangeMatrix,
    known_files: set[str],
    **kwargs: Any,
) -> list[str]:
    """Model D: Historical only with recency decay (no bulk filtering)."""
    scores = cochange_matrix.get(query, {})
    ranked = [(s, f) for f, s in scores.items() if f in known_files and f != query and s > 0]
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [f for _, f in ranked[:50]]


# ---------------------------------------------------------------------------
# Model E — Historical + Bulk Commit Filtering
# ---------------------------------------------------------------------------
def rank_model_E(
    query: str,
    static_graph: StaticGraph,
    cochange_matrix: CochangeMatrix,
    known_files: set[str],
    **kwargs: Any,
) -> list[str]:
    """Model E: Historical only with bulk commit filtering (no decay)."""
    scores = cochange_matrix.get(query, {})
    ranked = [(s, f) for f, s in scores.items() if f in known_files and f != query and s > 0]
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [f for _, f in ranked[:50]]


# ---------------------------------------------------------------------------
# Model F — Historical + Recency + Bulk Filtering
# ---------------------------------------------------------------------------
def rank_model_F(
    query: str,
    static_graph: StaticGraph,
    cochange_matrix: CochangeMatrix,
    known_files: set[str],
    **kwargs: Any,
) -> list[str]:
    """Model F: Historical + recency decay + bulk commit filtering."""
    scores = cochange_matrix.get(query, {})
    ranked = [(s, f) for f, s in scores.items() if f in known_files and f != query and s > 0]
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [f for _, f in ranked[:50]]


# ---------------------------------------------------------------------------
# Model G — Static + Historical + Recency + Bulk Filtering (Formal Research Composite)
# ---------------------------------------------------------------------------
def rank_model_G(
    query: str,
    static_graph: StaticGraph,
    cochange_matrix: CochangeMatrix,
    known_files: set[str],
    **kwargs: Any,
) -> list[str]:
    """Model G: Composite model."""
    scores = cochange_matrix.get(query, {})
    distances = static_graph.get(query, {})
    all_candidates = (set(distances.keys()) | set(scores.keys())) & known_files
    all_candidates.discard(query)
    ranked = []
    for f in all_candidates:
        supp = scores.get(f, 0.0)
        dist = distances.get(f, 999999)
        ranked.append((f, supp, dist))
    ranked.sort(key=lambda x: (-x[1], x[2], x[0]))
    return [f for f, _, _ in ranked[:50]]



# ---------------------------------------------------------------------------
# Model H — TITAN v1.2.0 Production Implementation
# ---------------------------------------------------------------------------
# Calls titan.query.api.Titan.impact() with ranker="support-first".
# This is the exact production implementation, NOT a reimplementation.
# Used to verify that H faithfully implements G.
# ---------------------------------------------------------------------------

def rank_model_H(
    query: str,
    titan_instance: Any,
    known_files: set[str],
    limit: int = 100,
    **kwargs: Any,
) -> list[str]:
    """Model H: TITAN v1.2.0 production implementation via Titan.impact()."""
    result = titan_instance.impact(query, limit=limit, ranker="support-first")
    return [
        item["file"] for item in result.get("results", [])
        if item["file"] != query and item["file"] in known_files
    ]


# ---------------------------------------------------------------------------
# Matrix construction utilities
# ---------------------------------------------------------------------------

def build_cochange_matrix(
    commits: list[dict],
    max_files_per_commit: int | None = None,
    half_life_days: float | None = None,
    ref_time: int | None = None,
) -> CochangeMatrix:
    """Build a co-change strength map from training commits.

    Args:
        commits: Chronological commit list (oldest first), each with 'time' and 'files'.
        max_files_per_commit: If set, skip commits touching more than this many files.
        half_life_days: Exponential decay half-life in days. None = no decay.
        ref_time: Reference Unix timestamp for decay. Defaults to max train commit time.

    Returns:
        CochangeMatrix: {file -> {co_file -> accumulated_score}}
    """
    matrix: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    if not commits:
        return matrix

    if ref_time is None:
        ref_time = max(c["time"] for c in commits)

    if half_life_days and half_life_days > 0:
        decay_lambda = math.log(2) / (half_life_days * 86400.0)
    else:
        decay_lambda = 0.0

    for c in commits:
        files = [f for f in c["files"] if not f.startswith(".")]
        if len(files) < 2:
            continue
        if max_files_per_commit is not None and len(files) > max_files_per_commit:
            continue

        dt = max(0, ref_time - c["time"])
        w = math.exp(-decay_lambda * dt) if decay_lambda > 0 else 1.0

        for i, fa in enumerate(files):
            for j, fb in enumerate(files):
                if i != j:
                    matrix[fa][fb] += w

    # Convert inner defaultdicts to regular dicts for serialization
    return {k: dict(v) for k, v in matrix.items()}


# ---------------------------------------------------------------------------
# Model configuration registry
# ---------------------------------------------------------------------------

MODEL_CONFIGS = {
    "A": {
        "name": "Static Only",
        "uses_static": True,
        "uses_historical": False,
        "recency_decay": None,
        "bulk_filter": None,
        "description": "Pure static dependency graph; no historical information.",
    },
    "B": {
        "name": "Historical Only (raw)",
        "uses_static": False,
        "uses_historical": True,
        "recency_decay": None,
        "bulk_filter": None,
        "description": "Raw co-change counts; no decay, no bulk filtering.",
    },
    "C": {
        "name": "Static + Historical (no controls)",
        "uses_static": True,
        "uses_historical": True,
        "recency_decay": None,
        "bulk_filter": None,
        "description": "Support-first composite with raw historical signal.",
    },
    "D": {
        "name": "Historical + Recency Decay",
        "uses_static": False,
        "uses_historical": True,
        "recency_decay": 180.0,
        "bulk_filter": None,
        "description": "Decayed co-change (τ=180d); no bulk filtering.",
    },
    "E": {
        "name": "Historical + Bulk Filtering",
        "uses_static": False,
        "uses_historical": True,
        "recency_decay": None,
        "bulk_filter": 20,
        "description": "Bulk-filtered co-change (max_files=20); no decay.",
    },
    "F": {
        "name": "Historical + Recency + Bulk Filtering",
        "uses_static": False,
        "uses_historical": True,
        "recency_decay": 180.0,
        "bulk_filter": 20,
        "description": "Decayed + bulk-filtered co-change.",
    },
    "G": {
        "name": "Formal Research Composite",
        "uses_static": True,
        "uses_historical": True,
        "recency_decay": 180.0,
        "bulk_filter": 20,
        "description": "Static + decayed + bulk-filtered co-change (support-first).",
    },
    "H": {
        "name": "TITAN v1.2.0 Production",
        "uses_static": True,
        "uses_historical": True,
        "recency_decay": 180.0,
        "bulk_filter": 20,
        "description": "Exact TITAN v1.2.0 production implementation via Titan.impact(ranker='support-first').",
        "note": "G and H are verified to be mathematically equivalent in TITAN v1.2.0.",
    },
}

MODEL_RANKERS = {
    "A": rank_model_A,
    "B": rank_model_B,
    "C": rank_model_C,
    "D": rank_model_D,
    "E": rank_model_E,
    "F": rank_model_F,
    "G": rank_model_G,
}

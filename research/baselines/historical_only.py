"""Formal Model B Baseline: Pure Co-Change Frequency."""

from __future__ import annotations

def rank_historical_only(target: str, cochange_matrix: dict[str, dict[str, float]], known_files: set[str]) -> list[str]:
    """Ranks candidates purely by raw or decayed historical co-change weight (decreasing order)."""
    scores = cochange_matrix.get(target, {})
    candidates = []
    for f, score in scores.items():
        if f != target and f in known_files and score > 0:
            candidates.append((-score, f))
    candidates.sort(key=lambda x: (x[0], x[1]))
    return [c[1] for c in candidates]

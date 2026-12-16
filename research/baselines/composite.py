"""Formal Model C Baseline: Static + Historical Composite (Support-First)."""

from __future__ import annotations

def rank_composite(
    target: str,
    static_distances: dict[str, int],
    cochange_matrix: dict[str, dict[str, float]],
    known_files: set[str]
) -> list[str]:
    """Ranks candidates using TITAN's support-first composite algorithm: (-support, static_dist, filename)."""
    cochange_scores = cochange_matrix.get(target, {})
    all_candidates = (set(static_distances.keys()) | set(cochange_scores.keys())) & known_files
    all_candidates.discard(target)
    
    scored = []
    for f in all_candidates:
        supp = cochange_scores.get(f, 0.0)
        dist = static_distances.get(f, 999999)
        scored.append((f, supp, dist))
        
    scored.sort(key=lambda x: (-x[1], x[2], x[0]))
    return [s[0] for s in scored]

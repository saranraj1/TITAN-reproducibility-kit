"""Formal Model A Baseline: Pure Static Graph Distance."""

from __future__ import annotations
from typing import Any

def rank_static_only(target: str, static_distances: dict[str, int], known_files: set[str]) -> list[str]:
    """Ranks candidates purely by static graph distance (increasing order)."""
    candidates = []
    for f, d in static_distances.items():
        if f != target and f in known_files:
            candidates.append((d, f))
    candidates.sort(key=lambda x: (x[0], x[1]))
    return [c[1] for c in candidates]

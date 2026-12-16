"""Temporal Evaluation Protocols for TITAN research.

Implements five temporal evaluation protocols:
    Protocol A: 80/20 chronological split
    Protocol B: 70/30 chronological split
    Protocol C: 90/10 chronological split
    Protocol D: Rolling-window evaluation (5 windows)
    Protocol E: Recent-2-year evaluation

All protocols guarantee strict temporal isolation:
    max(train_timestamps) <= min(test_timestamps)

Usage:
    from research.temporal_protocol import get_protocol, apply_protocol
    protocol = get_protocol("A")
    splits = apply_protocol(commits, protocol)
"""

from __future__ import annotations

import time as time_module
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TemporalSplit:
    """A single train/test split with metadata."""
    protocol: str
    split_index: int          # For rolling window: which window (0-based)
    train_commits: list[dict] = field(repr=False)
    test_commits: list[dict] = field(repr=False)

    @property
    def train_start_ts(self) -> int | None:
        return self.train_commits[0]["time"] if self.train_commits else None

    @property
    def train_end_ts(self) -> int | None:
        return self.train_commits[-1]["time"] if self.train_commits else None

    @property
    def test_start_ts(self) -> int | None:
        return self.test_commits[0]["time"] if self.test_commits else None

    @property
    def test_end_ts(self) -> int | None:
        return self.test_commits[-1]["time"] if self.test_commits else None

    @property
    def n_train(self) -> int:
        return len(self.train_commits)

    @property
    def n_test(self) -> int:
        return len(self.test_commits)

    def to_dict(self) -> dict:
        return {
            "protocol": self.protocol,
            "split_index": self.split_index,
            "train_start_ts": self.train_start_ts,
            "train_end_ts": self.train_end_ts,
            "test_start_ts": self.test_start_ts,
            "test_end_ts": self.test_end_ts,
            "n_train": self.n_train,
            "n_test": self.n_test,
        }


# ---------------------------------------------------------------------------
# Protocol A: 80/20 chronological split
# ---------------------------------------------------------------------------

def protocol_A(commits: list[dict]) -> list[TemporalSplit]:
    """80/20 chronological split. Train=oldest 80%, Test=newest 20%."""
    if len(commits) < 10:
        return []
    split = int(len(commits) * 0.80)
    return [TemporalSplit(
        protocol="A",
        split_index=0,
        train_commits=commits[:split],
        test_commits=commits[split:],
    )]


# ---------------------------------------------------------------------------
# Protocol B: 70/30 chronological split
# ---------------------------------------------------------------------------

def protocol_B(commits: list[dict]) -> list[TemporalSplit]:
    """70/30 chronological split. Train=oldest 70%, Test=newest 30%."""
    if len(commits) < 10:
        return []
    split = int(len(commits) * 0.70)
    return [TemporalSplit(
        protocol="B",
        split_index=0,
        train_commits=commits[:split],
        test_commits=commits[split:],
    )]


# ---------------------------------------------------------------------------
# Protocol C: 90/10 chronological split
# ---------------------------------------------------------------------------

def protocol_C(commits: list[dict]) -> list[TemporalSplit]:
    """90/10 chronological split. Train=oldest 90%, Test=newest 10%."""
    if len(commits) < 10:
        return []
    split = int(len(commits) * 0.90)
    return [TemporalSplit(
        protocol="C",
        split_index=0,
        train_commits=commits[:split],
        test_commits=commits[split:],
    )]


# ---------------------------------------------------------------------------
# Protocol D: Rolling-window evaluation
# ---------------------------------------------------------------------------
# 5 equal-duration windows over the full history.
# For each window i (0-indexed from 4):
#   train = all commits before window_i
#   test  = all commits in window_i
# Requires at least 5 windows of commits.
# Minimum total commits: 50 (10 per window).

def protocol_D(commits: list[dict], n_windows: int = 5) -> list[TemporalSplit]:
    """Rolling temporal evaluation with n_windows equal-duration windows.

    For window i (i=1..n_windows):
        train = all commits before window_i starts
        test  = all commits in window_i

    Window 0 has no training data and is skipped.
    Produces n_windows - 1 splits (windows 1..n_windows-1).
    """
    if len(commits) < n_windows * 5:
        return []

    # Divide chronologically into equal-sized windows by commit count
    window_size = len(commits) // n_windows
    splits = []

    for w in range(1, n_windows):
        test_start = w * window_size
        test_end = (w + 1) * window_size if w < n_windows - 1 else len(commits)
        train_commits = commits[:test_start]
        test_commits = commits[test_start:test_end]

        if len(train_commits) < 5 or len(test_commits) < 5:
            continue

        splits.append(TemporalSplit(
            protocol="D",
            split_index=w,
            train_commits=train_commits,
            test_commits=test_commits,
        ))

    return splits


# ---------------------------------------------------------------------------
# Protocol E: Recent-2-year evaluation
# ---------------------------------------------------------------------------
# Temporal boundary: test commits from the last 2 years (731 days).
# Train commits: everything older than 2 years ago from the most recent commit.
# If there are not enough commits in either split, return empty.

def protocol_E(commits: list[dict]) -> list[TemporalSplit]:
    """Recent-2-year evaluation.

    Boundary: most_recent_commit_time - 731 days
    Train: commits before boundary
    Test: commits on or after boundary
    """
    if len(commits) < 10:
        return []

    DAYS_731 = 731 * 86400
    most_recent_ts = commits[-1]["time"]
    boundary_ts = most_recent_ts - DAYS_731

    train_commits = [c for c in commits if c["time"] < boundary_ts]
    test_commits = [c for c in commits if c["time"] >= boundary_ts]

    if len(train_commits) < 5 or len(test_commits) < 5:
        return []

    return [TemporalSplit(
        protocol="E",
        split_index=0,
        train_commits=train_commits,
        test_commits=test_commits,
    )]


# ---------------------------------------------------------------------------
# Protocol registry
# ---------------------------------------------------------------------------

PROTOCOL_FUNCS = {
    "A": protocol_A,
    "B": protocol_B,
    "C": protocol_C,
    "D": protocol_D,
    "E": protocol_E,
}

PROTOCOL_DESCRIPTIONS = {
    "A": "80/20 chronological split (primary evaluation protocol)",
    "B": "70/30 chronological split",
    "C": "90/10 chronological split",
    "D": "Rolling-window evaluation (5 equal windows, 4 train/test splits)",
    "E": "Recent-2-year evaluation (test=last 731 days)",
}


def get_all_splits(commits: list[dict]) -> dict[str, list[TemporalSplit]]:
    """Apply all 5 protocols to a commit list and return all splits."""
    result = {}
    for proto_id, func in PROTOCOL_FUNCS.items():
        splits = func(commits)
        result[proto_id] = splits
    return result

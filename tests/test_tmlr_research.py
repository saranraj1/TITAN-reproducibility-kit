"""Unit, temporal-isolation, and non-regression tests for the TITAN TMLR research suite."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.baselines.models import build_cochange_matrix
from research.baselines.static_dependency import build_true_ast_static_graph, get_files_at_commit
from research.run_independent_recovery import parse_commits
from research.temporal_protocol import PROTOCOL_FUNCS
from research.tmlr.features import (
    FEATURE_NAMES,
    CommitHistoryIndex,
    batch_multiplex_ppr,
    build_snapshot_context,
)
from research.tmlr.models_tmlr import (
    ChronologicalMLSuite,
    _build_prequential_dataset,
    _sample_training_candidates,
    get_candidate_sets,
    rank_lexicographic_fixed,
    rank_score_vector,
)


def test_temporal_isolation_all_protocols():
    """Verify strict chronological boundary max(train) <= min(test) across all protocols."""
    repo = ROOT / "bench" / "corpus" / "requests"
    commits = parse_commits(repo)
    for proto, fn in PROTOCOL_FUNCS.items():
        splits = fn(commits)
        assert len(splits) >= 1, f"Protocol {proto} returned no splits"
        for sp in splits:
            assert sp.train_end_ts <= sp.test_start_ts, (
                f"Temporal violation in {proto} split {sp.split_index}"
            )


def test_fixed_candidate_pool_guarantees_identical_universe():
    """Fixed-candidate ranker must only return items from the shared pool and exclude query."""
    pool = {"a.py", "b.py", "c.py", "d.py"}
    static_g = {"q.py": {"b.py": 1, "d.py": 2}}
    co_mat = {"q.py": {"c.py": 5.0, "outside.py": 99.0}}

    r_static = rank_lexicographic_fixed("q.py", pool, static_g, None)
    r_hist = rank_lexicographic_fixed("q.py", pool, None, co_mat)
    r_hyb = rank_lexicographic_fixed("q.py", pool, static_g, co_mat)

    assert set(r_static) == pool
    assert set(r_hist) == pool
    assert set(r_hyb) == pool
    assert "outside.py" not in r_hist
    assert r_static[0] == "b.py"
    assert r_hist[0] == "c.py"
    assert r_hyb[0] == "c.py" and r_hyb[1] == "b.py"


def test_unconfounded_ablation_candidate_sets_consistent():
    """Verify C_G = C_A | C_hist and C_all = C_A | C_B_raw invariants."""
    static_g = {"q.py": {"s1.py": 1, "s2.py": 2, "far.py": 3}}
    raw = {"q.py": {"h_raw.py": 1.0, "h_filt.py": 2.0}}
    full = {"q.py": {"h_filt.py": 1.5}}
    known = {"q.py", "s1.py", "s2.py", "far.py", "h_raw.py", "h_filt.py"}

    sets = get_candidate_sets("q.py", static_g, raw, full, known)
    assert sets["C_A"] == {"s1.py", "s2.py"}
    assert sets["C_hist"] == {"h_filt.py"}
    assert sets["C_G"] == {"s1.py", "s2.py", "h_filt.py"}
    assert sets["C_all"] == {"s1.py", "s2.py", "h_raw.py", "h_filt.py"}
    assert "far.py" not in sets["C_G"]


def test_prequential_features_and_ml_suite_no_leakage():
    """Ensure prequential LTR dataset, TF-IDF, PPR, and ChronologicalMLSuite execute cleanly and deterministically."""
    repo = ROOT / "bench" / "corpus" / "requests"
    commits = parse_commits(repo)
    sp = PROTOCOL_FUNCS["A"](commits)[0]
    cutoff_sha = sp.train_commits[-1]["sha"]
    known = get_files_at_commit(repo, cutoff_sha)
    static_g, _ = build_true_ast_static_graph(repo, cutoff_sha, known)
    ctx = build_snapshot_context(repo, cutoff_sha, static_g, known)

    # Test commit files added only after cutoff must never appear in ctx.sorted_files
    post_only = {f for c in sp.test_commits for f in c["files"]} - known
    assert not (post_only & set(ctx.sorted_files))

    hist_index = CommitHistoryIndex(sp.train_commits)
    X, y, groups = _build_prequential_dataset(repo, sp.train_commits, hist_index, max_train_commits=100)
    assert X.shape[1] == len(FEATURE_NAMES)
    assert sum(groups) == X.shape[0] == len(y)

    suite = ChronologicalMLSuite(repo, sp.train_commits, ctx, hist_index)
    info = suite.fit_and_tune()
    assert info["ltr_train_rows"] == X.shape[0] > 0

    full_co = build_cochange_matrix(sp.train_commits, max_files_per_commit=20, half_life_days=180.0, ref_time=sp.train_commits[-1]["time"])
    bulk_deg = {f: sum(v.values()) for f, v in full_co.items()}
    q = ctx.sorted_files[0]
    cands = [f for f in ctx.sorted_files[1:10] if f != q]
    ppr = batch_multiplex_ppr([q], ctx, full_co)
    scores_1 = suite.score_candidates(q, cands, len(sp.train_commits), sp.train_commits[-1]["time"], ppr.get(q), bulk_deg)
    scores_2 = suite.score_candidates(q, cands, len(sp.train_commits), sp.train_commits[-1]["time"], ppr.get(q), bulk_deg)
    for k in scores_1:
        assert np.allclose(scores_1[k], scores_2[k]), f"Non-deterministic scores for {k}"

    ranked = rank_score_vector(q, cands, scores_1["L2_XGBRanker"])
    assert len(ranked) == len(cands)
    assert q not in ranked


def test_hard_negative_sampling_not_alphabetical():
    """Regression test: negative sampling must prioritize high-cochange/close-static decoys over alphabetical A* files."""
    static_g = {"q.py": {"z_close.py": 1}}
    b20_row = {"z_hot.py": 12.0}
    raw_row = {f"a_noise_{i:02d}.py": 0.1 for i in range(40)}
    raw_row["z_hot.py"] = 12.0
    raw_row["z_bulk.py"] = 9.0
    known = {"q.py", "gt.py", "z_close.py", "z_hot.py", "z_bulk.py"} | set(raw_row.keys())

    cands = _sample_training_candidates(
        "q.py",
        {"gt.py"},
        static_g,
        b20_row,
        raw_row,
        sorted(known),
        known,
        max_cg_negatives=2,
        max_raw_negatives=1,
        max_bg_negatives=2,
    )
    assert cands[0] == "gt.py"
    assert "z_hot.py" in cands
    assert "z_close.py" in cands
    assert "z_bulk.py" in cands

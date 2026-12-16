"""Phases 2-4: Full TMLR Evaluation Campaign Runner.

Executes:
1. Protocol A-E native evaluation across all 12 locked repositories (including prisma).
2. Unconfounded single-factor ablations (C_nodecay, C_nobulk, C, F, G, G_Tuned).
3. Temporally isolated ML/IR baselines (L1_LinearLTR, L2_XGBRanker, L3_MultiplexPPR, L4_LexicalTFIDF).
4. Fixed-candidate controlled comparisons over C_G(q) and C_all(q) on Protocol A.
5. Statistical inference (Wilcoxon + Holm-Bonferroni, macro k=12 & k=11 exact permutation,
   10k cluster bootstrap, Leave-One-Repo-Out, cold-start & failure-mode breakdown).
6. Determinism check across 2 independent runs on Protocol A.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.baselines.models import (
    build_cochange_matrix,
    rank_model_A,
    rank_model_B,
    rank_model_C,
    rank_model_D,
    rank_model_E,
    rank_model_F,
    rank_model_G,
)
from research.baselines.static_dependency import build_true_ast_static_graph, get_files_at_commit
from research.run_independent_recovery import LOCKED_PROTOCOLS, LOCKED_REPOS, parse_commits
from research.run_metrics import METRIC_KEYS, compute_metrics
from research.run_statistics import holm_correction
from research.temporal_protocol import PROTOCOL_FUNCS
from research.tmlr.features import (
    CommitHistoryIndex,
    batch_multiplex_ppr,
    build_snapshot_context,
)
from research.tmlr.models_tmlr import (
    ChronologicalMLSuite,
    get_candidate_sets,
    rank_lexicographic_fixed,
    rank_score_vector,
)

CORPUS_DIR = ROOT / "bench" / "corpus"
OUT_DIR = ROOT / "research" / "results" / "tmlr_v1"

HEURISTIC_MODELS = [
    "A",
    "B",
    "C",
    "C_nodecay",
    "C_nobulk",
    "D",
    "E",
    "F",
    "G",
]

ALL_NATIVE_MODELS = HEURISTIC_MODELS + [
    "G_Tuned",
    "L1_LinearLTR",
    "L2_XGBRanker",
    "L3_MultiplexPPR",
    "L4_LexicalTFIDF",
]

FIXED_MODELS = [
    "A",
    "B",
    "C",
    "C_nodecay",
    "C_nobulk",
    "F",
    "G",
    "L1_LinearLTR",
    "L2_XGBRanker",
    "L3_MultiplexPPR",
    "L4_LexicalTFIDF",
]


def _mean_metrics(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {k: 0.0 for k in METRIC_KEYS}
    return {k: round(float(np.mean([r["metrics"][k] for r in rows])), 6) for k in METRIC_KEYS}


def _exact_paired_permutation_p(deltas: list[float]) -> float:
    """Exact two-sided sign-flip permutation p-value for paired repo macro deltas."""
    arr = np.asarray(deltas, dtype=np.float64)
    k = len(arr)
    obs = abs(float(np.mean(arr)))
    extreme = 0
    total = 1 << k
    for mask in range(total):
        signs = np.array([1.0 if (mask & (1 << i)) else -1.0 for i in range(k)])
        if abs(float(np.mean(arr * signs))) >= obs - 1e-12:
            extreme += 1
    return extreme / total


def _cluster_bootstrap_ci(
    repo_deltas: dict[str, list[float]],
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[list[float], list[float]]:
    """Repository-cluster bootstrap 95% CI (both query-weighted and repo-macro)."""
    rng = np.random.default_rng(seed)
    repos = sorted(repo_deltas.keys())
    k = len(repos)
    macro_means = [float(np.mean(repo_deltas[r])) for r in repos]
    repo_arrays = [np.asarray(repo_deltas[r], dtype=np.float64) for r in repos]

    boot_macro = np.empty(n_boot, dtype=np.float64)
    boot_micro = np.empty(n_boot, dtype=np.float64)
    macro_arr = np.asarray(macro_means, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, k, size=k)
        boot_macro[b] = float(np.mean(macro_arr[idx]))
        sampled = np.concatenate([repo_arrays[i] for i in idx])
        boot_micro[b] = float(np.mean(sampled))

    return (
        [round(float(np.percentile(boot_macro, 2.5)), 6), round(float(np.percentile(boot_macro, 97.5)), 6)],
        [round(float(np.percentile(boot_micro, 2.5)), 6), round(float(np.percentile(boot_micro, 97.5)), 6)],
    )


def _query_bootstrap_ci(deltas: np.ndarray, n_boot: int = 5000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(deltas)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(np.mean(deltas[idx]))
    return [round(float(np.percentile(boots, 2.5)), 6), round(float(np.percentile(boots, 97.5)), 6)]


def evaluate_split(
    repo_path: Path,
    repo_name: str,
    protocol: str,
    split_idx: int,
    train: list[dict],
    test: list[dict],
    run_ml_and_fixed: bool = True,
    run_ppr_tfidf: bool = True,
) -> tuple[dict[str, list[dict]], dict[str, dict[str, list[dict]]], dict]:
    """Evaluate all models on a single strictly-isolated chronological split."""
    ref_time = train[-1]["time"]
    cutoff_sha = train[-1]["sha"]

    known_at_cutoff = get_files_at_commit(repo_path, cutoff_sha)
    sorted_known = sorted(known_at_cutoff)
    static_g, static_prov = build_true_ast_static_graph(repo_path, cutoff_sha, known_at_cutoff)

    # Collect qualifying test queries first so row-restricted historical lookups avoid O(|c|^2) bulk-commit RAM blowups
    qual_queries: list[tuple[dict, str, set[str]]] = []
    for commit in test:
        files = [f for f in commit["files"] if f in known_at_cutoff]
        if 2 <= len(files) <= 25:
            for qf in files:
                gt = set(files) - {qf}
                if gt:
                    qual_queries.append((commit, qf, gt))

    unique_q_files = {qf for _, qf, _ in qual_queries}
    hist_index = CommitHistoryIndex(train)
    n_train = len(train)

    raw = hist_index.query_cochange_for_params(unique_q_files, n_train, None, None, ref_time)
    dec = hist_index.query_cochange_for_params(unique_q_files, n_train, None, 180.0, ref_time)
    bflt = hist_index.query_cochange_for_params(unique_q_files, n_train, 20, None, ref_time)
    full = build_cochange_matrix(train, max_files_per_commit=20, half_life_days=180.0, ref_time=ref_time)
    bulk20_deg = {f: sum(v.values()) for f, v in full.items()}

    native_rows: dict[str, list[dict]] = {m: [] for m in ALL_NATIVE_MODELS}
    fixed_rows: dict[str, dict[str, list[dict]]] = {
        "fixed_C_G": {m: [] for m in FIXED_MODELS},
        "fixed_C_all": {m: [] for m in FIXED_MODELS},
    }

    tuning_info: dict = {}
    tuned_mat = full
    ml_suite: ChronologicalMLSuite | None = None
    ppr_default_map: dict[str, np.ndarray] = {}
    ppr_tuned_map: dict[str, np.ndarray] = {}
    cutoff_ctx = None

    if (run_ml_and_fixed or run_ppr_tfidf) and qual_queries:
        cutoff_ctx = build_snapshot_context(repo_path, cutoff_sha, static_g, known_at_cutoff)
        q_files = [qf for _, qf, _ in qual_queries]
        ppr_default_map = batch_multiplex_ppr(q_files, cutoff_ctx, full, alpha=0.15, beta=0.50)

    if run_ml_and_fixed and qual_queries and cutoff_ctx is not None:
        ml_suite = ChronologicalMLSuite(repo_path, train, cutoff_ctx, hist_index)
        tuning_info = ml_suite.fit_and_tune()
        tuned_mat = hist_index.query_cochange_for_params(
            unique_q_files, n_train, ml_suite.best_m, ml_suite.best_tau, ref_time
        )
        q_files = [qf for _, qf, _ in qual_queries]
        ppr_tuned_map = batch_multiplex_ppr(
            q_files, cutoff_ctx, full, alpha=ml_suite.best_ppr_alpha, beta=ml_suite.best_ppr_beta
        )

    for commit, qf, gt in qual_queries:
        c_sets = get_candidate_sets(qf, static_g, raw, full, known_at_cutoff)
        cold_hist = len(c_sets["C_hist"]) == 0
        cold_raw_hist = len(c_sets["C_B_raw"]) == 0
        cold_static = len(c_sets["C_A"]) == 0

        heuristic_preds = {
            "A": rank_model_A(qf, static_g, {}, known_at_cutoff, sorted_known=sorted_known),
            "B": rank_model_B(qf, static_g, raw, known_at_cutoff),
            "C": rank_model_C(qf, static_g, raw, known_at_cutoff),
            "C_nodecay": rank_model_C(qf, static_g, bflt, known_at_cutoff),
            "C_nobulk": rank_model_C(qf, static_g, dec, known_at_cutoff),
            "D": rank_model_D(qf, static_g, dec, known_at_cutoff),
            "E": rank_model_E(qf, static_g, bflt, known_at_cutoff),
            "F": rank_model_F(qf, static_g, full, known_at_cutoff),
            "G": rank_model_G(qf, static_g, full, known_at_cutoff),
        }
        if run_ml_and_fixed:
            heuristic_preds["G_Tuned"] = rank_model_G(qf, static_g, tuned_mat, known_at_cutoff)

        for mid, preds in heuristic_preds.items():
            native_rows[mid].append(
                {
                    "repo": repo_name,
                    "protocol": protocol,
                    "split_index": split_idx,
                    "commit_sha": commit["sha"],
                    "query_file": qf,
                    "cold_hist": cold_hist,
                    "cold_raw_hist": cold_raw_hist,
                    "cold_static": cold_static,
                    "c_a_size": len(c_sets["C_A"]),
                    "c_b_raw_size": len(c_sets["C_B_raw"]),
                    "c_hist_size": len(c_sets["C_hist"]),
                    "c_g_size": len(c_sets["C_G"]),
                    "c_all_size": len(c_sets["C_all"]),
                    "recall_ceiling_cg": len(c_sets["C_G"] & gt) / len(gt),
                    "recall_ceiling_call": len(c_sets["C_all"] & gt) / len(gt),
                    "metrics": compute_metrics(preds, gt),
                }
            )

        if (run_ml_and_fixed or run_ppr_tfidf) and cutoff_ctx is not None:
            # L3 PPR (tuned on Protocol A; default alpha/beta on B/C/E) & L4 TF-IDF over full known files
            ppr_vec = ppr_tuned_map.get(qf) if run_ml_and_fixed else ppr_default_map.get(qf)
            if ppr_vec is not None:
                q_idx = cutoff_ctx.file_to_idx.get(qf)
                p_scores = ppr_vec.copy()
                if q_idx is not None:
                    p_scores[q_idx] = -1.0
                top_idx = np.argsort(-p_scores, kind="mergesort")[:55]
                l3_native_preds = [cutoff_ctx.sorted_files[i] for i in top_idx if cutoff_ctx.sorted_files[i] != qf][:50]
            else:
                l3_native_preds = []

            q_idx = cutoff_ctx.file_to_idx.get(qf)
            if q_idx is not None and cutoff_ctx.tfidf_matrix.shape[0] > q_idx:
                sims = np.asarray((cutoff_ctx.tfidf_matrix @ cutoff_ctx.tfidf_matrix[q_idx].T).toarray()).ravel()
                sims[q_idx] = -1.0
                top_idx = np.argsort(-sims, kind="mergesort")[:55]
                l4_native_preds = [cutoff_ctx.sorted_files[i] for i in top_idx if cutoff_ctx.sorted_files[i] != qf][:50]
            else:
                l4_native_preds = []

            for mid, preds in [("L3_MultiplexPPR", l3_native_preds), ("L4_LexicalTFIDF", l4_native_preds)]:
                native_rows[mid].append(
                    {
                        "repo": repo_name,
                        "protocol": protocol,
                        "split_index": split_idx,
                        "commit_sha": commit["sha"],
                        "query_file": qf,
                        "cold_hist": cold_hist,
                        "cold_static": cold_static,
                        "metrics": compute_metrics(preds, gt),
                    }
                )

        if run_ml_and_fixed and ml_suite is not None and cutoff_ctx is not None:
            c_g_list = sorted(c_sets["C_G"])
            ml_cg_scores = ml_suite.score_candidates(
                qf, c_g_list, n_train, ref_time, ppr_default_map.get(qf), bulk20_deg
            )
            for mid in ["L1_LinearLTR", "L2_XGBRanker"]:
                preds = rank_score_vector(qf, c_g_list, ml_cg_scores[mid])
                native_rows[mid].append(
                    {
                        "repo": repo_name,
                        "protocol": protocol,
                        "split_index": split_idx,
                        "commit_sha": commit["sha"],
                        "query_file": qf,
                        "cold_hist": cold_hist,
                        "cold_static": cold_static,
                        "metrics": compute_metrics(preds, gt),
                    }
                )

            # Fixed-Candidate Controlled Evaluation on Protocol A
            if protocol == "A":
                for regime_name, pool in [("fixed_C_G", c_sets["C_G"]), ("fixed_C_all", c_sets["C_all"])]:
                    pool_list = sorted(pool)
                    # Note: for L3 in fixed mode, use tuned PPR vector if available
                    ml_pool_scores = ml_suite.score_candidates(
                        qf, pool_list, n_train, ref_time, ppr_default_map.get(qf), bulk20_deg
                    )
                    if ppr_vec is not None:
                        l3_pool = np.array(
                            [float(ppr_vec[cutoff_ctx.file_to_idx[c]]) if c in cutoff_ctx.file_to_idx else 0.0 for c in pool_list],
                            dtype=np.float64,
                        )
                    else:
                        l3_pool = ml_pool_scores["L3_MultiplexPPR"]

                    fixed_preds = {
                        "A": rank_lexicographic_fixed(qf, pool, static_g, None),
                        "B": rank_lexicographic_fixed(qf, pool, None, raw),
                        "C": rank_lexicographic_fixed(qf, pool, static_g, raw),
                        "C_nodecay": rank_lexicographic_fixed(qf, pool, static_g, bflt),
                        "C_nobulk": rank_lexicographic_fixed(qf, pool, static_g, dec),
                        "F": rank_lexicographic_fixed(qf, pool, None, full),
                        "G": rank_lexicographic_fixed(qf, pool, static_g, full),
                        "L1_LinearLTR": rank_score_vector(qf, pool_list, ml_pool_scores["L1_LinearLTR"]),
                        "L2_XGBRanker": rank_score_vector(qf, pool_list, ml_pool_scores["L2_XGBRanker"]),
                        "L3_MultiplexPPR": rank_score_vector(qf, pool_list, l3_pool),
                        "L4_LexicalTFIDF": rank_score_vector(qf, pool_list, ml_pool_scores["L4_LexicalTFIDF"]),
                    }
                    for mid, preds in fixed_preds.items():
                        fixed_rows[regime_name][mid].append(
                            {
                                "repo": repo_name,
                                "protocol": protocol,
                                "commit_sha": commit["sha"],
                                "query_file": qf,
                                "metrics": compute_metrics(preds, gt),
                            }
                        )

    prov = {
        "repo": repo_name,
        "protocol": protocol,
        "split_index": split_idx,
        "cutoff_sha": cutoff_sha,
        "cutoff_timestamp": ref_time,
        "n_known_files_at_cutoff": len(known_at_cutoff),
        "n_qualifying_queries": len(qual_queries),
        "static_edges": static_prov.get("total_directed_edges", 0),
        "tuning_and_ml": tuning_info,
    }
    return native_rows, fixed_rows, prov


def compute_statistical_suite(
    rows_by_model: dict[str, list[dict]],
    comparisons: list[tuple[str, str]],
) -> dict:
    """Compute Wilcoxon + Holm-Bonferroni, macro k=12 & k=11 permutation, cluster bootstrap, LORO."""
    raw_p_list = []
    comp_records = []

    for m_hi, m_lo in comparisons:
        r_hi = rows_by_model[m_hi]
        r_lo = rows_by_model[m_lo]
        assert len(r_hi) == len(r_lo), f"Aligned length mismatch: {m_hi} vs {m_lo}"

        deltas = np.array([a["metrics"]["mrr"] - b["metrics"]["mrr"] for a, b in zip(r_hi, r_lo)], dtype=np.float64)
        nz = deltas[deltas != 0]
        if len(nz) > 0:
            w_stat, p_val = wilcoxon(deltas, zero_method="wilcox")
        else:
            w_stat, p_val = 0.0, 1.0

        by_repo: dict[str, list[float]] = defaultdict(list)
        for a, d in zip(r_hi, deltas):
            by_repo[a["repo"]].append(float(d))

        macro_deltas_12 = {r: float(np.mean(v)) for r, v in sorted(by_repo.items())}
        macro_vals_12 = [macro_deltas_12[r] for r in sorted(macro_deltas_12)]
        p_perm_12 = _exact_paired_permutation_p(macro_vals_12)
        c_macro_12, c_micro_12 = _cluster_bootstrap_ci(by_repo)

        # Also 11-repo subset (excluding prisma) for direct continuity with v1.2.0 preprint
        by_repo_11 = {r: v for r, v in by_repo.items() if r != "prisma"}
        macro_vals_11 = [float(np.mean(by_repo_11[r])) for r in sorted(by_repo_11)]
        p_perm_11 = _exact_paired_permutation_p(macro_vals_11)

        # Leave-one-repo-out range of query-level delta
        loro = {}
        for drop_r in sorted(by_repo):
            kept = [float(d) for a, d in zip(r_hi, deltas) if a["repo"] != drop_r]
            loro[drop_r] = round(float(np.mean(kept)), 6)

        raw_p_list.append(float(p_val))
        comp_records.append(
            {
                "comparison": f"{m_hi} - {m_lo}",
                "n_queries": int(len(deltas)),
                "query_delta_mrr": round(float(np.mean(deltas)), 6),
                "query_bootstrap_ci_95": _query_bootstrap_ci(deltas),
                "wilcoxon_w": float(w_stat),
                "wilcoxon_p_raw": float(p_val),
                "macro_delta_mrr_12": round(float(np.mean(macro_vals_12)), 6),
                "positive_repos_12": int(sum(1 for x in macro_vals_12 if x > 0)),
                "exact_perm_p_12": float(p_perm_12),
                "cluster_ci_95_macro_12": c_macro_12,
                "cluster_ci_95_micro_12": c_micro_12,
                "macro_delta_mrr_11_noprisma": round(float(np.mean(macro_vals_11)), 6),
                "exact_perm_p_11_noprisma": float(p_perm_11),
                "loro_min_delta": min(loro.values()),
                "loro_max_delta": max(loro.values()),
            }
        )

    adj_p_list = holm_correction(raw_p_list)
    for rec, adj_p in zip(comp_records, adj_p_list):
        rec["wilcoxon_p_holm"] = float(adj_p)

    return {"comparisons": comp_records}


def run_campaign(verify_determinism: bool = True) -> dict:
    """Execute the full TMLR research campaign and save verified outputs."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-parse commits once per repository
    repo_commits = {r: parse_commits(CORPUS_DIR / r) for r in LOCKED_REPOS}

    all_native: dict[str, dict[str, list[dict]]] = {
        p: {m: [] for m in ALL_NATIVE_MODELS} for p in LOCKED_PROTOCOLS
    }
    all_fixed_a: dict[str, dict[str, list[dict]]] = {
        "fixed_C_G": {m: [] for m in FIXED_MODELS},
        "fixed_C_all": {m: [] for m in FIXED_MODELS},
    }
    provenance_log: list[dict] = []

    print("=" * 80)
    print("TITAN TMLR RESEARCH CAMPAIGN (12 REPOSITORIES x PROTOCOLS A-E)")
    print("=" * 80)

    for rname in LOCKED_REPOS:
        rpath = CORPUS_DIR / rname
        commits = repo_commits[rname]
        t_repo = time.time()
        for proto in LOCKED_PROTOCOLS:
            splits = PROTOCOL_FUNCS[proto](commits)
            for sp in splits:
                is_proto_a = proto == "A"
                use_ppr_tfidf = proto in {"A", "B", "C", "E"}
                nat, fix, prov = evaluate_split(
                    rpath,
                    rname,
                    proto,
                    sp.split_index,
                    sp.train_commits,
                    sp.test_commits,
                    run_ml_and_fixed=is_proto_a,
                    run_ppr_tfidf=use_ppr_tfidf,
                )
                provenance_log.append(prov)
                for m, rows in nat.items():
                    all_native[proto][m].extend(rows)
                if is_proto_a:
                    for reg, mdict in fix.items():
                        for m, rows in mdict.items():
                            all_fixed_a[reg][m].extend(rows)
        print(f"  [DONE] {rname:12s} in {time.time() - t_repo:.2f}s", flush=True)

    # Determinism verification: independent re-execution on Protocol A for first 4 repos + prisma
    det_status = "SKIPPED"
    det_mismatches = 0
    if verify_determinism:
        det_repos = ["requests", "flask", "fastapi", "prisma"]
        for rname in det_repos:
            sp = PROTOCOL_FUNCS["A"](repo_commits[rname])[0]
            nat2, fix2, _ = evaluate_split(
                CORPUS_DIR / rname, rname, "A", 0, sp.train_commits, sp.test_commits, run_ml_and_fixed=True
            )
            for m in ALL_NATIVE_MODELS:
                r1 = [r for r in all_native["A"][m] if r["repo"] == rname]
                h1 = hashlib.sha256(json.dumps(r1, sort_keys=True).encode("utf-8")).hexdigest()
                h2 = hashlib.sha256(json.dumps(nat2[m], sort_keys=True).encode("utf-8")).hexdigest()
                if h1 != h2:
                    det_mismatches += 1
        det_status = "PASS" if det_mismatches == 0 else "FAIL"
        print(f"[DETERMINISM] Status: {det_status} ({det_mismatches} mismatches)")

    # Summaries
    summary: dict = {
        "n_repositories": len(LOCKED_REPOS),
        "repositories": list(LOCKED_REPOS),
        "determinism_status": det_status,
        "determinism_mismatches": det_mismatches,
        "elapsed_seconds": round(time.time() - t0, 2),
        "protocol_A_native": {},
        "protocol_A_11repos_native": {},
        "protocol_A_fixed_C_G": {},
        "protocol_A_fixed_C_all": {},
        "protocols_robustness": {},
        "per_repo_protocol_A": {},
        "cold_start_protocol_A": {},
        "candidate_space_protocol_A": {},
        "hyperparam_tuning_protocol_A": {},
    }

    for m in ALL_NATIVE_MODELS:
        summary["protocol_A_native"][m] = _mean_metrics(all_native["A"][m])
        rows_11 = [r for r in all_native["A"][m] if r["repo"] != "prisma"]
        summary["protocol_A_11repos_native"][m] = _mean_metrics(rows_11)

    for reg in ["fixed_C_G", "fixed_C_all"]:
        key = f"protocol_A_{reg}"
        for m in FIXED_MODELS:
            summary[key][m] = _mean_metrics(all_fixed_a[reg][m])

    for proto in LOCKED_PROTOCOLS:
        summary["protocols_robustness"][proto] = {
            "n_queries": len(all_native[proto]["G"]),
            "models": {
                m: _mean_metrics(all_native[proto][m])
                for m in ALL_NATIVE_MODELS
                if all_native[proto][m]
            },
        }

    # Per-repo Protocol A breakdown
    for rname in LOCKED_REPOS:
        repo_summary = {}
        for m in ALL_NATIVE_MODELS:
            rows = [r for r in all_native["A"][m] if r["repo"] == rname]
            repo_summary[m] = _mean_metrics(rows)
            if m == "G":
                repo_summary["n_queries"] = len(rows)
        summary["per_repo_protocol_A"][rname] = repo_summary

    # Cold-start breakdown on Protocol A
    g_rows_a = all_native["A"]["G"]
    for slice_name, pred_fn in [
        ("cold_hist_only (C_hist=0)", lambda r: r.get("cold_hist", False)),
        ("cold_raw_hist_only (C_B_raw=0)", lambda r: r.get("cold_raw_hist", False)),
        ("warm_hist (C_hist>0)", lambda r: not r.get("cold_hist", False)),
        ("cold_static_only (C_A=0)", lambda r: r.get("cold_static", False)),
    ]:
        idxs = [i for i, r in enumerate(g_rows_a) if pred_fn(r)]
        summary["cold_start_protocol_A"][slice_name] = {
            "n_queries": len(idxs),
            "models": {
                m: _mean_metrics([all_native["A"][m][i] for i in idxs])
                for m in ["A", "B", "C", "F", "G", "L1_LinearLTR", "L2_XGBRanker", "L3_MultiplexPPR", "L4_LexicalTFIDF"]
            },
        }

    # Candidate-space stats on Protocol A
    summary["candidate_space_protocol_A"] = {
        "n_queries": len(g_rows_a),
        "mean_C_A": round(float(np.mean([r["c_a_size"] for r in g_rows_a])), 2),
        "mean_C_B_raw": round(float(np.mean([r["c_b_raw_size"] for r in g_rows_a])), 2),
        "mean_C_hist": round(float(np.mean([r["c_hist_size"] for r in g_rows_a])), 2),
        "mean_C_G": round(float(np.mean([r["c_g_size"] for r in g_rows_a])), 2),
        "mean_C_all": round(float(np.mean([r["c_all_size"] for r in g_rows_a])), 2),
        "recall_ceiling_C_G": round(float(np.mean([r["recall_ceiling_cg"] for r in g_rows_a])), 4),
        "recall_ceiling_C_all": round(float(np.mean([r["recall_ceiling_call"] for r in g_rows_a])), 4),
    }

    # Hyperparameter tuning summary on Protocol A
    for prov in provenance_log:
        if prov["protocol"] == "A":
            summary["hyperparam_tuning_protocol_A"][prov["repo"]] = prov["tuning_and_ml"]

    # Statistical comparisons
    native_comps = [
        ("G", "A"),
        ("G", "B"),
        ("G", "C"),
        ("G", "C_nodecay"),
        ("G", "C_nobulk"),
        ("G", "F"),
        ("G_Tuned", "G"),
        ("L2_XGBRanker", "G"),
        ("L1_LinearLTR", "G"),
        ("L3_MultiplexPPR", "G"),
        ("L4_LexicalTFIDF", "G"),
    ]
    fixed_comps = [
        ("G", "A"),
        ("G", "B"),
        ("G", "C"),
        ("G", "C_nodecay"),
        ("G", "C_nobulk"),
        ("G", "F"),
        ("L2_XGBRanker", "G"),
        ("L1_LinearLTR", "G"),
        ("L3_MultiplexPPR", "G"),
        ("L4_LexicalTFIDF", "G"),
    ]

    summary["statistics_protocol_A_native"] = compute_statistical_suite(all_native["A"], native_comps)
    summary["statistics_protocol_A_fixed_C_G"] = compute_statistical_suite(all_fixed_a["fixed_C_G"], fixed_comps)
    summary["statistics_protocol_A_fixed_C_all"] = compute_statistical_suite(all_fixed_a["fixed_C_all"], fixed_comps)

    (OUT_DIR / "tmlr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "tmlr_provenance.json").write_text(json.dumps(provenance_log, indent=2), encoding="utf-8")

    # Save per-query Protocol A records for reproducibility & downstream figures
    pq_dir = OUT_DIR / "per_query_protocol_A"
    pq_dir.mkdir(parents=True, exist_ok=True)
    for m in ALL_NATIVE_MODELS:
        (pq_dir / f"model_{m}.json").write_text(json.dumps(all_native["A"][m]), encoding="utf-8")
    for reg in ["fixed_C_G", "fixed_C_all"]:
        reg_dir = OUT_DIR / f"per_query_{reg}"
        reg_dir.mkdir(parents=True, exist_ok=True)
        for m in FIXED_MODELS:
            (reg_dir / f"model_{m}.json").write_text(json.dumps(all_fixed_a[reg][m]), encoding="utf-8")

    print("\n--- PROTOCOL A SUMMARY (12 REPOSITORIES) ---")
    for m in ALL_NATIVE_MODELS:
        s = summary["protocol_A_native"][m]
        print(f"  Native {m:16s}: MRR={s['mrr']:.4f}  P@1={s['p1']:.4f}  R@5={s['r5']:.4f}  NDCG@5={s['ndcg5']:.4f}")
    print("\n--- PROTOCOL A FIXED C_all SUMMARY (PURE RANKING QUALITY) ---")
    for m in FIXED_MODELS:
        s = summary["protocol_A_fixed_C_all"][m]
        print(f"  C_all  {m:16s}: MRR={s['mrr']:.4f}  P@1={s['p1']:.4f}  R@5={s['r5']:.4f}  NDCG@5={s['ndcg5']:.4f}")

    return summary


if __name__ == "__main__":
    run_campaign(verify_determinism=True)

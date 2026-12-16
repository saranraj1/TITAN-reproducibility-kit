"""TMLR Ranker Definitions, Unconfounded Ablations, Fixed-Candidate Controls, and ML Models."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from research.baselines.models import (
    CochangeMatrix,
    StaticGraph,
    build_cochange_matrix,
    rank_model_G,
)
from research.baselines.static_dependency import build_true_ast_static_graph, get_files_at_commit
from research.run_metrics import compute_metrics
from research.tmlr.features import (
    CommitHistoryIndex,
    SnapshotContext,
    batch_multiplex_ppr,
    build_snapshot_context,
    extract_pair_features,
)

TAU_GRID = [30.0, 90.0, 180.0, 365.0, None]
M_GRID = [5, 10, 20, 50, None]
PPR_ALPHA_GRID = [0.10, 0.15, 0.30]
PPR_BETA_GRID = [0.25, 0.50, 0.75]


def get_candidate_sets(
    query: str,
    static_graph: StaticGraph,
    raw_mat: CochangeMatrix,
    full_mat: CochangeMatrix,
    known_files: set[str],
) -> dict[str, set[str]]:
    """Return canonical candidate sets C_A, C_B_raw, C_hist, C_G, and C_all for query."""
    c_a = {f for f, d in static_graph.get(query, {}).items() if d <= 2 and f in known_files and f != query}
    c_b_raw = {f for f, s in raw_mat.get(query, {}).items() if s > 0 and f in known_files and f != query}
    c_hist = {f for f, s in full_mat.get(query, {}).items() if s > 0 and f in known_files and f != query}
    c_g = c_a | c_hist
    c_all = c_a | c_b_raw
    return {
        "C_A": c_a,
        "C_B_raw": c_b_raw,
        "C_hist": c_hist,
        "C_G": c_g,
        "C_all": c_all,
    }


def rank_lexicographic_fixed(
    query: str,
    candidate_pool: set[str],
    static_graph: StaticGraph | None,
    cochange_matrix: CochangeMatrix | None,
    top_k: int = 50,
) -> list[str]:
    """Deterministic lexicographic ranker restricted strictly to candidate_pool."""
    scores = cochange_matrix.get(query, {}) if cochange_matrix is not None else {}
    distances = static_graph.get(query, {}) if static_graph is not None else {}

    ranked = []
    for f in candidate_pool:
        if f == query:
            continue
        supp = float(scores.get(f, 0.0)) if cochange_matrix is not None else 0.0
        dist = int(distances.get(f, 999999)) if static_graph is not None else 999999
        ranked.append((f, supp, dist))

    ranked.sort(key=lambda x: (-x[1], x[2], x[0]))
    return [f for f, _, _ in ranked[:top_k]]


def rank_score_vector(
    query: str,
    candidates: list[str],
    scores: np.ndarray,
    top_k: int = 50,
) -> list[str]:
    """Deterministic ranking by descending continuous score, tie-broken lexicographically."""
    if not candidates:
        return []
    pairs = [(float(scores[i]), candidates[i]) for i in range(len(candidates)) if candidates[i] != query]
    pairs.sort(key=lambda x: (-x[0], x[1]))
    return [f for _, f in pairs[:top_k]]


def _sample_training_candidates(
    query: str,
    gt: set[str],
    static_graph: StaticGraph,
    cochange_b20_row: dict[str, float],
    cochange_raw_row: dict[str, float],
    sorted_known: list[str],
    known_set: set[str],
    max_cg_negatives: int = 25,
    max_raw_negatives: int = 10,
    max_bg_negatives: int = 15,
) -> list[str]:
    """Distribution-matched hard + background negative sampling inside training commits.

    Prioritizes realistic C_G decoys (highest bulk-filtered co-change and closest static
    distance) and raw bulk decoys rather than alphabetically first filenames, preventing
    train/test distribution shift and spurious churn shortcuts.
    """
    positives = sorted(gt)
    dist_q = static_graph.get(query, {})

    cg_pool = ((set(dist_q.keys()) | set(cochange_b20_row.keys())) & known_set) - gt - {query}
    cg_negs = sorted(
        cg_pool,
        key=lambda f: (-cochange_b20_row.get(f, 0.0), dist_q.get(f, 999999), f),
    )[:max_cg_negatives]

    raw_pool = ((set(cochange_raw_row.keys()) & known_set) - gt - {query}) - set(cg_negs)
    raw_negs = sorted(
        raw_pool,
        key=lambda f: (-cochange_raw_row.get(f, 0.0), f),
    )[:max_raw_negatives]

    bg_negs: list[str] = []
    if sorted_known and max_bg_negatives > 0:
        step = max(1, len(sorted_known) // (max_bg_negatives + 1))
        offset = sum(ord(ch) for ch in query) % len(sorted_known)
        seen = set(cg_negs) | set(raw_negs) | gt | {query}
        for k in range(len(sorted_known)):
            cand = sorted_known[(offset + k * step) % len(sorted_known)]
            if cand not in seen:
                bg_negs.append(cand)
                seen.add(cand)
                if len(bg_negs) >= max_bg_negatives:
                    break

    return positives + cg_negs + raw_negs + bg_negs


def _build_prequential_dataset(
    repo_path,
    train_commits: list[dict],
    hist_index: CommitHistoryIndex,
    max_train_commits: int = 100,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build strictly causal prequential LTR training data inside train_commits."""
    n_tot = len(train_commits)
    if n_tot < 10:
        return np.zeros((0, 15), dtype=np.float32), np.zeros((0,), dtype=np.int32), []

    warm_end = max(2, int(n_tot * 0.40))
    mid_end = max(warm_end + 1, int(n_tot * 0.75))

    warm_sha = train_commits[warm_end - 1]["sha"]
    known_warm = get_files_at_commit(repo_path, warm_sha)
    g_warm, _ = build_true_ast_static_graph(repo_path, warm_sha, known_warm)
    ctx_warm = build_snapshot_context(repo_path, warm_sha, g_warm, known_warm)
    ppr_warm_mat = build_cochange_matrix(
        train_commits[:warm_end], max_files_per_commit=20, half_life_days=180.0, ref_time=train_commits[warm_end - 1]["time"]
    )
    deg_warm = {f: sum(v.values()) for f, v in ppr_warm_mat.items()}

    mid_sha = train_commits[mid_end - 1]["sha"]
    known_mid = get_files_at_commit(repo_path, mid_sha)
    g_mid, _ = build_true_ast_static_graph(repo_path, mid_sha, known_mid)
    ctx_mid = build_snapshot_context(repo_path, mid_sha, g_mid, known_mid)
    ppr_mid_mat = build_cochange_matrix(
        train_commits[:mid_end], max_files_per_commit=20, half_life_days=180.0, ref_time=train_commits[mid_end - 1]["time"]
    )
    deg_mid = {f: sum(v.values()) for f, v in ppr_mid_mat.items()}

    qual_indices = [
        idx for idx in range(warm_end, n_tot)
        if 2 <= len(train_commits[idx]["files"]) <= 25
    ]
    if len(qual_indices) > max_train_commits:
        qual_indices = qual_indices[-max_train_commits:]

    x_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    group_sizes: list[int] = []

    known_warm_set = set(ctx_warm.sorted_files)
    known_mid_set = set(ctx_mid.sorted_files)

    # Batch PPR once per snapshot regime for speed
    warm_q = []
    mid_q = []
    for idx in qual_indices:
        c = train_commits[idx]
        if idx < mid_end:
            files = [f for f in c["files"] if f in known_warm_set]
            if 2 <= len(files) <= 25:
                warm_q.extend(files)
        else:
            files = [f for f in c["files"] if f in known_mid_set]
            if 2 <= len(files) <= 25:
                mid_q.extend(files)

    ppr_warm_vecs = batch_multiplex_ppr(warm_q, ctx_warm, ppr_warm_mat, alpha=0.15, beta=0.50) if warm_q else {}
    ppr_mid_vecs = batch_multiplex_ppr(mid_q, ctx_mid, ppr_mid_mat, alpha=0.15, beta=0.50) if mid_q else {}

    for idx in qual_indices:
        c = train_commits[idx]
        if idx < mid_end:
            ctx, known_set, ppr_vecs, bulk_deg = ctx_warm, known_warm_set, ppr_warm_vecs, deg_warm
        else:
            ctx, known_set, ppr_vecs, bulk_deg = ctx_mid, known_mid_set, ppr_mid_vecs, deg_mid

        files = [f for f in c["files"] if f in known_set]
        if not (2 <= len(files) <= 25):
            continue

        b20_rows = hist_index.query_cochange_for_params(set(files), idx, 20, 180.0, int(c["time"]))
        raw_rows = hist_index.query_cochange_for_params(set(files), idx, None, None, int(c["time"]))
        for qf in files:
            gt = set(files) - {qf}
            if not gt:
                continue
            cands = _sample_training_candidates(
                qf,
                gt,
                ctx.static_graph,
                b20_rows.get(qf, {}),
                raw_rows.get(qf, {}),
                ctx.sorted_files,
                known_set,
            )
            if not cands:
                continue
            feats = extract_pair_features(
                qf, cands, ctx, hist_index, idx, int(c["time"]), ppr_vecs.get(qf), bulk_deg
            )
            labels = np.array([1 if cand in gt else 0 for cand in cands], dtype=np.int32)
            if labels.sum() > 0 and labels.sum() < len(labels):
                x_blocks.append(feats)
                y_blocks.append(labels)
                group_sizes.append(len(cands))

    if not x_blocks:
        return np.zeros((0, 15), dtype=np.float32), np.zeros((0,), dtype=np.int32), []

    return np.vstack(x_blocks), np.concatenate(y_blocks), group_sizes


class ChronologicalMLSuite:
    """Trains and caches L1 (Linear LTR), L2 (XGBoost Ranker), L3 (Tuned PPR), and G_Tuned strictly inside train_commits."""

    def __init__(self, repo_path, train_commits: list[dict], cutoff_ctx: SnapshotContext, hist_index: CommitHistoryIndex):
        self.repo_path = repo_path
        self.train_commits = train_commits
        self.cutoff_ctx = cutoff_ctx
        self.hist_index = hist_index

        self.best_tau: float | None = 180.0
        self.best_m: int | None = 20
        self.best_ppr_alpha: float = 0.15
        self.best_ppr_beta: float = 0.50

        self.scaler: StandardScaler | None = None
        self.linear_model: LogisticRegression | None = None
        self.xgb_model: xgb.XGBRanker | None = None
        self.train_stats: dict[str, Any] = {}

    def fit_and_tune(self) -> dict[str, Any]:
        """Tune (tau, M, alpha, beta) on inner chronological val split and fit ML rankers."""
        n_tot = len(self.train_commits)
        val_split = int(n_tot * 0.80)
        inner_train = self.train_commits[:val_split]
        inner_val = self.train_commits[val_split:]

        tuning_info: dict[str, Any] = {"n_inner_train": len(inner_train), "n_inner_val": len(inner_val)}

        if len(inner_train) >= 10 and len(inner_val) >= 5:
            val_cutoff_sha = inner_train[-1]["sha"]
            val_ref_time = inner_train[-1]["time"]
            val_known = get_files_at_commit(self.repo_path, val_cutoff_sha)
            val_static, _ = build_true_ast_static_graph(self.repo_path, val_cutoff_sha, val_known)
            val_ctx = build_snapshot_context(self.repo_path, val_cutoff_sha, val_static, val_known)

            val_queries: list[tuple[str, set[str]]] = []
            for c in inner_val:
                files = [f for f in c["files"] if f in val_known]
                if 2 <= len(files) <= 25:
                    for qf in files:
                        gt = set(files) - {qf}
                        if gt:
                            val_queries.append((qf, gt))

            if val_queries:
                unique_val_q = {qf for qf, _ in val_queries}
                # 1. Tune (tau, M) strictly on inner_val using conservative default-first tie-breaking
                ordered_grid = [(180.0, 20)] + [
                    (t, m) for m in M_GRID for t in TAU_GRID if not (t == 180.0 and m == 20)
                ]
                best_g_mrr = -1.0
                best_pair = (180.0, 20)
                tau_m_results = {}
                for tau_val, m_val in ordered_grid:
                    mat = self.hist_index.query_cochange_for_params(
                        unique_val_q, val_split, m_val, tau_val, val_ref_time
                    )
                    mrrs = [
                        compute_metrics(rank_model_G(qf, val_static, mat, val_known), gt)["mrr"]
                        for qf, gt in val_queries
                    ]
                    mean_mrr = float(np.mean(mrrs))
                    tau_m_results[f"tau={tau_val}_M={m_val}"] = round(mean_mrr, 6)
                    if mean_mrr > best_g_mrr + 1e-6:
                        best_g_mrr = mean_mrr
                        best_pair = (tau_val, m_val)

                self.best_tau, self.best_m = best_pair
                tuning_info["best_tau"] = self.best_tau
                tuning_info["best_M"] = self.best_m
                tuning_info["best_inner_val_G_mrr"] = round(best_g_mrr, 6)
                tuning_info["tau_m_grid"] = tau_m_results

                # 2. Tune PPR (alpha, beta) strictly on inner_val
                val_co = build_cochange_matrix(
                    inner_train, max_files_per_commit=20, half_life_days=180.0, ref_time=val_ref_time
                )
                best_ppr_mrr = -1.0
                best_ppr = (0.15, 0.50)
                q_list = [qf for qf, _ in val_queries]
                for alpha in PPR_ALPHA_GRID:
                    for beta in PPR_BETA_GRID:
                        ppr_vecs = batch_multiplex_ppr(q_list, val_ctx, val_co, alpha=alpha, beta=beta)
                        mrrs = []
                        for qf, gt in val_queries:
                            vec = ppr_vecs.get(qf)
                            if vec is None:
                                mrrs.append(0.0)
                                continue
                            q_idx = val_ctx.file_to_idx.get(qf)
                            scores = vec.copy()
                            if q_idx is not None:
                                scores[q_idx] = -1.0
                            top_idx = np.argsort(-scores, kind="mergesort")[:55]
                            preds = [val_ctx.sorted_files[i] for i in top_idx if val_ctx.sorted_files[i] != qf][:50]
                            mrrs.append(compute_metrics(preds, gt)["mrr"])
                        mean_mrr = float(np.mean(mrrs))
                        if mean_mrr > best_ppr_mrr + 1e-9:
                            best_ppr_mrr = mean_mrr
                            best_ppr = (alpha, beta)

                self.best_ppr_alpha, self.best_ppr_beta = best_ppr
                tuning_info["best_ppr_alpha"] = self.best_ppr_alpha
                tuning_info["best_ppr_beta"] = self.best_ppr_beta
                tuning_info["best_inner_val_ppr_mrr"] = round(best_ppr_mrr, 6)

        # 3. Build causal prequential dataset on train_commits
        X, y, groups = _build_prequential_dataset(
            self.repo_path, self.train_commits, self.hist_index, max_train_commits=100
        )
        tuning_info["ltr_train_rows"] = int(X.shape[0])
        tuning_info["ltr_train_groups"] = len(groups)

        if X.shape[0] > 0 and len(groups) >= 2 and y.sum() > 0:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)

            self.linear_model = LogisticRegression(
                C=0.5,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )
            self.linear_model.fit(X_scaled, y)

            self.xgb_model = xgb.XGBRanker(
                objective="rank:pairwise",
                n_estimators=80,
                max_depth=3,
                learning_rate=0.05,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=1,
                tree_method="hist",
            )
            self.xgb_model.fit(X, y, group=groups, verbose=False)

        self.train_stats = tuning_info
        return tuning_info

    def score_candidates(
        self,
        query: str,
        candidates: list[str],
        max_commit_idx_exclusive: int,
        ref_time: int,
        ppr_vec: np.ndarray | None,
        bulk20_deg: dict[str, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute continuous scores for L1, L2, L3, and L4 on the provided candidate list."""
        m = len(candidates)
        zeros = np.zeros(m, dtype=np.float64)
        if m == 0:
            return {"L1_LinearLTR": zeros, "L2_XGBRanker": zeros, "L3_MultiplexPPR": zeros, "L4_LexicalTFIDF": zeros}

        feats = extract_pair_features(
            query, candidates, self.cutoff_ctx, self.hist_index, max_commit_idx_exclusive, ref_time, ppr_vec, bulk20_deg
        )
        l4_tfidf = feats[:, 13].astype(np.float64)
        l3_ppr = feats[:, 14].astype(np.float64)

        if self.linear_model is not None and self.scaler is not None:
            l1_scores = self.linear_model.decision_function(self.scaler.transform(feats)).astype(np.float64)
        else:
            l1_scores = zeros.copy()

        if self.xgb_model is not None:
            l2_scores = self.xgb_model.predict(feats).astype(np.float64)
        else:
            l2_scores = zeros.copy()

        return {
            "L1_LinearLTR": l1_scores,
            "L2_XGBRanker": l2_scores,
            "L3_MultiplexPPR": l3_ppr,
            "L4_LexicalTFIDF": l4_tfidf,
        }

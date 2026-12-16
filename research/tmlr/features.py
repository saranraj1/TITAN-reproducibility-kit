"""Leak-free feature extraction, TF-IDF lexical indexing, and Multiplex PPR for TMLR evaluation."""
from __future__ import annotations

import math
import posixpath
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from research.baselines.models import StaticGraph
from research.baselines.static_dependency import extract_all_file_contents_at_commit

FEATURE_NAMES = [
    "static_inv_dist",
    "is_1hop",
    "is_2hop",
    "common_static_neighbors_log",
    "cochange_raw_log",
    "cochange_d30_log",
    "cochange_d180_log",
    "cochange_d365_log",
    "cochange_bulk20_d180_log",
    "cochange_jaccard",
    "cand_churn_log",
    "cand_static_deg_log",
    "dir_prefix_sim",
    "tfidf_cosine",
    "ppr_multiplex",
]


@dataclass
class SnapshotContext:
    """Immutable snapshot artifacts frozen at a specific commit SHA."""

    cutoff_sha: str
    sorted_files: list[str]
    file_to_idx: dict[str, int]
    static_graph: StaticGraph
    one_hop_neighbors: dict[str, set[str]]
    p_static: sparse.csr_matrix
    tfidf_matrix: sparse.csr_matrix


def build_tfidf_matrix(
    repo: Path,
    cutoff_sha: str,
    sorted_files: list[str],
) -> sparse.csr_matrix:
    """Build L2-normalized TF-IDF matrix purely from git archive at cutoff_sha."""
    contents = extract_all_file_contents_at_commit(repo, cutoff_sha)
    docs = [contents.get(f, "") for f in sorted_files]
    if not any(docs):
        return sparse.csr_matrix((len(sorted_files), 1), dtype=np.float32)

    vectorizer = TfidfVectorizer(
        token_pattern=r"[A-Za-z_][A-Za-z0-9_]{1,}",
        lowercase=True,
        max_features=20000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    try:
        mat = vectorizer.fit_transform(docs)
    except ValueError:
        return sparse.csr_matrix((len(sorted_files), 1), dtype=np.float32)
    return mat.tocsr()


def build_static_transition(
    static_graph: StaticGraph,
    sorted_files: list[str],
    file_to_idx: dict[str, int],
) -> tuple[sparse.csr_matrix, dict[str, set[str]]]:
    """Construct row-stochastic 1-hop static adjacency transition matrix."""
    n = len(sorted_files)
    rows, cols, vals = [], [], []
    one_hop: dict[str, set[str]] = {}

    for u in sorted_files:
        u_idx = file_to_idx[u]
        nbrs = {v for v, d in static_graph.get(u, {}).items() if d == 1 and v in file_to_idx and v != u}
        one_hop[u] = nbrs
        if nbrs:
            w = 1.0 / len(nbrs)
            for v in sorted(nbrs):
                rows.append(u_idx)
                cols.append(file_to_idx[v])
                vals.append(w)

    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    return mat, one_hop


def build_snapshot_context(
    repo: Path,
    cutoff_sha: str,
    static_graph: StaticGraph,
    known_files: set[str],
) -> SnapshotContext:
    """Create immutable snapshot context (static graph + TF-IDF) at cutoff_sha."""
    sorted_files = sorted(known_files)
    file_to_idx = {f: i for i, f in enumerate(sorted_files)}
    p_static, one_hop = build_static_transition(static_graph, sorted_files, file_to_idx)
    tfidf_matrix = build_tfidf_matrix(repo, cutoff_sha, sorted_files)
    return SnapshotContext(
        cutoff_sha=cutoff_sha,
        sorted_files=sorted_files,
        file_to_idx=file_to_idx,
        static_graph=static_graph,
        one_hop_neighbors=one_hop,
        p_static=p_static,
        tfidf_matrix=tfidf_matrix,
    )


def build_cochange_transition(
    cochange_matrix: dict[str, dict[str, float]],
    file_to_idx: dict[str, int],
    n: int,
) -> sparse.csr_matrix:
    """Construct row-stochastic co-change transition matrix over known files."""
    rows, cols, vals = [], [], []
    for u, nbrs in cochange_matrix.items():
        u_idx = file_to_idx.get(u)
        if u_idx is None:
            continue
        valid = [(file_to_idx[v], float(w)) for v, w in nbrs.items() if v != u and w > 0 and v in file_to_idx]
        if not valid:
            continue
        total = sum(w for _, w in valid)
        if total <= 0:
            continue
        for v_idx, w in valid:
            rows.append(u_idx)
            cols.append(v_idx)
            vals.append(w / total)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def batch_multiplex_ppr(
    queries: list[str],
    ctx: SnapshotContext,
    cochange_matrix: dict[str, dict[str, float]],
    alpha: float = 0.15,
    beta: float = 0.5,
    n_iter: int = 20,
) -> dict[str, np.ndarray]:
    """Compute Personalized PageRank vectors for a batch of query files in one vectorized pass."""
    n = len(ctx.sorted_files)
    if n == 0 or not queries:
        return {}

    unique_q = [q for q in sorted(set(queries)) if q in ctx.file_to_idx]
    if not unique_q:
        return {}

    p_hist = build_cochange_transition(cochange_matrix, ctx.file_to_idx, n)
    p_mix = ((1.0 - beta) * ctx.p_static + beta * p_hist).tocsr()

    row_sums = np.asarray(p_mix.sum(axis=1)).ravel()
    inv_sums = np.where(row_sums > 0, 1.0 / np.maximum(row_sums, 1e-12), 0.0)
    p_mix = sparse.diags(inv_sums) @ p_mix

    q_indices = [ctx.file_to_idx[q] for q in unique_q]
    e_q = np.zeros((len(unique_q), n), dtype=np.float64)
    for row_i, col_i in enumerate(q_indices):
        e_q[row_i, col_i] = 1.0

    r = e_q.copy()
    for _ in range(n_iter):
        r_next = alpha * e_q + (1.0 - alpha) * (r @ p_mix)
        mass = r_next.sum(axis=1, keepdims=True)
        r = r_next + np.maximum(0.0, 1.0 - mass) * e_q

    return {q: r[i] for i, q in enumerate(unique_q)}


def dir_prefix_similarity(path_a: str, path_b: str) -> float:
    """Normalized shared directory depth between two repository-relative paths."""
    da = [p for p in posixpath.dirname(path_a).split("/") if p]
    db = [p for p in posixpath.dirname(path_b).split("/") if p]
    if not da and not db:
        return 1.0
    max_len = max(len(da), len(db))
    if max_len == 0:
        return 1.0
    shared = 0
    for pa, pb in zip(da, db):
        if pa == pb:
            shared += 1
        else:
            break
    return shared / max_len


class CommitHistoryIndex:
    """O(|commits touching q|) inverted index for zero-leakage multi-scale co-change lookup.

    Avoids O(|commit|^2) memory blowups on bulk commits touching thousands of files.
    """

    def __init__(self, commits: list[dict]):
        self.commits: list[tuple[int, list[str]]] = []
        self.file_to_commits: dict[str, list[int]] = defaultdict(list)
        self.churn_prefix: dict[str, list[int]] = defaultdict(list)

        for idx, c in enumerate(commits):
            files = [f for f in c["files"] if not f.startswith(".")]
            self.commits.append((int(c["time"]), files))
            for f in files:
                self.file_to_commits[f].append(idx)

    def query_row_stats(
        self,
        query: str,
        max_commit_idx_exclusive: int,
        ref_time: int,
    ) -> dict[str, dict[str, float]]:
        """Compute multi-scale co-change rows strictly for commits with idx < max_commit_idx_exclusive."""
        raw: dict[str, float] = defaultdict(float)
        d30: dict[str, float] = defaultdict(float)
        d180: dict[str, float] = defaultdict(float)
        d365: dict[str, float] = defaultdict(float)
        bulk20_d180: dict[str, float] = defaultdict(float)
        deg_q = 0.0

        lam30 = math.log(2.0) / (30.0 * 86400.0)
        lam180 = math.log(2.0) / (180.0 * 86400.0)
        lam365 = math.log(2.0) / (365.0 * 86400.0)

        for c_idx in self.file_to_commits.get(query, ()):
            if c_idx >= max_commit_idx_exclusive:
                break
            c_time, files = self.commits[c_idx]
            if len(files) < 2:
                continue
            dt = max(0, ref_time - c_time)
            w30 = math.exp(-lam30 * dt)
            w180 = math.exp(-lam180 * dt)
            w365 = math.exp(-lam365 * dt)
            is_focused = len(files) <= 20

            for fb in files:
                if fb == query:
                    continue
                raw[fb] += 1.0
                d30[fb] += w30
                d180[fb] += w180
                d365[fb] += w365
                if is_focused:
                    bulk20_d180[fb] += w180
                    deg_q += w180

        return {
            "raw": raw,
            "d30": d30,
            "d180": d180,
            "d365": d365,
            "bulk20_d180": bulk20_d180,
            "deg_q": {"_val": deg_q},
        }

    def file_churn_before(self, filename: str, max_commit_idx_exclusive: int) -> int:
        c_list = self.file_to_commits.get(filename)
        if not c_list:
            return 0
        # Binary search count < max_commit_idx_exclusive
        lo, hi = 0, len(c_list)
        while lo < hi:
            mid = (lo + hi) // 2
            if c_list[mid] < max_commit_idx_exclusive:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def query_cochange_for_params(
        self,
        queries: set[str],
        max_commit_idx_exclusive: int,
        max_files_per_commit: int | None,
        half_life_days: float | None,
        ref_time: int,
    ) -> dict[str, dict[str, float]]:
        """Build co-change rows ONLY for the requested queries (O(sum |commits(q)|))."""
        lam = math.log(2.0) / (half_life_days * 86400.0) if (half_life_days and half_life_days > 0) else 0.0
        out: dict[str, dict[str, float]] = {}
        for q in queries:
            row: dict[str, float] = defaultdict(float)
            for c_idx in self.file_to_commits.get(q, ()):
                if c_idx >= max_commit_idx_exclusive:
                    break
                c_time, files = self.commits[c_idx]
                if len(files) < 2:
                    continue
                if max_files_per_commit is not None and len(files) > max_files_per_commit:
                    continue
                dt = max(0, ref_time - c_time)
                w = math.exp(-lam * dt) if lam > 0 else 1.0
                for fb in files:
                    if fb != q:
                        row[fb] += w
            if row:
                out[q] = dict(row)
        return out


def extract_pair_features(
    query: str,
    candidates: list[str],
    ctx: SnapshotContext,
    hist_index: CommitHistoryIndex,
    max_commit_idx_exclusive: int,
    ref_time: int,
    ppr_vec: np.ndarray | None,
    bulk20_deg: dict[str, float] | None = None,
) -> np.ndarray:
    """Extract deterministic 15-dim feature matrix (len(candidates), 15) for query-candidate pairs."""
    m = len(candidates)
    x = np.zeros((m, len(FEATURE_NAMES)), dtype=np.float32)
    if m == 0:
        return x

    q_dist = ctx.static_graph.get(query, {})
    q_one_hop = ctx.one_hop_neighbors.get(query, set())
    q_idx = ctx.file_to_idx.get(query)

    if q_idx is not None and ctx.tfidf_matrix.shape[0] > q_idx:
        tfidf_sims = np.asarray((ctx.tfidf_matrix @ ctx.tfidf_matrix[q_idx].T).toarray()).ravel()
    else:
        tfidf_sims = None

    q_stats = hist_index.query_row_stats(query, max_commit_idx_exclusive, ref_time)
    raw_q = q_stats["raw"]
    d30_q = q_stats["d30"]
    d180_q = q_stats["d180"]
    d365_q = q_stats["d365"]
    b20_q = q_stats["bulk20_d180"]
    deg_q = q_stats["deg_q"]["_val"]

    for row_i, cand in enumerate(candidates):
        dist = q_dist.get(cand)
        if dist is not None and dist <= 2:
            x[row_i, 0] = 1.0 / (1.0 + dist)
            x[row_i, 1] = 1.0 if dist == 1 else 0.0
            x[row_i, 2] = 1.0 if dist == 2 else 0.0

        c_one_hop = ctx.one_hop_neighbors.get(cand, set())
        if q_one_hop and c_one_hop:
            x[row_i, 3] = math.log1p(len(q_one_hop & c_one_hop))

        x[row_i, 4] = math.log1p(raw_q.get(cand, 0.0))
        x[row_i, 5] = math.log1p(d30_q.get(cand, 0.0))
        x[row_i, 6] = math.log1p(d180_q.get(cand, 0.0))
        x[row_i, 7] = math.log1p(d365_q.get(cand, 0.0))

        b20_val = b20_q.get(cand, 0.0)
        x[row_i, 8] = math.log1p(b20_val)
        deg_c = bulk20_deg.get(cand, 0.0) if bulk20_deg is not None else 0.0
        x[row_i, 9] = b20_val / math.sqrt((deg_q + 1.0) * (deg_c + 1.0)) if b20_val > 0 else 0.0

        x[row_i, 10] = math.log1p(hist_index.file_churn_before(cand, max_commit_idx_exclusive))
        x[row_i, 11] = math.log1p(len(c_one_hop))
        x[row_i, 12] = dir_prefix_similarity(query, cand)

        c_idx = ctx.file_to_idx.get(cand)
        if tfidf_sims is not None and c_idx is not None:
            x[row_i, 13] = float(tfidf_sims[c_idx])
        if ppr_vec is not None and c_idx is not None:
            x[row_i, 14] = float(ppr_vec[c_idx])

    return x

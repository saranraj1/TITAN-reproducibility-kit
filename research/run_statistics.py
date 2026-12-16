"""Statistical Analysis for TITAN Research.

Implements:
    - Paired bootstrap confidence intervals (10,000 resamples)
    - Wilcoxon signed-rank test (non-parametric paired test)
    - Cohen's d effect size
    - Holm-Bonferroni correction for multiple comparisons

Statistical significance threshold: alpha = 0.05 (PRE-REGISTERED, do not change after results).
Primary metrics: P@1, R@5, MRR.
Secondary metrics: P@5, P@10, R@10, NDCG@5, NDCG@10.

This file defines the COMPLETE statistical analysis pipeline.
All results are derived from per-query JSON files.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# ─── PRE-REGISTERED PARAMETERS ────────────────────────────────────────────────
ALPHA = 0.05           # Significance threshold — do NOT change after seeing results
N_BOOTSTRAP = 10_000   # Bootstrap resamples
RANDOM_SEED = 42       # Deterministic bootstrap
PRIMARY_METRICS = ["p1", "r5", "mrr"]
SECONDARY_METRICS = ["p5", "p10", "r10", "ndcg5", "ndcg10"]
ALL_METRICS = PRIMARY_METRICS + SECONDARY_METRICS
# ──────────────────────────────────────────────────────────────────────────────


def bootstrap_ci(
    diffs: list[float],
    n_resamples: int = N_BOOTSTRAP,
    confidence: float = 0.95,
    seed: int = RANDOM_SEED,
) -> tuple[float, float, float]:
    """Paired bootstrap confidence interval for mean difference.

    Args:
        diffs: Per-query difference values (model_B - model_A) for a single metric.
        n_resamples: Number of bootstrap resamples.
        confidence: Confidence level (default 0.95 → 95% CI).
        seed: Random seed for reproducibility.

    Returns:
        (mean_diff, ci_lower, ci_upper)
    """
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0

    mean_diff = sum(diffs) / n
    bootstrap_means = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randint(0, n - 1)] for _ in range(n)]
        bootstrap_means.append(sum(sample) / n)

    bootstrap_means.sort()
    alpha_side = (1.0 - confidence) / 2.0
    lower_idx = int(alpha_side * n_resamples)
    upper_idx = int((1.0 - alpha_side) * n_resamples) - 1
    ci_lower = bootstrap_means[max(0, lower_idx)]
    ci_upper = bootstrap_means[min(n_resamples - 1, upper_idx)]

    return mean_diff, ci_lower, ci_upper


def wilcoxon_signed_rank(diffs: list[float]) -> float:
    """Wilcoxon signed-rank test p-value (two-tailed).

    Uses SciPy's stats.wilcoxon with zero_method='wilcox' as authoritative.
    Returns 1.0 for zero-variance or empty samples, NaN for n < 10.
    """
    n = len(diffs)
    if n < 10:
        return float("nan")

    nonzero = [d for d in diffs if d != 0.0]
    if len(nonzero) == 0:
        return 1.0

    try:
        import scipy.stats as stats
        res = stats.wilcoxon(diffs, zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        # Fallback rank calculation with tie handling
        abs_diffs = sorted([(abs(d), d > 0) for d in nonzero], key=lambda x: x[0])
        n_nz = len(abs_diffs)
        w_plus = 0.0
        i = 0
        while i < n_nz:
            j = i
            while j < n_nz - 1 and abs_diffs[j][0] == abs_diffs[j + 1][0]:
                j += 1
            mid_rank = (i + j + 2) / 2.0
            for k in range(i, j + 1):
                if abs_diffs[k][1]:
                    w_plus += mid_rank
            i = j + 1

        expected = n_nz * (n_nz + 1) / 4.0
        variance = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0
        if variance <= 0:
            return 1.0
        z = (w_plus - expected) / math.sqrt(variance)
        return 2.0 * _normal_cdf(-abs(z))


def _normal_cdf(z: float) -> float:
    """Standard normal CDF using math.erfc."""
    return 0.5 * math.erfc(-z / math.sqrt(2))


def cohen_d(diffs: list[float]) -> float:
    """Cohen's d for paired samples (mean / std of differences)."""
    n = len(diffs)
    if n < 2:
        return 0.0
    mean = sum(diffs) / n
    variance = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    std = math.sqrt(variance) if variance > 0 else 0.0
    return mean / std if std > 0 else 0.0


def holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni correction for multiple comparisons.

    Args:
        p_values: Raw p-values in any order.

    Returns:
        Holm-adjusted p-values in the same order as input.
    """
    n = len(p_values)
    if n == 0:
        return []

    # Sort by p-value ascending with original indices
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    prev_adj = 0.0

    for rank, (orig_idx, p) in enumerate(indexed):
        # Holm factor: (n - rank) * p, then take max with previous
        adj = max(prev_adj, (n - rank) * p)
        adjusted[orig_idx] = min(adj, 1.0)
        prev_adj = adj

    return adjusted


def paired_comparison(
    model_a_rows: list[dict],
    model_b_rows: list[dict],
    metric: str,
    comparison_name: str,
) -> dict:
    """Full paired statistical comparison between two models on a single metric.

    Args:
        model_a_rows: Per-query rows for model A (baseline).
        model_b_rows: Per-query rows for model B (treatment).
        metric: Metric key (e.g., 'mrr', 'p1', 'r5').
        comparison_name: Human-readable name for this comparison.

    Returns:
        Dict with full statistical report.
    """
    # Align by (repo, protocol, split_index, test_commit_sha, query_file)
    key = lambda r: (r["repo"], r["protocol"], r["split_index"],
                     r["test_commit_sha"], r["query_file"])

    a_map = {key(r): r["metrics"][metric] for r in model_a_rows if "metrics" in r}
    b_map = {key(r): r["metrics"][metric] for r in model_b_rows if "metrics" in r}

    common_keys = set(a_map.keys()) & set(b_map.keys())
    if not common_keys:
        return {"error": "No aligned query pairs", "comparison": comparison_name, "metric": metric}

    diffs = [b_map[k] - a_map[k] for k in sorted(common_keys)]
    n = len(diffs)
    mean_diff, ci_lower, ci_upper = bootstrap_ci(diffs)
    p_raw = wilcoxon_signed_rank(diffs)
    d = cohen_d(diffs)

    mean_a = sum(a_map[k] for k in common_keys) / n
    mean_b = sum(b_map[k] for k in common_keys) / n

    return {
        "comparison": comparison_name,
        "metric": metric,
        "n_queries": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff": round(mean_diff, 6),
        "ci_95_lower": round(ci_lower, 6),
        "ci_95_upper": round(ci_upper, 6),
        "p_raw": round(p_raw, 6) if not math.isnan(p_raw) else None,
        "p_adjusted": None,   # Set later after Holm correction
        "effect_size_cohens_d": round(d, 4),
        "statistically_significant": None,   # Set after Holm correction
        "note": "p_adjusted uses Holm-Bonferroni correction across all metric comparisons",
    }


def run_full_statistical_analysis(
    per_query_dir: Path,
    output_dir: Path,
    comparisons: list[tuple[str, str, str]],   # [(model_a_id, model_b_id, label), ...]
    protocols: list[str] | None = None,
    repos: list[str] | None = None,
) -> dict:
    """Run the full statistical analysis across all repos, protocols, and comparisons.

    Args:
        per_query_dir: Directory containing per-query JSON files.
        output_dir: Where to write statistical results.
        comparisons: List of (baseline_model_id, treatment_model_id, label).
        protocols: Optional filter on protocol IDs.
        repos: Optional filter on repository names.

    Returns:
        Full statistical report dict.
    """
    def load_model_rows(model_id: str) -> list[dict]:
        rows = []
        pattern = f"**/model_{model_id}_per_query.json"
        for path in sorted(per_query_dir.glob(pattern)):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if protocols:
                    data = [r for r in data if r.get("protocol") in protocols]
                if repos:
                    data = [r for r in data if r.get("repo") in repos]
                rows.extend(data)
            except (json.JSONDecodeError, OSError):
                continue
        return rows

    report: dict[str, Any] = {
        "alpha": ALPHA,
        "n_bootstrap": N_BOOTSTRAP,
        "random_seed": RANDOM_SEED,
        "primary_metrics": PRIMARY_METRICS,
        "secondary_metrics": SECONDARY_METRICS,
        "comparisons": {},
    }

    # Gather all raw p-values for Holm correction
    all_results = []
    for model_a_id, model_b_id, label in comparisons:
        a_rows = load_model_rows(model_a_id)
        b_rows = load_model_rows(model_b_id)

        for metric in ALL_METRICS:
            result = paired_comparison(a_rows, b_rows, metric, label)
            all_results.append((label, metric, result))

    # Apply Holm correction across ALL comparisons × metrics
    raw_pvals = [
        r["p_raw"] if r.get("p_raw") is not None else 1.0
        for _, _, r in all_results
        if "error" not in r
    ]
    adj_pvals = holm_correction(raw_pvals)

    # Reassemble with adjusted p-values
    adj_idx = 0
    for label, metric, result in all_results:
        if "error" not in result and result.get("p_raw") is not None:
            result["p_adjusted"] = round(adj_pvals[adj_idx], 6)
            result["statistically_significant"] = (
                result["p_adjusted"] < ALPHA and result["mean_diff"] > 0
            )
            adj_idx += 1
        report["comparisons"].setdefault(label, {})[metric] = result

    # Write output
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "statistical_analysis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Statistical analysis written to: {out_path}")

    return report


def format_comparison_table(report: dict) -> str:
    """Format statistical results as a markdown table."""
    lines = [
        f"## Statistical Analysis (α = {report['alpha']}, Holm-corrected)",
        "",
        "| Comparison | Metric | n | Mean A | Mean B | Δ | 95% CI | p (adj) | d | Significant |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, metrics in report.get("comparisons", {}).items():
        for metric, r in metrics.items():
            if "error" in r:
                continue
            ci = f"[{r.get('ci_95_lower', '?'):.4f}, {r.get('ci_95_upper', '?'):.4f}]"
            sig = "✓" if r.get("statistically_significant") else "✗"
            p_adj = f"{r.get('p_adjusted', '?'):.4f}" if r.get("p_adjusted") is not None else "N/A"
            lines.append(
                f"| {label} | {metric} | {r.get('n_queries', '?')} | "
                f"{r.get('mean_a', 0):.4f} | {r.get('mean_b', 0):.4f} | "
                f"{r.get('mean_diff', 0):+.4f} | {ci} | {p_adj} | "
                f"{r.get('effect_size_cohens_d', 0):.3f} | {sig} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    per_query_dir = REPO_ROOT / "research" / "results" / "per_query"
    output_dir = REPO_ROOT / "research" / "results" / "statistics"

    COMPARISONS = [
        ("A", "G", "TITAN (G) vs Static-Only (A)"),
        ("A", "H", "TITAN Production (H) vs Static-Only (A)"),
        ("B", "G", "TITAN (G) vs Historical-Only (B)"),
        ("A", "C", "Composite-nocontrols (C) vs Static-Only (A)"),
        ("D", "F", "Recency Effect: F vs D (add bulk filtering)"),
        ("E", "F", "Decay Effect: F vs E (add recency decay)"),
        ("F", "G", "Static Effect: G vs F (add static graph)"),
    ]

    report = run_full_statistical_analysis(
        per_query_dir=per_query_dir,
        output_dir=output_dir,
        comparisons=COMPARISONS,
    )
    print(format_comparison_table(report))

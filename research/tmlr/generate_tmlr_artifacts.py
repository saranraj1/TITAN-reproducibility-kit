"""Generate verified LaTeX tables and publication figures for TITAN_TMLR from tmlr_summary.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = ROOT / "research" / "results" / "tmlr_v1" / "tmlr_summary.json"
CORPUS_PATH = ROOT / "research" / "results" / "tmlr_v1" / "corpus_audit.json"
TMLR_DIR = ROOT / "TITAN_TMLR"
TABLES_DIR = TMLR_DIR / "tables"
FIGURES_DIR = TMLR_DIR / "figures"

MODEL_LABELS = {
    "A": "Model A (2-Hop Static)",
    "B": "Model B (Raw Co-Change)",
    "C": "Model C (Static + Raw Hist.)",
    "C_nodecay": "Model C\\textsubscript{nodecay} (Static + Bulk)",
    "C_nobulk": "Model C\\textsubscript{nobulk} (Static + Decay)",
    "D": "Model D (Decay Only)",
    "E": "Model E (Bulk Filter Only)",
    "F": "Model F (Decay + Bulk)",
    "G": "Model G (TITAN Lexicographic)",
    "G_Tuned": "Model G\\textsubscript{Tuned} (Val-Tuned)",
    "L1_LinearLTR": "L1: Linear LTR (Logistic)",
    "L2_XGBRanker": "L2: XGBoost Ranker (Pairwise)",
    "L3_MultiplexPPR": "L3: Multiplex PPR",
    "L4_LexicalTFIDF": "L4: Lexical TF-IDF",
}


def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return f"${mant:.2f} \\times 10^{{{exp}}}$"
    return f"${p:.4f}$"


def write_tables(summary: dict, corpus: dict) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Table 1: Corpus
    lang_map = {
        "django": "Python",
        "eslint": "JavaScript",
        "express": "JavaScript",
        "fastapi": "Python",
        "flask": "Python",
        "nestjs": "TypeScript",
        "prisma": "TypeScript",
        "pytest": "Python",
        "requests": "Python",
        "sqlalchemy": "Python",
        "vite": "TypeScript",
        "vue": "TypeScript",
    }
    lines = [
        "\\begin{table}[t]",
        "\\caption{Evaluation corpus characteristics under Protocol~A (80/20 chronological split). Unlike the \\mbox{11-repository} v1.2.0 preprint, \\texttt{prisma} is included ($18$ qualifying test commits, $109$ query instances), yielding $1,602$ total queries across $12$ repositories.}",
        "\\label{tab:corpus}",
        "\\begin{center}",
        "\\small",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "\\textbf{Repository} & \\textbf{Language} & \\textbf{Commits} & \\textbf{Files ($T_{\\text{cutoff}}$)} & \\textbf{Test Commits} & \\textbf{Queries} \\\\",
        "\\midrule",
    ]
    tot_c = tot_tc = tot_q = 0
    for r in sorted(summary["repositories"]):
        cinfo = corpus["repositories"][r]
        pa = cinfo["protocols"]["A"]
        sp0 = pa["splits"][0]
        n_commits = cinfo["total_parsed_commits"]
        n_files = sp0["n_known_files_at_cutoff"]
        tc = pa["total_qualifying_test_commits"]
        q = pa["total_query_instances"]
        tot_c += n_commits
        tot_tc += tc
        tot_q += q
        lines.append(f"\\texttt{{{r}}} & {lang_map[r]} & {n_commits:,} & {n_files:,} & {tc} & {q:,} \\\\")
    lines.extend([
        "\\midrule",
        f"\\textbf{{Total (12 Repos)}} & \\textbf{{3 Languages}} & \\textbf{{{tot_c:,}}} & \\textbf{{--}} & \\textbf{{{tot_tc}}} & \\textbf{{{tot_q:,}}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{center}",
        "\\end{table}",
    ])
    (TABLES_DIR / "table1_corpus.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table 2: Primary Native Results (12 repos, 1,602 queries)
    order = [
        "A", "B", "D", "E", "F",
        "C", "C_nobulk", "C_nodecay", "G", "G_Tuned",
        "L1_LinearLTR", "L2_XGBRanker", "L3_MultiplexPPR", "L4_LexicalTFIDF",
    ]
    nat = summary["protocol_A_native"]
    lines = [
        "\\begin{table}[t]",
        "\\caption{Primary retrieval performance across all $12$ repositories under Protocol~A ($n = 1,602$ queries, native candidate regimes). Bold marks the highest score per metric; underline marks the second highest.}",
        "\\label{tab:native-results}",
        "\\begin{center}",
        "\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{MRR} & \\textbf{P@1} & \\textbf{P@5} & \\textbf{R@5} & \\textbf{NDCG@5} \\\\",
        "\\midrule",
    ]
    metrics_cols = ["mrr", "p1", "p5", "r5", "ndcg5"]
    best = {k: max(nat[m][k] for m in order) for k in metrics_cols}
    second = {k: sorted({nat[m][k] for m in order}, reverse=True)[1] for k in metrics_cols}

    for idx_m, m in enumerate(order):
        if idx_m in (5, 10):
            lines.append("\\midrule")
        vals = []
        for k in metrics_cols:
            v = nat[m][k]
            s = f"{v:.4f}"
            if abs(v - best[k]) < 1e-9:
                s = f"\\textbf{{{s}}}"
            elif abs(v - second[k]) < 1e-9:
                s = f"\\underline{{{s}}}"
            vals.append(s)
        lines.append(f"{MODEL_LABELS[m]} & " + " & ".join(vals) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{center}",
        "\\end{table}",
    ])
    (TABLES_DIR / "table2_native_results.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table 3: Fixed-Candidate Controlled Results (C_G and C_all)
    fcg = summary["protocol_A_fixed_C_G"]
    fca = summary["protocol_A_fixed_C_all"]
    f_order = ["A", "B", "F", "C", "C_nobulk", "C_nodecay", "G", "L1_LinearLTR", "L2_XGBRanker", "L3_MultiplexPPR", "L4_LexicalTFIDF"]
    lines = [
        "\\begin{table}[t]",
        "\\caption{Fixed-candidate controlled evaluation under Protocol~A ($n = 1,602$ queries), isolating pure ranking quality from candidate-generation asymmetry over shared candidate sets $\\mathcal{C}_G$ (mean $53.95$ candidates, recall ceiling $0.6067$) and $\\mathcal{C}_{\\text{all}} = \\mathcal{C}_A \\cup \\mathcal{C}_{B,\\text{raw}}$ (mean $811.56$ candidates, recall ceiling $0.9622$).}",
        "\\label{tab:fixed-candidate}",
        "\\begin{center}",
        "\\small",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{\\textbf{Fixed Pool $\\mathcal{C}_G(q)$}} & \\multicolumn{3}{c}{\\textbf{Fixed Pool $\\mathcal{C}_{\\text{all}}(q)$}} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "\\textbf{Ranker} & \\textbf{MRR} & \\textbf{P@1} & \\textbf{NDCG@5} & \\textbf{MRR} & \\textbf{P@1} & \\textbf{NDCG@5} \\\\",
        "\\midrule",
    ]
    best_cg = {k: max(fcg[m][k] for m in f_order) for k in ("mrr", "p1", "ndcg5")}
    best_ca = {k: max(fca[m][k] for m in f_order) for k in ("mrr", "p1", "ndcg5")}
    for idx_m, m in enumerate(f_order):
        if idx_m in (3, 7):
            lines.append("\\midrule")
        row_cells = []
        for pool, best_d in [(fcg, best_cg), (fca, best_ca)]:
            for k in ("mrr", "p1", "ndcg5"):
                v = pool[m][k]
                s = f"{v:.4f}"
                if abs(v - best_d[k]) < 1e-9:
                    s = f"\\textbf{{{s}}}"
                row_cells.append(s)
        lines.append(f"{MODEL_LABELS[m]} & " + " & ".join(row_cells) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{center}",
        "\\end{table}",
    ])
    (TABLES_DIR / "table3_fixed_candidate.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table 4: Statistical Inference (Native and Fixed C_all)
    lines = [
        "\\begin{table}[t]",
        "\\caption{Paired statistical inference across query ($n=1,602$) and repository-macro ($k=12$) levels under Protocol~A. Wilcoxon $p$-values are Holm-Bonferroni adjusted across comparisons within each regime.}",
        "\\label{tab:statistical-effects}",
        "\\begin{center}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "\\textbf{Regime} & \\textbf{Comparison} & \\textbf{$\\Delta$MRR\\textsubscript{q}} & \\textbf{95\\% Query CI} & \\textbf{$p_{\\text{Holm}}$} & \\textbf{$\\Delta$MRR\\textsubscript{macro}} & \\textbf{$p_{\\text{perm},12}$ (Pos.)} \\\\",
        "\\midrule",
    ]
    keep_comps = {"G - A", "G - B", "G - C", "G - C_nodecay", "G - C_nobulk", "G - F", "L1_LinearLTR - G", "L2_XGBRanker - G", "L3_MultiplexPPR - G", "L4_LexicalTFIDF - G"}
    for reg_label, key in [("Native", "statistics_protocol_A_native"), ("Fixed $\\mathcal{C}_{\\text{all}}$", "statistics_protocol_A_fixed_C_all")]:
        for c in summary[key]["comparisons"]:
            if c["comparison"] not in keep_comps:
                continue
            comp_tex = c["comparison"].replace("_", "\\_")
            ci = c["query_bootstrap_ci_95"]
            lines.append(
                f"{reg_label} & {comp_tex} & {c['query_delta_mrr']:+.4f} & $[{ci[0]:+.4f}, {ci[1]:+.4f}]$ & {fmt_p(c['wilcoxon_p_holm'])} & {c['macro_delta_mrr_12']:+.4f} & {c['exact_perm_p_12']:.4f} ({c['positive_repos_12']}/12) \\\\"
            )
        if reg_label == "Native":
            lines.append("\\midrule")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{center}",
        "\\end{table}",
    ])
    (TABLES_DIR / "table4_statistical_effects.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table 5: Multi-Protocol Robustness (A-E) + Cold-Start Slices
    rob = summary["protocols_robustness"]
    lines = [
        "\\begin{table}[t]",
        "\\caption{Temporal robustness across Protocols~A--E (MRR across all $12$ repositories). Protocols~B, C, and E include Multiplex PPR and Lexical TF-IDF; Protocol~D evaluates four rolling historical windows ($n=6,241$ queries).}",
        "\\label{tab:protocols-robustness}",
        "\\begin{center}",
        "\\small",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "\\textbf{Protocol} & \\textbf{Queries} & \\textbf{A} & \\textbf{B} & \\textbf{C} & \\textbf{C\\textsubscript{nodecay}} & \\textbf{G} & \\textbf{L3 (PPR)} & \\textbf{L4 (TF-IDF)} \\\\",
        "\\midrule",
    ]
    p_names = {
        "A": "A (80/20)",
        "B": "B (70/30)",
        "C": "C (90/10)",
        "D": "D (Rolling)",
        "E": "E (2-Year)",
    }
    for p in ["A", "B", "C", "D", "E"]:
        mods = rob[p]["models"]
        l3 = f"{mods['L3_MultiplexPPR']['mrr']:.4f}" if "L3_MultiplexPPR" in mods else "--"
        l4 = f"{mods['L4_LexicalTFIDF']['mrr']:.4f}" if "L4_LexicalTFIDF" in mods else "--"
        lines.append(
            f"{p_names[p]} & {rob[p]['n_queries']:,} & {mods['A']['mrr']:.4f} & {mods['B']['mrr']:.4f} & {mods['C']['mrr']:.4f} & {mods['C_nodecay']['mrr']:.4f} & {mods['G']['mrr']:.4f} & {l3} & {l4} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{center}",
        "\\end{table}",
    ])
    (TABLES_DIR / "table5_protocols_robustness.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table 6: Cold-Start Slice Summary
    cs = summary["cold_start_protocol_A"]
    lines = [
        "\\begin{table}[t]",
        "\\caption{Cold-start regime analysis under Protocol~A ($n=1,602$ queries, MRR). Pairwise XGBoost (L2) leads both warm-history queries ($0.5304$) and overall ($0.5123$), while lexical TF-IDF (L4) leads historical ($0.4913$) and static ($0.5688$) cold-start regimes.}",
        "\\label{tab:cold-start}",
        "\\begin{center}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        "\\textbf{Query Regime} & \\textbf{$n$} & \\textbf{A} & \\textbf{B} & \\textbf{C} & \\textbf{G} & \\textbf{L1} & \\textbf{L2} & \\textbf{L3} & \\textbf{L4} \\\\",
        "\\midrule",
    ]
    cs_labels = [
        ("warm_hist (C_hist>0)", "Warm History ($|\\mathcal{C}_{\\text{hist}}| > 0$)"),
        ("cold_hist_only (C_hist=0)", "Filtered Hist. Cold-Start ($|\\mathcal{C}_{\\text{hist}}| = 0$)"),
        ("cold_raw_hist_only (C_B_raw=0)", "True Zero-History ($|\\mathcal{C}_{B,\\text{raw}}| = 0$)"),
        ("cold_static_only (C_A=0)", "Static Cold-Start ($|\\mathcal{C}_A| = 0$)"),
    ]
    for key, label in cs_labels:
        sl = cs[key]
        m = sl["models"]
        lines.append(
            f"{label} & {sl['n_queries']} & {m['A']['mrr']:.4f} & {m['B']['mrr']:.4f} & {m['C']['mrr']:.4f} & {m['G']['mrr']:.4f} & {m['L1_LinearLTR']['mrr']:.4f} & {m['L2_XGBRanker']['mrr']:.4f} & {m['L3_MultiplexPPR']['mrr']:.4f} & {m['L4_LexicalTFIDF']['mrr']:.4f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{center}",
        "\\end{table}",
    ])
    (TABLES_DIR / "table6_cold_start.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table 7: Per-repository Protocol A MRR breakdown
    pr = summary["per_repo_protocol_A"]
    lines = [
        "\\begin{table}[t]",
        "\\caption{Per-repository Protocol~A MRR across all $12$ repositories, including tuned hyperparameters $(\\tau^*, M^*)$ selected via chronological inner validation inside $\\mathcal{C}_{\\text{train}}$.}",
        "\\label{tab:per-repo}",
        "\\begin{center}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrlllllllll}",
        "\\toprule",
        "\\textbf{Repository} & \\textbf{$n$} & \\textbf{A} & \\textbf{B} & \\textbf{C\\textsubscript{nodecay}} & \\textbf{G} & \\textbf{G\\textsubscript{Tuned}} & \\textbf{L1} & \\textbf{L2} & \\textbf{L4} & \\textbf{$(\\tau^*, M^*)$} \\\\",
        "\\midrule",
    ]
    ht = summary["hyperparam_tuning_protocol_A"]
    for r in sorted(pr.keys()):
        v = pr[r]
        tau_s = "$\\infty$" if ht[r].get("best_tau") is None else f"{int(ht[r]['best_tau'])}"
        m_s = "$\\infty$" if ht[r].get("best_M") is None else f"{int(ht[r]['best_M'])}"
        lines.append(
            f"\\texttt{{{r}}} & {v['n_queries']} & {v['A']['mrr']:.4f} & {v['B']['mrr']:.4f} & {v['C_nodecay']['mrr']:.4f} & {v['G']['mrr']:.4f} & {v['G_Tuned']['mrr']:.4f} & {v['L1_LinearLTR']['mrr']:.4f} & {v['L2_XGBRanker']['mrr']:.4f} & {v['L4_LexicalTFIDF']['mrr']:.4f} & ({tau_s}, {m_s}) \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{center}",
        "\\end{table}",
    ])
    (TABLES_DIR / "table7_per_repo.tex").write_text("\n".join(lines), encoding="utf-8")


def write_figures(summary: dict) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})

    # F06: Native vs Fixed C_all MRR comparison across heuristics & ML rankers
    models = ["A", "B", "F", "C", "C_nobulk", "C_nodecay", "G", "L1_LinearLTR", "L2_XGBRanker", "L3_MultiplexPPR", "L4_LexicalTFIDF"]
    short_names = ["A\n(Static)", "B\n(Raw Hist)", "F\n(Ctrl Hist)", "C\n(S+Raw)", "C_nobulk", "C_nodecay", "G\n(TITAN)", "L1\n(Linear)", "L2\n(XGB)", "L3\n(PPR)", "L4\n(TF-IDF)"]
    nat_vals = [summary["protocol_A_native"][m]["mrr"] for m in models]
    fix_vals = [summary["protocol_A_fixed_C_all"][m]["mrr"] for m in models]

    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=300)
    ax.bar(x - w / 2, nat_vals, w, label="Native Candidate Set", color="#2b5c8f")
    ax.bar(x + w / 2, fix_vals, w, label="Fixed Pool $\\mathcal{C}_{\\mathrm{all}}$ (Controlled)", color="#d97724")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8)
    ax.set_ylabel("Mean Reciprocal Rank (MRR)")
    ax.set_ylim(0, 0.56)
    ax.set_title("Protocol A Retrieval MRR Across 12 Repositories (n = 1,602 Queries): Native vs. Fixed Candidate Pool")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "F06_native_vs_fixed_mrr.png", dpi=300)
    plt.close(fig)

    # F07: Cold-Start vs Warm-History Regime Comparison
    cs = summary["cold_start_protocol_A"]
    regimes = [
        ("warm_hist (C_hist>0)", "Warm History\n(n=1,252)"),
        ("cold_hist_only (C_hist=0)", "Historical Cold-Start\n(n=350)"),
        ("cold_static_only (C_A=0)", "Static Cold-Start\n(n=113)"),
    ]
    cs_models = ["A", "B", "G", "L1_LinearLTR", "L2_XGBRanker", "L3_MultiplexPPR", "L4_LexicalTFIDF"]
    cs_labels = ["A (Static)", "B (Raw Hist)", "G (TITAN)", "L1 (Linear)", "L2 (XGBRanker)", "L3 (PPR)", "L4 (TF-IDF)"]
    colors = ["#7f8c8d", "#95a5a6", "#2b5c8f", "#27ae60", "#c0392b", "#8e44ad", "#d97724"]

    fig, ax = plt.subplots(figsize=(9.5, 4.1), dpi=300)
    rx = np.arange(len(regimes))
    bw = 0.11
    for i, (m, lab, col) in enumerate(zip(cs_models, cs_labels, colors)):
        vals = [cs[rk]["models"][m]["mrr"] for rk, _ in regimes]
        ax.bar(rx + (i - 3.0) * bw, vals, bw, label=lab, color=col)
    ax.set_xticks(rx)
    ax.set_xticklabels([rl for _, rl in regimes])
    ax.set_ylabel("Mean Reciprocal Rank (MRR)")
    ax.set_ylim(0, 0.65)
    ax.set_title("Cold-Start Complementarity Across Query Regimes (Protocol A, n = 1,602)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "F07_cold_start_regimes.png", dpi=300)
    plt.close(fig)

    # F08: Per-Repository MRR Comparison (A, B, C_nodecay, G, L4_LexicalTFIDF)
    pr = summary["per_repo_protocol_A"]
    repos = sorted(pr.keys())
    rx = np.arange(len(repos))
    fig, ax = plt.subplots(figsize=(11.0, 4.3), dpi=300)
    series = [
        ("A", "A (Static)", "#7f8c8d"),
        ("B", "B (Raw Hist)", "#95a5a6"),
        ("G", "G (TITAN)", "#2b5c8f"),
        ("C_nodecay", "C_nodecay", "#16a085"),
        ("L2_XGBRanker", "L2 (XGBRanker)", "#c0392b"),
        ("L4_LexicalTFIDF", "L4 (TF-IDF)", "#d97724"),
    ]
    bw = 0.13
    for i, (m, lab, col) in enumerate(series):
        vals = [pr[r][m]["mrr"] for r in repos]
        ax.bar(rx + (i - 2.5) * bw, vals, bw, label=lab, color=col)
    ax.set_xticks(rx)
    ax.set_xticklabels(repos, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("MRR")
    ax.set_ylim(0, 0.72)
    ax.set_title("Repository-Level Protocol A MRR Across All 12 Open-Source Repositories")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=5, frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "F08_per_repo_mrr.png", dpi=300)
    plt.close(fig)

    # F09: Temporal Robustness Across Protocols A-E
    rob = summary["protocols_robustness"]
    protos = ["A", "B", "C", "D", "E"]
    p_labs = ["A (80/20)", "B (70/30)", "C (90/10)", "D (Rolling)", "E (2-Year)"]
    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=300)
    for m, lab, col, mk in [
        ("A", "A (Static)", "#7f8c8d", "o"),
        ("B", "B (Raw Hist)", "#95a5a6", "s"),
        ("G", "G (TITAN)", "#2b5c8f", "^"),
        ("C_nodecay", "C_nodecay", "#16a085", "D"),
    ]:
        vals = [rob[p]["models"][m]["mrr"] for p in protos]
        ax.plot(p_labs, vals, marker=mk, linewidth=2.0, label=lab, color=col)
    l4_x = ["A (80/20)", "B (70/30)", "C (90/10)", "E (2-Year)"]
    l4_y = [rob[p]["models"]["L4_LexicalTFIDF"]["mrr"] for p in ["A", "B", "C", "E"]]
    ax.plot(l4_x, l4_y, marker="*", linestyle="--", linewidth=1.8, label="L4 (TF-IDF)", color="#d97724")
    ax.set_ylabel("MRR")
    ax.set_ylim(0.15, 0.54)
    ax.set_title("Temporal Robustness Across Five Chronological Protocols (12 Repositories)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=3, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "F09_protocol_robustness.png", dpi=300)
    plt.close(fig)


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    write_tables(summary, corpus)
    write_figures(summary)
    print("Generated 7 LaTeX tables and 4 TMLR figures in TITAN_TMLR/")
    print("\n=== PER-REPO PROTOCOL A MRR ===")
    for r, v in sorted(summary["per_repo_protocol_A"].items()):
        print(
            f"  {r:11s} n={v['n_queries']:3d} A={v['A']['mrr']:.4f} B={v['B']['mrr']:.4f} "
            f"C_nd={v['C_nodecay']['mrr']:.4f} G={v['G']['mrr']:.4f} GT={v['G_Tuned']['mrr']:.4f} "
            f"L1={v['L1_LinearLTR']['mrr']:.4f} L4={v['L4_LexicalTFIDF']['mrr']:.4f}"
        )


if __name__ == "__main__":
    main()

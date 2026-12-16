"""Verify TITAN_TMLR/main.tex syntax, anonymization, citations, figures, tables, and numerical parity."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TMLR_DIR = ROOT / "TITAN_TMLR"
SUMMARY_PATH = ROOT / "research" / "results" / "tmlr_v1" / "tmlr_summary.json"


def verify() -> bool:
    tex = (TMLR_DIR / "main.tex").read_text(encoding="utf-8")
    bib = (TMLR_DIR / "references.bib").read_text(encoding="utf-8")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    errors: list[str] = []

    # 1. TMLR package mode must be anonymized default
    if "\\usepackage{tmlr}" not in tex:
        errors.append("Missing anonymized \\usepackage{tmlr}")

    # 2. Zero author/institution identifiers outside \\author{...} block
    body_start = tex.find("\\begin{document}")
    body = tex[body_start:] if body_start != -1 else tex
    for leak in ("Saran Raj", "Chettinad", "saran17102005", "saranraj1", "C:\\", "C:/Users"):
        if leak.lower() in body.lower():
            errors.append(f"Double-blind leak in body: {leak}")

    # 3. Check markdown backticks absent
    if "`" in body:
        errors.append("Backtick character found in LaTeX body (use \\texttt{...})")

    # 4. Check all \input{...} and \includegraphics{...} files exist
    for rel in re.findall(r"\\input\{([^}]+)\}", tex):
        if not (TMLR_DIR / rel).exists():
            errors.append(f"Missing \\input file: {rel}")
    for rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if not (TMLR_DIR / rel).exists():
            errors.append(f"Missing \\includegraphics file: {rel}")

    # 5. Check all \label and \ref match
    all_tex = tex
    for rel in re.findall(r"\\input\{([^}]+)\}", tex):
        p = TMLR_DIR / rel
        if p.exists():
            all_tex += "\n" + p.read_text(encoding="utf-8")
    labels = set(re.findall(r"\\label\{([^}]+)\}", all_tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", all_tex))
    missing_refs = refs - labels
    if missing_refs:
        errors.append(f"Undefined \\ref labels: {sorted(missing_refs)}")

    # 6. Check all \cite/\citep/\citet exist in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited: set[str] = set()
    for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", all_tex):
        for k in grp.split(","):
            cited.add(k.strip())
    missing_cites = cited - bib_keys
    if missing_cites:
        errors.append(f"Undefined citation keys: {sorted(missing_cites)}")

    # 7. Check key headline numbers against tmlr_summary.json
    nat = summary["protocol_A_native"]
    expected_tokens = [
        f"{nat['G']['mrr']:.4f}",
        f"{nat['C_nodecay']['mrr']:.4f}",
        f"{nat['A']['mrr']:.4f}",
        f"{nat['B']['mrr']:.4f}",
        f"{nat['L2_XGBRanker']['mrr']:.4f}",
        f"{nat['L4_LexicalTFIDF']['mrr']:.4f}",
        f"{summary['protocol_A_fixed_C_all']['G']['mrr']:.4f}",
        f"{summary['protocol_A_fixed_C_all']['B']['mrr']:.4f}",
        f"{summary['protocol_A_fixed_C_all']['L2_XGBRanker']['mrr']:.4f}",
    ]
    for tok in expected_tokens:
        if tok not in all_tex:
            errors.append(f"Expected summary token missing from manuscript/tables: {tok}")

    # 8. Check Broader Impact Statement present
    if "Broader Impact Statement" not in tex:
        errors.append("Missing Broader Impact Statement section")

    if errors:
        print("VERIFICATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        return False

    n_tables = len(re.findall(r"\\input\{([^}]+)\}", tex))
    n_figs = len(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex))
    print("ALL TMLR MANUSCRIPT VERIFICATION CHECKS PASSED:")
    print(f"  - Labels resolved: {len(refs)}/{len(refs)}")
    print(f"  - Citations resolved: {len(cited)}/{len(cited)}")
    print(f"  - Input tables verified: {n_tables}")
    print(f"  - Figures verified: {n_figs}")
    print("  - Double-blind anonymization & numerical parity: PASS")
    return True


if __name__ == "__main__":
    sys.exit(0 if verify() else 1)

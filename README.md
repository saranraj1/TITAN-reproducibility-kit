# TITAN Reproducibility Kit

**Paper:** *Separating Candidate Generation and Ranking Under Temporal Drift in Software Change-Impact Retrieval*  
**Author:** Saran Raj U (`saran17102005@gmail.com`)  
**Repositories:** 12 open-source Python, JavaScript, and TypeScript repositories (`1,602` Protocol A queries; `13,908` queries across Protocols A–E)  
**Determinism:** `PASS` (`0` mismatches)

This standalone kit contains the full causal evaluation suite, precomputed 12-repository benchmark results, pinned Git repository commit SHAs, SHA-256 archive manifest (`MANIFEST.sha256`), one-command orchestrator (`reproduce_all.py`), and both TMLR and arXiv LaTeX manuscript packages.

---

## Quickstart (3 Tiers)

### 0. Install Pinned Dependencies
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Tier 1 — Fast Artifact & Verification Check (~10 seconds, no GitHub clone required)
Verifies environment + `MANIFEST.sha256` checksums, runs unit tests, regenerates all 7 LaTeX tables and data figures (`F06`–`F09`) from the archived 12-repository campaign outputs, checks `TITAN_TMLR/main.tex` numerical parity, and asserts all headline MRRs match:
```bash
python reproduce_all.py --check-env --quick
```
Convenience wrappers:
- Linux / macOS: `./reproduce.sh`
- Windows PowerShell: `.\reproduce.ps1`

### Tier 2 — Full 5-Test Temporal Isolation & Leakage Suite (~15 seconds + single shallow clone)
Fetch just `requests` at its pinned commit SHA (`1f6589ec3a1e`) so all 5 tests in `tests/test_tmlr_research.py` execute (including chronological boundary and leakage invariants):
```bash
python reproduce_all.py --fetch-corpus --repos requests
python reproduce_all.py --check-env --quick
```

### Tier 3 — End-to-End 12-Repository Empirical Reproduction (~6–8 minutes)
Shallow-clones all 12 repositories at exact pinned SHAs from `corpus_sources.json`, re-runs the corpus audit, executes the full deterministic causal campaign across Protocols A–E and $\mathcal{C}_G / \mathcal{C}_{\text{all}}$, regenerates artifacts, and asserts bit-exact MRR parity:
```bash
python reproduce_all.py --fetch-corpus
python reproduce_all.py --full
```

### Optional — Recompile TMLR & arXiv PDFs
Requires `tectonic` or `pdflatex` + `bibtex`:
```bash
python reproduce_all.py --build-pdfs
```

---

## Headline Reference Results (Protocol A, 12 Repositories, 1,602 Queries)

| Model | Native MRR | Fixed $\mathcal{C}_G$ MRR | Fixed $\mathcal{C}_{\text{all}}$ MRR |
|---|---:|---:|---:|
| Model A (`2-hop AST`) | 0.2162 | 0.2325 | 0.2165 |
| Model B (`Raw Co-Change`) | 0.3896 | 0.4156 | 0.3923 |
| `C_nodecay` (`Bulk-Filtered, No Decay`) | 0.4768 | 0.4768 | 0.4771 |
| Model G (`TITAN Lexicographic`) | 0.4584 | 0.4584 | 0.4587 |
| `L1_LinearLTR` (Prequential) | 0.4228 | 0.4228 | 0.3686 |
| `L2_XGBRanker` (Pairwise) | **0.5123** | **0.5123** | 0.4498 |
| `L3_MultiplexPPR` | 0.4390 | 0.4354 | 0.4391 |
| `L4_LexicalTFIDF` | 0.4686 | 0.4759 | **0.4696** |

---

## Kit Layout

```
.
├── README.md
├── CITATION.bib
├── MANIFEST.sha256
├── requirements.txt
├── corpus_sources.json
├── fetch_corpus.py
├── reproduce_all.py
├── reproduce.ps1
├── reproduce.sh
├── research/
│   ├── temporal_protocol.py
│   ├── run_metrics.py
│   ├── run_statistics.py
│   ├── run_independent_recovery.py
│   ├── baselines/                  # Static AST, co-change, and lexicographic evaluators
│   ├── tmlr/                       # Prequential LTR, PPR, TF-IDF, campaign & verifier
│   └── results/tmlr_v1/            # Archived 12-repo audit, provenance, and summary JSON
├── tests/
│   └── test_tmlr_research.py       # Temporal isolation, leakage, and ranker invariants
├── TITAN_TMLR/                     # TMLR LaTeX package + submission & preprint PDFs
└── TITAN_ARXIV/                    # arXiv LaTeX package + compiled PDFs
```

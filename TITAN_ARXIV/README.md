# TITAN arXiv LaTeX Package

This directory contains the self-contained arXiv preprint LaTeX source and compiled PDF:

- **Title:** Separating Candidate Generation and Ranking Under Temporal Drift in Software Change-Impact Retrieval
- **Author:** Saran Raj U (`saran17102005@gmail.com`)
- **Format:** Single-column 11pt `article`, `letterpaper`, 1.0-inch margins, `newtxtext`/`newtxmath`, `natbib` (`plainnat`).
- **Source:** [main.tex](main.tex), [references.bib](references.bib), `figures/`, `tables/`.
- **arXiv Source Upload Bundle:** `TITAN_ARXIV_SUBMISSION.zip` (`.tex`, `.bbl`, `references.bib`, `tables/`, and `figures/`, ready for arXiv upload).
- **Reproducibility Kit:** [https://github.com/saranraj1/TITAN-reproducibility-kit](https://github.com/saranraj1/TITAN-reproducibility-kit)
- **Compiled PDF:** `main.pdf` / `TITAN_arXiv.pdf`.

## Compilation
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
Or with Tectonic:
```bash
tectonic main.tex
```

# TITAN — TMLR LaTeX Submission Package

This directory contains the TMLR-formatted manuscript (`main.tex`), official style files (`tmlr.sty`, `tmlr.bst` from `JmlrOrg/tmlr-style-file`), bibliography (`references.bib`), figures (`figures/`), and machine-generated tables (`tables/`).

## Compilation Modes
1. **Anonymized Double-Blind Submission (`main.tex` -> `main.pdf`)**:
   Uses `\usepackage{tmlr}`, which suppresses author names/affiliations and shows `Under review as submission to TMLR`.
2. **Preprint (`main_preprint.tex` -> `main_preprint.pdf`)**:
   Uses `\usepackage[preprint]{tmlr}`, showing full author name/affiliation and removing the TMLR review header.
3. **Camera-Ready (Accepted)**:
   Replace `\usepackage{tmlr}` with `\usepackage[accepted]{tmlr}` and fill `\month`, `\year`, and `\openreview`.

## Build Commands (TeX Live / MiKTeX / Overleaf)
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

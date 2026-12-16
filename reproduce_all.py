"""One-command reproducibility orchestrator for TITAN.

Modes:
    python reproduce_all.py --check-env
        Check Python version, pinned package availability, git CLI, and SHA-256 manifest.

    python reproduce_all.py --quick
        Verify manifest, run pytest suite (running all 5 tests if bench/corpus/requests
        exists, or the 3 offline tests otherwise), regenerate tables/figures from the
        archived 12-repo results, verify manuscript integrity, and validate key metrics.

    python reproduce_all.py --fetch-corpus [--repos requests ...]
        Shallow-clone pinned repositories into bench/corpus/<repo>.

    python reproduce_all.py --full
        Run full 12-repository corpus audit, deterministic campaign execution (~6-8 min),
        artifact regeneration, manuscript verification, and parity check against reference MRRs.

    python reproduce_all.py --build-pdfs
        Compile TMLR and arXiv LaTeX manuscripts using tectonic or pdflatex + bibtex.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "MANIFEST.sha256"
SUMMARY_PATH = ROOT / "research" / "results" / "tmlr_v1" / "tmlr_summary.json"

REQUIRED_MODULES = [
    "numpy",
    "scipy",
    "sklearn",
    "xgboost",
    "matplotlib",
    "pytest",
]

EXPECTED_HEADLINE_MRR = {
    ("protocol_A_native", "A"): 0.216158,
    ("protocol_A_native", "B"): 0.389605,
    ("protocol_A_native", "C_nodecay"): 0.476784,
    ("protocol_A_native", "G"): 0.458413,
    ("protocol_A_native", "L2_XGBRanker"): 0.512316,
    ("protocol_A_native", "L4_LexicalTFIDF"): 0.468632,
    ("protocol_A_fixed_C_G", "G"): 0.458413,
    ("protocol_A_fixed_C_G", "L2_XGBRanker"): 0.512316,
    ("protocol_A_fixed_C_all", "B"): 0.392319,
    ("protocol_A_fixed_C_all", "G"): 0.458685,
    ("protocol_A_fixed_C_all", "L2_XGBRanker"): 0.449789,
    ("protocol_A_fixed_C_all", "L4_LexicalTFIDF"): 0.469561,
}


def _run_py(args: list[str], env_extra: dict[str, str] | None = None) -> None:
    cmd = [sys.executable] + args
    print(f"[RUN] {' '.join(cmd)}")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) if not existing_pp else f"{ROOT}{os.pathsep}{existing_pp}"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed (exit {proc.returncode}): {' '.join(cmd)}")


BINARY_EXTENSIONS = {".png", ".pdf"}


def _canonical_bytes(path_str: str, payload: bytes) -> bytes:
    """Normalize text line endings to LF so hashes match across OSes and git checkouts."""
    if Path(path_str).suffix.lower() in BINARY_EXTENSIONS:
        return payload
    return payload.replace(b"\r\n", b"\n")


def verify_manifest(allow_missing: bool = False) -> tuple[int, int]:
    """Verify SHA-256 checksums recorded in MANIFEST.sha256."""
    if not MANIFEST_PATH.exists():
        if allow_missing:
            return 0, 0
        raise FileNotFoundError(f"Missing {MANIFEST_PATH}")
    checked = 0
    mismatches: list[str] = []
    for raw_line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        digest, rel_path = line.split("  ", 1)
        target = ROOT / rel_path
        if not target.exists():
            mismatches.append(f"MISSING: {rel_path}")
            continue
        actual = hashlib.sha256(_canonical_bytes(rel_path, target.read_bytes())).hexdigest()
        checked += 1
        if actual != digest:
            mismatches.append(f"HASH MISMATCH: {rel_path}")
    if mismatches:
        raise RuntimeError(
            "Manifest integrity check failed:\n  " + "\n  ".join(mismatches[:20])
        )
    print(f"[OK] MANIFEST.sha256 verified ({checked} files, 0 mismatches)")
    return checked, 0


def check_environment() -> None:
    """Validate Python version, required libraries, git, and manifest integrity."""
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 11):
        print("[WARN] TITAN was pinned and tested on Python 3.11+.")
    missing = [mod for mod in REQUIRED_MODULES if importlib.util.find_spec(mod) is None]
    if missing:
        raise RuntimeError(
            f"Missing Python dependencies: {', '.join(missing)}. "
            "Install with: pip install -r requirements.txt"
        )
    for mod in REQUIRED_MODULES:
        pkg = __import__(mod)
        ver = getattr(pkg, "__version__", "unknown")
        print(f"  - {mod}: {ver}")
    git_bin = shutil.which("git")
    print(f"  - git: {git_bin or 'NOT FOUND (required only for --fetch-corpus / --full)'}")
    verify_manifest()


def validate_summary_parity(tol: float = 1e-5) -> None:
    """Assert key headline MRRs in tmlr_summary.json match reference benchmark values."""
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if summary.get("n_repositories") != 12:
        raise RuntimeError(f"Expected 12 repositories, got {summary.get('n_repositories')}")
    if summary.get("determinism_status") != "PASS":
        raise RuntimeError(f"Determinism check did not pass: {summary.get('determinism_status')}")
    print("Headline MRR verification (Protocol A, 12 repositories):")
    for (section, model), expected in EXPECTED_HEADLINE_MRR.items():
        actual = float(summary[section][model]["mrr"])
        diff = abs(actual - expected)
        status = "OK" if diff <= tol else "FAIL"
        print(f"  [{status}] {section}.{model}: actual={actual:.6f} expected={expected:.6f}")
        if diff > tol:
            raise RuntimeError(
                f"Metric mismatch for {section}.{model}: {actual:.6f} != {expected:.6f}"
            )


def run_tests() -> None:
    """Run unit and temporal-isolation tests (handling offline missing-corpus case cleanly)."""
    has_requests = (ROOT / "bench" / "corpus" / "requests" / ".git").exists()
    # Isolate pytest from unrelated broken external pytest11 entrypoints in host envs.
    pytest_env = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    if has_requests:
        _run_py(["-m", "pytest", "tests/test_tmlr_research.py", "-v"], env_extra=pytest_env)
    else:
        print(
            "[INFO] bench/corpus/requests not present yet; running the 3 corpus-independent "
            "unit tests. Run `python fetch_corpus.py --repos requests` for all 5 tests."
        )
        _run_py(
            [
                "-m",
                "pytest",
                "tests/test_tmlr_research.py",
                "-v",
                "-k",
                "not test_temporal_isolation_all_protocols and not test_prequential_features_and_ml_suite_no_leakage",
            ],
            env_extra=pytest_env,
        )


def find_tex_engine() -> tuple[str, str] | None:
    """Locate tectonic or pdflatex on PATH or default Windows per-user install."""
    tectonic = shutil.which("tectonic")
    if not tectonic and os.name == "nt":
        candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "tectonic" / "tectonic.exe"
        if candidate.exists():
            tectonic = str(candidate)
    if tectonic:
        return ("tectonic", tectonic)
    pdflatex = shutil.which("pdflatex")
    if pdflatex:
        return ("pdflatex", pdflatex)
    return None


def build_pdfs() -> None:
    """Compile TMLR and arXiv PDFs if a TeX engine is installed."""
    engine_info = find_tex_engine()
    if engine_info is None:
        raise RuntimeError("No TeX engine found (tectonic or pdflatex required for --build-pdfs).")
    kind, exe = engine_info
    targets = [
        (ROOT / "TITAN_TMLR", "main.tex"),
        (ROOT / "TITAN_TMLR", "main_preprint.tex"),
        (ROOT / "TITAN_ARXIV", "main.tex"),
    ]
    for workdir, tex_file in targets:
        print(f"[TEX:{kind}] Compiling {workdir.name}/{tex_file}")
        if kind == "tectonic":
            subprocess.run([exe, tex_file], cwd=str(workdir), check=True)
        else:
            stem = Path(tex_file).stem
            subprocess.run([exe, "-interaction=nonstopmode", tex_file], cwd=str(workdir), check=True)
            bibtex = shutil.which("bibtex")
            if bibtex:
                subprocess.run([bibtex, stem], cwd=str(workdir), check=True)
            subprocess.run([exe, "-interaction=nonstopmode", tex_file], cwd=str(workdir), check=True)
            subprocess.run([exe, "-interaction=nonstopmode", tex_file], cwd=str(workdir), check=True)
    print("[OK] Compiled TMLR and arXiv PDFs.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-env", action="store_true", help="Verify deps and SHA-256 manifest")
    parser.add_argument("--quick", action="store_true", help="Run tests, regenerate artifacts, verify manuscript")
    parser.add_argument("--fetch-corpus", action="store_true", help="Clone pinned repositories")
    parser.add_argument("--repos", nargs="+", default=None, help="Optional repo subset for --fetch-corpus")
    parser.add_argument("--full", action="store_true", help="Run full 12-repo audit, campaign, and verification")
    parser.add_argument("--build-pdfs", action="store_true", help="Compile LaTeX PDFs")
    args = parser.parse_args()

    if not any([args.check_env, args.quick, args.fetch_corpus, args.full, args.build_pdfs]):
        args.check_env = True
        args.quick = True

    if args.check_env:
        check_environment()

    if args.fetch_corpus:
        cmd = ["fetch_corpus.py"]
        if args.repos:
            cmd.extend(["--repos", *args.repos])
        _run_py(cmd)

    if args.full:
        missing_repos = [
            name
            for name in json.loads((ROOT / "corpus_sources.json").read_text(encoding="utf-8"))
            if not (ROOT / "bench" / "corpus" / name / ".git").exists()
        ]
        if missing_repos:
            raise RuntimeError(
                f"Missing repositories for --full: {', '.join(missing_repos)}. "
                "Run: python reproduce_all.py --fetch-corpus"
            )
        _run_py(["-m", "research.tmlr.audit_corpus"])
        _run_py(["-m", "research.tmlr.run_tmlr_campaign"])
        _run_py(["-m", "research.tmlr.generate_tmlr_artifacts"])
        _run_py(["-m", "research.tmlr.verify_tmlr_manuscript"])
        validate_summary_parity()
    elif args.quick:
        if not args.check_env:
            verify_manifest()
        run_tests()
        _run_py(["-m", "research.tmlr.generate_tmlr_artifacts"])
        _run_py(["-m", "research.tmlr.verify_tmlr_manuscript"])
        validate_summary_parity()

    if args.build_pdfs:
        build_pdfs()

    print("[DONE] Reproducibility verification completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Phase 1: Corpus Audit across bench/corpus/ and LOCKED_REPOS across Protocols A-E."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.baselines.static_dependency import get_files_at_commit, run_git
from research.run_independent_recovery import LOCKED_PROTOCOLS, LOCKED_REPOS, parse_commits
from research.temporal_protocol import PROTOCOL_FUNCS

CORPUS_DIR = ROOT / "bench" / "corpus"
OUT_DIR = ROOT / "research" / "results" / "tmlr_v1"


def audit_corpus() -> dict:
    """Inspect every directory in bench/corpus/ and count qualifying commits/queries across Protocols A-E."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_dirs = sorted(p.name for p in CORPUS_DIR.iterdir() if p.is_dir())
    report: dict = {
        "corpus_directories": all_dirs,
        "locked_repos": list(LOCKED_REPOS),
        "repositories": {},
    }

    for rname in all_dirs:
        rpath = CORPUS_DIR / rname
        has_git = (rpath / ".git").exists()
        if not has_git:
            report["repositories"][rname] = {
                "in_locked_repos": rname in LOCKED_REPOS,
                "has_git": False,
                "status": "EXCLUDED_NO_GIT_REPO",
            }
            continue

        head_sha = run_git(rpath, "rev-parse", "HEAD")
        commits = parse_commits(rpath)
        proto_summary = {}

        for proto in LOCKED_PROTOCOLS:
            splits = PROTOCOL_FUNCS[proto](commits)
            split_rows = []
            total_qual_commits = 0
            total_queries = 0
            for sp in splits:
                cutoff_sha = sp.train_commits[-1]["sha"]
                known = get_files_at_commit(rpath, cutoff_sha)
                qual_commits = 0
                queries = 0
                for c in sp.test_commits:
                    files = [f for f in c["files"] if f in known]
                    if 2 <= len(files) <= 25:
                        qual_commits += 1
                        queries += len(files)
                total_qual_commits += qual_commits
                total_queries += queries
                split_rows.append(
                    {
                        "split_index": sp.split_index,
                        "cutoff_sha": cutoff_sha,
                        "n_train_commits": len(sp.train_commits),
                        "n_test_commits": len(sp.test_commits),
                        "n_known_files_at_cutoff": len(known),
                        "n_qualifying_test_commits": qual_commits,
                        "n_query_instances": queries,
                    }
                )
            proto_summary[proto] = {
                "n_splits": len(splits),
                "total_qualifying_test_commits": total_qual_commits,
                "total_query_instances": total_queries,
                "splits": split_rows,
            }

        report["repositories"][rname] = {
            "in_locked_repos": rname in LOCKED_REPOS,
            "has_git": True,
            "head_sha": head_sha,
            "total_parsed_commits": len(commits),
            "status": "ACTIVE" if rname in LOCKED_REPOS else "NON_LOCKED",
            "protocols": proto_summary,
        }

    out_path = OUT_DIR / "corpus_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = audit_corpus()
    print("Protocol A Qualifying Queries by Locked Repo:")
    total_a = 0
    for r in LOCKED_REPOS:
        info = res["repositories"].get(r, {})
        pa = info.get("protocols", {}).get("A", {})
        q = pa.get("total_query_instances", 0)
        tc = pa.get("total_qualifying_test_commits", 0)
        total_a += q
        print(f"  {r:12s}: commits={info.get('total_parsed_commits', 0):4d}, test_commits={tc:3d}, queries={q:4d}")
    print(f"Total Protocol A queries (12 repos): {total_a}")

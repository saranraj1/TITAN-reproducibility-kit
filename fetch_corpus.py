"""Clone the 12 pinned open-source repositories into bench/corpus/<repo>.

Usage:
    python fetch_corpus.py                  # fetch all 12 repositories
    python fetch_corpus.py --repos requests # fetch a single repository for fast unit tests
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "bench" / "corpus"
SOURCES_PATH = ROOT / "corpus_sources.json"


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def _head_sha(repo_dir: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def main() -> int:
    sources: dict[str, dict[str, object]] = json.loads(
        SOURCES_PATH.read_text(encoding="utf-8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repos",
        nargs="+",
        choices=sorted(sources.keys()),
        default=sorted(sources.keys()),
        help="Subset of repositories to fetch (defaults to all 12).",
    )
    args = parser.parse_args()

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.repos:
        meta = sources[name]
        url = str(meta["url"])
        sha = str(meta["head_sha"])
        depth = int(meta["commits"])
        dest = CORPUS_DIR / name

        if dest.exists() and (dest / ".git").exists():
            current_sha = _head_sha(dest)
            if current_sha == sha:
                print(f"[SKIP] {name} already at pinned {sha[:12]}")
                continue
            print(f"[UPDATE] {name}: fetching pinned {sha[:12]}")
            _run(["git", "-C", str(dest), "fetch", f"--depth={depth}", "origin", sha])
            _run(["git", "-C", str(dest), "checkout", "--detach", sha])
        else:
            print(f"[CLONE] {name} ({url}) @ {sha[:12]} (depth={depth})")
            dest.mkdir(parents=True, exist_ok=True)
            _run(["git", "-C", str(dest), "init"])
            _run(["git", "-C", str(dest), "remote", "add", "origin", url])
            _run(["git", "-C", str(dest), "fetch", f"--depth={depth}", "origin", sha])
            _run(["git", "-C", str(dest), "checkout", "--detach", sha])

        verified = _head_sha(dest)
        if verified != sha:
            raise RuntimeError(
                f"{name} checked out {verified}, expected pinned {sha}"
            )
        print(f"[OK] {name} verified at {verified[:12]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

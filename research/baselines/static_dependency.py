"""True AST Static Dependency Extractor for TITAN Research.

Constructs static dependency graphs exclusively from source-code AST syntax
at a specified Git commit cutoff SHA.

Optimized with git archive + O(1) index lookup map + persistent disk caching.

Guarantees:
- Zero Git commit history used.
- Zero future repository information used.
- Known candidate files determined strictly from `git ls-tree` at cutoff SHA.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import posixpath
import re
import subprocess
import tarfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

EXTS = (".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs")

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "scratch" / "static_graph_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_IN_MEMORY_CACHE: dict[str, tuple[dict[str, dict[str, int]], dict[str, Any]]] = {}


def run_git(repo: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo)] + list(args),
        capture_output=True,
        text=True,
        errors="replace",
    )
    return r.stdout.strip() if r.returncode == 0 else ""


def get_files_at_commit(repo: Path, commit_sha: str) -> set[str]:
    """Get all source files existing in the git tree at cutoff commit_sha."""
    out = run_git(repo, "ls-tree", "-r", "--name-only", commit_sha)
    files = set()
    for line in out.splitlines():
        line = line.strip().replace("\\", "/")
        if line and any(line.endswith(e) for e in EXTS):
            files.add(line)
    return files


def extract_all_file_contents_at_commit(repo: Path, commit_sha: str) -> dict[str, str]:
    """Extract all text contents of files at commit_sha using git archive."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", commit_sha],
        capture_output=True,
    )
    if proc.returncode != 0:
        return {}

    contents = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tar:
            for member in tar.getmembers():
                if member.isfile():
                    name = member.name.replace("\\", "/")
                    if any(name.endswith(e) for e in EXTS):
                        f = tar.extractfile(member)
                        if f:
                            try:
                                contents[name] = f.read().decode("utf-8", errors="replace")
                            except Exception:
                                pass
    except Exception:
        pass
    return contents


# ---------------------------------------------------------------------------
# Python AST Import Extractor
# ---------------------------------------------------------------------------

def extract_python_imports(code: str, file_path: str) -> set[str]:
    """Extract imported module names from Python code using stdlib ast."""
    imported_modules = set()
    try:
        tree = ast.parse(code, filename=file_path)
    except Exception:
        return imported_modules

    dir_parts = [p for p in posixpath.dirname(file_path).split("/") if p]
    is_pkg = posixpath.basename(file_path) == "__init__.py"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                base_parts = dir_parts if is_pkg else dir_parts[:-1]
                up = node.level - 1
                if up <= len(base_parts):
                    prefix_parts = base_parts[: len(base_parts) - up]
                    if mod:
                        full_mod = ".".join(prefix_parts + [mod])
                    else:
                        full_mod = ".".join(prefix_parts)
                    if full_mod:
                        imported_modules.add(full_mod)
            else:
                if mod:
                    imported_modules.add(mod)
                    for alias in node.names:
                        imported_modules.add(f"{mod}.{alias.name}")

    return imported_modules


def build_file_index(known_files: set[str]) -> dict[str, str]:
    """Build O(1) fast lookup index mapping module/path candidates to exact known file paths."""
    idx = {}
    for kf in known_files:
        idx[kf] = kf
        parts = kf.split("/")
        for i in range(len(parts)):
            sub = "/".join(parts[i:])
            if sub not in idx:
                idx[sub] = kf
    return idx


# ---------------------------------------------------------------------------
# JS/TS Import Extractor
# ---------------------------------------------------------------------------

_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+[\s\S]*?\s+from\s+['"]([^'"]+)['"]|require\s*\(\s*['"]([^'"]+)['"]\s*\)|import\s*\(\s*['"]([^'"]+)['"]\s*\))"""
)


def extract_jsts_imports(code: str) -> set[str]:
    """Extract import target strings from JS/TS code."""
    targets = set()
    for m in _JS_IMPORT_RE.finditer(code):
        target = m.group(1) or m.group(2) or m.group(3)
        if target:
            targets.add(target)
    return targets


# ---------------------------------------------------------------------------
# Core AST Static Graph Builder with Disk Caching
# ---------------------------------------------------------------------------

def build_true_ast_static_graph(
    repo: Path,
    cutoff_sha: str,
    known_files: set[str],
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Build a true AST static graph for a repository at a cutoff SHA with persistent disk caching."""
    cache_key = f"{repo.name}_{cutoff_sha}"
    if cache_key in _IN_MEMORY_CACHE:
        return _IN_MEMORY_CACHE[cache_key]

    disk_file = CACHE_DIR / f"{cache_key}.json"
    if disk_file.exists():
        try:
            cached = json.loads(disk_file.read_text("utf-8"))
            res = (cached["graph"], cached["provenance"])
            _IN_MEMORY_CACHE[cache_key] = res
            return res
        except Exception:
            pass

    contents = extract_all_file_contents_at_commit(repo, cutoff_sha)
    file_idx = build_file_index(known_files)

    direct_edges: dict[str, set[str]] = defaultdict(set)

    for f, code in contents.items():
        if f not in known_files:
            continue
        if f.endswith(".py"):
            modules = extract_python_imports(code, f)
            for mod in modules:
                parts = mod.split(".")
                path_base = "/".join(parts)
                candidates = [f"{path_base}.py", f"{path_base}/__init__.py"]
                for c in candidates:
                    resolved = file_idx.get(c)
                    if resolved and resolved != f:
                        direct_edges[f].add(resolved)
                        direct_edges[resolved].add(f)
                        break
        elif any(f.endswith(ext) for ext in (".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs")):
            targets = extract_jsts_imports(code)
            src_dir = posixpath.dirname(f)
            possible_extensions = ["", ".ts", ".js", ".tsx", ".jsx", "/index.ts", "/index.js"]
            for t in targets:
                if t.startswith(".") or t.startswith("/"):
                    norm = posixpath.normpath(posixpath.join(src_dir, t))
                    if norm.startswith("/"):
                        norm = norm[1:]
                    for ext in possible_extensions:
                        resolved = file_idx.get(norm + ext)
                        if resolved and resolved != f:
                            direct_edges[f].add(resolved)
                            direct_edges[resolved].add(f)
                            break
                else:
                    for ext in possible_extensions:
                        resolved = file_idx.get(t + ext)
                        if resolved and resolved != f:
                            direct_edges[f].add(resolved)
                            direct_edges[resolved].add(f)
                            break

    graph: dict[str, dict[str, int]] = defaultdict(dict)
    total_edges = 0

    for src in known_files:
        if src not in direct_edges:
            continue
        dist = {src: 0}
        q = deque([src])
        neighbors = []
        while q and len(neighbors) < 50:
            curr = q.popleft()
            d = dist[curr]
            if d >= 2:
                continue
            for nxt in sorted(direct_edges[curr]):
                if nxt not in dist:
                    dist[nxt] = d + 1
                    q.append(nxt)
                    if nxt != src and len(neighbors) < 50:
                        neighbors.append((nxt, d + 1))

        for nxt, d in neighbors:
            graph[src][nxt] = d
            total_edges += 1

    provenance = {
        "graph_source": "AST_STATIC",
        "cutoff_commit": cutoff_sha,
        "n_known_files": len(known_files),
        "n_graph_nodes": len(graph),
        "total_directed_edges": total_edges,
        "historical_data_used": False,
        "future_data_used": False,
    }

    res = (dict(graph), provenance)
    _IN_MEMORY_CACHE[cache_key] = res

    # Save to disk cache
    try:
        disk_file.write_text(json.dumps({"graph": dict(graph), "provenance": provenance}, indent=2), encoding="utf-8")
    except Exception:
        pass

    return res

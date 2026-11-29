#!/usr/bin/env python3
"""Scan a research code repository under raw/code/ to produce a structured overview."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "checkpoints",
    "weights",
    "wandb",
    "runs",
    "logs",
    "data",
    "datasets",
    "dist",
    "build",
}

MANIFEST_NAMES = {
    "README.md",
    "README.rst",
    "README.txt",
    "pyproject.toml",
    "setup.py",
    "requirements.txt",
    "environment.yml",
    "package.json",
    "Makefile",
    "Dockerfile",
}

KEY_FILE_KEYWORDS = (
    "train",
    "eval",
    "test",
    "main",
    "run",
    "model",
    "net",
    "loss",
    "data",
    "dataset",
    "loader",
    "config",
    "metric",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan a code repository to map its structure, dependencies, and likely model/training files."
    )
    parser.add_argument("repo_path", help="Path to the repository directory (usually under raw/code/).")
    parser.add_argument("--max-depth", type=int, default=4, help="Max directory depth to list (default: 4).")
    parser.add_argument("--max-files", type=int, default=200, help="Max file paths to display (default: 200).")
    args = parser.parse_args()

    root = Path(args.repo_path)
    if not root.is_dir():
        print(f"ERROR: Directory not found: {root}", file=sys.stderr)
        return 1

    ext_counts: Counter[str] = Counter()
    manifests: list[Path] = []
    key_files: list[Path] = []
    tree_entries: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.startswith("."))
        rel_dir = Path(dirpath).relative_to(root)
        depth = 0 if str(rel_dir) == "." else len(rel_dir.parts)

        if depth > args.max_depth:
            dirnames[:] = []
            continue

        if str(rel_dir) != ".":
            tree_entries.append(f"{'  ' * (depth - 1)}{rel_dir.name}/")

        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel_file = fpath.relative_to(root)
            ext = fpath.suffix.lower() or "<no-ext>"
            ext_counts[ext] += 1

            if fname in MANIFEST_NAMES or fname.lower().startswith("readme"):
                manifests.append(rel_file)

            low = str(rel_file).lower()
            if fpath.suffix.lower() in {".py", ".yaml", ".yml", ".json", ".sh", ".toml"} and any(
                kw in low for kw in KEY_FILE_KEYWORDS
            ):
                key_files.append(rel_file)

            if len(tree_entries) < args.max_files:
                tree_entries.append(f"{'  ' * depth}{fname}")

    print(f"=== REPO SCAN: {root} ===")
    print("\n--- File Extensions ---")
    for ext, cnt in ext_counts.most_common(12):
        print(f"  {ext}: {cnt}")

    print("\n--- Manifests & Docs ---")
    for p in manifests[:20]:
        print(f"  - {p}")

    print("\n--- Likely Core Entry / Model / Config Files ---")
    for p in key_files[:40]:
        print(f"  - {p}")

    print(f"\n--- Directory Tree (max_depth={args.max_depth}, cap={args.max_files}) ---")
    for line in tree_entries:
        print(line)

    readme = next((root / m for m in manifests if m.name.lower().startswith("readme")), None)
    if readme and readme.is_file():
        print(f"\n--- README Excerpt ({readme.relative_to(root)}) ---")
        try:
            content = readme.read_text(encoding="utf-8", errors="replace")
            lines = content.splitlines()[:80]
            print("\n".join(lines))
            if len(content.splitlines()) > 80:
                print("\n[README truncated at 80 lines]")
        except OSError as exc:
            print(f"[Could not read README: {exc}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

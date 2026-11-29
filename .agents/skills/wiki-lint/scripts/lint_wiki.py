#!/usr/bin/env python3
"""Deterministic health check (lint) for the Thesis LLM Wiki workspace."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

META_WIKI_FILES = {"schema.md", "index.md", "log.md"}
REQUIRED_FM_FIELDS = ("title", "type", "status", "updated")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
BIB_KEY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
TEX_CITE_RE = re.compile(r"\\cite[a-zA-Z]*\{([^}]+)\}")


def parse_frontmatter(text: str) -> tuple[dict[str, object], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    raw_yaml = text[4:end]
    body = text[end + 5 :]
    data: dict[str, object] = {}
    current_list_key: str | None = None
    for line in raw_yaml.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key:
            lst = data.setdefault(current_list_key, [])
            if isinstance(lst, list):
                lst.append(stripped[2:].strip().strip('"').strip("'"))
            continue
        current_list_key = None
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if not v:
                data[k] = []
                current_list_key = k
            else:
                data[k] = v.strip('"').strip("'")
    return data, body


def strip_code_fences(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def extract_relative_md_links(md_path: Path, text: str) -> list[tuple[str, Path]]:
    cleaned = strip_code_fences(text)
    results: list[tuple[str, Path]] = []
    for match in MD_LINK_RE.finditer(cleaned):
        raw_target = match.group(1).strip()
        if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_no_anchor = raw_target.split("#", 1)[0].strip()
        if not target_no_anchor:
            continue
        resolved = (md_path.parent / target_no_anchor).resolve()
        results.append((raw_target, resolved))
    return results


def collect_raw_units(root: Path) -> set[str]:
    raw_dir = root / "raw"
    if not raw_dir.is_dir():
        return set()
    units: set[str] = set()
    for sub in sorted(raw_dir.iterdir()):
        if not sub.is_dir():
            continue
        if sub.name == "code":
            for item in sorted(sub.iterdir()):
                if item.name.startswith("."):
                    continue
                units.add(item.relative_to(root).as_posix())
        else:
            for f in sorted(sub.rglob("*")):
                if f.is_file() and f.name != ".gitkeep" and not f.name.startswith("."):
                    units.add(f.relative_to(root).as_posix())
    return units


def collect_bib_keys(bib_path: Path) -> set[str]:
    if not bib_path.is_file():
        return set()
    text = bib_path.read_text(encoding="utf-8", errors="replace")
    return set(BIB_KEY_RE.findall(text))


def main() -> int:
    parser = argparse.ArgumentParser(description="Lint Thesis LLM Wiki structure and references.")
    parser.add_argument("--root", default=".", help="Workspace root directory (default: current dir).")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    wiki_dir = root / "wiki"
    thesis_dir = root / "thesis"

    if not wiki_dir.is_dir():
        print(f"ERROR: wiki/ directory not found under {root}", file=sys.stderr)
        return 1

    content_pages = sorted(
        p
        for p in wiki_dir.rglob("*.md")
        if p.parent != wiki_dir or p.name not in META_WIKI_FILES
    )
    content_page_set = {p.resolve() for p in content_pages}

    frontmatter_errors: list[str] = []
    broken_links: list[str] = []
    missing_sources: list[str] = []
    referenced_sources: set[str] = set()
    inbound_from_content: dict[Path, int] = {p.resolve(): 0 for p in content_pages}
    referenced_citekeys: set[str] = set()

    for page in content_pages:
        rel_page = page.relative_to(root).as_posix()
        text = page.read_text(encoding="utf-8", errors="replace")
        fm, _ = parse_frontmatter(text)

        missing_fields = [f for f in REQUIRED_FM_FIELDS if not fm.get(f)]
        if missing_fields:
            frontmatter_errors.append(f"{rel_page}: missing {', '.join(missing_fields)}")

        citekey = fm.get("citekey")
        if isinstance(citekey, str) and citekey:
            referenced_citekeys.add(citekey)

        sources = fm.get("source")
        source_list = sources if isinstance(sources, list) else ([sources] if isinstance(sources, str) else [])
        for src in source_list:
            src_norm = src.rstrip("/")
            referenced_sources.add(src_norm)
            if src_norm.startswith("raw/") and not (root / src_norm).exists():
                missing_sources.append(f"{rel_page}: missing raw source '{src_norm}'")

        for raw_target, resolved in extract_relative_md_links(page, text):
            if not resolved.exists():
                broken_links.append(f"{rel_page} -> {raw_target}")
            elif resolved in content_page_set and resolved != page.resolve():
                inbound_from_content[resolved] += 1

    # Check index.md sync
    index_path = wiki_dir / "index.md"
    indexed_pages: set[Path] = set()
    if index_path.is_file():
        index_text = index_path.read_text(encoding="utf-8", errors="replace")
        for raw_target, resolved in extract_relative_md_links(index_path, index_text):
            if not resolved.exists():
                broken_links.append(f"wiki/index.md -> {raw_target}")
            elif resolved in content_page_set:
                indexed_pages.add(resolved)
    else:
        frontmatter_errors.append("wiki/index.md is missing!")

    unindexed_pages = [
        p.relative_to(root).as_posix() for p in content_pages if p.resolve() not in indexed_pages
    ]
    orphan_pages = [
        p.relative_to(root).as_posix()
        for p in content_pages
        if inbound_from_content.get(p.resolve(), 0) == 0
    ]

    # Check thesis/ links and citations
    if thesis_dir.is_dir():
        for tpage in sorted(thesis_dir.rglob("*.md")):
            rel_t = tpage.relative_to(root).as_posix()
            ttext = tpage.read_text(encoding="utf-8", errors="replace")
            for raw_target, resolved in extract_relative_md_links(tpage, ttext):
                if not resolved.exists():
                    broken_links.append(f"{rel_t} -> {raw_target}")
            for group in TEX_CITE_RE.findall(ttext):
                for key in group.split(","):
                    if key.strip():
                        referenced_citekeys.add(key.strip())

    raw_units = collect_raw_units(root)
    uningested_raw = sorted(
        u
        for u in raw_units
        if u not in referenced_sources
        and not any(ref == u or u.startswith(ref + "/") for ref in referenced_sources)
    )

    bib_keys = collect_bib_keys(thesis_dir / "references.bib")
    missing_bib = sorted(k for k in referenced_citekeys if k not in bib_keys)

    print("=== Thesis LLM Wiki Lint Report ===")
    print(f"Wiki content pages scanned : {len(content_pages)}")
    print(f"Raw units discovered       : {len(raw_units)}")
    print(f"BibTeX entries found       : {len(bib_keys)}")

    sections = [
        ("Uningested raw/ items", uningested_raw),
        ("Pages missing from wiki/index.md", unindexed_pages),
        ("Orphan pages (0 inbound links from other content pages)", orphan_pages),
        ("Broken relative links", broken_links),
        ("Missing raw/ sources in frontmatter", missing_sources),
        ("Frontmatter schema issues", frontmatter_errors),
        ("Citekeys missing from thesis/references.bib", missing_bib),
    ]

    issue_count = 0
    for title, items in sections:
        print(f"\n## {title} ({len(items)})")
        if not items:
            print("  [OK] None")
        else:
            issue_count += len(items)
            for item in items:
                print(f"  - {item}")

    print(f"\nTotal deterministic issues: {issue_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Extract PDF metadata and page-ranged text cleanly using poppler (pdftotext/pdfinfo)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def parse_page_range(spec: str | None) -> tuple[int | None, int | None]:
    if not spec:
        return None, None
    if "-" in spec:
        start_s, end_s = spec.split("-", 1)
        start = int(start_s) if start_s.strip() else None
        end = int(end_s) if end_s.strip() else None
        return start, end
    page = int(spec)
    return page, page


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect PDF metadata and extract bounded text for LLM Wiki ingestion."
    )
    parser.add_argument("pdf_path", help="Path to the PDF file (usually under raw/).")
    parser.add_argument(
        "--pages",
        help="Optional 1-based page range, e.g. '1-6' or '5'. Omit to extract all pages up to --max-chars.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=30000,
        help="Maximum characters to print to stdout (default: 30000).",
    )
    parser.add_argument(
        "--info-only",
        action="store_true",
        help="Only print pdfinfo metadata without extracting body text.",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    if not pdf_path.is_file():
        print(f"ERROR: File not found: {pdf_path}", file=sys.stderr)
        return 1

    if shutil.which("pdftotext") is None:
        print("ERROR: 'pdftotext' is not installed or not in PATH.", file=sys.stderr)
        return 1

    print(f"=== PDF FILE: {pdf_path} ===")
    if shutil.which("pdfinfo"):
        rc, out, err = run_cmd(["pdfinfo", str(pdf_path)])
        if rc == 0 and out.strip():
            print("--- Metadata (pdfinfo) ---")
            print(out.strip())
        elif err.strip():
            print(f"[pdfinfo warning] {err.strip()}", file=sys.stderr)

    if args.info_only:
        return 0

    start_page, end_page = parse_page_range(args.pages)
    cmd = ["pdftotext", "-layout"]
    if start_page is not None:
        cmd.extend(["-f", str(start_page)])
    if end_page is not None:
        cmd.extend(["-l", str(end_page)])
    cmd.extend([str(pdf_path), "-"])

    rc, text, err = run_cmd(cmd)
    if rc != 0:
        print(f"ERROR running pdftotext: {err.strip()}", file=sys.stderr)
        return rc

    print("\n--- Extracted Text ---")
    if len(text) > args.max_chars:
        print(text[: args.max_chars])
        print(
            f"\n[TRUNCATED: showed {args.max_chars} of {len(text)} chars. "
            "Re-run with --pages <start-end> to inspect remaining sections.]"
        )
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Deterministic Static Quality Control Gate for Jumpvex modified files.

Run from the Jumpvex repository root before committing or bundling:
    python3 qc_static_gate.py [--all-main] [--forbid-prefix training/]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

DUPLICATE_ANNOTATION_RE = re.compile(
    r"@(Synchronized|Volatile|JvmStatic|Composable|Override)\s+@\1\b"
)
LEGACY_HARDCODE_RE = re.compile(
    r"\b(?:RECORD_BYTES\s*=\s*(?:88|104)\b|FloatArray\(\s*20\s*\))"
)
DEBUG_LEFTOVER_RE = re.compile(
    r"\b(?:println\s*\(|TODO\s*\()"
)


def get_changed_files(include_all_main: bool) -> list[str]:
    if include_all_main:
        out = subprocess.check_output(
            ["git", "ls-files", "app/src/main/", "app/src/test/"],
            text=True,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    out = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    )
    files: list[str] = []
    for line in out.splitlines():
        if len(line) < 4:
            continue
        status = line[:2]
        if "D" in status:
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1].strip()
        files.append(path)
    return files


def check_balanced_delimiters(text: str) -> tuple[int, int]:
    """Return (brace_balance, paren_balance) ignoring strings and comments."""
    brace = 0
    paren = 0
    in_str = False
    in_char = False
    in_block = False

    for line in text.splitlines():
        j = 0
        n = len(line)
        while j < n:
            c = line[j]
            nxt = line[j + 1] if j + 1 < n else ""
            if in_block:
                if c == "*" and nxt == "/":
                    in_block = False
                    j += 2
                    continue
                j += 1
                continue
            if not in_str and not in_char:
                if c == "/" and nxt == "/":
                    break
                if c == "/" and nxt == "*":
                    in_block = True
                    j += 2
                    continue
                if c == '"':
                    in_str = True
                    j += 1
                    continue
                if c == "'":
                    in_char = True
                    j += 1
                    continue
                if c == "{":
                    brace += 1
                elif c == "}":
                    brace -= 1
                elif c == "(":
                    paren += 1
                elif c == ")":
                    paren -= 1
            elif in_str:
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == '"':
                    in_str = False
            elif in_char:
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == "'":
                    in_char = False
            j += 1
    return brace, paren


def check_added_diff_lines(rel_path: str) -> list[str]:
    issues: list[str] = []
    diff = subprocess.check_output(
        ["git", "diff", "-U0", "--", rel_path],
        text=True,
        errors="ignore",
    )
    for line in diff.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        content = line[1:]
        if LEGACY_HARDCODE_RE.search(content):
            issues.append(f"Legacy 20-ch hardcode added in {rel_path}: {content.strip()[:90]}")
        if DEBUG_LEFTOVER_RE.search(content) and "/test/" not in rel_path:
            issues.append(f"Debug leftover added in {rel_path}: {content.strip()[:90]}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Jumpvex Static Quality Control Gate")
    parser.add_argument(
        "--all-main",
        action="store_true",
        help="Scan all tracked files under app/src/main and app/src/test",
    )
    parser.add_argument(
        "--forbid-prefix",
        action="append",
        default=[],
        help="Fail if any modified file starts with this path prefix (repeatable)",
    )
    args = parser.parse_args()

    files = get_changed_files(args.all_main)
    code_files = [f for f in files if f.endswith((".kt", ".java", ".rs"))]
    errors: list[str] = []

    if not args.all_main and args.forbid_prefix:
        for rel in files:
            for prefix in args.forbid_prefix:
                if rel.startswith(prefix):
                    errors.append(f"Forbidden scope modification ({prefix}): {rel}")

    for rel in code_files:
        p = Path(rel)
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")

        if DUPLICATE_ANNOTATION_RE.search(text):
            errors.append(f"Duplicate non-repeatable annotation in {rel}")

        if rel.endswith((".kt", ".java")):
            brace, paren = check_balanced_delimiters(text)
            if brace != 0 or paren != 0:
                errors.append(f"Unbalanced delimiters in {rel}: brace={brace}, paren={paren}")

        if "/main/" in rel:
            for lineno, line in enumerate(text.splitlines(), 1):
                if any(ord(ch) > 0x2FFF for ch in line):
                    errors.append(f"Non-ASCII emoji/high-unicode in {rel}:{lineno}")
                    break

        if not args.all_main:
            errors.extend(check_added_diff_lines(rel))

    if errors:
        print(f"QC STATIC GATE FAILED ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"QC STATIC GATE PASS ({len(code_files)} code files verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

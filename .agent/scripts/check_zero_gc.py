#!/usr/bin/env python3
"""
Jumpvex v3.0 — Scope-Aware Zero-GC Hot-Path Linter.

Inspects `git diff -U0 -- app/src/main/` on hot-path files (`Camera`, `OpticalRopeTracker`,
`StftAudio`, `KinematicSignalExtractor`, `LiveCausal`) or any file containing `// @HotPath`.
Tracks `{` / `}` brace depth line-by-line so class-level property declarations and `init {`
/ `constructor` blocks are safely ignored, while strictly flagging forbidden allocations
inside per-frame/audio functions (`analyze`, `process*`, `extract*`, `onAudio*`, `infer*`,
`update*`, `compute*`) or any function preceded by `// @HotPath`.
"""

import re
import subprocess
import sys
from pathlib import Path

HOT_FILE_KEYWORDS = (
    "Camera",
    "OpticalRopeTracker",
    "StftAudio",
    "KinematicSignalExtractor",
    "LiveCausal",
)

HOT_FUNC_RE = re.compile(
    r"\bfun\s+(?:<[^>]+>\s+)?(analyze\w*|process\w*|extract\w*|onAudio\w*|infer\w*|update\w*|compute\w*)\s*\("
)
ANY_FUNC_RE = re.compile(r"\bfun\s+(?:<[^>]+>\s+)?([A-Za-z_]\w*)\s*\(")
INIT_OR_CTOR_RE = re.compile(r"\b(init\s*\{|constructor\s*\()")

FORBIDDEN_RE = re.compile(
    r"\b(ArrayList|HashMap|HashSet|mutableListOf|mutableMapOf|listOf|mapOf|setOf|String\.format|Regex|Pair|Triple)\s*\("
)

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def get_changed_lines() -> dict[str, set[int]]:
    """Return {filepath: set(1-based added line numbers)} from git diff."""
    cmd = ["git", "diff", "-U0", "--", "app/src/main/"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    changed: dict[str, set[int]] = {}
    cur_file = None
    cur_line = 0
    for line in proc.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
            changed.setdefault(cur_file, set())
        elif line.startswith("@@ ") and cur_file:
            m = HUNK_RE.match(line)
            if m:
                cur_line = int(m.group(1))
        elif line.startswith("+") and not line.startswith("+++") and cur_file:
            changed[cur_file].add(cur_line)
            cur_line += 1
    return changed


def strip_comments_and_strings(line: str) -> str:
    """Strip // line comments and simple string literals for safe brace/token scanning."""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    idx = line.find("//")
    if idx != -1:
        line = line[:idx]
    return line


def lint_file(path: Path, target_lines: set[int]) -> list[str]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    is_hot_file = any(k in path.name for k in HOT_FILE_KEYWORDS) or ("// @HotPath" in text)
    if not is_hot_file:
        return []

    violations: list[str] = []
    brace_depth = 0
    in_hot_func = False
    hot_func_start_depth = -1
    in_ignored_block = False
    ignored_start_depth = -1
    pending_hot_annotation = False

    lines = text.splitlines()
    for lineno, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if "// @HotPath" in raw_line:
            pending_hot_annotation = True

        code = strip_comments_and_strings(raw_line)
        open_braces = code.count("{")
        close_braces = code.count("}")

        # Detect start of init/constructor (ignored) vs hot-path function
        if not in_hot_func and not in_ignored_block:
            if INIT_OR_CTOR_RE.search(code):
                in_ignored_block = True
                ignored_start_depth = brace_depth
                pending_hot_annotation = False
            elif HOT_FUNC_RE.search(code) or (pending_hot_annotation and ANY_FUNC_RE.search(code)):
                in_hot_func = True
                hot_func_start_depth = brace_depth
                pending_hot_annotation = False
            elif ANY_FUNC_RE.search(code):
                pending_hot_annotation = False

        if in_hot_func and not in_ignored_block and lineno in target_lines:
            if FORBIDDEN_RE.search(code):
                violations.append(f"{path.as_posix()}:{lineno}: {stripped}")

        brace_depth += open_braces - close_braces

        if in_hot_func and open_braces + close_braces > 0 and brace_depth <= hot_func_start_depth:
            in_hot_func = False
            hot_func_start_depth = -1
        if in_ignored_block and open_braces + close_braces > 0 and brace_depth <= ignored_start_depth:
            in_ignored_block = False
            ignored_start_depth = -1

    return violations


def main() -> int:
    changed = get_changed_lines()
    all_violations: list[str] = []
    for rel_path, lines in changed.items():
        if not rel_path.endswith(".kt") or not lines:
            continue
        all_violations.extend(lint_file(Path(rel_path), lines))

    if all_violations:
        print("ZERO-GC VIOLATIONS DETECTED:")
        for v in all_violations:
            print(v)
        return 1

    print("ZERO-GC PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Jumpvex v3.2 -- Hardened Scope-Aware Zero-GC Hot-Path Linter.

Inspects BOTH:
  - `git diff HEAD -U0 -- app/src/main/` (staged + unstaged changes)
  - `git ls-files --others --exclude-standard -- app/src/main/` (new untracked files)
matching hot-path filenames (`Camera`, `OpticalRopeTracker`, `StftAudio`,
`KinematicSignalExtractor`, `LiveCausal`) or containing `// @HotPath` / `// @HotPathFile`.

Tracks `{` / `}` brace depth AND Kotlin single-expression functions (`fun analyze(...) = ...`)
so class properties and `init {` / `constructor` blocks are safely ignored, while strictly
flagging forbidden allocations (including `for (x in collection)` Iterator allocations) inside
per-frame/audio functions (`analyze`, `process*`, `extract*`, `onAudio*`, `infer*`, `compute*`),
any function preceded by `// @HotPath`, or all functions in a file marked `// @HotPathFile`.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

HOT_FILE_KEYWORDS = (
    "Native",
    "Rust",
    "Jni",
    "Jerk",
    "Filter",
    "SubBand",
    "Camera",
    "OpticalRopeTracker",
    "StftAudio",
    "KinematicSignalExtractor",
    "LiveCausal",
    "Ijrc",
    "OneEuro",
    "JumpDetector",
    "PhysicalScale",
)

EXCLUDE_FILE_KEYWORDS = (
    "Screen",
    "Overlay",
    "Hud",
    "ViewModel",
    "Activity",
    "Fragment",
    "Theme",
    "Dialog",
)

HOT_FUNC_RE = re.compile(
    r"\bfun\s+(?:<[^>]+>\s+)?(analyze\w*|process\w*|extract\w*|onAudio\w*|infer\w*|compute\w*|onFrame\w*|detect\w*|step\w*|tick\w*)\s*\("
)
ANY_FUNC_RE = re.compile(r"\bfun\s+(?:<[^>]+>\s+)?([A-Za-z_]\w*)\s*\(")
INIT_OR_CTOR_RE = re.compile(r"\b(init\s*\{|constructor\s*\()")
SINGLE_EXPR_RE = re.compile(r"=\s*(?!.*\{)")
HOT_PATH_TAG_RE = re.compile(r"//\s*@HotPath\b")

FORBIDDEN_RE = re.compile(
    r"\b(ArrayList|HashMap|HashSet|mutableListOf|mutableMapOf|listOf|mapOf|setOf|FloatArray|IntArray|DoubleArray|floatArrayOf|intArrayOf|doubleArrayOf|String\.format|Regex|Pair|Triple|StringBuilder)\s*\("
    r"|\.(?:toList|toMutableList)\s*\("
    r"|\.copyOf\(|\.sliceArray\(|ByteBuffer\.allocate\("
    r"|\bsuspend\s+fun\b"
    r"|\.(?:forEach|forEachIndexed|map|mapNotNull|filter|flatMap|associate|groupBy)\s*\{"
    r"|\bfor\s*\(\s*\w+\s+in\s+(?!0\b|\d+\b|[a-zA-Z_]\w*\s*(?:\.\.|until|downTo|\.indices))\w+\s*\)"
)
INTERP_RE = re.compile(r'"[^"\n]*\$[a-zA-Z_{][^"\n]*"')

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _parse_git_diff_lines(stdout: str, changed: dict[str, set[int]]) -> None:
    cur_file = None
    cur_line = 0
    for line in stdout.splitlines():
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


def get_changed_lines() -> dict[str, set[int]]:
    """Return {filepath: set(1-based added/new line numbers)} for diff HEAD + untracked files,
    falling back to GITHUB_BASE_REF or HEAD~1..HEAD on clean CI checkouts."""
    changed: dict[str, set[int]] = {}

    # 1. Staged + unstaged diff against HEAD
    proc = subprocess.run(
        ["git", "diff", "HEAD", "-U0", "--", "app/src/main/"],
        capture_output=True,
        text=True,
        check=False,
    )
    _parse_git_diff_lines(proc.stdout, changed)

    # 2. New untracked files under app/src/main/
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "app/src/main/"],
        capture_output=True,
        text=True,
        check=False,
    )
    for rel in untracked.stdout.splitlines():
        rel = rel.strip()
        if not rel or not rel.endswith(".kt"):
            continue
        p = Path(rel)
        if p.is_file():
            total = len(p.read_text(encoding="utf-8", errors="ignore").splitlines())
            changed[rel] = set(range(1, total + 1))

    # 3. Clean working tree fallback (e.g. GitHub Actions CI on committed HEAD)
    if not changed:
        base_ref = os.environ.get("GITHUB_BASE_REF", "").strip()
        fallback_specs: list[str] = []
        if base_ref:
            fallback_specs.extend([f"origin/{base_ref}...HEAD", f"{base_ref}...HEAD"])
        fallback_specs.append("HEAD~1..HEAD")
        for diff_spec in fallback_specs:
            fb = subprocess.run(
                ["git", "diff", diff_spec, "-U0", "--", "app/src/main/"],
                capture_output=True,
                text=True,
                check=False,
            )
            if fb.returncode == 0:
                _parse_git_diff_lines(fb.stdout, changed)
                break

    return changed


def _strip_comments_and_strings_stateful(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Strip /* ... */ block comments, // line comments, and string literals across lines."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if in_block_comment:
            end_idx = line.find("*/", i)
            if end_idx == -1:
                return "".join(out), True
            in_block_comment = False
            out.append(" ")
            i = end_idx + 2
            continue
        ch = line[i]
        if ch == '"':
            out.append('""')
            i += 1
            while i < n:
                if line[i] == "\\" and i + 1 < n:
                    i += 2
                elif line[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = line[i + 1]
            if nxt == "/":
                break
            if nxt == "*":
                in_block_comment = True
                out.append(" ")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out), in_block_comment


def strip_comments_and_strings(line: str) -> str:
    """Strip /* ... */ block comments, // line comments, and simple string literals."""
    cleaned, _ = _strip_comments_and_strings_stateful(line, False)
    return cleaned


def has_interpolation(line: str) -> bool:
    """Detect Kotlin string templates; strictly ignores comments and escaped \\$."""
    t = line.strip()
    if t.startswith(("//", "/*", "*")):
        return False
    # Remove // comments that occur outside double-quoted strings
    no_comment = re.sub(r'("(?:\\.|[^"\\])*")|//.*', lambda m: m.group(1) or "", t)
    no_comment = no_comment.replace("\\$", "")
    return bool(INTERP_RE.search(no_comment))


def lint_file(path: Path, target_lines: set[int]) -> list[str]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    has_hot_file_tag = "// @HotPathFile" in text
    has_annotation = ("// @HotPath" in text) or has_hot_file_tag
    if not has_annotation and any(k in path.name for k in EXCLUDE_FILE_KEYWORDS):
        return []
    is_hot_file = any(k in path.name for k in HOT_FILE_KEYWORDS) or has_annotation
    if not is_hot_file:
        return []

    violations: list[str] = []
    brace_depth = 0
    in_hot_func = False
    hot_func_start_depth = -1
    in_single_expr_hot = False
    in_ignored_block = False
    ignored_start_depth = -1
    pending_hot_annotation = False
    in_block_comment = False

    lines = text.splitlines()
    for lineno, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        was_in_block_comment = in_block_comment
        if not was_in_block_comment and HOT_PATH_TAG_RE.search(raw_line):
            pending_hot_annotation = True

        code, in_block_comment = _strip_comments_and_strings_stateful(raw_line, in_block_comment)
        open_braces = code.count("{")
        close_braces = code.count("}")

        # End single-expression hot function on blank line or next top-level declaration
        if in_single_expr_hot and (
            not code.strip()
            or re.match(r"^\s*(?:private|internal|public|override|suspend|inline)?\s*(?:fun|val|var|class|object)\b", code)
        ):
            in_single_expr_hot = False
        elif in_single_expr_hot and open_braces > 0:
            # Multi-line single-expression body opened a block (e.g. if (...) { ... })
            in_single_expr_hot = False
            in_hot_func = True
            hot_func_start_depth = brace_depth

        if not in_hot_func and not in_ignored_block and not in_single_expr_hot:
            if INIT_OR_CTOR_RE.search(code):
                pending_hot_annotation = False
                if open_braces > 0:
                    in_ignored_block = True
                    ignored_start_depth = brace_depth
            elif HOT_FUNC_RE.search(code) or ((pending_hot_annotation or has_hot_file_tag) and ANY_FUNC_RE.search(code)):
                if open_braces == 0 and SINGLE_EXPR_RE.search(code):
                    in_single_expr_hot = True
                else:
                    in_hot_func = True
                    hot_func_start_depth = brace_depth
                pending_hot_annotation = False
            elif ANY_FUNC_RE.search(code):
                pending_hot_annotation = False

        if (in_hot_func or in_single_expr_hot) and not in_ignored_block and lineno in target_lines:
            if FORBIDDEN_RE.search(code) or (bool(code.strip()) and has_interpolation(raw_line)):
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

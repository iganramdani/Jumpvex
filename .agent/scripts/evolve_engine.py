#!/usr/bin/env python3
"""Jumpvex evolution engine: --context | --status | --learn [note] | --promote-skill <domain|auto> [note]."""
import contextlib
import datetime
import glob
import hashlib
import os
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MEM = os.path.join(ROOT, ".agent", "MEMORY.md")
STATE = os.path.join(ROOT, ".agent", "STATE.md")
SKILLS_ROOT = os.path.join(ROOT, ".agent", "skills")
XMLS = os.path.join(ROOT, "app", "build", "test-results", "testDebugUnitTest", "TEST-*.xml")
MAX = 60


@contextlib.contextmanager
def _state_lock():
    """Serialize concurrent Swarm/multi-agent mutations without dirtying git."""
    key = hashlib.sha256(os.path.abspath(ROOT).encode("utf-8")).hexdigest()[:16]
    lock_path = os.path.join(tempfile.gettempdir(), f"jumpvex-evolve-{key}.lock")
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _atomic_write(path, content):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".jvx_tmp_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

DOMAINS = [
    ("SchemaParity", r"schema|parity|channel|extract_poses|KinematicSignal|jvxbin"),
    ("Release/R8", r"\b(?:r8|proguard|apk|jks|jvxfix|consent|privacy|secret|abi)\b|sign(?:ing)?|release\s*(?:apk|build|gate|signing)"),
    ("GitHub/Growth", r"\b(?:readme|seo|badge|changelog|growth|repo-0)\b|github\s*pages|landing[\s_-]?page"),
    ("DSP/Audio", r"dsp|audio|stft|whoosh|impact|lag|AudioRecord|hpss|subband|wind|hpf|bluetooth|tws|pacemaker|rust|jni|pyo3|one.?euro|parabolic|sidecar"),
    ("Vision/Pose", r"pose|mlkit|mediapipe|camera|nv21|exposure|keypoint|thermal|dvfs|dram|cache|neon|simd|throttle|nan|race|optical|flicker|luma|jerk|ankle|wrist|asymmetry|gpu|blacklist"),
    ("TemporalAI", r"temporal|onnx|jvx8|grid|resampl|model|dt|ort|retrain|py3\.12|augment|dropout"),
    ("UI/Media3", r"\b(?:ui|ux|compose|media3|hud|skeleton|wakelock|watermark|tts)\b|orientation\s*lock|export\s*(?:modal|video|preset)|screen"),
]

SKILL_ALIASES = {
    "dsp/audio": "jumpvex-dsp-hardware",
    "dsp": "jumpvex-dsp-hardware",
    "audio": "jumpvex-dsp-hardware",
    "vision/pose": "jumpvex-dsp-hardware",
    "vision": "jumpvex-dsp-hardware",
    "pose": "jumpvex-dsp-hardware",
    "temporalai": "jumpvex-dsp-hardware",
    "temporal": "jumpvex-dsp-hardware",
    "ai": "jumpvex-dsp-hardware",
    "schemaparity": "jumpvex-dsp-hardware",
    "schema": "jumpvex-dsp-hardware",
    "rust": "jumpvex-dsp-hardware",
    "hardware": "jumpvex-dsp-hardware",
    "camera": "jumpvex-dsp-hardware",
    "cam": "jumpvex-dsp-hardware",
    "sig": "jumpvex-dsp-hardware",
    "jumpvex-dsp-hardware": "jumpvex-dsp-hardware",
    "ui/media3": "jumpvex-android-ui",
    "ui": "jumpvex-android-ui",
    "ux": "jumpvex-android-ui",
    "compose": "jumpvex-android-ui",
    "media3": "jumpvex-android-ui",
    "android-ui": "jumpvex-android-ui",
    "jumpvex-android-ui": "jumpvex-android-ui",
    "release/r8": "jumpvex-release-security",
    "release": "jumpvex-release-security",
    "r8": "jumpvex-release-security",
    "proguard": "jumpvex-release-security",
    "security": "jumpvex-release-security",
    "privacy": "jumpvex-release-security",
    "signing": "jumpvex-release-security",
    "jumpvex-release-security": "jumpvex-release-security",
    "github/growth": "jumpvex-github-growth",
    "growth": "jumpvex-github-growth",
    "seo": "jumpvex-github-growth",
    "readme": "jumpvex-github-growth",
    "repo": "jumpvex-github-growth",
    "docs": "jumpvex-github-growth",
    "jumpvex-github-growth": "jumpvex-github-growth",
}


def sanitize(s, max_len=150):
    s = re.sub(r"(/home|/Users|/root)/[^\s:'\"]+", "<path>", s)
    s = re.sub(r"[A-Za-z]:\\[^\s:'\"]+", "<path>", s)
    s = re.sub(r"(ghp_|github_pat_|sk-|AKIA)[A-Za-z0-9_\-]{8,}", "<secret>", s)
    s = re.sub(r"(?i)(token|password|secret|key)\s*[=:]\s*\S+", r"\1=<redacted>", s)
    return re.sub(r"\s+", " ", s).strip()[:max_len]


def domain(text):
    for d, rx in DOMAINS:
        if re.search(rx, text or "", re.I):
            return d
    return "TemporalAI"


def resolve_skill_name(dom, note=""):
    key = (dom or "auto").strip().lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    if key == "auto":
        return SKILL_ALIASES[domain(note).lower()]
    if key.startswith("jumpvex-"):
        return re.sub(r"[^a-z0-9-]", "-", key).strip("-")
    return SKILL_ALIASES[domain(f"{dom} {note}").lower()]


def _read_text(path):
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as f:
        return f.read()


def read_mem():
    text = _read_text(MEM)
    return text.splitlines() if text else []


def failures():
    out = []
    for f in sorted(glob.glob(XMLS)):
        if time.time() - os.path.getmtime(f) > 600:
            continue
        try:
            for tc in ET.parse(f).getroot().iter("testcase"):
                for k in ("failure", "error"):
                    e = tc.find(k)
                    if e is not None:
                        msg = e.get("message") or (e.text or "")
                        out.append((tc.get("classname", "") + "." + tc.get("name", ""), msg))
        except ET.ParseError:
            pass
    return out


def evolution_stats():
    skill_counts = {}
    if os.path.isdir(SKILLS_ROOT):
        for p in sorted(glob.glob(os.path.join(SKILLS_ROOT, "*", "SKILL.md"))):
            skill_name = os.path.basename(os.path.dirname(p))
            lines = _read_text(p).splitlines()
            in_promoted = False
            cnt = 0
            for l in lines:
                s = l.strip()
                if s == "## Promoted Fixes":
                    in_promoted = True
                    continue
                if in_promoted:
                    if s.startswith("## "):
                        break
                    if s.startswith("- "):
                        cnt += 1
            skill_counts[skill_name] = cnt
    mem = read_mem()
    learned_count = 0
    if "## Learned (auto)" in mem:
        learned_count = sum(1 for l in mem[mem.index("## Learned (auto)") + 1:] if l.strip())
    return skill_counts, sum(skill_counts.values()), learned_count, len(mem)


def context():
    mem = read_mem()
    skill_counts, total_promoted, learned_count, _ = evolution_stats()
    out = [
        "# Jumpvex Briefing",
        "Evolution: skills=%d promoted=%d learned=%d" % (len(skill_counts), total_promoted, learned_count),
    ]
    inv = mem[mem.index("## Invariants & Traps") + 1:] if "## Invariants & Traps" in mem else []
    learned, hard = [], []
    for l in inv:
        if l.startswith("## Learned"):
            break
        if l.startswith("- "):
            hard.append(l)
    if "## Learned (auto)" in mem:
        learned = [l for l in mem[mem.index("## Learned (auto)") + 1:] if l.strip()]
    out.append("Hard invariants:")
    out += [l[:100] for l in hard[:5]]
    fl = failures()
    out.append("Active failures: %d" % len(fl))
    out += ["- [%s] %s" % (domain(n + m), sanitize(n.split(".")[-1])) for n, m in fl[:3]]
    out.append("Recent lessons:")
    out += [l[:100] for l in learned[-5:]]
    print("\n".join(out[:20]))


def status():
    skill_counts, total_promoted, learned_count, mem_lines = evolution_stats()
    print("=== Jumpvex Evolution Status ===")
    print("Skills (%d): %s" % (
        len(skill_counts),
        ", ".join("%s=%d" % (k, v) for k, v in skill_counts.items()) or "none",
    ))
    print("Promoted rules: %d | MEMORY.md learned: %d (%d/%d lines)" % (
        total_promoted, learned_count, mem_lines, MAX
    ))
    state_text = _read_text(STATE)
    m = re.search(r"Completed IDs:\s*(.+)", state_text)
    if m:
        completed = re.findall(r"\[[A-Z]+-\d+\]", m.group(1))
        corpus = _read_text(MEM)
        for p in sorted(glob.glob(os.path.join(SKILLS_ROOT, "*", "SKILL.md"))):
            corpus += "\n" + _read_text(p)
        covered = [cid for cid in completed if cid in corpus]
        uncovered = [cid for cid in completed if cid not in corpus]
        print("Covered IDs: %d/%d" % (len(covered), len(completed)))
        if uncovered:
            print("Uncovered IDs: %s" % ", ".join(uncovered))


def compact(lines):
    while len(lines) > MAX:
        i = next((j for j, l in enumerate(lines) if l.startswith("## Learned")), None)
        if i is None or i + 1 >= len(lines):
            break
        del lines[i + 1]
    return lines[:MAX]


def learn(note=""):
    note = (note or "").strip()
    d = datetime.date.today().isoformat()
    with _state_lock():
        entries = []
        if note:
            entries.append("- %s [%s] %s" % (d, domain(note), sanitize(note, 150)))
        else:
            fl = failures()
            if not fl:
                print("learn: skipped (no test failure or explicit lesson note)")
                return 0
            by = {}
            for n, m in fl:
                by.setdefault(domain(n + m), []).append((n, m))
            for dom, items in list(by.items())[:3]:
                n, m = items[0]
                entries.append("- %s [%s] x%d %s: %s" % (
                    d, dom, len(items), sanitize(n.split(".")[-1])[:40], sanitize(m)[:60]
                ))
        lines = read_mem()
        strip = lambda l: re.sub(r"^- \d{4}-\d{2}-\d{2} ", "", l)
        seen = {strip(l) for l in lines}
        entries = [e for e in entries if strip(e) not in seen]
        if not entries:
            print("learn: duplicate, skipped")
            return 0
        if "## Learned (auto)" not in lines:
            lines.append("## Learned (auto)")
        lines += entries
        _atomic_write(MEM, "\n".join(compact(lines)) + "\n")
        print("learn: +%d entries, MEMORY.md %d lines" % (len(entries), min(len(lines), MAX)))
        return len(entries)


def _prune_promoted_from_memory(rule):
    lines = read_mem()
    if "## Learned (auto)" not in lines:
        return 0
    idx = lines.index("## Learned (auto)")
    header, learned = lines[:idx + 1], lines[idx + 1:]
    norm_rule = re.sub(r"\s+", " ", rule.strip()).lower()
    kept = []
    removed = 0
    for l in learned:
        norm_l = re.sub(r"\s+", " ", l.strip()).lower()
        # Remove the generated date/domain prefix, preserving the full lesson.
        lesson = re.sub(r"^- \d{4}-\d{2}-\d{2} \[[^]]+\] ", "", norm_l)
        if norm_rule and norm_rule == lesson:
            removed += 1
        else:
            kept.append(l)
    if removed:
        _atomic_write(MEM, "\n".join(header + kept) + "\n")
    return removed


def promote(dom, note=""):
    note = (note or "").strip()
    name = resolve_skill_name(dom, note)
    p = os.path.join(SKILLS_ROOT, name, "SKILL.md")
    rule = sanitize(note, 220) if note else "Verified fix promoted from MEMORY.md (%s)." % dom
    line = "- " + rule
    norm = lambda s: re.sub(r"\s+", " ", s.strip()).lower()
    rel = os.path.relpath(p, ROOT)
    with _state_lock():
        if os.path.exists(p):
            t = _read_text(p)
            existing = {norm(l) for l in t.splitlines() if l.lstrip().startswith("- ")}
            if norm(line) in existing:
                print("promote: duplicate, skipped (%s)" % rel)
                return False
            if "## Promoted Fixes" not in t:
                t = t.rstrip() + "\n\n## Promoted Fixes\n"
            t = t.rstrip() + "\n" + line + "\n"
        else:
            t = (
                "---\nname: %s\ndescription: Auto-scaffolded Jumpvex skill for %s.\n---\n\n"
                "# %s\n\n## Promoted Fixes\n%s\n" % (name, dom, name, line)
            )
        _atomic_write(p, t)
        pruned = _prune_promoted_from_memory(rule)
        suffix = " (pruned %d from MEMORY.md)" % pruned if pruned else ""
        print("promote: +1 -> %s%s" % (rel, suffix))
        return True


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return 2
    if a[0] == "--context":
        context()
    elif a[0] == "--status":
        status()
    elif a[0] == "--learn":
        learn(" ".join(a[1:]))
    elif a[0] == "--promote-skill" and len(a) > 1:
        promote(a[1], " ".join(a[2:]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

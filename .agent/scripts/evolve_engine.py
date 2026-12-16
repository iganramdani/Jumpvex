#!/usr/bin/env python3
"""Jumpvex evolution engine: --context | --status | --list-skills | --learn [note] | --promote-skill <domain|auto> [note] | --state-note &lt;note&gt;."""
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
TRAIN_LOG = os.path.join(ROOT, ".agent", "memory", "TRAINING_LOG.md")
SKILLS_ROOT = os.path.join(ROOT, ".agent", "skills")
XMLS = os.path.join(ROOT, "app", "build", "test-results", "testDebugUnitTest", "TEST-*.xml")
MAX = 60
MAX_SKILL_RULES = 25
MAX_SWARM_NOTES = 5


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

# Ordered from most specific to broadest so specific domains match first
DOMAINS = [
    ("ModelExport", r"\b(?:export_and_verify|jvxmodel|onnx|golden.?vector|atol|jvx8|jvx9)\b"),
    ("CV/Eval", r"\b(?:calibrate_ai08|eval_holdout|hold.?out|grouped\s*cv|oof|strictacc|volacc|neg\s*fp|source.?disjoint)\b"),
    ("MLOps", r"\b(?:mlops|active_config|training_log|experiment_id|parent_run_id|allow-eval-edit|governance|metric\s*gaming|flight_recorder|kaggle)\b"),
    ("Training/v20", r"\b(?:train_v\d+|mine_negatives|jvxbin|pos_weight|focal_gamma|hard_neg|overfit.?1.?batch|optuna|epoch|train-model\.yml|dynamo|veto|ch19)\b|\[AI-09\]"),
    ("CodeAudit", r"\b(?:code.?audit|line.?by.?line|pre.?commit|git\s*diff|code\s*review)\b"),
    ("SchemaParity", r"schema|parity|channel|extract_poses|KinematicSignal|FeatureFrame|denormal"),
    ("Release/R8", r"\b(?:r8|proguard|apk|jks|jvxfix|consent|privacy|secret|abi)\b|sign(?:ing)?|release\s*(?:apk|build|gate|signing)"),
    ("GitHub/Growth", r"\b(?:readme|seo|badge|changelog|growth|repo-0)\b|github\s*pages|landing[\s_-]?page"),
    ("DSP/Audio", r"dsp|audio|stft|whoosh|impact|lag|AudioRecord|hpss|subband|wind|hpf|bluetooth|tws|pacemaker|rust|jni|pyo3|one.?euro|parabolic|sidecar|\[SIG-\d+\]|\[CAM-\d+\]"),
    ("Vision/Pose", r"\bpose\b|mlkit|mediapipe|camera|nv21|exposure|keypoint|thermal|dvfs|dram|cache|neon|simd|throttle|nan|race|optical|flicker|luma|jerk|ankle|wrist|asymmetry|gpu|blacklist"),
    ("UI/Media3", r"\b(?:ui|ux|compose|media3|hud|skeleton|wakelock|watermark|tts)\b|orientation\s*lock|export\s*(?:modal|video|preset)|screen"),
]

SKILL_ALIASES = {
    # MLOps Governance
    "mlops": "jumpvex-mlops",
    "governance": "jumpvex-mlops",
    "jumpvex-mlops": "jumpvex-mlops",
    # Training Pipeline
    "training/v20": "jumpvex-training-pipeline",
    "training": "jumpvex-training-pipeline",
    "train": "jumpvex-training-pipeline",
    "optuna": "jumpvex-training-pipeline",
    "jumpvex-training-pipeline": "jumpvex-training-pipeline",
    # Model Export & Parity
    "modelexport": "jumpvex-model-export-parity",
    "export": "jumpvex-model-export-parity",
    "onnx": "jumpvex-model-export-parity",
    "jvx8": "jumpvex-model-export-parity",
    "jvx9": "jumpvex-model-export-parity",
    "jumpvex-model-export-parity": "jumpvex-model-export-parity",
    # CV & Hold-out Evaluation
    "cv/eval": "jumpvex-cv-evaluation",
    "cv": "jumpvex-cv-evaluation",
    "eval": "jumpvex-cv-evaluation",
    "holdout": "jumpvex-cv-evaluation",
    "calibrate": "jumpvex-cv-evaluation",
    "jumpvex-cv-evaluation": "jumpvex-cv-evaluation",
    # Feature Schema Parity
    "schemaparity": "feature-schema-parity",
    "schema": "feature-schema-parity",
    "parity": "feature-schema-parity",
    "feature-schema-parity": "feature-schema-parity",
    # DSP & Hardware
    "dsp/audio": "jumpvex-dsp-hardware",
    "dsp": "jumpvex-dsp-hardware",
    "audio": "jumpvex-dsp-hardware",
    "vision/pose": "jumpvex-dsp-hardware",
    "vision": "jumpvex-dsp-hardware",
    "pose": "jumpvex-dsp-hardware",
    "rust": "jumpvex-dsp-hardware",
    "hardware": "jumpvex-dsp-hardware",
    "camera": "jumpvex-dsp-hardware",
    "cam": "jumpvex-dsp-hardware",
    "sig": "jumpvex-dsp-hardware",
    "jumpvex-dsp-hardware": "jumpvex-dsp-hardware",
    # Android UI
    "ui/media3": "jumpvex-android-ui",
    "ui": "jumpvex-android-ui",
    "ux": "jumpvex-android-ui",
    "compose": "jumpvex-android-ui",
    "media3": "jumpvex-android-ui",
    "android-ui": "jumpvex-android-ui",
    "jumpvex-android-ui": "jumpvex-android-ui",
    # Release & Security
    "release/r8": "jumpvex-release-security",
    "release": "jumpvex-release-security",
    "r8": "jumpvex-release-security",
    "proguard": "jumpvex-release-security",
    "security": "jumpvex-release-security",
    "privacy": "jumpvex-release-security",
    "signing": "jumpvex-release-security",
    "jumpvex-release-security": "jumpvex-release-security",
    # GitHub Growth
    "github/growth": "jumpvex-github-growth",
    "growth": "jumpvex-github-growth",
    "seo": "jumpvex-github-growth",
    "readme": "jumpvex-github-growth",
    "repo": "jumpvex-github-growth",
    "docs": "jumpvex-github-growth",
    "jumpvex-github-growth": "jumpvex-github-growth",
    # Code Audit
    "codeaudit": "jumpvex-code-audit",
    "audit": "jumpvex-code-audit",
    "code-audit": "jumpvex-code-audit",
    "diff": "jumpvex-code-audit",
    "jumpvex-code-audit": "jumpvex-code-audit",
}


def discover_available_skills():
    """Scan .agent/skills/*/SKILL.md dynamically so new skills never need hardcoding."""
    found = {}
    if not os.path.isdir(SKILLS_ROOT):
        return found
    for p in sorted(glob.glob(os.path.join(SKILLS_ROOT, "*", "SKILL.md"))):
        folder_name = os.path.basename(os.path.dirname(p))
        found[folder_name.lower()] = p
    return found


def _tokens(text):
    return {w for w in re.findall(r"[a-z0-9_]+", (text or "").lower()) if len(w) > 2}


def _jaccard(a, b):
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def sanitize(s, max_len=150):
    s = re.sub(r"/data/data/com\.termux/[^\s:'\"]+", "<path>", s)
    s = re.sub(r"(/home|/Users|/root)/[^\s:'\"]+", "<path>", s)
    s = re.sub(r"[A-Za-z]:\\[^\s:'\"]+", "<path>", s)
    s = re.sub(r"(ghp_|github_pat_|sk-|AKIA)[A-Za-z0-9_\-]{8,}", "<secret>", s)
    s = re.sub(r"(?i)(token|password|secret|key)\s*[=:]\s*\S+", r"\1=<redacted>", s)
    return re.sub(r"\s+", " ", s).strip()[:max_len]


def domain(text):
    for d, rx in DOMAINS:
        if re.search(rx, text or "", re.I):
            return d
    return "Training/v20"


def resolve_skill_name(dom, note=""):
    key = (dom or "auto").strip().lower()
    if key in ("auto", ""):
        # 1. Check dynamic disk skills via YAML description keyword overlap first
        best_skill, best_score = "", 0.0
        for _, md_path in discover_available_skills().items():
            desc_match = re.search(r"^description:\s*(.+)$", _read_text(md_path), re.M)
            if desc_match:
                score = _jaccard(note, desc_match.group(1))
                if score > best_score:
                    best_skill, best_score = os.path.basename(os.path.dirname(md_path)), score
        if best_score >= 0.15:
            return best_skill
        # 2. Fallback to static regex DOMAINS
        return SKILL_ALIASES.get(domain(note).lower(), "jumpvex-dsp-hardware")
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    available = discover_available_skills()
    if key in available:
        return os.path.basename(os.path.dirname(available[key]))
    if f"jumpvex-{key}" in available:
        return os.path.basename(os.path.dirname(available[f"jumpvex-{key}"]))
    if key.startswith(("jumpvex-", "feature-")):
        return re.sub(r"[^a-z0-9-]", "-", key).strip("-")
    return SKILL_ALIASES.get(domain(f"{dom} {note}").lower(), "jumpvex-dsp-hardware")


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


def latest_training_summary():
    """Return concise summary of the latest recorded run from TRAINING_LOG.md."""
    rows = [l.strip() for l in _read_text(TRAIN_LOG).splitlines() if l.strip().startswith("| 20")]
    if not rows:
        return ""
    cols = [c.strip().strip("`* ") for c in rows[-1].strip("|").split("|")]
    if len(cols) < 8:
        return ""
    return "%s (%s) Strict=%s Vol=%s FP=%s" % (cols[4], cols[1], cols[5], cols[6], cols[7])


def context():
    mem = read_mem()
    skill_counts, total_promoted, learned_count, _ = evolution_stats()
    out = [
        "# Jumpvex Briefing",
        "Evolution: skills=%d promoted=%d learned=%d" % (len(skill_counts), total_promoted, learned_count),
    ]
    skills = sorted(discover_available_skills().keys())
    if skills:
        out.append("SKILLS (%d): %s" % (len(skills), ", ".join(skills)))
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
    latest_run = latest_training_summary()
    if latest_run:
        out.append("Latest run: %s" % latest_run[:90])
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
    lines = list(lines)
    while len(lines) > MAX:
        i = next((j for j, l in enumerate(lines) if l.startswith("## Learned")), None)
        if i is None or i + 1 >= len(lines):
            break
        next_sec = next(
            (j for j in range(i + 1, len(lines)) if lines[j].startswith("## ")),
            len(lines),
        )
        if i + 1 >= next_sec:
            break
        del lines[i + 1]
    if len(lines) <= MAX:
        return lines
    i = next((j for j, l in enumerate(lines) if l.startswith("## Learned")), None)
    if i is not None:
        next_sec = next(
            (j for j in range(i + 1, len(lines)) if lines[j].startswith("## ")),
            len(lines),
        )
        if next_sec < len(lines):
            tail = lines[next_sec:]
            head_budget = max(0, MAX - len(tail))
            return lines[:head_budget] + tail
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
    section_header = "## Promoted Fixes"
    with _state_lock():
        if os.path.exists(p):
            t = _read_text(p)
            existing = {norm(l) for l in t.splitlines() if l.lstrip().startswith("- ")}
            if norm(line) in existing:
                print("promote: duplicate, skipped (%s)" % rel)
                return False
            if section_header in t:
                head, rest = t.split(section_header, 1)
                rest_lines = rest.splitlines()
                tail_idx = next((i for i, l in enumerate(rest_lines) if l.strip().startswith("## ")), None)
                if tail_idx is not None:
                    sec_lines = rest_lines[:tail_idx]
                    tail = "\n" + "\n".join(rest_lines[tail_idx:])
                else:
                    sec_lines = rest_lines
                    tail = ""
                promoted_lines = [l for l in sec_lines if l.strip().startswith("- ")]
                promoted_lines.append(line)
                if len(promoted_lines) > MAX_SKILL_RULES:
                    promoted_lines = promoted_lines[-MAX_SKILL_RULES:]
                rule_count = len(promoted_lines)
                t = head.rstrip() + f"\n\n{section_header}\n" + "\n".join(promoted_lines) + tail + "\n"
            else:
                rule_count = 1
                t = t.rstrip() + f"\n\n{section_header}\n{line}\n"
        else:
            rule_count = 1
            t = (
                "---\nname: %s\ndescription: Auto-scaffolded Jumpvex skill for %s.\n---\n\n"
                "# %s\n\n%s\n%s\n" % (name, dom, name, section_header, line)
            )
        _atomic_write(p, t)
        pruned = _prune_promoted_from_memory(rule)
        suffix = " (pruned %d from MEMORY.md)" % pruned if pruned else ""
        print("promote: +1 -> %s (%d/%d rules)%s" % (rel, rule_count, MAX_SKILL_RULES, suffix))
        return True


def update_state_note(note):
    """Atomically append/update a timestamped swarm progress note in STATE.md."""
    clean = sanitize(note, 220)
    if not clean:
        print("state-note: skipped (empty note)")
        return ""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"- **Swarm Update ({stamp}):** {clean}"
    with _state_lock():
        if not os.path.exists(STATE):
            _atomic_write(STATE, f"# Jumpvex Project State\n\n{entry}\n")
            print(f"state-note: created STATE.md -> {entry}")
            return entry
        lines = _read_text(STATE).splitlines()
        filtered = [ln for ln in lines if not ln.startswith("- **Swarm Update (")]
        swarm_notes = [ln for ln in lines if ln.startswith("- **Swarm Update (")][-(MAX_SWARM_NOTES - 1):]
        swarm_notes.append(entry)
        out = "\n".join(filtered).rstrip() + "\n\n" + "\n".join(swarm_notes) + "\n"
        _atomic_write(STATE, out)
        print(f"state-note: updated STATE.md ({len(swarm_notes)}/{MAX_SWARM_NOTES}) -> {entry}")
        return entry


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return 2
    if a[0] == "--context":
        context()
    elif a[0] == "--status":
        status()
    elif a[0] == "--list-skills":
        for name, path in sorted(discover_available_skills().items()):
            print(f"{name}: {os.path.relpath(path, ROOT)}")
    elif a[0] == "--learn":
        learn(" ".join(a[1:]))
    elif a[0] == "--promote-skill" and len(a) > 1:
        promote(a[1], " ".join(a[2:]))
    elif a[0] == "--state-note" and len(a) > 1:
        update_state_note(" ".join(a[1:]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

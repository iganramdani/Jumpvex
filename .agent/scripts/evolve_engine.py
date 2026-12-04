#!/usr/bin/env python3
"""Jumpvex evolution engine: --context | --learn [note] | --promote-skill <domain> [note]."""
import glob, os, re, subprocess, sys, datetime
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MEM = os.path.join(ROOT, ".agent", "MEMORY.md")
XMLS = os.path.join(ROOT, "app", "build", "test-results", "testDebugUnitTest", "TEST-*.xml")
MAX = 60
DOMAINS = [
    ("SchemaParity", r"schema|parity|channel|extract_poses|KinematicSignal"),
    ("Release/R8", r"r8|proguard|keep|apk|sign|release"),
    ("DSP/Audio", r"dsp|audio|stft|whoosh|impact|lag|AudioRecord"),
    ("Vision/Pose", r"pose|mlkit|mediapipe|camera|nv21|exposure|keypoint"),
    ("TemporalAI", r"temporal|onnx|jvx8|grid|resampl|model|dt"),
    ("UI/Media3", r"ui|compose|media3|export|screen|lifecycle"),
]


def sanitize(s):
    s = re.sub(r"(/home|/Users|/root)/[^\s:'\"]+", "<path>", s)
    s = re.sub(r"[A-Za-z]:\\[^\s:'\"]+", "<path>", s)
    s = re.sub(r"(ghp_|github_pat_|sk-|AKIA)[A-Za-z0-9_\-]{8,}", "<secret>", s)
    s = re.sub(r"(?i)(token|password|secret|key)\s*[=:]\s*\S+", r"\1=<redacted>", s)
    return re.sub(r"\s+", " ", s).strip()[:110]


def domain(text):
    for d, rx in DOMAINS:
        if re.search(rx, text, re.I):
            return d
    return "TemporalAI"


def failures():
    out = []
    for f in sorted(glob.glob(XMLS)):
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


def read_mem():
    return open(MEM, encoding="utf-8").read().splitlines() if os.path.exists(MEM) else []


def context():
    mem = read_mem()
    out = ["# Jumpvex Briefing"]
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
    out += [l[:100] for l in hard[:6]]
    fl = failures()
    out.append("Active failures: %d" % len(fl))
    out += ["- [%s] %s" % (domain(n + m), sanitize(n.split(".")[-1])) for n, m in fl[:4]]
    out.append("Recent lessons:")
    out += [l[:100] for l in learned[-5:]]
    print("\n".join(out[:20]))


def compact(lines):
    while len(lines) > MAX:
        i = next((j for j, l in enumerate(lines) if l.startswith("## Learned")), None)
        if i is None or i + 1 >= len(lines):
            break
        del lines[i + 1]
    return lines[:MAX]


def learn(note):
    fl = failures()
    d = datetime.date.today().isoformat()
    entries = []
    if fl:
        by = {}
        for n, m in fl:
            by.setdefault(domain(n + m), []).append((n, m))
        for dom, items in list(by.items())[:3]:
            n, m = items[0]
            entries.append("- %s [%s] x%d %s: %s" % (d, dom, len(items), sanitize(n.split(".")[-1])[:40], sanitize(m)[:60]))
    elif note:
        entries.append("- %s [%s] %s" % (d, domain(note), sanitize(note)))
    else:
        try:
            note = subprocess.check_output(["git", "log", "-1", "--pretty=%s"], cwd=ROOT, text=True).strip()
        except Exception:
            note = ""
        if not note:
            return print("learn: nothing to record")
        entries.append("- %s [%s] %s" % (d, domain(note), sanitize(note)))
    lines = read_mem()
    strip = lambda l: re.sub(r"^- \d{4}-\d{2}-\d{2} ", "", l)
    seen = {strip(l) for l in lines}
    entries = [e for e in entries if strip(e) not in seen]
    if not entries:
        return print("learn: duplicate, skipped")
    if "## Learned (auto)" not in lines:
        lines.append("## Learned (auto)")
    lines += entries
    open(MEM, "w", encoding="utf-8").write("\n".join(compact(lines)) + "\n")
    print("learn: +%d entries, MEMORY.md %d lines" % (len(entries), min(len(lines), MAX)))


SKILL_DIR = {
    "DSP/Audio": "jumpvex-dsp-hardware", "Vision/Pose": "jumpvex-dsp-hardware",
    "TemporalAI": "jumpvex-dsp-hardware", "SchemaParity": "jumpvex-dsp-hardware",
    "UI/Media3": "jumpvex-android-ui", "Release/R8": "jumpvex-release-security",
}


def promote(dom, note):
    name = SKILL_DIR.get(dom, re.sub(r"[^a-z0-9-]", "-", dom.lower()))
    p = os.path.join(ROOT, ".agent", "skills", name, "SKILL.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    line = "- " + (sanitize(note) if note else "Verified fix promoted from MEMORY.md (%s)." % dom)
    if os.path.exists(p):
        t = open(p, encoding="utf-8").read()
        if "## Promoted Fixes" not in t:
            t = t.rstrip() + "\n\n## Promoted Fixes\n"
        if line not in t:
            t = t.rstrip() + "\n" + line + "\n"
    else:
        t = "---\nname: %s\ndescription: Auto-scaffolded Jumpvex skill for %s.\n---\n\n# %s\n\n## Promoted Fixes\n%s\n" % (name, dom, name, line)
    open(p, "w", encoding="utf-8").write(t)
    print("promote: " + os.path.relpath(p, ROOT))


def main():
    a = sys.argv[1:]
    if not a:
        return print(__doc__) or 2
    if a[0] == "--context":
        context()
    elif a[0] == "--learn":
        learn(" ".join(a[1:]))
    elif a[0] == "--promote-skill" and len(a) > 1:
        promote(a[1], " ".join(a[2:]))
    else:
        return print(__doc__) or 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Jumpvex v3.0 -- Feature Schema Parity Verifier.

Inspects feature channel indices (0..19) and tensor channel counts across:
- Kotlin: app/src/main/java/com/jumpropeai/ai/signal/KinematicSignalExtractor.kt
- Python: training/vm_pipeline/extract_poses.py, train_v18.py, export_and_verify.py
Exits 1 on any channel count or index mismatch; exits 0 (`SCHEMA PARITY PASS`) if aligned.
Checks schema metadata only; numerical transform parity requires separate tests.
"""

import re
import sys
from pathlib import Path

KOTLIN_FILE = Path("app/src/main/java/com/jumpropeai/ai/signal/KinematicSignalExtractor.kt")
PY_EXTRACT = Path("training/vm_pipeline/extract_poses.py")
PY_TRAIN_CANDIDATES = [
    Path("training/vm_pipeline/train_v20.py"),
    Path("training/vm_pipeline/train_v18.py"),
]
PY_EXPORT = Path("training/vm_pipeline/export_and_verify.py")


def parse_kotlin_channels(path: Path) -> tuple[int, list[str]]:
    text = re.sub(r"//.*", "", path.read_text(encoding="utf-8"))
    m_num = re.search(r"const\s+val\s+NUM_CHANNELS\s*=\s*(\d+)", text)
    if not m_num:
        raise ValueError(f"NUM_CHANNELS not found in {path}")
    num_ch = int(m_num.group(1))

    m_arr = re.search(r"val\s+CHANNEL_NAMES\s*:\s*Array<String>\s*=\s*arrayOf\((.*?)\)", text, re.S)
    if not m_arr:
        raise ValueError(f"CHANNEL_NAMES not found in {path}")
    names = re.findall(r'"([A-Za-z0-9_]+)"', m_arr.group(1))
    return num_ch, names


def parse_python_channels(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    text = re.sub(r'("(?:\\.|[^"\\])*")|#.*', lambda m: m.group(1) or "", raw)
    m_list = re.search(r"CHANNEL_NAMES\s*=\s*\[(.*?)\]", text, re.S)
    if not m_list:
        raise ValueError(f"CHANNEL_NAMES not found in {path}")
    return re.findall(r'"([A-Za-z0-9_]+)"', m_list.group(1))


def main() -> int:
    try:
        kt_num, kt_names = parse_kotlin_channels(KOTLIN_FILE)
        py_names = parse_python_channels(PY_EXTRACT)
    except Exception as exc:
        print(f"SCHEMA PARITY FAIL: {exc}")
        return 1

    errors: list[str] = []
    if kt_num != len(kt_names):
        errors.append(f"Kotlin NUM_CHANNELS={kt_num} != len(CHANNEL_NAMES)={len(kt_names)}")
    if len(kt_names) != len(py_names):
        errors.append(f"Channel count mismatch: Kotlin={len(kt_names)} vs Python={len(py_names)}")

    for idx, (k, p) in enumerate(zip(kt_names, py_names)):
        if k != p:
            errors.append(f"Channel[{idx}] mismatch: Kotlin='{k}' vs Python='{p}'")

    active_trains = [p for p in PY_TRAIN_CANDIDATES if p.is_file()]
    if not active_trains:
        errors.append("No training script found (expected train_v20.py or train_v18.py)")
    for py_ref in [*active_trains, PY_EXPORT]:
        if py_ref.is_file():
            content = py_ref.read_text(encoding="utf-8")
            if "NUM_CHANNELS" not in content:
                errors.append(f"{py_ref} does not reference shared NUM_CHANNELS")
        else:
            errors.append(f"Required schema consumer missing: {py_ref}")

    if errors:
        print("SCHEMA PARITY FAIL:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"SCHEMA PARITY PASS ({kt_num} channel names/order aligned; metadata only)")
    print("NUMERICAL TRANSFORM PARITY NOT CHECKED: run paired Kotlin/Python golden-vector tests for changed transforms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

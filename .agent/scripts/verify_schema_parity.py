#!/usr/bin/env python3
"""
Jumpvex Industrial Edge I/O Contract Verifier (Layers 1-4).

Validates:
- Legacy Metadata Gate: 24-ch JVF8 channel names/order across Kotlin & Python.
- Layer 1 (Single-Source Schema & Bounds Contract): Live Kotlin & Python 24-ch
  names, numeric clamp bounds (`coerceIn` + `np.clip`), Mini-VAR constants,
  Rust JNI bridge signatures (Kotlin `external fun` + Rust `lib.rs` exports),
  required model asset files, and Android hardware sensors against
  `.agent/memory/ai_io_contract.json`.
- Layer 2 (Numerical Parity Presence): Verifies golden-vector TSV fixture and
  paired Kotlin/Python JUnit4 parity test exist and are non-empty.
- Layer 3 (Boundary Fuzz Presence): Verifies schema-driven synthetic boundary
  fuzz JUnit4 test exists and are non-empty.
- Layer 4 (Full 12-Package Pipe Wiring & Dead-Field Ratchet): Scans all
  `JumpRopeUiState` fields and ALL Kotlin `data class` fields across all 12
  production packages using property-access regexes to detect dead/orphan pipes
  and compute Min-Section Readiness across Layers 1-4.

CLI flags:
  --write-map      Regenerate `.agent/memory/AI_IO_CONTRACT_MAP.md` from live code.
  --check-map      Fail if `.agent/memory/AI_IO_CONTRACT_MAP.md` is stale vs live code.
  --json           Emit machine-readable JSON summary to stdout.
  --strict-wiring  Fail even on tracked baseline orphan debt fields.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

KOTLIN_FILE = Path("app/src/main/java/com/jumpropeai/ai/signal/KinematicSignalExtractor.kt")
PY_EXTRACT = Path("training/vm_pipeline/extract_poses.py")
PY_TRAIN_CANDIDATES = [
    Path("training/vm_pipeline/train_v20.py"),
    Path("training/vm_pipeline/train_v18.py"),
]
PY_EXPORT = Path("training/vm_pipeline/export_and_verify.py")

CONTRACT_FILE = Path(".agent/memory/ai_io_contract.json")
CONTRACT_MAP_FILE = Path(".agent/memory/AI_IO_CONTRACT_MAP.md")
KT_PROD_ROOT = Path("app/src/main/java/com/jumpropeai")
KT_TEST_ROOT = Path("app/src/test/java/com/jumpropeai")
VIEWMODEL_FILE = KT_PROD_ROOT / "ui/JumpRopeViewModel.kt"
RUST_LIB_FILE = Path("app/src/main/rust/src/lib.rs")
MODELS_DIR = Path("app/src/main/assets/models")

_KT_TOKEN_RE = re.compile(
    r'"""[\s\S]*?"""'          # Kotlin raw string
    r'|"(?:\\.|[^"\\])*"'      # normal string
    r"|'(?:\\.|[^'\\])*'"      # char literal
    r'|/\*[\s\S]*?\*/'         # block comment
    r'|//[^\n]*',              # line comment
)


def strip_kt_comments(text: str) -> str:
    """Strip Kotlin // and /* */ comments while preserving string/char literals."""
    return _KT_TOKEN_RE.sub(
        lambda m: " " if m.group(0).startswith(("//", "/*")) else m.group(0),
        text,
    )


def parse_kotlin_channels(path: Path) -> tuple[int, list[str]]:
    text = strip_kt_comments(path.read_text(encoding="utf-8"))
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


def parse_kotlin_channel_bounds(path: Path) -> dict[int, tuple[float, float]]:
    """Extract numeric coerceIn(min, max) bounds for JVF8 ch[0..23] from KinematicSignalExtractor.kt."""
    text = strip_kt_comments(path.read_text(encoding="utf-8"))
    lines = text.splitlines()
    bounds: dict[int, tuple[float, float]] = {}

    knee_bounds: tuple[float, float] | None = None
    m_knee = re.search(
        r"fun\s+kneeFlexionRad\b[\s\S]*?return[^\n]*?coerceIn\(\s*(-?\d+(?:\.\d+)?)f?\s*,\s*(-?\d+(?:\.\d+)?)f?\s*\)",
        text,
    )
    if m_knee:
        knee_bounds = (float(m_knee.group(1)), float(m_knee.group(2)))

    yaw_bounds: tuple[float, float] | None = None
    m_yaw = re.search(
        r"val\s+yawRatio\s*=[^\n]*?coerceIn\(\s*(-?\d+(?:\.\d+)?)f?\s*,\s*(-?\d+(?:\.\d+)?)f?\s*\)",
        text,
    )
    if m_yaw:
        yaw_bounds = (float(m_yaw.group(1)), float(m_yaw.group(2)))

    coerce_re = re.compile(r"coerceIn\(\s*(-?\d+(?:\.\d+)?)f?\s*,\s*(-?\d+(?:\.\d+)?)f?\s*\)")
    assign_re = re.compile(r"\bch\[(\d+)\]\s*=")

    for idx, line in enumerate(lines):
        m_ch = assign_re.search(line)
        if not m_ch:
            continue
        ch_idx = int(m_ch.group(1))
        if ch_idx in bounds:
            continue
        window = "\n".join(lines[idx : min(idx + 5, len(lines))])
        if "kneeFlexionRad(" in line and knee_bounds is not None:
            bounds[ch_idx] = knee_bounds
            continue
        if "yawRatio" in line and yaw_bounds is not None:
            bounds[ch_idx] = yaw_bounds
            continue
        m_c = coerce_re.search(window)
        if m_c:
            bounds[ch_idx] = (float(m_c.group(1)), float(m_c.group(2)))
    return bounds



def _read_rust_sources(path: Path) -> str:
    """Read all *.rs files from a Rust src dir or sibling modules of lib.rs (single-file compat preserved)."""
    if path.is_dir():
        files = sorted(path.glob("*.rs"))
    elif path.is_file():
        files = sorted(path.parent.glob("*.rs")) if path.name == "lib.rs" else [path]
    else:
        return ""
    return "\n".join(p.read_text(encoding="utf-8") for p in files if p.is_file())


def parse_rust_channel_bounds(path: Path) -> dict[int, tuple[float, float]]:
    """Extract numeric clamp_finite/clamp bounds for JVF8 ch[0..23] from Rust src/*.rs SSoT."""
    text = _read_rust_sources(path)
    if not text:
        return {}
    lines = text.splitlines()
    bounds: dict[int, tuple[float, float]] = {}

    knee_bounds: tuple[float, float] | None = None
    m_knee = re.search(
        r"fn\s+knee_flexion_rad\b[\s\S]*?Self::clamp_finite\([^,]+,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
        text,
    )
    if m_knee:
        knee_bounds = (float(m_knee.group(1)), float(m_knee.group(2)))

    yaw_bounds: tuple[float, float] | None = None
    m_yaw = re.search(
        r"let\s+yaw_ratio\s*=[\s\S]{0,220}?Self::clamp_finite\([^,]+,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
        text,
    )
    if m_yaw:
        yaw_bounds = (float(m_yaw.group(1)), float(m_yaw.group(2)))

    distal_bounds: tuple[float, float] | None = None
    m_distal = re.search(
        r"let\s+mean_distal\s*=\s*Self::clamp_finite\([^,]+,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
        text,
    )
    if m_distal:
        distal_bounds = (float(m_distal.group(1)), float(m_distal.group(2)))

    clamp_re = re.compile(
        r"Self::clamp_finite\([\s\S]*?,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*-?\d+(?:\.\d+)?\s*\)"
    )
    assign_re = re.compile(r"\bch\[(\d+)\]\s*=")

    for idx, line in enumerate(lines):
        m_ch = assign_re.search(line)
        if not m_ch:
            continue
        ch_idx = int(m_ch.group(1))
        if ch_idx in bounds:
            continue
        if "knee_flexion_rad(" in line and knee_bounds is not None:
            bounds[ch_idx] = knee_bounds
            continue
        if "yaw_ratio" in line and yaw_bounds is not None:
            bounds[ch_idx] = yaw_bounds
            continue
        if "mean_distal" in line and distal_bounds is not None:
            bounds[ch_idx] = distal_bounds
            continue
        window = "\n".join(lines[idx : min(idx + 8, len(lines))])
        m_c = clamp_re.search(window)
        if m_c:
            bounds[ch_idx] = (float(m_c.group(1)), float(m_c.group(2)))
    return bounds


def parse_python_channel_bounds(path: Path) -> dict[int, tuple[float, float]]:
    """Extract numeric np.clip(..., min, max) bounds for JVF8 ch[0..23] from extract_poses.py."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    bounds: dict[int, tuple[float, float]] = {}

    knee_bounds: tuple[float, float] | None = None
    m_knee = re.search(
        r"def\s+knee_flexion_rad\b[\s\S]*?return[^\n]*?max\(\s*(-?\d+(?:\.\d+)?)\s*,\s*min\(\s*(-?\d+(?:\.\d+)?)",
        text,
    )
    if m_knee:
        knee_bounds = (float(m_knee.group(1)), float(m_knee.group(2)))

    clip_re = re.compile(r"np\.clip\([^\n]+?,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
    assign_re = re.compile(r"\bch\[(\d+)\]\s*=")

    for idx, line in enumerate(lines):
        m_ch = assign_re.search(line)
        if not m_ch:
            continue
        ch_idx = int(m_ch.group(1))
        if ch_idx in bounds:
            continue
        if "knee_flexion_rad(" in line and knee_bounds is not None:
            bounds[ch_idx] = knee_bounds
            continue
        window = "\n".join(lines[idx : min(idx + 5, len(lines))])
        m_c = clip_re.search(window)
        if m_c:
            bounds[ch_idx] = (float(m_c.group(1)), float(m_c.group(2)))
    return bounds


def parse_kotlin_const_vals(path: Path) -> dict[str, Any]:
    """Parse `const val NAME = VALUE` literals (int, float, string) from a Kotlin file."""
    text = strip_kt_comments(path.read_text(encoding="utf-8"))
    consts: dict[str, Any] = {}
    for m in re.finditer(
        r"\bconst\s+val\s+([A-Z0-9_]+)\s*(?::\s*[A-Za-z0-9_<>?]+)?\s*=\s*([^\n;]+)",
        text,
    ):
        name = m.group(1).strip()
        raw_val = m.group(2).strip()
        if raw_val.startswith('"') and '"' in raw_val[1:]:
            consts[name] = raw_val.split('"')[1]
        else:
            token = raw_val.split()[0].rstrip(",")
            if re.fullmatch(r"-?\d+", token):
                consts[name] = int(token)
            elif re.fullmatch(r"-?\d+\.\d+[fFdD]?", token):
                consts[name] = float(token.rstrip("fFdD"))
    return consts


def parse_jni_external_funs(path: Path) -> list[str]:
    text = strip_kt_comments(path.read_text(encoding="utf-8"))
    return re.findall(r"\bexternal\s+fun\s+([A-Za-z0-9_]+)\s*\(", text)


def parse_rust_jni_exports(path: Path) -> list[str]:
    """Parse Rust JNI export symbols for JumpvexNativeBridge from Rust src/*.rs."""
    text = _read_rust_sources(path)
    return re.findall(
        r"pub\s+extern\s+\"system\"\s+fn\s+Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_([A-Za-z0-9_]+)\s*\(",
        text,
    )


def parse_rust_pyo3_exports(path: Path) -> list[str]:
    """Parse Rust PyO3 wrapped function exports registered in jumpvex_core from Rust src/*.rs."""
    text = _read_rust_sources(path)
    return re.findall(r"wrap_pyfunction!\(\s*([A-Za-z0-9_]+)\s*,\s*m\s*\)", text)


def parse_hardware_sensors(prod_root: Path) -> dict[str, list[str]]:
    sensors: dict[str, set[str]] = {}
    for p in sorted(prod_root.rglob("*.kt")):
        text = strip_kt_comments(p.read_text(encoding="utf-8"))
        for m in re.finditer(r"Sensor\.TYPE_[A-Z0-9_]+", text):
            sensors.setdefault(m.group(0), set()).add(str(p.relative_to(prod_root)))
    return {k: sorted(v) for k, v in sorted(sensors.items())}


def extract_kotlin_data_classes(text: str) -> list[tuple[str, list[str], int, int]]:
    """Extract (class_name, field_names, decl_start, decl_end) for all Kotlin data classes."""
    results: list[tuple[str, list[str], int, int]] = []
    for m in re.finditer(r"\bdata\s+class\s+([A-Za-z0-9_]+)\s*\(", text):
        cls_name = m.group(1)
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
            i += 1
        body = text[start : i - 1]
        chunks: list[str] = []
        d = 0
        cur: list[str] = []
        for ch in body:
            if ch in "([<":
                d += 1
            elif ch in ")]>":
                d -= 1
            if ch == "," and d == 0:
                chunks.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        if cur:
            chunks.append("".join(cur))
        fields: list[str] = []
        for chunk in chunks:
            fm = re.search(r"\b(?:val|var)\s+([A-Za-z0-9_]+)\s*:", chunk)
            if fm:
                fields.append(fm.group(1))
        results.append((cls_name, fields, m.start(), i))
    return results


def validate_layer1_contract(
    contract: dict[str, Any],
    kt_names: list[str],
    kt_file: Path = KOTLIN_FILE,
    py_file: Path = PY_EXTRACT,
    prod_root: Path = KT_PROD_ROOT,
    rust_lib: Path = RUST_LIB_FILE,
    models_dir: Path = MODELS_DIR,
) -> tuple[list[str], dict[str, Any]]:
    """Layer 1: Validate live Kotlin, Python, Rust, and asset contracts."""
    errors: list[str] = []
    summary: dict[str, Any] = {}

    # 1. 24-ch names, indices, and Kotlin + Python clamp bounds
    expected_channels = contract.get("jvf8_channels", [])
    expected_names = [c["name"] for c in expected_channels]
    if kt_names != expected_names:
        errors.append(
            f"Contract jvf8_channels mismatch: live Kotlin has {len(kt_names)} channels vs contract {len(expected_names)}"
        )

    live_bounds = parse_kotlin_channel_bounds(kt_file)
    if len(live_bounds) < len(expected_channels) and rust_lib.exists():
        rust_bounds = parse_rust_channel_bounds(rust_lib)
        for k, v in rust_bounds.items():
            live_bounds.setdefault(k, v)
    py_bounds = parse_python_channel_bounds(py_file) if py_file.is_file() else {}
    bounds_checked = 0
    py_bounds_checked = 0
    for ch_spec in expected_channels:
        idx = int(ch_spec["index"])
        exp_min = float(ch_spec["min"])
        exp_max = float(ch_spec["max"])
        if idx not in live_bounds:
            errors.append(f"Contract ch[{idx}] ({ch_spec['name']}): Kotlin clamp bounds not found in {kt_file}")
        else:
            got_min, got_max = live_bounds[idx]
            bounds_checked += 1
            if not (math.isclose(got_min, exp_min, rel_tol=1e-5, abs_tol=1e-5) and math.isclose(got_max, exp_max, rel_tol=1e-5, abs_tol=1e-5)):
                errors.append(
                    f"Contract ch[{idx}] ({ch_spec['name']}) Kotlin bound drift: live=[{got_min}, {got_max}] vs contract=[{exp_min}, {exp_max}]"
                )
        if py_file.is_file():
            if idx not in py_bounds:
                errors.append(f"Contract ch[{idx}] ({ch_spec['name']}): Python np.clip bounds not found in {py_file}")
            else:
                p_min, p_max = py_bounds[idx]
                py_bounds_checked += 1
                if not (math.isclose(p_min, exp_min, rel_tol=1e-5, abs_tol=1e-5) and math.isclose(p_max, exp_max, rel_tol=1e-5, abs_tol=1e-5)):
                    errors.append(
                        f"Contract ch[{idx}] ({ch_spec['name']}) Python bound drift: live=[{p_min}, {p_max}] vs contract=[{exp_min}, {exp_max}]"
                    )
    summary["channels_verified"] = len(expected_channels)
    summary["bounds_verified"] = bounds_checked
    summary["python_bounds_verified"] = py_bounds_checked

    # 2. Mini-VAR Panel constants
    mvp_cfg = contract.get("mini_var_panel", {})
    mvp_path = Path(mvp_cfg.get("source_file", ""))
    mvp_consts_checked = 0
    if mvp_path.is_file():
        live_consts = parse_kotlin_const_vals(mvp_path)
        for k, exp_v in mvp_cfg.get("constants", {}).items():
            if k not in live_consts:
                errors.append(f"MiniVarPanel constant missing in {mvp_path}: {k}")
                continue
            got_v = live_consts[k]
            mvp_consts_checked += 1
            if isinstance(exp_v, float):
                if not isinstance(got_v, (int, float)) or not math.isclose(float(got_v), exp_v, rel_tol=1e-5, abs_tol=1e-5):
                    errors.append(f"MiniVarPanel constant drift {k}: live={got_v} vs contract={exp_v}")
            elif got_v != exp_v:
                errors.append(f"MiniVarPanel constant drift {k}: live={got_v!r} vs contract={exp_v!r}")
    else:
        errors.append(f"MiniVarPanel source missing: {mvp_path}")
    summary["mini_var_constants_verified"] = mvp_consts_checked

    # 3. Rust JNI bridge signatures (Kotlin external fun + Rust lib.rs exports)
    jni_cfg = contract.get("rust_jni_bridge", {})
    jni_path = Path(jni_cfg.get("source_file", ""))
    expected_jni = list(jni_cfg.get("external_functions", []))
    live_jni: list[str] = []
    if jni_path.is_file():
        live_jni = parse_jni_external_funs(jni_path)
        if live_jni != expected_jni:
            missing = sorted(set(expected_jni) - set(live_jni))
            extra = sorted(set(live_jni) - set(expected_jni))
            errors.append(f"Rust JNI Kotlin bridge drift in {jni_path}: missing={missing}, extra={extra}")
    else:
        errors.append(f"Rust JNI bridge source missing: {jni_path}")

    rust_exports: list[str] = []
    if rust_lib.exists():
        rust_exports = parse_rust_jni_exports(rust_lib)
        if set(rust_exports) != set(expected_jni):
            missing = sorted(set(expected_jni) - set(rust_exports))
            extra = sorted(set(rust_exports) - set(expected_jni))
            errors.append(f"Rust JNI lib.rs export drift in {rust_lib}: missing={missing}, extra={extra}")
    else:
        errors.append(f"Rust JNI lib.rs source missing: {rust_lib}")
    summary["jni_functions_verified"] = len(live_jni)
    summary["rust_exports_verified"] = len(rust_exports)

    expected_pyo3 = list(jni_cfg.get("pyo3_exports", []))
    pyo3_exports: list[str] = []
    if rust_lib.exists() and expected_pyo3:
        pyo3_exports = parse_rust_pyo3_exports(rust_lib)
        if set(pyo3_exports) != set(expected_pyo3):
            missing = sorted(set(expected_pyo3) - set(pyo3_exports))
            extra = sorted(set(pyo3_exports) - set(expected_pyo3))
            errors.append(f"Rust PyO3 lib.rs export drift in {rust_lib}: missing={missing}, extra={extra}")
    summary["pyo3_exports_verified"] = len(pyo3_exports)

    # 4. Required model asset files
    required_models = list(contract.get("required_model_assets", []))
    models_verified = 0
    for asset_name in required_models:
        asset_path = models_dir / asset_name
        if not asset_path.is_file() or asset_path.stat().st_size <= 0:
            errors.append(f"Required model asset missing or empty: {asset_path}")
        else:
            models_verified += 1
    summary["model_assets_verified"] = models_verified

    # 5. Hardware sensors
    live_sensors = parse_hardware_sensors(prod_root)
    expected_sensors = [s["type"] for s in contract.get("hardware_inputs", {}).get("android_sensors", [])]
    for s_type in expected_sensors:
        if s_type not in live_sensors:
            errors.append(f"Expected Android sensor missing from production code: {s_type}")
    summary["android_sensors_verified"] = len(live_sensors)
    summary["live_sensors"] = live_sensors

    return errors, summary


def scan_layer4_wiring(
    contract: dict[str, Any],
    prod_root: Path = KT_PROD_ROOT,
    test_root: Path = KT_TEST_ROOT,
    viewmodel_file: Path = VIEWMODEL_FILE,
    strict_wiring: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Layer 4: Scan JumpRopeUiState + ALL 12 Kotlin package data classes for dead/orphan fields."""
    errors: list[str] = []
    clean_prod = {
        p: strip_kt_comments(p.read_text(encoding="utf-8"))
        for p in sorted(prod_root.rglob("*.kt"))
    }
    clean_test = ""
    if test_root.is_dir():
        clean_test = "\n".join(
            strip_kt_comments(p.read_text(encoding="utf-8"))
            for p in sorted(test_root.rglob("*.kt"))
        )

    policy = contract.get("wiring_policy", {})
    known_vm_internal = set(policy.get("known_vm_internal_ui_state_fields", []))
    tracked_debt = set(policy.get("tracked_orphan_debt_fields", []))

    # --- A. JumpRopeUiState wiring audit ---
    ui_dead: list[str] = []
    ui_write_only: list[str] = []
    ui_vm_internal: list[str] = []
    ui_never_updated: list[str] = []
    ui_total = 0

    if viewmodel_file in clean_prod:
        vm_clean = clean_prod[viewmodel_file]
        other_clean = "\n".join(t for p, t in clean_prod.items() if p != viewmodel_file)
        for cls_name, fields, s_idx, e_idx in extract_kotlin_data_classes(vm_clean):
            if cls_name != "JumpRopeUiState":
                continue
            ui_total = len(fields)
            vm_body = vm_clean[:s_idx] + vm_clean[e_idx:]
            for f in fields:
                ext_read = bool(re.search(rf"(?:\.|::){re.escape(f)}\b", other_clean))
                vm_write = bool(re.search(rf"\b{re.escape(f)}\s*=", vm_body))
                vm_read = bool(re.search(rf"(?:\.|::){re.escape(f)}\b", vm_body))
                if not ext_read and not vm_write and not vm_read:
                    ui_dead.append(f)
                elif not ext_read and not vm_read and vm_write:
                    ui_write_only.append(f)
                elif not ext_read and vm_read:
                    ui_vm_internal.append(f)
                elif ext_read and not vm_write:
                    ui_never_updated.append(f)
            break
    else:
        errors.append(f"ViewModel source missing for Layer 4 UI state audit: {viewmodel_file}")

    for f in ui_dead:
        errors.append(f"Layer 4 JumpRopeUiState DEAD field (never read/written): {f}")
    for f in ui_write_only:
        errors.append(f"Layer 4 JumpRopeUiState WRITE_ONLY field (never read): {f}")
    for f in ui_never_updated:
        errors.append(f"Layer 4 JumpRopeUiState NEVER_UPDATED field (default only): {f}")
    new_vm_internal = sorted(set(ui_vm_internal) - known_vm_internal)
    for f in new_vm_internal:
        errors.append(f"Layer 4 JumpRopeUiState new VM_INTERNAL_ONLY field (not read in UI): {f}")

    # --- B. Full 12-package Kotlin data classes wiring audit (BS-01 + BS-02) ---
    total_dc = 0
    total_fields = 0
    test_only_fields: list[str] = []
    unread_fields: list[str] = []

    for p, same_text in clean_prod.items():
        rel = str(p.relative_to(prod_root)).replace("\\", "/")
        other_prod = "\n".join(t for q, t in clean_prod.items() if q != p)
        for cls_name, fields, s_idx, e_idx in extract_kotlin_data_classes(same_text):
            if cls_name == "JumpRopeUiState":
                continue
            total_dc += 1
            total_fields += len(fields)
            same_outside = same_text[:s_idx] + same_text[e_idx:]
            for f in fields:
                # Tightened property-access + destructuring pattern (BS-02)
                prop_pat = rf"(?:\.|::){re.escape(f)}\b|\bval\s*\([^)]*\b{re.escape(f)}\b"
                ext_ref = bool(re.search(prop_pat, other_prod))
                same_dot = bool(re.search(prop_pat, same_outside))
                if not ext_ref and not same_dot:
                    fq_name = f"{rel}::{cls_name}.{f}"
                    if clean_test and re.search(rf"\b{re.escape(f)}\b", clean_test):
                        test_only_fields.append(fq_name)
                    else:
                        unread_fields.append(fq_name)

    new_orphans = sorted(set(unread_fields) - tracked_debt)
    resolved_debt = sorted(tracked_debt - set(unread_fields))
    for fq in new_orphans:
        errors.append(f"Layer 4 NEW orphan data-class field (0 prod & 0 test reads): {fq}")
    if strict_wiring:
        for fq in sorted(set(unread_fields) & tracked_debt):
            errors.append(f"Layer 4 strict-wiring tracked orphan debt: {fq}")

    report = {
        "ui_state": {
            "total_fields": ui_total,
            "wired_ui_fields": ui_total - len(ui_dead) - len(ui_write_only) - len(ui_vm_internal) - len(ui_never_updated),
            "dead": ui_dead,
            "write_only": ui_write_only,
            "vm_internal_only": ui_vm_internal,
            "never_updated": ui_never_updated,
        },
        "ai_video_structs": {
            "data_classes": total_dc,
            "total_fields": total_fields,
            "wired_prod_fields": total_fields - len(test_only_fields) - len(unread_fields),
            "test_only_fields": test_only_fields,
            "unread_anywhere_fields": unread_fields,
            "new_orphan_fields": new_orphans,
            "resolved_debt_fields": resolved_debt,
        },
    }
    return errors, report


def _verify_layer_artifacts(layer_cfg: dict[str, Any]) -> str:
    """Verify declared Layer 2/3 test and fixture files exist and are non-empty."""
    status = layer_cfg.get("status", "PLANNED_WAVE_4A")
    required_files = layer_cfg.get("required_files", [])
    if not required_files:
        return status
    for rel in required_files:
        p = Path(rel)
        if not p.is_file() or p.stat().st_size <= 0:
            return "FAIL"
    return status


def compute_min_section_readiness(
    contract: dict[str, Any],
    layer1_errors: list[str],
    layer4_errors: list[str],
    wiring_report: dict[str, Any],
) -> dict[str, Any]:
    """Compute Min-Section Readiness (weakest-pillar rule) across Layers 1-4."""
    layers_cfg = contract.get("readiness_layers", {})
    pillars = {
        "layer_1_schema_contract": "PASS" if not layer1_errors else "FAIL",
        "layer_2_numerical_parity": _verify_layer_artifacts(layers_cfg.get("layer_2_numerical_parity", {})),
        "layer_3_boundary_fuzz": _verify_layer_artifacts(layers_cfg.get("layer_3_boundary_fuzz", {})),
        "layer_4_pipe_wiring": (
            "FAIL"
            if layer4_errors
            else (
                "PASS_WITH_TRACKED_DEBT"
                if wiring_report["ai_video_structs"]["unread_anywhere_fields"]
                else "PASS"
            )
        ),
    }
    rank = {
        "FAIL": 0,
        "PLANNED_WAVE_4A": 1,
        "PASS_WITH_TRACKED_DEBT": 2,
        "ENFORCED_IN_JVM_TESTS": 3,
        "PASS": 4,
    }
    weakest = min(pillars.items(), key=lambda kv: rank.get(kv[1], 1))
    return {
        "pillars": pillars,
        "weakest_pillar": weakest[0],
        "overall_status": weakest[1],
    }


def render_contract_map_markdown(
    contract: dict[str, Any],
    layer1_summary: dict[str, Any],
    wiring_report: dict[str, Any],
    readiness: dict[str, Any],
) -> str:
    """Render `.agent/memory/AI_IO_CONTRACT_MAP.md` deterministically from live scan."""
    lines: list[str] = [
        "# Jumpvex AI I/O Contract & Pipe Wiring Map",
        "",
        "Auto-generated by `python3 .agent/scripts/verify_schema_parity.py --write-map` from `.agent/memory/ai_io_contract.json` and live source code. Do not hand-edit.",
        "",
        "## 1. Min-Section Readiness (4-Layer Industrial Edge Contract)",
        "",
        "| Layer | Pillar | Status |",
        "| --- | --- | --- |",
        f"| Layer 1 | Single-Source Schema & Bounds Contract | `{readiness['pillars']['layer_1_schema_contract']}` |",
        f"| Layer 2 | Golden-Vector Numerical Parity (Python vs Kotlin) | `{readiness['pillars']['layer_2_numerical_parity']}` |",
        f"| Layer 3 | Schema-Driven Synthetic Boundary Fuzz (JUnit) | `{readiness['pillars']['layer_3_boundary_fuzz']}` |",
        f"| Layer 4 | Full 12-Package Pipe Wiring & Dead-Field Ratchet | `{readiness['pillars']['layer_4_pipe_wiring']}` |",
        "",
        f"- **Weakest Pillar (Min-Section Readiness):** `{readiness['weakest_pillar']}` (`{readiness['overall_status']}`)",
        f"- **Layer 1 Verified:** {layer1_summary['channels_verified']} JVF8 channels ({layer1_summary['bounds_verified']} Kotlin + {layer1_summary['python_bounds_verified']} Python clamp bounds), {layer1_summary['mini_var_constants_verified']} Mini-VAR constants, {layer1_summary['jni_functions_verified']} Kotlin JNI / {layer1_summary['rust_exports_verified']} Rust JNI / {layer1_summary.get('pyo3_exports_verified', 0)} PyO3 exports, {layer1_summary['model_assets_verified']} model assets, {layer1_summary['android_sensors_verified']} Android hardware sensors.",
        "",
        "## 2. Hardware Input Pipes (Sensor -> AI)",
        "",
        "| Sensor / Pipe | Kotlin Source Files |",
        "| --- | --- |",
    ]
    for s_type, srcs in layer1_summary.get("live_sensors", {}).items():
        lines.append(f"| `{s_type}` | {', '.join(f'`{s}`' for s in srcs)} |")
    for pipe in contract.get("hardware_inputs", {}).get("camera_and_audio_pipes", []):
        srcs = ", ".join(f"`{s}`" for s in pipe["sources"])
        lines.append(f"| {pipe['name']} | {srcs} |")

    lines.extend([
        "",
        "## 3. 24-Channel `JVF8` Feature Contract (Kotlin <-> Python)",
        "",
        "| Ch | Name | Unit | Min | Max | Fallback | Source | Formula / Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for ch in contract.get("jvf8_channels", []):
        lines.append(
            f"| {ch['index']} | `{ch['name']}` | `{ch['unit']}` | {ch['min']} | {ch['max']} | {ch['missing_fallback']} | `{ch['source']}` | {ch['notes']} |"
        )

    lines.extend([
        "",
        "## 4. Mini-VAR Panel, Rust JNI Bridge & Model Assets",
        "",
        "### Mini-VAR Constants (`ai/temporal/MiniVarPanel.kt`)",
        "",
        "| Constant | Contract Value |",
        "| --- | --- |",
    ])
    for k, v in contract.get("mini_var_panel", {}).get("constants", {}).items():
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend([
        "",
        "### Rust JNI Bridge (`nativebridge/JumpvexNativeBridge.kt` <-> `app/src/main/rust/src/*.rs`)",
        "",
    ])
    for fn in contract.get("rust_jni_bridge", {}).get("external_functions", []):
        lines.append(f"- `{fn}`")

    pyo3_list = contract.get("rust_jni_bridge", {}).get("pyo3_exports", [])
    if pyo3_list:
        lines.extend([
            "",
            "### Rust PyO3 Exports (`app/src/main/rust/src/*.rs` -> `jumpvex_core`)",
            "",
        ])
        for fn in pyo3_list:
            lines.append(f"- `{fn}`")

    lines.extend([
        "",
        "### Required Model Assets (`app/src/main/assets/models/`)",
        "",
    ])
    for asset in contract.get("required_model_assets", []):
        lines.append(f"- `{asset}`")

    ui = wiring_report["ui_state"]
    av = wiring_report["ai_video_structs"]
    lines.extend([
        "",
        "## 5. Layer 4 Full 12-Package Pipe Wiring & Dead-Field Audit",
        "",
        f"- **`JumpRopeUiState` ({ui['total_fields']} fields):** {ui['wired_ui_fields']} wired to UI, {len(ui['vm_internal_only'])} VM-internal (`{', '.join(ui['vm_internal_only'])}`), {len(ui['dead'])} dead, {len(ui['write_only'])} write-only, {len(ui['never_updated'])} never-updated.",
        f"- **All 12 Packages `data class` Outputs ({av['data_classes']} structs, {av['total_fields']} fields):** {av['wired_prod_fields']} actively read in prod, {len(av['test_only_fields'])} diagnostic/test-only, {len(av['unread_anywhere_fields'])} tracked orphan debt, {len(av['new_orphan_fields'])} new regressions.",
        "",
        "### Tracked Orphan Debt Fields (0 prod reads, 0 test reads — Burn Down in Waves 4B/5/7/8)",
        "",
    ])
    for fq in av["unread_anywhere_fields"]:
        lines.append(f"- `{fq}`")

    lines.extend([
        "",
        "### Diagnostic / Unit-Test-Only Fields (0 prod reads, verified in `app/src/test/`)",
        "",
    ])
    for fq in av["test_only_fields"]:
        lines.append(f"- `{fq}`")
    lines.append("")
    return "\n".join(lines)



MODEL_META_FILE = Path(__file__).resolve().parents[2] / "app/src/main/assets/models/model_meta.json"
TEMPORAL_CORE_FILE = Path(__file__).resolve().parents[2] / "app/src/main/java/com/jumpropeai/ai/temporal/TemporalCore.kt"
MODEL_META_INFO_ONLY_KEYS = {"experiment_id", "studio_arch", "live_arch", "notes", "exported_at", "git_sha"}


def verify_model_meta_key_parity(errors: list[str]) -> int:
    """[SIG-13] Ensure every active runtime key in model_meta.json is parsed by ModelCalibrationMeta.fromJson()."""
    if not MODEL_META_FILE.is_file() or not TEMPORAL_CORE_FILE.is_file():
        return 0
    try:
        meta = json.loads(MODEL_META_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"model_meta.json invalid JSON: {exc}")
        return 0
    tc_text = TEMPORAL_CORE_FILE.read_text(encoding="utf-8")
    checked = 0
    for key in sorted(meta.keys()):
        if key in MODEL_META_INFO_ONLY_KEYS or isinstance(meta[key], (dict, list)):
            continue
        checked += 1
        if f'"{key}"' not in tc_text:
            errors.append(
                f"model_meta.json runtime key '{key}' is NOT parsed in TemporalCore.kt (silent calibration drift)"
            )
    return checked


ALLOWED_HARVEST_WORKFLOWS = {"harvest-4ref-hn-wave3-swarm.yml"}
ALLOWED_EXTRA_MERGERS = {"kaggle_merge_extra_train_master.py"}
ALLOWED_ROOT_DIRS = {".agent", ".git", ".github", "app", "docs", "gradle", "training"}
IGNORED_LOCAL_ROOT_DIRS = {".gradle", ".idea", ".venv", ".pytest_cache", "build", "__pycache__"}
FORBIDDEN_ROOT_EXTS = {".py", ".sh", ".txt", ".zip", ".bundle", ".patch", ".log", ".tmp"}
SCRATCH_FILE_RE = re.compile(
    r"(^|_)(copy|bak|backup|tmp|temp|scratch|old|draft)\d*\.(py|sh|kt|rs|yml|yaml)$",
    re.IGNORECASE,
)
VERSIONED_FILENAME_RE = re.compile(r"(?:^|_)(?:v\d+|jvf\d+)(?:_|\.)", re.IGNORECASE)
VERSIONED_SOURCE_EXTS = {".rs", ".kt", ".py"}
VERSIONED_SCAN_SKIP_DIRS = {".git", ".gradle", ".idea", ".venv", "__pycache__", "build", "target"}
# Frozen legacy allowlist seeded strictly from clean origin/main (08870f3) git ls-files.
# Never add new entries; remove entries as legacy files are retired.
LEGACY_VERSIONED_FILE_ALLOWLIST = {
    ".agent/scripts/generate_jvf8_golden_vectors.py",
    "training/vm_pipeline/jgt_v13_var_3referee_panel.py",
    "training/vm_pipeline/jgt_v13_var_4referee_panel.py",
    "training/vm_pipeline/tests/test_jgt_v13_var_4referee_panel.py",
    "training/vm_pipeline/tests/test_jgt_v13_var_panel.py",
    "training/vm_pipeline/tests/test_parallel_v20.py",
    "training/vm_pipeline/tests/test_train_v20.py",
    "training/vm_pipeline/tests/test_v19_pipeline.py",
    "training/vm_pipeline/tests/test_v20_audit_parity.py",
    "training/vm_pipeline/tests/test_v22_moderntcn.py",
    "training/vm_pipeline/tests/test_xray_oof_v2.py",
    "training/vm_pipeline/train_v18.py",
    "training/vm_pipeline/train_v20.py",
}
# Temporary ratchet allowlist for pre-existing ui/ -> JumpvexNativeBridge imports. Clear in Shot 3.
TEMP_UI_NATIVE_BRIDGE_ALLOWLIST = {
    "app/src/main/java/com/jumpropeai/ui/JumpRopeViewModel.kt",
    "app/src/main/java/com/jumpropeai/ui/shared/PoseRenderSmoother.kt",
}


def check_repo_sprawl(repo_root: Path = Path(".")) -> list[str]:
    """Deterministic Layer-2 Anti-Sprawl Gate (root sprawl, scratch copies, versionless ratchet, & ui/ layer guard)."""
    sprawl_errors: list[str] = []
    if not (repo_root / "AGENTS.md").is_file():
        sprawl_errors.append("Anti-sprawl gate: root AGENTS.md entrypoint map is missing")

    if repo_root.is_dir():
        for entry in sorted(repo_root.iterdir()):
            if entry.is_dir():
                if entry.name not in ALLOWED_ROOT_DIRS and entry.name not in IGNORED_LOCAL_ROOT_DIRS:
                    sprawl_errors.append(
                        f"Anti-sprawl gate: unapproved top-level directory '{entry.name}/' "
                        f"(place files inside existing tracked directories instead)"
                    )
            elif entry.is_file() and entry.suffix.lower() in FORBIDDEN_ROOT_EXTS:
                sprawl_errors.append(
                    f"Anti-sprawl gate: stray root-level file '{entry.name}' is forbidden "
                    f"(do not drop scripts, patches, logs, or archives in repo root)"
                )

    for rel_dir in (".agent/scripts", "training/vm_pipeline", ".github/workflows"):
        scan_dir = repo_root / rel_dir
        if scan_dir.is_dir():
            for fpath in sorted(scan_dir.iterdir()):
                if fpath.is_file() and SCRATCH_FILE_RE.search(fpath.name):
                    sprawl_errors.append(
                        f"Anti-sprawl gate: scratch/copy file '{rel_dir}/{fpath.name}' is forbidden "
                        f"(edit existing module in-place instead of creating backup/copy files)"
                    )

    wf_dir = repo_root / ".github/workflows"
    if wf_dir.is_dir():
        for wf in sorted(wf_dir.glob("harvest-*.yml")):
            if wf.name not in ALLOWED_HARVEST_WORKFLOWS:
                sprawl_errors.append(
                    f"Anti-sprawl gate: unapproved harvest workflow '.github/workflows/{wf.name}' "
                    f"(parameterize harvest-4ref-hn-wave3-swarm.yml with --profile instead)"
                )
        for wf in sorted(wf_dir.glob("merge-*extra*.yml")):
            sprawl_errors.append(
                f"Anti-sprawl gate: unapproved duplicate merge workflow '.github/workflows/{wf.name}'"
            )

    vm_dir = repo_root / "training/vm_pipeline"
    if vm_dir.is_dir():
        for py in sorted(vm_dir.glob("colab_cli_exp*.py")):
            sprawl_errors.append(
                f"Anti-sprawl gate: per-experiment runner 'training/vm_pipeline/{py.name}' is forbidden "
                f"(use jvx_train_runner.py --exp-id instead)"
            )
        for py in sorted(vm_dir.glob("*merge*extra*master*.py")):
            if py.name not in ALLOWED_EXTRA_MERGERS:
                sprawl_errors.append(
                    f"Anti-sprawl gate: duplicate extra-train merger 'training/vm_pipeline/{py.name}' "
                    f"(extend kaggle_merge_extra_train_master.py instead)"
                )

    # Fitness Function 1: Versionless Filename Ratchet (*.rs, *.kt, *.py)
    for top_dir in (".agent", "app", "training"):
        base_dir = repo_root / top_dir
        if not base_dir.is_dir():
            continue
        for cur_root, dirnames, filenames in os.walk(base_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in VERSIONED_SCAN_SKIP_DIRS)
            cur_path = Path(cur_root)
            for fname in sorted(filenames):
                if Path(fname).suffix.lower() not in VERSIONED_SOURCE_EXTS:
                    continue
                rel_str = "/".join((cur_path / fname).relative_to(repo_root).parts)
                if VERSIONED_FILENAME_RE.search(fname) and rel_str not in LEGACY_VERSIONED_FILE_ALLOWLIST:
                    sprawl_errors.append(
                        f"Versionless filename ratchet: '{rel_str}' contains a version token "
                        f"(use timeless domain-based filenames instead)"
                    )

    # Fitness Function 3: Kotlin ui/ layer isolation guard (no direct JumpvexNativeBridge imports)
    ui_dir = repo_root / "app/src/main/java/com/jumpropeai/ui"
    if ui_dir.is_dir():
        for kt_file in sorted(ui_dir.rglob("*.kt")):
            rel_str = "/".join(kt_file.relative_to(repo_root).parts)
            if rel_str in TEMP_UI_NATIVE_BRIDGE_ALLOWLIST:
                continue
            clean = strip_kt_comments(kt_file.read_text(encoding="utf-8"))
            if re.search(r"\bJumpvexNativeBridge\b", clean):
                sprawl_errors.append(
                    f"Kotlin ui/ layer guard: '{rel_str}' directly references JumpvexNativeBridge "
                    f"(route native calls through engine/data layer)"
                )

    return sprawl_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jumpvex Industrial Edge I/O Contract Verifier (Layers 1-4)")
    parser.add_argument("--write-map", action="store_true", help="Regenerate .agent/memory/AI_IO_CONTRACT_MAP.md")
    parser.add_argument("--check-map", action="store_true", help="Fail if .agent/memory/AI_IO_CONTRACT_MAP.md is stale")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON summary")
    parser.add_argument("--strict-wiring", action="store_true", help="Fail on tracked baseline orphan debt fields")
    parser.add_argument("--check-sprawl", action="store_true", help="Fail if forbidden per-exp runner or harvest/merger sprawl exists")
    args = parser.parse_args(argv if argv is not None else [])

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

    # Backward-compatible fast path ONLY for tiny mocked unit tests (e.g., 1-channel mock).
    # BS-05: Never bypass Layer 1/4 when kt_num >= 4 (e.g., 25-ch schema drift MUST fail Layer 1).
    if not CONTRACT_FILE.is_file() or kt_num < 4:
        print(f"SCHEMA PARITY PASS ({kt_num} channel names/order aligned; metadata only)")
        print("NUMERICAL TRANSFORM PARITY NOT CHECKED: run paired Kotlin/Python golden-vector tests for changed transforms.")
        return 0

    contract = json.loads(CONTRACT_FILE.read_text(encoding="utf-8"))
    layer1_errors, layer1_summary = validate_layer1_contract(contract, kt_names)
    layer4_errors, wiring_report = scan_layer4_wiring(contract, strict_wiring=args.strict_wiring)
    readiness = compute_min_section_readiness(contract, layer1_errors, layer4_errors, wiring_report)

    rendered_map = render_contract_map_markdown(contract, layer1_summary, wiring_report, readiness)
    map_errors: list[str] = []
    if args.check_map:
        if not CONTRACT_MAP_FILE.is_file() or CONTRACT_MAP_FILE.read_text(encoding="utf-8") != rendered_map:
            map_errors.append(
                f"Stale contract map: {CONTRACT_MAP_FILE} differs from live scan (run with --write-map)"
            )

    layer23_errors: list[str] = []
    if readiness["pillars"]["layer_2_numerical_parity"] == "FAIL":
        layer23_errors.append("Layer 2 numerical parity test/fixture missing or empty")
    if readiness["pillars"]["layer_3_boundary_fuzz"] == "FAIL":
        layer23_errors.append("Layer 3 boundary fuzz test missing or empty")

    sprawl_errors = check_repo_sprawl(Path(".")) if args.check_sprawl else []
    all_errors = [*layer1_errors, *layer4_errors, *layer23_errors, *map_errors, *sprawl_errors]
    if args.write_map and not layer1_errors:
        CONTRACT_MAP_FILE.write_text(rendered_map, encoding="utf-8")

    if args.json:
        print(json.dumps({
            "status": "PASS" if not all_errors else "FAIL",
            "errors": all_errors,
            "layer1": layer1_summary,
            "layer4": wiring_report,
            "min_section_readiness": readiness,
        }, indent=2))
        return 1 if all_errors else 0

    if all_errors:
        print("SCHEMA PARITY FAIL:")
        for e in all_errors:
            print(f"  - {e}")
        return 1

    ui = wiring_report["ui_state"]
    av = wiring_report["ai_video_structs"]
    print(
        f"SCHEMA PARITY PASS ({kt_num} JVF8 channels + {layer1_summary['bounds_verified']} Kt/{layer1_summary['python_bounds_verified']} Py bounds + "
        f"{layer1_summary['mini_var_constants_verified']} Mini-VAR consts + "
        f"{layer1_summary['jni_functions_verified']}/{layer1_summary['rust_exports_verified']} Rust JNI + "
        f"{layer1_summary.get('pyo3_exports_verified', 0)} PyO3 + "
        f"{layer1_summary['model_assets_verified']} model assets + "
        f"{layer1_summary['android_sensors_verified']} Android sensors aligned)"
    )
    print(
        f"LAYER 4 WIRING PASS: JumpRopeUiState={ui['wired_ui_fields']}/{ui['total_fields']} UI-wired "
        f"(0 dead/write-only), All-12-Pkg={av['wired_prod_fields']}/{av['total_fields']} prod-wired "
        f"({len(av['test_only_fields'])} test-only, {len(av['unread_anywhere_fields'])} tracked debt, 0 new orphans)"
    )
    if av["resolved_debt_fields"]:
        print(
            f"RATCHET NOTICE: {len(av['resolved_debt_fields'])} tracked debt field(s) resolved — "
            f"remove from ai_io_contract.json to tighten ratchet: {av['resolved_debt_fields']}"
        )
    print(
        f"MIN-SECTION READINESS: weakest={readiness['weakest_pillar']} ({readiness['overall_status']}) | "
        f"L1={readiness['pillars']['layer_1_schema_contract']} "
        f"L2={readiness['pillars']['layer_2_numerical_parity']} "
        f"L3={readiness['pillars']['layer_3_boundary_fuzz']} "
        f"L4={readiness['pillars']['layer_4_pipe_wiring']}"
    )
    if args.write_map:
        print(f"CONTRACT MAP UPDATED: {CONTRACT_MAP_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

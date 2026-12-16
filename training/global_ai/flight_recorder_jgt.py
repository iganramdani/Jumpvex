#!/usr/bin/env python3
"""Zero-Trust MLOps Flight Recorder for Jumpvex Global Teacher (JGT).

Strictly isolated from Mobile AI (`training/experiments/runs/` and `TRAINING_LOG.md`).
Features:
- Immutable per-run JSON ledger under `training/global_ai/runs/<run_id>.json`.
- Native raw Kaggle/Colab log parser (supports JGT-v5 and JGT-v6 dual Zero-Leakage /
  v3-Parity scoreboards, per-fold curves, TIER-1 auto-accept, runtime, and Top-12 hardest videos).
- Built-in Zero-Trust Sanity & Leakage Auditor (flags softplus collapse, missing Zero-Leakage
  metrics, weak hypotheses, and champion regressions).
- Dual Diff Engine comparing every run against both `parent_run_id` and the All-Time Champion,
  including per-video hardest-video delta tracking.
- Compact `run_digest.json` generator (~3 KB) for 4-stage Full-Skill Subagent forensic audits.
- Deterministic multi-view `.agent/memory/JGT_TRAINING_LOG.md` generator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via PID-scoped temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

DEFAULT_RUNS_DIR = Path("training/global_ai/runs")
DEFAULT_MD_OUT = Path(".agent/memory/JGT_TRAINING_LOG.md")
DEFAULT_CONFIG = Path("training/global_ai/configs/active_config.json")


def git_rev_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def compute_config_sha256(cfg: dict[str, Any]) -> str:
    payload = {
        "architecture": cfg.get("architecture", {}),
        "physics_prior": cfg.get("physics_prior", {}),
        "training": cfg.get("training", {}),
        "data": cfg.get("data", {}),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _unwrap_kaggle_json_log(raw_text: str) -> str:
    """If raw_text is a Kaggle JSON log stream list, concatenate all data entries."""
    stripped = raw_text.strip()
    if stripped.startswith("["):
        try:
            items = json.loads(stripped)
            if isinstance(items, list):
                return "".join(str(it.get("data", "")) for it in items if isinstance(it, dict))
        except Exception:
            pass
    return raw_text


def parse_jgt_raw_log(raw_text: str) -> dict[str, Any]:
    """Parse JGT-v5 or JGT-v6 raw Kaggle/Colab log text into structured telemetry."""
    text = _unwrap_kaggle_json_log(raw_text)
    out: dict[str, Any] = {
        "detected_version": None,
        "mode": None,
        "zero_leakage": {},
        "v3_parity": {},
        "backbones": {},
        "folds": {},
        "tier1": {},
        "hardest_videos": [],
        "runtime_sec": None,
        "negatives_count": None,
        "positives_count": None,
        "neg_fp": None,
    }

    m_hdr = re.search(r"JGT-(v[0-9]+(?:\.[0-9]+)?)\s*\[([A-Z0-9_]+)\]", text)
    if m_hdr:
        out["detected_version"] = m_hdr.group(1)
        out["mode"] = m_hdr.group(2)

    m_cache = re.search(r"Positives=(\d+)\s*\|\s*Negatives=(\d+)", text)
    if m_cache:
        out["positives_count"] = int(m_cache.group(1))
        out["negatives_count"] = int(m_cache.group(2))
    else:
        m_bench = re.search(r"Pure Freestyle Benchmark:\s*(\d+)\s+positives", text)
        if m_bench:
            out["positives_count"] = int(m_bench.group(1))

    # Per-fold extraction (v6 dual ZeroLeak/v3-Parity format and v5 single format)
    for m in re.finditer(
        r"\[GPU-(\d+)\s+([^\]]+)\]\s+Fold\s+(\d+)\s*\|\s*ZeroLeak=([0-9.]+)%\s*\|\s*v3-Parity=([0-9.]+)%",
        text,
    ):
        tag = m.group(2).strip()
        fold = int(m.group(3))
        out["folds"].setdefault(tag, {})[f"fold_{fold}"] = {
            "zero_leak_strict_acc": float(m.group(4)),
            "v3_parity_strict_acc": float(m.group(5)),
        }

    for m in re.finditer(
        r"\[GPU-(\d+)\s+([^\]]+)\]\s+Fold\s+(\d+)\s+OOF\s+StrictAcc\s*=\s*([0-9.]+)%",
        text,
    ):
        tag = m.group(2).strip()
        fold = int(m.group(3))
        out["folds"].setdefault(tag, {})[f"fold_{fold}"] = {
            "v3_parity_strict_acc": float(m.group(4)),
        }

    # Section-aware scoreboard parsing (v6 Zero-Leakage vs v3-Parity, and v5 flat scoreboard)
    section = "flat"
    for line in text.splitlines():
        s = line.strip()
        if "Zero-Leakage Final-Epoch OOF" in s:
            section = "zero_leakage"
            continue
        if "v3-Parity Best-Epoch OOF" in s:
            section = "v3_parity"
            continue
        if s.startswith("TIER-1 Auto-Accept"):
            m_t1 = re.search(
                r"TIER-1 Auto-Accept\s*\(\s*(\d+)/(\d+)\s+videos\)\s*:\s*StrictAcc\s*=\s*([0-9.]+)%\s*\|\s*MAE\s*=\s*([0-9.]+)",
                s,
            )
            if m_t1:
                out["tier1"] = {
                    "accepted_videos": int(m_t1.group(1)),
                    "total_videos": int(m_t1.group(2)),
                    "strict_acc": float(m_t1.group(3)),
                    "mae": float(m_t1.group(4)),
                }
            section = "flat"
            continue
        if s.startswith("==="):
            if section in ("zero_leakage", "v3_parity"):
                section = "flat"
            continue

        m_row = re.match(
            r"^(.+?)\s*:\s*StrictAcc\s*=\s*([0-9.]+)%\s*\|\s*MAE\s*=\s*([0-9.]+)\s+jumps",
            s,
        )
        if m_row:
            lbl = m_row.group(1).strip()
            if lbl.startswith("Baseline JGT-v3"):
                continue
            entry = {"strict_acc": float(m_row.group(2)), "mae": float(m_row.group(3))}
            if section == "zero_leakage":
                out["zero_leakage"][lbl] = entry
            elif section == "v3_parity":
                out["v3_parity"][lbl] = entry
            else:
                out["backbones"][lbl] = entry

    # Top hardest videos (supports v5 and v6 formats)
    for m in re.finditer(
        r"^\s*([A-Za-z0-9_\-]+)\s*\|\s*GT=\s*(\d+)\s*\|\s*v[0-9]+=\s*([0-9.]+)\s*\|\s*(?:YL|YOLO)=\s*([0-9.]+)\s*\|\s*MP=\s*([0-9.]+)\s*\|\s*err=\s*([0-9.]+)",
        text,
        re.MULTILINE,
    ):
        out["hardest_videos"].append({
            "video_id": m.group(1),
            "gt": int(m.group(2)),
            "pred": float(m.group(3)),
            "yolo_pred": float(m.group(4)),
            "mp_pred": float(m.group(5)),
            "abs_err": float(m.group(6)),
        })

    m_negfp = re.search(
        r"OOF Hard Negatives\s*\(\s*\d+\s+zero-jump videos\)\s*:\s*Total NegFP\s*=\s*([0-9.]+)",
        text,
    )
    if m_negfp:
        out["neg_fp"] = float(m_negfp.group(1))

    m_rt = re.search(r"Total runtime:\s*([0-9.]+)s", text)
    if m_rt:
        out["runtime_sec"] = float(m_rt.group(1))

    return out


def extract_headline_metrics(parsed: dict[str, Any]) -> dict[str, Any]:
    """Select headline Zero-Leakage and v3-Parity metrics from parsed log telemetry."""
    zl = parsed.get("zero_leakage") or {}
    v3p = parsed.get("v3_parity") or {}
    bb = parsed.get("backbones") or {}

    def _pick_best(bucket: dict[str, dict[str, float]]) -> tuple[str | None, dict[str, float]]:
        if not bucket:
            return None, {}
        best_lbl = max(bucket.keys(), key=lambda k: bucket[k].get("strict_acc", -1.0))
        return best_lbl, bucket[best_lbl]

    zl_lbl, zl_best = _pick_best(zl)
    v3_lbl, v3_best = _pick_best(v3p if v3p else bb)

    # Extract individual backbone scores for comparison matrix
    source_for_bb = v3p if v3p else bb
    yolo_acc = None
    mp_acc = None
    cross_acc = None
    for lbl, vals in source_for_bb.items():
        low = lbl.lower()
        if "yolo" in low and "cross" not in low:
            yolo_acc = vals.get("strict_acc")
        elif "mediapipe" in low and "cross" not in low:
            mp_acc = vals.get("strict_acc")
        elif "50/50" in low or "50% yl" in low:
            cross_acc = vals.get("strict_acc")

    t1 = parsed.get("tier1") or {}
    primary_strict = v3_best.get("strict_acc") if v3_best else zl_best.get("strict_acc")
    primary_mae = v3_best.get("mae") if v3_best else zl_best.get("mae")

    return {
        "strict_acc": primary_strict,
        "mae": primary_mae,
        "winner_label": v3_lbl or zl_lbl,
        "zero_leak_strict_acc": zl_best.get("strict_acc"),
        "zero_leak_mae": zl_best.get("mae"),
        "zero_leak_label": zl_lbl,
        "v3_parity_strict_acc": v3_best.get("strict_acc"),
        "v3_parity_mae": v3_best.get("mae"),
        "v3_parity_label": v3_lbl,
        "yolo_strict_acc": yolo_acc,
        "mp_strict_acc": mp_acc,
        "cross50_strict_acc": cross_acc,
        "tier1_strict_acc": t1.get("strict_acc"),
        "tier1_mae": t1.get("mae"),
        "tier1_videos": t1.get("accepted_videos"),
        "tier1_total": t1.get("total_videos"),
        "neg_fp": parsed.get("neg_fp"),
        "runtime_sec": parsed.get("runtime_sec"),
    }


def load_all_runs(runs_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("*.json")):
            try:
                records.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception as exc:
                print(f"[JGT FlightRecorder] Skipping corrupt JSON {p}: {exc}", file=sys.stderr)
                continue
    records.sort(key=lambda r: (str(r.get("timestamp_utc", "")), str(r.get("run_id", ""))))
    return records


def find_champion(records: list[dict[str, Any]], exclude_run_id: str | None = None) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_acc = -1.0
    for rec in records:
        if exclude_run_id and rec.get("run_id") == exclude_run_id:
            continue
        if rec.get("status") != "COMPLETED":
            continue
        m = rec.get("metrics") or {}
        acc = m.get("strict_acc")
        if isinstance(acc, (int, float)) and float(acc) > best_acc:
            best_acc = float(acc)
            best = rec
    return best


def compute_diff_against(record: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    if not baseline:
        return {}
    cur_m = record.get("metrics") or {}
    base_m = baseline.get("metrics") or {}
    diff: dict[str, Any] = {"baseline_run_id": baseline.get("run_id")}
    for key in ("strict_acc", "zero_leak_strict_acc", "v3_parity_strict_acc", "mae", "tier1_strict_acc", "neg_fp"):
        cv, bv = cur_m.get(key), base_m.get(key)
        if isinstance(cv, (int, float)) and isinstance(bv, (int, float)):
            diff[f"{key}_delta"] = round(float(cv) - float(bv), 4)

    cur_hv = {x["video_id"]: x for x in (record.get("hardest_videos") or []) if "video_id" in x}
    base_hv = {x["video_id"]: x for x in (baseline.get("hardest_videos") or []) if "video_id" in x}
    improved, regressed = [], []
    for vid in sorted(set(cur_hv) & set(base_hv)):
        delta_err = round(float(cur_hv[vid]["abs_err"]) - float(base_hv[vid]["abs_err"]), 2)
        item = {
            "video_id": vid,
            "baseline_err": base_hv[vid]["abs_err"],
            "current_err": cur_hv[vid]["abs_err"],
            "delta_err": delta_err,
        }
        if delta_err < -1.0:
            improved.append(item)
        elif delta_err > 1.0:
            regressed.append(item)
    diff["improved_videos"] = sorted(improved, key=lambda r: r["delta_err"])[:8]
    diff["regressed_videos"] = sorted(regressed, key=lambda r: -r["delta_err"])[:8]
    return diff


def run_sanity_audit(record: dict[str, Any], champion: dict[str, Any] | None) -> list[str]:
    """Zero-Trust automated sanity & leakage flags."""
    flags: list[str] = []
    m = record.get("metrics") or {}
    strict = m.get("strict_acc")
    zl = m.get("zero_leak_strict_acc")
    mae = m.get("mae")
    hyp = str(record.get("hypothesis") or "").strip()

    if len(hyp) < 25:
        flags.append("WEAK_HYPOTHESIS: hypothesis < 25 chars")
    if isinstance(mae, (int, float)) and mae > 100.0:
        flags.append(f"COLLAPSE_ALERT: MAE={mae:.1f} (>100 jumps, check softplus/floor bug)")
    if isinstance(strict, (int, float)) and strict > 0 and zl is None:
        flags.append("LEAKAGE_AUDIT_NOTE: zero_leak_strict_acc not reported (best-epoch only)")
    if champion and isinstance(strict, (int, float)):
        champ_acc = (champion.get("metrics") or {}).get("strict_acc")
        if isinstance(champ_acc, (int, float)):
            if strict > champ_acc:
                flags.append(f"NEW_CHAMPION: +{strict - champ_acc:.2f}% over {champion.get('run_id')}")
            elif strict < champ_acc - 1.0:
                flags.append(f"REGRESSION_VS_CHAMPION: {strict - champ_acc:.2f}% vs {champion.get('run_id')}")
    t1_n = m.get("tier1_videos")
    t1_tot = m.get("tier1_total")
    if isinstance(t1_n, int) and isinstance(t1_tot, int) and t1_tot > 0 and (t1_n / t1_tot) < 0.25:
        flags.append(f"LOW_TIER1_COVERAGE: {t1_n}/{t1_tot} (<25%)")
    return flags


def build_run_digest(
    record: dict[str, Any],
    parent_diff: dict[str, Any],
    champion_diff: dict[str, Any],
) -> dict[str, Any]:
    """Build compact (~3 KB) structured digest for 4-stage Full-Skill Subagent audits."""
    return {
        "run_id": record.get("run_id"),
        "timestamp_utc": record.get("timestamp_utc"),
        "status": record.get("status"),
        "slot": record.get("slot"),
        "mode": record.get("mode"),
        "git_commit": record.get("git_commit"),
        "experiment_id": record.get("experiment_id"),
        "parent_run_id": record.get("parent_run_id"),
        "config_sha256": record.get("config_sha256"),
        "metrics": record.get("metrics") or {},
        "sanity_flags": record.get("sanity_flags") or [],
        "parent_diff": parent_diff,
        "champion_diff": champion_diff,
        "folds": record.get("folds") or {},
        "top_hardest_videos": (record.get("hardest_videos") or [])[:12],
    }


def rebuild_jgt_training_log(runs_dir: Path, md_out: Path) -> int:
    """Deterministically rebuild `.agent/memory/JGT_TRAINING_LOG.md` from `runs/*.json`."""
    md_out.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = None
    if fcntl is not None:
        lock_path = md_out.with_name(f".{md_out.name}.lock")
        lock_fh = lock_path.open("a+", encoding="utf-8")
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    try:
        return _rebuild_jgt_training_log_unlocked(runs_dir, md_out)
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fh.close()


def _rebuild_jgt_training_log_unlocked(runs_dir: Path, md_out: Path) -> int:
    records = load_all_runs(runs_dir)
    champ = find_champion(records)

    lines = [
        "# Jumpvex Global Teacher (JGT) Training Ledger (Auto-Generated -- Do Not Edit Manually)",
        "",
        "> **ZERO-TRUST GOVERNANCE NOTICE:** Every Global AI (JGT) experiment (`COMPLETED`, `FAILED`, or `ABORTED`) is permanently archived in `training/global_ai/runs/*.json` and deterministically rendered here by `flight_recorder_jgt.py`. Strictly isolated from Mobile AI (`TRAINING_LOG.md`).",
        "",
    ]

    if champ:
        cm = champ.get("metrics") or {}
        c_acc = cm.get("strict_acc")
        c_mae = cm.get("mae")
        c_t1 = (
            f"{cm['tier1_strict_acc']:.2f}% ({cm.get('tier1_videos', '?')}/{cm.get('tier1_total', '?')})"
            if isinstance(cm.get("tier1_strict_acc"), (int, float))
            else "-"
        )
        lines.extend([
            "## All-Time Global Teacher Champion",
            "",
            f"- **Champion Run:** `{champ.get('run_id')}` (`{champ.get('experiment_id', '-')}`, commit `{champ.get('git_commit', '-')}`)",
            f"- **Benchmark (61 PF Videos, GT=3106):** StrictAcc = **{c_acc:.2f}%** | MAE = **{c_mae:.2f} jumps** | TIER-1 = **{c_t1}**"
            if isinstance(c_acc, (int, float)) and isinstance(c_mae, (int, float))
            else f"- **Champion Run:** `{champ.get('run_id')}`",
            "",
        ])

    lines.extend([
        "## Experiment Ledger",
        "",
        "| UTC Date | Run ID | Slot / Mode | Status | Commit | StrictAcc (v3-Par / ZeroLeak) | MAE | TIER-1 | Delta vs Champ | Top Hardest (err) | Hypothesis / Notes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])

    champ_acc = (champ.get("metrics") or {}).get("strict_acc") if champ else None
    hardest_counter: Counter[str] = Counter()
    hardest_latest: dict[str, dict[str, Any]] = {}

    for rec in records:
        ts = str(rec.get("timestamp_utc", ""))[:16].replace("T", " ") or "-"
        run_id = rec.get("run_id", "-")
        slot_mode = f"{rec.get('slot') or '-'}/{rec.get('mode') or '-'}"
        status = rec.get("status", "UNKNOWN")
        commit = rec.get("git_commit", "-")
        m = rec.get("metrics") or {}

        s_main = m.get("strict_acc")
        s_zl = m.get("zero_leak_strict_acc")
        if isinstance(s_main, (int, float)) and isinstance(s_zl, (int, float)):
            acc_str = f"**{s_main:.2f}%** / {s_zl:.2f}%"
        elif isinstance(s_main, (int, float)):
            acc_str = f"**{s_main:.2f}%** / -"
        else:
            acc_str = "-"

        mae_str = f"{m['mae']:.2f}" if isinstance(m.get("mae"), (int, float)) else "-"
        if isinstance(m.get("tier1_strict_acc"), (int, float)):
            t1_str = f"{m['tier1_strict_acc']:.1f}% ({m.get('tier1_videos', '?')}/{m.get('tier1_total', '?')})"
        else:
            t1_str = "-"

        if isinstance(s_main, (int, float)) and isinstance(champ_acc, (int, float)):
            delta = s_main - champ_acc
            delta_str = "CHAMP" if abs(delta) < 1e-6 else f"{delta:+.2f}%"
        else:
            delta_str = "-"

        hvs = rec.get("hardest_videos") or []
        for hv in hvs[:6]:
            vid = hv.get("video_id")
            if vid:
                hardest_counter[vid] += 1
                hardest_latest[vid] = hv
        hv_str = ", ".join(f"{h['video_id'][-10:]}:{h['abs_err']:.0f}" for h in hvs[:2]) or "-"

        hyp = str(rec.get("hypothesis") or rec.get("notes") or "-").replace("|", "/").replace("\n", " ").strip()
        if len(hyp) > 130:
            hyp = hyp[:127] + "..."

        lines.append(
            f"| {ts} | `{run_id}` | `{slot_mode}` | `{status}` | `{commit}` | "
            f"{acc_str} | {mae_str} | {t1_str} | {delta_str} | {hv_str} | {hyp} |"
        )

    # Backbone comparison matrix (for runs that logged YOLO vs MediaPipe)
    bb_rows = [
        r for r in records
        if isinstance((r.get("metrics") or {}).get("yolo_strict_acc"), (int, float))
        or isinstance((r.get("metrics") or {}).get("mp_strict_acc"), (int, float))
    ]
    if bb_rows:
        lines.extend([
            "",
            "## Cross-Backbone Matrix (YOLO11x-Pose vs MediaPipe)",
            "",
            "| Run ID | Mode | YOLO11x-Pose | MediaPipe | Cross 50/50 | Runtime |",
            "|---|---|---|---|---|---|",
        ])
        for r in bb_rows:
            m = r.get("metrics") or {}
            y_s = f"{m['yolo_strict_acc']:.2f}%" if isinstance(m.get("yolo_strict_acc"), (int, float)) else "-"
            mp_s = f"{m['mp_strict_acc']:.2f}%" if isinstance(m.get("mp_strict_acc"), (int, float)) else "-"
            c_s = f"**{m['cross50_strict_acc']:.2f}%**" if isinstance(m.get("cross50_strict_acc"), (int, float)) else "-"
            rt_s = f"{m['runtime_sec']:.0f}s" if isinstance(m.get("runtime_sec"), (int, float)) else "-"
            lines.append(f"| `{r.get('run_id')}` | `{r.get('mode') or '-'}` | {y_s} | {mp_s} | {c_s} | {rt_s} |")

    # Recurring hardest videos watchlist
    if hardest_counter:
        lines.extend([
            "",
            "## Recurring Hardest-Video Watchlist",
            "",
            "| Video ID | Appearances in Top-6 | Latest GT | Latest Pred | Latest AbsErr |",
            "|---|---|---|---|---|",
        ])
        for vid, cnt in hardest_counter.most_common(10):
            hv = hardest_latest[vid]
            lines.append(
                f"| `{vid}` | {cnt} | {hv.get('gt', '-')} | {hv.get('pred', '-')} | {hv.get('abs_err', '-')} |"
            )

    _atomic_write_text(md_out, "\n".join(lines) + "\n")
    return len(records)


def main() -> int:
    p = argparse.ArgumentParser(description="Record immutable Jumpvex Global Teacher (JGT) telemetry.")
    p.add_argument("--run-id", default="", help="Unique run ID (required unless --rebuild-only).")
    p.add_argument("--status", choices=("COMPLETED", "FAILED", "ABORTED"), default="COMPLETED")
    p.add_argument("--slot", default="A", help="Execution slot (A, B, or COLAB).")
    p.add_argument("--mode", default="", help="JGT mode (e.g., A_MURNI, B_BRUTAL).")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--raw-log", type=Path, default=None, help="Raw Kaggle/Colab log file to parse.")
    p.add_argument("--summary-json", type=Path, default=None, help="Optional structured summary JSON.")
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    p.add_argument("--git-commit", default="")
    p.add_argument("--experiment-id", default="")
    p.add_argument("--parent-run-id", default="")
    p.add_argument("--hypothesis", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--digest-out", type=Path, default=None)
    p.add_argument("--rebuild-only", action="store_true", help="Only rebuild JGT_TRAINING_LOG.md from runs/*.json.")
    args = p.parse_args()

    if args.rebuild_only:
        total = rebuild_jgt_training_log(args.runs_dir, args.md_out)
        print(f"[JGT FlightRecorder] Rebuilt {args.md_out} from {total} run(s).")
        return 0

    if not args.run_id.strip():
        raise SystemExit("ERROR: --run-id is required unless --rebuild-only is set.")

    cfg: dict[str, Any] = {}
    if args.config and args.config.exists():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

    parsed_log: dict[str, Any] = {}
    if args.raw_log is not None and args.raw_log.exists():
        parsed_log = parse_jgt_raw_log(args.raw_log.read_text(encoding="utf-8", errors="ignore"))

    metrics = extract_headline_metrics(parsed_log) if parsed_log else {}
    if args.summary_json is not None and args.summary_json.exists():
        sj = json.loads(args.summary_json.read_text(encoding="utf-8"))
        if isinstance(sj.get("metrics"), dict):
            metrics.update({k: v for k, v in sj["metrics"].items() if v is not None})

    existing_runs = load_all_runs(args.runs_dir)
    prev_champ = find_champion(existing_runs, exclude_run_id=args.run_id)

    record: dict[str, Any] = {
        "run_id": args.run_id.strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": args.status,
        "slot": args.slot,
        "mode": args.mode or parsed_log.get("mode") or cfg.get("mode") or "UNKNOWN",
        "git_commit": (args.git_commit.strip()[:7] if args.git_commit.strip() else git_rev_short()),
        "experiment_id": args.experiment_id or cfg.get("experiment_id", f"jgt-{args.run_id}"),
        "parent_run_id": args.parent_run_id or cfg.get("parent_run_id", ""),
        "config_sha256": compute_config_sha256(cfg) if cfg else "missing",
        "hypothesis": args.hypothesis or cfg.get("hypothesis", ""),
        "code_diff_summary": cfg.get("code_diff_summary", ""),
        "metrics": metrics,
        "folds": parsed_log.get("folds") or {},
        "hardest_videos": (parsed_log.get("hardest_videos") or [])[:12],
        "notes": args.notes,
    }

    parent_rec = next((r for r in existing_runs if r.get("run_id") == record["parent_run_id"]), None)
    parent_diff = compute_diff_against(record, parent_rec)
    champ_diff = compute_diff_against(record, prev_champ)
    record["parent_diff"] = parent_diff
    record["champion_diff"] = champ_diff
    record["sanity_flags"] = run_sanity_audit(record, prev_champ)

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.runs_dir / f"{record['run_id']}.json"
    _atomic_write_text(out_file, json.dumps(record, indent=2) + "\n")

    total = rebuild_jgt_training_log(args.runs_dir, args.md_out)

    if args.digest_out is not None:
        digest = build_run_digest(record, parent_diff, champ_diff)
        _atomic_write_text(args.digest_out, json.dumps(digest, indent=2) + "\n")

    print(
        f"[JGT FlightRecorder] Saved {out_file} | strict={metrics.get('strict_acc')} "
        f"| zero_leak={metrics.get('zero_leak_strict_acc')} | mae={metrics.get('mae')} "
        f"| flags={len(record['sanity_flags'])} | ledger_rows={total}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

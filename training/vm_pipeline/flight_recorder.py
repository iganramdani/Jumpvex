#!/usr/bin/env python3
"""Zero-Trust MLOps Flight Recorder for Jumpvex.

Writes an immutable per-run JSON record under `training/experiments/runs/<run_id>.json`
(race-safe across parallel CI jobs) and deterministically rebuilds `.agent/memory/TRAINING_LOG.md`.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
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


def git_rev_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def parse_holdout_log(path: Path | None) -> dict[str, Any]:
    """Parse Strict Hold-Out Release Gate summary metrics from eval_holdout.py output log."""
    if path is None or not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="ignore")
    out: dict[str, Any] = {}
    strict_matches = re.findall(r"Strict[^0-9]*([0-9]+(?:\.[0-9]+)?)%", text, re.IGNORECASE)
    vol_matches = re.findall(r"Vol[^0-9]*([0-9]+(?:\.[0-9]+)?)%", text, re.IGNORECASE)
    fp_matches = re.findall(r"(?:neg(?:ative)?\s*FP|false\s*positives?)[^0-9]*([0-9]+)", text, re.IGNORECASE)
    if strict_matches:
        out["strict_acc"] = float(strict_matches[-1])
    if vol_matches:
        out["vol_acc"] = float(vol_matches[-1])
    if fp_matches:
        out["negative_fp"] = int(fp_matches[-1])
    upper = text.upper()
    if "RELEASE GATE" in upper:
        tail = upper.split("RELEASE GATE")[-1][:40]
        if "FAIL" in tail:
            out["gate_passed"] = False
        elif "PASS" in tail:
            out["gate_passed"] = True
    return out


def compute_config_sha256(cfg: dict[str, Any]) -> str:
    hp_payload = {"model": cfg.get("model", {}), "training": cfg.get("training", {})}
    return hashlib.sha256(json.dumps(hp_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _format_offender_str(raw: Any) -> str:
    if isinstance(raw, dict):
        fn = str(raw.get("filename") or "?").strip() or "?"
        fp = raw.get("false_peaks", raw.get("fp", "?"))
        return f"{fn}:{fp}FP"
    return str(raw).strip()


def _parse_offenders_map(items: list[Any] | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for raw in items or []:
        if isinstance(raw, dict):
            fn = str(raw.get("filename") or "").strip()
            fp = raw.get("false_peaks", raw.get("fp"))
            if fn and isinstance(fp, (int, float)) and not isinstance(fp, bool):
                out[fn] = int(fp)
            continue
        m = re.match(r"^(.+):([0-9]+)FP$", str(raw).strip())
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def collect_forensics_v2(
    xray_path: Path | None,
    fold_telemetry_dir: Path | None,
    expected_folds: int | None = None,
) -> dict[str, Any]:
    """Ingest Flight Recorder v2 fold summaries and X-Ray v2 alerts into a compact structured payload."""
    if xray_path is None and fold_telemetry_dir is None:
        return {}
    alerts: list[dict[str, Any]] = []
    fold_health: list[dict[str, Any]] = []
    if fold_telemetry_dir is not None and fold_telemetry_dir.exists():
        if expected_folds is not None:
            fold_indices = list(range(max(0, int(expected_folds))))
        else:
            found_k: list[int] = []
            for p in fold_telemetry_dir.glob("fold_*_summary.json"):
                m = re.match(r"^fold_(\d+)_summary\.json$", p.name)
                if m:
                    found_k.append(int(m.group(1)))
            fold_indices = list(range(max(found_k) + 1)) if found_k else list(range(5))
        for k in fold_indices:
            sp = fold_telemetry_dir / f"fold_{k}_summary.json"
            if not sp.exists():
                alerts.append({
                    "code": "LOG_INCOMPLETE_FOLD",
                    "severity": "CRITICAL",
                    "scope": f"oof_fold_{k}",
                    "metric": "summary_present",
                    "value": 0.0,
                    "threshold": 1.0,
                    "detail": f"Missing {sp.name}",
                })
                continue
            try:
                fs = json.loads(sp.read_text(encoding="utf-8"))
                if not isinstance(fs, dict):
                    raise ValueError("fold summary root is not a JSON object")
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                alerts.append({
                    "code": "LOG_INCOMPLETE_FOLD",
                    "severity": "CRITICAL",
                    "scope": f"oof_fold_{k}",
                    "metric": "summary_valid",
                    "value": 0.0,
                    "threshold": 1.0,
                    "detail": f"Unreadable {sp.name}: {exc}",
                })
                continue
            vd = fs.get("val_diag") if isinstance(fs.get("val_diag"), dict) else {}
            if fs.get("selected_best_epoch") is None:
                alerts.append({
                    "code": "LOG_INCOMPLETE_FOLD",
                    "severity": "CRITICAL",
                    "scope": f"oof_fold_{k}",
                    "metric": "selected_best_epoch",
                    "value": 0.0,
                    "threshold": 1.0,
                    "detail": f"Missing selected_best_epoch in {sp.name}",
                })
            fold_health.append({
                "fold": k,
                "best_epoch": fs.get("selected_best_epoch"),
                "min_val_epoch": fs.get("min_val_epoch"),
                "val_drift_pct": fs.get("val_drift_pct"),
                "has_eligible_ckpt": fs.get("has_eligible_ckpt"),
                "val_corr_p0_p3": vd.get("val_corr_p0_p3"),
                "val_p0_80": vd.get("val_p0_80"),
                "val_agg80": fs.get("best_agg80"),
            })
            for a in fs.get("alerts") or []:
                if isinstance(a, dict):
                    alerts.append(a)
    xray: dict[str, Any] = {}
    if xray_path is not None and xray_path.exists():
        try:
            loaded = json.loads(xray_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                xray = loaded
        except (json.JSONDecodeError, OSError):
            xray = {}
    for a in xray.get("alerts") or []:
        if isinstance(a, dict):
            alerts.append(a)
    if not fold_health and not xray and not alerts:
        return {}
    return {
        "schema_version": "fr_v2.0",
        "alerts": alerts,
        "alert_counts": {
            "critical": sum(1 for a in alerts if a.get("severity") == "CRITICAL"),
            "warn": sum(1 for a in alerts if a.get("severity") == "WARN"),
        },
        "fold_health": fold_health,
        "slice_quantiles": xray.get("slice_quantiles") or {},
        "dead_positives": xray.get("dead_positives") or [],
    }


def compute_metric_diff(record: dict[str, Any], runs_dir: Path) -> dict[str, Any]:
    """Compare current run headline metrics and top offenders against parent_run_id."""
    parent_id = str(record.get("parent_run_id") or "").strip()
    if not parent_id:
        return {}
    parent_path = runs_dir / f"{parent_id}.json"
    if not parent_path.exists():
        return {}
    try:
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    cur_m = record.get("metrics") or {}
    par_m = parent.get("metrics") or {}
    diff: dict[str, Any] = {"parent_run_id": parent_id}
    for key in ("strict_acc", "vol_acc", "negative_fp"):
        cv, pv = cur_m.get(key), par_m.get(key)
        if isinstance(cv, (int, float)) and isinstance(pv, (int, float)):
            delta = round(float(cv) - float(pv), 4)
            diff[f"{key}_delta"] = int(delta) if key == "negative_fp" else delta
    cur_off = _parse_offenders_map(record.get("top_offenders"))
    par_off = _parse_offenders_map(parent.get("top_offenders"))
    improved, regressed = [], []
    for fname in sorted(set(cur_off) | set(par_off)):
        c_fp = cur_off.get(fname, 0)
        p_fp = par_off.get(fname, 0)
        if c_fp < p_fp:
            improved.append({"filename": fname, "parent_fp": p_fp, "current_fp": c_fp, "delta_fp": c_fp - p_fp})
        elif c_fp > p_fp:
            regressed.append({"filename": fname, "parent_fp": p_fp, "current_fp": c_fp, "delta_fp": c_fp - p_fp})
    diff["improved_offenders"] = sorted(improved, key=lambda r: r["delta_fp"])
    diff["regressed_offenders"] = sorted(regressed, key=lambda r: -r["delta_fp"])
    return diff


def build_run_digest(record: dict[str, Any], summary: dict[str, Any] | None, metric_diff: dict[str, Any]) -> dict[str, Any]:
    """Build a compact (~3 KB) structured digest for fast human/agent inspection."""
    s = summary or {}
    unc = s.get("unconstrained_best") or {}
    best = s.get("best") or {}
    pareto_raw = s.get("best_strict_by_fp_budget") or {}
    pareto = {
        str(k): (v.get("aggregate") if isinstance(v, dict) else None)
        for k, v in pareto_raw.items()
    }
    return {
        "run_id": record.get("run_id"),
        "timestamp_utc": record.get("timestamp_utc"),
        "status": record.get("status"),
        "git_commit": record.get("git_commit"),
        "experiment_id": record.get("experiment_id"),
        "parent_run_id": record.get("parent_run_id"),
        "config_sha256": record.get("config_sha256"),
        "metrics": record.get("metrics") or {},
        "holdout_metrics": record.get("holdout_metrics") or {},
        "metric_diff": metric_diff,
        "best_0fp": {"aggregate": best.get("aggregate"), "parameters": best.get("parameters")} if best else None,
        "unconstrained_best": {"aggregate": unc.get("aggregate"), "parameters": unc.get("parameters")} if unc else None,
        "pareto_fp_budget": pareto,
        "top_offending_intervals": (unc.get("top_offending_intervals") or [])[:10],
        "top_error_videos": (unc.get("top_error_videos") or [])[:10],
        **({"forensics_v2": record["forensics_v2"]} if record.get("forensics_v2") else {}),
    }


def rebuild_training_log(runs_dir: Path, md_out: Path) -> int:
    """Deterministically rebuild .agent/memory/TRAINING_LOG.md from runs/*.json."""
    md_out.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = None
    if fcntl is not None:
        lock_path = md_out.with_name(f".{md_out.name}.lock")
        lock_fh = lock_path.open("a+", encoding="utf-8")
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    try:
        return _rebuild_training_log_unlocked(runs_dir, md_out)
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fh.close()


def _rebuild_training_log_unlocked(runs_dir: Path, md_out: Path) -> int:
    records: list[dict[str, Any]] = []
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("*.json")):
            try:
                records.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue

    records.sort(key=lambda r: (str(r.get("timestamp_utc", "")), str(r.get("run_id", ""))))

    lines = [
        "# Jumpvex AI Training Ledger (Auto-Generated -- Do Not Edit Manually)",
        "",
        "> **GOVERNANCE NOTICE FOR `.agent`:** Every training run (`COMPLETED` or `FAILED`) is permanently recorded here from `training/experiments/runs/*.json`. Before modifying `train_v20.py` or `training/configs/active_config.json`, inspect the latest metrics, top offending intervals, and failure modes below.",
        "",
        "| UTC Date | Run ID | Status | Commit | Experiment ID | Strict Acc | Vol Acc | Neg FP | Promotion | Top Offenders | Hypothesis / Notes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for rec in records:
        ts = str(rec.get("timestamp_utc", ""))[:16].replace("T", " ") or "-"
        run_id = rec.get("run_id", "-")
        status = rec.get("status", "UNKNOWN")
        commit = rec.get("git_commit", "-")
        exp_id = rec.get("experiment_id", "-")
        m = rec.get("metrics") or {}
        strict = f"**{m['strict_acc']:.2f}%**" if isinstance(m.get("strict_acc"), (int, float)) else "-"
        vol = f"{m['vol_acc']:.2f}%" if isinstance(m.get("vol_acc"), (int, float)) else "-"
        neg_fp = f"**{m['negative_fp']}**" if m.get("negative_fp") is not None else "-"
        promo = m.get("promotion_status") or "-"
        hm = rec.get("holdout_metrics") or {}
        if isinstance(hm.get("strict_acc"), (int, float)):
            h_fp = hm.get("negative_fp", "?")
            promo = f"{promo} (HO:{hm['strict_acc']:.1f}%/FP:{h_fp})"
        fv2_cnt = (rec.get("forensics_v2") or {}).get("alert_counts") or {}
        if fv2_cnt:
            promo = f"{promo} [A:{fv2_cnt.get('critical', 0)}C/{fv2_cnt.get('warn', 0)}W]"
        offenders = ", ".join(_format_offender_str(x) for x in (rec.get("top_offenders") or [])[:3]) or "-"
        hyp = str(rec.get("hypothesis") or rec.get("notes") or "-").replace("|", "/").replace("\n", " ").strip()
        if len(hyp) > 140:
            hyp = hyp[:137] + "..."
        lines.append(
            f"| {ts} | `{run_id}` | `{status}` | `{commit}` | `{exp_id}` | "
            f"{strict} | {vol} | {neg_fp} | `{promo}` | {offenders} | {hyp} |"
        )

    _atomic_write_text(md_out, "\n".join(lines) + "\n")
    return len(records)


def main() -> int:
    p = argparse.ArgumentParser(description="Record immutable Jumpvex experiment telemetry.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--status", choices=("COMPLETED", "FAILED", "ABORTED"), default="COMPLETED")
    p.add_argument("--config", type=Path, default=Path("training/configs/active_config.json"))
    p.add_argument("--summary-json", type=Path, default=None)
    p.add_argument("--model-onnx", type=Path, default=None)
    p.add_argument("--holdout-log", type=Path, default=None)
    p.add_argument("--features-bin", type=Path, default=Path("training/dataset/features_v19_mixed.jvxbin"))
    p.add_argument("--intervals-csv", type=Path, default=Path("training/dataset/intervals.csv"))
    p.add_argument("--groups-csv", type=Path, default=Path("training/dataset/verified_groups.csv"))
    p.add_argument("--runs-dir", type=Path, default=Path("training/experiments/runs"))
    p.add_argument("--md-out", type=Path, default=Path(".agent/memory/TRAINING_LOG.md"))
    p.add_argument("--git-commit", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--digest-out", type=Path, default=None)
    p.add_argument("--xray-json", type=Path, default=None)
    p.add_argument("--fold-telemetry-dir", type=Path, default=None)
    args = p.parse_args()

    cfg: dict[str, Any] = {}
    if args.config.exists():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

    summary: dict[str, Any] | None = None
    metrics: dict[str, Any] = {}
    top_offenders: list[str] = []
    if args.summary_json is not None and args.summary_json.exists():
        summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
        unc = summary.get("unconstrained_best") or {}
        agg = unc.get("aggregate") or (summary.get("promoted") or {}).get("aggregate") or {}
        metrics = {
            "strict_acc": agg.get("strict_acc"),
            "vol_acc": agg.get("vol_acc"),
            "negative_fp": agg.get("negative_fp"),
            "total_pred": agg.get("total_pred"),
            "total_gt": agg.get("total_gt"),
            "promotion_status": summary.get("promotion_status"),
        }
        top_offenders = [
            f"{x.get('filename', '?')}:{x.get('false_peaks', '?')}FP"
            for x in (unc.get("top_offending_intervals") or [])[:5]
        ]

    record: dict[str, Any] = {
        "run_id": str(args.run_id),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": args.status,
        "git_commit": (args.git_commit.strip()[:7] if args.git_commit.strip() else git_rev_short()),
        "experiment_id": cfg.get("experiment_id", f"unconfigured-{args.run_id}"),
        "parent_run_id": cfg.get("parent_run_id", ""),
        "config_sha256": compute_config_sha256(cfg) if cfg else "missing",
        "hypothesis": cfg.get("hypothesis", ""),
        "code_diff_summary": cfg.get("code_diff_summary", ""),
        "config": {k: v for k, v in cfg.items() if k in ("model", "training")},
        "data_fingerprint": {
            "features": sha256_file(args.features_bin),
            "intervals": sha256_file(args.intervals_csv),
            "groups": sha256_file(args.groups_csv),
        },
        "model_sha256": sha256_file(args.model_onnx) if args.model_onnx else "missing",
        "metrics": metrics,
        "holdout_metrics": parse_holdout_log(args.holdout_log),
        "top_offenders": top_offenders,
        "notes": args.notes,
    }
    forensics_v2 = collect_forensics_v2(args.xray_json, args.fold_telemetry_dir)
    if forensics_v2:
        record["forensics_v2"] = forensics_v2

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.runs_dir / f"{args.run_id}.json"
    metric_diff = compute_metric_diff(record, args.runs_dir)
    if metric_diff:
        record["metric_diff"] = metric_diff
    _atomic_write_text(out_file, json.dumps(record, indent=2, sort_keys=True) + "\n")

    if args.digest_out is not None:
        digest = build_run_digest(record, summary, metric_diff)
        _atomic_write_text(args.digest_out, json.dumps(digest, indent=2, sort_keys=True) + "\n")

    count = rebuild_training_log(args.runs_dir, args.md_out)
    print(f"Flight Recorder: wrote {out_file} and rebuilt {args.md_out} ({count} runs)")
    if metric_diff and "strict_acc_delta" in metric_diff:
        print(
            f"Metric Diff vs {metric_diff['parent_run_id']}: "
            f"Strict {metric_diff.get('strict_acc_delta', 0.0):+.2f}% | "
            f"Vol {metric_diff.get('vol_acc_delta', 0.0):+.2f}% | "
            f"NegFP {metric_diff.get('negative_fp_delta', 0):+d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

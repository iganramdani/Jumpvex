#!/usr/bin/env python3
"""Termux one-command Kaggle GPU dual-slot watcher with 10-second per-slot ghost-queue auto-heal
locked to the same GPU pool (Gpu / T4 x2), Android notifications, and local X-Ray summary.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

DEFAULT_NOTEBOOK_REL = "training/Jumpvex_v20_Kaggle_GPU_Retrain.ipynb"
DEFAULT_CONFIG_REL = "training/configs/active_config.json"
DEFAULT_MACHINE_SHAPE = "Gpu"
T4_MACHINE_SHAPE = "NvidiaTeslaT4"
DEFAULT_KERNEL_DATA_SOURCES = ("iganramdani/jumpvex-global-teacher-v12a-murni",)


def resolve_machine_shape(gpu_mode: str) -> str:
    """Map CLI '--gpu' mode ('auto' | 't4') to Kaggle API machineShape."""
    norm = (gpu_mode or "auto").strip().lower()
    if norm in ("t4", "nvidiateslat4"):
        return T4_MACHINE_SHAPE
    return DEFAULT_MACHINE_SHAPE


def alternate_machine_shape(current_shape: str) -> str:
    """Flip Kaggle GPU pool between generic 'Gpu' (P100/T4 auto) and strict 'NvidiaTeslaT4'."""
    if (current_shape or "").strip().lower() == T4_MACHINE_SHAPE.lower():
        return DEFAULT_MACHINE_SHAPE
    return T4_MACHINE_SHAPE


class GhostQueueGuard:
    """Independent per-slot ghost-queue detector with bounded auto-repush and manual fallback alert."""

    def __init__(self, timeout_sec: float = 10.0, max_repush: int = 2) -> None:
        self.timeout_sec = max(0.0, float(timeout_sec))
        self.max_repush = max(0, int(max_repush))
        self.queued_since: dict[str, float] = {}
        self.repush_count: dict[str, int] = {}
        self.manual_alerted: dict[str, bool] = {}

    def queued_seconds(self, slug: str, now: float) -> float:
        start = self.queued_since.get(slug)
        return max(0.0, now - start) if start is not None else 0.0

    def evaluate(self, slug: str, status: str, now: float) -> str:
        """Return 'ok', 'repush', or 'alert_manual' for this specific slug without affecting other slots."""
        if self.timeout_sec <= 0.0:
            return "ok"
        norm = status.strip().lower()
        if norm != "queued":
            self.queued_since.pop(slug, None)
            self.manual_alerted.pop(slug, None)
            return "ok"

        start = self.queued_since.setdefault(slug, now)
        if (now - start) < self.timeout_sec:
            return "ok"

        attempts = self.repush_count.get(slug, 0)
        if attempts < self.max_repush:
            self.repush_count[slug] = attempts + 1
            self.queued_since[slug] = now
            return "repush"

        if not self.manual_alerted.get(slug, False):
            self.manual_alerted[slug] = True
            return "alert_manual"
        return "ok"


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    auth = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {auth}"}


def _notify_android(title: str, content: str) -> None:
    if shutil.which("termux-notification") is None:
        return
    try:
        subprocess.run(
            ["termux-notification", "--title", title, "--content", content, "--vibrate", "200,100,200"],
            check=False,
            timeout=10,
        )
    except Exception as exc:
        print(f"[WATCH] Notification warning: {exc}", file=sys.stderr, flush=True)


def parse_kaggle_push_response(raw_text: str) -> tuple[bool, int, str]:
    """Return (ok, version_number, error_msg) for Kaggle /kernels/push HTTP 200 JSON responses."""
    try:
        obj = json.loads(raw_text)
    except Exception as exc:
        return False, 0, f"Non-JSON push response: {exc}"
    if not isinstance(obj, dict):
        return False, 0, f"Unexpected push response type: {type(obj).__name__}"
    err = str(obj.get("error") or obj.get("errorNullable") or "").strip()
    has_err = bool(obj.get("hasError")) or bool(obj.get("hasErrorNullable")) or bool(err)
    try:
        ver = int(obj.get("versionNumber") or obj.get("versionNumberNullable") or 0)
    except (TypeError, ValueError):
        ver = 0
    if has_err or ver <= 0:
        return False, ver, err or f"versionNumber={ver}"
    return True, ver, ""


def _read_expected_experiment_id(repo: Path, config_rel: str | None) -> str:
    cfg_path = repo / (config_rel or DEFAULT_CONFIG_REL)
    if not cfg_path.is_file():
        return ""
    try:
        return str(json.loads(cfg_path.read_text(encoding="utf-8")).get("experiment_id") or "").strip()
    except Exception as exc:
        print(f"[WATCH] Failed to read {cfg_path}: {exc}", file=sys.stderr, flush=True)
        return ""


def is_stale_kaggle_log(raw_log_json: str, expected_experiment_id: str) -> bool:
    """Detect stale logs from a previous run when Kaggle briefly returns terminal status before flipping to 'queued'."""
    if not expected_experiment_id:
        return False
    try:
        chunks = json.loads(raw_log_json)
        text = "".join(c.get("data", "") for c in chunks)
    except Exception:
        text = raw_log_json
    if expected_experiment_id.lower() in text.lower():
        return False
    found_ids = re.findall(r"exp-\d+[a-z]?-[a-z0-9-]+", text, re.IGNORECASE)
    return bool(found_ids)


def _decode_kaggle_log_text(raw_log_json: str) -> str:
    try:
        chunks = json.loads(raw_log_json)
        if isinstance(chunks, list):
            return "".join(c.get("data", "") for c in chunks if isinstance(c, dict))
    except Exception:
        pass
    return raw_log_json


def parse_log_metrics(raw_log_json: str) -> dict[str, Any]:
    """Extract Strict/Vol/NegFP metrics from a Kaggle training log (JSON chunks or plain text)."""
    text = _decode_kaggle_log_text(raw_log_json)
    out: dict[str, Any] = {}
    m_block = re.search(r"Unconstrained best aggregate:\s*(\{[^}]*\})", text, re.DOTALL)
    if m_block:
        block = m_block.group(1)
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                if "strict_acc" in obj:
                    out["strict_acc"] = float(obj["strict_acc"])
                if "vol_acc" in obj:
                    out["vol_acc"] = float(obj["vol_acc"])
                if "negative_fp" in obj:
                    out["negative_fp"] = int(obj["negative_fp"])
        except Exception:
            m_s = re.search(r'"strict_acc"\s*:\s*([0-9.]+)', block)
            m_v = re.search(r'"vol_acc"\s*:\s*([0-9.]+)', block)
            m_f = re.search(r'"negative_fp"\s*:\s*([0-9]+)', block)
            if m_s:
                out["strict_acc"] = float(m_s.group(1))
            if m_v:
                out["vol_acc"] = float(m_v.group(1))
            if m_f:
                out["negative_fp"] = int(m_f.group(1))
    if "strict_acc" not in out:
        m_s2 = re.search(r"Strict(?: Accuracy)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)%", text, re.IGNORECASE)
        if m_s2:
            out["strict_acc"] = float(m_s2.group(1))
    if "vol_acc" not in out:
        m_v2 = re.search(r"Vol(?: Accuracy)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)%", text, re.IGNORECASE)
        if m_v2:
            out["vol_acc"] = float(m_v2.group(1))
    if "negative_fp" not in out:
        m_f2 = re.search(r"(?:Neg(?:ative)?\s*FP|NegFP)\s*[:=]\s*([0-9]+)", text, re.IGNORECASE)
        if m_f2:
            out["negative_fp"] = int(m_f2.group(1))
    return out


def _quick_xray_summary(raw_log_json: str) -> str:
    metrics = parse_log_metrics(raw_log_json)
    if "strict_acc" in metrics or "vol_acc" in metrics or "negative_fp" in metrics:
        parts: list[str] = []
        if "strict_acc" in metrics:
            parts.append(f"Strict={metrics['strict_acc']:.2f}%")
        if "vol_acc" in metrics:
            parts.append(f"Vol={metrics['vol_acc']:.2f}%")
        if "negative_fp" in metrics:
            parts.append(f"NegFP={metrics['negative_fp']}")
        return " | ".join(parts)
    text = _decode_kaggle_log_text(raw_log_json)
    if "Traceback" in text or "ERROR" in text:
        return "ERROR detected in log"
    return "completed (inspect log)"


def find_local_summary_json(out_dir: Path, tag: str) -> Path | None:
    """Locate a local ai08 summary JSON for this slot in out_dir if downloaded alongside the log."""
    candidates = [
        out_dir / f"{tag}_ai08_summary.json",
        out_dir / f"{tag}_summary.json",
        out_dir / f"ai08_grouped_cv_summary_{tag}.json",
        out_dir / "ai08_grouped_cv_summary_v20.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def sync_or_remind_flight_recorder(
    repo: Path,
    out_dir: Path,
    tag: str,
    cfg_rel: str | None,
) -> str:
    """Invoke local flight_recorder.py cleanly if a summary JSON is present; otherwise return a concise reminder."""
    cfg_rel_eff = cfg_rel or DEFAULT_CONFIG_REL
    cfg_path = repo / cfg_rel_eff
    fr_script = repo / "training/vm_pipeline/flight_recorder.py"
    ts_run = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"kaggle-gpu-{ts_run}-{tag}"
    summary_json = find_local_summary_json(out_dir, tag)

    if summary_json is not None and fr_script.is_file() and cfg_path.is_file():
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(fr_script),
                    "--run-id",
                    run_id,
                    "--config",
                    str(cfg_path),
                    "--summary-json",
                    str(summary_json),
                ],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if proc.returncode == 0:
                first_line = (proc.stdout or "").strip().splitlines()[0] if (proc.stdout or "").strip() else f"synced {run_id}"
                return f"Flight Recorder synced ({summary_json.name}): {first_line}"
            err_msg = (proc.stderr or proc.stdout or "").strip().splitlines()[-1] if (proc.stderr or proc.stdout or "").strip() else f"rc={proc.returncode}"
            return f"Flight Recorder failed ({err_msg}); run manually with --summary-json {summary_json}"
        except Exception as exc:
            return f"Flight Recorder skipped ({exc}); run manually with --summary-json {summary_json}"

    return (
        f"Flight Recorder reminder ({tag}): python3 training/vm_pipeline/flight_recorder.py "
        f"--run-id {run_id} --config {cfg_rel_eff} --summary-json <ai08_summary.json>"
    )


def _bundle_logs_zip(saved_paths: list[Path], out_zip: Path, prefix: str | None = None) -> Path:
    candidates: dict[str, Path] = {}
    for path in saved_paths:
        if path.is_file():
            candidates[path.name] = path
    inferred_prefix = prefix
    if not inferred_prefix and out_zip.name.endswith("_kaggle_logs.zip"):
        inferred_prefix = out_zip.name[: -len("_kaggle_logs.zip")]
    if inferred_prefix and out_zip.parent.is_dir():
        for suffix in ("a", "b"):
            sibling = out_zip.parent / f"{inferred_prefix}{suffix}_kaggle_full_logs.txt"
            if sibling.is_file():
                candidates[sibling.name] = sibling
    tmp_zip = out_zip.with_name(f"{out_zip.name}.{os.getpid()}.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(candidates):
            zf.write(candidates[name], arcname=name)
    os.replace(tmp_zip, out_zip)
    return out_zip


def _fetch_kaggle_log(username: str, slug: str, hdr: dict[str, str]) -> str:
    out_url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={slug}"
    out_obj = json.loads(
        urllib.request.urlopen(urllib.request.Request(out_url, headers=hdr), timeout=60).read().decode("utf-8")
    )
    return str(out_obj.get("log", "") or "")


def _repush_single_slot(
    username: str,
    api_key: str,
    slug: str,
    title: str,
    repo: Path,
    config_rel: str | None,
    machine_shape: str = DEFAULT_MACHINE_SHAPE,
    kernel_data_sources: tuple[str, ...] | list[str] | None = DEFAULT_KERNEL_DATA_SOURCES,
    dual_arm: bool = False,
    slot_b_config_rel: str | None = None,
) -> str:
    nb_path = repo / DEFAULT_NOTEBOOK_REL
    if not nb_path.is_file():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")
    nb_text = nb_path.read_text(encoding="utf-8")
    if dual_arm and slot_b_config_rel:
        nb_text = nb_text.replace("JUMPVEX_DUAL_ARM_DEFAULT = False", "JUMPVEX_DUAL_ARM_DEFAULT = True")
        nb_text = nb_text.replace("JUMPVEX_CONFIG_B_DEFAULT = ''", f"JUMPVEX_CONFIG_B_DEFAULT = '{slot_b_config_rel}'")
    elif config_rel:
        nb_text = nb_text.replace(DEFAULT_CONFIG_REL, config_rel)

    k_sources = [
        str(ks) if "/" in str(ks) else f"{username}/{ks}"
        for ks in (kernel_data_sources or ())
        if str(ks).strip()
    ]
    payload = json.dumps({
        "slug": f"{username}/{slug}",
        "newTitle": title,
        "text": nb_text,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "machineShape": machine_shape or DEFAULT_MACHINE_SHAPE,
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": k_sources,
        "modelDataSources": [],
    }).encode("utf-8")
    hdr = _auth_header(username, api_key)
    hdr["Content-Type"] = "application/json"
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/kernels/push",
        data=payload,
        headers=hdr,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="exp024", help="Output filename prefix (e.g. exp037 -> exp037a_kaggle_full_logs.txt)")
    parser.add_argument("--interval", type=int, default=10, help="Polling interval in seconds")
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "storage/downloads")
    parser.add_argument("--slot-a", default="jumpvex-v20-kaggle-gpu-retrain")
    parser.add_argument("--slot-b", default="jumpvex-v20-kaggle-gpu-retrain-b")
    parser.add_argument("--only-slot", choices=["both", "a", "b"], default="both", help="Watch both slots or a single slot")
    parser.add_argument("--gpu", choices=["auto", "t4"], default="auto", help="Initial GPU pool used on launch (auto-flips Gpu <-> NvidiaTeslaT4 on ghost queue)")
    parser.add_argument("--ghost-timeout", type=int, default=10, help="Seconds in queued before auto-repush on same GPU pool (default 10s; 0 disables)")
    parser.add_argument("--max-repush", type=int, default=2, help="Max automatic single-slot repush retries per slot")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Jumpvex repository root for single-slot auto-repush")
    parser.add_argument("--slot-b-config", default="", help="Optional explicit Slot B config path relative to repo")
    parser.add_argument("--dual-arm", action="store_true", help="Preserve 1-Slot Dual-Arm notebook patching on ghost-queue auto-repush")
    args = parser.parse_args()

    cred = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    hdr = _auth_header(cred["username"], cred["key"])

    slot_b_cfg = args.slot_b_config.strip() or f"training/configs/{args.prefix}b_config.json"
    all_slots = {
        "a": (args.slot_a, f"{args.prefix}a_kaggle_full_logs.txt", "Jumpvex v20 Kaggle GPU Retrain", None),
        "b": (args.slot_b, f"{args.prefix}b_kaggle_full_logs.txt", "Jumpvex v20 Kaggle GPU Retrain B", slot_b_cfg),
    }
    selected_keys = ["a", "b"] if args.only_slot == "both" else [args.only_slot]
    slots = {all_slots[k][0]: (all_slots[k][1], all_slots[k][2], all_slots[k][3]) for k in selected_keys}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    guard = GhostQueueGuard(timeout_sec=float(args.ghost_timeout), max_repush=args.max_repush)
    initial_shape = resolve_machine_shape(args.gpu)
    slot_shapes: dict[str, str] = {slug: initial_shape for slug in slots}
    done_status: dict[str, str] = {}
    saved_files: list[Path] = []
    completed_summaries: list[tuple[str, str, str | None]] = []

    while len(done_status) < len(slots):
        ts = time.strftime("%H:%M:%S")
        now = time.monotonic()
        row: list[str] = []
        for slug, (out_name, title, cfg_rel) in slots.items():
            tag = out_name.split("_")[0]
            if slug in done_status:
                row.append(f"{tag}={done_status[slug]}")
                continue
            try:
                st_url = f"https://www.kaggle.com/api/v1/kernels/status?userName={cred['username']}&kernelSlug={slug}"
                st = json.loads(urllib.request.urlopen(urllib.request.Request(st_url, headers=hdr), timeout=30).read().decode("utf-8"))
                status = str(st.get("status", "?")).lower()
                err = st.get("failureMessage") or ""

                action = guard.evaluate(slug, status, now)
                if status == "queued":
                    q_sec = int(guard.queued_seconds(slug, now))
                    row.append(f"{tag}=queued({q_sec}s)")
                else:
                    row.append(f"{tag}={status}" + (f"({err[:40]})" if err else ""))

                if action == "repush":
                    attempt = guard.repush_count.get(slug, 1)
                    prev_shape = slot_shapes.get(slug, initial_shape)
                    repush_shape = alternate_machine_shape(prev_shape)
                    print(
                        f"[{ts}] GHOST QUEUE (>={args.ghost_timeout}s) on {tag} -> AUTO-REPUSH GPU {repush_shape} (#{attempt}/{args.max_repush}, other slot untouched)",
                        flush=True,
                    )
                    try:
                        resp_txt = _repush_single_slot(
                            username=cred["username"],
                            api_key=cred["key"],
                            slug=slug,
                            title=title,
                            repo=args.repo,
                            config_rel=cfg_rel,
                            machine_shape=repush_shape,
                            dual_arm=args.dual_arm,
                            slot_b_config_rel=slot_b_cfg,
                        )
                        ok_push, ver_num, push_err = parse_kaggle_push_response(resp_txt)
                        if ok_push:
                            slot_shapes[slug] = repush_shape
                            print(f"[{ts}] AUTO-REPUSH {tag} OK ({repush_shape}, v{ver_num}): {resp_txt[:120]}", flush=True)
                            _notify_android(
                                f"Jumpvex {tag} Auto-Repush #{attempt}",
                                f"Repushed on {repush_shape} for {slug} (v{ver_num})",
                            )
                        else:
                            print(f"[{ts}] AUTO-REPUSH {tag} REJECTED: {push_err}", flush=True)
                            if "maximum batch gpu" in push_err.lower():
                                guard.repush_count[slug] = guard.max_repush
                                guard.manual_alerted[slug] = True
                                print(
                                    f"[{ts}] ACTION NEEDED: Kaggle 2-GPU batch limit reached -> Clear stuck sessions in Kaggle Active Events!",
                                    flush=True,
                                )
                            _notify_android(
                                f"Jumpvex {tag} Push Rejected!",
                                f"{push_err[:120]}",
                            )
                    except Exception as repush_exc:
                        print(f"[{ts}] AUTO-REPUSH {tag} FAILED: {repush_exc}", flush=True)
                        _notify_android(
                            f"Jumpvex {tag} Ghost Queue!",
                            f"Auto-repush failed ({repush_exc}); cancel {slug} in Active Events",
                        )
                elif action == "alert_manual":
                    print(
                        f"[{ts}] GHOST QUEUE PERSISTING on {tag} after {args.max_repush} auto-repushes -> Cancel ONLY {slug} in Kaggle Active Events!",
                        flush=True,
                    )
                    _notify_android(
                        f"Jumpvex {tag} GHOST QUEUE!",
                        f"Still queued after {args.max_repush} auto-repushes on {slot_shapes.get(slug, initial_shape)}. Cancel {slug} in Active Events.",
                    )

                if status == "complete":
                    try:
                        log_txt = _fetch_kaggle_log(cred["username"], slug, hdr)
                        expected_exp_id = _read_expected_experiment_id(args.repo, cfg_rel)
                        if log_txt and is_stale_kaggle_log(log_txt, expected_exp_id):
                            row[-1] = f"{tag}=complete(stale-prev-run, waiting...)"
                        elif log_txt:
                            dst = args.out_dir / out_name
                            dst.write_text(log_txt, encoding="utf-8")
                            summary = _quick_xray_summary(log_txt)
                            done_status[slug] = "SAVED"
                            saved_files.append(dst)
                            completed_summaries.append((tag, summary, cfg_rel))
                            print(f"[{ts}] SAVED {dst} ({len(log_txt)} bytes) -> {summary}", flush=True)
                            fr_note = sync_or_remind_flight_recorder(args.repo, args.out_dir, tag, cfg_rel)
                            print(f"[{ts}] {fr_note}", flush=True)
                            _notify_android(f"Jumpvex {tag} DONE", summary)
                    except Exception as log_exc:
                        print(f"[{ts}] Log fetch error for {tag}: {log_exc}", file=sys.stderr, flush=True)
                elif status in ("error", "cancelacknowledged"):
                    saved_err_log = False
                    stale_terminal = False
                    try:
                        log_txt = _fetch_kaggle_log(cred["username"], slug, hdr)
                        expected_exp_id = _read_expected_experiment_id(args.repo, cfg_rel)
                        if status in ("error", "cancelacknowledged") and log_txt and is_stale_kaggle_log(log_txt, expected_exp_id):
                            stale_terminal = True
                            row[-1] = f"{tag}={status}(stale-prev-run, waiting...)"
                        elif log_txt:
                            dst = args.out_dir / out_name
                            dst.write_text(log_txt, encoding="utf-8")
                            summary = _quick_xray_summary(log_txt)
                            saved_files.append(dst)
                            saved_err_log = True
                            print(f"[{ts}] SAVED ERROR LOG {dst} ({len(log_txt)} bytes) -> {summary}", flush=True)
                    except Exception as err_log_exc:
                        print(f"[{ts}] Error-log fetch error for {tag}: {err_log_exc}", file=sys.stderr, flush=True)
                    if not stale_terminal:
                        done_status[slug] = "ERR_SAVED" if saved_err_log else "ERROR"
                        _notify_android(f"Jumpvex {tag} {status.upper()}", err[:120] or "Check saved Kaggle log")
            except Exception as poll_exc:
                print(f"[{ts}] Poll error for {tag}: {poll_exc}", file=sys.stderr, flush=True)
                row.append(f"{tag}=net_err")
        print(f"[{ts}] " + " | ".join(row), flush=True)
        if len(done_status) < len(slots):
            time.sleep(max(3, args.interval))

    if saved_files:
        zip_path = _bundle_logs_zip(saved_files, args.out_dir / f"{args.prefix}_kaggle_logs.zip", prefix=args.prefix)
        with zipfile.ZipFile(zip_path, "r") as zf_check:
            zipped_count = len(zf_check.namelist())
        zip_kb = zip_path.stat().st_size / 1024.0
        print(f"ZIPPED {zipped_count} log(s) -> {zip_path} ({zip_kb:.1f} KB)", flush=True)
        if completed_summaries:
            print("=== COMPLETED WAVE SUMMARY ===", flush=True)
            for tag, summary, _ in completed_summaries:
                print(f"  {tag}: {summary}", flush=True)
        _notify_android(f"Jumpvex {args.prefix} ZIP READY", f"{zip_path.name} ({zip_kb:.1f} KB)")
    print("ALL SLOTS FINISHED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

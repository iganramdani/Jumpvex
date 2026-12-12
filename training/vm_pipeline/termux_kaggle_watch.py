#!/usr/bin/env python3
"""Termux one-command Kaggle GPU dual-slot watcher with Android notifications and local X-Ray summary."""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path


def _notify_android(title: str, content: str) -> None:
    if shutil.which("termux-notification") is None:
        return
    try:
        subprocess.run(
            ["termux-notification", "--title", title, "--content", content, "--vibrate", "200,100,200"],
            check=False,
            timeout=10,
        )
    except Exception:
        pass


def _quick_xray_summary(raw_log_json: str) -> str:
    try:
        chunks = json.loads(raw_log_json)
        text = "".join(c.get("data", "") for c in chunks)
    except Exception:
        text = raw_log_json
    m_unc = re.search(
        r"Unconstrained best aggregate:\s*\{[^}]*\"negative_fp\":\s*([0-9]+)[^}]*\"strict_acc\":\s*([0-9.]+)[^}]*\"vol_acc\":\s*([0-9.]+)",
        text,
        re.DOTALL,
    )
    if m_unc:
        fp, strict, vol = m_unc.group(1), m_unc.group(2), m_unc.group(3)
        return f"Strict={strict}% | Vol={vol}% | NegFP={fp}"
    if "Traceback" in text or "ERROR" in text:
        return "ERROR detected in log"
    return "completed (inspect log)"


def _bundle_logs_zip(saved_paths: list[Path], out_zip: Path) -> Path:
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in saved_paths:
            if path.is_file():
                zf.write(path, arcname=path.name)
    return out_zip


def _fetch_kaggle_log(username: str, slug: str, hdr: dict[str, str]) -> str:
    out_url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={slug}"
    out_obj = json.loads(
        urllib.request.urlopen(urllib.request.Request(out_url, headers=hdr), timeout=60).read().decode("utf-8")
    )
    return str(out_obj.get("log", "") or "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="exp024", help="Output filename prefix (e.g. exp021 -> exp021a_kaggle_full_logs.txt)")
    parser.add_argument("--interval", type=int, default=10, help="Polling interval in seconds")
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "storage/downloads")
    parser.add_argument("--slot-a", default="jumpvex-v20-kaggle-gpu-retrain")
    parser.add_argument("--slot-b", default="jumpvex-v20-kaggle-gpu-retrain-b")
    args = parser.parse_args()

    cred = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    auth = base64.b64encode(f"{cred['username']}:{cred['key']}".encode()).decode()
    hdr = {"Authorization": f"Basic {auth}"}
    slots = {
        args.slot_a: f"{args.prefix}a_kaggle_full_logs.txt",
        args.slot_b: f"{args.prefix}b_kaggle_full_logs.txt",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done_status: dict[str, str] = {}
    saved_files: list[Path] = []

    while len(done_status) < len(slots):
        ts = time.strftime("%H:%M:%S")
        row: list[str] = []
        for slug, out_name in slots.items():
            tag = out_name.split("_")[0]
            if slug in done_status:
                row.append(f"{tag}={done_status[slug]}")
                continue
            try:
                st_url = f"https://www.kaggle.com/api/v1/kernels/status?userName={cred['username']}&kernelSlug={slug}"
                st = json.loads(urllib.request.urlopen(urllib.request.Request(st_url, headers=hdr), timeout=30).read().decode("utf-8"))
                status = str(st.get("status", "?")).lower()
                err = st.get("failureMessage") or ""
                row.append(f"{tag}={status}" + (f"({err[:40]})" if err else ""))
                if status == "complete":
                    try:
                        log_txt = _fetch_kaggle_log(cred["username"], slug, hdr)
                        if log_txt:
                            dst = args.out_dir / out_name
                            dst.write_text(log_txt, encoding="utf-8")
                            summary = _quick_xray_summary(log_txt)
                            done_status[slug] = "SAVED"
                            saved_files.append(dst)
                            print(f"[{ts}] SAVED {dst} ({len(log_txt)} bytes) -> {summary}", flush=True)
                            _notify_android(f"Jumpvex {tag} DONE", summary)
                    except Exception:
                        pass
                elif status in ("error", "cancelacknowledged"):
                    saved_err_log = False
                    try:
                        log_txt = _fetch_kaggle_log(cred["username"], slug, hdr)
                        if log_txt:
                            dst = args.out_dir / out_name
                            dst.write_text(log_txt, encoding="utf-8")
                            summary = _quick_xray_summary(log_txt)
                            saved_files.append(dst)
                            saved_err_log = True
                            print(f"[{ts}] SAVED ERROR LOG {dst} ({len(log_txt)} bytes) -> {summary}", flush=True)
                    except Exception:
                        pass
                    done_status[slug] = "ERR_SAVED" if saved_err_log else "ERROR"
                    _notify_android(f"Jumpvex {tag} {status.upper()}", err[:120] or "Check saved Kaggle log")
            except Exception:
                row.append(f"{tag}=net_err")
        print(f"[{ts}] " + " | ".join(row), flush=True)
        if len(done_status) < len(slots):
            time.sleep(max(3, args.interval))

    if saved_files:
        zip_path = _bundle_logs_zip(saved_files, args.out_dir / f"{args.prefix}_kaggle_logs.zip")
        zip_kb = zip_path.stat().st_size / 1024.0
        print(f"ZIPPED {len(saved_files)} log(s) -> {zip_path} ({zip_kb:.1f} KB)", flush=True)
        _notify_android(f"Jumpvex {args.prefix} ZIP READY", f"{zip_path.name} ({zip_kb:.1f} KB)")
    print("ALL SLOTS FINISHED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Dual-Slot Termux launcher for Jumpvex Global Teacher v8 (Slot A: v8a Murni Foot-Harmonic + Gate-Negs vs Slot B: v8b Brutal + Invariant DINOv2 Late-Fusion + 30Hz 6-Trick VAR).

Features:
- Zero re-extraction: mounts permanent YOLO11x-Pose cache (v4) and DINOv2-Small cache (v7b-brutal).
- Strict slug == kebab(newTitle) parity to avoid Kaggle 409 Conflict.
- 15s live polling with single auto-heal repush if stuck in queued.
- Automatic raw log archival + Zero-Trust JGT Flight Recorder sync + run_digest.json generation on completion.
"""

from __future__ import annotations

import base64
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

NOTEBOOK_REL = "training/Jumpvex_Global_Teacher_v8_Kaggle.ipynb"
DATASET_NAME = "jumpvex-global-mp4-v4"
POSE_CACHE_KERNEL = "jumpvex-global-teacher-v4"
DINO_CACHE_KERNEL = "jumpvex-global-teacher-v7b-brutal"


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def push_slot(username: str, api_key: str, nb_text: str, slug: str, title: str, kernel_sources: list[str]) -> dict:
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
        "machineShape": "Gpu",
        "datasetDataSources": [f"{username}/{DATASET_NAME}"],
        "competitionDataSources": [],
        "kernelDataSources": [f"{username}/{ks}" for ks in kernel_sources],
        "modelDataSources": [],
    }).encode("utf-8")
    hdr = _auth_header(username, api_key)
    hdr["Content-Type"] = "application/json"
    req = urllib.request.Request("https://www.kaggle.com/api/v1/kernels/push", data=payload, headers=hdr, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def get_status(username: str, api_key: str, slug: str) -> str:
    url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug}"
    req = urllib.request.Request(url, headers=_auth_header(username, api_key))
    with urllib.request.urlopen(req, timeout=20) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    return str(obj.get("status", "?")).lower()


def fetch_clean_log(username: str, api_key: str, slug: str) -> str:
    url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={slug}"
    req = urllib.request.Request(url, headers=_auth_header(username, api_key))
    with urllib.request.urlopen(req, timeout=30) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    raw = str(obj.get("log", "") or "")
    try:
        items = json.loads(raw)
        if isinstance(items, list):
            return "".join(str(it.get("data", "")) for it in items if isinstance(it, dict))
    except Exception:
        pass
    return raw


def _record_flight_log(repo_root: pathlib.Path, slot_key: str, slot: dict, status_str: str, log_txt: str) -> None:
    """Save clean raw log and auto-sync into training/global_ai/runs/ + JGT_TRAINING_LOG.md."""
    try:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        raw_dir = repo_root / "training" / "global_ai" / "raw_logs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"jgt-v8{slot_key.lower()}-{ts}"
        raw_path = raw_dir / f"{run_id}.log"
        digest_path = raw_dir / f"{run_id}_digest.json"
        raw_path.write_text(log_txt, encoding="utf-8")

        rec_status = "COMPLETED" if "complete" in status_str else ("ABORTED" if "cancel" in status_str else "FAILED")
        fr_script = repo_root / "training" / "global_ai" / "flight_recorder_jgt.py"
        if fr_script.exists():
            cmd = [
                sys.executable,
                str(fr_script),
                "--run-id", run_id,
                "--status", rec_status,
                "--slot", slot_key,
                "--mode", slot["mode"],
                "--config", str(repo_root / slot["config_rel"]),
                "--raw-log", str(raw_path),
                "--digest-out", str(digest_path),
            ]
            subprocess.run(cmd, cwd=str(repo_root), check=False)
    except Exception as exc:
        print(f"[JGT FlightRecorder] Non-fatal auto-record error: {exc}", flush=True)


def main() -> int:
    cred_path = pathlib.Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        print(f"ERROR: Missing {cred_path}", file=sys.stderr)
        return 1
    cred = json.loads(cred_path.read_text(encoding="utf-8"))
    username = str(cred["username"]).strip()
    api_key = str(cred["key"]).strip()

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    nb_tmpl = (repo_root / NOTEBOOK_REL).read_text(encoding="utf-8")

    # Exact slug == kebab(title) match prevents Kaggle 409 Conflict!
    slots = {
        "A": {
            "slug": "jumpvex-global-teacher-v8a-murni",
            "title": "Jumpvex Global Teacher v8a Murni",
            "mode": "A_MURNI",
            "config_rel": "training/global_ai/configs/active_config.json",
            "kernel_sources": [POSE_CACHE_KERNEL],
            "nb": nb_tmpl.replace("__JGT_MODE__", "A_MURNI"),
            "done": False,
            "repushed": False,
        },
        "B": {
            "slug": "jumpvex-global-teacher-v8b-brutal",
            "title": "Jumpvex Global Teacher v8b Brutal",
            "mode": "B_BRUTAL",
            "config_rel": "training/global_ai/configs/v8b_config.json",
            "kernel_sources": [POSE_CACHE_KERNEL, DINO_CACHE_KERNEL],
            "nb": nb_tmpl.replace("__JGT_MODE__", "B_BRUTAL"),
            "done": False,
            "repushed": False,
        },
    }

    for k, s in slots.items():
        resp = push_slot(username, api_key, s["nb"], s["slug"], s["title"], s["kernel_sources"])
        ver = resp.get("versionNumber") or resp.get("versionNumberNullable") or "?"
        print(f"[Slot {k}] Pushed {username}/{s['slug']} v{ver} | machineShape=Gpu | caches={s['kernel_sources']}", flush=True)
        if k == "A":
            time.sleep(5)

    t0 = time.time()
    while not all(s["done"] for s in slots.values()):
        time.sleep(15)
        elapsed = int(time.time() - t0)
        parts = []
        for k, s in slots.items():
            if s["done"]:
                parts.append(f"{k}=done")
                continue
            try:
                st = get_status(username, api_key, s["slug"])
            except Exception as e:
                parts.append(f"{k}=err({e})")
                continue
            parts.append(f"{k}={st}")
            if st == "queued" and elapsed >= 15 and not s["repushed"]:
                s["repushed"] = True
                print(f"[auto-heal] Slot {k} still queued at {elapsed}s -> repushing...", flush=True)
                push_slot(username, api_key, s["nb"], s["slug"], s["title"], s["kernel_sources"])
            if any(tok in st for tok in ("complete", "error", "cancel")):
                s["done"] = True
                print(f"\n================ SLOT {k} ({s['title']}) [{st}] ================")
                log_txt = fetch_clean_log(username, api_key, s["slug"])
                lines = [ln for ln in log_txt.splitlines() if ln.strip()]
                print("\n".join(lines[-65:]))
                _record_flight_log(repo_root, k, s, st, log_txt)
        print(f"[{elapsed:4d}s] " + " | ".join(parts), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

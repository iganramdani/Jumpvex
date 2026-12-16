#!/usr/bin/env python3
"""Dual-Slot Termux launcher for Jumpvex Global Teacher v12 (JGT-v12 Real Advance).

Slots:
- Slot A (A_MURNI): jumpvex-global-teacher-v12a-murni / Jumpvex Global Teacher v12a Murni
- Slot B (B_BRUTAL): jumpvex-global-teacher-v12b-brutal / Jumpvex Global Teacher v12b Brutal

Features:
- Zero re-extraction: mounts permanent datasets (jumpvex-global-mp4-v4, jumpvex-global-sym108-cache)
  and permanent YOLO11x-Pose kernel cache (jumpvex-global-teacher-v4).
- Enforces exact slug == kebab(newTitle) parity to prevent Kaggle HTTP 409 Conflict.
- Locks machineShape to "Gpu" (Kaggle GPU T4 x2).
- Ghost-queue auto-heal timeout = 10 seconds (elapsed >= 10 on queued -> repush once).
- Automatic raw log archival + Zero-Trust JGT Flight Recorder sync on completion.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

NOTEBOOK_REL = "training/Jumpvex_Global_Teacher_v12_Kaggle.ipynb"
DUAL_NOTEBOOK_REL = "training/Jumpvex_Global_Teacher_v12_DualArm_Kaggle.ipynb"
DATASET_SOURCES = (
    "jumpvex-global-mp4-v4",
    "jumpvex-global-sym108-cache",
)
KERNEL_SOURCES = (
    "jumpvex-global-teacher-v4",
)
MACHINE_SHAPE = "Gpu"
GHOST_QUEUE_TIMEOUT_SEC = 10


def kebab_case(title: str) -> str:
    """Convert a Kaggle kernel title into its expected kebab-case slug."""
    s = re.sub(r"[^a-zA-Z0-9]+", "-", title.strip().lower())
    return s.strip("-")


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def build_push_payload(
    username: str,
    nb_text: str,
    slug: str,
    title: str,
    dataset_sources: list[str] | tuple[str, ...] = DATASET_SOURCES,
    kernel_sources: list[str] | tuple[str, ...] = KERNEL_SOURCES,
) -> dict:
    expected_slug = kebab_case(title)
    if slug != expected_slug:
        raise ValueError(
            f"Slug/title parity violation: slug='{slug}' != kebab('{title}')='{expected_slug}'"
        )
    if MACHINE_SHAPE != "Gpu":
        raise ValueError(f"machineShape lock violation: expected 'Gpu', got '{MACHINE_SHAPE}'")
    return {
        "slug": f"{username}/{slug}",
        "newTitle": title,
        "text": nb_text,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "machineShape": MACHINE_SHAPE,
        "datasetDataSources": [
            ds if "/" in ds else f"{username}/{ds}" for ds in dataset_sources
        ],
        "competitionDataSources": [],
        "kernelDataSources": [
            ks if "/" in ks else f"{username}/{ks}" for ks in kernel_sources
        ],
        "modelDataSources": [],
    }


def parse_push_response(resp: dict) -> tuple[int, str]:
    """Validate Kaggle HTTP 200 push JSON; returns (version_number, error_message)."""
    has_err = bool(resp.get("hasError") or resp.get("hasErrorNullable"))
    err_msg = str(resp.get("error") or resp.get("errorNullable") or "").strip()
    ver_raw = resp.get("versionNumber") or resp.get("versionNumberNullable") or 0
    try:
        ver = int(ver_raw)
    except Exception:
        ver = 0
    if has_err or err_msg or ver <= 0:
        return ver, err_msg or f"Kaggle rejected push (hasError={has_err}, versionNumber={ver})"
    return ver, ""


def push_slot(
    username: str,
    api_key: str,
    nb_text: str,
    slug: str,
    title: str,
    dataset_sources: list[str] | tuple[str, ...] = DATASET_SOURCES,
    kernel_sources: list[str] | tuple[str, ...] = KERNEL_SOURCES,
) -> dict:
    payload_obj = build_push_payload(
        username=username,
        nb_text=nb_text,
        slug=slug,
        title=title,
        dataset_sources=dataset_sources,
        kernel_sources=kernel_sources,
    )
    payload = json.dumps(payload_obj).encode("utf-8")
    hdr = _auth_header(username, api_key)
    hdr["Content-Type"] = "application/json"
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/kernels/push",
        data=payload,
        headers=hdr,
        method="POST",
    )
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


def _record_flight_log(
    repo_root: pathlib.Path,
    slot_key: str,
    slot: dict,
    status_str: str,
    log_txt: str,
) -> None:
    """Save clean raw log and auto-sync into training/global_ai/runs/ + JGT_TRAINING_LOG.md."""
    try:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        raw_dir = repo_root / "training" / "global_ai" / "raw_logs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"jgt-v12{slot_key.lower()}-{ts}"
        raw_path = raw_dir / f"{run_id}.log"
        digest_path = raw_dir / f"{run_id}_digest.json"
        raw_path.write_text(log_txt, encoding="utf-8")

        rec_status = (
            "COMPLETED"
            if "complete" in status_str
            else ("ABORTED" if "cancel" in status_str else "FAILED")
        )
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


def get_slot_definitions(nb_tmpl: str) -> dict[str, dict]:
    """Return validated Dual-Slot A/B definitions with strict slug == kebab(title) parity."""
    slots = {
        "A": {
            "slug": "jumpvex-global-teacher-v12a-murni",
            "title": "Jumpvex Global Teacher v12a Murni",
            "mode": "A_MURNI",
            "config_rel": "training/global_ai/configs/active_config.json",
            "dataset_sources": list(DATASET_SOURCES),
            "kernel_sources": list(KERNEL_SOURCES),
            "nb": nb_tmpl.replace("__JGT_MODE__", "A_MURNI"),
            "done": False,
            "repushed": False,
            "saw_active": False,
        },
        "B": {
            "slug": "jumpvex-global-teacher-v12b-brutal",
            "title": "Jumpvex Global Teacher v12b Brutal",
            "mode": "B_BRUTAL",
            "config_rel": "training/global_ai/configs/v12b_config.json",
            "dataset_sources": list(DATASET_SOURCES),
            "kernel_sources": list(KERNEL_SOURCES),
            "nb": nb_tmpl.replace("__JGT_MODE__", "B_BRUTAL"),
            "done": False,
            "repushed": False,
            "saw_active": False,
        },
    }
    for k, s in slots.items():
        if s["slug"] != kebab_case(s["title"]):
            raise ValueError(f"Slot {k} slug/title mismatch: {s['slug']} vs {s['title']}")
    return slots


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-Slot Kaggle GPU T4 x2 launcher for JGT-v12.")
    ap.add_argument("--slot", choices=("A", "B", "AB", "DUAL"), default="AB", help="Which slot(s) to push (DUAL = 1-Slot GPU 0 A_MURNI + GPU 1 B_BRUTAL for Tab 2).")
    ap.add_argument("--dry-run", action="store_true", help="Validate payloads and exit without pushing.")
    args = ap.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    nb_tmpl = (repo_root / NOTEBOOK_REL).read_text(encoding="utf-8")
    all_slots = get_slot_definitions(nb_tmpl)
    if args.slot == "DUAL":
        dual_nb = (repo_root / DUAL_NOTEBOOK_REL).read_text(encoding="utf-8")
        slots = {
            "DUAL": {
                "slug": "jumpvex-global-teacher-v12-dual",
                "title": "Jumpvex Global Teacher v12 Dual",
                "mode": "DUAL_AB",
                "config_rel": "training/global_ai/configs/active_config.json",
                "dataset_sources": list(DATASET_SOURCES),
                "kernel_sources": list(KERNEL_SOURCES),
                "nb": dual_nb,
                "done": False,
                "repushed": False,
                "saw_active": False,
            }
        }
    else:
        active_keys = ["A", "B"] if args.slot == "AB" else [args.slot]
        slots = {k: all_slots[k] for k in active_keys}

    if args.dry_run:
        for k, s in slots.items():
            payload = build_push_payload(
                username="iganramdani",
                nb_text=s["nb"],
                slug=s["slug"],
                title=s["title"],
                dataset_sources=s["dataset_sources"],
                kernel_sources=s["kernel_sources"],
            )
            print(
                f"[DRY-RUN Slot {k}] slug={payload['slug']} | title={payload['newTitle']} | "
                f"machineShape={payload['machineShape']} | datasets={payload['datasetDataSources']} | "
                f"kernels={payload['kernelDataSources']} | ghost_heal={GHOST_QUEUE_TIMEOUT_SEC}s"
            )
        return 0

    cred_path = pathlib.Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        print(f"ERROR: Missing {cred_path}", file=sys.stderr)
        return 1
    cred = json.loads(cred_path.read_text(encoding="utf-8"))
    username = str(cred["username"]).strip()
    api_key = str(cred["key"]).strip()

    for idx_k, (k, s) in enumerate(slots.items()):
        try:
            resp = push_slot(
                username=username,
                api_key=api_key,
                nb_text=s["nb"],
                slug=s["slug"],
                title=s["title"],
                dataset_sources=s["dataset_sources"],
                kernel_sources=s["kernel_sources"],
            )
        except Exception as push_exc:
            print(f"[Slot {k}] ERROR push request failed: {push_exc}", file=sys.stderr, flush=True)
            return 2
        ver, push_err = parse_push_response(resp)
        if push_err:
            print(f"[Slot {k}] ERROR push rejected: {push_err}", file=sys.stderr, flush=True)
            return 2
        print(
            f"[Slot {k}] Pushed {username}/{s['slug']} v{ver} | machineShape={MACHINE_SHAPE} | "
            f"datasets={s['dataset_sources']} | kernels={s['kernel_sources']}",
            flush=True,
        )
        if idx_k + 1 < len(slots):
            time.sleep(5)

    t0 = time.time()
    poll_idx = 0
    while not all(s["done"] for s in slots.values()):
        # Poll at 10s first so ghost-queue auto-heal triggers promptly at elapsed >= 10s
        time.sleep(GHOST_QUEUE_TIMEOUT_SEC if poll_idx == 0 else 15)
        poll_idx += 1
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
            if any(tok in st for tok in ("queued", "running")):
                s["saw_active"] = True
            parts.append(f"{k}={st}")
            if st == "queued" and elapsed >= GHOST_QUEUE_TIMEOUT_SEC and not s["repushed"]:
                s["repushed"] = True
                print(
                    f"[auto-heal] Slot {k} still queued at {elapsed}s (>= {GHOST_QUEUE_TIMEOUT_SEC}s) -> repushing once...",
                    flush=True,
                )
                try:
                    r_resp = push_slot(
                        username=username,
                        api_key=api_key,
                        nb_text=s["nb"],
                        slug=s["slug"],
                        title=s["title"],
                        dataset_sources=s["dataset_sources"],
                        kernel_sources=s["kernel_sources"],
                    )
                    _, r_err = parse_push_response(r_resp)
                    if r_err:
                        print(f"[auto-heal] Slot {k} repush rejected: {r_err}", file=sys.stderr, flush=True)
                except Exception as repush_exc:
                    print(f"[auto-heal] Slot {k} repush request failed: {repush_exc}", file=sys.stderr, flush=True)
            if any(tok in st for tok in ("complete", "error", "cancel")):
                if (not s["saw_active"]) and (elapsed < 45):
                    parts[-1] = f"{k}=stale_{st}_wait"
                    continue
                s["done"] = True
                print(f"\n================ SLOT {k} ({s['title']}) [{st}] ================")
                try:
                    log_txt = fetch_clean_log(username, api_key, s["slug"])
                except Exception as log_exc:
                    print(f"[Slot {k}] ERROR fetching log: {log_exc}", file=sys.stderr, flush=True)
                    log_txt = f"ERROR fetching log: {log_exc}\n"
                lines = [ln for ln in log_txt.splitlines() if ln.strip()]
                print("\n".join(lines[-85:]))
                _record_flight_log(repo_root, k, s, st, log_txt)
        print(f"[{elapsed:4d}s] " + " | ".join(parts), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

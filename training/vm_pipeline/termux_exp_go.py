#!/usr/bin/env python3
"""One-command Android Termux automation for Jumpvex experiments.

Automates:
  1. Finding the newest matching git bundle in ~/storage/downloads (handles Android .txt/(1) renames),
     pulling refs/heads/main, and pushing to GitHub origin main.
  2. Pushing Kaggle GPU Slot A (active_config.json) and Slot B (<prefix>b_config.json) via
     pure-Python stdlib REST API (~/.kaggle/kaggle.json) with staggered GPU launch and Auto-Switch
     GPU pool support (default machineShape='Gpu', optional '--gpu t4').
  3. Launching termux_kaggle_watch.py --prefix <prefix> with 3-minute per-slot ghost-queue auto-heal
     and automatic Gpu <-> NvidiaTeslaT4 fallback on ghost-queue repush.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Optional

NOTEBOOK_REL = "training/Jumpvex_v20_Kaggle_GPU_Retrain.ipynb"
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


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    auth = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {auth}"}


def parse_kaggle_push_response(raw_text: str) -> tuple[bool, int, str]:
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


def find_latest_bundle(downloads_dir: pathlib.Path, prefix: str) -> Optional[pathlib.Path]:
    """Return the newest bundle file in downloads_dir matching prefix (handles .bundle.txt)."""
    if not downloads_dir.exists():
        return None
    needle = prefix.lower()
    candidates = [
        p for p in downloads_dir.iterdir()
        if p.is_file() and needle in p.name.lower() and "bundle" in p.name.lower()
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def build_kaggle_push_payload(
    username: str,
    slug_suffix: str,
    title: str,
    notebook_text: str,
    machine_shape: str = DEFAULT_MACHINE_SHAPE,
    kernel_data_sources: Optional[tuple[str, ...] | list[str]] = DEFAULT_KERNEL_DATA_SOURCES,
) -> bytes:
    """Build Kaggle kernels/push JSON payload (locked to machineShape='Gpu' and JGT-v12.1A Teacher mount)."""
    k_sources = [
        str(ks) if "/" in str(ks) else f"{username}/{ks}"
        for ks in (kernel_data_sources or ())
        if str(ks).strip()
    ]
    return json.dumps({
        "slug": f"{username}/{slug_suffix}",
        "newTitle": title,
        "text": notebook_text,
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


def push_kaggle_kernel(username: str, api_key: str, payload: bytes) -> str:
    """Push a Kaggle kernel notebook using pure-Python stdlib HTTP Basic or KGAT Bearer auth."""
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


def fetch_kaggle_status(username: str, api_key: str, slug_suffix: str) -> str:
    """Fetch lowercase status string for a Kaggle kernel slug."""
    url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug_suffix}"
    req = urllib.request.Request(url, headers=_auth_header(username, api_key))
    with urllib.request.urlopen(req, timeout=20) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    return str(obj.get("status", "?")).lower()


def wait_stagger_before_slot_b(
    username: str,
    api_key: str,
    slot_a_slug: str,
    stagger_sec: int,
) -> None:
    """Wait briefly until Slot A leaves 'queued' (or stagger_sec elapses) to prevent simultaneous ghost queues."""
    if stagger_sec <= 0:
        return
    deadline = time.monotonic() + stagger_sec
    print(f"[GO] Staggering Slot B up to {stagger_sec}s so Slot A acquires GPU first...", flush=True)
    while time.monotonic() < deadline:
        time.sleep(min(5.0, max(1.0, deadline - time.monotonic())))
        try:
            st = fetch_kaggle_status(username, api_key, slot_a_slug)
            if st != "queued":
                print(f"[GO] Slot A status is '{st}' -> proceeding to push Slot B.", flush=True)
                return
        except Exception as exc:
            print(f"[GO] Status poll warning for {slot_a_slug}: {exc}", file=sys.stderr, flush=True)


def run_step(cmd: list[str], cwd: pathlib.Path) -> None:
    print(f"[GO] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="One-command Jumpvex Termux pull/push + Kaggle dual-slot launcher.")
    parser.add_argument("prefix", help="Experiment prefix, e.g. exp037")
    parser.add_argument("--repo", default=str(pathlib.Path.home() / "Jumpvex"), help="Path to Jumpvex git repository")
    parser.add_argument("--downloads", default=str(pathlib.Path.home() / "storage" / "downloads"), help="Termux Downloads directory")
    parser.add_argument("--kaggle-json", default=str(pathlib.Path.home() / ".kaggle" / "kaggle.json"), help="Path to kaggle.json")
    parser.add_argument("--slot-b-config", default="", help="Optional explicit Slot B config path relative to repo")
    parser.add_argument("--slot-a-only", action="store_true", help="Push and watch only Slot A")
    parser.add_argument("--slot-b-only", action="store_true", help="Push and watch only Slot B")
    parser.add_argument("--dual-arm", action="store_true", help="1-Slot Dual-Arm mode (GPU 0=Arm A Murni, GPU 1=Arm B Eksperimen; leaves Kaggle Slot 2 free for Tab 2 Teacher)")
    parser.add_argument("--gpu", choices=["auto", "t4"], default="auto", help="Initial Kaggle GPU pool: 'auto' (Gpu, default) or 't4' (NvidiaTeslaT4)")
    parser.add_argument("--stagger-sec", type=int, default=0, help="Seconds to wait between Slot A and Slot B push (default 0s = immediate)")
    parser.add_argument("--ghost-timeout", type=int, default=10, help="Ghost-queue auto-repush timeout in seconds (default 10s)")
    parser.add_argument("--skip-git", action="store_true", help="Skip git bundle pull and git push")
    parser.add_argument("--skip-watch", action="store_true", help="Skip launching termux_kaggle_watch.py")
    args = parser.parse_args(argv)

    if args.slot_a_only and args.slot_b_only:
        print("[GO] ERROR: --slot-a-only and --slot-b-only cannot both be set.", file=sys.stderr)
        return 2

    repo = pathlib.Path(args.repo).expanduser().resolve()
    downloads = pathlib.Path(args.downloads).expanduser().resolve()
    prefix = args.prefix.strip()
    machine_shape = resolve_machine_shape(args.gpu)

    if not args.skip_git:
        bundle = find_latest_bundle(downloads, prefix)
        if bundle is None:
            print(f"[GO] ERROR: No bundle matching '*{prefix}*bundle*' found in {downloads}", file=sys.stderr)
            return 2
        print(f"[GO] Found bundle: {bundle.name}")
        run_step(["git", "pull", str(bundle), "refs/heads/main"], cwd=repo)
        run_step(["git", "push", "origin", "main"], cwd=repo)

    kaggle_creds = json.loads(pathlib.Path(args.kaggle_json).expanduser().read_text(encoding="utf-8"))
    username = kaggle_creds["username"]
    api_key = kaggle_creds["key"]

    nb_text = (repo / NOTEBOOK_REL).read_text(encoding="utf-8")
    slot_a_slug = "jumpvex-v20-kaggle-gpu-retrain"
    slot_b_slug = "jumpvex-v20-kaggle-gpu-retrain-b"
    slot_b_rel = args.slot_b_config.strip() or f"training/configs/{prefix}b_config.json"

    pushed_a = False
    pushed_b = False

    if args.dual_arm:
        if not (repo / slot_b_rel).exists():
            print(f"[GO] ERROR: --dual-arm requires Slot B config at {slot_b_rel}", file=sys.stderr)
            return 2
        nb_dual = nb_text.replace("JUMPVEX_DUAL_ARM_DEFAULT = False", "JUMPVEX_DUAL_ARM_DEFAULT = True")
        nb_dual = nb_dual.replace("JUMPVEX_CONFIG_B_DEFAULT = ''", f"JUMPVEX_CONFIG_B_DEFAULT = '{slot_b_rel}'")
        payload_a = build_kaggle_push_payload(
            username=username,
            slug_suffix=slot_a_slug,
            title="Jumpvex v20 Kaggle GPU Retrain",
            notebook_text=nb_dual,
            machine_shape=machine_shape,
        )
        print(f"[GO] Pushing 1-Slot Dual-Arm Student (GPU 0=Murni, GPU 1={slot_b_rel}, machineShape={machine_shape})...")
        resp_a = push_kaggle_kernel(username, api_key, payload_a)
        print(resp_a)
        ok_a, _, err_a = parse_kaggle_push_response(resp_a)
        if ok_a:
            pushed_a = True
        else:
            print(f"[GO] ERROR: Kaggle rejected Dual-Arm push: {err_a}", file=sys.stderr)
    elif not args.slot_b_only:
        payload_a = build_kaggle_push_payload(
            username=username,
            slug_suffix=slot_a_slug,
            title="Jumpvex v20 Kaggle GPU Retrain",
            notebook_text=nb_text,
            machine_shape=machine_shape,
        )
        print(f"[GO] Pushing Kaggle Slot A (machineShape={machine_shape})...")
        resp_a = push_kaggle_kernel(username, api_key, payload_a)
        print(resp_a)
        ok_a, _, err_a = parse_kaggle_push_response(resp_a)
        if ok_a:
            pushed_a = True
        else:
            print(f"[GO] ERROR: Kaggle rejected Slot A push: {err_a}", file=sys.stderr)

    if (not args.slot_a_only) and (not args.dual_arm):
        if (repo / slot_b_rel).exists():
            if pushed_a and args.stagger_sec > 0:
                wait_stagger_before_slot_b(username, api_key, slot_a_slug, args.stagger_sec)
            nb_text_b = nb_text.replace(DEFAULT_CONFIG_REL, slot_b_rel)
            payload_b = build_kaggle_push_payload(
                username=username,
                slug_suffix=slot_b_slug,
                title="Jumpvex v20 Kaggle GPU Retrain B",
                notebook_text=nb_text_b,
                machine_shape=machine_shape,
            )
            print(f"[GO] Pushing Kaggle Slot B ({slot_b_rel}, machineShape={machine_shape})...")
            resp_b = push_kaggle_kernel(username, api_key, payload_b)
            print(resp_b)
            ok_b, _, err_b = parse_kaggle_push_response(resp_b)
            if ok_b:
                pushed_b = True
            else:
                print(f"[GO] ERROR: Kaggle rejected Slot B push: {err_b}", file=sys.stderr)
        else:
            print(f"[GO] Skipping Slot B (no config at {slot_b_rel})")

    if not pushed_a and not pushed_b:
        print("[GO] ERROR: No Kaggle slot was accepted. Clear stuck sessions in Kaggle Active Events and retry.", file=sys.stderr)
        return 1

    if not args.skip_watch:
        only_slot = "both"
        if pushed_a and not pushed_b:
            only_slot = "a"
        elif pushed_b and not pushed_a:
            only_slot = "b"
        watch_cmd = [
            sys.executable,
            "training/vm_pipeline/termux_kaggle_watch.py",
            "--prefix", prefix,
            "--only-slot", only_slot,
            "--gpu", args.gpu,
            "--ghost-timeout", str(args.ghost_timeout),
            "--repo", str(repo),
        ]
        if args.dual_arm:
            watch_cmd.append("--dual-arm")
        if args.slot_b_config.strip() or args.dual_arm:
            watch_cmd.extend(["--slot-b-config", slot_b_rel])
        run_step(watch_cmd, cwd=repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

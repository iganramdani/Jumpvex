#!/usr/bin/env python3
"""One-command Android Termux automation for Jumpvex experiments.

Automates:
  1. Finding the newest matching git bundle in ~/storage/downloads (handles Android .txt/(1) renames),
     pulling refs/heads/main, and pushing to GitHub origin main.
  2. Pushing Kaggle GPU T4 Slot A (active_config.json) and Slot B (<prefix>b_config.json) via
     pure-Python stdlib REST API (~/.kaggle/kaggle.json).
  3. Launching termux_kaggle_watch.py --prefix <prefix> to poll, download, auto-zip, and notify.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import subprocess
import sys
import urllib.request
from typing import Optional

NOTEBOOK_REL = "training/Jumpvex_v20_Kaggle_GPU_Retrain.ipynb"
DEFAULT_CONFIG_REL = "training/configs/active_config.json"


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
) -> bytes:
    """Build Kaggle kernels/push JSON payload for NvidiaTeslaT4 GPU."""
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
        "machineShape": "NvidiaTeslaT4",
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
    }).encode("utf-8")


def push_kaggle_kernel(username: str, api_key: str, payload: bytes) -> str:
    """Push a Kaggle kernel notebook using pure-Python stdlib HTTP Basic Auth."""
    auth = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/kernels/push",
        data=payload,
        headers={
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def run_step(cmd: list[str], cwd: pathlib.Path) -> None:
    print(f"[GO] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="One-command Jumpvex Termux pull/push + Kaggle dual-slot launcher.")
    parser.add_argument("prefix", help="Experiment prefix, e.g. exp026")
    parser.add_argument("--repo", default=str(pathlib.Path.home() / "Jumpvex"), help="Path to Jumpvex git repository")
    parser.add_argument("--downloads", default=str(pathlib.Path.home() / "storage" / "downloads"), help="Termux Downloads directory")
    parser.add_argument("--kaggle-json", default=str(pathlib.Path.home() / ".kaggle" / "kaggle.json"), help="Path to kaggle.json")
    parser.add_argument("--slot-b-config", default="", help="Optional explicit Slot B config path relative to repo")
    parser.add_argument("--skip-git", action="store_true", help="Skip git bundle pull and git push")
    parser.add_argument("--skip-watch", action="store_true", help="Skip launching termux_kaggle_watch.py")
    args = parser.parse_args(argv)

    repo = pathlib.Path(args.repo).expanduser().resolve()
    downloads = pathlib.Path(args.downloads).expanduser().resolve()
    prefix = args.prefix.strip()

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

    # Push Slot A
    payload_a = build_kaggle_push_payload(
        username=username,
        slug_suffix="jumpvex-v20-kaggle-gpu-retrain",
        title="Jumpvex v20 Kaggle GPU Retrain",
        notebook_text=nb_text,
    )
    print("[GO] Pushing Kaggle Slot A...")
    print(push_kaggle_kernel(username, api_key, payload_a))

    # Push Slot B if matching <prefix>b_config.json exists
    slot_b_rel = args.slot_b_config.strip() or f"training/configs/{prefix}b_config.json"
    if (repo / slot_b_rel).exists():
        nb_text_b = nb_text.replace(DEFAULT_CONFIG_REL, slot_b_rel)
        payload_b = build_kaggle_push_payload(
            username=username,
            slug_suffix="jumpvex-v20-kaggle-gpu-retrain-b",
            title="Jumpvex v20 Kaggle GPU Retrain B",
            notebook_text=nb_text_b,
        )
        print(f"[GO] Pushing Kaggle Slot B ({slot_b_rel})...")
        print(push_kaggle_kernel(username, api_key, payload_b))
    else:
        print(f"[GO] Skipping Slot B (no config at {slot_b_rel})")

    if not args.skip_watch:
        run_step(
            [sys.executable, "training/vm_pipeline/termux_kaggle_watch.py", "--prefix", prefix],
            cwd=repo,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

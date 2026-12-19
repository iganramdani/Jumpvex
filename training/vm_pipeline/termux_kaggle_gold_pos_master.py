#!/usr/bin/env python3
"""
Termux 5-Job Parallel Kaggle CPU Gold Positive (4-Referee AI Global VAR) +
Unified 1-Master Extra Train (`extra_train_master.jvxbin`) Launcher.

Zero external dependencies (pure Python stdlib, Termux Python 3.14 ARM64 compatible).
Enforces exact `slug == kebab(newTitle)` parity and `enableGpu: false` (0% GPU).

Subcommands:
  push   -> Launch 5 parallel 4-vCPU Gold Positive 4-Referee VAR shards (20 vCPU total)
  status -> Show live status of all 5 Gold Positive shards + master merger
  logs   -> Print tail stdout summary of all 5 Gold Positive shards + master merger
  merge  -> Launch 1 fast Kaggle CPU job to append-merge HN2 (443) + Gold Pos shards
            into ONE canonical `extra_train_master.jvxbin` (0% Silver)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import termux_kaggle_harvest_v2_hn as hn_cli  # noqa: E402

REPO_URL = "https://github.com/iganramdani/Jumpvex.git"
NUM_SHARDS = 5

POSITIVE_DATASET_SOURCES = [
    "matthewjansen/ucf101-action-recognition",
    "rohanmallick/kinetics-train-5per",
]

SHARD_SPECS = [
    (i, f"jumpvex-pos-var-cpu-s{i}", f"Jumpvex Pos Var CPU S{i}")
    for i in range(NUM_SHARDS)
]
MASTER_MERGE_SLUG = "jumpvex-extra-master-merge"
MASTER_MERGE_TITLE = "Jumpvex Extra Master Merge"
REF4_KERNEL_SLUG = "jumpvex-ref4-dinoraft-train"
HN2_MERGE_KERNEL_SLUG = "jumpvex-hn2-cpu-merge"


def kebab_title(title: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')


def _shard_script_text(shard_id: int, max_per_dataset: int) -> str:
    return (
        "import subprocess, sys\n"
        "def run(cmd):\n"
        "    print('>>>', ' '.join(cmd), flush=True)\n"
        "    subprocess.run(cmd, check=True)\n"
        "run([sys.executable, '-m', 'pip', 'install', '-q', 'mediapipe', 'onnxruntime', 'opencv-python-headless', 'scipy'])\n"
        f"run(['git', 'clone', '--depth', '1', '{REPO_URL}', '/tmp/Jumpvex'])\n"
        "run([sys.executable, '/tmp/Jumpvex/training/vm_pipeline/kaggle_harvest_gold_pos_var_shard.py', "
        f"'--shard-id', '{shard_id}', '--num-shards', '{NUM_SHARDS}', "
        f"'--max-per-dataset', '{max_per_dataset}', '--out-dir', '/kaggle/working'])\n"
    )


def _master_merge_script_text() -> str:
    return (
        "import subprocess, sys\n"
        "def run(cmd):\n"
        "    print('>>>', ' '.join(cmd), flush=True)\n"
        "    subprocess.run(cmd, check=True)\n"
        f"run(['git', 'clone', '--depth', '1', '{REPO_URL}', '/tmp/Jumpvex'])\n"
        "run([sys.executable, '/tmp/Jumpvex/training/vm_pipeline/kaggle_merge_extra_train_master.py', "
        "'--input-root', '/kaggle/input', '--out-dir', '/kaggle/working'])\n"
    )


def build_pos_shard_payload(
    username: str,
    shard_id: int,
    max_per_dataset: int = 250,
) -> dict[str, Any]:
    _, slug, title = SHARD_SPECS[shard_id]
    assert slug == kebab_title(title), f"Slug mismatch: {slug} != {kebab_title(title)}"
    return {
        "slug": f"{username}/{slug}",
        "newTitle": title,
        "text": _shard_script_text(shard_id, max_per_dataset),
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": False,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": list(POSITIVE_DATASET_SOURCES),
        "competitionDataSources": [],
        "kernelDataSources": [f"{username}/{REF4_KERNEL_SLUG}"],
        "categoryIds": [],
    }


def build_master_merge_payload(username: str, extra_kernel_sources: list[str] | None = None) -> dict[str, Any]:
    assert MASTER_MERGE_SLUG == kebab_title(MASTER_MERGE_TITLE)
    k_sources = [f"{username}/{HN2_MERGE_KERNEL_SLUG}"] + [
        f"{username}/{slug}" for _, slug, _ in SHARD_SPECS
    ]
    for extra in extra_kernel_sources or []:
        ref = extra if "/" in extra else f"{username}/{extra}"
        if ref not in k_sources:
            k_sources.append(ref)
    return {
        "slug": f"{username}/{MASTER_MERGE_SLUG}",
        "newTitle": MASTER_MERGE_TITLE,
        "text": _master_merge_script_text(),
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": False,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": k_sources,
        "categoryIds": [],
    }


def cmd_push(username: str, api_key: str, max_per_dataset: int) -> int:
    hdr = hn_cli._auth_header(username, api_key)
    print(f"Pushing {NUM_SHARDS} parallel Kaggle CPU Gold Positive 4-Referee VAR jobs (20 vCPU, 0% GPU)...")
    ok = 0
    for shard_id, slug, _ in SHARD_SPECS:
        payload = build_pos_shard_payload(username, shard_id, max_per_dataset=max_per_dataset)
        code, resp = hn_cli._req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
        err = resp.get("error") or resp.get("errorMessage")
        if code == 200 and not err:
            ok += 1
            print(f"  [OK] GoldPos Shard {shard_id} -> {username}/{slug} (v{resp.get('versionNumber', '?')})")
        else:
            print(f"  [ERR] GoldPos Shard {shard_id} ({code}): {resp}")
    print(f"Launched {ok}/{NUM_SHARDS} parallel Gold Positive 4-Referee VAR CPU jobs.")
    return 0 if ok == NUM_SHARDS else 1


def cmd_status(username: str, api_key: str) -> int:
    hdr = hn_cli._auth_header(username, api_key)
    all_slugs = [slug for _, slug, _ in SHARD_SPECS] + [MASTER_MERGE_SLUG]
    for slug in all_slugs:
        url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug}"
        code, resp = hn_cli._req_json(url, hdr)
        st = resp.get("status", f"HTTP_{code}")
        fail = resp.get("failureMessage") or ""
        print(f"  {slug:28s} -> {st}" + (f" ({fail})" if fail else ""))
    return 0


def cmd_logs(username: str, api_key: str, tail: int = 8) -> int:
    hdr = hn_cli._auth_header(username, api_key)
    all_slugs = [slug for _, slug, _ in SHARD_SPECS] + [MASTER_MERGE_SLUG]
    for slug in all_slugs:
        url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={slug}"
        code, resp = hn_cli._req_json(url, hdr)
        print(f"=== {slug} (HTTP {code}) ===")
        raw_log = str(resp.get("log") or "")
        if not raw_log:
            print("  (no log yet)")
            continue
        for line in raw_log.splitlines()[-tail:]:
            print(" ", line)
    return 0


def cmd_merge(username: str, api_key: str) -> int:
    hdr = hn_cli._auth_header(username, api_key)
    payload = build_master_merge_payload(username)
    code, resp = hn_cli._req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
    err = resp.get("error") or resp.get("errorMessage")
    if code == 200 and not err:
        print(f"[OK] Master Merger launched -> {username}/{MASTER_MERGE_SLUG} (v{resp.get('versionNumber', '?')})")
        return 0
    print(f"[ERR] Master Merger failed ({code}): {resp}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Termux 5-Job Kaggle Gold Positive 4-Referee VAR + Master Merger")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_push = sub.add_parser("push")
    p_push.add_argument("--max-per-dataset", type=int, default=250)
    sub.add_parser("status")
    p_logs = sub.add_parser("logs")
    p_logs.add_argument("--tail", type=int, default=8)
    sub.add_parser("merge")
    args = parser.parse_args(argv)

    username, api_key = hn_cli._load_creds()
    if args.cmd == "push":
        return cmd_push(username, api_key, max_per_dataset=args.max_per_dataset)
    if args.cmd == "status":
        return cmd_status(username, api_key)
    if args.cmd == "logs":
        return cmd_logs(username, api_key, tail=args.tail)
    if args.cmd == "merge":
        return cmd_merge(username, api_key)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

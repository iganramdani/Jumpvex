#!/usr/bin/env python3
"""
Termux Pure-Python Stdlib Orchestrator for 5-Session Parallel Kaggle CPU Harvest v2
(5 jobs x 4 vCPU = 20 vCPU total, 0% GPU quota, native mounted Kaggle datasets).

Subcommands:
  push    -> Launches 5 parallel Kaggle CPU jobs (jumpvex-hn2-cpu-s0..s4)
  status  -> Checks live status of all 5 shard jobs + merger job
  merge   -> Launches 1 fast Kaggle CPU merger job (jumpvex-hn2-cpu-merge) combining s0..s4
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import urllib.error
import urllib.request
from typing import Any

REPO_URL = "https://github.com/iganramdani/Jumpvex.git"
DATASET_SOURCES = [
    "hasyimabdillah/workoutfitness-video",
    "ziya07/multimodal-dance-motion-analysis-dataset",
    "piotrstefaskiue/olympic-boxing-punch-classification-video-dataset",
]

SHARD_SPECS: list[tuple[int, str, str]] = [
    (s, f"jumpvex-hn2-cpu-s{s}", f"Jumpvex HN2 CPU S{s}") for s in range(5)
]
MERGE_SLUG = "jumpvex-hn2-cpu-merge"
MERGE_TITLE = "Jumpvex HN2 CPU Merge"


def _load_creds() -> tuple[str, str]:
    cred_path = pathlib.Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.is_file():
        raise FileNotFoundError(f"Missing {cred_path}")
    cred = json.loads(cred_path.read_text(encoding="utf-8"))
    return str(cred["username"]).strip(), str(cred["key"]).strip()


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def _req_json(url: str, hdr: dict[str, str], body: dict | None = None, method: str = "GET") -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = dict(hdr)
    if data is not None:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(txt) if txt.strip() else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(txt)
        except Exception:
            obj = {"raw": txt}
        return e.code, obj


def build_shard_payload(username: str, shard_id: int, max_per_dataset: int = 300) -> dict[str, Any]:
    _, slug, title = SHARD_SPECS[shard_id]
    wrapper = (
        "import pathlib, subprocess, sys\n"
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mediapipe', 'opencv-python-headless', 'onnxruntime'], check=True)\n"
        "repo = pathlib.Path('/tmp/Jumpvex')\n"
        f"subprocess.run(['git', 'clone', '--depth', '1', '{REPO_URL}', str(repo)], check=True)\n"
        f"subprocess.run([sys.executable, '-u', str(repo / 'training/vm_pipeline/kaggle_harvest_extra_v2_hn_shard.py'), "
        f"'--shard', '{shard_id}', '--num-shards', '5', '--workers', '4', '--max-per-dataset', '{max_per_dataset}'], check=True)\n"
    )
    return {
        "slug": f"{username}/{slug}",
        "newTitle": title,
        "text": wrapper,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": False,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": list(DATASET_SOURCES),
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
    }


def build_merge_payload(username: str) -> dict[str, Any]:
    wrapper = (
        "import pathlib, subprocess, sys\n"
        "repo = pathlib.Path('/tmp/Jumpvex')\n"
        f"subprocess.run(['git', 'clone', '--depth', '1', '{REPO_URL}', str(repo)], check=True)\n"
        "subprocess.run([sys.executable, '-u', str(repo / 'training/vm_pipeline/kaggle_harvest_extra_v2_hn_merge.py')], check=True)\n"
    )
    return {
        "slug": f"{username}/{MERGE_SLUG}",
        "newTitle": MERGE_TITLE,
        "text": wrapper,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": False,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": [f"{username}/{slug}" for _, slug, _ in SHARD_SPECS],
        "modelDataSources": [],
    }


def cmd_push(username: str, api_key: str, max_per_dataset: int) -> int:
    hdr = _auth_header(username, api_key)
    print(f"Pushing 5 parallel Kaggle CPU harvest jobs (20 vCPU total, 0% GPU)...", flush=True)
    ok = 0
    for shard_id, slug, _ in SHARD_SPECS:
        payload = build_shard_payload(username, shard_id, max_per_dataset=max_per_dataset)
        code, resp = _req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
        ver = resp.get("versionNumber") or resp.get("version_number")
        err = resp.get("error") or resp.get("errorNullable")
        if code in (200, 201) and not err:
            print(f"  [OK] Shard {shard_id} -> {username}/{slug} (v{ver})", flush=True)
            ok += 1
        else:
            print(f"  [ERR] Shard {shard_id} ({code}): {resp}", flush=True)
    print(f"Launched {ok}/5 parallel CPU harvest jobs.", flush=True)
    return 0 if ok == 5 else 1


def cmd_status(username: str, api_key: str) -> int:
    hdr = _auth_header(username, api_key)
    all_slugs = [slug for _, slug, _ in SHARD_SPECS] + [MERGE_SLUG]
    for slug in all_slugs:
        url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug}"
        code, resp = _req_json(url, hdr)
        st = resp.get("status", f"HTTP_{code}")
        fail = resp.get("failureMessage") or ""
        print(f"  {slug:24s} -> {st}" + (f" | {fail}" if fail else ""), flush=True)
    return 0


def cmd_merge(username: str, api_key: str) -> int:
    hdr = _auth_header(username, api_key)
    payload = build_merge_payload(username)
    code, resp = _req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
    ver = resp.get("versionNumber") or resp.get("version_number")
    err = resp.get("error") or resp.get("errorNullable")
    if code in (200, 201) and not err:
        print(f"[OK] Merger launched -> {username}/{MERGE_SLUG} (v{ver})", flush=True)
        return 0
    print(f"[ERR] Merger ({code}): {resp}", flush=True)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Termux 5-Job Parallel Kaggle CPU Harvest v2 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_push = sub.add_parser("push")
    p_push.add_argument("--max-per-dataset", type=int, default=300)
    sub.add_parser("status")
    sub.add_parser("merge")
    args = parser.parse_args(argv)

    username, api_key = _load_creds()
    if args.cmd == "push":
        return cmd_push(username, api_key, max_per_dataset=args.max_per_dataset)
    if args.cmd == "status":
        return cmd_status(username, api_key)
    if args.cmd == "merge":
        return cmd_merge(username, api_key)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

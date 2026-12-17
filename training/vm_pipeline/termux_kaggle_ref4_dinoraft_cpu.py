#!/usr/bin/env python3
"""Termux Pure-Python Stdlib Orchestrator for 5-Session Parallel Kaggle CPU (20 vCPU, 0% GPU)
Referee 4 (DINOv2-Small + RAFT-Small Full-Frame Vision).

Subcommands:
  push    -> Launches 5 parallel Kaggle CPU shards (jumpvex-ref4-cpu-s0..s4, 4 vCPU each = 20 vCPU)
  status  -> Shows live status of all 5 shards + trainer
  train   -> Launches 1 fast (~2 min) Kaggle CPU job to merge all 5 shards & train 5-Fold Referee 4
  result  -> Downloads jgt_v13_referee4_verdict.json & jgt_v13_referee4_oof.json locally
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import urllib.error
import urllib.request
from typing import Any

DATASET_SLUG = "jumpvex-core185-256-mp4"
REPO_URL = "https://github.com/iganramdani/Jumpvex.git"
SHARD_SLUGS = [(s, f"jumpvex-ref4-cpu-s{s}", f"Jumpvex Ref4 CPU S{s}") for s in range(5)]
TRAIN_SLUG = "jumpvex-ref4-dinoraft-train"
TRAIN_TITLE = "Jumpvex Ref4 Dinoraft Train"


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


def _download_bytes(url: str, hdr: dict[str, str]) -> bytes:
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _shard_wrapper_code(shard_id: int) -> str:
    return (
        "import pathlib, subprocess, sys\n"
        "repo = pathlib.Path('/tmp/Jumpvex')\n"
        f"subprocess.run(['git', 'clone', '--depth', '1', '{REPO_URL}', str(repo)], check=True)\n"
        f"subprocess.run([sys.executable, '-u', str(repo / 'training/vm_pipeline/kaggle_ref4_dinoraft_cpu_shard.py'), '--shard', '{shard_id}'], check=True)\n"
    )


def _train_wrapper_code() -> str:
    return (
        "import pathlib, subprocess, sys\n"
        "repo = pathlib.Path('/tmp/Jumpvex')\n"
        f"subprocess.run(['git', 'clone', '--depth', '1', '{REPO_URL}', str(repo)], check=True)\n"
        "subprocess.run([sys.executable, '-u', str(repo / 'training/vm_pipeline/kaggle_ref4_dinoraft_cpu_train.py')], check=True)\n"
    )


def cmd_push(username: str, api_key: str, dataset_slug: str) -> int:
    hdr = _auth_header(username, api_key)
    ds_ref = dataset_slug if "/" in dataset_slug else f"{username}/{dataset_slug}"
    print(f"Pushing 5 parallel Kaggle CPU shards (20 vCPU total, 0% GPU) using {ds_ref}...", flush=True)
    ok = 0
    for shard_id, slug, title in SHARD_SLUGS:
        payload = {
            "slug": f"{username}/{slug}",
            "newTitle": title,
            "text": _shard_wrapper_code(shard_id),
            "language": "python",
            "kernelType": "script",
            "isPrivate": True,
            "enableGpu": False,
            "enableTpu": False,
            "enableInternet": True,
            "datasetDataSources": [ds_ref],
            "competitionDataSources": [],
            "kernelDataSources": [],
            "modelDataSources": [],
        }
        code, resp = _req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
        ver = resp.get("versionNumber") or resp.get("version_number")
        err = resp.get("error") or resp.get("errorNullable")
        if code in (200, 201) and not err:
            print(f"  [OK] Shard {shard_id} -> {username}/{slug} (v{ver})", flush=True)
            ok += 1
        else:
            print(f"  [ERR] Shard {shard_id} ({code}): {resp}", flush=True)
    print(f"Launched {ok}/5 parallel CPU shards.", flush=True)
    return 0 if ok == 5 else 1


def cmd_status(username: str, api_key: str) -> int:
    hdr = _auth_header(username, api_key)
    all_jobs = [(f"Shard {s}", slug) for s, slug, _ in SHARD_SLUGS] + [("Train", TRAIN_SLUG)]
    for label, slug in all_jobs:
        url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug}"
        code, resp = _req_json(url, hdr, method="GET")
        st = str(resp.get("status") or f"HTTP_{code}")
        fail = str(resp.get("failureMessage") or "")
        print(f"  {label:7s} ({slug}): {st}" + (f" | {fail}" if fail else ""), flush=True)
    return 0


def cmd_train(username: str, api_key: str, dataset_slug: str) -> int:
    hdr = _auth_header(username, api_key)
    ds_ref = dataset_slug if "/" in dataset_slug else f"{username}/{dataset_slug}"
    kernel_refs = [f"{username}/{slug}" for _, slug, _ in SHARD_SLUGS]
    payload = {
        "slug": f"{username}/{TRAIN_SLUG}",
        "newTitle": TRAIN_TITLE,
        "text": _train_wrapper_code(),
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": False,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": [ds_ref],
        "competitionDataSources": [],
        "kernelDataSources": kernel_refs,
        "modelDataSources": [],
    }
    code, resp = _req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
    ver = resp.get("versionNumber") or resp.get("version_number")
    err = resp.get("error") or resp.get("errorNullable")
    if code in (200, 201) and not err:
        print(f"[OK] Launched Referee 4 5-Fold Trainer -> {username}/{TRAIN_SLUG} (v{ver})", flush=True)
        print("Wait ~2-3 min, then run: python3 training/vm_pipeline/termux_kaggle_ref4_dinoraft_cpu.py result", flush=True)
        return 0
    print(f"[ERR] Train push failed ({code}): {resp}", flush=True)
    return 1


def cmd_result(username: str, api_key: str, out_dir: pathlib.Path) -> int:
    hdr = _auth_header(username, api_key)
    st_url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={TRAIN_SLUG}"
    code, st_resp = _req_json(st_url, hdr, method="GET")
    st = str(st_resp.get("status") or f"HTTP_{code}")
    fail = str(st_resp.get("failureMessage") or "")
    print(f"Ref4 Train ({TRAIN_SLUG}) status: {st}" + (f" | {fail}" if fail else ""), flush=True)
    if "COMPLETE" not in st.upper():
        return 0

    out_url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={TRAIN_SLUG}"
    code2, resp2 = _req_json(out_url, hdr, method="GET")
    if code2 != 200:
        print(f"[ERR] Could not fetch output list ({code2})", flush=True)
        return 1
    files = resp2.get("files") or []
    by_name = {str(f.get("fileName")): str(f.get("url")) for f in files if f.get("fileName") and f.get("url")}
    out_dir.mkdir(parents=True, exist_ok=True)

    verdict: dict[str, Any] = {}
    for fname in ("jgt_v13_referee4_verdict.json", "jgt_v13_referee4_oof.json"):
        if fname in by_name:
            raw = _download_bytes(by_name[fname], hdr)
            (out_dir / fname).write_bytes(raw)
            if fname == "jgt_v13_referee4_verdict.json":
                verdict = json.loads(raw.decode("utf-8"))
    print("\n=== REFEREE 4 (DINOv2 + RAFT) VERDICT ===", flush=True)
    print(json.dumps(verdict, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Termux Kaggle 5-CPU (20 vCPU, 0% GPU) Referee 4 Orchestrator")
    ap.add_argument("cmd", choices=["push", "status", "train", "result"])
    ap.add_argument("--dataset", default=DATASET_SLUG)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("training/experiments/logs/jgt_ref4_cpu"))
    args = ap.parse_args()
    username, api_key = _load_creds()
    if args.cmd == "push":
        return cmd_push(username, api_key, args.dataset)
    if args.cmd == "status":
        return cmd_status(username, api_key)
    if args.cmd == "train":
        return cmd_train(username, api_key, args.dataset)
    return cmd_result(username, api_key, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())

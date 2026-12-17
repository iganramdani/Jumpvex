#!/usr/bin/env python3
"""Termux Pure-Python Stdlib Orchestrator for 5-Session Parallel Kaggle CPU (20 vCPU, 0% GPU).

Subcommands:
  push   -> Launches 5 parallel Kaggle CPU sessions (jumpvex-ref23-cpu-f0..f4, 4 vCPU each)
  status -> Shows live status of all 5 sessions
  merge  -> Downloads fold_{0..4}_oof.json + ref3_audio_oof.json, computes Ref2 v2 OOF AUROC,
            Ref3 Audio OOF AUROC, and Joint Eyes+Ears Fusion AUROC, saves verdict JSON.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
import sys
import urllib.error
import urllib.request
from typing import Any

DATASET_SLUG = "jumpvex-referee2-cache-v2"
REPO_URL = "https://github.com/iganramdani/Jumpvex.git"
SLUGS = [(f, f"jumpvex-ref23-cpu-f{f}", f"Jumpvex Ref23 CPU F{f}") for f in range(5)]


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


def _roc_auc_pure(y_true: list[int], y_score: list[float]) -> float:
    """Pure-Python ROC-AUC (zero numpy/sklearn dependency on Termux)."""
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _wrapper_code(fold_id: int) -> str:
    return (
        "import os, pathlib, subprocess, sys\n"
        f"os.environ['JUMPVEX_FOLD_ID'] = '{fold_id}'\n"
        "repo = pathlib.Path('/tmp/Jumpvex')\n"
        f"subprocess.run(['git', 'clone', '--depth', '1', '{REPO_URL}', str(repo)], check=True)\n"
        f"subprocess.run([sys.executable, '-u', str(repo / 'training/vm_pipeline/kaggle_ref23_cpu_fold.py'), '--fold', '{fold_id}'], check=True)\n"
    )


def cmd_push(username: str, api_key: str, dataset_slug: str) -> int:
    hdr = _auth_header(username, api_key)
    ds_ref = dataset_slug if "/" in dataset_slug else f"{username}/{dataset_slug}"
    print(f"Pushing 5 parallel Kaggle CPU sessions (20 vCPU total, 0% GPU) using dataset {ds_ref}...", flush=True)
    ok = 0
    for fold_id, slug, title in SLUGS:
        payload = {
            "slug": f"{username}/{slug}",
            "newTitle": title,
            "text": _wrapper_code(fold_id),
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
            print(f"  [OK] Fold {fold_id} -> {username}/{slug} (v{ver})", flush=True)
            ok += 1
        else:
            print(f"  [ERR] Fold {fold_id} ({code}): {resp}", flush=True)
    print(f"Launched {ok}/5 parallel CPU sessions.", flush=True)
    return 0 if ok == 5 else 1


def cmd_status(username: str, api_key: str) -> int:
    hdr = _auth_header(username, api_key)
    all_done = True
    for fold_id, slug, _ in SLUGS:
        url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug}"
        code, resp = _req_json(url, hdr, method="GET")
        st = str(resp.get("status") or f"HTTP_{code}")
        fail = str(resp.get("failureMessage") or "")
        if "COMPLETE" not in st.upper():
            all_done = False
        extra = f" | {fail}" if fail else ""
        print(f"  Fold {fold_id} ({slug}): {st}{extra}", flush=True)
    if all_done:
        print("ALL 5 FOLDS COMPLETE! Run: python3 training/vm_pipeline/termux_kaggle_ref23_cpu.py merge", flush=True)
    return 0


def _download_output_file(url: str, hdr: dict[str, str]) -> bytes:
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def cmd_merge(username: str, api_key: str, out_dir: pathlib.Path) -> int:
    hdr = _auth_header(username, api_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref2_rows: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    ref3_rows: list[dict[str, Any]] = []
    ref3_verdict: dict[str, Any] = {}

    for fold_id, slug, _ in SLUGS:
        url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={slug}"
        code, resp = _req_json(url, hdr, method="GET")
        if code != 200:
            print(f"[ERR] Failed to fetch output list for {slug} ({code})", flush=True)
            return 1
        files = resp.get("files") or []
        by_name = {str(f.get("fileName")): str(f.get("url")) for f in files if f.get("fileName") and f.get("url")}
        oof_name = f"fold_{fold_id}_oof.json"
        if oof_name not in by_name:
            print(f"[ERR] {oof_name} not found yet in {slug} (available: {sorted(by_name)})", flush=True)
            return 1
        raw = _download_output_file(by_name[oof_name], hdr)
        (out_dir / oof_name).write_bytes(raw)
        obj = json.loads(raw.decode("utf-8"))
        fold_summaries.append(obj["summary"])
        ref2_rows.extend(obj["val_predictions"])
        print(
            f"  Downloaded {oof_name}: best_auroc={obj['summary']['best_val_auroc']:.4f} "
            f"(ep={obj['summary']['best_epoch']}, temp={obj['summary']['temperature']:.3f})",
            flush=True,
        )
        if fold_id == 0:
            if "ref3_audio_oof.json" in by_name:
                r3_raw = _download_output_file(by_name["ref3_audio_oof.json"], hdr)
                (out_dir / "ref3_audio_oof.json").write_bytes(r3_raw)
                ref3_rows = json.loads(r3_raw.decode("utf-8"))
            if "ref3_audio_verdict.json" in by_name:
                v3_raw = _download_output_file(by_name["ref3_audio_verdict.json"], hdr)
                (out_dir / "ref3_audio_verdict.json").write_bytes(v3_raw)
                ref3_verdict = json.loads(v3_raw.decode("utf-8"))

    y_ref2 = [int(r["label"]) for r in ref2_rows]
    p_ref2 = [float(r["handle_prob"]) for r in ref2_rows]
    p_topk = [float(r["topk_prob"]) for r in ref2_rows]
    mean_fold_auc = sum(float(s["best_val_auroc"]) for s in fold_summaries) / float(len(fold_summaries))
    pooled_auc = _roc_auc_pure(y_ref2, p_ref2)
    pooled_topk = _roc_auc_pure(y_ref2, p_topk)

    verdict: dict[str, Any] = {
        "ref2_v2_n_videos": len(ref2_rows),
        "ref2_v2_mean_fold_auroc": round(mean_fold_auc, 6),
        "ref2_v2_pooled_oof_auroc": round(pooled_auc, 6),
        "ref2_v2_pooled_topk_auroc": round(pooled_topk, 6),
        "ref2_v2_folds": fold_summaries,
        "ref3_audio_verdict": ref3_verdict,
    }

    # Joint Eyes + Ears VAR Fusion OOF AUROC on overlapping stems
    if ref3_rows:
        r3_by_stem = {r["stem"]: r for r in ref3_rows}
        y_j, p_eyes, p_ears, p_joint = [], [], [], []
        for r2 in ref2_rows:
            r3 = r3_by_stem.get(r2["stem"])
            if r3 is None:
                continue
            e_p = float(r2["handle_prob"])
            a_p = float(r3["whip_prob"])
            a_c = float(r3.get("audio_confidence", 1.0))
            w_e = 0.70
            w_a = 0.30 * a_c
            fused = (w_e * e_p + w_a * a_p) / max(1e-6, w_e + w_a)
            y_j.append(int(r2["label"]))
            p_eyes.append(e_p)
            p_ears.append(a_p)
            p_joint.append(fused)
        if len(set(y_j)) > 1:
            verdict["joint_eyes_ears_overlap_n"] = len(y_j)
            verdict["joint_eyes_only_auroc"] = round(_roc_auc_pure(y_j, p_eyes), 6)
            verdict["joint_ears_only_auroc"] = round(_roc_auc_pure(y_j, p_ears), 6)
            verdict["joint_eyes_plus_ears_auroc"] = round(_roc_auc_pure(y_j, p_joint), 6)

    out_verdict = out_dir / "ref23_kaggle_cpu_verdict.json"
    out_verdict.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print("\n=== KAGGLE 5-CPU MERGE SUMMARY ===", flush=True)
    print(json.dumps(verdict, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["push", "status", "merge"])
    ap.add_argument("--dataset", default=DATASET_SLUG)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("training/experiments/logs/ref23_kaggle_cpu"))
    args = ap.parse_args()
    username, api_key = _load_creds()
    if args.action == "push":
        return cmd_push(username, api_key, args.dataset)
    if args.action == "status":
        return cmd_status(username, api_key)
    return cmd_merge(username, api_key, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())

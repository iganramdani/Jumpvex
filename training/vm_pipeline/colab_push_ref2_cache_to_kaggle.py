#!/usr/bin/env python3
"""Push JGT-v13 Referee 2 v2 crop cache + locked 5-fold manifest from Colab Drive -> Kaggle Dataset.

Runs in ~15 seconds on Colab CPU using MyDrive/kaggle.json (0 MB phone data).
Creates/updates private Kaggle Dataset `<username>/jumpvex-referee2-cache-v2` containing:
  - wrist_crops_cache_v1.npz (92.8 MB)
  - referee2_manifest_v2.json (deterministic 5-fold StratifiedGroupKFold manifest, zero leakage)
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

REPO_DIR = pathlib.Path("/tmp/jumpvex_jgt_referee2/Jumpvex")
if not REPO_DIR.is_dir():
    REPO_DIR = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR / "training" / "vm_pipeline"))

import jgt_referee2_wrist_handle as ref2  # noqa: E402

DATASET_SLUG = "jumpvex-referee2-cache-v2"
DATASET_TITLE = "Jumpvex Referee2 Cache V2"
N_FOLDS = 5


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def _response_has_error(obj: dict) -> bool:
    if not isinstance(obj, dict):
        return True
    status = str(obj.get("status") or "").strip().lower()
    if status in ("error", "failed"):
        return True
    if bool(obj.get("hasError")) or bool(obj.get("hasErrorNullable")):
        return True
    if str(obj.get("error") or obj.get("errorNullable") or "").strip():
        return True
    return False


def _api_json(url: str, headers: dict[str, str], body: dict | None = None, method: str = "POST") -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdr = dict(headers)
    if data is not None:
        hdr["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdr, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(txt) if txt.strip() else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(txt)
        except Exception:
            obj = {"raw": txt}
        return e.code, obj


def _upload_blob(username: str, api_key: str, file_path: pathlib.Path) -> str:
    size = int(file_path.stat().st_size)
    mtime = int(file_path.stat().st_mtime)
    hdr = _auth_header(username, api_key)

    code, init_obj = _api_json(
        "https://www.kaggle.com/api/v1/blobs/upload",
        hdr,
        {
            "type": "DATASET",
            "name": file_path.name,
            "contentLength": size,
            "lastModifiedEpochSeconds": mtime,
        },
        method="POST",
    )
    if code not in (200, 201) or _response_has_error(init_obj):
        raise RuntimeError(f"Kaggle blob init failed ({code}): {init_obj}")
    token = init_obj.get("token")
    create_url = init_obj.get("createUrl") or init_obj.get("create_url")
    if not token or not create_url:
        raise RuntimeError(f"Unexpected blob init response: {init_obj}")

    with file_path.open("rb") as fh:
        put_req = urllib.request.Request(
            create_url,
            data=fh,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(size)},
            method="PUT",
        )
        with urllib.request.urlopen(put_req, timeout=600) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(f"GCS PUT failed with HTTP {resp.status}")
    return str(token)


def main() -> int:
    t0 = time.time()
    drive_root = pathlib.Path("/content/drive/MyDrive")
    assert drive_root.is_dir(), "Google Drive not mounted!"

    cred_candidates = [
        drive_root / "kaggle.json",
        pathlib.Path.home() / ".kaggle" / "kaggle.json",
    ]
    cred_path = next((p for p in cred_candidates if p.is_file()), None)
    assert cred_path is not None, f"Missing kaggle.json in {cred_candidates}"
    cred = json.loads(cred_path.read_text(encoding="utf-8"))
    username = str(cred["username"]).strip()
    api_key = str(cred["key"]).strip()

    jvx_drive = drive_root / "Jumpvex"
    pos_dir = jvx_drive / "mp4" / "JumpRope Positive"
    neg_dir = jvx_drive / "mp4" / "Suffle Negative"
    cache_npz = jvx_drive / "jgt" / "JGT_v13_Referee2_WristHandle_Out" / "wrist_crops_cache_v1.npz"
    assert pos_dir.is_dir() and neg_dir.is_dir(), "Missing Drive MP4 folders!"
    assert cache_npz.is_file(), f"Missing crop cache: {cache_npz}"

    print(f"[{time.time() - t0:5.1f}s] Building locked v2 manifest (zero-leakage)...", flush=True)
    holdout_stems = ref2.load_holdout_stems(REPO_DIR / "training" / "dataset" / "eval_holdout.json")
    group_map = ref2.load_athlete_group_map(
        REPO_DIR / "training" / "dataset" / "video_annotations.json",
        REPO_DIR / "training" / "dataset" / "negative_annotations.json",
    )
    gt_overrides = ref2.load_gt_label_overrides(REPO_DIR / "training" / "dataset" / "ground_truth_all_videos.csv")
    tsv_dirs = [REPO_DIR / "training" / "dataset" / "poses", REPO_DIR / "training" / "dataset" / "negatives_poses"]
    tsv_index: dict[str, pathlib.Path] = {}
    for td in tsv_dirs:
        if td.is_dir():
            for tp in td.glob("*.tsv"):
                tsv_index[ref2.strip_media_ext(tp.name)] = tp

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    excl_holdout = 0
    excl_ijrc = 0
    for folder, default_lbl in ((pos_dir, 1), (neg_dir, 0)):
        for mp4 in sorted(folder.glob("*.mp4")):
            stem = ref2.strip_media_ext(mp4.name)
            if stem in seen:
                continue
            seen.add(stem)
            if stem in holdout_stems:
                excl_holdout += 1
                continue
            grp = ref2.resolve_athlete_group(stem, group_map)
            if ref2.is_ijrc_or_excluded(stem, grp):
                excl_ijrc += 1
                continue
            lbl = ref2.resolve_authoritative_label(stem, default_lbl, grp, gt_overrides)
            records.append({
                "stem": stem,
                "label": int(lbl),
                "athlete_group": str(grp),
                "has_tsv": bool(stem in tsv_index),
            })

    # Verify crops exist inside cache_npz and keep usable records (>=2 crops)
    with np.load(cache_npz, allow_pickle=False) as data:
        usable: list[dict[str, Any]] = []
        for rec in records:
            key = f"crops__{rec['stem']}"
            if key not in data.files:
                continue
            arr = data[key]
            if int(arr.shape[0]) < 2:
                continue
            mkey = f"meta__{rec['stem']}"
            med_px = 0.0
            if mkey in data.files:
                meta_vals = data[mkey]
                med_px = float(meta_vals[0]) if len(meta_vals) > 0 else 0.0
            rec_out = dict(rec)
            rec_out["n_crops"] = int(arr.shape[0])
            rec_out["median_handle_px"] = round(med_px, 2)
            rec_out["scale_confidence"] = round(ref2.compute_scale_confidence(med_px), 4)
            usable.append(rec_out)

    usable.sort(key=lambda r: r["stem"])
    labels = np.array([r["label"] for r in usable], dtype=np.int64)
    groups = np.array([r["athlete_group"] for r in usable])
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS)
    for fold_idx, (_tr, va_idx) in enumerate(sgkf.split(np.zeros(len(usable)), labels, groups)):
        for i in va_idx:
            usable[int(i)]["fold"] = int(fold_idx)

    # Verify zero group overlap across folds
    for f in range(N_FOLDS):
        va_g = {r["athlete_group"] for r in usable if r["fold"] == f}
        tr_g = {r["athlete_group"] for r in usable if r["fold"] != f}
        assert va_g.isdisjoint(tr_g), f"Athlete group overlap in fold {f}!"

    n_pos = int(sum(1 for r in usable if r["label"] == 1))
    n_neg = len(usable) - n_pos
    manifest = {
        "version": "jgt_v13_referee2_v2_manifest",
        "n_folds": N_FOLDS,
        "n_videos": len(usable),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "excluded_holdout": excl_holdout,
        "excluded_ijrc": excl_ijrc,
        "records": usable,
    }

    stage_dir = pathlib.Path("/tmp/kaggle_ref2_upload")
    stage_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = stage_dir / "referee2_manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    bundle_zip = stage_dir / "jumpvex_referee2_cache_v2.zip"
    print(f"[{time.time() - t0:5.1f}s] Packaging {cache_npz.name} + manifest ({len(usable)} vids, Pos={n_pos}, Neg={n_neg})...", flush=True)
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(cache_npz, arcname="wrist_crops_cache_v1.npz")
        zf.write(manifest_path, arcname="referee2_manifest_v2.json")

    size_mb = bundle_zip.stat().st_size / (1024 * 1024)
    print(f"[{time.time() - t0:5.1f}s] Uploading {bundle_zip.name} ({size_mb:.2f} MB) -> {username}/{DATASET_SLUG}...", flush=True)
    token = _upload_blob(username, api_key, bundle_zip)

    hdr = _auth_header(username, api_key)
    files_spec = [{"token": token, "description": "JGT-v13 Referee 2 v2 wrist crops cache + locked 5-fold manifest"}]
    code, resp = _api_json(
        "https://www.kaggle.com/api/v1/datasets/create/new",
        hdr,
        {
            "title": DATASET_TITLE,
            "slug": DATASET_SLUG,
            "ownerSlug": username,
            "licenseName": "CC0-1.0",
            "isPrivate": True,
            "convertToCsv": False,
            "files": files_spec,
        },
        method="POST",
    )
    if code in (200, 201) and not _response_has_error(resp):
        print(f"[{time.time() - t0:5.1f}s] CREATED Kaggle dataset: https://www.kaggle.com/datasets/{username}/{DATASET_SLUG}", flush=True)
        return 0

    code2, resp2 = _api_json(
        f"https://www.kaggle.com/api/v1/datasets/create/version/{username}/{DATASET_SLUG}",
        hdr,
        {
            "versionNotes": f"Update Referee 2 v2 cache ({len(usable)} vids, Pos={n_pos}, Neg={n_neg})",
            "convertToCsv": False,
            "deleteOldVersions": False,
            "files": files_spec,
        },
        method="POST",
    )
    if code2 in (200, 201) and not _response_has_error(resp2):
        print(f"[{time.time() - t0:5.1f}s] UPDATED Kaggle dataset: https://www.kaggle.com/datasets/{username}/{DATASET_SLUG}", flush=True)
        return 0

    raise RuntimeError(f"Dataset push failed: create=({code}, {resp}) | version=({code2}, {resp2})")


if __name__ == "__main__":
    raise SystemExit(main())

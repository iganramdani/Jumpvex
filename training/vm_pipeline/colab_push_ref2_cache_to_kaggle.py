#!/usr/bin/env python3
"""Push JGT-v13 Referee 2 v2 crop cache + locked 5-fold manifest from Colab Drive -> Kaggle Dataset.

Runs in ~15 seconds on Colab CPU using MyDrive/kaggle.json or ~/.kaggle/kaggle.json (0 MB phone data).
Creates/updates private Kaggle Dataset `<username>/jumpvex-referee2-cache-v2` containing:
  - wrist_crops_cache_v1.npz (92.8 MB, exact Colab format: stems/bags/valid_counts/wrist_px_median/source_modes)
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

REPO_DIR = pathlib.Path("/tmp/jumpvex_jgt_referee2/Jumpvex")
if not REPO_DIR.is_dir():
    REPO_DIR = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR / "training" / "vm_pipeline"))

import jgt_referee2_wrist_handle as ref2  # noqa: E402

DATASET_SLUG = "jumpvex-referee2-cache-v2"
DATASET_TITLE = "Jumpvex Referee2 Cache V2"
N_FOLDS = 5
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
NON_JUMP_GROUPS = {"source-dark-wall-hand-dance"}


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


def _scan_mp4s(folder: pathlib.Path) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for root, _, files in os.walk(folder, followlinks=True):
        for fname in sorted(files):
            p = pathlib.Path(root) / fname
            if p.suffix.lower() in VIDEO_EXTENSIONS:
                found.append(p)
    found.sort(key=lambda x: x.name.lower())
    return found


def build_locked_manifest(
    repo_dir: pathlib.Path,
    pos_dir: pathlib.Path,
    neg_dir: pathlib.Path,
    cache_npz: pathlib.Path,
) -> dict[str, Any]:
    ds_dir = repo_dir / "training" / "dataset"
    poses_dir = ds_dir / "poses"
    holdout_stems = ref2.load_holdout_stems(ds_dir / "manifest_holdout20.tsv")
    verified_groups = ref2.load_verified_groups(ds_dir / "verified_groups.csv")
    gt_overrides = ref2.load_gt_label_overrides(ds_dir / "ground_truth_all_videos.csv")

    raw_pos = _scan_mp4s(pos_dir)
    raw_neg = _scan_mp4s(neg_dir)

    records: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    excl_holdout = 0
    excl_ijrc = 0
    for default_lbl, paths in ((1, raw_pos), (0, raw_neg)):
        for mp4_p in paths:
            stem_low = mp4_p.stem.lower()
            if stem_low in holdout_stems:
                excl_holdout += 1
                continue
            if "ijrc" in stem_low or "ijru" in stem_low:
                excl_ijrc += 1
                continue
            if stem_low in seen_stems:
                continue
            seen_stems.add(stem_low)
            grp = ref2.resolve_athlete_group(mp4_p.name, verified_groups)
            if "ijrc" in grp.lower() or "ijru" in grp.lower():
                excl_ijrc += 1
                continue
            norm_stem = ref2.strip_media_ext(mp4_p.name)
            eff_label = int(default_lbl)
            if norm_stem in gt_overrides:
                eff_label = int(gt_overrides[norm_stem])
            elif grp.lower() in NON_JUMP_GROUPS:
                eff_label = 0
            records.append({
                "stem": mp4_p.stem,
                "filename": mp4_p.name,
                "label": eff_label,
                "athlete_group": str(grp),
                "has_tsv": bool((poses_dir / f"{mp4_p.stem}.tsv").is_file()),
            })

    with np.load(cache_npz, allow_pickle=False) as z:
        c_stems = [str(s) for s in z["stems"].tolist()]
        c_counts = z["valid_counts"]
        c_px = z["wrist_px_median"]
        c_modes = [str(m) for m in z["source_modes"].tolist()]
    cache_index = {
        st: (int(c_counts[i]), float(c_px[i]), c_modes[i])
        for i, st in enumerate(c_stems)
    }

    usable: list[dict[str, Any]] = []
    for rec in records:
        info = cache_index.get(rec["stem"])
        if info is None or info[0] < 2:
            continue
        cnt, med_px, mode = info
        rec_out = dict(rec)
        rec_out["n_crops"] = cnt
        rec_out["median_handle_px"] = round(med_px, 2)
        rec_out["scale_confidence"] = round(ref2.compute_scale_confidence(med_px), 4)
        rec_out["source_mode"] = mode
        usable.append(rec_out)

    splits = ref2.build_stratified_group_folds(
        stems=[r["stem"] for r in usable],
        labels=[int(r["label"]) for r in usable],
        groups=[r["athlete_group"] for r in usable],
        n_splits=N_FOLDS,
        holdout_stems=holdout_stems,
    )
    for fold_idx, (_tr, va_idx) in enumerate(splits):
        for i in va_idx:
            usable[int(i)]["fold"] = int(fold_idx)

    for f in range(N_FOLDS):
        va_g = {r["athlete_group"] for r in usable if r["fold"] == f}
        tr_g = {r["athlete_group"] for r in usable if r["fold"] != f}
        assert va_g.isdisjoint(tr_g), f"Athlete group overlap in fold {f}!"

    n_pos = int(sum(1 for r in usable if r["label"] == 1))
    n_neg = len(usable) - n_pos
    return {
        "version": "jgt_v13_referee2_v2_manifest",
        "n_folds": N_FOLDS,
        "n_videos": len(usable),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "excluded_holdout": excl_holdout,
        "excluded_ijrc": excl_ijrc,
        "records": usable,
    }


def main() -> int:
    t0 = time.time()
    drive_root = pathlib.Path("/content/drive/MyDrive")
    assert drive_root.is_dir(), "Google Drive not mounted!"

    cred_candidates = [
        drive_root / "kaggle.json",
        pathlib.Path.home() / ".kaggle" / "kaggle.json",
        pathlib.Path("/tmp/kaggle.json"),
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
    manifest = build_locked_manifest(REPO_DIR, pos_dir, neg_dir, cache_npz)

    stage_dir = pathlib.Path("/tmp/kaggle_ref2_upload")
    stage_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = stage_dir / "referee2_manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    bundle_zip = stage_dir / "jumpvex_referee2_cache_v2.zip"
    print(
        f"[{time.time() - t0:5.1f}s] Packaging {cache_npz.name} + manifest "
        f"({manifest['n_videos']} vids, Pos={manifest['n_pos']}, Neg={manifest['n_neg']})...",
        flush=True,
    )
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
            "versionNotes": f"Update Referee 2 v2 cache ({manifest['n_videos']} vids, Pos={manifest['n_pos']}, Neg={manifest['n_neg']})",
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

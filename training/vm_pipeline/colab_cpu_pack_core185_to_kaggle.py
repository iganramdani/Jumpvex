#!/usr/bin/env python3
"""Colab CPU (0% GPU) Packer: Transcode 185 Core Pure Freestyle MP4s to 256x256 15 FPS
and upload directly to a private Kaggle Dataset (iganramdani/jumpvex-core185-256-mp4).

Zero GPU quota, zero phone bandwidth. Runs in ~3-4 minutes on free Colab CPU.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

os.environ["PYTHONUNBUFFERED"] = "1"

T0 = time.time()
DATASET_SLUG = "jumpvex-core185-256-mp4"
DATASET_TITLE = "Jumpvex Core185 256 MP4"
NON_JUMP_GROUPS = {"source-dark-wall-hand-dance"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def _scan_mp4s(folder: pathlib.Path) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for root, _, files in os.walk(folder, followlinks=True):
        for fname in sorted(files):
            p = pathlib.Path(root) / fname
            if p.suffix.lower() in VIDEO_EXTENSIONS:
                found.append(p)
    found.sort(key=lambda x: x.name.lower())
    return found


def _probe_wh(mp4_p: pathlib.Path) -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0:s=x",
                str(mp4_p),
            ],
            text=True,
            timeout=20,
        ).strip()
        w_s, h_s = out.splitlines()[0].split("x")
        return int(w_s), int(h_s)
    except Exception:
        return 0, 0


def _transcode_one(item: tuple[dict[str, Any], pathlib.Path, pathlib.Path]) -> dict[str, Any]:
    rec, out_mp4_dir, out_pose_dir = item
    src = pathlib.Path(rec["path"])
    dst = out_mp4_dir / f"{rec['stem']}.mp4"
    orig_w, orig_h = _probe_wh(src)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        "scale=256:256,fps=15",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    ok = res.returncode == 0 and dst.is_file() and dst.stat().st_size > 1000
    has_tsv = False
    tsv_src = pathlib.Path(rec["tsv_path"])
    if ok and tsv_src.is_file():
        shutil.copy2(tsv_src, out_pose_dir / f"{rec['stem']}.tsv")
        has_tsv = True
    return {
        "stem": rec["stem"],
        "filename": rec["filename"],
        "label": int(rec["label"]),
        "group": rec["group"],
        "orig_w": orig_w,
        "orig_h": orig_h,
        "has_tsv": has_tsv,
        "ok": ok,
        "size_kb": round(dst.stat().st_size / 1024.0, 1) if ok else 0.0,
    }


def main() -> int:
    print("=== [1/4] CHECK DRIVE & KAGGLE CREDENTIALS (0% GPU) ===", flush=True)
    drive_root = pathlib.Path("/content/drive/MyDrive")
    assert drive_root.is_dir(), "Google Drive not mounted! Run: colab drivemount -s jvx2"

    kaggle_src = drive_root / "kaggle.json"
    assert kaggle_src.is_file(), f"Missing {kaggle_src}"
    cred = json.loads(kaggle_src.read_text(encoding="utf-8"))
    username = str(cred["username"]).strip()
    kaggle_dir = pathlib.Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    kaggle_dst = kaggle_dir / "kaggle.json"
    shutil.copy2(kaggle_src, kaggle_dst)
    os.chmod(kaggle_dst, 0o600)

    mp4_root = drive_root / "Jumpvex" / "mp4"
    pos_dir = mp4_root / "JumpRope Positive"
    neg_dir = mp4_root / "Suffle Negative"
    assert pos_dir.is_dir() and neg_dir.is_dir(), f"Missing MP4 dirs under {mp4_root}"

    print("=== [2/4] SYNC REPO & DISCOVER 185 CORE MP4s (ZERO-LEAKAGE) ===", flush=True)
    repo_dir = pathlib.Path("/tmp/jumpvex_pack185/Jumpvex")
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/iganramdani/Jumpvex.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=True)

    pipe_dir = repo_dir / "training" / "vm_pipeline"
    ds_dir = repo_dir / "training" / "dataset"
    poses_dir = ds_dir / "poses"
    if str(pipe_dir) not in sys.path:
        sys.path.insert(0, str(pipe_dir))

    import jgt_referee2_wrist_handle as ref2

    holdout_stems = ref2.load_holdout_stems(ds_dir / "manifest_holdout20.tsv")
    verified_groups = ref2.load_verified_groups(ds_dir / "verified_groups.csv")
    gt_overrides = ref2.load_gt_label_overrides(ds_dir / "ground_truth_all_videos.csv")

    records: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    excluded_holdout = 0
    excluded_ijrc = 0

    for label, paths in ((1, _scan_mp4s(pos_dir)), (0, _scan_mp4s(neg_dir))):
        for mp4_p in paths:
            stem_low = mp4_p.stem.lower()
            if stem_low in holdout_stems:
                excluded_holdout += 1
                continue
            if "ijrc" in stem_low or "ijru" in stem_low:
                excluded_ijrc += 1
                continue
            if stem_low in seen_stems:
                continue
            seen_stems.add(stem_low)
            grp = ref2.resolve_athlete_group(mp4_p.name, verified_groups)
            if "ijrc" in grp.lower() or "ijru" in grp.lower():
                excluded_ijrc += 1
                continue
            norm_stem = ref2.strip_media_ext(mp4_p.name)
            eff_label = int(label)
            if norm_stem in gt_overrides:
                eff_label = int(gt_overrides[norm_stem])
            elif grp.lower() in NON_JUMP_GROUPS:
                eff_label = 0
            records.append(
                {
                    "stem": mp4_p.stem,
                    "filename": mp4_p.name,
                    "path": str(mp4_p),
                    "tsv_path": str(poses_dir / f"{mp4_p.stem}.tsv"),
                    "label": eff_label,
                    "group": grp,
                }
            )

    print(
        f"[{time.time() - T0:5.1f}s] Discovered {len(records)} videos "
        f"(Pos={sum(r['label'] == 1 for r in records)}, Neg={sum(r['label'] == 0 for r in records)}, "
        f"Excluded HoldOut={excluded_holdout}, IJRC={excluded_ijrc})",
        flush=True,
    )

    print("=== [3/4] PARALLEL TRANSCODE TO 256x256 15 FPS ===", flush=True)
    stage_dir = pathlib.Path("/tmp/jumpvex_core185_256_pkg")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    out_mp4_dir = stage_dir / "mp4"
    out_pose_dir = stage_dir / "poses"
    out_mp4_dir.mkdir(parents=True, exist_ok=True)
    out_pose_dir.mkdir(parents=True, exist_ok=True)

    workers = max(2, min(4, os.cpu_count() or 2))
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_transcode_one, (r, out_mp4_dir, out_pose_dir)) for r in records]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            row = fut.result()
            results.append(row)
            if i % 25 == 0 or i == len(records):
                print(f"  Transcoded {i}/{len(records)} ({time.time() - T0:.1f}s)", flush=True)

    results.sort(key=lambda r: r["stem"].lower())
    ok_rows = [r for r in results if r["ok"]]
    total_mb = sum(r["size_kb"] for r in ok_rows) / 1024.0
    print(f"[{time.time() - T0:5.1f}s] Transcode OK: {len(ok_rows)}/{len(records)} | Total={total_mb:.2f} MB", flush=True)
    assert len(ok_rows) >= 150, f"Too many transcode failures: {len(ok_rows)}/{len(records)}"

    manifest = {
        "schema": "jumpvex_core185_256_v1",
        "n_videos": len(ok_rows),
        "n_pos": sum(1 for r in ok_rows if r["label"] == 1),
        "n_neg": sum(1 for r in ok_rows if r["label"] == 0),
        "videos": ok_rows,
    }
    (stage_dir / "manifest_core185.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    meta = {
        "title": DATASET_TITLE,
        "id": f"{username}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=== [4/4] UPLOAD PRIVATE DATASET TO KAGGLE ===", flush=True)
    if shutil.which("kaggle") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)

    # Check if dataset already exists -> version, else create
    chk = subprocess.run(
        ["kaggle", "datasets", "status", f"{username}/{DATASET_SLUG}"],
        capture_output=True,
        text=True,
    )
    if chk.returncode == 0:
        cmd = [
            "kaggle",
            "datasets",
            "version",
            "-p",
            str(stage_dir),
            "-m",
            f"Uniform 185 Core PF 256x256 15FPS ({len(ok_rows)} clips)",
            "--dir-mode",
            "zip",
        ]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(stage_dir), "--dir-mode", "zip"]

    subprocess.run(cmd, check=True)
    print(f"[{time.time() - T0:5.1f}s] DONE! Private Kaggle dataset ready: {username}/{DATASET_SLUG}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

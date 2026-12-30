#!/usr/bin/env python3
"""Extract 96x96 Ref-2 wrist-crop cache (.npz) from Muse IG Reels MP4s on Kaggle CPU.

Reuses the exact MediaPipe PoseLandmarker cropper, schema, and atomic .npz writer from
`jgt_referee2_wrist_handle.py` with 4-core spawn parallelism and zero Core/Hold-Out leakage.
Top-level imports are pure Python stdlib so `--push-kaggle-cpu` / `--poll-kaggle-cpu`
work directly on Android Termux without torch/cv2/numpy.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import multiprocessing
import os
import pathlib
import sys
import time
import urllib.request
from typing import Any, Optional

THIS_DIR = pathlib.Path(__file__).resolve().parent
KAGGLE_SLUG = "iganramdani/jumpvex-ref2-muse-extract-cpu"
KAGGLE_TITLE = "Jumpvex Ref2 Muse Extract CPU"

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
POS_TOKENS = {"pos", "positive", "jumprope_pos", "jumprope positive", "jump_rope_pos", "jump_rope"}
NEG_TOKENS = {"neg", "negative", "shuffle_neg", "suffle negative", "shuffle_negative", "hard_neg", "hn"}

_WORKER_LANDMARKER: Any = None


def _load_r2() -> Any:
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import jgt_referee2_wrist_handle as r2

    return r2


def _pin_worker_threads() -> None:
    """Prevent CPU thrashing across spawn workers (1 OpenCV/BLAS thread per worker)."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass


def _read_frames_sequential(cap: Any, frame_indices: list[int]) -> dict[int, Any]:
    """Decode target frame indices in one sequential grab()/retrieve() pass (no random seek)."""
    targets = sorted({int(i) for i in frame_indices if int(i) >= 0})
    if not targets:
        return {}
    frames: dict[int, Any] = {}
    t_ptr = 0
    cur = 0
    n_targets = len(targets)
    while t_ptr < n_targets:
        if not cap.grab():
            break
        if cur == targets[t_ptr]:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                frames[cur] = bgr
            t_ptr += 1
        cur += 1
    return frames


def extract_wrist_crops_fast(
    mp4_path: pathlib.Path,
    mp_landmarker: Any,
    max_frames: int,
    mp_det_max_side: int = 480,
) -> Any:
    """Fast 1-pass sequential grab + downscaled MediaPipe detection with full-HD 96x96 crops."""
    import cv2
    import mediapipe as mp
    import numpy as np

    r2 = _load_r2()
    stem = mp4_path.stem
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return r2.VideoCropResult(
            stem=stem,
            filename=mp4_path.name,
            crops_rgb=np.zeros((0, r2.CROP_SIZE, r2.CROP_SIZE, 3), dtype=np.uint8),
            valid_count=0,
            wrist_crop_px_median=0.0,
            source_mode="empty",
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = int(fps * 15)

    lo_f = int(0.10 * total_frames)
    hi_f = max(lo_f + 1, int(0.90 * total_frames))
    sample_idxs = [int(x) for x in np.linspace(lo_f, hi_f - 1, num=max_frames, dtype=np.int64)]
    frames_by_idx = _read_frames_sequential(cap, sample_idxs)
    cap.release()

    crops_out: list[Any] = []
    sizes_out: list[float] = []
    for f_idx in sorted(set(sample_idxs)):
        bgr = frames_by_idx.get(f_idx)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if mp_det_max_side > 0 and max(h, w) > mp_det_max_side:
            det_scale = float(mp_det_max_side) / float(max(h, w))
            det_w = max(1, int(round(w * det_scale)))
            det_h = max(1, int(round(h * det_scale)))
            det_rgb = np.ascontiguousarray(cv2.resize(rgb, (det_w, det_h), interpolation=cv2.INTER_AREA))
        else:
            det_rgb = rgb
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=det_rgb)
        res = mp_landmarker.detect(mp_img)
        if not res.pose_landmarks:
            continue
        pts = res.pose_landmarks[0]
        lms = {
            "LEFT_SHOULDER": (pts[r2.MP_LEFT_SHOULDER].x * w, pts[r2.MP_LEFT_SHOULDER].y * h, float(pts[r2.MP_LEFT_SHOULDER].visibility)),
            "RIGHT_SHOULDER": (pts[r2.MP_RIGHT_SHOULDER].x * w, pts[r2.MP_RIGHT_SHOULDER].y * h, float(pts[r2.MP_RIGHT_SHOULDER].visibility)),
            "LEFT_ELBOW": (pts[r2.MP_LEFT_ELBOW].x * w, pts[r2.MP_LEFT_ELBOW].y * h, float(pts[r2.MP_LEFT_ELBOW].visibility)),
            "RIGHT_ELBOW": (pts[r2.MP_RIGHT_ELBOW].x * w, pts[r2.MP_RIGHT_ELBOW].y * h, float(pts[r2.MP_RIGHT_ELBOW].visibility)),
            "LEFT_WRIST": (pts[r2.MP_LEFT_WRIST].x * w, pts[r2.MP_LEFT_WRIST].y * h, float(pts[r2.MP_LEFT_WRIST].visibility)),
            "RIGHT_WRIST": (pts[r2.MP_RIGHT_WRIST].x * w, pts[r2.MP_RIGHT_WRIST].y * h, float(pts[r2.MP_RIGHT_WRIST].visibility)),
            "LEFT_HIP": (pts[r2.MP_LEFT_HIP].x * w, pts[r2.MP_LEFT_HIP].y * h, float(pts[r2.MP_LEFT_HIP].visibility)),
            "RIGHT_HIP": (pts[r2.MP_RIGHT_HIP].x * w, pts[r2.MP_RIGHT_HIP].y * h, float(pts[r2.MP_RIGHT_HIP].visibility)),
        }
        c_list, s_list = r2._extract_crops_from_landmarks(rgb, lms, scale_x=1.0, scale_y=1.0)
        crops_out.extend(c_list)
        sizes_out.extend(s_list)

    if len(crops_out) > r2.MAX_CROPS_PER_VIDEO:
        crops_out = crops_out[: r2.MAX_CROPS_PER_VIDEO]
        sizes_out = sizes_out[: r2.MAX_CROPS_PER_VIDEO]

    if crops_out:
        arr = np.stack(crops_out, axis=0).astype(np.uint8)
        med_px = float(np.median(sizes_out))
        source_mode = "mediapipe"
    else:
        arr = np.zeros((0, r2.CROP_SIZE, r2.CROP_SIZE, 3), dtype=np.uint8)
        med_px = 0.0
        source_mode = "empty"

    return r2.VideoCropResult(
        stem=stem,
        filename=mp4_path.name,
        crops_rgb=arr,
        valid_count=int(arr.shape[0]),
        wrist_crop_px_median=med_px,
        source_mode=source_mode,
    )


def _init_worker(pose_model_path_str: str) -> None:
    global _WORKER_LANDMARKER
    _pin_worker_threads()
    r2 = _load_r2()
    _WORKER_LANDMARKER = r2._create_pose_landmarker(pathlib.Path(pose_model_path_str))


def _extract_worker(
    task: tuple[str, int, str, int],
) -> tuple[str, int, str, Any, int, float, str]:
    import numpy as np

    r2 = _load_r2()
    mp4_path_s, label, source_tag, max_frames = task
    mp4_path = pathlib.Path(mp4_path_s)
    try:
        res = extract_wrist_crops_fast(
            mp4_path,
            mp_landmarker=_WORKER_LANDMARKER,
            max_frames=max_frames,
        )
        return (
            mp4_path.stem,
            label,
            source_tag,
            res.crops_rgb,
            int(res.valid_count),
            float(res.wrist_crop_px_median),
            "",
        )
    except Exception as exc:  # noqa: BLE001
        return (
            mp4_path.stem,
            label,
            source_tag,
            np.zeros((0, r2.CROP_SIZE, r2.CROP_SIZE, 3), dtype=np.uint8),
            0,
            0.0,
            str(exc),
        )


def find_kaggle_input_dir(slug: str, owner: str = "iganramdani") -> Optional[pathlib.Path]:
    for cand in (
        pathlib.Path("/kaggle/input") / slug,
        pathlib.Path("/kaggle/input/datasets") / owner / slug,
    ):
        if cand.is_dir():
            return cand
    return None


def infer_label_from_path(rel_parent_parts: tuple[str, ...]) -> Optional[tuple[int, str]]:
    for part in reversed(rel_parent_parts):
        tok = part.strip().lower()
        if tok in POS_TOKENS:
            return 1, "muse_ig_pos"
        if tok in NEG_TOKENS:
            return 0, "muse_ig_neg"
    return None


def extract_muse_wrist_crops(
    local_dir: pathlib.Path,
    out_npz: pathlib.Path,
    pose_model_path: pathlib.Path,
    holdout_manifest_path: Optional[pathlib.Path] = None,
    core_cache_npz: Optional[pathlib.Path] = None,
    min_valid_crops: int = 4,
    checkpoint_every: int = 50,
    workers: int = 4,
) -> dict[str, Any]:
    import numpy as np

    r2 = _load_r2()
    t0 = time.time()
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Input MP4 directory not found: {local_dir}")

    holdout_stems = (
        r2.load_holdout_stems(holdout_manifest_path)
        if holdout_manifest_path is not None and holdout_manifest_path.is_file()
        else set()
    )
    core_stems: set[str] = set()
    if core_cache_npz is not None and core_cache_npz.is_file():
        with np.load(core_cache_npz, allow_pickle=False) as z:
            core_stems = {r2.strip_media_ext(str(s)) for s in z["stems"].tolist()}

    stems, bags, valid_counts, labels, source_tags, wrist_px = r2._load_extra_npz(out_npz)
    seen_norm = {r2.strip_media_ext(s) for s in stems}

    tasks: list[tuple[str, int, str, int]] = []
    skipped_leak = 0
    skipped_unlabeled = 0
    for fp in sorted(local_dir.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in VIDEO_EXTS:
            continue
        inferred = infer_label_from_path(fp.relative_to(local_dir).parent.parts)
        if inferred is None:
            skipped_unlabeled += 1
            continue
        label, source_tag = inferred
        norm_stem = r2.strip_media_ext(fp.stem)
        if norm_stem in holdout_stems or norm_stem in core_stems:
            skipped_leak += 1
            continue
        if norm_stem in seen_norm:
            continue
        seen_norm.add(norm_stem)
        tasks.append((str(fp), int(label), source_tag, r2.MAX_FRAMES_PER_VIDEO))

    print(
        f"[{time.time() - t0:6.1f}s] [MUSE-EXTRACT] dir={local_dir} | resumed={len(stems)} "
        f"| queued={len(tasks)} | skipped_leak={skipped_leak} | skipped_unlabeled={skipped_unlabeled} "
        f"| workers={workers}",
        flush=True,
    )
    if not tasks and len(stems) == 0:
        raise RuntimeError(f"No labeled MP4 videos found under {local_dir} (expected pos/ and neg/ subdirs)")

    newly_added = 0
    dropped_low = 0
    error_count = 0
    processed = 0

    def _consume(item: tuple[str, int, str, Any, int, float, str]) -> None:
        nonlocal newly_added, dropped_low, error_count, processed
        processed += 1
        clip_stem, label, source_tag, crops_rgb, vcnt, px_med, err = item
        if err:
            error_count += 1
            if error_count <= 10:
                print(f"[{time.time() - t0:6.1f}s] [WARN] {clip_stem}: {err}", flush=True)
            return
        if vcnt < min_valid_crops:
            dropped_low += 1
            return
        bag = np.zeros((r2.MAX_CROPS_PER_VIDEO, r2.CROP_SIZE, r2.CROP_SIZE, 3), dtype=np.uint8)
        cnt = min(vcnt, r2.MAX_CROPS_PER_VIDEO)
        bag[:cnt] = crops_rgb[:cnt]
        stems.append(clip_stem)
        bags.append(bag)
        valid_counts.append(cnt)
        labels.append(int(label))
        source_tags.append(source_tag)
        wrist_px.append(float(px_med))
        newly_added += 1
        if newly_added % checkpoint_every == 0:
            r2._atomic_save_extra_npz(out_npz, stems, bags, valid_counts, labels, source_tags, wrist_px)
            n_pos = sum(1 for y in labels if y == 1)
            n_neg = sum(1 for y in labels if y == 0)
            print(
                f"[{time.time() - t0:6.1f}s] [CKPT] processed={processed}/{len(tasks)} "
                f"| kept={len(stems)} (pos={n_pos}, neg={n_neg}) "
                f"| dropped_low={dropped_low} | err={error_count}",
                flush=True,
            )

    if tasks:
        n_workers = max(1, int(workers))
        if n_workers == 1:
            lm = r2._create_pose_landmarker(pose_model_path)
            try:
                for mp4_s, label, source_tag, max_f in tasks:
                    mp4_p = pathlib.Path(mp4_s)
                    try:
                        res = extract_wrist_crops_fast(
                            mp4_p, mp_landmarker=lm, max_frames=max_f
                        )
                        _consume((mp4_p.stem, label, source_tag, res.crops_rgb, int(res.valid_count), float(res.wrist_crop_px_median), ""))
                    except Exception as exc:  # noqa: BLE001
                        _consume((mp4_p.stem, label, source_tag, np.zeros((0, r2.CROP_SIZE, r2.CROP_SIZE, 3), dtype=np.uint8), 0, 0.0, str(exc)))
            finally:
                lm.close()
        else:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(str(pose_model_path),),
            ) as pool:
                for item in pool.map(_extract_worker, tasks, chunksize=4):
                    _consume(item)

    if len(stems) == 0:
        raise RuntimeError(
            f"MUSE-EXTRACT produced 0 valid clips from {len(tasks)} videos "
            f"(dropped_low={dropped_low}, errors={error_count})"
        )

    r2._atomic_save_extra_npz(out_npz, stems, bags, valid_counts, labels, source_tags, wrist_px)
    summary = {
        "out_npz": str(out_npz),
        "total_clips": len(stems),
        "n_pos": sum(1 for y in labels if y == 1),
        "n_neg": sum(1 for y in labels if y == 0),
        "newly_added": newly_added,
        "dropped_low": dropped_low,
        "error_count": error_count,
        "skipped_leak": skipped_leak,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[{time.time() - t0:6.1f}s] [MUSE-EXTRACT COMPLETE] {summary}", flush=True)
    return summary


def _kaggle_headers() -> dict[str, str]:
    cred_path = pathlib.Path.home() / ".kaggle" / "kaggle.json"
    creds = json.loads(cred_path.read_text(encoding="utf-8"))
    tok = base64.b64encode(f"{creds['username']}:{creds['key']}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}", "Content-Type": "application/json"}


def build_kaggle_kernel_code() -> str:
    return (
        "import subprocess\n"
        "cmd = (\n"
        "    'git clone --depth 1 https://github.com/iganramdani/Jumpvex.git /kaggle/working/Jumpvex '\n"
        "    '&& pip install -q mediapipe '\n"
        "    '&& python3 /kaggle/working/Jumpvex/training/vm_pipeline/kaggle_ref2_muse_extract.py --workers 4'\n"
        ")\n"
        "subprocess.run(cmd, shell=True, check=True)\n"
    )


def push_kaggle_cpu_kernel() -> dict[str, Any]:
    payload = {
        "slug": KAGGLE_SLUG,
        "newTitle": KAGGLE_TITLE,
        "text": build_kaggle_kernel_code(),
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": False,
        "enableInternet": True,
        "datasetDataSources": [
            "iganramdani/jumpvex-muse-ig-reels",
            "iganramdani/jumpvex-referee2-cache-v2",
        ],
        "competitionDataSources": [],
        "kernelDataSources": [],
    }
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/kernels/push",
        data=json.dumps(payload).encode("utf-8"),
        headers=_kaggle_headers(),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    print(json.dumps(res, indent=2), flush=True)
    if (
        res.get("hasError")
        or res.get("error")
        or res.get("invalidDatasetSources")
        or int(res.get("versionNumber", 0)) <= 0
    ):
        raise RuntimeError(f"Kaggle push rejected: {res}")
    return res


def poll_kaggle_cpu_kernel() -> dict[str, Any]:
    owner, slug_short = KAGGLE_SLUG.split("/", 1)
    hdrs = _kaggle_headers()
    st_url = f"https://www.kaggle.com/api/v1/kernels/status?userName={owner}&kernelSlug={slug_short}"
    out_url = f"https://www.kaggle.com/api/v1/kernels/output?userName={owner}&kernelSlug={slug_short}"
    with urllib.request.urlopen(urllib.request.Request(st_url, headers=hdrs), timeout=30) as resp:
        status = json.loads(resp.read().decode("utf-8"))
    print("STATUS:", json.dumps(status), flush=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(out_url, headers=hdrs), timeout=30) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        logs = json.loads(out.get("log", "[]") or "[]")
        stdout_txt = "".join(d.get("data", "") for d in logs if d.get("stream_name") == "stdout")
        if stdout_txt:
            print("--- STDOUT (tail) ---", flush=True)
            print(stdout_txt[-2000:], flush=True)
        files = [f.get("fileName") for f in out.get("files", [])]
        if files:
            print("FILES:", files[:20], flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"OUTPUT_NOTE: {exc}", flush=True)
    return status


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    default_pose = repo_root / "app" / "src" / "main" / "assets" / "models" / "pose_landmarker_full.task"
    default_holdout = repo_root / "training" / "dataset" / "manifest_holdout20.tsv"

    ap = argparse.ArgumentParser(description="Extract Ref-2 96x96 wrist crops from Muse IG Reels MP4s")
    ap.add_argument("--input-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-npz", type=pathlib.Path, default=pathlib.Path("/kaggle/working/wrist_crops_cache_v4_muse.npz"))
    ap.add_argument("--core-cache", type=pathlib.Path, default=None)
    ap.add_argument("--pose-model", type=pathlib.Path, default=default_pose)
    ap.add_argument("--holdout-manifest", type=pathlib.Path, default=default_holdout)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--push-kaggle-cpu", action="store_true", help="Push 4-core CPU kernel to Kaggle via REST API")
    ap.add_argument("--poll-kaggle-cpu", action="store_true", help="Poll Kaggle CPU kernel status and stdout tail")
    args = ap.parse_args()

    if args.push_kaggle_cpu:
        push_kaggle_cpu_kernel()
        return 0
    if args.poll_kaggle_cpu:
        poll_kaggle_cpu_kernel()
        return 0

    input_dir = args.input_dir or find_kaggle_input_dir("jumpvex-muse-ig-reels")
    if input_dir is None:
        raise FileNotFoundError("Could not locate jumpvex-muse-ig-reels under /kaggle/input; pass --input-dir")

    core_cache = args.core_cache
    if core_cache is None:
        core_dir = find_kaggle_input_dir("jumpvex-referee2-cache-v2")
        if core_dir is not None:
            hits = sorted(core_dir.rglob("wrist_crops_cache*.npz"))
            if hits:
                core_cache = hits[0]

    extract_muse_wrist_crops(
        local_dir=input_dir,
        out_npz=args.out_npz,
        pose_model_path=args.pose_model,
        holdout_manifest_path=args.holdout_manifest,
        core_cache_npz=core_cache,
        workers=int(args.workers),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

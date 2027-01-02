"""JGT-v13 Stage 5 Referee 2: Wrist-Crop Rope-Handle Vision Referee.

Distinguishes real jump-rope sessions (hands gripping rope handles + cable exit)
from ropeless footwork, shuffle, boxing pendulum, and house-step dance negatives
that look identical in 24-ch skeleton pose space.

Dual-purpose design:
1. Cloud JGT-v13 Referee 2: Video-level Top-K + Gated Attention MIL ensemble
   with scale-aware confidence weighting (softens veto on tiny distant wide-shots).
2. Studio Offline Mini-Referee (ONNX): Single-crop 96x96 RGB handle probability
   scorer with ImageNet normalization baked into the ONNX graph.
"""

from __future__ import annotations

import csv
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CROP_SIZE = 96
MAX_FRAMES_PER_VIDEO = 16
MAX_CROPS_PER_VIDEO = MAX_FRAMES_PER_VIDEO * 2  # LEFT_WRIST + RIGHT_WRIST
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MIN_WRIST_VISIBILITY = 0.20

# MediaPipe 33-landmark indices used by PoseLandmarker fallback.
MP_LEFT_SHOULDER = 11
MP_RIGHT_SHOULDER = 12
MP_LEFT_ELBOW = 13
MP_RIGHT_ELBOW = 14
MP_LEFT_WRIST = 15
MP_RIGHT_WRIST = 16
MP_LEFT_HIP = 23
MP_RIGHT_HIP = 24


@dataclass
class VideoCropResult:
    """Extracted wrist-crop bag and scale metadata for a single video."""

    stem: str
    filename: str
    crops_rgb: np.ndarray  # uint8 [N, 96, 96, 3], N <= MAX_CROPS_PER_VIDEO
    valid_count: int
    wrist_crop_px_median: float
    source_mode: str  # "tsv" | "mediapipe" | "empty"


MEDIA_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".tsv", ".wav")


def strip_media_ext(name: str) -> str:
    """Strip only known media/pose extensions so dots inside usernames stay intact."""
    low = name.strip().lower()
    for ext in MEDIA_EXTS:
        if low.endswith(ext):
            return low[: -len(ext)]
    return low


def load_holdout_stems(holdout_manifest_path: pathlib.Path) -> set[str]:
    """Load exact hold-out video stems (case-insensitive) to enforce zero leakage."""
    stems: set[str] = set()
    if not holdout_manifest_path.is_file():
        raise FileNotFoundError(f"Hold-out manifest missing: {holdout_manifest_path}")
    for raw_line in holdout_manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cols = line.split("\t")
        if cols:
            stem = strip_media_ext(cols[0])
            if stem and stem != "id":
                stems.add(stem)
        if len(cols) >= 2:
            stem2 = strip_media_ext(cols[1])
            if stem2 and stem2 != "file_name":
                stems.add(stem2)
    return stems


def load_verified_groups(verified_groups_csv: pathlib.Path) -> dict[str, str]:
    """Load filename/stem -> athlete_group mapping from verified_groups.csv."""
    mapping: dict[str, str] = {}
    if not verified_groups_csv.is_file():
        return mapping
    with verified_groups_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            fname = str(row.get("filename", "")).strip()
            grp = str(row.get("athlete_group", "")).strip()
            if fname and grp:
                mapping[fname.lower()] = grp
                mapping[strip_media_ext(fname)] = grp
    return mapping


def load_gt_label_overrides(gt_csv_path: pathlib.Path) -> dict[str, int]:
    """Load authoritative binary labels (1 if ground_truth_jumps > 0 else 0) from GT CSV."""
    overrides: dict[str, int] = {}
    if not gt_csv_path.is_file():
        return overrides
    with gt_csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            fn = str(row.get("filename") or row.get("file_name") or "").strip()
            gt_s = str(row.get("ground_truth_jumps") or row.get("gt_jumps") or "").strip()
            if not fn or not gt_s:
                continue
            try:
                overrides[strip_media_ext(fn)] = 1 if int(float(gt_s)) > 0 else 0
            except ValueError:
                continue
    return overrides


def fit_temperature_scale(logits: Sequence[float], labels: Sequence[int]) -> float:
    """Fit scalar temperature T in [0.5, 4.0] minimizing binary NLL via grid + golden search."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(z) < 4 or y.min() == y.max():
        return 1.0

    def _nll(temp: float) -> float:
        s = np.clip(z / temp, -30.0, 30.0)
        # Stable softplus NLL: mean(log(1 + exp(s)) - y * s)
        return float(np.mean(np.logaddexp(0.0, s) - y * s))

    grid = np.linspace(0.5, 4.0, 71)
    best_t = float(grid[int(np.argmin([_nll(float(t)) for t in grid]))])
    return round(best_t, 4)


def load_manifest_dimensions(manifest_all_path: pathlib.Path) -> dict[str, tuple[int, int]]:
    """Load stem -> (width, height) recorded when poses/*.tsv were extracted."""
    dims: dict[str, tuple[int, int]] = {}
    if not manifest_all_path.is_file():
        return dims
    for raw_line in manifest_all_path.read_text(encoding="utf-8").splitlines():
        cols = raw_line.strip().split("\t")
        if len(cols) >= 4:
            stem = strip_media_ext(cols[0])
            try:
                w, h = int(cols[2]), int(cols[3])
                if w > 0 and h > 0:
                    dims[stem] = (w, h)
            except ValueError:
                continue
    return dims


def resolve_athlete_group(filename: str, verified_groups: dict[str, str]) -> str:
    """Resolve athlete group from verified_groups.csv or deterministic stem fallback."""
    key_full = filename.lower()
    key_stem = strip_media_ext(filename)
    if key_full in verified_groups:
        return verified_groups[key_full]
    if key_stem in verified_groups:
        return verified_groups[key_stem]
    return f"unmapped-{key_stem}"


def build_stratified_group_folds(
    stems: Sequence[str],
    labels: Sequence[int],
    groups: Sequence[str],
    n_splits: int = 5,
    holdout_stems: Optional[set[str]] = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic leakage-free Stratified GroupKFold splits (pure NumPy).

    Guarantees:
    - Zero overlap with holdout_stems (if provided).
    - Zero athlete-group overlap between train and val in every fold.
    - Balanced positive and negative video counts across folds.
    """
    n = len(stems)
    if n != len(labels) or n != len(groups):
        raise ValueError("stems, labels, and groups must have identical lengths")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")

    if holdout_stems:
        leaked = [s for s in stems if strip_media_ext(s) in holdout_stems]
        if leaked:
            raise AssertionError(f"Hold-out leakage detected: {leaked[:5]}")

    group_to_indices: dict[str, list[int]] = {}
    for idx, grp in enumerate(groups):
        group_to_indices.setdefault(grp, []).append(idx)

    if len(group_to_indices) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct groups, found {len(group_to_indices)}"
        )

    # Sort groups by (size desc, pos_count desc, group_name asc) for deterministic greedy balance.
    group_stats = []
    for grp, idxs in group_to_indices.items():
        pos_c = sum(int(labels[i] > 0) for i in idxs)
        neg_c = len(idxs) - pos_c
        group_stats.append((grp, idxs, pos_c, neg_c))
    group_stats.sort(key=lambda item: (-len(item[1]), -item[2], item[0]))

    fold_indices: list[list[int]] = [[] for _ in range(n_splits)]
    fold_pos = [0] * n_splits
    fold_neg = [0] * n_splits
    total_pos = sum(int(y > 0) for y in labels)
    total_neg = n - total_pos
    target_pos = max(1.0, total_pos / float(n_splits))
    target_neg = max(1.0, total_neg / float(n_splits))

    for _, idxs, pos_c, neg_c in group_stats:
        best_f = min(
            range(n_splits),
            key=lambda f: (
                ((fold_pos[f] + pos_c) / target_pos) ** 2
                + ((fold_neg[f] + neg_c) / target_neg) ** 2,
                len(fold_indices[f]),
                f,
            ),
        )
        fold_indices[best_f].extend(idxs)
        fold_pos[best_f] += pos_c
        fold_neg[best_f] += neg_c

    all_idx = np.arange(n, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        val_idx = np.array(sorted(fold_indices[f]), dtype=np.int64)
        val_mask = np.zeros(n, dtype=bool)
        val_mask[val_idx] = True
        tr_idx = all_idx[~val_mask]
        tr_groups = {groups[i] for i in tr_idx}
        va_groups = {groups[i] for i in val_idx}
        if tr_groups & va_groups:
            raise AssertionError(f"Group leakage in fold {f}: {tr_groups & va_groups}")
        splits.append((tr_idx, val_idx))
    return splits


def compute_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact ROC-AUC via average-rank Mann-Whitney U statistic (pure NumPy)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    pos_rank_sum = float(ranks[yt == 1].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def _try_load_jumpvex_core() -> Any | None:
    try:
        import jumpvex_core  # type: ignore
        return jumpvex_core
    except ImportError:
        return None


def compute_scale_confidence(
    wrist_crop_px_median: float,
    *,
    torso_px: float | None = None,
    frame_height_px: float | None = None,
    raw_bitmap_min_dim_px: int | None = None,
    rust_module: Any | None = None,
) -> float:
    """Map raw wrist crop pixel size (or Rust resolution-aware eye geometry) to confidence in [0.0, 1.0].

    Prevents distant wide-shot videos (e.g., <24px wrist crops) from receiving
    hard false rejections when rope handles are physically below pixel resolution.
    When `torso_px` and `frame_height_px` are supplied and `jumpvex_core` is available,
    delegates directly to Rust `py_compute_resolution_aware_eye_scale_confidence` /
    `py_compute_eye_scale_confidence` for 100% Mini-VAR Eyes SSoT parity.
    """
    if torso_px is not None and frame_height_px is not None:
        mod = rust_module if rust_module is not None else _try_load_jumpvex_core()
        if mod is not None:
            if raw_bitmap_min_dim_px is not None and hasattr(mod, "py_compute_resolution_aware_eye_scale_confidence"):
                return float(
                    mod.py_compute_resolution_aware_eye_scale_confidence(
                        float(torso_px),
                        float(frame_height_px),
                        int(raw_bitmap_min_dim_px),
                        float(wrist_crop_px_median),
                    )
                )
            if hasattr(mod, "py_compute_eye_scale_confidence"):
                return float(mod.py_compute_eye_scale_confidence(float(torso_px), float(frame_height_px)))
    return float(np.clip((float(wrist_crop_px_median) - 16.0) / 24.0, 0.0, 1.0))


def _parse_pose_tsv(tsv_path: pathlib.Path) -> list[dict[str, Any]]:
    """Parse timestamp_ms and upper-body landmarks from a Jumpvex pose TSV."""
    rows: list[dict[str, Any]] = []
    wanted = {
        "LEFT_SHOULDER",
        "RIGHT_SHOULDER",
        "LEFT_ELBOW",
        "RIGHT_ELBOW",
        "LEFT_WRIST",
        "RIGHT_WRIST",
        "LEFT_HIP",
        "RIGHT_HIP",
    }
    for raw_line in tsv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split("\t")
        if len(parts) < 2:
            continue
        try:
            ts_ms = float(parts[0])
        except ValueError:
            continue
        lms: dict[str, tuple[float, float, float]] = {}
        for token in parts[1:]:
            if ":" not in token:
                continue
            name, vals = token.split(":", 1)
            if name not in wanted:
                continue
            nums = vals.split(",")
            if len(nums) < 3:
                continue
            try:
                lms[name] = (float(nums[0]), float(nums[1]), float(nums[2]))
            except ValueError:
                continue
        if "LEFT_WRIST" in lms or "RIGHT_WRIST" in lms:
            rows.append({"ts_ms": ts_ms, "lms": lms})
    return rows


def _crop_square_with_pad(
    frame_rgb: np.ndarray,
    cx: float,
    cy: float,
    side_px: float,
    out_size: int = CROP_SIZE,
) -> Optional[np.ndarray]:
    """Crop a square region centered at (cx, cy) with border reflection padding."""
    h, w = frame_rgb.shape[:2]
    if h < 16 or w < 16 or side_px < 8.0:
        return None
    half = int(round(side_px * 0.5))
    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x2 = x1 + 2 * half
    y2 = y1 + 2 * half

    # Skip wrists far outside the visible frame.
    if x2 <= 4 or y2 <= 4 or x1 >= w - 4 or y1 >= h - 4:
        return None

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)

    sx1 = max(0, x1)
    sy1 = max(0, y1)
    sx2 = min(w, x2)
    sy2 = min(h, y2)
    patch = frame_rgb[sy1:sy2, sx1:sx2]
    if patch.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(
            patch,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            borderType=cv2.BORDER_REFLECT_101,
        )
    interp = cv2.INTER_AREA if patch.shape[0] > out_size else cv2.INTER_CUBIC
    return cv2.resize(patch, (out_size, out_size), interpolation=interp)


def _extract_crops_from_landmarks(
    frame_rgb: np.ndarray,
    lms: dict[str, tuple[float, float, float]],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> tuple[list[np.ndarray], list[float]]:
    """Extract left and right wrist crops shifted slightly toward the palm/handle."""
    h, w = frame_rgb.shape[:2]
    min_dim = float(min(h, w))

    # Estimate torso scale for scale-invariant handle crop framing.
    torso_px = 0.22 * min_dim
    ls = lms.get("LEFT_SHOULDER")
    rs = lms.get("RIGHT_SHOULDER")
    lh = lms.get("LEFT_HIP")
    rh = lms.get("RIGHT_HIP")
    if ls and rs and lh and rh:
        sh_x = 0.5 * (ls[0] + rs[0]) * scale_x
        sh_y = 0.5 * (ls[1] + rs[1]) * scale_y
        hp_x = 0.5 * (lh[0] + rh[0]) * scale_x
        hp_y = 0.5 * (lh[1] + rh[1]) * scale_y
        dist = math.hypot(sh_x - hp_x, sh_y - hp_y)
        if 20.0 <= dist <= 1.2 * max(h, w):
            torso_px = dist

    raw_handle_px = float(0.55 * torso_px)
    side_px = float(np.clip(raw_handle_px, 36.0, 0.45 * min_dim))
    crops: list[np.ndarray] = []
    sizes: list[float] = []

    for side in ("LEFT", "RIGHT"):
        wr = lms.get(f"{side}_WRIST")
        if wr is None or wr[2] < MIN_WRIST_VISIBILITY:
            continue
        wx = wr[0] * scale_x
        wy = wr[1] * scale_y
        el = lms.get(f"{side}_ELBOW")
        if el is not None and el[2] >= 0.15:
            ex = el[0] * scale_x
            ey = el[1] * scale_y
            # Shift 15% past wrist along forearm vector so the gripped rope handle is centered.
            wx = wx + 0.15 * (wx - ex)
            wy = wy + 0.15 * (wy - ey)
        patch = _crop_square_with_pad(frame_rgb, wx, wy, side_px, out_size=CROP_SIZE)
        if patch is not None:
            crops.append(patch)
            sizes.append(raw_handle_px)
    return crops, sizes


def compute_adaptive_bucket_count(
    dur_s: float,
    min_buckets: int = 32,
    max_buckets: int = 120,
) -> int:
    """Compute adaptive time-bucket count at 2 buckets/sec clamped to [32, 120]."""
    if not math.isfinite(dur_s) or dur_s <= 0.0:
        return int(min_buckets)
    return int(max(min_buckets, min(max_buckets, int(round(dur_s * 2.0)))))


def _crop_laplacian_sharpness(patch_rgb: np.ndarray) -> float:
    """Compute Laplacian variance sharpness on a 96x96 RGB wrist crop."""
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return var if math.isfinite(var) and var > 0.0 else 0.0


class SinglePassWristCropCollector:
    """Single-pass in-memory wrist crop collector with best-of-bucket anti-blur selection.

    Captures native-resolution (e.g. 1080p) L+R wrist crops during the Referee 1 pose pass
    using _extract_crops_from_landmarks verbatim (0.55 * torso_px, +15% forearm shift).
    """

    def __init__(
        self,
        stem: str,
        filename: str,
        est_dur_s: float = 0.0,
        min_buckets: int = 32,
        max_buckets: int = 120,
    ) -> None:
        self.stem = stem
        self.filename = filename
        self.min_buckets = int(min_buckets)
        self.max_buckets = int(max_buckets)
        self._has_dur = bool(math.isfinite(est_dur_s) and est_dur_s > 0.0)
        if self._has_dur:
            self.num_buckets = compute_adaptive_bucket_count(
                est_dur_s, min_buckets=self.min_buckets, max_buckets=self.max_buckets
            )
            self.bucket_dur_s = float(est_dur_s) / float(self.num_buckets)
        else:
            # Stride fallback when duration metadata is unavailable: 2 buckets/sec (0.5s).
            self.num_buckets = self.max_buckets
            self.bucket_dur_s = 0.5
        self._buckets: dict[int, tuple[float, list[np.ndarray], list[float]]] = {}

    def set_estimated_duration(self, est_dur_s: float) -> None:
        """Configure uniform bucket grid once video metadata is opened (before first update)."""
        if self._buckets:
            return
        self._has_dur = bool(math.isfinite(est_dur_s) and est_dur_s > 0.0)
        if self._has_dur:
            self.num_buckets = compute_adaptive_bucket_count(
                est_dur_s, min_buckets=self.min_buckets, max_buckets=self.max_buckets
            )
            self.bucket_dur_s = float(est_dur_s) / float(self.num_buckets)
        else:
            self.num_buckets = self.max_buckets
            self.bucket_dur_s = 0.5

    def update(
        self,
        frame: np.ndarray,
        lms: dict[str, tuple[float, float, float]],
        ts_s: float,
        is_bgr: bool = False,
    ) -> None:
        """Evaluate a candidate frame and retain the sharpest wrist crop set per time bucket."""
        if frame is None or frame.size == 0 or not lms:
            return
        t_clamped = max(0.0, float(ts_s)) if math.isfinite(ts_s) else 0.0
        if self._has_dur:
            bucket_idx = min(self.num_buckets - 1, int(t_clamped / max(1e-6, self.bucket_dur_s)))
        else:
            bucket_idx = int(t_clamped / self.bucket_dur_s)

        raw_crops, sizes = _extract_crops_from_landmarks(frame, lms, scale_x=1.0, scale_y=1.0)
        if not raw_crops:
            return

        rgb_crops = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in raw_crops] if is_bgr else raw_crops
        vis_list = [
            float(lms[f"{side}_WRIST"][2])
            for side in ("LEFT", "RIGHT")
            if f"{side}_WRIST" in lms and lms[f"{side}_WRIST"][2] >= MIN_WRIST_VISIBILITY
        ]
        if len(vis_list) != len(rgb_crops):
            fallback_vis = float(np.mean(vis_list)) if vis_list else 0.5
            vis_list = [fallback_vis] * len(rgb_crops)

        frame_score = 0.0
        for patch_rgb, w_vis in zip(rgb_crops, vis_list):
            frame_score += max(0.0, float(w_vis)) * _crop_laplacian_sharpness(patch_rgb)

        prev = self._buckets.get(bucket_idx)
        if prev is None or frame_score > prev[0]:
            self._buckets[bucket_idx] = (frame_score, rgb_crops, sizes)

    def finalize(self) -> VideoCropResult:
        """Assemble chronological best-of-bucket 96x96 RGB wrist crops."""
        if not self._buckets:
            return VideoCropResult(
                stem=self.stem,
                filename=self.filename,
                crops_rgb=np.zeros((0, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8),
                valid_count=0,
                wrist_crop_px_median=0.0,
                source_mode="empty",
            )
        keys = sorted(self._buckets.keys())
        if len(keys) > self.max_buckets:
            sel = np.linspace(0, len(keys) - 1, num=self.max_buckets, dtype=np.int64)
            keys = [keys[int(i)] for i in sel]

        crops_out: list[np.ndarray] = []
        sizes_out: list[float] = []
        for k in keys:
            _, c_list, s_list = self._buckets[k]
            crops_out.extend(c_list)
            sizes_out.extend(s_list)

        return VideoCropResult(
            stem=self.stem,
            filename=self.filename,
            crops_rgb=np.stack(crops_out, axis=0).astype(np.uint8),
            valid_count=len(crops_out),
            wrist_crop_px_median=float(np.median(sizes_out)) if sizes_out else 0.0,
            source_mode="single_pass",
        )


def extract_wrist_crops_for_video(
    mp4_path: pathlib.Path,
    poses_dir: Optional[pathlib.Path] = None,
    manifest_dims: Optional[dict[str, tuple[int, int]]] = None,
    mp_landmarker: Any = None,
    max_frames: int = MAX_FRAMES_PER_VIDEO,
) -> VideoCropResult:
    """Extract up to 2*max_frames 96x96 RGB wrist crops from a single MP4 video."""
    stem = mp4_path.stem
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return VideoCropResult(
            stem=stem,
            filename=mp4_path.name,
            crops_rgb=np.zeros((0, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8),
            valid_count=0,
            wrist_crop_px_median=0.0,
            source_mode="empty",
        )

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = int(fps * 15)

    crops_out: list[np.ndarray] = []
    sizes_out: list[float] = []
    source_mode = "empty"

    tsv_path = (poses_dir / f"{stem}.tsv") if poses_dir is not None else None
    if tsv_path is not None and tsv_path.is_file():
        pose_rows = _parse_pose_tsv(tsv_path)
        if pose_rows:
            scale_x, scale_y = 1.0, 1.0
            if manifest_dims and stem.lower() in manifest_dims and vid_w > 0 and vid_h > 0:
                mw, mh = manifest_dims[stem.lower()]
                if mw > 0 and mh > 0:
                    scale_x = float(vid_w) / float(mw)
                    scale_y = float(vid_h) / float(mh)

            # Pick evenly spaced bins across [10%, 90%] choosing the best wrist visibility per bin.
            n_rows = len(pose_rows)
            lo = int(0.10 * n_rows)
            hi = max(lo + 1, int(0.90 * n_rows))
            edges = np.linspace(lo, hi, num=max_frames + 1, dtype=np.int64)
            selected_rows = []
            for b in range(max_frames):
                a, z = int(edges[b]), max(int(edges[b]) + 1, int(edges[b + 1]))
                chunk = pose_rows[a : min(z, n_rows)]
                if not chunk:
                    continue
                best_row = max(
                    chunk,
                    key=lambda r: (
                        r["lms"].get("LEFT_WRIST", (0, 0, 0))[2]
                        + r["lms"].get("RIGHT_WRIST", (0, 0, 0))[2]
                    ),
                )
                selected_rows.append(best_row)

            for row in selected_rows:
                frame_idx = int(round((row["ts_ms"] / 1000.0) * fps))
                frame_idx = max(0, min(max(0, total_frames - 1), frame_idx))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                c_list, s_list = _extract_crops_from_landmarks(
                    rgb, row["lms"], scale_x=scale_x, scale_y=scale_y
                )
                crops_out.extend(c_list)
                sizes_out.extend(s_list)
            if crops_out:
                source_mode = "tsv"

    # Fallback: run MediaPipe PoseLandmarker on evenly spaced frames for videos without TSV.
    if not crops_out and mp_landmarker is not None:
        import mediapipe as mp  # Lazy import so CPU unit tests do not require mediapipe.

        lo_f = int(0.10 * total_frames)
        hi_f = max(lo_f + 1, int(0.90 * total_frames))
        sample_idxs = np.linspace(lo_f, hi_f - 1, num=max_frames, dtype=np.int64)
        for f_idx in sample_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = mp_landmarker.detect(mp_img)
            if not res.pose_landmarks:
                continue
            pts = res.pose_landmarks[0]
            h, w = rgb.shape[:2]
            lms = {
                "LEFT_SHOULDER": (pts[MP_LEFT_SHOULDER].x * w, pts[MP_LEFT_SHOULDER].y * h, float(pts[MP_LEFT_SHOULDER].visibility)),
                "RIGHT_SHOULDER": (pts[MP_RIGHT_SHOULDER].x * w, pts[MP_RIGHT_SHOULDER].y * h, float(pts[MP_RIGHT_SHOULDER].visibility)),
                "LEFT_ELBOW": (pts[MP_LEFT_ELBOW].x * w, pts[MP_LEFT_ELBOW].y * h, float(pts[MP_LEFT_ELBOW].visibility)),
                "RIGHT_ELBOW": (pts[MP_RIGHT_ELBOW].x * w, pts[MP_RIGHT_ELBOW].y * h, float(pts[MP_RIGHT_ELBOW].visibility)),
                "LEFT_WRIST": (pts[MP_LEFT_WRIST].x * w, pts[MP_LEFT_WRIST].y * h, float(pts[MP_LEFT_WRIST].visibility)),
                "RIGHT_WRIST": (pts[MP_RIGHT_WRIST].x * w, pts[MP_RIGHT_WRIST].y * h, float(pts[MP_RIGHT_WRIST].visibility)),
                "LEFT_HIP": (pts[MP_LEFT_HIP].x * w, pts[MP_LEFT_HIP].y * h, float(pts[MP_LEFT_HIP].visibility)),
                "RIGHT_HIP": (pts[MP_RIGHT_HIP].x * w, pts[MP_RIGHT_HIP].y * h, float(pts[MP_RIGHT_HIP].visibility)),
            }
            c_list, s_list = _extract_crops_from_landmarks(rgb, lms, scale_x=1.0, scale_y=1.0)
            crops_out.extend(c_list)
            sizes_out.extend(s_list)
        if crops_out:
            source_mode = "mediapipe"

    cap.release()
    if len(crops_out) > MAX_CROPS_PER_VIDEO:
        crops_out = crops_out[:MAX_CROPS_PER_VIDEO]
        sizes_out = sizes_out[:MAX_CROPS_PER_VIDEO]

    if crops_out:
        arr = np.stack(crops_out, axis=0).astype(np.uint8)
        med_px = float(np.median(sizes_out))
    else:
        arr = np.zeros((0, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        med_px = 0.0

    return VideoCropResult(
        stem=stem,
        filename=mp4_path.name,
        crops_rgb=arr,
        valid_count=int(arr.shape[0]),
        wrist_crop_px_median=med_px,
        source_mode=source_mode,
    )


class TinyDepthwiseBackbone(nn.Module):
    """Pure-PyTorch lightweight depthwise-separable CNN fallback for offline CPU tests."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU6(inplace=True),
            self._dw_block(24, 48, stride=2),
            self._dw_block(48, 96, stride=2),
            self._dw_block(96, 160, stride=2),
            self._dw_block(160, out_dim, stride=2),
        )
        self.out_dim = out_dim

    @staticmethod
    def _dw_block(in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TimmFeatureBackbone(nn.Module):
    """Lightweight timm adapter returning a 4D (B, C, H, W) feature map for MIL pooling."""

    def __init__(self, model_name: str, pretrained: bool = True) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                f"timm is required for backbone='timm:{model_name}'. Install timm to use timm:* backbones."
            ) from exc

        self.model_name = model_name
        self._use_features_only = False
        try:
            self.model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,
                global_pool="",
            )
        except (TypeError, ValueError):
            self.model = timm.create_model(
                model_name,
                pretrained=pretrained,
                features_only=True,
            )
            self._use_features_only = True

        was_training = self.training
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, CROP_SIZE, CROP_SIZE, dtype=torch.float32)
            out = self._extract_4d(dummy)
        if was_training:
            self.train()
        self.out_channels = int(out.shape[1])

    def _extract_4d(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model(x)
        if isinstance(feat, (list, tuple)):
            feat = feat[-1]
        if feat.ndim == 4:
            return feat
        if feat.ndim == 3:
            return feat.transpose(1, 2).unsqueeze(-1)
        if feat.ndim == 2:
            return feat.unsqueeze(-1).unsqueeze(-1)
        raise RuntimeError(
            f"Unsupported feature tensor shape {tuple(feat.shape)} from timm:{self.model_name}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._extract_4d(x)


def resolve_min_ckpt_epoch(backbone: str, min_ckpt_epoch: Optional[int] = None) -> int:
    """Resolve minimum checkpoint epoch (default 4 for timm:*, 10 for legacy backbones)."""
    if min_ckpt_epoch is not None:
        return max(1, int(min_ckpt_epoch))
    if str(backbone).startswith("timm:"):
        return 4
    return 10


def _build_backbone(backbone: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Instantiate timm:*, MobileNetV3-Small, MobileNetV2, or pure-PyTorch fallback."""
    if backbone == "tiny_dw":
        net = TinyDepthwiseBackbone(out_dim=256)
        return net, net.out_dim

    if backbone.startswith("timm:"):
        model_name = backbone[len("timm:") :].strip()
        if not model_name:
            raise ValueError("timm: backbone requires a model name, e.g. 'timm:emo2_5m.dist_in1k'")
        net = _TimmFeatureBackbone(model_name=model_name, pretrained=pretrained)
        return net, net.out_channels

    try:
        from torchvision import models as tv_models
    except ImportError as exc:
        if pretrained:
            raise ImportError(
                "torchvision is required when pretrained=True. Install torchvision or use backbone='tiny_dw'."
            ) from exc
        net = TinyDepthwiseBackbone(out_dim=256)
        return net, net.out_dim

    if backbone == "mobilenet_v3_small":
        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base = tv_models.mobilenet_v3_small(weights=weights)
        return base.features, 576
    if backbone == "mobilenet_v2":
        weights = tv_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        base = tv_models.mobilenet_v2(weights=weights)
        return base.features, 1280
    raise ValueError(f"Unsupported backbone: {backbone}")


class WristHandleMILNet(nn.Module):
    """Video-level Top-K + Gated Attention MIL network over 96x96 RGB wrist crops."""

    def __init__(
        self,
        backbone: str = "mobilenet_v3_small",
        pretrained: bool = True,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        topk_frac: float = 0.35,
        topk_min: int = 2,
        topk_blend: float = 0.85,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.topk_frac = float(topk_frac)
        self.topk_min = int(topk_min)
        self.topk_blend = float(topk_blend)

        self.features, feat_dim = _build_backbone(backbone, pretrained=pretrained)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feat_dim = feat_dim

        # ImageNet normalization baked into module buffers for identical train & ONNX serve.
        self.register_buffer(
            "img_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "img_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )

        # Shared single-crop handle head (also exported standalone for Studio ONNX).
        self.crop_head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Gated attention branch (Ilse et al. 2018) for smooth video-level pooling residual.
        self.attn_v = nn.Linear(feat_dim, hidden_dim)
        self.attn_u = nn.Linear(feat_dim, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim, 1)

    def encode_crops(self, crops_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [M, 3, 96, 96] float32 in [0, 1] -> (embeddings [M, D], crop_logits [M])."""
        x = (crops_01 - self.img_mean) / self.img_std
        feat = self.pool(self.features(x)).flatten(1)
        crop_logits = self.crop_head(feat).squeeze(-1)
        return feat, crop_logits

    def forward(
        self,
        bag_crops_01: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on a batch of video crop bags.

        Args:
            bag_crops_01: float32 tensor [B, N, 3, 96, 96] in [0, 1].
            valid_mask: bool tensor [B, N], True for real wrist crops, False for padding.
        """
        bsz, n_inst, c, h, w = bag_crops_01.shape
        flat_crops = bag_crops_01.reshape(bsz * n_inst, c, h, w)
        flat_feat, flat_logits = self.encode_crops(flat_crops)
        feat = flat_feat.view(bsz, n_inst, self.feat_dim)
        crop_logits = flat_logits.view(bsz, n_inst)

        # Gated attention weights strictly masked to valid crops.
        attn_raw = self.attn_w(torch.tanh(self.attn_v(feat)) * torch.sigmoid(self.attn_u(feat))).squeeze(-1)
        attn_masked = attn_raw.masked_fill(~valid_mask, -1e4)
        attn_weights = torch.softmax(attn_masked, dim=-1)
        attn_weights = attn_weights * valid_mask.float()
        attn_denom = attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attn_weights = attn_weights / attn_denom
        attn_video_logit = (attn_weights * crop_logits).sum(dim=-1)

        # Top-K MIL pooling (NeurIPS 2024 MDVAD): focuses loss on cleanest visible handles
        # for positives and hardest false-alarm crops for ropeless negatives.
        topk_video_logits: list[torch.Tensor] = []
        for b in range(bsz):
            v_mask = valid_mask[b]
            n_val = int(v_mask.sum().item())
            if n_val <= 0:
                topk_video_logits.append(crop_logits.new_zeros(()))
                continue
            v_logits = crop_logits[b, v_mask]
            k = max(1, min(n_val, max(self.topk_min, int(math.ceil(self.topk_frac * n_val)))))
            top_vals = torch.topk(v_logits, k=k, largest=True).values
            topk_video_logits.append(top_vals.mean())
        topk_video_logit = torch.stack(topk_video_logits, dim=0)

        has_any = valid_mask.any(dim=-1)
        video_logit = self.topk_blend * topk_video_logit + (1.0 - self.topk_blend) * attn_video_logit
        video_logit = torch.where(has_any, video_logit, torch.zeros_like(video_logit))
        return {
            "video_logit": video_logit,
            "topk_logit": topk_video_logit,
            "attn_logit": attn_video_logit,
            "crop_logits": crop_logits,
            "attn_weights": attn_weights,
        }


class SingleCropHandleONNXWrapper(nn.Module):
    """Standalone ONNX wrapper: [B, 3, 96, 96] float32 in [0, 1] -> [B, 1] handle prob."""

    def __init__(self, mil_model: WristHandleMILNet) -> None:
        super().__init__()
        self.features = mil_model.features
        self.pool = mil_model.pool
        self.crop_head = mil_model.crop_head
        self.register_buffer("img_mean", mil_model.img_mean.clone())
        self.register_buffer("img_std", mil_model.img_std.clone())

    def forward(self, crops_01: torch.Tensor) -> torch.Tensor:
        x = (crops_01 - self.img_mean) / self.img_std
        feat = self.pool(self.features(x)).flatten(1)
        logit = self.crop_head(feat)
        return torch.sigmoid(logit)


def augment_wrist_crop_bag(
    crops_01: torch.Tensor,
    valid_mask: torch.Tensor,
    drop_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-friendly anti-shortcut augmentations on [B, N, 3, 96, 96] float32 in [0, 1]."""
    bsz, n_inst, c, h, w = crops_01.shape
    out = crops_01.clone()
    out_mask = valid_mask.clone()

    # 1. Random horizontal flip per crop (handles are symmetric left/right).
    flip_mask = (torch.rand((bsz, n_inst, 1, 1, 1), device=out.device) < 0.5)
    out = torch.where(flip_mask, torch.flip(out, dims=[-1]), out)

    # 2. Random color jitter (brightness + contrast + channel gain) to block studio lighting shortcuts.
    bright = 1.0 + (torch.rand((bsz, n_inst, 1, 1, 1), device=out.device) * 0.50 - 0.25)
    contrast = 1.0 + (torch.rand((bsz, n_inst, 1, 1, 1), device=out.device) * 0.40 - 0.20)
    mean_lum = out.mean(dim=(-2, -1), keepdim=True)
    out = ((out - mean_lum) * contrast + mean_lum) * bright

    # 3. Random grayscale (p=0.15) so the network relies on handle geometry/edges, not rope color.
    gray_mask = (torch.rand((bsz, n_inst, 1, 1, 1), device=out.device) < 0.15)
    gray = (
        0.299 * out[:, :, 0:1] + 0.587 * out[:, :, 1:2] + 0.114 * out[:, :, 2:3]
    ).expand(-1, -1, 3, -1, -1)
    out = torch.where(gray_mask, gray, out)

    # 4. Random slight sensor noise (p=0.20) simulating motion blur / low-light camera grain.
    noise_mask = (torch.rand((bsz, n_inst, 1, 1, 1), device=out.device) < 0.20)
    noise = torch.randn_like(out) * 0.03
    out = torch.where(noise_mask, out + noise, out).clamp(0.0, 1.0)

    # 5. Random crop dropout inside bags with >= 6 valid crops.
    if drop_prob > 0.0:
        for b in range(bsz):
            n_val = int(out_mask[b].sum().item())
            if n_val >= 6:
                keep = torch.rand((n_inst,), device=out.device) >= drop_prob
                cand = out_mask[b] & keep
                if int(cand.sum().item()) >= 4:
                    out_mask[b] = cand

    return out, out_mask


def compute_mil_loss(
    out: dict[str, torch.Tensor],
    targets: torch.Tensor,
    label_smoothing: float = 0.03,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Label-smoothed BCE on video_logit with auxiliary Top-K sharpness supervision."""
    y = targets.float()
    y_smooth = y * (1.0 - label_smoothing) + 0.5 * label_smoothing
    pw = torch.tensor([pos_weight], device=y.device, dtype=torch.float32)
    loss_main = F.binary_cross_entropy_with_logits(out["video_logit"], y_smooth, pos_weight=pw)
    loss_topk = F.binary_cross_entropy_with_logits(out["topk_logit"], y_smooth, pos_weight=pw)
    return 0.75 * loss_main + 0.25 * loss_topk


def export_single_crop_onnx(
    mil_model: WristHandleMILNet,
    onnx_fp32_path: pathlib.Path,
    opset_version: int = 17,
    verify_atol: float = 1e-4,
) -> dict[str, Any]:
    """Export single-crop handle scorer to FP32 ONNX and verify ONNXRuntime parity."""
    import onnxruntime as ort

    mil_model_cpu = mil_model.to("cpu").eval()
    wrapper = SingleCropHandleONNXWrapper(mil_model_cpu).eval()

    rng = np.random.default_rng(42)
    sample_np = rng.uniform(0.0, 1.0, size=(4, 3, CROP_SIZE, CROP_SIZE)).astype(np.float32)
    sample_t = torch.from_numpy(sample_np)

    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = onnx_fp32_path.with_suffix(".onnx.tmp")

    with torch.no_grad():
        pt_out = wrapper(sample_t).numpy()
        export_kwargs: dict[str, Any] = {
            "export_params": True,
            "opset_version": opset_version,
            "do_constant_folding": True,
            "input_names": ["wrist_crop_rgb01"],
            "output_names": ["handle_prob"],
            "dynamic_axes": {
                "wrist_crop_rgb01": {0: "batch"},
                "handle_prob": {0: "batch"},
            },
        }
        try:
            # Prefer legacy TorchScript exporter when available for deterministic opset 17 compatibility.
            torch.onnx.export(wrapper, sample_t, str(tmp_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, sample_t, str(tmp_path), **export_kwargs)

    tmp_path.replace(onnx_fp32_path)

    sess = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["handle_prob"], {"wrist_crop_rgb01": sample_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    if not np.isfinite(max_abs_diff) or max_abs_diff > verify_atol:
        raise AssertionError(
            f"ONNX parity failed: max_abs_diff={max_abs_diff:.6e} > atol={verify_atol:.6e}"
        )

    size_mb = onnx_fp32_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "onnx_path": str(onnx_fp32_path),
        "size_mb": round(size_mb, 3),
        "max_abs_diff": max_abs_diff,
        "opset": opset_version,
        "parity_pass": True,
    }


# ==============================================================================
# JGT-v13 Referee 2 v3: Kinetics-600 Wrist-Crop Harvester + 5-Fold CUDA Trainer
# ==============================================================================

K600_REF2_V3_SOURCES: tuple[tuple[str, int, str, str, int], ...] = (
    # Hard Negatives (label=0): boxing, kicking, cardio, dance footwork
    ("k600_neg_punching_bag_val", 0, "val", "punching bag", 45),
    ("k600_neg_punching_bag_tr", 0, "train", "punching bag", 45),
    ("k600_neg_punching_person_val", 0, "val", "punching person (boxing)", 45),
    ("k600_neg_side_kick_val", 0, "val", "side kick", 35),
    ("k600_neg_jumping_jacks_val", 0, "val", "jumping jacks", 45),
    ("k600_neg_aerobics_val", 0, "val", "doing aerobics", 45),
    ("k600_neg_zumba_val", 0, "val", "zumba", 40),
    ("k600_neg_jumpstyle_val", 0, "val", "jumpstyle dancing", 40),
    ("k600_neg_tap_dancing_val", 0, "val", "tap dancing", 35),
    # Hard Positives (label=1): diverse outdoor/low-light/wide-shot skipping rope
    ("k600_pos_skipping_rope_val", 1, "val", "skipping rope", 50),
    ("k600_pos_skipping_rope_tr", 1, "train", "skipping rope", 190),
)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))


def _atomic_save_extra_npz(
    out_npz: pathlib.Path,
    stems: list[str],
    bags: list[np.ndarray],
    valid_counts: list[int],
    labels: list[int],
    source_tags: list[str],
    wrist_px_medians: list[float],
) -> None:
    """Atomically write harvested extra wrist-crop cache to .npz."""
    import os

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.parent / f"{out_npz.stem}.tmp.npz"
    n = len(stems)
    if n > 0:
        bags_arr = np.stack(bags, axis=0).astype(np.uint8)
    else:
        bags_arr = np.zeros((0, MAX_CROPS_PER_VIDEO, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    np.savez_compressed(
        tmp_npz,
        stems=np.asarray(stems, dtype=np.str_),
        bags=bags_arr,
        valid_counts=np.asarray(valid_counts, dtype=np.int32),
        labels=np.asarray(labels, dtype=np.int8),
        source_tags=np.asarray(source_tags, dtype=np.str_),
        wrist_px_medians=np.asarray(wrist_px_medians, dtype=np.float32),
    )
    os.replace(tmp_npz, out_npz)


def _load_extra_npz(
    extra_npz: pathlib.Path,
) -> tuple[list[str], list[np.ndarray], list[int], list[int], list[str], list[float]]:
    if not extra_npz.is_file():
        return [], [], [], [], [], []
    with np.load(extra_npz, allow_pickle=False) as z:
        stems = [str(s) for s in z["stems"].tolist()]
        bags_raw = z["bags"]
        bags = [bags_raw[i].copy() for i in range(len(stems))]
        valid_counts = [int(v) for v in z["valid_counts"].tolist()]
        labels = [int(v) for v in z["labels"].tolist()]
        source_tags = (
            [str(s) for s in z["source_tags"].tolist()]
            if "source_tags" in z.files
            else ["extra"] * len(stems)
        )
        wrist_px = (
            [float(v) for v in z["wrist_px_medians"].tolist()]
            if "wrist_px_medians" in z.files
            else [48.0] * len(stems)
        )
    return stems, bags, valid_counts, labels, source_tags, wrist_px


def _create_pose_landmarker(pose_model_path: pathlib.Path) -> Any:
    if not pose_model_path.is_file():
        raise FileNotFoundError(f"MediaPipe pose model not found: {pose_model_path}")
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
    )
    return mp_vision.PoseLandmarker.create_from_options(opts)


def harvest_extra_wrist_crops_k600(
    out_npz: pathlib.Path,
    pose_model_path: pathlib.Path,
    holdout_manifest_path: pathlib.Path,
    core_cache_npz: Optional[pathlib.Path] = None,
    min_valid_crops: int = 4,
    checkpoint_every: int = 40,
    max_per_class_override: int = 0,
) -> dict[str, Any]:
    """Stream Kinetics-600 AWS S3 tarballs, extract 96x96 wrist crops, delete temp MP4s."""
    import hashlib
    import re
    import tarfile
    import tempfile
    import time
    import urllib.error
    import urllib.parse
    import urllib.request

    t0 = time.time()
    holdout_stems = load_holdout_stems(holdout_manifest_path)
    core_stems: set[str] = set()
    if core_cache_npz is not None and core_cache_npz.is_file():
        with np.load(core_cache_npz, allow_pickle=False) as z:
            core_stems = {strip_media_ext(str(s)) for s in z["stems"].tolist()}

    stems, bags, valid_counts, labels, source_tags, wrist_px = _load_extra_npz(out_npz)
    existing_stems = {strip_media_ext(s) for s in stems}
    class_counts: dict[str, int] = {}
    for tag in source_tags:
        class_counts[tag] = class_counts.get(tag, 0) + 1

    print(
        f"[{time.time() - t0:6.1f}s] [HARVEST-V3] Resuming with {len(stems)} cached clips "
        f"(pos={sum(1 for y in labels if y == 1)}, neg={sum(1 for y in labels if y == 0)})",
        flush=True,
    )

    video_exts = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
    landmarker = _create_pose_landmarker(pose_model_path)
    newly_added = 0
    failed_sources: list[str] = []

    try:
        with tempfile.TemporaryDirectory(prefix="ref2v3_k600_") as tmp_dir_s:
            tmp_dir = pathlib.Path(tmp_dir_s)
            for source_tag, label, split, class_name, default_target in K600_REF2_V3_SOURCES:
                target = max_per_class_override if max_per_class_override > 0 else default_target
                already = class_counts.get(source_tag, 0)
                if already >= target:
                    print(
                        f"[{time.time() - t0:6.1f}s] [SKIP] {source_tag}: already {already}/{target}",
                        flush=True,
                    )
                    continue

                url = f"https://s3.amazonaws.com/kinetics/600/{split}/{urllib.parse.quote(class_name)}.tar.gz"
                print(
                    f"[{time.time() - t0:6.1f}s] [STREAM] {source_tag} (label={label}, need={target - already}) <- {url}",
                    flush=True,
                )
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (compatible; Google-Agent; "
                            "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
                        )
                    },
                )
                kept_here = already
                scanned_here = 0
                max_scan = max(target * 4, target + 40)
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                            for member in tf:
                                if kept_here >= target or scanned_here >= max_scan:
                                    break
                                if not member.isfile():
                                    continue
                                ext = pathlib.Path(member.name).suffix.lower()
                                if ext not in video_exts:
                                    continue
                                scanned_here += 1
                                raw_stem = pathlib.Path(member.name).stem
                                clean_base = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem).strip("_")[:40] or "clip"
                                h8 = hashlib.sha1(f"{source_tag}::{member.name}".encode("utf-8")).hexdigest()[:8]
                                clip_stem = f"ref2v3_{source_tag}_{clean_base}_{h8}"
                                norm_stem = strip_media_ext(clip_stem)
                                raw_norm = strip_media_ext(raw_stem)
                                if (
                                    norm_stem in existing_stems
                                    or norm_stem in holdout_stems
                                    or raw_norm in holdout_stems
                                    or norm_stem in core_stems
                                    or raw_norm in core_stems
                                ):
                                    continue

                                src_f = tf.extractfile(member)
                                if src_f is None:
                                    continue
                                tmp_mp4 = tmp_dir / f"{clip_stem}{ext}"
                                try:
                                    tmp_mp4.write_bytes(src_f.read())
                                    res = extract_wrist_crops_for_video(
                                        tmp_mp4,
                                        poses_dir=None,
                                        manifest_dims=None,
                                        mp_landmarker=landmarker,
                                        max_frames=MAX_FRAMES_PER_VIDEO,
                                    )
                                finally:
                                    if tmp_mp4.exists():
                                        tmp_mp4.unlink(missing_ok=True)

                                if res.valid_count < min_valid_crops:
                                    continue

                                bag = np.zeros(
                                    (MAX_CROPS_PER_VIDEO, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8
                                )
                                cnt = min(res.valid_count, MAX_CROPS_PER_VIDEO)
                                bag[:cnt] = res.crops_rgb[:cnt]

                                stems.append(clip_stem)
                                bags.append(bag)
                                valid_counts.append(cnt)
                                labels.append(int(label))
                                source_tags.append(source_tag)
                                wrist_px.append(float(res.wrist_crop_px_median))
                                existing_stems.add(norm_stem)
                                kept_here += 1
                                newly_added += 1

                                if newly_added % checkpoint_every == 0:
                                    _atomic_save_extra_npz(
                                        out_npz, stems, bags, valid_counts, labels, source_tags, wrist_px
                                    )
                                    print(
                                        f"[{time.time() - t0:6.1f}s] [CKPT] total={len(stems)} "
                                        f"(pos={sum(1 for y in labels if y == 1)}, neg={sum(1 for y in labels if y == 0)}) "
                                        f"| {source_tag}={kept_here}/{target}",
                                        flush=True,
                                    )
                except (urllib.error.URLError, tarfile.TarError, TimeoutError, OSError) as exc:
                    print(
                        f"[{time.time() - t0:6.1f}s] [WARN] Stream error on {source_tag}: {exc}",
                        flush=True,
                    )
                    failed_sources.append(f"{source_tag}: {exc}")

                class_counts[source_tag] = kept_here
                _atomic_save_extra_npz(
                    out_npz, stems, bags, valid_counts, labels, source_tags, wrist_px
                )
                print(
                    f"[{time.time() - t0:6.1f}s] [DONE-CLASS] {source_tag}: {kept_here}/{target} "
                    f"(scanned={scanned_here}, total={len(stems)})",
                    flush=True,
                )
    finally:
        landmarker.close()

    summary = {
        "out_npz": str(out_npz),
        "total_clips": len(stems),
        "n_pos": sum(1 for y in labels if y == 1),
        "n_neg": sum(1 for y in labels if y == 0),
        "newly_added": newly_added,
        "class_counts": class_counts,
        "failed_sources": failed_sources,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[{time.time() - t0:6.1f}s] [HARVEST-V3 COMPLETE] {summary}", flush=True)
    return summary


def _compute_weighted_mil_loss(
    out: dict[str, torch.Tensor],
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    label_smoothing: float = 0.03,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    y = targets.float()
    y_smooth = y * (1.0 - label_smoothing) + 0.5 * label_smoothing
    pw = torch.tensor([pos_weight], device=y.device, dtype=torch.float32)
    l_main = F.binary_cross_entropy_with_logits(
        out["video_logit"], y_smooth, pos_weight=pw, reduction="none"
    )
    l_topk = F.binary_cross_entropy_with_logits(
        out["topk_logit"], y_smooth, pos_weight=pw, reduction="none"
    )
    per_sample = 0.75 * l_main + 0.25 * l_topk
    w = sample_weights.float().to(y.device)
    return (per_sample * w).sum() / w.sum().clamp_min(1e-6)


def _score_video_bag_onnx(
    sess: Any,
    crops_rgb: np.ndarray,
    topk_frac: float = 0.35,
    topk_min: int = 2,
    *,
    rust_module: Any | None = None,
) -> tuple[float, float]:
    """Score uint8 [N, 96, 96, 3] wrist crops with exported ONNX -> (topk_prob, mean_prob)."""
    if crops_rgb.shape[0] <= 0:
        return 0.5, 0.5
    inp = np.transpose(crops_rgb.astype(np.float32) / 255.0, (0, 3, 1, 2))
    probs = sess.run(["handle_prob"], {"wrist_crop_rgb01": inp})[0].reshape(-1)
    mod = rust_module if rust_module is not None else _try_load_jumpvex_core()
    if mod is not None and hasattr(mod, "py_top_k_mean_prob"):
        topk_val = mod.py_top_k_mean_prob(
            [float(x) for x in probs],
            top_k_frac=float(topk_frac),
            min_k=int(topk_min),
        )
        if topk_val is not None:
            return float(topk_val), float(np.mean(probs))
    n = len(probs)
    k = max(1, min(n, max(topk_min, int(math.ceil(topk_frac * n)))))
    top_probs = np.sort(probs)[-k:]
    return float(np.mean(top_probs)), float(np.mean(probs))


def train_ref2_v3_5fold(
    core_cache_npz: pathlib.Path,
    dataset_dir: pathlib.Path,
    out_dir: pathlib.Path,
    extra_cache_npz: Optional[pathlib.Path] = None,
    ref2_v2_oof_json: Optional[pathlib.Path] = None,
    backbone: str = "mobilenet_v3_small",
    pretrained: bool = True,
    total_epochs: int = 22,
    warmup_epochs: int = 3,
    min_ckpt_epoch: Optional[int] = None,
    batch_size: int = 16,
    extra_weight: float = 0.75,
    seed: int = 42,
    overwrite: bool = False,
    holdout_videos_dir: Optional[pathlib.Path] = None,
    pose_model_path: Optional[pathlib.Path] = None,
) -> dict[str, Any]:
    """Train 5-fold Ref2 v3 on Core + Extra crops, validate strictly on pure Core OOF."""
    import json
    import os
    import time
    from torch.utils.data import DataLoader, Dataset

    t0 = time.time()
    min_ckpt_epoch = resolve_min_ckpt_epoch(backbone, min_ckpt_epoch)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    holdout_stems = load_holdout_stems(dataset_dir / "manifest_holdout20.tsv")
    gt_overrides = load_gt_label_overrides(dataset_dir / "ground_truth_all_videos.csv")
    verified_groups = load_verified_groups(dataset_dir / "verified_groups.csv")

    # Load Core wrist-crop cache
    core_bags: dict[str, np.ndarray] = {}
    with np.load(core_cache_npz, allow_pickle=False) as z:
        c_stems = [str(s) for s in z["stems"].tolist()]
        c_bags = z["bags"]
        c_counts = z["valid_counts"]
        for i, st in enumerate(c_stems):
            cnt = int(c_counts[i])
            core_bags[st] = c_bags[i, :cnt].copy()

    # Build authoritative Core records (prefer v2 OOF JSON metadata for exact 185-video parity)
    core_records: list[dict[str, Any]] = []
    if ref2_v2_oof_json is not None and ref2_v2_oof_json.is_file():
        v2_data = json.loads(ref2_v2_oof_json.read_text(encoding="utf-8"))
        v2_rows = v2_data.get("predictions", v2_data if isinstance(v2_data, list) else [])
        for row in v2_rows:
            st = str(row["stem"])
            if st not in core_bags:
                continue
            if strip_media_ext(st) in holdout_stems:
                continue
            core_records.append(
                {
                    "stem": st,
                    "filename": str(row.get("filename", f"{st}.mp4")),
                    "group": str(row.get("group") or resolve_athlete_group(st, verified_groups)),
                    "label": int(row["label"]),
                    "wrist_crop_px_median": float(row.get("wrist_crop_px_median", 64.0)),
                    "scale_confidence": float(row.get("scale_confidence", 1.0)),
                    "source_mode": str(row.get("source_mode", "tsv")),
                    "valid_crops": int(core_bags[st].shape[0]),
                }
            )
    else:
        for st, arr in sorted(core_bags.items()):
            norm = strip_media_ext(st)
            if norm in holdout_stems or norm not in gt_overrides:
                continue
            core_records.append(
                {
                    "stem": st,
                    "filename": f"{st}.mp4",
                    "group": resolve_athlete_group(st, verified_groups),
                    "label": int(gt_overrides[norm]),
                    "wrist_crop_px_median": 64.0,
                    "scale_confidence": 1.0,
                    "source_mode": "cache",
                    "valid_crops": int(arr.shape[0]),
                }
            )

    if len(core_records) < 10:
        raise RuntimeError(f"Too few Core records matched ({len(core_records)}) from {core_cache_npz}")

    core_stems_list = [r["stem"] for r in core_records]
    core_labels_list = [r["label"] for r in core_records]
    core_groups_list = [r["group"] for r in core_records]
    core_norm_set = {strip_media_ext(s) for s in core_stems_list}
    splits = build_stratified_group_folds(
        core_stems_list, core_labels_list, core_groups_list, n_splits=5, holdout_stems=holdout_stems
    )

    # Load Extra wrist-crop cache (strictly train-only, zero holdout/core overlap)
    extra_items: list[tuple[np.ndarray, int, float]] = []
    extra_pos = 0
    extra_neg = 0
    if extra_cache_npz is not None and extra_cache_npz.is_file():
        e_stems, e_bags, e_counts, e_labels, _, _ = _load_extra_npz(extra_cache_npz)
        for st, bag, cnt, lbl in zip(e_stems, e_bags, e_counts, e_labels):
            norm = strip_media_ext(st)
            if norm in holdout_stems or norm in core_norm_set or cnt < 1:
                continue
            extra_items.append((bag[:cnt].copy(), int(lbl), float(extra_weight)))
            if int(lbl) == 1:
                extra_pos += 1
            else:
                extra_neg += 1

    n_core_pos = sum(1 for y in core_labels_list if y == 1)
    n_core_neg = len(core_labels_list) - n_core_pos
    print(
        f"[{time.time() - t0:6.1f}s] [TRAIN-V3] device={device} backbone={backbone} "
        f"core={len(core_records)} (pos={n_core_pos}, neg={n_core_neg}) "
        f"+ extra={len(extra_items)} (pos={extra_pos}, neg={extra_neg}, w={extra_weight})",
        flush=True,
    )

    class _BagDS(Dataset):
        def __init__(self, samples: list[tuple[np.ndarray, int, float, int]]):
            self.samples = samples

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, i: int):
            arr, lbl, w, ridx = self.samples[i]
            cnt = min(arr.shape[0], MAX_CROPS_PER_VIDEO)
            bag = np.zeros((MAX_CROPS_PER_VIDEO, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
            bag[:cnt] = arr[:cnt]
            mask = np.zeros((MAX_CROPS_PER_VIDEO,), dtype=bool)
            mask[:cnt] = True
            bag_t = torch.from_numpy(bag).permute(0, 3, 1, 2).float().div_(255.0)
            return (
                bag_t,
                torch.from_numpy(mask),
                torch.tensor(float(lbl), dtype=torch.float32),
                torch.tensor(float(w), dtype=torch.float32),
                ridx,
            )

    oof_rows: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    best_overall_auc = -1.0
    best_overall_state: Optional[dict[str, torch.Tensor]] = None
    best_overall_temp = 1.0
    best_overall_fold = 0

    for fold_id, (tr_idx, va_idx) in enumerate(splits):
        ckpt_path = out_dir / f"fold_{fold_id}_best.pt"
        va_samples = [
            (core_bags[core_records[int(i)]["stem"]], int(core_records[int(i)]["label"]), 1.0, int(i))
            for i in va_idx
        ]
        va_loader = DataLoader(_BagDS(va_samples), batch_size=batch_size, shuffle=False, num_workers=0)

        if ckpt_path.is_file() and not overwrite:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            best_state = ckpt["state_dict"]
            best_auc = float(ckpt["best_val_auroc"])
            best_ep = int(ckpt["best_epoch"])
            temp = float(ckpt["temperature"])
            model = WristHandleMILNet(
                backbone=backbone, pretrained=False, hidden_dim=128, dropout=0.25
            ).to(device)
            model.load_state_dict(best_state)
            model.eval()
            va_logits, va_topk, va_ys, va_ridxs = [], [], [], []
            with torch.no_grad():
                for bags_t, masks_t, ys_t, _, ridxs_t in va_loader:
                    out = model(bags_t.to(device), masks_t.to(device))
                    va_logits.extend(out["video_logit"].cpu().numpy().tolist())
                    va_topk.extend(_sigmoid_np(out["topk_logit"].cpu().numpy()).tolist())
                    va_ys.extend(ys_t.numpy().tolist())
                    va_ridxs.extend(ridxs_t.numpy().tolist())
            best_logits = np.asarray(va_logits, dtype=np.float64)
            best_topk = np.asarray(va_topk, dtype=np.float64)
            best_ridxs = [int(x) for x in va_ridxs]
            print(
                f"[{time.time() - t0:6.1f}s] [Fold {fold_id}] Resumed from checkpoint: "
                f"val_auroc={best_auc:.5f}@ep{best_ep} T={temp}",
                flush=True,
            )
        else:
            tr_samples: list[tuple[np.ndarray, int, float, int]] = [
                (core_bags[core_records[int(i)]["stem"]], int(core_records[int(i)]["label"]), 1.0, int(i))
                for i in tr_idx
            ]
            for arr, lbl, w in extra_items:
                tr_samples.append((arr, lbl, w, -1))

            tr_pos = sum(1 for s in tr_samples if s[1] == 1)
            tr_neg = len(tr_samples) - tr_pos
            pos_weight = float(tr_neg) / float(max(1, tr_pos))
            tr_loader = DataLoader(_BagDS(tr_samples), batch_size=batch_size, shuffle=True, num_workers=0)

            model = WristHandleMILNet(
                backbone=backbone,
                pretrained=pretrained,
                hidden_dim=128,
                dropout=0.25,
                topk_frac=0.35,
                topk_min=2,
                topk_blend=0.85,
            ).to(device)

            for p in model.features.parameters():
                p.requires_grad = False
            head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
            optimizer = torch.optim.AdamW(head_params, lr=1.5e-3, weight_decay=1e-2)
            scheduler = None

            best_auc = -1.0
            best_vloss = 1e9
            best_ep = 0
            best_state = None
            best_logits = np.zeros((len(va_samples),), dtype=np.float64)
            best_topk = np.zeros((len(va_samples),), dtype=np.float64)
            best_ys = [s[1] for s in va_samples]
            best_ridxs = [s[3] for s in va_samples]

            for ep in range(1, total_epochs + 1):
                if ep == warmup_epochs + 1:
                    for p in model.features.parameters():
                        p.requires_grad = True
                    optimizer = torch.optim.AdamW(
                        [
                            {"params": model.features.parameters(), "lr": 1.5e-4},
                            {"params": head_params, "lr": 6.0e-4},
                        ],
                        weight_decay=1e-2,
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=1e-5
                    )

                model.train()
                tr_losses = []
                for bags_t, masks_t, ys_t, ws_t, _ in tr_loader:
                    bags_t = bags_t.to(device)
                    masks_t = masks_t.to(device)
                    ys_t = ys_t.to(device)
                    ws_t = ws_t.to(device)
                    bags_t, masks_t = augment_wrist_crop_bag(bags_t, masks_t, drop_prob=0.15)
                    optimizer.zero_grad(set_to_none=True)
                    out = model(bags_t, masks_t)
                    loss = _compute_weighted_mil_loss(
                        out, ys_t, ws_t, label_smoothing=0.03, pos_weight=pos_weight
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    tr_losses.append(float(loss.item()))
                if scheduler is not None:
                    scheduler.step()

                model.eval()
                va_losses, va_logits, va_topk, va_ys_ep, va_ridxs_ep = [], [], [], [], []
                with torch.no_grad():
                    for bags_t, masks_t, ys_t, ws_t, ridxs_t in va_loader:
                        bags_t = bags_t.to(device)
                        masks_t = masks_t.to(device)
                        ys_t = ys_t.to(device)
                        ws_t = ws_t.to(device)
                        out = model(bags_t, masks_t)
                        vloss = _compute_weighted_mil_loss(
                            out, ys_t, ws_t, label_smoothing=0.0, pos_weight=pos_weight
                        )
                        va_losses.append(float(vloss.item()))
                        va_logits.extend(out["video_logit"].cpu().numpy().tolist())
                        va_topk.extend(_sigmoid_np(out["topk_logit"].cpu().numpy()).tolist())
                        va_ys_ep.extend(ys_t.cpu().numpy().tolist())
                        va_ridxs_ep.extend(ridxs_t.numpy().tolist())

                va_arr = np.asarray(va_logits, dtype=np.float64)
                y_arr = [int(v) for v in va_ys_ep]
                auc = float(compute_auroc(y_arr, _sigmoid_np(va_arr).tolist()))
                mean_vl = float(np.mean(va_losses))
                is_better = (auc > best_auc + 1e-6) or (
                    abs(auc - best_auc) <= 1e-6 and mean_vl < best_vloss
                )
                if (ep >= min_ckpt_epoch or ep == total_epochs) and is_better:
                    best_auc = auc
                    best_vloss = mean_vl
                    best_ep = ep
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    best_logits = va_arr
                    best_topk = np.asarray(va_topk, dtype=np.float64)
                    best_ys = y_arr
                    best_ridxs = [int(x) for x in va_ridxs_ep]

                if ep in (1, warmup_epochs, min_ckpt_epoch, 14, total_epochs):
                    print(
                        f"[{time.time() - t0:6.1f}s] [Fold {fold_id}] ep={ep:02d}/{total_epochs} "
                        f"tr={np.mean(tr_losses):.4f} va={mean_vl:.4f} auc={auc:.4f} "
                        f"(best={best_auc:.4f}@ep{best_ep})",
                        flush=True,
                    )

            assert best_state is not None
            temp = float(fit_temperature_scale(best_logits.tolist(), best_ys))
            tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "state_dict": best_state,
                    "fold": fold_id,
                    "best_val_auroc": best_auc,
                    "best_epoch": best_ep,
                    "temperature": temp,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_path)

        cal_probs = _sigmoid_np(best_logits / temp)
        for idx_pos, ridx in enumerate(best_ridxs):
            rec = core_records[ridx]
            oof_rows.append(
                {
                    "stem": rec["stem"],
                    "filename": rec["filename"],
                    "group": rec["group"],
                    "label": int(rec["label"]),
                    "fold": fold_id,
                    "handle_prob": round(float(cal_probs[idx_pos]), 5),
                    "topk_prob": round(float(best_topk[idx_pos]), 5),
                    "wrist_crop_px_median": round(float(rec["wrist_crop_px_median"]), 2),
                    "scale_confidence": round(float(rec["scale_confidence"]), 4),
                    "valid_crops": int(rec["valid_crops"]),
                    "source_mode": rec["source_mode"],
                }
            )
        fold_summaries.append(
            {
                "fold": fold_id,
                "n_val": len(best_ridxs),
                "best_val_auroc": round(best_auc, 5),
                "best_epoch": best_ep,
                "temperature": temp,
            }
        )
        if best_auc > best_overall_auc:
            best_overall_auc = best_auc
            best_overall_state = best_state
            best_overall_temp = temp
            best_overall_fold = fold_id

    oof_rows.sort(key=lambda r: r["stem"])
    all_y = [int(r["label"]) for r in oof_rows]
    all_p = [float(r["handle_prob"]) for r in oof_rows]
    pos_p = [float(r["handle_prob"]) for r in oof_rows if int(r["label"]) == 1]
    neg_p = [float(r["handle_prob"]) for r in oof_rows if int(r["label"]) == 0]
    oof_auroc = float(compute_auroc(all_y, all_p))

    oof_path = out_dir / "jgt_v13_referee2_v3_oof.json"
    oof_path.write_text(json.dumps({"predictions": oof_rows}, indent=2), encoding="utf-8")

    # Export best fold single-crop ONNX with temperature folded cleanly into final linear layer
    assert best_overall_state is not None
    export_model = WristHandleMILNet(
        backbone=backbone, pretrained=False, hidden_dim=128, dropout=0.25
    )
    export_model.load_state_dict(best_overall_state)
    with torch.no_grad():
        final_linear = export_model.crop_head[-1]
        assert isinstance(final_linear, nn.Linear)
        final_linear.weight.div_(float(best_overall_temp))
        if final_linear.bias is not None:
            final_linear.bias.div_(float(best_overall_temp))

    onnx_path = out_dir / "jgt_referee2_wrist_handle_v3_fp32.onnx"
    onnx_meta = export_single_crop_onnx(export_model, onnx_path)

    # Optional: score Hold-Out 26 videos immediately with newly exported v3 ONNX
    holdout_report_path: Optional[pathlib.Path] = None
    if holdout_videos_dir is not None and holdout_videos_dir.is_dir():
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        poses_dir = dataset_dir / "poses"
        manifest_dims = load_manifest_dimensions(dataset_dir / "manifest_all.tsv")
        landmarker = (
            _create_pose_landmarker(pose_model_path)
            if pose_model_path is not None and pose_model_path.is_file()
            else None
        )
        ho_preds: list[dict[str, Any]] = []
        try:
            for mp4 in sorted(holdout_videos_dir.glob("*.mp4")):
                if strip_media_ext(mp4.name) not in holdout_stems:
                    continue
                res = extract_wrist_crops_for_video(
                    mp4,
                    poses_dir=poses_dir if poses_dir.is_dir() else None,
                    manifest_dims=manifest_dims,
                    mp_landmarker=landmarker,
                    max_frames=MAX_FRAMES_PER_VIDEO,
                )
                hp, mp_prob = _score_video_bag_onnx(sess, res.crops_rgb)
                ho_preds.append(
                    {
                        "stem": res.stem,
                        "filename": res.filename,
                        "handle_prob": round(hp, 5),
                        "mean_prob": round(mp_prob, 5),
                        "wrist_crop_px_median": round(res.wrist_crop_px_median, 2),
                        "scale_confidence": round(compute_scale_confidence(res.wrist_crop_px_median), 4),
                        "valid_crops": res.valid_count,
                        "source_mode": res.source_mode,
                    }
                )
        finally:
            if landmarker is not None:
                landmarker.close()
        holdout_report_path = out_dir / "ref2_holdout26_v3.json"
        holdout_report_path.write_text(
            json.dumps(
                {
                    "schema_version": "holdout26_ref2_v3_report",
                    "videos_scored": len(ho_preds),
                    "ref2_predictions": ho_preds,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    verdict = {
        "schema_version": "jgt_v13_referee2_v3_verdict",
        "backbone": backbone,
        "core_videos": len(oof_rows),
        "core_pos": len(pos_p),
        "core_neg": len(neg_p),
        "extra_clips_used": len(extra_items),
        "extra_pos": extra_pos,
        "extra_neg": extra_neg,
        "extra_weight": extra_weight,
        "oof_auroc": round(oof_auroc, 5),
        "oof_auroc_delta_vs_v2": round(oof_auroc - 0.95256, 5),
        "pos_quantiles_0_5_10_25_50": [round(float(x), 4) for x in np.percentile(pos_p, [0, 5, 10, 25, 50])] if pos_p else [],
        "neg_quantiles_50_75_90_95_100": [round(float(x), 4) for x in np.percentile(neg_p, [50, 75, 90, 95, 100])] if neg_p else [],
        "best_fold": best_overall_fold,
        "best_fold_temperature": best_overall_temp,
        "folds": fold_summaries,
        "onnx": onnx_meta,
        "oof_json": str(oof_path),
        "holdout_v3_json": str(holdout_report_path) if holdout_report_path else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    verdict_path = out_dir / "jgt_v13_referee2_v3_verdict.json"
    verdict_path.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"[{time.time() - t0:6.1f}s] [TRAIN-V3 VERDICT]\n{json.dumps(verdict, indent=2)}", flush=True)
    return verdict


def _cli_main() -> int:
    import argparse

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    default_pose_model = repo_root / "app" / "src" / "main" / "assets" / "models" / "pose_landmarker_full.task"
    default_dataset_dir = repo_root / "training" / "dataset"

    ap = argparse.ArgumentParser(description="JGT-v13 Referee 2 Wrist-Handle v3 Harvester & 5-Fold Trainer")
    ap.add_argument("--harvest-extra-crops", action="store_true", help="Stream Kinetics-600 tarballs into extra wrist-crop .npz cache")
    ap.add_argument("--train-v3", action="store_true", help="Run 5-fold Ref2 v3 training on Core + Extra and export ONNX")
    ap.add_argument("--core-cache", type=pathlib.Path, default=None, help="Path to Core wrist_crops_cache_v1.npz")
    ap.add_argument("--extra-cache", type=pathlib.Path, default=None, help="Path to Extra wrist_crops_cache_v3_extra.npz")
    ap.add_argument("--ref2-v2-oof", type=pathlib.Path, default=None, help="Path to jgt_v13_referee2_v2_oof.json for exact 185-video Core metadata")
    ap.add_argument("--dataset-dir", type=pathlib.Path, default=default_dataset_dir)
    ap.add_argument("--pose-model", type=pathlib.Path, default=default_pose_model)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/ref2_v3_out"))
    ap.add_argument("--backbone", type=str, default="mobilenet_v3_small")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument(
        "--min-ckpt-epoch",
        type=int,
        default=None,
        help="Minimum epoch for best-checkpoint selection (default: 4 for timm:*, 10 for legacy backbones)",
    )
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--extra-weight", type=float, default=0.75)
    ap.add_argument("--max-per-class", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--holdout-videos-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if not args.harvest_extra_crops and not args.train_v3:
        ap.error("Specify at least one of --harvest-extra-crops or --train-v3")

    if args.harvest_extra_crops:
        if args.extra_cache is None:
            ap.error("--extra-cache is required for --harvest-extra-crops")
        harvest_extra_wrist_crops_k600(
            out_npz=args.extra_cache,
            pose_model_path=args.pose_model,
            holdout_manifest_path=args.dataset_dir / "manifest_holdout20.tsv",
            core_cache_npz=args.core_cache,
            max_per_class_override=int(args.max_per_class),
        )

    if args.train_v3:
        if args.core_cache is None:
            ap.error("--core-cache is required for --train-v3")
        train_ref2_v3_5fold(
            core_cache_npz=args.core_cache,
            dataset_dir=args.dataset_dir,
            out_dir=args.out_dir,
            extra_cache_npz=args.extra_cache,
            ref2_v2_oof_json=args.ref2_v2_oof,
            backbone=args.backbone,
            pretrained=not args.no_pretrained,
            total_epochs=int(args.epochs),
            warmup_epochs=int(args.warmup_epochs),
            min_ckpt_epoch=resolve_min_ckpt_epoch(args.backbone, args.min_ckpt_epoch),
            batch_size=int(args.batch_size),
            extra_weight=float(args.extra_weight),
            overwrite=bool(args.overwrite),
            holdout_videos_dir=args.holdout_videos_dir,
            pose_model_path=args.pose_model,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

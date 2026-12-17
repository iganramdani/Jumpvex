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


def compute_scale_confidence(wrist_crop_px_median: float) -> float:
    """Map raw wrist crop pixel size to soft veto confidence in [0.0, 1.0].

    Prevents distant wide-shot videos (e.g., <24px wrist crops) from receiving
    hard false rejections when rope handles are physically below pixel resolution.
    """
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


def _build_backbone(backbone: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Instantiate MobileNetV3-Small, MobileNetV2, or pure-PyTorch fallback."""
    if backbone == "tiny_dw":
        net = TinyDepthwiseBackbone(out_dim=256)
        return net, net.out_dim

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

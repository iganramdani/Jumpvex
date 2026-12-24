#!/usr/bin/env python3
"""
Jumpvex AI Engine v18 — PyTorch VM Trainer for Live (`JVX8` Causal MS-TCN)
and Studio (`ONNX` Bidirectional BiGRU + MS-TCN).

Trains on `training/dataset/features_v18.jvxbin` (20-channel `FeatureFrame` sequences)
with count-calibrated peak targets, balanced focal BCE loss, and AdamW cosine annealing.
"""

import argparse
import csv
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

from extract_poses import CHANNEL_NAMES, CHANNEL_SCHEMA_SHA256_PREFIX, NUM_CHANNELS

NUM_OUTPUTS = 19  # 5 event + 4 arm + 7 leg + 3 rope

REVIEWED_ZERO_JUMP_PATH = Path(__file__).resolve().parents[1] / "dataset/verified_zero_jump_sources.csv"


def apply_reviewed_zero_jump_overrides(records: list[dict], path: Path = REVIEWED_ZERO_JUMP_PATH) -> list[dict]:
    """Replace demonstrably false teacher counts without mutating the feature cache."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["filename", "reviewer", "reason"]:
            raise ValueError("Expected filename,reviewer,reason zero-jump header")
        names = set()
        for row in reader:
            name = (row.get("filename") or "").strip()
            if (not name or name.endswith("#mlkit") or name in names
                    or not (row.get("reviewer") or "").strip()
                    or not (row.get("reason") or "").strip()):
                raise ValueError(f"Invalid reviewed zero-jump row on line {reader.line_num}")
            names.add(name)
    changed = [r["name"] for r in records if r["name"].removesuffix("#mlkit") in names]
    if changed:
        print(f"Reviewed zero-jump overrides: {', '.join(changed)}", flush=True)
    return [{**r, "gt_jumps": 0, "reviewed_zero_jump": True} if r["name"].removesuffix("#mlkit") in names else r
            for r in records]


def mask_reviewed_zero_jump_teacher_probs(
    teacher_probs: torch.Tensor | None, win_vid_idx: np.ndarray, records: list[dict]
) -> torch.Tensor | None:
    """Prevent stale teacher probabilities from restoring reviewed false jump labels."""
    if teacher_probs is None:
        return None
    reviewed = torch.tensor([bool(records[i].get("reviewed_zero_jump")) for i in win_vid_idx])
    if not reviewed.any():
        return teacher_probs
    corrected = teacher_probs.clone()
    corrected[reviewed] = 0.0
    return corrected


def load_features_v18(bin_path: Path) -> list[dict]:
    data = bin_path.read_bytes()
    assert data[:4] == b"JVF8", f"Bad JVF8 magic: {data[:4]!r}"
    off = 4
    ver, n_ch, n_rec = struct.unpack_from("<HHI", data, off)
    off += 8
    schema_hash = data[off : off + 8]
    off += 8
    assert ver == 2 and n_ch == NUM_CHANNELS
    assert schema_hash == CHANNEL_SCHEMA_SHA256_PREFIX, "Feature schema hash mismatch"

    records = []
    for _ in range(n_rec):
        (name_len,) = struct.unpack_from("<H", data, off)
        off += 2
        name = data[off : off + name_len].decode("utf-8")
        off += name_len
        t_len, gt_jumps, is_ijrc, has_3d = struct.unpack_from("<IIIB", data, off)
        off += 13
        ts = np.frombuffer(data, dtype="<i8", count=t_len, offset=off).copy()
        off += t_len * 8
        feats = np.frombuffer(data, dtype="<f4", count=t_len * n_ch, offset=off).reshape(t_len, n_ch).copy()
        off += t_len * n_ch * 4
        records.append({
            "name": name,
            "ts": ts,
            "feats": feats,
            "gt_jumps": int(gt_jumps),
            "is_ijrc": int(is_ijrc),
            "has_3d": bool(has_3d),
        })
    return records


def build_count_calibrated_targets(rec: dict) -> np.ndarray:
    """Build [T, 19] soft targets calibrated to verified ground-truth jump/step count."""
    feats = rec["feats"]
    t_len = len(feats)
    gt = rec["gt_jumps"]
    is_ijrc = rec["is_ijrc"] == 1
    y = np.zeros((t_len, NUM_OUTPUTS), dtype=np.float32)
    if t_len < 5 or gt <= 0:
        return y

    hip = feats[:, 0]
    l_ank = feats[:, 2]
    r_ank = feats[:, 3]
    aud_mad = np.clip(feats[:, 17], 0.0, 4.0)
    opt_e = np.clip(feats[:, 18], 0.0, 4.0)

    if is_ijrc:
        # High-cadence alternating leg + audio whip + optical energy signal
        sig = 0.40 * np.abs(feats[:, 4]) + 0.30 * aud_mad * 0.35 + 0.30 * opt_e * 0.35
        min_dist = 3
    else:
        bilat_ank = 0.5 * (l_ank + r_ank)
        if str(rec.get("target_signal_mode", "legacy_bilateral")) == "freestyle_max_ank":
            max_ank = np.maximum(l_ank, r_ank)
            sig = 0.45 * hip + 0.35 * max_ank + 0.10 * bilat_ank + 0.10 * aud_mad * 0.25
            min_dist = 5
            prom = 0.005
        else:
            # Bilateral ankle lift (mean + min) prevents single-leg steps/shuffle or loud beats from stealing GT peaks
            min_ank = np.minimum(l_ank, r_ank)
            sig = 0.55 * hip + 0.20 * bilat_ank + 0.15 * min_ank + 0.10 * aud_mad * 0.25
            min_dist = 5
            prom = 0.02

    # SciPy applies height before distance, so excluded peaks cannot suppress nearby valid centers.
    forbidden = rec.get("forbidden_centers")
    min_height = np.where(forbidden, np.inf, -np.inf) if forbidden is not None else None
    peaks, _ = find_peaks(sig, height=min_height, distance=min_dist, prominence=(0.02 if is_ijrc else prom))
    if len(peaks) > gt:
        # Keep top-gt strongest peaks matching verified ground-truth count
        order = np.argsort(sig[peaks])[::-1][:gt]
        peaks = np.sort(peaks[order])

    # Mark Gaussian-smoothed peak targets (width +-1 frame) + active envelope
    for idx_p, p in enumerate(peaks):
        for dt, val in ((-1, 0.45), (0, 1.0), (1, 0.45)):
            k = p + dt
            if 0 <= k < t_len:
                y[k, 0] = max(y[k, 0], val)
                if is_ijrc:
                    is_right = (feats[p, 4] > 0.0) if abs(feats[p, 4]) > 0.08 else ((idx_p % 2) == 0)
                    ch_lr = 2 if is_right else 1
                    y[k, ch_lr] = max(y[k, ch_lr], val)
                else:
                    # Bilateral two-foot jumps engage both feet simultaneously (full 1.0 prevents p12 ceiling starvation on IJRC)
                    y[k, 1] = max(y[k, 1], val)
                    y[k, 2] = max(y[k, 2], val)
        # Active skipping window around each peak (+-15 frames ~ 0.5s)
        a0, a1 = max(0, p - 15), min(t_len, p + 16)
        y[a0:a1, 3] = 1.0

    # Weak kinematic primitive supervision gated strictly to active skipping frames (y[:, 3] > 0.5)
    # so idle/forbidden frames stay 0.0 and do not dilute event_peak_focal_loss gradients.
    active_mask = y[:, 3] > 0.5
    if active_mask.any():
        y[active_mask, 5] = 1.0
        y[active_mask, 9] = 1.0
        y[active_mask, 16] = 1.0
        cross_mask = active_mask & (feats[:, 11] < -0.10)
        y[cross_mask, 5] = 0.0
        y[cross_mask, 6] = 1.0
        hk_mask = active_mask & (np.maximum(feats[:, 5], feats[:, 6]) > 1.05)
        y[hk_mask, 9] = 0.0
        y[hk_mask, 11] = 1.0
    return y


class LiveCausalMsTcn(nn.Module):
    """Exact PyTorch mirror of `LiveCausalJvx8Core.kt` (causal depthwise k=3 + pointwise 1x1)."""

    def __init__(self, in_ch: int = NUM_CHANNELS, out_ch: int = NUM_OUTPUTS, hidden: int = 32, num_blocks: int = 5):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.hidden = hidden
        self.num_blocks = num_blocks
        self.stem = nn.Conv1d(in_ch, hidden, kernel_size=1)
        self.dws = nn.ModuleList([
            nn.Conv1d(hidden, hidden, kernel_size=3, dilation=(1 << b), groups=hidden)
            for b in range(num_blocks)
        ])
        self.pws = nn.ModuleList([
            nn.Conv1d(hidden, hidden, kernel_size=1)
            for _ in range(num_blocks)
        ])
        self.head = nn.Conv1d(hidden, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] -> [B, C, T]
        h = F.relu(self.stem(x.transpose(1, 2)))
        for b in range(self.num_blocks):
            dil = 1 << b
            pad = 2 * dil
            hp = F.pad(h, (pad, 0))
            t = F.relu(self.dws[b](hp))
            h = F.relu(h + self.pws[b](t))
        return self.head(h).transpose(1, 2)  # [B, T, out_ch]


class StudioBiGruTcn(nn.Module):
    """Video Studio Bidirectional BiGRU + Dilated MS-TCN exported directly to ONNX."""

    def __init__(self, norm_mean: np.ndarray, norm_std: np.ndarray, in_ch: int = NUM_CHANNELS, out_ch: int = NUM_OUTPUTS, hidden: int = 48):
        super().__init__()
        self.register_buffer("norm_mean", torch.tensor(norm_mean, dtype=torch.float32))
        self.register_buffer("norm_std", torch.tensor(np.maximum(norm_std, 1e-4), dtype=torch.float32))
        self.stem = nn.Linear(in_ch, hidden)
        self.bigru = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)
        self.conv4 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4)
        self.head = nn.Linear(hidden, out_ch)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [B, T, 20] raw FeatureFrame channels
        x = torch.clamp((features - self.norm_mean) / self.norm_std, -8.0, 8.0)
        h = F.relu(self.stem(x))
        gru_out, _ = self.bigru(h)
        c = (h + gru_out).transpose(1, 2)
        c = F.relu(c + self.conv1(c))
        c = F.relu(c + self.conv2(c))
        c = F.relu(c + self.conv4(c))
        return self.head(c.transpose(1, 2))  # [B, T, 19]


def export_jvx8(model: LiveCausalMsTcn, norm_mean: np.ndarray, norm_std: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"JVX8")
        f.write(struct.pack("<HHHHH", 2, model.in_ch, model.out_ch, model.num_blocks, model.hidden))
        f.write(CHANNEL_SCHEMA_SHA256_PREFIX)
        f.write(norm_mean.astype("<f4").tobytes())
        f.write(np.maximum(norm_std, 1e-4).astype("<f4").tobytes())
        f.write(model.stem.weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        f.write(model.stem.bias.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        for b in range(model.num_blocks):
            f.write(model.dws[b].weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        for b in range(model.num_blocks):
            f.write(model.dws[b].bias.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        for b in range(model.num_blocks):
            f.write(model.pws[b].weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        for b in range(model.num_blocks):
            f.write(model.pws[b].bias.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        f.write(model.head.weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        f.write(model.head.bias.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())


def evaluate_metrics(
    model: nn.Module,
    records: list[dict],
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    is_live: bool,
    thresh: float = 0.50,
) -> tuple[float, float, int, int, list[float]]:
    """Compute Volume Accuracy, Strict Per-Video Accuracy, and per-video relative error."""
    model.eval()
    total_gt = 0
    total_det = 0
    sum_abs_err = 0
    per_vid_rel_err: list[float] = []
    with torch.no_grad():
        for r in records:
            x_raw = r["feats"]
            gt = r["gt_jumps"]
            total_gt += gt
            if is_live:
                x_in = np.clip((x_raw - norm_mean) / np.maximum(norm_std, 1e-4), -8.0, 8.0)
            else:
                x_in = x_raw
            logits = model(torch.tensor(x_in, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -16.0, 16.0)))
            if r["is_ijrc"] == 1:
                score = np.maximum(probs[:, 1], probs[:, 2]) * (0.30 + 0.70 * probs[:, 3])
                dist = 3
            else:
                score = probs[:, 0] * (0.35 + 0.65 * probs[:, 3])
                dist = 5
            peaks, _ = find_peaks(score, height=thresh, distance=dist)
            det = len(peaks)
            total_det += det
            abs_err = abs(det - gt)
            sum_abs_err += abs_err
            per_vid_rel_err.append(float(np.clip(abs_err / max(gt, 5), 0.0, 1.5)))
    vol_acc = max(0.0, 100.0 * (1.0 - abs(total_det - total_gt) / max(total_gt, 1)))
    strict_acc = max(0.0, 100.0 * (1.0 - sum_abs_err / max(total_gt, 1)))
    return vol_acc, strict_acc, total_det, total_gt, per_vid_rel_err


def apply_biomechanical_augment(
    xb: torch.Tensor,
    yb: torch.Tensor,
    is_live: bool,
    tb: torch.Tensor | None = None,
    norm_mean: torch.Tensor | None = None,
    norm_std: torch.Tensor | None = None,
    p_foot_dropout: float = 0.15,
    p_hard_negative: float = 0.10,
    p_mlkit_mask: float = 0.0,
    p_audio_dropout: float = 0.25,
    p_audio_noise: float = 0.15,
    fw: torch.Tensor | None = None,
    hn_mask: torch.Tensor | None = None,
    return_stretched_mask: bool = False,
) -> tuple:
    """
    GPU/CPU-vectorized biomechanical augmentation simulating real smartphone conditions:
    1. Random 2:1 Frame-Drop Linear Interpolation (simulates Redmi Note 9 PoseStrideInterpolator)
    2. Random Time-Stretch (0.90x - 1.10x cadence perturbation)
    3. Random Audio Channel Dropout & Uncorrelated Music/Beat Noise (channels 16..17 for muted / loud-EDM resilience)
    4. Calibrated Gaussian landmark jitter
    5. [AI-01] Random Ankle/Foot Keypoint Dropout (loose pants / skirt occlusion resilience)
    6. [AI-01] Hard Negative-Class Synthesis (rope twirl, walking, bending down)
    """
    bsz, t_len, ch = xb.shape
    x_aug = xb.clone()
    y_aug = yb.clone()
    t_aug = tb.clone() if tb is not None else None
    fw_aug = fw.clone() if fw is not None else None
    hn_aug = hn_mask.clone() if hn_mask is not None else None

    use_norm = is_live and norm_mean is not None and norm_std is not None
    if use_norm:
        safe_mean = norm_mean.to(dtype=xb.dtype, device=xb.device)
        safe_std = torch.clamp(norm_std.to(dtype=xb.dtype, device=xb.device), min=1e-4)
        zero_active = torch.clamp((0.0 - safe_mean) / safe_std, -8.0, 8.0)
        low_conf_val = float(torch.clamp((0.20 - safe_mean[15]) / safe_std[15], -8.0, 8.0).item()) if ch > 15 else 0.20
    else:
        safe_mean = None
        safe_std = None
        zero_active = torch.zeros(ch, dtype=xb.dtype, device=xb.device)
        low_conf_val = 0.20

    # 1. Scale-aware Gaussian sensor jitter (prevents drowning low-lift 4cm raw jump amplitudes)
    if (not is_live) and (norm_std is not None):
        ch_scale = torch.clamp(norm_std.to(dtype=xb.dtype, device=xb.device), min=1e-4) * 0.03
        x_aug.add_(torch.randn_like(x_aug) * ch_scale)
    else:
        noise_std = 0.022 if is_live else 0.014
        x_aug.add_(torch.randn_like(x_aug) * noise_std)

    # 2. Random 2:1 strided linear interpolation on ~25% of batch items
    stride_mask = torch.rand(bsz, device=xb.device) < 0.25
    if stride_mask.any():
        even = x_aug[stride_mask, 0::2, :]  # [K, T/2, C]
        if even.shape[1] >= 2:
            mid = 0.5 * (even[:, :-1, :] + even[:, 1:, :])
            # Fill odd frames with linear midpoint of adjacent even frames
            x_aug[stride_mask, 1 : 2 * mid.shape[1] : 2, :] = mid

    # 3a. Random audio-modality dropout (channels 16, 17 zeroed for muted / no-mic resilience)
    aud_mask = (torch.rand(bsz, device=xb.device) < p_audio_dropout) if p_audio_dropout > 0.0 else torch.zeros(bsz, dtype=torch.bool, device=xb.device)
    if aud_mask.any() and ch >= 18:
        x_aug[aud_mask, :, 16] = zero_active[16]
        x_aug[aud_mask, :, 17] = zero_active[17]

    # 3b. Uncorrelated music/beat noise injection on channels 16, 17 (prevents over-reliance on rhythmic audio)
    aud_noise_mask = (~aud_mask) & (
        (torch.rand(bsz, device=xb.device) < p_audio_noise) if p_audio_noise > 0.0 else torch.zeros(bsz, dtype=torch.bool, device=xb.device)
    )
    if aud_noise_mask.any() and ch >= 18:
        t_grid_a = torch.arange(t_len, dtype=xb.dtype, device=xb.device) * (1.0 / 30.0)
        for b in aud_noise_mask.nonzero(as_tuple=False).flatten().tolist():
            bpm_hz = float(np.random.uniform(1.6, 3.2))  # ~96-192 BPM music beat
            phase = 2.0 * np.pi * bpm_hz * t_grid_a + float(np.random.uniform(0.0, 2.0 * np.pi))
            amp = float(np.random.uniform(0.25, 1.40))
            beat_rms = amp * torch.clamp(torch.sin(phase), min=0.0).pow(2) + torch.abs(torch.randn(t_len, dtype=xb.dtype, device=xb.device)) * 0.15
            beat_mad = beat_rms * float(np.random.uniform(0.6, 1.3))
            if use_norm:
                x_aug[b, :, 16] = torch.clamp((beat_rms - safe_mean[16]) / safe_std[16], -8.0, 8.0)
                x_aug[b, :, 17] = torch.clamp((beat_mad - safe_mean[17]) / safe_std[17], -8.0, 8.0)
            else:
                x_aug[b, :, 16] = beat_rms
                x_aug[b, :, 17] = beat_mad

    # 4. Random mild temporal stretch (0.90x - 1.10x) on ~20% of batch items
    stretch_mask = torch.rand(bsz, device=xb.device) < 0.20
    if stretch_mask.any():
        scale = float(np.random.uniform(0.90, 1.10))
        new_t = max(32, int(round(t_len * scale)))
        xs = x_aug[stretch_mask].transpose(1, 2)  # [K, C, T]
        ys = y_aug[stretch_mask].transpose(1, 2)
        xs_r = F.interpolate(xs, size=new_t, mode="linear", align_corners=False)
        # Nearest interpolation preserves exact 1.0 peak impulse heights without linear attenuation
        ys_r = F.interpolate(ys, size=new_t, mode="nearest")
        if new_t >= t_len:
            x_aug[stretch_mask] = xs_r[:, :, :t_len].transpose(1, 2)
            y_aug[stretch_mask] = ys_r[:, :, :t_len].transpose(1, 2)
        else:
            pad = t_len - new_t
            x_aug[stretch_mask] = F.pad(xs_r, (0, pad)).transpose(1, 2)
            y_aug[stretch_mask] = F.pad(ys_r, (0, pad)).transpose(1, 2)
        if t_aug is not None:
            ts = t_aug[stretch_mask].transpose(1, 2)
            ts_r = F.interpolate(ts, size=new_t, mode="linear", align_corners=False)
            if new_t >= t_len:
                t_aug[stretch_mask] = ts_r[:, :, :t_len].transpose(1, 2)
            else:
                t_aug[stretch_mask] = F.pad(ts_r, (0, t_len - new_t)).transpose(1, 2)
        if fw_aug is not None:
            fws = fw_aug[stretch_mask].transpose(1, 2)
            fws_r = F.interpolate(fws, size=new_t, mode="nearest")
            if new_t >= t_len:
                fw_aug[stretch_mask] = fws_r[:, :, :t_len].transpose(1, 2)
            else:
                fw_aug[stretch_mask] = F.pad(fws_r, (0, t_len - new_t), value=0.0).transpose(1, 2)
        if hn_aug is not None:
            hns = hn_aug[stretch_mask].transpose(1, 2)
            hns_r = F.interpolate(hns, size=new_t, mode="nearest")
            if new_t >= t_len:
                hn_aug[stretch_mask] = hns_r[:, :, :t_len].transpose(1, 2)
            else:
                hn_aug[stretch_mask] = F.pad(hns_r, (0, t_len - new_t), value=0.0).transpose(1, 2)

    # 5. [AI-01] Hard Negative-Class Synthesis (standing rope twirl / arm swing, walking, bending down)
    neg_mask = (torch.rand(bsz, device=xb.device) < p_hard_negative) if p_hard_negative > 0.0 else torch.zeros(bsz, dtype=torch.bool, device=xb.device)
    if neg_mask.any() and ch >= 20:
        if fw_aug is not None:
            fw_aug[neg_mask] = 1.0
        if hn_aug is not None:
            hn_aug[neg_mask] = 1.0
        t_grid = torch.arange(t_len, dtype=xb.dtype, device=xb.device) * (1.0 / 30.0)
        for b in neg_mask.nonzero(as_tuple=False).flatten().tolist():
            raw_ep = torch.zeros((t_len, ch), dtype=xb.dtype, device=xb.device)
            raw_ep[:, 13] = 0.70  # cameraYawRatio
            raw_ep[:, 14] = 0.28  # torsoScaleRatio
            raw_ep[:, 15] = 0.88  # meanDistalConf
            archetype = int(torch.randint(0, 3, (1,)).item())
            if archetype == 0:
                # Standing rope twirl / arm swing without vertical jump
                freq = float(np.random.uniform(1.8, 4.0))
                phase = 2.0 * np.pi * freq * t_grid + float(np.random.uniform(0.0, 2.0 * np.pi))
                raw_ep[:, 10] = 0.85 + 0.45 * torch.sin(phase)
                raw_ep[:, 11] = 0.65 * torch.cos(phase)
                raw_ep[:, 12] = 0.35 * torch.sin(phase)
                raw_ep[:, 16] = 0.30 * torch.clamp(torch.sin(phase), min=0.0)
                raw_ep[:, 17] = 0.80 * raw_ep[:, 16]
                # ch19: ankleStanceWidthNorm [0..6] (steady narrow standing stance)
                raw_ep[:, 19] = 0.32 + 0.03 * torch.sin(0.5 * phase)
                raw_ep[:, 0] = 0.008 * torch.sin(phase)
                raw_ep[:, 2] = 0.006 * torch.sin(phase)
                raw_ep[:, 3] = 0.006 * torch.sin(phase)
                if ch >= 22:
                    raw_ep[:, 20] = 0.15 + 0.25 * torch.sin(phase)      # wristMidYRelHip [-2.5, 3.0]
                    raw_ep[:, 21] = 0.20 * torch.cos(phase)             # wristDiffYNorm [-3.0, 3.0]
                if ch >= 24:
                    raw_ep[:, 22] = 0.18 + 0.06 * torch.abs(torch.sin(phase))  # comVertKeRatio [0, 1]
                    raw_ep[:, 23] = 0.55 + 0.08 * torch.sin(phase)      # elbowRelShoulderY [-2.0, 2.5]
            elif archetype == 1:
                # Walking / stepping in place (alternating knees/ankles, planted hips, no whip)
                freq = float(np.random.uniform(0.8, 1.8))
                phase = 2.0 * np.pi * freq * t_grid + float(np.random.uniform(0.0, 2.0 * np.pi))
                l_step = torch.clamp(torch.sin(phase), min=0.0) * 0.14
                r_step = torch.clamp(-torch.sin(phase), min=0.0) * 0.14
                raw_ep[:, 2] = l_step
                raw_ep[:, 3] = r_step
                raw_ep[:, 4] = r_step - l_step
                raw_ep[:, 5] = 0.15 + 0.55 * torch.clamp(torch.sin(phase), min=0.0)
                raw_ep[:, 6] = 0.15 + 0.55 * torch.clamp(-torch.sin(phase), min=0.0)
                raw_ep[:, 7] = 0.50 * (r_step - l_step)
                raw_ep[:, 0] = 0.018 * torch.sin(2.0 * phase)
                raw_ep[:, 18] = 0.40 * torch.abs(torch.cos(phase))
                # ch19: ankleStanceWidthNorm [0..6] (oscillating walking stride width)
                raw_ep[:, 19] = 0.25 + 0.55 * torch.abs(torch.sin(phase))
                if ch >= 22:
                    raw_ep[:, 20] = -0.10 + 0.18 * torch.sin(phase)     # wristMidYRelHip [-2.5, 3.0]
                    raw_ep[:, 21] = 0.32 * torch.sin(phase)             # wristDiffYNorm [-3.0, 3.0]
                if ch >= 24:
                    raw_ep[:, 22] = 0.15 + 0.10 * torch.abs(torch.sin(2.0 * phase))  # comVertKeRatio [0, 1]
                    raw_ep[:, 23] = 0.62 + 0.06 * torch.cos(phase)      # elbowRelShoulderY [-2.0, 2.5]
            else:
                # Bending down / picking up phone or rope
                env = 0.5 * (1.0 - torch.cos(2.0 * np.pi * torch.linspace(0.0, 1.0, t_len, dtype=xb.dtype, device=xb.device)))
                raw_ep[:, 0] = -0.75 * env
                raw_ep[:, 1] = -1.10 * env
                raw_ep[:, 5] = 0.15 + 1.15 * env
                raw_ep[:, 6] = 0.15 + 1.15 * env
                raw_ep[:, 10] = 0.55
                raw_ep[:, 12] = 0.40 * env
                # ch19: ankleStanceWidthNorm [0..6] (stable shoulder-width stance)
                raw_ep[:, 19] = 0.50 + 0.04 * env
                if ch >= 22:
                    raw_ep[:, 20] = -0.15 - 0.85 * env                  # wristMidYRelHip [-2.5, 3.0]
                    raw_ep[:, 21] = 0.25 * env                          # wristDiffYNorm [-3.0, 3.0]
                if ch >= 24:
                    raw_ep[:, 22] = 0.20 + 0.55 * env                   # comVertKeRatio [0, 1]
                    raw_ep[:, 23] = 0.60 + 0.25 * env                   # elbowRelShoulderY [-2.0, 2.5]

            raw_ep.add_(torch.randn_like(raw_ep) * 0.006)
            raw_ep[:, 19].clamp_(0.0, 6.0)
            if ch >= 22:
                raw_ep[:, 20].clamp_(-2.5, 3.0)
                raw_ep[:, 21].clamp_(-3.0, 3.0)
            if ch >= 24:
                raw_ep[:, 22].clamp_(0.0, 1.0)
                raw_ep[:, 23].clamp_(-2.0, 2.5)
            if use_norm:
                x_aug[b] = torch.clamp((raw_ep - safe_mean) / safe_std, -8.0, 8.0)
            else:
                x_aug[b] = raw_ep
            y_aug[b, :, :] = 0.0
            if t_aug is not None:
                t_aug[b, :, :] = 0.0

    # 6. [AI-01] Random Ankle/Foot Keypoint Dropout (only on non-negative samples; preserves jump targets)
    drop_mask = (~neg_mask) & (
        (torch.rand(bsz, device=xb.device) < p_foot_dropout) if p_foot_dropout > 0.0 else torch.zeros(bsz, dtype=torch.bool, device=xb.device)
    )
    if drop_mask.any() and ch >= 16 and t_len > 0:
        for b in drop_mask.nonzero(as_tuple=False).flatten().tolist():
            span = max(1, int(round(float(np.random.uniform(0.40, 1.0)) * t_len)))
            s0 = int(torch.randint(0, max(1, t_len - span + 1), (1,)).item())
            s1 = min(t_len, s0 + span)
            mode = int(torch.randint(0, 3, (1,)).item())
            if mode == 0:
                cols = (2, 4, 8)
            elif mode == 1:
                cols = (3, 4, 9)
            else:
                cols = (2, 3, 4, 8, 9)
            for c_idx in cols:
                x_aug[b, s0:s1, c_idx] = zero_active[c_idx]
            x_aug[b, s0:s1, 15] = low_conf_val

    # 7. [AI-05] ML Kit Pose Fast domain masking (ch[12] wristDiffZNorm = 0 + mild distal leg jitter)
    mlkit_mask = (~neg_mask) & (
        (torch.rand(bsz, device=xb.device) < p_mlkit_mask) if p_mlkit_mask > 0.0 else torch.zeros(bsz, dtype=torch.bool, device=xb.device)
    )
    if mlkit_mask.any() and ch > 12:
        x_aug[mlkit_mask, :, 12] = zero_active[12]
        x_aug[mlkit_mask, :, 2:10] += torch.randn_like(x_aug[mlkit_mask, :, 2:10]) * 0.012

    if fw_aug is not None and hn_aug is not None:
        out_tuple = (x_aug, y_aug, t_aug, fw_aug, hn_aug)
    elif fw_aug is not None:
        out_tuple = (x_aug, y_aug, t_aug, fw_aug)
    elif hn_aug is not None:
        out_tuple = (x_aug, y_aug, t_aug, hn_aug)
    else:
        out_tuple = (x_aug, y_aug, t_aug)
    if return_stretched_mask:
        return (*out_tuple, stretch_mask.to(dtype=torch.bool))
    return out_tuple


def train_models(
    records: list[dict],
    epochs: int,
    out_dir: Path,
    golden_path: Path,
    ckpt_dir: Path | None = None,
    seed: int = 42,
    lr_scale: float = 1.0,
    target: str = "both",
    batch_size: int = 64,
    ema_decay: float = 0.992,
    augment: bool = True,
    teacher_studio_pt: Path | None = None,
    hard_example_mining: bool = True,
    focal_gamma: float = 0.0,
    count_loss_weight: float = 0.0,
    hem_boost: float = 1.5,
    weight_noise: float = 0.0,
    kd_weight: float = 0.28,
    use_sam: bool = False,
    sam_rho: float = 0.04,
    teacher_probs_cache: Path | None = None,
    use_compile: bool = False,
    mixed_backbone: bool = False,
    optuna_trial=None,
    use_mined_peaks: bool = True,
) -> dict:
    records = apply_reviewed_zero_jump_overrides(records)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = True
    use_hw_bf16 = bool(
        hasattr(torch.cpu, "_is_avx512_bf16_supported") and torch.cpu._is_avx512_bf16_supported()
    )

    all_feats = np.concatenate([r["feats"] for r in records], axis=0)
    norm_mean = all_feats.mean(axis=0).astype(np.float32)
    norm_std = np.maximum(all_feats.std(axis=0), 1e-3).astype(np.float32)
    norm_mean_t = torch.tensor(norm_mean, dtype=torch.float32)
    norm_std_t = torch.tensor(norm_std, dtype=torch.float32)

    from ai08_calibration import (
        build_negative_frame_weights,
        build_reviewed_negative_mask,
        compute_mined_negative_window_boost,
        load_mined_negative_peaks_map,
        load_negative_intervals_map,
        mask_negative_interval_targets,
    )
    dataset_dir = Path(__file__).resolve().parents[1] / "dataset"
    neg_intervals_map = load_negative_intervals_map(dataset_dir / "intervals.csv")
    mined_neg_peaks_map = (load_mined_negative_peaks_map(dataset_dir / "mined_negatives_ai08.json")
                           if use_mined_peaks else {})

    dataset = []
    for r in records:
        x_raw = r["feats"]
        x_norm = np.clip((x_raw - norm_mean) / norm_std, -8.0, 8.0)
        y = build_count_calibrated_targets(r)
        if neg_intervals_map:
            y = mask_negative_interval_targets(r["name"], r["ts"], y, neg_intervals_map)
        fw = build_negative_frame_weights(
            r["name"], r["ts"], neg_intervals_map, mined_neg_peaks_map
        )
        kd_ev_allow = 1.0 - build_reviewed_negative_mask(
            r["name"], r["ts"], neg_intervals_map
        )
        fw_pair = np.stack([fw, kd_ev_allow], axis=-1).astype(np.float32)
        dataset.append((
            torch.tensor(x_raw, dtype=torch.float32),
            torch.tensor(x_norm, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(fw_pair, dtype=torch.float32),
        ))

    pos_w = torch.ones(NUM_OUTPUTS)
    pos_w[0] = 3.0  # Jump peak positive weight
    pos_w[1] = 2.5  # Left step
    pos_w[2] = 2.5  # Right step

    # Pre-cache overlapping sliding windows into contiguous RAM tensors (stride=96 for denser boundary coverage)
    win_len = 192
    stride = 96
    win_raw, win_norm, win_y, win_fw, win_vid_idx, win_mined_boost = [], [], [], [], [], []
    for vid_idx, (x_raw, x_n, y, fw) in enumerate(dataset):
        t_len = x_raw.shape[0]
        rec_name = records[vid_idx]["name"]
        rec_ts = records[vid_idx]["ts"]
        for s in range(0, max(1, t_len - win_len + 1), stride):
            e = min(t_len, s + win_len)
            pad = win_len - (e - s)
            if pad > 0:
                xr = F.pad(x_raw[s:e], (0, 0, 0, pad))
                xn = F.pad(x_n[s:e], (0, 0, 0, pad))
                yt = F.pad(y[s:e], (0, 0, 0, pad))
                fwt = F.pad(fw[s:e], (0, 0, 0, pad), value=1.0)
            else:
                xr, xn, yt, fwt = x_raw[s:e], x_n[s:e], y[s:e], fw[s:e]
            win_raw.append(xr)
            win_norm.append(xn)
            win_y.append(yt)
            win_fw.append(fwt)
            win_vid_idx.append(vid_idx)
            win_mined_boost.append(
                compute_mined_negative_window_boost(
                    rec_name, rec_ts, s, e, mined_neg_peaks_map, boost_factor=1.25
                )
            )

    X_raw_all = torch.stack(win_raw, dim=0).contiguous()
    X_norm_all = torch.stack(win_norm, dim=0).contiguous()
    Y_all = torch.stack(win_y, dim=0).contiguous()
    W_frame_all = torch.stack(win_fw, dim=0).contiguous()  # [N_win, T, 2]: (frame_weight, kd_ev_allow)
    win_vid_idx_arr = np.array(win_vid_idx, dtype=np.int64)
    win_mined_boost_arr = np.array(win_mined_boost, dtype=np.float32)
    n_win = X_raw_all.shape[0]
    n_boosted = int(np.sum(win_mined_boost_arr > 1.0))
    n_neg_frames = int((W_frame_all[:, :, 1] < 0.5).sum().item())
    print(
        f"Prepared {n_win} RAM-cached windows (len={win_len}, stride={stride}, batch={batch_size}, target={target}, "
        f"seed={seed}, lr_scale={lr_scale:.3f}, ema={ema_decay}, aug={augment}, focal={focal_gamma}, "
        f"cnt_w={count_loss_weight}, hem={hem_boost}, w_noise={weight_noise}, kd={kd_weight}, "
        f"ai08_mined_boosted={n_boosted}, ai08_neg_weighted_frames={n_neg_frames})",
        flush=True,
    )

    def make_hard_weights(per_vid_rel_err: list[float]) -> torch.Tensor:
        w = np.array(
            [(1.0 + hem_boost * per_vid_rel_err[v]) * win_mined_boost_arr[i] for i, v in enumerate(win_vid_idx_arr)],
            dtype=np.float32,
        )
        w = w / max(float(w.mean()), 1e-4)
        return torch.tensor(w, dtype=torch.float32)

    def inject_weight_noise(model: nn.Module, noise_scale: float) -> None:
        if noise_scale <= 0.0:
            return
        with torch.no_grad():
            for p in model.parameters():
                if p.is_floating_point() and p.numel() > 1:
                    std = float(p.std().item())
                    if std > 1e-6:
                        p.add_(torch.randn_like(p) * (std * noise_scale))

    def run_ema_training(
        model: nn.Module,
        X_all: torch.Tensor,
        base_lr: float,
        is_live: bool,
        win_weights: torch.Tensor | None,
        teacher_probs: torch.Tensor | None,
        tag: str,
    ) -> float:
        inject_weight_noise(model, weight_noise)
        train_fn = model
        if use_compile and hasattr(torch, "compile"):
            try:
                train_fn = torch.compile(model)
            except Exception as exc:
                print(f"[{tag}] torch.compile unavailable ({exc}); using eager CPU", flush=True)
                train_fn = model

        opt = torch.optim.AdamW(model.parameters(), lr=base_lr * lr_scale, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=base_lr * lr_scale * 0.03)
        ema_state: dict[str, torch.Tensor] | None = None
        swa_start = max(1, epochs // 2)
        last_loss = 0.0

        def compute_batch_loss(
            xb: torch.Tensor,
            yb: torch.Tensor,
            tb: torch.Tensor | None,
            fw_b: torch.Tensor,
            idx: torch.Tensor,
        ):
            logits = train_fn(xb)
            bce_elem = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w, reduction="none")
            if focal_gamma > 0.0:
                probs_f = torch.sigmoid(logits)
                pt = yb * probs_f + (1.0 - yb) * (1.0 - probs_f)
                bce_elem = bce_elem * torch.pow(torch.clamp(1.0 - pt, min=1e-4), focal_gamma)
            fw_w = fw_b[:, :, 0:1]
            kd_ev_allow = fw_b[:, :, 1:2] if fw_b.shape[-1] > 1 else (fw_w <= 1.0).to(fw_w.dtype)
            valid_mask = (fw_w > 0.0).to(bce_elem.dtype)
            bce_elem = torch.cat([bce_elem[:, :, :4] * fw_w, bce_elem[:, :, 4:] * valid_mask], dim=-1)
            if win_weights is not None:
                wb = win_weights[idx].view(-1, 1, 1)
                hard_loss = (bce_elem * wb).mean()
            else:
                hard_loss = bce_elem.mean()

            if count_loss_weight > 0.0:
                probs_ev = torch.sigmoid(logits[:, :, :3]) * valid_mask
                yb_ev = yb[:, :, :3] * valid_mask
                inter = (probs_ev * yb_ev).sum(dim=1)
                denom = probs_ev.sum(dim=1) + yb_ev.sum(dim=1) + 1e-4
                dice_loss = (1.0 - (2.0 * inter + 1e-4) / denom).mean()
                hard_loss = hard_loss + count_loss_weight * dice_loss

            if tb is not None and kd_weight > 0.0:
                kd_elem = F.binary_cross_entropy_with_logits(logits[:, :, :5], tb[:, :, :5], reduction="none")
                # Suppress teacher supervision on event channels [0:4] at reviewed negative or padded frames
                kd_ev_mask = ((fw_w > 0.0) & (kd_ev_allow > 0.5)).to(kd_elem.dtype)
                kd_mask = torch.cat([kd_ev_mask.expand(-1, -1, 4), valid_mask], dim=-1)
                kd_loss = (kd_elem * kd_mask).sum() / torch.clamp(kd_mask.sum(), min=1.0)
                loss = (1.0 - kd_weight) * hard_loss + kd_weight * kd_loss
            else:
                loss = hard_loss
            comparable_bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
            return loss, comparable_bce

        model.train()
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n_win)
            tot_loss = 0.0
            steps = 0
            for i in range(0, n_win, batch_size):
                idx = perm[i : i + batch_size]
                xb = X_all[idx]
                yb = Y_all[idx]
                tb = teacher_probs[idx] if teacher_probs is not None else None
                fw_b = W_frame_all[idx]
                if augment:
                    xb, yb, tb, fw_b = apply_biomechanical_augment(
                        xb,
                        yb,
                        is_live=is_live,
                        tb=tb,
                        norm_mean=norm_mean_t if is_live else None,
                        norm_std=norm_std_t if is_live else None,
                        p_mlkit_mask=0.50 if mixed_backbone else 0.0,
                        fw=fw_b,
                    )
                else:
                    xb = xb + torch.randn_like(xb) * (0.006 if is_live else 0.004)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_hw_bf16):
                    loss, comparable_bce = compute_batch_loss(xb, yb, tb, fw_b, idx)
                loss.backward()

                if use_sam and sam_rho > 0.0:
                    # Sharpness-Aware Minimization (SAM) step 1: ascend to worst-case neighbor
                    with torch.no_grad():
                        grad_norm = torch.norm(
                            torch.stack([p.grad.norm(p=2) for p in model.parameters() if p.grad is not None]),
                            p=2,
                        )
                        scale = sam_rho / (grad_norm + 1e-12)
                        e_ws = []
                        for p in model.parameters():
                            if p.grad is None:
                                e_ws.append(None)
                            else:
                                e_w = p.grad * scale
                                p.add_(e_w)
                                e_ws.append(e_w)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_hw_bf16):
                        loss2, _ = compute_batch_loss(xb, yb, tb, fw_b, idx)
                    loss2.backward()
                    with torch.no_grad():
                        for p, e_w in zip(model.parameters(), e_ws):
                            if e_w is not None:
                                p.sub_(e_w)

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                tot_loss += float(comparable_bce.item())
                steps += 1

                # Update EMA / SWA weights over second half of epochs
                if ema_decay > 0.0 and ep >= swa_start:
                    with torch.no_grad():
                        if ema_state is None:
                            ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        else:
                            for k, v in model.state_dict().items():
                                if v.is_floating_point():
                                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                                else:
                                    ema_state[k].copy_(v.detach())

            sched.step()
            last_loss = tot_loss / max(steps, 1)
            if ep == 1 or ep == epochs or ep % 10 == 0:
                print(f"[{tag}] Epoch {ep}/{epochs} loss={last_loss:.4f}", flush=True)

            # Optuna ASHA/Median mid-epoch pruning checkpoint (saves 2x-3x CPU on weak trials)
            if optuna_trial is not None and ep in (18, 36, 54) and ep < epochs:
                thresh = 0.48 if is_live else 0.54
                iv, istr, _, _, _ = evaluate_metrics(model, records, norm_mean, norm_std, is_live, thresh)
                inter_sc = 0.55 * istr + 0.45 * iv - 8.0 * last_loss
                optuna_trial.report(inter_sc, step=ep)
                if optuna_trial.should_prune():
                    import optuna
                    raise optuna.TrialPruned()
                model.train()

        # Compare final raw weights vs EMA/SWA weights and keep the strictly smarter one
        if ema_state is not None:
            thresh = 0.48 if is_live else 0.54
            raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            raw_vol, raw_strict, _, _, _ = evaluate_metrics(model, records, norm_mean, norm_std, is_live, thresh)
            raw_sc = 0.55 * raw_strict + 0.45 * raw_vol

            model.load_state_dict(ema_state)
            ema_vol, ema_strict, _, _, _ = evaluate_metrics(model, records, norm_mean, norm_std, is_live, thresh)
            ema_sc = 0.55 * ema_strict + 0.45 * ema_vol

            if ema_sc >= raw_sc:
                print(f"[{tag}] EMA/SWA selected ({ema_sc:.2f} >= raw {raw_sc:.2f})", flush=True)
            else:
                model.load_state_dict(raw_state)
                print(f"[{tag}] Raw weights kept ({raw_sc:.2f} > EMA {ema_sc:.2f})", flush=True)

        return last_loss

    train_live = target in ("both", "live")
    train_studio = target in ("both", "studio")

    # Initialize both models (loading checkpoints if available)
    live_model = LiveCausalMsTcn(NUM_CHANNELS, NUM_OUTPUTS, hidden=32, num_blocks=5)
    live_ckpt = (ckpt_dir / "live_jvx8.pt") if ckpt_dir else None
    if live_ckpt and live_ckpt.exists():
        live_model.load_state_dict(torch.load(live_ckpt, map_location="cpu", weights_only=True))
        print(f"[Live JVX8] Resumed checkpoint from {live_ckpt}", flush=True)

    studio_model = StudioBiGruTcn(norm_mean, norm_std, NUM_CHANNELS, NUM_OUTPUTS, hidden=48)
    studio_ckpt = (ckpt_dir / "studio_onnx.pt") if ckpt_dir else None
    if studio_ckpt and studio_ckpt.exists():
        studio_model.load_state_dict(torch.load(studio_ckpt, map_location="cpu", weights_only=True))
        print(f"[Studio ONNX] Resumed checkpoint from {studio_ckpt}", flush=True)

    last_studio_loss = 0.0
    if train_studio:
        studio_weights = None
        if hard_example_mining and studio_ckpt and studio_ckpt.exists():
            _, _, _, _, s_errs = evaluate_metrics(studio_model, records, norm_mean, norm_std, is_live=False, thresh=0.54)
            studio_weights = make_hard_weights(s_errs)
        last_studio_loss = run_ema_training(
            studio_model, X_raw_all, base_lr=3e-3, is_live=False, win_weights=studio_weights, teacher_probs=None, tag="Studio ONNX"
        )

    last_live_loss = 0.0
    if train_live:
        # Optional Knowledge Distillation: Studio Bidirectional -> Live Causal
        teacher_probs = None
        if teacher_probs_cache and teacher_probs_cache.exists():
            cached = torch.load(teacher_probs_cache, map_location="cpu", weights_only=True)
            if isinstance(cached, torch.Tensor) and cached.shape[0] == n_win:
                teacher_probs = cached.contiguous()
                print(f"[Live JVX8] Loaded precomputed Studio teacher probs from {teacher_probs_cache} ({tuple(teacher_probs.shape)})", flush=True)
        if teacher_probs is None:
            teacher_path = teacher_studio_pt if (teacher_studio_pt and teacher_studio_pt.exists()) else None
            if teacher_path is not None or train_studio:
                t_model = StudioBiGruTcn(norm_mean, norm_std, NUM_CHANNELS, NUM_OUTPUTS, hidden=48)
                if teacher_path is not None:
                    t_model.load_state_dict(torch.load(teacher_path, map_location="cpu", weights_only=True))
                    print(f"[Live JVX8] Knowledge Distillation active from Studio teacher: {teacher_path}", flush=True)
                else:
                    t_model.load_state_dict(studio_model.state_dict())
                    print("[Live JVX8] Knowledge Distillation active from freshly trained Studio teacher", flush=True)
                t_model.eval()
                with torch.no_grad():
                    t_chunks = []
                    for i in range(0, n_win, 128):
                        t_logits = t_model(X_raw_all[i : i + 128])
                        t_chunks.append(torch.sigmoid(t_logits[:, :, :5]))
                    teacher_probs = torch.cat(t_chunks, dim=0).contiguous()
                if teacher_probs_cache:
                    teacher_probs_cache.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(teacher_probs, teacher_probs_cache)

        teacher_probs = mask_reviewed_zero_jump_teacher_probs(teacher_probs, win_vid_idx_arr, records)
        live_weights = None
        if hard_example_mining and live_ckpt and live_ckpt.exists():
            _, _, _, _, l_errs = evaluate_metrics(live_model, records, norm_mean, norm_std, is_live=True, thresh=0.48)
            live_weights = make_hard_weights(l_errs)

        last_live_loss = run_ema_training(
            live_model, X_norm_all, base_lr=4e-3, is_live=True, win_weights=live_weights, teacher_probs=teacher_probs, tag="Live JVX8"
        )

    # Save checkpoints
    if ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if train_live:
            torch.save(live_model.state_dict(), ckpt_dir / "live_jvx8.pt")
        if train_studio:
            torch.save(studio_model.state_dict(), ckpt_dir / "studio_onnx.pt")

    # Evaluate Strict Per-Video Accuracy + Volume Accuracy (MediaPipe primary + optional ML Kit split)
    mp_records = [r for r in records if not r["name"].endswith("#mlkit")]
    if not mp_records:
        mp_records = records
    mlkit_records = [r for r in records if r["name"].endswith("#mlkit")]
    if mixed_backbone and not mlkit_records:
        mlkit_records = [
            {
                **r,
                "name": f"{r['name']}#mlkit",
                "has_3d": False,
                "feats": np.where(np.arange(NUM_CHANNELS) == 12, 0.0, r["feats"]).astype(np.float32),
            }
            for r in mp_records
        ]

    live_vol, live_strict, live_det, total_gt, _ = evaluate_metrics(live_model, mp_records, norm_mean, norm_std, is_live=True, thresh=0.48)
    studio_vol, studio_strict, studio_det, _, _ = evaluate_metrics(studio_model, mp_records, norm_mean, norm_std, is_live=False, thresh=0.54)

    live_score = 0.55 * live_strict + 0.45 * live_vol - 8.0 * last_live_loss
    studio_score = 0.55 * studio_strict + 0.45 * studio_vol - 8.0 * last_studio_loss
    combined_score = 0.5 * (live_score + studio_score)
    print(
        f"EVAL SCORE: Live(Strict={live_strict:.2f}%, Vol={live_vol:.2f}%, {live_det}/{total_gt}, loss={last_live_loss:.4f}, score={live_score:.3f}) | "
        f"Studio(Strict={studio_strict:.2f}%, Vol={studio_vol:.2f}%, {studio_det}/{total_gt}, loss={last_studio_loss:.4f}, score={studio_score:.3f}) | "
        f"Combined={combined_score:.3f}",
        flush=True,
    )

    mlkit_metrics: dict = {}
    if mlkit_records:
        ml_live_vol, ml_live_strict, ml_live_det, ml_gt, _ = evaluate_metrics(
            live_model, mlkit_records, norm_mean, norm_std, is_live=True, thresh=0.48
        )
        ml_st_vol, ml_st_strict, ml_st_det, _, _ = evaluate_metrics(
            studio_model, mlkit_records, norm_mean, norm_std, is_live=False, thresh=0.54
        )
        print(
            f"MLKIT DOMAIN EVAL: Live(Strict={ml_live_strict:.2f}%, Vol={ml_live_vol:.2f}%, {ml_live_det}/{ml_gt}) | "
            f"Studio(Strict={ml_st_strict:.2f}%, Vol={ml_st_vol:.2f}%, {ml_st_det}/{ml_gt})",
            flush=True,
        )
        mlkit_metrics = {
            "mlkit_live_vol_acc": round(ml_live_vol, 4),
            "mlkit_live_strict_acc": round(ml_live_strict, 4),
            "mlkit_studio_vol_acc": round(ml_st_vol, 4),
            "mlkit_studio_strict_acc": round(ml_st_strict, 4),
        }

    live_model.eval()
    studio_model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export `live_causal_v18.jvxmodel`
    if train_live or not (out_dir / "live_causal_v18.jvxmodel").exists():
        jvx8_path = out_dir / "live_causal_v18.jvxmodel"
        export_jvx8(live_model, norm_mean, norm_std, jvx8_path)
        print(f"Exported {jvx8_path} ({jvx8_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # Export `studio_temporal_v18.onnx`
    onnx_path = out_dir / "studio_temporal_v18.onnx"
    if train_studio or not onnx_path.exists():
        dummy = torch.randn(1, 64, NUM_CHANNELS, dtype=torch.float32)
        import inspect
        _onnx_kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(
            studio_model,
            dummy,
            str(onnx_path),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {1: "seq_len"}, "logits": {1: "seq_len"}},
            opset_version=14,
            **_onnx_kw,
        )
        print(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # Export `golden_vectors_v18.json` & verify ONNX Runtime parity
    import onnxruntime as ort

    sample_raw = dataset[0][0][:48].unsqueeze(0)
    sample_norm = dataset[0][1][:48].unsqueeze(0)
    with torch.no_grad():
        live_logits = live_model(sample_norm).squeeze(0).numpy()
        studio_logits = studio_model(sample_raw).squeeze(0).numpy()

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = ort_sess.run(["logits"], {"features": sample_raw.numpy()})[0][0]
    if train_studio:
        max_diff = float(np.max(np.abs(ort_out - studio_logits)))
        print(f"Python PyTorch vs ONNX Runtime max abs diff: {max_diff:.2e}", flush=True)
        assert max_diff <= 1e-4, f"ONNX parity failed: {max_diff}"

    golden = {
        "schema_sha256_prefix": CHANNEL_SCHEMA_SHA256_PREFIX.hex(),
        "in_channels": NUM_CHANNELS,
        "out_heads": NUM_OUTPUTS,
        "raw_features": sample_raw.squeeze(0).numpy().tolist(),
        "live_jvx8_probs": (1.0 / (1.0 + np.exp(-np.clip(live_logits, -16, 16)))).tolist(),
        "studio_onnx_probs": (1.0 / (1.0 + np.exp(-np.clip(ort_out, -16, 16)))).tolist(),
    }
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.write_text(json.dumps(golden), encoding="utf-8")

    # Write machine-readable metrics summary for independent Live & Studio ratchets
    metrics = {
        "target": target,
        "mixed_backbone": bool(mixed_backbone),
        "live_vol_acc": round(live_vol, 4),
        "live_strict_acc": round(live_strict, 4),
        "live_det": live_det,
        "live_loss": round(last_live_loss, 5),
        "live_score": round(live_score, 4),
        "studio_vol_acc": round(studio_vol, 4),
        "studio_strict_acc": round(studio_strict, 4),
        "studio_det": studio_det,
        "studio_loss": round(last_studio_loss, 5),
        "studio_score": round(studio_score, 4),
        "total_gt": total_gt,
        "combined_score": round(combined_score, 4),
        **mlkit_metrics,
    }
    if ckpt_dir:
        (ckpt_dir / "last_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/Fine-Tune AI Engine v18 Live JVX8 & Studio ONNX models")
    parser.add_argument("--features-bin", default="training/dataset/features_v18.jvxbin")
    parser.add_argument("--extra-features-bin", default="", help="Optional extra .jvxbin (e.g., ML Kit domain) to merge")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out-models-dir", default="app/src/main/assets/models")
    parser.add_argument("--golden-out", default="app/src/test/resources/golden_vectors_v18.json")
    parser.add_argument("--ckpt-dir", default="", help="Optional directory to resume/save continuous checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--target", choices=["both", "live", "studio"], default="both")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--teacher-studio-pt", default="", help="Path to frozen best Studio .pt for Live Knowledge Distillation")
    parser.add_argument("--teacher-probs-cache", default="", help="Path to precomputed Studio teacher probs .pt tensor")
    parser.add_argument("--no-hard-mining", action="store_true")
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--count-loss-weight", type=float, default=0.0)
    parser.add_argument("--hem-boost", type=float, default=1.5)
    parser.add_argument("--weight-noise", type=float, default=0.0)
    parser.add_argument("--kd-weight", type=float, default=0.28)
    parser.add_argument("--use-sam", action="store_true", help="Enable Sharpness-Aware Minimization (SAM)")
    parser.add_argument("--sam-rho", type=float, default=0.04)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile CPU kernel fusion")
    parser.add_argument("--mixed-backbone", action="store_true", help="Enable ML Kit + MediaPipe mixed-backbone invariance")
    args = parser.parse_args()

    records = load_features_v18(Path(args.features_bin))
    if args.extra_features_bin and Path(args.extra_features_bin).exists():
        extra = load_features_v18(Path(args.extra_features_bin))
        records.extend(extra)
        print(f"Merged {len(extra)} extra records from {args.extra_features_bin}", flush=True)
    print(f"Loaded {len(records)} videos from {args.features_bin}", flush=True)
    ckpt = Path(args.ckpt_dir) if args.ckpt_dir else None
    teacher = Path(args.teacher_studio_pt) if args.teacher_studio_pt else None
    t_cache = Path(args.teacher_probs_cache) if args.teacher_probs_cache else None
    train_models(
        records=records,
        epochs=args.epochs,
        out_dir=Path(args.out_models_dir),
        golden_path=Path(args.golden_out),
        ckpt_dir=ckpt,
        seed=args.seed,
        lr_scale=args.lr_scale,
        target=args.target,
        batch_size=args.batch_size,
        ema_decay=args.ema_decay,
        augment=not args.no_augment,
        teacher_studio_pt=teacher,
        hard_example_mining=not args.no_hard_mining,
        focal_gamma=args.focal_gamma,
        count_loss_weight=args.count_loss_weight,
        hem_boost=args.hem_boost,
        weight_noise=args.weight_noise,
        kd_weight=args.kd_weight,
        use_sam=args.use_sam,
        sam_rho=args.sam_rho,
        teacher_probs_cache=t_cache,
        use_compile=args.compile,
        mixed_backbone=args.mixed_backbone,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

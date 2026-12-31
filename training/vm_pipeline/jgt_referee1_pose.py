#!/usr/bin/env python3
"""JGT-v13 Referee 1 (Pose & Body Rhythm, 37-ch) architecture, feature extractor, and inference loader.

Canonical module mirroring jgt_referee2_wrist_handle.py, jgt_referee3_audio_whip.py,
and jgt_referee4_dinoraft.py. Loads 5-fold JumpvexTeacherNet checkpoints trained on
1,656 clips (OOF AUROC 0.9971) from either:
  - combined checkpoint file (jgt_v13_full1656_checkpoints.pt / jgt_v13_referee1_checkpoints.pt)
  - directory containing individual fold files (jgt_v13_fold0.pt .. jgt_v13_fold4.pt)
"""

from __future__ import annotations

import math
import pathlib
import wave
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import savgol_filter
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

TARGET_FPS = 30.0
FEATURE_DIM = 37
DEFAULT_POSE_PROB_TAU = 2.0

JUMPVEX_17_LANDMARKS = (
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
)
LM_IDX = {name: i for i, name in enumerate(JUMPVEX_17_LANDMARKS)}


def smooth_deriv(arr: np.ndarray, dt: float, order: int = 1) -> np.ndarray:
    n = int(arr.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    if n >= 7:
        win = min(7, n if n % 2 == 1 else n - 1)
        if win >= 5:
            out = savgol_filter(
                arr.astype(np.float64),
                window_length=win,
                polyorder=2,
                deriv=order,
                delta=dt,
            )
            return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    d1 = np.gradient(arr.astype(np.float64), dt)
    out = d1 if order == 1 else np.gradient(d1, dt)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def parse_tsv_to_30hz(
    tsv_path: pathlib.Path,
    n_frames: int,
    frame_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts_list: list[float] = []
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    vs_list: list[np.ndarray] = []
    with tsv_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("ts_ms"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                ts_s = float(int(float(parts[0]))) / 1000.0
            except Exception:
                continue
            x_row = np.zeros(17, np.float32)
            y_row = np.zeros(17, np.float32)
            v_row = np.zeros(17, np.float32)
            for tok in parts[1:]:
                if ":" not in tok:
                    continue
                name, coords = tok.split(":", 1)
                idx = LM_IDX.get(name)
                if idx is None:
                    continue
                vals = coords.split(",")
                if len(vals) < 3:
                    continue
                try:
                    xv, yv, vv = float(vals[0]), float(vals[1]), float(vals[2])
                except Exception:
                    continue
                x_row[idx] = xv if math.isfinite(xv) else 0.0
                y_row[idx] = yv if math.isfinite(yv) else 0.0
                v_row[idx] = float(np.clip(vv, 0.0, 1.0)) if math.isfinite(vv) else 0.0
            ts_list.append(ts_s)
            xs_list.append(x_row)
            ys_list.append(y_row)
            vs_list.append(v_row)

    if not ts_list:
        z = np.zeros((n_frames, 17), np.float32)
        return z, z.copy(), z.copy()

    ts_arr = np.asarray(ts_list, np.float64)
    xs_arr = np.asarray(xs_list, np.float64)
    ys_arr = np.asarray(ys_list, np.float64)
    vs_arr = np.asarray(vs_list, np.float64)
    if len(ts_arr) > 1:
        keep = np.ones(len(ts_arr), dtype=bool)
        keep[1:] = ts_arr[1:] > ts_arr[:-1] + 1e-6
        ts_arr, xs_arr, ys_arr, vs_arr = ts_arr[keep], xs_arr[keep], ys_arr[keep], vs_arr[keep]

    # Auto-normalize raw pixel-space TSVs into [0, 1] while keeping normalized TSVs untouched.
    max_x = float(np.max(np.abs(xs_arr))) if xs_arr.size > 0 else 0.0
    max_y = float(np.max(np.abs(ys_arr))) if ys_arr.size > 0 else 0.0
    if max(max_x, max_y) > 1.5:
        if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
            norm_w = float(frame_size[0])
            norm_h = float(frame_size[1])
        else:
            norm_w = max_x if max_x > 1.5 else 1.0
            norm_h = max_y if max_y > 1.5 else 1.0
        xs_arr = xs_arr / norm_w
        ys_arr = ys_arr / norm_h

    t_grid = np.arange(n_frames, dtype=np.float64) / TARGET_FPS
    x_out = np.zeros((n_frames, 17), np.float32)
    y_out = np.zeros((n_frames, 17), np.float32)
    v_out = np.zeros((n_frames, 17), np.float32)
    if len(ts_arr) == 1:
        x_out[:], y_out[:], v_out[:] = xs_arr[0], ys_arr[0], vs_arr[0]
    else:
        for j in range(17):
            x_out[:, j] = np.interp(t_grid, ts_arr, xs_arr[:, j]).astype(np.float32)
            y_out[:, j] = np.interp(t_grid, ts_arr, ys_arr[:, j]).astype(np.float32)
            v_out[:, j] = np.interp(t_grid, ts_arr, vs_arr[:, j]).astype(np.float32)
    return x_out, y_out, v_out


def extract_audio_stft_30hz(wav_path: pathlib.Path | None, n_frames: int) -> np.ndarray:
    out = np.zeros((n_frames, 4), np.float32)
    if wav_path is None or not wav_path.is_file() or wav_path.stat().st_size < 44:
        return out
    try:
        with wave.open(str(wav_path), "rb") as wf:
            ch, sr, sw, nf = wf.getnchannels(), wf.getframerate(), wf.getsampwidth(), wf.getnframes()
            raw = wf.readframes(nf)
    except Exception:
        return out
    if nf <= 0 or sr <= 0 or sw not in (1, 2, 4):
        return out
    usable = (len(raw) // sw) * sw
    if usable <= 0:
        return out
    raw = raw[:usable]
    if sw == 2:
        sig = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        sig = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        sig = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648.0
    if ch > 1:
        n_samp = (len(sig) // ch) * ch
        if n_samp <= 0:
            return out
        sig = sig[:n_samp].reshape(-1, ch).mean(axis=1)
    if len(sig) == 0:
        return out

    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    n_fft = 1024
    half_fft = 512
    window = np.hanning(n_fft).astype(np.float32)
    padded = np.pad(sig, (half_fft, half_fft), mode="constant")
    centers = np.round((np.arange(n_frames, dtype=np.float64) / TARGET_FPS) * sr).astype(np.int64)
    starts = np.clip(centers, 0, max(0, len(padded) - n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    b_low = (freqs >= 50.0) & (freqs < 300.0)
    b_mid = (freqs >= 300.0) & (freqs < 2000.0)
    b_high = (freqs >= 2000.0) & (freqs <= 7500.0)
    offsets = np.arange(n_fft, dtype=np.int64)[None, :]
    log_bands = np.zeros((n_frames, 3), np.float32)
    for s0 in range(0, n_frames, 1024):
        s1 = min(n_frames, s0 + 1024)
        frames = padded[starts[s0:s1, None] + offsets] * window[None, :]
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        log_bands[s0:s1, 0] = np.log1p(np.maximum(power[:, b_low].mean(axis=1) if b_low.any() else 0.0, 0.0))
        log_bands[s0:s1, 1] = np.log1p(np.maximum(power[:, b_mid].mean(axis=1) if b_mid.any() else 0.0, 0.0))
        log_bands[s0:s1, 2] = np.log1p(np.maximum(power[:, b_high].mean(axis=1) if b_high.any() else 0.0, 0.0))
    med = np.median(log_bands, axis=0, keepdims=True)
    total_e = log_bands.sum(axis=1)
    flux = np.zeros(n_frames, np.float32)
    if n_frames > 1:
        flux[1:] = np.maximum(0.0, total_e[1:] - total_e[:-1])
    out[:, :3] = log_bands - med
    out[:, 3] = flux
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_cadence_prior_30hz(sig: np.ndarray) -> np.ndarray:
    n = int(sig.shape[0])
    out = np.zeros((n, 2), np.float32)
    win, lag_min, lag_max = 60, 7, 43
    if n < lag_min + 4:
        return out
    eff_win = min(win, n)
    eff_lag_max = min(lag_max, eff_win - 2)
    if eff_lag_max < lag_min:
        return out
    centers = np.arange(0, n, 3, dtype=np.int64)
    corr_pts = np.zeros(len(centers), np.float32)
    hz_pts = np.zeros(len(centers), np.float32)
    half_w = eff_win // 2
    x64 = sig.astype(np.float64)
    for ci, c in enumerate(centers):
        a = max(0, int(c) - half_w)
        b = min(n, a + eff_win)
        a = max(0, b - eff_win)
        seg = x64[a:b]
        seg = seg - seg.mean()
        energy = float(np.dot(seg, seg))
        if energy < 1e-6:
            continue
        m = len(seg)
        lmax = min(eff_lag_max, m - 2)
        if lmax < lag_min:
            continue
        n_fft = 1 << int(math.ceil(math.log2(2 * m)))
        f_seg = np.fft.rfft(seg, n=n_fft)
        acf = np.fft.irfft(f_seg * np.conj(f_seg), n=n_fft)[: lmax + 1]
        lags = np.arange(lag_min, lmax + 1)
        norm_acf = (acf[lag_min : lmax + 1] / energy) * (float(m) / np.maximum(m - lags, 1.0))
        mx = float(np.max(norm_acf))
        best_i = int(np.argmax(norm_acf))
        for i in range(1, len(norm_acf) - 1):
            if norm_acf[i] >= 0.85 * mx and norm_acf[i] >= norm_acf[i - 1] and norm_acf[i] >= norm_acf[i + 1]:
                best_i = i
                break
        best_corr = float(np.clip(norm_acf[best_i], 0.0, 1.0))
        best_lag = int(lags[best_i])
        corr_pts[ci] = best_corr
        if best_corr >= 0.15:
            hz_pts[ci] = float(TARGET_FPS / float(best_lag))
    t_all = np.arange(n, dtype=np.float64)
    out[:, 0] = np.interp(t_all, centers.astype(np.float64), corr_pts).astype(np.float32)
    out[:, 1] = np.interp(t_all, centers.astype(np.float64), hz_pts).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_clip_features_37ch(
    tsv_path: pathlib.Path,
    wav_path: pathlib.Path | None,
    dur_s: float,
    n_frames_override: int | None = None,
    frame_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Extract 37-channel 30Hz features matching JGT-v13 Referee 1 training exactly."""
    n_frames = (
        int(n_frames_override)
        if n_frames_override is not None
        else max(1, int(round(dur_s * TARGET_FPS)) + 1)
    )
    dt = 1.0 / TARGET_FPS
    x, y, v = parse_tsv_to_30hz(tsv_path, n_frames, frame_size=frame_size)

    hip_x = 0.5 * (x[:, LM_IDX["LEFT_HIP"]] + x[:, LM_IDX["RIGHT_HIP"]])
    hip_y_raw = -0.5 * (y[:, LM_IDX["LEFT_HIP"]] + y[:, LM_IDX["RIGHT_HIP"]])
    sh_x = 0.5 * (x[:, LM_IDX["LEFT_SHOULDER"]] + x[:, LM_IDX["RIGHT_SHOULDER"]])
    sh_y_raw = -0.5 * (y[:, LM_IDX["LEFT_SHOULDER"]] + y[:, LM_IDX["RIGHT_SHOULDER"]])
    nose_y_raw = -y[:, LM_IDX["NOSE"]]
    l_ank_y, r_ank_y = -y[:, LM_IDX["LEFT_ANKLE"]], -y[:, LM_IDX["RIGHT_ANKLE"]]
    ank_x = 0.5 * (x[:, LM_IDX["LEFT_ANKLE"]] + x[:, LM_IDX["RIGHT_ANKLE"]])
    ank_y_raw = 0.5 * (l_ank_y + r_ank_y)
    l_knee_y, r_knee_y = -y[:, LM_IDX["LEFT_KNEE"]], -y[:, LM_IDX["RIGHT_KNEE"]]
    knee_y_raw = 0.5 * (l_knee_y + r_knee_y)
    l_wr_x, r_wr_x = x[:, LM_IDX["LEFT_WRIST"]], x[:, LM_IDX["RIGHT_WRIST"]]
    l_wr_y, r_wr_y = -y[:, LM_IDX["LEFT_WRIST"]], -y[:, LM_IDX["RIGHT_WRIST"]]
    wr_x, wr_y_raw = 0.5 * (l_wr_x + r_wr_x), 0.5 * (l_wr_y + r_wr_y)
    foot_y_raw = 0.25 * (
        -y[:, LM_IDX["LEFT_HEEL"]]
        - y[:, LM_IDX["RIGHT_HEEL"]]
        - y[:, LM_IDX["LEFT_FOOT_INDEX"]]
        - y[:, LM_IDX["RIGHT_FOOT_INDEX"]]
    )

    torso_len = np.hypot(hip_x - sh_x, hip_y_raw - sh_y_raw)
    valid_torso = torso_len[torso_len > 0.02]
    scale = float(np.clip(float(np.median(valid_torso)) if len(valid_torso) > 0 else 0.25, 0.05, 1.0))
    inv_s = 1.0 / scale

    hip_y_med, hip_x_med = float(np.median(hip_y_raw)), float(np.median(hip_x))
    hip_y = (hip_y_raw - hip_y_med) * inv_s
    hip_xn = (hip_x - hip_x_med) * inv_s
    ank_y = (ank_y_raw - hip_y_raw) * inv_s
    ank_xn = (ank_x - hip_x) * inv_s
    ank_diff_y = (l_ank_y - r_ank_y) * inv_s
    knee_y = (knee_y_raw - hip_y_raw) * inv_s
    knee_diff_y = (l_knee_y - r_knee_y) * inv_s
    wr_y = (wr_y_raw - hip_y_raw) * inv_s
    wr_xn = (wr_x - hip_x) * inv_s
    wr_diff_x = (l_wr_x - r_wr_x) * inv_s
    wr_diff_y = (l_wr_y - r_wr_y) * inv_s
    sh_y = (sh_y_raw - hip_y_raw) * inv_s
    nose_y = (nose_y_raw - hip_y_raw) * inv_s
    foot_y = (foot_y_raw - hip_y_raw) * inv_s

    hip_vy = smooth_deriv(hip_y, dt, 1)
    ank_abs_y = (ank_y_raw - float(np.percentile(ank_y_raw, 10))) * inv_s
    ank_vy = smooth_deriv(ank_abs_y, dt, 1)
    knee_vy = smooth_deriv((knee_y_raw - hip_y_med) * inv_s, dt, 1)
    wr_vy = smooth_deriv(wr_y, dt, 1)
    foot_vy = smooth_deriv((foot_y_raw - float(np.percentile(foot_y_raw, 10))) * inv_s, dt, 1)
    wr_vx = smooth_deriv(wr_xn, dt, 1)
    wr_diff_vx = smooth_deriv(wr_diff_x, dt, 1)

    hip_ay = smooth_deriv(hip_y, dt, 2)
    ank_ay = smooth_deriv(ank_abs_y, dt, 2)
    wr_ay = smooth_deriv(wr_y, dt, 2)

    wrist_ankle_phase = np.tanh(ank_vy * wr_vy)
    wrist_speed = np.hypot(wr_vx, wr_vy)
    ankle_lift = np.clip(ank_abs_y, -2.0, 5.0)

    hip_vis = 0.5 * (v[:, LM_IDX["LEFT_HIP"]] + v[:, LM_IDX["RIGHT_HIP"]])
    ank_vis = 0.5 * (v[:, LM_IDX["LEFT_ANKLE"]] + v[:, LM_IDX["RIGHT_ANKLE"]])
    wr_vis = 0.5 * (v[:, LM_IDX["LEFT_WRIST"]] + v[:, LM_IDX["RIGHT_WRIST"]])
    foot_vis = 0.25 * (
        v[:, LM_IDX["LEFT_HEEL"]]
        + v[:, LM_IDX["RIGHT_HEEL"]]
        + v[:, LM_IDX["LEFT_FOOT_INDEX"]]
        + v[:, LM_IDX["RIGHT_FOOT_INDEX"]]
    )

    pose_feats = np.stack(
        [
            hip_y, hip_xn, ank_y, ank_xn, ank_diff_y, knee_y, knee_diff_y,
            wr_y, wr_xn, wr_diff_x, wr_diff_y, sh_y, nose_y, foot_y,
            hip_vy, ank_vy, knee_vy, wr_vy, foot_vy, wr_vx, wr_diff_vx,
            hip_ay, ank_ay, wr_ay, wrist_ankle_phase, wrist_speed, ankle_lift,
            hip_vis, ank_vis, wr_vis, foot_vis,
        ],
        axis=1,
    ).astype(np.float32)

    audio_feats = extract_audio_stft_30hz(wav_path, n_frames)
    cadence_feats = extract_cadence_prior_30hz(0.6 * hip_vy + 0.4 * ank_vy)
    feats = np.concatenate([pose_feats, audio_feats, cadence_feats], axis=1)
    return np.clip(np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0), -25.0, 25.0).astype(np.float32)


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.gn2(self.conv2(self.drop(F.gelu(self.gn1(self.conv1(x)))))))


class JumpvexTeacherNet(nn.Module):
    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        tcn_dim: int = 128,
        gru_hidden: int = 96,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Conv1d(in_dim, tcn_dim, 1), nn.GroupNorm(8, tcn_dim), nn.GELU())
        self.tcn = nn.Sequential(*[DilatedResBlock(tcn_dim, d, dropout) for d in (1, 2, 4, 8, 16, 32)])
        self.bigru = nn.GRU(tcn_dim, gru_hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        head_in = gru_hidden * 2
        self.head_norm = nn.LayerNorm(head_in)
        self.head_drop = nn.Dropout(dropout)
        self.amask_head = nn.Linear(head_in, 1)
        self.rate_head = nn.Linear(head_in, 1)
        self.ss_head = nn.Linear(head_in, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, tmax, _ = x.shape
        h = self.tcn(self.in_proj(x.transpose(1, 2))).transpose(1, 2)
        ldev = lengths.to(x.device)
        mask = (torch.arange(tmax, device=x.device).unsqueeze(0) < ldev.unsqueeze(1)).unsqueeze(-1).to(h.dtype)
        packed = pack_padded_sequence(
            h * mask,
            ldev.clamp(min=1, max=tmax).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        gru_out, _ = self.bigru(packed)
        h_seq, _ = pad_packed_sequence(gru_out, batch_first=True, total_length=tmax)
        h_seq = self.head_drop(self.head_norm(h_seq))
        al = self.amask_head(h_seq).squeeze(-1)
        rr = self.rate_head(h_seq).squeeze(-1)
        sl = self.ss_head(h_seq).squeeze(-1)
        return torch.sigmoid(al) * F.softplus(rr).clamp(max=8.0), al, sl


def _parse_fold_entries(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, dict) and "state_dict" in obj:
        return [obj]
    if isinstance(obj, dict):
        for key in ("folds", "fold_artifacts", "checkpoints", "models"):
            if key in obj and isinstance(obj[key], list):
                return [item for item in obj[key] if isinstance(item, dict) and "state_dict" in item]
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict) and "state_dict" in item]
    return []


def load_ref1_ensemble(
    ckpt_path_or_dir: pathlib.Path,
    device: str | torch.device = "cpu",
) -> list[dict[str, Any]]:
    """Load 1..5 JumpvexTeacherNet fold checkpoints for Referee 1 inference."""
    target = pathlib.Path(ckpt_path_or_dir)
    dev = torch.device(device)
    entries: list[dict[str, Any]] = []

    if target.is_file():
        raw = torch.load(str(target), map_location=dev, weights_only=False)
        entries = _parse_fold_entries(raw)
    elif target.is_dir():
        combined = [
            target / "jgt_v13_full1656_checkpoints.pt",
            target / "jgt_v13_referee1_checkpoints.pt",
        ]
        found_combined = next((p for p in combined if p.is_file()), None)
        if found_combined is not None:
            raw = torch.load(str(found_combined), map_location=dev, weights_only=False)
            entries = _parse_fold_entries(raw)
        if not entries:
            for fold_file in sorted(target.glob("jgt_v13_fold*.pt")):
                if "_wip" in fold_file.name:
                    continue
                raw = torch.load(str(fold_file), map_location=dev, weights_only=False)
                entries.extend(_parse_fold_entries(raw))
    else:
        raise FileNotFoundError(f"Ref1 checkpoint path not found: {target}")

    if not entries:
        raise ValueError(f"No valid JumpvexTeacherNet fold checkpoints found under {target}")

    loaded: list[dict[str, Any]] = []
    for idx, ent in enumerate(entries):
        model = JumpvexTeacherNet(in_dim=FEATURE_DIM).to(dev).eval()
        model.load_state_dict(ent["state_dict"], strict=True)
        mean = np.asarray(ent["mean"], dtype=np.float32).reshape(FEATURE_DIM)
        std = np.maximum(np.asarray(ent["std"], dtype=np.float32).reshape(FEATURE_DIM), 1e-5)
        loaded.append(
            {
                "fold": int(ent.get("fold", idx)),
                "model": model,
                "mean": mean,
                "std": std,
                "device": dev,
            }
        )
    return loaded


def count_to_pose_prob(pred_count: float, tau: float = DEFAULT_POSE_PROB_TAU) -> float:
    """Convert predicted jump count to [0, 1] Referee 1 probability matching OOF calibration."""
    if not math.isfinite(pred_count) or pred_count <= 0.0:
        return 0.0
    return float(np.clip(1.0 - math.exp(-float(pred_count) / max(1e-6, float(tau))), 0.0, 1.0))


@torch.no_grad()
def predict_ref1_ensemble(
    ensemble: list[dict[str, Any]],
    feats_37ch: np.ndarray,
    tau: float = DEFAULT_POSE_PROB_TAU,
) -> dict[str, Any]:
    """Run 5-fold Referee 1 inference on (T, 37) float32 features."""
    if not ensemble:
        raise ValueError("Ref1 ensemble is empty")
    if feats_37ch.ndim != 2 or feats_37ch.shape[1] != FEATURE_DIM or feats_37ch.shape[0] < 1:
        raise ValueError(f"Expected feats shape (T>=1, {FEATURE_DIM}), got {feats_37ch.shape}")

    t_len = int(feats_37ch.shape[0])
    fold_rates: list[np.ndarray] = []
    fold_counts: list[float] = []

    for ck in ensemble:
        dev = ck["device"]
        x_norm = np.clip((feats_37ch - ck["mean"]) / ck["std"], -12.0, 12.0).astype(np.float32)
        x_t = torch.from_numpy(x_norm).unsqueeze(0).to(dev)
        lens = torch.tensor([t_len], dtype=torch.long, device=dev)
        pr, _, _ = ck["model"](x_t, lens)
        rate = np.nan_to_num(pr[0].float().cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        fold_rates.append(rate)
        fold_counts.append(float(rate.sum() / TARGET_FPS))

    mean_rate = np.mean(np.stack(fold_rates, axis=0), axis=0).astype(np.float32)
    pred_count = float(mean_rate.sum() / TARGET_FPS)
    pose_prob = count_to_pose_prob(pred_count, tau=tau)

    return {
        "pose_prob": round(pose_prob, 6),
        "pred_count": round(pred_count, 4),
        "fold_counts": [round(c, 4) for c in fold_counts],
        "pred_rate_30hz": mean_rate,
        "num_folds": len(ensemble),
    }

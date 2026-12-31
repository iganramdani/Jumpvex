"""JGT-v13 Stage 5 Referee 3: Audio Whip & Slap Vision-Independent Referee.

Detects rhythmic rope-whip (2.5-8 kHz) and floor-slap (60-255 Hz) acoustic
transients from 16 kHz mono audio using a compact 2D depthwise-separable CNN
with Top-K + Gated Attention MIL over 2.0-second spectrogram windows.

Built-in BGM / Mute Confidence Gate:
- Silent or muted videos (RMS < -45 dBFS) receive audio_confidence = 0.0 (abstain).
- Heavily compressed continuous BGM / music tracks receive reduced audio_confidence
  so Referee 3 never falsely vetoes real jump-rope videos with loud background music.
"""

from __future__ import annotations

import math
import pathlib
import subprocess
import wave
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfilt

try:
    import jumpvex_core as _jumpvex_core
except ImportError:
    _jumpvex_core = None

AUDIO_SR = 16000
WINDOW_SEC = 2.0
WINDOW_SAMPLES = int(AUDIO_SR * WINDOW_SEC)
WINDOW_STRIDE_SEC = 0.5
WINDOW_STRIDE_SAMPLES = int(AUDIO_SR * WINDOW_STRIDE_SEC)
MAX_WINDOWS_PER_VIDEO = 240
HARD_MAX_AUDIO_DUR_S = 300.0
POSE_AUDIO_ALIGN_TOL_S = 1.0
MIN_ALIGNED_AUDIO_WINDOWS = 4
N_FFT = 512
HOP_LENGTH = 256
N_MELS = 64
SPEC_TIME_BINS = 64
MUTE_RMS_DB_FLOOR = -45.0


@dataclass
class VideoAudioResult:
    """Extracted dual-channel spectrogram bag and BGM/mute confidence metadata."""

    stem: str
    filename: str
    specs: np.ndarray  # float32 [N, 2, 64, 64], N <= MAX_WINDOWS_PER_VIDEO
    valid_count: int
    rms_db: float
    percussive_ratio: float
    audio_confidence: float
    source_mode: str  # "wav" | "ffmpeg" | "silent" | "empty"


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = AUDIO_SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = 60.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Build deterministic triangular Mel filterbank [n_mels, n_fft // 2 + 1]."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr * 0.5, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(
        float(_hz_to_mel(np.array([fmin]))[0]),
        float(_hz_to_mel(np.array([min(fmax, sr * 0.5)]))[0]),
        n_mels + 2,
        dtype=np.float64,
    )
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        denom_l = max(1e-6, f_c - f_l)
        denom_r = max(1e-6, f_r - f_c)
        up = (fft_freqs - f_l) / denom_l
        down = (f_r - fft_freqs) / denom_r
        fb[m] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return fb


_MEL_FB = build_mel_filterbank()
_HANN_WIN = np.hanning(N_FFT).astype(np.float32)
_HPF_SOS = butter(2, 60.0 / (AUDIO_SR * 0.5), btype="highpass", output="sos")


def _load_mono_16k(
    mp4_path: pathlib.Path,
    wavs_dir: Optional[pathlib.Path] = None,
) -> tuple[np.ndarray, str]:
    """Load 16 kHz mono float32 waveform from repo WAV fast-path or ffmpeg fallback."""
    stem = mp4_path.stem
    if wavs_dir is not None:
        wav_path = wavs_dir / f"{stem}.wav"
        if wav_path.is_file():
            try:
                with wave.open(str(wav_path), "rb") as wf:
                    sr = wf.getframerate()
                    n_ch = wf.getnchannels()
                    raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    if n_ch > 1:
                        raw = raw.reshape(-1, n_ch).mean(axis=1)
                    if sr != AUDIO_SR and len(raw) > 16:
                        new_len = int(round(len(raw) * AUDIO_SR / float(sr)))
                        x_old = np.linspace(0.0, 1.0, len(raw), dtype=np.float64)
                        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
                        raw = np.interp(x_new, x_old, raw).astype(np.float32)
                    return raw, "wav"
            except Exception:
                pass

    # Fallback: decode mono 16 kHz PCM from MP4 via ffmpeg in memory.
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-t",
                f"{HARD_MAX_AUDIO_DUR_S:.2f}",
                "-i",
                str(mp4_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(AUDIO_SR),
                "-f",
                "s16le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout) >= 2 * AUDIO_SR // 2:
            raw = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            return raw, "ffmpeg"
    except Exception:
        pass
    return np.zeros((0,), dtype=np.float32), "empty"


def _compute_dual_spec_py(window_wav: np.ndarray) -> tuple[np.ndarray, float]:
    """Pure-NumPy fallback computing [2, 64, 64] (Log-Mel + Flux) and percussive ratio."""
    wav = np.ascontiguousarray(window_wav, dtype=np.float32)
    if len(wav) < N_FFT:
        wav = np.pad(wav, (0, N_FFT - len(wav)), mode="constant")
    n_frames = max(1, (len(wav) - N_FFT) // HOP_LENGTH + 1)
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(n_frames, N_FFT),
        strides=(wav.strides[0] * HOP_LENGTH, wav.strides[0]),
    ).copy()
    mag = np.abs(np.fft.rfft(frames * _HANN_WIN[None, :], axis=1)) / float(N_FFT)
    power = (mag * mag).astype(np.float32)
    mel = _MEL_FB @ power.T  # [64, T]
    log_mel = np.log1p(1000.0 * mel).astype(np.float32)

    # Percussive transient flux: positive frame-to-frame onset spikes (suppresses steady BGM).
    flux = np.zeros_like(log_mel)
    if log_mel.shape[1] > 1:
        flux[:, 1:] = np.maximum(0.0, log_mel[:, 1:] - log_mel[:, :-1])

    # Estimate transient-to-sustained ratio before per-window standardization.
    # Raw gym audio with rope whip/slap has sharp spikes (high p90/median flux ratio);
    # heavily compressed pop BGM has sustained high energy across all frames.
    flux_p90 = float(np.percentile(flux, 90))
    mel_med = float(np.median(log_mel)) + 1e-4
    perc_ratio = float(flux_p90 / mel_med)

    # Resize time axis cleanly to SPEC_TIME_BINS (64) via linear interpolation.
    def _resize_t(mat: np.ndarray) -> np.ndarray:
        t_in = mat.shape[1]
        if t_in == SPEC_TIME_BINS:
            return mat
        idx = np.linspace(0, t_in - 1, SPEC_TIME_BINS)
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(t_in - 1, lo + 1)
        w = (idx - lo).astype(np.float32)[None, :]
        return mat[:, lo] * (1.0 - w) + mat[:, hi] * w

    ch0 = _resize_t(log_mel)
    ch1 = _resize_t(flux)

    # Per-window standardization for gain invariance.
    ch0 = (ch0 - ch0.mean()) / (ch0.std() + 1e-5)
    ch1 = (ch1 - ch1.mean()) / (ch1.std() + 1e-5)
    return np.stack([ch0, ch1], axis=0).astype(np.float32), perc_ratio


def _compute_dual_spec(window_wav: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute [2, 64, 64] (Log-Mel + Percussive Temporal Flux) via Rust jumpvex_core (with NumPy fallback)."""
    if _jumpvex_core is not None and hasattr(_jumpvex_core, "py_compute_ref3_log_mel_2ch"):
        flat_spec, perc_ratio = _jumpvex_core.py_compute_ref3_log_mel_2ch(
            np.asarray(window_wav, dtype=np.float32).tolist(),
            False,
            False,
        )
        spec = np.asarray(flat_spec, dtype=np.float32).reshape(2, N_MELS, SPEC_TIME_BINS)
        return spec, float(perc_ratio)
    return _compute_dual_spec_py(window_wav)


def compute_audio_confidence_py(rms_db: float, percussive_ratio: float) -> float:
    """Pure-Python fallback mapping loudness and transient contrast to [0.0, 1.0]."""
    if not (math.isfinite(rms_db) and math.isfinite(percussive_ratio)):
        return 0.0
    loud_conf = float(np.clip((rms_db - MUTE_RMS_DB_FLOOR) / 15.0, 0.0, 1.0))
    trans_conf = float(np.clip((percussive_ratio - 0.15) / 0.45, 0.25, 1.0))
    return round(loud_conf * trans_conf, 4)


def compute_audio_confidence(rms_db: float, percussive_ratio: float) -> float:
    """Map audio loudness and transient contrast to soft VAR confidence in [0.0, 1.0].

    Uses Rust jumpvex_core.py_compute_ref3_audio_confidence when available, with exact Python fallback.
    """
    if _jumpvex_core is not None and hasattr(_jumpvex_core, "py_compute_ref3_audio_confidence"):
        return round(float(_jumpvex_core.py_compute_ref3_audio_confidence(float(rms_db), float(percussive_ratio))), 4)
    return compute_audio_confidence_py(rms_db, percussive_ratio)


def extract_audio_windows_for_video(
    mp4_path: pathlib.Path,
    wavs_dir: Optional[pathlib.Path] = None,
    max_windows: int = MAX_WINDOWS_PER_VIDEO,
    stride_sec: float = WINDOW_STRIDE_SEC,
    active_pose_ts_s: Optional[Sequence[float]] = None,
) -> VideoAudioResult:
    """Extract up to max_windows [2, 64, 64] dual-channel audio spectrograms.

    Applies a per-window silent gate (<= MUTE_RMS_DB_FLOOR) before spectrogram
    z-scoring, full-audio overlapping sliding windows (2.0s window, 0.5s stride),
    optional cross-referee pose-audio alignment (with fallback if < 4 aligned),
    and 75th-percentile percussive_ratio for robust BGM/silence confidence.
    """
    stem = mp4_path.stem
    raw, mode = _load_mono_16k(mp4_path, wavs_dir=wavs_dir)
    if len(raw) < AUDIO_SR // 2:
        return VideoAudioResult(
            stem=stem,
            filename=mp4_path.name,
            specs=np.zeros((0, 2, N_MELS, SPEC_TIME_BINS), dtype=np.float32),
            valid_count=0,
            rms_db=-100.0,
            percussive_ratio=0.0,
            audio_confidence=0.0,
            source_mode="empty",
        )

    wav = sosfilt(_HPF_SOS, raw).astype(np.float32)
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    rms_db = float(20.0 * math.log10(max(rms, 1e-6)))
    if rms_db <= MUTE_RMS_DB_FLOOR:
        return VideoAudioResult(
            stem=stem,
            filename=mp4_path.name,
            specs=np.zeros((0, 2, N_MELS, SPEC_TIME_BINS), dtype=np.float32),
            valid_count=0,
            rms_db=round(rms_db, 2),
            percussive_ratio=0.0,
            audio_confidence=0.0,
            source_mode="silent",
        )

    # Pad short clips cleanly to at least 1 full 2.0s window.
    if len(wav) < WINDOW_SAMPLES:
        wav = np.pad(wav, (0, WINDOW_SAMPLES - len(wav)), mode="constant")

    n_total = len(wav)
    stride_samples = max(1, int(round(float(stride_sec) * AUDIO_SR)))
    max_start = max(0, n_total - WINDOW_SAMPLES)
    starts = np.arange(0, max_start + 1, stride_samples, dtype=np.int64)
    if starts.size == 0:
        starts = np.array([0], dtype=np.int64)
    if max_windows > 0 and starts.size > max_windows:
        sel = np.linspace(0, starts.size - 1, num=int(max_windows), dtype=np.int64)
        starts = starts[sel]

    # Per-window silent gate BEFORE spectrogram/z-score so silent intros/outros/pauses
    # are never z-score amplified into fake noise patterns.
    audible_windows: list[tuple[float, np.ndarray]] = []
    for s in starts:
        s_int = int(s)
        seg = wav[s_int : s_int + WINDOW_SAMPLES]
        if len(seg) < WINDOW_SAMPLES:
            seg = np.pad(seg, (0, WINDOW_SAMPLES - len(seg)), mode="constant")
        win_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        win_rms_db = float(20.0 * math.log10(max(win_rms, 1e-6)))
        if win_rms_db <= MUTE_RMS_DB_FLOOR:
            continue
        center_s = (float(s_int) + 0.5 * float(WINDOW_SAMPLES)) / float(AUDIO_SR)
        audible_windows.append((center_s, seg))

    if not audible_windows:
        return VideoAudioResult(
            stem=stem,
            filename=mp4_path.name,
            specs=np.zeros((0, 2, N_MELS, SPEC_TIME_BINS), dtype=np.float32),
            valid_count=0,
            rms_db=round(rms_db, 2),
            percussive_ratio=0.0,
            audio_confidence=0.0,
            source_mode="silent",
        )

    selected_windows = audible_windows
    if active_pose_ts_s is not None:
        pose_ts = np.asarray([float(t) for t in active_pose_ts_s if math.isfinite(float(t))], dtype=np.float64)
        if pose_ts.size > 0:
            pose_ts.sort()
            aligned: list[tuple[float, np.ndarray]] = []
            for center_s, seg in audible_windows:
                idx = int(np.searchsorted(pose_ts, center_s))
                min_dist = float("inf")
                if idx < pose_ts.size:
                    min_dist = min(min_dist, abs(float(pose_ts[idx]) - center_s))
                if idx > 0:
                    min_dist = min(min_dist, abs(float(pose_ts[idx - 1]) - center_s))
                if min_dist <= POSE_AUDIO_ALIGN_TOL_S:
                    aligned.append((center_s, seg))
            if len(aligned) >= MIN_ALIGNED_AUDIO_WINDOWS:
                selected_windows = aligned

    specs: list[np.ndarray] = []
    percs: list[float] = []
    for _, seg in selected_windows:
        sp, pr = _compute_dual_spec(seg)
        specs.append(sp)
        percs.append(pr)

    perc_p75 = float(np.percentile(percs, 75)) if percs else 0.0
    conf = compute_audio_confidence(rms_db, perc_p75)
    return VideoAudioResult(
        stem=stem,
        filename=mp4_path.name,
        specs=np.stack(specs, axis=0).astype(np.float32),
        valid_count=len(specs),
        rms_db=round(rms_db, 2),
        percussive_ratio=round(perc_p75, 4),
        audio_confidence=conf,
        source_mode=mode,
    )


class AudioWhipMILNet(nn.Module):
    """Compact 2D Depthwise-Separable CNN + Top-K/Gated-Attention MIL (~165K params)."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.25,
        topk_frac: float = 0.40,
        topk_min: int = 2,
        topk_blend: float = 0.80,
    ) -> None:
        super().__init__()
        self.topk_frac = float(topk_frac)
        self.topk_min = int(topk_min)
        self.topk_blend = float(topk_blend)

        self.features = nn.Sequential(
            nn.Conv2d(2, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU6(inplace=True),
            self._dw_block(24, 48, stride=2),
            self._dw_block(48, 96, stride=2),
            self._dw_block(96, 160, stride=2),
            self._dw_block(160, 160, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feat_dim = 160

        self.window_head = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.attn_v = nn.Linear(self.feat_dim, hidden_dim)
        self.attn_u = nn.Linear(self.feat_dim, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim, 1)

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

    def encode_windows(self, specs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.pool(self.features(specs)).flatten(1)
        logits = self.window_head(feat).squeeze(-1)
        return feat, logits

    def forward(
        self,
        bag_specs: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, n_win, c, h, w = bag_specs.shape
        flat_feat, flat_logits = self.encode_windows(bag_specs.reshape(bsz * n_win, c, h, w))
        feat = flat_feat.view(bsz, n_win, self.feat_dim)
        win_logits = flat_logits.view(bsz, n_win)

        attn_raw = self.attn_w(torch.tanh(self.attn_v(feat)) * torch.sigmoid(self.attn_u(feat))).squeeze(-1)
        attn_masked = attn_raw.masked_fill(~valid_mask, -1e4)
        attn_w = torch.softmax(attn_masked, dim=-1) * valid_mask.float()
        attn_w = attn_w / attn_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attn_video_logit = (attn_w * win_logits).sum(dim=-1)

        topk_list: list[torch.Tensor] = []
        for b in range(bsz):
            v_mask = valid_mask[b]
            n_val = int(v_mask.sum().item())
            if n_val <= 0:
                topk_list.append(win_logits.new_zeros(()))
                continue
            v_logits = win_logits[b, v_mask]
            k = max(1, min(n_val, max(self.topk_min, int(math.ceil(self.topk_frac * n_val)))))
            topk_list.append(torch.topk(v_logits, k=k, largest=True).values.mean())
        topk_video_logit = torch.stack(topk_list, dim=0)

        has_any = valid_mask.any(dim=-1)
        video_logit = self.topk_blend * topk_video_logit + (1.0 - self.topk_blend) * attn_video_logit
        video_logit = torch.where(has_any, video_logit, torch.zeros_like(video_logit))
        return {
            "video_logit": video_logit,
            "topk_logit": topk_video_logit,
            "attn_logit": attn_video_logit,
            "window_logits": win_logits,
        }


class SingleWindowAudioWhipONNXWrapper(nn.Module):
    """Standalone ONNX wrapper: [B, 2, 64, 64] float32 -> [B, 1] whip probability."""

    def __init__(self, mil_model: AudioWhipMILNet) -> None:
        super().__init__()
        self.features = mil_model.features
        self.pool = mil_model.pool
        self.window_head = mil_model.window_head

    def forward(self, spec_2ch: torch.Tensor) -> torch.Tensor:
        feat = self.pool(self.features(spec_2ch)).flatten(1)
        return torch.sigmoid(self.window_head(feat))


def augment_audio_spec_bag(
    specs: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SpecAugment (freq/time masking + noise + gain jitter) for room-agnostic whip detection."""
    bsz, n_win, c, f_bins, t_bins = specs.shape
    out = specs.clone()

    # Random gain jitter
    gain = 1.0 + (torch.rand((bsz, n_win, 1, 1, 1), device=out.device) * 0.30 - 0.15)
    out = out * gain

    # Random frequency mask (up to 8 mel bins)
    for b in range(bsz):
        if torch.rand(()).item() < 0.50:
            fw = int(torch.randint(2, 9, ()).item())
            f0 = int(torch.randint(0, max(1, f_bins - fw), ()).item())
            out[b, :, :, f0 : f0 + fw, :] = 0.0
        if torch.rand(()).item() < 0.50:
            tw = int(torch.randint(2, 9, ()).item())
            t0 = int(torch.randint(0, max(1, t_bins - tw), ()).item())
            out[b, :, :, :, t0 : t0 + tw] = 0.0

    # Slight additive sensor noise
    out = out + torch.randn_like(out) * 0.05
    return out, valid_mask


def export_audio_whip_onnx(
    mil_model: AudioWhipMILNet,
    onnx_fp32_path: pathlib.Path,
    opset_version: int = 17,
    verify_atol: float = 1e-4,
) -> dict[str, Any]:
    """Export single-window audio whip scorer to FP32 ONNX and verify ONNXRuntime parity."""
    import onnxruntime as ort

    mil_cpu = mil_model.to("cpu").eval()
    wrapper = SingleWindowAudioWhipONNXWrapper(mil_cpu).eval()

    rng = np.random.default_rng(42)
    sample_np = rng.standard_normal(size=(4, 2, N_MELS, SPEC_TIME_BINS)).astype(np.float32)
    sample_t = torch.from_numpy(sample_np)

    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = onnx_fp32_path.with_suffix(".onnx.tmp")

    with torch.no_grad():
        pt_out = wrapper(sample_t).numpy()
        export_kwargs: dict[str, Any] = {
            "export_params": True,
            "opset_version": opset_version,
            "do_constant_folding": True,
            "input_names": ["audio_spec_2ch"],
            "output_names": ["whip_prob"],
            "dynamic_axes": {
                "audio_spec_2ch": {0: "batch"},
                "whip_prob": {0: "batch"},
            },
        }
        try:
            torch.onnx.export(wrapper, sample_t, str(tmp_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, sample_t, str(tmp_path), **export_kwargs)

    tmp_path.replace(onnx_fp32_path)
    sess = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["whip_prob"], {"audio_spec_2ch": sample_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    if not np.isfinite(max_abs_diff) or max_abs_diff > verify_atol:
        raise AssertionError(
            f"Audio ONNX parity failed: max_abs_diff={max_abs_diff:.6e} > atol={verify_atol:.6e}"
        )

    return {
        "onnx_path": str(onnx_fp32_path),
        "size_mb": round(onnx_fp32_path.stat().st_size / (1024.0 * 1024.0), 3),
        "max_abs_diff": max_abs_diff,
        "opset": opset_version,
        "parity_pass": True,
    }

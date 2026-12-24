#!/usr/bin/env python3
"""
Jumpvex AI Engine v18 — 20-Channel FeatureFrame Extractor & `features_v18.jvxbin` Builder.

Supports two extraction sources:
1. `--from-existing-dataset` (default fast path): Extracts exact 20-channel `FeatureFrame`
   vectors from `training/dataset/manifest64.tsv` (`poses/*.tsv` + `wavs/*.wav`) and writes
   compact `training/dataset/features_v18.jvxbin` + `training/dataset/manifest_v18.tsv`.
2. `--mp4-dir <dir>`: Runs MediaPipe Pose Landmarker (`pose_landmarker_lite.task` and
   `pose_landmarker_heavy.task`) directly over raw MP4 videos (preserving >= 50 FPS native
   cadence) and extracts ego-motion-subtracted 1D knee-to-ankle optical-flow energy.
"""

import argparse
import csv
import hashlib
import math
import struct
import sys
import wave
from pathlib import Path

import numpy as np

try:
    import jumpvex_core as _jvx_rust
    HAS_RUST_DSP = True
except ImportError:
    _jvx_rust = None
    HAS_RUST_DSP = False


def refine_peak_timestamp_ms(y_prev: float, y_curr: float, y_next: float, ts_ms: float, dt_ms: float) -> float:
    if not math.isfinite(ts_ms):
        return 0.0
    if not (math.isfinite(y_prev) and math.isfinite(y_curr) and math.isfinite(y_next) and math.isfinite(dt_ms)):
        return ts_ms
    if HAS_RUST_DSP and hasattr(_jvx_rust, "py_interpolate_peak_ms"):
        return float(_jvx_rust.py_interpolate_peak_ms(y_prev, y_curr, y_next, ts_ms, dt_ms))
    denom = y_prev - 2.0 * y_curr + y_next
    if not math.isfinite(denom) or abs(denom) < 1e-6:
        return ts_ms
    delta = 0.5 * (y_prev - y_next) / denom
    if not math.isfinite(delta):
        return ts_ms
    return ts_ms + (max(-0.5, min(0.5, delta)) * dt_ms)


CHANNEL_NAMES = [
    "hipMidYNorm",            # 0
    "shoulderMidYNorm",       # 1
    "leftAnkleYNorm",         # 2
    "rightAnkleYNorm",        # 3
    "ankleDiffYNorm",         # 4
    "leftKneeFlexRad",        # 5
    "rightKneeFlexRad",       # 6
    "kneeDiffYNorm",          # 7
    "leftFootPitch",          # 8
    "rightFootPitch",         # 9
    "wristSpanNorm",          # 10
    "wristCrossXNorm",        # 11
    "wristDiffZNorm",         # 12
    "cameraYawRatio",         # 13
    "torsoScaleRatio",        # 14
    "meanDistalConf",         # 15
    "audioHpssWhipFlux",      # 16
    "audioLocalMadZ",         # 17
    "opticalKneeAnkleEnergy", # 18
    "ankleStanceWidthNorm",   # 19 (pure 2D horizontal ankle spread normalized by torso scale)
    "wristMidYRelHip",        # 20 (pure 2D vertical wrist height above hip, normalized by torso scale)
    "wristDiffYNorm",         # 21 (pure 2D vertical left-minus-right wrist asymmetry, normalized by torso scale)
    "comVertKeRatio",         # 22 (pure 2D dimensionless vertical-to-total hip kinetic energy ratio 0..1, 15-frame EMA)
    "elbowRelShoulderY",      # 23 (pure 2D vertical elbow drop below shoulder, normalized by torso scale)
]
NUM_CHANNELS = len(CHANNEL_NAMES)
CHANNEL_SCHEMA_SHA256_PREFIX = hashlib.sha256(",".join(CHANNEL_NAMES).encode("utf-8")).digest()[:8]
MIN_TORSO_PX = 24.0
DISTAL_MIN_CONF = 0.40
CORE_MIN_CONF = 0.35

# [SIG-01] Adaptive One-Euro Filter parameters (mirrored with KinematicSignalExtractor.kt & Rust libjumpvex_core)
ONE_EURO_MIN_CUTOFF = 1.2
ONE_EURO_BETA = 0.05
ONE_EURO_D_CUTOFF = 1.0

# [AI-06] 9–11 frame HPSS Sub-Band Split & Coincidence Guard (mirrored with Rust libjumpvex_core & JumpvexNativeBridge.kt)
HPSS_WINDOW_FRAMES = 11
COINCIDENCE_WINDOW_FRAMES = 9
SUBBAND_MIN_IMPACT_PERC = 0.015
SUBBAND_MIN_WHOOSH_PERC = 0.003

# [SIG-03] 80 Hz Butterworth High-Pass Wind Filter (mirrored with Rust libjumpvex_core & StftAudioEngine.kt)
WIND_HPF_CUTOFF_HZ = 80.0


def highpass_wind_filter(
    samples: np.ndarray,
    sample_rate: float,
    cutoff_hz: float = WIND_HPF_CUTOFF_HZ,
) -> np.ndarray:
    """Mirror Rust `WindHighPassBiquad` via `jumpvex_core.py_highpass_wind_filter` with exact Python fallback."""
    if len(samples) == 0:
        return samples.astype(np.float32)
    sr = float(sample_rate) if math.isfinite(sample_rate) and sample_rate >= 1000.0 else 16000.0
    max_fc = 0.45 * sr
    fc = min(float(cutoff_hz), max_fc) if math.isfinite(cutoff_hz) and cutoff_hz >= 1.0 else min(WIND_HPF_CUTOFF_HZ, max_fc)
    if HAS_RUST_DSP and hasattr(_jvx_rust, "py_highpass_wind_filter"):
        res = _jvx_rust.py_highpass_wind_filter(samples.astype(np.float32).tolist(), sr, fc)
        return np.asarray(res, dtype=np.float32)

    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b0 = ((1.0 + cos_w0) * 0.5) / a0
    b1 = (-(1.0 + cos_w0)) / a0
    b2 = b0
    a1 = (-2.0 * cos_w0) / a0
    a2 = (1.0 - alpha) / a0

    out = np.empty(len(samples), dtype=np.float32)
    z1 = 0.0
    z2 = 0.0
    for i, raw_x in enumerate(samples):
        x = float(raw_x) if math.isfinite(float(raw_x)) else 0.0
        y = b0 * x + z1
        z1 = b1 * x - a1 * y + z2
        z2 = b2 * x - a2 * y
        if abs(z1) < 1e-12:
            z1 = 0.0
        if abs(z2) < 1e-12:
            z2 = 0.0
        if not math.isfinite(y):
            z1 = 0.0
            z2 = 0.0
            y = 0.0
        out[i] = 0.0 if abs(y) < 1e-12 else float(y)
    return out


def _sanitize_flux(x: float) -> float:
    if not math.isfinite(x) or x <= 0.0 or abs(x) < 1e-12:
        return 0.0
    return float(x)


def hpss_subband_isolate(
    impact_band,
    whoosh_band,
    hpss_window: int = HPSS_WINDOW_FRAMES,
    coincidence_window: int = COINCIDENCE_WINDOW_FRAMES,
    min_impact_perc: float = SUBBAND_MIN_IMPACT_PERC,
    min_whoosh_perc: float = SUBBAND_MIN_WHOOSH_PERC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[AI-06] 9–11 frame HPSS sub-band isolation (`60–250 Hz` vs `2.5–8 kHz`) + coincidence guard."""
    imp_list = [float(v) for v in impact_band]
    who_list = [float(v) for v in whoosh_band]
    n = min(len(imp_list), len(who_list))
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z.copy(), z.copy()
    imp_list = imp_list[:n]
    who_list = who_list[:n]

    eff_hpss = 9 if int(hpss_window) <= 9 else 11
    eff_coinc = max(1, min(9, int(coincidence_window)))
    safe_min_imp = float(min_impact_perc) if (math.isfinite(min_impact_perc) and min_impact_perc >= 0.0) else 0.02
    safe_min_who = float(min_whoosh_perc) if (math.isfinite(min_whoosh_perc) and min_whoosh_perc >= 0.0) else 0.02

    if HAS_RUST_DSP and hasattr(_jvx_rust, "py_hpss_subband_isolate"):
        o_imp, o_who, o_gated = _jvx_rust.py_hpss_subband_isolate(
            imp_list, who_list, eff_hpss, eff_coinc, safe_min_imp, safe_min_who
        )
        return (
            np.asarray(o_imp, dtype=np.float32),
            np.asarray(o_who, dtype=np.float32),
            np.asarray(o_gated, dtype=np.float32),
        )

    half_hpss = eff_hpss // 2
    imp_s = np.asarray([_sanitize_flux(v) for v in imp_list], dtype=np.float32)
    who_s = np.asarray([_sanitize_flux(v) for v in who_list], dtype=np.float32)
    out_imp = np.zeros(n, dtype=np.float32)
    out_who = np.zeros(n, dtype=np.float32)
    out_gated = np.zeros(n, dtype=np.float32)

    for i in range(n):
        w0 = max(0, i - half_hpss)
        w1 = min(n, i + half_hpss + 1)
        imp_p = max(0.0, float(imp_s[i]) - float(np.median(imp_s[w0:w1])))
        who_p = max(0.0, float(who_s[i]) - float(np.median(who_s[w0:w1])))
        out_imp[i] = 0.0 if abs(imp_p) < 1e-12 else imp_p
        out_who[i] = 0.0 if abs(who_p) < 1e-12 else who_p

    for i in range(n):
        who_p = float(out_who[i])
        if who_p < safe_min_who:
            continue
        w0 = max(0, i - eff_coinc)
        w1 = min(n, i + eff_coinc + 1)
        nearby_imp = float(out_imp[w0:w1].max())
        if nearby_imp >= safe_min_imp:
            g = math.sqrt(who_p * nearby_imp)
            out_gated[i] = 0.0 if abs(g) < 1e-12 else g

    return out_imp, out_who, out_gated


def hpss_subband_isolate_causal(
    impact_band,
    whoosh_band,
    hpss_window: int = HPSS_WINDOW_FRAMES,
    coincidence_window: int = COINCIDENCE_WINDOW_FRAMES,
    min_impact_perc: float = SUBBAND_MIN_IMPACT_PERC,
    min_whoosh_perc: float = SUBBAND_MIN_WHOOSH_PERC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[P2R-02] Strictly causal 9-11 frame HPSS sub-band isolation (zero future lookahead),
    matching Rust `SubBandHpssState::step` and Android Live `StftAudioEngine` bit-for-bit.
    """
    imp_list = [float(v) for v in impact_band]
    who_list = [float(v) for v in whoosh_band]
    n = min(len(imp_list), len(who_list))
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z.copy(), z.copy()
    imp_list = imp_list[:n]
    who_list = who_list[:n]

    eff_hpss = 9 if int(hpss_window) <= 9 else 11
    eff_coinc = max(1, min(9, int(coincidence_window)))
    safe_min_imp = float(min_impact_perc) if (math.isfinite(min_impact_perc) and min_impact_perc >= 0.0) else 0.02
    safe_min_who = float(min_whoosh_perc) if (math.isfinite(min_whoosh_perc) and min_whoosh_perc >= 0.0) else 0.02

    if HAS_RUST_DSP and hasattr(_jvx_rust, "py_hpss_subband_isolate_causal"):
        o_imp, o_who, o_gated = _jvx_rust.py_hpss_subband_isolate_causal(
            imp_list, who_list, eff_hpss, eff_coinc, safe_min_imp, safe_min_who
        )
        return (
            np.asarray(o_imp, dtype=np.float32),
            np.asarray(o_who, dtype=np.float32),
            np.asarray(o_gated, dtype=np.float32),
        )

    # Pure-Python fallback mirroring Rust `SubBandHpssState::step` bit-for-bit
    out_imp = np.zeros(n, dtype=np.float32)
    out_who = np.zeros(n, dtype=np.float32)
    out_gated = np.zeros(n, dtype=np.float32)
    imp_hist = [0.0] * eff_hpss
    who_hist = [0.0] * eff_hpss
    imp_perc_ring = [0.0] * eff_coinc
    who_perc_ring = [0.0] * eff_coinc
    hpss_head = 0
    hpss_count = 0
    coinc_head = 0
    coinc_count = 0

    for i in range(n):
        imp = _sanitize_flux(imp_list[i])
        who = _sanitize_flux(who_list[i])
        imp_hist[hpss_head] = imp
        who_hist[hpss_head] = who
        hpss_head = (hpss_head + 1) % eff_hpss
        if hpss_count < eff_hpss:
            hpss_count += 1

        imp_floor = float(np.median(imp_hist[:hpss_count]))
        who_floor = float(np.median(who_hist[:hpss_count]))
        imp_p = max(0.0, imp - imp_floor)
        who_p = max(0.0, who - who_floor)
        imp_p = 0.0 if abs(imp_p) < 1e-12 else imp_p
        who_p = 0.0 if abs(who_p) < 1e-12 else who_p
        out_imp[i] = imp_p
        out_who[i] = who_p

        imp_perc_ring[coinc_head] = imp_p
        who_perc_ring[coinc_head] = who_p
        coinc_head = (coinc_head + 1) % eff_coinc
        if coinc_count < eff_coinc:
            coinc_count += 1

        recent_imp = max(imp_perc_ring[:coinc_count])
        recent_who = max(who_perc_ring[:coinc_count])
        active_now = (imp_p >= safe_min_imp) or (who_p >= safe_min_who)
        if active_now and recent_imp >= safe_min_imp and recent_who >= safe_min_who:
            g = math.sqrt(recent_imp * recent_who)
            out_gated[i] = 0.0 if abs(g) < 1e-12 else g

    return out_imp, out_who, out_gated


# Landmark order in poses/*.tsv (17 landmarks x 4: x, y, z, conf)
LM_NAMES = [
    "NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE",
    "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"
]
LM_IDX = {name: i for i, name in enumerate(LM_NAMES)}


def compute_audio_200hz_features(
    wav_path: Path,
    causal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 200 Hz (5 ms hop) 11-frame HPSS sub-band coincident whip flux & local adaptive MAD Z-score.

    [P2R-02] Defaults to `causal=True` (zero future lookahead): uses causal `SubBandHpssState::step`
    isolation and a trailing 2.5 s (500-frame) causal MAD window for both `ch16` (`audioHpssWhipFlux`)
    and `ch17` (`audioLocalMadZ`) to match Android Live serving without training-serving skew.
    """
    if not wav_path.exists():
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            raw = raw.reshape(-1, n_ch).mean(axis=1)
    if len(raw) < 256:
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)

    raw = highpass_wind_filter(raw, float(sr), WIND_HPF_CUTOFF_HZ)

    hop = max(1, int(round(sr / 200.0)))
    n_fft = 256
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = max(0, (len(raw) - n_fft) // hop + 1)
    ts_ms = (np.arange(n_frames, dtype=np.float32) * (1000.0 * hop / sr))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    impact_mask = (freqs >= 60.0) & (freqs <= 255.0)
    whoosh_mask = (freqs >= 2500.0) & (freqs <= 8000.0)

    prev_log_mag = None
    impact_flux = np.zeros(n_frames, dtype=np.float32)
    whoosh_flux = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = raw[i * hop : i * hop + n_fft] * win
        mag = np.abs(np.fft.rfft(seg)) / float(n_fft)
        log_mag = np.log1p(100.0 * mag).astype(np.float32)
        if prev_log_mag is not None:
            flux = np.maximum(0.0, log_mag - prev_log_mag)
            impact_flux[i] = float(flux[impact_mask].mean()) if impact_mask.any() else 0.0
            whoosh_flux[i] = float(flux[whoosh_mask].mean()) if whoosh_mask.any() else 0.0
        prev_log_mag = log_mag

    # [AI-06] / [P2R-02] 11-frame HPSS sub-band split & 45ms coincidence guard
    hpss_fn = hpss_subband_isolate_causal if causal else hpss_subband_isolate
    _, _, isolated = hpss_fn(
        impact_flux,
        whoosh_flux,
        hpss_window=HPSS_WINDOW_FRAMES,
        coincidence_window=COINCIDENCE_WINDOW_FRAMES,
        min_impact_perc=SUBBAND_MIN_IMPACT_PERC,
        min_whoosh_perc=SUBBAND_MIN_WHOOSH_PERC,
    )

    mad_z = np.zeros(n_frames, dtype=np.float32)
    if causal:
        # [P2R-02] Strictly causal 2.5s (500-frame) trailing MAD window for both ch16 and ch17
        whip_flux = np.zeros(n_frames, dtype=np.float32)
        win_len = 500
        for i in range(n_frames):
            a = max(0, i - win_len + 1)
            b = i + 1
            sub = isolated[a:b:max(1, (b - a) // 64)]
            med = float(np.median(sub)) + 1e-5
            mad = float(np.median(np.abs(sub - med))) + 1e-4
            val = float(isolated[i])
            raw_z = (val - med) / mad
            mad_z[i] = float(np.clip(raw_z, -2.0, 6.0))
            whip_flux[i] = 0.0 if val <= 0.0 else float(np.clip(raw_z, 0.0, 12.0) / 6.0)
        return ts_ms, whip_flux, mad_z

    # Legacy non-causal path (causal=False only)
    half_w = 250
    for i in range(n_frames):
        a = max(0, i - half_w)
        b = min(n_frames, i + half_w)
        sub = isolated[a:b:max(1, (b - a) // 64)]
        med = float(np.median(sub)) + 1e-5
        mad = float(np.median(np.abs(sub - med))) + 1e-4
        mad_z[i] = float(np.clip((isolated[i] - med) / mad, -2.0, 6.0))

    # Global [0..2] whip flux matching legacy NeuralAudioRopeIsolator
    g_med = float(np.median(isolated)) + 1e-5
    g_mad = float(np.median(np.abs(isolated - g_med))) + 1e-4
    whip_flux = np.clip((isolated - g_med) / g_mad, 0.0, 12.0) / 6.0
    return ts_ms, whip_flux.astype(np.float32), mad_z.astype(np.float32)


def knee_flexion_rad(hip, knee, ank) -> float:
    if hip is None or knee is None or ank is None:
        return 0.0
    ax, ay = hip[0] - knee[0], hip[1] - knee[1]
    bx, by = ank[0] - knee[0], ank[1] - knee[1]
    mag = math.hypot(ax, ay) * math.hypot(bx, by)
    if mag < 1e-4:
        return 0.0
    cos_t = max(-1.0, min(1.0, (ax * bx + ay * by) / mag))
    return float(max(0.0, min(2.6, math.pi - math.acos(cos_t))))


def _flush_denormal_py(x: float) -> float:
    return 0.0 if abs(x) < 1e-12 else float(x)


def _one_euro_step_py(state: list, slot: int, raw_y: float, dt_sec: float) -> float:
    if not math.isfinite(raw_y):
        return 0.0
    safe_y = _flush_denormal_py(raw_y)
    safe_dt = dt_sec if (math.isfinite(dt_sec) and dt_sec > 1e-6) else (1.0 / 30.0)
    init, x_prev, dx_prev = state[slot]
    if not init:
        state[slot] = (True, safe_y, 0.0)
        return safe_y
    tau = 2.0 * math.pi
    r_d = tau * ONE_EURO_D_CUTOFF * safe_dt
    a_d = r_d / (r_d + 1.0)
    dx = (safe_y - x_prev) / safe_dt
    edx = _flush_denormal_py(a_d * dx + (1.0 - a_d) * dx_prev)
    cutoff = ONE_EURO_MIN_CUTOFF + ONE_EURO_BETA * abs(edx)
    r_x = tau * cutoff * safe_dt
    a_x = r_x / (r_x + 1.0)
    x_hat = _flush_denormal_py(a_x * safe_y + (1.0 - a_x) * x_prev)
    if math.isfinite(x_hat) and math.isfinite(edx):
        state[slot] = (True, x_hat, edx)
        return x_hat
    return x_prev


def _sg_vel5_py(hist: list[float], dt_sec: float) -> float:
    return (
        26.0 * hist[0]
        - 27.0 * hist[1]
        - 40.0 * hist[2]
        - 13.0 * hist[3]
        + 54.0 * hist[4]
    ) / (70.0 * dt_sec)


def extract_jvf8_sequence_with_aux(
    pose_path: Path,
    wav_path: Path,
    eff_w: int,
    eff_h: int,
    has_world_3d: bool = True,
    z_is_torso_normalized: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (timestamps_ms[T], features[T, 24], aux_telemetry[T, 8]) via Rust SSoT or aligned Python fallback."""
    aud_ts, aud_whip, aud_mad = compute_audio_200hz_features(wav_path)
    has_aud = len(aud_ts) > 0

    rows: list[tuple[int, int, list[float]]] = []
    with open(pose_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("ts_ms"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            ts = int(float(parts[0]))
            vals = [0.0] * (17 * 4)
            present_mask = 0
            for col_tok in parts[1:]:
                if ":" not in col_tok:
                    continue
                for tok in col_tok.split(";"):
                    if ":" not in tok:
                        continue
                    k, vstr = tok.split(":", 1)
                    if k in LM_IDX:
                        iv = vstr.split(",")
                        if len(iv) >= 3:
                            idx = LM_IDX[k]
                            x = float(iv[0])
                            y = float(iv[1])
                            c = float(iv[2])
                            z = float(iv[3]) if len(iv) >= 4 else 0.0
                            vals[idx * 4 : idx * 4 + 4] = [x, y, z, c]
                            present_mask |= 1 << idx
            rows.append((ts, present_mask, vals))

    t_len = len(rows)
    if t_len == 0:
        return (
            np.zeros(0, np.int64),
            np.zeros((0, NUM_CHANNELS), np.float32),
            np.zeros((0, 8), np.float32),
        )

    ts_arr = np.asarray([r[0] for r in rows], dtype=np.int64)
    whip_list = [0.0] * t_len
    mad_list = [0.0] * t_len
    if has_aud:
        for t, ts in enumerate(ts_arr):
            a_idx = int(np.searchsorted(aud_ts, ts))
            a0 = max(0, a_idx - 2)
            a1 = min(len(aud_ts), a_idx + 3)
            if a1 > a0:
                whip_list[t] = float(np.clip(aud_whip[a0:a1].max(), 0.0, 4.0))
                mad_list[t] = float(np.clip(aud_mad[a0:a1].max(), -2.0, 6.0))

    if HAS_RUST_DSP and hasattr(_jvx_rust, "py_extract_jvf8_sequence"):
        flat_xyzc = [v for r in rows for v in r[2]]
        pmask_list = [r[1] for r in rows]
        out_feats, out_aux = _jvx_rust.py_extract_jvf8_sequence(
            ts_arr.tolist(),
            flat_xyzc,
            int(eff_w),
            int(eff_h),
            bool(has_world_3d),
            bool(z_is_torso_normalized),
            whip_list,
            mad_list,
            None,
            pmask_list,
        )
        return (
            ts_arr,
            np.asarray(out_feats, dtype=np.float32).reshape(t_len, NUM_CHANNELS),
            np.asarray(out_aux, dtype=np.float32).reshape(t_len, 8),
        )

    feats = np.zeros((t_len, NUM_CHANNELS), dtype=np.float32)
    aux = np.zeros((t_len, 8), dtype=np.float32)
    safe_eff_h = float(max(int(eff_h), 1))

    sm_torso = 120.0
    sm_leg = 140.0
    sm_hip_y = 0.0
    sm_sh_y = 0.0
    sm_ank_y = 0.0
    has_base = False
    last_valid: list[tuple[float, float, float, bool] | None] = [None] * 17
    drop_cnt = [0] * 17
    foot_state: list[tuple[bool, float, float]] = [(False, 0.0, 0.0)] * 4
    prev_ank_y: float | None = None
    prev_hip_x: float | None = None
    prev_hip_y: float | None = None
    ema_hip_vy2 = 0.0
    ema_hip_vx2 = 0.0

    last_ts_ns: int | None = None
    prev_hip_norm = 0.0
    prev_ank_norm = 0.0
    prev_l_ank_norm = 0.0
    prev_r_ank_norm = 0.0
    prev_ank_vel = 0.0
    prev_ank_accel = 0.0
    deriv_frame_cnt = 0
    sg_hip: list[float] = []
    sg_ank: list[float] = []
    sg_l_ank: list[float] = []
    sg_r_ank: list[float] = []

    for t, (ts, present_mask, vals) in enumerate(rows):
        ts_ns = int(ts) * 1_000_000

        def get_lm(name: str, min_c: float):
            idx = LM_IDX[name]
            if (present_mask & (1 << idx)) != 0:
                x, y, z, c = vals[idx * 4 : idx * 4 + 4]
                if c >= min_c and math.isfinite(x) and math.isfinite(y):
                    z_ok = math.isfinite(z)
                    sx = _flush_denormal_py(x)
                    sy = _flush_denormal_py(y)
                    sz = _flush_denormal_py(z) if z_ok else 0.0
                    last_valid[idx] = (sx, sy, sz, z_ok)
                    drop_cnt[idx] = 0
                    return (sx, sy, sz, z_ok)
            if last_valid[idx] is not None and drop_cnt[idx] < 2:
                drop_cnt[idx] += 1
                return last_valid[idx]
            return None

        l_sh = get_lm("LEFT_SHOULDER", CORE_MIN_CONF)
        r_sh = get_lm("RIGHT_SHOULDER", CORE_MIN_CONF)
        l_hip = get_lm("LEFT_HIP", CORE_MIN_CONF)
        r_hip = get_lm("RIGHT_HIP", CORE_MIN_CONF)
        l_kn = get_lm("LEFT_KNEE", DISTAL_MIN_CONF)
        r_kn = get_lm("RIGHT_KNEE", DISTAL_MIN_CONF)
        l_ank = get_lm("LEFT_ANKLE", DISTAL_MIN_CONF)
        r_ank = get_lm("RIGHT_ANKLE", DISTAL_MIN_CONF)
        l_heel = get_lm("LEFT_HEEL", DISTAL_MIN_CONF)
        r_heel = get_lm("RIGHT_HEEL", DISTAL_MIN_CONF)
        l_toe = get_lm("LEFT_FOOT_INDEX", DISTAL_MIN_CONF)
        r_toe = get_lm("RIGHT_FOOT_INDEX", DISTAL_MIN_CONF)
        l_elb = get_lm("LEFT_ELBOW", DISTAL_MIN_CONF)
        r_elb = get_lm("RIGHT_ELBOW", DISTAL_MIN_CONF)
        l_wr = get_lm("LEFT_WRIST", DISTAL_MIN_CONF)
        r_wr = get_lm("RIGHT_WRIST", DISTAL_MIN_CONF)

        if last_ts_ns is not None:
            dt_ns = ts_ns - last_ts_ns
            if dt_ns >= 500_000_000 or dt_ns <= 0:
                foot_state = [(False, 0.0, 0.0)] * 4
                if dt_ns >= 2_000_000_000 or dt_ns <= 0:
                    has_base = False
                prev_ank_y = None
                prev_hip_x = None
                prev_hip_y = None
                ema_hip_vx2 = 0.0
                ema_hip_vy2 = 0.0
            filter_dt_sec = (dt_ns * 1e-9) if (0 < dt_ns < 500_000_000) else (1.0 / 30.0)
        else:
            dt_ns = 0
            filter_dt_sec = 1.0 / 30.0

        l_ank_y = _one_euro_step_py(foot_state, 0, l_ank[1], filter_dt_sec) if l_ank else None
        r_ank_y = _one_euro_step_py(foot_state, 1, r_ank[1], filter_dt_sec) if r_ank else None
        l_heel_y = _one_euro_step_py(foot_state, 2, l_heel[1], filter_dt_sec) if l_heel else None
        r_heel_y = _one_euro_step_py(foot_state, 3, r_heel[1], filter_dt_sec) if r_heel else None

        def avg2_val(a: float | None, b: float | None, fb: float) -> float:
            if a is not None and b is not None:
                return 0.5 * (a + b)
            return a if a is not None else (b if b is not None else fb)

        sh_y = avg2_val(l_sh[1] if l_sh else None, r_sh[1] if r_sh else None, safe_eff_h * 0.30)
        hip_y = avg2_val(l_hip[1] if l_hip else None, r_hip[1] if r_hip else None, sh_y + safe_eff_h * 0.22)
        raw_torso = max(abs(hip_y - sh_y), MIN_TORSO_PX)
        ank_y = avg2_val(l_ank_y, r_ank_y, hip_y + raw_torso * 1.15)
        raw_leg = max(abs(ank_y - hip_y), raw_torso * 0.85)

        if not has_base:
            sm_torso, sm_leg, sm_hip_y, sm_sh_y, sm_ank_y = raw_torso, raw_leg, hip_y, sh_y, ank_y
            has_base = True
        else:
            a_scale = min(0.35, max(0.02, 1.0 - math.exp(-filter_dt_sec / 0.40)))
            a_base = min(0.25, max(0.01, 1.0 - math.exp(-filter_dt_sec / 0.80)))
            sm_torso = sm_torso * (1.0 - a_scale) + raw_torso * a_scale
            sm_leg = sm_leg * (1.0 - a_scale) + raw_leg * a_scale
            sm_hip_y = sm_hip_y * (1.0 - a_base) + hip_y * a_base
            sm_sh_y = sm_sh_y * (1.0 - a_base) + sh_y * a_base
            sm_ank_y = sm_ank_y * (1.0 - a_base) + ank_y * a_base

        scale = max(sm_torso, MIN_TORSO_PX)
        leg_scale = max(sm_leg, MIN_TORSO_PX)

        ch = feats[t]
        ch[0] = np.clip((sm_hip_y - hip_y) / scale, -3.0, 3.0)
        ch[1] = np.clip((sm_sh_y - sh_y) / scale, -3.0, 3.0)
        ch[2] = np.clip((sm_ank_y - l_ank_y) / leg_scale, -3.0, 3.0) if (l_ank_y is not None) else 0.0
        ch[3] = np.clip((sm_ank_y - r_ank_y) / leg_scale, -3.0, 3.0) if (r_ank_y is not None) else 0.0
        ch[4] = (
            np.clip((l_ank_y - r_ank_y) / leg_scale, -2.5, 2.5)
            if (l_ank_y is not None and r_ank_y is not None)
            else 0.0
        )
        ch[5] = knee_flexion_rad(l_hip, l_kn, l_ank)
        ch[6] = knee_flexion_rad(r_hip, r_kn, r_ank)
        ch[7] = np.clip((l_kn[1] - r_kn[1]) / leg_scale, -2.5, 2.5) if (l_kn and r_kn) else 0.0
        ch[8] = np.clip((l_toe[1] - l_heel_y) / scale, -1.5, 1.5) if (l_heel_y is not None and l_toe) else 0.0
        ch[9] = np.clip((r_toe[1] - r_heel_y) / scale, -1.5, 1.5) if (r_heel_y is not None and r_toe) else 0.0

        sh_span = max(abs(l_sh[0] - r_sh[0]), scale * 0.25) if (l_sh and r_sh) else scale * 0.65
        sh_sign = 1.0 if (l_sh and r_sh and l_sh[0] < r_sh[0]) else -1.0
        ch[10] = np.clip(abs(l_wr[0] - r_wr[0]) / sh_span, 0.0, 3.5) if (l_wr and r_wr) else 1.0
        ch[11] = np.clip(((r_wr[0] - l_wr[0]) * sh_sign) / sh_span, -2.5, 2.5) if (l_wr and r_wr) else 1.0
        if has_world_3d and l_wr and r_wr and l_wr[3] and r_wr[3]:
            raw_dz = (l_wr[2] - r_wr[2]) if z_is_torso_normalized else ((l_wr[2] - r_wr[2]) / scale)
            ch[12] = float(np.clip(raw_dz, -2.5, 2.5)) if math.isfinite(raw_dz) else 0.0
        else:
            ch[12] = 0.0
        ch[13] = np.clip(abs(l_sh[0] - r_sh[0]) / scale, 0.0, 2.0) if (l_sh and r_sh) else 0.5
        ch[14] = np.clip(scale / safe_eff_h, 0.02, 1.0)

        d_confs = []
        for k in ("LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_WRIST", "RIGHT_WRIST"):
            lm_i = LM_IDX[k]
            if (present_mask & (1 << lm_i)) == 0:
                d_confs.append(0.0)
            else:
                rc = vals[lm_i * 4 + 3]
                d_confs.append(min(1.0, max(0.0, rc)) if math.isfinite(rc) else 0.0)
        ch[15] = float(np.clip(sum(d_confs) * 0.25, 0.0, 1.0))

        ch[16] = float(np.clip(whip_list[t], 0.0, 4.0))
        ch[17] = float(np.clip(mad_list[t], -2.0, 6.0))

        if prev_ank_y is not None and math.isfinite(prev_ank_y) and math.isfinite(ank_y):
            ch[18] = float(np.clip(abs(ank_y - prev_ank_y) / (leg_scale * 0.12), 0.0, 6.0))
        else:
            ch[18] = 0.0
        prev_ank_y = ank_y if math.isfinite(ank_y) else None

        if l_ank and r_ank and math.isfinite(l_ank[0]) and math.isfinite(r_ank[0]) and scale > 1e-4:
            raw_stance = abs(l_ank[0] - r_ank[0]) / scale
            ch[19] = float(np.clip(raw_stance, 0.0, 6.0)) if math.isfinite(raw_stance) else 0.0
        else:
            ch[19] = 0.0
        if l_wr and r_wr:
            ch[20] = float(np.clip((hip_y - 0.5 * (l_wr[1] + r_wr[1])) / scale, -2.5, 3.0))
            ch[21] = float(np.clip((l_wr[1] - r_wr[1]) / scale, -3.0, 3.0))
        elif l_wr or r_wr:
            w_single = l_wr if l_wr else r_wr
            ch[20] = float(np.clip((hip_y - w_single[1]) / scale, -2.5, 3.0))
            ch[21] = 0.0
        else:
            ch[20] = 0.0
            ch[21] = 0.0
        if l_hip and r_hip:
            hip_x: float | None = 0.5 * (l_hip[0] + r_hip[0])
        elif l_hip or r_hip:
            hip_x = l_hip[0] if l_hip else r_hip[0]
        else:
            hip_x = None
        if (
            hip_x is not None
            and math.isfinite(hip_x)
            and math.isfinite(hip_y)
            and prev_hip_x is not None
            and prev_hip_y is not None
            and math.isfinite(prev_hip_x)
            and math.isfinite(prev_hip_y)
        ):
            dx_hip = (hip_x - prev_hip_x) / scale
            dy_hip = (hip_y - prev_hip_y) / scale
            if math.isfinite(dx_hip) and math.isfinite(dy_hip):
                a_ke = min(0.90, max(0.01, 1.0 - math.exp(-filter_dt_sec / 0.2498)))
                vx2_next = ema_hip_vx2 * (1.0 - a_ke) + (dx_hip * dx_hip) * a_ke
                vy2_next = ema_hip_vy2 * (1.0 - a_ke) + (dy_hip * dy_hip) * a_ke
                ema_hip_vx2 = 0.0 if (not math.isfinite(vx2_next) or abs(vx2_next) < 1e-12) else vx2_next
                ema_hip_vy2 = 0.0 if (not math.isfinite(vy2_next) or abs(vy2_next) < 1e-12) else vy2_next
                ke_ratio = ema_hip_vy2 / (ema_hip_vy2 + ema_hip_vx2 + 1e-6)
                ch[22] = float(np.clip(ke_ratio, 0.0, 1.0)) if math.isfinite(ke_ratio) else 0.0
            else:
                ch[22] = 0.0
        else:
            ch[22] = 0.0
        if hip_x is not None and math.isfinite(hip_x) and math.isfinite(hip_y):
            prev_hip_x = _flush_denormal_py(hip_x)
            prev_hip_y = _flush_denormal_py(hip_y)
        d_el_l = (l_elb[1] - l_sh[1]) / scale if (l_elb and l_sh) else None
        d_el_r = (r_elb[1] - r_sh[1]) / scale if (r_elb and r_sh) else None
        if d_el_l is not None and d_el_r is not None:
            ch[23] = float(np.clip(0.5 * (d_el_l + d_el_r), -2.0, 2.5))
        elif d_el_l is not None or d_el_r is not None:
            ch[23] = float(np.clip(d_el_l if d_el_l is not None else d_el_r, -2.0, 2.5))
        else:
            ch[23] = 0.0

        # Drift (7): 5-point causal Savitzky-Golay velocity/accel/jerk, trip/walking flags, wrist_z_offset_norm
        c0 = float(ch[0])
        c2 = float(ch[2])
        c3 = float(ch[3])
        ank_mid_norm = 0.5 * (c2 + c3)
        ank_diff = abs(c2 - c3)
        asym = min(5.0, max(0.0, ank_diff))
        safe_jerk = 0.0
        trip_flag = False
        walk_flag = False

        if last_ts_ns is not None:
            if 0 < dt_ns < 500_000_000:
                dt_s = dt_ns * 1e-9
                sg_hip.append(c0)
                sg_ank.append(ank_mid_norm)
                sg_l_ank.append(c2)
                sg_r_ank.append(c3)
                if len(sg_hip) > 5:
                    sg_hip.pop(0)
                    sg_ank.pop(0)
                    sg_l_ank.pop(0)
                    sg_r_ank.pop(0)
                use_sg = len(sg_hip) >= 5 and 15_000_000 <= dt_ns <= 80_000_000
                hip_vel = _sg_vel5_py(sg_hip, dt_s) if use_sg else ((c0 - prev_hip_norm) / dt_s)
                ank_vel = _sg_vel5_py(sg_ank, dt_s) if use_sg else ((ank_mid_norm - prev_ank_norm) / dt_s)
                l_ank_vel = _sg_vel5_py(sg_l_ank, dt_s) if use_sg else ((c2 - prev_l_ank_norm) / dt_s)
                r_ank_vel = _sg_vel5_py(sg_r_ank, dt_s) if use_sg else ((c3 - prev_r_ank_norm) / dt_s)
                hip_vel = hip_vel if math.isfinite(hip_vel) else 0.0
                ank_vel = ank_vel if math.isfinite(ank_vel) else 0.0
                l_ank_vel = l_ank_vel if math.isfinite(l_ank_vel) else 0.0
                r_ank_vel = r_ank_vel if math.isfinite(r_ank_vel) else 0.0
                ank_accel = (ank_vel - prev_ank_vel) / dt_s
                ank_accel = ank_accel if math.isfinite(ank_accel) else 0.0
                raw_jerk = ((ank_accel - prev_ank_accel) / dt_s) if deriv_frame_cnt >= 1 else 0.0
                safe_jerk = min(20000.0, max(-20000.0, raw_jerk)) if math.isfinite(raw_jerk) else 0.0
                raw_asym = ank_diff + abs(l_ank_vel - r_ank_vel) * 0.05
                asym = min(5.0, max(0.0, raw_asym)) if math.isfinite(raw_asym) else 0.0
                trip_flag = (abs(safe_jerk) >= 4500.0 and asym >= 0.35) or (
                    abs(safe_jerk) >= 8500.0 and ank_accel <= -160.0
                )
                walk_flag = (
                    not trip_flag
                    and ank_diff >= 0.20
                    and c0 < 0.045
                    and abs(hip_vel) < 0.95
                    and min(c2, c3) <= 0.025
                    and abs(ank_vel) < 2.4
                )
                prev_ank_vel = ank_vel
                prev_ank_accel = ank_accel
                deriv_frame_cnt += 1
            else:
                asym = 0.0
                prev_ank_vel = 0.0
                prev_ank_accel = 0.0
                deriv_frame_cnt = 0
                sg_hip = [c0]
                sg_ank = [ank_mid_norm]
                sg_l_ank = [c2]
                sg_r_ank = [c3]
        else:
            deriv_frame_cnt = 0
            sg_hip = [c0]
            sg_ank = [ank_mid_norm]
            sg_l_ank = [c2]
            sg_r_ank = [c3]

        if has_world_3d and l_wr and r_wr and l_wr[3] and r_wr[3]:
            lh_z = l_hip[2] if (l_hip and l_hip[3]) else None
            rh_z = r_hip[2] if (r_hip and r_hip[3]) else None
            hip_mid_z = avg2_val(lh_z, rh_z, 0.0)
            raw_behind = max(l_wr[2] - hip_mid_z, r_wr[2] - hip_mid_z)
            behind_norm = raw_behind if z_is_torso_normalized else (raw_behind / scale)
            wrist_z_off = min(2.5, max(-2.5, behind_norm)) if math.isfinite(behind_norm) else 0.0
        else:
            wrist_z_off = 0.0

        last_ts_ns = ts_ns
        prev_hip_norm = c0
        prev_ank_norm = ank_mid_norm
        prev_l_ank_norm = c2
        prev_r_ank_norm = c3

        aux[t, 0] = float(scale)
        aux[t, 1] = float(leg_scale)
        aux[t, 2] = float(safe_jerk)
        aux[t, 3] = float(asym)
        aux[t, 4] = float(wrist_z_off)
        aux[t, 5] = 1.0 if float(ch[13]) >= 0.34 else 0.0
        aux[t, 6] = 1.0 if trip_flag else 0.0
        aux[t, 7] = 1.0 if walk_flag else 0.0

    return ts_arr, feats, aux


def extract_20ch_from_pose_tsv(
    pose_path: Path, wav_path: Path, eff_w: int, eff_h: int, has_world_3d: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (timestamps_ms[T], features[T, 24]) matching Kotlin `KinematicSignalExtractor` & Rust `Jvf8ExtractorState`."""
    ts_arr, feats, _ = extract_jvf8_sequence_with_aux(
        pose_path,
        wav_path,
        eff_w,
        eff_h,
        has_world_3d=has_world_3d,
        z_is_torso_normalized=False,
    )
    return ts_arr, feats


def synthesize_mlkit_domain_features(ts: np.ndarray, mp_feats: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    [AI-05] Project MediaPipe 20-channel features into the ML Kit Pose Fast (`STREAM_MODE`,
    `hasWorld3D = false`) domain so Live JVX8 & Studio ONNX learn cross-backbone invariance.
    """
    out = np.array(mp_feats, dtype=np.float32, copy=True)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] != NUM_CHANNELS:
        return out

    out = np.nan_to_num(out, nan=0.0, posinf=6.0, neginf=-6.0)
    # 1. Exact ML Kit Pose Fast parity: mask 3D wristDiffZNorm to 0.0
    out[:, 12] = 0.0

    # 2. Causal 1-frame STREAM_MODE EMA smoothing on distal ankle/foot signals
    alpha = 0.82
    for t in range(1, out.shape[0]):
        for c in (2, 3, 4, 8, 9):
            out[t, c] = alpha * out[t, c] + (1.0 - alpha) * out[t - 1, c]

    # 3. Calibrated ML Kit spatial quantization jitter
    rng = np.random.default_rng(seed)
    out[:, 2:10] += rng.normal(0.0, 0.015, size=(out.shape[0], 8)).astype(np.float32)
    out[:, 0:2] += rng.normal(0.0, 0.008, size=(out.shape[0], 2)).astype(np.float32)
    if out.shape[1] >= 22:
        out[:, 20:22] += rng.normal(0.0, 0.015, size=(out.shape[0], 2)).astype(np.float32)
    if out.shape[1] >= 24:
        out[:, 22:24] += rng.normal(0.0, 0.012, size=(out.shape[0], 2)).astype(np.float32)
        out[:, 22] = np.clip(out[:, 22], 0.0, 1.0)
        out[:, 23] = np.clip(out[:, 23], -2.0, 2.5)

    # 4. Remap meanDistalConf toward ML Kit inFrameLikelihood distribution
    out[:, 15] = np.clip(0.15 + 0.85 * np.sqrt(np.clip(out[:, 15], 0.0, 1.0)), 0.0, 1.0)
    out[:, 12] = 0.0
    return out.astype(np.float32)


def write_features_v18_jvxbin(out_path: Path, records: list[dict]) -> None:
    """Write compact Little-Endian `JVF8` binary dataset for fast JVM CI + PyTorch training."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"JVF8")
        f.write(struct.pack("<HHI", 2, NUM_CHANNELS, len(records)))
        f.write(CHANNEL_SCHEMA_SHA256_PREFIX)
        for rec in records:
            name_b = rec["name"].encode("utf-8")
            f.write(struct.pack("<H", len(name_b)))
            f.write(name_b)
            ts = rec["ts"]
            feats = rec["feats"]
            has_3d_byte = 1 if rec.get("has_3d", 1) else 0
            f.write(struct.pack("<IIIB", len(ts), rec["gt_jumps"], rec["is_ijrc"], has_3d_byte))
            f.write(ts.astype("<i8").tobytes())
            f.write(feats.astype("<f4").tobytes())


def read_verified_groups(stream, holdout_names):
    """Read manually verified CSV assignments shared by both feature backbones."""
    groups = {}
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["filename", "athlete_group"]:
        raise ValueError("Expected CSV header filename,athlete_group")
    for row in reader:
        name = (row["filename"] or "").strip()
        group = (row["athlete_group"] or "").strip()
        if (not name or not group or name.endswith("#mlkit") or name in holdout_names
                or name in groups or group.startswith("grp_") or any(c in group for c in "\t\r\n")):
            raise ValueError(f"Invalid or reserved group assignment on line {reader.line_num}")
        groups[name] = groups[name + "#mlkit"] = group
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract 20-channel FeatureFrame cache (features_v18.jvxbin)")
    parser.add_argument("--dataset-dir", default="training/dataset")
    parser.add_argument("--gt-csv", default="training/dataset/ground_truth_all_videos.csv")
    parser.add_argument("--extra-gt-csv", default="training/dataset/ground_truth_new51_pseudo.csv")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--verified-groups", type=Path,
                        help="CSV of verified filename,athlete_group assignments for training videos")
    parser.add_argument("--out-bin", default="training/dataset/features_v18.jvxbin")
    parser.add_argument("--out-manifest", default="training/dataset/manifest_v18.tsv")
    parser.add_argument("--mixed-backbone", action="store_true", help="Emit paired MediaPipe + ML Kit domain records")
    parser.add_argument("--mlkit-poses-dir", default="training/dataset/poses_mlkit")
    args = parser.parse_args()

    ds_dir = Path(args.dataset_dir)
    groups = {}
    if args.verified_groups:
        reserved = (ds_dir / "manifest_holdout20.tsv").read_text().splitlines()
        with args.verified_groups.open(newline="", encoding="utf-8") as stream:
            groups = read_verified_groups(stream, {line.split("\t")[1] for line in reserved if line.strip()})
    mlkit_poses_dir = Path(args.mlkit_poses_dir)
    gt_map = {}

    def load_gt_csv(csv_path: Path):
        if not csv_path.exists():
            return
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 7:
                    fname = row[2].strip()
                    dur_s = float(row[3].strip()) if row[3].strip() else 0.0
                    gt = int(row[4].strip())
                    notes = row[6].strip()
                    is_ijrc = 1 if ("ijrc" in notes.lower() or "speed" in notes.lower() or "sprint" in notes.lower() or (dur_s > 0.0 and (gt / dur_s) >= 4.0)) else 0
                    gt_map[fname] = (gt, is_ijrc, notes)

    load_gt_csv(Path(args.gt_csv))
    if args.extra_gt_csv:
        load_gt_csv(Path(args.extra_gt_csv))

    manifest_path = Path(args.manifest) if args.manifest else (
        ds_dir / "manifest_all.tsv" if (ds_dir / "manifest_all.tsv").exists() else ds_dir / "manifest64.tsv"
    )

    records = []
    manifest_lines = ["id\tfile_name\twidth\theight\tduration_sec\tgt_jumps\tis_ijrc\tathlete_group\tnotes"]
    for idx, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("\t")
        vid_id, fname, w, h, pose_rel, wav_rel, dur = parts[:7]
        if fname not in gt_map:
            continue
        gt, is_ijrc, notes = gt_map[fname]
        ts, feats = extract_20ch_from_pose_tsv(ds_dir / pose_rel, ds_dir / wav_rel, int(w), int(h), has_world_3d=True)
        if len(ts) == 0:
            continue
        records.append({"name": fname, "ts": ts, "feats": feats, "gt_jumps": gt, "is_ijrc": is_ijrc, "has_3d": 1})
        athlete_group = groups.get(fname, "")
        manifest_lines.append(f"{vid_id}\t{fname}\t{w}\t{h}\t{dur}\t{gt}\t{is_ijrc}\t{athlete_group}\t{notes}")

        if args.mixed_backbone:
            mlkit_tsv = mlkit_poses_dir / f"{Path(pose_rel).stem}.tsv"
            if mlkit_tsv.exists():
                ml_ts, ml_feats = extract_20ch_from_pose_tsv(
                    mlkit_tsv, ds_dir / wav_rel, int(w), int(h), has_world_3d=False
                )
            else:
                ml_ts, ml_feats = ts, synthesize_mlkit_domain_features(ts, feats, seed=42 + idx)
            if len(ml_ts) > 0:
                records.append({
                    "name": f"{fname}#mlkit",
                    "ts": ml_ts,
                    "feats": ml_feats,
                    "gt_jumps": gt,
                    "is_ijrc": is_ijrc,
                    "has_3d": 0,
                })

    write_features_v18_jvxbin(Path(args.out_bin), records)
    Path(args.out_manifest).write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    size_mb = Path(args.out_bin).stat().st_size / (1024 * 1024)
    total_frames = sum(len(r["ts"]) for r in records)
    print(f"Wrote {args.out_bin} ({size_mb:.2f} MB): {len(records)} videos, {total_frames} frames, {NUM_CHANNELS} channels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

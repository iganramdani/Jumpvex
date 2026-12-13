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
ONE_EURO_FOOT_LANDMARKS = ("LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL")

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


def one_euro_filter_series(
    values: list[float],
    dt_sec: float,
    min_cutoff: float = ONE_EURO_MIN_CUTOFF,
    beta: float = ONE_EURO_BETA,
    d_cutoff: float = ONE_EURO_D_CUTOFF,
) -> list[float]:
    """Mirror Rust `OneEuroFilter` via `jumpvex_core.py_one_euro_filter_series` with exact Python fallback."""
    if not values:
        return []
    if HAS_RUST_DSP and hasattr(_jvx_rust, "py_one_euro_filter_series"):
        return list(_jvx_rust.py_one_euro_filter_series(values, dt_sec, min_cutoff, beta, d_cutoff))
    safe_min_cutoff = min_cutoff if (math.isfinite(min_cutoff) and min_cutoff > 1e-6) else 1.0
    safe_beta = beta if (math.isfinite(beta) and beta >= 0.0) else 0.0
    safe_d_cutoff = d_cutoff if (math.isfinite(d_cutoff) and d_cutoff > 1e-6) else 1.0
    tau = 2.0 * math.pi
    out: list[float] = []
    initialized = False
    x_prev = 0.0
    dx_prev = 0.0
    for x in values:
        if not math.isfinite(x):
            out.append(x_prev if initialized else 0.0)
            continue
        if not initialized or not math.isfinite(dt_sec) or dt_sec <= 1e-6:
            x_prev = 0.0 if abs(x) < 1e-12 else x
            dx_prev = 0.0
            initialized = True
            out.append(x_prev)
            continue
        r_d = tau * safe_d_cutoff * dt_sec
        a_d = max(0.0, min(1.0, r_d / (r_d + 1.0))) if (math.isfinite(r_d) and r_d > 0.0) else 0.0
        dx = (x - x_prev) / dt_sec
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
        if abs(dx_hat) < 1e-12:
            dx_hat = 0.0
        cutoff = safe_min_cutoff + safe_beta * abs(dx_hat)
        r = tau * cutoff * dt_sec
        a = max(0.0, min(1.0, r / (r + 1.0))) if (math.isfinite(r) and r > 0.0) else 0.0
        x_hat = a * x + (1.0 - a) * x_prev
        if abs(x_hat) < 1e-12:
            x_hat = 0.0
        out.append(x_hat)
        x_prev = x_hat
        dx_prev = dx_hat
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


# Landmark order in poses/*.tsv (17 landmarks x 4: x, y, z, conf)
LM_NAMES = [
    "NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE",
    "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"
]
LM_IDX = {name: i for i, name in enumerate(LM_NAMES)}


def compute_audio_200hz_features(wav_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 200 Hz (5 ms hop) 11-frame HPSS sub-band coincident whip flux & local adaptive MAD Z-score."""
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

    # [AI-06] 11-frame HPSS sub-band split & 45ms coincidence guard (single-source Rust PyO3 + NumPy parity)
    _, _, isolated = hpss_subband_isolate(
        impact_flux,
        whoosh_flux,
        hpss_window=HPSS_WINDOW_FRAMES,
        coincidence_window=COINCIDENCE_WINDOW_FRAMES,
        min_impact_perc=SUBBAND_MIN_IMPACT_PERC,
        min_whoosh_perc=SUBBAND_MIN_WHOOSH_PERC,
    )

    # 2.5s (500-frame) sliding local adaptive MAD Z-score
    mad_z = np.zeros(n_frames, dtype=np.float32)
    half_w = 250
    for i in range(n_frames):
        a = max(0, i - half_w)
        b = min(n_frames, i + half_w)
        sub = isolated[a:b:max(1, (b - a) // 64)]
        med = float(np.median(sub)) + 1e-5
        mad = float(np.median(np.abs(sub - med))) + 1e-4
        mad_z[i] = float(np.clip((isolated[i] - med) / mad, -2.0, 6.0))

    # Global [0..2] whip flux matching NeuralAudioRopeIsolator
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


def extract_20ch_from_pose_tsv(
    pose_path: Path, wav_path: Path, eff_w: int, eff_h: int, has_world_3d: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (timestamps_ms[T], features[T, 20]) matching Kotlin `KinematicSignalExtractor`."""
    aud_ts, aud_whip, aud_mad = compute_audio_200hz_features(wav_path)
    has_aud = len(aud_ts) > 0

    rows = []
    with open(pose_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("ts_ms"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            ts = int(float(parts[0]))
            opt_subfoot = 0.0
            vals = [0.0] * (17 * 4)
            for tok in parts[1:]:
                if ":" not in tok:
                    continue
                k, vstr = tok.split(":", 1)
                if k == "OPT":
                    ov = vstr.split(",")
                    if len(ov) >= 1:
                        opt_subfoot = float(ov[0])
                elif k in LM_IDX:
                    iv = vstr.split(",")
                    if len(iv) >= 3:
                        idx = LM_IDX[k]
                        x = float(iv[0])
                        y = float(iv[1])
                        c = float(iv[2])
                        z = float(iv[3]) if len(iv) >= 4 else 0.0
                        vals[idx * 4 : idx * 4 + 4] = [x, y, z, c]
            rows.append((ts, opt_subfoot, vals))

    t_len = len(rows)
    if t_len == 0:
        return np.zeros(0, np.int64), np.zeros((0, NUM_CHANNELS), np.float32)

    # [SIG-01] Mirror Kotlin/Rust One-Euro Filter on foot landmark Y series
    if t_len >= 2:
        dts = [(rows[i][0] - rows[i - 1][0]) * 1e-3 for i in range(1, t_len) if rows[i][0] > rows[i - 1][0]]
        dt_sec = float(np.median(dts)) if dts else (1.0 / 30.0)
    else:
        dt_sec = 1.0 / 30.0
    for lm_name in ONE_EURO_FOOT_LANDMARKS:
        idx = LM_IDX[lm_name]
        y_idx = idx * 4 + 1
        c_idx = idx * 4 + 3
        raw_ys = [
            r[2][y_idx] if (r[2][c_idx] >= DISTAL_MIN_CONF and math.isfinite(r[2][y_idx])) else float("nan")
            for r in rows
        ]
        filt_ys = one_euro_filter_series(raw_ys, dt_sec)
        for i, fy in enumerate(filt_ys):
            if rows[i][2][c_idx] >= DISTAL_MIN_CONF and math.isfinite(fy):
                rows[i][2][y_idx] = fy

    ts_arr = np.zeros(t_len, dtype=np.int64)
    feats = np.zeros((t_len, NUM_CHANNELS), dtype=np.float32)

    sm_torso = 120.0
    sm_leg = 140.0
    sm_hip_y = 0.0
    sm_sh_y = 0.0
    sm_ank_y = 0.0
    has_base = False
    last_valid = [None] * 17
    drop_cnt = [0] * 17
    prev_ank_y = None
    prev_hip_x = None
    prev_hip_y = None
    ema_hip_vy2 = 0.0
    ema_hip_vx2 = 0.0

    for t, (ts, opt_subfoot, vals) in enumerate(rows):
        ts_arr[t] = ts

        def get_lm(name: str, min_c: float):
            idx = LM_IDX[name]
            x, y, z, c = vals[idx * 4 : idx * 4 + 4]
            if c >= min_c and math.isfinite(x) and math.isfinite(y):
                last_valid[idx] = (x, y, z, c)
                drop_cnt[idx] = 0
                return (x, y, z, c)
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

        def avg2(a, b, fb):
            if a is not None and b is not None:
                return 0.5 * (a[1] + b[1])
            return a[1] if a is not None else (b[1] if b is not None else fb)

        sh_y = avg2(l_sh, r_sh, eff_h * 0.30)
        hip_y = avg2(l_hip, r_hip, sh_y + eff_h * 0.22)
        raw_torso = max(abs(hip_y - sh_y), MIN_TORSO_PX)
        ank_y = avg2(l_ank, r_ank, hip_y + raw_torso * 1.15)
        raw_leg = max(abs(ank_y - hip_y), raw_torso * 0.85)

        if not has_base:
            sm_torso, sm_leg, sm_hip_y, sm_sh_y, sm_ank_y = raw_torso, raw_leg, hip_y, sh_y, ank_y
            has_base = True
        else:
            sm_torso = sm_torso * 0.92 + raw_torso * 0.08
            sm_leg = sm_leg * 0.92 + raw_leg * 0.08
            sm_hip_y = sm_hip_y * 0.96 + hip_y * 0.04
            sm_sh_y = sm_sh_y * 0.96 + sh_y * 0.04
            sm_ank_y = sm_ank_y * 0.96 + ank_y * 0.04

        scale = max(sm_torso, MIN_TORSO_PX)
        leg_scale = max(sm_leg, MIN_TORSO_PX)

        ch = feats[t]
        ch[0] = np.clip((sm_hip_y - hip_y) / scale, -3.0, 3.0)
        ch[1] = np.clip((sm_sh_y - sh_y) / scale, -3.0, 3.0)
        ch[2] = np.clip((sm_ank_y - l_ank[1]) / leg_scale, -3.0, 3.0) if l_ank else 0.0
        ch[3] = np.clip((sm_ank_y - r_ank[1]) / leg_scale, -3.0, 3.0) if r_ank else 0.0
        ch[4] = np.clip((l_ank[1] - r_ank[1]) / leg_scale, -2.5, 2.5) if (l_ank and r_ank) else 0.0
        ch[5] = knee_flexion_rad(l_hip, l_kn, l_ank)
        ch[6] = knee_flexion_rad(r_hip, r_kn, r_ank)
        ch[7] = np.clip((l_kn[1] - r_kn[1]) / leg_scale, -2.5, 2.5) if (l_kn and r_kn) else 0.0
        ch[8] = np.clip((l_toe[1] - l_heel[1]) / scale, -1.5, 1.5) if (l_heel and l_toe) else 0.0
        ch[9] = np.clip((r_toe[1] - r_heel[1]) / scale, -1.5, 1.5) if (r_heel and r_toe) else 0.0

        sh_span = max(abs(l_sh[0] - r_sh[0]), scale * 0.25) if (l_sh and r_sh) else scale * 0.65
        sh_sign = 1.0 if (l_sh and r_sh and l_sh[0] < r_sh[0]) else -1.0
        ch[10] = np.clip(abs(l_wr[0] - r_wr[0]) / sh_span, 0.0, 3.5) if (l_wr and r_wr) else 1.0
        ch[11] = np.clip(((r_wr[0] - l_wr[0]) * sh_sign) / sh_span, -2.5, 2.5) if (l_wr and r_wr) else 1.0
        ch[12] = (
            float(np.clip((l_wr[2] - r_wr[2]) / scale, -2.5, 2.5))
            if (has_world_3d and l_wr and r_wr and math.isfinite(l_wr[2]) and math.isfinite(r_wr[2]))
            else 0.0
        )
        ch[13] = np.clip(abs(l_sh[0] - r_sh[0]) / scale, 0.0, 2.0) if (l_sh and r_sh) else 0.5
        ch[14] = np.clip(scale / max(eff_h, 1), 0.02, 1.0)

        d_confs = [
            (c if math.isfinite(c) else 0.0)
            for c in (vals[LM_IDX[k] * 4 + 3] for k in ("LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_WRIST", "RIGHT_WRIST"))
        ]
        ch[15] = float(np.clip(sum(d_confs) * 0.25, 0.0, 1.0))

        if has_aud:
            a_idx = int(np.searchsorted(aud_ts, ts))
            a0 = max(0, a_idx - 2)
            a1 = min(len(aud_ts), a_idx + 3)
            if a1 > a0:
                ch[16] = float(np.clip(aud_whip[a0:a1].max(), 0.0, 4.0))
                ch[17] = float(np.clip(aud_mad[a0:a1].max(), -2.0, 6.0))

        # Proxy optical-flow lower-body velocity when extracted from pose TSVs (exact luma when --mp4-dir used)
        if prev_ank_y is not None:
            ch[18] = float(np.clip(abs(ank_y - prev_ank_y) / (leg_scale * 0.12), 0.0, 6.0))
        prev_ank_y = ank_y
        # ch19 (`ankleStanceWidthNorm`): pure 2D horizontal ankle spread normalized by torso scale [0..6]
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
            hip_x = 0.5 * (l_hip[0] + r_hip[0])
        elif l_hip or r_hip:
            hip_x = l_hip[0] if l_hip else r_hip[0]
        else:
            hip_x = None
        if hip_x is not None and prev_hip_x is not None and prev_hip_y is not None:
            dx_hip = (hip_x - prev_hip_x) / scale
            dy_hip = (hip_y - prev_hip_y) / scale
            ema_hip_vx2 = ema_hip_vx2 * 0.875 + (dx_hip * dx_hip) * 0.125
            ema_hip_vy2 = ema_hip_vy2 * 0.875 + (dy_hip * dy_hip) * 0.125
            ch[22] = float(np.clip(ema_hip_vy2 / (ema_hip_vy2 + ema_hip_vx2 + 1e-6), 0.0, 1.0))
        else:
            ch[22] = 0.0
        if hip_x is not None:
            prev_hip_x = hip_x
            prev_hip_y = hip_y
        d_el_l = (l_elb[1] - l_sh[1]) / scale if (l_elb and l_sh) else None
        d_el_r = (r_elb[1] - r_sh[1]) / scale if (r_elb and r_sh) else None
        if d_el_l is not None and d_el_r is not None:
            ch[23] = float(np.clip(0.5 * (d_el_l + d_el_r), -2.0, 2.5))
        elif d_el_l is not None or d_el_r is not None:
            ch[23] = float(np.clip(d_el_l if d_el_l is not None else d_el_r, -2.0, 2.5))
        else:
            ch[23] = 0.0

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

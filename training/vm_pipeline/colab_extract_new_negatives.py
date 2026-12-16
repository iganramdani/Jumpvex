#!/usr/bin/env python3
"""
Mobile-Safe Google Colab Extractor for New Hard-Negative MP4 Videos (Jumpvex Wave 18+).

Scans a Google Drive directory (with followlinks=True for Drive shortcuts) for MP4 files
not yet present in `training/dataset/manifest_all.tsv` or `manifest_holdout20.tsv`, extracts:
  1. `poses/<safe_stem>.tsv` in 1:1 Jumpvex 17-landmark format (MediaPipe Pose Landmarker Heavy)
  2. `wavs/<safe_stem>.wav` (16 kHz mono 16-bit PCM via ffmpeg; silent fallback if no audio track)
  3. Automatic 2-person ID-switch & pose-stability audit (`extraction_audit.json`)
  4. Atomic per-video checkpointing + `--resume` + `--zip-out` for crash-proof mobile Colab runs.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import wave
import zipfile
from pathlib import Path

LM_SPEC = [
    ("NOSE", 0),
    ("LEFT_SHOULDER", 11),
    ("RIGHT_SHOULDER", 12),
    ("LEFT_ELBOW", 13),
    ("RIGHT_ELBOW", 14),
    ("LEFT_WRIST", 15),
    ("RIGHT_WRIST", 16),
    ("LEFT_HIP", 23),
    ("RIGHT_HIP", 24),
    ("LEFT_KNEE", 25),
    ("RIGHT_KNEE", 26),
    ("LEFT_ANKLE", 27),
    ("RIGHT_ANKLE", 28),
    ("LEFT_HEEL", 29),
    ("RIGHT_HEEL", 30),
    ("LEFT_FOOT_INDEX", 31),
    ("RIGHT_FOOT_INDEX", 32),
]

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)


def sanitize_stem(name: str) -> str:
    stem = Path(name).stem
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    if len(clean) > 64:
        clean = clean[:48] + "_" + clean[-12:]
    return clean or "neg_clip"


def load_known_filenames(dataset_dir: Path) -> set[str]:
    known: set[str] = set()
    for fname in ("manifest_all.tsv", "manifest_holdout20.tsv", "manifest64.tsv"):
        p = dataset_dir / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 1 and parts[0].strip():
                known.add(sanitize_stem(parts[0].strip()).lower())
            if len(parts) >= 2 and parts[1].strip():
                raw_fn = parts[1].strip()
                known.add(raw_fn.lower())
                known.add(sanitize_stem(raw_fn).lower())
    return known


def discover_mp4s(mp4_dir: Path, known_names: set[str]) -> list[Path]:
    found: list[Path] = []
    seen_real: set[str] = set()
    for root, _, files in os.walk(mp4_dir, followlinks=True):
        for fname in sorted(files):
            if not fname.lower().endswith(".mp4"):
                continue
            if fname.lower() in known_names or sanitize_stem(fname).lower() in known_names:
                continue
            fpath = Path(root) / fname
            real_key = os.path.realpath(str(fpath))
            if real_key in seen_real:
                continue
            seen_real.add(real_key)
            found.append(fpath)
    found.sort(key=lambda p: p.as_posix())
    return found


def ensure_pose_model(model_path: Path) -> Path:
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_suffix(".task.tmp")
    print(f"[MODEL] Downloading pose_landmarker_heavy.task to {model_path} ...", flush=True)
    urllib.request.urlretrieve(POSE_MODEL_URL, str(tmp))
    os.replace(str(tmp), str(model_path))
    return model_path


def extract_wav_16k_mono(mp4_path: Path, wav_out: Path, duration_s: float) -> bool:
    tmp_wav = wav_out.with_suffix(".wav.tmp")
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(mp4_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
        os.replace(str(tmp_wav), str(wav_out))
        return True
    if tmp_wav.exists():
        tmp_wav.unlink()
    # Fallback: write silent 16 kHz mono WAV matching video duration
    n_samples = max(16000, int(round(max(duration_s, 1.0) * 16000.0)))
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * n_samples)
    os.replace(str(tmp_wav), str(wav_out))
    return False


def extract_video(mp4_path: Path, safe_stem: str, poses_dir: Path, wavs_dir: Path, model_path: Path) -> dict:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps) or fps <= 1.0 or fps > 240.0:
        fps = 30.0

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    tsv_lines: list[str] = []
    total_frames = 0
    detected_frames = 0
    distal_confs: list[float] = []
    hip_jumps = 0
    prev_hip_xy = None
    last_ts_ms = -1

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            ts_ms = int(round(cap.get(cv2.CAP_PROP_POS_MSEC)))
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + max(1, int(round(1000.0 / fps)))
            last_ts_ms = ts_ms
            total_frames += 1

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_img, ts_ms)
            if not result.pose_landmarks:
                continue

            lms = result.pose_landmarks[0]
            detected_frames += 1
            tokens = [str(ts_ms)]
            for lm_name, lm_idx in LM_SPEC:
                lm = lms[lm_idx]
                x_px = lm.x * width
                y_px = lm.y * height
                z_px = lm.z * width
                vis = float(getattr(lm, "visibility", 0.0) or 0.0)
                tokens.append(f"{lm_name}:{x_px:.2f},{y_px:.2f},{vis:.3f},{z_px:.2f}")
            tsv_lines.append("\t".join(tokens))

            # Stability audit: detect sudden hip teleportation (>0.35 * torso_scale per frame)
            l_sh, r_sh = lms[11], lms[12]
            l_hip, r_hip = lms[23], lms[24]
            l_ank, r_ank = lms[27], lms[28]
            l_wri, r_wri = lms[15], lms[16]
            distal_confs.append(
                0.25 * (
                    float(getattr(l_ank, "visibility", 0.0) or 0.0)
                    + float(getattr(r_ank, "visibility", 0.0) or 0.0)
                    + float(getattr(l_wri, "visibility", 0.0) or 0.0)
                    + float(getattr(r_wri, "visibility", 0.0) or 0.0)
                )
            )
            sh_y = 0.5 * (l_sh.y + r_sh.y) * height
            hip_x = 0.5 * (l_hip.x + r_hip.x) * width
            hip_y = 0.5 * (l_hip.y + r_hip.y) * height
            torso_px = max(24.0, abs(hip_y - sh_y))
            if prev_hip_xy is not None:
                step_px = math.hypot(hip_x - prev_hip_xy[0], hip_y - prev_hip_xy[1])
                if step_px > 0.35 * torso_px:
                    hip_jumps += 1
            prev_hip_xy = (hip_x, hip_y)

    cap.release()
    duration_s = max(0.0, last_ts_ms / 1000.0) if last_ts_ms > 0 else (total_frames / fps)

    tsv_out = poses_dir / f"{safe_stem}.tsv"
    tsv_tmp = tsv_out.with_suffix(".tsv.tmp")
    tsv_tmp.write_text("\n".join(tsv_lines) + ("\n" if tsv_lines else ""), encoding="utf-8")
    os.replace(str(tsv_tmp), str(tsv_out))

    wav_out = wavs_dir / f"{safe_stem}.wav"
    has_audio = extract_wav_16k_mono(mp4_path, wav_out, duration_s)

    valid_ratio = (detected_frames / total_frames) if total_frames > 0 else 0.0
    mean_distal = (sum(distal_confs) / len(distal_confs)) if distal_confs else 0.0
    hip_jump_rate = (hip_jumps / max(1, detected_frames - 1)) if detected_frames > 1 else 0.0

    if valid_ratio < 0.70 or mean_distal < 0.45:
        verdict = "WARN_LOW_POSE_CONF"
    elif hip_jump_rate > 0.03:
        verdict = "WARN_MULTI_PERSON_SWITCH"
    else:
        verdict = "CLEAN"

    return {
        "orig_filename": mp4_path.name,
        "safe_stem": safe_stem,
        "safe_filename": f"{safe_stem}.mp4",
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "duration_s": round(duration_s, 2),
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "valid_ratio": round(valid_ratio, 4),
        "mean_distal_conf": round(mean_distal, 4),
        "hip_jumps": hip_jumps,
        "hip_jump_rate": round(hip_jump_rate, 4),
        "has_audio": has_audio,
        "verdict": verdict,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mobile-safe Colab extractor for new Jumpvex negative MP4s")
    parser.add_argument("--mp4-dir", required=True, help="Google Drive folder containing Suffle Negative MP4s")
    parser.add_argument("--dataset-dir", default="training/dataset", help="Repo dataset dir for dedup/holdout check")
    parser.add_argument("--checkpoint-dir", required=True, help="Persistent Drive folder for atomic checkpoints")
    parser.add_argument("--zip-out", required=True, help="Output zip path on Google Drive")
    parser.add_argument("--model-path", default="/content/pose_landmarker_heavy.task")
    parser.add_argument("--resume", action="store_true", help="Skip already extracted videos in checkpoint-dir")
    args = parser.parse_args()

    mp4_dir = Path(args.mp4_dir)
    dataset_dir = Path(args.dataset_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    poses_dir = ckpt_dir / "poses"
    wavs_dir = ckpt_dir / "wavs"
    poses_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = ckpt_dir / "extraction_audit.json"
    ledger: dict[str, dict] = {}
    if args.resume and ledger_path.exists():
        try:
            loaded = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ledger = loaded
            else:
                print(
                    f"[WARN] Ledger {ledger_path} is not a JSON object; starting with empty ledger.",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:
            print(
                f"[WARN] Failed to parse ledger {ledger_path}: {exc}. Backing up corrupt file and starting fresh.",
                file=sys.stderr,
                flush=True,
            )
            try:
                shutil.copy2(str(ledger_path), str(ledger_path.with_suffix(".json.corrupt")))
            except Exception as bak_exc:
                print(f"[WARN] Could not back up corrupt ledger: {bak_exc}", file=sys.stderr, flush=True)
            ledger = {}

    known = load_known_filenames(dataset_dir)
    candidates = discover_mp4s(mp4_dir, known)
    print(f"[SCAN] Found {len(candidates)} new MP4 video(s) in {mp4_dir} (skipped {len(known)} known).", flush=True)
    if not candidates:
        print("[DONE] No new videos to extract.", flush=True)
        return 0

    model_path = ensure_pose_model(Path(args.model_path))
    used_stems: set[str] = {v["safe_stem"] for v in ledger.values() if "safe_stem" in v}

    for idx, mp4_path in enumerate(candidates, 1):
        try:
            key = mp4_path.relative_to(mp4_dir).as_posix()
        except ValueError:
            key = mp4_path.name
        existing_rec = ledger.get(key) or (ledger.get(mp4_path.name) if args.resume else None)
        if args.resume and existing_rec is not None:
            st = existing_rec["safe_stem"]
            if (poses_dir / f"{st}.tsv").exists() and (wavs_dir / f"{st}.wav").exists():
                print(f"[{idx}/{len(candidates)}] [RESUME-SKIP] {key} ({existing_rec['verdict']})", flush=True)
                continue

        base_stem = sanitize_stem(mp4_path.name)
        safe_stem = base_stem
        suffix = 2
        while safe_stem in used_stems:
            safe_stem = f"{base_stem}_{suffix}"
            suffix += 1
        used_stems.add(safe_stem)

        print(f"[{idx}/{len(candidates)}] Extracting {key} -> {safe_stem} ...", flush=True)
        rec = extract_video(mp4_path, safe_stem, poses_dir, wavs_dir, model_path)
        rec["rel_path"] = key
        ledger[key] = rec
        tmp_ledger = ledger_path.with_suffix(".json.tmp")
        tmp_ledger.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(str(tmp_ledger), str(ledger_path))
        print(
            f"   -> {rec['verdict']} | {rec['width']}x{rec['height']} {rec['duration_s']}s "
            f"| valid={rec['valid_ratio']:.2%} distal={rec['mean_distal_conf']:.2f} "
            f"hip_jumps={rec['hip_jumps']} ({rec['hip_jump_rate']:.2%})",
            flush=True,
        )

    # Write manifest_new_negatives.tsv (excluding WARN verdicts) + pack zip atomically
    excluded_verdicts = {"WARN_LOW_POSE_CONF", "WARN_MULTI_PERSON_SWITCH"}
    manifest_lines = []
    for key in sorted(ledger):
        r = ledger[key]
        if r.get("verdict") in excluded_verdicts:
            continue
        st = r["safe_stem"]
        manifest_lines.append(
            f"{st}\t{r['safe_filename']}\t{r['width']}\t{r['height']}\tposes/{st}.tsv\twavs/{st}.wav\t{r['duration_s']:.2f}"
        )
    manifest_out = ckpt_dir / "manifest_new_negatives.tsv"
    manifest_tmp = manifest_out.with_suffix(".tsv.tmp")
    manifest_tmp.write_text(("\n".join(manifest_lines) + "\n") if manifest_lines else "", encoding="utf-8")
    os.replace(str(manifest_tmp), str(manifest_out))

    zip_out = Path(args.zip_out)
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    zip_tmp = zip_out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(str(zip_tmp), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(str(ledger_path), "extraction_audit.json")
        zf.write(str(manifest_out), "manifest_new_negatives.tsv")
        for r in ledger.values():
            st = r["safe_stem"]
            p_tsv = poses_dir / f"{st}.tsv"
            p_wav = wavs_dir / f"{st}.wav"
            if p_tsv.exists():
                zf.write(str(p_tsv), f"poses/{st}.tsv")
            if p_wav.exists():
                zf.write(str(p_wav), f"wavs/{st}.wav")
    os.replace(str(zip_tmp), str(zip_out))

    n_clean = sum(1 for r in ledger.values() if r["verdict"] == "CLEAN")
    print(f"\n[COMPLETE] Packed {len(ledger)} videos ({n_clean} CLEAN) -> {zip_out} ({zip_out.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

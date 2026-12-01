<div align="center">

# 📦 Jumpvex 64-Real-Video Dataset (`training/dataset/`)

[![Videos: 64](https://img.shields.io/badge/Real_Videos-64_Verified-2EE59D?style=for-the-badge)](../../ground_truth_all_videos.csv)
[![Frames: 53,785](https://img.shields.io/badge/Frames-53%2C785-38BDF8?style=for-the-badge)](../README.md)
[![v18 Binary Cache](https://img.shields.io/badge/JVX8_Dataset-20--Ch_(4.4_MB)-EE4C2C?style=for-the-badge)](../README.md)

**[← Training Hub](../README.md)** • **[📐 Design Docs](../../docs/designs/SITEMAP.md)** • **[🏠 Root Repo](../../README.md)**

</div>

---

## 📋 Dataset Inventory

| Artifact | Size | Description |
| :--- | :---: | :--- |
| **`features_v18.jvxbin`** | `4.4 MB` | Pre-extracted little-endian v18 binary feature dataset (all 64 videos, `52,680` active frames × `20` canonical biomechanical + HPSS/optical features). Used by `training/vm_pipeline/train_v18.py` and JVM CI benchmarks. |
| **`manifest64.tsv`** | `7 KB` | Tab-separated index mapping all 64 videos to dimensions, FPS, pose `.tsv`, and `.wav` paths. |
| **`poses/*.tsv`** | `35 MB` | 64 per-frame 17-landmark pose streams (`ts_ms`, optical signals, and canonical coordinates) extracted from real jump rope & IJRC videos. |
| **`wavs/*.wav`** | `55 MB` | 63 mono 16 kHz PCM audio tracks used for 200 Hz Harmonic-Percussive Spectral Separation (HPSS) and 2.5 s local adaptive MAD. |
| **[`../../ground_truth_all_videos.csv`](../../ground_truth_all_videos.csv)** | `5 KB` | Human-verified ground-truth jump/step counts (`3,767` total jumps across 64 videos, including official IJRC 30s Speed Sprint). |

---

## 🧬 20-Channel Canonical Feature Vector Schema (`KinematicSignalExtractor.kt`)

| Channel(s) | Signal Domain | Description |
| :---: | :--- | :--- |
| **`0 – 4`** | Vertical & Leg Biomechanics | Torso-normalized hip AC lift, hip velocity, ankle lift, ankle velocity, and left/right ankle alternation. |
| **`5 – 9`** | Knee & Foot-Triangle | Left/right knee flexion angles, knee vertical asymmetry, and left/right foot-triangle pitch (`HEEL`–`FOOT_INDEX`). |
| **`10 – 13`** | Upper-Body & Camera Yaw | Wrist span ratio, signed wrist crossing (`Criss-Cross` / `Side Swing`), torso-normalized Z delta, and shoulder yaw ratio (`45°` diagonal support). |
| **`14 – 15`** | Framing & Confidence | Torso scale stability and mean distal landmark confidence (`DISTAL_MIN_CONF = 0.40f`). |
| **`16 – 19`** | Audio HPSS & Optical Rope | 200 Hz HPSS clean whip flux, 2.5 s local adaptive MAD Z-score, knee-to-ankle optical energy, and sub-foot cable streak energy. |

---

## 🔒 Zero-Leakage Training & Benchmark Protocol

- All 64 real videos are verified by [`RealVideosBenchmarkTest.kt`](../../app/src/test/java/com/jumpropeai/benchmark/RealVideosBenchmarkTest.kt) (Heavy v18: **`99.60%` VolAcc @ `56.7 µs/frame`** vs Heavy v17: `98.99%` VolAcc @ `74.1 µs/frame`).
- Want to help expand this dataset? Share your diagnostic `.ZIP` logs or real-world videos via [Submit Calibration CSV](https://github.com/iganramdani/Jumpvex/issues/new?template=calibration_contribution.yml)!

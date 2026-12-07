<div align="center">

# 📦 Jumpvex 115-Real-Video Dataset (`training/dataset/`)

[![Videos: 115](https://img.shields.io/badge/Real_Videos-115_(64_Verified_+_51_New)-2EE59D?style=for-the-badge)](./manifest_all.tsv)
[![Frames: 90,769](https://img.shields.io/badge/Frames-90%2C769-38BDF8?style=for-the-badge)](../README.md)
[![v18 Binary Cache](https://img.shields.io/badge/JVX8_Dataset-20--Ch_(7.62_MB)-EE4C2C?style=for-the-badge)](../README.md)

**[← Training Hub](../README.md)** • **[📐 Design Docs](../../docs/designs/SITEMAP.md)** • **[🏠 Root Repo](../../README.md)**

</div>

---

## 📋 Dataset Inventory

### AI-08 reviewed training annotations

Copy `verified_groups.template.csv` and `intervals.template.csv` to working CSV files.
The templates contain headers and require reviewed entries before validation.
Use exact training filenames from `manifest_all.tsv` and stable athlete/source group IDs.
Assign clips from the same athlete or source session to the same group.
The extractor shares each group with its `#mlkit` feature variant through `--verified-groups`.

Intervals use source-video milliseconds and half-open `[start_ms, end_ms)` boundaries.
Use `active` for reviewed workout segments and `negative` for reviewed zero-jump segments.
Record the annotator in `reviewer`. Include only inspected intervals and leave unknown
segments unannotated. Hold-out videos are reserved for release evaluation.

```bash
python3 training/vm_pipeline/validate_annotations.py \
  --groups training/dataset/verified_groups.csv \
  --intervals training/dataset/intervals.csv
```

Validation reports coverage and rejects unknown videos, missing groups, invalid times,
overlaps, empty inputs and annotations without negative intervals. Manual review establishes
label correctness. Group splitting, mining and retraining still require pipeline integration.

`verified_zero_jump_sources.csv` records source-level corrections when visual review
disproves a teacher pseudo count. `train_v18.py` applies these corrections to training
records (including `#mlkit` variants) before generating targets and masks any
cached Studio teacher probabilities for those windows during Live training.
The original feature cache and pseudo-label CSV retain their historical values
for provenance.

| Artifact | Size | Description |
| :--- | :---: | :--- |
| **`features_v18.jvxbin`** | `7.62 MB` | Pre-extracted little-endian v18 binary feature dataset (all **115 videos**, **`90,769` active frames** × `20` canonical biomechanical + HPSS/optical features). Used by `training/vm_pipeline/train_v18.py` and JVM CI benchmarks. |
| **`manifest_all.tsv`** / **`manifest_v18.tsv`** | `17 KB` | Tab-separated index mapping all **115 real videos** (`64` official benchmark + `51` newly uploaded JumpRope Test clips) to dimensions, pose `.tsv`, `.wav`, and labels. |
| **`manifest64.tsv`** | `7 KB` | Frozen 64-video official benchmark index (`3,767` human-verified jumps/steps). |
| **`poses/*.tsv`** | `~62 MB` | 115 per-frame 17-landmark BlazePose streams (`ts_ms` and canonical coordinates) extracted from real jump rope & IJRC videos. |
| **`wavs/*.wav`** | `~97 MB` | 113 mono 16 kHz PCM audio tracks used for 200 Hz Harmonic-Percussive Spectral Separation (HPSS) and 2.5 s local adaptive MAD. |
| **[`ground_truth_all_videos.csv`](./ground_truth_all_videos.csv)** / **[`ground_truth_all_videos.json`](./ground_truth_all_videos.json)** | `5 KB` | Official 64-video human-verified ground-truth counts (`3,767` total jumps, including IJRC 30s Speed Sprint). |
| **`ground_truth_new51_pseudo.csv`** | `5 KB` | Labels for the 51 newly added videos (`2,124` jumps: manual counts `95` & `79` for the 2 new IJRC sprints + Heavy v18 Dual-Tier teacher labels for the remaining 49 clips). |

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

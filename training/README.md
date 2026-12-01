# Jumpvex AI Engine v18 — VM-Only Training & Benchmark Pipeline

On-phone Termux and Pure Rust smartphone training have been retired. All feature extraction, PyTorch model training, and cross-runtime verification run exclusively on a Linux VM (`training/vm_pipeline/`).

## Pipeline Stages

1. **Install pinned dependencies:**
   ```bash
   pip install -r training/vm_pipeline/requirements.txt
   ```
2. **Sync raw MP4s from Google Drive (`JumpRope Test` / IJRC Speed clips):**
   ```bash
   python3 training/vm_pipeline/sync_drive.py
   ```
3. **Extract canonical 20-channel `FeatureFrame` binary cache (`training/dataset/features_v18.jvxbin` + `manifest_v18.tsv`):**
   ```bash
   python3 training/vm_pipeline/extract_poses.py
   ```
4. **Train Live Causal MS-TCN (`JVX8`) & Studio Bidirectional BiGRU + MS-TCN (`ONNX`):**
   ```bash
   python3 training/vm_pipeline/train_v18.py --epochs 18
   ```
5. **Verify `JVX8` schema hash & `ONNX` golden-vector parity (`atol <= 1e-4`):**
   ```bash
   python3 training/vm_pipeline/export_and_verify.py --check
   ```

## Exported Artifacts
- `app/src/main/assets/models/live_causal_v18.jvxmodel` — Pure-Kotlin Zero-GC `JVX8` Causal MS-TCN (`99.68%` LiveVolAcc on 64-video training evaluation).
- `app/src/main/assets/models/studio_temporal_v18.onnx` — Ephemeral Video Studio ONNX Bidirectional BiGRU + MS-TCN (`98.25%` StudioVolAcc standalone; **`99.60%` VolAcc @ `56.7 µs/frame`** integrated in Heavy VAR v18 vs `98.99%` @ `74.1 µs/frame` in Heavy v17).
- `app/src/test/resources/golden_vectors_v18.json` — Cross-runtime parity vectors verified by `Jvx8AndOnnxParityTest`.
- `training/dataset/features_v18.jvxbin` — Compact 20-channel binary dataset enabling unskipped JVM CI benchmarks.

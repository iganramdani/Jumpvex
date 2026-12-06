# Jumpvex Engine v19 — Compact State Memory
- Active Phase: Fase 2 — Ekstraksi Fitur, Rust DSP & Model v19 (Fase 1 code complete; [AI-04] awaits 15-20 new videos)
- Last Committed ID: [AI-06] — Zero-GC Rust 11-frame HPSS sub-band audio split (60–250 Hz vs 2.5–8 kHz) & coincidence guard
- Next Pending ID: [AI-01] — Keypoint Dropout & Negative-Class Augmentation (`training/vm_pipeline/train_v18.py`)
- Completed IDs: [SIG-02], [AI-03], [SIG-04], [SIG-01], [CAM-02], [AI-02], [AI-06]
- In-Progress IDs: [UI-02] (Glanceability, Audio Form Coaching & Thermal Secondary Render Throttling)
- Retrain Needed: [AI-06] sub-band audio HPSS in `extract_poses.py`; [CAM-02] v20 candidate wrist_z_offset
- Latest Benchmark (v8.3.2): Studio 100.0% Vol / 98.51% Strict | Live target >=99.5% Vol / >=94.0% Strict
- Baseline Device: Xiaomi Redmi Note 9 (Helio G85, arm64-v8a), target Live RealtimeFactor <= 0.80x
- Origin Sync: ahead of origin/main (Fase 2 batch push at end of phase)

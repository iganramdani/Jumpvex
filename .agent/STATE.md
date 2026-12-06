# Jumpvex Engine v19 — Compact State Memory
- Active Phase: Fase 3C Complete — GitHub Repository & Release Polish ([REPO-01..04] complete; [AI-04] & [CAM-04] extreme videos await recording; v19.2 optional [CAM-03] & [AI-07] deferred)
- Last Committed ID: [REPO-04] — Move ground truth files to training/dataset and sync paths
- Next Pending ID: [AI-04] — Strict Hold-Out Test Set (requires recording 15-20 new videos)
- Completed IDs: [SIG-02], [AI-03], [SIG-04], [SIG-01], [CAM-02], [AI-02], [AI-06], [AI-01], [AI-05], [CAM-01], [CAM-04], [CAM-05], [SIG-03], [SIG-05], [SIG-06], [SIG-07], [SIG-08], [UI-01], [UI-02], [UI-03], [UI-04], [UI-05], [UI-06], [UI-07], [UI-08], [UI-09], [REPO-01], [REPO-02], [REPO-03], [REPO-04]
- In-Progress IDs: none
- Retrain Needed: [AI-06] + [AI-01] + [AI-05] + [SIG-03] ready for 40-epoch retrain on GitHub Actions (`train-model.yml`) / Colab T4; [CAM-02] v20 candidate wrist_z_offset
- Latest Benchmark (v8.3.2): Studio 100.0% Vol / 98.51% Strict | Live target >=99.5% Vol / >=94.0% Strict
- Baseline Device: Xiaomi Redmi Note 9 (Helio G85, arm64-v8a), target Live RealtimeFactor <= 0.80x
- Origin Sync: synced with origin/main ([REPO-01..04] pushed)

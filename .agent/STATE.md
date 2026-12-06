# Jumpvex Engine v19 — Compact State Memory
- Active Phase: Fase 3C Complete — [AI-04] (21-video hold-out dataset + leak guard & Release Gate verifier `eval_holdout.py`) & [AI-06] complete; ready for 40-epoch retrain; v19.2 optional [CAM-03] & [AI-07] deferred
- Last Committed ID: [AI-04] — Add strict hold-out leak guard, parity & Release Gate verifier (`eval_holdout.py`)
- Next Pending ID: Retrain 40-epoch v19 model (`train-model.yml` / Colab T4) & evaluate on 21-video `[AI-04]` hold-out set
- Completed IDs: [SIG-02], [AI-03], [SIG-04], [SIG-01], [CAM-02], [AI-02], [AI-04], [AI-06], [AI-01], [AI-05], [CAM-01], [CAM-04], [CAM-05], [SIG-03], [SIG-05], [SIG-06], [SIG-07], [SIG-08], [UI-01], [UI-02], [UI-03], [UI-04], [UI-05], [UI-06], [UI-07], [UI-08], [UI-09], [REPO-01], [REPO-02], [REPO-03], [REPO-04]
- In-Progress IDs: none
- Retrain Needed: [AI-06] + [AI-01] + [AI-05] + [SIG-03] ready for 40-epoch retrain on GitHub Actions (`train-model.yml`) / Colab T4; [CAM-02] v20 candidate wrist_z_offset
- Latest Benchmark (v8.3.2): Studio 100.0% Vol / 98.51% Strict | Live target >=99.5% Vol / >=94.0% Strict
- Baseline Device: Xiaomi Redmi Note 9 (Helio G85, arm64-v8a), target Live RealtimeFactor <= 0.80x
- Origin Sync: synced with origin/main ([AI-04], [AI-06], and Swarm agent hardening pushed)

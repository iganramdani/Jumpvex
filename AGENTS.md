# Jumpvex Agent Entrypoints & Zero-Sprawl Map

## 1. Zero-Sprawl Rule (Enforced by CI: `verify_schema_parity.py --check-sprawl`)
- **Search -> Extend -> Parameterize -> Create Last.**
- NEVER create per-experiment runners (`colab_cli_exp*.py`), duplicate dataset mergers, or one-off `harvest-*.yml` workflows. Add a `--profile`, CLI flag, or `workflow_dispatch` input to the canonical file below.
- NEVER commit `.mp4`, `.npz`, `.pt`, `.onnx`, or large `.zip` files to git; keep datasets and checkpoints in Google Drive (`MyDrive/Jumpvex/`) or Kaggle.

## 2. Canonical ML & Harvest Entrypoints (`training/vm_pipeline/`)
- **Training Runner (Colab T4 / Local):** `jvx_train_runner.py` (`--exp-id`, `--config`, `--clean-master-dir`, `--folds`, `--champion-dir`)
- **Core Training Engine:** `train_v20.py`, `tslib_modules.py`, `ai08_calibration.py`, `flight_recorder.py`, `merge_oof.py`
- **Post-Train X-Ray v2:** `xray_oof.py`
- **Clean 4-Ref Dataset Merger:** `kaggle_merge_extra_train_master.py` (`--input-root` / `--input-dirs`, `--out-dir`, `--fail-if-empty`; enforces 0% legacy 3618, 0% Silver, mandatory Ref1+Ref2+Ref4)
- **Pre-Train Dataset Auditor:** `dataset_audit.py`
- **4-Referee Cloud VAR Panel:** `jgt_v13_var_4referee_panel.py` (imports `jgt_v13_var_3referee_panel.py`, `jgt_referee2_wrist_handle.py`, `jgt_referee3_audio_whip.py`, `jgt_referee4_dinoraft.py`)
- **Parameterized 20-Job GHA HN Swarm:** `gha_harvest_hn_wave3_4ref_shard.py` + `.github/workflows/harvest-4ref-hn-wave3-swarm.yml` (`--profile hn3_wave3 | hn4_cardio_dance`)
- **24-ch JVF8 Feature Extraction & ONNX Export:** `extract_poses.py`, `extract_jgt_sym108_raft_dino.py`, `export_and_verify.py`, `export_studio_ensemble.py`

## 3. Locked Files & Required Dependencies (DO NOT EDIT OR DELETE)
- **Locked Eval Files** (require explicit approval + `[ALLOW-EVAL-EDIT]`):
  - `training/vm_pipeline/calibrate_ai08.py`
  - `training/vm_pipeline/eval_holdout.py`
  - `training/vm_pipeline/verify_governance_lock.py`
  - `training/dataset/manifest_holdout20.tsv`
  - `training/dataset/ground_truth_holdout20.csv`
- **Required Dependency:** `training/vm_pipeline/train_v18.py` (imported by locked `calibrate_ai08.py` and `eval_holdout.py`).

## 4. Verification Gates
- Agent & Schema/Sprawl CI: `python3 .agent/scripts/verify_schema_parity.py --check-map --check-sprawl`
- Zero-GC Android Gate: `python3 .agent/scripts/check_zero_gc.py`
- Agent Unit Tests: `python3 -m unittest discover -s .agent/scripts -p "test_*.py" -v`
- Core ML Runner & Merger Tests: `PYTHONPATH=training/vm_pipeline python3 -m unittest training/vm_pipeline/tests/test_clean_master_and_runner.py -v`

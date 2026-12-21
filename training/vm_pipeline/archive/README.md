# Archived Historical & One-Off Pipeline Scripts

These 19 unreferenced historical runners and one-off scripts were removed from `training/vm_pipeline/` on 2026-12-21 after verifying zero active references across `.github/` workflows, Python modules, notebooks, and unit tests.

Exact immutable copies remain in git history at commit `8b067c07397de398a0eb4377a47ea7f820d9cf3b` (Batch 1) and `9d89603d81a1b2c3b63127d6e67de970eccdb1f6` (Batch 2).

## Batch 1 — Historical Colab CLI Experiment Runners (11 files)

| File | Lines | Size (bytes) | SHA-256 (prefix) |
| --- | ---: | ---: | --- |
| `colab_cli_exp066_fastfail.py` | 493 | 22454 | `cc4589357cc3` |
| `colab_cli_exp067_fastfail.py` | 528 | 24608 | `5304528ae77e` |
| `colab_cli_exp068_fastfail.py` | 528 | 24620 | `b1005bd29a1d` |
| `colab_cli_exp069_fastfail.py` | 534 | 24974 | `699b94133cf0` |
| `colab_cli_exp070_fastfail.py` | 534 | 24966 | `88e6cf507569` |
| `colab_cli_exp071_2fold.py` | 533 | 24893 | `5b5ac8b22afb` |
| `colab_cli_exp072_2fold.py` | 533 | 24904 | `a6bb3a7f0f09` |
| `colab_cli_exp073_2fold.py` | 533 | 24904 | `33996111d949` |
| `colab_cli_exp074_2fold.py` | 544 | 25643 | `fdb0565744cd` |
| `colab_cli_exp075_2fold.py` | 544 | 25644 | `fc1bbf068bc3` |
| `colab_cli_exp078_2fold.py` | 871 | 40202 | `e4b6d84ae7a3` |

## Batch 2 — Unreferenced One-Off Legacy Scripts (8 files)

| File | Lines | Size (bytes) | SHA-256 (prefix) |
| --- | ---: | ---: | --- |
| `colab_cli_jgt_referee2_wrist.py` | 612 | 24353 | `0d688a54a0df` |
| `colab_cli_jgt_referee3_audio.py` | 533 | 21474 | `3bc76c451b60` |
| `colab_cpu_export_ref1_oof.py` | 102 | 3517 | `e4f16cbcb2fc` |
| `colab_cpu_pack_core185_to_kaggle.py` | 269 | 9479 | `e924b30d5a94` |
| `colab_extract_new_negatives.py` | 381 | 15347 | `7fd172975ea5` |
| `colab_push_ref2_cache_to_kaggle.py` | 311 | 11908 | `8a9eae6281a9` |
| `grouped_peak_probe.py` | 81 | 3962 | `f4a0f0c339fe` |
| `optuna_live_swarm.py` | 393 | 17800 | `c54a9018cb14` |

## Restore Any Script

```bash
git checkout 8b067c07397de398a0eb4377a47ea7f820d9cf3b -- training/vm_pipeline/<filename>
```

Notes:
- `colab_cli_exp076_2fold.py`, `colab_cli_exp077_2fold.py`, `termux_jgt_stage2_upload.py`, and `termux_jgt_v12.py` are intentionally kept because active unit tests or notebooks still reference them.
- New Clean 4-Ref experiments should use `training/vm_pipeline/jvx_train_runner.py` instead of duplicating experiment runners.

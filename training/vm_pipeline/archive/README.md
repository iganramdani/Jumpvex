# Archived Historical Experiment Runners

These 11 historical Colab CLI runners were removed from `training/vm_pipeline/` on 2026-12-21 after verifying zero references in `.github/` workflows and zero imports across `training/vm_pipeline/`.

Exact immutable copies remain in git history at commit `8b067c07397de398a0eb4377a47ea7f820d9cf3b`.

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

## Restore a Runner

```bash
git checkout 8b067c07397de398a0eb4377a47ea7f820d9cf3b -- training/vm_pipeline/<filename>
```

Note: `colab_cli_exp076_2fold.py` and `colab_cli_exp077_2fold.py` are intentionally kept in `training/vm_pipeline/` because their unit tests (`test_colab_cli_exp076_2fold.py` and `test_colab_cli_exp077_2fold.py`) still import them.

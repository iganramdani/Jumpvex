---
name: termux-git-gh-workflow
description: Guide and automate Android Termux developer workflows for git bundle syncing from Downloads, pushing to GitHub, managing GitHub Actions with gh CLI, and pushing/monitoring Kaggle GPU notebooks via pure-Python stdlib REST API locked to GPU T4 x2 with 10-second ghost-queue auto-heal and stale-log guards.
---
# Termux Git, GitHub CLI, and Kaggle GPU Workflow

Streamline Android Termux commands (`~/Jumpvex` and `~/storage/downloads/`, never `/tmp`) when acting as the Git push, GitHub Actions, and Kaggle GPU bridge.

## Steps

1. **Binary Git Bundles:** Always transfer commits via incremental binary git bundles (`git bundle create <file>.bundle.txt <pushed_base>..main` + `git bundle verify`), never `.patch` files for CRLF CSV repos. Include `<prefix>` and `bundle` in filenames for `termux_exp_go.py` auto-discovery.
2. **One-Command Launchers:** Use `python3 training/vm_pipeline/termux_exp_go.py <prefix>` (Mobile AI) or `python3 training/vm_pipeline/termux_jgt_v12.py` (Global Teacher). For code-only pushes while Kaggle slots are running, use a plain single-line `git pull <bundle> main && git push origin main` so active Kaggle sessions are never cancelled.
3. **Locked GPU T4 x2 & 10-Second Ghost-Queue Auto-Heal:** Always keep `machineShape` locked to `"Gpu"` (`GPU T4 x2`); never switch to `NvidiaTeslaT4` or P100. Use a 10-second ghost-queue timeout (`elapsed >= 10` on `queued` -> repush once). Always inspect Kaggle HTTP 200 push JSON for `hasError` / `versionNumber <= 0` and guard against stale `"complete"` statuses right after push.
4. **Single-Line Termux & `gh` Hygiene:** Never use multi-line `<< 'EOF'` heredocs or backslash continuations. Double-quote `"$B"` for Android `(1)` / `.bundle.txt` filenames. Never instruct `pip install kaggle` on Termux Python 3.14 aarch64; always use stdlib `urllib.request`.

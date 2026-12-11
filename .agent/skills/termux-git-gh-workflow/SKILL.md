---
name: termux-git-gh-workflow
description: Guide and automate Android Termux developer workflows for git bundle syncing from Downloads, pushing to GitHub, managing GitHub Actions with gh CLI, and pushing/monitoring Kaggle GPU notebooks via pure-Python stdlib REST API, termux_exp_go.py, or termux_kaggle_watch.py. Use whenever operating from Termux on Android, pulling git bundles from ~/storage/downloads/, pushing commits to GitHub when sandbox push is blocked, running gh workflow/run commands, or pushing/polling Kaggle GPU notebooks from Termux.
---
# Termux Git, GitHub CLI, and Kaggle GPU Workflow

Streamline Android Termux commands when the developer acts as the Git push, GitHub Actions, and Kaggle GPU bridge between a sandboxed AI environment and cloud execution.

## When to Use

- Operating in Termux on Android (`~/Jumpvex` and `~/storage/downloads/`).
- Delivering commits from a sandboxed environment that cannot run `git push` directly.
- Pulling, verifying, pushing, or managing GitHub Actions runs using `git` and `gh`.
- Pushing or monitoring Kaggle GPU notebooks directly from Termux using `~/.kaggle/kaggle.json` without `pip install kaggle`.

## Steps

### 1. Prefer Binary Git Bundles Over Text Patches

When transferring commits from a sandbox to Termux, always create and upload a binary `git bundle` (for example to Google Drive) instead of plain-text `.patch` files.

- Text patches copied or downloaded through mobile browsers often strip CRLF line endings, breaking `git am` on CRLF CSV or config files.
- Always bundle `refs/heads/main` (`git bundle create <file>.bundle <base>..main`) and verify in the sandbox before sharing (`git bundle verify <file>.bundle`).

### 2. Use One-Command Automation (`termux_exp_go.py`)

For Jumpvex experiment batches, use the single short command:

```bash
cd ~/Jumpvex && python3 training/vm_pipeline/termux_exp_go.py <prefix>
```

- Automatically finds the newest `*<prefix>*bundle*` in `~/storage/downloads` (handling Android `.bundle.txt` and `(1)` renames), runs `git pull <bundle> refs/heads/main` and `git push origin main`, pushes Kaggle Slot A (`active_config.json`) and Slot B (`training/configs/<prefix>b_config.json` if present) via stdlib REST API, and launches `termux_kaggle_watch.py --prefix <prefix>`.
- Supports `--skip-git` and `--skip-watch` flags when only part of the flow is needed.

### 3. Manual Single-Line Fallback Commands

Always provide **single-line** commands (never multi-line `<< 'EOF'` heredocs or backslash `\` continuations, which corrupt on Android Termux paste) using wildcard matching for Android-renamed Drive downloads:

```bash
cd ~/Jumpvex && B=$(ls -t ~/storage/downloads/*<prefix>*bundle* 2>/dev/null | head -n 1) && git pull "$B" refs/heads/main && git push origin main
```

- Always double-quote `"$B"` so spaces, `(1)` suffixes, or `.txt` extensions added by Android Drive downloads do not break the command.
- Use a distinct `<prefix>` per bundle so an older download is never picked by mistake.

### 4. Push and Monitor Kaggle GPU Notebooks via Pure-Python Stdlib REST API

On Android Termux (aarch64 / Python 3.14+), `pip install kaggle` fails on native Rust builds (`rpds-py`). Bypass it completely using Python stdlib (`base64`, `json`, `pathlib`, `urllib.request`) with `~/.kaggle/kaggle.json` (HTTP Basic Auth `username:key`):

- **Dual-Slot Watcher + Auto-Zip (`termux_kaggle_watch.py`):** Run `python3 training/vm_pipeline/termux_kaggle_watch.py --prefix <exp_prefix>` to poll Slot A & Slot B in parallel, download both full logs into `~/storage/downloads/`, bundle both into `<exp_prefix>_kaggle_logs.zip` (compresslevel 9), print an instant `Strict / Vol / NegFP` summary, and trigger an Android `termux-notification` vibration alert upon completion.

### 5. Manage GitHub Actions via `gh` CLI

Use concise single-line `gh` commands tailored for narrow mobile terminal screens:

- **Check recent runs:** `gh run list -R iganramdani/Jumpvex -L 6`
- **Dispatch workflow:** `gh workflow run "<workflow-name>" -R iganramdani/Jumpvex -f key=value`
- **Cancel active or duplicate runs:** `gh run cancel <run-id> -R iganramdani/Jumpvex`
- **Inspect failures:** `gh run view <run-id> -R iganramdani/Jumpvex --log-failed`

## Gotchas

- **Multi-line paste corruption:** Never use `<< 'EOF'` heredocs or `\` continuations in Termux commands; Android clipboards often mangle newlines.
- **Android `.bundle.txt` renaming:** Android Drive/Chrome frequently renames `.bundle` downloads to `.bundle.txt`; always resolve via wildcard or `find_latest_bundle` and double-quote `"$B"`.
- **Termux `pip install kaggle` failure:** Never instruct `pip install kaggle` on Termux Python 3.14 aarch64; always use `termux_exp_go.py`, `termux_kaggle_watch.py`, or stdlib `urllib.request`.
- **Bundle ref mismatch:** Always create bundles with `<base>..main` (not `<base>..HEAD`) so `git pull "$B" refs/heads/main` succeeds cleanly.
- **CRLF patch corruption:** Never fall back to `.patch` text downloads for repos containing CRLF `.csv` datasets; stick to `git bundle`.

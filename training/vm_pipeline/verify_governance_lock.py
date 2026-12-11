#!/usr/bin/env python3
"""Cryptographic MLOps Governance & Immutable Evaluator Lock verifier."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

LOCKED_FILES = (
    "training/vm_pipeline/calibrate_ai08.py",
    "training/vm_pipeline/eval_holdout.py",
    "training/vm_pipeline/verify_governance_lock.py",
    "training/dataset/manifest_holdout20.tsv",
    "training/dataset/ground_truth_holdout20.csv",
)


def _git_output(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def _resolve_commit_range(base_ref: str | None = None) -> list[str]:
    """Return commits to audit: base_ref..HEAD (or origin/main..HEAD when ahead), falling back to [HEAD]."""
    candidates = [base_ref] if base_ref else ["origin/main"]
    for ref in candidates:
        if not ref:
            continue
        revs = _git_output(["git", "rev-list", f"{ref}..HEAD"]).splitlines()
        if revs:
            return revs
    head = _git_output(["git", "rev-parse", "HEAD"])
    return [head] if head else []


def verify_locked_files(base_ref: str | None = None) -> list[str]:
    """Fail if any commit in base_ref..HEAD modified a locked evaluation file without [ALLOW-EVAL-EDIT]."""
    violations: list[str] = []
    for rev in _resolve_commit_range(base_ref):
        msg = _git_output(["git", "log", "-1", "--pretty=%B", rev])
        if "[ALLOW-EVAL-EDIT]" in msg:
            continue
        changed = _git_output(["git", "diff-tree", "--no-commit-id", "--name-only", "-r", rev]).splitlines()
        for f in changed:
            if f in LOCKED_FILES and f not in violations:
                violations.append(f)
    return violations


def verify_active_config(config_path: Path, runs_dir: Path, event_name: str) -> tuple[bool, str]:
    if not config_path.exists():
        return False, f"Missing {config_path}. Agent must define active_config.json."
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Invalid JSON in {config_path}: {exc}"

    exp_id = str(cfg.get("experiment_id") or "").strip()
    hypothesis = str(cfg.get("hypothesis") or "").strip()
    if not exp_id:
        return False, "active_config.json missing non-empty 'experiment_id'."
    if len(hypothesis) < 25:
        return False, f"active_config.json 'hypothesis' must be >= 25 chars (got {len(hypothesis)})."
    if "model" not in cfg or "training" not in cfg:
        return False, "active_config.json must include 'model' and 'training' sections."

    hp_payload = {"model": cfg.get("model", {}), "training": cfg.get("training", {})}
    cfg_sha = hashlib.sha256(json.dumps(hp_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    if event_name == "workflow_dispatch" and runs_dir.exists():
        for run_file in runs_dir.glob("*.json"):
            try:
                past = json.loads(run_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if past.get("status") != "COMPLETED":
                continue
            if past.get("experiment_id") == exp_id:
                return (
                    False,
                    f"Duplicate experiment_id '{exp_id}' already COMPLETED in run {past.get('run_id')}. "
                    "Bump experiment_id and update hypothesis before retraining.",
                )
            if past.get("config_sha256") == cfg_sha:
                return (
                    False,
                    f"Duplicate config_sha256 '{cfg_sha}' already COMPLETED in run {past.get('run_id')}.",
                )
    return True, f"OK (experiment_id={exp_id}, config_sha256={cfg_sha})"


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Jumpvex MLOps governance & evaluator locks.")
    p.add_argument("--config", type=Path, default=Path("training/configs/active_config.json"))
    p.add_argument("--runs-dir", type=Path, default=Path("training/experiments/runs"))
    p.add_argument("--event-name", default="push")
    p.add_argument("--base-ref", default=None)
    args = p.parse_args()

    violations = verify_locked_files(base_ref=args.base_ref)
    if violations:
        print(
            "[GOVERNANCE VIOLATION] Locked evaluation files modified without [ALLOW-EVAL-EDIT]: "
            + ", ".join(violations),
            file=sys.stderr,
        )
        return 1

    ok, detail = verify_active_config(args.config, args.runs_dir, args.event_name)
    if not ok:
        print(f"[GOVERNANCE VIOLATION] {detail}", file=sys.stderr)
        return 1

    print(f"GOVERNANCE VERIFIED: {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

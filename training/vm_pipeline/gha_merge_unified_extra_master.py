#!/usr/bin/env python3
"""
Unified 1-Master Extra Train Assembler (GitHub Actions + Kaggle -> 1 Canonical Master).

Fetches all 5 verified 100% Full 4-Referee AI Global VAR v2 harvest outputs:
  GitHub Actions artifacts (via GITHUB_TOKEN):
    1. `jumpvex-jumpscore-4ref-master` (JumpScore 20-Job Gold Positive)
    2. `jumpvex-multipos-4ref-master` (Kinetics-600 S3 20-Job Gold Positive)
    3. `jumpvex-pos-wave2-4ref-master` (Wave 2 10-Job Gold Positive)
  Kaggle CPU kernel outputs (via KAGGLE_USERNAME + KAGGLE_KEY):
    4. `jumpvex-pos-var-cpu-s0..s4` (Wave 1 Gold Positive: UCF101 + K5%)
    5. `jumpvex-hn2-cpu-merge` (Wave 2 Gold Hard Negative: Workout + Dance)

Merges everything idempotently via `kaggle_merge_extra_train_master.merge_into_extra_train_master`
into ONE canonical 0%-Silver, 0-dup, 0-leak master archive:
  - extra_train_master.jvxbin
  - extra_train_master_targets.npz
  - extra_train_master_manifest.json
  - extra_train_master_quarantine.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_harvest_extra_v2_hn as base_h
import gha_harvest_jumpscore_4ref_shard as js_mod
import kaggle_merge_extra_train_master as master_merge

DEFAULT_REPO = "iganramdani/Jumpvex"
DEFAULT_GHA_ARTIFACTS: tuple[str, ...] = (
    "jumpvex-jumpscore-4ref-master",
    "jumpvex-multipos-4ref-master",
    "jumpvex-pos-wave2-4ref-master",
    "jumpvex-hn3-4ref-master",
)
DEFAULT_KAGGLE_KERNELS: tuple[str, ...] = (
    "jumpvex-pos-var-cpu-s0",
    "jumpvex-pos-var-cpu-s1",
    "jumpvex-pos-var-cpu-s2",
    "jumpvex-pos-var-cpu-s3",
    "jumpvex-pos-var-cpu-s4",
    "jumpvex-hn2-cpu-merge",
)

RELEVANT_EXTS = (".jvxbin", ".npz", ".json")


class _CrossHostNoAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when redirecting to a different host (e.g. Azure Blob / GCS signed URLs)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).netloc.lower()
        new_host = urllib.parse.urlparse(new_req.full_url).netloc.lower()
        if old_host != new_host:
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


_SAFE_OPENER = urllib.request.build_opener(_CrossHostNoAuthRedirectHandler())


def select_latest_valid_artifact(artifacts: list[dict[str, Any]], expected_name: str) -> dict[str, Any]:
    """Select the newest non-expired GitHub Actions artifact matching `expected_name`."""
    candidates = [
        a
        for a in artifacts
        if str(a.get("name", "")) == expected_name
        and not bool(a.get("expired", False))
        and a.get("archive_download_url")
    ]
    if not candidates:
        raise FileNotFoundError(f"No non-expired GitHub Actions artifact found named '{expected_name}'")
    candidates.sort(key=lambda a: (str(a.get("created_at", "")), int(a.get("id", 0))), reverse=True)
    return candidates[0]


def download_gha_artifact(
    repo: str,
    artifact_name: str,
    github_token: str,
    dest_dir: Path,
) -> Path:
    """Download and unzip the newest non-expired GHA artifact into `dest_dir`."""
    hdr = {
        "Authorization": f"Bearer {github_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "JumpvexUnifiedMerger/1.0",
    }
    list_url = f"https://api.github.com/repos/{repo}/actions/artifacts?name={artifact_name}&per_page=20"
    req = urllib.request.Request(list_url, headers=hdr)
    with _SAFE_OPENER.open(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))

    art = select_latest_valid_artifact(payload.get("artifacts") or [], artifact_name)
    dl_url = str(art["archive_download_url"])
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{artifact_name}.zip"

    dl_req = urllib.request.Request(dl_url, headers=hdr)
    with _SAFE_OPENER.open(dl_req, timeout=180) as resp, open(zip_path, "wb") as fh:
        shutil.copyfileobj(resp, fh)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    zip_path.unlink(missing_ok=True)

    bins = list(dest_dir.rglob("*.jvxbin"))
    if not bins:
        raise FileNotFoundError(f"GHA artifact '{artifact_name}' extracted 0 .jvxbin files")
    return dest_dir


def download_kaggle_kernel_outputs(
    username: str,
    api_key: str,
    kernel_slug: str,
    dest_dir: Path,
) -> list[Path]:
    """Download relevant (.jvxbin/.npz/.json) outputs from a Kaggle kernel via stdlib REST API."""
    hdr = js_mod._kaggle_auth_header(username, api_key)
    meta_url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={kernel_slug}"
    req = urllib.request.Request(meta_url, headers=hdr)
    with _SAFE_OPENER.open(req, timeout=60) as resp:
        meta = json.loads(resp.read().decode("utf-8", errors="replace"))

    files = meta.get("files") or []
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for item in files:
        fname = str(item.get("fileName") or item.get("name") or "")
        furl = str(item.get("url") or "")
        if not fname or not furl:
            continue
        if not any(fname.lower().endswith(ext) for ext in RELEVANT_EXTS):
            continue
        out_path = dest_dir / Path(fname).name
        dl_req = urllib.request.Request(furl, headers=hdr)
        with _SAFE_OPENER.open(dl_req, timeout=180) as resp, open(out_path, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        downloaded.append(out_path)

    bins = [p for p in downloaded if p.suffix.lower() == ".jvxbin"]
    if not bins:
        raise FileNotFoundError(f"Kaggle kernel '{username}/{kernel_slug}' yielded 0 .jvxbin files")
    return downloaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch all 5 4-Ref VAR harvests and merge into Unified 1-Master")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/unified_master_inputs"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/unified_master_out"))
    parser.add_argument("--min-gold-pos", type=int, default=350)
    parser.add_argument("--min-gold-neg", type=int, default=50)
    args = parser.parse_args(argv)

    t0 = time.time()
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    kaggle_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    kaggle_key = os.environ.get("KAGGLE_KEY", "").strip()
    if not github_token:
        raise RuntimeError("Missing GITHUB_TOKEN environment variable")
    if not kaggle_user or not kaggle_key:
        raise RuntimeError("Missing KAGGLE_USERNAME or KAGGLE_KEY environment variables")

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    for art_name in DEFAULT_GHA_ARTIFACTS:
        t_art = time.time()
        art_dir = download_gha_artifact(args.repo, art_name, github_token, args.work_dir / art_name)
        bin_count = len(list(art_dir.rglob("*.jvxbin")))
        print(f"[{time.time()-t0:5.1f}s] Fetched GHA artifact '{art_name}' ({bin_count} bin) in {time.time()-t_art:.1f}s", flush=True)

    for slug in DEFAULT_KAGGLE_KERNELS:
        t_k = time.time()
        files = download_kaggle_kernel_outputs(kaggle_user, kaggle_key, slug, args.work_dir / slug)
        print(f"[{time.time()-t0:5.1f}s] Fetched Kaggle kernel '{slug}' ({len(files)} files) in {time.time()-t_k:.1f}s", flush=True)

    forbidden = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)
    manifest = master_merge.merge_into_extra_train_master(args.work_dir, args.out_dir, forbidden_stems=forbidden)

    summary = {k: v for k, v in manifest.items() if k != "clips"}
    print(f"[{time.time()-t0:5.1f}s] UNIFIED 1-MASTER MERGE COMPLETE: {json.dumps(summary)}", flush=True)

    pos_n = int(manifest.get("gold_positive_clips", 0))
    neg_n = int(manifest.get("gold_hard_negative_clips", 0))
    if pos_n < args.min_gold_pos:
        print(f"FATAL: gold_positive_clips={pos_n} < min_gold_pos={args.min_gold_pos}", flush=True)
        return 1
    if neg_n < args.min_gold_neg:
        print(f"FATAL: gold_hard_negative_clips={neg_n} < min_gold_neg={args.min_gold_neg}", flush=True)
        return 1
    if bool(manifest.get("silver_tier_enabled", True)):
        print("FATAL: silver_tier_enabled must be False", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

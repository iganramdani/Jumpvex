#!/usr/bin/env python3
"""Install a trained Kaggle v20/v21 AI model into Jumpvex Android assets for a personal APK build.

Supports:
  1. Extracting directly from a downloaded Kaggle bundle zip (--from-zip ~/storage/downloads/jumpvex_v20_kaggle_bundle.zip).
  2. Pulling directly from Kaggle Output API (--slug jumpvex-v20-kaggle-gpu-retrain-b --version 20).
  3. Verifying JVX9 magic bytes and ONNX non-empty integrity, writing model_meta.json with
     calibrated threshold and 24-ch JVF8 schema hash, and optionally pushing to a personal branch
     (e.g. personal-v21) to build a personal APK on GitHub Actions without polluting main.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

CHANNEL_SCHEMA_SHA256_PREFIX = "2586920bb8dbc29e"
ASSETS_REL = Path("app/src/main/assets/models")
ONNX_NAME = "studio_temporal_v20.onnx"
JVX9_NAME = "live_causal_v20.jvxmodel"
SUMMARY_NAME = "ai08_grouped_cv_summary_v20.json"
META_NAME = "model_meta.json"


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    auth = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {auth}"}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp_path)
        with tmp_path.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _extract_calibrated_meta(summary_path: Optional[Path], fallback_threshold: float, fallback_version: str) -> dict:
    threshold = float(fallback_threshold)
    model_version = fallback_version
    if summary_path and summary_path.is_file():
        try:
            obj = json.loads(summary_path.read_text(encoding="utf-8"))
            for key in ("unconstrained_best", "best_overall", "best_aggregate"):
                blk = obj.get(key)
                if isinstance(blk, dict):
                    params = blk.get("parameters")
                    cand = (
                        params.get("threshold")
                        if isinstance(params, dict) and "threshold" in params
                        else blk.get("threshold")
                    )
                    if isinstance(cand, (int, float)) and not isinstance(cand, bool):
                        threshold = float(cand)
                        break
            if "threshold" in obj and isinstance(obj["threshold"], (int, float)) and not isinstance(obj["threshold"], bool):
                threshold = float(obj["threshold"])
            exp_id = str(obj.get("experiment_id") or "").strip()
            if exp_id:
                model_version = exp_id
        except Exception as exc:
            print(f"[MODEL] Warning: failed to parse summary {summary_path}: {exc}", file=sys.stderr)
    threshold = max(0.20, min(0.85, threshold))
    return {
        "threshold": round(threshold, 4),
        "active_weight": 0.65,
        "min_refractory_ms": 100,
        "model_version": model_version,
        "channel_schema_sha256": CHANNEL_SCHEMA_SHA256_PREFIX,
    }


def _verify_model_files(onnx_path: Path, jvx9_path: Path) -> None:
    if not onnx_path.is_file() or onnx_path.stat().st_size < 1024:
        raise ValueError(f"Invalid or missing ONNX model: {onnx_path}")
    if not jvx9_path.is_file() or jvx9_path.stat().st_size < 64:
        raise ValueError(f"Invalid or missing JVX9 model: {jvx9_path}")
    magic = jvx9_path.read_bytes()[:4]
    if magic != b"JVX9":
        raise ValueError(f"Expected JVX9 magic bytes in {jvx9_path.name}, got {magic!r}")


def install_from_zip(
    zip_path: Path,
    repo: Path,
    fallback_threshold: float = 0.45,
    fallback_version: str = "v21-personal",
) -> dict:
    """Extract ONNX + JVX9 models from a Kaggle bundle zip into app/src/main/assets/models/."""
    assets_dir = repo / ASSETS_REL
    assets_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            found: dict[str, Path] = {}
            for target in (ONNX_NAME, JVX9_NAME, SUMMARY_NAME):
                matches = [n for n in names if Path(n).name == target]
                if matches:
                    out_p = tmp_dir / target
                    out_p.write_bytes(zf.read(matches[0]))
                    found[target] = out_p
        if ONNX_NAME not in found or JVX9_NAME not in found:
            raise FileNotFoundError(f"Zip {zip_path.name} must contain both {ONNX_NAME} and {JVX9_NAME}")
        _verify_model_files(found[ONNX_NAME], found[JVX9_NAME])

        _atomic_copy_file(found[ONNX_NAME], assets_dir / ONNX_NAME)
        _atomic_copy_file(found[JVX9_NAME], assets_dir / JVX9_NAME)
        meta = _extract_calibrated_meta(found.get(SUMMARY_NAME), fallback_threshold, fallback_version)
        _atomic_write_text(assets_dir / META_NAME, json.dumps(meta, indent=2) + "\n")
        return meta


def _download_kaggle_bundle_zip(username: str, api_key: str, slug: str, version: Optional[int], dst_zip: Path) -> Path:
    hdr = _auth_header(username, api_key)
    params = {"userName": username, "kernelSlug": slug}
    if version is not None and version > 0:
        params["kernelVersion"] = str(version)
    out_url = f"https://www.kaggle.com/api/v1/kernels/output?{urllib.parse.urlencode(params)}"
    obj = json.loads(urllib.request.urlopen(urllib.request.Request(out_url, headers=hdr), timeout=60).read().decode("utf-8"))
    files = obj.get("files") or []
    bundle_entry = next((f for f in files if Path(str(f.get("fileName", ""))).name == "jumpvex_v20_kaggle_bundle.zip"), None)
    if bundle_entry and bundle_entry.get("url"):
        req = urllib.request.Request(bundle_entry["url"], headers=hdr)
        dst_zip.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        return dst_zip

    # Fallback: download individual model files and package them into dst_zip
    needed = {ONNX_NAME, JVX9_NAME, SUMMARY_NAME}
    matched = [f for f in files if Path(str(f.get("fileName", ""))).name in needed and f.get("url")]
    if not matched:
        raise RuntimeError(
            f"No model bundle found in Kaggle output for {username}/{slug}"
            + (f" v{version}" if version else "")
            + ". Download jumpvex_v20_kaggle_bundle.zip from Kaggle Output tab and re-run with --from-zip."
        )
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for entry in matched:
            fname = Path(str(entry["fileName"])).name
            data = urllib.request.urlopen(urllib.request.Request(entry["url"], headers=hdr), timeout=120).read()
            zf.writestr(fname, data)
    return dst_zip


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.home() / "Jumpvex")
    parser.add_argument("--from-zip", type=Path, default=None, help="Path to local jumpvex_v20_kaggle_bundle.zip")
    parser.add_argument("--slug", default="jumpvex-v20-kaggle-gpu-retrain-b", help="Kaggle kernel slug (default Slot B)")
    parser.add_argument("--version", type=int, default=20, help="Kaggle kernel version (default 20 = exp-035B champion)")
    parser.add_argument("--kaggle-json", type=Path, default=Path.home() / ".kaggle/kaggle.json")
    parser.add_argument("--threshold", type=float, default=0.45, help="Fallback threshold if summary json is absent")
    parser.add_argument("--version-label", default="v21-exp035b-personal", help="Fallback model_version label")
    parser.add_argument("--branch", default="personal-v21", help="Personal git branch name (keeps main clean)")
    parser.add_argument("--push-and-build", action="store_true", help="Commit to personal branch, push, and trigger GitHub Actions APK build")
    args = parser.parse_args(argv)

    repo = args.repo.expanduser().resolve()
    if args.from_zip is not None:
        zip_path = args.from_zip.expanduser().resolve()
        meta = install_from_zip(zip_path, repo, args.threshold, args.version_label)
    else:
        cred = json.loads(args.kaggle_json.expanduser().read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            dl_zip = Path(tmp) / "kaggle_bundle.zip"
            print(f"[MODEL] Downloading {cred['username']}/{args.slug} (v{args.version})...")
            _download_kaggle_bundle_zip(cred["username"], cred["key"], args.slug, args.version, dl_zip)
            meta = install_from_zip(dl_zip, repo, args.threshold, args.version_label)

    assets_dir = repo / ASSETS_REL
    onnx_sha = hashlib.sha256((assets_dir / ONNX_NAME).read_bytes()).hexdigest()[:12]
    jvx9_sha = hashlib.sha256((assets_dir / JVX9_NAME).read_bytes()).hexdigest()[:12]
    print(f"[MODEL] Installed {ONNX_NAME} (sha={onnx_sha}) + {JVX9_NAME} (sha={jvx9_sha})")
    print(f"[MODEL] Wrote {META_NAME}: {json.dumps(meta)}")

    if args.push_and_build:
        br = args.branch.strip()
        subprocess.run(["git", "checkout", "-B", br], cwd=str(repo), check=True)
        try:
            subprocess.run(
                ["git", "add", str(ASSETS_REL / ONNX_NAME), str(ASSETS_REL / JVX9_NAME), str(ASSETS_REL / META_NAME)],
                cwd=str(repo),
                check=True,
            )
            subprocess.run(
                ["git", "commit", "-m", f"chore(personal): install {meta['model_version']} model for personal APK"],
                cwd=str(repo),
                check=True,
            )
            subprocess.run(["git", "push", "-f", "origin", br], cwd=str(repo), check=True)
            subprocess.run(["gh", "workflow", "run", "release.yml", "--ref", br], cwd=str(repo), check=True)
        finally:
            subprocess.run(["git", "checkout", "main"], cwd=str(repo), check=False)
        print(f"[MODEL] Pushed branch '{br}', triggered Jumpvex Android CI & Release, and switched back to main!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

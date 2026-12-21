#!/usr/bin/env python3
"""1-Click Colab T4 2-Fold Screening Runner (exp-079a: Additive +104 Wave-3 Gold Pos + +23 OpenVid-1M Boxing/Cardio Gold HN on Top of exp-077a).

Designed for Colab VM background execution via Termux `colab exec -s jvx -f "$TMPDIR/go_exp079a.py"`
(`Popen` + Google Drive `run.log`). Retains the full 3,021-clip exp-077a Extra Train base:
  - 2,959 Gate 0 ExtraClean base (`/content/drive/MyDrive/Jumpvex/datasets/Jumpvex_ExtraTrain_3618_Out/`)
  - +59 `jumpvex-jumpscore-gaps-4ref-master` (Gold HN Rope-In-Hand 0-Jump)
  - +3 optional `jumpvex-commercial-portrait-hn-4ref-master` (Commercial-safe portrait HN)
and appends today's brand-new 4-Referee VAR v2 Gold masters (+127 Gold total -> 3,148 Extra):
  1. `jumpvex-openvid1m-dual-4ref-master` (+23 Gold Hard Negative boxing/cardio clips, 4,613 frames)
  2. `jumpvex-pos-wave3-k700-ucf-4ref-master` (+104 Gold Positive clips: K700-2020=62, UCF-101=38, Wan=4, 32,077 frames)

Auto-fetches missing GHA artifacts into `/content/drive/MyDrive/Jumpvex/` when `GITHUB_TOKEN` is set,
enforces zero duplicate stems/YTIDs, 0% Silver, and zero Hold-Out 26 leaks, then runs Fold 0 & Fold 1 on Tesla T4 GPU
with atomic per-fold auto-save/auto-resume, exact `calibrate_ai08` 6-gate 2-fold scoring, and mandatory Post-Train X-Ray v2
paired bootstrap + permutation test vs reigning champion `exp-077a`.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from typing import Any

os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import numpy as np

DEFAULT_REPO = "iganramdani/Jumpvex"
JUMPSCORE_GAPS_ARTIFACT = "jumpvex-jumpscore-gaps-4ref-master"
PORTRAIT_HN_ARTIFACT = "jumpvex-commercial-portrait-hn-4ref-master"
OPENVID1M_HN_ARTIFACT = "jumpvex-openvid1m-dual-4ref-master"
WAVE3_POS_ARTIFACT = "jumpvex-pos-wave3-k700-ucf-4ref-master"

TIER_ID_MAP: dict[str, int] = {
    "GOLD_POSITIVE": 1,
    "GOLD_HARD_NEGATIVE": 3,
    "tier_3a_gold_human": 1,
    "tier_3b_silver_teacher": 2,
    "tier_3c_pure_hard_neg": 3,
}
TOP3_VILLAINS = ("112922_562", "071856_406", "041057_815")


class _CrossHostNoAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when redirecting across hosts (e.g. GitHub API -> Azure Blob SAS)."""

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


def _norm_stem(s: str) -> str:
    s = pathlib.Path(str(s)).name
    for ext in (".mp4", ".mkv", ".webm", ".mov", ".tsv", ".wav"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
    return s.removesuffix("#mlkit").strip().lower()


def _extract_ytid(s: str) -> str:
    m = re.search(r"(?:^|_)([a-z0-9_-]{11})(?:_\d{6})?$", _norm_stem(s))
    return m.group(1) if m else ""


def _atomic_write_json(dst: pathlib.Path, obj: dict[str, Any]) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def _atomic_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    with tmp.open("rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def _is_valid_24ch(fp: pathlib.Path, num_channels: int) -> bool:
    if not fp.is_file() or fp.stat().st_size < 20:
        return False
    with fp.open("rb") as fh:
        magic = fh.read(4)
        ver, n_ch, _ = struct.unpack("<HHI", fh.read(8))
    return magic == b"JVF8" and ver == 2 and n_ch == num_channels


def ensure_extra_master_on_drive(
    master_dir: pathlib.Path,
    repo: str = DEFAULT_REPO,
    artifact_name: str = JUMPSCORE_GAPS_ARTIFACT,
    github_token: str = "",
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Ensure `extra_train_master.{jvxbin,_targets.npz,_manifest.json}` exist in `master_dir`.

    If missing and `github_token` is provided, fetches the latest non-expired GitHub Actions artifact
    and atomically installs all extracted files into `master_dir`.
    """
    extra_bin = master_dir / "extra_train_master.jvxbin"
    extra_npz = master_dir / "extra_train_master_targets.npz"
    extra_man = master_dir / "extra_train_master_manifest.json"
    if extra_bin.is_file() and extra_npz.is_file() and extra_man.is_file():
        return extra_bin, extra_npz, extra_man

    token = github_token.strip()
    if not token:
        raise FileNotFoundError(
            f"Missing Extra Train master files in {master_dir} and GITHUB_TOKEN is not set. "
            f"Pass GITHUB_TOKEN (from `gh auth token`) or upload `{artifact_name}` to {master_dir}."
        )

    master_dir.mkdir(parents=True, exist_ok=True)
    hdr = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "JumpvexColabExp079/1.0",
    }
    list_url = f"https://api.github.com/repos/{repo}/actions/artifacts?name={artifact_name}&per_page=20"
    with _SAFE_OPENER.open(urllib.request.Request(list_url, headers=hdr), timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))

    candidates = [
        a
        for a in (payload.get("artifacts") or [])
        if str(a.get("name", "")) == artifact_name
        and not bool(a.get("expired", False))
        and a.get("archive_download_url")
    ]
    if not candidates:
        raise FileNotFoundError(f"No non-expired GitHub Actions artifact named '{artifact_name}' in {repo}")
    candidates.sort(key=lambda a: (str(a.get("created_at", "")), int(a.get("id", 0))), reverse=True)
    dl_url = str(candidates[0]["archive_download_url"])

    tmp_zip = pathlib.Path("/tmp") / f"{artifact_name}.zip"
    tmp_ext = pathlib.Path("/tmp") / f"{artifact_name}_ext"
    if tmp_ext.exists():
        shutil.rmtree(tmp_ext)
    tmp_ext.mkdir(parents=True, exist_ok=True)

    with _SAFE_OPENER.open(urllib.request.Request(dl_url, headers=hdr), timeout=180) as resp, tmp_zip.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1024 * 1024)
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(tmp_ext)
    tmp_zip.unlink(missing_ok=True)

    for src in sorted(tmp_ext.rglob("extra_train_master*")):
        if src.is_file():
            _atomic_copy(src, master_dir / src.name)
    shutil.rmtree(tmp_ext, ignore_errors=True)

    for p in (extra_bin, extra_npz, extra_man):
        if not p.is_file():
            raise FileNotFoundError(f"Artifact '{artifact_name}' did not contain required file: {p.name}")
    return extra_bin, extra_npz, extra_man


def load_base_extraclean_items(
    extra_bin: pathlib.Path,
    extra_npz: pathlib.Path,
    extra_man: pathlib.Path,
    gate0_quarantine: set[str],
    holdout_stems: set[str],
    holdout_ytids: set[str],
    tv_mod: Any,
) -> tuple[list[tuple[Any, ...]], set[str], set[str], dict[str, int]]:
    """Load the exact exp-075a 2,959-clip Gate 0 ExtraClean base with Hold-Out leak guard."""
    extra_raw_recs = tv_mod.load_features_v18(extra_bin)
    man_obj = json.loads(extra_man.read_text(encoding="utf-8"))
    extra_meta_by_stem = {_norm_stem(c["stem"]): c for c in man_obj.get("clips", []) if c.get("stem")}

    extra_items: list[tuple[Any, ...]] = []
    seen_stems: set[str] = set()
    seen_ytids: set[str] = set()
    n_gate0_skipped = 0

    with np.load(extra_npz, allow_pickle=False) as extra_npz_obj:
        npz_files = set(extra_npz_obj.files)
        for r in extra_raw_recs:
            st_raw = str(r["name"])
            st_norm = _norm_stem(st_raw)
            yt = _extract_ytid(st_norm)
            if st_norm in holdout_stems or (yt and yt in holdout_ytids):
                raise AssertionError(f"Hold-Out 26 leak detected in Base ExtraClean: {st_raw}")
            if st_norm in gate0_quarantine:
                n_gate0_skipped += 1
                continue
            meta = extra_meta_by_stem.get(st_norm, {})
            t_id = int(TIER_ID_MAP.get(str(meta.get("tier") or ""), 3 if int(r["gt_jumps"]) == 0 else 2))
            sw = float(meta.get("sample_weight", 0.80))
            nw = len(tv_mod.make_windows([r], neg_intervals=None)[0])
            jgt_e = None
            rk = f"{st_raw}__rate"
            if rk in npz_files:
                rate_arr = np.asarray(extra_npz_obj[rk], dtype=np.float32)
                amask_arr = (
                    np.asarray(extra_npz_obj[f"{st_raw}__amask"], dtype=np.float32)
                    if f"{st_raw}__amask" in npz_files
                    else np.ones_like(rate_arr, dtype=np.float32)
                )
                ss_arr = (
                    np.asarray(extra_npz_obj[f"{st_raw}__ss"], dtype=np.float32)
                    if f"{st_raw}__ss" in npz_files
                    else np.ones_like(rate_arr, dtype=np.float32)
                )
                jgt_e = {"rate": rate_arr, "amask": amask_arr, "ss_gate": ss_arr, "weight": 1.0}
            extra_items.append((r, st_norm, t_id, sw, nw, tv_mod.normalize_video_stem(st_raw), jgt_e))
            seen_stems.add(st_norm)
            if yt:
                seen_ytids.add(yt)

    stats = {
        "base_raw_clips": len(extra_raw_recs),
        "base_clean_clips": len(extra_items),
        "gate0_quarantined_skipped": n_gate0_skipped,
    }
    return extra_items, seen_stems, seen_ytids, stats


def merge_additive_gold_master_items(
    base_items: list[tuple[Any, ...]],
    seen_stems: set[str],
    seen_ytids: set[str],
    additive_bin: pathlib.Path,
    additive_npz: pathlib.Path | None,
    additive_man: pathlib.Path,
    holdout_stems: set[str],
    holdout_ytids: set[str],
    tv_mod: Any,
    source_label: str = "additive_gold",
    expected_polarity: str = "any",
    require_verified_var: bool = True,
) -> tuple[list[tuple[Any, ...]], set[str], set[str], dict[str, Any]]:
    """Append 0%-Silver Gold Positive and/or Gold Hard Negative clips with dedup, polarity, and leak guards.

    - Gold Hard Negative (`gt_jumps == 0`): `(t_id=3, sw=1.0, jgt_e=None)`
    - Gold Positive (`gt_jumps > 0`): `(t_id=1, sw=1.0, jgt_e={'rate': ..., 'amask': ..., 'ss_gate': ..., 'weight': 1.0})`
      (preserves anti-`w^2` invariant with `weight=1.0` inside `jgt_e`).
    """
    if expected_polarity not in ("any", "neg_only", "pos_only"):
        raise ValueError(f"Unsupported expected_polarity={expected_polarity!r}")

    man_obj = json.loads(additive_man.read_text(encoding="utf-8"))
    if bool(man_obj.get("silver_tier_enabled", False)):
        raise ValueError(f"Additive manifest '{source_label}' must have silver_tier_enabled == False (0% Silver)")

    meta_by_name: dict[str, dict[str, Any]] = {}
    for c in man_obj.get("clips", []):
        if isinstance(c, dict):
            key = c.get("name") or c.get("stem")
            if key:
                meta_by_name[_norm_stem(str(key))] = c

    add_recs = tv_mod.load_features_v18(additive_bin)
    merged = list(base_items)
    updated_seen = set(seen_stems)
    updated_ytids = set(seen_ytids)
    n_added_pos = 0
    n_added_neg = 0
    n_with_jgt = 0
    n_dup = 0
    n_missing_ref = 0

    npz_ctx = np.load(additive_npz, allow_pickle=False) if (additive_npz is not None and additive_npz.is_file()) else None
    try:
        npz_files = set(npz_ctx.files) if npz_ctx is not None else set()
        for r in add_recs:
            st_raw = str(r["name"])
            st_norm = _norm_stem(st_raw)
            yt = _extract_ytid(st_norm)
            if st_norm in holdout_stems or (yt and yt in holdout_ytids):
                raise AssertionError(f"Hold-Out 26 leak detected in additive '{source_label}': {st_raw}")

            gt_j = int(r["gt_jumps"])
            if expected_polarity == "neg_only" and gt_j != 0:
                raise AssertionError(
                    f"Non-zero gt_jumps={gt_j} forbidden in Gold Hard Negative '{source_label}': {st_raw}"
                )
            if expected_polarity == "pos_only" and gt_j <= 0:
                raise AssertionError(
                    f"Zero gt_jumps={gt_j} forbidden in Gold Positive '{source_label}': {st_raw}"
                )

            if st_norm in updated_seen or (yt and yt in updated_ytids):
                n_dup += 1
                continue

            clip_meta = meta_by_name.get(st_norm, {})
            var_audit = clip_meta.get("var_audit") if isinstance(clip_meta, dict) else None
            if require_verified_var:
                if isinstance(var_audit, dict):
                    p1_v = var_audit.get("pose_prob")
                    p2_v = var_audit.get("ref2_handle_prob")
                    p4_v = var_audit.get("ref4_dinoraft_prob")
                    verdict_v = var_audit.get("verdict") or var_audit.get("var_verdict")
                    gate_reason_v = var_audit.get("gate_reason")
                elif isinstance(clip_meta, dict) and clip_meta.get("ref1_pose_prob") is not None:
                    p1_v = clip_meta.get("ref1_pose_prob")
                    p2_v = clip_meta.get("ref2_handle_prob")
                    p4_v = clip_meta.get("ref4_dinoraft_prob")
                    verdict_v = clip_meta.get("var_verdict") or clip_meta.get("verdict")
                    gate_reason_v = clip_meta.get("gate_reason")
                else:
                    p1_v = p2_v = p4_v = verdict_v = gate_reason_v = None
                rope_in_hand_zero_ok = (
                    gt_j == 0 and str(gate_reason_v or "") == "GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED"
                )
                verdict_bad = (
                    verdict_v is not None
                    and str(verdict_v) not in ("GOLD_POSITIVE", "GOLD_HARD_NEGATIVE")
                    and not rope_in_hand_zero_ok
                )
                if p1_v is None or p2_v is None or p4_v is None or verdict_bad:
                    n_missing_ref += 1
                    continue

            meta = meta_by_name.get(st_norm, {})
            tier_str = str(meta.get("tier") or "")
            t_id = int(TIER_ID_MAP.get(tier_str, 3 if gt_j == 0 else 1))
            if t_id == 2:
                raise AssertionError(f"Silver tier clip forbidden in 0%-Silver additive '{source_label}': {st_raw}")

            nw = len(tv_mod.make_windows([r], neg_intervals=None)[0])
            jgt_e = None
            if gt_j > 0 and npz_ctx is not None:
                rate_arr: np.ndarray | None = None
                if st_raw in npz_files:
                    rate_arr = np.asarray(npz_ctx[st_raw], dtype=np.float32)
                elif f"{st_raw}__rate" in npz_files:
                    rate_arr = np.asarray(npz_ctx[f"{st_raw}__rate"], dtype=np.float32)
                if rate_arr is not None and len(rate_arr) == len(r["ts"]):
                    amask_arr = (
                        np.asarray(npz_ctx[f"{st_raw}__amask"], dtype=np.float32)
                        if f"{st_raw}__amask" in npz_files
                        else np.ones_like(rate_arr, dtype=np.float32)
                    )
                    ss_arr = (
                        np.asarray(npz_ctx[f"{st_raw}__ss"], dtype=np.float32)
                        if f"{st_raw}__ss" in npz_files
                        else np.ones_like(rate_arr, dtype=np.float32)
                    )
                    jgt_e = {"rate": rate_arr, "amask": amask_arr, "ss_gate": ss_arr, "weight": 1.0}
                    n_with_jgt += 1

            merged.append((r, st_norm, t_id, 1.0, nw, tv_mod.normalize_video_stem(st_raw), jgt_e))
            updated_seen.add(st_norm)
            if yt:
                updated_ytids.add(yt)
            if gt_j > 0:
                n_added_pos += 1
            else:
                n_added_neg += 1
    finally:
        if npz_ctx is not None:
            npz_ctx.close()

    stats = {
        "source_label": source_label,
        "expected_polarity": expected_polarity,
        "raw_clips": len(add_recs),
        "added_clips": n_added_pos + n_added_neg,
        "added_pos": n_added_pos,
        "added_neg": n_added_neg,
        "added_with_jgt": n_with_jgt,
        "skipped_dup": n_dup,
        "skipped_missing_referee": n_missing_ref,
        "total_after_merge": len(merged),
    }
    return merged, updated_seen, updated_ytids, stats


def _load_champion_baseline_prepared_with_logits(
    jumpvex_drive_root: pathlib.Path,
    fold_indices: list[int],
    arm_val_recs: list[dict[str, Any]],
    cal_mod: Any,
) -> tuple[list[Any] | None, str, dict[str, np.ndarray] | None]:
    """Auto-locate reigning champion OOF + raw logits on Drive for paired Post-Train X-Ray v2 comparison."""
    candidates = [
        ("exp077a", jumpvex_drive_root / "experiments" / "exp077_5fold_release"),
        ("exp077a", jumpvex_drive_root / "experiments" / "exp077" / "exp077a"),
        ("exp075a", jumpvex_drive_root / "experiments" / "exp075_5fold_release"),
    ]
    needed_names = {str(r["name"]) for r in arm_val_recs if not str(r["name"]).endswith("#mlkit")}
    if not needed_names:
        return None, "champion", None
    for label, cand_dir in candidates:
        fold_files = [cand_dir / f"oof_fold_{k}.npz" for k in fold_indices]
        base_logits: dict[str, np.ndarray] = {}
        if all(fp.is_file() for fp in fold_files):
            for fp in fold_files:
                with np.load(fp, allow_pickle=False) as zf:
                    for k in zf.files:
                        base_logits[k] = np.asarray(zf[k], dtype=np.float32)
        else:
            merged_npz = cand_dir / "oof_studio_scores_v22.npz"
            if merged_npz.is_file():
                with np.load(merged_npz, allow_pickle=False) as zf:
                    for k in zf.files:
                        base_logits[k] = np.asarray(zf[k], dtype=np.float32)
            else:
                continue
        if needed_names.issubset(base_logits.keys()):
            return cal_mod.prepare_records(arm_val_recs, session=None, oof_logits=base_logits), label, base_logits
    return None, "champion", None


def _load_champion_baseline_prepared(
    jumpvex_drive_root: pathlib.Path,
    fold_indices: list[int],
    arm_val_recs: list[dict[str, Any]],
    cal_mod: Any,
) -> tuple[list[Any] | None, str]:
    """Backward-compatible wrapper returning `(baseline_prepared, baseline_label)`."""
    prep, lbl, _ = _load_champion_baseline_prepared_with_logits(
        jumpvex_drive_root, fold_indices, arm_val_recs, cal_mod
    )
    return prep, lbl


def main() -> int:
    import torch

    t0 = time.time()
    print("=== [1/5] FAIL-FAST GPU + DRIVE + KAGGLE SELF-TEST (exp-079a) ===", flush=True)
    assert torch.cuda.is_available(), "CUDA GPU not available! Start session with: colab new -s jvx --gpu T4"
    with torch.no_grad():
        _a = torch.randn(128, 128, device="cuda")
        _b = (_a @ _a.T).sum().item()
    assert np.isfinite(_b), "CUDA matmul self-test produced non-finite value"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[{time.time() - t0:5.1f}s] GPU OK: {gpu_name} | torch={torch.__version__}", flush=True)

    drive_root = pathlib.Path("/content/drive/MyDrive")
    assert drive_root.is_dir(), "Google Drive not mounted! Run: colab drivemount -s jvx"

    jumpvex_drive_root = drive_root / "Jumpvex"
    extra_dir_candidates = [
        jumpvex_drive_root / "datasets" / "Jumpvex_ExtraTrain_3618_Out",
        drive_root / "Jumpvex_ExtraTrain_3618_Out",
    ]
    extra_dir = next(
        (d for d in extra_dir_candidates if (d / "extra_train_3618_jvf8_24ch.jvxbin").is_file()),
        extra_dir_candidates[-1],
    )
    extra_bin = extra_dir / "extra_train_3618_jvf8_24ch.jvxbin"
    extra_npz = extra_dir / "extra_train_3618_targets.npz"
    extra_man = extra_dir / "extra_train_3618_manifest.json"
    for _p in (extra_bin, extra_npz, extra_man):
        assert _p.is_file(), f"Missing 3,618-clip Extra Train base file: {_p}"

    kaggle_candidates = [
        drive_root / "kaggle.json",
        drive_root / "Colab Notebooks" / "kaggle.json",
        pathlib.Path.home() / ".kaggle" / "kaggle.json",
    ]
    kaggle_json = next((p for p in kaggle_candidates if p.is_file()), None)
    kaggle_user = ""
    k_headers: dict[str, str] = {}
    if kaggle_json is not None:
        _kd = json.loads(kaggle_json.read_text(encoding="utf-8"))
        kaggle_user = str(_kd["username"]).strip()
        kaggle_key = str(_kd["key"]).strip()
        k_headers = {
            "Authorization": "Basic " + base64.b64encode(f"{kaggle_user}:{kaggle_key}".encode()).decode("ascii"),
            "User-Agent": "Mozilla/5.0 (compatible; Jumpvex-ColabCLI/1.0)",
        }

    out_root = jumpvex_drive_root / "experiments" / "exp079"
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_root = pathlib.Path("/tmp/jumpvex_exp079_additive_127")
    tmp_root.mkdir(parents=True, exist_ok=True)
    repo_dir = tmp_root / "Jumpvex"

    print("=== [2/5] SYNC JUMPVEX REPO + FETCH CORE 24-CH + ADDITIVE GOLD MASTERS ===", flush=True)
    if not (repo_dir / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/iganramdani/Jumpvex.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=True)

    pipe_dir = repo_dir / "training" / "vm_pipeline"
    ds_dir = repo_dir / "training" / "dataset"
    if str(pipe_dir) not in sys.path:
        sys.path.insert(0, str(pipe_dir))

    import calibrate_ai08 as cal
    import extra_train_gate0_filter as g0
    import train_v20 as tv
    import dataset_audit as da
    import xray_oof as xoof

    def _kaggle_fetch_kernel_file(slug: str, filename: str, dst: pathlib.Path) -> pathlib.Path:
        if dst.is_file():
            return dst
        by_name: dict[str, str] = {}
        page_token = ""
        for _ in range(25):
            params = {"userName": kaggle_user, "kernelSlug": slug}
            if page_token:
                params["pageToken"] = page_token
            url = f"https://www.kaggle.com/api/v1/kernels/output?{urllib.parse.urlencode(params)}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=k_headers), timeout=45) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
            batch = meta.get("files") or []
            for f_entry in batch:
                by_name[str(f_entry["fileName"])] = str(f_entry["url"])
            page_token = str(meta.get("nextPageToken") or "").strip()
            if not page_token or not batch:
                break
        if filename not in by_name:
            raise FileNotFoundError(f"Missing {filename} in {kaggle_user}/{slug}")
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with urllib.request.urlopen(urllib.request.Request(by_name[filename], headers=k_headers), timeout=180) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        os.replace(tmp, dst)
        return dst

    core_cache_dir = jumpvex_drive_root / "cache"
    core_drive_candidates = [
        core_cache_dir / "features_v19_core_24ch.jvxbin",
        drive_root / "Jumpvex_Core_Cache" / "features_v19_core_24ch.jvxbin",
        extra_dir / "features_v19_core_24ch.jvxbin",
    ]
    core_bin = tmp_root / "features_v19_core_24ch.jvxbin"
    if not _is_valid_24ch(core_bin, tv.NUM_CHANNELS):
        for _cand in core_drive_candidates:
            if _is_valid_24ch(_cand, tv.NUM_CHANNELS):
                shutil.copy2(_cand, core_bin)
                print(f"[{time.time() - t0:5.1f}s] Core 24-ch HIT Drive cache: {_cand}", flush=True)
                break
    if not _is_valid_24ch(core_bin, tv.NUM_CHANNELS):
        assert kaggle_json is not None, "Core cache not in Drive and kaggle.json not found in MyDrive or ~/.kaggle"
        core_zip = _kaggle_fetch_kernel_file(
            "jumpvex-core-dataset-cpu", "jumpvex_core_dataset.zip", tmp_root / "jumpvex_core_dataset.zip"
        )
        core_ext = tmp_root / "core_ext"
        core_ext.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(core_zip, "r") as zf:
            zf.extractall(core_ext)
        cands = [c for c in sorted(core_ext.rglob("*.jvxbin")) if _is_valid_24ch(c, tv.NUM_CHANNELS)]
        if cands:
            shutil.copy2(cands[0], core_bin)
        else:
            poses_dirs = [d for d in core_ext.rglob("poses") if d.is_dir()]
            assert poses_dirs, f"No 24-ch .jvxbin or poses/ in {core_zip}"
            core_ds = poses_dirs[0].parent
            for mf in ds_dir.glob("*"):
                if mf.is_file() and mf.suffix in (".csv", ".tsv", ".json") and not (core_ds / mf.name).exists():
                    shutil.copy2(mf, core_ds / mf.name)
            subprocess.run(
                [
                    sys.executable,
                    str(pipe_dir / "extract_poses.py"),
                    "--dataset-dir",
                    str(core_ds),
                    "--gt-csv",
                    str(ds_dir / "ground_truth_all_videos.csv"),
                    "--extra-gt-csv",
                    str(ds_dir / "ground_truth_new51_pseudo.csv"),
                    "--verified-groups",
                    str(ds_dir / "verified_groups.csv"),
                    "--out-bin",
                    str(core_bin),
                    "--out-manifest",
                    str(tmp_root / "manifest_v19_core.tsv"),
                ],
                check=True,
            )
    assert _is_valid_24ch(core_bin, tv.NUM_CHANNELS), f"Core features invalid: {core_bin}"
    _drive_cache_dst = core_cache_dir / "features_v19_core_24ch.jvxbin"
    if not _is_valid_24ch(_drive_cache_dst, tv.NUM_CHANNELS):
        try:
            core_cache_dir.mkdir(parents=True, exist_ok=True)
            _atomic_copy(core_bin, _drive_cache_dst)
            print(f"[{time.time() - t0:5.1f}s] Cached Core 24-ch to Drive: {_drive_cache_dst}", flush=True)
        except Exception as _ce:
            print(f"[{time.time() - t0:5.1f}s] WARN: Drive Core cache save skipped: {_ce}", flush=True)
    print(f"[{time.time() - t0:5.1f}s] Core 24-ch JVF8 ready: {core_bin.stat().st_size / 1e6:.2f} MB", flush=True)

    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()

    # 1) exp-077a existing additive HN masters
    gaps_dir = jumpvex_drive_root / "ExtraTrain_JumpScore_Gaps"
    gaps_bin, gaps_npz, gaps_man = ensure_extra_master_on_drive(
        gaps_dir,
        repo=DEFAULT_REPO,
        artifact_name=JUMPSCORE_GAPS_ARTIFACT,
        github_token=gh_token,
    )
    assert _is_valid_24ch(gaps_bin, tv.NUM_CHANNELS), f"Invalid 24-ch JVF8 in {gaps_bin}"
    print(f"[{time.time() - t0:5.1f}s] JumpScore Gaps HN ready: {gaps_bin} ({gaps_bin.stat().st_size / 1e3:.1f} KB)", flush=True)

    portrait_triple: tuple[pathlib.Path, pathlib.Path, pathlib.Path] | None = None
    portrait_dir = jumpvex_drive_root / "ExtraTrain_Commercial_Portrait_HN"
    try:
        p_bin, p_npz, p_man = ensure_extra_master_on_drive(
            portrait_dir,
            repo=DEFAULT_REPO,
            artifact_name=PORTRAIT_HN_ARTIFACT,
            github_token=gh_token,
        )
        if _is_valid_24ch(p_bin, tv.NUM_CHANNELS):
            portrait_triple = (p_bin, p_npz, p_man)
            print(f"[{time.time() - t0:5.1f}s] Optional Portrait HN ready: {p_bin} ({p_bin.stat().st_size / 1e3:.1f} KB)", flush=True)
    except Exception as _pe:
        print(f"[{time.time() - t0:5.1f}s] Optional Portrait HN skipped: {_pe}", flush=True)

    # 2) NEW Batch A2: OpenVid-1M Boxing/Cardio Gold HN (+23)
    ov1m_dir = jumpvex_drive_root / "ExtraTrain_OpenVid1M_Dual_HN"
    ov1m_bin, ov1m_npz, ov1m_man = ensure_extra_master_on_drive(
        ov1m_dir,
        repo=DEFAULT_REPO,
        artifact_name=OPENVID1M_HN_ARTIFACT,
        github_token=gh_token,
    )
    assert _is_valid_24ch(ov1m_bin, tv.NUM_CHANNELS), f"Invalid 24-ch JVF8 in {ov1m_bin}"
    print(f"[{time.time() - t0:5.1f}s] NEW OpenVid-1M Boxing/Cardio HN ready: {ov1m_bin} ({ov1m_bin.stat().st_size / 1e3:.1f} KB)", flush=True)

    # 3) NEW Batch B: Wave 3 Gold Positives K700-2020 + UCF-101 + Wan (+104)
    w3_dir = jumpvex_drive_root / "ExtraTrain_Wave3_Pos_K700_UCF"
    w3_bin, w3_npz, w3_man = ensure_extra_master_on_drive(
        w3_dir,
        repo=DEFAULT_REPO,
        artifact_name=WAVE3_POS_ARTIFACT,
        github_token=gh_token,
    )
    assert _is_valid_24ch(w3_bin, tv.NUM_CHANNELS), f"Invalid 24-ch JVF8 in {w3_bin}"
    print(f"[{time.time() - t0:5.1f}s] NEW Wave 3 Gold Pos ready: {w3_bin} ({w3_bin.stat().st_size / 1e6:.2f} MB)", flush=True)

    print("=== [3/5] LOAD CORE PF + BASE 2,959 EXTRACLEAN + EXP-077A HN + NEW +127 GOLD MASTERS ===", flush=True)
    core_records = tv.load_features_v18(core_bin)
    core_records, n_ijrc = tv.filter_ijrc_records(core_records, exclude_ijrc=True)
    groups_map = tv.load_verified_groups_map(ds_dir / "verified_groups.csv")
    folds = tv.validate_training_sources(core_records, groups_map, ds_dir)
    neg_intervals = tv.load_negative_intervals_map(ds_dir / "intervals.csv")
    jgt_core_npz = ds_dir / "jgt_v12_full_30hz_distill.npz"
    core_jgt_map = tv.load_jgt_distill_npz(jgt_core_npz, ds_dir, tier1_boost=1.35) if jgt_core_npz.exists() else {}

    holdout_stems: set[str] = set()
    holdout_ytids: set[str] = set()
    for line in (ds_dir / "manifest_holdout20.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if parts and parts[0]:
            holdout_stems.add(_norm_stem(parts[0]))
    with (ds_dir / "ground_truth_holdout20.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("filename"):
                holdout_stems.add(_norm_stem(row["filename"]))
    for st in list(holdout_stems):
        yt = _extract_ytid(st)
        if yt:
            holdout_ytids.add(yt)

    gate0_quarantine_path = ds_dir / "extra_train_3618_gate0_quarantine.json"
    assert gate0_quarantine_path.is_file(), f"Missing Gate 0 quarantine registry: {gate0_quarantine_path}"
    gate0_quarantine = {_norm_stem(s) for s in g0.load_gate0_quarantine_stems(gate0_quarantine_path)}
    assert len(gate0_quarantine) >= 600, f"Unexpectedly small Gate 0 quarantine set: {len(gate0_quarantine)}"

    extra_items, seen_stems, seen_ytids, base_stats = load_base_extraclean_items(
        extra_bin, extra_npz, extra_man, gate0_quarantine, holdout_stems, holdout_ytids, tv
    )
    additive_stats_list: list[dict[str, Any]] = []

    extra_items, seen_stems, seen_ytids, gaps_stats = merge_additive_gold_master_items(
        extra_items,
        seen_stems,
        seen_ytids,
        gaps_bin,
        gaps_npz,
        gaps_man,
        holdout_stems,
        holdout_ytids,
        tv,
        source_label="jumpscore_gaps_hn",
        expected_polarity="neg_only",
    )
    assert gaps_stats["added_clips"] > 0, f"JumpScore Gaps HN added 0 clips: {gaps_stats}"
    additive_stats_list.append(gaps_stats)

    if portrait_triple is not None:
        p_bin, p_npz, p_man = portrait_triple
        extra_items, seen_stems, seen_ytids, portrait_stats = merge_additive_gold_master_items(
            extra_items,
            seen_stems,
            seen_ytids,
            p_bin,
            p_npz,
            p_man,
            holdout_stems,
            holdout_ytids,
            tv,
            source_label="commercial_portrait_hn",
            expected_polarity="neg_only",
        )
        additive_stats_list.append(portrait_stats)

    extra_items, seen_stems, seen_ytids, ov1m_stats = merge_additive_gold_master_items(
        extra_items,
        seen_stems,
        seen_ytids,
        ov1m_bin,
        ov1m_npz,
        ov1m_man,
        holdout_stems,
        holdout_ytids,
        tv,
        source_label="openvid1m_boxing_cardio_hn",
        expected_polarity="neg_only",
    )
    assert ov1m_stats["added_clips"] > 0, f"OpenVid-1M HN added 0 clips: {ov1m_stats}"
    additive_stats_list.append(ov1m_stats)

    extra_items, seen_stems, seen_ytids, w3_stats = merge_additive_gold_master_items(
        extra_items,
        seen_stems,
        seen_ytids,
        w3_bin,
        w3_npz,
        w3_man,
        holdout_stems,
        holdout_ytids,
        tv,
        source_label="wave3_pos_k700_ucf_wan",
        expected_polarity="pos_only",
    )
    assert w3_stats["added_clips"] > 0, f"Wave 3 Gold Pos added 0 clips: {w3_stats}"
    additive_stats_list.append(w3_stats)

    total_added = sum(int(s["added_clips"]) for s in additive_stats_list)
    total_added_pos = sum(int(s["added_pos"]) for s in additive_stats_list)
    total_added_neg = sum(int(s["added_neg"]) for s in additive_stats_list)
    print(
        f"[{time.time() - t0:5.1f}s] Loaded Core={len(core_records)} (excl IJRC={n_ijrc}) | "
        f"BaseExtraClean={base_stats['base_clean_clips']} (Gate0Skipped={base_stats['gate0_quarantined_skipped']}) + "
        f"AdditiveGold={total_added} (Pos={total_added_pos}, HN={total_added_neg}) => "
        f"TotalExtra={len(extra_items)} (0% Silver, 0 Hold-Out leaks)",
        flush=True,
    )
    for st_entry in additive_stats_list:
        print(
            f"    + {st_entry['source_label']}: added={st_entry['added_clips']} "
            f"(pos={st_entry['added_pos']}, neg={st_entry['added_neg']}, jgt={st_entry['added_with_jgt']}) "
            f"dup={st_entry['skipped_dup']}",
            flush=True,
        )

    arms = [
        ("exp079a", repo_dir / "training" / "configs" / "exp079a_config.json"),
    ]
    fast_fail_folds = [int(x) for x in os.environ.get("JUMPVEX_SCREEN_FOLDS", "0,1").split(",") if x.strip()]

    source_audits = [
        da.audit_manifest_file(gaps_man, source_label="jumpscore_gaps_hn", stats_override=additive_stats_list[0]),
    ]
    _idx_s = 1
    if portrait_triple is not None:
        source_audits.append(
            da.audit_manifest_file(portrait_triple[2], source_label="commercial_portrait_hn", stats_override=additive_stats_list[_idx_s])
        )
        _idx_s += 1
    source_audits.append(
        da.audit_manifest_file(ov1m_man, source_label="openvid1m_boxing_cardio_hn", stats_override=additive_stats_list[_idx_s])
    )
    source_audits.append(
        da.audit_manifest_file(w3_man, source_label="wave3_pos_k700_ucf_wan", stats_override=additive_stats_list[_idx_s + 1])
    )
    pre_audit = da.build_pre_train_dataset_audit(
        core_records, extra_items, source_audits=source_audits, base_stats=base_stats
    )
    _atomic_write_json(out_root / "pre_train_dataset_audit.json", pre_audit)
    print("\n" + da.format_pre_train_dataset_audit(pre_audit), flush=True)

    print("=== [4/5] RUN 2-FOLD SCREENING (exp-079a: Fold 0 + Fold 1 Additive +104 Pos + +23 HN) ON T4 GPU ===", flush=True)
    verdict_all: dict[str, dict[str, Any]] = {}

    for arm_name, cfg_path in arms:
        arm_out = out_root / arm_name
        arm_out.mkdir(parents=True, exist_ok=True)
        arm_tmp = tmp_root / arm_name
        arm_tmp.mkdir(parents=True, exist_ok=True)
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cm = raw_cfg["model"]
        ct = raw_cfg["training"]

        hp = {
            "lr": float(ct["lr"]),
            "warmup_epochs": int(ct["warmup_epochs"]),
            "pos_weight": float(ct["pos_weight"]),
            "focal_gamma": float(ct["focal_gamma"]),
            "count_loss_weight": float(ct["count_loss_weight"]),
            "studio_arch": str(cm["studio_arch"]),
            "use_ema": True,
            "hard_neg_mult": float(ct["hard_neg_mult"]),
            "margin_weight": float(cm["margin_weight"]),
            "shuffle_loss_weight": float(cm["shuffle_loss_weight"]),
            "shuffle_veto_scale": float(cm["shuffle_veto_scale"]),
            "shuffle_veto_thresh": float(cm["shuffle_veto_thresh"]),
            "weight_decay": float(ct["weight_decay"]),
            "p_audio_dropout": float(ct["p_audio_dropout"]),
            "p_ch19_drop": float(ct["p_ch19_drop"]),
            "head_dropout": float(cm["head_dropout"]),
            "studio_hidden": int(cm["studio_hidden"]),
            "feature_noise_std": float(ct["feature_noise_std"]),
            "time_mask_prob": float(ct["time_mask_prob"]),
            "p_wrist_y_drop": float(ct["p_wrist_y_drop"]),
            "p_extra24_drop": float(ct["p_extra24_drop"]),
            "p_low_lift_aug": float(ct["p_low_lift_aug"]),
            "ckpt_min_agg80": float(ct["ckpt_min_agg80"]),
            "p_time_stretch": float(ct["p_time_stretch"]),
            "valley_weight": float(ct["valley_weight"]),
            "ohem_top_frac": float(ct["ohem_top_frac"]),
            "supcon_weight": float(ct["supcon_weight"]),
            "supcon_temp": float(ct["supcon_temp"]),
            "supcon_proj_dim": int(ct["supcon_proj_dim"]),
            "group_dro_eta": float(ct["group_dro_eta"]),
            "swa_start_frac": float(ct["swa_start_frac"]),
            "soup_top_k": int(ct["soup_top_k"]),
            "low_lift_scale_min": float(ct["low_lift_scale_min"]),
            "expected_count_weight": float(ct["expected_count_weight"]),
            "global_gatekeeper": bool(cm["global_gatekeeper"]),
            "clip_gate_weight": float(cm["clip_gate_weight"]),
            "gate_bias_scale": float(cm["gate_bias_scale"]),
            "ssl_pretrain_epochs": int(ct["ssl_pretrain_epochs"]),
            "ssl_mask_ratio": float(ct["ssl_mask_ratio"]),
            "distill_alpha": float(ct["distill_alpha"]),
            "distill_temp": float(ct["distill_temp"]),
            "jgt_distill_weight": float(ct["jgt_distill_weight"]),
            "jgt_distill_amask_weight": float(ct["jgt_distill_amask_weight"]),
            "jgt_distill_ss_veto_weight": float(ct["jgt_distill_ss_veto_weight"]),
            "jgt_window_sec": float(ct["jgt_window_sec"]),
            "jgt_warmup_epochs": int(ct["jgt_warmup_epochs"]),
            "jgt_peak_mass": float(ct["jgt_peak_mass"]),
            "neg_lse_weight": float(ct["neg_lse_weight"]),
            "neg_lse_beta": float(ct["neg_lse_beta"]),
            "neg_lse_margin": float(ct["neg_lse_margin"]),
            "neg_lse_topk_frac": float(ct["neg_lse_topk_frac"]),
            "preveto_nlse_weight": float(ct["preveto_nlse_weight"]),
            "shuf_fp_boost": float(ct["shuf_fp_boost"]),
            "pause_boundary_weight": float(ct["pause_boundary_weight"]),
            "pause_suppress_ch3": bool(ct["pause_suppress_ch3"]),
            "ckpt_max_epoch": int(ct["ckpt_max_epoch"]),
            "extra_loss_weighting": bool(ct["extra_loss_weighting"]),
            "extra_max_windows": int(ct["extra_max_windows"]),
            "extra_neg_ratio": float(ct["extra_neg_ratio"]),
            "studio_tslib_enhance": bool(cm["studio_tslib_enhance"]),
            "p_mag_warp": float(ct["p_mag_warp"]),
            "p_win_warp": float(ct["p_win_warp"]),
            "live_tslib_aux_weight": float(ct["live_tslib_aux_weight"]),
            "focal_gamma_pos": ct.get("focal_gamma_pos", 0.0),
            "ema_margin_weight": float(ct["ema_margin_weight"]),
            "ema_margin_gap": float(ct["ema_margin_gap"]),
            "ema_margin_momentum": float(ct["ema_margin_momentum"]),
            "ckpt_val_weight": float(ct["ckpt_val_weight"]),
            "ckpt_agg80_weight": float(ct["ckpt_agg80_weight"]),
            "ckpt_agg80_cap": float(ct["ckpt_agg80_cap"]),
            "ckpt_neg_max_weight": float(ct["ckpt_neg_max_weight"]),
            "ckpt_neg_max_thresh": float(ct["ckpt_neg_max_thresh"]),
            "loss_mode": str(ct.get("loss_mode", "legacy")),
            "clean4_tversky_weight": float(ct.get("clean4_tversky_weight", 0.35)),
            "clean4_tversky_delta": float(ct.get("clean4_tversky_delta", 0.60)),
            "clean4_smooth_weight": float(ct.get("clean4_smooth_weight", 0.15)),
            "clean4_smooth_tau": float(ct.get("clean4_smooth_tau", 4.0)),
            "clean4_hn_weight": float(ct.get("clean4_hn_weight", 1.25)),
            "clean4_hn_topk_frac": float(ct.get("clean4_hn_topk_frac", 0.10)),
            "clean4_hn_margin": (None if ct.get("clean4_hn_margin") is None else float(ct["clean4_hn_margin"])),
            "clean4_count_weight": float(ct.get("clean4_count_weight", 0.35)),
            "clean4_count_delta": float(ct.get("clean4_count_delta", 1.5)),
        }

        arm_oof_logits: dict[str, np.ndarray] = {}
        arm_val_recs: list[dict[str, Any]] = []
        fold_reports: dict[str, dict[str, Any]] = {}

        for fold_idx in fast_fail_folds:
            tr_idx, va_idx = folds[fold_idx]
            tr_core = [core_records[i] for i in tr_idx]
            va_recs = [core_records[i] for i in va_idx]
            arm_val_recs.extend([r for r in va_recs if not str(r["name"]).endswith("#mlkit")])

            saved_oof = arm_out / f"oof_fold_{fold_idx}.npz"
            saved_sum = arm_out / f"fold_{fold_idx}_summary.json"
            if saved_oof.is_file() and saved_sum.is_file():
                print(f"[{time.time() - t0:5.1f}s] RESUME {arm_name} Fold {fold_idx} from Drive", flush=True)
                with np.load(saved_oof, allow_pickle=False) as zf:
                    for k in zf.files:
                        arm_oof_logits[k] = np.asarray(zf[k], dtype=np.float32)
                fold_reports[f"fold_{fold_idx}"] = json.loads(saved_sum.read_text(encoding="utf-8"))
                continue

            ft0 = time.time()
            val_stems = {_norm_stem(r["name"]) for r in va_recs}
            core_n_wins = len(tv.make_windows(tv.apply_reviewed_zero_jump_overrides(tr_core), neg_intervals=neg_intervals)[0])
            ex_recs_fold, ex_tids_fold, ex_ws_fold = [], [], []
            jgt_fold = dict(core_jgt_map)
            for r, st_norm, t_id, sw, nw, canon, jgt_e in extra_items:
                if st_norm in val_stems:
                    continue
                ex_recs_fold.append(r)
                ex_tids_fold.extend([t_id] * nw)
                ex_ws_fold.extend([sw] * nw)
                if jgt_e is not None:
                    jgt_fold[canon] = jgt_e

            print(
                f"\n--- [{arm_name}] Fold {fold_idx} | Core={len(tr_core)} + Extra={len(ex_recs_fold)} "
                f"(Base={base_stats['base_clean_clips']} + AddGold={total_added}) | "
                f"Val={len(va_recs)} | oof_epochs={ct['oof_epochs']} ssl={ct['ssl_pretrain_epochs']} ---",
                flush=True,
            )
            _, fold_studio, _, _ = tv.train(
                tr_core + ex_recs_fold,
                epochs=int(ct["oof_epochs"]),
                seed=42 + fold_idx,
                device="cuda",
                val_records=va_recs,
                neg_intervals=neg_intervals,
                batch_size=int(ct["batch_size"]),
                studio_only=True,
                groups_map=groups_map,
                jgt_distill_map=jgt_fold,
                telemetry_dir=arm_tmp,
                fold_index=fold_idx,
                win_tier_ids=[0] * core_n_wins + ex_tids_fold,
                win_tier_weights=[1.0] * core_n_wins + ex_ws_fold,
                **hp,
            )
            fold_studio = fold_studio.eval().cpu()

            local_ckpt = arm_tmp / f"studio_fold{fold_idx}.pt"
            torch.save(
                {
                    "arm": arm_name,
                    "fold_index": fold_idx,
                    "studio_state_dict": {k: v.detach().cpu() for k, v in fold_studio.state_dict().items()},
                    "hp": hp,
                },
                local_ckpt,
            )
            _atomic_copy(local_ckpt, arm_out / local_ckpt.name)

            local_scores: dict[str, np.ndarray] = {}
            with torch.no_grad():
                for rec in va_recs:
                    name = str(rec["name"])
                    if name.endswith("#mlkit"):
                        continue
                    feats = np.nan_to_num(np.asarray(rec["feats"], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
                    logits = np.full((len(feats), tv.NUM_OUTPUTS), -16.0, dtype=np.float32)
                    for lo, hi in tv.studio_session_ranges(rec["ts"], features=feats):
                        if hi - lo < 3:
                            continue
                        logits[lo:hi] = fold_studio(torch.from_numpy(feats[None, lo:hi, :]))[0].numpy().astype(np.float32)
                    local_scores[name] = logits
                    arm_oof_logits[name] = logits

            local_oof = arm_tmp / f"oof_fold_{fold_idx}.npz"
            np.savez_compressed(local_oof, **local_scores)
            _atomic_copy(local_oof, saved_oof)

            for fn in (f"fold_{fold_idx}_summary.json", f"oof_diag_fold_{fold_idx}.json"):
                fp = arm_tmp / fn
                if fp.is_file():
                    _atomic_copy(fp, arm_out / fn)
            fold_reports[f"fold_{fold_idx}"] = json.loads(saved_sum.read_text(encoding="utf-8")) if saved_sum.is_file() else {}
            print(f"[{time.time() - t0:5.1f}s] SAVED {arm_name} Fold {fold_idx} in {(time.time() - ft0) / 60:.2f} min", flush=True)

        prepared = cal.prepare_records(arm_val_recs, session=None, oof_logits=arm_oof_logits)
        all_idx = list(range(len(prepared)))
        ub_best = None
        fp2_best = None
        for cand in cal.candidate_grid():
            res = cal.score_records(prepared, all_idx, cand, neg_intervals)
            row = {
                "strict_acc": round(float(res["strict_acc"]), 2),
                "vol_acc": round(float(res["vol_acc"]), 2),
                "negative_fp": int(res["negative_fp"]),
                "threshold": round(float(cand.threshold), 2),
                "offenders": res.get("offending_intervals", res.get("offenders", [])),
            }
            if ub_best is None or (row["strict_acc"], -row["negative_fp"]) > (ub_best["strict_acc"], -ub_best["negative_fp"]):
                ub_best = row
            if row["negative_fp"] <= 2 and row["threshold"] <= 0.85:
                if fp2_best is None or (row["strict_acc"], -row["negative_fp"]) > (fp2_best["strict_acc"], -fp2_best["negative_fp"]):
                    fp2_best = row

        villain_fp = {v: 0 for v in TOP3_VILLAINS}
        for off in (ub_best or {}).get("offenders", []):
            fn = str(off.get("filename", ""))
            for v in TOP3_VILLAINS:
                if v in fn:
                    villain_fp[v] += int(off.get("false_peaks", off.get("fp", 0)))
        villain_fp["combined"] = sum(villain_fp[v] for v in TOP3_VILLAINS)

        agg80s = [float(fold_reports[f"fold_{k}"].get("best_agg80", 0.0)) for k in fast_fail_folds]
        corrs = [
            float((fold_reports[f"fold_{k}"].get("val_diag") or fold_reports[f"fold_{k}"].get("best_val_diag") or {}).get("val_corr_p0_p3", 0.0))
            for k in fast_fail_folds
        ]
        b_eps = [int(fold_reports[f"fold_{k}"].get("selected_best_epoch", 0)) for k in fast_fail_folds]
        gates = {
            "A_val_agg80_ge_050": all(x >= 0.50 for x in agg80s),
            "B_corr_p0_p3_gt_020": all(x > 0.20 for x in corrs),
            "C_best_epoch_lt_62": all(0 < e < 62 for e in b_eps),
            "D_ub_strict_ge_79": bool(ub_best and ub_best["strict_acc"] >= 79.0),
            "E_fp2_strict_ge_74": bool(fp2_best and fp2_best["strict_acc"] >= 74.0),
            "F_villain_fp_le_6": villain_fp["combined"] <= 6,
        }
        baseline_prepared, baseline_label, baseline_logits = _load_champion_baseline_prepared_with_logits(
            jumpvex_drive_root, fast_fail_folds, arm_val_recs, cal
        )
        xray_v2 = xoof.compute_post_train_xray_v2(
            prepared,
            neg_intervals,
            cal,
            baseline_prepared=baseline_prepared,
            baseline_label=baseline_label,
            raw_oof_logits=arm_oof_logits,
            base_oof_logits=baseline_logits,
            dataset_dir=ds_dir,
        )
        _atomic_write_json(arm_out / "xray_v2_report.json", xray_v2)
        print("\n" + xoof.format_post_train_xray_v2(xray_v2), flush=True)

        verdict_all[arm_name] = {
            "videos_scored": len(prepared),
            "ub_best": {k: v for k, v in (ub_best or {}).items() if k != "offenders"},
            "fp_le_2_best": {k: v for k, v in fp2_best.items() if k != "offenders"} if fp2_best else None,
            "villain_fp": villain_fp,
            "fold_agg80": [round(x, 4) for x in agg80s],
            "fold_corr_p0_p3": [round(x, 4) for x in corrs],
            "fold_best_epoch": b_eps,
            "gates": gates,
            "gates_passed": sum(1 for v in gates.values() if v),
            "xray_v2_summary": {
                "focus_threshold": xray_v2["focus_threshold"],
                "baseline_label": xray_v2["baseline_label"],
                "confidence_margin": xray_v2["confidence_margin"],
                "dead_positives_count": len(xray_v2["dead_positives"]),
                "paired_bootstrap_at_focus": xray_v2["paired_bootstrap_at_focus"],
            },
        }

    verdict_path = out_root / "exp079a_2fold_verdict.json"
    _atomic_write_json(
        verdict_path,
        {
            "gpu": gpu_name,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "base_extraclean_stats": base_stats,
            "additive_sources": additive_stats_list,
            "total_extra_clips": len(extra_items),
            "arms": verdict_all,
        },
    )

    print("\n" + "=" * 72, flush=True)
    print(f"ALL DONE in {(time.time() - t0) / 60.0:.2f} min on {gpu_name}!", flush=True)
    print(f"Saved to: {out_root}", flush=True)
    print(json.dumps(verdict_all, indent=2), flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

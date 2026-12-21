#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm (80 vCPU) Shard Worker for Hugging Face `lmms-lab-encoder/JumpScore`
(100% Full 4-Referee AI Global VAR SOP, 0% Silver Tier).

Modes:
  1. `--fetch-ref4-only --ref4-dir <dir>`
     Downloads `jgt_v13_referee4_folds.zip` once from Kaggle kernel output
     `{KAGGLE_USERNAME}/jumpvex-ref4-dinoraft-train` using pure-Python stdlib REST API.
  2. `--shard-id <0..19> --num-shards 20 --ref4-dir <dir> --out-dir <dir>`
     Downloads ONLY this shard's assigned JumpScore MP4 clips (~9-10 clips/worker),
     runs Full 4-Referee AI Global VAR live (Ref1 Pose + Ref2 Eyes + Ref3 Ears + Ref4 DINOv2+RAFT),
     applies strict Binary Quality Gate (GOLD_POSITIVE IN vs QUARANTINE OUT, 0% Silver),
     builds exact per-frame Gaussian targets from JumpScore human jump timestamps,
     deletes all raw MP4/WAV/TSV files immediately per clip, and writes JVF8 outputs compatible
     with `kaggle_merge_extra_train_master.py`.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Heavy CV/ML modules are imported lazily inside main() so --fetch-ref4-only runs on pure stdlib.

HF_REPO_ID = "lmms-lab-encoder/JumpScore"
REF4_KERNEL_SLUG = "jumpvex-ref4-dinoraft-train"
AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_jumpscore_hf_binary_gate"


def _kaggle_auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def fetch_ref4_weights_from_kaggle(ref4_dir: Path, kernel_slug: str = REF4_KERNEL_SLUG) -> Path:
    """Download `jgt_v13_referee4_folds.zip` from Kaggle kernel output via pure-Python stdlib."""
    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    api_key = os.environ.get("KAGGLE_KEY", "").strip()
    if not username or not api_key:
        raise RuntimeError("Missing KAGGLE_USERNAME or KAGGLE_KEY environment variables")

    hdr = _kaggle_auth_header(username, api_key)
    ref4_dir.mkdir(parents=True, exist_ok=True)

    meta_url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={kernel_slug}"
    req = urllib.request.Request(meta_url, headers=hdr)
    with urllib.request.urlopen(req, timeout=60) as resp:
        meta = json.loads(resp.read().decode("utf-8", errors="replace"))

    files = meta.get("files") or []
    target_url = None
    target_name = "jgt_v13_referee4_folds.zip"
    for f in files:
        fname = str(f.get("fileName") or f.get("name") or "")
        furl = str(f.get("url") or "")
        if "jgt_v13_referee4_folds.zip" in fname and furl:
            target_url = furl
            target_name = Path(fname).name
            break

    if not target_url:
        raise FileNotFoundError(
            f"Could not find jgt_v13_referee4_folds.zip in Kaggle kernel output {username}/{kernel_slug}"
        )

    out_path = ref4_dir / target_name
    dl_req = urllib.request.Request(target_url, headers=hdr)
    with urllib.request.urlopen(dl_req, timeout=180) as resp, open(out_path, "wb") as fh:
        shutil.copyfileobj(resp, fh)

    if not out_path.is_file() or out_path.stat().st_size < 10_000:
        raise RuntimeError(f"Downloaded Ref4 archive is unexpectedly small: {out_path}")
    return out_path


def parse_jumpscore_timestamps(answer_raw: Any, max_time_s: float | None = None) -> list[float]:
    """Parse JumpScore JSON timestamp list `[0.28, 4.44, ...]` into sorted positive floats."""
    vals: list[Any] = []
    if isinstance(answer_raw, (list, tuple)):
        vals = list(answer_raw)
    elif isinstance(answer_raw, str):
        s = answer_raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                vals = parsed
        except Exception:
            vals = re.findall(r"\d+(?:\.\d+)?", s)

    out: list[float] = []
    for v in vals:
        try:
            fv = float(v)
        except Exception:
            continue
        if not math.isfinite(fv) or fv < 0.0:
            continue
        if max_time_s is not None and fv > max_time_s:
            continue
        out.append(fv)
    out.sort()
    return out


def build_timestamp_targets(
    ts_ms: np.ndarray,
    jump_times_s: list[float],
    sigma_ms: float = 75.0,
) -> np.ndarray:
    """Build smooth per-frame Gaussian target probabilities [0..1] centered on JumpScore timestamps."""
    t_len = int(len(ts_ms))
    if t_len == 0:
        return np.zeros(0, dtype=np.float32)
    target = np.zeros(t_len, dtype=np.float32)
    if not jump_times_s:
        return target

    ts_f = ts_ms.astype(np.float64)
    inv_2s2 = 0.5 / (max(10.0, float(sigma_ms)) ** 2)
    for jt_s in jump_times_s:
        jt_ms = float(jt_s) * 1000.0
        g = np.exp(-((ts_f - jt_ms) ** 2) * inv_2s2).astype(np.float32)
        target = np.maximum(target, g)
    return np.clip(target, 0.0, 1.0)


def make_jumpscore_clip_stem(clip_id: str, video_path: str) -> str:
    """Deterministic ASCII clip stem for JumpScore Hugging Face clips."""
    raw_key = f"jumpscore/{clip_id}/{video_path}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", str(clip_id)).strip("_")[:20] or "clip"
    return f"pos_jumpscore_hf_{clean}_{digest}"


def evaluate_jumpscore_binary_gate(
    var_dec: Any,
    dinoraft_prob: float | None,
    valid_gt_count: int,
    min_jumps: int = 3,
) -> tuple[bool, str]:
    """
    Strict Full 4-Referee Binary Quality Gate for JumpScore (0% Silver Tier):
      - Ref4 DINOv2+RAFT must be present and finite (indivisible 4-Referee package).
      - 4-Referee Panel verdict must be `GOLD_POSITIVE`.
      - Verified human timestamp count within extracted frames must be >= `min_jumps`.
    """
    if dinoraft_prob is None or not math.isfinite(float(dinoraft_prob)):
        return False, "REF4_DINORAFT_MISSING"
    if var_dec.verdict != "GOLD_POSITIVE":
        return False, f"VAR_{var_dec.verdict}:{var_dec.reason}(p={var_dec.var_prob:.3f})"
    if int(valid_gt_count) < min_jumps:
        return False, f"TOO_FEW_GT_TIMESTAMPS(n={valid_gt_count})"
    return True, "GOLD_POSITIVE_4REF_JUMPSCORE_VERIFIED"



def extract_matching_members_from_zip(
    zip_path: Path,
    wanted_rel_paths: list[str],
    dest_dir: Path,
) -> dict[str, Path]:
    """Extract only this shard's wanted video files from a HuggingFace zip archive (exact or basename match)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    wanted_by_norm = {p.lstrip("./"): p for p in wanted_rel_paths}
    wanted_by_base = {Path(p).name: p for p in wanted_rel_paths}
    extracted: dict[str, Path] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm = info.filename.lstrip("./")
            base = Path(norm).name
            orig_key = wanted_by_norm.get(norm) or wanted_by_base.get(base)
            if orig_key is None or orig_key in extracted:
                continue
            out_p = dest_dir / base
            with zf.open(info, "r") as src, open(out_p, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted[orig_key] = out_p
            if len(extracted) >= len(wanted_rel_paths):
                break
    return extracted


def stage_shard_videos_from_hf(
    repo_id: str,
    shard_rows: list[dict[str, Any]],
    stage_dir: Path,
) -> dict[str, Path]:
    """Stage only this shard's MP4 clips from HF (supports both loose files and zipped video archives)."""
    from huggingface_hub import HfApi, hf_hub_download

    stage_dir.mkdir(parents=True, exist_ok=True)
    wanted = [str(r["video_path"]) for r in shard_rows if str(r.get("video_path", "")).strip()]
    if not wanted:
        return {}

    repo_files = set(HfApi().list_repo_files(repo_id=repo_id, repo_type="dataset"))
    staged: dict[str, Path] = {}

    # Fast path: loose files exist directly in repo
    loose_matches = [w for w in wanted if w in repo_files]
    if loose_matches:
        for w in loose_matches:
            lp = Path(hf_hub_download(repo_id=repo_id, filename=w, repo_type="dataset", local_dir=str(stage_dir)))
            staged[w] = lp
        return staged

    # Archive path: JumpScore stores videos inside a .zip archive (e.g. 3.64 GB zip)
    zip_candidates = sorted(f for f in repo_files if f.lower().endswith(".zip"))
    if not zip_candidates:
        raise FileNotFoundError(f"No matching video files or .zip archives found in {repo_id}")

    for zname in zip_candidates:
        dl_dir = stage_dir / "_dl_zip"
        dl_dir.mkdir(parents=True, exist_ok=True)
        zpath = Path(hf_hub_download(repo_id=repo_id, filename=zname, repo_type="dataset", local_dir=str(dl_dir)))
        try:
            got = extract_matching_members_from_zip(zpath, [w for w in wanted if w not in staged], stage_dir)
            staged.update(got)
        finally:
            shutil.rmtree(dl_dir, ignore_errors=True)
        if len(staged) >= len(wanted):
            break
    return staged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GHA 20-Job CPU Swarm Full 4-Referee VAR JumpScore Harvester")
    parser.add_argument("--fetch-ref4-only", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--ref4-dir", type=Path, default=Path("/tmp/ref4_weights"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/swarm_out"))
    parser.add_argument("--max-duration-s", type=float, default=95.0)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--raft-updates", type=int, default=6)
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.fetch_ref4_only:
        out_zip = fetch_ref4_weights_from_kaggle(args.ref4_dir)
        print(
            f"[{time.time() - t0:5.1f}s] Downloaded Ref4 5-Fold weights: {out_zip} ({out_zip.stat().st_size:,} B)",
            flush=True,
        )
        return 0

    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import colab_harvest_extra_v2_hn as base_h
    import extract_poses as ep
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jvx_gha_js_s{args.shard_id}")
    tmp_root.mkdir(parents=True, exist_ok=True)

    ref2_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee2_v2.onnx"
    ref3_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee3.onnx"
    assert ref2_onnx.is_file(), f"Missing Ref2 ONNX: {ref2_onnx}"
    assert ref3_onnx.is_file(), f"Missing Ref3 ONNX: {ref3_onnx}"
    assert shutil.which("ffmpeg"), "Missing ffmpeg binary on PATH"

    mp_model = base_h.ensure_pose_model(tmp_root / "pose_landmarker_heavy.task")
    ref4_ckpts = pos_shard.load_ref4_ensemble(args.ref4_dir, tmp_root)
    assert ref4_ckpts, f"Missing Ref4 5-Fold checkpoints under {args.ref4_dir}"
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
    dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False, trust_repo=True, skip_validation=True).eval()

    ds = load_dataset(HF_REPO_ID, split="test")
    all_rows = [
        {
            "id": str(row.get("id", f"row_{i}")),
            "video_path": str(row.get("video_path", "")),
            "answer": row.get("answer", "[]"),
        }
        for i, row in enumerate(ds)
        if str(row.get("video_path", "")).strip()
    ]
    all_rows.sort(key=lambda r: (r["id"], r["video_path"]))
    shard_rows = hn_shard.select_shard_items(all_rows, args.shard_id, args.num_shards)

    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)
    print(
        f"[{time.time() - t0:6.1f}s] GHA JumpScore Shard {args.shard_id}/{args.num_shards} "
        f"(FULL 4-Referee AI Global VAR LIVE): {len(shard_rows)} of {len(all_rows)} videos | "
        f"ref4_folds={len(ref4_ckpts)} | threads={torch.get_num_threads()}",
        flush=True,
    )

    stage_dir = tmp_root / "staged_mp4"
    staged_videos = stage_shard_videos_from_hf(HF_REPO_ID, shard_rows, stage_dir)
    print(
        f"[{time.time() - t0:6.1f}s] Staged {len(staged_videos)}/{len(shard_rows)} shard MP4s from {HF_REPO_ID}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats = {"gold_pos": 0, "quarantined": 0, "bad": 0, "err": 0}

    for idx, row in enumerate(shard_rows, start=1):
        clip_id = row["id"]
        rel_vpath = row["video_path"]
        name = make_jumpscore_clip_stem(clip_id, rel_vpath)
        if name.lower() in forbidden_stems:
            continue

        clip_tmp = tmp_root / f"c_{idx:04d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)
        local_mp4: Path | None = None
        try:
            local_mp4 = staged_videos.get(rel_vpath)
            if local_mp4 is None or not local_mp4.is_file():
                raise FileNotFoundError(f"Staged video missing for {rel_vpath}")
            tsv_path = clip_tmp / f"{local_mp4.stem}.tsv"
            wav_path = clip_tmp / f"{local_mp4.stem}.wav"

            base_h.extract_wav_16k(local_mp4, wav_path, max_duration_s=args.max_duration_s)
            eff_w, eff_h, n_valid, valid_ratio = base_h.extract_pose_tsv_from_video(
                local_mp4, tsv_path, mp_model, max_duration_s=args.max_duration_s, target_fps=30.0
            )
            if n_valid < args.min_frames or valid_ratio < args.min_valid_ratio:
                stats["bad"] += 1
                continue

            ts, feats = ep.extract_20ch_from_pose_tsv(
                tsv_path, wav_path, eff_w=eff_w, eff_h=eff_h, has_world_3d=False
            )
            if len(ts) < args.min_frames or feats.shape[1] != ep.NUM_CHANNELS:
                stats["bad"] += 1
                continue
            if not np.all(np.isfinite(feats)):
                feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

            dur_s = float((ts[-1] - ts[0]) / 1000.0) if len(ts) >= 2 else 0.0
            gt_ts = parse_jumpscore_timestamps(row["answer"], max_time_s=max(0.0, float(ts[-1]) / 1000.0 + 0.15))

            phys = pos_shard.estimate_physics_jumps_and_targets(ts, feats)
            var23 = hn_shard.run_ai_global_var_on_mp4(local_mp4, clip_tmp, ref2_onnx, ref3_onnx)
            dinoraft_prob = pos_shard.run_ref4_dinoraft_on_mp4(
                local_mp4, tsv_path, eff_w, eff_h, raft_model, dino_model, ref4_ckpts, raft_updates=args.raft_updates
            )

            var_dec = var4_mod.evaluate_clip_4ref(
                pose_prob=phys["pose_prob"],
                handle_prob=var23["ref2_handle_prob"],
                handle_topk_prob=var23.get("ref2_topk_prob"),
                scale_confidence=var23["ref2_scale_conf"],
                whip_prob=var23["ref3_whip_prob"],
                audio_confidence=var23["ref3_audio_conf"],
                dinoraft_prob=dinoraft_prob,
                require_mandatory_referees=True,
            )

            passed, gate_reason = evaluate_jumpscore_binary_gate(var_dec, dinoraft_prob, len(gt_ts))
            audit = {
                "var_prob": var_dec.var_prob,
                "verdict": var_dec.verdict,
                "var_reason": var_dec.reason,
                "gate_reason": gate_reason,
                "active_referees": var_dec.active_referees,
                "pose_prob": phys["pose_prob"],
                "phys_est_jumps": phys["est_jumps"],
                "gt_jumps_timestamps": len(gt_ts),
                "ref2_handle_prob": var23["ref2_handle_prob"],
                "ref3_whip_prob": var23["ref3_whip_prob"],
                "ref4_dinoraft_prob": round(float(dinoraft_prob), 5) if dinoraft_prob is not None else None,
            }

            if not passed:
                stats["quarantined"] += 1
                quarantine_rows.append(
                    {
                        "name": name,
                        "source_tag": "jumpscore_hf_pos",
                        "orig_file": rel_vpath,
                        "reason": gate_reason,
                        **audit,
                    }
                )
                continue

            target_probs = build_timestamp_targets(ts, gt_ts, sigma_ms=75.0)
            records.append(
                {
                    "name": name,
                    "source_tag": "jumpscore_hf_pos",
                    "tier": "GOLD_POSITIVE",
                    "orig_file": rel_vpath,
                    "ts": ts.astype(np.int64),
                    "feats": feats.astype(np.float32),
                    "gt_jumps": int(len(gt_ts)),
                    "is_ijrc": 0,
                    "has_3d": 0,
                    "dur_s": round(dur_s, 2),
                    "var_audit": audit,
                }
            )
            targets_map[name] = target_probs
            stats["gold_pos"] += 1
        except Exception as exc:
            stats["err"] += 1
            if len(sample_errors) < 5:
                msg = f"{clip_id}: {type(exc).__name__}: {str(exc)[:140]}"
                sample_errors.append(msg)
                print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
        finally:
            if local_mp4 is not None:
                local_mp4.unlink(missing_ok=True)
            shutil.rmtree(clip_tmp, ignore_errors=True)
            if idx % 3 == 0:
                gc.collect()

        print(
            f"[{time.time() - t0:6.1f}s] Shard {args.shard_id} progress {idx}/{len(shard_rows)} | stats={stats}",
            flush=True,
        )

    bin_path = args.out_dir / f"pos_shard_{args.shard_id}_jvf8_24ch.jvxbin"
    npz_path = args.out_dir / f"pos_shard_{args.shard_id}_targets.npz"
    mf_path = args.out_dir / f"pos_shard_{args.shard_id}_manifest.json"
    q_path = args.out_dir / f"pos_shard_{args.shard_id}_quarantine.json"

    ep.write_features_v18_jvxbin(bin_path, records)
    np.savez_compressed(npz_path, **targets_map)
    q_path.write_text(
        json.dumps(
            {
                "shard": args.shard_id,
                "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
                "quarantined_total": len(quarantine_rows),
                "clips": quarantine_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "shard": args.shard_id,
        "num_shards": args.num_shards,
        "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
        "silver_tier_enabled": False,
        "total_clips": len(records),
        "quarantined_clips": len(quarantine_rows),
        "jvxbin_bytes": bin_path.stat().st_size,
        "elapsed_s": round(time.time() - t0, 1),
        "stats": stats,
        "sample_errors": sample_errors,
        "clips": [
            {
                "name": r["name"],
                "source_tag": r["source_tag"],
                "tier": r["tier"],
                "gt_jumps": r["gt_jumps"],
                "n_frames": int(len(r["ts"])),
                "dur_s": r["dur_s"],
                "var_audit": r["var_audit"],
            }
            for r in records
        ],
    }
    mf_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(
        f"[{time.time() - t0:6.1f}s] JUMPSCORE SHARD {args.shard_id} DONE: "
        f"{json.dumps({k: v for k, v in summary.items() if k != 'clips'})}",
        flush=True,
    )
    if len(shard_rows) > 0 and stats["err"] >= len(shard_rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

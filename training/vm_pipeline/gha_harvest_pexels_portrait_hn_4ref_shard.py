#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm (80 vCPU) Pexels Portrait Hard Negative Harvester
(100% Full 4-Referee AI Global VAR v2 SOP, 0% Silver Tier, Strict Portrait `height > width`).

Modes:
  1. `--build-index-only --index-out <path>`
     Single coordinator call to `https://api.pexels.com/v1/videos/search` (`<= 20` API requests,
     well under Pexels' 200 req/hr limit) collecting deduplicated portrait (`height > width`)
     ropeless boxing, footwork, jumping-jacks, and cardio Hard Negative video links.
  2. `--shard-id <0..19> --num-shards 20 --index-path <path> --ref4-dir <dir> --out-dir <dir>`
     Downloads ONLY this shard's assigned portrait MP4s from Pexels CDN, runs Full 4-Referee
     AI Global VAR v2 live (Ref1 Pose + Ref2 Eyes+TC2 + Ref3 Ears + Ref4 DINOv2+RAFT),
     applies `kaggle_harvest_extra_v2_hn_shard.evaluate_hard_negative_binary_gate` (0% Silver,
     strictly quarantining any clip containing a real jump rope), deletes raw MP4/WAV/TSV
     immediately per clip, and writes JVF8 outputs compatible with `kaggle_merge_extra_train_master.py`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

PEXELS_VIDEO_SEARCH_URL = "https://api.pexels.com/v1/videos/search"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_pexels_portrait_hn_binary_gate"

# (source_tag, search_query, max_pages) -- total API requests <= 16 (free tier limit = 200 req/hr)
PEXELS_PORTRAIT_HN_QUERIES: list[tuple[str, str, int]] = [
    ("pexels_hn_shadow_boxing", "shadow boxing", 2),
    ("pexels_hn_boxing_footwork", "boxing training", 2),
    ("pexels_hn_boxing_bag", "punching bag", 2),
    ("pexels_hn_jumping_jacks", "jumping jacks", 2),
    ("pexels_hn_running_place", "jogging workout", 2),
    ("pexels_hn_cardio_bounce", "cardio workout", 2),
    ("pexels_hn_hiit_fitness", "hiit workout", 2),
    ("pexels_hn_dance_fitness", "dance workout", 2),
]

# Reject any video whose Pexels URL slug hints at a real jump rope
ROPE_SLUG_RE = re.compile(r"(jump[-_ ]?rope|skipping[-_ ]?rope|rope[-_ ]?skip)", re.IGNORECASE)


def select_best_portrait_video_file(
    video_files: list[dict[str, Any]],
    min_height: int = 480,
    max_height: int = 1920,
    min_fps: float = 20.0,
    max_fps: float = 65.0,
) -> dict[str, Any] | None:
    """
    Pick the cleanest portrait MP4 stream (`height > width`, ~720p-1080p preferred, normal FPS).
    Avoids 4K bandwidth bloat and extreme slow-motion streams (`fps > 65`).
    """
    candidates: list[tuple[float, dict[str, Any]]] = []
    for vf in video_files or []:
        if not isinstance(vf, dict):
            continue
        link = str(vf.get("link") or "").strip()
        ftype = str(vf.get("file_type") or "").lower()
        if not link or "mp4" not in ftype:
            continue
        w = int(vf.get("width") or 0)
        h = int(vf.get("height") or 0)
        if w <= 0 or h <= 0 or h <= w:
            continue
        if h < min_height or h > max_height:
            continue
        fps_raw = vf.get("fps")
        if fps_raw is not None:
            try:
                fps_val = float(fps_raw)
                if fps_val < min_fps or fps_val > max_fps:
                    continue
            except Exception:
                pass
        # Prefer height closest to 960px (fast download + crisp MediaPipe pose)
        score = abs(h - 960)
        candidates.append((score, vf))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def make_pexels_hn_clip_stem(source_tag: str, video_id: int | str) -> str:
    """Deterministic ASCII clip stem for Pexels portrait Hard Negative clips."""
    raw_key = f"pexels_portrait_hn/{source_tag}/{video_id}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    clean_tag = re.sub(r"[^A-Za-z0-9_]+", "_", str(source_tag)).strip("_")[:24] or "pexels_hn"
    return f"hn_{clean_tag}_{video_id}_{digest}"


def build_pexels_portrait_index(
    api_key: str,
    queries: list[tuple[str, str, int]] = PEXELS_PORTRAIT_HN_QUERIES,
    per_page: int = 80,
    min_duration_s: int = 4,
    max_duration_s: int = 35,
    max_total_clips: int = 500,
) -> list[dict[str, Any]]:
    """Query Pexels Video Search API (`orientation=portrait`) once and return deduplicated clip specs."""
    if not api_key.strip():
        raise RuntimeError("Missing PEXELS_API_KEY environment variable")

    headers = {
        "Authorization": api_key.strip(),
        "User-Agent": UA,
        "Accept": "application/json",
    }
    seen_ids: set[int] = set()
    rows: list[dict[str, Any]] = []

    for source_tag, query_text, max_pages in queries:
        for page in range(1, max_pages + 1):
            if len(rows) >= max_total_clips:
                break
            params = urllib.parse.urlencode(
                {
                    "query": query_text,
                    "orientation": "portrait",
                    "per_page": min(80, max(1, int(per_page))),
                    "page": page,
                }
            )
            url = f"{PEXELS_VIDEO_SEARCH_URL}?{params}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))

            videos = payload.get("videos") or []
            if not videos:
                break

            for v in videos:
                if len(rows) >= max_total_clips:
                    break
                vid = int(v.get("id") or 0)
                if vid <= 0 or vid in seen_ids:
                    continue
                v_url = str(v.get("url") or "")
                if ROPE_SLUG_RE.search(v_url):
                    continue
                dur = int(v.get("duration") or 0)
                if dur < min_duration_s or dur > max_duration_s:
                    continue
                w = int(v.get("width") or 0)
                h = int(v.get("height") or 0)
                if h <= w:
                    continue

                best_vf = select_best_portrait_video_file(v.get("video_files") or [])
                if best_vf is None:
                    continue

                seen_ids.add(vid)
                rows.append(
                    {
                        "pexels_id": vid,
                        "source_tag": source_tag,
                        "query": query_text,
                        "page_url": v_url,
                        "duration_s": dur,
                        "width": int(best_vf.get("width") or w),
                        "height": int(best_vf.get("height") or h),
                        "fps": best_vf.get("fps"),
                        "mp4_url": str(best_vf["link"]),
                    }
                )

            if not payload.get("next_page"):
                break
            time.sleep(0.35)

    rows.sort(key=lambda r: (str(r["source_tag"]), int(r["pexels_id"])))
    return rows


def download_mp4_to_path(url: str, dst: Path, timeout_s: int = 90) -> bool:
    """Download a Pexels CDN MP4 stream safely to `dst`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(dst, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    return dst.is_file() and dst.stat().st_size > 8192


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GHA 20-Job 4-Ref VAR v2 Pexels Portrait Hard Negative Harvester")
    parser.add_argument("--build-index-only", action="store_true")
    parser.add_argument("--index-out", type=Path, default=Path("/tmp/pexels_portrait_hn_index.json"))
    parser.add_argument("--index-path", type=Path, default=Path("/tmp/pexels_portrait_hn_index.json"))
    parser.add_argument("--max-total-clips", type=int, default=450)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--ref4-dir", type=Path, default=Path("/tmp/ref4_weights"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/swarm_out"))
    parser.add_argument("--max-duration-s", type=float, default=20.0)
    parser.add_argument("--min-frames", type=int, default=60)
    parser.add_argument("--min-valid-ratio", type=float, default=0.65)
    parser.add_argument("--raft-updates", type=int, default=6)
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.build_index_only:
        api_key = os.environ.get("PEXELS_API_KEY", "").strip()
        rows = build_pexels_portrait_index(api_key=api_key, max_total_clips=args.max_total_clips)
        if not rows:
            print("FATAL: Pexels API returned 0 portrait candidate videos.", flush=True)
            return 1
        args.index_out.parent.mkdir(parents=True, exist_ok=True)
        args.index_out.write_text(json.dumps({"total": len(rows), "videos": rows}, indent=2), encoding="utf-8")
        by_tag: dict[str, int] = {}
        for r in rows:
            t = str(r["source_tag"])
            by_tag[t] = by_tag.get(t, 0) + 1
        print(
            f"[{time.time() - t0:5.1f}s] Built Pexels portrait HN index: {len(rows)} unique clips | by_tag={by_tag}",
            flush=True,
        )
        return 0

    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import colab_harvest_extra_v2_hn as base_h
    import extract_poses as ep
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jvx_gha_pexels_hn_s{args.shard_id}")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    payload = json.loads(args.index_path.read_text(encoding="utf-8"))
    all_rows = list(payload.get("videos") or [])
    shard_rows = hn_shard.select_shard_items(all_rows, args.shard_id, args.num_shards)
    print(
        f"[{time.time() - t0:5.1f}s] Pexels Portrait HN Shard {args.shard_id}/{args.num_shards}: "
        f"{len(shard_rows)} of {len(all_rows)} clips",
        flush=True,
    )
    if all_rows and not shard_rows:
        return 0

    ref2_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee2_v2.onnx"
    ref3_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee3.onnx"
    assert ref2_onnx.is_file(), f"Missing Ref2 ONNX: {ref2_onnx}"
    assert ref3_onnx.is_file(), f"Missing Ref3 ONNX: {ref3_onnx}"
    assert shutil.which("ffmpeg"), "Missing ffmpeg binary on PATH"

    mp_model = base_h.ensure_pose_model(tmp_root / "pose_landmarker_heavy.task")
    ref4_ckpts = pos_shard.load_ref4_ensemble(args.ref4_dir, tmp_root)
    assert ref4_ckpts, f"Missing Ref4 5-Fold checkpoints under {args.ref4_dir}"
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
    dino_model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", verbose=False, trust_repo=True, skip_validation=True
    ).eval()

    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}
    total_err = 0

    for idx, row in enumerate(shard_rows, start=1):
        tag = str(row["source_tag"])
        vid = row["pexels_id"]
        mp4_url = str(row["mp4_url"])
        st = stats_by_tag.setdefault(tag, {"gold_hn": 0, "quarantined": 0, "bad": 0, "err": 0})

        name = make_pexels_hn_clip_stem(tag, vid)
        if name.lower() in forbidden_stems:
            continue

        clip_tmp = tmp_root / f"c_{idx:04d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)
        local_mp4 = clip_tmp / f"{name}.mp4"
        try:
            ok_dl = download_mp4_to_path(mp4_url, local_mp4)
            if not ok_dl:
                st["bad"] += 1
                continue

            tsv_path = clip_tmp / f"{name}.tsv"
            wav_path = clip_tmp / f"{name}.wav"
            base_h.extract_wav_16k(local_mp4, wav_path, max_duration_s=args.max_duration_s)
            eff_w, eff_h, n_valid, valid_ratio = base_h.extract_pose_tsv_from_video(
                local_mp4, tsv_path, mp_model, max_duration_s=args.max_duration_s, target_fps=30.0
            )
            # Enforce portrait geometry after EXIF/rotation decoding
            if eff_h <= eff_w or n_valid < args.min_frames or valid_ratio < args.min_valid_ratio:
                st["bad"] += 1
                continue

            ts, feats = ep.extract_20ch_from_pose_tsv(
                tsv_path, wav_path, eff_w=eff_w, eff_h=eff_h, has_world_3d=False
            )
            if len(ts) < args.min_frames or feats.shape[1] != ep.NUM_CHANNELS:
                st["bad"] += 1
                continue
            if not np.all(np.isfinite(feats)):
                feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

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

            passed, gate_reason = hn_shard.evaluate_hard_negative_binary_gate(
                var_dec, var23, dinoraft_prob, ref4_rope_max=0.50
            )
            audit = {
                "pexels_id": vid,
                "eff_w": int(eff_w),
                "eff_h": int(eff_h),
                "valid_ratio": round(float(valid_ratio), 4),
                "var_prob": var_dec.var_prob,
                "verdict": var_dec.verdict,
                "var_reason": var_dec.reason,
                "gate_reason": gate_reason,
                "active_referees": var_dec.active_referees,
                "pose_prob": phys["pose_prob"],
                "phys_est_jumps": phys["est_jumps"],
                "ref2_handle_prob": var23["ref2_handle_prob"],
                "ref2_topk_prob": var23.get("ref2_topk_prob"),
                "ref3_whip_prob": var23["ref3_whip_prob"],
                "ref4_dinoraft_prob": round(float(dinoraft_prob), 5) if dinoraft_prob is not None else None,
            }

            if not passed:
                st["quarantined"] += 1
                quarantine_rows.append(
                    {"name": name, "source_tag": tag, "pexels_id": vid, "reason": gate_reason, **audit}
                )
                continue

            records.append(
                {
                    "name": name,
                    "ts": ts.astype(np.int64),
                    "feats": feats.astype(np.float32),
                    "gt_jumps": 0,
                    "is_ijrc": 0,
                    "has_3d": 0,
                }
            )
            targets_map[name] = np.zeros(len(ts), dtype=np.float32)
            clip_meta_rows.append(
                {
                    "name": name,
                    "tier": "GOLD_HARD_NEGATIVE",
                    "source_tag": tag,
                    "gt_jumps": 0,
                    "n_frames": int(len(ts)),
                    "var_audit": audit,
                }
            )
            st["gold_hn"] += 1
        except Exception as exc:
            st["err"] += 1
            total_err += 1
            if len(sample_errors) < 5:
                msg = f"pexels_{vid}: {type(exc).__name__}: {str(exc)[:140]}"
                sample_errors.append(msg)
                print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
        finally:
            shutil.rmtree(clip_tmp, ignore_errors=True)
            if idx % 5 == 0:
                gc.collect()

        if idx % 5 == 0 or idx == len(shard_rows):
            print(
                f"[{time.time() - t0:6.1f}s] Shard {args.shard_id} progress {idx}/{len(shard_rows)} | stats={stats_by_tag}",
                flush=True,
            )

    bin_path = args.out_dir / f"shard_{args.shard_id}_jvf8_24ch.jvxbin"
    npz_path = args.out_dir / f"shard_{args.shard_id}_targets.npz"
    mf_path = args.out_dir / f"shard_{args.shard_id}_manifest.json"
    q_path = args.out_dir / f"shard_{args.shard_id}_quarantine.json"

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
    manifest_obj = {
        "shard": args.shard_id,
        "num_shards": args.num_shards,
        "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
        "silver_tier_enabled": False,
        "total_clips": len(records),
        "quarantined_clips": len(quarantine_rows),
        "jvxbin_bytes": bin_path.stat().st_size if bin_path.is_file() else 0,
        "elapsed_s": round(time.time() - t0, 1),
        "stats_by_tag": stats_by_tag,
        "sample_errors": sample_errors,
        "clips": clip_meta_rows,
    }
    mf_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    summary_log = {k: v for k, v in manifest_obj.items() if k != "clips"}
    print(f"[{time.time() - t0:6.1f}s] GHA PEXELS PORTRAIT HN SHARD {args.shard_id} DONE: {json.dumps(summary_log)}", flush=True)

    if total_err >= len(shard_rows) and len(shard_rows) > 0:
        print(f"FATAL: All {len(shard_rows)} clips failed in shard {args.shard_id}.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm (80 vCPU) Commercial-Safe Portrait Hard Negative Harvester
(100% Full 4-Referee AI Global VAR v2 SOP, 0% Silver Tier, 0 API Keys, Commercial-Safe Only).

Two commercial-safe, zero-API-key video sources:
  1. Wikimedia Commons (`CC0` / `Public Domain` / `CC-BY` ONLY; strictly rejects any `NC` license)
     via MediaWiki API (`commons.wikimedia.org/w/api.php`) across boxing/cardio/jumping-jacks queries.
  2. Kinetics-600 AWS S3 (`CC BY 4.0`) dynamically resolved from live `k600_train_path.txt` /
     `k600_val_path.txt` (zero 404 risk), scanning fresh rhythmic/boxing/cardio/dance classes
     and STRICTLY keeping ONLY portrait (`height > width`) clips (fast-skipping landscape clips
     before pose/Ref4 inference to avoid `exp-076b` horizontal domain shift).

Outputs are 100% compatible with `kaggle_merge_extra_train_master.py`.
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
import tarfile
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

UA = "JumpvexResearchBot/1.0 (https://github.com/iganramdani/Jumpvex; commercial-safe ML dataset harvest)"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
K600_PATH_LISTS: tuple[tuple[str, str], ...] = (
    ("val", "https://s3.amazonaws.com/kinetics/600/val/k600_val_path.txt"),
    ("train", "https://s3.amazonaws.com/kinetics/600/train/k600_train_path.txt"),
)
AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_commercial_portrait_hn_binary_gate"

# Fresh rhythmic / boxing / cardio / standing-bounce Kinetics-600 classes (CC BY 4.0)
# Dynamically matched against live k600_*_path.txt so missing names never 404.
K600_PORTRAIT_HN_CLASSES: tuple[tuple[str, str, int], ...] = (
    ("k600p_boxing_person", "punching person (boxing)", 450),
    ("k600p_aerobics", "aerobics", 450),
    ("k600p_hula_hoop", "hula hooping", 450),
    ("k600p_high_kick", "high kick", 400),
    ("k600p_side_kick", "side kick", 400),
    ("k600p_exercising_arm", "exercising arm", 400),
    ("k600p_cheerleading", "cheerleading", 400),
    ("k600p_salsa_dance", "salsa dancing", 350),
    ("k600p_robot_dance", "robot dancing", 350),
    ("k600p_belly_dance", "belly dancing", 350),
    ("k600p_line_dance", "country line dancing", 350),
    ("k600p_marching", "marching", 350),
    ("k600p_punching_bag", "punching bag", 450),
    ("k600p_jumping_jacks", "jumping jacks", 450),
)

WIKIMEDIA_HN_QUERIES: tuple[tuple[str, str], ...] = (
    ("wiki_hn_jumping_jacks", "jumping jacks filetype:video"),
    ("wiki_hn_shadowboxing", "shadowboxing OR boxing training filetype:video"),
    ("wiki_hn_punching_bag", "punching bag filetype:video"),
    ("wiki_hn_jogging", "jogging OR running exercise filetype:video"),
    ("wiki_hn_aerobics", "aerobics OR cardio workout filetype:video"),
    ("wiki_hn_squats", "squat exercise filetype:video"),
)

ROPE_TITLE_RE = re.compile(r"(jump[-_ ]?rope|skipping[-_ ]?rope|rope[-_ ]?skip|soga)", re.IGNORECASE)
YT_ID_RE = re.compile(r"^([A-Za-z0-9_-]{11})_\d+_\d+")


def is_commercial_safe_license(license_short: str) -> bool:
    """
    Accept ONLY commercial-safe open licenses: CC0, Public Domain, CC BY, CC BY-SA.
    Strictly reject NonCommercial (NC), Fair Use, All Rights Reserved, or unknown strings.
    """
    s = str(license_short or "").strip().lower()
    if not s:
        return False
    if any(bad in s for bad in ("nc", "noncommercial", "non-commercial", "fair use", "copyright", "all rights")):
        return False
    if "cc0" in s or "public domain" in s or s == "pd" or s.startswith("pd-") or "pd " in s:
        return True
    if "cc by" in s or "cc-by" in s:
        return True
    return False


def extract_youtube_id(filename: str) -> str:
    m = YT_ID_RE.match(Path(filename).stem)
    return m.group(1) if m else ""


def make_commercial_hn_clip_stem(source_tag: str, unique_key: str) -> str:
    """Deterministic ASCII clip stem for commercial-safe portrait Hard Negative clips."""
    raw_key = f"commercial_portrait_hn/{source_tag}/{unique_key}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    clean_tag = re.sub(r"[^A-Za-z0-9_]+", "_", str(source_tag)).strip("_")[:22] or "comm_hn"
    clean_id = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(str(unique_key)).stem).strip("_")[:14] or "clip"
    return f"hn_{clean_tag}_{clean_id}_{digest}"


def parse_k600_tar_url_index(path_list_text: str) -> dict[str, str]:
    """Map lowercased Kinetics-600 class name -> exact S3 tarball URL from `k600_*_path.txt`."""
    mapping: dict[str, str] = {}
    for line in path_list_text.splitlines():
        url = line.strip()
        if not url or not url.endswith(".tar.gz"):
            continue
        fname = urllib.parse.unquote(url.rsplit("/", 1)[-1])
        if fname.endswith(".tar.gz"):
            cls_name = fname[: -len(".tar.gz")].strip().lower()
            if cls_name:
                mapping[cls_name] = url
    return mapping


def fetch_k600_resolved_sources() -> list[tuple[str, str, str, int]]:
    """Resolve K600_PORTRAIT_HN_CLASSES against live S3 `k600_val_path.txt` & `k600_train_path.txt`."""
    resolved: list[tuple[str, str, str, int]] = []
    for split, list_url in K600_PATH_LISTS:
        try:
            req = urllib.request.Request(list_url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            idx = parse_k600_tar_url_index(txt)
            for tag, cls_name, max_scan in K600_PORTRAIT_HN_CLASSES:
                url = idx.get(cls_name.lower())
                if url:
                    scan_cap = max_scan if split == "train" else min(200, max_scan)
                    resolved.append((tag, split, url, scan_cap))
        except Exception as exc:
            print(f"WARN failed fetching {list_url}: {exc}", flush=True)
    return resolved


def query_wikimedia_commercial_videos(
    queries: tuple[tuple[str, str], ...] = WIKIMEDIA_HN_QUERIES,
    per_query_limit: int = 30,
) -> list[dict[str, Any]]:
    """Query Wikimedia Commons MediaWiki API for commercial-safe (`CC0`/`PD`/`CC-BY`) videos."""
    seen_urls: set[str] = set()
    rows: list[dict[str, Any]] = []

    for source_tag, qtext in queries:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": qtext,
                "gsrnamespace": "6",
                "gsrlimit": str(min(50, per_query_limit)),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
            }
        )
        url = f"{WIKIMEDIA_API_URL}?{params}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            print(f"WARN Wikimedia query failed ({source_tag}): {exc}", flush=True)
            continue

        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            title = str(page.get("title") or "")
            if ROPE_TITLE_RE.search(title):
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime") or "").lower()
            if not mime.startswith("video/"):
                continue
            furl = str(ii.get("url") or "").strip()
            if not furl or furl in seen_urls:
                continue
            size_b = int(ii.get("size") or 0)
            if size_b <= 50_000 or size_b > 80_000_000:
                continue
            ext = ii.get("extmetadata") or {}
            lic = str((ext.get("LicenseShortName") or {}).get("value") or "")
            if not is_commercial_safe_license(lic):
                continue

            seen_urls.add(furl)
            rows.append(
                {
                    "source_tag": source_tag,
                    "title": title,
                    "url": furl,
                    "license": lic,
                    "width": int(ii.get("width") or 0),
                    "height": int(ii.get("height") or 0),
                }
            )
        time.sleep(0.25)

    rows.sort(key=lambda r: (str(r["source_tag"]), str(r["title"])))
    return rows


def probe_video_wh(video_path: Path) -> tuple[int, int]:
    """Fast check of `(width, height)` via OpenCV so landscape K600 clips can be skipped in < 10ms."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            return w, h
        finally:
            cap.release()
    except Exception:
        return 0, 0


def stream_k600_tar_slice_for_shard(
    resp: Any,
    source_tag: str,
    shard_id: int,
    num_shards: int,
    out_dir: Path,
    max_clips_to_scan: int,
    start_global_idx: int,
) -> tuple[list[dict[str, Any]], int]:
    """Stream `.tar.gz` and extract ONLY this shard's assigned slice (`gidx % num_shards == shard_id`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[dict[str, Any]] = []
    scanned = 0
    gidx = start_global_idx

    with tarfile.open(fileobj=resp, mode="r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name_low = member.name.lower()
            if not (name_low.endswith(".mp4") or name_low.endswith(".mkv") or name_low.endswith(".webm")):
                continue
            if scanned >= max_clips_to_scan:
                break
            scanned += 1
            cur = gidx
            gidx += 1
            if cur % num_shards != shard_id:
                continue
            orig_name = Path(member.name).name
            dst = out_dir / orig_name
            src_f = tf.extractfile(member)
            if src_f is None:
                continue
            with open(dst, "wb") as out_f:
                shutil.copyfileobj(src_f, out_f)
            tasks.append(
                {
                    "source_tag": source_tag,
                    "orig_name": orig_name,
                    "video_path": str(dst),
                    "require_portrait": True,
                    "license": "CC BY 4.0 (Kinetics-600)",
                }
            )
    return tasks, gidx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GHA 20-Job Commercial-Safe Portrait Hard Negative Harvester (Wikimedia CC0/CC-BY + K600 Portrait)"
    )
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--ref4-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-duration-s", type=float, default=20.0)
    parser.add_argument("--min-frames", type=int, default=60)
    parser.add_argument("--min-valid-ratio", type=float, default=0.65)
    parser.add_argument("--raft-updates", type=int, default=6)
    args = parser.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jvx_gha_comm_hn_s{args.shard_id}")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    stage_dir = tmp_root / "videos"

    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import colab_harvest_extra_v2_hn as base_h
    import extract_poses as ep
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))
    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)

    shard_tasks: list[dict[str, Any]] = []

    # 1. Wikimedia Commons commercial-safe videos (sharded deterministically)
    wiki_all = query_wikimedia_commercial_videos()
    wiki_shard = hn_shard.select_shard_items(wiki_all, args.shard_id, args.num_shards)
    for w_idx, wrow in enumerate(wiki_shard):
        ext = Path(urllib.parse.urlparse(wrow["url"]).path).suffix or ".webm"
        dst = stage_dir / "wikimedia" / f"w_{w_idx:03d}{ext}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(wrow["url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            if dst.is_file() and dst.stat().st_size > 20_000:
                shard_tasks.append(
                    {
                        "source_tag": wrow["source_tag"],
                        "orig_name": wrow["title"],
                        "video_path": str(dst),
                        "require_portrait": False,  # Wikimedia fitness clips are scarce & clean; allow any orientation
                        "license": wrow["license"],
                    }
                )
        except Exception as exc:
            print(f"WARN Wikimedia download failed ({wrow['title']}): {exc}", flush=True)

    # 2. Kinetics-600 AWS S3 (CC BY 4.0) -- dynamically resolved & STRICTLY portrait-filtered
    k600_sources = fetch_k600_resolved_sources()
    gidx = 0
    for tag, split, tar_url, max_scan in k600_sources:
        try:
            req = urllib.request.Request(tar_url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as resp:
                sub_tasks, gidx = stream_k600_tar_slice_for_shard(
                    resp,
                    source_tag=tag,
                    shard_id=args.shard_id,
                    num_shards=args.num_shards,
                    out_dir=stage_dir / f"{split}_{tag}",
                    max_clips_to_scan=max_scan,
                    start_global_idx=gidx,
                )
            # Immediately fast-prune landscape K600 clips before heavy ML inference
            kept = 0
            for t in sub_tasks:
                vp = Path(t["video_path"])
                w, h = probe_video_wh(vp)
                if h > w and h >= 320:
                    shard_tasks.append(t)
                    kept += 1
                else:
                    vp.unlink(missing_ok=True)
            print(
                f"[{time.time() - t0:5.1f}s] K600 {split}/{tag}: scanned={len(sub_tasks)} -> portrait_kept={kept}",
                flush=True,
            )
        except Exception as exc:
            print(f"[{time.time() - t0:5.1f}s] WARN failed streaming {tar_url}: {exc}", flush=True)

    print(
        f"[{time.time() - t0:5.1f}s] Shard {args.shard_id}/{args.num_shards}: "
        f"wiki_candidates={len(wiki_shard)} | total_portrait_and_wiki_tasks={len(shard_tasks)}",
        flush=True,
    )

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

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}
    total_err = 0

    for idx, task in enumerate(shard_tasks, start=1):
        tag = str(task["source_tag"])
        orig_name = str(task["orig_name"])
        local_vid = Path(task["video_path"])
        require_portrait = bool(task.get("require_portrait", True))
        lic_str = str(task.get("license") or "")
        st = stats_by_tag.setdefault(tag, {"gold_hn": 0, "quarantined": 0, "bad": 0, "err": 0})

        name = make_commercial_hn_clip_stem(tag, orig_name)
        yt_id = extract_youtube_id(orig_name)
        if name.lower() in forbidden_stems or (yt_id and yt_id.lower() in forbidden_stems):
            local_vid.unlink(missing_ok=True)
            continue

        clip_tmp = tmp_root / f"c_{idx:04d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)
        try:
            tsv_path = clip_tmp / f"{local_vid.stem}.tsv"
            wav_path = clip_tmp / f"{local_vid.stem}.wav"

            base_h.extract_wav_16k(local_vid, wav_path, max_duration_s=args.max_duration_s)
            eff_w, eff_h, n_valid, valid_ratio = base_h.extract_pose_tsv_from_video(
                local_vid, tsv_path, mp_model, max_duration_s=args.max_duration_s, target_fps=30.0
            )
            if (require_portrait and eff_h <= eff_w) or n_valid < args.min_frames or valid_ratio < args.min_valid_ratio:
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
            var23 = hn_shard.run_ai_global_var_on_mp4(local_vid, clip_tmp, ref2_onnx, ref3_onnx)
            dinoraft_prob = pos_shard.run_ref4_dinoraft_on_mp4(
                local_vid, tsv_path, eff_w, eff_h, raft_model, dino_model, ref4_ckpts, raft_updates=args.raft_updates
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
                "license": lic_str,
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
                    {"name": name, "source_tag": tag, "orig_file": orig_name, "reason": gate_reason, **audit}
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
                msg = f"{orig_name}: {type(exc).__name__}: {str(exc)[:140]}"
                sample_errors.append(msg)
                print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
        finally:
            if local_vid.is_file() and str(local_vid).startswith(str(tmp_root)):
                local_vid.unlink(missing_ok=True)
            shutil.rmtree(clip_tmp, ignore_errors=True)
            if idx % 5 == 0:
                gc.collect()

        if idx % 5 == 0 or idx == len(shard_tasks):
            print(
                f"[{time.time() - t0:6.1f}s] Shard {args.shard_id} progress {idx}/{len(shard_tasks)} | stats={stats_by_tag}",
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
    print(f"[{time.time() - t0:6.1f}s] GHA COMMERCIAL PORTRAIT HN SHARD {args.shard_id} DONE: {json.dumps(summary_log)}", flush=True)

    if total_err >= len(shard_tasks) and len(shard_tasks) > 0:
        print(f"FATAL: All {len(shard_tasks)} clips failed in shard {args.shard_id}.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

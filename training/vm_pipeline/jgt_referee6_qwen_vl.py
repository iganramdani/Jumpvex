#!/usr/bin/env python3
"""Jumpvex Referee 6 — Qwen3.8-27B 4-bit Semantic Jump-Rope & Trick Judge.

Standalone & importable referee module (1 Referee = 1 Script architecture):
  - Default offline Private Kaggle Dataset:
    /kaggle/input/jumpvex-ref6-qwen38-27b-4bit-v1
    with automatic fallback to HF: unsloth/Qwen3.8-27B-unsloth-bnb-4bit.
  - Verified Kaggle GPU T4 x2 defaults:
      * PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (set before torch)
      * --max-memory 0:13GiB,1:14.2GiB
      * --keyframes 10 --max-edge 448 --micro-burst 4
      * attn_implementation="sdpa", device_map="balanced", low_cpu_mem_usage=True
      * --cascade-skip-neg-thresh 0.0 (optional Stage 1 high-conf negative skip)
  - Fast CPU decode using cv2 cap.grab() + cap.retrieve() (skips YUV->BGR on
    non-candidate frames) + hybrid stratified global & peak-motion micro-burst.
  - Startup check for flash-linear-attention (fla) without failing offline.
  - Strict JSON extraction via JSONDecoder.raw_decode + math.isfinite guard.
  - Per-clip SHA-256 checkpointing (skip-decode on cache hit) + Faithful Failure.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Must be set before torch initializes CUDA allocator (no-op if set after import torch)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

DEFAULT_LOCAL_MODEL = "/kaggle/input/jumpvex-ref6-qwen38-27b-4bit-v1"
DEFAULT_HF_MODEL = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
DEFAULT_MAX_MEMORY = "0:13GiB,1:14.2GiB"
DEFAULT_KEYFRAMES = 10
DEFAULT_MAX_EDGE = 448
DEFAULT_MICRO_BURST = 4

ALLOWED_TRICKS = (
    "REGULAR",
    "CRISS_CROSS",
    "DOUBLE_UNDER",
    "SIDE_SWING",
    "EB",
    "TOAD",
    "MIC_RELEASE",
    "OTHER_TRICK",
    "NONE",
)

TRICK_SYSTEM_PROMPT = (
    "You are Referee 6 (Semantic Jump-Rope & Trick Judge) in a strict Cloud VAR panel. "
    "Analyze the provided sequential HD keyframes from ONE short vertical video. "
    "Return ONLY a single compact JSON object matching this exact schema (no markdown, no extra text):\n"
    '{"is_jump_rope": bool, "rope_visible": bool, '
    '"primary_trick": "REGULAR|CRISS_CROSS|DOUBLE_UNDER|SIDE_SWING|EB|TOAD|MIC_RELEASE|OTHER_TRICK|NONE", '
    '"tricks_seen": [str], "confidence": float, "reason": "max 15 words"}\n'
    "Rules: Boxing footwork, shuffle dance, or jumps WITHOUT an actual spinning rope MUST set "
    "is_jump_rope=false and primary_trick=\"NONE\". "
    "Use CRISS_CROSS only if wrists clearly cross in front of torso while rope turns. "
    "Use DOUBLE_UNDER only if rope clears feet twice per jump. "
    "Use EB only if one arm wraps behind the lower back/butt."
)


def resolve_model_source(
    model_arg: Optional[str] = None,
    local_default: str = DEFAULT_LOCAL_MODEL,
    hf_default: str = DEFAULT_HF_MODEL,
) -> Tuple[str, bool]:
    """Resolve model path/ID and whether it is a local directory (supports nested /kaggle/input/datasets/*/<slug>)."""
    if model_arg and model_arg.strip():
        chosen = model_arg.strip()
        if Path(chosen).is_dir():
            return chosen, True
        slug = Path(chosen).name
        kaggle_nested = sorted(Path("/kaggle/input/datasets").glob(f"*/{slug}")) if Path("/kaggle/input/datasets").is_dir() else []
        for cand in kaggle_nested:
            if cand.is_dir():
                return str(cand), True
        return chosen, False
    if Path(local_default).is_dir():
        return local_default, True
    slug = Path(local_default).name
    kaggle_nested = sorted(Path("/kaggle/input/datasets").glob(f"*/{slug}")) if Path("/kaggle/input/datasets").is_dir() else []
    for cand in kaggle_nested:
        if cand.is_dir():
            return str(cand), True
    return hf_default, False


def check_fla_available() -> Dict[str, bool]:
    """Detect optional flash-linear-attention / causal_conv1d kernels without failing offline."""
    return {
        "fla": importlib.util.find_spec("fla") is not None,
        "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
    }




def stage_kaggle_model_to_ssd(model_dir: str, tag: str) -> Tuple[str, Optional[Path]]:
    """Copy /kaggle/input/* model dir sequentially to /tmp SSD to avoid GCS FUSE random-seek stalls."""
    src = Path(model_dir)
    if not str(src).startswith("/kaggle/input") or not src.is_dir():
        return model_dir, None
    dst = Path("/tmp") / f"jumpvex_{tag}_ssd"
    done_flag = dst / ".copy_done"
    if not done_flag.exists():
        shutil.rmtree(dst, ignore_errors=True)
        t_cp = time.perf_counter()
        shutil.copytree(src, dst)
        done_flag.touch()
        print(f"[{tag.upper()}] Staged local model from FUSE to SSD ({dst}) in {time.perf_counter() - t_cp:.1f}s", flush=True)
    return str(dst), dst


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def is_prequantized_4bit(model_id: str) -> bool:
    low = model_id.lower()
    if any(tok in low for tok in ("bnb-4bit", "4bit", "awq", "gptq")):
        return True
    cfg_path = Path(model_id) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg.get("quantization_config"), dict):
                return True
        except Exception:
            pass
    return False


def select_peak_motion_indices(
    motion_scores: Sequence[float],
    n_keyframes: int = DEFAULT_KEYFRAMES,
    micro_burst: int = DEFAULT_MICRO_BURST,
) -> List[int]:
    """Hybrid stratified global + peak-motion micro-burst keyframe selection."""
    total = len(motion_scores)
    if total == 0:
        return []
    if total <= n_keyframes:
        return list(range(total))

    burst_n = min(max(0, micro_burst), max(0, n_keyframes - 4))
    global_n = n_keyframes - burst_n

    selected: List[int] = []
    for i in range(global_n):
        start = int(i * total / global_n)
        end = int((i + 1) * total / global_n)
        if end <= start:
            end = min(total, start + 1)
        best_idx = max(range(start, end), key=lambda idx: motion_scores[idx])
        selected.append(best_idx)

    if burst_n > 0:
        peak_idx = max(range(total), key=lambda idx: motion_scores[idx])
        half = burst_n // 2
        b_start = max(0, min(total - burst_n, peak_idx - half))
        for offset in range(burst_n):
            selected.append(b_start + offset)

    picked = set(selected)
    if len(picked) < n_keyframes:
        remaining = sorted(
            (idx for idx in range(total) if idx not in picked),
            key=lambda idx: motion_scores[idx],
            reverse=True,
        )
        for idx in remaining:
            picked.add(idx)
            if len(picked) >= n_keyframes:
                break
    return sorted(picked)[:n_keyframes]


def decode_ref6_keyframes(
    video_path: Path,
    cache_dir: Path,
    keyframes: int = DEFAULT_KEYFRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
    micro_burst: int = DEFAULT_MICRO_BURST,
    need_decode: bool = True,
    file_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Fast keyframe extraction using cap.grab() + cap.retrieve() + peak-motion selection."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    file_sha = file_sha or sha256_file(video_path)
    if not need_decode:
        return {
            "video_path": str(video_path),
            "filename": video_path.name,
            "sha256": file_sha,
            "fps": 0.0,
            "total_frames": 0,
            "duration_sec": 0.0,
            "keyframe_paths": [],
            "motion_mean": 0.0,
            "motion_max": 0.0,
            "decode_skipped_cached": True,
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    cand_collected: Dict[int, Any] = {}
    prev_gray = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        def _process_candidate(idx: int, bgr: Any) -> None:
            nonlocal prev_gray
            gray = cv2.cvtColor(cv2.resize(bgr, (160, 160)), cv2.COLOR_BGR2GRAY)
            energy = (
                float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                if prev_gray is not None
                else 0.0
            )
            prev_gray = gray
            cand_collected[idx] = (bgr, energy)

        if total_frames <= 0:
            raw_frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                raw_frames.append(frame)
            if not raw_frames:
                raise RuntimeError(f"Zero readable frames in {video_path}")
            total_frames = len(raw_frames)
            candidate_set = set(
                np.linspace(0, max(0, total_frames - 1), min(total_frames, 160), dtype=int).tolist()
            )
            for i, fr in enumerate(raw_frames):
                if i in candidate_set:
                    _process_candidate(i, fr)
        else:
            candidate_set = set(
                np.linspace(0, max(0, total_frames - 1), min(total_frames, 160), dtype=int).tolist()
            )
            needed_max = max(candidate_set, default=0)
            i = 0
            while i <= needed_max:
                if not cap.grab():
                    break
                if i in candidate_set:
                    ok_r, fr = cap.retrieve()
                    if ok_r and fr is not None:
                        _process_candidate(i, fr)
                i += 1
    finally:
        cap.release()

    cand_sorted = sorted(cand_collected.keys())
    if not cand_sorted:
        raise RuntimeError(f"No Ref6 keyframes extracted from {video_path}")

    clip_cache = cache_dir / file_sha[:16]
    clip_cache.mkdir(parents=True, exist_ok=True)
    energies = [cand_collected[k][1] for k in cand_sorted]
    pick_local = select_peak_motion_indices(
        energies,
        n_keyframes=keyframes,
        micro_burst=micro_burst,
    )
    kf_paths: List[str] = []
    for pos, local_i in enumerate(pick_local):
        orig_idx = cand_sorted[local_i]
        bgr, _ = cand_collected[orig_idx]
        h, w = bgr.shape[:2]
        scale = min(1.0, float(max_edge) / float(max(h, w)))
        if scale < 1.0:
            bgr = cv2.resize(
                bgr,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        out_p = clip_cache / f"kf_{pos:02d}_f{orig_idx:05d}.jpg"
        cv2.imwrite(str(out_p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        kf_paths.append(str(out_p))

    return {
        "video_path": str(video_path),
        "filename": video_path.name,
        "sha256": file_sha,
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "duration_sec": round(total_frames / max(fps, 1.0), 3),
        "keyframe_paths": kf_paths,
        "motion_mean": round(float(np.mean(energies)) if energies else 0.0, 4),
        "motion_max": round(float(np.max(energies)) if energies else 0.0, 4),
        "decode_skipped_cached": False,
    }


def parse_strict_verdict_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse and validate Ref 6 JSON verdict. Returns (verdict, error_reason)."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    decoder = json.JSONDecoder()
    obj = None
    last_err = "no_json_object"
    for m in re.finditer(r"\{", cleaned):
        try:
            cand, _ = decoder.raw_decode(cleaned[m.start():])
            if isinstance(cand, dict):
                obj = cand
                if "is_jump_rope" in cand:
                    break
        except json.JSONDecodeError as exc:
            last_err = f"json_decode_error:{exc.msg}"
    if obj is None:
        return None, last_err

    required = ("is_jump_rope", "rope_visible", "primary_trick", "confidence")
    missing = [k for k in required if k not in obj]
    if missing:
        return None, f"missing_keys:{','.join(missing)}"
    if not isinstance(obj["is_jump_rope"], bool) or not isinstance(obj["rope_visible"], bool):
        return None, "invalid_bool_type"
    trick = str(obj["primary_trick"]).upper().strip()
    if trick not in ALLOWED_TRICKS:
        return None, f"invalid_trick:{trick}"
    try:
        conf = float(obj["confidence"])
    except (TypeError, ValueError):
        return None, "invalid_confidence"
    if not math.isfinite(conf):
        return None, "non_finite_confidence"
    conf = max(0.0, min(1.0, conf))

    tricks_seen = obj.get("tricks_seen", [trick])
    if not isinstance(tricks_seen, list):
        tricks_seen = [trick]
    tricks_seen = [str(t).upper().strip() for t in tricks_seen if str(t).upper().strip() in ALLOWED_TRICKS]
    if not tricks_seen:
        tricks_seen = [trick]

    return {
        "is_jump_rope": obj["is_jump_rope"],
        "rope_visible": obj["rope_visible"],
        "primary_trick": trick,
        "tricks_seen": tricks_seen,
        "confidence": round(conf, 4),
        "reason": str(obj.get("reason", ""))[:160],
    }, None


def parse_max_memory(spec: str, n_gpus: Optional[int] = None) -> Dict[int, str]:
    """Parse '0:13GiB,1:14.2GiB' -> {0: '13GiB', 1: '14.2GiB'} clamped to available GPUs."""
    out: Dict[int, str] = {}
    for part in spec.split(","):
        part = part.strip()
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        idx = int(k.strip())
        if n_gpus is None or idx < n_gpus:
            out[idx] = v.strip()
    return out


def flush_gpu_and_cache(hf_cache_dir: Optional[Path] = None, purge_cache: bool = False) -> None:
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass
    if purge_cache and hf_cache_dir and hf_cache_dir.exists():
        shutil.rmtree(hf_cache_dir, ignore_errors=True)
        hf_cache_dir.mkdir(parents=True, exist_ok=True)


def reset_gpu_peak_mem() -> None:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                try:
                    torch.cuda.reset_peak_memory_stats(i)
                except RuntimeError:
                    pass
    except ImportError:
        pass


def get_gpu_mem_gb() -> List[float]:
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return []
        return [
            round(torch.cuda.max_memory_allocated(i) / (1024 ** 3), 2)
            for i in range(torch.cuda.device_count())
        ]
    except ImportError:
        return []


def run_ref6_qwen(
    clips: List[Dict[str, Any]],
    model_id: str,
    hf_cache_dir: Path,
    verdict_out_dir: Path,
    max_new_tokens: int = 160,
    max_memory_spec: str = DEFAULT_MAX_MEMORY,
    stage1_hints: Optional[Dict[str, Dict[str, Any]]] = None,
    cascade_skip_neg_thresh: float = 0.0,
    local_files_only: bool = False,
    purge_cache: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run Ref 6 Qwen3.8-27B 4-bit VLM with verified T4 x2 headroom & SHA-256 resume."""
    verdict_out_dir.mkdir(parents=True, exist_ok=True)
    fla_info = check_fla_available()
    staged_tmp: Optional[Path] = None
    if not dry_run:
        model_id, staged_tmp = stage_kaggle_model_to_ssd(model_id, "ref6")
    is_local_dir = Path(model_id).is_dir()
    eff_local_only = local_files_only or is_local_dir

    if fla_info["fla"]:
        print("[REF6] Optional flash-linear-attention (fla) detected.")
    else:
        print("[REF6] Optional flash-linear-attention (fla) not installed; using verified PyTorch SDPA fallback.")

    results: List[Dict[str, Any]] = []
    skipped_cascade = 0
    valid_json_count = 0
    t_load = 0.0
    model = None
    processor = None

    pending: List[Tuple[Dict[str, Any], Path]] = []
    dup_by_sha: Dict[str, List[str]] = {}
    queued_shas: set[str] = set()
    for clip in clips:
        fname = clip["filename"]
        sha = clip["sha256"]
        ckpt_file = verdict_out_dir / f"{sha[:16]}.json"
        if ckpt_file.exists():
            saved = dict(json.loads(ckpt_file.read_text(encoding="utf-8")))
            saved["filename"] = fname
            saved["cached"] = True
            saved["sec"] = 0.0
            if saved.get("verdict") is not None:
                valid_json_count += 1
            results.append(saved)
            continue

        if sha in queued_shas:
            dup_by_sha.setdefault(sha, []).append(fname)
            continue

        hint = (stage1_hints or {}).get(fname, {})
        if (
            cascade_skip_neg_thresh > 0.0
            and hint.get("is_jump_rope") is False
            and float(hint.get("confidence", 0.0)) >= cascade_skip_neg_thresh
        ):
            skipped_cascade += 1
            verdict = {
                "is_jump_rope": False,
                "rope_visible": False,
                "primary_trick": "NONE",
                "tricks_seen": ["NONE"],
                "confidence": round(float(hint["confidence"]), 4),
                "reason": "cascade_skip_stage1_high_conf_neg",
            }
            rec = {
                "filename": fname,
                "sha256": sha,
                "cached": False,
                "cascade_skipped": True,
                "verdict": verdict,
                "parse_error": None,
                "raw_preview": "",
                "sec": 0.0,
            }
            write_json_atomic(ckpt_file, rec)
            valid_json_count += 1
            results.append(rec)
            continue

        queued_shas.add(sha)
        pending.append((clip, ckpt_file))

    if pending and not dry_run:
        reset_gpu_peak_mem()
        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("Ref 6 Qwen3.8-27B requires CUDA GPU (use --dry-run for CPU check).")
        os.environ["HF_HOME"] = str(hf_cache_dir)
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(
            model_id,
            cache_dir=str(hf_cache_dir),
            trust_remote_code=True,
            local_files_only=eff_local_only,
        )
        load_kwargs: Dict[str, Any] = {
            "cache_dir": str(hf_cache_dir),
            "device_map": "balanced",
            "max_memory": parse_max_memory(max_memory_spec, n_gpus=torch.cuda.device_count()),
            "low_cpu_mem_usage": True,
            "torch_dtype": torch.float16,
            "attn_implementation": "sdpa",
            "trust_remote_code": True,
            "local_files_only": eff_local_only,
        }
        if not is_prequantized_4bit(model_id):
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).eval()
        t_load = round(time.perf_counter() - t0, 2)

    for clip, ckpt_file in pending:
        fname = clip["filename"]
        hint = (stage1_hints or {}).get(fname, {})
        hint_line = f"Clip duration={clip['duration_sec']}s, fps={clip['fps']}, keyframes={len(clip['keyframe_paths'])}."
        if hint:
            hint_line += f" Prior VAR hints: {json.dumps(hint)}"

        t1 = time.perf_counter()
        if dry_run:
            raw_text = (
                '{"is_jump_rope": true, "rope_visible": true, "primary_trick": "REGULAR", '
                '"tricks_seen": ["REGULAR"], "confidence": 0.91, "reason": "dry-run synthetic output"}'
            )
        else:
            import torch  # type: ignore
            from PIL import Image  # type: ignore

            imgs = []
            for p_kf in clip["keyframe_paths"]:
                with Image.open(p_kf) as im_raw:
                    imgs.append(im_raw.convert("RGB"))
            user_content: List[Dict[str, Any]] = [{"type": "image", "image": im} for im in imgs]
            user_content.append({"type": "text", "text": hint_line})
            messages = [
                {"role": "system", "content": TRICK_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            try:
                prompt_text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt_text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inputs = processor(text=[prompt_text], images=imgs, return_tensors="pt", padding=True)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            in_len = inputs["input_ids"].shape[-1]
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            raw_text = processor.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)[0]
            del inputs, out_ids
            torch.cuda.empty_cache()

        verdict, err = parse_strict_verdict_json(raw_text)
        if verdict is not None:
            valid_json_count += 1
        rec = {
            "filename": fname,
            "sha256": clip["sha256"],
            "cached": False,
            "cascade_skipped": False,
            "verdict": verdict,
            "parse_error": err,
            "raw_preview": raw_text[:240],
            "sec": round(time.perf_counter() - t1, 2),
        }
        write_json_atomic(ckpt_file, rec)
        results.append(rec)
        for dup_fname in dup_by_sha.get(clip["sha256"], []):
            dup_rec = dict(rec)
            dup_rec["filename"] = dup_fname
            dup_rec["cached"] = True
            dup_rec["sec"] = 0.0
            if dup_rec.get("verdict") is not None:
                valid_json_count += 1
            results.append(dup_rec)

    peak_vram = get_gpu_mem_gb()
    del model, processor
    flush_gpu_and_cache(hf_cache_dir=hf_cache_dir, purge_cache=purge_cache and not is_local_dir)
    if staged_tmp is not None:
        shutil.rmtree(staged_tmp, ignore_errors=True)
    timed = [r["sec"] for r in results if not r.get("cached") and not r.get("cascade_skipped")]
    return {
        "model_id": model_id,
        "local_dir_mode": is_local_dir,
        "fla_available": fla_info["fla"],
        "causal_conv1d_available": fla_info["causal_conv1d"],
        "max_memory": max_memory_spec,
        "load_sec": t_load,
        "peak_vram_gb_per_gpu": peak_vram,
        "json_valid": f"{valid_json_count}/{len(clips)}",
        "cascade_skipped": skipped_cascade,
        "avg_sec_per_clip": round(sum(timed) / max(1, len(timed)), 2),
        "items": sorted(results, key=lambda x: x["filename"]),
    }


def discover_videos(
    video_dir: Optional[Path],
    video_list: Optional[List[str]],
    limit: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> List[Path]:
    if video_list:
        paths = [Path(p) for p in video_list]
    elif video_dir:
        paths = sorted(video_dir.rglob("*.mp4"))
    else:
        raise ValueError("Provide either --video-dir or --videos.")
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing videos: {missing[:5]}")
    if limit > 0:
        paths = paths[:limit]
    if num_shards > 1:
        paths = [p for idx, p in enumerate(paths) if idx % num_shards == shard_idx]
    return paths


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Jumpvex Referee 6 (Qwen3.8-27B 4-bit) Semantic Judge")
    p.add_argument("--video-dir", type=Path, default=None, help="Directory with .mp4 files")
    p.add_argument("--videos", nargs="+", default=None, help="Explicit .mp4 paths")
    p.add_argument("--limit", type=int, default=0, help="Max videos (0 = all)")
    p.add_argument("--shard-idx", type=int, default=0, help="Zero-based shard index")
    p.add_argument("--num-shards", type=int, default=1, help="Total shards")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for verdicts & report")
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/jvx_ref6_cache"), help="Temp keyframe cache dir")
    p.add_argument("--hf-cache-dir", type=Path, default=Path("/tmp/hf_cache"), help="HuggingFace cache dir")
    p.add_argument(
        "--model",
        type=str,
        default="",
        help=f"Model path or HF ID (default: {DEFAULT_LOCAL_MODEL} if present, else {DEFAULT_HF_MODEL})",
    )
    p.add_argument("--keyframes", type=int, default=DEFAULT_KEYFRAMES, help="Keyframes per clip (default: 10)")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE, help="Max keyframe edge px (default: 448)")
    p.add_argument("--micro-burst", type=int, default=DEFAULT_MICRO_BURST, help="Peak-motion micro-burst frames")
    p.add_argument("--max-memory", type=str, default=DEFAULT_MAX_MEMORY, help="GPU VRAM budget per device")
    p.add_argument("--max-new-tokens", type=int, default=160, help="Max generated tokens per clip")
    p.add_argument("--decode-workers", type=int, default=4, help="Parallel CPU video decode workers")
    p.add_argument("--cascade-skip-neg-thresh", type=float, default=0.0, help="Skip Ref6 for Stage1 neg >= thresh")
    p.add_argument("--stage1-hints", type=Path, default=None, help="Optional JSON dict keyed by filename")
    p.add_argument("--local-files-only", action="store_true", help="Force offline HF cache loading")
    p.add_argument("--purge-hf-cache", action="store_true", help="Delete HF cache after run")
    p.add_argument("--dry-run", action="store_true", help="CPU synthetic smoke test without HF downloads")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.hf_cache_dir.mkdir(parents=True, exist_ok=True)

    videos = discover_videos(
        args.video_dir,
        args.videos,
        limit=args.limit,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
    )
    if not videos:
        print("[FAIL] Zero .mp4 files found for Ref 6.", file=sys.stderr)
        return 1

    model_id, is_local = resolve_model_source(args.model)
    verdict_out_dir = args.out_dir / "ref6_verdicts"
    workers = max(1, min(args.decode_workers, len(videos)))
    print(
        f"[REF6] Decoding {len(videos)} video(s) with {workers} CPU worker(s) "
        f"(cap.grab + {args.keyframes} kf @ {args.max_edge}px)..."
    )

    clips: List[Dict[str, Any]] = []
    decode_errors: List[Dict[str, str]] = []

    def _decode_if_needed(vp: Path) -> Dict[str, Any]:
        f_sha = sha256_file(vp)
        needed = not (verdict_out_dir / f"{f_sha[:16]}.json").exists()
        return decode_ref6_keyframes(
            vp,
            cache_dir=args.cache_dir,
            keyframes=args.keyframes,
            max_edge=args.max_edge,
            micro_burst=args.micro_burst,
            need_decode=needed,
            file_sha=f_sha,
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {ex.submit(_decode_if_needed, vp): vp for vp in videos}
        for fut in as_completed(fut_map):
            vp = fut_map[fut]
            try:
                clips.append(fut.result())
            except Exception as exc:
                decode_errors.append({"video": str(vp), "error": str(exc)})
                print(f"[WARN] Ref 6 decode failed for {vp.name}: {exc}", file=sys.stderr)
    clips.sort(key=lambda c: c["filename"])

    if not clips:
        print("[FAIL] 100% of videos failed to decode in Ref 6.", file=sys.stderr)
        return 1

    stage1_hints: Dict[str, Dict[str, Any]] = {}
    if args.stage1_hints and args.stage1_hints.exists():
        stage1_hints = json.loads(args.stage1_hints.read_text(encoding="utf-8"))

    print(
        f"[REF6] Running Qwen3.8-27B 4-bit: {model_id} "
        f"(local_dir={is_local}, max_memory={args.max_memory})..."
    )
    ref6_res = run_ref6_qwen(
        clips=clips,
        model_id=model_id,
        hf_cache_dir=args.hf_cache_dir,
        verdict_out_dir=verdict_out_dir,
        max_new_tokens=args.max_new_tokens,
        max_memory_spec=args.max_memory,
        stage1_hints=stage1_hints,
        cascade_skip_neg_thresh=args.cascade_skip_neg_thresh,
        local_files_only=args.local_files_only or is_local,
        purge_cache=args.purge_hf_cache and not args.dry_run and not is_local,
        dry_run=args.dry_run,
    )
    print(
        f"[REF6 DONE] valid={ref6_res['json_valid']} skipped={ref6_res['cascade_skipped']} "
        f"load={ref6_res['load_sec']}s avg={ref6_res['avg_sec_per_clip']}s/clip "
        f"vram={ref6_res['peak_vram_gb_per_gpu']} GB"
    )

    report: Dict[str, Any] = {
        "referee": "ref6_qwen38_27b",
        "runner_version": "v1_standalone",
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "n_videos_requested": len(videos),
        "n_videos_decoded": len(clips),
        "decode_errors": decode_errors,
        "dry_run": args.dry_run,
        "clips": clips,
        "ref6": ref6_res,
    }
    out_json = args.out_dir / "ref6_report.json"
    write_json_atomic(out_json, report)
    print(f"[OK] Saved Ref 6 report -> {out_json}")

    valid_n = int(str(ref6_res["json_valid"]).split("/", 1)[0])
    if valid_n == 0 and len(clips) > 0:
        print(
            f"[FAIL] Faithful failure: 0/{len(clips)} valid JSON verdicts from {ref6_res['model_id']}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

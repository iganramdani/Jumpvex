#!/usr/bin/env python3
"""Jumpvex Referee 5 — V-JEPA 2.1 ViT-G/16 (2B) Temporal Video Embedding Extractor.

Standalone & importable referee module (1 Referee = 1 Script architecture):
  - Default offline Private Kaggle Dataset: /kaggle/input/jumpvex-ref5-vjepa21-v1
    with automatic fallback to HF: apiantonio/vjepa2.1-vit-gigantic-384.
  - Fast CPU decode using cv2 cap.grab() + cap.retrieve() (skips full YUV->BGR
    decoding on unused frames) + aspect-ratio-preserving 384x384 letterboxing.
  - Dual-GPU parallel inference (cuda:0 + cuda:1) in FP16 with zero bitsandbytes
    dependency, configurable --batch-size (default 1; optional 2 with automatic
    CUDA OOM fallback to batch_size=1).
  - Saves compact temporal sequence embeddings (16, 1664) fp16 + pooled fp16 +
    temporal_var fp32 + raw_n_tokens int32 atomically per clip (SHA-256 keyed).
  - Resume-safe: skips video decode completely when SHA-256 .npz already exists.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_LOAD_LOCK = threading.Lock()
DEFAULT_LOCAL_MODEL = "/kaggle/input/jumpvex-ref5-vjepa21-v1"
DEFAULT_HF_MODEL = "apiantonio/vjepa2.1-vit-gigantic-384"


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


def save_npz_atomic(path: Path, **arrays: Any) -> None:
    import numpy as np  # type: ignore

    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(str(tmp), **arrays)
    os.replace(tmp, path)


def letterbox_resize(bgr: Any, size: int = 384) -> Any:
    """Resize preserving aspect ratio with black padding to (size, size)."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    h, w = bgr.shape[:2]
    if h == size and w == size:
        return bgr
    scale = float(size) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=bgr.dtype)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


DEFAULT_WINDOW_SEC = 4.2


def compute_ref5_window_indices(
    total_frames: int,
    fps: float,
    num_frames: int = 64,
    window_sec: float = DEFAULT_WINDOW_SEC,
) -> Tuple[int, int, List[int]]:
    """Compute centered active temporal window [start_idx, end_idx] and sampled frame indices.

    Samples `num_frames` uniformly across a centered `window_sec` (default 4.2s @ 15 FPS -> ~64 frames)
    active window. On clips shorter than `window_sec`, clamps cleanly to `[0, total_frames - 1]`.
    """
    import numpy as np  # type: ignore

    if total_frames <= 0:
        return 0, 0, []
    safe_fps = float(fps) if (fps and fps > 0.0) else 30.0
    safe_num = max(1, int(num_frames))
    last_idx = max(0, int(total_frames) - 1)
    duration_sec = float(total_frames) / safe_fps

    if window_sec > 0.0 and duration_sec > window_sec:
        win_frames = max(1, int(round(window_sec * safe_fps)))
        start_idx = max(0, (total_frames - win_frames) // 2)
        end_idx = min(last_idx, start_idx + win_frames - 1)
    else:
        start_idx = 0
        end_idx = last_idx

    raw_indices = np.linspace(start_idx, end_idx, safe_num, dtype=int).tolist()
    indices = [max(0, min(last_idx, int(idx))) for idx in raw_indices]
    return start_idx, end_idx, indices


def decode_ref5_clip(
    video_path: Path,
    cache_dir: Path,
    num_frames: int = 64,
    size: int = 384,
    need_decode: bool = True,
    file_sha: Optional[str] = None,
    window_sec: float = DEFAULT_WINDOW_SEC,
) -> Dict[str, Any]:
    """Fast decode for Ref 5 using cap.grab() + cap.retrieve() across a centered 4.2s active window."""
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
            "ref5_npy": "",
            "ref5_shape": [],
            "decode_skipped_cached": True,
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    collected: Dict[int, Any] = {}
    win_start = 0
    win_end = 0
    sampled_indices: List[int] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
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
            win_start, win_end, sampled_indices = compute_ref5_window_indices(
                total_frames=total_frames,
                fps=fps,
                num_frames=num_frames,
                window_sec=window_sec,
            )
            ref5_idx = set(sampled_indices)
            for i, fr in enumerate(raw_frames):
                if i in ref5_idx:
                    lb = letterbox_resize(fr, size=size)
                    collected[i] = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        else:
            win_start, win_end, sampled_indices = compute_ref5_window_indices(
                total_frames=total_frames,
                fps=fps,
                num_frames=num_frames,
                window_sec=window_sec,
            )
            ref5_idx = set(sampled_indices)
            needed_max = max(ref5_idx, default=0)
            i = 0
            while i <= needed_max:
                if not cap.grab():
                    break
                if i in ref5_idx:
                    ok_r, fr = cap.retrieve()
                    if ok_r and fr is not None:
                        lb = letterbox_resize(fr, size=size)
                        collected[i] = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
                i += 1
    finally:
        cap.release()

    if not collected:
        raise RuntimeError(f"No Ref5 frames extracted from {video_path}")

    r5_list = [collected[idx] for idx in sampled_indices if idx in collected]
    if not r5_list:
        r5_list = [collected[k] for k in sorted(collected.keys())]
    while len(r5_list) < num_frames:
        r5_list.append(r5_list[-1])
    ref5_array = np.stack(r5_list[:num_frames], axis=0)

    clip_cache = cache_dir / file_sha[:16]
    clip_cache.mkdir(parents=True, exist_ok=True)
    npy_path = clip_cache / "ref5_clip_384.npy"
    tmp_npy = clip_cache / f".ref5_{os.getpid()}_{id(ref5_array)}.tmp.npy"
    np.save(str(tmp_npy), ref5_array)
    os.replace(tmp_npy, npy_path)

    return {
        "video_path": str(video_path),
        "filename": video_path.name,
        "sha256": file_sha,
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "duration_sec": round(total_frames / max(fps, 1.0), 3),
        "window_start_frame": win_start,
        "window_end_frame": win_end,
        "ref5_npy": str(npy_path),
        "ref5_shape": list(ref5_array.shape),
        "decode_skipped_cached": False,
    }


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
        import shutil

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


def _extract_tokens_single(
    arr: Any,
    processor: Any,
    model: Any,
    device_str: str,
) -> Any:
    import torch  # type: ignore

    with torch.inference_mode():
        frames_list = [arr[i] for i in range(arr.shape[0])]
        inputs = processor(frames_list, return_tensors="pt")
        inputs = {
            k: v.to(device_str, dtype=torch.float16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        outputs = model(**inputs)
        return outputs.last_hidden_state.float().cpu().numpy()[0]


def _extract_tokens_batch(
    arrs: List[Any],
    processor: Any,
    model: Any,
    device_str: str,
) -> List[Any]:
    import torch  # type: ignore

    if len(arrs) == 1:
        return [_extract_tokens_single(arrs[0], processor, model, device_str)]

    with torch.inference_mode():
        videos_batch = [[arr[i] for i in range(arr.shape[0])] for arr in arrs]
        inputs = processor(videos_batch, return_tensors="pt")
        inputs = {
            k: v.to(device_str, dtype=torch.float16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        outputs = model(**inputs)
        hidden = outputs.last_hidden_state.float().cpu().numpy()
        return [hidden[b] for b in range(hidden.shape[0])]


def _save_clip_embedding(
    clip: Dict[str, Any],
    emb_file: Path,
    tokens: Any,
    save_seq: bool,
    keep_frame_cache: bool,
    device_str: str,
    elapsed_sec: float,
) -> Dict[str, Any]:
    import numpy as np  # type: ignore

    pooled = tokens.mean(axis=0).astype(np.float16)
    if save_seq and tokens.shape[0] > 16:
        bins = np.array_split(tokens, 16, axis=0)
        seq = np.stack([b.mean(axis=0) for b in bins], axis=0).astype(np.float16)
    else:
        seq = tokens.astype(np.float16) if save_seq else pooled[None, :]
    temporal_var = float(tokens.var(axis=0).mean())
    raw_n_tokens = int(tokens.shape[0])

    save_kwargs: Dict[str, Any] = {
        "pooled": pooled,
        "temporal_var": np.float32(temporal_var),
        "raw_n_tokens": np.int32(raw_n_tokens),
    }
    if save_seq:
        save_kwargs["seq"] = seq
    save_npz_atomic(emb_file, **save_kwargs)

    if not keep_frame_cache and clip.get("ref5_npy"):
        try:
            Path(clip["ref5_npy"]).unlink(missing_ok=True)
        except OSError:
            pass

    return {
        "filename": clip["filename"],
        "sha256": clip["sha256"],
        "device": device_str,
        "cached": False,
        "emb_dim": int(pooled.shape[-1]),
        "seq_tokens": int(seq.shape[0]),
        "raw_n_tokens": raw_n_tokens,
        "temporal_var": round(temporal_var, 6),
        "sec": round(elapsed_sec, 2),
    }


def _ref5_worker(
    device_str: str,
    shard: List[Dict[str, Any]],
    model_id: str,
    hf_cache_dir: Path,
    emb_out_dir: Path,
    local_files_only: bool,
    save_seq: bool,
    keep_frame_cache: bool,
    batch_size: int,
    dry_run: bool,
) -> Tuple[float, List[Dict[str, Any]]]:
    import numpy as np  # type: ignore

    results: List[Dict[str, Any]] = []
    t_load = 0.0
    model = None
    processor = None

    pending: List[Tuple[Dict[str, Any], Path]] = []
    for clip in shard:
        sha = clip["sha256"]
        emb_file = emb_out_dir / f"{sha[:16]}_vjepa21.npz"
        if emb_file.exists():
            with np.load(str(emb_file)) as data:
                results.append({
                    "filename": clip["filename"],
                    "sha256": sha,
                    "device": device_str,
                    "cached": True,
                    "emb_dim": int(data["pooled"].shape[-1]),
                    "seq_tokens": int(data["seq"].shape[0]) if "seq" in data else 1,
                    "raw_n_tokens": int(data["raw_n_tokens"]) if "raw_n_tokens" in data else 0,
                    "temporal_var": float(data["temporal_var"]),
                    "sec": 0.0,
                })
        else:
            pending.append((clip, emb_file))

    if not pending:
        return 0.0, results

    if not dry_run:
        import torch  # type: ignore
        from transformers import AutoModel, AutoVideoProcessor  # type: ignore

        t0 = time.perf_counter()
        with _LOAD_LOCK:
            processor = AutoVideoProcessor.from_pretrained(
                model_id,
                cache_dir=str(hf_cache_dir),
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            model = AutoModel.from_pretrained(
                model_id,
                cache_dir=str(hf_cache_dir),
                torch_dtype=torch.float16,
                trust_remote_code=True,
                local_files_only=local_files_only,
            ).to(device_str).eval()
        t_load = round(time.perf_counter() - t0, 2)

    eff_batch = max(1, int(batch_size))
    for start in range(0, len(pending), eff_batch):
        chunk = pending[start:start + eff_batch]
        t1 = time.perf_counter()
        arrs = [np.load(clip["ref5_npy"]) for clip, _ in chunk]

        if dry_run:
            tokens_list = [
                np.mean(arr.astype(np.float32) / 255.0, axis=(1, 2))
                for arr in arrs
            ]
        else:
            try:
                tokens_list = _extract_tokens_batch(arrs, processor, model, device_str)
            except RuntimeError as exc:
                if eff_batch > 1 and "out of memory" in str(exc).lower():
                    print(
                        f"[WARN] Ref 5 CUDA OOM on {device_str} with batch_size={eff_batch}; "
                        "falling back to batch_size=1 for this chunk.",
                        file=sys.stderr,
                    )
                    flush_gpu_and_cache()
                    tokens_list = [
                        _extract_tokens_single(arr, processor, model, device_str)
                        for arr in arrs
                    ]
                else:
                    raise

        per_clip_sec = (time.perf_counter() - t1) / max(1, len(chunk))
        for (clip, emb_file), tokens in zip(chunk, tokens_list):
            results.append(
                _save_clip_embedding(
                    clip=clip,
                    emb_file=emb_file,
                    tokens=tokens,
                    save_seq=save_seq,
                    keep_frame_cache=keep_frame_cache,
                    device_str=device_str,
                    elapsed_sec=per_clip_sec,
                )
            )

    del model, processor
    flush_gpu_and_cache()
    return t_load, results


def run_ref5_vjepa(
    clips: List[Dict[str, Any]],
    model_id: str,
    hf_cache_dir: Path,
    emb_out_dir: Path,
    local_files_only: bool = False,
    save_seq: bool = True,
    keep_frame_cache: bool = False,
    batch_size: int = 1,
    purge_cache: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run Ref 5 V-JEPA 2.1 ViT-G/16 across all available CUDA GPUs in parallel."""
    emb_out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache_dir)

    if not dry_run:
        reset_gpu_peak_mem()
    devices: List[str] = ["cpu"]
    if not dry_run:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            raise RuntimeError("Ref 5 V-JEPA requires CUDA GPU (use --dry-run for CPU check).")
        n_gpu = torch.cuda.device_count()
        devices = [f"cuda:{i}" for i in range(max(1, n_gpu))]

    # Deduplicate by sha256 before sharding so duplicate files never race on .npy unlink or .npz write
    unique_clips: List[Dict[str, Any]] = []
    seen_sha: Dict[str, List[Dict[str, Any]]] = {}
    for clip in clips:
        sha = clip["sha256"]
        if sha not in seen_sha:
            seen_sha[sha] = [clip]
            unique_clips.append(clip)
        else:
            seen_sha[sha].append(clip)

    shards: List[List[Dict[str, Any]]] = [[] for _ in devices]
    for idx, clip in enumerate(unique_clips):
        shards[idx % len(devices)].append(clip)

    all_results: List[Dict[str, Any]] = []
    max_load = 0.0
    staged_tmp: Optional[Path] = None
    if not dry_run:
        model_id, staged_tmp = stage_kaggle_model_to_ssd(model_id, "ref5")
    is_local_dir = Path(model_id).is_dir()
    eff_local_only = local_files_only or is_local_dir

    if len(devices) == 1:
        max_load, all_results = _ref5_worker(
            devices[0],
            shards[0],
            model_id,
            hf_cache_dir,
            emb_out_dir,
            eff_local_only,
            save_seq,
            keep_frame_cache,
            batch_size,
            dry_run,
        )
    else:
        worker_local_only = eff_local_only
        if not dry_run and not worker_local_only:
            from huggingface_hub import snapshot_download  # type: ignore

            print(f"[REF5] Pre-downloading {model_id} once before parallel GPU launch...")
            snapshot_download(
                repo_id=model_id,
                cache_dir=str(hf_cache_dir),
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
            )
            worker_local_only = True
        print(f"[REF5] Launching {len(devices)} parallel GPU workers: {devices} (batch_size={batch_size})")
        with ThreadPoolExecutor(max_workers=len(devices)) as ex:
            futs = [
                ex.submit(
                    _ref5_worker,
                    dev,
                    sh,
                    model_id,
                    hf_cache_dir,
                    emb_out_dir,
                    worker_local_only,
                    save_seq,
                    keep_frame_cache,
                    batch_size,
                    dry_run,
                )
                for dev, sh in zip(devices, shards)
                if sh
            ]
            for fut in as_completed(futs):
                t_l, res = fut.result()
                max_load = max(max_load, t_l)
                all_results.extend(res)

    by_sha = {r["sha256"]: r for r in all_results}
    expanded_results: List[Dict[str, Any]] = []
    for sha, dup_clips in seen_sha.items():
        base = by_sha[sha]
        for i, dc in enumerate(dup_clips):
            if i == 0:
                expanded_results.append(base)
            else:
                dup_rec = dict(base)
                dup_rec["filename"] = dc["filename"]
                dup_rec["cached"] = True
                dup_rec["sec"] = 0.0
                expanded_results.append(dup_rec)
    all_results = expanded_results

    peak_vram = get_gpu_mem_gb()
    flush_gpu_and_cache(hf_cache_dir=hf_cache_dir, purge_cache=purge_cache)
    if staged_tmp is not None:
        shutil.rmtree(staged_tmp, ignore_errors=True)
    uncached = [r["sec"] for r in all_results if not r["cached"]]
    return {
        "model_id": model_id,
        "local_dir_mode": is_local_dir,
        "batch_size": max(1, int(batch_size)),
        "devices": devices,
        "load_sec": max_load,
        "peak_vram_gb_per_gpu": peak_vram,
        "items": sorted(all_results, key=lambda x: x["filename"]),
        "avg_sec_per_clip": round(sum(uncached) / max(1, len(uncached)), 2),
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
    p = argparse.ArgumentParser(description="Jumpvex Referee 5 (V-JEPA 2.1 ViT-G 2B) Runner")
    p.add_argument("--video-dir", type=Path, default=None, help="Directory with .mp4 files")
    p.add_argument("--videos", nargs="+", default=None, help="Explicit .mp4 paths")
    p.add_argument("--limit", type=int, default=0, help="Max videos (0 = all)")
    p.add_argument("--shard-idx", type=int, default=0, help="Zero-based shard index")
    p.add_argument("--num-shards", type=int, default=1, help="Total shards")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for embeddings & report")
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/jvx_ref5_cache"), help="Temp frame cache dir")
    p.add_argument("--hf-cache-dir", type=Path, default=Path("/tmp/hf_cache"), help="HuggingFace cache dir")
    p.add_argument(
        "--model",
        type=str,
        default="",
        help=f"Model path or HF ID (default: {DEFAULT_LOCAL_MODEL} if present, else {DEFAULT_HF_MODEL})",
    )
    p.add_argument("--num-frames", type=int, default=64, help="Number of frames sampled per clip")
    p.add_argument("--frame-size", type=int, default=384, help="Letterboxed frame size")
    p.add_argument("--batch-size", type=int, default=1, help="Clips per GPU forward pass (default: 1; optional: 2)")
    p.add_argument("--decode-workers", type=int, default=4, help="Parallel CPU video decode workers")
    p.add_argument("--local-files-only", action="store_true", help="Force offline HF cache loading")
    p.add_argument("--keep-frame-cache", action="store_true", help="Keep temp ref5 .npy after inference")
    p.add_argument("--purge-hf-cache", action="store_true", help="Delete HF cache after run")
    p.add_argument("--no-seq-emb", action="store_true", help="Save only pooled Ref5 embedding")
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
        print("[FAIL] Zero .mp4 files found for Ref 5.", file=sys.stderr)
        return 1

    model_id, is_local = resolve_model_source(args.model)
    emb_out_dir = args.out_dir / "ref5_embeddings"
    workers = max(1, min(args.decode_workers, len(videos)))
    print(
        f"[REF5] Decoding {len(videos)} video(s) with {workers} CPU worker(s) "
        f"(cap.grab + letterbox {args.frame_size}x{args.frame_size})..."
    )

    clips: List[Dict[str, Any]] = []
    decode_errors: List[Dict[str, str]] = []

    def _decode_if_needed(vp: Path) -> Dict[str, Any]:
        f_sha = sha256_file(vp)
        needed = not (emb_out_dir / f"{f_sha[:16]}_vjepa21.npz").exists()
        return decode_ref5_clip(
            vp,
            cache_dir=args.cache_dir,
            num_frames=args.num_frames,
            size=args.frame_size,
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
                print(f"[WARN] Ref 5 decode failed for {vp.name}: {exc}", file=sys.stderr)
    clips.sort(key=lambda c: c["filename"])

    if not clips:
        print("[FAIL] 100% of videos failed to decode in Ref 5.", file=sys.stderr)
        return 1

    print(
        f"[REF5] Running V-JEPA 2.1: {model_id} "
        f"(local_dir={is_local}, batch_size={args.batch_size})..."
    )
    ref5_res = run_ref5_vjepa(
        clips=clips,
        model_id=model_id,
        hf_cache_dir=args.hf_cache_dir,
        emb_out_dir=emb_out_dir,
        local_files_only=args.local_files_only or is_local,
        save_seq=not args.no_seq_emb,
        keep_frame_cache=args.keep_frame_cache,
        batch_size=args.batch_size,
        purge_cache=args.purge_hf_cache and not args.dry_run and not is_local,
        dry_run=args.dry_run,
    )
    print(
        f"[REF5 DONE] devices={ref5_res['devices']} load={ref5_res['load_sec']}s "
        f"avg={ref5_res['avg_sec_per_clip']}s/clip vram={ref5_res['peak_vram_gb_per_gpu']} GB"
    )

    report: Dict[str, Any] = {
        "referee": "ref5_vjepa21",
        "runner_version": "v1_standalone",
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "n_videos_requested": len(videos),
        "n_videos_decoded": len(clips),
        "decode_errors": decode_errors,
        "dry_run": args.dry_run,
        "clips": [{k: v for k, v in c.items() if k != "ref5_npy"} for c in clips],
        "ref5": ref5_res,
    }
    out_json = args.out_dir / "ref5_report.json"
    write_json_atomic(out_json, report)
    print(f"[OK] Saved Ref 5 report -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Jumpvex GitHub Actions 20-Job (80-vCPU) Parallel CPU Swarm Benchmark & Probe.

Runs a true multi-process Jumpvex DSP/kinematics + STFT audio feature benchmark
across all available vCPUs on each runner (default 4 vCPU x 20 runners = 80 vCPU),
checks reachability of public dataset hosts (HuggingFace, Zenodo, Kaggle), and
emits a compact JSON telemetry report for cross-runner aggregation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import platform
import shutil
import time
import urllib.request
from typing import Any, Dict, List

import numpy as np


def _read_cpu_model() -> str:
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _read_ram_gb() -> float:
    try:
        for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kb = float(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def _probe_host(url: str, timeout: float = 8.0) -> int:
    req = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": "Jumpvex-CI-Swarm-Probe/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200))
    except Exception as exc:
        code = getattr(exc, "code", None)
        return int(code) if isinstance(code, int) else -1


def _dsp_core_worker(args: tuple[int, float]) -> Dict[str, Any]:
    """Run real Jumpvex-style 30 Hz pose kinematics + FFT cadence + STFT audio compute."""
    core_idx, duration_s = args
    rng = np.random.default_rng(1000 + core_idx)
    n_frames = 300  # 10s @ 30 Hz clip
    t = np.arange(n_frames, dtype=np.float32) / 30.0
    base_pose = np.sin(2.0 * math.pi * 2.2 * t)[:, None] * rng.uniform(0.5, 1.5, size=(1, 17)).astype(np.float32)
    audio_frames = rng.standard_normal((n_frames, 1024)).astype(np.float32)
    hann = np.hanning(1024).astype(np.float32)[None, :]

    t0 = time.perf_counter()
    clips_done = 0
    frames_done = 0
    checksum = 0.0

    while (time.perf_counter() - t0) < duration_s:
        sig = base_pose + 0.05 * rng.standard_normal(base_pose.shape).astype(np.float32)
        vel = np.gradient(sig, 1.0 / 30.0, axis=0)
        acc = np.gradient(vel, 1.0 / 30.0, axis=0)

        # FFT autocorrelation cadence prior (Jumpvex 37-ch style)
        v1 = (0.6 * vel[:, 7] + 0.4 * vel[:, 11]).astype(np.float64)
        v1 = v1 - v1.mean()
        f_seg = np.fft.rfft(v1, n=1024)
        acf = np.fft.irfft(f_seg * np.conj(f_seg), n=1024)[:45]

        # 1024-pt STFT audio energy bands
        spec = np.abs(np.fft.rfft(audio_frames * hann, axis=1)) ** 2
        band_low = np.log1p(spec[:, 3:20].mean(axis=1))
        band_mid = np.log1p(spec[:, 20:128].mean(axis=1))
        band_high = np.log1p(spec[:, 128:480].mean(axis=1))

        checksum += float(acc[-1, 0] + acf[14] + band_low.mean() + band_mid.mean() + band_high.mean())
        clips_done += 1
        frames_done += n_frames

    elapsed = time.perf_counter() - t0
    return {
        "core_idx": core_idx,
        "clips_done": clips_done,
        "frames_done": frames_done,
        "elapsed_s": round(elapsed, 3),
        "frames_per_sec": round(frames_done / max(elapsed, 1e-6), 1),
        "checksum": round(checksum, 4),
    }


def run_worker(worker_id: int, duration_s: float, out_path: pathlib.Path) -> int:
    duration_s = max(5.0, min(60.0, float(duration_s)))
    n_cpus = max(1, os.cpu_count() or 1)
    ram_gb = _read_ram_gb()
    disk_free_gb = round(shutil.disk_usage("/tmp").free / (1024.0 ** 3), 2)
    cpu_model = _read_cpu_model()

    t_start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_cpus) as pool:
        core_results = list(pool.map(_dsp_core_worker, [(i, duration_s) for i in range(n_cpus)]))
    wall_s = time.perf_counter() - t_start

    total_clips = sum(r["clips_done"] for r in core_results)
    total_frames = sum(r["frames_done"] for r in core_results)
    agg_fps = round(total_frames / max(wall_s, 1e-6), 1)

    probes = {
        "huggingface": _probe_host("https://huggingface.co"),
        "zenodo": _probe_host("https://zenodo.org"),
        "kaggle": _probe_host("https://www.kaggle.com"),
    }

    report = {
        "worker_id": worker_id,
        "hostname": platform.node(),
        "cpu_count": n_cpus,
        "ram_gb": ram_gb,
        "disk_free_gb": disk_free_gb,
        "cpu_model": cpu_model,
        "duration_target_s": duration_s,
        "wall_s": round(wall_s, 3),
        "total_clips_10s": total_clips,
        "total_frames_30hz": total_frames,
        "aggregate_fps": agg_fps,
        "probes": probes,
        "cores": core_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[worker {worker_id:02d}] cpus={n_cpus} ram={ram_gb}GB disk_free={disk_free_gb}GB | "
        f"clips_10s={total_clips} ({agg_fps:,.1f} frames/s) | probes={probes} | cpu={cpu_model}",
        flush=True,
    )
    return 0


def summarize_dir(in_dir: pathlib.Path, summary_md: pathlib.Path | None) -> int:
    rows: List[Dict[str, Any]] = []
    for p in sorted(in_dir.rglob("worker_*.json")):
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    rows.sort(key=lambda r: int(r.get("worker_id", -1)))
    if not rows:
        print("No worker telemetry JSON files found.", flush=True)
        return 1

    total_vcpu = sum(int(r["cpu_count"]) for r in rows)
    total_ram = round(sum(float(r["ram_gb"]) for r in rows), 1)
    total_clips = sum(int(r["total_clips_10s"]) for r in rows)
    total_frames = sum(int(r["total_frames_30hz"]) for r in rows)
    total_fps = round(sum(float(r["aggregate_fps"]) for r in rows), 1)
    avg_wall = round(sum(float(r["wall_s"]) for r in rows) / len(rows), 2)

    lines = [
        "## Jumpvex 20-Job Parallel GitHub Actions CPU Swarm Report",
        "",
        f"- **Active Runners Completed:** `{len(rows)} / 20`",
        f"- **Combined Compute:** `{total_vcpu}` vCPUs | `{total_ram:.1f}` GB RAM",
        f"- **Combined Jumpvex DSP+STFT Throughput:** `{total_fps:,.1f}` frames/s (`{total_clips:,}` x 10s clips processed in avg `{avg_wall:.2f}s`)",
        f"- **Total 30 Hz Frames Processed:** `{total_frames:,}`",
        "",
        "| Worker | vCPU | RAM (GB) | Disk Free (GB) | 10s Clips | Throughput (frames/s) | HF / Zenodo / Kaggle | CPU Model |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        pr = r.get("probes") or {}
        probe_s = f"{pr.get('huggingface', -1)} / {pr.get('zenodo', -1)} / {pr.get('kaggle', -1)}"
        lines.append(
            f"| {int(r['worker_id']):02d} | {r['cpu_count']} | {r['ram_gb']} | {r['disk_free_gb']} | "
            f"{r['total_clips_10s']} | {r['aggregate_fps']:,.1f} | {probe_s} | {r['cpu_model']} |"
        )
    text = "\n".join(lines) + "\n"
    print(text, flush=True)
    if summary_md is not None:
        with open(summary_md, "a", encoding="utf-8") as f:
            f.write(text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Jumpvex GitHub Actions 20-job CPU swarm benchmark.")
    ap.add_argument("--worker-id", type=int, default=-1)
    ap.add_argument("--duration-sec", type=float, default=20.0)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--summarize", type=pathlib.Path, default=None)
    ap.add_argument("--github-step-summary", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if args.summarize is not None:
        return summarize_dir(args.summarize, args.github_step_summary)
    if args.worker_id < 0 or args.out is None:
        ap.error("Provide --worker-id and --out, or --summarize <dir>")
    return run_worker(args.worker_id, args.duration_sec, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Jumpvex AI Engine v18 — PyTorch VM Trainer for Live (`JVX8` Causal MS-TCN)
and Studio (`ONNX` Bidirectional BiGRU + MS-TCN).

Trains on `training/dataset/features_v18.jvxbin` (20-channel `FeatureFrame` sequences)
with count-calibrated peak targets, balanced focal BCE loss, and AdamW cosine annealing.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

from extract_poses import CHANNEL_NAMES, CHANNEL_SCHEMA_SHA256_PREFIX, NUM_CHANNELS

NUM_OUTPUTS = 19  # 5 event + 4 arm + 7 leg + 3 rope


def load_features_v18(bin_path: Path) -> list[dict]:
    data = bin_path.read_bytes()
    assert data[:4] == b"JVF8", f"Bad JVF8 magic: {data[:4]!r}"
    off = 4
    ver, n_ch, n_rec = struct.unpack_from("<HHI", data, off)
    off += 8
    schema_hash = data[off : off + 8]
    off += 8
    assert ver == 2 and n_ch == NUM_CHANNELS
    assert schema_hash == CHANNEL_SCHEMA_SHA256_PREFIX, "Feature schema hash mismatch"

    records = []
    for _ in range(n_rec):
        (name_len,) = struct.unpack_from("<H", data, off)
        off += 2
        name = data[off : off + name_len].decode("utf-8")
        off += name_len
        t_len, gt_jumps, is_ijrc, has_3d = struct.unpack_from("<IIIB", data, off)
        off += 13
        ts = np.frombuffer(data, dtype="<i8", count=t_len, offset=off).copy()
        off += t_len * 8
        feats = np.frombuffer(data, dtype="<f4", count=t_len * n_ch, offset=off).reshape(t_len, n_ch).copy()
        off += t_len * n_ch * 4
        records.append({
            "name": name,
            "ts": ts,
            "feats": feats,
            "gt_jumps": int(gt_jumps),
            "is_ijrc": int(is_ijrc),
            "has_3d": bool(has_3d),
        })
    return records


def build_count_calibrated_targets(rec: dict) -> np.ndarray:
    """Build [T, 19] soft targets calibrated to verified ground-truth jump/step count."""
    feats = rec["feats"]
    t_len = len(feats)
    gt = rec["gt_jumps"]
    is_ijrc = rec["is_ijrc"] == 1
    y = np.zeros((t_len, NUM_OUTPUTS), dtype=np.float32)
    if t_len < 5 or gt <= 0:
        return y

    hip = feats[:, 0]
    l_ank = feats[:, 2]
    r_ank = feats[:, 3]
    aud_mad = np.clip(feats[:, 17], 0.0, 4.0)
    opt_e = np.clip(feats[:, 18], 0.0, 4.0)

    if is_ijrc:
        # High-cadence alternating leg + audio whip + optical energy signal
        sig = 0.40 * np.abs(feats[:, 4]) + 0.30 * aud_mad * 0.35 + 0.30 * opt_e * 0.35
        min_dist = 3
    else:
        sig = 0.55 * hip + 0.25 * np.maximum(l_ank, r_ank) + 0.20 * aud_mad * 0.25
        min_dist = 5

    peaks, props = find_peaks(sig, distance=min_dist, prominence=0.02)
    if len(peaks) > gt:
        # Keep top-gt strongest peaks matching verified ground-truth count
        order = np.argsort(sig[peaks])[::-1][:gt]
        peaks = np.sort(peaks[order])

    # Mark Gaussian-smoothed peak targets (width +-1 frame) + active envelope
    for idx_p, p in enumerate(peaks):
        for dt, val in ((-1, 0.45), (0, 1.0), (1, 0.45)):
            k = p + dt
            if 0 <= k < t_len:
                y[k, 0] = max(y[k, 0], val)
                if is_ijrc:
                    is_right = (feats[p, 4] > 0.0) if abs(feats[p, 4]) > 0.08 else ((idx_p % 2) == 0)
                    ch_lr = 2 if is_right else 1
                    y[k, ch_lr] = max(y[k, ch_lr], val)
                else:
                    y[k, 1] = max(y[k, 1], val * 0.5)
                    y[k, 2] = max(y[k, 2], val * 0.5)
        # Active skipping window around each peak (+-15 frames ~ 0.5s)
        a0, a1 = max(0, p - 15), min(t_len, p + 16)
        y[a0:a1, 3] = 1.0

    # Weak kinematic primitive supervision (arm: open=5, cross=6; leg: regular=9, boxer=10, high_knee=11; rope: 1x=16)
    y[:, 5] = 1.0
    y[:, 9] = 1.0
    y[:, 16] = 1.0
    cross_mask = feats[:, 11] < -0.10
    y[cross_mask, 5] = 0.0
    y[cross_mask, 6] = 1.0
    hk_mask = np.maximum(feats[:, 5], feats[:, 6]) > 1.05
    y[hk_mask, 9] = 0.0
    y[hk_mask, 11] = 1.0
    return y


class LiveCausalMsTcn(nn.Module):
    """Exact PyTorch mirror of `LiveCausalJvx8Core.kt` (causal depthwise k=3 + pointwise 1x1)."""

    def __init__(self, in_ch: int = NUM_CHANNELS, out_ch: int = NUM_OUTPUTS, hidden: int = 32, num_blocks: int = 5):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.hidden = hidden
        self.num_blocks = num_blocks
        self.stem = nn.Conv1d(in_ch, hidden, kernel_size=1)
        self.dws = nn.ModuleList([
            nn.Conv1d(hidden, hidden, kernel_size=3, dilation=(1 << b), groups=hidden)
            for b in range(num_blocks)
        ])
        self.pws = nn.ModuleList([
            nn.Conv1d(hidden, hidden, kernel_size=1)
            for _ in range(num_blocks)
        ])
        self.head = nn.Conv1d(hidden, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] -> [B, C, T]
        h = F.relu(self.stem(x.transpose(1, 2)))
        for b in range(self.num_blocks):
            dil = 1 << b
            pad = 2 * dil
            hp = F.pad(h, (pad, 0))
            t = F.relu(self.dws[b](hp))
            h = F.relu(h + self.pws[b](t))
        return self.head(h).transpose(1, 2)  # [B, T, out_ch]


class StudioBiGruTcn(nn.Module):
    """Video Studio Bidirectional BiGRU + Dilated MS-TCN exported directly to ONNX."""

    def __init__(self, norm_mean: np.ndarray, norm_std: np.ndarray, in_ch: int = NUM_CHANNELS, out_ch: int = NUM_OUTPUTS, hidden: int = 48):
        super().__init__()
        self.register_buffer("norm_mean", torch.tensor(norm_mean, dtype=torch.float32))
        self.register_buffer("norm_std", torch.tensor(np.maximum(norm_std, 1e-4), dtype=torch.float32))
        self.stem = nn.Linear(in_ch, hidden)
        self.bigru = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)
        self.conv4 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4)
        self.head = nn.Linear(hidden, out_ch)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [B, T, 20] raw FeatureFrame channels
        x = torch.clamp((features - self.norm_mean) / self.norm_std, -8.0, 8.0)
        h = F.relu(self.stem(x))
        gru_out, _ = self.bigru(h)
        c = (h + gru_out).transpose(1, 2)
        c = F.relu(c + self.conv1(c))
        c = F.relu(c + self.conv2(c))
        c = F.relu(c + self.conv4(c))
        return self.head(c.transpose(1, 2))  # [B, T, 19]


def export_jvx8(model: LiveCausalMsTcn, norm_mean: np.ndarray, norm_std: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"JVX8")
        f.write(struct.pack("<HHHHH", 2, model.in_ch, model.out_ch, model.num_blocks, model.hidden))
        f.write(CHANNEL_SCHEMA_SHA256_PREFIX)
        f.write(norm_mean.astype("<f4").tobytes())
        f.write(np.maximum(norm_std, 1e-4).astype("<f4").tobytes())
        f.write(model.stem.weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        f.write(model.stem.bias.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        for b in range(model.num_blocks):
            f.write(model.dws[b].weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        for b in range(model.num_blocks):
            f.write(model.dws[b].bias.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        for b in range(model.num_blocks):
            f.write(model.pws[b].weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        for b in range(model.num_blocks):
            f.write(model.pws[b].bias.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        f.write(model.head.weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        f.write(model.head.bias.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())


def evaluate_vol_acc(model: nn.Module, records: list[dict], norm_mean: np.ndarray, norm_std: np.ndarray, is_live: bool, thresh: float = 0.50) -> tuple[float, int, int]:
    """Compute 64-video Volume Accuracy (VolAcc %) matching Kotlin decoder peak logic."""
    model.eval()
    total_gt = 0
    total_det = 0
    with torch.no_grad():
        for r in records:
            x_raw = r["feats"]
            total_gt += r["gt_jumps"]
            if is_live:
                x_in = np.clip((x_raw - norm_mean) / np.maximum(norm_std, 1e-4), -8.0, 8.0)
            else:
                x_in = x_raw
            logits = model(torch.tensor(x_in, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -16.0, 16.0)))
            if r["is_ijrc"] == 1:
                score = np.maximum(probs[:, 1], probs[:, 2]) * (0.30 + 0.70 * probs[:, 3])
                dist = 3
            else:
                score = probs[:, 0] * (0.35 + 0.65 * probs[:, 3])
                dist = 5
            peaks, _ = find_peaks(score, height=thresh, distance=dist)
            total_det += len(peaks)
    vol_acc = max(0.0, 100.0 * (1.0 - abs(total_det - total_gt) / max(total_gt, 1)))
    return vol_acc, total_det, total_gt


def train_models(
    records: list[dict],
    epochs: int,
    out_dir: Path,
    golden_path: Path,
    ckpt_dir: Path | None = None,
    seed: int = 42,
    lr_scale: float = 1.0,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    all_feats = np.concatenate([r["feats"] for r in records], axis=0)
    norm_mean = all_feats.mean(axis=0).astype(np.float32)
    norm_std = np.maximum(all_feats.std(axis=0), 1e-3).astype(np.float32)

    dataset = []
    for r in records:
        x_raw = r["feats"]
        x_norm = np.clip((x_raw - norm_mean) / norm_std, -8.0, 8.0)
        y = build_count_calibrated_targets(r)
        dataset.append((
            torch.tensor(x_raw, dtype=torch.float32),
            torch.tensor(x_norm, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        ))

    pos_w = torch.ones(NUM_OUTPUTS)
    pos_w[0] = 3.0  # Jump peak positive weight
    pos_w[1] = 2.5  # Left step
    pos_w[2] = 2.5  # Right step

    # Build batched fixed-length [N, T=192, C] windows for fast CPU vectorization
    win_len = 192
    stride = 128
    win_raw, win_norm, win_y = [], [], []
    for x_raw, x_n, y in dataset:
        t_len = x_raw.shape[0]
        for s in range(0, max(1, t_len - win_len + 1), stride):
            e = min(t_len, s + win_len)
            pad = win_len - (e - s)
            if pad > 0:
                xr = F.pad(x_raw[s:e], (0, 0, 0, pad))
                xn = F.pad(x_n[s:e], (0, 0, 0, pad))
                yt = F.pad(y[s:e], (0, 0, 0, pad))
            else:
                xr, xn, yt = x_raw[s:e], x_n[s:e], y[s:e]
            win_raw.append(xr)
            win_norm.append(xn)
            win_y.append(yt)

    X_raw_all = torch.stack(win_raw, dim=0)
    X_norm_all = torch.stack(win_norm, dim=0)
    Y_all = torch.stack(win_y, dim=0)
    n_win = X_raw_all.shape[0]
    batch_size = 16
    print(f"Prepared {n_win} windows (len={win_len}, batch={batch_size}, seed={seed}, lr_scale={lr_scale:.3f})", flush=True)

    # 1. Live Causal MS-TCN (`JVX8`) — with optional checkpoint resume
    live_model = LiveCausalMsTcn(NUM_CHANNELS, NUM_OUTPUTS, hidden=32, num_blocks=5)
    live_ckpt = (ckpt_dir / "live_jvx8.pt") if ckpt_dir else None
    if live_ckpt and live_ckpt.exists():
        live_model.load_state_dict(torch.load(live_ckpt, map_location="cpu", weights_only=True))
        print(f"[Live JVX8] Resumed checkpoint from {live_ckpt}", flush=True)

    opt_live = torch.optim.AdamW(live_model.parameters(), lr=4e-3 * lr_scale, weight_decay=3e-4)
    sched_live = torch.optim.lr_scheduler.CosineAnnealingLR(opt_live, T_max=max(epochs, 1))

    live_model.train()
    last_live_loss = 0.0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_win)
        tot_loss = 0.0
        steps = 0
        for i in range(0, n_win, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_norm_all[idx] + torch.randn_like(X_norm_all[idx]) * 0.025
            opt_live.zero_grad()
            logits = live_model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, Y_all[idx], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(live_model.parameters(), 1.5)
            opt_live.step()
            tot_loss += float(loss.item())
            steps += 1
        sched_live.step()
        last_live_loss = tot_loss / max(steps, 1)
        if ep == 1 or ep == epochs or ep % 10 == 0:
            print(f"[Live JVX8] Epoch {ep}/{epochs} loss={last_live_loss:.4f}", flush=True)

    # 2. Studio Bidirectional BiGRU + MS-TCN (`ONNX`) — with optional checkpoint resume
    studio_model = StudioBiGruTcn(norm_mean, norm_std, NUM_CHANNELS, NUM_OUTPUTS, hidden=48)
    studio_ckpt = (ckpt_dir / "studio_onnx.pt") if ckpt_dir else None
    if studio_ckpt and studio_ckpt.exists():
        studio_model.load_state_dict(torch.load(studio_ckpt, map_location="cpu", weights_only=True))
        print(f"[Studio ONNX] Resumed checkpoint from {studio_ckpt}", flush=True)

    opt_studio = torch.optim.AdamW(studio_model.parameters(), lr=3e-3 * lr_scale, weight_decay=3e-4)
    sched_studio = torch.optim.lr_scheduler.CosineAnnealingLR(opt_studio, T_max=max(epochs, 1))

    studio_model.train()
    last_studio_loss = 0.0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_win)
        tot_loss = 0.0
        steps = 0
        for i in range(0, n_win, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_raw_all[idx] + torch.randn_like(X_raw_all[idx]) * 0.015
            opt_studio.zero_grad()
            logits = studio_model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, Y_all[idx], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(studio_model.parameters(), 1.5)
            opt_studio.step()
            tot_loss += float(loss.item())
            steps += 1
        sched_studio.step()
        last_studio_loss = tot_loss / max(steps, 1)
        if ep == 1 or ep == epochs or ep % 10 == 0:
            print(f"[Studio ONNX] Epoch {ep}/{epochs} loss={last_studio_loss:.4f}", flush=True)

    # Save continuous fine-tuning checkpoints
    if ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(live_model.state_dict(), ckpt_dir / "live_jvx8.pt")
        torch.save(studio_model.state_dict(), ckpt_dir / "studio_onnx.pt")

    # Evaluate 64-video VolAcc ("nilai")
    live_acc, live_det, total_gt = evaluate_vol_acc(live_model, records, norm_mean, norm_std, is_live=True, thresh=0.48)
    studio_acc, studio_det, _ = evaluate_vol_acc(studio_model, records, norm_mean, norm_std, is_live=False, thresh=0.54)
    combined_score = 0.5 * (live_acc + studio_acc) - 10.0 * (last_live_loss + last_studio_loss)
    print(
        f"EVAL SCORE: LiveVolAcc={live_acc:.2f}% ({live_det}/{total_gt}, loss={last_live_loss:.4f}) | "
        f"StudioVolAcc={studio_acc:.2f}% ({studio_det}/{total_gt}, loss={last_studio_loss:.4f}) | "
        f"Combined={combined_score:.3f}",
        flush=True,
    )

    # 3. Export `live_causal_v18.jvxmodel`
    live_model.eval()
    studio_model.eval()
    jvx8_path = out_dir / "live_causal_v18.jvxmodel"
    export_jvx8(live_model, norm_mean, norm_std, jvx8_path)
    print(f"Exported {jvx8_path} ({jvx8_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # 4. Export `studio_temporal_v18.onnx`
    onnx_path = out_dir / "studio_temporal_v18.onnx"
    dummy = torch.randn(1, 64, NUM_CHANNELS, dtype=torch.float32)
    torch.onnx.export(
        studio_model,
        dummy,
        str(onnx_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {1: "seq_len"}, "logits": {1: "seq_len"}},
        opset_version=14,
    )
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # 5. Export `golden_vectors_v18.json` & verify ONNX Runtime parity in Python
    import onnxruntime as ort

    sample_raw = dataset[0][0][:48].unsqueeze(0)
    sample_norm = dataset[0][1][:48].unsqueeze(0)
    with torch.no_grad():
        live_logits = live_model(sample_norm).squeeze(0).numpy()
        studio_logits = studio_model(sample_raw).squeeze(0).numpy()

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = ort_sess.run(["logits"], {"features": sample_raw.numpy()})[0][0]
    max_diff = float(np.max(np.abs(ort_out - studio_logits)))
    print(f"Python PyTorch vs ONNX Runtime max abs diff: {max_diff:.2e}", flush=True)
    assert max_diff <= 1e-4, f"ONNX parity failed: {max_diff}"

    golden = {
        "schema_sha256_prefix": CHANNEL_SCHEMA_SHA256_PREFIX.hex(),
        "in_channels": NUM_CHANNELS,
        "out_heads": NUM_OUTPUTS,
        "raw_features": sample_raw.squeeze(0).numpy().tolist(),
        "live_jvx8_probs": (1.0 / (1.0 + np.exp(-np.clip(live_logits, -16, 16)))).tolist(),
        "studio_onnx_probs": (1.0 / (1.0 + np.exp(-np.clip(ort_out, -16, 16)))).tolist(),
    }
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.write_text(json.dumps(golden), encoding="utf-8")

    # Write machine-readable metrics summary for continuous best-model selector
    if ckpt_dir:
        metrics = {
            "live_vol_acc": round(live_acc, 4),
            "live_det": live_det,
            "studio_vol_acc": round(studio_acc, 4),
            "studio_det": studio_det,
            "total_gt": total_gt,
            "live_loss": round(last_live_loss, 5),
            "studio_loss": round(last_studio_loss, 5),
            "combined_score": round(combined_score, 4),
        }
        (ckpt_dir / "last_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/Fine-Tune AI Engine v18 Live JVX8 & Studio ONNX models")
    parser.add_argument("--features-bin", default="training/dataset/features_v18.jvxbin")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out-models-dir", default="app/src/main/assets/models")
    parser.add_argument("--golden-out", default="app/src/test/resources/golden_vectors_v18.json")
    parser.add_argument("--ckpt-dir", default="", help="Optional directory to resume/save continuous checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    args = parser.parse_args()

    records = load_features_v18(Path(args.features_bin))
    print(f"Loaded {len(records)} videos from {args.features_bin}", flush=True)
    ckpt = Path(args.ckpt_dir) if args.ckpt_dir else None
    train_models(records, args.epochs, Path(args.out_models_dir), Path(args.golden_out), ckpt, args.seed, args.lr_scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())

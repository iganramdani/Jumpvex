#!/usr/bin/env python3
"""V20 trainer using the JVF8 20-channel cache and 19-output event contract."""
import argparse
import copy
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extract_poses import CHANNEL_SCHEMA_SHA256_PREFIX, NUM_CHANNELS
from ai08_calibration import build_grouped_kfold_splits, load_negative_intervals_map, load_verified_groups_map
from eval_holdout import split_session_ranges
from train_v18 import (NUM_OUTPUTS, StudioBiGruTcn, apply_biomechanical_augment,
                       apply_reviewed_zero_jump_overrides, build_count_calibrated_targets, load_features_v18)


def validate_training_sources(records, groups, dataset_dir):
    """Require verified training sources and source-disjoint five-fold partitions."""
    holdout_path = Path(dataset_dir) / 'manifest_holdout20.tsv'
    reserved = {line.split('\t')[1] for line in holdout_path.read_text().splitlines() if line.strip()}
    names = [str(rec['name']) for rec in records]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate training feature record')
    for name in names:
        base = name.removesuffix('#mlkit')
        if base in reserved:
            raise ValueError(f'hold-out source in training features: {name}')
        if base not in groups:
            raise ValueError(f'Missing verified training source: {name}')
    folds = build_grouped_kfold_splits(records, groups, n_splits=5)
    if any(not train or not val for train, val in folds):
        raise ValueError('Empty grouped training fold')
    return folds


def balanced_window_indices(positive, count=None, seed=42, neg_ratio=0.5):
    """Draw positive and negative windows at the requested neg_ratio, with replacement only as needed."""
    labels = np.asarray(positive, dtype=bool)
    if labels.ndim != 1:
        raise ValueError('positive must be one-dimensional')
    if len(labels) == 0:
        return np.empty(0, dtype=np.int64)
    n = len(labels) if count is None else max(0, int(count))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
    if not len(pos) or not len(neg):
        return rng.choice(np.arange(len(labels)), size=n, replace=n > len(labels))
    r = min(max(float(neg_ratio), 0.0), 1.0)
    n_neg = int(round(n * r))
    n_pos = n - n_neg
    draw = np.concatenate([rng.choice(pos, n_pos, replace=n_pos > len(pos)),
                           rng.choice(neg, n_neg, replace=n_neg > len(neg))])
    rng.shuffle(draw)
    return draw


class LiveCausalJvx9(nn.Module):
    """Causal multiscale depthwise TCN; kernel branches use past frames only."""
    def __init__(self, in_ch=NUM_CHANNELS, out_ch=NUM_OUTPUTS, hidden=32, num_blocks=5):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.hidden, self.num_blocks = hidden, num_blocks
        self.stem = nn.Conv1d(in_ch, hidden, 1)
        self.dws3 = nn.ModuleList(nn.Conv1d(hidden, hidden, 3, dilation=2 ** i, groups=hidden) for i in range(num_blocks))
        self.dws5 = nn.ModuleList(nn.Conv1d(hidden, hidden, 5, dilation=2 ** i, groups=hidden) for i in range(num_blocks))
        self.pws = nn.ModuleList(nn.Conv1d(hidden, hidden, 1) for _ in range(num_blocks))
        self.head = nn.Conv1d(hidden, out_ch, 1)

    def forward(self, features):
        h = F.relu(self.stem(torch.nan_to_num(features, nan=0.0, posinf=8.0, neginf=-8.0).transpose(1, 2)))
        for i in range(self.num_blocks):
            d = 2 ** i
            branches = F.relu(self.dws3[i](F.pad(h, (2 * d, 0)))) + F.relu(self.dws5[i](F.pad(h, (4 * d, 0))))
            h = F.relu(h + self.pws[i](branches * 0.5))
        return self.head(h).transpose(1, 2)


class EvidentialExpert(nn.Module):
    """Single-modality Evidential head producing Dirichlet belief & epistemic uncertainty (stateless, ONNX-safe)."""
    def __init__(self, in_ch: int, hidden: int = 24, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv1d(hidden, num_classes, 1),
        )
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor):
        evidence = F.softplus(self.net(x)).clamp(max=20.0)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=1, keepdim=True)
        return evidence / strength, float(self.num_classes) / strength, alpha


class DempsterShaferFusion(nn.Module):
    """Symmetric N-way Yager's Rule: routes all multi-sensor conflict mass directly to uncertainty (zero 1/(1-K))."""
    def forward(self, beliefs: list, uncertainties: list):
        plaus_prod = beliefs[0] + uncertainties[0]
        u_prod = uncertainties[0]
        for i in range(1, len(beliefs)):
            plaus_prod = plaus_prod * (beliefs[i] + uncertainties[i])
            u_prod = u_prod * uncertainties[i]
        b_joint = (plaus_prod - u_prod).clamp(min=0.0)
        u_fused = (1.0 - b_joint.sum(dim=1, keepdim=True)).clamp(0.0, 1.0)
        return b_joint, u_fused


def evidential_mse_loss(alphas: list, target_cls: torch.Tensor, mask=None, kl_weight: float = 0.1) -> torch.Tensor:
    """Numerically stable Evidential Dirichlet MSE + variance + KL regularization over 3 classes [Idle, Skipping, Shuffle]."""
    if not alphas or target_cls.numel() == 0:
        return target_cls.float().sum() * 0.0
    y = F.one_hot(target_cls.clamp(0, 2), num_classes=3).permute(0, 2, 1).float()  # [B, 3, T]
    valid = torch.ones_like(target_cls, dtype=torch.float32)
    if mask is not None:
        valid = (torch.isfinite(mask.squeeze(-1)) & (mask.squeeze(-1) > 0)).float()
    denom = valid.sum().clamp(min=1.0)
    k = 3.0
    lgamma_k = torch.lgamma(torch.tensor(k, device=target_cls.device, dtype=torch.float32))
    total = 0.0
    for alpha in alphas:
        s = alpha.sum(dim=1, keepdim=True).clamp(min=k)
        p = alpha / s
        err = (y - p).pow(2)
        var = p * (1.0 - p) / (s + 1.0)
        per_frame = (err + var).sum(dim=1)
        if kl_weight > 0.0:
            # Sensoy et al. KL(Dir(alpha_tilde) || Dir(1)) shrinks misleading evidence toward 0.
            alpha_tilde = (y + (1.0 - y) * alpha).clamp(min=1.0)
            s_tilde = alpha_tilde.sum(dim=1, keepdim=True)
            kl = (
                torch.lgamma(s_tilde) - lgamma_k
                - torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
                + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(s_tilde))).sum(dim=1, keepdim=True)
            ).squeeze(1).clamp(min=0.0)
            per_frame = per_frame + kl_weight * kl
        total = total + (per_frame * valid).sum() / denom
    return total / len(alphas)


class StudioMultiScaleGru(nn.Module):
    """ONNX-exportable BiGRU + Multi-Scale TCN + SE + 4-Expert Evidential Dempster-Shafer Gate."""
    def __init__(self, in_ch=NUM_CHANNELS, out_ch=NUM_OUTPUTS, hidden=48):
        super().__init__()
        self.register_buffer('norm_mean', torch.zeros(in_ch))
        self.register_buffer('norm_std', torch.ones(in_ch))
        self.stem = nn.Linear(in_ch + 6, hidden)
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.convs = nn.ModuleList(nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d) for d in (1, 2, 4))
        se_mid = max(8, hidden // 4)
        self.se = nn.Sequential(
            nn.Conv1d(hidden, se_mid, 1),
            nn.ReLU(),
            nn.Conv1d(se_mid, hidden, 1),
            nn.Sigmoid(),
        )
        self.head = nn.Linear(hidden, out_ch)
        # 4 Evidential Experts: Lower(14), Upper/Wrist(8), Audio(2), OpticalRope(2)
        self.expert_lower = EvidentialExpert(14, hidden=24, num_classes=3)
        self.expert_upper = EvidentialExpert(8, hidden=16, num_classes=3)
        self.expert_audio = EvidentialExpert(2, hidden=12, num_classes=3)
        self.expert_rope = EvidentialExpert(2, hidden=12, num_classes=3)
        self.ds_fusion = DempsterShaferFusion()

    @staticmethod
    def _kinematic_coupling(normed: torch.Tensor) -> torch.Tensor:
        """Compute 6 ONNX-safe skipping-vs-shuffle coupling features from normalized 20-ch pose."""
        diff = F.pad(normed[:, 1:, :] - normed[:, :-1, :], (0, 0, 1, 0))
        d_hip = diff[..., 0]
        d_ank_min = torch.minimum(diff[..., 2], diff[..., 3])
        d_knee_l, d_knee_r = diff[..., 5], diff[..., 6]
        d_foot_l, d_foot_r = diff[..., 8], diff[..., 9]
        d_w_span, d_w_cross = diff[..., 10], diff[..., 11]
        d_yaw = diff[..., 13]
        return torch.stack([
            (d_knee_l * d_knee_r).clamp(-8.0, 8.0),                     # 0: knee anti-coupling (Running Man)
            (d_knee_l - d_knee_r).abs().clamp(0.0, 8.0),                # 1: alternating knee drive
            d_yaw.abs().clamp(0.0, 8.0),                                # 2: torso yaw twist (Charleston/T-Step)
            (d_foot_l.abs() + d_foot_r.abs()).clamp(0.0, 8.0),          # 3: heel-flick / toe-tap flip
            (d_w_span * d_w_span + d_w_cross * d_w_cross).clamp(0.0, 8.0),  # 4: cyclic wrist motion energy
            (d_hip * d_ank_min).clamp(-8.0, 8.0),                       # 5: hip-ankle vertical co-bounce
        ], dim=-1)

    def forward_with_evidence(self, features: torch.Tensor):
        clean = torch.nan_to_num(features, nan=0.0, posinf=8.0, neginf=-8.0)
        normed = ((clean - self.norm_mean) / self.norm_std.clamp(min=1e-4)).clamp(-8.0, 8.0)
        coup = self._kinematic_coupling(normed)
        enriched = torch.cat([normed, coup], dim=-1)
        x = F.relu(self.stem(enriched))
        g, _ = self.gru(x)
        h = x + g
        c = h.transpose(1, 2)
        c_ms = sum(F.relu(conv(c)) for conv in self.convs) / len(self.convs)
        se_scale = self.se(c_ms.mean(dim=2, keepdim=True))
        logits = self.head(h + (c_ms * se_scale).transpose(1, 2))

        # 4-Expert Evidential Dempster-Shafer Gate
        f_lower = torch.cat([normed[..., 0:10], coup[..., 0:2], coup[..., 3:4], coup[..., 5:6]], dim=-1).transpose(1, 2)
        f_upper = torch.cat([normed[..., 10:16], coup[..., 2:3], coup[..., 4:5]], dim=-1).transpose(1, 2)
        f_audio = normed[..., 16:18].transpose(1, 2)
        f_rope = normed[..., 18:20].transpose(1, 2)
        b1, u1, a1 = self.expert_lower(f_lower)
        b2, u2, a2 = self.expert_upper(f_upper)
        b3, u3, a3 = self.expert_audio(f_audio)
        b4, u4, a4 = self.expert_rope(f_rope)
        fused_b, fused_u = self.ds_fusion([b1, b2, b3, b4], [u1, u2, u3, u4])
        # Gate jump-peak logits [0:3]: neutral (~0.0) under uncertainty, sharp penalty on confident shuffle
        shuffle_mass = fused_b[:, 2, :]
        skip_mass = fused_b[:, 1, :]
        certainty = (1.0 - fused_u[:, 0, :]).clamp(0.0, 1.0)
        net_skip_ratio = ((skip_mass + 0.25 * fused_u[:, 0, :]) / (skip_mass + shuffle_mass + 0.25 * fused_u[:, 0, :] + 1e-4)).clamp(1e-4, 1.0)
        shuffle_penalty = (1.0 - (shuffle_mass * certainty)).clamp(1e-4, 1.0)
        gate_bias = (1.5 * torch.log(net_skip_ratio * shuffle_penalty)).clamp(-12.0, 0.0).unsqueeze(-1)
        gated_logits = torch.cat([logits[..., :3] + gate_bias, logits[..., 3:]], dim=-1)
        return gated_logits, [a1, a2, a3, a4]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_evidence(features)
        return logits


def event_peak_focal_loss(logits, targets, gamma=1.5, mask=None, pos_weight=3.0):
    """Stable soft-target focal BCE matching v18: pos_w on jump-peak channels 0..2, unit weight elsewhere."""
    if logits.shape != targets.shape:
        raise ValueError('logits and targets must have equal shapes')
    if logits.numel() == 0:
        return logits.sum() * 0.0
    valid = torch.isfinite(logits) & torch.isfinite(targets)
    if mask is not None:
        valid = valid & torch.isfinite(mask) & (mask > 0)
    safe_logits = torch.where(valid, logits, torch.zeros_like(logits)).clamp(-30, 30)
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets)).clamp(0, 1)
    ch = logits.shape[-1]
    pos_w = torch.ones(ch, device=logits.device, dtype=logits.dtype)
    pw = float(max(1.0, pos_weight))
    if ch >= 3:
        pos_w[0] = pw
        pos_w[1] = max(1.0, pw * 0.8333)
        pos_w[2] = max(1.0, pw * 0.8333)
    else:
        pos_w.fill_(pw)
    bce = F.binary_cross_entropy_with_logits(safe_logits, safe_targets, pos_weight=pos_w, reduction='none')
    probs = torch.sigmoid(safe_logits)
    pt = safe_targets * probs + (1.0 - safe_targets) * (1.0 - probs)
    loss = (1.0 - pt).clamp(min=1e-4).pow(max(0.0, float(gamma))) * bce
    return (loss * valid.to(loss.dtype)).sum() / valid.sum().clamp(min=1)


def export_jvx9(model, norm_mean, norm_std, out_path):
    """Write little-endian JVX9 header, schema, normalization and ordered weights."""
    mean = np.asarray(norm_mean, dtype='<f4')
    std = np.maximum(np.asarray(norm_std, dtype='<f4'), 1e-4)
    if mean.shape != (NUM_CHANNELS,) or std.shape != (NUM_CHANNELS,):
        raise ValueError('normalization must have 20 channels')
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('wb') as f:
        f.write(b'JVX9')
        f.write(struct.pack('<HHHHH', 1, model.in_ch, model.out_ch, model.num_blocks, model.hidden))
        f.write(CHANNEL_SCHEMA_SHA256_PREFIX)
        f.write(mean.tobytes()); f.write(std.tobytes())
        for layer in [model.stem, *model.dws3, *model.dws5, *model.pws, model.head]:
            f.write(layer.weight.detach().cpu().numpy().astype('<f4').tobytes())
            f.write(layer.bias.detach().cpu().numpy().astype('<f4').tobytes())


def count_calibration_loss(logits, targets, mask=None):
    """Soft Dice loss on jump-event channels (0..2) over valid unpadded frames (matching v18)."""
    if logits.numel() == 0:
        return logits.sum() * 0.0
    ev_logits = logits[..., :3]
    ev_targets = targets[..., :3]
    valid = torch.isfinite(ev_logits) & torch.isfinite(ev_targets)
    if mask is not None:
        valid = valid & torch.isfinite(mask) & (mask > 0)
    probs = torch.sigmoid(torch.where(valid, ev_logits, torch.zeros_like(ev_logits)).clamp(-30, 30))
    safe_targets = torch.where(valid, ev_targets, torch.zeros_like(ev_targets)).clamp(0, 1)
    v = valid.to(probs.dtype)
    inter = (probs * safe_targets * v).sum(dim=1)
    denom = (probs * v).sum(dim=1) + (safe_targets * v).sum(dim=1) + 1e-4
    return (1.0 - (2.0 * inter + 1e-4) / denom).mean()


def make_windows(records, length=192, stride=96, neg_intervals=None, return_hard_neg=False):
    xs, ys, ms, positive, hard_neg = [], [], [], [], []
    for rec in records:
        feats = np.nan_to_num(np.asarray(rec['feats'], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
        if feats.ndim != 2 or feats.shape[1] != NUM_CHANNELS or len(feats) == 0:
            continue
        is_zero_gt = int(rec.get('gt_jumps', 0)) == 0
        forbidden = np.zeros(len(feats), dtype=bool)
        if neg_intervals:
            base_name = str(rec.get('name', '')).removesuffix('#mlkit')
            spans = neg_intervals.get(base_name)
            if spans and 'ts' in rec and len(rec['ts']) == len(feats):
                ts_ms = np.asarray(rec['ts'], dtype=np.float64)
                for start_ms, end_ms in spans:
                    in_span = (ts_ms >= float(start_ms)) & (ts_ms < float(end_ms))
                    forbidden |= in_span
        targets = np.nan_to_num(build_count_calibrated_targets({**rec, 'feats': feats, 'forbidden_centers': forbidden}), nan=0.0)
        targets[forbidden, :4] = 0.0
        for start in range(0, len(feats), stride):
            end = min(start + length, len(feats))
            x = np.zeros((length, NUM_CHANNELS), np.float32)
            y = np.zeros((length, NUM_OUTPUTS), np.float32)
            m = np.zeros((length, 1), np.float32)
            x[:end-start], y[:end-start] = feats[start:end], targets[start:end]
            m[:end-start, 0] = 1.0
            is_pos = bool((y[:, :3] > 0.5).any())
            has_forb = bool(forbidden[start:end].any())
            xs.append(x); ys.append(y); ms.append(m)
            positive.append(is_pos)
            hard_neg.append(bool((is_zero_gt or has_forb) and not is_pos))
    if not xs:
        base = (torch.empty(0, length, NUM_CHANNELS), torch.empty(0, length, NUM_OUTPUTS),
                torch.empty(0, length, 1), np.empty(0, bool))
        return (*base, np.empty(0, bool)) if return_hard_neg else base
    base = (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)),
            torch.from_numpy(np.stack(ms)), np.asarray(positive))
    return (*base, np.asarray(hard_neg)) if return_hard_neg else base


def epoch_window_indices(positive, hard_neg, seed=42, hard_neg_mult=2.0):
    """Keep 100% of positive & normal windows every epoch, plus oversampled dedicated hard negatives."""
    n = len(positive)
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n, dtype=np.int64)
    hn_idx = np.flatnonzero(hard_neg)
    extra = int(round(len(hn_idx) * max(0.0, float(hard_neg_mult) - 1.0)))
    if len(hn_idx) and extra > 0:
        extra_draw = rng.choice(hn_idx, size=extra, replace=extra > len(hn_idx))
        draw = np.concatenate([all_idx, extra_draw])
    else:
        draw = all_idx.copy()
    rng.shuffle(draw)
    return draw


def train(records, epochs=1, batch_size=32, seed=42, device='cpu', val_records=None,
          count_loss_weight=0.15, neg_intervals=None, studio_only=False, live_only=False,
          lr=3e-3, pos_weight=3.0, focal_gamma=1.5, neg_ratio=0.25,
          studio_arch='v20', use_ema=True, hard_neg_mult=3.5):
    if studio_only and live_only:
        raise ValueError('Cannot set both studio_only and live_only')
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_raw, y, m, positive, hard_neg = make_windows(
        apply_reviewed_zero_jump_overrides(records), neg_intervals=neg_intervals, return_hard_neg=True
    )
    if len(x_raw) == 0:
        raise ValueError('no nonempty training windows')
    valid_frames = x_raw[m.squeeze(-1) > 0]
    mean = valid_frames.mean(0)
    std = valid_frames.std(0).clamp(min=1e-4)
    mean_d, std_d = mean.to(device), std.to(device)
    live = None if studio_only else LiveCausalJvx9().to(device)
    if live_only:
        studio = None
    elif studio_arch == 'v18':
        studio = StudioBiGruTcn(mean.numpy(), std.numpy()).to(device)
    else:
        studio = StudioMultiScaleGru().to(device)
        studio.norm_mean.copy_(mean_d)
        studio.norm_std.copy_(std_d)
    params = (list(live.parameters()) if live is not None else []) + (list(studio.parameters()) if studio is not None else [])
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(lr) * 0.03)

    vx_raw, vy, vm = (None, None, None)
    if val_records:
        vx_raw, vy, vm, _ = make_windows(apply_reviewed_zero_jump_overrides(val_records), neg_intervals=neg_intervals)
        if len(vx_raw) == 0:
            vx_raw = None

    best_val = float('inf')
    best_live = best_studio = None
    ema_studio = None
    ema_start = max(1, epochs // 2)

    for epoch in range(epochs):
        if studio is not None:
            studio.train()
        if live is not None:
            live.train()
        train_losses = []
        ep_idx = epoch_window_indices(positive, hard_neg, seed=seed + epoch, hard_neg_mult=hard_neg_mult)
        for ids in np.array_split(ep_idx, max(1, (len(ep_idx) + batch_size - 1) // batch_size)):
            if not len(ids):
                continue
            xb_raw, yb, mb = x_raw[ids].to(device), y[ids].to(device), m[ids].to(device)
            hn_b = torch.from_numpy(hard_neg[ids]).to(device)
            xb_aug, yb_aug, _, mb_aug = apply_biomechanical_augment(
                xb_raw, yb, is_live=False, p_mlkit_mask=0.50, fw=mb
            )
            # Modality dropout (20% audio, 20% optical) so Evidential DS fusion stays resilient when muted/dark
            if xb_aug.shape[-1] >= 20:
                audio_drop = torch.rand(xb_aug.shape[0], 1, 1, device=device) < 0.20
                opt_drop = torch.rand(xb_aug.shape[0], 1, 1, device=device) < 0.20
                xb_aug = xb_aug.clone()
                xb_aug[..., 16:18] = xb_aug[..., 16:18].masked_fill(audio_drop, 0.0)
                xb_aug[..., 18:20] = xb_aug[..., 18:20].masked_fill(opt_drop, 0.0)
            loss = torch.tensor(0.0, device=device)
            if studio is not None:
                if hasattr(studio, 'forward_with_evidence'):
                    studio_out, alphas = studio.forward_with_evidence(xb_aug)
                    is_skip = (yb_aug[..., 3] > 0.5) | (yb_aug[..., :3] > 0.5).any(dim=-1)
                    with torch.no_grad():
                        clean_aug = torch.nan_to_num(xb_aug, nan=0.0, posinf=8.0, neginf=-8.0)
                        normed_aug = ((clean_aug - studio.norm_mean) / studio.norm_std.clamp(min=1e-4)).clamp(-8.0, 8.0)
                        coup_aug = studio._kinematic_coupling(normed_aug)
                        is_active_hn = hn_b.unsqueeze(1).expand_as(is_skip) & ((coup_aug[..., 1] + coup_aug[..., 3]) > 0.15)
                    target_cls = torch.where(is_skip, torch.ones_like(is_skip, dtype=torch.long),
                                             torch.where(is_active_hn,
                                                         torch.full_like(is_skip, 2, dtype=torch.long),
                                                         torch.zeros_like(is_skip, dtype=torch.long)))
                    edl_loss = 0.60 * evidential_mse_loss(alphas, target_cls, mask=mb_aug)
                else:
                    studio_out = studio(xb_aug)
                    edl_loss = 0.0
                loss = (loss
                        + event_peak_focal_loss(studio_out, yb_aug, gamma=focal_gamma, mask=mb_aug, pos_weight=pos_weight)
                        + count_loss_weight * count_calibration_loss(studio_out, yb_aug, mask=mb_aug)
                        + edl_loss)
            if live is not None:
                live_out = live(((xb_aug - mean_d) / std_d).clamp(-8.0, 8.0))
                loss = (loss
                        + event_peak_focal_loss(live_out, yb_aug, gamma=focal_gamma, mask=mb_aug, pos_weight=pos_weight)
                        + count_loss_weight * count_calibration_loss(live_out, yb_aug, mask=mb_aug))
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()
        if studio is not None and use_ema and (epoch + 1) >= ema_start:
            with torch.no_grad():
                if ema_studio is None:
                    ema_studio = {k: v.detach().clone() for k, v in studio.state_dict().items()}
                else:
                    for k, v in studio.state_dict().items():
                        if v.is_floating_point():
                            ema_studio[k].mul_(0.95).add_(v.detach(), alpha=0.05)
                        else:
                            ema_studio[k].copy_(v.detach())
        train_mean = sum(train_losses) / max(1, len(train_losses))

        if vx_raw is not None:
            if live is not None:
                live.eval()
            if studio is not None:
                studio.eval()
            val_losses = []
            val_max_p, val_pred_pos, val_gt_pos = 0.0, 0.0, 0.0
            with torch.no_grad():
                for start in range(0, len(vx_raw), batch_size):
                    vxb = vx_raw[start:start + batch_size].to(device)
                    vyb = vy[start:start + batch_size].to(device)
                    vmb = vm[start:start + batch_size].to(device)
                    vl = torch.tensor(0.0, device=device)
                    eval_out = None
                    if studio is not None:
                        studio_val = studio(vxb)
                        eval_out = studio_val
                        vl = vl + event_peak_focal_loss(studio_val, vyb, mask=vmb)
                    if live is not None:
                        vxb_live = ((vxb - mean_d) / std_d).clamp(-8.0, 8.0)
                        live_val = live(vxb_live)
                        if eval_out is None:
                            eval_out = live_val
                        vl = vl + event_peak_focal_loss(live_val, vyb, mask=vmb)
                    if torch.isfinite(vl):
                        val_losses.append(float(vl.item()))
                    valid_m = vmb.squeeze(-1) > 0
                    if valid_m.any() and eval_out is not None:
                        p0 = torch.sigmoid(eval_out[..., 0])[valid_m]
                        val_max_p = max(val_max_p, float(p0.max().item()))
                        val_pred_pos += float((p0 >= 0.5).sum().item())
                        val_gt_pos += float((vyb[..., 0][valid_m] >= 0.5).sum().item())
            if val_losses:
                val_mean = sum(val_losses) / len(val_losses)
                if val_mean < best_val:
                    best_val = val_mean
                    if live is not None:
                        best_live = copy.deepcopy(live.state_dict())
                    if studio is not None:
                        best_studio = copy.deepcopy(studio.state_dict())
                ratio = val_pred_pos / max(1.0, val_gt_pos)
                if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
                    print(f"[v20] epoch={epoch+1}/{epochs} train={train_mean:.4f} val={val_mean:.4f} "
                          f"val_max_p={val_max_p:.3f} val_pos_ratio={ratio:.2f}", flush=True)
                if epochs >= 20 and epoch + 1 == 20 and val_gt_pos > 0:
                    if val_max_p < 0.35 or ratio < 0.15 or ratio > 3.5:
                        raise RuntimeError(
                            f"Fail-fast abort at epoch 20: collapse detected "
                            f"(val_max_p={val_max_p:.3f}, val_pos_ratio={ratio:.2f})"
                        )
        elif epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"[v20] refit epoch={epoch+1}/{epochs} train={train_mean:.4f}", flush=True)

    if live is not None and best_live is not None:
        live.load_state_dict(best_live)
    if studio is not None:
        if best_studio is not None:
            studio.load_state_dict(best_studio)
        elif ema_studio is not None:
            studio.load_state_dict(ema_studio)
    return (
        (live.cpu().eval() if live is not None else None),
        (studio.cpu().eval() if studio is not None else None),
        mean.numpy(),
        std.numpy(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', type=Path, default=Path('training/dataset/features_v18.jvxbin'))
    p.add_argument('--out-dir', type=Path, default=Path('training/models'))
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--oof-epochs', type=int, default=0,
                   help='If > 0, train 5 source-disjoint OOF models and save oof_studio_scores_v20.npz before 100% refit')
    p.add_argument('--groups', type=Path, default=Path('training/dataset/verified_groups.csv'))
    p.add_argument('--intervals', type=Path, default=Path('training/dataset/intervals.csv'))
    p.add_argument('--dataset-dir', type=Path, default=Path('training/dataset'))
    p.add_argument('--mode', choices=['full', 'oof-fold', 'refit-final'], default='full')
    p.add_argument('--fold-index', type=int, choices=range(5))
    p.add_argument('--studio-only', action='store_true')
    p.add_argument('--live-only', action='store_true')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--num-threads', type=int)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--pos-weight', type=float, default=3.0)
    p.add_argument('--focal-gamma', type=float, default=1.5)
    p.add_argument('--count-loss-weight', type=float, default=0.15)
    p.add_argument('--neg-ratio', type=float, default=0.25)
    p.add_argument('--studio-arch', choices=['v18', 'v20'], default='v20')
    p.add_argument('--no-ema', action='store_true')
    p.add_argument('--hard-neg-mult', type=float, default=3.5)
    args = p.parse_args()
    if args.batch_size < 1 or (args.num_threads is not None and args.num_threads < 1):
        p.error('batch size and thread count must be positive')
    if (args.mode == 'oof-fold') != (args.fold_index is not None):
        p.error('supply --fold-index only and always for oof-fold')
    if args.mode == 'oof-fold' and args.oof_epochs < 1:
        p.error('oof-fold requires positive --oof-epochs')
    if args.studio_only and args.live_only:
        p.error('cannot combine --studio-only and --live-only')
    if args.studio_only and args.mode not in ('oof-fold', 'refit-final'):
        p.error('--studio-only requires oof-fold or refit-final')
    if args.live_only and args.mode != 'refit-final':
        p.error('--live-only requires refit-final')
    if args.num_threads:
        torch.set_num_threads(args.num_threads)
    records = load_features_v18(args.features)
    folds = validate_training_sources(records, load_verified_groups_map(args.groups), args.dataset_dir)
    neg_intervals = load_negative_intervals_map(args.intervals) if args.intervals.exists() else None
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hp = dict(lr=args.lr, pos_weight=args.pos_weight, focal_gamma=args.focal_gamma,
              count_loss_weight=args.count_loss_weight, neg_ratio=args.neg_ratio,
              studio_arch=args.studio_arch, use_ema=not args.no_ema, hard_neg_mult=args.hard_neg_mult)

    if args.oof_epochs > 0 and args.mode != 'refit-final':
        oof_scores = {}
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            if args.fold_index is not None and args.fold_index != fold_idx:
                continue
            print(f"[v20] OOF fold {fold_idx + 1}/{len(folds)} ({len(tr_idx)} train, {len(va_idx)} val) hp={hp}", flush=True)
            _, fold_studio, _, _ = train(
                [records[i] for i in tr_idx], epochs=args.oof_epochs, seed=42 + fold_idx,
                device=device, val_records=None, neg_intervals=neg_intervals,
                batch_size=args.batch_size, studio_only=args.studio_only, **hp
            )
            fold_studio.eval()
            with torch.no_grad():
                for i in va_idx:
                    rec = records[i]
                    name = str(rec['name'])
                    if name.endswith('#mlkit'):
                        continue
                    feats = np.nan_to_num(np.asarray(rec['feats'], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
                    logits = np.full((len(feats), NUM_OUTPUTS), -16.0, dtype=np.float32)
                    for lo, hi in split_session_ranges(rec['ts'], max_gap_ms=1000, features=None):
                        if hi - lo < 3:
                            continue
                        logits[lo:hi] = fold_studio(torch.from_numpy(feats[None, lo:hi, :]))[0].numpy().astype(np.float32)
                    oof_scores[name] = logits
        if args.mode == 'oof-fold':
            np.savez_compressed(args.out_dir / f'oof_fold_{args.fold_index}.npz', **oof_scores)
            return
        np.savez_compressed(args.out_dir / 'oof_studio_scores_v20.npz', **oof_scores)
        print(f"[v20] Saved true OOF Studio logits for {len(oof_scores)} base videos", flush=True)
    if args.mode == 'refit-final' or args.oof_epochs > 0:
        live, studio, mean, std = train(
            records, epochs=args.epochs, batch_size=args.batch_size, device=device,
            val_records=None, neg_intervals=neg_intervals,
            studio_only=args.studio_only, live_only=args.live_only, **hp
        )
    else:
        train_idx, val_idx = folds[0]
        live, studio, mean, std = train([records[i] for i in train_idx], epochs=args.epochs, batch_size=args.batch_size, device=device,
                                        val_records=[records[i] for i in val_idx], neg_intervals=neg_intervals, **hp)

    if live is not None:
        export_jvx9(live, mean, std, args.out_dir / 'live_causal_v20.jvxmodel')
    if studio is not None:
        torch.onnx.export(studio, torch.zeros(1, 64, NUM_CHANNELS), str(args.out_dir / 'studio_temporal_v20.onnx'),
                          input_names=['features'], output_names=['logits'],
                          dynamic_axes={'features': {1: 'seq_len'}, 'logits': {1: 'seq_len'}}, opset_version=17)


if __name__ == '__main__':
    main()

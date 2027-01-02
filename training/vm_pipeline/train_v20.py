#!/usr/bin/env python3
"""V20 trainer using the JVF8 20-channel cache and 19-output event contract."""
import argparse
import copy
import json
import os
import re
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extract_poses import CHANNEL_SCHEMA_SHA256_PREFIX, NUM_CHANNELS
from ai08_calibration import build_grouped_kfold_splits, load_negative_intervals_map, load_verified_groups_map
from eval_holdout import (
    aggregate_jump_scores, decode_offline_rust_ssot, decode_session_peaks,
    passes_peak_consensus_gate, standard_peak_candidates, studio_session_ranges,
)
from train_v18 import (NUM_OUTPUTS, StudioBiGruTcn, apply_biomechanical_augment,
                       apply_reviewed_zero_jump_overrides, build_count_calibrated_targets, load_features_v18)
from tslib_modules import (
    LiveTslibAuxTeacher,
    TslibStudioEnhancer,
    apply_magnitude_warp_augment,
    apply_window_warp_augment,
)


REVIEWED_IJRC_VIDEO_OVERRIDES = frozenset({
    # Confirmed IJRC speed-sprint stage clip (source-robinklaver-nl) missed during
    # initial JVF8 packing (is_ijrc=0 in binary because CSV notes lacked "IJRC" tag).
    'VID_20261130_065845_547.mp4',
    # Human visual audit (Core 185 Pure Freestyle 15-clip audit): poison / edited / OOD clips.
    'VID_20261128_045635_193.mp4',  # Double Dutch (1 jumper, 2 ropes turned by 2 people; out-of-domain)
    'VID_20261211_115858_235.mp4',  # Head-lock stabilizer editing artifact (head-to-hip locked flat)
    'VID_20261123_040328_280.mp4',  # Jump-cut montage edit (skipping -> cut -> skipping)
    'VID_20261130_030647_646.mp4',  # 0-6s warmup hops holding rope + mid-video cut edit
    'VID_20261123_040730_979.mp4',  # Mid-video cut edit
    'VID_20261122_055205_353.mp4',  # 1-23s shuffle tutorial holding rope in right hand; real jumping starts at 24s
    'VID_20261123_034736_786.mp4',  # 3 mid-video cut edits
    'VID_20261130_030849_399.mp4',  # Cut edit + PiP 2-person overlay + demo holding rope in right hand
    'VID_20261123_041635_192.mp4',  # Heavy mid-video cut edits
})


def is_ijrc_record(rec) -> bool:
    """Return True if a record is flagged is_ijrc==1 or listed in reviewed exclusion overrides."""
    if int(rec.get('is_ijrc') or 0) == 1:
        return True
    base_name = str(rec.get('name') or '').removesuffix('#mlkit')
    return (
        base_name in REVIEWED_IJRC_VIDEO_OVERRIDES
        or f'{base_name}.mp4' in REVIEWED_IJRC_VIDEO_OVERRIDES
    )


def filter_ijrc_records(records, exclude_ijrc: bool = False):
    """Optionally exclude IJRC sprint videos (is_ijrc == 1 or reviewed overrides) for Pure Freestyle training and OOF CV."""
    if not exclude_ijrc:
        return list(records), 0
    kept = [rec for rec in records if not is_ijrc_record(rec)]
    return kept, len(records) - len(kept)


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


class _Jvx10Block(nn.Module):
    """Strict causal streaming block: RMSNorm -> Causal DWConv1d(k=4) -> RG-LRU or minGRU -> Linear residual."""

    def __init__(self, hidden: int = 48, variant: str = "rg_lru", c_scale: float = 8.0):
        super().__init__()
        if variant not in ("rg_lru", "mingru"):
            raise ValueError(f"Unsupported JVX10 variant: {variant}")
        self.hidden = int(hidden)
        self.variant = str(variant)
        self.c_scale = float(c_scale)
        self.rms_gamma = nn.Parameter(torch.ones(self.hidden))
        self.conv = nn.Conv1d(self.hidden, self.hidden, kernel_size=4, groups=self.hidden)
        self.w_r = nn.Linear(self.hidden, self.hidden)
        self.w_i = nn.Linear(self.hidden, self.hidden)
        # Initialize a_param so sigmoid(a_param)^c_scale spans [0.90, 0.999] (>1.5s rhythmic memory at 30 Hz)
        init_decay = torch.linspace(0.90, 0.999, self.hidden)
        init_base = init_decay.pow(1.0 / self.c_scale).clamp(1e-4, 1.0 - 1e-4)
        init_a = torch.log(init_base / (1.0 - init_base))
        if self.variant == "rg_lru":
            self.a_param = nn.Parameter(init_a)
        else:
            self.register_buffer("a_param", torch.zeros(self.hidden))
        self.w_out = nn.Linear(self.hidden, self.hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        u = x * rms * self.rms_gamma
        c_in = F.pad(u.transpose(1, 2), (3, 0))
        c_t = F.silu(self.conv(c_in).transpose(1, 2))
        r_pre = self.w_r(c_t)
        i_pre = self.w_i(c_t)

        bsz, seq_len, dim = c_t.shape
        state = torch.zeros((bsz, dim), device=c_t.device, dtype=c_t.dtype)
        outs = []
        if self.variant == "rg_lru":
            r_gate = torch.sigmoid(r_pre)
            i_gate = torch.sigmoid(i_pre)
            neg_log_a = F.softplus(-self.a_param).view(1, 1, dim)
            a_t = torch.exp(-self.c_scale * neg_log_a * r_gate)
            b_t = torch.sqrt((1.0 - a_t.pow(2)).clamp(min=1e-6)) * (i_gate * c_t)
            for t in range(seq_len):
                state = a_t[:, t, :] * state + b_t[:, t, :]
                outs.append(state)
        else:
            z_gate = torch.sigmoid(r_pre)
            h_tilde = i_pre
            for t in range(seq_len):
                z_t = z_gate[:, t, :]
                state = (1.0 - z_t) * state + z_t * h_tilde[:, t, :]
                outs.append(state)
        s_seq = torch.stack(outs, dim=1)
        return x + self.w_out(s_seq)


class LiveCausalJvx10(nn.Module):
    """JVX10 Strict Causal Streaming Live Core (Conv1d(k=4) + RG-LRU or minGRU, Zero-GC Pure-Kotlin)."""

    VARIANT_CODES = {"rg_lru": 1, "mingru": 2}

    def __init__(
        self,
        in_ch: int = NUM_CHANNELS,
        out_ch: int = NUM_OUTPUTS,
        hidden: int = 48,
        num_layers: int = 3,
        variant: str = "rg_lru",
    ):
        super().__init__()
        if variant not in self.VARIANT_CODES:
            raise ValueError(f"Unsupported JVX10 variant: {variant}")
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.hidden = int(hidden)
        self.num_layers = int(num_layers)
        self.variant = str(variant)
        self.stem = nn.Linear(self.in_ch, self.hidden)
        self.blocks = nn.ModuleList(
            _Jvx10Block(hidden=self.hidden, variant=self.variant) for _ in range(self.num_layers)
        )
        self.final_rms_gamma = nn.Parameter(torch.ones(self.hidden))
        self.head = nn.Linear(self.hidden, self.out_ch)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        clean = torch.nan_to_num(features, nan=0.0, posinf=8.0, neginf=-8.0)
        h = F.silu(self.stem(clean))
        for blk in self.blocks:
            h = blk(h)
        rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h = h * rms * self.final_rms_gamma
        return self.head(h)


def _zero_loss(logits: torch.Tensor) -> torch.Tensor:
    """Return a NaN-safe zero scalar connected to logits autograd graph."""
    return (torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0) * 0.0).sum()


def hard_negative_margin_loss(logits, hard_neg_mask, mask=None, margin=0.08, channels=3, ohem_top_frac=0.0,
                              sample_weights=None):
    """Suppress jump-peak (and optional active_session) probabilities on hard-negative frames."""
    if logits.numel() == 0 or hard_neg_mask is None:
        return _zero_loss(logits)
    hn = hard_neg_mask.to(logits.device)
    if hn.dtype != torch.bool:
        hn = hn > 0.5
    if not bool(hn.any()):
        return _zero_loss(logits)
    ch = min(max(1, int(channels)), 3, logits.shape[-1])
    ev_logits = torch.nan_to_num(logits[..., :ch], nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
    probs = torch.sigmoid(ev_logits)
    if hn.ndim == 1:
        frame_hn = hn.unsqueeze(1).expand(logits.shape[0], logits.shape[1])
    elif hn.ndim == 3:
        frame_hn = hn.squeeze(-1)
    else:
        frame_hn = hn
    if mask is not None:
        valid = (mask.squeeze(-1) > 0) if mask.ndim == 3 else (mask > 0)
        frame_hn = frame_hn & valid.to(logits.device)
    if not bool(frame_hn.any()):
        return _zero_loss(logits)
    max_p = probs.max(dim=-1).values
    excess = F.relu(max_p - float(margin))
    masked_excess = torch.where(frame_hn, excess, torch.zeros_like(excess))
    has_hn = frame_hn.any(dim=1)
    win_max_sq_v = masked_excess.max(dim=1).values[has_hn].pow(2)
    if sample_weights is not None:
        sw = torch.nan_to_num(
            sample_weights.to(device=logits.device, dtype=win_max_sq_v.dtype).reshape(-1),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).clamp(min=0.0)
        sw_hn = sw[has_hn]
        win_max_sq = (win_max_sq_v * sw_hn).sum() / sw_hn.sum().clamp(min=1e-6)
    else:
        sw = None
        win_max_sq = win_max_sq_v.mean()
    hn_excess_sq = excess[frame_hn].pow(2)
    top_frac = float(ohem_top_frac)
    if 0.0 < top_frac < 1.0:
        n_hn = int(hn_excess_sq.numel())
        k = max(1, min(n_hn, int(round(n_hn * top_frac))))
        mean_sq = torch.topk(hn_excess_sq, k=k, largest=True, sorted=False).values.mean()
    elif sw is not None:
        sw_f = sw.view(-1, 1).expand_as(frame_hn)[frame_hn]
        mean_sq = (hn_excess_sq * sw_f).sum() / sw_f.sum().clamp(min=1e-6)
    else:
        mean_sq = hn_excess_sq.mean()
    return 0.7 * win_max_sq + 0.3 * mean_sq


def hard_negative_lse_burst_loss(
    logits,
    hard_neg_mask,
    mask=None,
    channels=3,
    beta=4.0,
    logit_margin=-2.45,
    topk_frac=0.10,
    sample_weights=None,
):
    """Non-saturating logit-space top-K LogSumExp burst suppressor on hard-negative jump channels (ch0..2 only).

    Unlike sigmoid-MSE margin loss whose gradient vanishes when confident boxing/jacks false positives
    saturate near sigmoid(z)->1, quadratic softplus in logit space delivers strong, non-vanishing
    gradients on spiky false-positive bursts while smoothly decaying to ~0 below logit_margin.
    Strictly capped to ch0..2 (never collapses ch3 active_session).
    """
    if logits.numel() == 0 or hard_neg_mask is None or logits.ndim != 3:
        return _zero_loss(logits)
    hn = hard_neg_mask.to(logits.device)
    if hn.dtype != torch.bool:
        hn = hn > 0.5
    if not bool(hn.any()):
        return _zero_loss(logits)
    ch = min(max(1, int(channels)), 3, logits.shape[-1])
    ev_logits = torch.nan_to_num(logits[..., :ch], nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
    if hn.ndim == 1:
        frame_hn = hn.unsqueeze(1).expand(logits.shape[0], logits.shape[1])
    elif hn.ndim == 3:
        frame_hn = hn.squeeze(-1)
    else:
        frame_hn = hn
    if mask is not None:
        valid = (mask.squeeze(-1) > 0) if mask.ndim == 3 else (mask > 0)
        frame_hn = frame_hn & valid.to(logits.device)
    has_hn = frame_hn.any(dim=1)
    if not bool(has_hn.any()):
        return _zero_loss(logits)

    sel_logits = ev_logits[has_hn]  # [B_hn, T, ch]
    sel_hn = frame_hn[has_hn]       # [B_hn, T]
    b_dim, t_dim, _ = sel_logits.shape
    b_val = max(0.5, float(beta))
    z_m = float(logit_margin)
    frac = min(max(float(topk_frac), 0.02), 1.0)

    # Vectorized batched top-K LSE (zero Python loop, zero CUDA-to-CPU sync)
    n_hn = sel_hn.sum(dim=1)  # [B_hn], each >= 1
    k_per = torch.round(n_hn.to(torch.float32) * frac).to(torch.long).clamp(min=1)
    k_per = torch.minimum(k_per, n_hn)
    k_max = max(1, min(t_dim, int(round(t_dim * frac))))
    masked_z = sel_logits.masked_fill(~sel_hn.unsqueeze(-1), -1e4)
    z_top = torch.topk(masked_z, k=k_max, dim=1, largest=True, sorted=True).values  # [B_hn, k_max, ch]
    k_idx = torch.arange(k_max, device=sel_logits.device).unsqueeze(0)
    k_mask = (k_idx < k_per.unsqueeze(1)).unsqueeze(-1).to(sel_logits.dtype)  # [B_hn, k_max, 1]
    k_cnt = k_per.to(sel_logits.dtype).view(-1, 1)  # [B_hn, 1]
    z_max = z_top[:, :1, :]
    exp_terms = torch.exp((b_val * (z_top - z_max)).clamp(-40.0, 0.0)) * k_mask
    lse_k = z_max.squeeze(1) + torch.log((exp_terms.sum(dim=1) / k_cnt).clamp(min=1e-8)) / b_val
    # Scale by 0.25 so loss magnitude aligns cleanly with existing focal/margin terms
    lse_pen = 0.25 * F.softplus(lse_k - z_m).pow(2).mean(dim=1)
    bce_pen = ((F.softplus(z_top) * k_mask).sum(dim=1) / k_cnt).mean(dim=1)
    win_loss = 0.65 * lse_pen + 0.35 * bce_pen
    if sample_weights is not None:
        sw = torch.nan_to_num(
            sample_weights.to(device=logits.device, dtype=win_loss.dtype).reshape(-1),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).clamp(min=0.0)[has_hn]
        return (win_loss * sw).sum() / sw.sum().clamp(min=1e-6)
    return win_loss.mean()


def ema_anchored_distributional_margin_loss(
    logits,
    targets,
    hard_neg_mask,
    anchor_state: dict,
    mask=None,
    channels=3,
    target_gap=1.20,
    ema_momentum=0.95,
    neg_beta=4.0,
    neg_topk_frac=0.10,
    pos_thresh=0.50,
    sample_weights=None,
    neg_logits=None,
):
    """Small-batch-safe EMA-anchored distributional logit-margin loss on jump channels (ch0..2 only).

    Maintains detached cross-batch Exponential Moving Average (EMA) logit anchors for positive
    peaks (z_pos_bar) and hard-negative top-K LSE bursts (z_neg_bar). Each mini-batch pushes
    active positive peak logits (ch0) above sg(z_neg_bar) + target_gap and pushes hard-negative
    burst logits below sg(z_pos_bar) - target_gap via bounded softplus. Eliminates small-batch
    minority-absence variance and never backpropagates into ch3 (active_session).
    """
    if logits.numel() == 0 or logits.ndim != 3 or targets is None:
        return _zero_loss(logits)
    ch = min(max(1, int(channels)), 3, logits.shape[-1])
    ev_logits = torch.nan_to_num(logits[..., :ch], nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
    safe_t0 = torch.nan_to_num(targets[..., 0], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    valid = torch.ones((logits.shape[0], logits.shape[1]), device=logits.device, dtype=torch.bool)
    if mask is not None:
        valid = valid & ((mask.squeeze(-1) > 0) if mask.ndim == 3 else (mask > 0)).to(logits.device)

    if hard_neg_mask is not None:
        hn = hard_neg_mask.to(logits.device)
        if hn.dtype != torch.bool:
            hn = hn > 0.5
        if hn.ndim == 1:
            frame_hn = hn.unsqueeze(1).expand(logits.shape[0], logits.shape[1])
        elif hn.ndim == 3:
            frame_hn = hn.squeeze(-1)
        else:
            frame_hn = hn
        frame_hn = frame_hn & valid
    else:
        frame_hn = torch.zeros_like(valid)

    pos_mask = valid & (~frame_hn) & (safe_t0 >= float(pos_thresh))
    has_pos = bool(pos_mask.any())
    has_hn_win = frame_hn.any(dim=1)
    has_hn = bool(has_hn_win.any())

    z_pos = ev_logits[..., 0][pos_mask] if has_pos else None

    neg_ev_logits = (
        torch.nan_to_num(neg_logits[..., :ch], nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
        if (neg_logits is not None and neg_logits.ndim == 3 and neg_logits.shape[:2] == logits.shape[:2])
        else ev_logits
    )

    z_hn_lse = None
    if has_hn:
        sel_max_z = neg_ev_logits[has_hn_win].max(dim=-1).values  # [B_hn, T]
        sel_hn = frame_hn[has_hn_win]                         # [B_hn, T]
        t_dim = sel_max_z.shape[1]
        b_val = max(0.5, float(neg_beta))
        frac = min(max(float(neg_topk_frac), 0.02), 1.0)
        n_hn = sel_hn.sum(dim=1)
        k_per = torch.round(n_hn.to(torch.float32) * frac).to(torch.long).clamp(min=1)
        k_per = torch.minimum(k_per, n_hn)
        k_max = max(1, min(t_dim, int(round(t_dim * frac))))
        masked_z = sel_max_z.masked_fill(~sel_hn, -1e4)
        z_top = torch.topk(masked_z, k=k_max, dim=1, largest=True, sorted=True).values  # [B_hn, k_max]
        k_idx = torch.arange(k_max, device=sel_max_z.device).unsqueeze(0)
        k_mask = (k_idx < k_per.unsqueeze(1)).to(sel_max_z.dtype)
        k_cnt = k_per.to(sel_max_z.dtype)
        z_max = z_top[:, :1]
        exp_terms = torch.exp((b_val * (z_top - z_max)).clamp(-40.0, 0.0)) * k_mask
        z_hn_lse = z_max.squeeze(1) + torch.log((exp_terms.sum(dim=1) / k_cnt).clamp(min=1e-8)) / b_val

    m_ema = min(max(float(ema_momentum), 0.0), 0.999)
    with torch.no_grad():
        if has_pos and z_pos is not None and z_pos.numel() > 0:
            cur_p = float(z_pos.mean().item())
            if np.isfinite(cur_p):
                prev_p = anchor_state.get('pos')
                anchor_state['pos'] = cur_p if prev_p is None else (m_ema * float(prev_p) + (1.0 - m_ema) * cur_p)
        if has_hn and z_hn_lse is not None and z_hn_lse.numel() > 0:
            cur_n = float(z_hn_lse.mean().item())
            if np.isfinite(cur_n):
                prev_n = anchor_state.get('neg')
                anchor_state['neg'] = cur_n if prev_n is None else (m_ema * float(prev_n) + (1.0 - m_ema) * cur_n)

    sw = None
    if sample_weights is not None:
        sw = torch.nan_to_num(
            sample_weights.to(device=logits.device, dtype=ev_logits.dtype).reshape(-1),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).clamp(min=0.0)

    gap = max(0.0, float(target_gap))
    pos_anchor_val = anchor_state.get('pos')
    neg_anchor_val = anchor_state.get('neg')
    total = _zero_loss(logits)
    if has_pos and z_pos is not None and neg_anchor_val is not None:
        neg_ref = torch.tensor(float(neg_anchor_val), device=logits.device, dtype=ev_logits.dtype)
        pos_pen = F.softplus(gap - (z_pos - neg_ref))
        if sw is not None:
            sw_p = sw.view(-1, 1).expand_as(pos_mask)[pos_mask]
            pos_term = (pos_pen * sw_p).sum() / sw_p.sum().clamp(min=1e-6)
        else:
            pos_term = pos_pen.mean()
        total = total + 0.5 * pos_term
    if has_hn and z_hn_lse is not None and pos_anchor_val is not None:
        pos_ref = torch.tensor(float(pos_anchor_val), device=logits.device, dtype=ev_logits.dtype)
        neg_pen = F.softplus(gap - (pos_ref - z_hn_lse))
        if sw is not None:
            sw_n = sw[has_hn_win]
            neg_term = (neg_pen * sw_n).sum() / sw_n.sum().clamp(min=1e-6)
        else:
            neg_term = neg_pen.mean()
        total = total + 0.5 * neg_term
    return total


class StudioMultiScaleGru(nn.Module):
    """ONNX-exportable BiGRU + Multi-Scale TCN + SE + Active ONNX-Connected Shuffle-Suppression Veto Head."""
    def __init__(self, in_ch=NUM_CHANNELS, out_ch=NUM_OUTPUTS, hidden=48,
                 shuffle_veto_scale=3.0, shuffle_veto_thresh=0.50, head_dropout=0.25,
                 mask_ch19=False, mask_wrist_y=False, mask_extra24=False,
                 dilated_glu_tcn=False, global_gatekeeper=False, gate_bias_scale=1.0,
                 studio_tslib_enhance=False, use_density_head=False):
        super().__init__()
        self.register_buffer('norm_mean', torch.zeros(in_ch))
        self.register_buffer('norm_std', torch.ones(in_ch))
        ch_mask = torch.ones(in_ch)
        if mask_ch19 and in_ch >= 20:
            ch_mask[19] = 0.0
        if mask_wrist_y and in_ch >= 22:
            ch_mask[20] = 0.0
            ch_mask[21] = 0.0
        if mask_extra24 and in_ch >= 24:
            ch_mask[22] = 0.0
            ch_mask[23] = 0.0
        self.register_buffer('channel_mask', ch_mask)
        self.shuffle_veto_scale = float(shuffle_veto_scale)
        self.shuffle_veto_thresh = float(shuffle_veto_thresh)
        self.dilated_glu_tcn = bool(dilated_glu_tcn)
        self.global_gatekeeper = bool(global_gatekeeper)
        self.gate_bias_scale = float(gate_bias_scale)
        self.studio_tslib_enhance = bool(studio_tslib_enhance)
        self._last_clip_gate_logit = None
        self.stem = nn.Linear(in_ch + 30, hidden)
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        tcn_dilations = (1, 2, 4, 8, 16) if self.dilated_glu_tcn else (1, 2, 4)
        tcn_out_ch = hidden * 2 if self.dilated_glu_tcn else hidden
        self.convs = nn.ModuleList(nn.Conv1d(hidden, tcn_out_ch, 3, padding=d, dilation=d) for d in tcn_dilations)
        se_mid = max(8, hidden // 4)
        self.se = nn.Sequential(
            nn.Conv1d(hidden, se_mid, 1),
            nn.ReLU(),
            nn.Conv1d(se_mid, hidden, 1),
            nn.Sigmoid(),
        )
        self.head_drop = nn.Dropout(float(head_dropout))
        self.head = nn.Linear(hidden, out_ch)
        # Connected to shared latent backbone so ONNX DCE never prunes it (1s local context)
        shuf_mid = max(8, hidden // 2)
        self.shuffle_head = nn.Sequential(
            nn.Linear(hidden, shuf_mid),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(shuf_mid, 1),
        )
        if self.global_gatekeeper:
            gate_mid = max(8, hidden // 2)
            self.clip_gate_attn = nn.Linear(hidden, 1)
            self.clip_gate_head = nn.Sequential(
                nn.Linear(hidden, gate_mid),
                nn.SiLU(),
                nn.Dropout(0.45),
                nn.Linear(gate_mid, 1),
            )
        else:
            self.clip_gate_attn = None
            self.clip_gate_head = None
        if self.studio_tslib_enhance:
            self.tslib_enhancer = TslibStudioEnhancer(
                in_ch=in_ch, hidden=hidden, dropout=min(0.30, float(head_dropout)),
            )
        else:
            self.tslib_enhancer = None
        # exp-089a auxiliary 1D density head (training-only, default OFF so
        # legacy state-dicts load with strict=True and zero extra keys).
        # Never used by the default forward(), so ONNX tracing/export strips
        # it entirely (zero Android/ONNX Runtime overhead).
        self.use_density_head = bool(use_density_head)
        if self.use_density_head:
            self.density_head = nn.Linear(hidden, 1)
            # Small weights + bias -3 => softplus(-3) ~= 0.049 jumps/frame,
            # i.e. integral ~= 9.3 over a 192-frame window at init instead of
            # softplus(0) * 192 ~= 133, keeping the count loss O(1) at step 0.
            nn.init.normal_(self.density_head.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.density_head.bias, -3.0)
        else:
            self.density_head = None

    @staticmethod
    def _kinematic_coupling(normed: torch.Tensor, extended_lags: bool = False) -> torch.Tensor:
        """Compute 30 ONNX-safe physical & 2nd-order kinematic invariants from normalized 24-ch pose."""
        diff = F.pad(normed[:, 1:, :] - normed[:, :-1, :], (0, 0, 1, 0))
        acc = F.pad(diff[:, 1:, :] - diff[:, :-1, :], (0, 0, 1, 0))
        d_ank_l, d_ank_r = diff[..., 2], diff[..., 3]
        d_knee_l, d_knee_r = diff[..., 5], diff[..., 6]
        d_foot_l, d_foot_r = diff[..., 8], diff[..., 9]
        d_w_span, d_w_cross, d_w_z = diff[..., 10], diff[..., 11], diff[..., 12]
        d_yaw = diff[..., 13]
        acc_hip = acc[..., 0]
        acc_ank_phase = (acc[..., 2] * acc[..., 3]).clamp(-8.0, 8.0)
        # Local ~1s rolling volatility of wristDiffZNorm (ch12): AUC=0.863 separator (locked rope handles vs free-swinging arms)
        wz = normed[..., 12:13].transpose(1, 2)
        wz_mu = F.avg_pool1d(wz, kernel_size=31, stride=1, padding=15)
        wz_var = F.avg_pool1d((wz - wz_mu).pow(2), kernel_size=31, stride=1, padding=15)
        wz_vol = torch.sqrt(wz_var.clamp(min=1e-6)).squeeze(1).clamp(0.0, 8.0)
        # Pure 2D vertical wrist (ch20 wristMidYRelHip) velocity + rolling volatility + guard height + phase lock + analytic PLV
        if normed.shape[-1] >= 22:
            d_wy_mid = diff[..., 20].abs().clamp(0.0, 8.0)
            wy = normed[..., 20:21].transpose(1, 2)
            wy_mu = F.avg_pool1d(wy, kernel_size=31, stride=1, padding=15)
            wy_var = F.avg_pool1d((wy - wy_mu).pow(2), kernel_size=31, stride=1, padding=15)
            wy_vol = torch.sqrt(wy_var.clamp(min=1e-6)).squeeze(1).clamp(0.0, 8.0)
            wy_guard_mu = wy_mu.squeeze(1).clamp(-8.0, 8.0)
            d_hip_t = diff[..., 0:1].transpose(1, 2)
            d_wy_t = diff[..., 20:21].transpose(1, 2)
            wh_cov = F.avg_pool1d(d_hip_t * d_wy_t, kernel_size=31, stride=1, padding=15)
            dh_rms = torch.sqrt(F.avg_pool1d(d_hip_t.pow(2), kernel_size=31, stride=1, padding=15).clamp(min=1e-6))
            dw_rms = torch.sqrt(F.avg_pool1d(d_wy_t.pow(2), kernel_size=31, stride=1, padding=15).clamp(min=1e-6))
            wh_phase = (wh_cov.abs() / (dh_rms * dw_rms).clamp(min=1e-6)).squeeze(1).clamp(0.0, 1.0)
            # ONNX-safe shift-invariant analytic Phase-Locking Value (PLV) between hip (ch00) and wrist (ch20)
            hp = normed[..., 0:1].transpose(1, 2)
            hp_mu = F.avg_pool1d(hp, kernel_size=31, stride=1, padding=15)
            hp_u = hp - hp_mu
            hp_u_rms = torch.sqrt(F.avg_pool1d(hp_u.pow(2), kernel_size=31, stride=1, padding=15).clamp(min=1e-6))
            hp_re = hp_u / hp_u_rms
            hp_im = d_hip_t / dh_rms
            wy_u = wy - wy_mu
            wy_u_rms = torch.sqrt(wy_var.clamp(min=1e-6))
            wy_re = wy_u / wy_u_rms
            wy_im = d_wy_t / dw_rms
            cr = wy_re * hp_re + wy_im * hp_im
            ci = wy_im * hp_re - wy_re * hp_im
            cm = torch.sqrt((cr.pow(2) + ci.pow(2)).clamp(min=1e-6))
            plv_re = F.avg_pool1d(cr / cm, kernel_size=31, stride=1, padding=15)
            plv_im = F.avg_pool1d(ci / cm, kernel_size=31, stride=1, padding=15)
            wh_plv = torch.sqrt((plv_re.pow(2) + plv_im.pow(2)).clamp(min=1e-6)).squeeze(1).clamp(0.0, 1.0)
            # [SIG-10] (d) plv_wy_ank: analytic quadrature PLV between ch20 (wristMidYRelHip) and bilateral ankles (ch02/ch03)
            ank = (0.5 * (normed[..., 2:3] + normed[..., 3:4])).transpose(1, 2)
            ank_mu = F.avg_pool1d(ank, kernel_size=31, stride=1, padding=15)
            ank_u = ank - ank_mu
            ank_u_rms = torch.sqrt(F.avg_pool1d(ank_u.pow(2), kernel_size=31, stride=1, padding=15).clamp_min(1e-6))
            d_ank_t = (0.5 * (diff[..., 2:3] + diff[..., 3:4])).transpose(1, 2)
            da_rms = torch.sqrt(F.avg_pool1d(d_ank_t.pow(2), kernel_size=31, stride=1, padding=15).clamp_min(1e-6))
            ank_re = ank_u / ank_u_rms
            ank_im = d_ank_t / da_rms
            cr_a = wy_re * ank_re + wy_im * ank_im
            ci_a = wy_im * ank_re - wy_re * ank_im
            cm_a = torch.sqrt((cr_a.pow(2) + ci_a.pow(2)).clamp_min(1e-6))
            plv_a_re = F.avg_pool1d(cr_a / cm_a, kernel_size=31, stride=1, padding=15)
            plv_a_im = F.avg_pool1d(ci_a / cm_a, kernel_size=31, stride=1, padding=15)
            plv_wy_ank = torch.sqrt((plv_a_re.pow(2) + plv_a_im.pow(2)).clamp_min(1e-6)).squeeze(1).clamp(0.0, 1.0)
        else:
            d_wy_mid = torch.zeros_like(d_w_z)
            wy_vol = torch.zeros_like(wz_vol)
            wh_phase = torch.zeros_like(wz_vol)
            wy_guard_mu = torch.zeros_like(wz_vol)
            wh_plv = torch.zeros_like(wz_vol)
            plv_wy_ank = torch.zeros_like(wz_vol)
        # ONNX-safe 31-frame rolling jump-rope cadence periodicity (lags 9,12,15,19 = 1.6-3.3 Hz at 30fps)
        def _rolling_periodicity(sig_1ct: torch.Tensor) -> torch.Tensor:
            mu = F.avg_pool1d(sig_1ct, kernel_size=31, stride=1, padding=15)
            vc = sig_1ct - mu
            pwr = F.avg_pool1d(vc.pow(2), kernel_size=31, stride=1, padding=15).clamp(min=1e-4)
            ac_max = None
            per_lags = (8, 10, 12, 15, 19, 23, 28) if extended_lags else (9, 12, 15, 19)
            for lag in per_lags:
                vl = F.pad(vc, (lag, 0))[:, :, :-lag]
                ac = (F.avg_pool1d(vc * vl, kernel_size=31, stride=1, padding=15) / pwr).clamp(-1.0, 1.0)
                ac_max = ac if ac_max is None else torch.maximum(ac_max, ac)
            return ac_max.squeeze(1)

        hip_per = _rolling_periodicity(diff[..., 0:1].transpose(1, 2))
        if normed.shape[-1] >= 22:
            wri_per = _rolling_periodicity(diff[..., 20:21].transpose(1, 2))
        else:
            wri_per = torch.zeros_like(wz_vol)
        # 24-ch extra kinematic invariants: ch22 comVertKeRatio rolling mean + ch23 elbowRelShoulderY rolling volatility (AUC 0.782 Top-5)
        if normed.shape[-1] >= 24:
            hl = normed[..., 22:23].transpose(1, 2)
            hl_mu = F.avg_pool1d(hl, kernel_size=31, stride=1, padding=15).squeeze(1).clamp(-8.0, 8.0)
            el = normed[..., 23:24].transpose(1, 2)
            el_mu = F.avg_pool1d(el, kernel_size=31, stride=1, padding=15)
            el_var = F.avg_pool1d((el - el_mu).pow(2), kernel_size=31, stride=1, padding=15)
            el_vol = torch.sqrt(el_var.clamp(min=1e-6)).squeeze(1).clamp(0.0, 8.0)
        else:
            hl_mu = torch.zeros_like(wz_vol)
            el_vol = torch.zeros_like(wz_vol)
        # Forensic high-AUROC 31-frame rolling discriminators (exp-035):
        # ch12 wristDiffZNorm mean (AUROC 0.736), ch18 leg-chaos volatility (inv AUROC 0.826),
        # ch19-vs-ch18 rope-to-leg-chaos contrast, and bilateral foot-pitch mean (ch08/ch09 AUROC 0.622)
        wz_mu_out = wz_mu.squeeze(1).clamp(-8.0, 8.0)
        fp_mid = (0.5 * (normed[..., 8:9] + normed[..., 9:10])).transpose(1, 2)
        foot_pitch_mu = F.avg_pool1d(fp_mid, kernel_size=31, stride=1, padding=15).squeeze(1).clamp(-8.0, 8.0)
        if normed.shape[-1] >= 20:
            opt_leg = normed[..., 18:19].transpose(1, 2)
            opt_leg_mu = F.avg_pool1d(opt_leg, kernel_size=31, stride=1, padding=15)
            opt_leg_var = F.avg_pool1d((opt_leg - opt_leg_mu).pow(2), kernel_size=31, stride=1, padding=15)
            opt_leg_vol = torch.sqrt(opt_leg_var.clamp(min=1e-6)).squeeze(1).clamp(0.0, 8.0)
            opt_rope = normed[..., 19:20].transpose(1, 2)
            opt_rope_mu = F.avg_pool1d(opt_rope, kernel_size=31, stride=1, padding=15)
            opt_rope_leg_diff = (opt_rope_mu - opt_leg_mu).squeeze(1).clamp(-8.0, 8.0)
        else:
            opt_leg_vol = torch.zeros_like(wz_vol)
            opt_rope_leg_diff = torch.zeros_like(wz_vol)
        # [SIG-10] (a) footPitch_LR_corr: 31-frame rolling correlation between ch08 & ch09 (AUROC 0.763)
        fp_l = normed[..., 8:9].transpose(1, 2)
        fp_r = normed[..., 9:10].transpose(1, 2)
        fp_l_u = fp_l - F.avg_pool1d(fp_l, kernel_size=31, stride=1, padding=15)
        fp_r_u = fp_r - F.avg_pool1d(fp_r, kernel_size=31, stride=1, padding=15)
        fp_cov = F.avg_pool1d(fp_l_u * fp_r_u, kernel_size=31, stride=1, padding=15)
        fp_l_rms = torch.sqrt(F.avg_pool1d(fp_l_u.pow(2), kernel_size=31, stride=1, padding=15).clamp_min(1e-6))
        fp_r_rms = torch.sqrt(F.avg_pool1d(fp_r_u.pow(2), kernel_size=31, stride=1, padding=15).clamp_min(1e-6))
        foot_pitch_lr_corr = (fp_cov / (fp_l_rms * fp_r_rms).clamp_min(1e-6)).squeeze(1).clamp(-1.0, 1.0)
        # [SIG-10] (b) ankle_LR_vcorr: 31-frame rolling correlation between L/R ankle vertical velocities (AUROC 0.686)
        da_l = diff[..., 2:3].transpose(1, 2)
        da_r = diff[..., 3:4].transpose(1, 2)
        da_l_u = da_l - F.avg_pool1d(da_l, kernel_size=31, stride=1, padding=15)
        da_r_u = da_r - F.avg_pool1d(da_r, kernel_size=31, stride=1, padding=15)
        da_cov = F.avg_pool1d(da_l_u * da_r_u, kernel_size=31, stride=1, padding=15)
        da_l_rms = torch.sqrt(F.avg_pool1d(da_l_u.pow(2), kernel_size=31, stride=1, padding=15).clamp_min(1e-6))
        da_r_rms = torch.sqrt(F.avg_pool1d(da_r_u.pow(2), kernel_size=31, stride=1, padding=15).clamp_min(1e-6))
        ankle_lr_vcorr = (da_cov / (da_l_rms * da_r_rms).clamp_min(1e-6)).squeeze(1).clamp(-1.0, 1.0)
        # [SIG-10] (c) amdf_60_360: ONNX-safe multi-lag AMDF periodicity (60-360 RPM) on hip (ch00) + bilateral ankles (ch02/ch03)
        b_sig = (0.5 * (normed[..., 0:1] + 0.5 * (normed[..., 2:3] + normed[..., 3:4]))).transpose(1, 2)
        b_u = b_sig - F.avg_pool1d(b_sig, kernel_size=31, stride=1, padding=15)
        b_mad = F.avg_pool1d(b_u.abs(), kernel_size=31, stride=1, padding=15)
        b_denom = b_mad.clamp_min(1e-4)
        amdf_min = None
        for lag in (5, 7, 10, 15, 22, 30):
            b_lag = F.pad(b_u, (lag, 0))[:, :, :-lag]
            diff_lag = F.avg_pool1d((b_u - b_lag).abs(), kernel_size=31, stride=1, padding=15)
            norm_amdf = (diff_lag / b_denom).clamp(0.0, 2.0)
            amdf_min = norm_amdf if amdf_min is None else torch.minimum(amdf_min, norm_amdf)
        b_active = (b_mad / (b_mad + 0.05)).clamp(0.0, 1.0)
        amdf_60_360 = ((1.0 - 0.5 * amdf_min).clamp(0.0, 1.0) * b_active).squeeze(1)
        # Wave 15 AUROC-proven derived lenses (25-lens zero-leakage discovery):
        # (27) stance_w_std: 31-frame rolling std of ch19 (ankleStanceWidthNorm, AUROC 0.8563 / Hard-8 0.8278)
        if normed.shape[-1] >= 20:
            sw = normed[..., 19:20].transpose(1, 2)
            sw_e1 = F.avg_pool1d(sw, kernel_size=31, stride=1, padding=15)
            sw_e2 = F.avg_pool1d(sw.pow(2), kernel_size=31, stride=1, padding=15)
            stance_w_std = torch.sqrt((sw_e2 - sw_e1.pow(2)).clamp(min=1e-6)).squeeze(1).clamp(0.0, 8.0)
        else:
            stance_w_std = torch.zeros_like(wz_vol)
        # (28) wrist_guard_high (z-scored ch20, AUROC 0.8185) & (29) wrist_at_hip (z-space shift-invariant equivalent of physical ch20=0.10+/-0.40, AUROC 0.7377 vs 0.6904 naive)
        if normed.shape[-1] >= 22:
            ch20_t = normed[..., 20:21].transpose(1, 2)
            wrist_guard_high = F.avg_pool1d(
                torch.sigmoid((ch20_t - 0.65) * 6.0), kernel_size=31, stride=1, padding=15
            ).squeeze(1).clamp(0.0, 1.0)
            wrist_at_hip = F.avg_pool1d(
                torch.exp(-((ch20_t + 0.675) / 1.035) ** 2), kernel_size=31, stride=1, padding=15
            ).squeeze(1).clamp(0.0, 1.0)
        else:
            wrist_guard_high = torch.zeros_like(wz_vol)
            wrist_at_hip = torch.zeros_like(wz_vol)
        return torch.stack([
            (d_knee_l * d_knee_r).clamp(-8.0, 8.0),                     # 0: knee anti-coupling (Running Man)
            (d_knee_l - d_knee_r).abs().clamp(0.0, 8.0),                # 1: alternating knee drive
            d_yaw.abs().clamp(0.0, 8.0),                                # 2: torso yaw twist (Charleston/T-Step)
            (d_foot_l.abs() + d_foot_r.abs()).clamp(0.0, 8.0),          # 3: heel-flick / toe-tap flip
            (d_ank_l * d_ank_r).clamp(-8.0, 8.0),                       # 4: bilateral ankle phase alignment
            acc_hip.clamp(-8.0, 8.0),                                   # 5: 2nd-order vertical CoM acceleration
            acc_ank_phase,                                              # 6: 2nd-order bilateral ankle accel phase (+ jump, - shuffle)
            (d_w_span.abs() + d_w_cross.abs()).clamp(0.0, 8.0),         # 7: wrist kinematics velocity
            d_w_z.abs().clamp(0.0, 8.0),                                # 8: wristDiffZNorm front-back swing velocity
            wz_vol,                                                     # 9: local 31-frame wristDiffZNorm volatility
            d_wy_mid,                                                   # 10: 2D wristMidYRelHip vertical velocity
            wy_vol,                                                     # 11: local 31-frame 2D wristMidYRelHip volatility
            wh_phase,                                                   # 12: 31-frame wrist-to-hip vertical phase coupling
            hl_mu,                                                      # 13: 31-frame rolling mean of comVertKeRatio (ch22)
            el_vol,                                                     # 14: 31-frame rolling volatility of elbowRelShoulderY (ch23)
            wy_guard_mu,                                                # 15: 31-frame rolling mean of wristMidYRelHip (anti-boxing guard)
            wh_plv,                                                     # 16: ONNX-safe analytic wrist-to-hip Phase-Locking Value (PLV)
            hip_per,                                                    # 17: 31-frame rolling hip vertical cadence periodicity
            wri_per,                                                    # 18: 31-frame rolling wrist vertical cadence periodicity (AUC 0.797)
            wz_mu_out,                                                  # 19: 31-frame rolling mean of wristDiffZNorm (ch12, AUC 0.736)
            opt_leg_vol,                                                # 20: 31-frame rolling volatility of opticalKneeAnkleEnergy (ch18, inv AUC 0.826)
            opt_rope_leg_diff,                                          # 21: 31-frame rolling contrast (z_ch19 - z_ch18, AUROC 0.7909)
            foot_pitch_mu,                                              # 22: 31-frame rolling mean of bilateral foot pitch (ch08/ch09, AUC 0.622)
            foot_pitch_lr_corr,                                         # 23: [SIG-10] 31-frame rolling correlation between ch08 & ch09 (AUROC 0.763)
            ankle_lr_vcorr,                                             # 24: [SIG-10] 31-frame rolling correlation between L/R ankle velocities (AUROC 0.686)
            amdf_60_360,                                                # 25: [SIG-10] multi-lag AMDF periodicity 60-360 RPM on hip/ankle bounce (AUROC 0.802)
            plv_wy_ank,                                                 # 26: [SIG-10] analytic quadrature PLV between ch20 (wristMidYRelHip) & ch01 (ankleBounce)
            stance_w_std,                                               # 27: 31-frame rolling std of ch19 ankleStanceWidthNorm (AUROC 0.8563 / Hard-8 0.8278)
            wrist_guard_high,                                           # 28: 31-frame rolling mean of sigmoid((ch20 - 0.65) * 6.0) boxing guard proxy (AUROC 0.8228)
            wrist_at_hip,                                               # 29: 31-frame rolling mean of exp(-((ch20 - 0.10) / 0.40)^2) hip-parked wrist proxy (AUROC 0.8029)
        ], dim=-1)

    def encode_sequence(self, features: torch.Tensor) -> torch.Tensor:
        """Run shared normalization, kinematic coupling, BiGRU, multi-scale TCN, and local SE encoder."""
        clean = torch.nan_to_num(features, nan=0.0, posinf=8.0, neginf=-8.0)
        normed = ((clean - self.norm_mean) / self.norm_std.clamp(min=1e-4)).clamp(-8.0, 8.0) * self.channel_mask
        coup = self._kinematic_coupling(normed, extended_lags=self.dilated_glu_tcn)
        enriched = torch.cat([normed, coup], dim=-1)
        x = F.relu(self.stem(enriched))
        g, _ = self.gru(x)
        h = x + g
        c = h.transpose(1, 2)
        if self.dilated_glu_tcn:
            c_acc = None
            for conv in self.convs:
                val, gate = conv(c).chunk(2, dim=1)
                branch = val * torch.sigmoid(gate)
                c_acc = branch if c_acc is None else (c_acc + branch)
            c_ms = c_acc / float(len(self.convs))
        else:
            c_ms = sum(F.relu(conv(c)) for conv in self.convs) / len(self.convs)
        # Local ~1s temporal SE pooling keeps train (T=192) and full-session eval (T=600..3500) identical
        se_ctx = F.avg_pool1d(c_ms, kernel_size=31, stride=1, padding=15)
        se_scale = self.se(se_ctx)
        h_fused = h + (c_ms * se_scale).transpose(1, 2)
        if self.tslib_enhancer is not None:
            h_fused = self.tslib_enhancer(normed, h_fused)
        return h_fused

    def _density_from_hidden(self, h_fused: torch.Tensor) -> torch.Tensor:
        """Non-negative per-frame jump density d_t >= 0, shape [B, T, 1] (exp-089a)."""
        if self.density_head is None:
            raise ValueError(
                'density output requested but use_density_head=False; '
                'construct StudioMultiScaleGru(use_density_head=True) to enable it'
            )
        return F.softplus(self.density_head(h_fused))

    def forward_with_shuffle(self, features: torch.Tensor, return_embed: bool = False,
                             return_density: bool = False):
        h_fused = self.encode_sequence(features)
        raw_logits = self.head(self.head_drop(h_fused))
        if not torch.jit.is_tracing():
            self._last_raw_logits = raw_logits
        # Pool ~1s (31f) local temporal context before shuffle_head (ONNX-safe; matches train/eval scale)
        shuf_ctx = F.avg_pool1d(h_fused.transpose(1, 2), kernel_size=31, stride=1, padding=15).transpose(1, 2)
        shuffle_logits = self.shuffle_head(shuf_ctx)
        if self.shuffle_veto_scale > 0.0:
            shuffle_prob = torch.sigmoid(shuffle_logits)
            # Detach veto prob during training to prevent focal/margin double-gradient collapse on shuffle_head;
            # ONNX export runs in eval() mode so shuffle_head stays mathematically connected to logits.
            veto_prob = shuffle_prob.detach() if self.training else shuffle_prob
            veto = self.shuffle_veto_scale * F.relu(veto_prob - self.shuffle_veto_thresh)
            # Apply full veto to ch0 and 0.6x secondary veto to ch1..2 to close p12 negative leakage while keeping ch3 clean
            logits = torch.cat([raw_logits[..., :1] - veto, raw_logits[..., 1:3] - 0.6 * veto, raw_logits[..., 3:]], dim=-1)
        else:
            logits = raw_logits
        if self.global_gatekeeper and self.clip_gate_attn is not None and self.clip_gate_head is not None:
            if not (self.gate_bias_scale <= 0.0 and torch.jit.is_tracing()):
                attn_weights = torch.softmax(self.clip_gate_attn(h_fused), dim=1)
                global_ctx = (h_fused * attn_weights).sum(dim=1)
                clip_gate_logit = self.clip_gate_head(global_ctx)
                if not torch.jit.is_tracing():
                    self._last_clip_gate_logit = clip_gate_logit
                if self.gate_bias_scale > 0.0:
                    gate_bias = (
                        self.gate_bias_scale
                        * (-F.softplus(-clip_gate_logit.clamp(-3.5, 3.5)).clamp(max=3.5)).unsqueeze(1)
                    )
                    # Detach gate_bias during training (matching shuffle_veto) so focal/margin gradients cannot over-sharpen clip_gate_head;
                    # ONNX export runs in eval() mode so clip_gate_head stays mathematically connected to logits when gate_bias_scale > 0.
                    if self.training:
                        gate_bias = gate_bias.detach()
                    logits = torch.cat([logits[..., :3] + gate_bias, logits[..., 3:]], dim=-1)
        elif not torch.jit.is_tracing():
            self._last_clip_gate_logit = None
        if return_density:
            density = self._density_from_hidden(h_fused)
            if return_embed:
                return logits, shuffle_logits, h_fused, density
            return logits, shuffle_logits, density
        if return_embed:
            return logits, shuffle_logits, h_fused
        return logits, shuffle_logits

    def forward(self, features: torch.Tensor, return_density: bool = False):
        """Default forward is unchanged ([B, T, out_ch] logits only, ONNX contract).

        With return_density=True (training only, requires use_density_head=True)
        returns (logits, density) where density is [B, T, 1] and >= 0.
        """
        if return_density:
            logits, _, density = self.forward_with_shuffle(features, return_density=True)
            return logits, density
        logits, _ = self.forward_with_shuffle(features)
        return logits

    def forward_with_aux(self, features: torch.Tensor):
        """Return (logits, density) for exp-089a training; never used by ONNX export."""
        return self.forward(features, return_density=True)

    @torch.no_grad()
    def forward_diagnostics(self, features: torch.Tensor) -> dict:
        """Eval-only decomposition returning pre/post shuffle_veto & gate_bias tensors (zero ONNX impact)."""
        h_fused = self.encode_sequence(features)
        raw_logits = self.head(self.head_drop(h_fused))
        shuf_ctx = F.avg_pool1d(h_fused.transpose(1, 2), kernel_size=31, stride=1, padding=15).transpose(1, 2)
        shuffle_logits = self.shuffle_head(shuf_ctx)
        shuffle_prob = torch.sigmoid(shuffle_logits)
        if self.shuffle_veto_scale > 0.0:
            veto = self.shuffle_veto_scale * F.relu(shuffle_prob - self.shuffle_veto_thresh)
            post_veto = torch.cat(
                [raw_logits[..., :1] - veto, raw_logits[..., 1:3] - 0.6 * veto, raw_logits[..., 3:]], dim=-1
            )
        else:
            veto = torch.zeros_like(shuffle_prob)
            post_veto = raw_logits
        clip_gate_logit, gate_prob = None, None
        gate_bias = torch.zeros((raw_logits.shape[0], 1, 1), device=raw_logits.device, dtype=raw_logits.dtype)
        final_logits = post_veto
        if self.global_gatekeeper and self.clip_gate_attn is not None and self.clip_gate_head is not None:
            attn_w = torch.softmax(self.clip_gate_attn(h_fused), dim=1)
            clip_gate_logit = self.clip_gate_head((h_fused * attn_w).sum(dim=1))
            gate_prob = torch.sigmoid(clip_gate_logit)
            if self.gate_bias_scale > 0.0:
                gate_bias = (
                    self.gate_bias_scale
                    * (-F.softplus(-clip_gate_logit.clamp(-3.5, 3.5)).clamp(max=3.5)).unsqueeze(1)
                )
                final_logits = torch.cat([post_veto[..., :3] + gate_bias, post_veto[..., 3:]], dim=-1)
        return {
            'raw_logits': raw_logits, 'post_veto_logits': post_veto, 'final_logits': final_logits,
            'shuffle_logits': shuffle_logits, 'shuffle_prob': shuffle_prob, 'veto': veto,
            'clip_gate_logit': clip_gate_logit, 'gate_prob': gate_prob, 'gate_bias': gate_bias,
        }



class _ModernTcnBlock(nn.Module):
    """Unpatched Compact ModernTCN / ConvNeXt-1D residual block (ONNX opset-17 native, T>=1 safe)."""

    def __init__(
        self,
        hidden: int,
        kernel_size: int = 7,
        dilation: int = 1,
        ffn_ratio: int = 2,
        dropout: float = 0.20,
        layer_scale_init: float = 0.10,
    ):
        super().__init__()
        if kernel_size % 2 != 1 or kernel_size < 3:
            raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}")
        pad = ((kernel_size - 1) // 2) * int(dilation)
        self.dwconv = nn.Conv1d(
            hidden,
            hidden,
            kernel_size=int(kernel_size),
            padding=pad,
            dilation=int(dilation),
            groups=hidden,
        )
        self.norm = nn.LayerNorm(hidden)
        ffn_dim = max(hidden, int(hidden * ffn_ratio))
        self.pw1 = nn.Linear(hidden, ffn_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.pw2 = nn.Linear(ffn_dim, hidden)
        self.layer_scale = nn.Parameter(torch.full((hidden,), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.pw2(self.drop(self.act(self.pw1(h))))
        return x + h * self.layer_scale


class StudioModernTcn(nn.Module):
    """ONNX-17 Compact ModernTCN Studio backbone (P=1, shared D, optional 1-layer Bi-GRU top head)."""

    def __init__(
        self,
        in_ch: int = NUM_CHANNELS,
        out_ch: int = NUM_OUTPUTS,
        hidden: int = 64,
        kernel_size: int = 7,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        ffn_ratio: int = 2,
        use_top_gru: bool = False,
        shuffle_veto_scale: float = 0.0,
        shuffle_veto_thresh: float = 0.50,
        head_dropout: float = 0.25,
        mask_ch19: bool = False,
        mask_wrist_y: bool = False,
        mask_extra24: bool = False,
        global_gatekeeper: bool = False,
        gate_bias_scale: float = 0.0,
        studio_tslib_enhance: bool = False,
        use_density_head: bool = False,
    ):
        super().__init__()
        if hidden < 8 or (hidden % 2) != 0:
            raise ValueError(f"hidden must be an even integer >= 8, got {hidden}")
        self.register_buffer("norm_mean", torch.zeros(in_ch))
        self.register_buffer("norm_std", torch.ones(in_ch))
        ch_mask = torch.ones(in_ch)
        if mask_ch19 and in_ch >= 20:
            ch_mask[19] = 0.0
        if mask_wrist_y and in_ch >= 22:
            ch_mask[20] = 0.0
            ch_mask[21] = 0.0
        if mask_extra24 and in_ch >= 24:
            ch_mask[22] = 0.0
            ch_mask[23] = 0.0
        self.register_buffer("channel_mask", ch_mask)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(d) for d in dilations)
        self.ffn_ratio = int(ffn_ratio)
        self.use_top_gru = bool(use_top_gru)
        self.shuffle_veto_scale = float(shuffle_veto_scale)
        self.shuffle_veto_thresh = float(shuffle_veto_thresh)
        self.global_gatekeeper = bool(global_gatekeeper)
        self.gate_bias_scale = float(gate_bias_scale)
        self.studio_tslib_enhance = bool(studio_tslib_enhance)
        self._last_raw_logits = None
        self._last_clip_gate_logit = None

        block_drop = min(0.25, max(0.05, float(head_dropout) * 0.5))
        self.stem = nn.Linear(in_ch + 30, hidden)
        self.stem_norm = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList(
            _ModernTcnBlock(
                hidden=hidden,
                kernel_size=self.kernel_size,
                dilation=d,
                ffn_ratio=self.ffn_ratio,
                dropout=block_drop,
            )
            for d in self.dilations
        )
        if self.use_top_gru:
            self.top_gru = nn.GRU(
                hidden,
                hidden // 2,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.top_gru_scale = nn.Parameter(torch.full((hidden,), 0.25))
        else:
            self.top_gru = None
            self.top_gru_scale = None
        self.out_norm = nn.LayerNorm(hidden)
        self.head_drop = nn.Dropout(float(head_dropout))
        self.head = nn.Linear(hidden, out_ch)

        shuf_mid = max(8, hidden // 2)
        self.shuffle_head = nn.Sequential(
            nn.Linear(hidden, shuf_mid),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(shuf_mid, 1),
        )
        if self.global_gatekeeper:
            gate_mid = max(8, hidden // 2)
            self.clip_gate_attn = nn.Linear(hidden, 1)
            self.clip_gate_head = nn.Sequential(
                nn.Linear(hidden, gate_mid),
                nn.SiLU(),
                nn.Dropout(0.45),
                nn.Linear(gate_mid, 1),
            )
        else:
            self.clip_gate_attn = None
            self.clip_gate_head = None
        if self.studio_tslib_enhance:
            self.tslib_enhancer = TslibStudioEnhancer(
                in_ch=in_ch, hidden=hidden, dropout=min(0.30, float(head_dropout)),
            )
        else:
            self.tslib_enhancer = None
        # exp-089a auxiliary 1D density head (training-only, default OFF so
        # legacy StudioModernTcn state-dicts load strict with zero extra
        # keys). Default forward() never uses it, so ONNX export strips it.
        self.use_density_head = bool(use_density_head)
        if self.use_density_head:
            self.density_head = nn.Linear(hidden, 1)
            nn.init.normal_(self.density_head.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.density_head.bias, -3.0)
        else:
            self.density_head = None

    def encode_sequence(self, features: torch.Tensor) -> torch.Tensor:
        clean = torch.nan_to_num(features, nan=0.0, posinf=8.0, neginf=-8.0)
        normed = ((clean - self.norm_mean) / self.norm_std.clamp(min=1e-4)).clamp(-8.0, 8.0) * self.channel_mask
        coup = StudioMultiScaleGru._kinematic_coupling(normed, extended_lags=False)
        enriched = torch.cat([normed, coup], dim=-1)
        h = F.gelu(self.stem_norm(self.stem(enriched)))
        for block in self.blocks:
            h = block(h)
        if self.top_gru is not None and self.top_gru_scale is not None:
            g, _ = self.top_gru(h)
            h = h + g * self.top_gru_scale
        h = self.out_norm(h)
        if self.tslib_enhancer is not None:
            h = self.tslib_enhancer(normed, h)
        return h

    def _density_from_hidden(self, h_fused: torch.Tensor) -> torch.Tensor:
        """Non-negative per-frame jump density d_t >= 0, shape [B, T, 1] (exp-089a)."""
        if self.density_head is None:
            raise ValueError(
                'density output requested but use_density_head=False; '
                'construct StudioModernTcn(use_density_head=True) to enable it'
            )
        return F.softplus(self.density_head(h_fused))

    def forward_with_shuffle(self, features: torch.Tensor, return_embed: bool = False,
                             return_density: bool = False):
        h_fused = self.encode_sequence(features)
        raw_logits = self.head(self.head_drop(h_fused))
        if not torch.jit.is_tracing():
            self._last_raw_logits = raw_logits
        if self.shuffle_veto_scale > 0.0 or not torch.jit.is_tracing():
            shuf_ctx = F.avg_pool1d(h_fused.transpose(1, 2), kernel_size=31, stride=1, padding=15).transpose(1, 2)
            shuffle_logits = self.shuffle_head(shuf_ctx)
        else:
            shuffle_logits = torch.zeros_like(raw_logits[..., :1])
        if self.shuffle_veto_scale > 0.0:
            shuffle_prob = torch.sigmoid(shuffle_logits)
            veto_prob = shuffle_prob.detach() if self.training else shuffle_prob
            veto = self.shuffle_veto_scale * F.relu(veto_prob - self.shuffle_veto_thresh)
            logits = torch.cat([raw_logits[..., :1] - veto, raw_logits[..., 1:3] - 0.6 * veto, raw_logits[..., 3:]], dim=-1)
        else:
            logits = raw_logits
        if self.global_gatekeeper and self.clip_gate_attn is not None and self.clip_gate_head is not None:
            if not (self.gate_bias_scale <= 0.0 and torch.jit.is_tracing()):
                attn_weights = torch.softmax(self.clip_gate_attn(h_fused), dim=1)
                global_ctx = (h_fused * attn_weights).sum(dim=1)
                clip_gate_logit = self.clip_gate_head(global_ctx)
                if not torch.jit.is_tracing():
                    self._last_clip_gate_logit = clip_gate_logit
                if self.gate_bias_scale > 0.0:
                    gate_bias = (
                        self.gate_bias_scale
                        * (-F.softplus(-clip_gate_logit.clamp(-3.5, 3.5)).clamp(max=3.5)).unsqueeze(1)
                    )
                    if self.training:
                        gate_bias = gate_bias.detach()
                    logits = torch.cat([logits[..., :3] + gate_bias, logits[..., 3:]], dim=-1)
        elif not torch.jit.is_tracing():
            self._last_clip_gate_logit = None
        if return_density:
            density = self._density_from_hidden(h_fused)
            if return_embed:
                return logits, shuffle_logits, h_fused, density
            return logits, shuffle_logits, density
        if return_embed:
            return logits, shuffle_logits, h_fused
        return logits, shuffle_logits

    def forward(self, features: torch.Tensor, return_density: bool = False):
        """Default forward is unchanged ([B, T, out_ch] logits only, ONNX contract).

        With return_density=True (training only, requires use_density_head=True)
        returns (logits, density) where density is [B, T, 1] and >= 0.
        """
        if return_density:
            logits, _, density = self.forward_with_shuffle(features, return_density=True)
            return logits, density
        logits, _ = self.forward_with_shuffle(features)
        return logits

    def forward_with_aux(self, features: torch.Tensor):
        """Return (logits, density) for exp-089a training; never used by ONNX export."""
        return self.forward(features, return_density=True)

    @torch.no_grad()
    def forward_diagnostics(self, features: torch.Tensor) -> dict:
        h_fused = self.encode_sequence(features)
        raw_logits = self.head(self.head_drop(h_fused))
        shuf_ctx = F.avg_pool1d(h_fused.transpose(1, 2), kernel_size=31, stride=1, padding=15).transpose(1, 2)
        shuffle_logits = self.shuffle_head(shuf_ctx)
        shuffle_prob = torch.sigmoid(shuffle_logits)
        if self.shuffle_veto_scale > 0.0:
            veto = self.shuffle_veto_scale * F.relu(shuffle_prob - self.shuffle_veto_thresh)
            post_veto = torch.cat(
                [raw_logits[..., :1] - veto, raw_logits[..., 1:3] - 0.6 * veto, raw_logits[..., 3:]], dim=-1
            )
        else:
            veto = torch.zeros_like(shuffle_prob)
            post_veto = raw_logits
        clip_gate_logit, gate_prob = None, None
        gate_bias = torch.zeros((raw_logits.shape[0], 1, 1), device=raw_logits.device, dtype=raw_logits.dtype)
        final_logits = post_veto
        if self.global_gatekeeper and self.clip_gate_attn is not None and self.clip_gate_head is not None:
            attn_w = torch.softmax(self.clip_gate_attn(h_fused), dim=1)
            clip_gate_logit = self.clip_gate_head((h_fused * attn_w).sum(dim=1))
            gate_prob = torch.sigmoid(clip_gate_logit)
            if self.gate_bias_scale > 0.0:
                gate_bias = (
                    self.gate_bias_scale
                    * (-F.softplus(-clip_gate_logit.clamp(-3.5, 3.5)).clamp(max=3.5)).unsqueeze(1)
                )
                final_logits = torch.cat([post_veto[..., :3] + gate_bias, post_veto[..., 3:]], dim=-1)
        return {
            "raw_logits": raw_logits,
            "post_veto_logits": post_veto,
            "final_logits": final_logits,
            "shuffle_logits": shuffle_logits,
            "shuffle_prob": shuffle_prob,
            "veto": veto,
            "clip_gate_logit": clip_gate_logit,
            "gate_prob": gate_prob,
            "gate_bias": gate_bias,
        }


def unified_asymmetric_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    pos_weight: float = 3.0,
    gamma: float = 0.5,
    tversky_weight: float = 0.35,
    tversky_delta: float = 0.60,
    sample_weights: torch.Tensor | None = None,
    return_per_sample: bool = False,
):
    """Loss 1 of clean4: Asymmetric Unified Focal BCE + Soft Tversky (ch0..2 pos windows only; ch3 clean)."""
    f_loss, f_per_sample = event_peak_focal_loss(
        logits,
        targets,
        gamma=gamma,
        mask=mask,
        pos_weight=pos_weight,
        valley_weight=0.0,
        sample_weights=sample_weights,
        return_per_sample=True,
        gamma_pos=0.0,
    )
    tw = float(max(0.0, tversky_weight))
    if tw <= 0.0 or logits.numel() == 0 or logits.shape[-1] < 3:
        return (f_loss, f_per_sample) if return_per_sample else f_loss

    valid = torch.isfinite(logits[..., :3]) & torch.isfinite(targets[..., :3])
    if mask is not None:
        m_exp = mask.expand_as(logits[..., :3]) if mask.shape[-1] == 1 else mask[..., :3]
        valid = valid & torch.isfinite(m_exp) & (m_exp > 0)
    probs = torch.sigmoid(torch.where(valid, logits[..., :3], torch.zeros_like(logits[..., :3])).clamp(-30.0, 30.0))
    targs = torch.where(valid, targets[..., :3], torch.zeros_like(targets[..., :3])).clamp(0.0, 1.0)
    vf = valid.to(logits.dtype)
    p_m = probs * vf
    t_m = targs * vf
    tp = (p_m * t_m).sum(dim=(1, 2))
    fp = (p_m * (1.0 - t_m)).sum(dim=(1, 2))
    fn = ((1.0 - p_m) * t_m).sum(dim=(1, 2))
    has_pos = t_m.sum(dim=(1, 2)) > 0.5
    delta = min(max(float(tversky_delta), 0.1), 0.9)
    tversky = (tp + 1e-4) / (tp + delta * fn + (1.0 - delta) * fp + 1e-4)
    tv_per_sample = torch.where(has_pos, 1.0 - tversky, torch.zeros_like(tversky))
    w_pos = has_pos.to(logits.dtype)
    if sample_weights is not None:
        sw = torch.nan_to_num(sample_weights.to(device=logits.device, dtype=logits.dtype).view(-1), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        w_pos = w_pos * sw
    w_sum = w_pos.sum()
    if float(w_sum.detach().item()) <= 1e-6:
        tv_loss = _zero_loss(logits)
    else:
        tv_loss = (tv_per_sample * w_pos).sum() / w_sum.clamp(min=1e-6)
    total = f_loss + tw * tv_loss
    if return_per_sample:
        return total, f_per_sample + tw * tv_per_sample.detach()
    return total


def truncated_mse_smoothing_loss(
    logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    tau: float = 4.0,
    channels: int = 3,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Loss 2 of clean4: MS-TCN truncated temporal MSE smoothing strictly on ch0..channels-1 (never ch3)."""
    if logits.numel() == 0 or logits.ndim != 3 or logits.shape[1] < 2:
        return _zero_loss(logits)
    c = min(int(channels), logits.shape[-1])
    if c <= 0:
        return _zero_loss(logits)
    z = logits[..., :c]
    valid = torch.isfinite(z)
    if mask is not None:
        m_exp = mask.expand_as(z) if mask.shape[-1] == 1 else mask[..., :c]
        valid = valid & torch.isfinite(m_exp) & (m_exp > 0)
    pair_valid = valid[:, 1:, :] & valid[:, :-1, :]
    safe_z = torch.where(valid, z, torch.zeros_like(z)).clamp(-30.0, 30.0)
    log_p = F.logsigmoid(safe_z)
    diff = (log_p[:, 1:, :] - log_p[:, :-1, :]).clamp(-float(tau), float(tau))
    sq = diff.pow(2) * pair_valid.to(logits.dtype)
    if sample_weights is not None:
        sw = torch.nan_to_num(sample_weights.to(device=logits.device, dtype=logits.dtype).view(-1, 1, 1), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        w = pair_valid.to(logits.dtype) * sw
        denom = w.sum()
        if float(denom.detach().item()) <= 1e-6:
            return _zero_loss(logits)
        return (sq * sw).sum() / denom.clamp(min=1e-6)
    denom = pair_valid.to(logits.dtype).sum()
    if float(denom.detach().item()) <= 1e-6:
        return _zero_loss(logits)
    return sq.sum() / denom.clamp(min=1e-6)


def clip_topk_hard_negative_bce_loss(
    logits: torch.Tensor,
    frame_hn: torch.Tensor,
    mask: torch.Tensor | None = None,
    channels: int = 3,
    topk_frac: float = 0.10,
    sample_weights: torch.Tensor | None = None,
    margin: float | None = None,
) -> torch.Tensor:
    """Loss 3 of clean4: Unified clip-level Top-k hard-negative BCE (softplus) strictly on ch0..channels-1."""
    if logits.numel() == 0 or logits.ndim != 3:
        return _zero_loss(logits)
    c = min(int(channels), logits.shape[-1])
    if c <= 0:
        return _zero_loss(logits)
    z = logits[..., :c]
    hn = frame_hn > 0.5
    if hn.ndim == 2:
        hn = hn.unsqueeze(-1)
    hn_exp = hn.expand_as(z) if hn.shape[-1] == 1 else hn[..., :c]
    valid = torch.isfinite(z) & hn_exp
    if mask is not None:
        m_exp = mask.expand_as(z) if mask.shape[-1] == 1 else mask[..., :c]
        valid = valid & torch.isfinite(m_exp) & (m_exp > 0)
    if not bool(valid.any().item()):
        return _zero_loss(logits)

    safe_z = torch.where(valid, z, torch.full_like(z, -1e4)).clamp(-30.0, 30.0)
    # BCE with target=0 is exactly softplus(z); optional hinge margin stops clean negatives from depressing logits
    if margin is not None:
        margin_floor = F.softplus(torch.tensor(float(margin), device=z.device, dtype=z.dtype))
        per_elem_bce = F.relu(F.softplus(safe_z) - margin_floor)
    else:
        per_elem_bce = F.softplus(safe_z)
    bsz = z.shape[0]
    frac = min(max(float(topk_frac), 0.01), 1.0)
    clip_losses = []
    clip_weights = []
    sw_vec = None
    if sample_weights is not None:
        sw_vec = torch.nan_to_num(sample_weights.to(device=logits.device, dtype=logits.dtype).view(-1), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    for b in range(bsz):
        vb = valid[b]
        n_valid = int(vb.sum().item())
        if n_valid <= 0:
            continue
        w_b = float(sw_vec[b].item()) if sw_vec is not None else 1.0
        if w_b <= 0.0:
            continue
        vals = per_elem_bce[b][vb]
        k = max(1, int(round(n_valid * frac)))
        k = min(k, n_valid)
        topk_vals = torch.topk(vals, k=k, largest=True).values
        clip_losses.append(topk_vals.mean() * w_b)
        clip_weights.append(w_b)
    if not clip_losses:
        return _zero_loss(logits)
    denom = max(1e-6, float(sum(clip_weights)))
    return torch.stack(clip_losses).sum() / denom


def soft_count_huber_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    delta: float = 1.5,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Loss 4 of clean4: Smooth Huber alignment between integrated ch0 probability and target jump mass."""
    if logits.numel() == 0 or logits.ndim != 3:
        return _zero_loss(logits)
    z0 = logits[..., 0]
    y0 = targets[..., 0]
    valid = torch.isfinite(z0) & torch.isfinite(y0)
    if mask is not None:
        m0 = mask[..., 0] if mask.ndim == 3 else mask
        valid = valid & torch.isfinite(m0) & (m0 > 0)
    vf = valid.to(logits.dtype)
    n_valid = vf.sum(dim=1)
    has_valid = n_valid > 0.5
    if not bool(has_valid.any().item()):
        return _zero_loss(logits)
    p0 = torch.sigmoid(torch.where(valid, z0, torch.zeros_like(z0)).clamp(-30.0, 30.0)) * vf
    t0 = torch.where(valid, y0, torch.zeros_like(y0)).clamp(0.0, 1.0) * vf
    pred_mass = p0.sum(dim=1)
    gt_mass = t0.sum(dim=1)
    # Normalize to per-10-frame rate so Huber loss stays O(0.5-1.5) and balanced with focal/HN losses
    scale = n_valid.clamp(min=1.0) / 10.0
    err = F.huber_loss(pred_mass / scale, gt_mass / scale, reduction="none", delta=float(delta))
    w = has_valid.to(logits.dtype)
    if sample_weights is not None:
        sw = torch.nan_to_num(sample_weights.to(device=logits.device, dtype=logits.dtype).view(-1), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        w = w * sw
    denom = w.sum()
    if float(denom.detach().item()) <= 1e-6:
        return _zero_loss(logits)
    return (err * w).sum() / denom.clamp(min=1e-6)

def event_peak_focal_loss(logits, targets, gamma=1.5, mask=None, pos_weight=3.0, valley_weight=0.0,
                          sample_weights=None, return_per_sample=False, gamma_pos=None):
    """Stable soft-target focal BCE matching v18: pos_w on jump-peak channels 0..2, unit weight elsewhere."""
    if logits.shape != targets.shape:
        raise ValueError('logits and targets must have equal shapes')
    if logits.numel() == 0:
        z = _zero_loss(logits)
        if return_per_sample:
            return z, torch.zeros((logits.shape[0],), device=logits.device, dtype=logits.dtype)
        return z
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
        if ch >= 4:
            pos_w[3] = max(1.0, pw * 0.60)
    else:
        pos_w.fill_(pw)
    bce = F.binary_cross_entropy_with_logits(safe_logits, safe_targets, pos_weight=pos_w, reduction='none')
    probs = torch.sigmoid(safe_logits)
    pt = safe_targets * probs + (1.0 - safe_targets) * (1.0 - probs)
    gn = max(0.0, float(gamma))
    if gamma_pos is None:
        loss = (1.0 - pt).clamp(min=1e-4).pow(gn) * bce
    else:
        gp = max(0.0, float(gamma_pos))
        eff_gamma = safe_targets * gp + (1.0 - safe_targets) * gn
        loss = (1.0 - pt).clamp(min=1e-4).pow(eff_gamma) * bce
    ch_w = torch.ones(ch, device=logits.device, dtype=loss.dtype)
    if ch >= 4:
        ch_w[0:3] = 4.0
        ch_w[3] = 2.0
        if ch > 4:
            ch_w[4:] = 0.25
    elem_w = valid.to(loss.dtype) * ch_w
    vw = float(valley_weight)
    if vw > 0.0 and ch >= 3 and logits.ndim == 3 and logits.shape[1] >= 3:
        is_peak = (safe_targets[..., :3] >= 0.8).to(loss.dtype)
        near_peak = F.max_pool1d(is_peak.transpose(1, 2), kernel_size=9, stride=1, padding=4).transpose(1, 2) > 0.5
        is_valley = near_peak & (safe_targets[..., :3] <= 0.15)
        valley_boost = torch.ones_like(elem_w)
        valley_boost[..., :3] = torch.where(
            is_valley,
            torch.full_like(valley_boost[..., :3], 1.0 + vw),
            valley_boost[..., :3],
        )
        elem_w = elem_w * valley_boost
    per_sample = None
    if return_per_sample:
        if loss.ndim == 3:
            per_sample = (loss * elem_w).sum(dim=(1, 2)) / elem_w.sum(dim=(1, 2)).clamp(min=1e-6)
        else:
            per_sample = torch.full((loss.shape[0],), float(((loss * elem_w).sum() / elem_w.sum().clamp(min=1e-6)).item()),
                                    device=loss.device, dtype=loss.dtype)
    eff_w = elem_w
    if sample_weights is not None and loss.ndim == 3:
        sw = torch.nan_to_num(
            sample_weights.to(device=loss.device, dtype=loss.dtype).reshape(-1),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).clamp(min=0.0).view(-1, 1, 1)
        eff_w = elem_w * sw
    scalar_loss = (loss * eff_w).sum() / eff_w.sum().clamp(min=1e-6)
    if return_per_sample:
        return scalar_loss, per_sample.detach()
    return scalar_loss


def supervised_contrastive_loss(embed, frame_hn, mask=None, temperature=0.10):
    """Window-level Supervised Contrastive Loss (Khosla et al. 2020) separating positive skipping from hard negatives."""
    if embed.numel() == 0 or embed.ndim != 3 or embed.shape[0] < 2:
        return _zero_loss(embed)
    bsz = embed.shape[0]
    safe_e = torch.nan_to_num(embed, nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        valid = (torch.nan_to_num(mask, nan=0.0) > 0).to(dtype=safe_e.dtype)
        if valid.ndim == 2:
            valid = valid.unsqueeze(-1)
    else:
        valid = torch.ones((bsz, embed.shape[1], 1), device=embed.device, dtype=safe_e.dtype)
    denom = valid.sum(dim=1).clamp(min=1.0)
    pooled = (safe_e * valid).sum(dim=1) / denom
    z = F.normalize(pooled, dim=-1, eps=1e-6)
    hn_2d = frame_hn.squeeze(-1) if frame_hn.ndim == 3 else frame_hn
    hn_frac = (hn_2d.to(dtype=safe_e.dtype) * valid.squeeze(-1)).sum(dim=1) / denom.squeeze(-1)
    labels = (hn_frac >= 0.5).long()
    if int(labels.min().item()) == int(labels.max().item()):
        return _zero_loss(embed)
    temp = max(float(temperature), 1e-3)
    sim = torch.matmul(z, z.transpose(0, 1)) / temp
    eye = torch.eye(bsz, device=embed.device, dtype=torch.bool)
    sim_max = sim.masked_fill(eye, -1e4).max(dim=1, keepdim=True).values.detach()
    logits_sc = (sim - sim_max).clamp(-30.0, 30.0)
    exp_sim = torch.exp(logits_sc).masked_fill(eye, 0.0)
    log_prob = logits_sc - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-6))
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    pos_cnt = pos_mask.sum(dim=1)
    has_pos = pos_cnt > 0
    if not bool(has_pos.any()):
        return _zero_loss(embed)
    mean_log_prob_pos = (pos_mask.to(log_prob.dtype) * log_prob).sum(dim=1) / pos_cnt.clamp(min=1).to(log_prob.dtype)
    return (-mean_log_prob_pos[has_pos]).mean()


def group_dro_batch_weights(dro_q, group_ids, min_mult=0.25, max_mult=4.0):
    """Convert normalized Group DRO probability vector dro_q into bounded mean-1 batch sample weights."""
    num_groups = max(1, int(dro_q.numel()))
    mult = (dro_q * float(num_groups)).clamp(float(min_mult), float(max_mult))
    wb = mult[group_ids]
    return wb / wb.mean().clamp(min=1e-6)


def update_group_dro_weights(dro_q, group_ids, sample_losses, eta=0.05):
    """In-place exponentiated gradient ascent on Group DRO weights (Sagawa et al. 2020)."""
    step = float(eta)
    if step <= 0.0 or dro_q.numel() == 0 or group_ids.numel() == 0:
        return dro_q
    with torch.no_grad():
        safe_l = torch.nan_to_num(sample_losses.detach(), nan=0.0, posinf=5.0, neginf=0.0).clamp(0.0, 5.0)
        for g in torch.unique(group_ids):
            g_idx = int(g.item())
            if 0 <= g_idx < dro_q.numel():
                g_mean = safe_l[group_ids == g].mean()
                dro_q[g_idx] = dro_q[g_idx] * torch.exp((step * g_mean).clamp(-2.0, 2.0))
        dro_q.div_(dro_q.sum().clamp(min=1e-6))
    return dro_q


class SupConProjectionHead(nn.Module):
    """Training-only MLP projection head (H -> H -> proj_dim) discarded before ONNX export."""
    def __init__(self, in_dim: int, proj_dim: int = 32):
        super().__init__()
        in_d = max(1, int(in_dim))
        out_d = max(4, int(proj_dim))
        self.net = nn.Sequential(
            nn.Linear(in_d, in_d),
            nn.ReLU(),
            nn.Linear(in_d, out_d),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def update_swa_state(swa_state, src_state, swa_n: int):
    """Update running equal-weight SWA state_dict average (swa_n is 1-based snapshot count)."""
    n = max(1, int(swa_n))
    with torch.no_grad():
        if swa_state is None or n == 1:
            return {k: v.detach().clone() for k, v in src_state.items()}
        inv_n = 1.0 / float(n)
        for k, v in src_state.items():
            if v.is_floating_point():
                swa_state[k].add_(v.detach() - swa_state[k], alpha=inv_n)
            else:
                swa_state[k].copy_(v.detach())
        return swa_state


def average_state_dicts(states):
    """Return equal-weight average across a non-empty list of PyTorch state_dicts."""
    if not states:
        raise ValueError('states must be non-empty')
    avg = None
    for idx, st in enumerate(states, start=1):
        avg = update_swa_state(avg, st, idx)
    return avg


def export_jvx9(model, norm_mean, norm_std, out_path):
    """Write little-endian JVX9 header, schema, normalization and ordered weights."""
    mean = np.asarray(norm_mean, dtype='<f4')
    raw_std = np.asarray(norm_std, dtype='<f4')
    if mean.shape != (NUM_CHANNELS,) or raw_std.shape != (NUM_CHANNELS,):
        raise ValueError(f'normalization must have {NUM_CHANNELS} channels')
    if not (np.isfinite(mean).all() and np.isfinite(raw_std).all()):
        raise ValueError('normalization statistics must be finite')
    if int(model.in_ch) != NUM_CHANNELS:
        raise ValueError(f'LiveCausalJvx9 in_ch={model.in_ch} != NUM_CHANNELS={NUM_CHANNELS}')
    std = np.maximum(raw_std, 1e-4)
    layers = [model.stem, *model.dws3, *model.dws5, *model.pws, model.head]
    serialized = []
    for layer in layers:
        w = layer.weight.detach().cpu().numpy().astype('<f4')
        b = layer.bias.detach().cpu().numpy().astype('<f4')
        if not (np.isfinite(w).all() and np.isfinite(b).all()):
            raise ValueError('LiveCausalJvx9 contains non-finite weights or biases')
        serialized.append((w, b))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('wb') as f:
        f.write(b'JVX9')
        f.write(struct.pack('<HHHHH', 1, model.in_ch, model.out_ch, model.num_blocks, model.hidden))
        f.write(CHANNEL_SCHEMA_SHA256_PREFIX)
        f.write(mean.tobytes()); f.write(std.tobytes())
        for w, b in serialized:
            f.write(w.tobytes())
            f.write(b.tobytes())


def export_jvx10(model: LiveCausalJvx10, norm_mean, norm_std, out_path):
    """Write little-endian JV10 header (24 bytes), schema hash, normalization, and ordered layer weights."""
    mean = np.asarray(norm_mean, dtype='<f4')
    raw_std = np.asarray(norm_std, dtype='<f4')
    if mean.shape != (NUM_CHANNELS,) or raw_std.shape != (NUM_CHANNELS,):
        raise ValueError(f'normalization must have {NUM_CHANNELS} channels')
    if not (np.isfinite(mean).all() and np.isfinite(raw_std).all()):
        raise ValueError('normalization statistics must be finite')
    if int(model.in_ch) != NUM_CHANNELS:
        raise ValueError(f'LiveCausalJvx10 in_ch={model.in_ch} != NUM_CHANNELS={NUM_CHANNELS}')
    variant_code = LiveCausalJvx10.VARIANT_CODES[model.variant]
    std = np.maximum(raw_std, 1e-4)

    tensors = [
        model.stem.weight,
        model.stem.bias,
    ]
    for blk in model.blocks:
        tensors.extend([
            blk.rms_gamma,
            blk.conv.weight.reshape(model.hidden, 4),
            blk.conv.bias,
            blk.w_r.weight,
            blk.w_r.bias,
            blk.w_i.weight,
            blk.w_i.bias,
            blk.a_param,
            blk.w_out.weight,
            blk.w_out.bias,
        ])
    tensors.extend([
        model.final_rms_gamma,
        model.head.weight,
        model.head.bias,
    ])
    serialized = []
    for t in tensors:
        arr = t.detach().cpu().numpy().astype('<f4')
        if not np.isfinite(arr).all():
            raise ValueError('LiveCausalJvx10 contains non-finite weights or biases')
        serialized.append(arr)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('wb') as f:
        f.write(b'JV10')
        f.write(struct.pack('<HHHHHH', 1, variant_code, model.in_ch, model.out_ch, model.num_layers, model.hidden))
        f.write(CHANNEL_SCHEMA_SHA256_PREFIX)
        f.write(mean.tobytes())
        f.write(std.tobytes())
        for arr in serialized:
            f.write(arr.tobytes())


def count_calibration_loss(logits, targets, mask=None, sample_weights=None):
    """Soft Dice loss on jump-event channels (0..2) over positive windows only.
    Excludes all-zero negative windows to prevent eps/(S+eps)^2 gradient explosion near S->0
    and vanishing gradients on false positives.
    """
    if logits.numel() == 0:
        return _zero_loss(logits)
    ev_logits = logits[..., :3]
    ev_targets = targets[..., :3]
    valid = torch.isfinite(ev_logits) & torch.isfinite(ev_targets)
    if mask is not None:
        valid = valid & torch.isfinite(mask) & (mask > 0)
    probs = torch.sigmoid(torch.where(valid, ev_logits, torch.zeros_like(ev_logits)).clamp(-30, 30))
    safe_targets = torch.where(valid, ev_targets, torch.zeros_like(ev_targets)).clamp(0, 1)
    v = valid.to(probs.dtype)
    target_sum = (safe_targets * v).sum(dim=1)
    target_max = (safe_targets * v).max(dim=1).values
    pos_pair = (target_sum > 0.5) & (target_max >= 0.8)
    if not bool(pos_pair.any()):
        return _zero_loss(logits)
    inter = (probs * safe_targets * v).sum(dim=1)
    denom = (probs * v).sum(dim=1) + target_sum + 1e-4
    dice_loss = 1.0 - (2.0 * inter + 1e-4) / denom
    if sample_weights is not None:
        sw = torch.nan_to_num(
            sample_weights.to(device=logits.device, dtype=dice_loss.dtype).reshape(-1),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).clamp(min=0.0).view(-1, 1).expand_as(dice_loss)
        return (dice_loss[pos_pair] * sw[pos_pair]).sum() / sw[pos_pair].sum().clamp(min=1e-6)
    return dice_loss[pos_pair].mean()


def expected_count_loss(logits, targets, mask=None, beta=0.25):
    """[AI-19] Shift-invariant differentiable expected-count SmoothL1 loss on jump channels (0..2)
    over positive/active windows only so zero-jump windows never destabilize training.
    """
    if logits.numel() == 0:
        return _zero_loss(logits)
    ev_logits = logits[..., :3]
    ev_targets = targets[..., :3]
    valid = torch.isfinite(ev_logits) & torch.isfinite(ev_targets)
    if mask is not None:
        valid = valid & torch.isfinite(mask) & (mask > 0)
    probs = torch.sigmoid(torch.where(valid, ev_logits, torch.zeros_like(ev_logits)).clamp(-30.0, 30.0))
    safe_targets = torch.where(valid, ev_targets, torch.zeros_like(ev_targets)).clamp(0.0, 1.0)
    v = valid.to(probs.dtype)
    target_sum = (safe_targets * v).sum(dim=1)
    target_max = (safe_targets * v).max(dim=1).values
    pos_pair = (target_sum > 0.5) & (target_max >= 0.8)
    if not bool(pos_pair.any()):
        return _zero_loss(logits)
    pred_sum = (probs * v).sum(dim=1)
    denom = target_sum.clamp(min=1.0)
    pred_ratio = pred_sum / denom
    tgt_ratio = target_sum / denom
    return F.smooth_l1_loss(pred_ratio[pos_pair], tgt_ratio[pos_pair], beta=float(beta), reduction='mean')


def compute_density_ot_loss(density_pred, target_peaks, valid_mask, gt_counts,
                            count_weight=0.5, eps=1e-6, sample_weights=None,
                            return_components=False):
    """exp-089a 1D density-map + exact 1D CDF Wasserstein-1 (OT) count loss.

    Args:
        density_pred: [B, T] or [B, T, 1] non-negative per-frame density d_t
            (extra trailing channels are ignored, channel 0 is used).
        target_peaks: [B, T] / [B, T, 1] / [B, T, C] soft peak targets y_t
            (channel 0 when C > 1, matching the ch0 Gaussian peak target).
        valid_mask: [B, T] / [B, T, 1] / [B, T, C] mask m_t in [0, 1], or None.
        gt_counts: [B] ground-truth jump count N per sample/window.
        count_weight: relative balance of the count-integral term vs W1.
        eps: smoothing constant in the normalized distributions p and q.
        sample_weights: optional [B] per-sample weights (as in other losses).
        return_components: also return {'count': ..., 'w1': ...} detached floats
            (count = weighted mean over valid samples, w1 = weighted mean over
            positive samples only, 0.0 when the batch has no positives).

    Per sample, with Nhat = sum_t m_t d_t:
        count_err = |Nhat - N| / max(N, 1)      (negative N=0 => exactly Nhat)
        W1 (positives only) = (1 / sum_t m_t) * sum_t m_t |P_t - Q_t|
            p_t = (m_t d_t + eps) / sum_tau (m_tau d_tau + eps), P = cumsum(p)
            q_t = (m_t y_t + eps) / sum_tau (m_tau y_tau + eps), Q = cumsum(q)
    Total = count_weight * mean(count_err) + mean_{N>0}(W1). Negative videos
    get ONLY the count-integral penalty (no normalized CDF, no 0/0). Samples
    with no valid frames are excluded. Non-finite inputs are sanitized so
    loss and gradients stay finite. Exact closed form, O(T), no Sinkhorn.
    """
    if not np.isfinite(float(count_weight)) or float(count_weight) < 0.0:
        raise ValueError(f'count_weight must be finite and >= 0, got {count_weight}')
    if not np.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f'eps must be finite and > 0, got {eps}')

    def _to_1d(t, name):
        if t is None:
            return None
        t = torch.as_tensor(t) if not isinstance(t, torch.Tensor) else t
        if t.ndim == 3:
            t = t[..., 0]
        if t.ndim != 2:
            raise ValueError(f'{name} must be [B, T] or [B, T, C], got shape {tuple(t.shape)}')
        return t

    d = _to_1d(density_pred, 'density_pred')
    if d.numel() == 0:
        zero = _zero_loss(d.float()) if d.is_floating_point() else torch.tensor(0.0)
        return (zero, {'count': 0.0, 'w1': 0.0}) if return_components else zero
    dtype, device = d.dtype if d.is_floating_point() else torch.float32, d.device
    d = d.to(dtype=dtype)
    y = _to_1d(target_peaks, 'target_peaks').to(device=device, dtype=dtype)
    if y.shape != d.shape:
        raise ValueError(f'target_peaks shape {tuple(y.shape)} != density_pred shape {tuple(d.shape)}')
    if valid_mask is None:
        m = torch.ones_like(d)
    else:
        m = _to_1d(valid_mask, 'valid_mask').to(device=device, dtype=dtype)
        if m.shape != d.shape:
            raise ValueError(f'valid_mask shape {tuple(m.shape)} != density_pred shape {tuple(d.shape)}')
    gt = torch.as_tensor(gt_counts, device=device, dtype=dtype).reshape(-1) \
        if not isinstance(gt_counts, torch.Tensor) else gt_counts.to(device=device, dtype=dtype).reshape(-1)
    if gt.shape[0] != d.shape[0]:
        raise ValueError(f'gt_counts length {gt.shape[0]} != batch size {d.shape[0]}')

    # Sanitize: density/target/mask/count are all >= 0 by construction
    # (softplus head, Gaussian targets, binary mask); clamp guards direct calls.
    d_safe = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    y_safe = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    m_safe = torch.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
    gt_safe = torch.nan_to_num(gt, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)

    valid_len = m_safe.sum(dim=1)
    has_valid = valid_len > 0.5
    if sample_weights is not None:
        sw = torch.nan_to_num(
            sample_weights.to(device=device, dtype=dtype).reshape(-1),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).clamp(min=0.0)
        if sw.shape[0] != d.shape[0]:
            raise ValueError(f'sample_weights length {sw.shape[0]} != batch size {d.shape[0]}')
    else:
        sw = torch.ones(d.shape[0], device=device, dtype=dtype)
    w_all = sw * has_valid.to(dtype)
    if float(w_all.detach().sum().item()) <= 1e-6:
        zero = _zero_loss(d_safe)
        return (zero, {'count': 0.0, 'w1': 0.0}) if return_components else zero

    # Count-integral term (all valid samples; N=0 reduces to exactly Nhat).
    n_hat = (m_safe * d_safe).sum(dim=1)
    count_err = (n_hat - gt_safe).abs() / gt_safe.clamp(min=1.0)
    count_mean = (count_err * w_all).sum() / w_all.sum().clamp(min=1e-6)

    # Exact 1D CDF Wasserstein-1, positive videos only.
    pos = (gt_safe > 0.0) & has_valid
    w_pos = sw * pos.to(dtype)
    if float(w_pos.detach().sum().item()) > 1e-6:
        eps_f = float(eps)
        p_num = m_safe * d_safe + eps_f
        q_num = m_safe * y_safe + eps_f
        p = p_num / p_num.sum(dim=1, keepdim=True).clamp(min=1e-12)
        q = q_num / q_num.sum(dim=1, keepdim=True).clamp(min=1e-12)
        cdf_diff = (torch.cumsum(p, dim=1) - torch.cumsum(q, dim=1)).abs()
        w1_per = (m_safe * cdf_diff).sum(dim=1) / valid_len.clamp(min=1.0)
        w1_mean = (w1_per * w_pos).sum() / w_pos.sum().clamp(min=1e-6)
    else:
        w1_mean = _zero_loss(d_safe)

    total = float(count_weight) * count_mean + w1_mean
    if return_components:
        return total, {'count': float(count_mean.detach().item()),
                       'w1': float(w1_mean.detach().item())}
    return total


def distillation_loss(student_logits, teacher_probs, mask=None, temperature=2.0, teacher_mask=None):
    """Temperature-scaled Bernoulli KL distillation loss from Studio OOF soft probabilities."""
    if student_logits.numel() == 0 or teacher_probs is None or student_logits.shape != teacher_probs.shape:
        return _zero_loss(student_logits)
    temp = max(1.0, float(temperature))
    tp = teacher_probs.to(device=student_logits.device, dtype=student_logits.dtype)
    valid = torch.isfinite(student_logits) & torch.isfinite(tp)
    if mask is not None:
        m_dev = mask.to(device=student_logits.device)
        valid = valid & torch.isfinite(m_dev) & (m_dev > 0)
    if teacher_mask is not None:
        tm = teacher_mask.to(device=student_logits.device)
        valid = valid & torch.isfinite(tm) & (tm > 0.5)
    if not bool(valid.any()):
        return _zero_loss(student_logits)
    safe_s = torch.where(valid, student_logits, torch.zeros_like(student_logits)).clamp(-30.0, 30.0)
    safe_tp = torch.where(valid, tp, torch.full_like(student_logits, 0.5)).clamp(1e-5, 1.0 - 1e-5)
    t_logit = torch.logit(safe_tp)
    soft_t = torch.sigmoid(t_logit / temp)
    s_scaled = safe_s / temp
    bce = F.binary_cross_entropy_with_logits(s_scaled, soft_t, reduction='none')
    ent = -(soft_t * torch.log(soft_t.clamp(min=1e-6)) + (1.0 - soft_t) * torch.log((1.0 - soft_t).clamp(min=1e-6)))
    kl = (bce - ent).clamp(min=0.0) * (temp * temp)
    ch = student_logits.shape[-1]
    ch_w = torch.ones(ch, device=student_logits.device, dtype=kl.dtype)
    if ch >= 4:
        ch_w[0:3] = 4.0
        ch_w[3] = 2.0
        if ch > 4:
            ch_w[4:] = 0.25
    elem_w = valid.to(kl.dtype) * ch_w
    return (kl * elem_w).sum() / elem_w.sum().clamp(min=1e-6)


JGT_PEAK_MASS = 3.40  # Forensic-calibrated peak+shoulder mass (exp-061) after p3.detach() cured p3 notch


_VIDEO_EXT_RE = re.compile(r'\.(?:mp4|mov|mkv|avi|webm|m4v)$', re.IGNORECASE)


def normalize_video_stem(name: str) -> str:
    """Strip only known video file extensions so dot-containing stems (SnapVideo.app_*, SaveInta.com_*) never collide."""
    return _VIDEO_EXT_RE.sub('', Path(str(name)).name)


def load_jgt_distill_npz(npz_path, dataset_dir, tier1_boost=1.35):
    """Load JGT-v12.1 30Hz Teacher distillation archive with strict zero-leakage hold-out check.

    Auto-normalizes rate_<stem> to jumps/frame (supporting both verbatim JGT-v12.1A jumps/frame
    where sum(rate) ~= pred_count and jumps/sec where sum(rate)/30 ~= pred_count) and computes
    per-clip confidence weights boosting high-confidence TIER-1 Teacher clips.
    """
    npz_p = Path(npz_path)
    if not npz_p.is_file():
        raise FileNotFoundError(f'Missing JGT teacher distillation npz: {npz_p}')
    holdout_path = Path(dataset_dir) / 'manifest_holdout20.tsv'
    if not holdout_path.is_file():
        raise FileNotFoundError(f'Missing hold-out manifest for JGT leak guard: {holdout_path}')
    holdout_keys = set()
    for line in holdout_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        cols = line.strip().split('\t')
        if len(cols) >= 1:
            c0 = cols[0].strip()
            holdout_keys.add(c0)
            holdout_keys.add(normalize_video_stem(c0))
        if len(cols) >= 2:
            c1 = cols[1].strip()
            holdout_keys.add(c1)
            holdout_keys.add(normalize_video_stem(c1))

    out = {}
    t1_boost = max(1.0, float(tier1_boost))
    with np.load(npz_p, allow_pickle=False) as npz:
        files_set = set(npz.files)
        stems_list = []
        if 'stems' in files_set:
            stems_list = [str(s).strip() for s in npz['stems'].tolist() if str(s).strip()]
        rate_stems = [k[len('rate_'):] for k in npz.files if k.startswith('rate_')]
        all_stems = list(dict.fromkeys(stems_list + rate_stems))

        overlaps = sorted({
            s for s in all_stems
            if s in holdout_keys or normalize_video_stem(s) in holdout_keys
        })
        if overlaps:
            raise ValueError(f'Hold-out stem overlap detected in JGT teacher distill npz: {overlaps}')

        stem_to_idx = {s: idx for idx, s in enumerate(stems_list)}
        gt_arr = np.asarray(npz['gt_counts'], dtype=np.float32) if 'gt_counts' in files_set else None
        pred_arr = np.asarray(npz['pred_counts_vis'], dtype=np.float32) if 'pred_counts_vis' in files_set else None
        s0_arr = np.asarray(npz['stage0_probs'], dtype=np.float32) if 'stage0_probs' in files_set else None

        for stem in all_stems:
            rate_key = f'rate_{stem}'
            if rate_key not in files_set:
                continue
            rate_raw = np.nan_to_num(
                np.asarray(npz[rate_key], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            rate_raw = np.clip(rate_raw, 0.0, None)
            if rate_raw.ndim != 1 or len(rate_raw) == 0:
                continue

            idx = stem_to_idx.get(stem)
            gt_cnt = float(gt_arr[idx]) if (gt_arr is not None and idx is not None and idx < len(gt_arr)) else 0.0
            pred_cnt = float(pred_arr[idx]) if (pred_arr is not None and idx is not None and idx < len(pred_arr)) else 0.0
            s0_prob = float(s0_arr[idx]) if (s0_arr is not None and idx is not None and idx < len(s0_arr)) else 1.0

            # Auto-detect jumps/sec vs jumps/frame so integral sum(rate_per_frame) matches jump count
            raw_sum = float(rate_raw.sum())
            ref_cnt = pred_cnt if pred_cnt > 0.5 else gt_cnt
            if ref_cnt > 0.5 and abs((raw_sum / 30.0) - ref_cnt) < 0.5 * abs(raw_sum - ref_cnt):
                rate_pf = (rate_raw / 30.0).astype(np.float32)
            elif ref_cnt <= 0.5 and float(np.percentile(rate_raw, 90)) > 0.55:
                rate_pf = (rate_raw / 30.0).astype(np.float32)
            else:
                rate_pf = rate_raw.astype(np.float32)

            amask_key = f'amask_{stem}'
            has_amask = amask_key in files_set
            if has_amask:
                amask = np.nan_to_num(
                    np.asarray(npz[amask_key], dtype=np.float32), nan=1.0, posinf=1.0, neginf=0.0
                )
                amask = np.clip(amask, 0.0, 1.0)
            else:
                amask = np.full(len(rate_pf), -1.0, dtype=np.float32)

            ss_key = f'ss_gate_{stem}'
            has_ss_gate = ss_key in files_set
            if has_ss_gate:
                ss_gate = np.nan_to_num(
                    np.asarray(npz[ss_key], dtype=np.float32), nan=1.0, posinf=1.0, neginf=0.0
                )
                ss_gate = np.clip(ss_gate, 0.0, 1.0)
            else:
                ss_gate = np.full(len(rate_pf), -1.0, dtype=np.float32)

            t_min = min(len(rate_pf), len(amask), len(ss_gate))
            if t_min <= 0:
                continue

            clip_w = 1.0
            if gt_cnt > 0.5 and pred_cnt > 0.5:
                rel_err = abs(pred_cnt - gt_cnt) / max(gt_cnt, 1.0)
                if s0_prob >= 0.80 and rel_err <= 0.12:
                    clip_w = t1_boost
                elif rel_err > 0.25:
                    clip_w = 0.50
            elif s0_prob >= 0.80:
                clip_w = t1_boost
            if s0_prob < 0.50:
                clip_w *= 0.50

            canon = normalize_video_stem(stem)
            out[canon] = {
                'rate': rate_pf[:t_min].astype(np.float32),
                'amask': amask[:t_min].astype(np.float32),
                'ss_gate': ss_gate[:t_min].astype(np.float32),
                'has_amask': bool(has_amask),
                'has_ss_gate': bool(has_ss_gate),
                'weight': float(clip_w),
                'stage0_prob': float(s0_prob),
                'gt_count': int(round(gt_cnt)),
                'pred_count': float(pred_cnt),
            }
    return out


def align_jgt_teacher_to_record(jgt_entry, target_len):
    """Resample Teacher rate/amask/ss_gate onto target_len frames while conserving total jump integral."""
    t_dst = int(target_len)
    if jgt_entry is None or t_dst <= 0:
        empty = np.zeros(max(0, t_dst), dtype=np.float32)
        return empty, np.ones(max(0, t_dst), dtype=np.float32), np.ones(max(0, t_dst), dtype=np.float32)
    rate_src = np.nan_to_num(np.asarray(jgt_entry['rate'], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    amask_src = np.nan_to_num(np.asarray(jgt_entry['amask'], dtype=np.float32), nan=1.0, posinf=1.0, neginf=0.0)
    ss_src = np.nan_to_num(np.asarray(jgt_entry['ss_gate'], dtype=np.float32), nan=1.0, posinf=1.0, neginf=0.0)
    t_src = min(len(rate_src), len(amask_src), len(ss_src))
    if t_src <= 0:
        return (
            np.zeros(t_dst, dtype=np.float32),
            np.ones(t_dst, dtype=np.float32),
            np.ones(t_dst, dtype=np.float32),
        )
    has_amask = bool(jgt_entry.get('has_amask', True)) and (float(amask_src[:t_src].min()) >= 0.0)
    has_ss_gate = bool(jgt_entry.get('has_ss_gate', True)) and (float(ss_src[:t_src].min()) >= 0.0)
    rate_src = np.clip(rate_src[:t_src], 0.0, None)
    amask_src = np.clip(amask_src[:t_src], 0.0, 1.0) if has_amask else np.full(t_src, -1.0, dtype=np.float32)
    ss_src = np.clip(ss_src[:t_src], 0.0, 1.0) if has_ss_gate else np.full(t_src, -1.0, dtype=np.float32)
    if t_src == t_dst:
        return rate_src.copy(), amask_src.copy(), ss_src.copy()
    if t_src == 1:
        r_val = float(rate_src[0]) / float(t_dst)
        return (
            np.full(t_dst, r_val, dtype=np.float32),
            np.full(t_dst, float(amask_src[0]), dtype=np.float32),
            np.full(t_dst, float(ss_src[0]), dtype=np.float32),
        )
    x_src = np.linspace(0.0, 1.0, t_src, dtype=np.float64)
    x_dst = np.linspace(0.0, 1.0, t_dst, dtype=np.float64)
    rate_dst = np.interp(x_dst, x_src, rate_src).astype(np.float32)
    amask_dst = (
        np.clip(np.interp(x_dst, x_src, amask_src), 0.0, 1.0).astype(np.float32)
        if has_amask else np.full(t_dst, -1.0, dtype=np.float32)
    )
    ss_dst = (
        np.clip(np.interp(x_dst, x_src, ss_src), 0.0, 1.0).astype(np.float32)
        if has_ss_gate else np.full(t_dst, -1.0, dtype=np.float32)
    )
    # Conserve jump integral mass across FPS / length differences (e.g. 30Hz Teacher -> 60Hz video)
    src_mass = float(rate_src.sum())
    dst_mass = float(rate_dst.sum())
    if src_mass > 1e-6 and dst_mass > 1e-6:
        rate_dst = (rate_dst * (src_mass / dst_mass)).astype(np.float32)
    return rate_dst, amask_dst, ss_dst


def jgt_30hz_distillation_loss(
    student_logits,
    jgt_targets,
    mask=None,
    frame_hn=None,
    rate_weight=1.0,
    amask_weight=0.35,
    ss_veto_weight=0.40,
    window_sec=2.0,
    peak_mass=JGT_PEAK_MASS,
):
    """Physics-aligned 30Hz Teacher-to-Student multi-scale distillation loss.

    jgt_targets shape: [B, T, 4] = [rate_per_frame, amask, ss_gate, jgt_weight_mask].
    1) Multi-scale (1.0s, 2.0s, full-window) Huber count alignment between Student expected jump density
       (agg_student / peak_mass) and Teacher's integrated jump count.
    2) Active-session (ch3) & pause (amask==0) suppression supervision.
    3) Planted-foot side-swing (ss_gate < 0.70) peak suppression on ch0..2 only (preserves ch3).
    Strictly zero-masked on negative frames (frame_hn) and padded frames.
    """
    if (
        student_logits.numel() == 0
        or jgt_targets is None
        or student_logits.ndim != 3
        or jgt_targets.ndim != 3
        or student_logits.shape[:2] != jgt_targets.shape[:2]
        or jgt_targets.shape[-1] < 4
    ):
        return _zero_loss(student_logits)
    bsz, t_len, ch = student_logits.shape
    if t_len == 0:
        return _zero_loss(student_logits)

    jt = jgt_targets.to(device=student_logits.device, dtype=student_logits.dtype)
    jgt_w = torch.nan_to_num(jt[..., 3], nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    if mask is not None:
        m_2d = (mask.squeeze(-1) > 0) if mask.ndim == 3 else (mask > 0)
        jgt_w = torch.where(m_2d.to(student_logits.device), jgt_w, torch.zeros_like(jgt_w))
    if frame_hn is not None:
        hn_2d = frame_hn.squeeze(-1) if frame_hn.ndim == 3 else frame_hn
        hn_bool = (hn_2d > 0.5) if hn_2d.dtype != torch.bool else hn_2d
        jgt_w = torch.where(hn_bool.to(student_logits.device), torch.zeros_like(jgt_w), jgt_w)

    valid_jgt = jgt_w > 0.0
    if not bool(valid_jgt.any()):
        return _zero_loss(student_logits)

    safe_logits = torch.nan_to_num(student_logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
    p0 = torch.sigmoid(safe_logits[..., 0])
    p3 = torch.sigmoid(safe_logits[..., 3]) if ch >= 4 else torch.ones_like(p0)
    ev_ch = min(3, ch)
    ev_max_p = torch.sigmoid(safe_logits[..., :ev_ch]).max(dim=-1).values

    valid_f = valid_jgt.to(safe_logits.dtype)
    total_loss = _zero_loss(student_logits)

    # 1. Multi-scale windowed jump-count distillation
    rw = max(0.0, float(rate_weight))
    if rw > 0.0:
        pm = max(0.5, float(peak_mass))
        # Detach p3 so rate-integral alignment never carves a negative logit notch into ch3 at jump peaks
        s_rate = (p0 * (0.35 + 0.65 * p3.detach())) / pm
        t_rate = torch.nan_to_num(jt[..., 0], nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 2.0)

        scale_terms = []
        win_s = max(0.5, float(window_sec))
        k_coarse = min(t_len, max(5, int(round(win_s * 30.0))))
        k_fine = min(t_len, max(5, int(round(0.5 * win_s * 30.0))))
        for k_win in (k_fine, k_coarse):
            if t_len >= k_win:
                st = max(1, k_win // 2)
                s_cnt = F.avg_pool1d((s_rate * valid_f).unsqueeze(1), k_win, stride=st).squeeze(1) * float(k_win)
                t_cnt = F.avg_pool1d((t_rate * valid_f).unsqueeze(1), k_win, stride=st).squeeze(1) * float(k_win)
                w_win = F.avg_pool1d(jgt_w.unsqueeze(1), k_win, stride=st).squeeze(1)
                v_frac = F.avg_pool1d(valid_f.unsqueeze(1), k_win, stride=st).squeeze(1)
                keep = (v_frac >= 0.5) & (w_win > 1e-6)
                if bool(keep.any()):
                    huber = F.smooth_l1_loss(s_cnt, t_cnt, beta=0.35, reduction='none') / max(float(k_win) / 30.0, 0.5)
                    eff_w = w_win[keep]
                    scale_terms.append((huber[keep] * eff_w).sum() / eff_w.sum().clamp(min=1e-6))

        # Full-window count integral alignment (normalized per second)
        win_valid_len = valid_f.sum(dim=1)
        win_w = (jgt_w * valid_f).sum(dim=1) / win_valid_len.clamp(min=1.0)
        has_full = (win_valid_len >= 5.0) & (win_w > 1e-6)
        if bool(has_full.any()):
            s_full = (s_rate * valid_f).sum(dim=1)
            t_full = (t_rate * valid_f).sum(dim=1)
            dur_s = (win_valid_len / 30.0).clamp(min=0.5)
            h_full = F.smooth_l1_loss(s_full / dur_s, t_full / dur_s, beta=0.35, reduction='none')
            eff_fw = win_w[has_full]
            scale_terms.append((h_full[has_full] * eff_fw).sum() / eff_fw.sum().clamp(min=1e-6))

        if scale_terms:
            total_loss = total_loss + rw * (sum(scale_terms) / float(len(scale_terms)))

    # 2. Active-session (ch3) & pause (amask==0) supervision (strictly guarded when amask is absent: sentinel < 0)
    aw = max(0.0, float(amask_weight))
    if aw > 0.0:
        amask_raw = jt[..., 1]
        amask_present = torch.isfinite(amask_raw) & (amask_raw >= 0.0)
        am_w = jgt_w * amask_present.to(jgt_w.dtype)
        if float(am_w.sum().item()) > 1e-6:
            amask = torch.nan_to_num(amask_raw, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            am_loss = _zero_loss(student_logits)
            if ch >= 4:
                am_tgt = amask * 0.90 + 0.05
                ch3_bce = F.binary_cross_entropy_with_logits(safe_logits[..., 3], am_tgt, reduction='none')
                am_loss = am_loss + (ch3_bce * am_w).sum() / am_w.sum().clamp(min=1e-6)
            pause_w = am_w * (amask < 0.25).to(jgt_w.dtype)
            if float(pause_w.sum().item()) > 1e-6:
                pause_ev = F.relu(ev_max_p - 0.08).pow(2)
                am_loss = am_loss + 1.5 * ((pause_ev * pause_w).sum() / pause_w.sum().clamp(min=1e-6))
            total_loss = total_loss + aw * am_loss

    # 3. Planted-foot side-swing zero-gate supervision (strictly guarded when ss_gate is absent: sentinel < 0)
    sw = max(0.0, float(ss_veto_weight))
    if sw > 0.0:
        ss_raw = jt[..., 2]
        ss_present = torch.isfinite(ss_raw) & (ss_raw >= 0.0)
        ss_gate = torch.nan_to_num(ss_raw, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        ss_pen = (1.0 - ss_gate).clamp(0.0, 1.0)
        ss_w = jgt_w * ss_present.to(jgt_w.dtype) * (ss_gate < 0.70).to(jgt_w.dtype) * ss_pen
        if float(ss_w.sum().item()) > 1e-6:
            ss_ev = F.relu(ev_max_p - 0.10).pow(2)
            ss_loss = (ss_ev * ss_w).sum() / ss_w.sum().clamp(min=1e-6)
            total_loss = total_loss + sw * ss_loss

    return total_loss


def pause_boundary_suppression_loss(logits, targets, frame_hn=None, mask=None, sample_weights=None, suppress_ch3=False):
    """Suppress ch0..2 false peaks (and optionally ch3 active_session when suppress_ch3=True) on idle/pause frames inside positive windows."""
    if (
        logits.numel() == 0 or logits.ndim != 3 or logits.shape[-1] < 4
        or targets is None or targets.ndim != 3 or targets.shape[-1] < 4
    ):
        return _zero_loss(logits)
    safe_logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
    tgt = torch.nan_to_num(targets.to(logits.device), nan=0.0, posinf=1.0, neginf=0.0)
    if mask is not None:
        m_t = mask.to(logits.device)
        m_2d = m_t.squeeze(-1) if m_t.ndim == 3 else m_t
        valid = torch.isfinite(m_2d) & (m_2d > 0)
    else:
        valid = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
    has_pos_win = ((tgt[..., 0] >= 0.5) & valid).any(dim=1, keepdim=True)
    is_idle = tgt[..., 3] < 0.1
    if frame_hn is not None:
        hn_2d = frame_hn.squeeze(-1) if frame_hn.ndim == 3 else frame_hn
        hn_bool = (hn_2d > 0.5) if hn_2d.dtype != torch.bool else hn_2d
        is_idle = is_idle | hn_bool.to(logits.device)
    pause_m = has_pos_win & is_idle & valid
    if not bool(pause_m.any()):
        return _zero_loss(logits)
    pw = pause_m.to(safe_logits.dtype)
    if sample_weights is not None:
        sw = torch.nan_to_num(
            sample_weights.to(device=logits.device, dtype=safe_logits.dtype).reshape(-1),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).clamp(min=0.0).view(-1, 1)
        pw = pw * sw
        if not bool((pw > 0.0).any()):
            return _zero_loss(logits)
    denom = pw.sum().clamp(min=1e-6)
    ev_max_p = torch.sigmoid(safe_logits[..., :3]).max(dim=-1).values
    pause_ev = F.relu(ev_max_p - 0.08).pow(2)
    if bool(suppress_ch3):
        ch3_bce = F.binary_cross_entropy_with_logits(
            safe_logits[..., 3], torch.full_like(safe_logits[..., 3], 0.05), reduction='none'
        )
        return ((ch3_bce + 1.5 * pause_ev) * pw).sum() / denom
    return ((1.5 * pause_ev) * pw).sum() / denom


def run_masked_motion_ssl_pretrain(model, loader, device, epochs, mask_ratio, lr, weight_decay, mask_ch19=False):
    """Per-fold zero-leakage masked motion self-supervised pretraining on training windows only."""
    n_epochs = int(epochs)
    m_ratio = float(mask_ratio)
    if n_epochs <= 0 or m_ratio <= 0.0 or model is None or not hasattr(model, 'encode_sequence'):
        return 0.0
    enc_dim = int(model.head.in_features)
    in_ch = int(model.norm_mean.numel())
    recon_head = nn.Linear(enc_dim, in_ch).to(device)
    ssl_params = list(model.parameters()) + list(recon_head.parameters())
    ssl_opt = torch.optim.AdamW(ssl_params, lr=float(lr), weight_decay=float(weight_decay))
    ch_w = model.channel_mask.to(device=device, dtype=torch.float32).clone()
    if mask_ch19 and in_ch >= 20:
        ch_w[19] = 0.0
    clamped_ratio = min(max(m_ratio, 0.05), 0.85)
    final_mse = 0.0
    model.train()
    recon_head.train()
    for ep in range(n_epochs):
        ep_losses = []
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                xb = batch[0]
                mb = batch[1] if len(batch) >= 2 else torch.ones((xb.shape[0], xb.shape[1], 1), dtype=xb.dtype)
            else:
                xb = batch
                mb = torch.ones((xb.shape[0], xb.shape[1], 1), dtype=xb.dtype)
            xb = xb.to(device)
            mb = mb.to(device)
            if xb.numel() == 0 or xb.ndim != 3 or xb.shape[1] < 4:
                continue
            bsz, t_len, _ = xb.shape
            clean = torch.nan_to_num(xb, nan=0.0, posinf=8.0, neginf=-8.0)
            norm_target = ((clean - model.norm_mean) / model.norm_std.clamp(min=1e-4)).clamp(-8.0, 8.0) * model.channel_mask
            if mask_ch19 and in_ch >= 20:
                norm_target = norm_target.clone()
                norm_target[..., 19] = 0.0
            valid_2d = (mb.squeeze(-1) > 0.5) if mb.ndim == 3 else (mb > 0.5)
            ssl_mask = torch.zeros((bsz, t_len), dtype=torch.bool, device=device)
            for b in range(bsz):
                valid_len = int(valid_2d[b].sum().item())
                if valid_len < 4:
                    continue
                target_masked = max(4, int(round(valid_len * clamped_ratio)))
                max_span = min(10, valid_len)
                min_span = min(4, max_span)
                max_draws = max(1, (target_masked // max(1, min_span)) + 2)
                for _ in range(max_draws):
                    if int(ssl_mask[b].sum().item()) >= target_masked:
                        break
                    span = int(torch.randint(min_span, max_span + 1, (1,)).item())
                    start = int(torch.randint(0, valid_len - span + 1, (1,)).item())
                    ssl_mask[b, start:start + span] = True
                ssl_mask[b] &= valid_2d[b]
            if not bool(ssl_mask.any()):
                continue
            mean_fill = model.norm_mean.view(1, 1, -1).expand_as(clean)
            xb_masked = torch.where(ssl_mask.unsqueeze(-1), mean_fill, clean)
            h_enc = model.encode_sequence(xb_masked)
            pred = recon_head(h_enc)
            elem_mask = ssl_mask.unsqueeze(-1).to(pred.dtype) * ch_w.to(pred.dtype).view(1, 1, -1)
            denom = elem_mask.sum()
            if float(denom.item()) <= 0.0:
                continue
            sq_err = torch.nan_to_num((pred - norm_target.detach()).pow(2), nan=0.0, posinf=0.0, neginf=0.0)
            ssl_loss = (sq_err * elem_mask).sum() / denom.clamp(min=1.0)
            if not torch.isfinite(ssl_loss):
                continue
            ssl_opt.zero_grad()
            ssl_loss.backward()
            torch.nn.utils.clip_grad_norm_(ssl_params, 1.0)
            ssl_opt.step()
            ep_losses.append(float(ssl_loss.item()))
        if ep_losses:
            final_mse = sum(ep_losses) / len(ep_losses)
            if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == n_epochs:
                print(f"[v20] SSL pretrain epoch={ep + 1}/{n_epochs} mask_ratio={clamped_ratio:.2f} mse={final_mse:.4f}", flush=True)
    return final_mse


# ---------------------------------------------------------------------------
# exp-088a: count-constrained 1-iteration EM/DP pseudo-peak relabeling.
# Training-target-only (zero inference cost), default OFF: with
# em_relabel_blend=0.0 or no frozen OOF dir none of these helpers run and
# targets stay bit-identical to the heuristic builder. Static precomputation
# before epoch 1 only; validation records are never relabeled.
# ---------------------------------------------------------------------------

def select_count_constrained_peaks_dp(score_1d, target_count, min_gap_frames=3):
    """Exact 1D DP: select exactly K indices maximizing sum(score[t_i]).

    Constraint: 0 <= t_1 < t_2 < ... < t_K < T with t_{i+1} - t_i >=
    min_gap_frames. O(K*T) via a running prefix maximum of the previous DP
    row, so T=1500, K=300 is milliseconds on CPU. Ties resolve to the
    earliest indices (deterministic). Non-finite scores are sanitized
    (NaN/-Inf -> very negative, +Inf -> very positive) so exact-K selection
    never crashes on frozen OOF artifacts. K=0 returns an empty array;
    infeasible requests (T < (K-1)*min_gap_frames + 1) raise ValueError.
    """
    score = np.asarray(score_1d, dtype=np.float64)
    if score.ndim != 1:
        raise ValueError('score_1d must be one-dimensional')
    k_target = int(target_count)
    gap = int(min_gap_frames)
    if gap < 1:
        raise ValueError('min_gap_frames must be >= 1')
    if k_target < 0:
        raise ValueError('target_count must be >= 0')
    t_len = len(score)
    if k_target == 0:
        return np.empty(0, dtype=np.int64)
    if t_len < (k_target - 1) * gap + 1:
        raise ValueError(
            f'infeasible exact-{k_target} selection: T={t_len} < '
            f'(K-1)*min_gap_frames+1={(k_target - 1) * gap + 1}')
    s = np.nan_to_num(score, nan=-1e18, posinf=1e18, neginf=-1e18)
    # f_prev[t] = best total selecting k-1 peaks with the (k-1)-th peak at t.
    f_prev = s.copy()
    parents = []  # parents[k-2][t] = index of (k-1)-th peak when k-th is at t
    for k in range(2, k_target + 1):
        pref_val = np.maximum.accumulate(f_prev)
        # Earliest argmax prefix: record positions where the prefix max grows.
        rec = np.empty(t_len, dtype=bool)
        rec[0] = True
        rec[1:] = f_prev[1:] > pref_val[:-1]
        rec_pos = np.flatnonzero(rec)
        pref_arg = rec_pos[np.searchsorted(rec_pos, np.arange(t_len), side='right') - 1]
        f_cur = np.full(t_len, -np.inf, dtype=np.float64)
        parent = np.full(t_len, -1, dtype=np.int64)
        lo = (k - 1) * gap  # earliest feasible position of the k-th peak
        # f_cur[t] = s[t] + max_{u <= t-gap} f_prev[u]
        f_cur[lo:] = s[lo:] + pref_val[lo - gap:t_len - gap]
        parent[lo:] = pref_arg[lo - gap:t_len - gap]
        parents.append(parent)
        f_prev = f_cur
    last = int(np.argmax(f_prev))  # first maximum -> earliest last peak on ties
    peaks = [last]
    for parent in reversed(parents):
        last = int(parent[last])
        peaks.append(last)
    return np.asarray(peaks[::-1], dtype=np.int64)


def build_em_pseudo_peak_targets(feats, peak_indices, is_ijrc=False):
    """[T, NUM_OUTPUTS] soft targets for DP peaks, mirroring the heuristic builder.

    Same convention as build_count_calibrated_targets (train_v18.py): discrete
    Gaussian shoulders (-1, 0, +1) = (0.45, 1.0, 0.45) max-combined on ch0 plus
    bilateral ch1/ch2 (single alternating leg channel for IJRC), ch3 active
    envelope +-15 frames, kinematic primitive channels gated to active frames.
    """
    feats = np.asarray(feats, dtype=np.float32)
    t_len = len(feats)
    y = np.zeros((t_len, NUM_OUTPUTS), dtype=np.float32)
    for idx_p, p in enumerate(np.asarray(peak_indices, dtype=np.int64).tolist()):
        p = int(p)
        if not 0 <= p < t_len:
            continue
        for dt, val in ((-1, 0.45), (0, 1.0), (1, 0.45)):
            kk = p + dt
            if 0 <= kk < t_len:
                y[kk, 0] = max(y[kk, 0], val)
                if is_ijrc:
                    is_right = (feats[p, 4] > 0.0) if abs(feats[p, 4]) > 0.08 else ((idx_p % 2) == 0)
                    ch_lr = 2 if is_right else 1
                    y[kk, ch_lr] = max(y[kk, ch_lr], val)
                else:
                    y[kk, 1] = max(y[kk, 1], val)
                    y[kk, 2] = max(y[kk, 2], val)
        a0, a1 = max(0, p - 15), min(t_len, p + 16)
        y[a0:a1, 3] = 1.0
    active_mask = y[:, 3] > 0.5
    if active_mask.any():
        y[active_mask, 5] = 1.0
        y[active_mask, 9] = 1.0
        y[active_mask, 16] = 1.0
        cross_mask = active_mask & (feats[:, 11] < -0.10)
        y[cross_mask, 5] = 0.0
        y[cross_mask, 6] = 1.0
        hk_mask = active_mask & (np.maximum(feats[:, 5], feats[:, 6]) > 1.05)
        y[hk_mask, 9] = 0.0
        y[hk_mask, 11] = 1.0
    return y


def build_em_relabel_score(feats, oof_logits, is_ijrc=False, kinematic_alpha=0.25):
    """DP score in [0, 1]: (1-alpha)*OOF jump prob + alpha*kinematic prior.

    OOF probability uses the canonical aggregate_jump_scores aggregation.
    The kinematic prior is the freestyle_max_ank signal of the target builder
    (0.45*hip + 0.35*max_ank + 0.10*bilat_ank + 0.10*aud_mad*0.25),
    max-normalized per video to [0, 1] (monotonic, so peak ordering is
    preserved exactly; percentile clipping would saturate Gaussian shoulders
    into ties with the true peak). Non-positive signals map to zeros.
    alpha=0 is pure OOF, alpha=1 pure kinematic.
    """
    logits = np.asarray(oof_logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] < 4:
        raise ValueError('oof_logits must be [T, >=4]')
    logits = np.nan_to_num(logits, nan=-16.0, posinf=16.0, neginf=-16.0)
    oof_prob = aggregate_jump_scores(logits, bool(is_ijrc))
    f = np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0, posinf=8.0, neginf=-8.0)
    hip, l_ank, r_ank = f[:, 0], f[:, 2], f[:, 3]
    aud_mad = np.clip(f[:, 17], 0.0, 4.0)
    kin = (0.45 * hip + 0.35 * np.maximum(l_ank, r_ank)
           + 0.10 * 0.5 * (l_ank + r_ank) + 0.10 * aud_mad * 0.25)
    kin_max = float(kin.max()) if len(kin) else 0.0
    kin_norm = np.clip(kin / kin_max, 0.0, 1.0) if kin_max > 0.0 else np.zeros_like(kin)
    alpha = min(max(float(kinematic_alpha), 0.0), 1.0)
    return (1.0 - alpha) * np.clip(oof_prob, 0.0, 1.0) + alpha * kin_norm


def apply_em_relabel_to_targets(targets, rec, feats, oof_logits, blend=0.0,
                                kinematic_alpha=0.25, min_gap_frames=3, forbidden=None):
    """Blend heuristic targets toward exact-K DP pseudo-peaks, or fall back.

    Returns `targets` itself (bit-identical) when disabled (blend<=0), when
    gt_jumps == 0 (zero-jump absolute protection: negatives are never
    relabeled), when the OOF entry is missing or shape/length-mismatched, or
    when exact-K selection is infeasible or forced into a forbidden negative
    interval. Otherwise returns (1-blend)*original + blend*pseudo over all
    channels (blend=1.0 is full DP pseudo-peaks).
    """
    b = min(max(float(blend), 0.0), 1.0)
    gt = int(rec.get('gt_jumps', 0) or 0)
    if b <= 0.0 or gt <= 0 or oof_logits is None:
        return targets
    t_len = len(targets)
    feats_arr = np.asarray(feats)
    logits = np.asarray(oof_logits)
    gap = max(1, int(min_gap_frames))
    if (feats_arr.ndim != 2 or feats_arr.shape != (t_len, NUM_CHANNELS)
            or logits.ndim != 2 or logits.shape[0] != t_len or logits.shape[1] < 4
            or t_len < (gt - 1) * gap + 1):
        return targets
    is_ijrc = int(rec.get('is_ijrc') or 0) == 1
    score = build_em_relabel_score(feats_arr, logits, is_ijrc=is_ijrc,
                                   kinematic_alpha=kinematic_alpha)
    forb = None
    if forbidden is not None:
        forb_arr = np.asarray(forbidden, dtype=bool)
        if forb_arr.shape == (t_len,) and forb_arr.any():
            forb = forb_arr
            score = score.copy()
            score[forb] = -1e9  # DP avoids negative intervals unless forced
    try:
        peaks = select_count_constrained_peaks_dp(score, gt, min_gap_frames=gap)
    except ValueError:
        return targets
    if forb is not None and bool(forb[peaks].any()):
        return targets
    pseudo = build_em_pseudo_peak_targets(feats_arr, peaks, is_ijrc=is_ijrc)
    return ((1.0 - b) * np.asarray(targets, dtype=np.float32) + b * pseudo).astype(np.float32)


def load_em_relabel_oof_map(oof_dir):
    """Load frozen OOF logits {video_name: [T, NUM_OUTPUTS] float32} for exp-088a.

    Accepts a directory of oof_fold_*.npz shards (preferred; keys are base
    video names, values full-length Studio logits), a directory containing
    oof_studio_scores_v20.npz, or a single .npz file. Missing/corrupt sources
    warn and yield {} so training falls back to original targets. The first
    occurrence of a video wins (fold shards are disjoint by construction).
    """
    if not oof_dir:
        return {}
    path = Path(oof_dir)
    if path.is_file() and path.suffix == '.npz':
        files = [path]
    elif path.is_dir():
        files = sorted(path.glob('oof_fold_*.npz'))
        if not files and (path / 'oof_studio_scores_v20.npz').is_file():
            files = [path / 'oof_studio_scores_v20.npz']
    else:
        files = []
    if not files:
        print(f'[exp-088a] WARNING: no OOF npz found at {path}; '
              'EM relabeling disabled, original targets kept', flush=True)
        return {}
    out = {}
    for fp in files:
        try:
            with np.load(fp, allow_pickle=False) as z:
                for k in z.files:
                    if k not in out:
                        out[k] = np.asarray(z[k], dtype=np.float32)
        except Exception as exc:
            print(f'[exp-088a] WARNING: skipping unreadable OOF file {fp}: {exc}', flush=True)
    print(f'[exp-088a] Loaded frozen OOF logits for {len(out)} videos from {path}', flush=True)
    return out


def make_windows(records, length=192, stride=96, neg_intervals=None,
                 return_hard_neg=False, return_neg_frame_mask=False,
                 return_group_ids=False, groups_map=None,
                 teacher_probs_map=None, return_teacher_probs=False,
                 jgt_distill_map=None, return_jgt_targets=False, target_signal_mode='legacy_bilateral',
                 em_oof_logits_map=None, em_relabel_blend=0.0,
                 em_kinematic_alpha=0.25, em_min_gap_frames=3):
    xs, ys, ms, nfs, tps, tms, jgts, positive, hard_neg, gids = [], [], [], [], [], [], [], [], [], []
    group_vocab = {}
    em_enabled = bool(em_oof_logits_map) and float(em_relabel_blend) > 0.0
    em_eligible = em_relabeled = 0
    for rec in records:
        feats = np.nan_to_num(np.asarray(rec['feats'], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
        if feats.ndim != 2 or feats.shape[1] != NUM_CHANNELS or len(feats) == 0:
            continue
        is_zero_gt = int(rec.get('gt_jumps', 0)) == 0
        base_name = str(rec.get('name', '')).removesuffix('#mlkit')
        g_key = str((groups_map or {}).get(base_name, base_name))
        if g_key not in group_vocab:
            group_vocab[g_key] = len(group_vocab)
        rec_gid = group_vocab[g_key]
        forbidden = np.zeros(len(feats), dtype=bool)
        if neg_intervals:
            spans = neg_intervals.get(base_name)
            if spans and 'ts' in rec and len(rec['ts']) == len(feats):
                ts_ms = np.asarray(rec['ts'], dtype=np.float64)
                for start_ms, end_ms in spans:
                    in_span = (ts_ms >= float(start_ms)) & (ts_ms < float(end_ms))
                    forbidden |= in_span
        targets = np.nan_to_num(build_count_calibrated_targets({**rec, 'feats': feats, 'forbidden_centers': forbidden, 'target_signal_mode': target_signal_mode}), nan=0.0)
        if em_enabled and not is_zero_gt:
            # exp-088a 1-iter EM relabeling (train records only; zero-jump
            # records never reach here, missing OOF entries fall back cleanly).
            em_eligible += 1
            cand = em_oof_logits_map.get(str(rec.get('name', '')))
            if cand is None:
                cand = em_oof_logits_map.get(base_name)
            relabeled = apply_em_relabel_to_targets(
                targets, rec, feats, cand, blend=float(em_relabel_blend),
                kinematic_alpha=float(em_kinematic_alpha),
                min_gap_frames=int(em_min_gap_frames), forbidden=forbidden)
            if relabeled is not targets:
                em_relabeled += 1
            targets = relabeled
        targets[forbidden, :4] = 0.0
        neg_frames_rec = np.ones(len(feats), dtype=np.float32) if is_zero_gt else forbidden.astype(np.float32)
        t_rec = None
        if teacher_probs_map:
            rec_name = str(rec.get('name', ''))
            cand = teacher_probs_map.get(rec_name)
            if cand is None:
                cand = teacher_probs_map.get(base_name)
            if cand is not None:
                cand_arr = np.asarray(cand, dtype=np.float32)
                if cand_arr.shape == (len(feats), NUM_OUTPUTS):
                    t_rec = cand_arr
        # Strictly zero-contaminated JGT Teacher lookup: never attach Teacher targets to negative videos
        jgt_rec = None
        if jgt_distill_map and (not is_zero_gt):
            jgt_entry = jgt_distill_map.get(normalize_video_stem(base_name))
            if jgt_entry is None:
                jgt_entry = jgt_distill_map.get(base_name)
            if jgt_entry is not None:
                j_rate, j_amask, j_ss = align_jgt_teacher_to_record(jgt_entry, len(feats))
                j_w = (~forbidden).astype(np.float32) * float(jgt_entry.get('weight', 1.0))
                jgt_rec = np.stack([j_rate, j_amask, j_ss, j_w], axis=-1).astype(np.float32)
        for start in range(0, len(feats), stride):
            end = min(start + length, len(feats))
            x = np.zeros((length, NUM_CHANNELS), np.float32)
            y = np.zeros((length, NUM_OUTPUTS), np.float32)
            m = np.zeros((length, 1), np.float32)
            nf = np.zeros((length, 1), np.float32)
            tp = np.zeros((length, NUM_OUTPUTS), np.float32)
            tm = np.zeros((length, 1), np.float32)
            x[:end-start], y[:end-start] = feats[start:end], targets[start:end]
            m[:end-start, 0] = 1.0
            nf[:end-start, 0] = neg_frames_rec[start:end]
            if t_rec is not None:
                t_slice = t_rec[start:end]
                t_fin = np.isfinite(t_slice).all(axis=-1)
                tp[:end-start] = np.nan_to_num(t_slice, nan=0.0, posinf=1.0, neginf=0.0)
                tm[:end-start, 0] = t_fin.astype(np.float32)
            if return_jgt_targets:
                jg = np.zeros((length, 4), np.float32)
                jg[:, 1] = 1.0
                jg[:, 2] = 1.0
                if jgt_rec is not None:
                    jg[:end-start] = jgt_rec[start:end]
                jgts.append(jg)
            is_pos = bool((y[:, :3] > 0.5).any())
            has_forb = bool(forbidden[start:end].any())
            xs.append(x); ys.append(y); ms.append(m); nfs.append(nf)
            if return_teacher_probs:
                tps.append(tp); tms.append(tm)
            positive.append(is_pos)
            hard_neg.append(bool((is_zero_gt or has_forb) and not is_pos))
            gids.append(rec_gid)
    if em_enabled:
        print(f'[exp-088a] EM relabel blend={float(em_relabel_blend):.2f} '
              f'alpha={float(em_kinematic_alpha):.2f} gap={int(em_min_gap_frames)}: '
              f'{em_relabeled}/{em_eligible} positive train records relabeled '
              f'({em_eligible - em_relabeled} fallback to original targets)', flush=True)
    if not xs:
        out = [torch.empty(0, length, NUM_CHANNELS), torch.empty(0, length, NUM_OUTPUTS),
               torch.empty(0, length, 1), np.empty(0, bool)]
        if return_hard_neg:
            out.append(np.empty(0, bool))
        if return_neg_frame_mask:
            out.append(torch.empty(0, length, 1))
        if return_group_ids:
            out.append(np.empty(0, np.int64))
        if return_teacher_probs:
            out.append(torch.empty(0, length, NUM_OUTPUTS))
            out.append(torch.empty(0, length, 1))
        if return_jgt_targets:
            out.append(torch.empty(0, length, 4))
        return tuple(out)
    out = [torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)),
           torch.from_numpy(np.stack(ms)), np.asarray(positive)]
    if return_hard_neg:
        out.append(np.asarray(hard_neg))
    if return_neg_frame_mask:
        out.append(torch.from_numpy(np.stack(nfs)))
    if return_group_ids:
        out.append(np.asarray(gids, dtype=np.int64))
    if return_teacher_probs:
        out.append(torch.from_numpy(np.stack(tps)))
        out.append(torch.from_numpy(np.stack(tms)))
    if return_jgt_targets:
        out.append(torch.from_numpy(np.stack(jgts)))
    return tuple(out)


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


def min_checkpoint_epoch(epochs: int, warmup_epochs: int, jgt_warmup_epochs: int = 0) -> int:
    """Return 1-indexed minimum epoch eligible for best-val checkpointing."""
    ep = max(1, int(epochs))
    warm = min(max(0, int(warmup_epochs)), max(1, ep - 1))
    base_min = min(ep, max(1, warm + 6))
    jw = max(0, int(jgt_warmup_epochs))
    if jw > 0 and ep >= 50:
        return max(base_min, min(ep, max(jw + 10, 25)))
    if jw > 0 and ep >= jw + 10:
        return max(base_min, min(ep, jw + 10))
    return base_min



def apply_antifit_augment(
    xb: torch.Tensor,
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    feature_noise_std: float = 0.0,
    time_mask_prob: float = 0.0,
    time_mask_max_len: int = 10,
) -> torch.Tensor:
    """Apply optional scale-aware Gaussian feature jitter and mean-value SpecAugment temporal masking."""
    noise_s = float(feature_noise_std)
    mask_p = float(time_mask_prob)
    if noise_s <= 0.0 and mask_p <= 0.0:
        return xb
    if xb.numel() == 0:
        return xb
    out = xb.clone()
    if noise_s > 0.0:
        std_v = norm_std.to(device=out.device, dtype=out.dtype).clamp(min=1e-4).view(1, 1, -1)
        out = out + torch.randn_like(out) * (std_v * noise_s)
    bsz, t_len, _ = out.shape
    if mask_p > 0.0 and t_len >= 6:
        mean_v = norm_mean.to(device=out.device, dtype=out.dtype)
        max_span = min(max(3, int(time_mask_max_len)), max(3, t_len // 4))
        if max_span < t_len:
            apply_flags = torch.rand(bsz, device=out.device) < mask_p
            for b in range(bsz):
                if bool(apply_flags[b].item()):
                    span = int(torch.randint(3, max_span + 1, (1,)).item())
                    start = int(torch.randint(0, t_len - span + 1, (1,)).item())
                    out[b, start:start + span, :] = mean_v
    return out


def checkpoint_selection_score(
    val_mean: float,
    agg80: float,
    val_neg_max: float,
    val_neg_over50: float = 0.0,
    val_weight: float = 0.65,
    agg80_weight: float = 0.60,
    agg80_cap: float = 0.55,
    neg_max_weight: float = 0.60,
    neg_max_thresh: float = 0.70,
) -> float:
    """Higher-is-better OOF checkpoint score balancing capped peak readiness against negative leakage and val_loss."""
    neg_spike = max(0.0, float(val_neg_max) - float(neg_max_thresh))
    ready = float(agg80_weight) * min(float(agg80), float(agg80_cap))
    return ready - float(neg_max_weight) * neg_spike - 8.0 * float(val_neg_over50) - float(val_weight) * float(val_mean)


def fallback_checkpoint_score(
    val_mean: float,
    agg80: float,
    val_neg_max: float,
    val_neg_over50: float = 0.0,
    min_agg80: float = 0.25,
    val_weight: float = 0.65,
    agg80_weight: float = 0.60,
    agg80_cap: float = 0.55,
    neg_max_weight: float = 0.60,
    neg_max_thresh: float = 0.70,
) -> float:
    """Composite fallback score when agg80 < eff_min_agg80: preserves val_loss/neg_fp50 ranking with smooth shortfall penalty."""
    base = checkpoint_selection_score(
        val_mean, agg80, val_neg_max, val_neg_over50,
        val_weight=val_weight, agg80_weight=agg80_weight, agg80_cap=agg80_cap,
        neg_max_weight=neg_max_weight, neg_max_thresh=neg_max_thresh,
    )
    shortfall = max(0.0, float(min_agg80) - float(agg80))
    return base - 0.80 * shortfall


def apply_low_lift_positive_augment(
    xb: torch.Tensor,
    nf_mask: torch.Tensor,
    p_low_lift_aug: float = 0.0,
    scale_min: float = 0.55,
    scale_max: float = 0.90,
) -> torch.Tensor:
    """Attenuate vertical bounce deviation (ch0..3) on positive-only windows to break amplitude shortcut bias."""
    if float(p_low_lift_aug) <= 0.0 or xb.shape[0] == 0 or xb.shape[-1] < 4:
        return xb
    nf_2d = nf_mask.squeeze(-1) if nf_mask.ndim == 3 else nf_mask
    is_pos_win = nf_2d.max(dim=1).values < 0.5
    apply_mask = is_pos_win & (torch.rand(xb.shape[0], device=xb.device) < float(p_low_lift_aug))
    if not bool(apply_mask.any()):
        return xb
    out = xb.clone()
    scale = torch.empty((int(apply_mask.sum().item()), 1, 1), device=xb.device, dtype=xb.dtype).uniform_(
        float(scale_min), float(scale_max)
    )
    n_vert = 5 if out.shape[-1] >= 5 else 4
    seg = out[apply_mask, :, :n_vert]
    seg_mu = seg.mean(dim=1, keepdim=True)
    out[apply_mask, :, :n_vert] = seg_mu + (seg - seg_mu) * scale
    if out.shape[-1] >= 7:
        knee = out[apply_mask, :, 5:7]
        knee_mu = knee.mean(dim=1, keepdim=True)
        out[apply_mask, :, 5:7] = knee_mu + (knee - knee_mu) * scale
    return out


def apply_time_stretch_positive_augment(
    xb: torch.Tensor,
    yb: torch.Tensor,
    mb: torch.Tensor,
    nf_mask: torch.Tensor,
    p_time_stretch: float = 0.0,
    rate_min: float = 0.80,
    rate_max: float = 1.25,
):
    """Speed-warp positive-only windows by rate in [rate_min, rate_max] while preserving exact >=0.8 peak targets."""
    if float(p_time_stretch) <= 0.0 or xb.shape[0] == 0 or xb.shape[1] < 16:
        return xb, yb, mb, nf_mask
    nf_2d = nf_mask.squeeze(-1) if nf_mask.ndim == 3 else nf_mask
    is_pos_win = nf_2d.max(dim=1).values < 0.5
    apply_mask = is_pos_win & (torch.rand(xb.shape[0], device=xb.device) < float(p_time_stretch))
    if not bool(apply_mask.any()):
        return xb, yb, mb, nf_mask
    bsz, t_len, _ = xb.shape
    x_out = xb.clone()
    y_out = yb.clone()
    m_out = mb.clone()
    nf_out = nf_mask.clone()
    m_2d = mb.squeeze(-1) if mb.ndim == 3 else mb
    lo_r = max(0.50, float(rate_min))
    hi_r = max(lo_r, float(rate_max))
    for b in range(bsz):
        if not bool(apply_mask[b].item()):
            continue
        valid_len = int((m_2d[b] > 0.5).sum().item())
        if valid_len < 16:
            continue
        rate = float(torch.empty(1).uniform_(lo_r, hi_r).item())
        if abs(rate - 1.0) < 0.02:
            continue
        if rate < 1.0:
            src_span = min(valid_len, max(8, int(round(t_len * rate))))
            max_start = max(0, valid_len - src_span)
            start = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
            dst_len = min(t_len, max(8, int(round(src_span / rate))))
        else:
            start = 0
            src_span = valid_len
            dst_len = max(8, min(t_len, int(round(valid_len / rate))))
        if src_span < 8 or dst_len < 8:
            continue
        x_seg = xb[b:b + 1, start:start + src_span, :].transpose(1, 2)
        y_seg = yb[b:b + 1, start:start + src_span, :].transpose(1, 2)
        x_warp = F.interpolate(x_seg, size=dst_len, mode='linear', align_corners=False).transpose(1, 2)[0]
        y_warp = F.interpolate(y_seg, size=dst_len, mode='linear', align_corners=False).transpose(1, 2)[0]
        # Preserve sharp >=0.8 jump-event peaks on ch0..2 so speed compression never flattens peak targets
        y_src_ev = yb[b, start:start + src_span, :3]
        pk_coords = torch.nonzero(y_src_ev >= 0.90, as_tuple=False)
        if pk_coords.numel() > 0:
            src_t = pk_coords[:, 0].to(torch.float32)
            ch_idx = pk_coords[:, 1]
            dst_t = torch.round(src_t * float(dst_len - 1) / float(max(1, src_span - 1))).to(torch.long)
            dst_t = dst_t.clamp(0, dst_len - 1)
            src_vals = y_src_ev[pk_coords[:, 0], ch_idx]
            y_warp[dst_t, ch_idx] = torch.maximum(y_warp[dst_t, ch_idx], src_vals)
        x_out[b].zero_()
        y_out[b].zero_()
        m_out[b].zero_()
        nf_out[b].zero_()
        x_out[b, :dst_len] = x_warp
        y_out[b, :dst_len] = y_warp
        m_out[b, :dst_len] = 1.0
    return x_out, y_out, m_out, nf_out


FR_PARETO_THRESHOLDS = (0.45, 0.60, 0.70, 0.75, 0.80)
FR_TIER_NAMES = ('core_170', 'tier_3a_gold', 'tier_3b_silver', 'tier_3c_hard_neg')


def _fr_quantiles(arr: np.ndarray, include_mean: bool = False) -> dict:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return {'p50': 0.0, 'p95': 0.0, 'max': 0.0, **({'mean': 0.0} if include_mean else {})}
    out = {
        'p50': round(float(np.percentile(flat, 50)), 4),
        'p95': round(float(np.percentile(flat, 95)), 4),
        'max': round(float(np.max(flat)), 4),
    }
    if include_mean:
        out['mean'] = round(float(np.mean(flat)), 4)
    return out


def _fr_pearson_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    x, y = np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(b, dtype=np.float64).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 8 or float(np.std(x[ok])) < 1e-4 or float(np.std(y[ok])) < 1e-4:
        return None
    return round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 4)


def _fr_atomic_jsonl_append(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(payload, sort_keys=True) + '\n')
        fh.flush()
        os.fsync(fh.fileno())


def _fr_atomic_json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + '.tmp')
    with tmp_path.open('w', encoding='utf-8') as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + '\n')
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _fr_eval_val_pareto_and_gate(
    studio, val_records, neg_intervals, device, thresholds=FR_PARETO_THRESHOLDS,
    *, use_rust_ssot: bool = False, rust_module=None,
) -> dict:
    """Periodic full-session Pareto probe (including thr=0.75) + train-serve gate_prob check."""
    if studio is None or not val_records or not hasattr(studio, 'forward_diagnostics'):
        return {'evaluated': False}
    clean_recs = [r for r in apply_reviewed_zero_jump_overrides(val_records) if not str(r.get('name', '')).endswith('#mlkit')]
    if not clean_recs:
        return {'evaluated': False}
    per_rec, pos_g, neg_g, g_bias = [], [], [], []
    with torch.no_grad():
        for rec in clean_recs:
            feats = np.nan_to_num(np.asarray(rec['feats'], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
            ts, gt, is_ijrc = rec['ts'], int(rec.get('gt_jumps', 0)), bool(rec.get('is_ijrc', 0))
            base = str(rec['name']).removesuffix('#mlkit')
            s_agg, s_p0, s_logits = [], [], []
            for lo, hi in studio_session_ranges(ts, features=feats):
                if hi - lo < 3:
                    continue
                d = studio.forward_diagnostics(torch.from_numpy(feats[None, lo:hi, :]).to(device))
                fin = d['final_logits'][0].detach().cpu().numpy().astype(np.float32)
                s_agg.append((lo, hi, aggregate_jump_scores(fin, is_ijrc)))
                s_p0.append((lo, hi, 1.0 / (1.0 + np.exp(-np.clip(fin[:, 0], -16.0, 16.0)))))
                s_logits.append((lo, hi, fin))
                if d['gate_prob'] is not None:
                    (pos_g if gt > 0 else neg_g).append(float(d['gate_prob'].mean().item()))
                g_bias.append(float(d['gate_bias'].abs().mean().item()))
            per_rec.append((base, gt, is_ijrc, ts, feats, s_agg, s_p0, s_logits))

    def _score_grid(use_raw_p0: bool, thrs) -> dict:
        out = {}
        for thr in thrs:
            tot_gt = tot_pred = tot_abs = neg_fp = dead_pos = 0
            for base, gt, is_ijrc, ts, feats, s_agg, s_p0, s_logits in per_rec:
                peaks = []
                if use_rust_ssot and not use_raw_p0 and not is_ijrc:
                    for lo, hi, fin in s_logits:
                        dc = feats[lo:hi, 16] if feats.ndim == 2 and feats.shape[1] > 16 else None
                        loc = decode_offline_rust_ssot(
                            fin, ts[lo:hi], threshold=float(thr), min_distal_conf=0.30,
                            distal_conf=dc, rust_module=rust_module,
                        )
                        peaks.extend(lo + int(idx) for idx in loc)
                else:
                    for lo, hi, sc in (s_p0 if use_raw_p0 else s_agg):
                        acc, _ = decode_session_peaks(
                            sc, feats, ts, lo, hi, is_ijrc=is_ijrc, threshold=thr,
                            min_kinematic_lift=0.0, min_hip_lift=0.0, min_distal_conf=0.30,
                            min_wrist_activity=0.0, session_consensus=True,
                            candidate_peaks=standard_peak_candidates(sc, thr), consensus_fn=passes_peak_consensus_gate,
                        )
                        peaks.extend(acc)
                pred = len(peaks)
                tot_gt += gt; tot_pred += pred; tot_abs += abs(pred - gt)
                if gt >= 20 and pred == 0:
                    dead_pos += 1
                wins = (neg_intervals or {}).get(base, [])
                neg_fp += sum(1 for pk in peaks if any(s <= int(ts[pk]) < e for s, e in wins))
            strict = max(0.0, 100.0 * (1.0 - tot_abs / tot_gt)) if tot_gt else 100.0
            vol = max(0.0, 100.0 * (1.0 - abs(tot_pred - tot_gt) / tot_gt)) if tot_gt else 100.0
            out[f'{thr:.2f}'] = {'strict_acc': round(strict, 2), 'vol_acc': round(vol, 2), 'neg_fp': int(neg_fp), 'dead_pos_gt20': int(dead_pos)}
        return out

    return {
        'evaluated': True,
        'decoder_backend': 'rust_ssot' if use_rust_ssot else 'python_legacy',
        'thresholds': _score_grid(False, thresholds),
        'raw_p0_counterfactual': _score_grid(True, (0.75, 0.80)),
        'gate_prob_full_session_pos_p50': round(float(np.median(pos_g)), 4) if pos_g else None,
        'gate_prob_full_session_neg_p50': round(float(np.median(neg_g)), 4) if neg_g else None,
        'gate_bias_full_p95': round(float(np.percentile(g_bias, 95)), 4) if g_bias else 0.0,
    }


def _fr_build_alerts(*, scope: str, val_corr_p0_p3: float | None, val_p3_notch_delta: float | None,
                     val_p0_80: float, val_agg80: float, has_eligible_ckpt: bool, best_val: float,
                     min_val_seen: float, gate_bias_scale: float, gate_shift_abs: float | None,
                     gate_bias_shift_p95: float | None, dead_pos_count: int = 0, tier_weight_noop: bool = False) -> list[dict]:
    alerts = []
    if val_corr_p0_p3 is not None and val_corr_p0_p3 < -0.25:
        alerts.append({'code': 'PEAK_NOTCH_P3_ANTICOUPLED', 'severity': 'CRITICAL', 'scope': scope,
                       'metric': 'corr_p0_p3', 'value': round(float(val_corr_p0_p3), 4), 'threshold': -0.25,
                       'detail': f'p3_notch_delta={val_p3_notch_delta}, p0_80={val_p0_80:.3f} vs agg80={val_agg80:.3f}'})
    elif val_p3_notch_delta is not None and val_p3_notch_delta < -0.15 and (val_p0_80 - val_agg80) > 0.20:
        alerts.append({'code': 'PEAK_NOTCH_P3_ANTICOUPLED', 'severity': 'CRITICAL', 'scope': scope,
                       'metric': 'p3_notch_delta', 'value': round(float(val_p3_notch_delta), 4), 'threshold': -0.15,
                       'detail': f'p0_80={val_p0_80:.3f} vs agg80={val_agg80:.3f}'})
    drift = 100.0 * (best_val - min_val_seen) / max(min_val_seen, 1e-6) if (np.isfinite(best_val) and np.isfinite(min_val_seen) and min_val_seen > 0) else 0.0
    if (not has_eligible_ckpt) or drift > 15.0:
        alerts.append({'code': 'GOODHART_FALLBACK_SELECTOR', 'severity': 'CRITICAL' if (not has_eligible_ckpt) else 'WARN',
                       'scope': scope, 'metric': 'val_drift_pct', 'value': round(float(drift), 2), 'threshold': 15.0,
                       'detail': f'has_eligible_ckpt={has_eligible_ckpt}, best_val={best_val:.4f}, min_val={min_val_seen:.4f}'})
    if gate_shift_abs is not None and gate_shift_abs > 0.10:
        alerts.append({'code': 'GATE_TRAIN_SERVE_SHIFT', 'severity': 'CRITICAL' if gate_bias_scale > 0.0 else 'WARN',
                       'scope': scope, 'metric': 'gate_prob_train_serve_shift_abs', 'value': round(float(gate_shift_abs), 4),
                       'threshold': 0.10, 'detail': f'gate_bias_scale={gate_bias_scale:.2f}, gate_bias_p95={gate_bias_shift_p95}'})
    if dead_pos_count > 0:
        alerts.append({'code': 'DEAD_POSITIVE_COLLAPSE', 'severity': 'CRITICAL', 'scope': scope,
                       'metric': 'dead_pos_gt20', 'value': float(dead_pos_count), 'threshold': 0.0,
                       'detail': f'{dead_pos_count} positive videos (GT>=20) predicted 0 jumps at thr=0.45'})
    if tier_weight_noop:
        alerts.append({'code': 'EX_WEIGHTS_NOOP', 'severity': 'WARN', 'scope': scope,
                       'metric': 'observed_w_std', 'value': 0.0, 'threshold': 0.0001,
                       'detail': 'Configured multi-tier weights are not reflected in batch sample weights'})
    return alerts


def summarize_oof_video_diag(studio, rec: dict, neg_intervals: dict | None, fold_index: int) -> dict:
    """Extract pre/post veto & gate quantiles split by Pos-Active vs Neg-Video vs Pause-in-Pos."""
    feats = np.nan_to_num(np.asarray(rec['feats'], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
    ts, n = np.asarray(rec['ts'], dtype=np.float64), len(feats)
    gt, is_ijrc = int(rec.get('gt_jumps', 0)), bool(rec.get('is_ijrc', 0))
    base = str(rec['name']).removesuffix('#mlkit')
    raw_z = np.full((n, NUM_OUTPUTS), -16.0, dtype=np.float32)
    pv_z = np.full((n, NUM_OUTPUTS), -16.0, dtype=np.float32)
    fin_z = np.full((n, NUM_OUTPUTS), -16.0, dtype=np.float32)
    shuf_p, veto_m, gate_p, gate_b = np.zeros(n, np.float32), np.zeros(n, np.float32), np.full(n, np.nan, np.float32), np.zeros(n, np.float32)
    try:
        model_dev = next(studio.parameters()).device
    except StopIteration:
        model_dev = torch.device('cpu')
    with torch.no_grad():
        for lo, hi in studio_session_ranges(ts, features=feats):
            if hi - lo < 3:
                continue
            d = studio.forward_diagnostics(torch.from_numpy(feats[None, lo:hi, :]).to(model_dev))
            raw_z[lo:hi] = d['raw_logits'][0].detach().cpu().numpy()
            pv_z[lo:hi] = d['post_veto_logits'][0].detach().cpu().numpy()
            fin_z[lo:hi] = d['final_logits'][0].detach().cpu().numpy()
            shuf_p[lo:hi] = d['shuffle_prob'][0, :, 0].detach().cpu().numpy()
            veto_m[lo:hi] = d['veto'][0, :, 0].detach().cpu().numpy()
            if d['gate_prob'] is not None:
                gate_p[lo:hi] = float(d['gate_prob'].mean().item())
            gate_b[lo:hi] = float(d['gate_bias'].abs().mean().item())
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z.astype(np.float64), -16.0, 16.0)))
    p0_raw, p0_pv, p0_fin = sig(raw_z[:, 0]), sig(pv_z[:, 0]), sig(fin_z[:, 0])
    p12_raw, p12_fin = np.maximum(sig(raw_z[:, 1]), sig(raw_z[:, 2])), np.maximum(sig(fin_z[:, 1]), sig(fin_z[:, 2]))
    p3 = sig(fin_z[:, 3])
    agg = p12_fin * (0.30 + 0.70 * p3) if is_ijrc else p0_fin * (0.35 + 0.65 * p3)
    forb = np.zeros(n, dtype=bool)
    for s_ms, e_ms in (neg_intervals or {}).get(base, []):
        forb |= (ts >= float(s_ms)) & (ts < float(e_ms))

    def _sl(mask_b: np.ndarray) -> dict:
        idx = np.flatnonzero(mask_b)
        if idx.size == 0:
            return {'n_frames': 0}
        p0s, p3s = p0_fin[idx], p3[idx]
        pk, vl = p0s >= 0.50, p0s < 0.15
        p3_pk = round(float(np.median(p3s[pk])), 4) if pk.any() else None
        p3_vl = round(float(np.median(p3s[vl])), 4) if vl.any() else None
        return {
            'n_frames': int(idx.size), 'p0_raw': _fr_quantiles(p0_raw[idx]), 'p0_post_veto': _fr_quantiles(p0_pv[idx]),
            'p0': _fr_quantiles(p0s), 'p12_raw': _fr_quantiles(p12_raw[idx]), 'p12': _fr_quantiles(p12_fin[idx]),
            'p3': _fr_quantiles(p3s, include_mean=True), 'agg': _fr_quantiles(agg[idx]),
            'shuffle_prob': _fr_quantiles(shuf_p[idx], include_mean=True), 'veto_mag': _fr_quantiles(veto_m[idx]),
            'gate_prob': _fr_quantiles(gate_p[idx], include_mean=True), 'gate_bias_mag': _fr_quantiles(gate_b[idx]),
            'corr_p0_p3': _fr_pearson_corr(p0s, p3s), 'p3_at_peak_p50': p3_pk, 'p3_at_valley_p50': p3_vl,
            'p3_notch_delta': round(p3_pk - p3_vl, 4) if (p3_pk is not None and p3_vl is not None) else None,
        }

    if gt == 0:
        slices, vcls = {'neg_video': _sl(np.ones(n, dtype=bool))}, 'neg_video'
    else:
        slices = {'pos_active': _sl(~forb), **({'pause_in_pos': _sl(forb)} if forb.any() else {})}
        vcls = 'pos_with_pause' if forb.any() else 'pos_only'
    return {'filename': base, 'fold_index': int(fold_index), 'gt': gt, 'is_ijrc': is_ijrc, 'video_class': vcls, 'frames': n, 'slices': slices}


def train(records, epochs=1, batch_size=32, seed=42, device='cpu', val_records=None,
          count_loss_weight=0.15, neg_intervals=None, studio_only=False, live_only=False,
          lr=8e-4, pos_weight=3.0, focal_gamma=1.5,
          studio_arch='v20', use_ema=True, hard_neg_mult=2.5,
          warmup_epochs=5, margin_weight=0.4, shuffle_loss_weight=0.5,
          shuffle_veto_scale=3.0, shuffle_veto_thresh=0.50,
          weight_decay=2e-3, p_audio_dropout=0.35, p_ch19_drop=0.70, head_dropout=0.25,
          studio_hidden=48, feature_noise_std=0.0, time_mask_prob=0.0,
          p_wrist_y_drop=0.0, p_extra24_drop=0.0, p_low_lift_aug=0.0, ckpt_min_agg80=0.20,
          p_time_stretch=0.0, valley_weight=0.0, ohem_top_frac=0.0,
          groups_map=None, supcon_weight=0.0, supcon_temp=0.10, supcon_proj_dim=32,
          group_dro_eta=0.0, swa_start_frac=0.0, soup_top_k=0, low_lift_scale_min=0.55,
          expected_count_weight=0.0, global_gatekeeper=False, clip_gate_weight=0.35, gate_bias_scale=1.0,
          ssl_pretrain_epochs=0, ssl_mask_ratio=0.30,
          distill_alpha=0.0, distill_temp=2.0, teacher_probs_map=None,
          jgt_distill_map=None, jgt_distill_weight=0.0,
          jgt_distill_amask_weight=0.35, jgt_distill_ss_veto_weight=0.40, jgt_window_sec=2.0,
          jgt_warmup_epochs=0, jgt_peak_mass=JGT_PEAK_MASS,
          neg_lse_weight=0.0, neg_lse_beta=4.0, neg_lse_margin=-2.45, neg_lse_topk_frac=0.10,
          preveto_nlse_weight=0.0,
          shuf_fp_boost=0.0, pause_boundary_weight=0.0, pause_suppress_ch3=False, sample_win_weights=None,
          extra_loss_weighting=False, extra_max_windows=0, extra_neg_ratio=0.60, ckpt_max_epoch=0,
          studio_tslib_enhance=False, p_mag_warp=0.0, p_win_warp=0.0, live_tslib_aux_weight=0.0,
          focal_gamma_pos=None, ema_margin_weight=0.0, ema_margin_gap=1.20, ema_margin_momentum=0.95,
          ckpt_val_weight=0.65, ckpt_agg80_weight=0.60, ckpt_agg80_cap=0.55,
          ckpt_neg_max_weight=0.60, ckpt_neg_max_thresh=0.70,
          loss_mode='legacy', clean4_tversky_weight=0.35, clean4_tversky_delta=0.60,
          clean4_smooth_weight=0.15, clean4_smooth_tau=4.0,
          clean4_hn_weight=1.25, clean4_hn_topk_frac=0.10, clean4_hn_margin=None,
          clean4_count_weight=0.35, clean4_count_delta=1.5,
          live_arch='jvx9', live_hidden=48, live_layers=3,
          telemetry_dir=None, fold_index=None, win_tier_ids=None, win_tier_weights=None, target_signal_mode='legacy_bilateral',
          em_relabel_oof_dir=None, em_relabel_blend=0.0, em_kinematic_alpha=0.25, em_min_gap_frames=3,
          use_density_head=False, density_ot_weight=0.0, density_count_weight=0.5):
    if studio_only and live_only:
        raise ValueError('Cannot set both studio_only and live_only')
    if not np.isfinite(float(density_ot_weight)) or float(density_ot_weight) < 0.0:
        raise ValueError(f'density_ot_weight must be finite and >= 0, got {density_ot_weight}')
    if not np.isfinite(float(density_count_weight)) or float(density_count_weight) < 0.0:
        raise ValueError(f'density_count_weight must be finite and >= 0, got {density_count_weight}')
    # exp-089a: auxiliary density loss is active only when BOTH the head is
    # enabled and its weight is > 0; default OFF keeps training bit-identical.
    density_active = bool(use_density_head) and float(density_ot_weight) > 0.0
    if float(density_ot_weight) > 0.0 and not bool(use_density_head):
        print('[exp-089a] WARNING: density_ot_weight > 0 but use_density_head=False; '
              'density OT loss disabled', flush=True)
    if bool(use_density_head) and (live_only or studio_arch == 'v18'):
        raise ValueError(
            'use_density_head=True requires StudioMultiScaleGru or StudioModernTcn '
            f"(studio_arch v20/v21_glu/v22_moderntcn/v22_moderntcn_gru), "
            f"got studio_arch={studio_arch!r} live_only={live_only}"
        )
    if density_active:
        print(f'[exp-089a] density OT loss ON weight={float(density_ot_weight):.4f} '
              f'count_weight={float(density_count_weight):.4f}', flush=True)
    if not 0.0 <= float(em_relabel_blend) <= 1.0:
        raise ValueError(f'em_relabel_blend must be in [0.0, 1.0], got {em_relabel_blend}')
    if not 0.0 <= float(em_kinematic_alpha) <= 1.0:
        raise ValueError(f'em_kinematic_alpha must be in [0.0, 1.0], got {em_kinematic_alpha}')
    if int(em_min_gap_frames) < 1:
        raise ValueError(f'em_min_gap_frames must be >= 1, got {em_min_gap_frames}')
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_distill = (float(distill_alpha) > 0.0) and bool(teacher_probs_map)
    use_jgt = (float(jgt_distill_weight) > 0.0) and bool(jgt_distill_map)
    # exp-088a: strictly 1-iteration static relabeling of train targets from a
    # frozen prior OOF run, precomputed here before epoch 1. Default OFF
    # (blend=0.0 / no dir) loads nothing and leaves targets bit-identical.
    em_oof_map = None
    if float(em_relabel_blend) > 0.0:
        if em_relabel_oof_dir:
            em_oof_map = load_em_relabel_oof_map(em_relabel_oof_dir) or None
        else:
            print('[exp-088a] WARNING: em_relabel_blend > 0 but em_relabel_oof_dir '
                  'is None; original targets kept', flush=True)
    mw_res = make_windows(
        apply_reviewed_zero_jump_overrides(records),
        neg_intervals=neg_intervals, return_hard_neg=True, return_neg_frame_mask=True,
        return_group_ids=True, groups_map=groups_map,
        teacher_probs_map=teacher_probs_map if use_distill else None,
        return_teacher_probs=use_distill,
        jgt_distill_map=jgt_distill_map if use_jgt else None,
        return_jgt_targets=use_jgt,
        target_signal_mode=target_signal_mode,
        em_oof_logits_map=em_oof_map,
        em_relabel_blend=float(em_relabel_blend),
        em_kinematic_alpha=float(em_kinematic_alpha),
        em_min_gap_frames=int(em_min_gap_frames),
    )
    x_raw, y, m, positive, hard_neg, neg_frames, win_group_ids = mw_res[:7]
    _mw_idx = 7
    if use_distill:
        teacher_probs, teacher_mask = mw_res[_mw_idx], mw_res[_mw_idx + 1]
        _mw_idx += 2
    else:
        teacher_probs, teacher_mask = None, None
    jgt_targets = mw_res[_mw_idx] if use_jgt else None
    win_group_ids_t = torch.from_numpy(win_group_ids).long()
    _raw_win_w = sample_win_weights if sample_win_weights is not None else win_tier_weights
    if bool(extra_loss_weighting) and _raw_win_w is not None:
        if len(_raw_win_w) != len(x_raw):
            raise ValueError(
                f"[T2-12] window weight length mismatch: len(weights)={len(_raw_win_w)} != len(x_raw)={len(x_raw)}"
            )
        win_weights_t = torch.as_tensor(_raw_win_w, dtype=torch.float32)
    else:
        win_weights_t = None
    num_dro_groups = max(1, int(win_group_ids.max()) + 1) if len(win_group_ids) else 1
    dro_q = torch.ones(num_dro_groups, device=device, dtype=torch.float32) / float(num_dro_groups)
    if len(x_raw) == 0:
        raise ValueError('no nonempty training windows')
    valid_frames = x_raw[m.squeeze(-1) > 0]
    mean = valid_frames.mean(0)
    std = valid_frames.std(0).clamp(min=1e-4)
    mean_d, std_d = mean.to(device), std.to(device)
    if studio_only:
        live = None
    elif str(live_arch) == 'jvx10_rglru':
        live = LiveCausalJvx10(hidden=int(live_hidden), num_layers=int(live_layers), variant='rg_lru').to(device)
    elif str(live_arch) == 'jvx10_mingru':
        live = LiveCausalJvx10(hidden=int(live_hidden), num_layers=int(live_layers), variant='mingru').to(device)
    elif str(live_arch) == 'jvx9':
        live = LiveCausalJvx9().to(device)
    else:
        raise ValueError(
            f"[T2-02] unsupported live_arch={live_arch!r}; expected 'jvx9', 'jvx10_rglru', or 'jvx10_mingru'"
        )
    _w_desc = (
        f"weighted(min={float(win_weights_t.min()):.3f},mean={float(win_weights_t.mean()):.3f},max={float(win_weights_t.max()):.3f})"
        if win_weights_t is not None
        else "unweighted"
    )
    print(
        f"[T2-01] effective_config live_arch={live_arch} studio_arch={studio_arch} "
        f"windows={len(x_raw)} dro_groups={num_dro_groups} {_w_desc}",
        flush=True,
    )
    if live_only:
        studio = None
    elif studio_arch == 'v18':
        studio = StudioBiGruTcn(mean.numpy(), std.numpy()).to(device)
    elif studio_arch in ('v22_moderntcn', 'v22_moderntcn_gru'):
        hid = int(studio_hidden)
        if hid < 8 or (hid % 2) != 0:
            raise ValueError(f'studio_hidden must be an even integer >= 8, got {hid}')
        studio = StudioModernTcn(
            hidden=hid,
            use_top_gru=(studio_arch == 'v22_moderntcn_gru'),
            shuffle_veto_scale=shuffle_veto_scale,
            shuffle_veto_thresh=shuffle_veto_thresh,
            head_dropout=head_dropout,
            mask_ch19=(float(p_ch19_drop) >= 1.0),
            mask_wrist_y=(float(p_wrist_y_drop) >= 1.0),
            mask_extra24=(float(p_extra24_drop) >= 1.0),
            global_gatekeeper=bool(global_gatekeeper),
            gate_bias_scale=float(gate_bias_scale),
            studio_tslib_enhance=bool(studio_tslib_enhance),
            use_density_head=bool(use_density_head),
        ).to(device)
    else:
        hid = int(studio_hidden)
        if hid < 8 or (hid % 2) != 0:
            raise ValueError(f'studio_hidden must be an even integer >= 8, got {hid}')
        studio = StudioMultiScaleGru(
            hidden=hid,
            shuffle_veto_scale=shuffle_veto_scale,
            shuffle_veto_thresh=shuffle_veto_thresh,
            head_dropout=head_dropout,
            mask_ch19=(float(p_ch19_drop) >= 1.0),
            mask_wrist_y=(float(p_wrist_y_drop) >= 1.0),
            mask_extra24=(float(p_extra24_drop) >= 1.0),
            dilated_glu_tcn=(studio_arch == 'v21_glu'),
            global_gatekeeper=bool(global_gatekeeper),
            gate_bias_scale=float(gate_bias_scale),
            studio_tslib_enhance=bool(studio_tslib_enhance),
            use_density_head=bool(use_density_head),
        ).to(device)
    if studio is not None and studio_arch != 'v18' and hasattr(studio, 'norm_mean') and hasattr(studio, 'norm_std'):
        studio.norm_mean.copy_(mean_d)
        studio.norm_std.copy_(std_d)
    if studio is not None and studio_arch not in ('v18', 'v22_moderntcn', 'v22_moderntcn_gru'):
        if int(ssl_pretrain_epochs) > 0 and float(ssl_mask_ratio) > 0.0:
            ssl_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(x_raw, m),
                batch_size=max(1, int(batch_size)),
                shuffle=True,
            )
            run_masked_motion_ssl_pretrain(
                studio, ssl_loader, device=device,
                epochs=int(ssl_pretrain_epochs), mask_ratio=float(ssl_mask_ratio),
                lr=float(lr), weight_decay=float(weight_decay),
                mask_ch19=(float(p_ch19_drop) >= 1.0),
            )
    supcon_proj = None
    if studio is not None and float(supcon_weight) > 0.0 and hasattr(studio, 'forward_with_shuffle'):
        supcon_proj = SupConProjectionHead(int(studio_hidden), proj_dim=int(supcon_proj_dim)).to(device)
    live_aux = None
    if live is not None and float(live_tslib_aux_weight) > 0.0:
        live_aux = LiveTslibAuxTeacher(in_ch=NUM_CHANNELS, out_ch=NUM_OUTPUTS, hidden=32).to(device)
    params = (
        (list(live.parameters()) if live is not None else [])
        + (list(live_aux.parameters()) if live_aux is not None else [])
        + (list(studio.parameters()) if studio is not None else [])
        + (list(supcon_proj.parameters()) if supcon_proj is not None else [])
    )
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    warm = min(max(0, int(warmup_epochs)), max(1, epochs - 1))

    def _lr_lambda(ep):
        if warm > 0 and ep < warm:
            return float(ep + 1) / float(warm + 1)
        progress = float(ep - warm) / float(max(1, epochs - warm))
        return 0.03 + 0.97 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    vx_raw, vy, vm, vhn, vnf = (None, None, None, None, None)
    if val_records:
        # Zero validation leakage: exp-088a EM relabeling is never applied to
        # val_records (no em_* arguments here, defaults are OFF).
        vx_raw, vy, vm, _, vhn, vnf = make_windows(
            apply_reviewed_zero_jump_overrides(val_records),
            neg_intervals=neg_intervals, return_hard_neg=True, return_neg_frame_mask=True,
            target_signal_mode=target_signal_mode,
        )
        if len(vx_raw) == 0:
            vx_raw = None

    best_val = float('inf')
    best_score = -float('inf')
    best_epoch, best_agg80, best_neg_max, best_neg_fp50 = 0, 0.0, 0.0, 0.0
    best_live = best_studio = None
    has_eligible_ckpt = False
    best_fb_score = -float('inf')
    min_val_seen, min_val_epoch = float('inf'), 0
    last_val_diag, best_val_diag, last_pareto_probe = {}, {}, {'evaluated': False}
    tier_ids_t = torch.as_tensor(win_tier_ids, dtype=torch.long) if win_tier_ids is not None else torch.zeros(len(x_raw), dtype=torch.long)
    tier_w_t = torch.as_tensor(win_tier_weights, dtype=torch.float32) if win_tier_weights is not None else torch.ones(len(x_raw), dtype=torch.float32)
    telem_jsonl = (
        Path(telemetry_dir) / f"fold_{'refit' if fold_index is None else int(fold_index)}_telemetry.jsonl"
        if telemetry_dir is not None else None
    )
    if telem_jsonl is not None and telem_jsonl.exists():
        telem_jsonl.unlink()
    ema_studio = None
    ema_start = max(1, epochs // 4)
    swa_studio = None
    swa_n = 0
    use_swa = (studio is not None) and (0.0 < float(swa_start_frac) < 1.0)
    swa_start_epoch = max(1, int(round(epochs * float(swa_start_frac)))) if use_swa else (epochs + 1)
    soup_k = max(0, int(soup_top_k))
    top_k_studio = []  # list of (ckpt_score, epoch_1based, state_dict)
    ckpt_min_epoch = min_checkpoint_epoch(epochs, warmup_epochs, jgt_warmup_epochs if (use_jgt or float(neg_lse_weight) > 0.0 or float(preveto_nlse_weight) > 0.0 or float(ema_margin_weight) > 0.0 or float(pause_boundary_weight) > 0.0) else 0)
    eff_ckpt_max_epoch = max(ckpt_min_epoch, int(ckpt_max_epoch)) if int(ckpt_max_epoch) > 0 else int(epochs)
    eff_min_agg80 = float(ckpt_min_agg80) if epochs >= 25 else 0.0

    def _run_validation():
        val_losses, val_shuf_losses = [], []
        val_max_p, val_pred_pos, val_gt_pos = 0.0, 0.0, 0.0
        val_p0_80_hit, val_agg80_hit, val_agg80_tot, val_neg_max = 0.0, 0.0, 0.0, 0.0
        val_neg_over50_hit, val_neg_over50_tot = 0.0, 0.0
        val_pos_p0, val_pos_p3, val_gate_pos, val_gate_neg = [], [], [], []
        with torch.no_grad():
            for start in range(0, len(vx_raw), batch_size):
                vxb = vx_raw[start:start + batch_size].to(device)
                vyb = vy[start:start + batch_size].to(device)
                vmb = vm[start:start + batch_size].to(device)
                vnf_b = vnf[start:start + batch_size].to(device) > 0.5
                vl = torch.tensor(0.0, device=device)
                eval_out = None
                if studio is not None:
                    if hasattr(studio, 'forward_with_shuffle'):
                        studio_val, val_shuf_logits = studio.forward_with_shuffle(vxb)
                        val_valid_m = (vmb > 0).float()
                        val_shuf_bce = F.binary_cross_entropy_with_logits(
                            val_shuf_logits.clamp(-30.0, 30.0), vnf_b.float(), reduction='none'
                        )
                        val_shuf_loss = float(shuffle_loss_weight) * (val_shuf_bce * val_valid_m).sum() / val_valid_m.sum().clamp(min=1.0)
                        if torch.isfinite(val_shuf_loss):
                            val_shuf_losses.append(float(val_shuf_loss.item()))
                    else:
                        studio_val = studio(vxb)
                    eval_out = studio_val
                    # studio_val in eval() already applies shuffle_veto; keep raw shuffle BCE diagnostic-only
                    vl = (vl
                          + event_peak_focal_loss(studio_val, vyb, gamma=focal_gamma, mask=vmb, pos_weight=pos_weight, valley_weight=float(valley_weight), gamma_pos=focal_gamma_pos)
                          + float(count_loss_weight) * count_calibration_loss(studio_val, vyb, mask=vmb)
                          + float(margin_weight) * hard_negative_margin_loss(studio_val, vnf_b, mask=vmb, channels=3))
                if live is not None:
                    vxb_live = ((vxb - mean_d) / std_d).clamp(-8.0, 8.0)
                    live_val = live(vxb_live)
                    if eval_out is None:
                        eval_out = live_val
                    vl = (vl
                          + event_peak_focal_loss(live_val, vyb, gamma=focal_gamma, mask=vmb, pos_weight=pos_weight, valley_weight=float(valley_weight), gamma_pos=focal_gamma_pos)
                          + float(count_loss_weight) * count_calibration_loss(live_val, vyb, mask=vmb)
                          + float(margin_weight) * hard_negative_margin_loss(live_val, vnf_b, mask=vmb, channels=3))
                if torch.isfinite(vl):
                    val_losses.append(float(vl.item()))
                valid_m = vmb.squeeze(-1) > 0
                if valid_m.any() and eval_out is not None:
                    p0 = torch.sigmoid(eval_out[..., 0])[valid_m]
                    p3 = torch.sigmoid(eval_out[..., 3])[valid_m] if eval_out.shape[-1] >= 4 else torch.ones_like(p0)
                    agg = p0 * (0.35 + 0.65 * p3)
                    val_max_p = max(val_max_p, float(p0.max().item()))
                    val_pred_pos += float((p0 >= 0.5).sum().item())
                    val_gt_pos += float((vyb[..., 0][valid_m] >= 0.5).sum().item())
                    gt_pk = vyb[..., 0][valid_m] >= 0.9
                    if gt_pk.any():
                        val_p0_80_hit += float((p0[gt_pk] >= 0.80).sum().item())
                        val_agg80_hit += float((agg[gt_pk] >= 0.80).sum().item())
                        val_agg80_tot += float(gt_pk.sum().item())
                    neg_v = vnf_b.squeeze(-1)[valid_m]
                    if (~neg_v).any():
                        val_pos_p0.append(p0[~neg_v].detach().cpu().numpy())
                        val_pos_p3.append(p3[~neg_v].detach().cpu().numpy())
                    if neg_v.any():
                        val_neg_max = max(val_neg_max, float(agg[neg_v].max().item()))
                        val_neg_over50_hit += float((agg[neg_v] >= 0.50).sum().item())
                        val_neg_over50_tot += float(neg_v.sum().item())
                    g_log = getattr(studio, '_last_clip_gate_logit', None) if studio is not None else None
                    if g_log is not None:
                        gp_b = torch.sigmoid(g_log.detach()).squeeze(-1).cpu().numpy()
                        for gp_val, is_p in zip(gp_b, (vyb[..., 0].max(dim=1).values >= 0.5).cpu().numpy()):
                            (val_gate_pos if is_p else val_gate_neg).append(float(gp_val))
        if not val_losses:
            return None
        val_mean = sum(val_losses) / len(val_losses)
        val_shuf_mean = sum(val_shuf_losses) / max(1, len(val_shuf_losses))
        ratio = val_pred_pos / max(1.0, val_gt_pos)
        agg80 = val_agg80_hit / max(1.0, val_agg80_tot)
        p0_80 = val_p0_80_hit / max(1.0, val_agg80_tot)
        neg_fp50 = val_neg_over50_hit / max(1.0, val_neg_over50_tot)
        ckpt_score = checkpoint_selection_score(
            val_mean, agg80, val_neg_max, neg_fp50,
            val_weight=float(ckpt_val_weight), agg80_weight=float(ckpt_agg80_weight), agg80_cap=float(ckpt_agg80_cap),
            neg_max_weight=float(ckpt_neg_max_weight), neg_max_thresh=float(ckpt_neg_max_thresh),
        )
        p0_cat = np.concatenate(val_pos_p0) if val_pos_p0 else np.empty(0, np.float32)
        p3_cat = np.concatenate(val_pos_p3) if val_pos_p3 else np.empty(0, np.float32)
        pk_m, vl_m = p0_cat >= 0.50, p0_cat < 0.15
        p3_pk = round(float(np.median(p3_cat[pk_m])), 4) if pk_m.any() else None
        p3_vl = round(float(np.median(p3_cat[vl_m])), 4) if vl_m.any() else None
        last_val_diag.clear()
        last_val_diag.update({
            'val_p0_80': round(float(p0_80), 4), 'val_p3_at_peak_p50': p3_pk, 'val_p3_at_valley_p50': p3_vl,
            'val_p3_notch_delta': round(p3_pk - p3_vl, 4) if (p3_pk is not None and p3_vl is not None) else None,
            'val_corr_p0_p3': _fr_pearson_corr(p0_cat, p3_cat),
            'val_gate_prob_win192_pos_p50': round(float(np.median(val_gate_pos)), 4) if val_gate_pos else None,
            'val_gate_prob_win192_neg_p50': round(float(np.median(val_gate_neg)), 4) if val_gate_neg else None,
        })
        return (val_mean, val_shuf_mean, val_max_p, ratio, agg80, val_neg_max, neg_fp50, ckpt_score, val_gt_pos)

    studio_ema_anchor_state = {'pos': None, 'neg': None}
    live_ema_anchor_state = {'pos': None, 'neg': None}
    for epoch in range(epochs):
        if studio is not None:
            studio.train()
        if supcon_proj is not None:
            supcon_proj.train()
        if live is not None:
            live.train()
        train_losses, focal_losses, count_losses, margin_losses, shuffle_losses, sc_losses, ec_losses, gate_losses, distill_losses, jgt_losses, nlse_losses, pvn_losses, emam_losses, pb_losses, density_losses = [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
        tier_acc = {tid: {'n': 0, 'w_sum': 0.0, 'f_sum': 0.0} for tid in range(len(FR_TIER_NAMES))}
        obs_w_vals = []
        if int(extra_max_windows) != 0 and win_tier_ids is not None and len(win_tier_ids) == len(positive):
            _tids_np = np.asarray(win_tier_ids, dtype=np.int64)
            _core_idx = np.flatnonzero(_tids_np == 0)
            _core_sub = epoch_window_indices(
                positive[_core_idx], hard_neg[_core_idx],
                seed=seed + epoch, hard_neg_mult=hard_neg_mult,
            )
            _core_draw = _core_idx[_core_sub]
            _rng_ex = np.random.default_rng(seed + epoch + 10007)
            _ex_neg = np.flatnonzero(_tids_np == 3)
            _ex_pos = np.flatnonzero((_tids_np > 0) & (_tids_np != 3))
            _cap = int(extra_max_windows)
            _r = float(extra_neg_ratio)
            if _cap < 0:
                if _r <= 0.0:
                    _n_neg, _n_pos = 0, len(_ex_pos)
                elif _r >= 1.0:
                    _n_neg, _n_pos = len(_ex_neg), 0
                elif len(_ex_neg) == 0 or len(_ex_pos) == 0:
                    _n_neg, _n_pos = len(_ex_neg), len(_ex_pos)
                else:
                    _target_pos = int(round(len(_ex_neg) * (1.0 - _r) / _r))
                    if _target_pos <= len(_ex_pos):
                        _n_neg, _n_pos = len(_ex_neg), _target_pos
                    else:
                        _n_pos = len(_ex_pos)
                        _n_neg = min(len(_ex_neg), int(round(len(_ex_pos) * _r / (1.0 - _r))))
            else:
                _n_neg = min(len(_ex_neg), int(round(_cap * _r)))
                _n_pos = min(len(_ex_pos), max(0, _cap - _n_neg))
                if _n_pos < (_cap - _n_neg) and len(_ex_neg) > _n_neg:
                    _n_neg = min(len(_ex_neg), _cap - _n_pos)
            _parts = [_core_draw]
            if _n_neg > 0:
                _parts.append(_rng_ex.choice(_ex_neg, size=_n_neg, replace=False))
            if _n_pos > 0:
                _parts.append(_rng_ex.choice(_ex_pos, size=_n_pos, replace=False))
            ep_idx = np.concatenate(_parts)
            _rng_ex.shuffle(ep_idx)
        else:
            ep_idx = epoch_window_indices(positive, hard_neg, seed=seed + epoch, hard_neg_mult=hard_neg_mult)
        for ids in np.array_split(ep_idx, max(1, (len(ep_idx) + batch_size - 1) // batch_size)):
            if not len(ids):
                continue
            xb_raw, yb, mb = x_raw[ids].to(device), y[ids].to(device), m[ids].to(device)
            nf_b = neg_frames[ids].to(device)
            gb = win_group_ids_t[ids].to(device)
            wb = win_weights_t[ids].to(device) if win_weights_t is not None else None
            tp_b = teacher_probs[ids].to(device) if use_distill and teacher_probs is not None else None
            tm_b = teacher_mask[ids].to(device) if use_distill and teacher_mask is not None else None
            jgt_b = jgt_targets[ids].to(device) if use_jgt and jgt_targets is not None else None
            xb_aug, yb_aug, _, mb_aug, nf_aug, _bio_stretched = apply_biomechanical_augment(
                xb_raw, yb, is_live=False, norm_std=std_d,
                p_mlkit_mask=0.50, p_audio_dropout=float(p_audio_dropout), fw=mb, hn_mask=nf_b,
                return_stretched_mask=True,
            )
            if tm_b is not None or jgt_b is not None:
                synth_hn = (nf_aug > 0.5) & ~(nf_b > 0.5)
                if bool(synth_hn.any()):
                    if tm_b is not None:
                        tm_b = tm_b.masked_fill(synth_hn, 0.0)
                    if jgt_b is not None:
                        jgt_b = jgt_b.clone()
                        jgt_b[..., 3] = jgt_b[..., 3].masked_fill(synth_hn.squeeze(-1), 0.0)
                if bool(_bio_stretched.any()):
                    if tm_b is not None:
                        tm_b = tm_b.clone()
                        tm_b[_bio_stretched] = 0.0
                    if jgt_b is not None:
                        jgt_b = jgt_b.clone()
                        jgt_b[_bio_stretched, :, 3] = 0.0
            if float(p_time_stretch) > 0.0:
                yb_pre_ts = yb_aug if (tm_b is not None or jgt_b is not None) else None
                xb_aug, yb_aug, mb_aug, nf_aug = apply_time_stretch_positive_augment(
                    xb_aug, yb_aug, mb_aug, nf_aug, p_time_stretch=float(p_time_stretch),
                )
                if (tm_b is not None or jgt_b is not None) and yb_pre_ts is not None:
                    if jgt_b is not None:
                        jgt_b = jgt_b.clone()
                    for b_i in range(yb_aug.shape[0]):
                        if not torch.equal(yb_aug[b_i], yb_pre_ts[b_i]):
                            if tm_b is not None:
                                tm_b[b_i].zero_()
                            if jgt_b is not None:
                                jgt_b[b_i, :, 3].zero_()
            if float(p_win_warp) > 0.0:
                xb_aug, yb_aug, nf_aug, mb_aug, _ww_mask = apply_window_warp_augment(
                    xb_aug, yb_aug, nf_aug, mb_aug, p_win_warp=float(p_win_warp),
                )
                if bool(_ww_mask.any()) and (tm_b is not None or jgt_b is not None):
                    if tm_b is not None:
                        tm_b = tm_b.clone()
                        tm_b[_ww_mask] = 0.0
                    if jgt_b is not None:
                        jgt_b = jgt_b.clone()
                        jgt_b[_ww_mask, :, 3] = 0.0
            if float(p_mag_warp) > 0.0:
                xb_aug = apply_magnitude_warp_augment(
                    xb_aug, nf_aug, p_mag_warp=float(p_mag_warp), mb=mb_aug,
                )
            if float(p_low_lift_aug) > 0.0:
                xb_aug = apply_low_lift_positive_augment(
                    xb_aug, nf_aug, p_low_lift_aug=float(p_low_lift_aug),
                    scale_min=float(low_lift_scale_min),
                )
            if float(feature_noise_std) > 0.0 or float(time_mask_prob) > 0.0:
                xb_aug = apply_antifit_augment(
                    xb_aug, mean_d, std_d,
                    feature_noise_std=float(feature_noise_std),
                    time_mask_prob=float(time_mask_prob),
                )
            # Decoupled optical dropout: fill with norm_mean so post-normalization dropped channels equal neutral 0.0 Z-score
            if xb_aug.shape[-1] >= 20:
                _drop_mean = mean_d.to(device=xb_aug.device, dtype=xb_aug.dtype)
                opt_drop = torch.rand(xb_aug.shape[0], 1, device=device) < 0.20
                xb_aug = xb_aug.clone()
                xb_aug[..., 18] = xb_aug[..., 18].masked_fill(opt_drop, float(_drop_mean[18].item()))
                if 0.0 < float(p_ch19_drop) < 1.0:
                    ch19_drop = torch.rand(xb_aug.shape[0], 1, device=device) < float(p_ch19_drop)
                    xb_aug[..., 19] = xb_aug[..., 19].masked_fill(ch19_drop, float(_drop_mean[19].item()))
                if xb_aug.shape[-1] >= 22 and 0.0 < float(p_wrist_y_drop) < 1.0:
                    wy_drop = torch.rand(xb_aug.shape[0], 1, device=device) < float(p_wrist_y_drop)
                    xb_aug[..., 20] = xb_aug[..., 20].masked_fill(wy_drop, float(_drop_mean[20].item()))
                    xb_aug[..., 21] = xb_aug[..., 21].masked_fill(wy_drop, float(_drop_mean[21].item()))
                if xb_aug.shape[-1] >= 24 and 0.0 < float(p_extra24_drop) < 1.0:
                    ex_drop = torch.rand(xb_aug.shape[0], 1, device=device) < float(p_extra24_drop)
                    xb_aug[..., 22] = xb_aug[..., 22].masked_fill(ex_drop, float(_drop_mean[22].item()))
                    xb_aug[..., 23] = xb_aug[..., 23].masked_fill(ex_drop, float(_drop_mean[23].item()))
            frame_hn = nf_aug > 0.5
            loss = torch.tensor(0.0, device=device)
            ep_focal = ep_count = ep_margin = ep_shuf = ep_sc = ep_ec = ep_gate = ep_distill = ep_jgt = ep_nlse = ep_pvn = ep_emam = ep_pb = ep_density = 0.0
            density_pred = None
            d_alpha = min(max(float(distill_alpha), 0.0), 1.0) if use_distill else 0.0
            _jw = max(0, int(jgt_warmup_epochs))
            _jgt_ramp = 1.0 if _jw <= 0 else min(1.0, max(0.0, float(epoch + 1 - _jw) / 10.0))
            _margin_ramp = min(1.0, float(epoch + 1) / float(max(1, int(warmup_epochs))))
            eff_margin_w = float(margin_weight) * _margin_ramp
            eff_jgt_w = float(jgt_distill_weight) * _jgt_ramp
            eff_nlse_w = float(neg_lse_weight) * _jgt_ramp
            eff_preveto_nlse_w = float(preveto_nlse_weight) * _jgt_ramp
            eff_emam_w = float(ema_margin_weight) * _jgt_ramp
            eff_pb_w = float(pause_boundary_weight) * _jgt_ramp
            if studio is not None and str(loss_mode) == 'clean4':
                if float(shuffle_loss_weight) > 0.0 and hasattr(studio, 'forward_with_shuffle'):
                    if density_active:
                        studio_out, shuffle_logits, density_pred = studio.forward_with_shuffle(xb_aug, return_density=True)
                    else:
                        studio_out, shuffle_logits = studio.forward_with_shuffle(xb_aug)
                    shuf_target = frame_hn.float() * 0.90 + 0.05
                    valid_m = (mb_aug > 0).float()
                    if float(shuf_fp_boost) > 0.0:
                        fp_focus = 1.0 + float(shuf_fp_boost) * torch.sigmoid(studio_out[..., 0:1].detach()) * frame_hn.to(valid_m.dtype)
                        valid_m = valid_m * fp_focus
                    shuf_bce = F.binary_cross_entropy_with_logits(
                        shuffle_logits.clamp(-30.0, 30.0), shuf_target, reduction='none'
                    )
                    shuf_w = valid_m * wb.view(-1, 1, 1) if wb is not None else valid_m
                    shuf_loss = float(shuffle_loss_weight) * (shuf_bce * shuf_w).sum() / shuf_w.sum().clamp(min=1e-6 if wb is not None else 1.0)
                else:
                    if density_active:
                        studio_out, density_pred = studio(xb_aug, return_density=True)
                    else:
                        studio_out = studio(xb_aug)
                    shuf_loss = torch.tensor(0.0, device=device)
                raw_logits_out = getattr(studio, '_last_raw_logits', None)
                hn_target_logits = raw_logits_out if raw_logits_out is not None else studio_out
                f_loss, f_per_sample = unified_asymmetric_focal_loss(
                    studio_out, yb_aug, mask=mb_aug, pos_weight=pos_weight, gamma=focal_gamma,
                    tversky_weight=float(clean4_tversky_weight), tversky_delta=float(clean4_tversky_delta),
                    sample_weights=wb, return_per_sample=True,
                )
                if wb is not None:
                    obs_w_vals.append(wb.detach().cpu().numpy())
                if telem_jsonl is not None and len(ids) and int(np.max(ids)) < len(tier_ids_t):
                    tb_ids, tb_wv, f_ps = tier_ids_t[ids].numpy(), tier_w_t[ids].numpy(), f_per_sample.detach().cpu().numpy()
                    for tid in np.unique(tb_ids):
                        ti = int(tid)
                        if ti in tier_acc:
                            msk = tb_ids == ti
                            tier_acc[ti]['n'] += int(msk.sum())
                            tier_acc[ti]['w_sum'] += float(tb_wv[msk].sum())
                            tier_acc[ti]['f_sum'] += float(f_ps[msk].sum())
                pb_loss = (
                    float(clean4_smooth_weight) * truncated_mse_smoothing_loss(
                        studio_out, mask=mb_aug, tau=float(clean4_smooth_tau), channels=3, sample_weights=wb,
                    )
                    if float(clean4_smooth_weight) > 0.0
                    else torch.tensor(0.0, device=device)
                )
                if eff_pb_w > 0.0:
                    pb_loss = pb_loss + eff_pb_w * pause_boundary_suppression_loss(
                        studio_out, yb_aug, frame_hn=frame_hn, mask=mb_aug, sample_weights=wb,
                        suppress_ch3=bool(pause_suppress_ch3),
                    )
                m_loss = (
                    float(clean4_hn_weight) * _margin_ramp * clip_topk_hard_negative_bce_loss(
                        hn_target_logits, frame_hn, mask=mb_aug, channels=3,
                        topk_frac=float(clean4_hn_topk_frac), sample_weights=wb,
                        margin=clean4_hn_margin,
                    )
                    if float(clean4_hn_weight) > 0.0
                    else torch.tensor(0.0, device=device)
                )
                c_loss = (
                    float(clean4_count_weight) * soft_count_huber_loss(
                        studio_out, yb_aug, mask=mb_aug, delta=float(clean4_count_delta), sample_weights=wb,
                    )
                    if float(clean4_count_weight) > 0.0
                    else torch.tensor(0.0, device=device)
                )
                jgt_loss = (
                    eff_jgt_w * jgt_30hz_distillation_loss(
                        studio_out, jgt_b, mask=mb_aug, frame_hn=frame_hn,
                        rate_weight=1.0, amask_weight=0.0, ss_veto_weight=0.0,
                        window_sec=float(jgt_window_sec), peak_mass=float(jgt_peak_mass),
                    )
                    if (use_jgt and jgt_b is not None and eff_jgt_w > 0.0)
                    else torch.tensor(0.0, device=device)
                )
                gate_loss = torch.tensor(0.0, device=device)
                gate_logit = getattr(studio, '_last_clip_gate_logit', None)
                if bool(global_gatekeeper) and float(clip_gate_weight) > 0.0 and gate_logit is not None:
                    valid_y0 = torch.where(mb_aug > 0, yb_aug[..., 0:1], torch.zeros_like(yb_aug[..., 0:1])).squeeze(-1)
                    clip_active = (valid_y0.max(dim=1).values > 0.5).float().unsqueeze(1)
                    clip_target = clip_active * 0.90 + 0.05
                    win_is_hn = frame_hn.squeeze(-1).any(dim=1, keepdim=True) if frame_hn.ndim == 3 else frame_hn.any(dim=1, keepdim=True)
                    gate_w = torch.where(win_is_hn & (clip_active < 0.5), torch.full_like(clip_active, 2.0), torch.ones_like(clip_active))
                    if wb is not None:
                        gate_w = gate_w * wb.view(-1, 1)
                    gate_bce = F.binary_cross_entropy_with_logits(
                        gate_logit.clamp(-30.0, 30.0), clip_target, reduction='none'
                    )
                    gate_loss = float(clip_gate_weight) * (gate_bce * gate_w).sum() / gate_w.sum().clamp(min=1e-6 if wb is not None else 1.0)
                studio_sup = f_loss + pb_loss + m_loss + c_loss + jgt_loss + shuf_loss + gate_loss
                if d_alpha > 0.0 and tp_b is not None and tm_b is not None and bool((tm_b > 0.5).any()):
                    sd_loss = distillation_loss(
                        studio_out, tp_b, mask=mb_aug, temperature=float(distill_temp), teacher_mask=tm_b,
                    )
                    studio_total = (1.0 - d_alpha) * studio_sup + d_alpha * sd_loss
                    ep_distill = float(sd_loss.item())
                else:
                    studio_total = studio_sup
                loss = loss + studio_total
                ep_focal, ep_count, ep_margin, ep_shuf, ep_gate, ep_jgt, ep_pb = (
                    float(f_loss.item()), float(c_loss.item()), float(m_loss.item()),
                    float(shuf_loss.item()), float(gate_loss.item()), float(jgt_loss.item()), float(pb_loss.item()),
                )
            elif studio is not None:
                use_supcon = float(supcon_weight) > 0.0 and hasattr(studio, 'forward_with_shuffle')
                use_dro = float(group_dro_eta) > 0.0
                dro_wb = group_dro_batch_weights(dro_q, gb) if use_dro else None
                sc_loss = torch.tensor(0.0, device=device)
                shuf_per_sample = None
                if hasattr(studio, 'forward_with_shuffle'):
                    if use_supcon:
                        if density_active:
                            studio_out, shuffle_logits, h_embed, density_pred = studio.forward_with_shuffle(xb_aug, return_embed=True, return_density=True)
                        else:
                            studio_out, shuffle_logits, h_embed = studio.forward_with_shuffle(xb_aug, return_embed=True)
                        h_proj = supcon_proj(h_embed) if supcon_proj is not None else h_embed
                        sc_loss = float(supcon_weight) * supervised_contrastive_loss(
                            h_proj, frame_hn, mask=mb_aug, temperature=float(supcon_temp),
                        )
                    elif density_active:
                        studio_out, shuffle_logits, density_pred = studio.forward_with_shuffle(xb_aug, return_density=True)
                    else:
                        studio_out, shuffle_logits = studio.forward_with_shuffle(xb_aug)
                    shuf_target = frame_hn.float() * 0.90 + 0.05
                    valid_m = (mb_aug > 0).float()
                    if float(shuf_fp_boost) > 0.0:
                        fp_focus = 1.0 + float(shuf_fp_boost) * torch.sigmoid(studio_out[..., 0:1].detach()) * frame_hn.to(valid_m.dtype)
                        valid_m = valid_m * fp_focus
                    shuf_bce = F.binary_cross_entropy_with_logits(
                        shuffle_logits.clamp(-30.0, 30.0), shuf_target, reduction='none'
                    )
                    comb_wb = (dro_wb * wb) if (use_dro and wb is not None) else (dro_wb if use_dro else wb)
                    if use_dro:
                        shuf_per_sample = (
                            float(shuffle_loss_weight)
                            * (shuf_bce * valid_m).sum(dim=(1, 2))
                            / valid_m.sum(dim=(1, 2)).clamp(min=1.0)
                        ).detach()
                        shuf_w = valid_m * comb_wb.view(-1, 1, 1)
                        shuf_loss = float(shuffle_loss_weight) * (shuf_bce * shuf_w).sum() / shuf_w.sum().clamp(min=1e-6 if wb is not None else 1.0)
                    else:
                        shuf_w = valid_m * wb.view(-1, 1, 1) if wb is not None else valid_m
                        shuf_loss = float(shuffle_loss_weight) * (shuf_bce * shuf_w).sum() / shuf_w.sum().clamp(min=1e-6 if wb is not None else 1.0)
                else:
                    comb_wb = (dro_wb * wb) if (use_dro and wb is not None) else (dro_wb if use_dro else wb)
                    if density_active:
                        studio_out, density_pred = studio(xb_aug, return_density=True)
                    else:
                        studio_out = studio(xb_aug)
                    shuf_loss = torch.tensor(0.0, device=device)
                if use_dro:
                    f_loss, f_per_sample = event_peak_focal_loss(
                        studio_out, yb_aug, gamma=focal_gamma, mask=mb_aug,
                        pos_weight=pos_weight, valley_weight=float(valley_weight),
                        sample_weights=comb_wb, return_per_sample=True, gamma_pos=focal_gamma_pos,
                    )
                    if comb_wb is not None:
                        obs_w_vals.append(comb_wb.detach().cpu().numpy())
                    dro_sample_loss = f_per_sample + (shuf_per_sample if shuf_per_sample is not None else 0.0)
                    update_group_dro_weights(dro_q, gb, dro_sample_loss, eta=float(group_dro_eta))
                else:
                    f_loss, f_per_sample = event_peak_focal_loss(
                        studio_out, yb_aug, gamma=focal_gamma, mask=mb_aug,
                        pos_weight=pos_weight, valley_weight=float(valley_weight),
                        sample_weights=wb, return_per_sample=True, gamma_pos=focal_gamma_pos,
                    )
                    if wb is not None:
                        obs_w_vals.append(wb.detach().cpu().numpy())
                if telem_jsonl is not None and len(ids) and int(np.max(ids)) < len(tier_ids_t):
                    tb_ids, tb_wv, f_ps = tier_ids_t[ids].numpy(), tier_w_t[ids].numpy(), f_per_sample.detach().cpu().numpy()
                    for tid in np.unique(tb_ids):
                        ti = int(tid)
                        if ti in tier_acc:
                            msk = tb_ids == ti
                            tier_acc[ti]['n'] += int(msk.sum())
                            tier_acc[ti]['w_sum'] += float(tb_wv[msk].sum())
                            tier_acc[ti]['f_sum'] += float(f_ps[msk].sum())
                c_loss = float(count_loss_weight) * count_calibration_loss(
                    studio_out, yb_aug, mask=mb_aug, sample_weights=wb,
                )
                ec_loss = (
                    float(expected_count_weight) * expected_count_loss(studio_out, yb_aug, mask=mb_aug)
                    if float(expected_count_weight) > 0.0
                    else torch.tensor(0.0, device=device)
                )
                m_loss = eff_margin_w * hard_negative_margin_loss(
                    studio_out, frame_hn, mask=mb_aug, channels=3, ohem_top_frac=float(ohem_top_frac),
                    sample_weights=wb,
                )
                nlse_loss = (
                    eff_nlse_w * hard_negative_lse_burst_loss(
                        studio_out, frame_hn, mask=mb_aug, channels=3,
                        beta=float(neg_lse_beta), logit_margin=float(neg_lse_margin),
                        topk_frac=float(neg_lse_topk_frac), sample_weights=wb,
                    )
                    if eff_nlse_w > 0.0
                    else torch.tensor(0.0, device=device)
                )
                raw_logits_out = getattr(studio, '_last_raw_logits', None)
                preveto_nlse_loss = (
                    eff_preveto_nlse_w * hard_negative_lse_burst_loss(
                        raw_logits_out, frame_hn, mask=mb_aug, channels=3,
                        beta=float(neg_lse_beta), logit_margin=float(neg_lse_margin),
                        topk_frac=float(neg_lse_topk_frac), sample_weights=wb,
                    )
                    if (eff_preveto_nlse_w > 0.0 and raw_logits_out is not None)
                    else torch.tensor(0.0, device=device)
                )
                jgt_loss = (
                    eff_jgt_w * jgt_30hz_distillation_loss(
                        studio_out, jgt_b, mask=mb_aug, frame_hn=frame_hn,
                        rate_weight=1.0, amask_weight=float(jgt_distill_amask_weight),
                        ss_veto_weight=float(jgt_distill_ss_veto_weight),
                        window_sec=float(jgt_window_sec),
                        peak_mass=float(jgt_peak_mass),
                    )
                    if (use_jgt and jgt_b is not None and eff_jgt_w > 0.0)
                    else torch.tensor(0.0, device=device)
                )
                pb_loss = (
                    eff_pb_w * pause_boundary_suppression_loss(
                        studio_out, yb_aug, frame_hn=frame_hn, mask=mb_aug, sample_weights=wb,
                        suppress_ch3=bool(pause_suppress_ch3),
                    )
                    if eff_pb_w > 0.0
                    else torch.tensor(0.0, device=device)
                )
                gate_loss = torch.tensor(0.0, device=device)
                gate_logit = getattr(studio, '_last_clip_gate_logit', None)
                if bool(global_gatekeeper) and float(clip_gate_weight) > 0.0 and gate_logit is not None:
                    valid_y0 = torch.where(mb_aug > 0, yb_aug[..., 0:1], torch.zeros_like(yb_aug[..., 0:1])).squeeze(-1)
                    clip_active = (valid_y0.max(dim=1).values > 0.5).float().unsqueeze(1)
                    # Label smoothing (0.05 / 0.95) prevents clip_gate_head binary memorization on training folds
                    clip_target = clip_active * 0.90 + 0.05
                    win_is_hn = frame_hn.squeeze(-1).any(dim=1, keepdim=True) if frame_hn.ndim == 3 else frame_hn.any(dim=1, keepdim=True)
                    gate_w = torch.where(win_is_hn & (clip_active < 0.5), torch.full_like(clip_active, 2.0), torch.ones_like(clip_active))
                    if wb is not None:
                        gate_w = gate_w * wb.view(-1, 1)
                    gate_bce = F.binary_cross_entropy_with_logits(
                        gate_logit.clamp(-30.0, 30.0), clip_target, reduction='none'
                    )
                    gate_loss = float(clip_gate_weight) * (gate_bce * gate_w).sum() / gate_w.sum().clamp(min=1e-6 if wb is not None else 1.0)
                emam_loss = (
                    eff_emam_w * ema_anchored_distributional_margin_loss(
                        studio_out, yb_aug, frame_hn, studio_ema_anchor_state,
                        mask=mb_aug, channels=3, target_gap=float(ema_margin_gap),
                        ema_momentum=float(ema_margin_momentum), neg_beta=float(neg_lse_beta),
                        neg_topk_frac=float(neg_lse_topk_frac), sample_weights=wb,
                        neg_logits=raw_logits_out,
                    )
                    if eff_emam_w > 0.0
                    else torch.tensor(0.0, device=device)
                )
                studio_sup = f_loss + c_loss + ec_loss + m_loss + nlse_loss + preveto_nlse_loss + emam_loss + jgt_loss + pb_loss + shuf_loss + sc_loss + gate_loss
                if d_alpha > 0.0 and tp_b is not None and tm_b is not None and bool((tm_b > 0.5).any()):
                    sd_loss = distillation_loss(
                        studio_out, tp_b, mask=mb_aug, temperature=float(distill_temp), teacher_mask=tm_b,
                    )
                    studio_total = (1.0 - d_alpha) * studio_sup + d_alpha * sd_loss
                    ep_distill = float(sd_loss.item())
                else:
                    studio_total = studio_sup
                loss = loss + studio_total
                ep_focal, ep_count, ep_margin, ep_shuf, ep_sc, ep_ec, ep_gate, ep_jgt, ep_nlse, ep_pvn, ep_emam, ep_pb = (
                    float(f_loss.item()), float(c_loss.item()), float(m_loss.item()),
                    float(shuf_loss.item()), float(sc_loss.item()), float(ec_loss.item()),
                    float(gate_loss.item()), float(jgt_loss.item()), float(nlse_loss.item()),
                    float(preveto_nlse_loss.item()), float(emam_loss.item()), float(pb_loss.item()),
                )
            if density_active and density_pred is not None:
                # Window GT count from masked ch0 Gaussian mass (1.9 per jump:
                # 0.45+1.0+0.45). Mass-based, so EM-blended targets (exp-088a),
                # synthetic-HN zeroing, and pause-interval zeroing all stay
                # consistent; zero-mass windows take the negative-only path.
                _y0_mass = ((yb_aug[..., 0].clamp(min=0.0)) * (mb_aug[..., 0] > 0).float()).sum(dim=1)
                _gt_counts = torch.round(_y0_mass / 1.9)
                _density_loss = float(density_ot_weight) * compute_density_ot_loss(
                    density_pred, yb_aug[..., 0], mb_aug, _gt_counts,
                    count_weight=float(density_count_weight), sample_weights=wb,
                )
                loss = loss + _density_loss
                ep_density = float(_density_loss.item())
            if live is not None and str(loss_mode) == 'clean4':
                live_out = live(((xb_aug - mean_d) / std_d).clamp(-8.0, 8.0))
                lf_loss = unified_asymmetric_focal_loss(
                    live_out, yb_aug, mask=mb_aug, pos_weight=pos_weight, gamma=focal_gamma,
                    tversky_weight=float(clean4_tversky_weight), tversky_delta=float(clean4_tversky_delta),
                    sample_weights=wb,
                )
                lpb_loss = (
                    float(clean4_smooth_weight) * truncated_mse_smoothing_loss(
                        live_out, mask=mb_aug, tau=float(clean4_smooth_tau), channels=3, sample_weights=wb,
                    )
                    if float(clean4_smooth_weight) > 0.0
                    else torch.tensor(0.0, device=device)
                )
                if eff_pb_w > 0.0:
                    lpb_loss = lpb_loss + eff_pb_w * pause_boundary_suppression_loss(
                        live_out, yb_aug, frame_hn=frame_hn, mask=mb_aug, sample_weights=wb,
                        suppress_ch3=bool(pause_suppress_ch3),
                    )
                lm_loss = (
                    float(clean4_hn_weight) * _margin_ramp * clip_topk_hard_negative_bce_loss(
                        live_out, frame_hn, mask=mb_aug, channels=3,
                        topk_frac=float(clean4_hn_topk_frac), sample_weights=wb,
                        margin=clean4_hn_margin,
                    )
                    if float(clean4_hn_weight) > 0.0
                    else torch.tensor(0.0, device=device)
                )
                lc_loss = (
                    float(clean4_count_weight) * soft_count_huber_loss(
                        live_out, yb_aug, mask=mb_aug, delta=float(clean4_count_delta), sample_weights=wb,
                    )
                    if float(clean4_count_weight) > 0.0
                    else torch.tensor(0.0, device=device)
                )
                ljgt_loss = (
                    eff_jgt_w * jgt_30hz_distillation_loss(
                        live_out, jgt_b, mask=mb_aug, frame_hn=frame_hn,
                        rate_weight=1.0, amask_weight=0.0, ss_veto_weight=0.0,
                        window_sec=float(jgt_window_sec), peak_mass=float(jgt_peak_mass),
                    )
                    if (use_jgt and jgt_b is not None and eff_jgt_w > 0.0)
                    else torch.tensor(0.0, device=device)
                )
                live_sup = lf_loss + lpb_loss + lm_loss + lc_loss + ljgt_loss
                if d_alpha > 0.0 and tp_b is not None and tm_b is not None and bool((tm_b > 0.5).any()):
                    ld_loss = distillation_loss(
                        live_out, tp_b, mask=mb_aug, temperature=float(distill_temp), teacher_mask=tm_b,
                    )
                    live_total = (1.0 - d_alpha) * live_sup + d_alpha * ld_loss
                else:
                    live_total = live_sup
                loss = loss + live_total
            elif live is not None:
                live_out = live(((xb_aug - mean_d) / std_d).clamp(-8.0, 8.0))
                lf_loss = event_peak_focal_loss(
                    live_out, yb_aug, gamma=focal_gamma, mask=mb_aug,
                    pos_weight=pos_weight, valley_weight=float(valley_weight),
                    sample_weights=wb, gamma_pos=focal_gamma_pos,
                )
                lc_loss = float(count_loss_weight) * count_calibration_loss(
                    live_out, yb_aug, mask=mb_aug, sample_weights=wb,
                )
                lec_loss = (
                    float(expected_count_weight) * expected_count_loss(live_out, yb_aug, mask=mb_aug)
                    if float(expected_count_weight) > 0.0
                    else torch.tensor(0.0, device=device)
                )
                lm_loss = eff_margin_w * hard_negative_margin_loss(
                    live_out, frame_hn, mask=mb_aug, channels=3, ohem_top_frac=float(ohem_top_frac),
                    sample_weights=wb,
                )
                eff_live_nlse_w = max(eff_nlse_w, eff_preveto_nlse_w)
                lnlse_loss = (
                    eff_live_nlse_w * hard_negative_lse_burst_loss(
                        live_out, frame_hn, mask=mb_aug, channels=3,
                        beta=float(neg_lse_beta), logit_margin=float(neg_lse_margin),
                        topk_frac=float(neg_lse_topk_frac), sample_weights=wb,
                    )
                    if eff_live_nlse_w > 0.0
                    else torch.tensor(0.0, device=device)
                )
                ljgt_loss = (
                    eff_jgt_w * jgt_30hz_distillation_loss(
                        live_out, jgt_b, mask=mb_aug, frame_hn=frame_hn,
                        rate_weight=1.0, amask_weight=float(jgt_distill_amask_weight),
                        ss_veto_weight=float(jgt_distill_ss_veto_weight),
                        window_sec=float(jgt_window_sec),
                        peak_mass=float(jgt_peak_mass),
                    )
                    if (use_jgt and jgt_b is not None and eff_jgt_w > 0.0)
                    else torch.tensor(0.0, device=device)
                )
                lpb_loss = (
                    eff_pb_w * pause_boundary_suppression_loss(
                        live_out, yb_aug, frame_hn=frame_hn, mask=mb_aug, sample_weights=wb,
                        suppress_ch3=bool(pause_suppress_ch3),
                    )
                    if eff_pb_w > 0.0
                    else torch.tensor(0.0, device=device)
                )
                laux_loss = torch.tensor(0.0, device=device)
                if live_aux is not None and float(live_tslib_aux_weight) > 0.0:
                    aux_out = live_aux(((xb_aug - mean_d) / std_d).clamp(-8.0, 8.0))
                    aux_sup = (
                        event_peak_focal_loss(
                            aux_out, yb_aug, gamma=focal_gamma, mask=mb_aug,
                            pos_weight=pos_weight, valley_weight=float(valley_weight),
                            sample_weights=wb, gamma_pos=focal_gamma_pos,
                        )
                        + float(count_loss_weight) * count_calibration_loss(
                            aux_out, yb_aug, mask=mb_aug, sample_weights=wb,
                        )
                        + eff_margin_w * hard_negative_margin_loss(
                            aux_out, frame_hn, mask=mb_aug, channels=3,
                            ohem_top_frac=float(ohem_top_frac), sample_weights=wb,
                        )
                    )
                    aux_kd = distillation_loss(
                        live_out, torch.sigmoid(aux_out.detach()), mask=mb_aug, temperature=float(distill_temp),
                    )
                    laux_loss = 0.5 * aux_sup + float(live_tslib_aux_weight) * aux_kd
                lemam_loss = (
                    eff_emam_w * ema_anchored_distributional_margin_loss(
                        live_out, yb_aug, frame_hn, live_ema_anchor_state,
                        mask=mb_aug, channels=3, target_gap=float(ema_margin_gap),
                        ema_momentum=float(ema_margin_momentum), neg_beta=float(neg_lse_beta),
                        neg_topk_frac=float(neg_lse_topk_frac), sample_weights=wb,
                    )
                    if eff_emam_w > 0.0
                    else torch.tensor(0.0, device=device)
                )
                live_sup = lf_loss + lc_loss + lec_loss + lm_loss + lnlse_loss + lemam_loss + ljgt_loss + lpb_loss + laux_loss
                if d_alpha > 0.0 and tp_b is not None and tm_b is not None and bool((tm_b > 0.5).any()):
                    ld_loss = distillation_loss(
                        live_out, tp_b, mask=mb_aug, temperature=float(distill_temp), teacher_mask=tm_b,
                    )
                    live_total = (1.0 - d_alpha) * live_sup + d_alpha * ld_loss
                    if studio is None:
                        ep_distill = float(ld_loss.item())
                else:
                    live_total = live_sup
                loss = loss + live_total
                if studio is None:
                    ep_focal, ep_count, ep_margin, ep_ec, ep_jgt, ep_nlse, ep_emam, ep_pb = (
                        float(lf_loss.item()), float(lc_loss.item()), float(lm_loss.item()),
                        float(lec_loss.item()), float(ljgt_loss.item()), float(lnlse_loss.item()),
                        float(lemam_loss.item()), float(lpb_loss.item()),
                    )
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if studio is not None and use_ema and (epoch + 1) >= ema_start:
                with torch.no_grad():
                    if ema_studio is None:
                        ema_studio = {k: v.detach().clone() for k, v in studio.state_dict().items()}
                    else:
                        for k, v in studio.state_dict().items():
                            if v.is_floating_point():
                                ema_studio[k].mul_(0.995).add_(v.detach(), alpha=0.005)
                            else:
                                ema_studio[k].copy_(v.detach())
            train_losses.append(float(loss.item()))
            focal_losses.append(ep_focal); count_losses.append(ep_count)
            margin_losses.append(ep_margin); shuffle_losses.append(ep_shuf)
            sc_losses.append(ep_sc); ec_losses.append(ep_ec)
            gate_losses.append(ep_gate); distill_losses.append(ep_distill)
            jgt_losses.append(ep_jgt); nlse_losses.append(ep_nlse); pvn_losses.append(ep_pvn); emam_losses.append(ep_emam); pb_losses.append(ep_pb); density_losses.append(ep_density)
        cur_lr = float(optimizer.param_groups[0]['lr'])
        scheduler.step()
        if use_swa and (epoch + 1) >= swa_start_epoch:
            swa_n += 1
            src_swa = ema_studio if (use_ema and ema_studio is not None) else studio.state_dict()
            swa_studio = update_swa_state(swa_studio, src_swa, swa_n)
        train_mean = sum(train_losses) / max(1, len(train_losses))
        f_mean = sum(focal_losses) / max(1, len(focal_losses))
        c_mean = sum(count_losses) / max(1, len(count_losses))
        m_mean = sum(margin_losses) / max(1, len(margin_losses))
        s_mean = sum(shuffle_losses) / max(1, len(shuffle_losses))
        sc_mean = sum(sc_losses) / max(1, len(sc_losses))
        ec_mean = sum(ec_losses) / max(1, len(ec_losses))
        g_mean = sum(gate_losses) / max(1, len(gate_losses))
        d_mean = sum(distill_losses) / max(1, len(distill_losses))
        jgt_mean = sum(jgt_losses) / max(1, len(jgt_losses))
        nlse_mean = sum(nlse_losses) / max(1, len(nlse_losses))
        pvn_mean = sum(pvn_losses) / max(1, len(pvn_losses))
        emam_mean = sum(emam_losses) / max(1, len(emam_losses))
        pb_mean = sum(pb_losses) / max(1, len(pb_losses))
        density_mean = sum(density_losses) / max(1, len(density_losses))
        sc_tag = f" sc={sc_mean:.4f}" if float(supcon_weight) > 0.0 else ""
        ec_tag = f" expcnt={ec_mean:.4f}" if float(expected_count_weight) > 0.0 else ""
        gate_tag = f" gate={g_mean:.4f}" if (bool(global_gatekeeper) and float(clip_gate_weight) > 0.0) else ""
        distill_tag = f" distill={d_mean:.4f}" if use_distill else ""
        jgt_tag = f" jgt={jgt_mean:.4f}" if use_jgt else ""
        nlse_tag = f" nlse={nlse_mean:.4f}" if float(neg_lse_weight) > 0.0 else ""
        pvn_tag = f" pvnlse={pvn_mean:.4f}" if float(preveto_nlse_weight) > 0.0 else ""
        emam_tag = f" emam={emam_mean:.4f}" if float(ema_margin_weight) > 0.0 else ""
        pb_tag = f" pb={pb_mean:.4f}" if float(pause_boundary_weight) > 0.0 else ""
        density_tag = f" density={density_mean:.4f}" if density_active else ""

        if vx_raw is not None:
            if live is not None:
                live.eval()
            raw_studio_backup = None
            try:
                if studio is not None:
                    if use_ema and ema_studio is not None:
                        raw_studio_backup = copy.deepcopy(studio.state_dict())
                        studio.load_state_dict(ema_studio)
                    studio.eval()
                val_res = _run_validation()
                if val_res is not None:
                    val_mean, val_shuf_mean, val_max_p, ratio, agg80, val_neg_max, neg_fp50, ckpt_score, val_gt_pos = val_res
                    if val_mean < min_val_seen:
                        min_val_seen, min_val_epoch = val_mean, epoch + 1
                    val_drift_cur = 100.0 * (val_mean - min_val_seen) / max(min_val_seen, 1e-6) if (np.isfinite(min_val_seen) and min_val_seen > 0) else 0.0
                    is_eligible = (agg80 >= eff_min_agg80) and (val_drift_cur <= 15.0)
                    if ckpt_min_epoch <= (epoch + 1) <= eff_ckpt_max_epoch:
                        take_ckpt = False
                        if is_eligible:
                            if (not has_eligible_ckpt) or (ckpt_score > best_score):
                                has_eligible_ckpt = True
                                take_ckpt = True
                        elif not has_eligible_ckpt:
                            fb_score = fallback_checkpoint_score(
                                val_mean, agg80, val_neg_max, neg_fp50, min_agg80=eff_min_agg80,
                                val_weight=float(ckpt_val_weight), agg80_weight=float(ckpt_agg80_weight), agg80_cap=float(ckpt_agg80_cap),
                                neg_max_weight=float(ckpt_neg_max_weight), neg_max_thresh=float(ckpt_neg_max_thresh),
                            )
                            if fb_score > best_fb_score:
                                best_fb_score = fb_score
                                take_ckpt = True
                        if take_ckpt:
                            best_score = ckpt_score
                            best_val = val_mean
                            best_epoch = epoch + 1
                            best_agg80 = agg80
                            best_neg_max = val_neg_max
                            best_neg_fp50 = neg_fp50
                            best_val_diag = dict(last_val_diag)
                            if live is not None:
                                best_live = copy.deepcopy(live.state_dict())
                            if studio is not None:
                                best_studio = copy.deepcopy(studio.state_dict())
                        if is_eligible and soup_k >= 2 and studio is not None:
                            if len(top_k_studio) < soup_k or ckpt_score > top_k_studio[-1][0]:
                                snap = {k: v.detach().clone() for k, v in studio.state_dict().items()}
                                top_k_studio.append((float(ckpt_score), epoch + 1, snap))
                                top_k_studio.sort(key=lambda item: item[0], reverse=True)
                                if len(top_k_studio) > soup_k:
                                    top_k_studio.pop()
                    is_probe_ep = (epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs)
                    ep_pareto, gate_shift_abs = {'evaluated': False}, None
                    if is_probe_ep and val_records and studio is not None:
                        ep_pareto = _fr_eval_val_pareto_and_gate(studio, val_records, neg_intervals, device)
                        last_pareto_probe = ep_pareto
                        g_win, g_full = last_val_diag.get('val_gate_prob_win192_pos_p50'), ep_pareto.get('gate_prob_full_session_pos_p50')
                        if g_win is not None and g_full is not None:
                            gate_shift_abs = round(abs(float(g_full) - float(g_win)), 4)
                            ep_pareto['gate_prob_train_serve_shift_abs'] = gate_shift_abs
                    tier_summary = {
                        FR_TIER_NAMES[ti]: {'n_win': st['n'], 'w_mean': round(st['w_sum'] / st['n'], 4), 'focal': round(st['f_sum'] / st['n'], 5)}
                        for ti, st in tier_acc.items() if st['n'] > 0
                    }
                    obs_w_std = float(np.std(np.concatenate(obs_w_vals))) if obs_w_vals else 0.0
                    cfg_w_span = float(tier_w_t.max().item() - tier_w_t.min().item()) if len(tier_w_t) else 0.0
                    tier_noop = (cfg_w_span > 0.05) and (obs_w_std < 1e-4)
                    val_drift_ep = 100.0 * (val_mean - min_val_seen) / max(min_val_seen, 1e-6)
                    ep_alerts = _fr_build_alerts(
                        scope=f"fold_{fold_index}_ep_{epoch+1}", val_corr_p0_p3=last_val_diag.get('val_corr_p0_p3'),
                        val_p3_notch_delta=last_val_diag.get('val_p3_notch_delta'), val_p0_80=float(last_val_diag.get('val_p0_80', 0.0)),
                        val_agg80=float(agg80), has_eligible_ckpt=(has_eligible_ckpt or (epoch + 1) < ckpt_min_epoch),
                        best_val=float(val_mean), min_val_seen=float(min_val_seen), gate_bias_scale=float(gate_bias_scale),
                        gate_shift_abs=gate_shift_abs, gate_bias_shift_p95=ep_pareto.get('gate_bias_full_p95'),
                        dead_pos_count=int((ep_pareto.get('thresholds') or {}).get('0.45', {}).get('dead_pos_gt20', 0)),
                        tier_weight_noop=tier_noop,
                    )
                    _fr_atomic_jsonl_append(telem_jsonl, {
                        'schema_version': 'fr_v2.0', 'fold_index': fold_index, 'epoch': epoch + 1, 'epochs_total': epochs,
                        'lr': round(cur_lr, 8),
                        'train': {'total': round(train_mean, 5), 'focal': round(f_mean, 5), 'count': round(c_mean, 5),
                                  'margin': round(m_mean, 5), 'shuf': round(s_mean, 5), 'sc': round(sc_mean, 5),
                                  'ec': round(ec_mean, 5), 'gate': round(g_mean, 5), 'distill': round(d_mean, 5),
                                  'jgt': round(jgt_mean, 5), 'nlse': round(nlse_mean, 5), 'pvnlse': round(pvn_mean, 5),
                                  'emam': round(emam_mean, 5), 'pb': round(pb_mean, 5), 'density': round(density_mean, 5)},
                        'tier_losses': {**tier_summary, 'weight_applied_check': {'observed_w_std': round(obs_w_std, 5), 'is_noop': tier_noop}},
                        'val': {'val_loss': round(val_mean, 5), 'val_shuf': round(val_shuf_mean, 5), 'val_max_p': round(val_max_p, 4),
                                'val_pos_ratio': round(ratio, 3), 'val_agg80': round(agg80, 4), 'val_neg_max': round(val_neg_max, 4),
                                'val_neg_fp50': round(neg_fp50, 5), 'ckpt_score': round(ckpt_score, 5),
                                'is_eligible': bool(is_eligible), 'has_eligible_ckpt': bool(has_eligible_ckpt),
                                'min_val_so_far': round(min_val_seen, 5), 'min_val_epoch': int(min_val_epoch),
                                'val_drift_pct': round(val_drift_ep, 2), **last_val_diag},
                        'pareto_probe': ep_pareto, 'alerts': ep_alerts,
                    })
                    if is_probe_ep:
                        r_p0p3 = last_val_diag.get('val_corr_p0_p3')
                        r_tag = f" r_p0p3={r_p0p3:+.3f}" if r_p0p3 is not None else ""
                        p080_tag = f" p0_80={last_val_diag.get('val_p0_80', 0.0):.2f}"
                        p75 = (ep_pareto.get('thresholds') or {}).get('0.75')
                        p75_tag = f" val@0.75={p75['strict_acc']:.1f}%/{p75['neg_fp']}FP" if p75 else ""
                        print(f"[v20] epoch={epoch+1}/{epochs} lr={cur_lr:.2e} train={train_mean:.4f} "
                              f"(focal={f_mean:.4f} count={c_mean:.4f} margin={m_mean:.4f} shuf={s_mean:.4f}{sc_tag}{ec_tag}{gate_tag}{distill_tag}{jgt_tag}{nlse_tag}{pvn_tag}{emam_tag}{pb_tag}{density_tag}) "
                              f"val={val_mean:.4f} val_shuf={val_shuf_mean:.4f} val_max_p={val_max_p:.3f} "
                              f"val_pos_ratio={ratio:.2f}{p080_tag} val_agg80={agg80:.2f}{r_tag} val_neg_max={val_neg_max:.3f} "
                              f"val_neg_fp50={neg_fp50:.4f} ckpt_score={ckpt_score:.4f}{p75_tag}", flush=True)
                        for al in ep_alerts:
                            if al['severity'] == 'CRITICAL':
                                print(f"[v20][ALERT:{al['code']}] {al['detail']}", flush=True)
                    if epochs >= 20 and epoch + 1 == 20 and val_gt_pos > 0:
                        if val_max_p < 0.35 or ratio < 0.15 or ratio > 8.0:
                            raise RuntimeError(
                                f"Fail-fast abort at epoch 20: collapse detected "
                                f"(val_max_p={val_max_p:.3f}, val_pos_ratio={ratio:.2f})"
                            )
            finally:
                if raw_studio_backup is not None and studio is not None:
                    studio.load_state_dict(raw_studio_backup)
        elif epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"[v20] refit epoch={epoch+1}/{epochs} lr={cur_lr:.2e} train={train_mean:.4f} "
                  f"(focal={f_mean:.4f} count={c_mean:.4f} margin={m_mean:.4f} shuf={s_mean:.4f}{sc_tag}{ec_tag}{gate_tag}{distill_tag}{jgt_tag}{nlse_tag}{pvn_tag}{emam_tag}{pb_tag}{density_tag})", flush=True)

    # Validation-gated Top-K Checkpoint Soup (averages top-K best-val epochs from the generalization sweet spot)
    if soup_k >= 2 and len(top_k_studio) >= 2 and studio is not None and vx_raw is not None:
        if live is not None:
            if best_live is not None:
                live.load_state_dict(best_live)
            live.eval()
        soup_state = average_state_dicts([st for _, _, st in top_k_studio])
        studio.load_state_dict(soup_state)
        studio.eval()
        soup_res = _run_validation()
        if soup_res is not None:
            soup_val, _, _, _, soup_agg80, soup_neg_max, soup_neg_fp50, soup_score, _ = soup_res
            soup_eps = [ep for _, ep, _ in top_k_studio]
            print(
                f"[v20] Soup eval (k={len(top_k_studio)}, epochs={soup_eps}): val={soup_val:.4f} "
                f"agg80={soup_agg80:.2f} neg_max={soup_neg_max:.3f} neg_fp50={soup_neg_fp50:.4f} "
                f"ckpt_score={soup_score:.4f} vs best_single={best_score:.4f}",
                flush=True,
            )
            soup_eligible = soup_agg80 >= eff_min_agg80
            if soup_eligible and ((not has_eligible_ckpt) or (soup_score > best_score)):
                best_score = soup_score
                best_val = soup_val
                best_agg80 = soup_agg80
                best_neg_max = soup_neg_max
                best_neg_fp50 = soup_neg_fp50
                best_val_diag = dict(last_val_diag)
                best_studio = copy.deepcopy(soup_state)
                has_eligible_ckpt = True
                print(f"[v20] Soup adopted (ckpt_score={soup_score:.4f}, epochs={soup_eps})", flush=True)

    # Validation-gated SWA adoption (zero-risk: only beats single-epoch checkpoint on OOF val if strictly better)
    if use_swa and swa_studio is not None and swa_n >= 2 and studio is not None and vx_raw is not None:
        if live is not None:
            if best_live is not None:
                live.load_state_dict(best_live)
            live.eval()
        studio.load_state_dict(swa_studio)
        studio.eval()
        swa_res = _run_validation()
        if swa_res is not None:
            swa_val, _, _, _, swa_agg80, swa_neg_max, swa_neg_fp50, swa_score, _ = swa_res
            print(
                f"[v20] SWA eval (n={swa_n}, start_ep={swa_start_epoch}): val={swa_val:.4f} "
                f"agg80={swa_agg80:.2f} neg_max={swa_neg_max:.3f} neg_fp50={swa_neg_fp50:.4f} "
                f"ckpt_score={swa_score:.4f} vs best_single={best_score:.4f}",
                flush=True,
            )
            swa_eligible = swa_agg80 >= eff_min_agg80
            adopt_swa = (
                (swa_eligible and ((not has_eligible_ckpt) or (swa_score > best_score)))
                or (not has_eligible_ckpt and best_studio is None)
            )
            if adopt_swa:
                best_score = swa_score
                best_val = swa_val
                best_agg80 = swa_agg80
                best_neg_max = swa_neg_max
                best_neg_fp50 = swa_neg_fp50
                best_val_diag = dict(last_val_diag)
                best_studio = copy.deepcopy(swa_studio)
                has_eligible_ckpt = has_eligible_ckpt or swa_eligible
                print(f"[v20] SWA ADOPTED (n={swa_n}) over single-epoch checkpoint!", flush=True)

    if best_epoch > 0:
        val_drift_best = 100.0 * (best_val - min_val_seen) / max(min_val_seen, 1e-6) if (np.isfinite(min_val_seen) and min_val_seen > 0) else 0.0
        print(
            f"[v20] selected best_epoch={best_epoch}/{epochs} "
            f"(ckpt_window={ckpt_min_epoch}..{eff_ckpt_max_epoch}, eligible={has_eligible_ckpt}, min_val={min_val_seen:.4f}@ep{min_val_epoch}, drift={val_drift_best:+.1f}%) "
            f"best_score={best_score:.4f} best_val={best_val:.4f} "
            f"best_agg80={best_agg80:.2f} best_neg_max={best_neg_max:.3f} best_neg_fp50={best_neg_fp50:.4f}",
            flush=True,
        )
        if telemetry_dir is not None and fold_index is not None:
            sel_diag = best_val_diag if best_val_diag else last_val_diag
            best_pareto_probe = last_pareto_probe
            if studio is not None and best_studio is not None and val_records:
                studio.load_state_dict(best_studio)
                studio.eval()
                best_pareto_probe = _fr_eval_val_pareto_and_gate(studio, val_records, neg_intervals, device)
                g_win_b = sel_diag.get('val_gate_prob_win192_pos_p50')
                g_full_b = best_pareto_probe.get('gate_prob_full_session_pos_p50')
                if g_win_b is not None and g_full_b is not None:
                    best_pareto_probe['gate_prob_train_serve_shift_abs'] = round(abs(float(g_full_b) - float(g_win_b)), 4)
            fold_alerts = _fr_build_alerts(
                scope=f"oof_fold_{int(fold_index)}", val_corr_p0_p3=sel_diag.get('val_corr_p0_p3'),
                val_p3_notch_delta=sel_diag.get('val_p3_notch_delta'), val_p0_80=float(sel_diag.get('val_p0_80', 0.0)),
                val_agg80=float(best_agg80), has_eligible_ckpt=bool(has_eligible_ckpt),
                best_val=float(best_val), min_val_seen=float(min_val_seen), gate_bias_scale=float(gate_bias_scale),
                gate_shift_abs=best_pareto_probe.get('gate_prob_train_serve_shift_abs'),
                gate_bias_shift_p95=best_pareto_probe.get('gate_bias_full_p95'),
                dead_pos_count=int((best_pareto_probe.get('thresholds') or {}).get('0.45', {}).get('dead_pos_gt20', 0)),
            )
            sum_path = Path(telemetry_dir) / f"fold_{int(fold_index)}_summary.json"
            _fr_atomic_json_write(sum_path, {
                'schema_version': 'fr_v2.0', 'fold_index': int(fold_index), 'selected_best_epoch': int(best_epoch),
                'epochs_total': int(epochs), 'ckpt_min_epoch': int(ckpt_min_epoch), 'ckpt_max_epoch': int(eff_ckpt_max_epoch), 'has_eligible_ckpt': bool(has_eligible_ckpt),
                'min_val_seen': round(float(min_val_seen), 5), 'min_val_epoch': int(min_val_epoch),
                'best_val': round(float(best_val), 5), 'val_drift_pct': round(float(val_drift_best), 2),
                'best_score': round(float(best_score), 5), 'best_agg80': round(float(best_agg80), 4),
                'best_neg_max': round(float(best_neg_max), 4), 'best_neg_fp50': round(float(best_neg_fp50), 5),
                'val_diag': dict(sel_diag), 'pareto_probe': best_pareto_probe, 'alerts': fold_alerts,
            })
    if live is not None and best_live is not None:
        live.load_state_dict(best_live)
    if studio is not None:
        if best_studio is not None:
            studio.load_state_dict(best_studio)
        elif use_swa and swa_studio is not None:
            studio.load_state_dict(swa_studio)
            print(f"[v20] refit-final loaded SWA studio weights (n={swa_n}, start_ep={swa_start_epoch})", flush=True)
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
    p.add_argument('--config', type=Path, default=None,
                   help='Optional active_config.json single source of truth; explicit CLI flags override JSON values')
    p.add_argument('--features', type=Path, default=Path('training/dataset/features_v18.jvxbin'))
    p.add_argument('--out-dir', type=Path, default=Path('training/models'))
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--oof-epochs', type=int, default=None,
                   help='If > 0, train 5 source-disjoint OOF models and save oof_studio_scores_v20.npz before 100% refit')
    p.add_argument('--groups', type=Path, default=Path('training/dataset/verified_groups.csv'))
    p.add_argument('--intervals', type=Path, default=Path('training/dataset/intervals.csv'))
    p.add_argument('--dataset-dir', type=Path, default=Path('training/dataset'))
    p.add_argument('--mode', choices=['full', 'oof-fold', 'refit-final'], default='full')
    p.add_argument('--fold-index', type=int, choices=range(5))
    p.add_argument('--studio-only', action='store_true')
    p.add_argument('--live-only', action='store_true')
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--num-threads', type=int)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--warmup-epochs', type=int, default=None)
    p.add_argument('--pos-weight', type=float, default=None)
    p.add_argument('--focal-gamma', type=float, default=None)
    p.add_argument('--count-loss-weight', type=float, default=None)
    p.add_argument('--expected-count-weight', type=float, default=None)
    p.add_argument('--studio-arch', choices=['v18', 'v20', 'v21_glu'], default=None)
    p.add_argument('--no-ema', action='store_true')
    p.add_argument('--hard-neg-mult', type=float, default=None)
    p.add_argument('--margin-weight', type=float, default=None)
    p.add_argument('--shuffle-loss-weight', type=float, default=None)
    p.add_argument('--shuffle-veto-scale', type=float, default=None)
    p.add_argument('--shuffle-veto-thresh', type=float, default=None)
    p.add_argument('--weight-decay', type=float, default=None)
    p.add_argument('--p-audio-dropout', type=float, default=None)
    p.add_argument('--p-ch19-drop', type=float, default=None)
    p.add_argument('--head-dropout', type=float, default=None)
    p.add_argument('--studio-hidden', type=int, default=None)
    p.add_argument('--feature-noise-std', type=float, default=None)
    p.add_argument('--time-mask-prob', type=float, default=None)
    p.add_argument('--p-wrist-y-drop', type=float, default=None)
    p.add_argument('--p-extra24-drop', type=float, default=None)
    p.add_argument('--p-low-lift-aug', type=float, default=None)
    p.add_argument('--ckpt-min-agg80', type=float, default=None)
    p.add_argument('--p-time-stretch', type=float, default=None)
    p.add_argument('--valley-weight', type=float, default=None)
    p.add_argument('--ohem-top-frac', type=float, default=None)
    p.add_argument('--supcon-weight', type=float, default=None)
    p.add_argument('--supcon-temp', type=float, default=None)
    p.add_argument('--supcon-proj-dim', type=int, default=None)
    p.add_argument('--group-dro-eta', type=float, default=None)
    p.add_argument('--swa-start-frac', type=float, default=None)
    p.add_argument('--soup-top-k', type=int, default=None)
    p.add_argument('--low-lift-scale-min', type=float, default=None)
    p.add_argument('--exclude-ijrc', action=argparse.BooleanOptionalAction, default=None,
                   help='Exclude IJRC sprint videos (is_ijrc==1) from training and OOF grouped CV')
    p.add_argument('--global-gatekeeper', action=argparse.BooleanOptionalAction, default=None,
                   help='Enable attentive global window gatekeeper on StudioMultiScaleGru')
    p.add_argument('--clip-gate-weight', type=float, default=None)
    p.add_argument('--gate-bias-scale', type=float, default=None,
                   help='Inference logit bias scale for global gatekeeper (0.0 = auxiliary-only supervision)')
    p.add_argument('--ssl-pretrain-epochs', type=int, default=None)
    p.add_argument('--ssl-mask-ratio', type=float, default=None)
    p.add_argument('--distill-alpha', type=float, default=None)
    p.add_argument('--distill-temp', type=float, default=None)
    p.add_argument('--jgt-distill-npz', type=Path, default=None,
                   help='Optional JGT-v12.1 30Hz Global Teacher OOF distillation archive (.npz)')
    p.add_argument('--jgt-distill-weight', type=float, default=None)
    p.add_argument('--jgt-distill-amask-weight', type=float, default=None)
    p.add_argument('--jgt-distill-ss-veto-weight', type=float, default=None)
    p.add_argument('--jgt-tier1-boost', type=float, default=None)
    p.add_argument('--jgt-window-sec', type=float, default=None)
    p.add_argument('--jgt-warmup-epochs', type=int, default=None)
    p.add_argument('--jgt-peak-mass', type=float, default=None)
    p.add_argument('--neg-lse-weight', type=float, default=None)
    p.add_argument('--neg-lse-beta', type=float, default=None)
    p.add_argument('--neg-lse-margin', type=float, default=None)
    p.add_argument('--neg-lse-topk-frac', type=float, default=None)
    p.add_argument('--preveto-nlse-weight', type=float, default=None)
    p.add_argument('--shuf-fp-boost', type=float, default=None)
    p.add_argument('--pause-boundary-weight', type=float, default=None)
    p.add_argument('--pause-suppress-ch3', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--ckpt-max-epoch', type=int, default=None)
    p.add_argument('--extra-loss-weighting', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--extra-max-windows', type=int, default=None)
    p.add_argument('--extra-neg-ratio', type=float, default=None)
    p.add_argument('--studio-tslib-enhance', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--p-mag-warp', type=float, default=None)
    p.add_argument('--p-win-warp', type=float, default=None)
    p.add_argument('--live-tslib-aux-weight', type=float, default=None)
    p.add_argument('--focal-gamma-pos', type=float, default=None)
    p.add_argument('--ema-margin-weight', type=float, default=None)
    p.add_argument('--ema-margin-gap', type=float, default=None)
    p.add_argument('--ema-margin-momentum', type=float, default=None)
    p.add_argument('--ckpt-val-weight', type=float, default=None)
    p.add_argument('--ckpt-agg80-weight', type=float, default=None)
    p.add_argument('--ckpt-agg80-cap', type=float, default=None)
    p.add_argument('--ckpt-neg-max-weight', type=float, default=None)
    p.add_argument('--ckpt-neg-max-thresh', type=float, default=None)
    p.add_argument('--loss-mode', type=str, default=None, choices=['legacy', 'clean4'])
    p.add_argument('--clean4-tversky-weight', type=float, default=None)
    p.add_argument('--clean4-tversky-delta', type=float, default=None)
    p.add_argument('--clean4-smooth-weight', type=float, default=None)
    p.add_argument('--clean4-smooth-tau', type=float, default=None)
    p.add_argument('--clean4-hn-weight', type=float, default=None)
    p.add_argument('--clean4-hn-topk-frac', type=float, default=None)
    p.add_argument('--clean4-hn-margin', type=float, default=None)
    p.add_argument('--clean4-count-weight', type=float, default=None)
    p.add_argument('--clean4-count-delta', type=float, default=None)
    p.add_argument('--live-arch', type=str, default=None, choices=['jvx9', 'jvx10_rglru', 'jvx10_mingru'])
    p.add_argument('--live-hidden', type=int, default=None)
    p.add_argument('--live-layers', type=int, default=None)
    p.add_argument('--em-relabel-oof-dir', type=Path, default=None,
                   help='exp-088a: dir of frozen oof_fold_*.npz for 1-iter EM/DP pseudo-peak relabeling (default OFF)')
    p.add_argument('--em-relabel-blend', type=float, default=None,
                   help='exp-088a blend in [0,1]: 0=original targets (default), 1=full DP pseudo-peaks')
    p.add_argument('--em-kinematic-alpha', type=float, default=None,
                   help='exp-088a kinematic prior weight in DP score (default 0.25)')
    p.add_argument('--em-min-gap-frames', type=int, default=None,
                   help='exp-088a minimum DP peak spacing in frames (default 3)')
    p.add_argument('--use-density-head', action=argparse.BooleanOptionalAction, default=None,
                   help='exp-089a auxiliary 1D density head (default OFF; stripped from ONNX export)')
    p.add_argument('--density-ot-weight', type=float, default=None,
                   help='exp-089a density OT loss weight (default 0.0 = OFF; requires --use-density-head)')
    p.add_argument('--density-count-weight', type=float, default=None,
                   help='exp-089a count-integral vs W1 balance inside density loss (default 0.5)')
    args = p.parse_args()
    cfg_model, cfg_train = {}, {}
    if args.config is not None:
        raw_cfg = json.loads(args.config.read_text(encoding='utf-8'))
        cfg_model = raw_cfg.get('model') or {}
        cfg_train = raw_cfg.get('training') or {}
    def _pick(cli_val, cfg_dict, key, fallback):
        if cli_val is not None:
            return cli_val
        return cfg_dict.get(key, fallback)
    args.epochs = int(_pick(args.epochs, cfg_train, 'epochs', 1))
    args.oof_epochs = int(_pick(args.oof_epochs, cfg_train, 'oof_epochs', 0))
    args.batch_size = int(_pick(args.batch_size, cfg_train, 'batch_size', 64))
    args.lr = float(_pick(args.lr, cfg_train, 'lr', 8e-4))
    args.warmup_epochs = int(_pick(args.warmup_epochs, cfg_train, 'warmup_epochs', 5))
    args.pos_weight = float(_pick(args.pos_weight, cfg_train, 'pos_weight', 3.0))
    args.focal_gamma = float(_pick(args.focal_gamma, cfg_train, 'focal_gamma', 1.5))
    args.count_loss_weight = float(_pick(args.count_loss_weight, cfg_train, 'count_loss_weight', 0.15))
    args.expected_count_weight = float(_pick(args.expected_count_weight, cfg_train, 'expected_count_weight', 0.0))
    args.hard_neg_mult = float(_pick(args.hard_neg_mult, cfg_train, 'hard_neg_mult', 2.5))
    args.studio_arch = str(_pick(args.studio_arch, cfg_model, 'studio_arch', 'v20'))
    args.margin_weight = float(_pick(args.margin_weight, cfg_model, 'margin_weight', 0.4))
    args.shuffle_loss_weight = float(_pick(args.shuffle_loss_weight, cfg_model, 'shuffle_loss_weight', 0.5))
    args.shuffle_veto_scale = float(_pick(args.shuffle_veto_scale, cfg_model, 'shuffle_veto_scale', 3.0))
    args.shuffle_veto_thresh = float(_pick(args.shuffle_veto_thresh, cfg_model, 'shuffle_veto_thresh', 0.50))
    args.weight_decay = float(_pick(args.weight_decay, cfg_train, 'weight_decay', 2e-3))
    args.p_audio_dropout = float(_pick(args.p_audio_dropout, cfg_train, 'p_audio_dropout', 0.35))
    args.p_ch19_drop = float(_pick(args.p_ch19_drop, cfg_train, 'p_ch19_drop', 0.70))
    args.head_dropout = float(_pick(args.head_dropout, cfg_model, 'head_dropout', 0.25))
    args.studio_hidden = int(_pick(args.studio_hidden, cfg_model, 'studio_hidden', 48))
    args.feature_noise_std = float(_pick(args.feature_noise_std, cfg_train, 'feature_noise_std', 0.0))
    args.time_mask_prob = float(_pick(args.time_mask_prob, cfg_train, 'time_mask_prob', 0.0))
    args.p_wrist_y_drop = float(_pick(args.p_wrist_y_drop, cfg_train, 'p_wrist_y_drop', 0.0))
    args.p_extra24_drop = float(_pick(args.p_extra24_drop, cfg_train, 'p_extra24_drop', 0.0))
    args.p_low_lift_aug = float(_pick(args.p_low_lift_aug, cfg_train, 'p_low_lift_aug', 0.0))
    args.ckpt_min_agg80 = float(_pick(args.ckpt_min_agg80, cfg_train, 'ckpt_min_agg80', 0.20))
    args.p_time_stretch = float(_pick(args.p_time_stretch, cfg_train, 'p_time_stretch', 0.0))
    args.valley_weight = float(_pick(args.valley_weight, cfg_train, 'valley_weight', 0.0))
    args.ohem_top_frac = float(_pick(args.ohem_top_frac, cfg_train, 'ohem_top_frac', 0.0))
    args.supcon_weight = float(_pick(args.supcon_weight, cfg_train, 'supcon_weight', 0.0))
    args.supcon_temp = float(_pick(args.supcon_temp, cfg_train, 'supcon_temp', 0.10))
    args.supcon_proj_dim = int(_pick(args.supcon_proj_dim, cfg_train, 'supcon_proj_dim', 32))
    args.group_dro_eta = float(_pick(args.group_dro_eta, cfg_train, 'group_dro_eta', 0.0))
    args.swa_start_frac = float(_pick(args.swa_start_frac, cfg_train, 'swa_start_frac', 0.0))
    args.soup_top_k = int(_pick(args.soup_top_k, cfg_train, 'soup_top_k', 0))
    args.low_lift_scale_min = float(_pick(args.low_lift_scale_min, cfg_train, 'low_lift_scale_min', 0.55))
    args.exclude_ijrc = bool(_pick(args.exclude_ijrc, cfg_train, 'exclude_ijrc', False))
    args.global_gatekeeper = bool(_pick(args.global_gatekeeper, cfg_model, 'global_gatekeeper', cfg_train.get('global_gatekeeper', False)))
    args.clip_gate_weight = float(_pick(args.clip_gate_weight, cfg_model, 'clip_gate_weight', cfg_train.get('clip_gate_weight', 0.35)))
    args.gate_bias_scale = float(_pick(args.gate_bias_scale, cfg_model, 'gate_bias_scale', cfg_train.get('gate_bias_scale', 1.0)))
    args.ssl_pretrain_epochs = int(_pick(args.ssl_pretrain_epochs, cfg_train, 'ssl_pretrain_epochs', 0))
    args.ssl_mask_ratio = float(_pick(args.ssl_mask_ratio, cfg_train, 'ssl_mask_ratio', 0.30))
    args.distill_alpha = float(_pick(args.distill_alpha, cfg_train, 'distill_alpha', 0.0))
    args.distill_temp = float(_pick(args.distill_temp, cfg_train, 'distill_temp', 2.0))
    jgt_npz_cfg = _pick(args.jgt_distill_npz, cfg_train, 'jgt_distill_npz', None)
    if jgt_npz_cfg:
        args.jgt_distill_npz = Path(jgt_npz_cfg)
    else:
        default_jgt_npz = Path(args.dataset_dir) / 'jgt_v12_full_30hz_distill.npz'
        args.jgt_distill_npz = default_jgt_npz if default_jgt_npz.is_file() else None
    args.jgt_distill_weight = float(_pick(args.jgt_distill_weight, cfg_train, 'jgt_distill_weight', 0.0))
    args.jgt_distill_amask_weight = float(_pick(args.jgt_distill_amask_weight, cfg_train, 'jgt_distill_amask_weight', 0.35))
    args.jgt_distill_ss_veto_weight = float(_pick(args.jgt_distill_ss_veto_weight, cfg_train, 'jgt_distill_ss_veto_weight', 0.40))
    args.jgt_tier1_boost = float(_pick(args.jgt_tier1_boost, cfg_train, 'jgt_tier1_boost', 1.35))
    args.jgt_window_sec = float(_pick(args.jgt_window_sec, cfg_train, 'jgt_window_sec', 2.0))
    args.jgt_warmup_epochs = int(_pick(args.jgt_warmup_epochs, cfg_train, 'jgt_warmup_epochs', 0))
    args.jgt_peak_mass = float(_pick(args.jgt_peak_mass, cfg_train, 'jgt_peak_mass', JGT_PEAK_MASS))
    args.neg_lse_weight = float(_pick(args.neg_lse_weight, cfg_train, 'neg_lse_weight', 0.0))
    args.neg_lse_beta = float(_pick(args.neg_lse_beta, cfg_train, 'neg_lse_beta', 4.0))
    args.neg_lse_margin = float(_pick(args.neg_lse_margin, cfg_train, 'neg_lse_margin', -2.45))
    args.neg_lse_topk_frac = float(_pick(args.neg_lse_topk_frac, cfg_train, 'neg_lse_topk_frac', 0.10))
    args.preveto_nlse_weight = float(_pick(args.preveto_nlse_weight, cfg_train, 'preveto_nlse_weight', 0.0))
    args.shuf_fp_boost = float(_pick(args.shuf_fp_boost, cfg_train, 'shuf_fp_boost', 0.0))
    args.pause_boundary_weight = float(_pick(args.pause_boundary_weight, cfg_train, 'pause_boundary_weight', 0.0))
    args.pause_suppress_ch3 = bool(_pick(args.pause_suppress_ch3, cfg_train, 'pause_suppress_ch3', False))
    args.ckpt_max_epoch = int(_pick(args.ckpt_max_epoch, cfg_train, 'ckpt_max_epoch', 0))
    args.extra_loss_weighting = bool(_pick(args.extra_loss_weighting, cfg_train, 'extra_loss_weighting', False))
    args.extra_max_windows = int(_pick(args.extra_max_windows, cfg_train, 'extra_max_windows', 0))
    args.extra_neg_ratio = float(_pick(args.extra_neg_ratio, cfg_train, 'extra_neg_ratio', 0.60))
    args.studio_tslib_enhance = bool(_pick(args.studio_tslib_enhance, cfg_model, 'studio_tslib_enhance', cfg_train.get('studio_tslib_enhance', False)))
    args.p_mag_warp = float(_pick(args.p_mag_warp, cfg_train, 'p_mag_warp', 0.0))
    args.p_win_warp = float(_pick(args.p_win_warp, cfg_train, 'p_win_warp', 0.0))
    args.live_tslib_aux_weight = float(_pick(args.live_tslib_aux_weight, cfg_train, 'live_tslib_aux_weight', 0.0))
    _fgp = _pick(args.focal_gamma_pos, cfg_train, 'focal_gamma_pos', None)
    args.focal_gamma_pos = float(_fgp) if _fgp is not None else None
    args.ema_margin_weight = float(_pick(args.ema_margin_weight, cfg_train, 'ema_margin_weight', 0.0))
    args.ema_margin_gap = float(_pick(args.ema_margin_gap, cfg_train, 'ema_margin_gap', 1.20))
    args.ema_margin_momentum = float(_pick(args.ema_margin_momentum, cfg_train, 'ema_margin_momentum', 0.95))
    args.ckpt_val_weight = float(_pick(args.ckpt_val_weight, cfg_train, 'ckpt_val_weight', 0.65))
    args.ckpt_agg80_weight = float(_pick(args.ckpt_agg80_weight, cfg_train, 'ckpt_agg80_weight', 0.60))
    args.ckpt_agg80_cap = float(_pick(args.ckpt_agg80_cap, cfg_train, 'ckpt_agg80_cap', 0.55))
    args.ckpt_neg_max_weight = float(_pick(args.ckpt_neg_max_weight, cfg_train, 'ckpt_neg_max_weight', 0.60))
    args.target_signal_mode = str(cfg_train.get('target_signal_mode', 'legacy_bilateral'))
    args.ckpt_neg_max_thresh = float(_pick(args.ckpt_neg_max_thresh, cfg_train, 'ckpt_neg_max_thresh', 0.70))
    args.loss_mode = str(_pick(args.loss_mode, cfg_train, 'loss_mode', 'legacy'))
    args.clean4_tversky_weight = float(_pick(args.clean4_tversky_weight, cfg_train, 'clean4_tversky_weight', 0.35))
    args.clean4_tversky_delta = float(_pick(args.clean4_tversky_delta, cfg_train, 'clean4_tversky_delta', 0.60))
    args.clean4_smooth_weight = float(_pick(args.clean4_smooth_weight, cfg_train, 'clean4_smooth_weight', 0.15))
    args.clean4_smooth_tau = float(_pick(args.clean4_smooth_tau, cfg_train, 'clean4_smooth_tau', 4.0))
    args.clean4_hn_weight = float(_pick(args.clean4_hn_weight, cfg_train, 'clean4_hn_weight', 1.25))
    args.clean4_hn_topk_frac = float(_pick(args.clean4_hn_topk_frac, cfg_train, 'clean4_hn_topk_frac', 0.10))
    _raw_c4_margin = _pick(args.clean4_hn_margin, cfg_train, 'clean4_hn_margin', None)
    args.clean4_hn_margin = None if _raw_c4_margin is None else float(_raw_c4_margin)
    args.clean4_count_weight = float(_pick(args.clean4_count_weight, cfg_train, 'clean4_count_weight', 0.35))
    args.clean4_count_delta = float(_pick(args.clean4_count_delta, cfg_train, 'clean4_count_delta', 1.5))
    args.live_arch = str(_pick(args.live_arch, cfg_model, 'live_arch', 'jvx9'))
    args.live_hidden = int(_pick(args.live_hidden, cfg_model, 'live_hidden', 48))
    args.live_layers = int(_pick(args.live_layers, cfg_model, 'live_layers', 3))
    _em_oof_dir = _pick(args.em_relabel_oof_dir, cfg_train, 'em_relabel_oof_dir', None)
    args.em_relabel_oof_dir = str(_em_oof_dir) if _em_oof_dir else None
    args.em_relabel_blend = float(_pick(args.em_relabel_blend, cfg_train, 'em_relabel_blend', 0.0))
    args.em_kinematic_alpha = float(_pick(args.em_kinematic_alpha, cfg_train, 'em_kinematic_alpha', 0.25))
    args.em_min_gap_frames = int(_pick(args.em_min_gap_frames, cfg_train, 'em_min_gap_frames', 3))
    args.use_density_head = bool(_pick(args.use_density_head, cfg_model, 'use_density_head', cfg_train.get('use_density_head', False)))
    args.density_ot_weight = float(_pick(args.density_ot_weight, cfg_train, 'density_ot_weight', cfg_model.get('density_ot_weight', 0.0)))
    args.density_count_weight = float(_pick(args.density_count_weight, cfg_train, 'density_count_weight', cfg_model.get('density_count_weight', 0.5)))
    if args.extra_max_windows < -1:
        p.error('--extra-max-windows must be >= -1 (-1=auto, 0=off, >0=cap)')
    if not 0.0 <= args.em_relabel_blend <= 1.0:
        p.error('--em-relabel-blend must be in [0.0, 1.0]')
    if not 0.0 <= args.em_kinematic_alpha <= 1.0:
        p.error('--em-kinematic-alpha must be in [0.0, 1.0]')
    if args.em_min_gap_frames < 1:
        p.error('--em-min-gap-frames must be >= 1')
    if not np.isfinite(args.density_ot_weight) or args.density_ot_weight < 0.0:
        p.error('--density-ot-weight must be finite and >= 0')
    if not np.isfinite(args.density_count_weight) or args.density_count_weight < 0.0:
        p.error('--density-count-weight must be finite and >= 0')
    if not (0.0 <= args.extra_neg_ratio <= 1.0):
        p.error('--extra-neg-ratio must be in [0.0, 1.0]')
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
    if args.exclude_ijrc:
        records, n_excluded_ijrc = filter_ijrc_records(records, exclude_ijrc=True)
        print(f"[v20] Excluded {n_excluded_ijrc} IJRC videos (is_ijrc==1); {len(records)} records remaining", flush=True)
    groups_map = load_verified_groups_map(args.groups)
    folds = validate_training_sources(records, groups_map, args.dataset_dir)
    neg_intervals = load_negative_intervals_map(args.intervals) if args.intervals.exists() else None
    jgt_distill_map = None
    if args.jgt_distill_npz is not None:
        jgt_distill_map = load_jgt_distill_npz(
            args.jgt_distill_npz, args.dataset_dir, tier1_boost=args.jgt_tier1_boost,
        )
        matched_jgt = sorted({
            normalize_video_stem(str(r.get('name', '')).removesuffix('#mlkit'))
            for r in records
            if int(r.get('gt_jumps', 0)) > 0
            and normalize_video_stem(str(r.get('name', '')).removesuffix('#mlkit')) in jgt_distill_map
        })
        print(
            f"[v20] Loaded JGT-v12 30Hz Teacher archive {args.jgt_distill_npz}: "
            f"{len(jgt_distill_map)} teacher stems, {len(matched_jgt)} matched positive videos "
            f"(jgt_w={args.jgt_distill_weight:.2f}, amask_w={args.jgt_distill_amask_weight:.2f}, "
            f"ss_w={args.jgt_distill_ss_veto_weight:.2f}, tier1_boost={args.jgt_tier1_boost:.2f}, "
            f"win_s={args.jgt_window_sec:.1f})",
            flush=True,
        )
    elif args.jgt_distill_weight > 0.0:
        print(
            f"[v20] WARNING: jgt_distill_weight={args.jgt_distill_weight:.2f} configured but "
            f"--jgt-distill-npz not provided; continuing without JGT 30Hz distillation",
            flush=True,
        )
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hp = dict(lr=args.lr, warmup_epochs=args.warmup_epochs, pos_weight=args.pos_weight,
              focal_gamma=args.focal_gamma, count_loss_weight=args.count_loss_weight,
              studio_arch=args.studio_arch, use_ema=not args.no_ema, hard_neg_mult=args.hard_neg_mult,
              margin_weight=args.margin_weight, shuffle_loss_weight=args.shuffle_loss_weight,
              shuffle_veto_scale=args.shuffle_veto_scale, shuffle_veto_thresh=args.shuffle_veto_thresh,
              weight_decay=args.weight_decay, p_audio_dropout=args.p_audio_dropout,
              p_ch19_drop=args.p_ch19_drop, head_dropout=args.head_dropout,
              studio_hidden=args.studio_hidden, feature_noise_std=args.feature_noise_std,
              time_mask_prob=args.time_mask_prob, p_wrist_y_drop=args.p_wrist_y_drop,
              p_extra24_drop=args.p_extra24_drop,
              p_low_lift_aug=args.p_low_lift_aug,
              ckpt_min_agg80=args.ckpt_min_agg80,
              p_time_stretch=args.p_time_stretch,
              valley_weight=args.valley_weight,
              ohem_top_frac=args.ohem_top_frac,
              supcon_weight=args.supcon_weight,
              supcon_temp=args.supcon_temp,
              supcon_proj_dim=args.supcon_proj_dim,
              group_dro_eta=args.group_dro_eta,
              swa_start_frac=args.swa_start_frac,
              soup_top_k=args.soup_top_k,
              low_lift_scale_min=args.low_lift_scale_min,
              expected_count_weight=args.expected_count_weight,
              global_gatekeeper=args.global_gatekeeper,
              clip_gate_weight=args.clip_gate_weight,
              gate_bias_scale=args.gate_bias_scale,
              ssl_pretrain_epochs=args.ssl_pretrain_epochs,
              ssl_mask_ratio=args.ssl_mask_ratio,
              distill_alpha=args.distill_alpha,
              distill_temp=args.distill_temp,
              jgt_distill_weight=args.jgt_distill_weight,
              jgt_distill_amask_weight=args.jgt_distill_amask_weight,
              jgt_distill_ss_veto_weight=args.jgt_distill_ss_veto_weight,
              jgt_window_sec=args.jgt_window_sec,
              jgt_warmup_epochs=args.jgt_warmup_epochs,
              jgt_peak_mass=args.jgt_peak_mass,
              neg_lse_weight=args.neg_lse_weight,
              neg_lse_beta=args.neg_lse_beta,
              neg_lse_margin=args.neg_lse_margin,
              neg_lse_topk_frac=args.neg_lse_topk_frac,
              preveto_nlse_weight=args.preveto_nlse_weight,
              shuf_fp_boost=args.shuf_fp_boost,
              pause_boundary_weight=args.pause_boundary_weight,
              pause_suppress_ch3=args.pause_suppress_ch3,
              ckpt_max_epoch=args.ckpt_max_epoch,
              extra_loss_weighting=args.extra_loss_weighting,
              extra_max_windows=args.extra_max_windows,
              extra_neg_ratio=args.extra_neg_ratio,
              studio_tslib_enhance=args.studio_tslib_enhance,
              p_mag_warp=args.p_mag_warp,
              p_win_warp=args.p_win_warp,
              live_tslib_aux_weight=args.live_tslib_aux_weight,
              focal_gamma_pos=args.focal_gamma_pos,
              ema_margin_weight=args.ema_margin_weight,
              ema_margin_gap=args.ema_margin_gap,
              ema_margin_momentum=args.ema_margin_momentum,
              ckpt_val_weight=args.ckpt_val_weight,
              ckpt_agg80_weight=args.ckpt_agg80_weight,
              ckpt_agg80_cap=args.ckpt_agg80_cap,
              ckpt_neg_max_weight=args.ckpt_neg_max_weight,
              target_signal_mode=args.target_signal_mode,
              ckpt_neg_max_thresh=args.ckpt_neg_max_thresh,
              loss_mode=args.loss_mode,
              clean4_tversky_weight=args.clean4_tversky_weight,
              clean4_tversky_delta=args.clean4_tversky_delta,
              clean4_smooth_weight=args.clean4_smooth_weight,
              clean4_smooth_tau=args.clean4_smooth_tau,
              clean4_hn_weight=args.clean4_hn_weight,
              clean4_hn_topk_frac=args.clean4_hn_topk_frac,
              clean4_hn_margin=args.clean4_hn_margin,
              clean4_count_weight=args.clean4_count_weight,
              clean4_count_delta=args.clean4_count_delta,
              live_arch=args.live_arch,
              live_hidden=args.live_hidden,
              live_layers=args.live_layers,
              em_relabel_oof_dir=args.em_relabel_oof_dir,
              em_relabel_blend=args.em_relabel_blend,
              em_kinematic_alpha=args.em_kinematic_alpha,
              em_min_gap_frames=args.em_min_gap_frames,
              use_density_head=args.use_density_head,
              density_ot_weight=args.density_ot_weight,
              density_count_weight=args.density_count_weight)

    oof_scores = {}
    if args.oof_epochs > 0 and args.mode != 'refit-final':
        def _run_oof_fold(fold_idx, tr_idx, va_idx, fold_device):
            hp_log = {**hp, 'exclude_ijrc': args.exclude_ijrc}
            print(f"[v20] OOF fold {fold_idx + 1}/{len(folds)} on {fold_device} ({len(tr_idx)} train, {len(va_idx)} val) hp={hp_log}", flush=True)
            _, fold_studio, _, _ = train(
                [records[i] for i in tr_idx], epochs=args.oof_epochs, seed=42 + fold_idx,
                device=fold_device, val_records=[records[i] for i in va_idx], neg_intervals=neg_intervals,
                batch_size=args.batch_size, studio_only=args.studio_only, groups_map=groups_map,
                jgt_distill_map=jgt_distill_map, telemetry_dir=args.out_dir, fold_index=fold_idx, **hp
            )
            fold_studio = fold_studio.eval().cpu()
            fold_ckpt_path = args.out_dir / f'studio_fold{fold_idx}.pt'
            fold_model_cfg = {
                'in_ch': NUM_CHANNELS,
                'out_ch': NUM_OUTPUTS,
                'hidden': int(args.studio_hidden),
                'studio_arch': str(args.studio_arch),
                'dilated_glu_tcn': (args.studio_arch == 'v21_glu'),
                'use_top_gru': (args.studio_arch == 'v22_moderntcn_gru'),
                'shuffle_veto_scale': float(args.shuffle_veto_scale),
                'shuffle_veto_thresh': float(args.shuffle_veto_thresh),
                'head_dropout': float(args.head_dropout),
                'mask_ch19': (float(args.p_ch19_drop) >= 1.0),
                'mask_wrist_y': (float(args.p_wrist_y_drop) >= 1.0),
                'mask_extra24': (float(args.p_extra24_drop) >= 1.0),
                'global_gatekeeper': bool(args.global_gatekeeper),
                'gate_bias_scale': float(args.gate_bias_scale),
                'studio_tslib_enhance': bool(args.studio_tslib_enhance),
                'use_density_head': bool(args.use_density_head),
                'density_ot_weight': float(args.density_ot_weight),
                'density_count_weight': float(args.density_count_weight),
            }
            torch.save(
                {
                    'fold_index': int(fold_idx),
                    'studio_state_dict': {k: v.detach().cpu() for k, v in fold_studio.state_dict().items()},
                    'model_config': fold_model_cfg,
                },
                fold_ckpt_path,
            )
            print(f"[v20] Saved fold Studio checkpoint to {fold_ckpt_path}", flush=True)
            local_scores, local_diag = {}, {}
            with torch.no_grad():
                for i in va_idx:
                    rec = records[i]
                    name = str(rec['name'])
                    if name.endswith('#mlkit'):
                        continue
                    feats = np.nan_to_num(np.asarray(rec['feats'], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
                    logits = np.full((len(feats), NUM_OUTPUTS), -16.0, dtype=np.float32)
                    for lo, hi in studio_session_ranges(rec['ts'], features=feats):
                        if hi - lo < 3:
                            continue
                        logits[lo:hi] = fold_studio(torch.from_numpy(feats[None, lo:hi, :]))[0].numpy().astype(np.float32)
                    local_scores[name] = logits
                    if hasattr(fold_studio, 'forward_diagnostics'):
                        local_diag[name] = summarize_oof_video_diag(fold_studio, rec, neg_intervals, fold_idx)
            if local_diag:
                _fr_atomic_json_write(
                    args.out_dir / f'oof_diag_fold_{fold_idx}.json',
                    {'schema_version': 'fr_v2.0', 'fold_index': int(fold_idx), 'videos': local_diag},
                )
            return local_scores

        selected_folds = [
            (fold_idx, tr_idx, va_idx)
            for fold_idx, (tr_idx, va_idx) in enumerate(folds)
            if args.fold_index is None or args.fold_index == fold_idx
        ]
        for fold_idx, tr_idx, va_idx in selected_folds:
            oof_scores.update(_run_oof_fold(fold_idx, tr_idx, va_idx, device))
        if args.mode == 'oof-fold':
            np.savez_compressed(args.out_dir / f'oof_fold_{args.fold_index}.npz', **oof_scores)
            return
        np.savez_compressed(args.out_dir / 'oof_studio_scores_v20.npz', **oof_scores)
        print(f"[v20] Saved true OOF Studio logits for {len(oof_scores)} base videos", flush=True)
    if args.mode == 'refit-final' or args.oof_epochs > 0:
        teacher_probs_map = None
        if float(args.distill_alpha) > 0.0:
            src_oof = oof_scores
            oof_npz_path = args.out_dir / 'oof_studio_scores_v20.npz'
            if not src_oof and oof_npz_path.is_file():
                with np.load(oof_npz_path) as npz:
                    src_oof = {k: npz[k] for k in npz.files}
            if not src_oof:
                fold_npzs = sorted(args.out_dir.glob('oof_fold_*.npz'))
                if fold_npzs:
                    merged_folds = {}
                    for fp in fold_npzs:
                        with np.load(fp) as npz:
                            for k in npz.files:
                                merged_folds[k] = npz[k]
                    src_oof = merged_folds
            if src_oof:
                teacher_probs_map = {
                    k: (1.0 / (1.0 + np.exp(-np.clip(np.asarray(v, dtype=np.float32), -30.0, 30.0)))).astype(np.float32)
                    for k, v in src_oof.items()
                }
                print(f"[v20] Enabled OOF Teacher-Student distillation for {len(teacher_probs_map)} videos "
                      f"(alpha={args.distill_alpha:.2f}, temp={args.distill_temp:.2f})", flush=True)
            else:
                print(f"[v20] WARNING: distill_alpha={args.distill_alpha:.2f} requested but no OOF teacher logits found in {args.out_dir}; falling back to supervised loss", flush=True)
        live, studio, mean, std = train(
            records, epochs=args.epochs, batch_size=args.batch_size, device=device,
            val_records=None, neg_intervals=neg_intervals,
            studio_only=args.studio_only, live_only=args.live_only, groups_map=groups_map,
            teacher_probs_map=teacher_probs_map, jgt_distill_map=jgt_distill_map, **hp
        )
    else:
        train_idx, val_idx = folds[0]
        live, studio, mean, std = train([records[i] for i in train_idx], epochs=args.epochs, batch_size=args.batch_size, device=device,
                                        val_records=[records[i] for i in val_idx], neg_intervals=neg_intervals, groups_map=groups_map,
                                        jgt_distill_map=jgt_distill_map, **hp)

    if live is not None:
        if isinstance(live, LiveCausalJvx10):
            export_jvx10(live, mean, std, args.out_dir / 'live_causal_v22.jvxmodel')
        else:
            export_jvx9(live, mean, std, args.out_dir / 'live_causal_v20.jvxmodel')
    if studio is not None:
        import inspect
        _onnx_kw = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(studio, torch.zeros(1, 64, NUM_CHANNELS), str(args.out_dir / 'studio_temporal_v20.onnx'),
                          input_names=['features'], output_names=['logits'],
                          dynamic_axes={'features': {1: 'seq_len'}, 'logits': {1: 'seq_len'}}, opset_version=17, **_onnx_kw)
        # Export real non-zero golden vectors for PyTorch <-> ONNX Runtime parity verification
        sample_rec = next((r for r in records if len(r.get('feats', [])) >= 32), records[0])
        sample_feats = np.nan_to_num(
            np.asarray(sample_rec['feats'][:64], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0
        )
        with torch.no_grad():
            g_logits = studio(torch.from_numpy(sample_feats[None, :, :]))[0].numpy().astype(np.float32)
            g_probs = 1.0 / (1.0 + np.exp(-np.clip(g_logits, -16.0, 16.0)))
        golden_payload = {
            "source_video": str(sample_rec.get("name", "unknown")),
            "raw_features": sample_feats.tolist(),
            "studio_onnx_probs": g_probs.tolist(),
        }
        (args.out_dir / 'golden_vectors_v20.json').write_text(
            json.dumps(golden_payload), encoding='utf-8'
        )


if __name__ == '__main__':
    main()

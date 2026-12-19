#!/usr/bin/env python3
"""JGT-v13 Stage 5 Referee 4: Full-Frame Scene + Rope-Arc Vision (DINOv2-Small + RAFT-Small).

Provides:
  - Physics summary extractor over 15 FPS 4-ch RAFT ROI flow [oh_flow, uf_flow, body_flow, bg_flow]
  - DinoRaftFusionNet: Gated-Attention MIL over 5 FPS 384-d DINOv2-Small full-frame embeddings
    fused with multi-scale 1D-CNN + physics summary over 15 FPS RAFT-Small optical flow
  - Auxiliary modality heads (dino_logit, raft_logit) for anti-collapse supervision and diagnostics
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_DIM = 384
RAFT_CHANNELS = 4
RAFT_STATS_DIM = 16
MAX_DINO_FRAMES = 256
MAX_RAFT_FRAMES = 768


def sanitize_sequence(arr: np.ndarray, expected_dim: int, max_len: int) -> tuple[np.ndarray, int]:
    """Sanitize NaN/Inf, enforce 2D [T, D] shape, and uniformly subsample to <= max_len."""
    if arr is None or arr.size == 0:
        return np.zeros((1, expected_dim), dtype=np.float32), 1
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 1:
        if x.size == expected_dim:
            x = x.reshape(1, expected_dim)
        else:
            return np.zeros((1, expected_dim), dtype=np.float32), 1
    if x.ndim != 2 or x.shape[1] != expected_dim or x.shape[0] == 0:
        return np.zeros((1, expected_dim), dtype=np.float32), 1
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.shape[0] > max_len:
        idx = np.linspace(0, x.shape[0] - 1, max_len, dtype=np.int64)
        x = x[idx]
    return x.astype(np.float32, copy=False), int(x.shape[0])


def extract_raft_physics_stats(raft_arr: np.ndarray) -> np.ndarray:
    """Compute 16-d shift-invariant optical flow physics features from [T, 4] RAFT array.

    Channels: [0]=oh_flow (overhead), [1]=uf_flow (underfoot), [2]=body_flow, [3]=bg_flow.
    """
    x, n = sanitize_sequence(raft_arr, RAFT_CHANNELS, max_len=2048)
    if n < 2:
        return np.zeros(RAFT_STATS_DIM, dtype=np.float32)

    eps = 1e-4
    oh, uf, body, bg = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    means = np.mean(x, axis=0)
    stds = np.std(x, axis=0)
    p90 = np.percentile(x, 90, axis=0)

    # High-pass temporal oscillation (frame-to-frame delta RMS captures fast rope whips)
    diff = np.diff(x, axis=0)
    oh_rms = float(np.sqrt(np.mean(diff[:, 0] ** 2)))
    uf_rms = float(np.sqrt(np.mean(diff[:, 1] ** 2)))
    body_rms = float(np.sqrt(np.mean(diff[:, 2] ** 2)))

    oh_to_body = float(means[0] / (means[2] + eps))
    uf_to_body = float(means[1] / (means[2] + eps))
    rope_to_bg = float((means[0] + means[1]) / (2.0 * means[3] + eps))
    whip_to_body = float((oh_rms + uf_rms) / (2.0 * body_rms + eps))

    vec = np.array(
        [
            means[0],
            means[1],
            means[2],
            means[3],
            stds[0],
            stds[1],
            stds[2],
            stds[3],
            p90[0],
            p90[1],
            oh_rms,
            uf_rms,
            min(oh_to_body, 10.0),
            min(uf_to_body, 10.0),
            min(rope_to_bg, 20.0),
            min(whip_to_body, 10.0),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def pad_batch_sequences(
    seqs: list[np.ndarray],
    dim: int,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences to [B, T_max, D] and boolean valid mask [B, T_max]."""
    cleaned = [sanitize_sequence(s, dim, max_len) for s in seqs]
    t_max = max(length for _, length in cleaned)
    b = len(cleaned)
    out = np.zeros((b, t_max, dim), dtype=np.float32)
    mask = np.zeros((b, t_max), dtype=np.bool_)
    for i, (arr, length) in enumerate(cleaned):
        out[i, :length] = arr
        mask[i, :length] = True
    return torch.from_numpy(out), torch.from_numpy(mask)


class GatedAttentionPool1D(nn.Module):
    """Ilse et al. Gated Attention MIL pooling over [B, T, D] with boolean valid mask."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.att_v = nn.Linear(in_dim, hidden_dim)
        self.att_u = nn.Linear(in_dim, hidden_dim)
        self.att_w = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, D], mask: [B, T] bool
        h = torch.tanh(self.att_v(x)) * torch.sigmoid(self.att_u(x))
        logits = self.att_w(self.drop(h)).squeeze(-1)  # [B, T]
        logits = logits.masked_fill(~mask, -1e4)
        weights = torch.softmax(logits, dim=-1)  # [B, T]
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # [B, D]
        return pooled, weights


class DinoRaftFusionNet(nn.Module):
    """Dual-branch Full-Frame DINOv2-Small + RAFT-Small Optical Flow Referee 4."""

    def __init__(
        self,
        dino_dim: int = DINO_DIM,
        raft_ch: int = RAFT_CHANNELS,
        raft_stats_dim: int = RAFT_STATS_DIM,
        dino_proj_dim: int = 128,
        raft_proj_dim: int = 64,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        # Branch 1: Full-Frame DINOv2-Small (5 FPS)
        self.dino_in = nn.Sequential(
            nn.LayerNorm(dino_dim),
            nn.Dropout(dropout),
            nn.Linear(dino_dim, dino_proj_dim),
            nn.GELU(),
            nn.LayerNorm(dino_proj_dim),
        )
        self.dino_pool = GatedAttentionPool1D(dino_proj_dim, hidden_dim=64, dropout=dropout)
        self.dino_head = nn.Linear(dino_proj_dim * 2, 1)

        # Branch 2: RAFT-Small 4-ch Rope-Arc Optical Flow (15 FPS)
        self.raft_conv = nn.Sequential(
            nn.Conv1d(raft_ch, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, raft_proj_dim, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(raft_proj_dim),
            nn.GELU(),
        )
        self.raft_pool = GatedAttentionPool1D(raft_proj_dim, hidden_dim=32, dropout=dropout)
        self.raft_stats_mlp = nn.Sequential(
            nn.LayerNorm(raft_stats_dim),
            nn.Linear(raft_stats_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.raft_head = nn.Linear(raft_proj_dim + 32, 1)

        # Joint Fused Head
        fused_in = (dino_proj_dim * 2) + raft_proj_dim + 32
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Dropout(dropout),
            nn.Linear(fused_in, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        dino_seq: torch.Tensor,
        dino_mask: torch.Tensor,
        raft_seq: torch.Tensor,
        raft_mask: torch.Tensor,
        raft_stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Normalize DINOv2 embeddings per frame
        dino_norm = F.normalize(dino_seq, p=2, dim=-1, eps=1e-6)
        d_h = self.dino_in(dino_norm)  # [B, Td, 128]
        d_att, _ = self.dino_pool(d_h, dino_mask)
        mask_f = dino_mask.unsqueeze(-1).float()
        d_mean = (d_h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        d_feat = torch.cat([d_att, d_mean], dim=-1)  # [B, 256]
        dino_logit = self.dino_head(d_feat).squeeze(-1)

        # RAFT temporal 1D-CNN + physics stats
        r_t = self.raft_conv(raft_seq.transpose(1, 2)).transpose(1, 2)  # [B, Tr, 64]
        r_att, _ = self.raft_pool(r_t, raft_mask)
        r_stat_h = self.raft_stats_mlp(raft_stats)  # [B, 32]
        r_feat = torch.cat([r_att, r_stat_h], dim=-1)  # [B, 96]
        raft_logit = self.raft_head(r_feat).squeeze(-1)

        fused_logit = self.fusion_head(torch.cat([d_feat, r_feat], dim=-1)).squeeze(-1)
        return {
            "fused_logit": fused_logit,
            "dino_logit": dino_logit,
            "raft_logit": raft_logit,
        }


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Grid-search scalar temperature T in [0.5, 3.0] minimizing binary cross-entropy."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    best_t = 1.0
    best_loss = math.inf
    for t in np.linspace(0.5, 3.0, 51):
        s = z / t
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))
        loss = -float(np.mean(y * np.log(p + 1e-7) + (1.0 - y) * np.log(1.0 - p + 1e-7)))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 3)


def compute_roc_auc(y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray) -> float:
    """Dependency-free exact ROC-AUC (handles ties with average rank)."""
    pairs = sorted(zip([float(s) for s in y_score], [int(y) for y in y_true]), key=lambda kv: kv[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))

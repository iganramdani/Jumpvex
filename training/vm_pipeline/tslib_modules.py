"""ONNX-safe and JVX9-compatible Time-Series-Library (TSLib) building blocks for Jumpvex.

Distilled from thuml/Time-Series-Library (MIT) and engineered strictly for:
- 30 Hz 24-channel Pure Freestyle jump-rope motion signals
- Studio ONNX opset-17 export (zero dynamic FFT, dynamic T >= 1, < 2.5 MB ensemble, Zero-GC)
- Live JVX9 binary parity (training-only causal SCINet/TimeMixer auxiliary self-distillation +
  zero-runtime-cost magnitude_warp / window_warp augmentations)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Continuous kinematic/optical/wrist channels safe for smooth amplitude warping
_MAG_WARP_CHANNELS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21, 22, 23)


def apply_magnitude_warp_augment(
    xb: torch.Tensor,
    nf_mask: torch.Tensor | None = None,
    p_mag_warp: float = 0.0,
    sigma: float = 0.18,
    knots: int = 4,
) -> torch.Tensor:
    """Smooth piecewise-linear magnitude warp (TSLib utils/augmentation.py:magnitude_warp).

    Simulates athlete fatigue, jump-height variation, and gradual camera-distance drift across
    a 192-frame window with zero inference cost on Android.
    """
    prob = float(p_mag_warp)
    if prob <= 0.0 or xb.ndim != 3 or xb.shape[0] == 0 or xb.shape[1] < 4:
        return xb
    bsz, seq_len, n_ch = xb.shape
    apply_mask = torch.rand(bsz, device=xb.device) < prob
    if not bool(apply_mask.any()):
        return xb
    n_knots = max(2, int(knots)) + 2
    s_val = max(0.02, min(float(sigma), 0.35))
    knot_vals = (1.0 + torch.randn(bsz, 1, n_knots, device=xb.device, dtype=xb.dtype) * s_val).clamp(0.55, 1.45)
    curve = F.interpolate(knot_vals, size=seq_len, mode='linear', align_corners=True).transpose(1, 2)  # [B, T, 1]
    curve = torch.where(apply_mask.view(bsz, 1, 1), curve, torch.ones_like(curve))
    ch_idx = [c for c in _MAG_WARP_CHANNELS if c < n_ch]
    if not ch_idx:
        return xb
    out = xb.clone()
    idx_t = torch.tensor(ch_idx, device=xb.device, dtype=torch.long)
    out[:, :, idx_t] = (out[:, :, idx_t] * curve).clamp(-8.0, 8.0)
    return out


def apply_window_warp_augment(
    xb: torch.Tensor,
    yb: torch.Tensor,
    nf_mask: torch.Tensor,
    mb: torch.Tensor,
    p_win_warp: float = 0.0,
    scale_min: float = 0.80,
    scale_max: float = 1.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joint local-window cadence warp (TSLib utils/augmentation.py:window_warp).

    Stretches or compresses a random 25%-45% sub-window in time jointly across features,
    targets, hard-negative masks, and valid masks so freestyle tempo shifts (110 <-> 180 RPM)
    stay peak-aligned. Returns (xb, yb, nf_mask, mb, warped_bool_mask).
    """
    bsz, seq_len = xb.shape[0], xb.shape[1]
    warped = torch.zeros(bsz, dtype=torch.bool, device=xb.device)
    prob = float(p_win_warp)
    if prob <= 0.0 or bsz == 0 or seq_len < 32:
        return xb, yb, nf_mask, mb, warped
    apply_mask = torch.rand(bsz, device=xb.device) < prob
    if not bool(apply_mask.any()):
        return xb, yb, nf_mask, mb, warped

    x_out = xb.clone()
    y_out = yb.clone()
    nf_out = nf_mask.clone()
    m_out = mb.clone()
    s_lo = max(0.65, min(float(scale_min), 0.98))
    s_hi = max(1.02, min(float(scale_max), 1.45))

    for bi in range(bsz):
        if not bool(apply_mask[bi]):
            continue
        win_len = int(torch.randint(max(8, seq_len // 4), max(9, (seq_len * 9) // 20), (1,)).item())
        start = int(torch.randint(0, max(1, seq_len - win_len), (1,)).item())
        end = start + win_len
        scale = float(s_lo + (s_hi - s_lo) * torch.rand(1).item())
        new_win = max(6, int(round(win_len * scale)))
        if new_win == win_len:
            continue

        def _warp_seq(t_2d: torch.Tensor, mode: str) -> torch.Tensor:
            # t_2d: [T, C]
            orig_dtype = t_2d.dtype
            work = t_2d if t_2d.is_floating_point() else t_2d.float()
            seg = work[start:end].transpose(0, 1).unsqueeze(0)
            if mode == 'linear':
                seg_w = F.interpolate(seg, size=new_win, mode='linear', align_corners=False)
            else:
                seg_w = F.interpolate(seg, size=new_win, mode='nearest')
            merged = torch.cat([work[:start], seg_w.squeeze(0).transpose(0, 1), work[end:]], dim=0)
            m_3d = merged.transpose(0, 1).unsqueeze(0)
            if mode == 'linear':
                res = F.interpolate(m_3d, size=seq_len, mode='linear', align_corners=False)
            else:
                res = F.interpolate(m_3d, size=seq_len, mode='nearest')
            out_2d = res.squeeze(0).transpose(0, 1)
            if orig_dtype == torch.bool:
                return out_2d > 0.5
            return out_2d.to(orig_dtype)

        x_out[bi] = _warp_seq(xb[bi], 'linear')
        y_out[bi] = _warp_seq(yb[bi], 'linear').clamp(0.0, 1.0)
        if nf_mask.ndim == 3:
            nf_out[bi] = _warp_seq(nf_mask[bi], 'nearest')
        else:
            nf_out[bi] = _warp_seq(nf_mask[bi].unsqueeze(-1), 'nearest').squeeze(-1)
        if mb.ndim == 3:
            m_out[bi] = _warp_seq(mb[bi], 'nearest')
        else:
            m_out[bi] = _warp_seq(mb[bi].unsqueeze(-1), 'nearest').squeeze(-1)
        warped[bi] = True

    return x_out, y_out, nf_out, m_out, warped


class RevINLocalNorm(nn.Module):
    """Length-invariant 31-frame local Reversible Instance Norm (TSLib layers/StandardNorm.py)."""

    def __init__(self, num_features: int, kernel_size: int = 31, eps: float = 1e-4):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.pad = self.kernel_size // 2
        self.eps = float(eps)
        self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
        self.beta = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)  # [B, C, T]
        mu = F.avg_pool1d(xt, kernel_size=self.kernel_size, stride=1, padding=self.pad)
        var = F.avg_pool1d((xt - mu).pow(2), kernel_size=self.kernel_size, stride=1, padding=self.pad)
        normed = ((xt - mu) / torch.sqrt(var.clamp(min=self.eps))).clamp(-6.0, 6.0).transpose(1, 2)
        return normed * self.gamma + self.beta


class KanAdPeriodicBank(nn.Module):
    """Fixed periodic cosine/sine harmonic bank (TSLib models/KANAD.py, ICML 2025).

    Uses registered trigonometric matched-filter kernels (1.25-3.0 Hz jump-rope cadence
    harmonics) with ZERO dynamic FFT so ONNX opset-17 export is exact for any T >= 1.
    """

    def __init__(self, in_ch: int = 24, out_dim: int = 24, kernel_size: int = 25,
                 periods: tuple[int, ...] = (10, 12, 15, 19, 24)):
        super().__init__()
        self.sel_channels = tuple(c for c in (0, 1, 19, 20) if c < in_ch)
        self.kernel_size = int(kernel_size)
        self.pad = self.kernel_size // 2
        n_sel = len(self.sel_channels)
        n_per = len(periods)
        t_grid = torch.arange(self.kernel_size, dtype=torch.float32) - float(self.pad)
        hann = 0.5 * (1.0 + torch.cos(math.pi * t_grid / max(1.0, float(self.pad))))
        cos_k = []
        sin_k = []
        for per in periods:
            ang = 2.0 * math.pi * t_grid / float(per)
            ck = torch.cos(ang) * hann
            sk = torch.sin(ang) * hann
            norm = max(1e-4, float(hann.sum().item()) * 0.5)
            cos_k.append(ck / norm)
            sin_k.append(sk / norm)
        # [n_per, 1, K] repeated per selected channel for grouped depthwise Conv1d
        cos_bank = torch.stack(cos_k, dim=0).unsqueeze(1).repeat(n_sel, 1, 1)  # [n_sel * n_per, 1, K]
        sin_bank = torch.stack(sin_k, dim=0).unsqueeze(1).repeat(n_sel, 1, 1)
        self.register_buffer('cos_bank', cos_bank)
        self.register_buffer('sin_bank', sin_bank)
        self.n_sel = n_sel
        self.n_per = n_per
        self.proj = nn.Linear(n_sel * n_per, out_dim)

    def forward(self, normed: torch.Tensor) -> torch.Tensor:
        # Select core rhythmic channels [B, n_sel, T]
        sel = torch.stack([normed[..., c] for c in self.sel_channels], dim=1)
        re = F.conv1d(sel, self.cos_bank, padding=self.pad, groups=self.n_sel)
        im = F.conv1d(sel, self.sin_bank, padding=self.pad, groups=self.n_sel)
        mag = torch.sqrt((re.pow(2) + im.pow(2)).clamp(min=1e-6)).clamp(0.0, 6.0)  # [B, n_sel*n_per, T]
        return F.silu(self.proj(mag.transpose(1, 2)))


class InvertedChannelGraphBlock(nn.Module):
    """Length-invariant 24x24 Cross-Channel Attention + Adaptive Graph (TSLib iTransformer + MSGNet).

    Operates across the C=24 feature dimension (24x24 = 576 ops/frame, completely independent
    of sequence length T) to separate true wrist-rope-ankle co-activation from non-rope motion.
    """

    def __init__(self, in_ch: int = 24, out_dim: int = 24, emb_dim: int = 12):
        super().__init__()
        self.in_ch = int(in_ch)
        self.node_src = nn.Parameter(torch.randn(self.in_ch, emb_dim) * 0.1)
        self.node_dst = nn.Parameter(torch.randn(self.in_ch, emb_dim) * 0.1)
        self.chan_q = nn.Linear(self.in_ch, self.in_ch, bias=False)
        self.chan_k = nn.Linear(self.in_ch, self.in_ch, bias=False)
        self.chan_v = nn.Linear(self.in_ch, self.in_ch)
        self.proj = nn.Linear(self.in_ch, out_dim)

    def forward(self, normed: torch.Tensor) -> torch.Tensor:
        # Local ~1s context per channel so graph reflects rhythmic co-activation
        ctx = F.avg_pool1d(normed.transpose(1, 2), kernel_size=31, stride=1, padding=15).transpose(1, 2)
        # Adaptive MSGNet adjacency A: [C, C]
        adj = torch.softmax(torch.matmul(self.node_src, self.node_dst.transpose(0, 1)) / math.sqrt(float(self.node_src.shape[1])), dim=-1)
        g_feat = torch.matmul(ctx, adj)
        # Lightweight iTransformer inverted cross-channel gating
        q = self.chan_q(normed)
        k = self.chan_k(ctx)
        gate = torch.sigmoid(q * k)
        v = self.chan_v(g_feat)
        return F.silu(self.proj(v * gate))


class FixedPeriod2DFoldBlock(nn.Module):
    """ONNX-safe Fixed-Period 2D TimesBlock + Inception_Block_V2 (TSLib TimesNet + Conv_Blocks.py).

    Folds [B, H, T] into [B, H, n_cycles, period] (period=15 frames = 2.0 Hz nominal cadence),
    applies separable depthwise [1,3] (intra-cycle phase) + [3,1] (inter-cycle consistency) Conv2d
    and pointwise 1x1 mixing, then unfolds back to exact length T with zero dynamic FFT.
    """

    def __init__(self, hidden: int = 48, period: int = 15):
        super().__init__()
        self.period = int(period)
        self.dw_intra = nn.Conv2d(hidden, hidden, kernel_size=(1, 3), padding=(0, 1), groups=hidden)
        self.dw_inter = nn.Conv2d(hidden, hidden, kernel_size=(3, 1), padding=(1, 0), groups=hidden)
        self.pw = nn.Conv2d(hidden, hidden, kernel_size=1)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, T, H]
        bsz, seq_len, hid = h.shape
        per = self.period
        pad_len = (per - (seq_len % per)) % per
        ht = h.transpose(1, 2)  # [B, H, T]
        ht_pad = F.pad(ht, (0, pad_len))
        h2d = ht_pad.reshape(bsz, hid, -1, per)
        y2d = F.silu(self.dw_intra(h2d)) + F.silu(self.dw_inter(h2d))
        y2d = self.pw(y2d * 0.5)
        out = y2d.flatten(2)[:, :, :seq_len].transpose(1, 2)
        return self.norm(out)


class TsMixerResidualBlock(nn.Module):
    """Lightweight Time + Channel Mixer residual block (TSLib TSMixer + MICN)."""

    def __init__(self, hidden: int = 48, dropout: float = 0.20):
        super().__init__()
        self.time_dw = nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden)
        self.time_norm = nn.LayerNorm(hidden)
        self.chan_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, hidden),
        )
        self.chan_norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        t_mix = self.time_dw(h.transpose(1, 2)).transpose(1, 2)
        h1 = self.time_norm(h + F.silu(t_mix))
        return self.chan_norm(h1 + self.chan_mlp(h1))


class TslibStudioEnhancer(nn.Module):
    """Unified ONNX opset-17 TSLib enhancement block for StudioMultiScaleGru.

    Fuses RevINLocalNorm + KanAdPeriodicBank + InvertedChannelGraphBlock + FixedPeriod2DFoldBlock
    + TsMixerResidualBlock behind a zero-initialized residual gate (alpha=0) so early SSL/warmup
    convergence starts bit-identical to baseline v20 and opens smoothly where gradients prove gain.
    """

    def __init__(self, in_ch: int = 24, hidden: int = 48, dropout: float = 0.20):
        super().__init__()
        half_h = max(12, hidden // 2)
        self.revin = RevINLocalNorm(in_ch)
        self.kan_ad = KanAdPeriodicBank(in_ch=in_ch, out_dim=half_h)
        self.inv_graph = InvertedChannelGraphBlock(in_ch=in_ch, out_dim=half_h)
        self.fuse_in = nn.Linear(half_h * 2 + hidden, hidden)
        self.fold_2d = FixedPeriod2DFoldBlock(hidden=hidden, period=15)
        self.tsmixer = TsMixerResidualBlock(hidden=hidden, dropout=dropout)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, normed: torch.Tensor, h_fused: torch.Tensor) -> torch.Tensor:
        r_norm = self.revin(normed)
        kan_feat = self.kan_ad(r_norm)
        graph_feat = self.inv_graph(r_norm)
        fused = F.silu(self.fuse_in(torch.cat([h_fused, kan_feat, graph_feat], dim=-1)))
        mixed = self.tsmixer(fused + self.fold_2d(fused))
        return h_fused + self.alpha * mixed


class LiveTslibAuxTeacher(nn.Module):
    """Training-only Causal SCINet + TimeMixer auxiliary head for LiveCausalJvx9 self-distillation.

    Discarded at export time so export_jvx9 emits the exact 29 KB JVX9 v1 binary with zero
    Android Kotlin/Rust schema changes and 0 ms runtime overhead on Helio G85.
    """

    def __init__(self, in_ch: int = 24, out_ch: int = 19, hidden: int = 32):
        super().__init__()
        self.trend_k = 15
        self.stem_season = nn.Conv1d(in_ch, hidden, kernel_size=1)
        self.stem_trend = nn.Conv1d(in_ch, hidden, kernel_size=1)
        # Causal SCINet-style even/odd cross-interaction on seasonal cadence component
        self.sci_even = nn.Conv1d(hidden, hidden, kernel_size=3, groups=hidden)
        self.sci_odd = nn.Conv1d(hidden, hidden, kernel_size=3, groups=hidden)
        self.fuse = nn.Sequential(
            nn.Conv1d(hidden * 2, hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(hidden, out_ch, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(features, nan=0.0, posinf=8.0, neginf=-8.0).transpose(1, 2)  # [B, C, T]
        # Causal moving-average TimeMixer decomposition (past frames only)
        trend = F.avg_pool1d(F.pad(x, (self.trend_k - 1, 0)), kernel_size=self.trend_k, stride=1)
        season = x - trend
        hs = F.silu(self.stem_season(season))
        ht = F.silu(self.stem_trend(trend))
        # Causal SCINet even/odd stream interaction preserving exact T
        h_e = F.silu(self.sci_even(F.pad(hs, (2, 0))))
        h_o = F.silu(self.sci_odd(F.pad(hs, (4, 0))[:, :, :-2]))
        h_sci = hs + 0.5 * (h_e + h_o)
        return self.fuse(torch.cat([h_sci, ht], dim=1)).transpose(1, 2)

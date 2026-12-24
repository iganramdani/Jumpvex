#!/usr/bin/env python3
"""Helio-G85-safe fused multi-fold Studio ONNX ensemble exporter and OOF benchmark tool.

Provides:
- Pure-NumPy fold logit/probability combiners (`combine_fold_logits`, `combine_fold_probs`)
  with strict NaN/Inf sanitization, shape validation, and numerical stability.
- OOF ensemble benchmark helper (`benchmark_oof_ensembles`) comparing single-model
  predictions against K-fold / K-seed averages without touching hold-out data.
- Fused single-file ONNX opset-17 wrapper (`StudioEnsembleWrapper` + `export_fused_ensemble_onnx`)
  preserving the exact Android `StudioOnnxTemporalCore` `[1, T, 24] -> [1, T, C]` contract
  (`features` -> `logits`, dynamic `seq_len` axis) with zero Kotlin code changes.
- Helio G85 deployment budget verifier (`verify_ensemble_budget`) checking file size
  (`<= 2.5 MB`), dynamic sequence lengths (`T=1, 192, 900`), zero NaN/Inf, and
  PyTorch-to-ONNX parity (`max_abs_diff <= 1e-4`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

DEFAULT_IN_CHANNELS = 24
DEFAULT_OUT_CHANNELS = 19  # 5 event + 4 arm + 7 leg + 3 rope (TemporalOutput.NUM_OUTPUTS)
DEFAULT_MAX_SIZE_MB = 2.5
DEFAULT_MAX_PARITY_DIFF = 1e-4
DEFAULT_OPSET_VERSION = 17
DEFAULT_VERIFY_LENGTHS = (1, 192, 900)
MIN_ENSEMBLE_FOLDS = 2
MAX_ENSEMBLE_FOLDS = 5
LOGIT_CLIP_LIMIT = 30.0
PROB_EPS = 1e-6
VALID_MODES = ("logit_avg", "prob_avg")


def _require_torch() -> Any:
    """Lazy-import PyTorch with a clear diagnostic when unavailable."""
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for StudioEnsembleWrapper and ONNX export. "
            "Install torch (e.g. on Kaggle GPU or training VM) to run model export."
        ) from exc
    return torch


def _require_onnxruntime() -> Any:
    """Lazy-import ONNX Runtime with a clear diagnostic when unavailable."""
    try:
        import onnxruntime as ort  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for ONNX inference verification. "
            "Install onnxruntime to run budget and parity verification."
        ) from exc
    return ort


def _optional_onnx() -> Any | None:
    """Return the onnx module if installed, otherwise None."""
    try:
        import onnx  # type: ignore
    except ImportError:
        return None
    return onnx


def _has_torch() -> bool:
    try:
        import torch  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


HAS_TORCH = _has_torch()


def normalize_ensemble_weights(
    num_models: int,
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Validate K in [2, 5] and return normalized float64 weights summing to 1.0."""
    if not isinstance(num_models, (int, np.integer)) or isinstance(num_models, bool):
        raise ValueError(f"num_models must be an integer, got {type(num_models).__name__}")
    k = int(num_models)
    if k < MIN_ENSEMBLE_FOLDS or k > MAX_ENSEMBLE_FOLDS:
        raise ValueError(
            f"Ensemble requires between {MIN_ENSEMBLE_FOLDS} and {MAX_ENSEMBLE_FOLDS} fold models, got {k}"
        )
    if weights is None:
        return np.full(k, 1.0 / float(k), dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != k:
        raise ValueError(f"Expected 1D weights of length {k}, got shape {w.shape}")
    if not np.isfinite(w).all():
        raise ValueError("Ensemble weights must be finite (no NaN or Inf)")
    if np.any(w < 0.0):
        raise ValueError("Ensemble weights must be non-negative")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("Ensemble weights must sum to a positive value")
    return w / total


def _validate_and_stack_folds(
    fold_arrays: Sequence[np.ndarray],
    *,
    clip_low: float,
    clip_high: float,
    nan_fill: float,
    posinf_fill: float,
    neginf_fill: float,
) -> np.ndarray:
    """Validate K in [2, 5], consistent 2D/3D shape, and sanitize NaN/Inf into float64 stack."""
    if isinstance(fold_arrays, np.ndarray):
        if fold_arrays.ndim not in (3, 4):
            raise ValueError(
                f"When passing a stacked ndarray, expected 3D [K, T, C] or 4D [K, B, T, C], got {fold_arrays.shape}"
            )
        seq = [fold_arrays[i] for i in range(fold_arrays.shape[0])]
    else:
        seq = list(fold_arrays)
    k = len(seq)
    if k < MIN_ENSEMBLE_FOLDS or k > MAX_ENSEMBLE_FOLDS:
        raise ValueError(
            f"Ensemble requires between {MIN_ENSEMBLE_FOLDS} and {MAX_ENSEMBLE_FOLDS} fold arrays, got {k}"
        )
    cleaned: list[np.ndarray] = []
    ref_shape: tuple[int, ...] | None = None
    for idx, arr in enumerate(seq):
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim not in (2, 3):
            raise ValueError(
                f"Fold {idx} must be 2D [T, C] or 3D [B, T, C], got ndim={a.ndim} shape={a.shape}"
            )
        if a.size == 0 or any(dim <= 0 for dim in a.shape):
            raise ValueError(f"Fold {idx} must be non-empty, got shape={a.shape}")
        if ref_shape is None:
            ref_shape = a.shape
        elif a.shape != ref_shape:
            raise ValueError(
                f"Shape mismatch across folds: fold 0 has {ref_shape}, fold {idx} has {a.shape}"
            )
        safe = np.nan_to_num(a, nan=nan_fill, posinf=posinf_fill, neginf=neginf_fill)
        safe = np.clip(safe, clip_low, clip_high)
        cleaned.append(safe)
    return np.stack(cleaned, axis=0)


def stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid with NaN/Inf sanitization returning float32 in [0, 1]."""
    x = np.asarray(logits, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=LOGIT_CLIP_LIMIT, neginf=-LOGIT_CLIP_LIMIT)
    x = np.clip(x, -LOGIT_CLIP_LIMIT, LOGIT_CLIP_LIMIT)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out.astype(np.float32)


def stable_logit(probs: np.ndarray, eps: float = PROB_EPS) -> np.ndarray:
    """Numerically stable inverse sigmoid with NaN/Inf sanitization returning float32 logits."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
    clamped = np.clip(p, float(eps), 1.0 - float(eps))
    return np.log(clamped / (1.0 - clamped)).astype(np.float32)


def combine_fold_logits(
    fold_logits: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    mode: str = "logit_avg",
) -> np.ndarray:
    """Combine K fold logit tensors ([T, C] or [B, T, C]) into fused float32 logits.

    Args:
        fold_logits: Sequence of K (2..5) arrays with identical shape [T, C] or [B, T, C].
        weights: Optional non-negative fold weights (auto-normalized). Defaults to equal weights.
        mode: 'logit_avg' for weighted logit averaging, or 'prob_avg' for probability-space
            averaging mapped back to logits via numerically stable logit transform.

    Returns:
        Fused float32 logit array matching the input shape with zero NaN/Inf.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported ensemble mode '{mode}'; expected one of {VALID_MODES}")
    stacked = _validate_and_stack_folds(
        fold_logits,
        clip_low=-LOGIT_CLIP_LIMIT,
        clip_high=LOGIT_CLIP_LIMIT,
        nan_fill=0.0,
        posinf_fill=LOGIT_CLIP_LIMIT,
        neginf_fill=-LOGIT_CLIP_LIMIT,
    )
    w = normalize_ensemble_weights(stacked.shape[0], weights)
    w_view = w.reshape((-1,) + (1,) * (stacked.ndim - 1))
    if mode == "logit_avg":
        fused = np.sum(stacked * w_view, axis=0)
        return np.clip(fused, -LOGIT_CLIP_LIMIT, LOGIT_CLIP_LIMIT).astype(np.float32)
    # Probability-space averaging converted back to logits for Android contract parity.
    probs = stable_sigmoid(stacked).astype(np.float64)
    avg_prob = np.sum(probs * w_view, axis=0)
    return stable_logit(avg_prob)


def combine_fold_probs(
    fold_probs: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Combine K fold probability tensors ([T, C] or [B, T, C]) via weighted averaging.

    Sanitizes NaN to 0.0, +Inf to 1.0, -Inf to 0.0, and clamps outputs to [0.0, 1.0].
    """
    stacked = _validate_and_stack_folds(
        fold_probs,
        clip_low=0.0,
        clip_high=1.0,
        nan_fill=0.0,
        posinf_fill=1.0,
        neginf_fill=0.0,
    )
    w = normalize_ensemble_weights(stacked.shape[0], weights)
    w_view = w.reshape((-1,) + (1,) * (stacked.ndim - 1))
    fused = np.sum(stacked * w_view, axis=0)
    return np.clip(fused, 0.0, 1.0).astype(np.float32)


def infer_studio_arch_from_state_dict(
    state_dict: dict[str, Any],
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer StudioMultiScaleGru constructor kwargs from a checkpoint state_dict."""
    cfg = dict(model_config or {})
    if "norm_mean" in state_dict:
        in_ch = int(state_dict["norm_mean"].shape[0])
    elif "stem.weight" in state_dict:
        in_ch = int(state_dict["stem.weight"].shape[1]) - 30
    else:
        in_ch = int(cfg.get("in_ch", DEFAULT_IN_CHANNELS))

    if "stem.weight" in state_dict:
        hidden = int(state_dict["stem.weight"].shape[0])
    else:
        hidden = int(cfg.get("hidden", cfg.get("studio_hidden", 48)))

    if "head.weight" in state_dict:
        out_ch = int(state_dict["head.weight"].shape[0])
    else:
        out_ch = int(cfg.get("out_ch", DEFAULT_OUT_CHANNELS))

    if "dilated_glu_tcn" in cfg:
        dilated_glu_tcn = bool(cfg["dilated_glu_tcn"])
    elif "convs.0.weight" in state_dict:
        dilated_glu_tcn = ("convs.3.weight" in state_dict) or (
            int(state_dict["convs.0.weight"].shape[0]) == hidden * 2
        )
    else:
        dilated_glu_tcn = str(cfg.get("studio_arch", "v20")) == "v21_glu"

    global_gatekeeper = bool(
        cfg.get("global_gatekeeper", "clip_gate_attn.weight" in state_dict)
    )
    studio_tslib_enhance = bool(
        cfg.get(
            "studio_tslib_enhance",
            any(k.startswith("tslib_enhancer.") for k in state_dict),
        )
    )
    # exp-089a: density_head.* keys in the checkpoint are ground truth for
    # construction (strict load); model_config/hp may also declare it. A
    # config declaring use_density_head=True for a legacy checkpoint without
    # the keys still loads cleanly as a legacy model. The head is training-
    # only: the default forward() never uses it, so ONNX tracing strips it.
    use_density_head = any(k.startswith("density_head.") for k in state_dict)

    ch_mask = state_dict.get("channel_mask")
    mask_ch19 = bool(cfg.get("mask_ch19", False))
    mask_wrist_y = bool(cfg.get("mask_wrist_y", False))
    mask_extra24 = bool(cfg.get("mask_extra24", False))
    if ch_mask is not None:
        mask_arr = np.asarray(ch_mask.detach().cpu().numpy() if hasattr(ch_mask, "detach") else ch_mask)
        if mask_arr.shape[0] >= 20 and float(mask_arr[19]) == 0.0:
            mask_ch19 = True
        if mask_arr.shape[0] >= 22 and float(mask_arr[20]) == 0.0 and float(mask_arr[21]) == 0.0:
            mask_wrist_y = True
        if mask_arr.shape[0] >= 24 and float(mask_arr[22]) == 0.0 and float(mask_arr[23]) == 0.0:
            mask_extra24 = True

    if not cfg:
        print(
            "[ensemble] WARNING: Inferring Studio architecture from bare state_dict without "
            "model_config/--config; using default hyperparameters "
            "(shuffle_veto_scale=3.0, shuffle_veto_thresh=0.50, head_dropout=0.25, gate_bias_scale=0.0). "
            "Pass --config to ensure exact training-time parity.",
            file=sys.stderr,
            flush=True,
        )

    return {
        "in_ch": in_ch,
        "out_ch": out_ch,
        "hidden": hidden,
        "shuffle_veto_scale": float(cfg.get("shuffle_veto_scale", 3.0)),
        "shuffle_veto_thresh": float(cfg.get("shuffle_veto_thresh", 0.50)),
        "head_dropout": float(cfg.get("head_dropout", 0.25)),
        "mask_ch19": mask_ch19,
        "mask_wrist_y": mask_wrist_y,
        "mask_extra24": mask_extra24,
        "dilated_glu_tcn": dilated_glu_tcn,
        "global_gatekeeper": global_gatekeeper,
        # Default to auxiliary-only gatekeeper (gate_bias_scale=0.0) per Wave 15-18 active_config.json
        # so checkpoints omitting gate_bias_scale do not silently apply a -3.5 logit veto at export.
        "gate_bias_scale": float(cfg.get("gate_bias_scale", 0.0)),
        "studio_tslib_enhance": studio_tslib_enhance,
        "use_density_head": use_density_head,
    }


def _import_studio_model_cls(studio_arch: str = "v20") -> Any:
    """Import Studio model class lazily from sibling train_v20 module."""
    _require_torch()
    pipeline_dir = str(Path(__file__).resolve().parent)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    if studio_arch in ("v22_moderntcn", "v22_moderntcn_gru"):
        from train_v20 import StudioModernTcn  # type: ignore

        return StudioModernTcn
    from train_v20 import StudioMultiScaleGru  # type: ignore

    return StudioMultiScaleGru


def _is_moderntcn_state_dict(
    state_dict: dict[str, Any],
    model_config: dict[str, Any] | None = None,
) -> bool:
    cfg = model_config or {}
    arch = str(cfg.get("studio_arch", "")).strip()
    if arch in ("v22_moderntcn", "v22_moderntcn_gru"):
        return True
    return any(k.startswith("blocks.0.dwconv.") for k in state_dict)


def infer_moderntcn_arch_from_state_dict(
    state_dict: dict[str, Any],
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer StudioModernTcn constructor kwargs from a checkpoint state_dict."""
    base = infer_studio_arch_from_state_dict(state_dict, model_config)
    cfg = dict(model_config or {})
    if "blocks.0.dwconv.weight" in state_dict:
        kernel_size = int(state_dict["blocks.0.dwconv.weight"].shape[-1])
    else:
        kernel_size = int(cfg.get("kernel_size", 7))
    block_indices = sorted(
        {
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith("blocks.") and len(k.split(".")) >= 3 and k.split(".")[1].isdigit()
        }
    )
    if "dilations" in cfg and cfg["dilations"]:
        dilations = tuple(int(d) for d in cfg["dilations"])
    elif block_indices:
        dilations = tuple(2**i for i in range(len(block_indices)))
    else:
        dilations = (1, 2, 4, 8)
    if "blocks.0.pw1.weight" in state_dict and base["hidden"] > 0:
        ffn_ratio = max(1, int(state_dict["blocks.0.pw1.weight"].shape[0]) // int(base["hidden"]))
    else:
        ffn_ratio = int(cfg.get("ffn_ratio", 2))
    use_top_gru = bool(
        cfg.get(
            "use_top_gru",
            (str(cfg.get("studio_arch", "")) == "v22_moderntcn_gru")
            or any(k.startswith("top_gru.") for k in state_dict),
        )
    )
    return {
        "in_ch": base["in_ch"],
        "out_ch": base["out_ch"],
        "hidden": base["hidden"],
        "kernel_size": kernel_size,
        "dilations": dilations,
        "ffn_ratio": ffn_ratio,
        "use_top_gru": use_top_gru,
        "shuffle_veto_scale": float(cfg.get("shuffle_veto_scale", 0.0)),
        "shuffle_veto_thresh": base["shuffle_veto_thresh"],
        "head_dropout": base["head_dropout"],
        "mask_ch19": base["mask_ch19"],
        "mask_wrist_y": base["mask_wrist_y"],
        "mask_extra24": base["mask_extra24"],
        "global_gatekeeper": base["global_gatekeeper"],
        "gate_bias_scale": base["gate_bias_scale"],
        "studio_tslib_enhance": base["studio_tslib_enhance"],
        # exp-089a: construct StudioModernTcn with its training-only density
        # head iff checkpoint keys prove it exists, enabling strict load.
        # Default forward() does not use it, so ONNX tracing strips all
        # density_head nodes/initializers for both ModernTCN variants.
        "use_density_head": base["use_density_head"],
    }


def _merge_nested_config(target: dict[str, Any], raw_cfg: dict[str, Any]) -> None:
    """Merge flat or nested {'training': ..., 'model': ...} config dicts without dropping training keys."""
    if isinstance(raw_cfg.get("training"), dict):
        target.update(raw_cfg["training"])
    if isinstance(raw_cfg.get("model"), dict):
        target.update(raw_cfg["model"])
    for key, val in raw_cfg.items():
        if key not in ("training", "model"):
            target[key] = val


def load_studio_fold_model(
    checkpoint_path: str | Path,
    map_location: str = "cpu",
    config_override: dict[str, Any] | None = None,
    gate_bias_scale_override: float | None = None,
) -> Any:
    """Load a StudioMultiScaleGru fold checkpoint (.pt/.pth) in eval mode on CPU."""
    torch = _require_torch()
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    try:
        payload = torch.load(str(path), map_location=map_location, weights_only=True)
    except Exception as exc:
        print(
            f"[ensemble] WARNING: torch.load(weights_only=True) failed for {path} "
            f"({type(exc).__name__}: {exc}); falling back to weights_only=False. "
            "Only load checkpoints from trusted sources.",
            file=sys.stderr,
            flush=True,
        )
        payload = torch.load(str(path), map_location=map_location, weights_only=False)

    if isinstance(payload, torch.nn.Module):
        model = payload.to(map_location).eval()
        if gate_bias_scale_override is not None and hasattr(model, "gate_bias_scale"):
            model.gate_bias_scale = float(gate_bias_scale_override)
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload type in {path}: {type(payload).__name__}")

    model_cfg: dict[str, Any] = {}
    if isinstance(payload.get("config"), dict):
        _merge_nested_config(model_cfg, payload["config"])
    if isinstance(payload.get("model_config"), dict):
        _merge_nested_config(model_cfg, payload["model_config"])
    if isinstance(payload.get("hp"), dict):
        # jvx_train_runner checkpoints store hyperparameters under "hp";
        # surface exp-089a density metadata without overriding model_config.
        for _k in ("use_density_head", "density_ot_weight", "density_count_weight"):
            if _k in payload["hp"]:
                model_cfg.setdefault(_k, payload["hp"][_k])
    if isinstance(config_override, dict):
        _merge_nested_config(model_cfg, config_override)
    if gate_bias_scale_override is not None:
        model_cfg["gate_bias_scale"] = float(gate_bias_scale_override)

    state_dict = None
    for key in ("studio_state_dict", "model_state_dict", "state_dict"):
        if isinstance(payload.get(key), dict):
            state_dict = payload[key]
            break
    if state_dict is None:
        # Assume the checkpoint itself is a plain state_dict.
        if all(isinstance(k, str) for k in payload.keys()) and any(
            hasattr(v, "shape") for v in payload.values()
        ):
            state_dict = payload
        else:
            raise ValueError(f"Could not locate state_dict in checkpoint {path}")

    if _is_moderntcn_state_dict(state_dict, model_cfg):
        arch_kwargs = infer_moderntcn_arch_from_state_dict(state_dict, model_cfg)
        studio_cls = _import_studio_model_cls("v22_moderntcn")
    else:
        arch_kwargs = infer_studio_arch_from_state_dict(state_dict, model_cfg)
        studio_cls = _import_studio_model_cls("v20")
    model = studio_cls(**arch_kwargs)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(map_location).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


if HAS_TORCH:
    import torch as _torch
    from torch import nn as _nn

    def model_supports_clip_gate(model: Any) -> bool:
        """Return True when a Studio fold model exposes an active global_gatekeeper head."""
        return (
            bool(getattr(model, "global_gatekeeper", False))
            and getattr(model, "clip_gate_attn", None) is not None
            and getattr(model, "clip_gate_head", None) is not None
            and callable(getattr(model, "forward_diagnostics", None))
        )

    class StudioEnsembleWrapper(_nn.Module):
        """Fused single-graph multi-fold Studio ensemble preserving [B, T, in_ch] -> [B, T, out_ch].

        When `export_clip_gate=True`, emits a second clip-level output `clip_gate_prob` of shape
        `[B, 1]` containing the weighted fold-mean sigmoid probability from `global_gatekeeper`.
        """

        def __init__(
            self,
            models: Sequence[_nn.Module],
            weights: Sequence[float] | None = None,
            mode: str = "logit_avg",
            export_clip_gate: bool = False,
            logit_temperature: float = 1.0,
        ) -> None:
            super().__init__()
            if mode not in VALID_MODES:
                raise ValueError(f"Unsupported ensemble mode '{mode}'; expected one of {VALID_MODES}")
            model_list = list(models)
            norm_w = normalize_ensemble_weights(len(model_list), weights)
            if export_clip_gate and not all(model_supports_clip_gate(m) for m in model_list):
                raise ValueError(
                    "export_clip_gate=True requires all fold models to have global_gatekeeper enabled"
                )
            if not math.isfinite(logit_temperature) or logit_temperature <= 0.0:
                raise ValueError(f"logit_temperature must be a positive finite number, got {logit_temperature}")
            self.mode = mode
            self.export_clip_gate = bool(export_clip_gate)
            self.logit_temperature = float(logit_temperature)
            self.models = _nn.ModuleList()
            for model in model_list:
                model.eval()
                for param in model.parameters():
                    param.requires_grad_(False)
                self.models.append(model)
            self.register_buffer(
                "fold_weights",
                _torch.tensor(norm_w, dtype=_torch.float32),
            )

        def forward(self, features: _torch.Tensor) -> _torch.Tensor | tuple[_torch.Tensor, _torch.Tensor]:
            clean = _torch.nan_to_num(features, nan=0.0, posinf=8.0, neginf=-8.0)
            gate_prob_sum: _torch.Tensor | None = None
            if self.mode == "logit_avg":
                fused: _torch.Tensor | None = None
                for idx, model in enumerate(self.models):
                    if self.export_clip_gate:
                        diag = model.forward_diagnostics(clean)
                        raw_logits = diag["final_logits"]
                        raw_gate = _torch.nan_to_num(
                            diag["gate_prob"], nan=0.5, posinf=1.0, neginf=0.0
                        ).clamp(0.0, 1.0)
                        g_term = raw_gate * self.fold_weights[idx]
                        gate_prob_sum = g_term if gate_prob_sum is None else (gate_prob_sum + g_term)
                    else:
                        raw_logits = model(clean)
                    safe_logits = _torch.nan_to_num(
                        raw_logits,
                        nan=0.0,
                        posinf=LOGIT_CLIP_LIMIT,
                        neginf=-LOGIT_CLIP_LIMIT,
                    ).clamp(-LOGIT_CLIP_LIMIT, LOGIT_CLIP_LIMIT)
                    term = safe_logits * self.fold_weights[idx]
                    fused = term if fused is None else (fused + term)
                assert fused is not None
                if self.logit_temperature != 1.0:
                    fused = fused / self.logit_temperature
                out_logits = fused.clamp(-LOGIT_CLIP_LIMIT, LOGIT_CLIP_LIMIT)
                if self.export_clip_gate:
                    assert gate_prob_sum is not None
                    return out_logits, gate_prob_sum.clamp(0.0, 1.0)
                return out_logits

            # Probability-space averaging with opset-17-native log(p / (1 - p)) conversion.
            prob_sum: _torch.Tensor | None = None
            for idx, model in enumerate(self.models):
                if self.export_clip_gate:
                    diag = model.forward_diagnostics(clean)
                    raw_logits = diag["final_logits"]
                    raw_gate = _torch.nan_to_num(
                        diag["gate_prob"], nan=0.5, posinf=1.0, neginf=0.0
                    ).clamp(0.0, 1.0)
                    g_term = raw_gate * self.fold_weights[idx]
                    gate_prob_sum = g_term if gate_prob_sum is None else (gate_prob_sum + g_term)
                else:
                    raw_logits = model(clean)
                safe_logits = _torch.nan_to_num(
                    raw_logits,
                    nan=0.0,
                    posinf=LOGIT_CLIP_LIMIT,
                    neginf=-LOGIT_CLIP_LIMIT,
                ).clamp(-LOGIT_CLIP_LIMIT, LOGIT_CLIP_LIMIT)
                prob = _torch.sigmoid(safe_logits) * self.fold_weights[idx]
                prob_sum = prob if prob_sum is None else (prob_sum + prob)
            assert prob_sum is not None
            clamped_p = prob_sum.clamp(min=PROB_EPS, max=1.0 - PROB_EPS)
            out_logits = _torch.log(clamped_p / (1.0 - clamped_p))
            if self.logit_temperature != 1.0:
                out_logits = (out_logits / self.logit_temperature).clamp(-LOGIT_CLIP_LIMIT, LOGIT_CLIP_LIMIT)
            if self.export_clip_gate:
                assert gate_prob_sum is not None
                return out_logits, gate_prob_sum.clamp(0.0, 1.0)
            return out_logits

else:

    class StudioEnsembleWrapper:  # type: ignore[no-redef]
        """Placeholder raising a clear ImportError when PyTorch is not installed."""

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            _require_torch()


def verify_ensemble_budget(
    onnx_path: str | Path,
    *,
    reference_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    reference_gate_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    reference_outputs: dict[int, np.ndarray] | None = None,
    session_runner: Callable[[np.ndarray], np.ndarray] | None = None,
    in_ch: int = DEFAULT_IN_CHANNELS,
    expected_out_ch: int | None = None,
    max_mb: float = DEFAULT_MAX_SIZE_MB,
    max_diff: float = DEFAULT_MAX_PARITY_DIFF,
    lengths: Sequence[int] = DEFAULT_VERIFY_LENGTHS,
    seed: int = 2026,
    raise_on_failure: bool = False,
) -> dict[str, Any]:
    """Verify Helio G85 deployment guardrails for a fused Studio ONNX ensemble.

    Checks:
    1. ONNX file exists and file size <= `max_mb` (default 2.5 MB).
    2. Optional `onnx.checker.check_model` when `onnx` package is available.
    3. Dynamic sequence lengths (default T=1, 192, 900) run cleanly with consistent output shape.
    4. Zero NaN/Inf values across all tested lengths.
    5. Max absolute difference vs PyTorch reference <= `max_diff` (default 1e-4) when reference given.
    """
    path = Path(onnx_path)
    errors: list[str] = []
    if not path.is_file():
        errors.append(f"ONNX file not found: {path}")
        report: dict[str, Any] = {
            "passed": False,
            "onnx_path": str(path),
            "file_size_bytes": 0,
            "file_size_mb": 0.0,
            "max_mb": float(max_mb),
            "max_abs_diff": None,
            "max_diff_limit": float(max_diff),
            "tested_lengths": [],
            "output_shapes": {},
            "errors": errors,
        }
        if raise_on_failure:
            raise ValueError("; ".join(errors))
        return report

    file_size_bytes = int(path.stat().st_size)
    file_size_mb = file_size_bytes / (1024.0 * 1024.0)
    if file_size_bytes <= 0:
        errors.append(f"ONNX file is empty (0 bytes): {path}")
    elif file_size_mb > float(max_mb):
        errors.append(
            f"ONNX file size {file_size_mb:.3f} MB exceeds Helio G85 budget {float(max_mb):.3f} MB"
        )

    runner = session_runner
    gate_runner: Callable[[np.ndarray], np.ndarray] | None = None
    input_name = "features"
    output_name = "logits"
    output_names_found: list[str] = [output_name]
    if runner is None:
        onnx_mod = _optional_onnx()
        if onnx_mod is not None:
            try:
                onnx_model = onnx_mod.load(str(path))
                onnx_mod.checker.check_model(onnx_model)
            except Exception as exc:
                errors.append(f"ONNX model check failed: {exc}")
        ort = _require_onnxruntime()
        try:
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            input_name = sess.get_inputs()[0].name
            output_names_found = [o.name for o in sess.get_outputs()]
            output_name = output_names_found[0]
            runner = lambda arr: np.asarray(sess.run([output_name], {input_name: arr})[0], dtype=np.float32)
            if "clip_gate_prob" in output_names_found:
                gate_runner = lambda arr: np.asarray(
                    sess.run(["clip_gate_prob"], {input_name: arr})[0], dtype=np.float32
                )
        except Exception as exc:
            errors.append(f"ONNX Runtime session initialization failed: {exc}")

    tested_lengths: list[int] = []
    output_shapes: dict[int, list[int]] = {}
    observed_out_ch: int | None = expected_out_ch
    max_observed_diff: float | None = None
    max_gate_diff: float | None = None

    if runner is not None:
        if reference_gate_fn is not None and gate_runner is None:
            errors.append("Expected clip_gate_prob output not found in ONNX graph")
        rng = np.random.default_rng(seed)
        for seq_len in lengths:
            t_len = int(seq_len)
            if t_len < 1:
                errors.append(f"Invalid verification sequence length: {t_len}")
                continue
            sample_x = rng.normal(loc=0.0, scale=0.5, size=(1, t_len, int(in_ch))).astype(np.float32)
            try:
                out = np.asarray(runner(sample_x))
            except Exception as exc:
                errors.append(f"Inference failed at T={t_len}: {exc}")
                continue
            tested_lengths.append(t_len)
            output_shapes[t_len] = [int(d) for d in out.shape]
            if out.ndim != 3 or out.shape[0] != 1 or out.shape[1] != t_len or out.shape[2] < 1:
                errors.append(
                    f"Unexpected output shape at T={t_len}: got {tuple(out.shape)}, expected (1, {t_len}, C)"
                )
                continue
            if observed_out_ch is None:
                observed_out_ch = int(out.shape[2])
            elif int(out.shape[2]) != observed_out_ch:
                errors.append(
                    f"Output channel mismatch at T={t_len}: got {out.shape[2]}, expected {observed_out_ch}"
                )
            if not np.isfinite(out).all():
                nan_cnt = int(np.isnan(out).sum())
                inf_cnt = int(np.isinf(out).sum())
                errors.append(
                    f"Non-finite output detected at T={t_len} (nan={nan_cnt}, inf={inf_cnt})"
                )
                continue

            ref_arr = None
            if reference_outputs is not None and t_len in reference_outputs:
                ref_arr = np.asarray(reference_outputs[t_len], dtype=np.float32)
            elif reference_fn is not None:
                ref_arr = np.asarray(reference_fn(sample_x), dtype=np.float32)

            if ref_arr is not None:
                if ref_arr.shape != out.shape:
                    errors.append(
                        f"Reference shape mismatch at T={t_len}: ref={ref_arr.shape}, onnx={out.shape}"
                    )
                elif not np.isfinite(ref_arr).all():
                    errors.append(f"Non-finite reference output at T={t_len}")
                else:
                    diff = float(np.max(np.abs(out.astype(np.float64) - ref_arr.astype(np.float64))))
                    max_observed_diff = diff if max_observed_diff is None else max(max_observed_diff, diff)
                    if diff > float(max_diff):
                        errors.append(
                            f"Parity drift at T={t_len}: max_abs_diff={diff:.3e} > limit {float(max_diff):.3e}"
                        )

            if gate_runner is not None:
                try:
                    gate_out = np.asarray(gate_runner(sample_x), dtype=np.float32)
                    if gate_out.shape != (1, 1):
                        errors.append(
                            f"Unexpected clip_gate_prob shape at T={t_len}: got {tuple(gate_out.shape)}, expected (1, 1)"
                        )
                    elif not np.isfinite(gate_out).all():
                        errors.append(f"Non-finite clip_gate_prob at T={t_len}")
                    elif float(gate_out[0, 0]) < -1e-5 or float(gate_out[0, 0]) > 1.0 + 1e-5:
                        errors.append(
                            f"Out-of-range clip_gate_prob at T={t_len}: {float(gate_out[0, 0]):.6f}"
                        )
                    elif reference_gate_fn is not None:
                        ref_gate = np.asarray(reference_gate_fn(sample_x), dtype=np.float32)
                        g_diff = float(np.max(np.abs(gate_out.astype(np.float64) - ref_gate.astype(np.float64))))
                        max_gate_diff = g_diff if max_gate_diff is None else max(max_gate_diff, g_diff)
                        if g_diff > float(max_diff):
                            errors.append(
                                f"clip_gate_prob parity drift at T={t_len}: max_abs_diff={g_diff:.3e} > limit {float(max_diff):.3e}"
                            )
                except Exception as exc:
                    errors.append(f"clip_gate_prob inference failed at T={t_len}: {exc}")

    if runner is not None and not tested_lengths:
        errors.append("No valid verification sequence lengths were tested")

    report = {
        "passed": len(errors) == 0,
        "onnx_path": str(path),
        "input_name": input_name,
        "output_name": output_name,
        "output_names": output_names_found,
        "has_clip_gate": "clip_gate_prob" in output_names_found,
        "file_size_bytes": file_size_bytes,
        "file_size_mb": round(file_size_mb, 4),
        "max_mb": float(max_mb),
        "max_abs_diff": None if max_observed_diff is None else float(max_observed_diff),
        "max_gate_abs_diff": None if max_gate_diff is None else float(max_gate_diff),
        "max_diff_limit": float(max_diff),
        "tested_lengths": tested_lengths,
        "output_shapes": output_shapes,
        "errors": errors,
    }
    if raise_on_failure and not report["passed"]:
        raise ValueError("; ".join(errors))
    return report


def export_fused_ensemble_onnx(
    models: Sequence[Any],
    out_path: str | Path,
    *,
    weights: Sequence[float] | None = None,
    mode: str = "logit_avg",
    in_ch: int | None = None,
    opset_version: int = DEFAULT_OPSET_VERSION,
    verify: bool = True,
    max_mb: float = DEFAULT_MAX_SIZE_MB,
    max_diff: float = DEFAULT_MAX_PARITY_DIFF,
    verify_lengths: Sequence[int] = DEFAULT_VERIFY_LENGTHS,
    export_clip_gate: bool | None = None,
    logit_temperature: float = 1.0,
) -> dict[str, Any]:
    """Export K Studio fold models into a single ONNX opset-17 graph and verify budget.

    When `export_clip_gate` is None (default), auto-enables a backward-compatible second output
    `clip_gate_prob` (`[B, 1]`) whenever all fold models expose an active `global_gatekeeper` head.
    """
    torch = _require_torch()
    model_list = list(models)
    effective_clip_gate = (
        all(model_supports_clip_gate(m) for m in model_list)
        if export_clip_gate is None
        else bool(export_clip_gate)
    )
    wrapper = StudioEnsembleWrapper(
        model_list,
        weights=weights,
        mode=mode,
        export_clip_gate=effective_clip_gate,
        logit_temperature=float(logit_temperature),
    ).cpu().eval()

    if in_ch is None:
        first_model = model_list[0]
        if hasattr(first_model, "norm_mean"):
            in_ch = int(first_model.norm_mean.numel())
        else:
            in_ch = DEFAULT_IN_CHANNELS

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.zeros((1, 64, int(in_ch)), dtype=torch.float32)
    with torch.no_grad():
        dummy_raw = wrapper(dummy_input)
    dummy_out = dummy_raw[0] if effective_clip_gate else dummy_raw
    expected_out_ch = int(dummy_out.shape[-1])

    onnx_kwargs: dict[str, Any] = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        onnx_kwargs["dynamo"] = False

    out_names = ["logits", "clip_gate_prob"] if effective_clip_gate else ["logits"]
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_file.parent),
        prefix=f".{out_file.stem}.",
        suffix=".tmp.onnx",
    )
    os.close(fd)
    tmp_onnx = Path(tmp_name)

    result: dict[str, Any] = {
        "onnx_path": str(out_file),
        "num_models": len(model_list),
        "mode": mode,
        "weights": [float(v) for v in wrapper.fold_weights.detach().cpu().tolist()],
        "in_ch": int(in_ch),
        "out_ch": expected_out_ch,
        "output_names": out_names,
        "has_clip_gate": effective_clip_gate,
        "logit_temperature": float(logit_temperature),
        "opset_version": int(opset_version),
    }

    try:
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(tmp_onnx),
            input_names=["features"],
            output_names=out_names,
            dynamic_axes={"features": {1: "seq_len"}, "logits": {1: "seq_len"}},
            opset_version=int(opset_version),
            **onnx_kwargs,
        )

        if verify:
            def _pt_reference(sample_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    tensor_in = torch.from_numpy(sample_np)
                    out = wrapper(tensor_in)
                    logits_t = out[0] if effective_clip_gate else out
                    return logits_t.cpu().numpy().astype(np.float32)

            def _pt_gate_reference(sample_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    tensor_in = torch.from_numpy(sample_np)
                    out = wrapper(tensor_in)
                    return out[1].cpu().numpy().astype(np.float32)

            verification = verify_ensemble_budget(
                tmp_onnx,
                reference_fn=_pt_reference,
                reference_gate_fn=_pt_gate_reference if effective_clip_gate else None,
                in_ch=int(in_ch),
                expected_out_ch=expected_out_ch,
                max_mb=max_mb,
                max_diff=max_diff,
                lengths=verify_lengths,
                raise_on_failure=True,
            )
            verification["onnx_path"] = str(out_file)
            result["verification"] = verification

        os.replace(tmp_onnx, out_file)
    finally:
        if tmp_onnx.exists():
            tmp_onnx.unlink(missing_ok=True)
    return result


def benchmark_oof_ensembles(
    oof_archives: Sequence[dict[str, np.ndarray]],
    *,
    weights: Sequence[float] | None = None,
    mode: str = "logit_avg",
    inputs_are_probs: bool = False,
    spike_threshold: float = 0.80,
    suppression_threshold: float = 0.50,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compare single-model OOF predictions vs K-model averaged ensemble predictions.

    Returns (summary_metrics_dict, fused_logits_or_probs_by_video).
    """
    archives = list(oof_archives)
    k = len(archives)
    norm_w = normalize_ensemble_weights(k, weights)

    common_videos = sorted(set.intersection(*(set(a.keys()) for a in archives)))
    if not common_videos:
        raise ValueError("No common video keys found across OOF archives")

    per_model_high80 = [0 for _ in range(k)]
    per_model_over50 = [0 for _ in range(k)]
    ensemble_high80 = 0
    ensemble_over50 = 0
    cancelled_spikes = 0
    total_frames = 0
    variance_sum = 0.0
    fused_map: dict[str, np.ndarray] = {}

    for video in common_videos:
        fold_arrs = [np.asarray(a[video], dtype=np.float32) for a in archives]
        if inputs_are_probs:
            fused_probs = combine_fold_probs(fold_arrs, weights=norm_w)
            fused_map[video] = fused_probs
            member_probs = [
                np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                for arr in fold_arrs
            ]
        else:
            fused_logits = combine_fold_logits(fold_arrs, weights=norm_w, mode=mode)
            fused_map[video] = fused_logits
            fused_probs = stable_sigmoid(fused_logits)
            member_probs = [stable_sigmoid(arr) for arr in fold_arrs]

        ev_ch = min(3, fused_probs.shape[-1])
        ens_ev = fused_probs[..., :ev_ch].max(axis=-1)
        mem_evs = np.stack([mp[..., :ev_ch].max(axis=-1) for mp in member_probs], axis=0)

        total_frames += int(ens_ev.size)
        variance_sum += float(np.var(mem_evs, axis=0).sum())
        for idx in range(k):
            per_model_high80[idx] += int((mem_evs[idx] >= spike_threshold).sum())
            per_model_over50[idx] += int((mem_evs[idx] >= suppression_threshold).sum())
        ensemble_high80 += int((ens_ev >= spike_threshold).sum())
        ensemble_over50 += int((ens_ev >= suppression_threshold).sum())

        single_spike = mem_evs.max(axis=0) >= spike_threshold
        suppressed = ens_ev < suppression_threshold
        cancelled_spikes += int((single_spike & suppressed).sum())

    denom = max(1, total_frames)
    mean_single_high80 = float(np.mean(per_model_high80))
    mean_single_over50 = float(np.mean(per_model_over50))
    summary = {
        "num_models": k,
        "mode": "prob_avg" if inputs_are_probs else mode,
        "weights": [float(v) for v in norm_w.tolist()],
        "common_videos": len(common_videos),
        "total_frames": total_frames,
        "mean_inter_model_var": round(variance_sum / denom, 6),
        "per_model_frames_ge_50": per_model_over50,
        "per_model_frames_ge_80": per_model_high80,
        "mean_single_frames_ge_50": round(mean_single_over50, 2),
        "mean_single_frames_ge_80": round(mean_single_high80, 2),
        "ensemble_frames_ge_50": ensemble_over50,
        "ensemble_frames_ge_80": ensemble_high80,
        "cancelled_single_model_spikes": cancelled_spikes,
    }
    return summary, fused_map


def _load_npz_archive(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"OOF archive not found: {path}")
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def _atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text atomically via a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for fused ensemble export, verification, and OOF benchmarking."""
    parser = argparse.ArgumentParser(
        description=(
            "Export a Helio-G85-safe fused multi-fold Studio ONNX opset-17 ensemble "
            "or benchmark K-fold / K-seed OOF ensemble averaging."
        )
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        default=None,
        help="Paths to K (2..5) StudioMultiScaleGru fold checkpoint files (.pt/.pth)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("studio_ensemble.onnx"),
        help="Output path for the fused single-file ONNX opset-17 ensemble",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="logit_avg",
        help="Ensemble combination mode: logit_avg (default) or prob_avg",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative validation weights matching --checkpoints or --benchmark-oof",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=DEFAULT_MAX_SIZE_MB,
        help=f"Maximum allowed ONNX file size in MB (default: {DEFAULT_MAX_SIZE_MB})",
    )
    parser.add_argument(
        "--max-diff",
        type=float,
        default=DEFAULT_MAX_PARITY_DIFF,
        help=f"Maximum allowed PyTorch-vs-ONNX abs diff (default: {DEFAULT_MAX_PARITY_DIFF})",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET_VERSION,
        help=f"ONNX opset version (default: {DEFAULT_OPSET_VERSION})",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip ONNX Runtime dynamic-shape and parity verification after export",
    )
    parser.add_argument(
        "--verify-only",
        type=Path,
        default=None,
        help="Verify an existing Studio ONNX file against Helio G85 size and dynamic-T checks",
    )
    parser.add_argument(
        "--benchmark-oof",
        nargs="+",
        type=Path,
        default=None,
        help="Compare single-model vs K-model averaged predictions across K (2..5) OOF .npz files",
    )
    parser.add_argument(
        "--oof-are-probs",
        action="store_true",
        help="Interpret --benchmark-oof arrays as probabilities instead of raw logits",
    )
    parser.add_argument(
        "--out-oof",
        type=Path,
        default=None,
        help="Optional output .npz path to save fused OOF predictions from --benchmark-oof",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON config file (e.g. active_config.json) providing StudioMultiScaleGru hyperparameters",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Optional post-hoc logit temperature T > 0 baked into ONNX output as logits / T (default: 1.0)",
    )
    parser.add_argument(
        "--gate-bias-scale",
        type=float,
        default=None,
        help="Optional explicit gate_bias_scale override (default: 0.0 when omitted in checkpoint metadata)",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to write JSON summary of export, verification, or OOF benchmark",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.max_mb <= 0.0 or not math.isfinite(args.max_mb):
        parser.error("--max-mb must be a positive finite number")
    if args.max_diff <= 0.0 or not math.isfinite(args.max_diff):
        parser.error("--max-diff must be a positive finite number")
    if args.gate_bias_scale is not None and (
        not math.isfinite(args.gate_bias_scale) or args.gate_bias_scale < 0.0
    ):
        parser.error("--gate-bias-scale must be a finite number >= 0.0")
    if not math.isfinite(args.temperature) or args.temperature <= 0.0:
        parser.error("--temperature must be a positive finite number")

    cli_config: dict[str, Any] | None = None
    if args.config is not None:
        if not args.config.is_file():
            parser.error(f"--config file not found: {args.config}")
        loaded_cfg = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(loaded_cfg, dict):
            parser.error(f"--config must contain a JSON object: {args.config}")
        cli_config = loaded_cfg

    report: dict[str, Any] = {}

    if args.benchmark_oof is not None:
        archives = [_load_npz_archive(p) for p in args.benchmark_oof]
        summary, fused_map = benchmark_oof_ensembles(
            archives,
            weights=args.weights,
            mode=args.mode,
            inputs_are_probs=bool(args.oof_are_probs),
        )
        if args.out_oof is not None:
            args.out_oof.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.out_oof, **fused_map)
            summary["out_oof"] = str(args.out_oof)
        report["oof_benchmark"] = summary
        print(
            f"[ensemble] OOF benchmark ({summary['num_models']} models, mode={summary['mode']}, "
            f"videos={summary['common_videos']}): mean_var={summary['mean_inter_model_var']:.6f}, "
            f"single_ge80={summary['mean_single_frames_ge_80']:.1f} -> "
            f"ens_ge80={summary['ensemble_frames_ge_80']}, "
            f"cancelled_spikes={summary['cancelled_single_model_spikes']}",
            flush=True,
        )

    if args.verify_only is not None:
        verification = verify_ensemble_budget(
            args.verify_only,
            max_mb=args.max_mb,
            max_diff=args.max_diff,
            raise_on_failure=False,
        )
        report["verification"] = verification
        status = "PASS" if verification["passed"] else "FAIL"
        print(
            f"[ensemble] Verify {status}: {args.verify_only} "
            f"({verification['file_size_mb']:.3f} MB / {verification['max_mb']:.3f} MB, "
            f"lengths={verification['tested_lengths']})",
            flush=True,
        )
        if not verification["passed"]:
            for err in verification["errors"]:
                print(f"[ensemble] ERROR: {err}", file=sys.stderr, flush=True)
            if args.json_report is not None:
                _atomic_write_text(args.json_report, json.dumps(report, indent=2) + "\n")
            return 1

    if args.checkpoints is not None:
        normalize_ensemble_weights(len(args.checkpoints), args.weights)
        models = [
            load_studio_fold_model(
                ckpt,
                map_location="cpu",
                config_override=cli_config,
                gate_bias_scale_override=args.gate_bias_scale,
            )
            for ckpt in args.checkpoints
        ]
        export_summary = export_fused_ensemble_onnx(
            models,
            args.out,
            weights=args.weights,
            mode=args.mode,
            opset_version=args.opset,
            verify=not args.no_verify,
            max_mb=args.max_mb,
            max_diff=args.max_diff,
            logit_temperature=args.temperature,
        )
        report["export"] = export_summary
        ver = export_summary.get("verification") or {}
        size_mb = ver.get("file_size_mb", Path(args.out).stat().st_size / (1024.0 * 1024.0))
        max_abs_diff = ver.get("max_abs_diff")
        diff_str = f", max_abs_diff={max_abs_diff:.2e}" if max_abs_diff is not None else ""
        print(
            f"[ensemble] Exported fused ONNX ({export_summary['num_models']} folds, "
            f"mode={export_summary['mode']}, T={export_summary['logit_temperature']:.3f}, opset={export_summary['opset_version']}): "
            f"{args.out} ({size_mb:.3f} MB{diff_str})",
            flush=True,
        )

    if not report:
        parser.error("Specify one of --checkpoints, --verify-only, or --benchmark-oof")

    if args.json_report is not None:
        _atomic_write_text(args.json_report, json.dumps(report, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

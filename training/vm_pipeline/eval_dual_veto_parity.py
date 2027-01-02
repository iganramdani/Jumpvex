#!/usr/bin/env python3
"""
Android-Parity Dual-Veto Evaluator & Threshold Safety Guard (Non-Locked Companion).

Mirrors Android Studio production logic bit-for-bit without modifying any of the 5 locked
evaluation files (`calibrate_ai08.py`, `eval_holdout.py`, `verify_governance_lock.py`,
`manifest_holdout20.tsv`, `ground_truth_holdout20.csv`):
  1. `StudioOnnxTemporalCore.aggregateChunkGateProb`: frame-length weighted `clip_gate_prob`
     from 2-output Studio ONNX ensembles (`["logits", "clip_gate_prob"]`).
  2. `MiniVarDecisionGate.evaluate` (`MiniVarPanel.kt`): Dual-Veto combining
     `globalGateVeto` (`clip_gate_prob < studio_global_gate_threshold`) OR `eyesVeto`
     (Ref2 handle vision + Ref3 audio whip / Strong-Eyes override).
  3. `select_safe_threshold`: prevents degenerate `cal_data["best"]` thresholds (`> 0.85`,
     such as `0.98`) from poisoning `model_meta.json` when pose-only `calibrate_ai08.py`
     returns `no_eligible_candidate`.

Supports both:
  - Standalone retroactive audit on existing `exp-075a` 5-Fold artifacts in Google Drive (CPU-only).
  - Automatic invocation inside `colab_cli_v22_release_pipeline.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PIPE_DIR = Path(__file__).resolve().parent
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

try:
    import jumpvex_core as _jumpvex_core  # type: ignore[import-not-found]
except Exception:
    _jumpvex_core = None

_MINIVAR_REASON_MAP = {
    0: "",
    1: "dual_veto",
    2: "global_gate_veto",
    3: "eyes_strong_override",
    4: "eyes_veto",
    5: "eyes_veto",
}


# Mirror of MiniVarPanel.kt constants & TemporalCore.kt ModelCalibrationMeta defaults
BASE_W_POSE = 0.45
BASE_W_EYES = 0.35
BASE_W_EARS = 0.20
MIN_EYES_FLOOR = 0.20


@dataclass(frozen=True)
class DualVetoConfig:
    mini_var_enabled: bool = True
    mini_var_ropeless_veto_threshold: float = 0.18
    mini_var_min_eye_scale_confidence: float = 0.35
    mini_var_max_ears_for_veto: float = 0.35
    mini_var_strong_eyes_override_threshold: float = 0.12
    mini_var_strong_eyes_override_min_scale: float = 0.40
    studio_global_gate_threshold: float = 0.50
    mini_var_strong_eyes_positive_shield: float = 0.85
    mini_var_strong_eyes_positive_shield_min_scale: float = 0.50
    mini_var_strong_eyes_positive_shield_min_gate: float = 0.30


def _aggregate_chunk_gate_prob_py(weighted_sum: float, weight_total: int) -> float | None:
    if weight_total <= 0 or not math.isfinite(float(weighted_sum)):
        return None
    avg = float(weighted_sum) / float(weight_total)
    if not math.isfinite(avg):
        return None
    return max(0.0, min(1.0, avg))


def aggregate_chunk_gate_prob(weighted_sum: float, weight_total: int) -> float | None:
    """Single-source Studio chunk gate aggregator (Rust PyO3 first, pure-Python fallback)."""
    if _jumpvex_core is not None and hasattr(_jumpvex_core, "py_aggregate_chunk_gate_prob"):
        val = _jumpvex_core.py_aggregate_chunk_gate_prob(float(weighted_sum), int(weight_total))
        return None if val is None else float(val)
    return _aggregate_chunk_gate_prob_py(weighted_sum, weight_total)


def _top_k_mean_prob_py(
    values: Sequence[float],
    topk_frac: float = 0.35,
    topk_min: int = 2,
) -> float | None:
    valid = sorted(
        (max(0.0, min(1.0, float(v))) for v in values if math.isfinite(float(v))),
        reverse=True,
    )
    if not valid:
        return None
    frac = max(0.01, min(1.0, float(topk_frac))) if math.isfinite(float(topk_frac)) else 0.35
    k = max(1, min(len(valid), max(max(1, int(topk_min)), int(math.ceil(len(valid) * frac)))))
    return max(0.0, min(1.0, sum(valid[:k]) / float(k)))


def top_k_mean_prob(
    values: Sequence[float],
    topk_frac: float = 0.35,
    topk_min: int = 2,
) -> float | None:
    """Single-source Ref2 Eyes Top-K pooling (Rust PyO3 first, pure-Python fallback)."""
    if _jumpvex_core is not None and hasattr(_jumpvex_core, "py_top_k_mean_prob"):
        val = _jumpvex_core.py_top_k_mean_prob(
            [float(v) for v in values],
            float(topk_frac),
            max(1, int(topk_min)),
        )
        return None if val is None else float(val)
    return _top_k_mean_prob_py(values, topk_frac=topk_frac, topk_min=topk_min)


def _trimmed_mean_prob_py(values: Sequence[float]) -> float | None:
    valid = sorted(max(0.0, min(1.0, float(v))) for v in values if math.isfinite(float(v)))
    if not valid:
        return None
    if len(valid) <= 3:
        return max(0.0, min(1.0, sum(valid) / float(len(valid))))
    trim = max(1, len(valid) // 6)
    sub = valid[trim : max(trim + 1, len(valid) - trim)]
    return max(0.0, min(1.0, sum(sub) / float(len(sub))))


def trimmed_mean_prob(values: Sequence[float]) -> float | None:
    """Single-source Ref3 Ears 1/6-trimmed pooling (Rust PyO3 first, pure-Python fallback)."""
    if _jumpvex_core is not None and hasattr(_jumpvex_core, "py_trimmed_mean_prob"):
        val = _jumpvex_core.py_trimmed_mean_prob([float(v) for v in values])
        return None if val is None else float(val)
    return _trimmed_mean_prob_py(values)


def evaluate_mini_var_dual_veto(
    pose_prob: float,
    handle_prob: float | None = None,
    eye_scale_confidence: float = 0.0,
    whip_prob: float | None = None,
    audio_confidence: float = 0.0,
    global_gate_prob: float | None = None,
    cfg: DualVetoConfig | None = None,
) -> dict[str, Any]:
    """Single-source Mini-VAR Dual-Veto Gate (Rust PyO3 first, pure-Python fallback)."""
    c = cfg or DualVetoConfig()
    if _jumpvex_core is not None and hasattr(_jumpvex_core, "py_evaluate_mini_var_gate"):
        ropeless_veto, eff_global_veto, eyes_veto, fused_final, valid_gate, reason_code, _active_refs = (
            _jumpvex_core.py_evaluate_mini_var_gate(
                float(pose_prob),
                None if handle_prob is None else float(handle_prob),
                float(eye_scale_confidence),
                None if whip_prob is None else float(whip_prob),
                float(audio_confidence),
                None if global_gate_prob is None else float(global_gate_prob),
                bool(c.mini_var_enabled),
                float(c.mini_var_ropeless_veto_threshold),
                float(c.mini_var_min_eye_scale_confidence),
                float(c.mini_var_max_ears_for_veto),
                float(c.mini_var_strong_eyes_override_threshold),
                float(c.mini_var_strong_eyes_override_min_scale),
                float(c.studio_global_gate_threshold),
                float(c.mini_var_strong_eyes_positive_shield),
                float(c.mini_var_strong_eyes_positive_shield_min_scale),
                float(c.mini_var_strong_eyes_positive_shield_min_gate),
            )
        )
        return {
            "ropeless_veto": bool(ropeless_veto),
            "global_gate_veto": bool(eff_global_veto),
            "eyes_veto": bool(eyes_veto),
            "fused_prob": round(float(fused_final), 5),
            "global_gate_prob": round(float(valid_gate), 5) if valid_gate is not None else None,
            "reason": _MINIVAR_REASON_MAP.get(int(reason_code), ""),
        }
    return _evaluate_mini_var_dual_veto_py(
        pose_prob=pose_prob,
        handle_prob=handle_prob,
        eye_scale_confidence=eye_scale_confidence,
        whip_prob=whip_prob,
        audio_confidence=audio_confidence,
        global_gate_prob=global_gate_prob,
        cfg=c,
    )


def _evaluate_mini_var_dual_veto_py(
    pose_prob: float,
    handle_prob: float | None = None,
    eye_scale_confidence: float = 0.0,
    whip_prob: float | None = None,
    audio_confidence: float = 0.0,
    global_gate_prob: float | None = None,
    cfg: DualVetoConfig | None = None,
) -> dict[str, Any]:
    """Pure-Python fallback mirroring MiniVarDecisionGate.evaluate in MiniVarPanel.kt."""
    c = cfg or DualVetoConfig()
    p_pose = max(0.0, min(1.0, float(pose_prob))) if math.isfinite(float(pose_prob)) else 0.5
    valid_gate: float | None = None
    if global_gate_prob is not None and math.isfinite(float(global_gate_prob)):
        valid_gate = max(0.0, min(1.0, float(global_gate_prob)))
    global_gate_veto = (valid_gate is not None) and (valid_gate < c.studio_global_gate_threshold)

    has_eyes = (handle_prob is not None) and math.isfinite(float(handle_prob))
    c_eyes = max(0.0, min(1.0, float(eye_scale_confidence))) if math.isfinite(float(eye_scale_confidence)) else 0.0
    c_ears = max(0.0, min(1.0, float(audio_confidence))) if math.isfinite(float(audio_confidence)) else 0.0
    has_audible_ears = (whip_prob is not None) and math.isfinite(float(whip_prob)) and (c_ears > 0.05)

    if (not c.mini_var_enabled) or ((not has_eyes) and (not has_audible_ears)):
        fused = min(p_pose, valid_gate) if (global_gate_veto and valid_gate is not None) else p_pose
        return {
            "ropeless_veto": bool(global_gate_veto),
            "global_gate_veto": bool(global_gate_veto),
            "eyes_veto": False,
            "fused_prob": round(float(fused), 5),
            "global_gate_prob": round(valid_gate, 5) if valid_gate is not None else None,
            "reason": "global_gate_veto" if global_gate_veto else "",
        }

    p_eyes = max(0.0, min(1.0, float(handle_prob))) if has_eyes else 0.5
    p_ears = max(0.0, min(1.0, float(whip_prob))) if has_audible_ears else 0.5

    w_pose = BASE_W_POSE
    w_eyes = BASE_W_EYES * max(MIN_EYES_FLOOR, c_eyes) if has_eyes else 0.0
    w_ears = BASE_W_EARS * c_ears if has_audible_ears else 0.0
    total_w = max(1e-5, w_pose + w_eyes + w_ears)
    fused = max(0.0, min(1.0, (w_pose * p_pose + w_eyes * p_eyes + w_ears * p_ears) / total_w))

    eyes_clear_ropeless = (
        has_eyes
        and (p_eyes <= c.mini_var_ropeless_veto_threshold)
        and (c_eyes >= c.mini_var_min_eye_scale_confidence)
    )
    ears_agree_or_unavail = (not has_audible_ears) or (p_ears <= c.mini_var_max_ears_for_veto)
    strong_eyes_override = (
        has_eyes
        and (p_eyes <= c.mini_var_strong_eyes_override_threshold)
        and (c_eyes >= c.mini_var_strong_eyes_override_min_scale)
    )
    eyes_veto = bool(eyes_clear_ropeless and (ears_agree_or_unavail or strong_eyes_override))
    strong_eyes_pos_shield = bool(
        has_eyes
        and (p_eyes >= c.mini_var_strong_eyes_positive_shield)
        and (c_eyes >= c.mini_var_strong_eyes_positive_shield_min_scale)
        and (valid_gate is not None)
        and (valid_gate >= c.mini_var_strong_eyes_positive_shield_min_gate)
    )
    eff_global_gate_veto = bool(global_gate_veto and not strong_eyes_pos_shield)
    trigger_veto = bool(eff_global_gate_veto or eyes_veto)

    if eff_global_gate_veto and eyes_veto:
        reason = "dual_veto"
    elif eff_global_gate_veto:
        reason = "global_gate_veto"
    elif eyes_veto:
        reason = "eyes_strong_override" if (has_audible_ears and not ears_agree_or_unavail) else "eyes_veto"
    else:
        reason = ""

    final_fused = min(fused, valid_gate) if (eff_global_gate_veto and valid_gate is not None) else fused
    return {
        "ropeless_veto": trigger_veto,
        "global_gate_veto": bool(eff_global_gate_veto),
        "eyes_veto": bool(eyes_veto),
        "fused_prob": round(float(final_fused), 5),
        "global_gate_prob": round(valid_gate, 5) if valid_gate is not None else None,
        "reason": reason,
    }


def select_safe_threshold(
    cal_data: dict[str, Any] | None,
    dual_veto_audit: dict[str, Any] | None = None,
    default_threshold: float = 0.60,
    min_threshold: float = 0.45,
    max_threshold: float = 0.85,
) -> tuple[float, str, dict[str, Any]]:
    """
    Choose a safe production threshold in [min_threshold, max_threshold].

    Prevents the `exp-075a` bug where `cal_data["promoted"]` is None and falling back to
    `cal_data["best"]` silently writes a degenerate `0.98` threshold into `model_meta.json`.
    """
    cal = cal_data or {}
    promoted = cal.get("promoted")
    if isinstance(promoted, dict):
        params = promoted.get("parameters") or {}
        thr = params.get("threshold")
        if thr is not None and math.isfinite(float(thr)):
            t_val = float(thr)
            if min_threshold <= t_val <= max_threshold:
                return round(t_val, 4), "pose_only_promoted", dict(params)

    if isinstance(dual_veto_audit, dict):
        rec_thr = dual_veto_audit.get("recommended_threshold")
        if rec_thr is not None and math.isfinite(float(rec_thr)):
            t_val = float(rec_thr)
            if min_threshold <= t_val <= max_threshold:
                rec_params = dict(dual_veto_audit.get("recommended_parameters") or {})
                rec_params["threshold"] = round(t_val, 4)
                return round(t_val, 4), "dual_veto_calibrated", rec_params

    safe_thr = max(min_threshold, min(max_threshold, float(default_threshold)))
    fallback_params: dict[str, Any] = {}
    best = cal.get("best")
    if isinstance(best, dict) and isinstance(best.get("parameters"), dict):
        fallback_params = dict(best["parameters"])
    fallback_params["threshold"] = round(safe_thr, 4)
    return round(safe_thr, 4), "safe_default_fallback", fallback_params


def _canonical_stem(name: str) -> str:
    base = Path(str(name)).name
    if base.endswith("#mlkit"):
        base = base[: -len("#mlkit")]
    return Path(base).stem


def _load_ref_predictions(path: Path | None, prob_key: str, conf_key: str) -> dict[str, tuple[float, float]]:
    if path is None or not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("predictions") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        return {}
    out: dict[str, tuple[float, float]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        p = row.get(prob_key)
        if p is None or not math.isfinite(float(p)):
            continue
        c = row.get(conf_key, 1.0)
        c_val = float(c) if (c is not None and math.isfinite(float(c))) else 1.0
        for key_field in ("filename", "stem"):
            val = row.get(key_field)
            if val:
                sval = str(val)
                cstem = _canonical_stem(sval)
                out[sval] = (float(p), c_val)
                out[cstem] = (float(p), c_val)
                if len(cstem) > 64:
                    trunc = cstem[:48] + "_" + cstem[-12:]
                    out[trunc] = (float(p), c_val)
                    out[trunc + ".mp4"] = (float(p), c_val)
    return out


def _load_gate_map(path: Path | None) -> dict[str, float]:
    if path is None or not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    src = raw.get("clip_gate_prob") if isinstance(raw, dict) and isinstance(raw.get("clip_gate_prob"), dict) else raw
    if not isinstance(src, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in src.items():
        if v is not None and math.isfinite(float(v)):
            out[str(k)] = float(v)
            out[_canonical_stem(str(k))] = float(v)
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def run_studio_onnx_with_gate(
    sess: Any,
    session_x: np.ndarray,
) -> tuple[np.ndarray, float | None]:
    """Run Studio ONNX session and return (logits [T, C], optional clip_gate_prob float)."""
    in_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {in_name: session_x[None, :, :].astype(np.float32)})
    logits = np.asarray(outputs[0][0], dtype=np.float32)
    gate_prob: float | None = None
    if len(outputs) >= 2:
        g_arr = np.asarray(outputs[1], dtype=np.float32).reshape(-1)
        if g_arr.size >= 1 and math.isfinite(float(g_arr[0])):
            gate_prob = max(0.0, min(1.0, float(g_arr[0])))
    return logits, gate_prob


def audit_oof_dual_veto(
    features_bin: Path,
    oof_scores_npz: Path,
    oof_gate_json: Path | None = None,
    ref2_oof_json: Path | None = None,
    ref3_oof_json: Path | None = None,
    thresholds: tuple[float, ...] = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85),
    min_kinematic_lift: float = 0.0,
    min_hip_lift: float = 0.0,
    min_distal_conf: float = 0.30,
    min_wrist_activity: float = 0.0,
    cfg: DualVetoConfig | None = None,
    exclude_ijrc: bool = True,
    use_rust_ssot: bool = False,
    rust_module: Any = None,
) -> dict[str, Any]:
    """Evaluate 170-Video OOF under Pose-Only, +GlobalGate, +MiniVAR, and +DualVeto."""
    import calibrate_ai08 as cal  # locked module, read-only import
    import eval_holdout as eh  # locked module, read-only import
    import train_v20 as tv

    v_cfg = cfg or DualVetoConfig()
    records = tv.load_features_v18(features_bin)
    records = cal.filter_records_by_backbone(records, "mediapipe")
    if exclude_ijrc:
        records = [r for r in records if int(r.get("is_ijrc", 0)) == 0]

    oof_npz = np.load(oof_scores_npz, allow_pickle=False)
    gate_map = _load_gate_map(oof_gate_json)
    ref2_map = _load_ref_predictions(ref2_oof_json, "handle_prob", "scale_confidence")
    ref3_map = _load_ref_predictions(ref3_oof_json, "whip_prob", "audio_confidence")

    modes = ("pose_only", "global_gate", "mini_var", "dual_veto")
    sweep: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    matched_records: list[dict[str, Any]] = []
    for rec in records:
        name = str(rec["name"])
        if name not in oof_npz.files:
            continue
        matched_records.append(rec)

    for thr in thresholds:
        accum = {
            m: {"total_gt": 0, "total_pred": 0, "total_abs_err": 0, "neg_fp": 0, "vetoed_pos": 0, "vetoed_neg": 0, "offenders": []}
            for m in modes
        }
        for rec in matched_records:
            name = str(rec["name"])
            stem = _canonical_stem(name)
            x_raw = np.asarray(rec["feats"], dtype=np.float32)
            ts = rec["ts"]
            gt = int(rec.get("gt_jumps", 0))
            is_ijrc = int(rec.get("is_ijrc", 0)) == 1
            logits = np.asarray(oof_npz[name], dtype=np.float32)
            score = eh.aggregate_jump_scores(logits, is_ijrc=is_ijrc)

            peaks: list[int] = []
            for lo, hi in tv.studio_session_ranges(ts, features=x_raw):
                if hi - lo < 3:
                    continue
                if use_rust_ssot and not is_ijrc:
                    dc = x_raw[lo:hi, 16] if x_raw.ndim == 2 and x_raw.shape[1] > 16 else None
                    loc = eh.decode_offline_rust_ssot(
                        logits[lo:hi],
                        ts[lo:hi],
                        threshold=float(thr),
                        min_distal_conf=float(min_distal_conf),
                        distal_conf=dc,
                        rust_module=rust_module,
                    )
                    peaks.extend(lo + int(idx) for idx in loc)
                else:
                    acc_p, _ = eh.decode_session_peaks(
                        score[lo:hi],
                        x_raw,
                        ts,
                        lo,
                        hi,
                        is_ijrc=is_ijrc,
                        threshold=float(thr),
                        min_kinematic_lift=min_kinematic_lift,
                        min_hip_lift=min_hip_lift,
                        min_distal_conf=min_distal_conf,
                        min_wrist_activity=min_wrist_activity,
                        session_consensus=True,
                    )
                    peaks.extend(acc_p)
            base_pred = len(peaks)
            pose_prob = float(np.percentile(score, 95)) if score.size else 0.0

            g_prob = gate_map.get(name, gate_map.get(stem))
            r2 = ref2_map.get(name, ref2_map.get(stem))
            r3 = ref3_map.get(name, ref3_map.get(stem))
            h_prob, c_eyes = r2 if r2 is not None else (None, 0.0)
            w_prob, c_ears = r3 if r3 is not None else (None, 0.0)

            verdicts = {
                "pose_only": False,
                "global_gate": evaluate_mini_var_dual_veto(
                    pose_prob, global_gate_prob=g_prob, cfg=DualVetoConfig(mini_var_enabled=False, studio_global_gate_threshold=v_cfg.studio_global_gate_threshold)
                )["ropeless_veto"],
                "mini_var": evaluate_mini_var_dual_veto(
                    pose_prob, handle_prob=h_prob, eye_scale_confidence=c_eyes, whip_prob=w_prob, audio_confidence=c_ears, global_gate_prob=None, cfg=v_cfg
                )["ropeless_veto"],
                "dual_veto": evaluate_mini_var_dual_veto(
                    pose_prob, handle_prob=h_prob, eye_scale_confidence=c_eyes, whip_prob=w_prob, audio_confidence=c_ears, global_gate_prob=g_prob, cfg=v_cfg
                )["ropeless_veto"],
            }

            for m in modes:
                vetoed = verdicts[m]
                pred = 0 if vetoed else base_pred
                st = accum[m]
                st["total_gt"] += gt
                st["total_pred"] += pred
                st["total_abs_err"] += abs(pred - gt)
                if gt == 0 and pred > 0:
                    st["neg_fp"] += pred
                    st["offenders"].append((name, pred))
                if vetoed:
                    if gt > 0:
                        st["vetoed_pos"] += 1
                    else:
                        st["vetoed_neg"] += 1

        for m in modes:
            st = accum[m]
            strict, vol = cal.count_accuracies(st["total_gt"], st["total_pred"], st["total_abs_err"])
            top_off = sorted(st["offenders"], key=lambda x: x[1], reverse=True)[:5]
            sweep[m].append(
                {
                    "threshold": round(float(thr), 4),
                    "strict_acc": round(float(strict), 4),
                    "vol_acc": round(float(vol), 4),
                    "negative_fp": int(st["neg_fp"]),
                    "vetoed_pos": int(st["vetoed_pos"]),
                    "vetoed_neg": int(st["vetoed_neg"]),
                    "passes_oof_gate": bool(strict >= 0.80 and st["neg_fp"] <= 5 and thr <= 0.85),
                    "top_offenders": [{"name": n, "fp": int(fp)} for n, fp in top_off],
                }
            )

    # Pick recommended threshold from dual_veto sweep (prefer passing gate, else lowest FP with strict >= 0.80, else max strict)
    dv_rows = sweep["dual_veto"]
    eligible = [r for r in dv_rows if r["passes_oof_gate"]]
    if eligible:
        best_row = sorted(eligible, key=lambda r: (-r["strict_acc"], r["negative_fp"], r["threshold"]))[0]
    else:
        high_acc = [r for r in dv_rows if r["strict_acc"] >= 0.80]
        pool = high_acc if high_acc else dv_rows
        best_row = sorted(pool, key=lambda r: (r["negative_fp"], -r["strict_acc"], r["threshold"]))[0]

    return {
        "records_evaluated": len(matched_records),
        "gate_coverage": sum(1 for r in matched_records if (str(r["name"]) in gate_map or _canonical_stem(str(r["name"])) in gate_map)),
        "ref2_coverage": sum(1 for r in matched_records if (str(r["name"]) in ref2_map or _canonical_stem(str(r["name"])) in ref2_map)),
        "ref3_coverage": sum(1 for r in matched_records if (str(r["name"]) in ref3_map or _canonical_stem(str(r["name"])) in ref3_map)),
        "recommended_threshold": best_row["threshold"],
        "recommended_summary": best_row,
        "recommended_parameters": {
            "threshold": best_row["threshold"],
            "min_kinematic_lift": min_kinematic_lift,
            "min_hip_lift": min_hip_lift,
            "min_distal_conf": min_distal_conf,
            "min_wrist_activity": min_wrist_activity,
        },
        "sweep": sweep,
    }


def audit_holdout_dual_veto(
    dataset_dir: Path,
    studio_onnx: Path,
    features_bin: Path,
    threshold: float = 0.60,
    ref2_json: Path | None = None,
    ref3_json: Path | None = None,
    min_kinematic_lift: float = 0.0,
    min_hip_lift: float = 0.0,
    min_distal_conf: float = 0.30,
    min_wrist_activity: float = 0.0,
    cfg: DualVetoConfig | None = None,
    use_rust_ssot: bool = False,
    rust_module: Any = None,
) -> dict[str, Any]:
    """Run 2-output Studio ONNX (`logits` + `clip_gate_prob`) + optional Mini-VAR on Hold-Out 26."""
    import onnxruntime as ort

    import calibrate_ai08 as cal
    import eval_holdout as eh
    import train_v20 as tv

    v_cfg = cfg or DualVetoConfig()
    entries = eh.load_holdout_entries(dataset_dir)
    records = tv.load_features_v18(features_bin)
    rec_by_name = {str(r["name"]): r for r in records}
    ref2_map = _load_ref_predictions(ref2_json, "handle_prob", "scale_confidence")
    ref3_map = _load_ref_predictions(ref3_json, "whip_prob", "audio_confidence")

    sess = ort.InferenceSession(str(studio_onnx), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]

    rows: list[dict[str, Any]] = []
    totals = {
        m: {"gt": 0, "pred": 0, "abs_err": 0, "neg_fp": 0, "max_neg_fp": 0}
        for m in ("pose_only", "global_gate", "dual_veto")
    }

    for entry in entries:
        fname = entry["filename"]
        stem = _canonical_stem(fname)
        gt = int(entry["gt_jumps"])
        rec = rec_by_name[fname]
        x_raw = np.asarray(rec["feats"], dtype=np.float32)
        ts = rec["ts"]
        is_ijrc = int(rec.get("is_ijrc", 0)) == 1

        peaks: list[int] = []
        gate_wsum = 0.0
        gate_wtot = 0
        max_pose_score = 0.0
        for lo, hi in tv.studio_session_ranges(ts, features=x_raw):
            if hi - lo < 3:
                continue
            if use_rust_ssot:
                in_name = sess.get_inputs()[0].name
                logits, g_prob = eh.run_studio_onnx_chunked(sess, in_name, x_raw[lo:hi])
            else:
                logits, g_prob = run_studio_onnx_with_gate(sess, x_raw[lo:hi])
            if g_prob is not None:
                gate_wsum += g_prob * float(hi - lo)
                gate_wtot += int(hi - lo)
            score = eh.aggregate_jump_scores(logits, is_ijrc=is_ijrc)
            if score.size:
                max_pose_score = max(max_pose_score, float(np.percentile(score, 95)))
            if use_rust_ssot and not is_ijrc:
                dc = x_raw[lo:hi, 16] if x_raw.ndim == 2 and x_raw.shape[1] > 16 else None
                loc = eh.decode_offline_rust_ssot(
                    logits,
                    ts[lo:hi],
                    threshold=float(threshold),
                    min_distal_conf=float(min_distal_conf),
                    distal_conf=dc,
                    rust_module=rust_module,
                )
                peaks.extend(lo + int(idx) for idx in loc)
            else:
                acc_p, _ = eh.decode_session_peaks(
                    score,
                    x_raw,
                    ts,
                    lo,
                    hi,
                    is_ijrc=is_ijrc,
                    threshold=float(threshold),
                    min_kinematic_lift=min_kinematic_lift,
                    min_hip_lift=min_hip_lift,
                    min_distal_conf=min_distal_conf,
                    min_wrist_activity=min_wrist_activity,
                    session_consensus=True,
                )
                peaks.extend(acc_p)

        base_pred = len(peaks)
        clip_gate = aggregate_chunk_gate_prob(gate_wsum, gate_wtot)
        r2 = ref2_map.get(fname, ref2_map.get(stem))
        r3 = ref3_map.get(fname, ref3_map.get(stem))
        h_prob, c_eyes = r2 if r2 is not None else (None, 0.0)
        w_prob, c_ears = r3 if r3 is not None else (None, 0.0)

        gg_verdict = evaluate_mini_var_dual_veto(
            max_pose_score,
            global_gate_prob=clip_gate,
            cfg=DualVetoConfig(mini_var_enabled=False, studio_global_gate_threshold=v_cfg.studio_global_gate_threshold),
        )
        dv_verdict = evaluate_mini_var_dual_veto(
            max_pose_score,
            handle_prob=h_prob,
            eye_scale_confidence=c_eyes,
            whip_prob=w_prob,
            audio_confidence=c_ears,
            global_gate_prob=clip_gate,
            cfg=v_cfg,
        )

        preds = {
            "pose_only": base_pred,
            "global_gate": 0 if gg_verdict["ropeless_veto"] else base_pred,
            "dual_veto": 0 if dv_verdict["ropeless_veto"] else base_pred,
        }
        for m, pred in preds.items():
            t = totals[m]
            t["gt"] += gt
            t["pred"] += pred
            t["abs_err"] += abs(pred - gt)
            if gt == 0 and pred > 0:
                t["neg_fp"] += pred
                t["max_neg_fp"] = max(t["max_neg_fp"], pred)

        rows.append(
            {
                "filename": fname,
                "gt_jumps": gt,
                "pose_only_pred": preds["pose_only"],
                "global_gate_pred": preds["global_gate"],
                "dual_veto_pred": preds["dual_veto"],
                "clip_gate_prob": round(clip_gate, 5) if clip_gate is not None else None,
                "handle_prob": round(h_prob, 5) if h_prob is not None else None,
                "veto_reason": dv_verdict["reason"],
            }
        )

    summary = {}
    for m, t in totals.items():
        strict, vol = cal.count_accuracies(t["gt"], t["pred"], t["abs_err"])
        summary[m] = {
            "strict_acc": round(float(strict), 4),
            "vol_acc": round(float(vol), 4),
            "total_neg_fp": int(t["neg_fp"]),
            "max_neg_fp": int(t["max_neg_fp"]),
            "passes_holdout_gate": bool(strict >= 0.85 and t["neg_fp"] <= 3 and threshold <= 0.85),
        }

    return {
        "threshold": round(float(threshold), 4),
        "onnx_outputs": out_names,
        "summary": summary,
        "videos": rows,
    }


def extract_oof_clip_gate_from_checkpoints(
    ckpt_dir: Path,
    features_bin: Path,
    groups_csv: Path,
    config_json: Path,
    output_json: Path,
    n_folds: int = 5,
) -> dict[str, float]:
    """Retroactively compute OOF `clip_gate_prob` from saved fold checkpoints (CPU-only, 0% GPU)."""
    import torch

    import export_studio_ensemble as ese
    import train_v20 as tv

    raw_cfg = json.loads(config_json.read_text(encoding="utf-8"))
    records = tv.load_features_v18(features_bin)
    core_recs, _ = tv.filter_ijrc_records(records, exclude_ijrc=True)
    groups_map = tv.load_verified_groups_map(groups_csv)
    splits = tv.validate_training_sources(core_recs, groups_map, groups_csv.parent)

    gate_map: dict[str, float] = {}
    for fold_idx, (_, va_idx) in enumerate(splits[:n_folds]):
        ckpt_p = ckpt_dir / f"studio_fold{fold_idx}.pt"
        if not ckpt_p.is_file():
            ckpt_p = ckpt_dir / f"studio_fold_{fold_idx}.pt"
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Missing fold checkpoint in {ckpt_dir}: studio_fold{fold_idx}.pt")
        model = ese.load_studio_fold_model(ckpt_p, map_location="cpu", config_override=raw_cfg).eval()
        with torch.no_grad():
            for i in va_idx:
                vr = core_recs[i]
                name = str(vr["name"])
                if name.endswith("#mlkit"):
                    continue
                feats = np.nan_to_num(np.asarray(vr["feats"], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
                wsum = 0.0
                wtot = 0
                for lo, hi in tv.studio_session_ranges(vr["ts"], features=feats):
                    if hi - lo < 3:
                        continue
                    diag = model.forward_diagnostics(torch.from_numpy(feats[None, lo:hi, :]))
                    gp = diag.get("gate_prob")
                    if gp is not None:
                        val = float(gp.reshape(-1)[0].item())
                        if math.isfinite(val):
                            wsum += max(0.0, min(1.0, val)) * float(hi - lo)
                            wtot += int(hi - lo)
                agg = aggregate_chunk_gate_prob(wsum, wtot)
                if agg is not None:
                    gate_map[name] = round(agg, 6)

    _atomic_write_json(output_json, {"schema_version": "jumpvex_oof_clip_gate_v1", "clip_gate_prob": gate_map})
    return gate_map


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Android-Parity Dual-Veto Audit (OOF 170 + Hold-Out 26)")
    ap.add_argument("--extract-oof-gate-dir", type=Path, default=None, help="Directory with studio_fold_0..4.pt")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--groups", type=Path, default=None)
    ap.add_argument("--features-bin", type=Path, default=None)
    ap.add_argument("--oof-scores", type=Path, default=None)
    ap.add_argument("--oof-gate-json", type=Path, default=None)
    ap.add_argument("--ref2-oof", type=Path, default=None)
    ap.add_argument("--ref3-oof", type=Path, default=None)
    ap.add_argument("--holdout-onnx", type=Path, default=None)
    ap.add_argument("--holdout-bin", type=Path, default=None)
    ap.add_argument("--dataset-dir", type=Path, default=PIPE_DIR.parent / "dataset")
    ap.add_argument("--ref2-holdout", type=Path, default=None)
    ap.add_argument("--ref3-holdout", type=Path, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--min-kinematic-lift", type=float, default=0.0, help="Android-parity min ankle lift (0.0 matches model_meta.json)")
    ap.add_argument("--min-hip-lift", type=float, default=0.0, help="Android-parity min hip lift (0.0 matches model_meta.json)")
    ap.add_argument("--global-gate-threshold", type=float, default=0.50)
    ap.add_argument("--ropeless-veto-threshold", type=float, default=0.18)
    ap.add_argument("--strong-eyes-override-threshold", type=float, default=0.12)
    ap.add_argument("--strong-eyes-positive-shield", type=float, default=0.85)
    ap.add_argument("--sweep-veto", action="store_true", help="Run calibrated Dual-Veto grid on OOF-170 and/or Hold-Out 26")
    ap.add_argument("--rust-ssot", action="store_true", default=False,
                    help="Use chunked 900/60 ONNX + zero-heuristic Rust py_decode_offline_viterbi_dp SSoT")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)

    cfg = DualVetoConfig(
        mini_var_ropeless_veto_threshold=float(args.ropeless_veto_threshold),
        mini_var_strong_eyes_override_threshold=float(args.strong_eyes_override_threshold),
        studio_global_gate_threshold=float(args.global_gate_threshold),
        mini_var_strong_eyes_positive_shield=float(args.strong_eyes_positive_shield),
    )
    min_kin_lift = float(args.min_kinematic_lift)
    min_hip_lift = float(args.min_hip_lift)
    report: dict[str, Any] = {
        "schema_version": "jumpvex_dual_veto_audit_v1",
        "global_gate_threshold": cfg.studio_global_gate_threshold,
        "min_kinematic_lift": min_kin_lift,
        "min_hip_lift": min_hip_lift,
    }

    if args.extract_oof_gate_dir is not None:
        if not (args.features_bin and args.groups and args.config and args.oof_gate_json):
            raise SystemExit("--extract-oof-gate-dir requires --features-bin, --groups, --config, and --oof-gate-json")
        gate_map = extract_oof_clip_gate_from_checkpoints(
            args.extract_oof_gate_dir, args.features_bin, args.groups, args.config, args.oof_gate_json
        )
        report["extracted_oof_gate_count"] = len(gate_map)

    if (not args.sweep_veto) and args.oof_scores is not None and args.features_bin is not None:
        oof_res = audit_oof_dual_veto(
            features_bin=args.features_bin,
            oof_scores_npz=args.oof_scores,
            oof_gate_json=args.oof_gate_json,
            ref2_oof_json=args.ref2_oof,
            ref3_oof_json=args.ref3_oof,
            min_kinematic_lift=min_kin_lift,
            min_hip_lift=min_hip_lift,
            cfg=cfg,
            use_rust_ssot=bool(args.rust_ssot),
        )
        report["oof"] = oof_res
        report["recommended_threshold"] = oof_res["recommended_threshold"]
        report["recommended_parameters"] = oof_res["recommended_parameters"]

    if (not args.sweep_veto) and args.holdout_onnx is not None and args.holdout_bin is not None:
        ho_thr = float(args.threshold if args.threshold is not None else report.get("recommended_threshold", 0.60))
        report["holdout"] = audit_holdout_dual_veto(
            dataset_dir=args.dataset_dir,
            studio_onnx=args.holdout_onnx,
            features_bin=args.holdout_bin,
            threshold=ho_thr,
            ref2_json=args.ref2_holdout,
            ref3_json=args.ref3_holdout,
            min_kinematic_lift=min_kin_lift,
            min_hip_lift=min_hip_lift,
            cfg=cfg,
            use_rust_ssot=bool(args.rust_ssot),
        )

    if args.sweep_veto:
        grid = [
            ("shield_012", 0.12, 0.08, 0.85),
            ("shield_015", 0.15, 0.10, 0.85),
            ("baseline_018", 0.18, 0.12, 1.01),
            ("shield_018", 0.18, 0.12, 0.85),
            ("cal_035_025", 0.35, 0.25, 0.85),
            ("cal_045_035", 0.45, 0.35, 0.85),
            ("cal_055_045", 0.55, 0.45, 0.85),
            ("cal_060_050", 0.60, 0.50, 0.85),
        ]
        sweep_rows: list[dict[str, Any]] = []
        ho_thr = float(args.threshold if args.threshold is not None else 0.65)
        for label, rv, ov, sh in grid:
            g_cfg = DualVetoConfig(
                mini_var_ropeless_veto_threshold=rv,
                mini_var_strong_eyes_override_threshold=ov,
                studio_global_gate_threshold=float(args.global_gate_threshold),
                mini_var_strong_eyes_positive_shield=sh,
            )
            row: dict[str, Any] = {"profile": label, "rv": rv, "ov": ov, "shield": sh}
            if args.oof_scores is not None and args.features_bin is not None:
                ores = audit_oof_dual_veto(
                    features_bin=args.features_bin,
                    oof_scores_npz=args.oof_scores,
                    oof_gate_json=args.oof_gate_json,
                    ref2_oof_json=args.ref2_oof,
                    ref3_oof_json=args.ref3_oof,
                    thresholds=(0.55, 0.65),
                    min_kinematic_lift=min_kin_lift,
                    min_hip_lift=min_hip_lift,
                    cfg=g_cfg,
                )
                row["oof"] = {str(s["threshold"]): {"strict": s["strict_acc"], "fp": s["negative_fp"], "vPos": s["vetoed_pos"], "vNeg": s["vetoed_neg"]} for s in ores["sweep"]["dual_veto"]}
            if args.holdout_onnx is not None and args.holdout_bin is not None:
                hres = audit_holdout_dual_veto(
                    dataset_dir=args.dataset_dir,
                    studio_onnx=args.holdout_onnx,
                    features_bin=args.holdout_bin,
                    threshold=ho_thr,
                    ref2_json=args.ref2_holdout,
                    ref3_json=args.ref3_holdout,
                    min_kinematic_lift=min_kin_lift,
                    min_hip_lift=min_hip_lift,
                    cfg=g_cfg,
                )
                row["holdout"] = hres["summary"]["dual_veto"]
            sweep_rows.append(row)
            print(json.dumps(row), flush=True)
        report["veto_sweep"] = sweep_rows

    _atomic_write_json(args.output, report)
    if not args.sweep_veto:
        print(json.dumps({k: v for k, v in report.items() if k != "oof" or True}, indent=2)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

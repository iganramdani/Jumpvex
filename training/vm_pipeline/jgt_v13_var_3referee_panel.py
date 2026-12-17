#!/usr/bin/env python3
"""JGT-v13 3-Referee VAR Panel (Pose + Wrist-Crop Handle Eyes + Audio Whip Ears).

Pure-Python stdlib decision engine & OOF auditor:
  - Combines Referee 1 (Pose), Referee 2 v2 (Eyes + scale_confidence), and Referee 3 (Ears + audio_confidence)
  - Applies BGM/Mute Audio Confidence Gate (zero audio weight on silent/loud-BGM clips)
  - Applies Wide-Shot Protection (reduces Eyes weight when wrist handle is tiny in frame)
  - Applies Ropeless Veto Guard (blocks ropeless-jump false positives when close-up Eyes clearly see no handle)
  - Assigns every clip to a strict 3-bucket Clear Verdict: GOLD_POSITIVE, GOLD_HARD_NEGATIVE, or QUARANTINE
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
from typing import Any

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parents[1] / "configs" / "jgt_v13_var_panel_config.json"


def _clip01(val: float | None, default: float = 0.5) -> float:
    if val is None:
        return default
    try:
        f = float(val)
    except Exception:
        return default
    if not math.isfinite(f):
        return default
    return max(0.0, min(1.0, f))


def load_panel_config(path: pathlib.Path | None = None) -> dict[str, Any]:
    cfg_path = path or DEFAULT_CONFIG_PATH
    return json.loads(cfg_path.read_text(encoding="utf-8"))


@dataclasses.dataclass(frozen=True)
class VarDecision:
    var_prob: float
    verdict: str  # GOLD_POSITIVE | GOLD_HARD_NEGATIVE | QUARANTINE
    reason: str
    ropeless_veto: bool
    active_referees: int
    eff_weights: dict[str, float]


def evaluate_clip(
    pose_prob: float | None = None,
    handle_prob: float | None = None,
    scale_confidence: float = 1.0,
    whip_prob: float | None = None,
    audio_confidence: float = 0.0,
    config: dict[str, Any] | None = None,
) -> VarDecision:
    """Evaluate a single clip through the confidence-gated 3-Referee VAR Panel."""
    cfg = config or load_panel_config()
    refs = cfg["referees"]
    veto_cfg = cfg["ropeless_veto_guard"]
    thr_cfg = cfg["verdict_thresholds"]

    has_pose = pose_prob is not None and math.isfinite(float(pose_prob))
    has_eyes = handle_prob is not None and math.isfinite(float(handle_prob))
    has_ears = whip_prob is not None and math.isfinite(float(whip_prob))

    p_pose = _clip01(pose_prob) if has_pose else 0.5
    p_eyes = _clip01(handle_prob) if has_eyes else 0.5
    c_eyes = _clip01(scale_confidence, default=0.5)
    p_ears = _clip01(whip_prob) if has_ears else 0.5
    c_ears = _clip01(audio_confidence, default=0.0)

    if has_pose:
        w_pose = float(refs["ref1_pose"]["base_weight"])
        w_eyes = float(refs["ref2_eyes"]["base_weight"]) * max(float(refs["ref2_eyes"]["min_confidence_floor"]), c_eyes) if has_eyes else 0.0
        w_ears = float(refs["ref3_ears"]["base_weight"]) * c_ears if has_ears else 0.0
    else:
        # 2-Referee mode (Eyes + Ears, verified optimal 80/20 gated blend)
        w_pose = 0.0
        two_w = cfg["two_referee_eyes_ears_weights"]
        w_eyes = float(two_w["w_eyes"]) * max(float(refs["ref2_eyes"]["min_confidence_floor"]), c_eyes) if has_eyes else 0.0
        w_ears = float(two_w["w_ears"]) * c_ears if has_ears else 0.0

    total_w = w_pose + w_eyes + w_ears
    active_refs = int(has_pose) + int(has_eyes) + int(has_ears and c_ears > 0.0)
    if total_w <= 1e-9:
        return VarDecision(
            var_prob=0.5,
            verdict="QUARANTINE",
            reason="no_valid_referee_signal",
            ropeless_veto=False,
            active_referees=0,
            eff_weights={"pose": 0.0, "eyes": 0.0, "ears": 0.0},
        )

    raw_prob = (w_pose * p_pose + w_eyes * p_eyes + w_ears * p_ears) / total_w
    eff_weights = {
        "pose": round(w_pose / total_w, 4),
        "eyes": round(w_eyes / total_w, 4),
        "ears": round(w_ears / total_w, 4),
    }

    # Ropeless Veto Guard: close-up Eyes clearly see empty hands AND Ears do not hear clear whip
    ropeless_veto = False
    if bool(veto_cfg.get("enabled", True)) and has_eyes:
        eyes_clear_no_handle = (
            c_eyes >= float(veto_cfg["eyes_scale_confidence_min"])
            and p_eyes <= float(veto_cfg["eyes_handle_prob_max"])
        )
        ears_strongly_confirm_rope = (
            has_ears
            and c_ears >= float(veto_cfg["ears_override_confidence_min"])
            and p_ears >= float(veto_cfg["ears_override_whip_prob_min"])
        )
        if eyes_clear_no_handle and not ears_strongly_confirm_rope:
            ropeless_veto = True

    final_prob = min(raw_prob, float(veto_cfg["veto_cap_prob"])) if ropeless_veto else raw_prob
    gold_pos_min = float(thr_cfg["gold_positive_min"])
    gold_neg_max = float(thr_cfg["gold_hard_negative_max"])

    if ropeless_veto:
        verdict = "GOLD_HARD_NEGATIVE"
        reason = "ropeless_veto_close_eyes_no_handle"
    elif final_prob >= gold_pos_min:
        verdict = "GOLD_POSITIVE"
        reason = "high_confidence_consensus_positive"
    elif final_prob <= gold_neg_max:
        verdict = "GOLD_HARD_NEGATIVE"
        reason = "high_confidence_consensus_negative"
    else:
        verdict = "QUARANTINE"
        reason = "ambiguous_or_referee_disagreement"

    return VarDecision(
        var_prob=round(float(final_prob), 6),
        verdict=verdict,
        reason=reason,
        ropeless_veto=ropeless_veto,
        active_referees=active_refs,
        eff_weights=eff_weights,
    )


def _roc_auc_pure(y_true: list[int], y_score: list[float]) -> float:
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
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
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def audit_oof_directory(
    ref2_dir: pathlib.Path,
    ref3_oof_path: pathlib.Path | None = None,
    ref1_oof_path: pathlib.Path | None = None,
    config_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    cfg = load_panel_config(config_path)
    ref2_rows: list[dict[str, Any]] = []
    for f in range(5):
        fp = ref2_dir / f"fold_{f}_oof.json"
        if fp.is_file():
            ref2_rows.extend(json.loads(fp.read_text(encoding="utf-8"))["val_predictions"])
    assert ref2_rows, f"No fold_{{0..4}}_oof.json found in {ref2_dir}"

    ref3_by_stem: dict[str, dict[str, Any]] = {}
    r3_file = ref3_oof_path or (ref2_dir / "ref3_audio_oof.json")
    if r3_file.is_file():
        for r in json.loads(r3_file.read_text(encoding="utf-8")):
            ref3_by_stem[r["stem"]] = r

    ref1_by_stem: dict[str, float] = {}
    if ref1_oof_path and ref1_oof_path.is_file():
        raw1 = json.loads(ref1_oof_path.read_text(encoding="utf-8"))
        rows1 = raw1 if isinstance(raw1, list) else raw1.get("predictions", [])
        for r in rows1:
            if "stem" in r and ("pose_prob" in r or "prob" in r):
                ref1_by_stem[r["stem"]] = float(r.get("pose_prob", r.get("prob")))

    y_all, p_var, p_eyes = [], [], []
    buckets = {"GOLD_POSITIVE": {"total": 0, "correct": 0}, "GOLD_HARD_NEGATIVE": {"total": 0, "correct": 0}, "QUARANTINE": {"total": 0, "pos": 0, "neg": 0}}
    veto_hits = 0
    veto_correct = 0

    for r2 in ref2_rows:
        stem = r2["stem"]
        lbl = int(r2["label"])
        r3 = ref3_by_stem.get(stem)
        dec = evaluate_clip(
            pose_prob=ref1_by_stem.get(stem),
            handle_prob=float(r2["handle_prob"]),
            scale_confidence=float(r2.get("scale_confidence", 1.0)),
            whip_prob=float(r3["whip_prob"]) if r3 else None,
            audio_confidence=float(r3.get("audio_confidence", 0.0)) if r3 else 0.0,
            config=cfg,
        )
        y_all.append(lbl)
        p_var.append(dec.var_prob)
        p_eyes.append(float(r2["handle_prob"]))
        if dec.ropeless_veto:
            veto_hits += 1
            if lbl == 0:
                veto_correct += 1
        if dec.verdict == "GOLD_POSITIVE":
            buckets["GOLD_POSITIVE"]["total"] += 1
            if lbl == 1:
                buckets["GOLD_POSITIVE"]["correct"] += 1
        elif dec.verdict == "GOLD_HARD_NEGATIVE":
            buckets["GOLD_HARD_NEGATIVE"]["total"] += 1
            if lbl == 0:
                buckets["GOLD_HARD_NEGATIVE"]["correct"] += 1
        else:
            buckets["QUARANTINE"]["total"] += 1
            buckets["QUARANTINE"]["pos" if lbl == 1 else "neg"] += 1

    gp = buckets["GOLD_POSITIVE"]
    gn = buckets["GOLD_HARD_NEGATIVE"]
    return {
        "n_videos": len(y_all),
        "n_with_audio": sum(1 for r in ref2_rows if r["stem"] in ref3_by_stem),
        "n_with_pose": sum(1 for r in ref2_rows if r["stem"] in ref1_by_stem),
        "eyes_only_auroc": round(_roc_auc_pure(y_all, p_eyes), 6),
        "var_panel_auroc": round(_roc_auc_pure(y_all, p_var), 6),
        "gold_positive_purity": round(gp["correct"] / max(1, gp["total"]), 4),
        "gold_hard_negative_purity": round(gn["correct"] / max(1, gn["total"]), 4),
        "ropeless_veto_hits": veto_hits,
        "ropeless_veto_precision": round(veto_correct / max(1, veto_hits), 4),
        "buckets": buckets,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref2-dir", type=pathlib.Path, default=pathlib.Path("training/experiments/logs/ref23_kaggle_cpu"))
    ap.add_argument("--ref3-oof", type=pathlib.Path, default=None)
    ap.add_argument("--ref1-oof", type=pathlib.Path, default=None)
    ap.add_argument("--config", type=pathlib.Path, default=None)
    args = ap.parse_args()
    summary = audit_oof_directory(args.ref2_dir, args.ref3_oof, args.ref1_oof, args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

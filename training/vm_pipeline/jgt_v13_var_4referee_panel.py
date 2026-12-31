#!/usr/bin/env python3
"""JGT-v13 Full 4-Referee Cloud VAR Panel (Pose + Eyes + Ears + Full-Frame DINOv2/RAFT).

Pure-Python stdlib decision engine and zero-leakage OOF auditor (runs in < 2s on Termux CPU, 0% GPU):
  - Combines Referee 1 (Pose), Referee 2 v2 (Wrist-Crop Eyes + scale_confidence),
    Referee 3 (Audio Ears + audio_confidence), and Referee 4 (Full-Frame DINOv2 + RAFT)
  - Preserves BGM/Mute Audio Confidence Gate and Wide-Shot Protection
  - Upgrades Ropeless Veto Guard with Dual-Vision consensus (Close-Up Eyes + Wide DINOv2/RAFT)
  - Benchmarks 4-Referee VAR directly against 3-Referee VAR baseline with Per-Item Flip Audit
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
from typing import Any

from jgt_v13_var_3referee_panel import (
    _clip01,
    _roc_auc_pure,
    evaluate_clip as evaluate_clip_3ref,
    load_panel_config as load_3ref_config,
)

DEFAULT_4REF_CONFIG_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "configs" / "jgt_v13_var_4referee_config.json"
)


def load_4ref_config(path: pathlib.Path | None = None) -> dict[str, Any]:
    cfg_path = path or DEFAULT_4REF_CONFIG_PATH
    return json.loads(cfg_path.read_text(encoding="utf-8"))


@dataclasses.dataclass(frozen=True)
class Var4Decision:
    var_prob: float
    verdict: str  # GOLD_POSITIVE | GOLD_HARD_NEGATIVE | QUARANTINE
    reason: str
    ropeless_veto: bool
    active_referees: int
    eff_weights: dict[str, float]


def evaluate_clip_4ref(
    pose_prob: float | None = None,
    handle_prob: float | None = None,
    scale_confidence: float = 1.0,
    whip_prob: float | None = None,
    audio_confidence: float = 0.0,
    dinoraft_prob: float | None = None,
    config: dict[str, Any] | None = None,
    handle_topk_prob: float | None = None,
    require_mandatory_referees: bool = False,
) -> Var4Decision:
    """Evaluate a single clip through the confidence-gated 4-Referee VAR Panel."""
    cfg = config or load_4ref_config()
    refs = cfg["referees"]
    veto_cfg = cfg["ropeless_veto_guard"]
    thr_cfg = cfg["verdict_thresholds"]

    has_pose = pose_prob is not None and math.isfinite(float(pose_prob))
    has_eyes = handle_prob is not None and math.isfinite(float(handle_prob))
    has_ears = whip_prob is not None and math.isfinite(float(whip_prob))
    has_dr = dinoraft_prob is not None and math.isfinite(float(dinoraft_prob))

    p_pose = _clip01(pose_prob) if has_pose else 0.5
    use_topk_eyes = bool(refs["ref2_eyes"].get("use_topk_prob", False))
    has_eyes_topk = handle_topk_prob is not None and math.isfinite(float(handle_topk_prob))
    p_eyes = (
        _clip01(handle_topk_prob)
        if (use_topk_eyes and has_eyes_topk)
        else (_clip01(handle_prob) if has_eyes else 0.5)
    )
    c_eyes = _clip01(scale_confidence, default=0.5)
    tc_cfg = cfg.get("ref2_temporal_consistency", {})
    if (
        bool(tc_cfg.get("enabled", True))
        and has_eyes
        and handle_topk_prob is not None
        and math.isfinite(float(handle_topk_prob))
    ):
        p_eyes_topk = _clip01(handle_topk_prob)
        tc_gap = abs(p_eyes - p_eyes_topk)
        tc_floor = float(tc_cfg.get("min_scale_floor", 0.35))
        tc_slope = float(tc_cfg.get("gap_penalty_slope", 2.0))
        c_eyes = _clip01(c_eyes * max(tc_floor, 1.0 - tc_slope * tc_gap), default=c_eyes)
    p_ears = _clip01(whip_prob) if has_ears else 0.5
    c_ears = _clip01(audio_confidence, default=0.0)
    p_dr = _clip01(dinoraft_prob) if has_dr else 0.5

    w_pose = float(refs["ref1_pose"]["base_weight"]) if has_pose else 0.0
    w_eyes = (
        float(refs["ref2_eyes"]["base_weight"]) * max(float(refs["ref2_eyes"]["min_confidence_floor"]), c_eyes)
        if has_eyes
        else 0.0
    )
    w_ears = float(refs["ref3_ears"]["base_weight"]) * c_ears if has_ears else 0.0
    w_dr = float(refs["ref4_dinoraft"]["base_weight"]) if has_dr else 0.0

    total_w = w_pose + w_eyes + w_ears + w_dr
    active_refs = int(w_pose > 0.0) + int(w_eyes > 0.0) + int(w_ears > 0.0) + int(w_dr > 0.0)
    if total_w <= 1e-9:
        return Var4Decision(
            var_prob=0.5,
            verdict="QUARANTINE",
            reason="no_valid_referee_signal",
            ropeless_veto=False,
            active_referees=0,
            eff_weights={"pose": 0.0, "eyes": 0.0, "ears": 0.0, "dinoraft": 0.0},
        )

    if require_mandatory_referees:
        missing_refs = []
        if not has_pose:
            missing_refs.append("ref1_pose")
        if not has_eyes:
            missing_refs.append("ref2_handle")
        if not has_dr:
            missing_refs.append("ref4_dinoraft")
        if missing_refs:
            return Var4Decision(
                var_prob=0.5,
                verdict="QUARANTINE",
                reason=f"missing_mandatory_referee:{','.join(missing_refs)}",
                ropeless_veto=False,
                active_referees=active_refs,
                eff_weights={
                    "pose": round(w_pose / total_w, 4),
                    "eyes": round(w_eyes / total_w, 4),
                    "ears": round(w_ears / total_w, 4),
                    "dinoraft": round(w_dr / total_w, 4),
                },
            )

    raw_prob = (w_pose * p_pose + w_eyes * p_eyes + w_ears * p_ears + w_dr * p_dr) / total_w
    eff_weights = {
        "pose": round(w_pose / total_w, 4),
        "eyes": round(w_eyes / total_w, 4),
        "ears": round(w_ears / total_w, 4),
        "dinoraft": round(w_dr / total_w, 4),
    }

    ropeless_veto = False
    veto_reason = ""
    if bool(veto_cfg.get("enabled", True)):
        ears_override = (
            has_ears
            and c_ears >= float(veto_cfg["ears_override_confidence_min"])
            and p_ears >= float(veto_cfg["ears_override_whip_prob_min"])
        )
        dr_override = has_dr and p_dr >= float(veto_cfg.get("dinoraft_override_prob_min", 0.85))

        close_eyes_no_handle = (
            has_eyes
            and c_eyes >= float(veto_cfg["eyes_scale_confidence_min"])
            and p_eyes <= float(veto_cfg["eyes_handle_prob_max"])
        )
        dual_vision_no_rope = (
            has_eyes
            and has_dr
            and p_eyes <= float(veto_cfg.get("dual_vision_eyes_max", 0.25))
            and p_dr <= float(veto_cfg.get("dual_vision_dinoraft_max", 0.15))
        )

        if dual_vision_no_rope and not ears_override:
            ropeless_veto = True
            veto_reason = "ropeless_veto_dual_vision_no_rope"
        elif close_eyes_no_handle and not ears_override and not dr_override:
            ropeless_veto = True
            veto_reason = "ropeless_veto_close_eyes_no_handle"

    final_prob = min(raw_prob, float(veto_cfg["veto_cap_prob"])) if ropeless_veto else raw_prob
    gold_pos_min = float(thr_cfg["gold_positive_min"])
    gold_pos_pose_min = float(thr_cfg.get("gold_positive_pose_min", 0.0))
    gold_neg_max = float(thr_cfg["gold_hard_negative_max"])

    if ropeless_veto:
        verdict = "GOLD_HARD_NEGATIVE"
        reason = veto_reason
    elif final_prob >= gold_pos_min:
        if has_pose and p_pose < gold_pos_pose_min:
            verdict = "QUARANTINE"
            reason = "positive_blocked_by_pose_temporal_floor"
        else:
            verdict = "GOLD_POSITIVE"
            reason = (
                "high_confidence_3ref_topk_consensus_positive"
                if (use_topk_eyes and w_ears <= 0.0)
                else "high_confidence_4ref_consensus_positive"
            )
    elif final_prob <= gold_neg_max:
        verdict = "GOLD_HARD_NEGATIVE"
        reason = (
            "high_confidence_3ref_topk_consensus_negative"
            if (use_topk_eyes and w_ears <= 0.0)
            else "high_confidence_4ref_consensus_negative"
        )
    else:
        sm_cfg = cfg.get("supermajority_positive_rescue", {})
        strong_pos_votes = (
            int(has_pose and p_pose >= float(sm_cfg.get("pose_min", 0.85)))
            + int(has_eyes and p_eyes >= float(sm_cfg.get("eyes_min", 0.85)))
            + int(has_ears and c_ears > 0.0 and p_ears >= float(sm_cfg.get("ears_min", 0.75)))
            + int(has_dr and p_dr >= float(sm_cfg.get("dinoraft_min", 0.85)))
        )
        eyes_veto_floor = float(sm_cfg.get("eyes_veto_floor", 0.15))
        dr_veto_floor = float(sm_cfg.get("dinoraft_veto_floor", 0.05))
        vision_blocks_rescue = (has_eyes and p_eyes < eyes_veto_floor) or (has_dr and p_dr < dr_veto_floor)
        if (
            bool(sm_cfg.get("enabled", True))
            and strong_pos_votes >= int(sm_cfg.get("min_strong_votes", 3))
            and not vision_blocks_rescue
        ):
            final_prob = max(final_prob, float(sm_cfg.get("rescue_prob_floor", 0.76)))
            verdict = "GOLD_POSITIVE"
            reason = "supermajority_3of4_positive_consensus"
        else:
            verdict = "QUARANTINE"
            reason = (
                "supermajority_blocked_by_vision_floor"
                if (bool(sm_cfg.get("enabled", True)) and strong_pos_votes >= int(sm_cfg.get("min_strong_votes", 3)) and vision_blocks_rescue)
                else "ambiguous_or_referee_disagreement"
            )

    return Var4Decision(
        var_prob=round(float(final_prob), 6),
        verdict=verdict,
        reason=reason,
        ropeless_veto=ropeless_veto,
        active_referees=active_refs,
        eff_weights=eff_weights,
    )


def _load_ref1_map(ref1_oof_path: pathlib.Path | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not ref1_oof_path or not ref1_oof_path.is_file():
        return out
    raw = json.loads(ref1_oof_path.read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("predictions", raw.get("val_predictions", []))
    for r in rows:
        if isinstance(r, dict) and "stem" in r:
            for key in ("pose_prob", "prob", "p_pos", "pred_prob"):
                if key in r and r[key] is not None:
                    out[str(r["stem"])] = float(r[key])
                    break
    return out


def _load_ref2_map(ref2_dir: pathlib.Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if ref2_dir.is_file():
        raw = json.loads(ref2_dir.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("predictions", raw.get("val_predictions", []))
        for r in rows:
            if isinstance(r, dict) and "stem" in r:
                out[str(r["stem"])] = r
        return out
    if not ref2_dir.is_dir():
        return out
    unified = ref2_dir / "jgt_v13_referee2_v2_oof.json"
    if unified.is_file():
        raw = json.loads(unified.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("predictions", raw.get("val_predictions", []))
        for r in rows:
            if isinstance(r, dict) and "stem" in r:
                out[str(r["stem"])] = r
        if out:
            return out
    for f in range(5):
        fp = ref2_dir / f"fold_{f}_oof.json"
        if fp.is_file():
            for r in json.loads(fp.read_text(encoding="utf-8")).get("val_predictions", []):
                out[str(r["stem"])] = r
    return out


def _load_ref3_map(ref3_oof_path: pathlib.Path | None, ref2_dir: pathlib.Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if ref3_oof_path and ref3_oof_path.is_file():
        r3_file = ref3_oof_path
    elif (ref2_dir / "jgt_v13_referee3_oof.json").is_file():
        r3_file = ref2_dir / "jgt_v13_referee3_oof.json"
    else:
        r3_file = ref2_dir / "ref3_audio_oof.json"
    if r3_file.is_file():
        raw = json.loads(r3_file.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("predictions", [])
        for r in rows:
            if isinstance(r, dict) and "stem" in r:
                out[str(r["stem"])] = r
    return out


def _load_ref4_map(ref4_oof_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not ref4_oof_path.is_file():
        return out
    raw = json.loads(ref4_oof_path.read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("predictions", [])
    for r in rows:
        if isinstance(r, dict) and "stem" in r:
            out[str(r["stem"])] = r
    return out


def _is_correct_bucket(verdict: str, label: int) -> bool | None:
    if verdict == "GOLD_POSITIVE":
        return label == 1
    if verdict == "GOLD_HARD_NEGATIVE":
        return label == 0
    return None


def _tally_summary(rows: list[dict[str, Any]], prob_key: str, verdict_key: str, veto_key: str) -> dict[str, Any]:
    y_all = [int(r["label"]) for r in rows]
    p_all = [float(r[prob_key]) for r in rows]
    buckets = {
        "GOLD_POSITIVE": {"total": 0, "correct": 0},
        "GOLD_HARD_NEGATIVE": {"total": 0, "correct": 0},
        "QUARANTINE": {"total": 0, "pos": 0, "neg": 0},
    }
    veto_hits = 0
    veto_correct = 0
    for r in rows:
        lbl = int(r["label"])
        v = str(r[verdict_key])
        if bool(r[veto_key]):
            veto_hits += 1
            if lbl == 0:
                veto_correct += 1
        if v == "GOLD_POSITIVE":
            buckets["GOLD_POSITIVE"]["total"] += 1
            if lbl == 1:
                buckets["GOLD_POSITIVE"]["correct"] += 1
        elif v == "GOLD_HARD_NEGATIVE":
            buckets["GOLD_HARD_NEGATIVE"]["total"] += 1
            if lbl == 0:
                buckets["GOLD_HARD_NEGATIVE"]["correct"] += 1
        else:
            buckets["QUARANTINE"]["total"] += 1
            buckets["QUARANTINE"]["pos" if lbl == 1 else "neg"] += 1

    gp = buckets["GOLD_POSITIVE"]
    gn = buckets["GOLD_HARD_NEGATIVE"]
    return {
        "n_videos": len(rows),
        "auroc": round(_roc_auc_pure(y_all, p_all), 6),
        "gold_positive_purity": round(gp["correct"] / max(1, gp["total"]), 4),
        "gold_hard_negative_purity": round(gn["correct"] / max(1, gn["total"]), 4),
        "ropeless_veto_hits": veto_hits,
        "ropeless_veto_precision": round(veto_correct / max(1, veto_hits), 4),
        "buckets": buckets,
    }


def audit_4ref_oof(
    ref4_oof_path: pathlib.Path,
    ref2_dir: pathlib.Path,
    ref3_oof_path: pathlib.Path | None = None,
    ref1_oof_path: pathlib.Path | None = None,
    config_4ref_path: pathlib.Path | None = None,
    config_3ref_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    cfg4 = load_4ref_config(config_4ref_path)
    cfg3 = load_3ref_config(config_3ref_path)

    r1_map = _load_ref1_map(ref1_oof_path)
    r2_map = _load_ref2_map(ref2_dir)
    r3_map = _load_ref3_map(ref3_oof_path, ref2_dir)
    r4_map = _load_ref4_map(ref4_oof_path)
    assert r4_map, f"No Referee 4 predictions found in {ref4_oof_path}"

    all_stems = sorted(set(r4_map.keys()) | set(r2_map.keys()))
    evaluated: list[dict[str, Any]] = []
    positive_flips: list[dict[str, Any]] = []
    negative_flips: list[dict[str, Any]] = []

    for stem in all_stems:
        r4 = r4_map.get(stem)
        r2 = r2_map.get(stem)
        r3 = r3_map.get(stem)
        p1 = r1_map.get(stem)

        lbl = int(r4["label"]) if r4 is not None else int(r2["label"])
        p2 = float(r2["handle_prob"]) if r2 is not None else None
        p2_topk = float(r2["topk_prob"]) if r2 is not None and r2.get("topk_prob") is not None else None
        c2 = float(r2.get("scale_confidence", 1.0)) if r2 is not None else 0.0
        p3 = float(r3["whip_prob"]) if r3 is not None else None
        c3 = float(r3.get("audio_confidence", 0.0)) if r3 is not None else 0.0
        p4 = float(r4["dinoraft_prob"]) if r4 is not None else None

        d3 = evaluate_clip_3ref(
            pose_prob=p1,
            handle_prob=p2,
            scale_confidence=c2,
            whip_prob=p3,
            audio_confidence=c3,
            config=cfg3,
        )
        d4 = evaluate_clip_4ref(
            pose_prob=p1,
            handle_prob=p2,
            scale_confidence=c2,
            whip_prob=p3,
            audio_confidence=c3,
            dinoraft_prob=p4,
            config=cfg4,
            handle_topk_prob=p2_topk,
        )

        row = {
            "stem": stem,
            "label": lbl,
            "has_ref1": p1 is not None,
            "has_ref2": p2 is not None,
            "has_ref3": p3 is not None and c3 > 0.0,
            "has_ref4": p4 is not None,
            "ref1_prob": p1,
            "ref2_prob": p2,
            "ref3_prob": p3,
            "ref4_prob": p4,
            "var3_prob": d3.var_prob,
            "var3_verdict": d3.verdict,
            "var3_veto": d3.ropeless_veto,
            "var4_prob": d4.var_prob,
            "var4_verdict": d4.verdict,
            "var4_veto": d4.ropeless_veto,
            "var4_reason": d4.reason,
        }
        evaluated.append(row)

        c3_ok = _is_correct_bucket(d3.verdict, lbl)
        c4_ok = _is_correct_bucket(d4.verdict, lbl)
        if c3_ok is not True and c4_ok is True:
            positive_flips.append({"stem": stem, "label": lbl, "from": d3.verdict, "to": d4.verdict, "var3": d3.var_prob, "var4": d4.var_prob})
        elif (c3_ok is True and c4_ok is not True) or (c3_ok is None and c4_ok is False):
            negative_flips.append({"stem": stem, "label": lbl, "from": d3.verdict, "to": d4.verdict, "var3": d3.var_prob, "var4": d4.var_prob})

    full_3 = _tally_summary(evaluated, "var3_prob", "var3_verdict", "var3_veto")
    full_4 = _tally_summary(evaluated, "var4_prob", "var4_verdict", "var4_veto")

    r4_only_rows = [r for r in evaluated if r["has_ref4"]]
    r2_only_rows = [r for r in evaluated if r["has_ref2"]]
    overlap_rows = [r for r in evaluated if r["has_ref2"] and r["has_ref4"]]

    key_stems = [
        "VID_20261128_112922_562",
        "VID_20261123_041057_815",
        "VID_20261123_041108_722",
        "CA4qlPSnJ-e_0jump",
        "VID_20261213_071856_406",
        "VID_20261128_045635_193",
        "batch_process_2",
        "VID_20261128_081347_668",
        "VID_20261128_112031_395",
    ]
    by_stem = {r["stem"]: r for r in evaluated}
    diagnostics = {s: by_stem[s] for s in key_stems if s in by_stem}

    return {
        "panel_version": cfg4["version"],
        "coverage": {
            "total_videos": len(evaluated),
            "with_ref1_pose": sum(1 for r in evaluated if r["has_ref1"]),
            "with_ref2_eyes": len(r2_only_rows),
            "with_ref3_ears_audible": sum(1 for r in evaluated if r["has_ref3"]),
            "with_ref4_dinoraft": len(r4_only_rows),
            "overlap_eyes_and_dinoraft": len(overlap_rows),
        },
        "individual_auroc": {
            "ref2_eyes": round(_roc_auc_pure([r["label"] for r in r2_only_rows], [float(r["ref2_prob"]) for r in r2_only_rows]), 6) if r2_only_rows else None,
            "ref4_dinoraft": round(_roc_auc_pure([r["label"] for r in r4_only_rows], [float(r["ref4_prob"]) for r in r4_only_rows]), 6) if r4_only_rows else None,
        },
        "full_pool_comparison": {
            "var_3ref_baseline": full_3,
            "var_4ref_upgraded": full_4,
            "delta_auroc": round(full_4["auroc"] - full_3["auroc"], 6),
        },
        "flip_audit": {
            "positive_flips_count": len(positive_flips),
            "negative_flips_count": len(negative_flips),
            "negative_flip_rate": round(len(negative_flips) / max(1, len(evaluated)), 4),
            "positive_flips": positive_flips[:20],
            "negative_flips": negative_flips[:20],
        },
        "key_diagnostics": diagnostics,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ref4-oof",
        type=pathlib.Path,
        default=pathlib.Path("training/experiments/logs/jgt_v13_var_oof/jgt_v13_referee4_oof.json"),
    )
    ap.add_argument(
        "--ref2-dir",
        type=pathlib.Path,
        default=pathlib.Path("training/experiments/logs/jgt_v13_var_oof"),
    )
    ap.add_argument("--ref3-oof", type=pathlib.Path, default=None)
    ap.add_argument("--ref1-oof", type=pathlib.Path, default=pathlib.Path("training/experiments/logs/jgt_v13_var_oof/jgt_v13_referee1_oof.json"))
    ap.add_argument("--config", type=pathlib.Path, default=None)
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("training/experiments/logs/jgt_v13_var_oof/jgt_v13_var_4referee_audit.json"),
    )
    args = ap.parse_args()

    summary = audit_4ref_oof(
        ref4_oof_path=args.ref4_oof,
        ref2_dir=args.ref2_dir,
        ref3_oof_path=args.ref3_oof,
        ref1_oof_path=args.ref1_oof,
        config_4ref_path=args.config,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

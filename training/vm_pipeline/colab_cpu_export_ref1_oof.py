#!/usr/bin/env python3
"""Export JGT-v13 Referee 1 (Pose Physics) per-video OOF predictions to JSON on Colab CPU (0% GPU, ~5s).

Reads `jgt_v13_feats_cache.pt` (pool_records) and `jgt_v13_fold{0..4}.pt` (saved `best_vp` OOF counts)
from Google Drive (`MyDrive/Jumpvex/JGT_v13_Out/`) and writes `jgt_v13_referee1_oof.json` (~12 KB).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import torch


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


def main() -> int:
    import os
    out_dir = next(
        (pathlib.Path(r) for r, _, _ in os.walk("/content/drive/MyDrive", followlinks=True) if pathlib.Path(r).name == "JGT_v13_Out"),
        pathlib.Path("/content/drive/MyDrive/Jumpvex/jgt/JGT_v13_Out"),
    )
    assert out_dir.is_dir(), f"Drive folder not found: {out_dir}. Run: colab drivemount -s jvx_cpu"

    cache = torch.load(out_dir / "jgt_v13_feats_cache.pt", map_location="cpu", weights_only=False)
    pool_records: list[dict[str, Any]] = cache["pool_records"]
    tau = 2.0

    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    for f in range(5):
        ckpt = torch.load(out_dir / f"jgt_v13_fold{f}.pt", map_location="cpu", weights_only=False)
        best_vp: dict[Any, Any] = ckpt["best_vp"]
        for vi_raw, pred_raw in best_vp.items():
            vi = int(vi_raw)
            if vi in seen or vi < 0 or vi >= len(pool_records):
                continue
            seen.add(vi)
            rec = pool_records[vi]
            stem = str(rec.get("stem") or pathlib.Path(str(rec.get("filename", ""))).stem)
            gt = float(rec.get("gt", 0.0))
            lbl = 1 if gt > 0.0 else 0
            pred_c = max(0.0, float(pred_raw))
            pose_prob = 1.0 - math.exp(-pred_c / tau)
            rows.append(
                {
                    "stem": stem,
                    "label": lbl,
                    "gt_count": gt,
                    "pred_count": round(pred_c, 4),
                    "pose_prob": round(pose_prob, 6),
                    "fold": f,
                }
            )

    rows.sort(key=lambda r: r["stem"])
    y_true = [int(r["label"]) for r in rows]
    y_prob = [float(r["pose_prob"]) for r in rows]
    auroc = _roc_auc_pure(y_true, y_prob)

    out_path = out_dir / "jgt_v13_referee1_oof.json"
    payload = {
        "model": "jgt_v13_referee1_pose",
        "tau": tau,
        "n_videos": len(rows),
        "n_pos": sum(y_true),
        "n_neg": len(y_true) - sum(y_true),
        "oof_auroc": round(auroc, 6),
        "predictions": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[OK] Exported {len(rows)} videos (Pos={sum(y_true)}, Neg={len(y_true) - sum(y_true)}) "
        f"| OOF AUROC={auroc:.6f} -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Golden-vector parity unit tests for training/vm_pipeline/backfill_ch19_optical.py
against app/src/main/rust/src/lib.rs and OpticalRopeTracker.kt.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Ensure sibling module import works regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

import backfill_ch19_optical as bch19


class TestRadonParityWithRust(unittest.TestCase):
    """Exact synthetic golden vectors ported from app/src/main/rust/src/lib.rs."""

    def test_thin_horizontal_cable_transient_high_energy_and_kills_departure_ghost(self) -> None:
        h, w = bch19.ROI_H, bch19.ROI_W
        bg = np.full((h, w), 80, dtype=np.uint8)
        thin_rope = bg.copy()
        thin_rope[11:13, :] = 200  # 2-px horizontal cable (2/24 = 8.3% <= 45%)

        bg_mask = np.zeros((h, w), dtype=np.uint8)
        state = bch19.FlickerHistoryState()

        # Arrival frame: cur = thin_rope, prev = bg, prev2 = bg
        arrival = bch19.compute_radon_rope_energy(
            cur_roi=thin_rope,
            prev_roi=bg,
            prev2_roi=bg,
            static_mask=bg_mask,
            learn_static_mask=False,
            use_3frame=True,
            flicker_state=state,
            dt_ms=33.3,
        )
        self.assertFalse(arrival.is_flicker_suppressed)
        self.assertFalse(arrival.is_broad_band)
        self.assertEqual(arrival.best_slope, 0)
        self.assertGreater(
            arrival.streak_energy,
            100.0,
            f"Thin 2-px rope streak must pass unattenuated (>100), got {arrival.streak_energy}",
        )

        # Departure frame: cur = bg, prev = thin_rope, prev2 = bg -> 3-frame min-diff kills ghost
        departure = bch19.compute_radon_rope_energy(
            cur_roi=bg,
            prev_roi=thin_rope,
            prev2_roi=bg,
            static_mask=bg_mask,
            learn_static_mask=False,
            use_3frame=True,
            flicker_state=state,
            dt_ms=33.3,
        )
        self.assertLess(
            departure.streak_energy,
            1e-4,
            f"3-frame min-diff must kill departure ghost, got {departure.streak_energy}",
        )

    def test_angled_crisscross_rope_slope_plus2_and_ghost_suppression(self) -> None:
        # Mirrors lib.rs::test_radon_5_slope_detects_angled_crisscross_rope_and_kills_3frame_ghost
        h, w = bch19.ROI_H, bch19.ROI_W
        bg = np.full((h, w), 70, dtype=np.uint8)
        angled_rope = bg.copy()
        half_w = w // 2
        for c in range(w):
            # Truncation toward zero matching Rust i32 division
            center_r = 12 + int(np.trunc((2 * (c - half_w)) / float(bch19.RADON_SLOPE_DIVISOR)))
            for dr in (-1, 0, 1):
                rr = center_r + dr
                if 0 <= rr < h:
                    angled_rope[rr, c] = 225

        bg_mask = np.zeros((h, w), dtype=np.uint8)
        state = bch19.FlickerHistoryState()
        radon_out = bch19.compute_radon_rope_energy(
            cur_roi=angled_rope,
            prev_roi=bg,
            prev2_roi=bg,
            static_mask=bg_mask,
            learn_static_mask=False,
            use_3frame=True,
            flicker_state=state,
            dt_ms=33.3,
        )
        self.assertFalse(radon_out.is_flicker_suppressed)
        self.assertEqual(radon_out.best_slope, 2)
        self.assertGreater(
            radon_out.streak_energy,
            90.0,
            f"Expected strong Radon streak for m=+2 rope, got {radon_out.streak_energy}",
        )

        ghost_out = bch19.compute_radon_rope_energy(
            cur_roi=bg,
            prev_roi=angled_rope,
            prev2_roi=bg,
            static_mask=bg_mask,
            learn_static_mask=False,
            use_3frame=True,
            flicker_state=state,
            dt_ms=33.3,
        )
        self.assertLess(ghost_out.streak_energy, 1e-4)

    def test_broad_band_11row_shoe_blob_attenuated_exact_rust_golden(self) -> None:
        # Mirrors lib.rs::test_radon_3frame_broad_band_concentration_gate_attenuates_blob_and_passes_thin_rope
        h, w = bch19.ROI_H, bch19.ROI_W
        bg = np.full((h, w), 80, dtype=np.uint8)

        thin_rope = bg.copy()
        thin_rope[11:13, :] = 200
        thin_out = bch19.compute_radon_rope_energy(
            cur_roi=thin_rope,
            prev_roi=bg,
            prev2_roi=bg,
            static_mask=np.zeros((h, w), dtype=np.uint8),
            learn_static_mask=False,
            use_3frame=True,
            flicker_state=bch19.FlickerHistoryState(),
            dt_ms=33.3,
        )

        # Broad shoe/leg blob spanning 11/24 rows (45.83% > 45%) across 60/80 cols
        broad_blob = bg.copy()
        broad_blob[6:17, 10:70] = 200
        blob_out = bch19.compute_radon_rope_energy(
            cur_roi=broad_blob,
            prev_roi=bg,
            prev2_roi=bg,
            static_mask=np.zeros((h, w), dtype=np.uint8),
            learn_static_mask=False,
            use_3frame=True,
            flicker_state=bch19.FlickerHistoryState(),
            dt_ms=33.3,
        )

        self.assertFalse(blob_out.is_flicker_suppressed)
        self.assertTrue(blob_out.is_broad_band)
        expected_blob_streak = (90.0 - 41.25 * 0.38) * 0.15  # 11.14875 exact Rust golden
        self.assertAlmostEqual(blob_out.streak_energy, expected_blob_streak, delta=0.05)
        self.assertGreater(thin_out.streak_energy, blob_out.streak_energy * 8.0)

    def test_static_floor_grout_rejected_by_static_mask(self) -> None:
        # Mirrors lib.rs::test_optical_roi_rejects_50_60hz_ac_flicker_and_static_tile_grout (part 1)
        h, w = bch19.ROI_H, bch19.ROI_W
        tile_a = np.full((h, w), 158, dtype=np.uint8)
        tile_b = np.full((h, w), 158, dtype=np.uint8)
        for r in range(h):
            for c in range(w):
                if r % 10 == 0 or c % 16 == 0:
                    tile_a[r, c] = 108
                if (r + 1) % 10 == 0 or (c + 1) % 16 == 0:
                    tile_b[r, c] = 108

        bg_mask = np.zeros((h, w), dtype=np.uint8)
        state = bch19.FlickerHistoryState()

        # Learn static floor grout lines during 1-second calibration window
        bch19.compute_radon_rope_energy(
            cur_roi=tile_a,
            prev_roi=tile_a,
            prev2_roi=tile_a,
            static_mask=bg_mask,
            learn_static_mask=True,
            use_3frame=False,
            flicker_state=state,
            dt_ms=33.3,
        )
        self.assertGreater(int(np.sum(bg_mask >= bch19.STATIC_EDGE_THRESHOLD)), 0)

        # Evaluate 1-pixel camera jitter on tile grout with learned static mask
        masked_out = bch19.compute_radon_rope_energy(
            cur_roi=tile_b,
            prev_roi=tile_a,
            prev2_roi=None,
            static_mask=bg_mask,
            learn_static_mask=False,
            use_3frame=False,
            flicker_state=state,
            dt_ms=33.3,
        )
        unmasked_out = bch19.compute_radon_rope_energy(
            cur_roi=tile_b,
            prev_roi=tile_a,
            prev2_roi=None,
            static_mask=np.zeros((h, w), dtype=np.uint8),
            learn_static_mask=False,
            use_3frame=False,
            flicker_state=bch19.FlickerHistoryState(),
            dt_ms=33.3,
        )
        self.assertLess(
            masked_out.streak_energy,
            bch19.MIN_WHIP_STREAK_ENERGY,
            f"Grout jitter streak_energy too high: {masked_out.streak_energy}",
        )
        self.assertLess(masked_out.streak_energy, unmasked_out.streak_energy * 0.4)

    def test_global_ac_flicker_step_and_50_60hz_oscillation_suppressed(self) -> None:
        # 1. Single uniform global AC flicker step (+25 luma)
        h, w = bch19.ROI_H, bch19.ROI_W
        prev = np.full((h, w), 90, dtype=np.uint8)
        cur = np.full((h, w), 115, dtype=np.uint8)
        step_out = bch19.compute_radon_rope_energy(
            cur_roi=cur,
            prev_roi=prev,
            prev2_roi=prev,
            static_mask=np.zeros((h, w), dtype=np.uint8),
            learn_static_mask=False,
            use_3frame=True,
            flicker_state=bch19.FlickerHistoryState(),
            dt_ms=33.3,
        )
        self.assertTrue(step_out.is_flicker_suppressed)
        self.assertEqual(step_out.streak_energy, 0.0)

        # 2. 50/60 Hz aliased AC illumination oscillation (mirrors lib.rs:3028-3065)
        state = bch19.FlickerHistoryState()
        mask = np.zeros((h, w), dtype=np.uint8)
        frame_prev = np.full((h, w), 95, dtype=np.uint8)
        last_out = bch19.RadonRopeResult()
        for i in range(1, 11):
            bright = (i & 1) == 1
            frame_curr = np.empty((h, w), dtype=np.uint8)
            frame_curr[: h // 2, :] = 142 if bright else 74
            frame_curr[h // 2 :, :] = 122 if bright else 82
            last_out = bch19.compute_radon_rope_energy(
                cur_roi=frame_curr,
                prev_roi=frame_prev,
                prev2_roi=None,
                static_mask=mask,
                learn_static_mask=False,
                use_3frame=False,
                flicker_state=state,
                dt_ms=33.3,
            )
            frame_prev = frame_curr
        self.assertTrue(last_out.is_flicker_suppressed)
        self.assertEqual(last_out.streak_energy, 0.0)

        # 3. Thin horizontal cable survives +12 uniform ambient shift (mirrors lib.rs:3069-3098)
        prev_amb = np.full((h, w), 80, dtype=np.uint8)
        curr_amb = np.full((h, w), 92, dtype=np.uint8)
        curr_amb[10:13, :] = 225
        cable_amb = bch19.compute_radon_rope_energy(
            cur_roi=curr_amb,
            prev_roi=prev_amb,
            prev2_roi=prev_amb,
            static_mask=np.zeros((h, w), dtype=np.uint8),
            learn_static_mask=False,
            use_3frame=True,
            flicker_state=bch19.FlickerHistoryState(),
            dt_ms=33.3,
        )
        self.assertFalse(cable_amb.is_flicker_suppressed)
        self.assertGreater(cable_amb.streak_energy, 90.0)


class TestSubFootRoiParity(unittest.TestCase):
    """Verify sub-foot ROI geometry matches OpticalRopeTracker.kt 1:1."""

    def test_subfoot_roi_uses_max_heel_foot_index_and_excludes_shoes(self) -> None:
        img_w, img_h = 720, 1280
        lm = {
            "LEFT_SHOULDER": (320.0, 400.0, 0.99),
            "RIGHT_SHOULDER": (200.0, 400.0, 0.99),
            "LEFT_HIP": (310.0, 650.0, 0.99),
            "RIGHT_HIP": (210.0, 650.0, 0.99),
            "LEFT_ANKLE": (300.0, 1000.0, 0.95),
            "RIGHT_ANKLE": (220.0, 980.0, 0.95),
            "LEFT_HEEL": (290.0, 1030.0, 0.90),
            "RIGHT_HEEL": (230.0, 1010.0, 0.90),
            "LEFT_FOOT_INDEX": (305.0, 1100.0, 0.95),
            "RIGHT_FOOT_INDEX": (215.0, 1070.0, 0.95),
        }
        # torsoScale = abs(650 - 400) = 250.0
        # maxFootY = max(1030, 1010, 1100, 1070) = 1100.0
        # rawSubY0 = 1100.0 + 0.02 * 250.0 = 1105.0 (strictly below lowest shoe point!)
        # rawSubY1 = 1100.0 + 0.24 * 250.0 = 1160.0
        # footCenterX = 0.5 * (290 + 230) = 260.0 (heels are primary anchor)
        # subX0 = round(260 - 0.75 * 250) = 73, subX1 = round(260 + 0.75 * 250) = 448
        box = bch19.compute_subfoot_roi_box(lm, img_w, img_h)
        self.assertIsNotNone(box)
        assert box is not None
        sub_x0, sub_y0, sub_x1, sub_y1 = box
        self.assertEqual(sub_y0, 1105)
        self.assertEqual(sub_y1, 1160)
        self.assertEqual(sub_x0, 73)
        self.assertEqual(sub_x1, 448)
        self.assertGreater(sub_y0, 1100, "Sub-foot ROI top must sit strictly below shoe sole")

    def test_subfoot_roi_falls_back_to_ankles_and_safe_torso_scale(self) -> None:
        img_w, img_h = 720, 1280
        lm = {
            "LEFT_ANKLE": (300.0, 1000.0, 0.90),
            "RIGHT_ANKLE": (220.0, 990.0, 0.90),
            # Shoulders & hips missing -> fallback shY = 0.30*1280, hipY = shY + 0.22*1280 -> torsoScale = 281.6
        }
        box = bch19.compute_subfoot_roi_box(lm, img_w, img_h)
        self.assertIsNotNone(box)
        assert box is not None
        _, sub_y0, _, sub_y1 = box
        torso_scale = 0.22 * img_h
        self.assertEqual(sub_y0, bch19.rust_round_i32(1000.0 + 0.02 * torso_scale))
        self.assertEqual(sub_y1, bch19.rust_round_i32(1000.0 + 0.24 * torso_scale))


class TestZeroLeakageAurocGate(unittest.TestCase):
    """Verify hold-out exclusion and exact Mann-Whitney AUROC calculation."""

    def test_holdout_and_ijrc_strictly_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ho_path = Path(tmp) / "manifest_holdout20.tsv"
            ho_path.write_text(
                "VID_HO_1\tVID_HO_1.mp4\t720\t1280\tposes/VID_HO_1.tsv\twavs/VID_HO_1.wav\t20.0\n"
                "VID_HO_2\tVID_HO_2.mp4\t720\t1280\tposes/VID_HO_2.tsv\twavs/VID_HO_2.wav\t25.0\n",
                encoding="utf-8",
            )
            exclusions = bch19.load_holdout_exclusions(ho_path)
            self.assertIn("VID_HO_1.mp4", exclusions)
            self.assertIn("VID_HO_1", exclusions)

            records = [
                ("VID_HO_1.mp4", 30, 20.0, "Holdout freestyle"),
                ("VID_HO_2", 0, 25.0, "Holdout negative"),
                ("VID_IJRC_1.mp4", 160, 30.0, "30s competition speed-sprint"),
                ("VID_PF_POS.mp4", 45, 20.0, "Outdoor freestyle skipping"),
                ("VID_PF_NEG.mp4", 0, 15.0, "Standing idle without rope"),
            ]
            kept, ex_ijrc, ex_ho = bch19.filter_pure_freestyle_training_records(
                records, exclusions
            )
            self.assertEqual(ex_ho, 2)
            self.assertEqual(ex_ijrc, 1)
            self.assertEqual(kept, [("VID_PF_POS.mp4", 45), ("VID_PF_NEG.mp4", 0)])

    def test_compute_binary_auroc_exact_values(self) -> None:
        # Perfectly separated -> 1.0
        self.assertAlmostEqual(
            bch19.compute_binary_auroc([0.8, 0.9, 1.0], [0.1, 0.2, 0.3]), 1.0, places=6
        )
        # Perfectly inverted -> 0.0
        self.assertAlmostEqual(
            bch19.compute_binary_auroc([0.1, 0.2], [0.8, 0.9]), 0.0, places=6
        )
        # Complete ties -> 0.5
        self.assertAlmostEqual(
            bch19.compute_binary_auroc([0.5, 0.5], [0.5, 0.5]), 0.5, places=6
        )
        # Known mixed case: pos=[0.4, 0.8], neg=[0.2, 0.6]
        # Pairs (pos > neg): (0.4>0.2), (0.8>0.2), (0.8>0.6) -> 3/4 = 0.75
        self.assertAlmostEqual(
            bch19.compute_binary_auroc([0.4, 0.8], [0.2, 0.6]), 0.75, places=6
        )




class TestCrashProofCheckpointResume(unittest.TestCase):
    """Verify atomic per-video Drive checkpointing, resume recovery, and zip packaging."""

    def test_atomic_tsv_write_and_checkpoint_ledger_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poses_dir = root / "poses"
            ckpt_dir = root / "drive_ckpt"
            poses_dir.mkdir()
            tsv_path = poses_dir / "vid_001.tsv"
            tsv_path.write_text(
                "0\tOPT:0.00,0.00\tLEFT_ANKLE:0.5,0.8,0.9\n"
                "33\tLEFT_ANKLE:0.5,0.8,0.9\n",
                encoding="utf-8",
            )

            rows = [
                (0, ["0", "OPT:0.00,0.00", "LEFT_ANKLE:0.5,0.8,0.9"], {}),
                (33, ["33", "LEFT_ANKLE:0.5,0.8,0.9"], {}),
            ]
            opt_series = [(14.25, 3.10), (28.50, 5.40)]
            ckpt_tsv = ckpt_dir / "vid_001.tsv"
            bch19.update_tsv_opt(tsv_path, opt_series, rows, out_path=ckpt_tsv)

            self.assertTrue(ckpt_tsv.exists())
            self.assertFalse(ckpt_tsv.with_name(f"{ckpt_tsv.name}.tmp").exists())
            lines = ckpt_tsv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn("OPT:14.25,3.10", lines[0])
            self.assertIn("OPT:28.50,5.40", lines[1])

            ledger = {"vid_001": {"frames": 2, "mean_subfoot": 21.375, "p95_subfoot": 27.7875}}
            ledger_path = bch19.save_checkpoint_ledger_atomic(ckpt_dir, ledger)
            self.assertTrue(ledger_path.exists())
            self.assertFalse(ledger_path.with_name(f"{ledger_path.name}.tmp").exists())

            reloaded = bch19.load_checkpoint_ledger(ckpt_dir)
            self.assertTrue(bch19.is_video_checkpointed("vid_001", reloaded, ckpt_dir))
            self.assertFalse(bch19.is_video_checkpointed("vid_002", reloaded, ckpt_dir))

            # Even if the JSON ledger is corrupted mid-crash, existing valid TSV is recovered
            ledger_path.write_text("{corrupt json", encoding="utf-8")
            recovered = bch19.load_checkpoint_ledger(ckpt_dir)
            self.assertTrue(bch19.is_video_checkpointed("vid_001", recovered, ckpt_dir))

            # Package checkpoint zip atomically
            zip_out = ckpt_dir / "poses_radon_ch19.zip"
            zpath, n_packed = bch19.package_checkpoint_zip(ckpt_dir, zip_out, stems=recovered.keys())
            self.assertEqual(n_packed, 1)
            self.assertTrue(zpath.exists())
            self.assertFalse(zpath.with_name(f"{zpath.name}.tmp").exists())


if __name__ == "__main__":
    unittest.main()

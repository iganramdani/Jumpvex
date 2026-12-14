#!/usr/bin/env python3
"""Unit smoke tests for Jumpvex Global Teacher v12 (JGT-v12 Real Advance).

Directly compiles and loads pure-function cells from training/Jumpvex_Global_Teacher_v12_Kaggle.ipynb
so all assertions verify the exact production Kaggle notebook code with zero drift.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_PATH = REPO_ROOT / "training" / "Jumpvex_Global_Teacher_v12_Kaggle.ipynb"
CFG_A_PATH = REPO_ROOT / "training" / "global_ai" / "configs" / "active_config.json"
CFG_B_PATH = REPO_ROOT / "training" / "global_ai" / "configs" / "v12b_config.json"

sys.path.insert(0, str(REPO_ROOT / "training" / "global_ai"))
sys.path.insert(0, str(REPO_ROOT / "training" / "vm_pipeline"))

import flight_recorder_jgt as fr
import termux_jgt_v12 as launcher


def _load_v12_namespace() -> dict:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    ns: dict = {}
    # Bytecode-compile EVERY code cell first
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"<cell_{i}>", "exec")
    # Execute Cell 2 (pure biomechanics/physics) and Cell 3 (Stage-0, Stage-1, 10-Trick VAR)
    for cell_idx in (2, 3):
        src = "".join(nb["cells"][cell_idx]["source"])
        exec(compile(src, f"<cell_{cell_idx}>", "exec"), ns)
    return ns


NS = _load_v12_namespace()


def _make_blank_data(T: int, fs: float = 30.0) -> dict:
    t = np.arange(T, dtype=np.float32) / fs
    z = np.zeros(T, dtype=np.float32)
    o = np.ones(T, dtype=np.float32)
    return {
        "t": t,
        "feats": np.zeros((T, 22), dtype=np.float32),
        "raft6": np.zeros((T, 6), dtype=np.float32),
        "sym_raft3": np.zeros((T, 3), dtype=np.float32),
        "has_sym_raft": False,
        "uf_bp": z.copy(),
        "hip_up": z.copy(),
        "hip_vel": z.copy(),
        "hip_acc": z.copy(),
        "hip_lat": z.copy(),
        "ak_up": z.copy(),
        "mean_foot_clear": z.copy(),
        "min_foot_clear": z.copy(),
        "max_foot_clear": z.copy(),
        "l_foot_clear": z.copy(),
        "r_foot_clear": z.copy(),
        "bilateral_foot_energy": z.copy(),
        "la_vy": z.copy(),
        "ra_vy": z.copy(),
        "same_side_wrist": z.copy(),
        "foot_alt_diff": z.copy(),
        "kn_up": z.copy(),
        "l_kn_up": z.copy(),
        "r_kn_up": z.copy(),
        "wrist_orbit_spd": np.full(T, 1.0, dtype=np.float32),
        "wrist_vy_sync": z.copy(),
        "wrist_sep": np.full(T, 0.55, dtype=np.float32),
        "lw_dx": np.full(T, 0.28, dtype=np.float32),
        "rw_dx": np.full(T, -0.28, dtype=np.float32),
        "lw_dy": z.copy(),
        "rw_dy": z.copy(),
        "lw_vx": z.copy(),
        "rw_vx": z.copy(),
        "lw_vy": z.copy(),
        "rw_vy": z.copy(),
        "lw_spd": np.full(T, 1.0, dtype=np.float32),
        "rw_spd": np.full(T, 1.0, dtype=np.float32),
        "sh_dx_signed": np.full(T, 0.45, dtype=np.float32),
        "sh_width": np.full(T, 0.45, dtype=np.float32),
        "wrist_below_knee": np.full(T, -0.40, dtype=np.float32),
        "hp_v": np.full(T, 0.95, dtype=np.float32),
        "ak_v": np.full(T, 0.95, dtype=np.float32),
        "wr_v": np.full(T, 0.95, dtype=np.float32),
        "hl_v": np.full(T, 0.95, dtype=np.float32),
        "sh_v": np.full(T, 0.95, dtype=np.float32),
        "audio_hf": z.copy(),
        "has_wav": False,
    }


class TestJgtV12Components(unittest.TestCase):
    def test_pillar1_sym108_missing_fallback_zero_leakage(self) -> None:
        rng = np.random.RandomState(123)
        n_pos_tr, n_neg_tr = 36, 28
        # Build synthetic 37ch pose+STFT features with clear positive/negative signal
        X_pos_tr = rng.normal(loc=1.2, scale=0.6, size=(n_pos_tr, 37)).astype(np.float32)
        X_neg_tr = rng.normal(loc=-1.2, scale=0.6, size=(n_neg_tr, 37)).astype(np.float32)
        X_pose_tr = np.concatenate([X_pos_tr, X_neg_tr], axis=0)
        y_tr = np.concatenate([np.ones(n_pos_tr, dtype=np.int32), np.zeros(n_neg_tr, dtype=np.int32)])

        # Mimic exact sym108 coverage: 100% pos have sym108, 8 negatives are MISSING sym108!
        has_sym_tr = np.ones(n_pos_tr + n_neg_tr, dtype=bool)
        has_sym_tr[n_pos_tr + 20 :] = False

        def make_raft(is_pos: bool) -> np.ndarray:
            t = np.arange(150, dtype=np.float32) / 15.0
            if is_pos:
                oh = 0.25 + 0.15 * np.sin(2.0 * np.pi * 2.5 * t) + 0.03 * rng.randn(len(t))
                uf = 0.22 + 0.18 * np.sin(2.0 * np.pi * 2.5 * t) + 0.03 * rng.randn(len(t))
                bd = 0.70 + 0.20 * np.sin(2.0 * np.pi * 2.5 * t) + 0.05 * rng.randn(len(t))
                bg = 0.08 + 0.02 * rng.randn(len(t))
            else:
                oh = 0.85 + 0.35 * rng.randn(len(t))
                uf = 0.88 + 0.40 * rng.randn(len(t))
                bd = 1.25 + 0.45 * rng.randn(len(t))
                bg = 0.75 + 0.30 * rng.randn(len(t))
            return np.stack([oh, uf, bd, bg], axis=1).astype(np.float32)

        def make_dino(is_pos: bool) -> np.ndarray:
            base = rng.randn(384).astype(np.float32)
            t = np.arange(40, dtype=np.float32) / 5.0
            if is_pos:
                osc = 0.15 * np.sin(2.0 * np.pi * 1.5 * t)[:, None] * rng.randn(1, 384).astype(np.float32)
                emb = base[None, :] + 0.8 * np.ones((1, 384), dtype=np.float32) + osc
            else:
                drift = np.linspace(0.0, 2.0, len(t), dtype=np.float32)[:, None] * rng.randn(1, 384).astype(np.float32)
                emb = base[None, :] - 0.8 * np.ones((1, 384), dtype=np.float32) + drift
            return emb.astype(np.float16)

        ext_raft = NS["extract_sym108_raft_features"]
        ext_dino = NS["extract_sym108_dino_dynamics_and_summary"]

        raft_tr, ddyn_tr, demb_tr = [], [], []
        for i in range(len(y_tr)):
            if has_sym_tr[i]:
                rf = ext_raft(make_raft(bool(y_tr[i] == 1)))
                dd, de, _ = ext_dino(make_dino(bool(y_tr[i] == 1)))
                raft_tr.append(rf)
                ddyn_tr.append(dd)
                demb_tr.append(de)
            else:
                raft_tr.append(None)
                ddyn_tr.append(None)
                demb_tr.append(None)

        # Validation set includes:
        #   0..3: positives WITH sym108
        #   4..5: positives WITHOUT sym108 (CRITICAL missingness-leakage canary!)
        #   6..9: negatives WITH sym108
        #  10..11: negatives WITHOUT sym108 (SaveInta-like)
        X_va = np.concatenate([
            rng.normal(loc=1.2, scale=0.5, size=(6, 37)),
            rng.normal(loc=-1.2, scale=0.5, size=(6, 37)),
        ], axis=0).astype(np.float32)
        y_va = np.array([1] * 6 + [0] * 6, dtype=np.int32)
        has_sym_va = np.array([True, True, True, True, False, False, True, True, True, True, False, False], dtype=bool)
        raft_va, ddyn_va, demb_va = [], [], []
        for i in range(len(y_va)):
            if has_sym_va[i]:
                raft_va.append(ext_raft(make_raft(bool(y_va[i] == 1))))
                dd, de, _ = ext_dino(make_dino(bool(y_va[i] == 1)))
                ddyn_va.append(dd)
                demb_va.append(de)
            else:
                raft_va.append(None)
                ddyn_va.append(None)
                demb_va.append(None)

        p_va, tau_eff, _ = NS["fit_predict_stage0_zero_leakage_fold"](
            X_pose_tr, y_tr, has_sym_tr, raft_tr, ddyn_tr, demb_tr,
            X_va, has_sym_va, raft_va, ddyn_va, demb_va,
            seed=42, base_tau_hard=0.25,
        )
        self.assertTrue(np.all(np.isfinite(p_va)), "Stage-0 produced NaN/Inf!")
        self.assertGreaterEqual(tau_eff, 0.18)
        self.assertLessEqual(tau_eff, 0.25)
        auc = NS["safe_roc_auc"](y_va, p_va)
        self.assertGreater(auc, 0.95, f"Expected high AUROC, got {auc:.4f}")
        # Zero missingness-leakage assertion: missing-sym108 positives MUST still score high!
        self.assertGreater(float(p_va[4]), 0.75, f"Missing-sym108 positive leaked low score: {p_va[4]:.3f}")
        self.assertGreater(float(p_va[5]), 0.75, f"Missing-sym108 positive leaked low score: {p_va[5]:.3f}")
        self.assertLess(float(p_va[10]), 0.30, f"Missing-sym108 negative scored too high: {p_va[10]:.3f}")
        self.assertLess(float(p_va[11]), 0.30, f"Missing-sym108 negative scored too high: {p_va[11]:.3f}")

    def test_pillar2_windowed_alt_harm_and_ssm_alignment(self) -> None:
        fs = 30.0
        T = 360  # 12 seconds
        d = _make_blank_data(T, fs=fs)
        t = d["t"]

        # [0..4s]: Basic bounce at 2.2 Hz; [4..8s]: Alternating boxer at 3.2 Hz (1.6 Hz per foot); [8..12s]: Basic 2.2 Hz
        seg_alt = (t >= 4.0) & (t < 8.0)
        seg_bas = ~seg_alt

        # Hip oscillates at 2.2 Hz in basic bounce, and weak half-harmonic 1.6 Hz in alternating
        d["hip_up"][seg_bas] = 0.08 * np.sin(2.0 * np.pi * 2.2 * t[seg_bas])
        d["hip_up"][seg_alt] = 0.025 * np.sin(2.0 * np.pi * 1.6 * t[seg_alt])

        # Left/right ankle velocity: in-phase in basic, anti-phase at 1.6 Hz in alternating
        d["la_vy"][seg_bas] = 0.75 * np.sin(2.0 * np.pi * 2.2 * t[seg_bas])
        d["ra_vy"][seg_bas] = 0.75 * np.sin(2.0 * np.pi * 2.2 * t[seg_bas])
        d["la_vy"][seg_alt] = 0.90 * np.sin(2.0 * np.pi * 1.6 * t[seg_alt])
        d["ra_vy"][seg_alt] = -0.90 * np.sin(2.0 * np.pi * 1.6 * t[seg_alt])

        # Bilateral foot energy peaks at 2*1.6 = 3.2 Hz in alternating segment
        d["bilateral_foot_energy"] = np.sqrt(d["la_vy"] ** 2 + d["ra_vy"] ** 2 + 1e-8).astype(np.float32)
        d["foot_alt_diff"][seg_alt] = (0.24 * np.sin(2.0 * np.pi * 1.6 * t[seg_alt])).astype(np.float32)
        d["foot_alt_diff"][seg_bas] = 0.01 * np.sin(2.0 * np.pi * 2.2 * t[seg_bas])

        amask = np.ones(T, dtype=bool)
        f0_comp = np.where(seg_alt, 1.6, 2.2).astype(np.float32)
        alt_t, bf_t, is_g, _ = NS["compute_windowed_alt_harm"](d, amask, f0_comp=f0_comp)

        self.assertTrue(np.all(np.isfinite(alt_t)))
        self.assertFalse(is_g, "Mixed-cadence clip should not lock global is_alt_harm")
        self.assertLess(float(np.mean(alt_t[15:90])), 0.25, "Basic bounce start should stay near 0")
        self.assertGreater(float(np.mean(alt_t[150:210])), 0.75, "Alternating middle segment must transition high")
        self.assertLess(float(np.mean(alt_t[270:345])), 0.25, "Basic bounce end should transition back to 0")

        # Verify local ssm_freq alignment doubles half-harmonic ONLY inside alt segment
        ssm_raw = np.where(seg_alt, 1.6, 2.2).astype(np.float32)
        f0_eff = np.where(seg_alt, 3.2, 2.2).astype(np.float32)
        ssm_al = NS["align_ssm_freq_local"](ssm_raw, f0_eff, alt_t)
        self.assertAlmostEqual(float(np.mean(ssm_al[15:90])), 2.2, delta=0.15)
        self.assertGreater(float(np.mean(ssm_al[150:210])), 2.95)
        self.assertAlmostEqual(float(np.mean(ssm_al[270:345])), 2.2, delta=0.15)

    def test_pillar3_visibility_weighted_cross_backbone_fusion(self) -> None:
        T = 180
        d_good = _make_blank_data(T)
        d_bad = _make_blank_data(T)
        d_bad["ak_v"][:] = 0.25
        d_bad["hp_v"][:] = 0.30
        d_bad["ak_up"][::2] = 0.45  # heavy jitter
        amask = np.ones(T, dtype=bool)

        rel_good, vid_good = NS["compute_backbone_reliability"](d_good, amask)
        rel_bad, vid_bad = NS["compute_backbone_reliability"](d_bad, amask)
        self.assertGreater(vid_good, vid_bad + 0.40)

        yl_rate = np.full(T, 0.10, dtype=np.float32)
        mp_rate = np.full(T, 0.04, dtype=np.float32)
        # Case 1: YOLO clean, MP degraded -> w_yl shifts strongly toward YOLO (> 0.65)
        r_vis1, w_yl1 = NS["fuse_visibility_weighted"](yl_rate, mp_rate, rel_good, rel_bad)
        self.assertGreater(float(np.mean(w_yl1)), 0.68)
        self.assertGreater(float(r_vis1.sum()), float((0.5 * yl_rate + 0.5 * mp_rate).sum()))
        # Case 2: MP clean, YOLO degraded -> w_yl shifts strongly toward MP (< 0.35)
        r_vis2, w_yl2 = NS["fuse_visibility_weighted"](yl_rate, mp_rate, rel_bad, rel_good)
        self.assertLess(float(np.mean(w_yl2)), 0.35)
        self.assertLess(float(r_vis2.sum()), float((0.5 * yl_rate + 0.5 * mp_rate).sum()))

    def test_pillar4_planted_side_swing_gate_and_tight_amask(self) -> None:
        fs = 30.0
        T = 300  # 10 seconds
        d = _make_blank_data(T, fs=fs)
        t = d["t"]

        # [0..1.5s]: standing idle walk-up (wspd low, energy low)
        s_idle = t < 1.5
        d["wrist_orbit_spd"][s_idle] = 0.08

        # [1.5..4.5s]: normal Basic Bounce at 2.4 Hz
        s_basic = (t >= 1.5) & (t < 4.5)
        d["hip_up"][s_basic] = 0.09 * np.sin(2.0 * np.pi * 2.4 * t[s_basic])
        d["mean_foot_clear"][s_basic] = 0.06 + 0.05 * np.sin(2.0 * np.pi * 2.4 * t[s_basic])
        d["min_foot_clear"][s_basic] = 0.05 + 0.04 * np.sin(2.0 * np.pi * 2.4 * t[s_basic])
        d["la_vy"][s_basic] = 0.80 * np.sin(2.0 * np.pi * 2.4 * t[s_basic])
        d["ra_vy"][s_basic] = 0.80 * np.sin(2.0 * np.pi * 2.4 * t[s_basic])
        d["wrist_orbit_spd"][s_basic] = 1.2

        # [4.5..7.0s]: Planted-Foot Side-Swing (fast lateral wrist swing, BOTH feet grounded!)
        s_ss = (t >= 4.5) & (t < 7.0)
        d["same_side_wrist"][s_ss] = 1.0
        d["wrist_orbit_spd"][s_ss] = 1.65
        d["lw_vx"][s_ss] = 1.4 * np.sin(2.0 * np.pi * 2.4 * t[s_ss])
        d["rw_vx"][s_ss] = 1.4 * np.sin(2.0 * np.pi * 2.4 * t[s_ss])
        d["hip_up"][s_ss] = 0.004 * np.sin(2.0 * np.pi * 2.4 * t[s_ss])
        d["mean_foot_clear"][s_ss] = 0.004
        d["min_foot_clear"][s_ss] = 0.002
        d["la_vy"][s_ss] = 0.05 * np.sin(2.0 * np.pi * 2.4 * t[s_ss])
        d["ra_vy"][s_ss] = 0.05 * np.sin(2.0 * np.pi * 2.4 * t[s_ss])

        # [7.0..10.0s]: Low-Hop Boxer Step (low hip lift, strong alternating foot lift & anti-phase ankles!)
        s_box = t >= 7.0
        d["same_side_wrist"][s_box] = 0.0
        d["wrist_orbit_spd"][s_box] = 1.2
        d["hip_up"][s_box] = 0.022 * np.sin(2.0 * np.pi * 2.8 * t[s_box])
        d["mean_foot_clear"][s_box] = 0.035 + 0.025 * np.sin(2.0 * np.pi * 2.8 * t[s_box])
        d["min_foot_clear"][s_box] = 0.010 + 0.010 * np.sin(2.0 * np.pi * 2.8 * t[s_box])
        d["la_vy"][s_box] = 0.85 * np.sin(2.0 * np.pi * 1.4 * t[s_box])
        d["ra_vy"][s_box] = -0.85 * np.sin(2.0 * np.pi * 1.4 * t[s_box])
        d["foot_alt_diff"][s_box] = 0.18 * np.sin(2.0 * np.pi * 1.4 * t[s_box])

        d["bilateral_foot_energy"] = np.sqrt(d["la_vy"] ** 2 + d["ra_vy"] ** 2 + 1e-8).astype(np.float32)

        amask, _ = NS["compute_auto_active_mask_v12"](d, strict_amask=False)
        self.assertLess(float(amask[:30].mean()), 0.20, "Idle pre-start walk-up must be trimmed by tightened amask")
        self.assertGreater(float(amask[55:125].mean()), 0.85, "Basic bounce must stay active in amask")

        ss_gate, p_ssp = NS["compute_planted_side_swing_gate"](d, amask, strictness=1.0)
        self.assertTrue(np.all(np.isfinite(ss_gate)))
        self.assertLess(float(np.mean(ss_gate[150:195])), 0.45, "Planted side-swing must be strongly attenuated")
        self.assertGreater(float(np.mean(ss_gate[220:285])), 0.92, "Low-hop boxer step must be preserved")
        self.assertGreater(float(np.mean(ss_gate[60:120])), 0.92, "Basic bounce must be preserved")
        self.assertGreater(float(np.mean(p_ssp[150:195])), 0.65)

    def test_pillar5_multiseed_swa_and_zero_init_multiplicative_invariant(self) -> None:
        torch.manual_seed(7)
        for in_ch in (38, 42):
            for cls_name in ("JGTv12TCNTeacher", "JGTv12GRUTeacher", "JGTv12ConvNeXtTeacher"):
                model = NS[cls_name](in_ch=in_ch, hidden=48)
                model.eval()
                x = torch.randn(1, 90, in_ch)
                prior = torch.rand(1, 90) * 0.1
                prior[0, :15] = 0.0
                with torch.no_grad():
                    rate, delta, gate = model(x, prior)
                # Zero-init multiplicative invariant: rate == 0 wherever prior == 0!
                self.assertEqual(float(rate[0, :15].abs().max().item()), 0.0)
                expected_gate = float(torch.sigmoid(torch.tensor(3.0)).item())
                self.assertAlmostEqual(float(gate.mean().item()), expected_gate, delta=1e-4)
                self.assertAlmostEqual(float(delta.abs().max().item()), 0.0, delta=1e-5)

        # Verify SWA state averaging math
        m1 = NS["JGTv12TCNTeacher"](in_ch=38, hidden=48)
        m2 = NS["JGTv12TCNTeacher"](in_ch=38, hidden=48)
        with torch.no_grad():
            for p in m1.parameters():
                p.fill_(1.0)
            for p in m2.parameters():
                p.fill_(3.0)
        avg = NS["average_swa_state_dicts"]([m1.state_dict(), m2.state_dict()])
        for k, v in avg.items():
            if torch.is_floating_point(v):
                self.assertAlmostEqual(float(v.mean().item()), 2.0, delta=1e-5)

    def test_pillar6_10_trick_var_engine_all_classes(self) -> None:
        T = 400
        d = _make_blank_data(T)
        amask = np.ones(T, dtype=bool)
        f0_foot = np.full(T, 2.0, dtype=np.float32)
        alt_t = np.zeros(T, dtype=np.float32)
        p_ssp = np.zeros(T, dtype=np.float32)
        raft_sym = np.full((200, 4), 0.25, dtype=np.float32)
        dino_delta = np.full(67, 0.05, dtype=np.float32)

        # Place 10 clean jump density peaks spaced 35 frames apart, one per trick class
        centers = [25 + 35 * i for i in range(10)]
        rate = np.zeros(T, dtype=np.float32)
        for c in centers:
            for off in range(-4, 5):
                rate[c + off] = 0.20 * np.exp(-0.5 * (off / 1.5) ** 2)
        # Scale sum to 10 jumps
        rate = rate * (10.0 / float(rate.sum()))

        # 0: BASIC_BOUNCE -> default kinematics at centers[0]
        # 1: BOXER_STEP -> centers[1]
        c = centers[1]
        d["foot_alt_diff"][c - 4 : c + 5] = 0.09
        f0_foot[c - 4 : c + 5] = 2.65
        alt_t[c - 4 : c + 5] = 0.40

        # 2: ALTERNATE_FOOT -> centers[2]
        c = centers[2]
        d["foot_alt_diff"][c - 4 : c + 5] = 0.22
        d["kn_up"][c - 4 : c + 5] = 0.26
        f0_foot[c - 4 : c + 5] = 2.95
        alt_t[c - 4 : c + 5] = 0.85

        # 3: CRISS_CROSS -> centers[3] (lw_dx - rw_dx reverses sign!)
        c = centers[3]
        d["lw_dx"][c - 4 : c + 5] = -0.22
        d["rw_dx"][c - 4 : c + 5] = 0.22

        # 4: SIDE_SWING -> centers[4]
        c = centers[4]
        d["same_side_wrist"][c - 4 : c + 5] = 1.0
        d["lw_dx"][c - 4 : c + 5] = 0.35
        d["rw_dx"][c - 4 : c + 5] = 0.25
        p_ssp[c - 4 : c + 5] = 0.85

        # 5: DOUBLE_UNDER -> centers[5] (high min_foot_clear + fast wrist + raft whip + longer interval)
        # Shift center[5] slightly earlier so dt_next > 1.12 * med_dt
        rate[centers[5] - 4 : centers[5] + 5] = 0.0
        c = centers[5] - 8
        for off in range(-4, 5):
            rate[c + off] = 0.20 * np.exp(-0.5 * (off / 1.5) ** 2)
        rate = rate * (10.0 / float(rate.sum()))
        d["min_foot_clear"][c - 4 : c + 5] = 0.26
        d["wrist_orbit_spd"][c - 4 : c + 5] = 2.6
        raft_sym[max(0, c // 2 - 3) : min(200, c // 2 + 4), 1] = 1.2

        # 6: EB_SWING -> centers[6] (same_side_wrist + strong vertical & horizontal wrist asymmetry)
        c = centers[6]
        d["same_side_wrist"][c - 4 : c + 5] = 0.90
        d["lw_dx"][c - 4 : c + 5] = 0.42
        d["rw_dx"][c - 4 : c + 5] = 0.08
        d["lw_dy"][c - 4 : c + 5] = 0.25
        d["rw_dy"][c - 4 : c + 5] = -0.15

        # 7: TOAD_UNDERLEG -> centers[7] (crossed wrist + raised asymmetric knee + wrist below knee)
        c = centers[7]
        d["lw_dx"][c - 4 : c + 5] = -0.18
        d["rw_dx"][c - 4 : c + 5] = 0.18
        d["max_foot_clear"][c - 4 : c + 5] = 0.28
        d["foot_alt_diff"][c - 4 : c + 5] = 0.20
        d["l_kn_up"][c - 4 : c + 5] = 0.28
        d["r_kn_up"][c - 4 : c + 5] = 0.02
        d["wrist_below_knee"][c - 4 : c + 5] = 0.08

        # 8: MIC_RELEASE -> centers[8] (extreme one-hand speed & height asymmetry, wide sep)
        c = centers[8]
        d["lw_spd"][c - 4 : c + 5] = 3.2
        d["rw_spd"][c - 4 : c + 5] = 0.2
        d["lw_dy"][c - 4 : c + 5] = -0.35
        d["rw_dy"][c - 4 : c + 5] = 0.15
        d["wrist_sep"][c - 4 : c + 5] = 1.15

        # 9: TURN_180_360 -> centers[9] (shoulder horizontal flip + DINO visual rotation spike)
        c = centers[9]
        d["sh_dx_signed"][c - 4 : c + 5] = -0.35
        d["sh_width"][c - 4 : c + 5] = 0.10
        dino_delta[max(0, c // 6 - 1) : min(67, c // 6 + 2)] = 0.45

        out = NS["classify_freestyle_tricks_var"](
            rate_ens=rate,
            data_mp=d,
            amask=amask,
            f0_foot=f0_foot,
            alt_harm_t=alt_t,
            p_ss_planted=p_ssp,
            raft_sym=raft_sym,
            dino_delta=dino_delta,
        )
        expected_10 = (
            "BASIC_BOUNCE", "BOXER_STEP", "ALTERNATE_FOOT", "CRISS_CROSS", "SIDE_SWING",
            "DOUBLE_UNDER", "EB_SWING", "TOAD_UNDERLEG", "MIC_RELEASE", "TURN_180_360",
        )
        self.assertEqual(tuple(NS["TRICK_CLASSES"]), expected_10)
        self.assertEqual(set(out["trick_counts"].keys()), set(expected_10))
        self.assertEqual(len(out["trick_id_30hz"]), T)
        self.assertEqual(len(out["trick_conf_30hz"]), T)
        self.assertTrue(np.all(np.isfinite(out["trick_conf_30hz"])))
        for cls_name in expected_10:
            self.assertGreaterEqual(
                out["trick_counts"][cls_name], 1,
                f"VAR engine missed trick class {cls_name}: {out['trick_counts']}"
            )
        for ev in out["events"]:
            self.assertIn(ev["trick"], expected_10)
            self.assertGreater(ev["confidence"], 0.0)
            self.assertLessEqual(ev["confidence"], 1.0)

    def test_configs_launcher_and_flight_recorder_v12_contract(self) -> None:
        cfg_a = json.loads(CFG_A_PATH.read_text(encoding="utf-8"))
        cfg_b = json.loads(CFG_B_PATH.read_text(encoding="utf-8"))

        for cfg in (cfg_a, cfg_b):
            self.assertEqual(cfg["machineShape"], "Gpu")
            self.assertEqual(cfg["kaggle_slug"], launcher.kebab_case(cfg["kaggle_title"]))
            self.assertGreaterEqual(len(cfg["hypothesis"]), 25)
            self.assertIn("iganramdani/jumpvex-global-mp4-v4", cfg["data"]["datasetDataSources"])
            self.assertIn("iganramdani/jumpvex-global-sym108-cache", cfg["data"]["datasetDataSources"])
            self.assertIn("iganramdani/jumpvex-global-teacher-v4", cfg["data"]["kernelDataSources"])

        sha_a = fr.compute_config_sha256(cfg_a)
        sha_b = fr.compute_config_sha256(cfg_b)
        self.assertNotEqual(sha_a, sha_b, "Slot A and Slot B must have distinct config_sha256")
        self.assertEqual(launcher.GHOST_QUEUE_TIMEOUT_SEC, 10)
        self.assertEqual(launcher.MACHINE_SHAPE, "Gpu")

        nb_text = NB_PATH.read_text(encoding="utf-8")
        slots = launcher.get_slot_definitions(nb_text)
        for k, s in slots.items():
            payload = launcher.build_push_payload(
                username="iganramdani",
                nb_text=s["nb"],
                slug=s["slug"],
                title=s["title"],
                dataset_sources=s["dataset_sources"],
                kernel_sources=s["kernel_sources"],
            )
            self.assertEqual(payload["machineShape"], "Gpu")
            self.assertEqual(
                payload["datasetDataSources"],
                ["iganramdani/jumpvex-global-mp4-v4", "iganramdani/jumpvex-global-sym108-cache"],
            )
            self.assertEqual(payload["kernelDataSources"], ["iganramdani/jumpvex-global-teacher-v4"])
            self.assertNotIn("__JGT_MODE__", payload["text"])

        # Verify flight_recorder_jgt.py parses JGT-v12 scoreboard cleanly
        sample_v12_log = """
Caches built in 44.2s | Positives=61 | Negatives=47 | Sym108Pos=61/61 | Sym108Neg=39/47 (Fallback=8)
  [GPU-0 A_MURNI YOLO11x+SymRAFT] Fold 0 | ZeroLeak=94.80% | v3-Parity=95.20%
  [GPU-1 A_MURNI MP+SymRAFT] Fold 0 | ZeroLeak=94.10% | v3-Parity=94.60%
==============================================================================
JGT-v12 [A_MURNI] (SYM108 STAGE-0 + WIN-ALTHARM + VIS-FUSION + SS-GATE + 2xSWA) SCOREBOARD
==============================================================================
Baseline JGT-v3 (StageA+B 50/50)           : StrictAcc = 89.99% | MAE = 5.10 jumps
--- Zero-Leakage Final-Epoch OOF (Strictest Multi-Seed SWA) ---
  YOLO11x + Sym-RAFT                       : StrictAcc = 94.30% | MAE = 2.90 jumps
  MediaPipe + Sym-RAFT                     : StrictAcc = 93.85% | MAE = 3.13 jumps
  Cross-Backbone Vis-Weighted              : StrictAcc = 95.12% | MAE = 2.48 jumps
  Cross-Backbone 60% YL / 40% MP           : StrictAcc = 94.90% | MAE = 2.60 jumps
  Cross-Backbone 50% YL / 50% MP           : StrictAcc = 94.82% | MAE = 2.64 jumps
--- v3-Parity Best-Epoch OOF (Apples-to-Apples vs JGT-v11A 93.01%) ---
  YOLO11x + Sym-RAFT                       : StrictAcc = 94.65% | MAE = 2.72 jumps
  MediaPipe + Sym-RAFT                     : StrictAcc = 94.15% | MAE = 2.98 jumps
  Cross-Backbone Vis-Weighted              : StrictAcc = 95.40% | MAE = 2.34 jumps
  Cross-Backbone 50% YL / 50% MP           : StrictAcc = 95.10% | MAE = 2.49 jumps
TIER-1 Auto-Accept (38/61 videos)         : StrictAcc = 96.20% | MAE = 1.95 jumps
==============================================================================
=== TOP 12 HARDEST VIDEOS (JGT-v12 Zero-Leakage Cross-Backbone Vis-Weighted) ===
  VID_20261122_052613_168      | GT= 30 | v12= 36.2 | YL= 37.0 | MP= 35.4 | err=  6.2 | wYL=0.55
Total runtime: 618.4s
"""
        parsed = fr.parse_jgt_raw_log(sample_v12_log)
        m = fr.extract_headline_metrics(parsed)
        self.assertEqual(parsed["detected_version"], "v12")
        self.assertEqual(parsed["mode"], "A_MURNI")
        self.assertEqual(parsed["positives_count"], 61)
        self.assertEqual(parsed["negatives_count"], 47)
        self.assertAlmostEqual(m["zero_leak_strict_acc"], 95.12)
        self.assertAlmostEqual(m["v3_parity_strict_acc"], 95.40)
        self.assertEqual(m["zero_leak_label"], "Cross-Backbone Vis-Weighted")
        self.assertAlmostEqual(m["yolo_strict_acc"], 94.65)
        self.assertAlmostEqual(m["mp_strict_acc"], 94.15)
        self.assertAlmostEqual(m["cross50_strict_acc"], 95.10)
        self.assertAlmostEqual(m["runtime_sec"], 618.4)
        self.assertEqual(len(parsed["hardest_videos"]), 1)
        self.assertEqual(parsed["hardest_videos"][0]["video_id"], "VID_20261122_052613_168")


if __name__ == "__main__":
    unittest.main(verbosity=2)

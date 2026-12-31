import inspect
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_v20 as v20


class TrainV20Tests(unittest.TestCase):
    def test_training_input_rejects_holdout_and_unverified_sources(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'manifest_holdout20.tsv').write_text('id\tholdout.mp4\n')
            groups = {'train.mp4': 'source-a', 'train.mp4#mlkit': 'source-a',
                      'extra.mp4': 'source-b', 'third.mp4': 'source-c',
                      'fourth.mp4': 'source-d', 'fifth.mp4': 'source-e'}
            records = [{'name': name} for name in ('train.mp4', 'extra.mp4', 'third.mp4',
                                                   'fourth.mp4', 'fifth.mp4')]
            self.assertEqual(len(v20.validate_training_sources(records, groups, root)), 5)
            with self.assertRaisesRegex(ValueError, 'hold-out'):
                v20.validate_training_sources(records + [{'name': 'holdout.mp4'}], groups, root)
            with self.assertRaisesRegex(ValueError, 'verified'):
                v20.validate_training_sources(records + [{'name': 'unknown.mp4'}], groups, root)

    def test_balanced_extreme_imbalance(self):
        labels = np.array([True] * 2 + [False] * 998)
        indices = v20.balanced_window_indices(labels, 1000, seed=7)
        self.assertEqual(len(indices), 1000)
        self.assertEqual(int(labels[indices].sum()), 500)
        self.assertGreater(len(set(indices[500:])), 100)

    def test_single_class_and_empty_sampler(self):
        self.assertEqual(len(v20.balanced_window_indices([], 10)), 0)
        self.assertTrue(np.all(v20.balanced_window_indices([False] * 3, 10) < 3))

    def test_focal_loss_nonfinite_and_empty(self):
        logits = torch.tensor([[[float('nan')], [float('inf')], [float('-inf')], [0.0]]], requires_grad=True)
        target = torch.tensor([[[1.0], [0.0], [1.0], [1.0]]])
        loss = v20.event_peak_focal_loss(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        empty = v20.event_peak_focal_loss(torch.empty(0, 0, 19), torch.empty(0, 0, 19))
        self.assertEqual(float(empty), 0.0)

    def test_models_shape_causality_and_export(self):
        live = v20.LiveCausalJvx9(hidden=8, num_blocks=2).eval()
        studio = v20.StudioMultiScaleGru(hidden=12).eval()
        x = torch.randn(2, 12, v20.NUM_CHANNELS)
        with torch.no_grad():
            a = live(x)
            future = x.clone(); future[:, 7:] += 100
            b = live(future)
            self.assertEqual(tuple(a.shape), (2, 12, 19))
            self.assertTrue(torch.allclose(a[:, :7], b[:, :7], atol=1e-5))
            self.assertEqual(tuple(studio(x).shape), (2, 12, 19))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'live.jvxmodel'
            v20.export_jvx9(live, np.zeros(v20.NUM_CHANNELS, np.float32), np.ones(v20.NUM_CHANNELS, np.float32), path)
            self.assertEqual(path.read_bytes()[:4], b'JVX9')
            import inspect
            _onnx_kw = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
            torch.onnx.export(studio, x, str(Path(d) / 'studio.onnx'),
                              input_names=['features'], output_names=['logits'], opset_version=17, **_onnx_kw)
            self.assertGreater((Path(d) / 'studio.onnx').stat().st_size, 0)

    def test_studio_embeds_normalization_for_raw_onnx_inference(self):
        studio = v20.StudioMultiScaleGru(hidden=12).eval()
        self.assertTrue(hasattr(studio, 'norm_mean'))
        self.assertTrue(hasattr(studio, 'norm_std'))
        raw = torch.full((1, 8, v20.NUM_CHANNELS), 50.0)
        with torch.no_grad():
            studio.norm_mean.fill_(50.0)
            studio.norm_std.fill_(2.0)
            out_shifted = studio(raw)
            studio.norm_mean.zero_()
            studio.norm_std.fill_(1.0)
            out_zero = studio(torch.zeros_like(raw))
        self.assertTrue(torch.allclose(out_shifted, out_zero, atol=1e-5))

    def test_make_windows_mask_and_count_loss_ignore_padding(self):
        rec = {'name': 'short.mp4', 'feats': np.zeros((10, v20.NUM_CHANNELS), dtype=np.float32),
               'ts': np.arange(10, dtype=np.int64) * 33, 'gt_jumps': 0, 'is_ijrc': 0}
        x, y, m, pos = v20.make_windows([rec], length=32, stride=16)
        self.assertEqual(tuple(m.shape), (1, 32, 1))
        self.assertEqual(float(m[0, :10, 0].sum()), 10.0)
        self.assertEqual(float(m[0, 10:, 0].sum()), 0.0)
        logits = torch.zeros((1, 32, 19))
        logits[0, 10:, :3] = float('nan')
        loss = v20.count_calibration_loss(logits, y, mask=m)
        self.assertTrue(torch.isfinite(loss))

    def test_overfit_one_batch_separates_positive_and_negative(self):
        torch.manual_seed(0)
        studio = v20.StudioMultiScaleGru(hidden=16)
        x = torch.zeros((2, 32, v20.NUM_CHANNELS))
        x[0, 10:15, :] = 1.5
        y = torch.zeros((2, 32, 19))
        y[0, 12, 0] = 1.0
        opt = torch.optim.AdamW(studio.parameters(), lr=1e-2)
        for _ in range(80):
            opt.zero_grad()
            loss = v20.event_peak_focal_loss(studio(x), y, gamma=1.0, pos_weight=12.0)
            loss.backward()
            opt.step()
        studio.eval()
        with torch.no_grad():
            probs = torch.sigmoid(studio(x)[..., 0])
        self.assertGreater(float(probs[0, 12]), 0.65)
        self.assertLess(float(probs[1].max()), 0.25)

    def test_shared_decoder_consensus_before_refractory_80ms(self):
        from eval_holdout import decode_session_peaks
        scores = np.zeros(20, dtype=np.float32)
        scores[6] = 0.70   # peak 1 at t=240ms (fails consensus)
        scores[8] = 0.90   # peak 2 at t=320ms (80ms later, passes consensus)
        ts = np.arange(20, dtype=np.int64) * 40
        feats = np.zeros((20, v20.NUM_CHANNELS), dtype=np.float32)
        accepted, _ = decode_session_peaks(
            scores, feats, ts, 0, 20, is_ijrc=False, threshold=0.60,
            session_consensus=True, candidate_peaks=np.array([6, 8]),
            consensus_fn=lambda win, sc, **kw: sc >= 0.85,
        )
        self.assertEqual(accepted, [8])

    def test_make_windows_masks_millisecond_negative_interval(self):
        feats = np.zeros((20, v20.NUM_CHANNELS), dtype=np.float32)
        feats[10, 0] = 0.08; feats[10, 2] = 0.08; feats[10, 3] = 0.08
        ts = np.array([16499, 16500, 16600, 16999, 17000] + [18000 + i * 33 for i in range(15)], dtype=np.int64)
        rec = {'name': 'neg_test.mp4', 'feats': feats, 'ts': ts, 'gt_jumps': 0, 'is_ijrc': 0}
        # Inject synthetic positive targets by checking direct millisecond masking
        orig = v20.build_count_calibrated_targets
        v20.build_count_calibrated_targets = lambda r: np.ones((len(r['feats']), 19), dtype=np.float32)
        try:
            _, y, _, _ = v20.make_windows([rec], length=20, stride=20,
                                          neg_intervals={'neg_test.mp4': [(16500, 17000)]})
        finally:
            v20.build_count_calibrated_targets = orig
        self.assertEqual(float(y[0, 0, 0]), 1.0)  # 16499ms (before start)
        self.assertEqual(float(y[0, 1, 0]), 0.0)  # 16500ms (inclusive start)
        self.assertEqual(float(y[0, 2, 0]), 0.0)  # 16600ms (inside)
        self.assertEqual(float(y[0, 3, 0]), 0.0)  # 16999ms (inside)
        self.assertEqual(float(y[0, 4, 0]), 1.0)  # 17000ms (exclusive end)

    def test_ijrc_alternating_step_bypasses_bilateral_hip_gate(self):
        from eval_holdout import passes_peak_consensus_gate
        win = np.zeros((11, v20.NUM_CHANNELS), dtype=np.float32)
        win[:, 15] = 0.85   # high distal confidence
        win[5, 2] = 0.04    # left ankle lifts unilaterally; hip (ch 0) & right ankle (ch 3) stay flat
        self.assertFalse(passes_peak_consensus_gate(win, 0.80, is_ijrc=False))
        self.assertTrue(passes_peak_consensus_gate(win, 0.80, is_ijrc=True))

    def test_studio_kinematic_coupling_and_se_edge_cases(self):
        studio = v20.StudioMultiScaleGru(hidden=16).eval()
        # T=1 edge case + NaN/Inf guard
        x1 = torch.full((1, 1, v20.NUM_CHANNELS), float('nan'))
        with torch.no_grad():
            out1 = studio(x1)
        self.assertEqual(tuple(out1.shape), (1, 1, 19))
        self.assertTrue(torch.isfinite(out1).all())
        # Anti-coupled knees (shuffle) must produce negative knee_anti_coupling (channel 0 of coupling)
        x_shuf = torch.zeros((1, 4, v20.NUM_CHANNELS))
        x_shuf[0, :, 5] = torch.tensor([0.0, 1.0, 2.0, 3.0])
        x_shuf[0, :, 6] = torch.tensor([3.0, 2.0, 1.0, 0.0])
        coup = studio._kinematic_coupling(x_shuf)
        self.assertLess(float(coup[0, 2, 0]), -0.5)

    def test_shuffle_veto_head_and_hard_negative_margin_loss(self):
        studio = v20.StudioMultiScaleGru(hidden=16, shuffle_veto_scale=6.0, shuffle_veto_thresh=0.35)
        x = torch.randn(2, 16, v20.NUM_CHANNELS)
        logits, shuffle_logits = studio.forward_with_shuffle(x)
        self.assertEqual(tuple(logits.shape), (2, 16, 19))
        self.assertEqual(tuple(shuffle_logits.shape), (2, 16, 1))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(shuffle_logits).all())
        hn_mask = torch.tensor([False, True])
        loss = v20.hard_negative_margin_loss(logits, hn_mask)
        self.assertTrue(torch.isfinite(loss))











    def test_bilateral_ankle_accel_phase_and_veto_grad_isolation(self):
        studio = v20.StudioMultiScaleGru(hidden=16, shuffle_veto_scale=3.0, shuffle_veto_thresh=0.50)
        # In-phase ankle accel -> positive channel 6; anti-phase -> negative channel 6
        x_jump = torch.zeros((1, 5, v20.NUM_CHANNELS))
        x_jump[0, :, 2] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
        x_jump[0, :, 3] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertGreater(float(studio._kinematic_coupling(x_jump)[0, 2, 6]), 0.5)
        x_anti = torch.zeros((1, 5, v20.NUM_CHANNELS))
        x_anti[0, :, 2] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
        x_anti[0, :, 3] = torch.tensor([0.0, 0.0, -1.0, 0.0, 0.0])
        self.assertLess(float(studio._kinematic_coupling(x_anti)[0, 2, 6]), -0.5)
        # Training mode detaches veto prob from jump logits; eval mode keeps ONNX graph connected
        studio.train()
        x = torch.randn(2, 8, v20.NUM_CHANNELS)
        logits_tr, shuf_tr = studio.forward_with_shuffle(x)
        self.assertTrue(logits_tr.requires_grad and shuf_tr.requires_grad)
        studio.eval()
        logits_ev = studio(x)
        self.assertEqual(tuple(logits_ev.shape), (2, 8, 19))



    def test_count_calibration_loss_ignores_zero_jump_windows(self):
        # All-zero targets (0-jump window) must return 0.0 with zero gradient explosion
        logits = torch.full((2, 32, 19), -3.0, requires_grad=True)
        targets = torch.zeros((2, 32, 19))
        mask = torch.ones((2, 32, 1))
        loss = v20.count_calibration_loss(logits, targets, mask=mask)
        self.assertEqual(float(loss.item()), 0.0)
        loss.backward()
        self.assertEqual(float(logits.grad.abs().max().item()), 0.0)

    def test_frame_level_hard_negative_margin_and_synthetic_hn_mask(self):
        # Mixed window: positive frames 0..7, negative interval frames 8..15
        logits = torch.full((1, 16, 19), 2.0)
        frame_hn = torch.zeros((1, 16, 1))
        frame_hn[0, 8:, 0] = 1.0
        loss = v20.hard_negative_margin_loss(logits, frame_hn)
        self.assertGreater(float(loss.item()), 0.5)
        # Positive-only frames must produce zero margin loss
        logits_clean_neg = logits.clone()
        logits_clean_neg[0, 8:, :3] = -6.0
        self.assertEqual(float(v20.hard_negative_margin_loss(logits_clean_neg, frame_hn).item()), 0.0)
        # Synthetic hard-negative augmentation must flip hn_aug to 1.0
        xb = torch.full((4, 64, v20.NUM_CHANNELS), 0.5)
        yb = torch.ones((4, 64, 19))
        fw = torch.ones((4, 64, 1))
        hn = torch.zeros((4, 64, 1))
        std = torch.full((v20.NUM_CHANNELS,), 0.1)
        _, y_aug, _, _, hn_aug = v20.apply_biomechanical_augment(
            xb, yb, is_live=False, norm_std=std, p_hard_negative=1.0, p_foot_dropout=0.0, fw=fw, hn_mask=hn
        )
        self.assertTrue(torch.all(hn_aug == 1.0).item())
        self.assertTrue(torch.all(y_aug == 0.0).item())

    def test_bilateral_target_generator_and_aux_masking(self):
        feats = np.zeros((40, v20.NUM_CHANNELS), np.float32)
        # Frame 10: unilateral single-leg spike only; Frame 25: true bilateral hip + both ankles
        feats[10, 2] = 0.8
        feats[25, 0] = 0.4
        feats[25, 2] = 0.4
        feats[25, 3] = 0.4
        y = v20.build_count_calibrated_targets(dict(feats=feats, gt_jumps=1, is_ijrc=0))
        self.assertEqual(float(y[25, 0]), 1.0)
        self.assertEqual(float(y[25, 1]), 1.0)
        self.assertEqual(float(y[25, 2]), 1.0)
        self.assertEqual(float(y[10, 0]), 0.0)
        # Inactive frames far from peak (frame 0) must keep aux channels 5, 9, 16 at 0.0
        self.assertEqual(float(y[0, 5]), 0.0)
        self.assertEqual(float(y[0, 9]), 0.0)
        self.assertEqual(float(y[0, 16]), 0.0)


    def test_hard_negative_margin_loss_penalizes_sparse_single_frame_fp_spike(self):
        # 191 silent frames (logit=-6) + 1 false-positive spike (logit=2.0) must not be diluted to ~0.002
        logits = torch.full((1, 192, 19), -6.0)
        logits[0, 50, 0] = 2.0
        hn = torch.ones((1, 192, 1))
        loss = v20.hard_negative_margin_loss(logits, hn)
        self.assertGreater(float(loss.item()), 0.35)


    def test_min_checkpoint_epoch_guards_oof_and_preserves_short_runs(self):
        self.assertEqual(v20.min_checkpoint_epoch(60, 5), 11)
        self.assertEqual(v20.min_checkpoint_epoch(120, 5), 11)
        self.assertEqual(v20.min_checkpoint_epoch(1, 5), 1)
        self.assertEqual(v20.min_checkpoint_epoch(5, 5), 5)
        self.assertEqual(v20.min_checkpoint_epoch(60, 0), 6)
        self.assertEqual(v20.min_checkpoint_epoch(55, 5, 12), 25)
        self.assertEqual(v20.min_checkpoint_epoch(45, 5, 12), 22)
        self.assertEqual(v20.min_checkpoint_epoch(10, 5, 12), 10)
        studio = v20.StudioMultiScaleGru(hidden=16)
        self.assertTrue(any(isinstance(m, torch.nn.Dropout) for m in studio.shuffle_head.modules()))


    def test_active_channel_margin_and_head_dropout(self):
        logits = torch.full((1, 16, 19), -6.0)
        logits[0, 8:, 3] = 2.0  # active_session elevated on negative frames only
        frame_hn = torch.zeros((1, 16, 1))
        frame_hn[0, 8:, 0] = 1.0
        self.assertEqual(float(v20.hard_negative_margin_loss(logits, frame_hn, channels=3).item()), 0.0)
        self.assertEqual(float(v20.hard_negative_margin_loss(logits, frame_hn, channels=4).item()), 0.0)
        studio = v20.StudioMultiScaleGru(hidden=16)
        self.assertIsInstance(studio.head_drop, torch.nn.Dropout)

    def test_head_dropout_param_and_ch19_config_wiring(self):
        studio = v20.StudioMultiScaleGru(hidden=16, head_dropout=0.25)
        self.assertAlmostEqual(float(studio.head_drop.p), 0.25, places=6)
        import json
        cfg = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        self.assertIn('p_ch19_drop', cfg['training'])
        self.assertIn('p_audio_dropout', cfg['training'])
        self.assertIn('weight_decay', cfg['training'])
        self.assertIn('head_dropout', cfg['model'])


    def test_structural_fixes_ch19_mask_local_se_focal_weights_and_ckpt_score(self):
        # 1. ONNX-embedded channel_mask zeroes ch19 identically in eval()
        studio = v20.StudioMultiScaleGru(hidden=16, mask_ch19=True).eval()
        x_a = torch.randn(1, 32, v20.NUM_CHANNELS)
        x_b = x_a.clone()
        x_b[..., 19] = 7.5
        with torch.no_grad():
            self.assertTrue(torch.allclose(studio(x_a), studio(x_b), atol=1e-6))
        # 2. Local 31-frame SE pooling works cleanly at T=1 and T=64
        with torch.no_grad():
            self.assertEqual(tuple(studio(torch.zeros(1, 1, v20.NUM_CHANNELS)).shape), (1, 1, 19))
            self.assertEqual(tuple(studio(torch.zeros(1, 64, v20.NUM_CHANNELS)).shape), (1, 64, 19))
        # 3. Channel-weighted focal loss prioritizes channel 0..2 error over aux channel 10 error
        base_logits = torch.full((1, 8, 19), -4.0)
        base_targets = torch.zeros((1, 8, 19))
        err_jump = base_logits.clone(); err_jump[0, 3, 0] = 4.0
        err_aux = base_logits.clone(); err_aux[0, 3, 10] = 4.0
        loss_jump = float(v20.event_peak_focal_loss(err_jump, base_targets, gamma=0.0).item())
        loss_aux = float(v20.event_peak_focal_loss(err_aux, base_targets, gamma=0.0).item())
        self.assertGreater(loss_jump, loss_aux * 5.0)
        # 4. checkpoint_selection_score prefers mature agg80 over undertrained early checkpoint
        early = v20.checkpoint_selection_score(val_mean=0.43, agg80=0.00, val_neg_max=0.55, val_neg_over50=0.01)
        mature = v20.checkpoint_selection_score(val_mean=0.50, agg80=0.42, val_neg_max=0.90, val_neg_over50=0.02)
        self.assertGreater(mature, early)


    def test_exp025_ch0_and_secondary_ch12_veto_and_strong_target_dice(self):
        # 1. shuffle_veto applies 1.0x veto on ch0, 0.6x secondary veto on ch1..2, and leaves ch3.. unchanged
        studio = v20.StudioMultiScaleGru(hidden=16, shuffle_veto_scale=4.0, shuffle_veto_thresh=0.0)
        with torch.no_grad():
            studio.shuffle_head[-1].bias.fill_(5.0)
        studio.eval()
        x = torch.randn(1, 16, v20.NUM_CHANNELS)
        logits_veto = studio(x)
        studio.shuffle_veto_scale = 0.0
        logits_raw = studio(x)
        ch0_drop = logits_raw[..., 0:1] - logits_veto[..., 0:1]
        ch12_drop = logits_raw[..., 1:3] - logits_veto[..., 1:3]
        self.assertTrue((ch0_drop > 1.0).all())
        self.assertTrue(torch.allclose(ch12_drop, 0.6 * ch0_drop.expand_as(ch12_drop), atol=1e-5))
        self.assertTrue(torch.allclose(logits_veto[..., 3:], logits_raw[..., 3:], atol=1e-6))
        # 2. count_calibration_loss ignores weak 0.5-only channels so standard ch1/2 have no 0.50 Dice floor
        logits = torch.zeros((1, 32, 19))
        targets = torch.zeros((1, 32, 19))
        targets[0, 10, 1] = 0.5
        targets[0, 11, 1] = 0.5
        self.assertEqual(float(v20.count_calibration_loss(logits, targets).item()), 0.0)

    def test_exp023_ch12_wrist_z_volatility_coupling(self):
        # Locked rope wrists (constant ch12) must have ~0 local volatility vs alternating free-swinging arms
        studio = v20.StudioMultiScaleGru(hidden=16).eval()
        x_rope = torch.zeros((1, 40, v20.NUM_CHANNELS))
        x_swing = torch.zeros((1, 40, v20.NUM_CHANNELS))
        x_swing[0, :, 12] = torch.tensor([(-1.0) ** i * 2.0 for i in range(40)])
        c_rope = studio._kinematic_coupling(x_rope)
        c_swing = studio._kinematic_coupling(x_swing)
        self.assertEqual(c_rope.shape[-1], 30)
        self.assertTrue(torch.isfinite(c_rope).all() and torch.isfinite(c_swing).all())
        self.assertLess(float(c_rope[0, 20, 9]), 0.05)
        self.assertGreater(float(c_swing[0, 20, 9]), 1.5)
        self.assertGreater(float(c_swing[0, 20, 8]), 3.0)

    def test_exp029_antigoodhart_checkpoint_score_rejects_overfit_late_epoch(self):
        # Balanced mid-epoch sweet spot must beat overfit late epoch (higher agg80 but worse val_loss & neg_max)
        sweet_spot = v20.checkpoint_selection_score(val_mean=0.60, agg80=0.60, val_neg_max=0.80, val_neg_over50=0.03)
        overfit_late = v20.checkpoint_selection_score(val_mean=0.85, agg80=0.95, val_neg_max=0.99, val_neg_over50=0.06)
        self.assertGreater(sweet_spot, overfit_late)
        # Capping agg80 at 0.60 means pushing agg80 from 0.60 -> 0.99 gives zero extra reward
        s_cap_lo = v20.checkpoint_selection_score(val_mean=0.60, agg80=0.60, val_neg_max=0.75, val_neg_over50=0.01)
        s_cap_hi = v20.checkpoint_selection_score(val_mean=0.60, agg80=0.99, val_neg_max=0.75, val_neg_over50=0.01)
        self.assertAlmostEqual(s_cap_lo, s_cap_hi, places=6)


    def test_exp026_studio_hidden_and_antifit_augment(self):
        # 1. Configurable studio_hidden=32 produces valid output and significantly fewer params than 48
        m32 = v20.StudioMultiScaleGru(hidden=32).eval()
        m48 = v20.StudioMultiScaleGru(hidden=48).eval()
        p32 = sum(p.numel() for p in m32.parameters())
        p48 = sum(p.numel() for p in m48.parameters())
        self.assertLess(p32, p48 * 0.60)
        x = torch.randn(2, 16, v20.NUM_CHANNELS)
        with torch.no_grad():
            self.assertEqual(tuple(m32(x).shape), (2, 16, 19))
        # 2. apply_antifit_augment is an exact no-op when disabled and masks to mean when enabled
        mean = torch.linspace(-1.0, 1.0, v20.NUM_CHANNELS)
        std = torch.full((v20.NUM_CHANNELS,), 0.5)
        xb = torch.full((2, 32, v20.NUM_CHANNELS), 3.0)
        self.assertTrue(torch.equal(v20.apply_antifit_augment(xb, mean, std, 0.0, 0.0), xb))
        torch.manual_seed(0)
        masked = v20.apply_antifit_augment(xb, mean, std, feature_noise_std=0.0, time_mask_prob=1.0, time_mask_max_len=8)
        self.assertTrue(torch.isfinite(masked).all())
        eq_mean = torch.allclose(masked[0], mean.unsqueeze(0).expand_as(masked[0]))
        self.assertFalse(eq_mean)  # not all frames masked
        row_is_mean = (masked[0] - mean.unsqueeze(0)).abs().max(dim=-1).values < 1e-6
        self.assertGreaterEqual(int(row_is_mean.sum().item()), 3)
        # 3. Edge case T=2 and Gaussian jitter stay finite
        short_out = v20.apply_antifit_augment(torch.ones(1, 2, v20.NUM_CHANNELS), mean, std, feature_noise_std=0.10, time_mask_prob=1.0)
        self.assertEqual(tuple(short_out.shape), (1, 2, v20.NUM_CHANNELS))
        self.assertTrue(torch.isfinite(short_out).all())
        # 4. active_config.json exposes studio_hidden, feature_noise_std, and time_mask_prob
        import json
        cfg = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        self.assertIn('studio_hidden', cfg['model'])
        self.assertIn('feature_noise_std', cfg['training'])
        self.assertIn('time_mask_prob', cfg['training'])

    def test_exp032_24ch_phase_coupling_hipx_elbow_and_mask(self):
        self.assertEqual(v20.NUM_CHANNELS, 24)
        studio = v20.StudioMultiScaleGru(hidden=16).eval()
        x_low = torch.zeros((1, 40, v20.NUM_CHANNELS))
        x_high = torch.zeros((1, 40, v20.NUM_CHANNELS))
        wave = torch.tensor([(-1.0) ** i * 1.5 for i in range(40)])
        x_high[0, :, 0] = wave
        x_high[0, :, 20] = wave
        x_high[0, :, 22] = 2.0
        x_high[0, :, 23] = wave
        c_low = studio._kinematic_coupling(x_low)
        c_high = studio._kinematic_coupling(x_high)
        self.assertEqual(c_low.shape[-1], 30)
        self.assertLess(float(c_low[0, 20, 11]), 0.05)
        self.assertGreater(float(c_high[0, 20, 11]), 1.0)
        self.assertGreater(float(c_high[0, 20, 10]), 2.0)
        self.assertGreater(float(c_high[0, 20, 12]), 0.90)   # wrist-to-hip phase lock
        self.assertGreater(float(c_high[0, 20, 13]), 1.50)   # ch22 hipLateralSpeed rolling mean
        self.assertGreater(float(c_high[0, 20, 14]), 1.00)   # ch23 elbowRelShoulderY rolling volatility
        # Sterile control arm: mask_wrist_y=True zeroes ch20 & ch21 identically in eval()
        ctrl_wy = v20.StudioMultiScaleGru(hidden=16, mask_wrist_y=True).eval()
        x_a = torch.randn(1, 32, v20.NUM_CHANNELS)
        x_b = x_a.clone()
        x_b[..., 20] = 2.5
        x_b[..., 21] = -2.0
        with torch.no_grad():
            self.assertTrue(torch.allclose(ctrl_wy(x_a), ctrl_wy(x_b), atol=1e-6))
        # Sterile control arm: mask_extra24=True zeroes ch22 & ch23 identically in eval()
        ctrl_ex = v20.StudioMultiScaleGru(hidden=16, mask_extra24=True).eval()
        x_c = x_a.clone()
        x_c[..., 22] = 3.0
        x_c[..., 23] = -2.5
        with torch.no_grad():
            self.assertTrue(torch.allclose(ctrl_ex(x_a), ctrl_ex(x_c), atol=1e-6))
        import json
        cfg = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        self.assertIn('p_wrist_y_drop', cfg['training'])
        self.assertIn('p_extra24_drop', cfg['training'])
        self.assertIn('ckpt_min_agg80', cfg['training'])


    def test_exp033_plv_wrist_guard_and_antifp_selector(self):
        studio = v20.StudioMultiScaleGru(hidden=16).eval()
        t_idx = torch.arange(64, dtype=torch.float32)
        sine = torch.sin(2.0 * 3.14159265 * 2.5 * t_idx / 30.0)
        x_locked = torch.zeros((1, 64, v20.NUM_CHANNELS))
        x_locked[0, :, 0] = sine
        x_locked[0, :, 20] = sine + 1.5
        c_locked = studio._kinematic_coupling(x_locked)
        self.assertEqual(c_locked.shape[-1], 30)
        self.assertTrue(torch.isfinite(c_locked).all())
        self.assertGreater(float(c_locked[0, 32, 15]), 1.2)    # wy_guard_mu tracks elevated ch20 baseline
        self.assertGreater(float(c_locked[0, 32, 16]), 0.70)   # wh_plv locks strongly to coherent oscillation
        self.assertLessEqual(float(c_locked[0, 32, 16]), 1.0)
        # Anti-FP checkpoint selector prefers mature Fold-1 epoch with ~40% lower neg_fp50 over premature epoch 15
        ep15_raw = v20.checkpoint_selection_score(val_mean=1.1224, agg80=0.40, val_neg_max=0.945, val_neg_over50=0.0388)
        ep30_mat = v20.checkpoint_selection_score(val_mean=1.3176, agg80=0.53, val_neg_max=0.982, val_neg_over50=0.0276)
        self.assertGreater(ep30_mat, ep15_raw)


    def test_exp034_rolling_rhythm_periodicity_and_short_seq_safety(self):
        # Periodic 12-frame (~2.5 Hz) oscillation on ch00 (hip) and ch20 (wrist) should score high periodicity
        t = torch.arange(80, dtype=torch.float32)
        wave = torch.sin(2.0 * math.pi * t / 12.0)
        x_per = torch.zeros(1, 80, v20.NUM_CHANNELS)
        x_per[0, :, 0] = wave
        x_per[0, :, 20] = wave
        c_per = v20.StudioMultiScaleGru._kinematic_coupling(x_per)
        self.assertEqual(c_per.shape[-1], 30)
        self.assertGreater(float(c_per[0, 40, 17]), 0.65)  # hip_per
        self.assertGreater(float(c_per[0, 40, 18]), 0.65)  # wri_per
        # Non-periodic linear drift should score low periodicity
        x_flat = torch.zeros(1, 80, v20.NUM_CHANNELS)
        x_flat[0, :, 0] = t * 0.01
        x_flat[0, :, 20] = t * 0.01
        c_flat = v20.StudioMultiScaleGru._kinematic_coupling(x_flat)
        self.assertLess(float(c_flat[0, 40, 17]), 0.20)
        self.assertLess(float(c_flat[0, 40, 18]), 0.20)
        # Short sequence (T=5 < max lag 19) must remain finite with exact shape
        x_short = torch.randn(1, 5, v20.NUM_CHANNELS)
        c_short = v20.StudioMultiScaleGru._kinematic_coupling(x_short)
        self.assertEqual(tuple(c_short.shape), (1, 5, 30))
        self.assertTrue(torch.isfinite(c_short).all())



    def test_exp035_leg_chaos_rope_contrast_foot_pitch_and_low_lift_aug(self):
        # 1. Clean rope skipping: high ch12 (+1.5), low ch18 chaos (0.0), strong ch19 (+3.0), high foot pitch (+1.2)
        x_pos = torch.zeros((1, 64, v20.NUM_CHANNELS))
        x_pos[0, :, 12] = 1.5
        x_pos[0, :, 18] = 0.0
        x_pos[0, :, 19] = 3.0
        x_pos[0, :, 8] = 1.2
        x_pos[0, :, 9] = 1.2
        c_pos = v20.StudioMultiScaleGru._kinematic_coupling(x_pos)
        self.assertEqual(c_pos.shape[-1], 30)
        self.assertTrue(torch.isfinite(c_pos).all())

        # 2. Chaotic ropeless negative: low ch12 (-1.0), oscillating ch18 chaos, zero ch19, low foot pitch (-0.5)
        t = torch.arange(64, dtype=torch.float32)
        x_neg = torch.zeros((1, 64, v20.NUM_CHANNELS))
        x_neg[0, :, 12] = -1.0
        x_neg[0, :, 18] = 1.5 + 1.5 * torch.sin(t * 1.1)
        x_neg[0, :, 19] = 0.0
        x_neg[0, :, 8] = -0.5
        x_neg[0, :, 9] = -0.5
        c_neg = v20.StudioMultiScaleGru._kinematic_coupling(x_neg)

        self.assertGreater(float(c_pos[0, 32, 19]), float(c_neg[0, 32, 19]) + 2.0)  # wz_mu (ch12)
        self.assertGreater(float(c_neg[0, 32, 20]), float(c_pos[0, 32, 20]) + 0.8)  # opt_leg_vol (ch18 chaos)
        self.assertGreater(float(c_pos[0, 32, 21]), float(c_neg[0, 32, 21]) + 2.0)  # opt_rope_leg_diff (ch19 - ch18)
        self.assertGreater(float(c_pos[0, 32, 22]), float(c_neg[0, 32, 22]) + 1.5)  # foot_pitch_mu (ch08/ch09)

        # 3. Positive-only low-lift augmentation attenuates ch0..3 on positive windows and leaves hard-neg untouched
        xb = torch.zeros((2, 64, v20.NUM_CHANNELS))
        xb[:, :, :4] = 1.0 + torch.sin(t).view(1, 64, 1)
        xb[:, :, 5:7] = 0.8 + 0.4 * torch.sin(t).view(1, 64, 1)
        xb[:, :, 19] = 2.5
        nf = torch.zeros((2, 64, 1))
        nf[1, 10:20, 0] = 1.0  # window 1 is hard negative
        out = v20.apply_low_lift_positive_augment(xb, nf, p_low_lift_aug=1.0, scale_min=0.55, scale_max=0.60)
        self.assertLess(float(out[0, :, 0].std()), float(xb[0, :, 0].std()) * 0.65)
        self.assertLess(float(out[0, :, 5].std()), float(xb[0, :, 5].std()) * 0.65)
        self.assertTrue(torch.allclose(out[0, :, 19], xb[0, :, 19]))
        self.assertTrue(torch.allclose(out[1], xb[1]))


    def test_exp036_multiscale_shuffle_tcn8_timestretch_valley_ohem(self):
        # 1. TCN uses sharp 3-branch dilations (1, 2, 4) and 1s shuffle_head accepts hidden across T=1, 12, 96
        studio = v20.StudioMultiScaleGru(hidden=48).eval()
        self.assertEqual([c.dilation[0] for c in studio.convs], [1, 2, 4])
        self.assertEqual(studio.shuffle_head[0].in_features, 48)
        with torch.no_grad():
            for t_len in (1, 12, 96):
                out, shuf = studio.forward_with_shuffle(torch.randn(1, t_len, v20.NUM_CHANNELS))
                self.assertEqual(tuple(out.shape), (1, t_len, 19))
                self.assertEqual(tuple(shuf.shape), (1, t_len, 1))
                self.assertTrue(torch.isfinite(out).all() and torch.isfinite(shuf).all())

        # 2. Positive-only time-stretch preserves >=0.8 jump peaks and leaves hard-negative windows untouched
        xb = torch.zeros((2, 64, v20.NUM_CHANNELS))
        t = torch.arange(64, dtype=torch.float32)
        xb[:, :, 0] = torch.sin(t * 0.4).unsqueeze(0)
        yb = torch.zeros((2, 64, 19))
        yb[0, 20, 0] = 1.0
        yb[0, 40, 0] = 1.0
        mb = torch.ones((2, 64, 1))
        nf = torch.zeros((2, 64, 1))
        nf[1, 10:30, 0] = 1.0
        xw, yw, mw, nfw = v20.apply_time_stretch_positive_augment(
            xb, yb, mb, nf, p_time_stretch=1.0, rate_min=1.20, rate_max=1.25
        )
        self.assertGreaterEqual(float(yw[0, :, 0].max().item()), 0.99)
        self.assertLess(float(mw[0].sum().item()), 64.0)
        self.assertTrue(torch.allclose(xw[1], xb[1]))
        self.assertTrue(torch.allclose(yw[1], yb[1]))
        self.assertTrue(torch.allclose(mw[1], mb[1]))
        self.assertTrue(torch.allclose(nfw[1], nf[1]))

        # 3. Peak-Valley Sharpening Loss boosts penalty on inter-peak valley false activations
        logits_v = torch.full((1, 20, 19), -6.0)
        targets_v = torch.zeros((1, 20, 19))
        targets_v[0, 6, 0] = 1.0
        targets_v[0, 12, 0] = 1.0
        logits_v[0, 6, 0] = 6.0
        logits_v[0, 12, 0] = 6.0
        logits_v[0, 9, 0] = 3.0  # false high probability right in the inter-peak valley
        loss_base = float(v20.event_peak_focal_loss(logits_v, targets_v, gamma=0.0, valley_weight=0.0).item())
        loss_val = float(v20.event_peak_focal_loss(logits_v, targets_v, gamma=0.0, valley_weight=1.5).item())
        self.assertGreater(loss_val, loss_base * 1.4)

        # 4. OHEM hard-negative margin loss amplifies sparse monster spikes over diluted mean
        logits_hn = torch.full((1, 64, 19), -6.0)
        logits_hn[0, 10:14, 0] = 3.0  # 4 monster spike frames out of 64
        hn_m = torch.ones((1, 64, 1))
        hn_base = float(v20.hard_negative_margin_loss(logits_hn, hn_m, ohem_top_frac=0.0).item())
        hn_ohem = float(v20.hard_negative_margin_loss(logits_hn, hn_m, ohem_top_frac=0.25).item())
        self.assertGreater(hn_ohem, hn_base)
        logits_zero = torch.full((1, 64, 19), -6.0)
        self.assertEqual(float(v20.hard_negative_margin_loss(logits_zero, hn_m, ohem_top_frac=0.25).item()), 0.0)

        # 5. Config schema wiring check (experiment-agnostic bounds so future waves tune freely)
        import json
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(int(cfg_a['model']['studio_hidden']), 32)
        for key in ('p_time_stretch', 'valley_weight', 'ohem_top_frac'):
            self.assertIn(key, cfg_a['training'])
            self.assertGreaterEqual(float(cfg_a['training'][key]), 0.0)


    def test_exp039_supcon_and_group_dro_and_config_wiring(self):
        # 1. forward_with_shuffle preserves 2-tuple default and returns h_fused on return_embed=True
        studio = v20.StudioMultiScaleGru(hidden=16)
        studio.eval()
        x = torch.randn(4, 32, v20.NUM_CHANNELS)
        out2 = studio.forward_with_shuffle(x)
        self.assertEqual(len(out2), 2)
        logits, shuf, emb = studio.forward_with_shuffle(x, return_embed=True)
        self.assertEqual(tuple(emb.shape), (4, 32, 16))
        self.assertTrue(torch.allclose(logits, out2[0]))

        # 2. SupCon handles empty/single-class/NaN safely and rewards class separation
        hn_pos_neg = torch.zeros((4, 16, 1), dtype=torch.bool)
        hn_pos_neg[2:, :, :] = True
        mask = torch.ones((4, 16, 1))
        # Well-separated vs colliding embeddings
        e_sep_data = torch.zeros((4, 16, 8))
        e_sep_data[:2, :, 0] = 1.0
        e_sep_data[2:, :, 1] = 1.0
        e_sep = e_sep_data.clone().requires_grad_(True)
        e_col = torch.ones((4, 16, 8), requires_grad=True)
        l_sep = v20.supervised_contrastive_loss(e_sep, hn_pos_neg, mask=mask, temperature=0.10)
        l_col = v20.supervised_contrastive_loss(e_col, hn_pos_neg, mask=mask, temperature=0.10)
        self.assertLess(float(l_sep.item()), float(l_col.item()))
        l_sep.backward()
        self.assertTrue(torch.isfinite(e_sep.grad).all())
        # Single-class & NaN safety
        hn_all_pos = torch.zeros((4, 16, 1), dtype=torch.bool)
        self.assertEqual(float(v20.supervised_contrastive_loss(e_sep.detach(), hn_all_pos, mask=mask).item()), 0.0)
        e_nan = e_sep.detach().clone()
        e_nan[0, 0, 0] = float('nan')
        self.assertTrue(torch.isfinite(v20.supervised_contrastive_loss(e_nan, hn_pos_neg, mask=mask)))

        # 3. Group DRO weight update upweights high-loss group and bounds batch multipliers
        dro_q = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)
        gids = torch.tensor([0, 0, 1, 2], dtype=torch.long)
        sloss = torch.tensor([0.1, 0.1, 2.5, 0.2], dtype=torch.float32)
        v20.update_group_dro_weights(dro_q, gids, sloss, eta=0.20)
        self.assertAlmostEqual(float(dro_q.sum().item()), 1.0, places=5)
        self.assertGreater(float(dro_q[1].item()), float(dro_q[0].item()))
        wb = v20.group_dro_batch_weights(dro_q, gids, min_mult=0.25, max_mult=4.0)
        self.assertAlmostEqual(float(wb.mean().item()), 1.0, places=5)
        self.assertGreater(float(wb[2].item()), float(wb[0].item()))

        # 4. event_peak_focal_loss sample_weights and return_per_sample parity
        lg = torch.randn(2, 16, 19)
        tg = torch.zeros(2, 16, 19)
        tg[0, 8, 0] = 1.0
        base_l = v20.event_peak_focal_loss(lg, tg, gamma=0.25)
        w_ones, per_s = v20.event_peak_focal_loss(
            lg, tg, gamma=0.25, sample_weights=torch.ones(2), return_per_sample=True
        )
        self.assertAlmostEqual(float(base_l.item()), float(w_ones.item()), places=5)
        self.assertEqual(tuple(per_s.shape), (2,))

        # 5. make_windows return_group_ids maps records sharing a group to the same ID
        r1 = {'name': 'a.mp4', 'feats': np.zeros((32, v20.NUM_CHANNELS), np.float32), 'gt_jumps': 0, 'is_ijrc': 0}
        r2 = {'name': 'b.mp4', 'feats': np.zeros((32, v20.NUM_CHANNELS), np.float32), 'gt_jumps': 0, 'is_ijrc': 0}
        r3 = {'name': 'c.mp4', 'feats': np.zeros((32, v20.NUM_CHANNELS), np.float32), 'gt_jumps': 0, 'is_ijrc': 0}
        gmap = {'a.mp4': 'grp_x', 'b.mp4': 'grp_x', 'c.mp4': 'grp_y'}
        _, _, _, _, out_gids = v20.make_windows([r1, r2, r3], length=32, stride=32, return_group_ids=True, groups_map=gmap)
        self.assertEqual(int(out_gids[0]), int(out_gids[1]))
        self.assertNotEqual(int(out_gids[0]), int(out_gids[2]))

        # 6. Config wiring check for Wave 5 Tier-1 controls
        import json
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        for key in ('ckpt_min_agg80', 'supcon_weight', 'supcon_temp', 'group_dro_eta'):
            self.assertIn(key, cfg_a['training'])
            self.assertGreaterEqual(float(cfg_a['training'][key]), 0.0)


    def test_exp040_swa_and_supcon_mlp_head_and_config_wiring(self):
        # 1. SupConProjectionHead maps (B, T, H) -> (B, T, proj_dim) with finite gradients and zero Studio state bloat
        proj = v20.SupConProjectionHead(in_dim=16, proj_dim=12)
        h = torch.randn(4, 24, 16, requires_grad=True)
        z = proj(h)
        self.assertEqual(tuple(z.shape), (4, 24, 12))
        hn = torch.zeros((4, 24, 1), dtype=torch.bool)
        hn[2:, :, :] = True
        sc = v20.supervised_contrastive_loss(z, hn, mask=torch.ones((4, 24, 1)), temperature=0.10)
        sc.backward()
        self.assertTrue(torch.isfinite(sc))
        self.assertTrue(torch.isfinite(h.grad).all())
        studio = v20.StudioMultiScaleGru(hidden=16)
        self.assertFalse(any('supcon' in k for k in studio.state_dict().keys()))

        # 2. update_swa_state computes exact running equal-weight average and handles int buffers safely
        s1 = {'w': torch.tensor([1.0, 2.0]), 'step': torch.tensor(1, dtype=torch.long)}
        s2 = {'w': torch.tensor([3.0, 6.0]), 'step': torch.tensor(2, dtype=torch.long)}
        s3 = {'w': torch.tensor([5.0, 10.0]), 'step': torch.tensor(3, dtype=torch.long)}
        swa = v20.update_swa_state(None, s1, 1)
        s1['w'].fill_(999.0)  # must not alias swa
        self.assertTrue(torch.allclose(swa['w'], torch.tensor([1.0, 2.0])))
        swa = v20.update_swa_state(swa, s2, 2)
        self.assertTrue(torch.allclose(swa['w'], torch.tensor([2.0, 4.0])))
        swa = v20.update_swa_state(swa, s3, 3)
        self.assertTrue(torch.allclose(swa['w'], torch.tensor([3.0, 6.0])))
        self.assertEqual(int(swa['step'].item()), 3)

        # 3. Config wiring check for Wave 6 controls
        import json
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        for key in ('ckpt_min_agg80', 'swa_start_frac', 'supcon_weight', 'supcon_temp', 'supcon_proj_dim', 'group_dro_eta'):
            self.assertIn(key, cfg_a['training'])
            self.assertGreaterEqual(float(cfg_a['training'][key]), 0.0)
        self.assertGreaterEqual(len(str(cfg_a.get('hypothesis', ''))), 25)


    def test_exp041_checkpoint_soup_low_lift_ch04_and_config_wiring(self):
        # 1. average_state_dicts computes exact equal-weight average without aliasing and guards empty list
        with self.assertRaises(ValueError):
            v20.average_state_dicts([])
        s1 = {'w': torch.tensor([1.0, 4.0]), 'n': torch.tensor(10, dtype=torch.long)}
        s2 = {'w': torch.tensor([3.0, 8.0]), 'n': torch.tensor(20, dtype=torch.long)}
        s3 = {'w': torch.tensor([5.0, 12.0]), 'n': torch.tensor(30, dtype=torch.long)}
        soup = v20.average_state_dicts([s1, s2, s3])
        s1['w'].fill_(-99.0)
        self.assertTrue(torch.allclose(soup['w'], torch.tensor([3.0, 8.0])))
        self.assertEqual(int(soup['n'].item()), 30)

        # 2. apply_low_lift_positive_augment attenuates ch04 (ankleDiffY) and honors low scale_min=0.38
        t = torch.linspace(0.0, 12.0, 64)
        xb = torch.zeros((2, 64, v20.NUM_CHANNELS))
        xb[:, :, :5] = 0.5 + torch.sin(t).view(1, 64, 1)
        xb[:, :, 5:7] = 0.8 + 0.4 * torch.sin(t).view(1, 64, 1)
        nf = torch.zeros((2, 64, 1))
        nf[1, 5:15, 0] = 1.0  # hard-negative window untouched
        out = v20.apply_low_lift_positive_augment(xb, nf, p_low_lift_aug=1.0, scale_min=0.38, scale_max=0.40)
        self.assertLess(float(out[0, :, 4].std()), float(xb[0, :, 4].std()) * 0.45)
        self.assertTrue(torch.allclose(out[1], xb[1]))

        # 3. Wave 7 config wiring check
        import json
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        for key in ('soup_top_k', 'low_lift_scale_min', 'supcon_weight', 'supcon_proj_dim'):
            self.assertIn(key, cfg_a['training'])
        self.assertGreaterEqual(int(cfg_a['training']['soup_top_k']), 0)
        self.assertGreater(float(cfg_a['training']['low_lift_scale_min']), 0.0)


    def test_exp042_exclude_ijrc_filter_and_config_wiring(self):
        records = [
            {'name': 'freestyle_a.mp4', 'is_ijrc': 0},
            {'name': 'ijrc_sprint_1.mp4', 'is_ijrc': 1},
            {'name': 'ijrc_sprint_1.mp4#mlkit', 'is_ijrc': 1},
            {'name': 'freestyle_b.mp4', 'is_ijrc': 0},
            {'name': 'legacy_no_flag.mp4'},
        ]
        # Default (exclude_ijrc=False) keeps all records for backward compatibility
        kept_default, excluded_default = v20.filter_ijrc_records(records)
        self.assertEqual(excluded_default, 0)
        self.assertEqual([r['name'] for r in kept_default], [r['name'] for r in records])

        kept_false, excluded_false = v20.filter_ijrc_records(records, exclude_ijrc=False)
        self.assertEqual(excluded_false, 0)
        self.assertEqual(len(kept_false), 5)

        # exclude_ijrc=True drops all is_ijrc==1 records and keeps all is_ijrc==0 records
        kept_true, excluded_true = v20.filter_ijrc_records(records, exclude_ijrc=True)
        self.assertEqual(excluded_true, 2)
        self.assertEqual(
            [r['name'] for r in kept_true],
            ['freestyle_a.mp4', 'freestyle_b.mp4', 'legacy_no_flag.mp4'],
        )
        self.assertTrue(all(int(r.get('is_ijrc') or 0) == 0 for r in kept_true))

        # Reviewed IJRC override must also exclude misflagged is_ijrc==0 clip and its #mlkit pair
        override_records = [
            {'name': 'freestyle_a.mp4', 'is_ijrc': 0},
            {'name': 'VID_20261130_065845_547.mp4', 'is_ijrc': 0},
            {'name': 'VID_20261130_065845_547.mp4#mlkit', 'is_ijrc': 0},
        ]
        kept_ovr_false, excl_ovr_false = v20.filter_ijrc_records(override_records, exclude_ijrc=False)
        self.assertEqual(excl_ovr_false, 0)
        self.assertEqual(len(kept_ovr_false), 3)
        kept_ovr_true, excl_ovr_true = v20.filter_ijrc_records(override_records, exclude_ijrc=True)
        self.assertEqual(excl_ovr_true, 2)
        self.assertEqual([r['name'] for r in kept_ovr_true], ['freestyle_a.mp4'])

        # Core 185 Pure Freestyle 15-clip audit: all 9 poison/edited/OOD stems (with/without .mp4 and #mlkit) must be excluded
        audited_excluded_stems = [
            'VID_20261128_045635_193',
            'VID_20261211_115858_235',
            'VID_20261123_040328_280',
            'VID_20261130_030647_646',
            'VID_20261123_040730_979',
            'VID_20261122_055205_353',
            'VID_20261123_034736_786',
            'VID_20261130_030849_399',
            'VID_20261123_041635_192',
        ]
        audited_kept_names = [
            'VID_20261207_062200_956_77jump.mp4',
            'VID_20261122_054403_520.mp4',
            'VID_20261207_063303_988_140jump.mp4',
            'VID_20261130_072347_585.mp4',
            'VID_20261123_041423_990.mp4',
            'VID_20261123_040631_603.mp4',
        ]
        audit_records = [{'name': n, 'is_ijrc': 0} for n in audited_kept_names]
        for stem in audited_excluded_stems:
            audit_records.extend([
                {'name': f'{stem}.mp4', 'is_ijrc': 0},
                {'name': f'{stem}.mp4#mlkit', 'is_ijrc': 0},
                {'name': stem, 'is_ijrc': 0},
                {'name': f'{stem}#mlkit', 'is_ijrc': 0},
            ])
        kept_audit, excl_audit = v20.filter_ijrc_records(audit_records, exclude_ijrc=True)
        self.assertEqual(excl_audit, len(audited_excluded_stems) * 4)
        self.assertEqual([r['name'] for r in kept_audit], audited_kept_names)

        # Wave 8 Pure Freestyle config schema wiring check (experiment-agnostic so future waves tune freely)
        import json
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        self.assertIn('exclude_ijrc', cfg_a['training'])
        self.assertIsInstance(cfg_a['training']['exclude_ijrc'], bool)


    def test_exp042_end_to_end_exclude_ijrc_merge_oof_and_calibrate_ai08(self):
        import io
        import json
        from contextlib import redirect_stdout
        from unittest.mock import patch

        import calibrate_ai08 as cal
        import merge_oof

        # 5 Pure Freestyle groups + 1 IJRC group (including an #mlkit duplicate and a negative interval on the IJRC video)
        def _rec(name, is_ijrc=0, gt_jumps=1):
            feats = np.zeros((20, v20.NUM_CHANNELS), dtype=np.float32)
            ts = np.arange(20, dtype=np.int64) * 33
            return {'name': name, 'feats': feats, 'ts': ts, 'gt_jumps': gt_jumps, 'is_ijrc': is_ijrc}

        all_records = [
            _rec('fs_1.mp4', is_ijrc=0, gt_jumps=1),
            _rec('fs_1.mp4#mlkit', is_ijrc=0, gt_jumps=1),
            _rec('fs_2.mp4', is_ijrc=0, gt_jumps=2),
            _rec('fs_3.mp4', is_ijrc=0, gt_jumps=1),
            _rec('fs_4.mp4', is_ijrc=0, gt_jumps=0),
            _rec('fs_5.mp4', is_ijrc=0, gt_jumps=1),
            _rec('ijrc_sprint.mp4', is_ijrc=1, gt_jumps=50),
            _rec('ijrc_sprint.mp4#mlkit', is_ijrc=1, gt_jumps=50),
        ]
        groups_rows = [
            ('fs_1.mp4', 'g1'),
            ('fs_2.mp4', 'g2'),
            ('fs_3.mp4', 'g3'),
            ('fs_4.mp4', 'g4'),
            ('fs_5.mp4', 'g5'),
            ('ijrc_sprint.mp4', 'g_ijrc'),
        ]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dataset = root / 'dataset'
            dataset.mkdir()
            (dataset / 'manifest_holdout20.tsv').write_text('h1\tholdout_only.mp4\n', encoding='utf-8')
            (dataset / 'verified_groups.csv').write_text(
                'filename,athlete_group\n' + '\n'.join(f'{n},{g}' for n, g in groups_rows) + '\n',
                encoding='utf-8',
            )
            (dataset / 'intervals.csv').write_text(
                'filename,start_ms,end_ms,label,reviewer\n'
                'fs_4.mp4,0,600,negative,unit-test\n'
                'ijrc_sprint.mp4,0,600,negative,unit-test\n',
                encoding='utf-8',
            )
            cfg_true = root / 'cfg_true.json'
            cfg_true.write_text(json.dumps({'training': {'exclude_ijrc': True}}), encoding='utf-8')
            cfg_false = root / 'cfg_false.json'
            cfg_false.write_text(json.dumps({'training': {'exclude_ijrc': False}}), encoding='utf-8')

            # 1. Verify CLI override precedence (--no-exclude-ijrc overrides config=True; --exclude-ijrc overrides config=False)
            self.assertFalse(merge_oof.resolve_exclude_ijrc(None, None))
            self.assertTrue(merge_oof.resolve_exclude_ijrc(None, cfg_true))
            self.assertFalse(merge_oof.resolve_exclude_ijrc(False, cfg_true))
            self.assertTrue(merge_oof.resolve_exclude_ijrc(True, cfg_false))
            self.assertFalse(cal.resolve_exclude_ijrc(None, None))
            self.assertTrue(cal.resolve_exclude_ijrc(None, cfg_true))
            self.assertFalse(cal.resolve_exclude_ijrc(False, cfg_true))
            self.assertTrue(cal.resolve_exclude_ijrc(True, cfg_false))

            # 2. Simulate train_v20 5-fold Pure Freestyle shards after filter_ijrc_records
            filtered_records, n_excl = v20.filter_ijrc_records(all_records, exclude_ijrc=True)
            self.assertEqual(n_excl, 2)
            groups_map = v20.load_verified_groups_map(dataset / 'verified_groups.csv')
            folds = v20.validate_training_sources(filtered_records, groups_map, dataset)
            shards_dir = root / 'shards'
            shards_dir.mkdir()
            for fold_idx, (_, val_idx) in enumerate(folds):
                shard_payload = {}
                for i in val_idx:
                    name = filtered_records[i]['name']
                    if name.endswith('#mlkit'):
                        continue
                    shard_payload[name] = np.full((len(filtered_records[i]['ts']), 19), -4.0, dtype=np.float32)
                np.savez_compressed(shards_dir / f'oof_fold_{fold_idx}.npz', **shard_payload)

            # 3. merge_oof with --config cfg_true merges Pure Freestyle shards cleanly; --no-exclude-ijrc rejects them
            merged_npz = root / 'oof_merged.npz'
            fake_features = root / 'features.jvxbin'
            fake_features.write_bytes(b'JVF8')
            with patch.object(merge_oof, 'load_features_v18', return_value=all_records):
                merge_oof.main([
                    str(fake_features), str(shards_dir), str(merged_npz),
                    '--config', str(cfg_true),
                    '--dataset-dir', str(dataset),
                ])
                with self.assertRaises(ValueError):
                    merge_oof.main([
                        str(fake_features), str(shards_dir), str(root / 'should_fail.npz'),
                        '--config', str(cfg_true),
                        '--no-exclude-ijrc',
                        '--dataset-dir', str(dataset),
                    ])

            with np.load(merged_npz) as npz:
                self.assertEqual(sorted(npz.files), ['fs_1.mp4', 'fs_2.mp4', 'fs_3.mp4', 'fs_4.mp4', 'fs_5.mp4'])

            # 4. calibrate_ai08 with --config cfg_true filters IJRC from records, groups, and negatives and logs clearly
            summary_out = root / 'ai08_summary.json'
            fake_model = root / 'model.onnx'
            fake_model.write_bytes(b'ONNX')
            buf = io.StringIO()
            with patch.object(cal, 'load_features_v18', return_value=all_records), \
                 patch.object(cal, 'apply_reviewed_zero_jump_overrides', side_effect=lambda recs: recs), \
                 patch.object(cal, 'candidate_grid', return_value=[cal.Candidate(0.5, 0.012, 0.008, 0.30, 0.0)]), \
                 redirect_stdout(buf):
                rc = cal.main([
                    '--features', str(fake_features),
                    '--model', str(fake_model),
                    '--oof-scores', str(merged_npz),
                    '--groups', str(dataset / 'verified_groups.csv'),
                    '--intervals', str(dataset / 'intervals.csv'),
                    '--config', str(cfg_true),
                    '--output', str(summary_out),
                ])
            self.assertEqual(rc, 0)
            self.assertIn('[ai08] Excluded 1 IJRC videos (is_ijrc==1); evaluating 5 Pure Freestyle videos', buf.getvalue())
            summary = json.loads(summary_out.read_text(encoding='utf-8'))
            self.assertEqual(summary['groups'], 5)
            self.assertEqual(summary['best']['aggregate']['videos'], 5)

            # 5. calibrate_ai08 with --config cfg_true --no-exclude-ijrc enforces full 6-video OOF coverage and fails
            with patch.object(cal, 'load_features_v18', return_value=all_records), \
                 patch.object(cal, 'apply_reviewed_zero_jump_overrides', side_effect=lambda recs: recs), \
                 self.assertRaisesRegex(ValueError, 'Missing out-of-fold logits'):
                cal.main([
                    '--features', str(fake_features),
                    '--model', str(fake_model),
                    '--oof-scores', str(merged_npz),
                    '--groups', str(dataset / 'verified_groups.csv'),
                    '--intervals', str(dataset / 'intervals.csv'),
                    '--config', str(cfg_true),
                    '--no-exclude-ijrc',
                    '--output', str(root / 'ai08_fail.json'),
                ])


    def test_exp043_sig10_coupling_expected_count_loss_and_config_wiring(self):
        # 1. [SIG-10] + Wave 15 30 derived channels: footPitch_LR_corr (23)..plv_wy_ank (26), stance_w_std (27), wrist_guard_high (28), wrist_at_hip (29)
        studio = v20.StudioMultiScaleGru(hidden=16).eval()
        self.assertEqual(studio.stem.in_features, v20.NUM_CHANNELS + 30)
        t = torch.arange(96, dtype=torch.float32)
        wave = torch.sin(2.0 * math.pi * t / 15.0)
        x_pos = torch.zeros((1, 96, v20.NUM_CHANNELS))
        x_pos[0, :, 0] = wave
        x_pos[0, :, 1] = wave
        x_pos[0, :, 2] = wave
        x_pos[0, :, 3] = wave
        x_pos[0, :, 8] = wave
        x_pos[0, :, 9] = wave
        x_pos[0, :, 20] = torch.sin(2.0 * math.pi * t / 15.0 + 0.5)
        c_pos = studio._kinematic_coupling(x_pos)
        self.assertEqual(tuple(c_pos.shape), (1, 96, 30))
        self.assertTrue(torch.isfinite(c_pos).all())
        self.assertGreater(float(c_pos[0, 48, 23]), 0.85)  # footPitch_LR_corr in-phase
        self.assertGreater(float(c_pos[0, 48, 24]), 0.85)  # ankle_LR_vcorr in-phase
        self.assertGreater(float(c_pos[0, 48, 25]), 0.75)  # amdf_60_360 periodic bounce
        self.assertGreater(float(c_pos[0, 48, 26]), 0.70)  # plv_wy_ank phase locked

        # Anti-phase shuffle legs & silent bounce must separate cleanly
        x_anti = torch.zeros((1, 96, v20.NUM_CHANNELS))
        x_anti[0, :, 2] = wave
        x_anti[0, :, 3] = -wave
        x_anti[0, :, 8] = wave
        x_anti[0, :, 9] = -wave
        c_anti = studio._kinematic_coupling(x_anti)
        self.assertTrue(torch.isfinite(c_anti).all())
        self.assertLess(float(c_anti[0, 48, 23]), -0.85)  # footPitch_LR_corr anti-phase
        self.assertLess(float(c_anti[0, 48, 24]), -0.85)  # ankle_LR_vcorr anti-phase
        self.assertLess(float(c_anti[0, 48, 25]), 0.05)   # amdf_60_360 silent bounce -> ~0

        # Short T=1 edge case with NaN safety
        c_t1 = studio._kinematic_coupling(torch.zeros((1, 1, v20.NUM_CHANNELS)))
        self.assertEqual(tuple(c_t1.shape), (1, 1, 30))
        self.assertTrue(torch.isfinite(c_t1).all())

        # 2. [AI-19] expected_count_loss: zero-jump gating, shift invariance, NaN safety, and monotonic count gradient
        zero_logits = torch.full((2, 32, 19), -2.0, requires_grad=True)
        zero_targets = torch.zeros((2, 32, 19))
        mask = torch.ones((2, 32, 1))
        l_zero = v20.expected_count_loss(zero_logits, zero_targets, mask=mask)
        self.assertEqual(float(l_zero.item()), 0.0)
        l_zero.backward()
        self.assertEqual(float(zero_logits.grad.abs().max().item()), 0.0)

        targets_pos = torch.zeros((1, 32, 19))
        targets_pos[0, 8, 0] = 1.0
        targets_pos[0, 16, 0] = 1.0
        logits_aligned = torch.full((1, 32, 19), -8.0)
        logits_aligned[0, 8, 0] = 8.0
        logits_aligned[0, 16, 0] = 8.0
        logits_shifted = torch.full((1, 32, 19), -8.0)
        logits_shifted[0, 10, 0] = 8.0
        logits_shifted[0, 18, 0] = 8.0
        logits_under = torch.full((1, 32, 19), -8.0, requires_grad=True)

        l_aligned = v20.expected_count_loss(logits_aligned, targets_pos, mask=torch.ones((1, 32, 1)))
        l_shifted = v20.expected_count_loss(logits_shifted, targets_pos, mask=torch.ones((1, 32, 1)))
        l_under = v20.expected_count_loss(logits_under, targets_pos, mask=torch.ones((1, 32, 1)))
        self.assertAlmostEqual(float(l_aligned.item()), float(l_shifted.item()), places=5)
        self.assertLess(float(l_aligned.item()), 0.02)
        self.assertGreater(float(l_under.item()), float(l_aligned.item()) + 0.5)
        l_under.backward()
        self.assertTrue(torch.isfinite(logits_under.grad).all())

        # NaN in padded frames ignored cleanly
        logits_nan = logits_aligned.clone()
        logits_nan[0, 24:, :3] = float('nan')
        m_pad = torch.ones((1, 32, 1))
        m_pad[0, 24:, 0] = 0.0
        self.assertTrue(torch.isfinite(v20.expected_count_loss(logits_nan, targets_pos, mask=m_pad)))

        # 3. Wave 9 Dual-Slot config schema wiring check
        import json
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        self.assertIn('expected_count_weight', cfg_a['training'])
        self.assertGreaterEqual(float(cfg_a['training']['expected_count_weight']), 0.0)
        cfg_b_path = Path('training/configs/exp043b_config.json')
        if cfg_b_path.is_file():
            cfg_b = json.loads(cfg_b_path.read_text(encoding='utf-8'))
            self.assertGreater(float(cfg_b['training']['expected_count_weight']), 0.0)
            self.assertEqual(int(cfg_b['training']['soup_top_k']), 3)


    def test_wave10_v21_glu_tcn_7lag_and_configs(self):
        """[AI-19] Verify studio_arch=v21_glu dilated GLU-TCN (d=1..16) + 7-lag periodicity and Wave 10 configs."""
        import json
        import torch

        m = v20.StudioMultiScaleGru(hidden=48, dilated_glu_tcn=True)
        self.assertEqual(len(m.convs), 5)
        self.assertEqual([c.dilation[0] for c in m.convs], [1, 2, 4, 8, 16])
        self.assertTrue(all(c.out_channels == 96 for c in m.convs))
        x = torch.randn(2, 64, v20.NUM_CHANNELS)
        logits, shuf = m.forward_with_shuffle(x)
        self.assertEqual(tuple(logits.shape), (2, 64, v20.NUM_OUTPUTS))
        self.assertEqual(tuple(shuf.shape), (2, 64, 1))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(shuf).all())

        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        cfg_b = json.loads(Path('training/configs/exp044b_config.json').read_text(encoding='utf-8'))
        self.assertIn(cfg_a['model']['studio_arch'], ('v20', 'v22_moderntcn_gru'))
        self.assertEqual(cfg_b['model']['studio_arch'], 'v21_glu')
        self.assertEqual(float(cfg_a['training']['expected_count_weight']), 0.0)
        self.assertEqual(float(cfg_b['training']['expected_count_weight']), 0.0)
        self.assertGreaterEqual(int(cfg_a['training']['soup_top_k']), 1)
        self.assertEqual(int(cfg_b['training']['soup_top_k']), 3)


    def test_wave12_gatekeeper_ssl_distill_and_configs(self):
        """Verify Wave 12 Option 1: Global Gatekeeper, Masked Motion SSL, OOF Distillation, and exp-046A/B configs."""
        import inspect
        import json

        # 1. StudioMultiScaleGru(global_gatekeeper=True): forward, negative-bias gating, T=1, and ONNX opset-17 export
        base_m = v20.StudioMultiScaleGru(hidden=48, global_gatekeeper=False).eval()
        gate_m = v20.StudioMultiScaleGru(hidden=48, global_gatekeeper=True, shuffle_veto_scale=0.0).eval()
        base_params = sum(p.numel() for p in base_m.parameters())
        gate_params = sum(p.numel() for p in gate_m.parameters())
        self.assertGreater(gate_params, base_params)
        self.assertLess(gate_params - base_params, 2500)

        x = torch.randn(2, 32, v20.NUM_CHANNELS)
        gate_m.train()
        logits_tr, shuf_tr = gate_m.forward_with_shuffle(x)
        self.assertEqual(tuple(logits_tr.shape), (2, 32, v20.NUM_OUTPUTS))
        self.assertEqual(tuple(shuf_tr.shape), (2, 32, 1))
        self.assertIsNotNone(gate_m._last_clip_gate_logit)
        self.assertEqual(tuple(gate_m._last_clip_gate_logit.shape), (2, 1))
        self.assertTrue(torch.isfinite(logits_tr).all())

        # Negative clip_gate_logit collapses ch0..2 logits down while leaving ch3.. untouched; positive gives ~0 bias
        gate_m.eval()
        with torch.no_grad():
            gate_m.clip_gate_head[-1].weight.zero_()
            gate_m.clip_gate_head[-1].bias.fill_(10.0)
            out_open = gate_m(x)
            gate_m.clip_gate_head[-1].bias.fill_(-6.0)
            out_closed = gate_m(x)
        drop_jump = out_open[..., :3] - out_closed[..., :3]
        self.assertTrue((drop_jump > 2.5).all() and (drop_jump <= 3.6).all())
        self.assertTrue(torch.allclose(out_open[..., 3:], out_closed[..., 3:], atol=1e-6))

        # T=1 edge case + ONNX opset-17 export (gate_bias_scale=1.0)
        with torch.no_grad():
            out_t1 = gate_m(torch.randn(1, 1, v20.NUM_CHANNELS))
            self.assertEqual(tuple(out_t1.shape), (1, 1, v20.NUM_OUTPUTS))
            self.assertTrue(torch.isfinite(out_t1).all())
        with tempfile.TemporaryDirectory() as d:
            onnx_path = Path(d) / 'studio_gatekeeper.onnx'
            _onnx_kw = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
            torch.onnx.export(
                gate_m, torch.zeros(1, 32, v20.NUM_CHANNELS), str(onnx_path),
                input_names=['features'], output_names=['logits'],
                dynamic_axes={'features': {1: 'seq_len'}, 'logits': {1: 'seq_len'}},
                opset_version=17, **_onnx_kw,
            )
            self.assertGreater(onnx_path.stat().st_size, 0)

        # 1b. Auxiliary-only Global Gatekeeper (gate_bias_scale=0.0): trains via _last_clip_gate_logit, zero inference veto, clean ONNX export
        aux_m = v20.StudioMultiScaleGru(hidden=48, global_gatekeeper=True, gate_bias_scale=0.0, shuffle_veto_scale=0.0)
        aux_m.train()
        logits_aux_tr, _ = aux_m.forward_with_shuffle(x)
        self.assertIsNotNone(aux_m._last_clip_gate_logit)
        self.assertEqual(tuple(aux_m._last_clip_gate_logit.shape), (2, 1))
        self.assertTrue(aux_m._last_clip_gate_logit.requires_grad)
        self.assertTrue(torch.isfinite(logits_aux_tr).all())
        aux_m.eval()
        with torch.no_grad():
            aux_m.clip_gate_head[-1].weight.zero_()
            aux_m.clip_gate_head[-1].bias.fill_(10.0)
            aux_open = aux_m(x)
            aux_m.clip_gate_head[-1].bias.fill_(-6.0)
            aux_closed = aux_m(x)
        self.assertTrue(torch.allclose(aux_open, aux_closed, atol=1e-6))
        with tempfile.TemporaryDirectory() as d:
            onnx_aux_path = Path(d) / 'studio_auxgate.onnx'
            _onnx_kw = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
            torch.onnx.export(
                aux_m, torch.zeros(1, 32, v20.NUM_CHANNELS), str(onnx_aux_path),
                input_names=['features'], output_names=['logits'],
                dynamic_axes={'features': {1: 'seq_len'}, 'logits': {1: 'seq_len'}},
                opset_version=17, **_onnx_kw,
            )
            self.assertGreater(onnx_aux_path.stat().st_size, 0)

        # 2. run_masked_motion_ssl_pretrain: updates encoder weights, keeps state_dict clean, guards epochs=0 & mask_ch19
        ssl_m = v20.StudioMultiScaleGru(hidden=16, mask_ch19=True)
        orig_keys = set(ssl_m.state_dict().keys())
        w_before = ssl_m.stem.weight.detach().clone()
        xs = torch.randn(4, 48, v20.NUM_CHANNELS)
        ms = torch.ones(4, 48, 1)
        loader = [(xs, ms)]
        self.assertEqual(
            v20.run_masked_motion_ssl_pretrain(ssl_m, loader, 'cpu', epochs=0, mask_ratio=0.30, lr=1e-3, weight_decay=1e-2),
            0.0,
        )
        mse = v20.run_masked_motion_ssl_pretrain(
            ssl_m, loader, 'cpu', epochs=2, mask_ratio=0.30, lr=1e-3, weight_decay=1e-2, mask_ch19=True,
        )
        self.assertTrue(math.isfinite(mse) and mse > 0.0)
        self.assertEqual(set(ssl_m.state_dict().keys()), orig_keys)
        self.assertFalse(torch.allclose(w_before, ssl_m.stem.weight.detach()))

        # 3. distillation_loss: zero on matched logits, positive on mismatch, finite gradients, NaN/mask safety
        s_match = torch.full((2, 16, v20.NUM_OUTPUTS), 2.0, requires_grad=True)
        tp_match = torch.sigmoid(s_match.detach())
        tm_all = torch.ones((2, 16, 1))
        m_all = torch.ones((2, 16, 1))
        d_zero = v20.distillation_loss(s_match, tp_match, mask=m_all, temperature=2.0, teacher_mask=tm_all)
        self.assertLess(float(d_zero.item()), 1e-4)

        s_mis = torch.full((2, 16, v20.NUM_OUTPUTS), -3.0, requires_grad=True)
        d_pos = v20.distillation_loss(s_mis, tp_match, mask=m_all, temperature=2.0, teacher_mask=tm_all)
        self.assertGreater(float(d_pos.item()), 0.5)
        d_pos.backward()
        self.assertTrue(torch.isfinite(s_mis.grad).all())

        # Absent teacher mask or NaN teacher probs safely return 0.0 / finite loss
        d_empty = v20.distillation_loss(s_mis.detach(), tp_match, mask=m_all, temperature=2.0, teacher_mask=torch.zeros((2, 16, 1)))
        self.assertEqual(float(d_empty.item()), 0.0)
        tp_nan = tp_match.clone()
        tp_nan[0, 0, 0] = float('nan')
        self.assertTrue(torch.isfinite(v20.distillation_loss(s_mis.detach(), tp_nan, mask=m_all, temperature=2.0, teacher_mask=tm_all)))

        # 4. Active config exposes Wave 12+ gatekeeper, SSL, and distillation keys
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        for key in ('global_gatekeeper', 'clip_gate_weight', 'gate_bias_scale'):
            self.assertIn(key, cfg_a['model'])
        for key in ('ssl_pretrain_epochs', 'ssl_mask_ratio', 'distill_alpha', 'distill_temp', 'exclude_ijrc'):
            self.assertIn(key, cfg_a['training'])


    def test_wave15_derived_lenses30_swa_bypass_ch19_active_and_configs(self):
        """Verify Wave 15: 30 derived lenses, swa_start_frac=0.0 clean bypass, p_ch19_drop=0.0 active ch19, and exp-049A/B configs."""
        import io
        import json
        from contextlib import redirect_stdout

        # 1. 30 derived lenses: stance_w_std (27), wrist_guard_high (28), wrist_at_hip (29)
        studio = v20.StudioMultiScaleGru(hidden=16, mask_ch19=False).eval()
        self.assertEqual(studio.stem.in_features, v20.NUM_CHANNELS + 30)
        self.assertAlmostEqual(float(studio.channel_mask[19].item()), 1.0, places=6)

        t = torch.arange(64, dtype=torch.float32)
        # Wide oscillating stance (ch19) + high boxing guard (ch20=1.5)
        x_box = torch.zeros((1, 64, v20.NUM_CHANNELS))
        x_box[0, :, 19] = 1.0 + 1.5 * torch.sin(2.0 * math.pi * t / 12.0)
        x_box[0, :, 20] = 1.5
        c_box = studio._kinematic_coupling(x_box)
        self.assertEqual(tuple(c_box.shape), (1, 64, 30))
        self.assertTrue(torch.isfinite(c_box).all())
        self.assertGreater(float(c_box[0, 32, 27]), 0.85)   # stance_w_std high on oscillating stance
        self.assertGreater(float(c_box[0, 32, 28]), 0.95)   # wrist_guard_high ~1.0 when ch20=1.5
        self.assertLess(float(c_box[0, 32, 29]), 0.05)      # wrist_at_hip ~0.0 when ch20=1.5

        # Tight constant stance (ch19=0.2) + hip-parked wrists (z-scored ch20=-0.675 == physical 0.10)
        x_rope = torch.zeros((1, 64, v20.NUM_CHANNELS))
        x_rope[0, :, 19] = 0.2
        x_rope[0, :, 20] = -0.675
        c_rope = studio._kinematic_coupling(x_rope)
        self.assertLess(float(c_rope[0, 32, 27]), 0.02)     # stance_w_std ~0 on constant stance
        self.assertLess(float(c_rope[0, 32, 28]), 0.05)     # wrist_guard_high ~0 when ch20_z=-0.675
        self.assertGreater(float(c_rope[0, 32, 29]), 0.95)  # wrist_at_hip ~1.0 when ch20_z=-0.675

        # T=1 edge case safety
        c_t1 = studio._kinematic_coupling(torch.zeros((1, 1, v20.NUM_CHANNELS)))
        self.assertEqual(tuple(c_t1.shape), (1, 1, 30))
        self.assertTrue(torch.isfinite(c_t1).all())

        # 2. p_ch19_drop=0.0 keeps ch19 100% active (mask_ch19=False and output sensitive to ch19)
        x_a = torch.randn(1, 32, v20.NUM_CHANNELS)
        x_b = x_a.clone()
        x_b[..., 19] = x_a[..., 19] + 3.0
        with torch.no_grad():
            self.assertFalse(torch.allclose(studio(x_a), studio(x_b), atol=1e-5))

        # 3. swa_start_frac=0.0 and >=1.0 cleanly disable SWA in both OOF and refit_studio
        rec_pos = {
            'name': 'pos_swa.mp4',
            'feats': np.random.default_rng(7).normal(0.0, 0.5, (48, v20.NUM_CHANNELS)).astype(np.float32),
            'ts': np.arange(48, dtype=np.int64) * 33,
            'gt_jumps': 2,
            'is_ijrc': 0,
        }
        rec_neg = {
            'name': 'neg_swa.mp4',
            'feats': np.random.default_rng(8).normal(0.0, 0.5, (48, v20.NUM_CHANNELS)).astype(np.float32),
            'ts': np.arange(48, dtype=np.int64) * 33,
            'gt_jumps': 0,
            'is_ijrc': 0,
        }
        for swa_val in (0.0, 1.0):
            buf_refit = io.StringIO()
            with redirect_stdout(buf_refit):
                _, st_refit, _, _ = v20.train(
                    [rec_pos, rec_neg], epochs=2, batch_size=2, device='cpu',
                    val_records=None, studio_only=True, studio_hidden=16,
                    p_ch19_drop=0.0, swa_start_frac=swa_val, soup_top_k=3,
                )
            self.assertIsNotNone(st_refit)
            self.assertAlmostEqual(float(st_refit.channel_mask[19].item()), 1.0, places=6)
            self.assertNotIn('SWA', buf_refit.getvalue())

            buf_oof = io.StringIO()
            with redirect_stdout(buf_oof):
                _, st_oof, _, _ = v20.train(
                    [rec_pos, rec_neg], epochs=2, batch_size=2, device='cpu',
                    val_records=[rec_pos, rec_neg], studio_only=True, studio_hidden=16,
                    p_ch19_drop=0.0, swa_start_frac=swa_val, soup_top_k=3,
                )
            self.assertIsNotNone(st_oof)
            self.assertNotIn('SWA', buf_oof.getvalue())

        # 4. Wave 15 archived Slot B config + forward-compatible active_config.json invariants
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        cfg_b = json.loads(Path('training/configs/exp049b_config.json').read_text(encoding='utf-8'))
        self.assertEqual(cfg_b['parent_run_id'], 'kaggle-gpu-20261213-121404')
        self.assertAlmostEqual(float(cfg_b['model']['gate_bias_scale']), 0.25, places=6)
        self.assertAlmostEqual(float(cfg_b['model']['margin_weight']), 4.2, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['hard_neg_mult']), 4.2, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['expected_count_weight']), 0.10, places=6)
        self.assertEqual(int(cfg_b['training']['soup_top_k']), 3)
        self.assertAlmostEqual(float(cfg_a['model']['gate_bias_scale']), 0.0, places=6)
        self.assertGreaterEqual(int(cfg_a['training']['soup_top_k']), 1)
        for cfg in (cfg_a, cfg_b):
            self.assertAlmostEqual(float(cfg['training']['p_ch19_drop']), 0.0, places=6)
            self.assertAlmostEqual(float(cfg['training']['swa_start_frac']), 0.0, places=6)
            self.assertTrue(bool(cfg['model']['global_gatekeeper']))
            self.assertAlmostEqual(float(cfg['model']['clip_gate_weight']), 0.35, places=6)
            if cfg is cfg_b:
                self.assertEqual(int(cfg['training']['ssl_pretrain_epochs']), 25)
            else:
                self.assertGreaterEqual(int(cfg['training']['ssl_pretrain_epochs']), 0)
            self.assertAlmostEqual(float(cfg['training']['distill_alpha']), 0.30, places=6)
            self.assertTrue(bool(cfg['training']['exclude_ijrc']))
            self.assertGreaterEqual(len(str(cfg.get('hypothesis', ''))), 25)

    def test_stage4_jgt_npz_loading_resampling_and_holdout_guard(self):
        dataset_dir = Path('training/dataset')
        holdout_lines = [
            ln.strip() for ln in (dataset_dir / 'manifest_holdout20.tsv').read_text(encoding='utf-8').splitlines()
            if ln.strip()
        ]
        holdout_stem = Path(holdout_lines[0].split('\t')[0]).stem

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Valid synthetic JGT-v12.1A archive testing both jumps/frame and jumps/sec auto-detection
            t_len = 300
            rate_pf = np.full(t_len, 30.0 / t_len, dtype=np.float16)     # sum ~= 30.0 (jumps/frame)
            rate_ps = np.full(t_len, 20.0 * 30.0 / t_len, dtype=np.float16)  # sum/30 ~= 20.0 (jumps/sec)
            amask = np.ones(t_len, dtype=np.uint8)
            amask[:30] = 0
            ss_gate = np.ones(t_len, dtype=np.float16)
            ss_gate[60:90] = np.float16(0.15)
            good_npz = td_p / 'jgt_v12_oof_30hz_distill.npz'
            np.savez_compressed(
                good_npz,
                stems=np.array(['SYNTH_POS_A', 'SYNTH_POS_B']),
                gt_counts=np.array([30, 20], dtype=np.int32),
                pred_counts_vis=np.array([30.2, 20.1], dtype=np.float32),
                pred_counts_5050=np.array([29.8, 19.9], dtype=np.float32),
                stage0_probs=np.array([0.96, 0.72], dtype=np.float32),
                vis_weight_yl=np.array([0.55, 0.50], dtype=np.float32),
                trick_names=np.array([f'TRICK_{i}' for i in range(10)]),
                rate_SYNTH_POS_A=rate_pf,
                amask_SYNTH_POS_A=amask,
                trick_id_SYNTH_POS_A=np.zeros(t_len, dtype=np.int8),
                trick_conf_SYNTH_POS_A=np.full(t_len, 0.9, dtype=np.float16),
                alt_harm_SYNTH_POS_A=np.zeros(t_len, dtype=np.float16),
                ss_gate_SYNTH_POS_A=ss_gate,
                rate_SYNTH_POS_B=rate_ps,
                amask_SYNTH_POS_B=np.ones(t_len, dtype=np.uint8),
                ss_gate_SYNTH_POS_B=np.ones(t_len, dtype=np.float16),
            )

            jgt_map = v20.load_jgt_distill_npz(good_npz, dataset_dir, tier1_boost=1.35)
            self.assertIn('SYNTH_POS_A', jgt_map)
            self.assertIn('SYNTH_POS_B', jgt_map)
            self.assertAlmostEqual(jgt_map['SYNTH_POS_A']['weight'], 1.35, places=5)
            self.assertAlmostEqual(jgt_map['SYNTH_POS_B']['weight'], 1.00, places=5)
            self.assertAlmostEqual(float(jgt_map['SYNTH_POS_A']['rate'].sum()), 30.0, delta=0.25)
            self.assertAlmostEqual(float(jgt_map['SYNTH_POS_B']['rate'].sum()), 20.0, delta=0.25)

            # Resampling 300 -> 600 frames must conserve total jump integral mass
            r_600, a_600, s_600 = v20.align_jgt_teacher_to_record(jgt_map['SYNTH_POS_A'], 600)
            self.assertEqual(r_600.shape, (600,))
            self.assertEqual(a_600.shape, (600,))
            self.assertEqual(s_600.shape, (600,))
            self.assertAlmostEqual(float(r_600.sum()), float(jgt_map['SYNTH_POS_A']['rate'].sum()), places=3)
            self.assertLess(float(a_600[:40].mean()), 0.25)
            self.assertLess(float(s_600[130:170].mean()), 0.30)

            # 2. Hold-out stem overlap guard MUST raise ValueError immediately
            leak_npz = td_p / 'leak_teacher.npz'
            np.savez_compressed(
                leak_npz,
                stems=np.array(['SYNTH_POS_A', holdout_stem]),
                **{f'rate_{holdout_stem}': np.zeros(60, dtype=np.float16)},
                rate_SYNTH_POS_A=rate_pf,
            )
            with self.assertRaises(ValueError):
                v20.load_jgt_distill_npz(leak_npz, dataset_dir)

    def test_stage4_jgt_zero_contamination_on_negatives_and_forbidden_spans(self):
        t_len = 192
        ts = np.arange(t_len, dtype=np.int64) * 33
        feats = np.zeros((t_len, v20.NUM_CHANNELS), dtype=np.float32)
        feats[:, 0] = 0.08 * np.sin(np.linspace(0, 12 * np.pi, t_len))
        rec_pos = {'name': 'SYNTH_POS_A.mp4', 'gt_jumps': 12, 'is_ijrc': 0, 'ts': ts, 'feats': feats.copy()}
        rec_pos_ml = {'name': 'SYNTH_POS_A.mp4#mlkit', 'gt_jumps': 12, 'is_ijrc': 0, 'ts': ts, 'feats': feats.copy()}
        rec_neg = {'name': 'SYNTH_HARD_NEG.mp4', 'gt_jumps': 0, 'is_ijrc': 0, 'ts': ts, 'feats': feats.copy()}

        # Deliberately include the negative stem in jgt_map to verify strict zero-contamination guard
        jgt_map = {
            'SYNTH_POS_A': {
                'rate': np.full(t_len, 12.0 / t_len, dtype=np.float32),
                'amask': np.ones(t_len, dtype=np.float32),
                'ss_gate': np.ones(t_len, dtype=np.float32),
                'weight': 1.35,
            },
            'SYNTH_HARD_NEG': {
                'rate': np.full(t_len, 0.20, dtype=np.float32),
                'amask': np.ones(t_len, dtype=np.float32),
                'ss_gate': np.ones(t_len, dtype=np.float32),
                'weight': 1.50,
            },
        }
        neg_intervals = {'SYNTH_POS_A.mp4': [(0, 1000)]}
        res = v20.make_windows(
            [rec_pos, rec_pos_ml, rec_neg], length=192, stride=192,
            neg_intervals=neg_intervals, return_hard_neg=True, return_neg_frame_mask=True,
            jgt_distill_map=jgt_map, return_jgt_targets=True,
        )
        jgt_targets = res[-1]
        self.assertEqual(jgt_targets.shape, (3, 192, 4))
        # Positive record: forbidden frames [0..30] have jgt_weight == 0; remaining active frames == 1.35
        forb_mask = ts < 1000
        self.assertEqual(float(jgt_targets[0, forb_mask, 3].abs().max().item()), 0.0)
        self.assertAlmostEqual(float(jgt_targets[0, ~forb_mask, 3].mean().item()), 1.35, places=5)
        # Dual-backbone #mlkit twin also inherits aligned positive Teacher targets
        self.assertAlmostEqual(float(jgt_targets[1, ~forb_mask, 3].mean().item()), 1.35, places=5)
        # Negative video MUST strictly have teacher_mask == 0 across ALL frames
        self.assertEqual(float(jgt_targets[2, :, 3].abs().max().item()), 0.0)

        # Defense-in-depth inside jgt_30hz_distillation_loss when frame_hn is True everywhere
        logits = torch.randn(2, 64, 4, requires_grad=True)
        jt_full = torch.ones(2, 64, 4)
        hn_all = torch.ones(2, 64, 1, dtype=torch.bool)
        zero_l = v20.jgt_30hz_distillation_loss(logits, jt_full, frame_hn=hn_all)
        self.assertEqual(float(zero_l.item()), 0.0)

    def test_stage4_jgt_and_neg_lse_losses_gradients_and_edge_cases(self):
        # 1. JGT 30Hz distillation loss: finite & non-zero gradients across rate, amask, and ss_gate
        logits = torch.zeros(2, 96, 4, requires_grad=True)
        jt = torch.zeros(2, 96, 4)
        jt[:, :, 0] = 0.08          # teacher jump rate (~2.4 jumps/sec)
        jt[:, :, 1] = 1.0           # active
        jt[:, :24, 1] = 0.0         # walk-up pause (amask==0)
        jt[:, :, 2] = 1.0           # normal jump
        jt[:, 48:72, 2] = 0.10      # planted-foot side-swing (ss_gate < 0.70)
        jt[:, :, 3] = 1.35          # teacher weight
        loss = v20.jgt_30hz_distillation_loss(logits, jt, mask=torch.ones(2, 96, 1))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertGreater(float(logits.grad[..., 0].abs().sum().item()), 0.0)
        self.assertGreater(float(logits.grad[..., 3].abs().sum().item()), 0.0)

        # Edge cases: T=0, short clip T=4, all-zero amask, NaN/Inf inputs
        for shape, amask_val in [((2, 0, 4), 1.0), ((2, 4, 4), 1.0), ((2, 32, 4), 0.0)]:
            lg = torch.zeros(shape, requires_grad=True)
            j_edge = torch.ones(shape)
            if shape[1] > 0:
                j_edge[..., 0] = 0.05
                j_edge[..., 1] = amask_val
                j_edge[..., 2] = 0.5
            l_edge = v20.jgt_30hz_distillation_loss(lg, j_edge)
            self.assertTrue(torch.isfinite(l_edge).item())
            l_edge.backward()
            self.assertTrue(torch.isfinite(lg.grad).all().item())

        lg_nan = torch.zeros(1, 32, 4, requires_grad=True)
        j_nan = torch.ones(1, 32, 4)
        j_nan[0, 5, 0] = float('nan')
        l_nan = v20.jgt_30hz_distillation_loss(lg_nan, j_nan)
        self.assertTrue(torch.isfinite(l_nan).item())
        l_nan.backward()
        self.assertTrue(torch.isfinite(lg_nan.grad).all().item())

        # 2. Pillar 2 hard_negative_lse_burst_loss: non-vanishing gradient on saturated spikes & ch3 untouched
        z_sat_lse = torch.full((2, 64, 4), -3.0)
        z_sat_lse[:, 10:16, 0] = 4.0  # confident saturated false-positive burst
        z_sat_lse.requires_grad_(True)
        hn_mask = torch.ones(2, 64, 1, dtype=torch.bool)
        lse_val = v20.hard_negative_lse_burst_loss(z_sat_lse, hn_mask, channels=3)
        self.assertTrue(torch.isfinite(lse_val).item())
        self.assertGreater(float(lse_val.item()), 0.5)
        lse_val.backward()
        self.assertTrue(torch.isfinite(z_sat_lse.grad).all().item())
        self.assertEqual(float(z_sat_lse.grad[..., 3].abs().max().item()), 0.0)
        lse_spike_grad = float(z_sat_lse.grad[:, 10:16, 0].abs().mean().item())

        z_sat_mse = z_sat_lse.detach().clone().requires_grad_(True)
        mse_val = v20.hard_negative_margin_loss(z_sat_mse, hn_mask, channels=3)
        mse_val.backward()
        mse_spike_grad = float(z_sat_mse.grad[:, 10:16, 0].abs().mean().item())
        self.assertGreater(lse_spike_grad, 10.0 * mse_spike_grad)

        # Edge case T=0
        z_empty = torch.zeros(2, 0, 4, requires_grad=True)
        lse_empty = v20.hard_negative_lse_burst_loss(z_empty, torch.ones(2, 0, 1, dtype=torch.bool))
        self.assertEqual(float(lse_empty.item()), 0.0)

    def test_stage4_end_to_end_train_export_and_kaggle_wiring(self):
        import json
        import export_and_verify as ev
        import termux_exp_go as ego
        import termux_kaggle_watch as tkw

        rng = np.random.default_rng(7)
        t_len = 192
        ts = np.arange(t_len, dtype=np.int64) * 33
        pos_feats = rng.normal(0.0, 0.25, size=(t_len, v20.NUM_CHANNELS)).astype(np.float32)
        pos_feats[:, 0] = 0.09 * np.sin(np.linspace(0, 16 * np.pi, t_len))
        neg_feats = rng.normal(0.0, 0.25, size=(t_len, v20.NUM_CHANNELS)).astype(np.float32)
        rec_pos = {'name': 'SYNTH_POS_A.mp4', 'gt_jumps': 10, 'is_ijrc': 0, 'ts': ts, 'feats': pos_feats}
        rec_neg = {'name': 'SYNTH_NEG_A.mp4', 'gt_jumps': 0, 'is_ijrc': 0, 'ts': ts, 'feats': neg_feats}
        jgt_map = {
            'SYNTH_POS_A': {
                'rate': np.full(t_len, 10.0 / t_len, dtype=np.float32),
                'amask': np.ones(t_len, dtype=np.float32),
                'ss_gate': np.ones(t_len, dtype=np.float32),
                'weight': 1.35,
            },
        }
        live, studio, mean, std = v20.train(
            [rec_pos, rec_neg], epochs=2, batch_size=2, device='cpu',
            studio_hidden=16, p_ch19_drop=0.0, global_gatekeeper=True, gate_bias_scale=0.0,
            jgt_distill_map=jgt_map, jgt_distill_weight=0.5,
            jgt_distill_amask_weight=0.35, jgt_distill_ss_veto_weight=0.45,
            neg_lse_weight=0.30, shuf_fp_boost=4.0, p_time_stretch=0.5,
        )
        self.assertIsNotNone(live)
        self.assertIsNotNone(studio)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            v20.export_jvx9(live, mean, std, td_p / 'live_causal_v20.jvxmodel')
            import inspect
            _onnx_kw = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
            torch.onnx.export(
                studio, torch.zeros(1, 64, v20.NUM_CHANNELS), str(td_p / 'studio_temporal_v20.onnx'),
                input_names=['features'], output_names=['logits'],
                dynamic_axes={'features': {1: 'seq_len'}, 'logits': {1: 'seq_len'}}, opset_version=17, **_onnx_kw
            )
            sample_f = pos_feats[:64]
            with torch.no_grad():
                g_logits = studio(torch.from_numpy(sample_f[None, :, :]))[0].numpy().astype(np.float32)
                g_probs = 1.0 / (1.0 + np.exp(-np.clip(g_logits, -16.0, 16.0)))
            golden_p = td_p / 'golden_vectors_v20.json'
            golden_p.write_text(
                json.dumps({'source_video': 'SYNTH_POS_A.mp4', 'raw_features': sample_f.tolist(), 'studio_onnx_probs': g_probs.tolist()}),
                encoding='utf-8',
            )
            ev.verify_v20(td_p, golden_p)

        # Verify every code cell of Jumpvex_v20_Kaggle_GPU_Retrain.ipynb compiles & mounts JGT Teacher
        nb_path = Path('training/Jumpvex_v20_Kaggle_GPU_Retrain.ipynb')
        nb = json.loads(nb_path.read_text(encoding='utf-8'))
        all_code = []
        for idx, cell in enumerate(nb['cells']):
            src = ''.join(cell['source'])
            self.assertTrue(all(ord(ch) < 128 for ch in src), f'Non-ASCII character in notebook cell {idx}')
            if cell['cell_type'] == 'code':
                compile(src, f'<cell_{idx}>', 'exec')
                all_code.append(src)
        joined_nb = '\n'.join(all_code)
        self.assertIn('--jgt-distill-npz', joined_nb)
        self.assertIn('jgt_v12_oof_30hz_distill.npz', joined_nb)

        # Verify Kaggle launchers mount JGT-v12.1A kernelDataSources and lock machineShape='Gpu'
        payload = json.loads(ego.build_kaggle_push_payload('iganramdani', 'slot-a', 'Title A', '{}').decode('utf-8'))
        self.assertEqual(payload['machineShape'], 'Gpu')
        self.assertIn('iganramdani/jumpvex-global-teacher-v12a-murni', payload['kernelDataSources'])
        self.assertIn('iganramdani/jumpvex-global-teacher-v12a-murni', tkw.DEFAULT_KERNEL_DATA_SOURCES)

        # Verify Stage 4 Dual-Slot configs (Slot A control + Slot B challenger)
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        cfg_b = json.loads(Path('training/configs/exp054b_config.json').read_text(encoding='utf-8'))
        self.assertGreater(float(cfg_a['training']['jgt_distill_weight']), 0.0)
        self.assertGreaterEqual(float(cfg_a['training']['neg_lse_weight']), 0.0)
        self.assertGreater(float(cfg_b['training']['jgt_distill_weight']), 0.0)
        self.assertGreater(float(cfg_b['training']['neg_lse_weight']), 0.0)
        self.assertEqual(float(cfg_b['training']['shuf_fp_boost']), 0.0)
        self.assertIn(cfg_a['model']['studio_arch'], ('v20', 'v22_moderntcn_gru'))
        self.assertEqual(cfg_b['model']['studio_arch'], 'v20')
        for cfg in (cfg_a, cfg_b):
            self.assertEqual(float(cfg['model']['gate_bias_scale']), 0.0)
            self.assertEqual(int(cfg['training']['soup_top_k']), 1)
            self.assertEqual(float(cfg['training']['p_ch19_drop']), 0.0)


    def test_exp056_dot_stem_normalization_absent_amask_guard_and_vectorized_lse(self):
        # 1. Bug #1: dot-containing stems (SnapVideo.app_*, SaveInta.com_*) must NOT collide
        self.assertEqual(
            v20.normalize_video_stem('SnapVideo.app_AQMYu4Zhs2.mp4'),
            'SnapVideo.app_AQMYu4Zhs2',
        )
        self.assertEqual(
            v20.normalize_video_stem('SnapVideo.app_AQMqPW4-gO'),
            'SnapVideo.app_AQMqPW4-gO',
        )
        self.assertNotEqual(
            v20.normalize_video_stem('SnapVideo.app_A'),
            v20.normalize_video_stem('SnapVideo.app_B'),
        )
        self.assertEqual(
            v20.normalize_video_stem('SaveInta.com_XYZ.MOV'),
            'SaveInta.com_XYZ',
        )

        # 2. Bug #2: NPZ without amask_*/ss_gate_* must produce sentinel < 0 and ZERO amask/ss_veto loss
        with tempfile.TemporaryDirectory() as td:
            npz_p = Path(td) / 'no_amask.npz'
            t_len = 90
            np.savez_compressed(
                npz_p,
                stems=np.array(['SnapVideo.app_A', 'SnapVideo.app_B']),
                gt_counts=np.array([15, 20], dtype=np.int32),
                pred_counts_vis=np.array([15.0, 20.0], dtype=np.float32),
                stage0_probs=np.array([0.92, 0.90], dtype=np.float32),
                **{
                    'rate_SnapVideo.app_A': np.full(t_len, 15.0 / t_len, dtype=np.float16),
                    'rate_SnapVideo.app_B': np.full(t_len, 20.0 / t_len, dtype=np.float16),
                },
            )
            jgt_map = v20.load_jgt_distill_npz(npz_p, Path('training/dataset'))
            self.assertIn('SnapVideo.app_A', jgt_map)
            self.assertIn('SnapVideo.app_B', jgt_map)
            self.assertFalse(jgt_map['SnapVideo.app_A']['has_amask'])
            self.assertFalse(jgt_map['SnapVideo.app_A']['has_ss_gate'])
            r, a, s = v20.align_jgt_teacher_to_record(jgt_map['SnapVideo.app_A'], 120)
            self.assertTrue(np.all(a < 0.0))
            self.assertTrue(np.all(s < 0.0))
            logits = torch.zeros(1, 120, 4, requires_grad=True)
            jt = torch.tensor(np.stack([r, a, s, np.ones(120, dtype=np.float32)], axis=-1)[None, ...])
            zero_am = v20.jgt_30hz_distillation_loss(
                logits, jt, rate_weight=0.0, amask_weight=1.0, ss_veto_weight=1.0,
            )
            self.assertEqual(float(zero_am.item()), 0.0)

        # 3. Bug #3: Vectorized hard_negative_lse_burst_loss matches reference per-window math
        torch.manual_seed(7)
        logits = torch.randn(4, 60, 4, requires_grad=True)
        hn_mask = torch.zeros(4, 60, dtype=torch.bool)
        hn_mask[0, :20] = True
        hn_mask[1, 10:55] = True
        hn_mask[3, :] = True
        loss_vec = v20.hard_negative_lse_burst_loss(
            logits, hn_mask, beta=4.0, logit_margin=-2.45, topk_frac=0.10,
        )
        # Reference calculation
        ref_terms = []
        ev = logits[..., :3].detach()
        for bi in (0, 1, 3):
            z = ev[bi][hn_mask[bi]]
            k = max(1, min(int(z.shape[0]), int(round(int(z.shape[0]) * 0.10))))
            zt = torch.topk(z, k=k, dim=0, largest=True).values
            zm = zt.max(dim=0, keepdim=True).values
            lse_k = zm.squeeze(0) + torch.log(torch.exp((4.0 * (zt - zm)).clamp(-40.0, 0.0)).mean(dim=0).clamp(min=1e-8)) / 4.0
            ref_terms.append(0.65 * (0.25 * torch.nn.functional.softplus(lse_k + 2.45).pow(2).mean()) + 0.35 * torch.nn.functional.softplus(zt).mean())
        loss_ref = torch.stack(ref_terms).mean()
        self.assertAlmostEqual(float(loss_vec.item()), float(loss_ref.item()), places=5)
        loss_vec.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_exp060_p3_detach_fallback_pause_sample_weights_and_flight_recorder(self):
        import json

        # 1. Bug #1 + exp-061: p3.detach() in jgt_30hz_distillation_loss uses JGT_PEAK_MASS=3.40 and zero grad to z3
        self.assertAlmostEqual(float(v20.JGT_PEAK_MASS), 3.40, places=6)
        torch.manual_seed(11)
        logits_jgt = torch.randn(2, 90, 4, requires_grad=True)
        jt = torch.zeros(2, 90, 4, dtype=torch.float32)
        jt[..., 0] = 0.08
        jt[..., 1] = -1.0
        jt[..., 2] = -1.0
        jt[..., 3] = 1.0
        loss_jgt = v20.jgt_30hz_distillation_loss(
            logits_jgt, jt, rate_weight=1.0, amask_weight=0.0, ss_veto_weight=0.0,
        )
        self.assertTrue(torch.isfinite(loss_jgt))
        loss_jgt.backward()
        self.assertIsNotNone(logits_jgt.grad)
        self.assertEqual(float(logits_jgt.grad[..., 3].abs().max().item()), 0.0)
        self.assertGreater(float(logits_jgt.grad[..., 0].abs().max().item()), 0.0)
        # Configurable peak_mass changes student rate denominator smoothly
        loss_pm26 = v20.jgt_30hz_distillation_loss(
            logits_jgt.detach(), jt, rate_weight=1.0, amask_weight=0.0, ss_veto_weight=0.0, peak_mass=2.60,
        )
        loss_pm34 = v20.jgt_30hz_distillation_loss(
            logits_jgt.detach(), jt, rate_weight=1.0, amask_weight=0.0, ss_veto_weight=0.0, peak_mass=3.40,
        )
        self.assertTrue(torch.isfinite(loss_pm26) and torch.isfinite(loss_pm34))
        self.assertNotAlmostEqual(float(loss_pm26.item()), float(loss_pm34.item()), places=5)

        # 2. Bug #2: fallback_checkpoint_score prefers early healthy epochs over terminal overfit or collapsed epochs
        ep20 = v20.fallback_checkpoint_score(0.645, 0.04, 0.20, 0.0, min_agg80=0.25)
        ep65 = v20.fallback_checkpoint_score(0.765, 0.09, 0.20, 0.0, min_agg80=0.25)
        healthy = v20.fallback_checkpoint_score(0.40, 0.20, 0.20, 0.0, min_agg80=0.25)
        collapsed = v20.fallback_checkpoint_score(0.45, 0.00, 0.20, 0.0, min_agg80=0.25)
        self.assertGreater(ep20, ep65)
        self.assertGreater(healthy, collapsed)
        self.assertGreater(
            v20.fallback_checkpoint_score(0.50, 0.20, 0.20, 0.0, min_agg80=0.25),
            v20.fallback_checkpoint_score(0.50, 0.10, 0.20, 0.0, min_agg80=0.25),
        )

        # 3. Bug #4a: pause_boundary_suppression_loss (active vs pause vs pure neg vs empty mask vs NaN)
        pb_logits = torch.full((2, 60, 4), 1.5, requires_grad=True)
        pb_targets = torch.zeros(2, 60, 4, dtype=torch.float32)
        pb_targets[0, 5:25, 0] = 1.0
        pb_targets[0, :30, 3] = 1.0  # active frames in positive window; 30..59 are pause frames
        # Window 1 is pure negative (targets all zero)
        pb_loss = v20.pause_boundary_suppression_loss(pb_logits, pb_targets)
        self.assertTrue(torch.isfinite(pb_loss))
        self.assertGreater(float(pb_loss.item()), 0.0)
        pb_loss.backward()
        self.assertEqual(float(pb_logits.grad[0, :30, :].abs().max().item()), 0.0)
        self.assertEqual(float(pb_logits.grad[1, :, :].abs().max().item()), 0.0)
        self.assertEqual(float(pb_logits.grad[0, 30:, 3].abs().max().item()), 0.0)
        pb_logits_ch3 = torch.full((2, 60, 4), 1.5, requires_grad=True)
        v20.pause_boundary_suppression_loss(pb_logits_ch3, pb_targets, suppress_ch3=True).backward()
        self.assertGreater(float(pb_logits_ch3.grad[0, 30:, 3].abs().max().item()), 0.0)
        self.assertGreater(float(pb_logits.grad[0, 30:, :3].abs().max().item()), 0.0)

        # Empty mask and NaN/Inf safety
        empty_pb = v20.pause_boundary_suppression_loss(pb_logits.detach(), pb_targets, mask=torch.zeros(2, 60, 1))
        self.assertEqual(float(empty_pb.item()), 0.0)
        nan_logits = torch.full((2, 60, 4), 1.5, requires_grad=True)
        with torch.no_grad():
            nan_logits[0, 35, 3] = float('nan')
            nan_logits[0, 36, 0] = float('inf')
        nan_targets = pb_targets.clone()
        nan_targets[0, 40, 3] = float('nan')
        nan_pb = v20.pause_boundary_suppression_loss(nan_logits, nan_targets)
        self.assertTrue(torch.isfinite(nan_pb))
        nan_pb.backward()
        self.assertTrue(torch.isfinite(nan_logits.grad).all().item())

        # 4. Bug #4b: extra_loss_weighting sample_weights parity & weighted shifting across losses
        torch.manual_seed(17)
        sw_logits = torch.randn(2, 48, 4)
        sw_targets = torch.zeros(2, 48, 4)
        sw_targets[0, 10:15, 0] = 1.0
        sw_targets[0, :24, 3] = 1.0
        sw_targets[1, 10:15, 0] = 1.0
        sw_targets[1, :24, 3] = 1.0
        sw_hn = torch.zeros(2, 48, dtype=torch.bool)
        sw_hn[0, 24:] = True
        sw_hn[1, 24:] = True
        ones_w = torch.ones(2, dtype=torch.float32)
        skew_w = torch.tensor([1.25, 0.25], dtype=torch.float32)
        for fn, args in (
            (v20.hard_negative_margin_loss, (sw_logits, sw_hn)),
            (v20.hard_negative_lse_burst_loss, (sw_logits, sw_hn)),
            (v20.count_calibration_loss, (sw_logits, sw_targets)),
            (v20.pause_boundary_suppression_loss, (sw_logits, sw_targets)),
        ):
            base_v = float(fn(*args).item())
            unit_v = float(fn(*args, sample_weights=ones_w).item())
            skew_v = float(fn(*args, sample_weights=skew_w).item())
            self.assertAlmostEqual(base_v, unit_v, places=5)
            self.assertTrue(math.isfinite(skew_v))

        # 5. Flight Recorder v2: forward_diagnostics bit-exact with forward(x) + atomic writes + alerts
        x_diag = torch.randn(2, 40, v20.NUM_CHANNELS)
        for gbs in (0.0, 0.5):
            model = v20.StudioMultiScaleGru(
                hidden=16, global_gatekeeper=True, gate_bias_scale=gbs,
            ).eval()
            with torch.no_grad():
                ref_out = model(x_diag)
                diag = model.forward_diagnostics(x_diag)
            self.assertTrue(torch.allclose(diag['final_logits'], ref_out, atol=1e-6, rtol=0.0))
            self.assertEqual(tuple(diag['raw_logits'].shape), tuple(ref_out.shape))
            self.assertEqual(tuple(diag['post_veto_logits'].shape), tuple(ref_out.shape))
            self.assertIsNotNone(diag['gate_prob'])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            j_path = td_p / 'fold_0_summary.json'
            v20._fr_atomic_json_write(j_path, {'schema_version': 'fr_v2.0', 'fold_index': 0})
            self.assertTrue(j_path.is_file())
            self.assertFalse((td_p / 'fold_0_summary.json.tmp').exists())
            self.assertEqual(json.loads(j_path.read_text(encoding='utf-8'))['fold_index'], 0)
            jl_path = td_p / 'fold_0_telemetry.jsonl'
            v20._fr_atomic_jsonl_append(jl_path, {'epoch': 1})
            self.assertEqual(json.loads(jl_path.read_text(encoding='utf-8').strip())['epoch'], 1)

        crit_alerts = v20._fr_build_alerts(
            scope='test_bad', val_corr_p0_p3=-0.86, val_p3_notch_delta=-0.23,
            val_p0_80=0.80, val_agg80=0.10, has_eligible_ckpt=False,
            best_val=0.76, min_val_seen=0.64, gate_bias_scale=0.0,
            gate_shift_abs=0.02, gate_bias_shift_p95=0.0,
        )
        alert_codes = {a['code'] for a in crit_alerts}
        self.assertIn('PEAK_NOTCH_P3_ANTICOUPLED', alert_codes)
        self.assertIn('GOODHART_FALLBACK_SELECTOR', alert_codes)
        clean_alerts = v20._fr_build_alerts(
            scope='test_ok', val_corr_p0_p3=0.45, val_p3_notch_delta=0.05,
            val_p0_80=0.75, val_agg80=0.68, has_eligible_ckpt=True,
            best_val=0.42, min_val_seen=0.40, gate_bias_scale=0.0,
            gate_shift_abs=0.02, gate_bias_shift_p95=0.0,
        )
        self.assertEqual(clean_alerts, [])

        # 6. Ch3-safe event-only pause suppression (zero dL/dz3 gradient invariant)
        ev_logits = torch.zeros(2, 60, 4, requires_grad=True)
        ev_targets = torch.zeros(2, 60, 4)
        ev_targets[0, 10:25, 0] = 1.0
        ev_targets[0, 10:25, 3] = 1.0
        ev_loss = v20.pause_boundary_suppression_loss(ev_logits, ev_targets, suppress_ch3=False)
        ev_loss.backward()
        self.assertGreater(float(ev_loss.item()), 0.0)
        self.assertEqual(float(ev_logits.grad[..., 3].abs().max().item()), 0.0)
        self.assertGreater(float(ev_logits.grad[..., :3].abs().max().item()), 0.0)

        # 7. active_config invariants + frozen exp-066b config invariants
        cfg_a = json.loads(Path('training/configs/active_config.json').read_text(encoding='utf-8'))
        cfg_b = json.loads(Path('training/configs/exp066b_config.json').read_text(encoding='utf-8'))
        self.assertIn(cfg_a['model']['studio_arch'], ('v20', 'v22_moderntcn_gru'))
        self.assertGreaterEqual(int(cfg_a['model']['studio_hidden']), 48)
        self.assertGreaterEqual(float(cfg_a['training']['pause_boundary_weight']), 0.45)
        self.assertTrue(str(cfg_a.get('experiment_id', '')).startswith('exp-'))
        for cfg in (cfg_a, cfg_b):
            self.assertEqual(float(cfg['model']['gate_bias_scale']), 0.0)
            self.assertTrue(bool(cfg['model']['global_gatekeeper']))
            self.assertAlmostEqual(float(cfg['model']['clip_gate_weight']), 0.35, places=6)
            self.assertTrue(bool(cfg['training']['exclude_ijrc']))
            self.assertEqual(float(cfg['training']['jgt_distill_amask_weight']), 0.0)
            self.assertFalse(bool(cfg['training']['pause_suppress_ch3']))
            self.assertTrue(bool(cfg['training']['extra_loss_weighting']))
            self.assertGreaterEqual(len(str(cfg['hypothesis'])), 25)
        self.assertEqual(cfg_b['experiment_id'], 'exp-066b')
        self.assertEqual(cfg_b['model']['studio_arch'], 'v20')
        self.assertEqual(int(cfg_b['model']['studio_hidden']), 48)
        self.assertTrue(bool(cfg_b['model']['studio_tslib_enhance']))
        self.assertAlmostEqual(float(cfg_b['training']['pause_boundary_weight']), 0.45, places=6)
        self.assertEqual(int(cfg_b['training']['ckpt_max_epoch']), 50)
        self.assertAlmostEqual(float(cfg_b['training']['shuf_fp_boost']), 1.5, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['jgt_peak_mass']), 3.95, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['neg_lse_weight']), 0.0, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['neg_lse_margin']), -3.20, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['p_mag_warp']), 0.25, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['p_win_warp']), 0.0, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['live_tslib_aux_weight']), 0.15, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['ema_margin_weight']), 0.15, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['ema_margin_momentum']), 0.95, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['ckpt_val_weight']), 0.45, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['ckpt_agg80_weight']), 0.85, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['ckpt_agg80_cap']), 0.65, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['ckpt_neg_max_weight']), 1.5, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['ckpt_neg_max_thresh']), 0.65, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['focal_gamma_pos']), 0.0, places=6)
        self.assertEqual(int(cfg_b['training']['extra_max_windows']), 1400)
        self.assertAlmostEqual(float(cfg_b['training']['extra_neg_ratio']), 0.58, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['pos_weight']), 2.8, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['preveto_nlse_weight']), 0.90, places=6)
        self.assertAlmostEqual(float(cfg_b['training']['ema_margin_gap']), 1.60, places=6)

    def test_tslib_studio_enhancer_live_aux_and_augmentations(self):
        import export_studio_ensemble as ese
        import tslib_modules as tm

        # 1. Magnitude warp & window warp (including bool nf_mask safety)
        torch.manual_seed(21)
        xb = torch.randn(4, 64, v20.NUM_CHANNELS)
        yb = torch.zeros(4, 64, v20.NUM_OUTPUTS)
        yb[:, 10:20, 0] = 1.0
        nf_bool = torch.zeros(4, 64, dtype=torch.bool)
        nf_bool[2:, :] = True
        mb = torch.ones(4, 64, 1)
        xb_mw = tm.apply_magnitude_warp_augment(xb, nf_bool, p_mag_warp=1.0)
        self.assertEqual(tuple(xb_mw.shape), tuple(xb.shape))
        self.assertTrue(torch.isfinite(xb_mw).all().item())
        xb_ww, yb_ww, nf_ww, mb_ww, w_mask = tm.apply_window_warp_augment(
            xb, yb, nf_bool, mb, p_win_warp=1.0,
        )
        self.assertEqual(tuple(xb_ww.shape), tuple(xb.shape))
        self.assertEqual(tuple(yb_ww.shape), tuple(yb.shape))
        self.assertEqual(nf_ww.dtype, torch.bool)
        self.assertEqual(tuple(mb_ww.shape), tuple(mb.shape))
        self.assertTrue(bool(w_mask.any()))

        # 2. StudioMultiScaleGru with TslibStudioEnhancer: dynamic T=1,15,64 + ONNX opset 17 + exporter inference
        m_ts = v20.StudioMultiScaleGru(
            hidden=16, global_gatekeeper=True, gate_bias_scale=0.0, studio_tslib_enhance=True,
        ).eval()
        self.assertIsNotNone(m_ts.tslib_enhancer)
        self.assertEqual(float(m_ts.tslib_enhancer.alpha.item()), 0.0)
        for t_len in (1, 15, 64):
            with torch.no_grad():
                out = m_ts(torch.randn(1, t_len, v20.NUM_CHANNELS))
            self.assertEqual(tuple(out.shape), (1, t_len, v20.NUM_OUTPUTS))
            self.assertTrue(torch.isfinite(out).all().item())
        inferred = ese.infer_studio_arch_from_state_dict(m_ts.state_dict())
        self.assertTrue(inferred['studio_tslib_enhance'])
        with tempfile.TemporaryDirectory() as td:
            onnx_p = Path(td) / 'studio_tslib.onnx'
            import inspect
            _onnx_kw = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
            torch.onnx.export(
                m_ts, torch.zeros(1, 64, v20.NUM_CHANNELS), str(onnx_p),
                input_names=['features'], output_names=['logits'],
                dynamic_axes={'features': {1: 'seq_len'}, 'logits': {1: 'seq_len'}},
                opset_version=17, **_onnx_kw,
            )
            self.assertTrue(onnx_p.is_file())
            self.assertGreater(onnx_p.stat().st_size, 1024)

        # 3. LiveTslibAuxTeacher forward & end-to-end JVX9 binary parity
        aux = tm.LiveTslibAuxTeacher(in_ch=v20.NUM_CHANNELS, out_ch=v20.NUM_OUTPUTS, hidden=32)
        for t_len in (1, 15, 64):
            y_aux = aux(torch.randn(2, t_len, v20.NUM_CHANNELS))
            self.assertEqual(tuple(y_aux.shape), (2, t_len, v20.NUM_OUTPUTS))
            self.assertTrue(torch.isfinite(y_aux).all().item())


    def test_exp064_ema_margin_asymmetric_focal_and_soft_selector(self):
        # 1. EMA-anchored distributional margin: ch3-safe (zero dL/dz3), detached anchors, small-batch minority absence
        anchor_state = {'pos': None, 'neg': None}
        logits = torch.zeros(2, 32, 4, requires_grad=True)
        targets = torch.zeros(2, 32, 4)
        targets[0, 10:14, 0] = 1.0
        hn_mask = torch.zeros(2, 32, dtype=torch.bool)
        hn_mask[1, :] = True
        loss_1 = v20.ema_anchored_distributional_margin_loss(
            logits, targets, hn_mask, anchor_state, target_gap=1.20, ema_momentum=0.95,
        )
        loss_1.backward()
        self.assertTrue(torch.isfinite(loss_1).item())
        self.assertGreater(float(loss_1.item()), 0.0)
        self.assertIsNotNone(anchor_state['pos'])
        self.assertIsNotNone(anchor_state['neg'])
        # Strict ch3 zero-gradient invariant
        self.assertEqual(float(logits.grad[..., 3].abs().max().item()), 0.0)
        self.assertGreater(float(logits.grad[..., 0].abs().max().item()), 0.0)

        # Minority-absent batch (0 positive frames, hard-neg only) must still produce finite non-zero loss via EMA pos anchor
        logits_neg_only = torch.full((2, 32, 4), 0.5, requires_grad=True)
        targets_zero = torch.zeros(2, 32, 4)
        hn_all = torch.ones(2, 32, dtype=torch.bool)
        loss_neg_only = v20.ema_anchored_distributional_margin_loss(
            logits_neg_only, targets_zero, hn_all, anchor_state, target_gap=1.20, ema_momentum=0.95,
        )
        loss_neg_only.backward()
        self.assertTrue(torch.isfinite(loss_neg_only).item())
        self.assertGreater(float(loss_neg_only.item()), 0.0)
        self.assertEqual(float(logits_neg_only.grad[..., 3].abs().max().item()), 0.0)

        # 2. Asymmetric Focal Loss (gamma_pos=0.0, gamma=0.25): stronger positive peak gradient, identical symmetric parity
        lg_sym = torch.tensor([[[1.4, -2.0, -2.0, 2.0]]], requires_grad=True)
        lg_asl = lg_sym.detach().clone().requires_grad_(True)
        tg_pk = torch.tensor([[[1.0, 0.0, 0.0, 1.0]]])
        l_none = v20.event_peak_focal_loss(lg_sym, tg_pk, gamma=0.25, pos_weight=4.2, gamma_pos=None)
        l_eq = v20.event_peak_focal_loss(lg_sym, tg_pk, gamma=0.25, pos_weight=4.2, gamma_pos=0.25)
        self.assertAlmostEqual(float(l_none.item()), float(l_eq.item()), places=6)
        l_asl = v20.event_peak_focal_loss(lg_asl, tg_pk, gamma=0.25, pos_weight=4.2, gamma_pos=0.0)
        l_none.backward()
        l_asl.backward()
        # Removing positive focal damping (gamma_pos=0.0) strictly increases positive peak loss and gradient magnitude
        self.assertGreater(float(l_asl.item()), float(l_none.item()))
        self.assertGreater(abs(float(lg_asl.grad[0, 0, 0].item())), abs(float(lg_sym.grad[0, 0, 0].item())))

        # 3. SOFT checkpoint selector lifts mature higher-agg80/lower-fp50 epoch over early Fold-1 stop
        cur_ep29 = v20.checkpoint_selection_score(val_mean=0.640, agg80=0.4226, val_neg_max=0.65, val_neg_over50=0.01095)
        cur_ep48 = v20.checkpoint_selection_score(val_mean=0.735, agg80=0.4984, val_neg_max=0.65, val_neg_over50=0.00973)
        soft_ep29 = v20.checkpoint_selection_score(
            val_mean=0.640, agg80=0.4226, val_neg_max=0.65, val_neg_over50=0.01095,
            val_weight=0.45, agg80_weight=0.85, agg80_cap=0.65,
        )
        soft_ep48 = v20.checkpoint_selection_score(
            val_mean=0.735, agg80=0.4984, val_neg_max=0.65, val_neg_over50=0.00973,
            val_weight=0.45, agg80_weight=0.85, agg80_cap=0.65,
        )
        self.assertGreater(cur_ep29, cur_ep48)
        self.assertGreater(soft_ep48, soft_ep29)

    def test_exp065_preveto_nlse_closes_veto_blinding_and_preserves_ch3(self):
        # 1. forward_with_shuffle caches _last_raw_logits without altering returned post-veto logits
        model = v20.StudioMultiScaleGru(
            hidden=48, shuffle_veto_scale=5.5, shuffle_veto_thresh=0.35,
            global_gatekeeper=True, studio_tslib_enhance=True,
        )
        model.train()
        x = torch.randn(2, 64, v20.NUM_CHANNELS)
        logits, shuf_logits = model.forward_with_shuffle(x)
        raw_logits = getattr(model, '_last_raw_logits', None)
        self.assertIsNotNone(raw_logits)
        self.assertEqual(tuple(raw_logits.shape), tuple(logits.shape))
        self.assertEqual(tuple(shuf_logits.shape), (2, 64, 1))

        # 2. Pre-veto neg_lse delivers strong gradient to raw_logits even under full shuffle_veto (-3.575),
        #    while post-veto neg_lse vanishes and both strictly preserve dL/dz3 == 0.0.
        raw_post = torch.tensor([[[2.2, -1.0, -1.0, 2.5]] * 16], requires_grad=True)
        raw_pre = raw_post.detach().clone().requires_grad_(True)
        hn = torch.ones(1, 16, dtype=torch.bool)
        # Simulate detached shuffle_veto = 5.5 * (1.0 - 0.35) = 3.575 on ch0, 0.6*3.575 on ch1..2
        post_veto = torch.cat([raw_post[..., :1] - 3.575, raw_post[..., 1:3] - 2.145, raw_post[..., 3:]], dim=-1)
        l_post = v20.hard_negative_lse_burst_loss(post_veto, hn, channels=3, beta=4.0, logit_margin=-3.2)
        l_pre = v20.hard_negative_lse_burst_loss(raw_pre, hn, channels=3, beta=4.0, logit_margin=-3.2)
        l_post.backward()
        l_pre.backward()
        self.assertGreater(float(l_pre.item()), float(l_post.item()) * 3.0)
        self.assertGreater(float(raw_pre.grad[..., 0].abs().sum().item()), float(raw_post.grad[..., 0].abs().sum().item()) * 3.0)
        self.assertEqual(float(raw_pre.grad[..., 3].abs().max().item()), 0.0)
        self.assertEqual(float(raw_post.grad[..., 3].abs().max().item()), 0.0)

        # 3. pause_boundary_suppression_loss with suppress_ch3=False preserves dL/dz3 == 0.0
        lg_pb = torch.tensor([[[1.5, -1.0, -1.0, 2.0]] * 16], requires_grad=True)
        tg_pb = torch.zeros(1, 16, 4)
        tg_pb[0, :4, 0] = 1.0
        tg_pb[0, :4, 3] = 1.0
        l_pb = v20.pause_boundary_suppression_loss(lg_pb, tg_pb, suppress_ch3=False)
        l_pb.backward()
        self.assertGreater(float(l_pb.item()), 0.0)
        self.assertEqual(float(lg_pb.grad[..., 3].abs().max().item()), 0.0)


    def test_exp066_audit_to_the_bone_fixes(self):
        import math
        import tempfile
        import json
        from training.vm_pipeline import tslib_modules as tsm
        from training.vm_pipeline import train_v18 as v18
        from training.vm_pipeline import flight_recorder as fr

        # 1. apply_window_warp_augment preserves >= 0.80 jump peaks & zero-padded tails
        torch.manual_seed(42)
        B, T, C = 8, 192, v20.NUM_CHANNELS
        xb = torch.randn(B, T, C)
        yb = torch.zeros(B, T, 4)
        mb = torch.ones(B, T, 1)
        nf = torch.zeros(B, T, 1)
        mb[:, 150:, :] = 0.0
        xb[:, 150:, :] = 0.0
        for bi in range(B):
            for center in (20, 45, 70, 95, 120):
                yb[bi, center - 1, 0] = 0.37
                yb[bi, center, 0] = 1.0
                yb[bi, center + 1, 0] = 0.37
            yb[bi, :140, 3] = 1.0
        xw, yw, nfw, mw, wmask = tsm.apply_window_warp_augment(xb, yb, nf, mb, p_win_warp=1.0)
        self.assertTrue(bool(wmask.all().item()))
        self.assertEqual(float(xw[:, 150:, :].abs().max().item()), 0.0)
        self.assertEqual(float(yw[:, 150:, :].abs().max().item()), 0.0)
        for bi in range(B):
            self.assertGreaterEqual(float(yw[bi, :150, 0].max().item()), 0.95)

        # 2. apply_magnitude_warp_augment scales around valid mean & enforces physical bounds
        xb_m = torch.zeros(4, 64, C)
        xb_m[:, :48, 22] = 0.95
        xb_m[:, :48, 5] = 3.05
        xb_m[:, :48, 6] = 0.05
        mb_m = torch.zeros(4, 64, 1)
        mb_m[:, :48, :] = 1.0
        xm = tsm.apply_magnitude_warp_augment(xb_m, torch.zeros(4, 64, 1), p_mag_warp=1.0, mb=mb_m)
        self.assertEqual(float(xm[:, 48:, :].abs().max().item()), 0.0)
        self.assertLessEqual(float(xm[:, :48, 22].max().item()), 1.0 + 1e-6)
        self.assertGreaterEqual(float(xm[:, :48, 22].min().item()), -1e-6)
        self.assertLessEqual(float(xm[:, :48, 5:7].max().item()), math.pi + 1e-6)
        self.assertGreaterEqual(float(xm[:, :48, 5:7].min().item()), -1e-6)

        # 3. apply_biomechanical_augment return_stretched_mask=True returns boolean (B,)
        torch.manual_seed(7)
        xb_b = torch.randn(16, 96, C)
        yb_b = torch.zeros(16, 96, 4)
        fw_b = torch.ones(16, 96, 1)
        hn_b = torch.zeros(16, 96, 1)
        res = v18.apply_biomechanical_augment(xb_b, yb_b, False, fw=fw_b, hn_mask=hn_b, return_stretched_mask=True)
        self.assertEqual(len(res), 6)
        stretched_mask = res[5]
        self.assertEqual(tuple(stretched_mask.shape), (16,))
        self.assertEqual(stretched_mask.dtype, torch.bool)

        # 4. event_peak_focal_loss sanitizes NaN sample_weights without NaN explosion
        fl_logits = torch.randn(2, 32, 4, requires_grad=True)
        fl_targets = torch.zeros(2, 32, 4)
        fl_targets[0, 10, 0] = 1.0
        fl_sw = torch.tensor([1.0, float('nan')], dtype=torch.float32)
        fl = v20.event_peak_focal_loss(fl_logits, fl_targets, sample_weights=fl_sw, gamma_pos=0.0)
        self.assertTrue(torch.isfinite(fl).item())
        fl.backward()
        self.assertTrue(torch.isfinite(fl_logits.grad).all().item())

        # 5. normalize_video_stem preserves dot-containing stems (no Path.stem truncation)
        self.assertEqual(v20.normalize_video_stem('SnapVideo.app_12345.mp4'), 'SnapVideo.app_12345')
        self.assertEqual(v20.normalize_video_stem('SaveInta.com_XYZ'), 'SaveInta.com_XYZ')

        # 6. flight_recorder.collect_forensics_v2 infers 2-fold runs without false incomplete alerts
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for k in (0, 1):
                (td_p / f'fold_{k}_summary.json').write_text(
                    json.dumps({'fold': k, 'selected_best_epoch': 40, 'best_agg80': 0.55, 'alerts': []}),
                    encoding='utf-8',
                )
            f2 = fr.collect_forensics_v2(None, td_p)
            self.assertEqual(len(f2['fold_health']), 2)
            self.assertEqual(len([a for a in f2['alerts'] if a.get('severity') == 'CRITICAL']), 0)

        # 7. _kinematic_coupling uses bilateral ankles (ch02/ch03), NOT shoulder (ch01)
        studio_k = v20.StudioMultiScaleGru(hidden=16).eval()
        t_k = torch.arange(96, dtype=torch.float32)
        wave_k = torch.sin(2.0 * math.pi * t_k / 15.0)
        x_sh = torch.zeros((1, 96, v20.NUM_CHANNELS))
        x_sh[0, :, 1] = wave_k
        x_sh[0, :, 20] = torch.sin(2.0 * math.pi * t_k / 15.0 + 0.5)
        c_sh = studio_k._kinematic_coupling(x_sh)
        self.assertLess(float(c_sh[0, 48, 25]), 0.05)  # amdf_60_360 ignores shoulder-only bob
        self.assertLess(float(c_sh[0, 48, 26]), 0.05)  # plv_wy_ank ignores shoulder-only bob
        x_ank = torch.zeros((1, 96, v20.NUM_CHANNELS))
        x_ank[0, :, 2] = wave_k
        x_ank[0, :, 3] = wave_k
        x_ank[0, :, 20] = torch.sin(2.0 * math.pi * t_k / 15.0 + 0.5)
        c_ank = studio_k._kinematic_coupling(x_ank)
        self.assertGreater(float(c_ank[0, 48, 25]), 0.70)  # amdf_60_360 detects bilateral ankles
        self.assertGreater(float(c_ank[0, 48, 26]), 0.70)  # plv_wy_ank locks wrist to bilateral ankles

        # 8. train_v20.train() & CLI accept extra_max_windows and extra_neg_ratio
        import inspect
        tr_params = inspect.signature(v20.train).parameters
        self.assertIn('extra_max_windows', tr_params)
        self.assertIn('extra_neg_ratio', tr_params)
        self.assertEqual(tr_params['extra_max_windows'].default, 0)
        self.assertAlmostEqual(tr_params['extra_neg_ratio'].default, 0.60, places=6)

    def test_exp066_raw_emam_tight_ckpt_and_live_nlse_fallback(self):
        # 1. Raw-logit neg_logits unblinds ema_anchored_distributional_margin_loss on vetoed hard negatives while keeping ch3 grad=0
        post_veto = torch.full((2, 32, 4), -6.0, requires_grad=True)
        raw_logits = torch.full((2, 32, 4), 1.5, requires_grad=True)
        targets = torch.zeros((2, 32, 4), dtype=torch.float32)
        targets[0, 10:14, 0] = 1.0
        hn_mask = torch.zeros((2, 32), dtype=torch.bool)
        hn_mask[1, :] = True
        state = {'pos': 2.0, 'neg': 0.5}
        loss_raw = v20.ema_anchored_distributional_margin_loss(
            post_veto, targets, hn_mask, state, channels=3, target_gap=1.6, neg_logits=raw_logits,
        )
        loss_raw.backward()
        self.assertGreater(float(loss_raw.item()), 0.0)
        self.assertGreater(float(raw_logits.grad[1, :, :3].abs().max().item()), 0.0)
        self.assertEqual(float(raw_logits.grad[..., 3].abs().max().item()), 0.0)
        self.assertEqual(float(post_veto.grad[..., 3].abs().max().item()), 0.0)

        # 2. Tightened checkpoint_selection_score (neg_max_weight=1.5, neg_max_thresh=0.65) rejects late overfit val_neg_max=0.92
        mid_clean = v20.checkpoint_selection_score(
            val_mean=0.64, agg80=0.49, val_neg_max=0.68, val_neg_over50=0.012,
            val_weight=0.45, agg80_weight=0.85, agg80_cap=0.65,
            neg_max_weight=1.5, neg_max_thresh=0.65,
        )
        late_overfit = v20.checkpoint_selection_score(
            val_mean=0.82, agg80=0.55, val_neg_max=0.92, val_neg_over50=0.010,
            val_weight=0.45, agg80_weight=0.85, agg80_cap=0.65,
            neg_max_weight=1.5, neg_max_thresh=0.65,
        )
        self.assertGreater(mid_clean, late_overfit)

        # 3. train() signature accepts ckpt_neg_max_weight / ckpt_neg_max_thresh with backward-compatible defaults
        import inspect
        tr_params = inspect.signature(v20.train).parameters
        self.assertIn('ckpt_neg_max_weight', tr_params)
        self.assertIn('ckpt_neg_max_thresh', tr_params)
        self.assertAlmostEqual(float(tr_params['ckpt_neg_max_weight'].default), 0.60, places=6)
        self.assertAlmostEqual(float(tr_params['ckpt_neg_max_thresh'].default), 0.70, places=6)

        # 4. Live branch falls back to max(eff_nlse_w, eff_preveto_nlse_w) when neg_lse_weight=0.0
        train_src = inspect.getsource(v20.train)
        self.assertIn('eff_live_nlse_w = max(eff_nlse_w, eff_preveto_nlse_w)', train_src)


class EmRelabelExp088aTests(unittest.TestCase):
    """exp-088a count-constrained 1-iter EM/DP pseudo-peak relabeling (default OFF)."""

    @staticmethod
    def _positive_record(name='pos.mp4', gt=2, t_len=80, centers=(20, 50)):
        feats = np.zeros((t_len, v20.NUM_CHANNELS), dtype=np.float32)
        for c in centers:
            for d, v in ((-1, 0.1), (0, 0.2), (1, 0.1)):
                if 0 <= c + d < t_len:
                    feats[c + d, 0] = feats[c + d, 2] = feats[c + d, 3] = v
        return {'name': name, 'feats': feats, 'ts': np.arange(t_len, dtype=np.int64) * 100,
                'gt_jumps': gt, 'is_ijrc': 0}

    @staticmethod
    def _oof_logits(t_len, centers):
        logits = np.full((t_len, 19), -8.0, dtype=np.float32)
        for c in centers:
            logits[c, 0] = 8.0
            logits[c, 3] = 8.0
        return logits

    def test_dp_exact_k_gap_and_beats_greedy_trap(self):
        # Greedy takes t=2 (10) and is then blocked from both 9s (gap=3) -> 10.
        # Exact DP takes t=0 and t=4 -> 18.
        score = np.array([9, 0, 10, 0, 9, 0, 0], dtype=np.float64)
        peaks = v20.select_count_constrained_peaks_dp(score, 2, min_gap_frames=3)
        self.assertEqual(peaks.tolist(), [0, 4])
        self.assertEqual(float(score[peaks].sum()), 18.0)
        self.assertTrue(bool((np.diff(peaks) >= 3).all()))

    def test_dp_matches_brute_force_optimum(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            t_len = int(rng.integers(1, 16))
            gap = int(rng.integers(1, 5))
            k_max = (t_len - 1) // gap + 1
            k = int(rng.integers(0, k_max + 1))
            score = rng.integers(-3, 4, size=t_len).astype(np.float64)  # many ties
            peaks = v20.select_count_constrained_peaks_dp(score, k, min_gap_frames=gap)
            self.assertEqual(len(peaks), k)
            if k > 1:
                self.assertTrue(bool((np.diff(peaks) >= gap).all()))
            best = max(
                (float(score[list(c)].sum()) for c in itertools.combinations(range(t_len), k)
                 if all(c[i + 1] - c[i] >= gap for i in range(k - 1))),
                default=0.0,
            )
            self.assertAlmostEqual(float(score[peaks].sum()) if k else 0.0, best, places=9)

    def test_dp_edge_cases(self):
        self.assertEqual(v20.select_count_constrained_peaks_dp([1.0, 2.0], 0).tolist(), [])
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            v20.select_count_constrained_peaks_dp(np.zeros(5), 3, min_gap_frames=3)  # needs T>=7
        with self.assertRaisesRegex(ValueError, 'min_gap_frames'):
            v20.select_count_constrained_peaks_dp(np.zeros(5), 1, min_gap_frames=0)
        # Non-finite scores never crash exact-K selection.
        messy = np.array([np.nan, np.inf, 0.0, -np.inf, 1.0, 0.0, 0.5])
        peaks = v20.select_count_constrained_peaks_dp(messy, 2, min_gap_frames=3)
        self.assertEqual(len(peaks), 2)
        self.assertEqual(int(peaks[0]), 1)  # +Inf sanitized to very positive
        # Large case from the brief: T=1500, K=300 stays exact and gap-valid.
        big = v20.select_count_constrained_peaks_dp(
            np.random.default_rng(1).random(1500), 300, min_gap_frames=3)
        self.assertEqual(len(big), 300)
        self.assertTrue(bool((np.diff(big) >= 3).all()))

    def test_gaussian_pseudo_targets_match_existing_builder(self):
        rec = self._positive_record()
        original = v20.build_count_calibrated_targets(rec)
        self.assertEqual(np.flatnonzero(original[:, 0] == 1.0).tolist(), [20, 50])
        pseudo = v20.build_em_pseudo_peak_targets(rec['feats'], [20, 50], is_ijrc=False)
        self.assertTrue(np.array_equal(original, pseudo))
        # Discrete Gaussian shoulders (0.45, 1.0, 0.45) on ch0..2, active ch3 +-15.
        self.assertEqual(pseudo[19, 0], np.float32(0.45))
        self.assertEqual(pseudo[21, 2], np.float32(0.45))
        self.assertEqual(float(pseudo[5, 3]), 1.0)
        self.assertEqual(float(pseudo[4, 3]), 0.0)

    def test_negative_record_never_relabeled(self):
        rec = self._positive_record(name='neg.mp4', gt=0)
        hot = np.full((80, 19), 8.0, dtype=np.float32)  # mock OOF screams jumps
        _, y, _, _ = v20.make_windows(
            [rec], length=80, stride=80,
            em_oof_logits_map={'neg.mp4': hot}, em_relabel_blend=1.0)
        self.assertEqual(float(y.abs().max()), 0.0)
        targets = np.zeros((80, 19), dtype=np.float32)
        out = v20.apply_em_relabel_to_targets(targets, rec, rec['feats'], hot, blend=1.0)
        self.assertIs(out, targets)

    def test_missing_mismatched_and_infeasible_fall_back_to_original(self):
        rec = self._positive_record()
        base = v20.make_windows([rec], length=80, stride=80)[1].numpy()
        logits = self._oof_logits(80, (30, 60))
        for oof_map in ({'other.mp4': logits}, {'pos.mp4': logits[:40]}):
            y = v20.make_windows([rec], length=80, stride=80,
                                 em_oof_logits_map=oof_map, em_relabel_blend=1.0)[1].numpy()
            self.assertTrue(np.array_equal(y, base))
        # Infeasible exact-K: gt=40, gap=3 needs T>=118 > 80.
        crowded = self._positive_record(gt=40)
        crowded_base = v20.make_windows([crowded], length=80, stride=80)[1].numpy()
        y = v20.make_windows([crowded], length=80, stride=80,
                             em_oof_logits_map={'pos.mp4': logits},
                             em_relabel_blend=1.0, em_min_gap_frames=3)[1].numpy()
        self.assertTrue(np.array_equal(y, crowded_base))

    def test_blend_zero_is_bit_identical_and_defaults_off(self):
        rec = self._positive_record()
        base = v20.make_windows([rec], length=80, stride=80)[1].numpy()
        off = v20.make_windows(
            [rec], length=80, stride=80,
            em_oof_logits_map={'pos.mp4': self._oof_logits(80, (30, 60))},
            em_relabel_blend=0.0)[1].numpy()
        self.assertTrue(np.array_equal(off, base))
        params = inspect.signature(v20.train).parameters
        self.assertIsNone(params['em_relabel_oof_dir'].default)
        self.assertEqual(float(params['em_relabel_blend'].default), 0.0)
        self.assertEqual(float(params['em_kinematic_alpha'].default), 0.25)
        self.assertEqual(int(params['em_min_gap_frames'].default), 3)
        # Zero validation leakage: EM map is wired into exactly one
        # make_windows call in train() (the train-records call, never val).
        self.assertEqual(inspect.getsource(v20.train).count('em_oof_logits_map=em_oof_map'), 1)

    def test_blend_semantics(self):
        rec = self._positive_record()
        oof_map = {'pos.mp4': self._oof_logits(80, (30, 60))}
        kw = dict(length=80, stride=80, em_oof_logits_map=oof_map, em_kinematic_alpha=0.0)
        base = v20.make_windows([rec], length=80, stride=80)[1].numpy()
        full = v20.make_windows([rec], em_relabel_blend=1.0, **kw)[1].numpy()
        half = v20.make_windows([rec], em_relabel_blend=0.5, **kw)[1].numpy()
        # Full blend: peaks move to the exact-K DP positions.
        self.assertEqual(np.flatnonzero(full[0, :, 0] == 1.0).tolist(), [30, 60])
        # Half blend is the exact midpoint over all channels.
        self.assertTrue(np.array_equal(half, 0.5 * base + 0.5 * full))
        # 0.7 blend: 70% DP peak, 30% residual heuristic peak.
        y70 = v20.make_windows([rec], em_relabel_blend=0.7, **kw)[1].numpy()
        self.assertAlmostEqual(float(y70[0, 30, 0]), 0.7, places=6)
        self.assertAlmostEqual(float(y70[0, 20, 0]), 0.3, places=6)

    def test_kinematic_alpha_prior(self):
        rec = self._positive_record()  # kinematic bumps at 20 and 50
        flat_oof = np.full((80, 19), -8.0, dtype=np.float32)
        targets = v20.build_count_calibrated_targets(rec)
        kin_only = v20.apply_em_relabel_to_targets(
            targets, rec, rec['feats'], flat_oof, blend=1.0, kinematic_alpha=1.0)
        self.assertEqual(np.flatnonzero(kin_only[:, 0] == 1.0).tolist(), [20, 50])
        # Pure flat OOF: constant score, ties resolve to earliest gap-spaced peaks.
        oof_only = v20.apply_em_relabel_to_targets(
            targets, rec, rec['feats'], flat_oof, blend=1.0, kinematic_alpha=0.0)
        self.assertEqual(np.flatnonzero(oof_only[:, 0] == 1.0).tolist(), [0, 3])

    def test_oof_dir_loading(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            np.savez_compressed(root / 'oof_fold_0.npz', **{'a.mp4': self._oof_logits(10, (3,))})
            np.savez_compressed(root / 'oof_fold_1.npz', **{'b.mp4': self._oof_logits(12, (4,))})
            np.savez_compressed(root / 'oof_studio_scores_v20.npz',
                                **{'merged.mp4': self._oof_logits(10, (3,))})
            loaded = v20.load_em_relabel_oof_map(root)
            self.assertEqual(sorted(loaded), ['a.mp4', 'b.mp4'])  # fold shards preferred
            self.assertEqual(loaded['a.mp4'].shape, (10, 19))
            single = v20.load_em_relabel_oof_map(root / 'oof_studio_scores_v20.npz')
            self.assertEqual(sorted(single), ['merged.mp4'])
            self.assertEqual(v20.load_em_relabel_oof_map(root / 'does_not_exist'), {})
            self.assertEqual(v20.load_em_relabel_oof_map(None), {})

    def test_runner_plumbing_defaults_off_and_overrides(self):
        import jvx_train_runner as runner
        cfg_path = Path(__file__).resolve().parents[2] / 'configs' / 'active_config.json'
        raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
        hp = runner.extract_hp_from_config(raw_cfg)  # active_config has no em_* keys
        self.assertIsNone(hp['em_relabel_oof_dir'])
        self.assertEqual(hp['em_relabel_blend'], 0.0)
        self.assertEqual(hp['em_kinematic_alpha'], 0.25)
        self.assertEqual(hp['em_min_gap_frames'], 3)
        raw_cfg['training'].update({
            'em_relabel_oof_dir': '/tmp/exp086a_oof', 'em_relabel_blend': 0.7,
            'em_kinematic_alpha': 0.1, 'em_min_gap_frames': 5})
        hp = runner.extract_hp_from_config(raw_cfg)
        self.assertEqual(hp['em_relabel_oof_dir'], '/tmp/exp086a_oof')
        self.assertEqual(hp['em_relabel_blend'], 0.7)
        self.assertEqual(hp['em_kinematic_alpha'], 0.1)
        self.assertEqual(hp['em_min_gap_frames'], 5)
        args = runner.parse_args(['--exp-id', 'x', '--out-dir', '/tmp/x'])
        self.assertIsNone(args.em_relabel_oof_dir)
        self.assertIsNone(args.em_relabel_blend)
        args = runner.parse_args(['--exp-id', 'x', '--out-dir', '/tmp/x',
                                  '--em-relabel-oof-dir', '/tmp/oof',
                                  '--em-relabel-blend', '0.7'])
        self.assertEqual(str(args.em_relabel_oof_dir), '/tmp/oof')
        self.assertEqual(args.em_relabel_blend, 0.7)

    def test_train_smoke_with_em_relabeling_on(self):
        import io
        from contextlib import redirect_stdout
        rec_pos = self._positive_record()
        rec_neg = self._positive_record(name='neg.mp4', gt=0)
        with tempfile.TemporaryDirectory() as d:
            np.savez_compressed(
                Path(d) / 'oof_fold_0.npz',
                **{'pos.mp4': self._oof_logits(80, (30, 60)),
                   'neg.mp4': np.full((80, 19), 8.0, dtype=np.float32)})
            buf = io.StringIO()
            with redirect_stdout(buf):
                _, studio, _, _ = v20.train(
                    [rec_pos, rec_neg], epochs=1, batch_size=2, device='cpu',
                    val_records=[rec_pos, rec_neg], studio_only=True, studio_hidden=16,
                    em_relabel_oof_dir=d, em_relabel_blend=0.7)
            self.assertIsNotNone(studio)
            self.assertIn('1/1 positive train records relabeled', buf.getvalue())


class DensityHeadExp089aTests(unittest.TestCase):
    """exp-089a 1D density head + exact 1D CDF Wasserstein OT loss (default OFF)."""

    @staticmethod
    def _peak_target(t_len=40, center=10):
        y = torch.zeros(1, t_len)
        y[0, center - 1] = 0.45
        y[0, center] = 1.0
        y[0, center + 1] = 0.45
        return y  # integral 1.9 (one Gaussian jump peak)

    def test_legacy_state_dict_keys_exact_when_off(self):
        torch.manual_seed(0)
        off = v20.StudioMultiScaleGru(hidden=16)
        on = v20.StudioMultiScaleGru(hidden=16, use_density_head=True)
        off_keys, on_keys = set(off.state_dict()), set(on.state_dict())
        self.assertFalse(off.use_density_head)
        self.assertIsNone(off.density_head)
        self.assertEqual([k for k in off_keys if 'density_head' in k], [])
        # ON adds exactly the two density_head tensors, nothing else.
        self.assertEqual(on_keys - off_keys, {'density_head.weight', 'density_head.bias'})
        self.assertEqual(off_keys - on_keys, set())
        self.assertEqual(tuple(on.density_head.weight.shape), (1, 16))
        # Legacy checkpoint loads strict into OFF model; mismatches are loud.
        v20.StudioMultiScaleGru(hidden=16).load_state_dict(off.state_dict(), strict=True)
        with self.assertRaises(RuntimeError):
            v20.StudioMultiScaleGru(hidden=16).load_state_dict(on.state_dict(), strict=True)
        with self.assertRaises(RuntimeError):
            v20.StudioMultiScaleGru(hidden=16, use_density_head=True).load_state_dict(
                off.state_dict(), strict=True)
        # Default constructor signature keeps the head OFF.
        sig = inspect.signature(v20.StudioMultiScaleGru.__init__).parameters
        self.assertIs(sig['use_density_head'].default, False)

    def test_forward_default_unchanged_and_density_paths(self):
        torch.manual_seed(1)
        on = v20.StudioMultiScaleGru(hidden=16, use_density_head=True).eval()
        off = v20.StudioMultiScaleGru(hidden=16).eval()
        x = torch.randn(2, 24, v20.NUM_CHANNELS)
        with torch.no_grad():
            logits = on(x)  # default: logits only, legacy [B, T, 19] contract
            self.assertIsInstance(logits, torch.Tensor)
            self.assertEqual(tuple(logits.shape), (2, 24, 19))
            logits2, density = on(x, return_density=True)
            logits3, density3 = on.forward_with_aux(x)
            self.assertTrue(torch.allclose(logits, logits2))
            self.assertTrue(torch.allclose(logits, logits3))
            self.assertEqual(tuple(density.shape), (2, 24, 1))
            self.assertTrue(bool((density >= 0).all()))
            self.assertTrue(torch.allclose(density, density3))
            # Init density integral is O(jumps/window), not softplus(0)*T.
            self.assertLess(float(density.mean()), 0.2)
            out = on.forward_with_shuffle(x, return_density=True)
            self.assertEqual(len(out), 3)
            self.assertEqual(tuple(out[2].shape), (2, 24, 1))
            self.assertEqual(len(on.forward_with_shuffle(x)), 2)
            self.assertEqual(len(on.forward_with_shuffle(x, return_embed=True)), 3)
            self.assertEqual(len(on.forward_with_shuffle(
                x, return_embed=True, return_density=True)), 4)
            with self.assertRaisesRegex(ValueError, 'use_density_head=False'):
                off(x, return_density=True)
            with self.assertRaisesRegex(ValueError, 'use_density_head=False'):
                off.forward_with_aux(x)

    def test_ot_loss_zero_w1_when_p_equals_q(self):
        y = self._peak_target()
        mask = torch.ones_like(y)
        mask[0, 30:] = 0.0  # padding tail: p == q still exact under the mask
        total, comp = v20.compute_density_ot_loss(
            y.clone(), y, mask, torch.tensor([1.9]), return_components=True)
        self.assertEqual(comp['w1'], 0.0)
        self.assertAlmostEqual(float(total), 0.0, places=6)
        # [B, T, C] target / [B, T, 1] density / mask shapes are accepted.
        y3 = torch.zeros(1, 40, 19)
        y3[..., 0] = y
        total3, comp3 = v20.compute_density_ot_loss(
            y.clone().unsqueeze(-1), y3, mask.unsqueeze(-1),
            torch.tensor([1.9]), return_components=True)
        self.assertEqual(comp3['w1'], 0.0)
        self.assertAlmostEqual(float(total3), float(total), places=6)

    def test_ot_loss_exact_w1_value_and_temporal_shift_increase(self):
        # Hand-checkable exact W1: delta at t=0 vs delta at t=3, T=4, eps->0
        # gives (1/4) * (|1-0| + |1-0| + |1-0| + |1-1|) = 0.75.
        y = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        d = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        _, comp = v20.compute_density_ot_loss(
            d, y, torch.ones_like(y), torch.tensor([1.0]),
            eps=1e-9, return_components=True)
        self.assertAlmostEqual(comp['w1'], 0.75, places=5)
        self.assertAlmostEqual(comp['count'], 0.0, places=6)
        # Same integral, mass shifted temporally away => W1 strictly grows
        # (~shift / valid_len for a translated peak).
        y = self._peak_target(t_len=40, center=10)
        w1s = []
        for shift in (0, 3, 8, 15):
            d = torch.roll(y, shift, dims=1)
            _, comp = v20.compute_density_ot_loss(
                d, y, torch.ones_like(y), torch.tensor([1.9]),
                return_components=True)
            w1s.append(comp['w1'])
        self.assertEqual(w1s[0], 0.0)
        self.assertTrue(all(b > a for a, b in zip(w1s, w1s[1:])), w1s)
        self.assertAlmostEqual(w1s[1], 3.0 / 40.0, places=3)

    def test_ot_loss_mixed_positive_negative_gradients_finite(self):
        torch.manual_seed(2)
        d = (torch.rand(4, 32) * 0.1).requires_grad_(True)
        y = torch.zeros(4, 32)
        y[0, 8] = y[1, 20] = 1.0  # 2 positives, 2 negatives (gt=0)
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])
        loss, comp = v20.compute_density_ot_loss(
            d, y, torch.ones_like(y), gt, return_components=True)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(d.grad).all()))
        # Negative rows: only count-integral penalty => gradient pushes
        # density down everywhere (strictly positive dLoss/dd).
        self.assertTrue(bool((d.grad[2:] > 0).all()))
        # Negative-only batch with zero density is exactly zero (no 0/0 CDF).
        zero = v20.compute_density_ot_loss(
            torch.zeros(2, 16), torch.zeros(2, 16), torch.ones(2, 16),
            torch.zeros(2))
        self.assertEqual(float(zero), 0.0)
        # Negative mass is penalized by exactly count_weight * integral.
        neg = v20.compute_density_ot_loss(
            torch.full((1, 10), 0.1), torch.zeros(1, 10), torch.ones(1, 10),
            torch.zeros(1), count_weight=0.5)
        self.assertAlmostEqual(float(neg), 0.5, places=6)
        # Non-finite density/target/mask never produce NaN loss or gradients.
        messy = torch.tensor([[float('nan'), float('inf'), 0.05, -1.0]],
                             requires_grad=True)
        loss = v20.compute_density_ot_loss(
            messy, torch.tensor([[0.0, 1.0, float('nan'), 0.0]]),
            torch.tensor([[1.0, 1.0, float('nan'), 1.0]]), torch.tensor([1.0]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(messy.grad).all()))
        with self.assertRaisesRegex(ValueError, 'count_weight'):
            v20.compute_density_ot_loss(d.detach(), y, None, gt, count_weight=-0.1)

    def test_config_plumbing_defaults_off_and_overrides(self):
        params = inspect.signature(v20.train).parameters
        self.assertIs(params['use_density_head'].default, False)
        self.assertEqual(float(params['density_ot_weight'].default), 0.0)
        self.assertEqual(float(params['density_count_weight'].default), 0.5)
        import jvx_train_runner as runner
        cfg_path = Path(__file__).resolve().parents[2] / 'configs' / 'active_config.json'
        raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
        hp = runner.extract_hp_from_config(raw_cfg)  # no density keys in active config
        self.assertIs(hp['use_density_head'], False)
        self.assertEqual(hp['density_ot_weight'], 0.0)
        self.assertEqual(hp['density_count_weight'], 0.5)
        raw_cfg['model']['use_density_head'] = True
        raw_cfg['training'].update({'density_ot_weight': 0.1, 'density_count_weight': 0.25})
        hp = runner.extract_hp_from_config(raw_cfg)
        self.assertIs(hp['use_density_head'], True)
        self.assertEqual(hp['density_ot_weight'], 0.1)
        self.assertEqual(hp['density_count_weight'], 0.25)
        args = runner.parse_args(['--exp-id', 'x', '--out-dir', '/tmp/x'])
        self.assertIsNone(args.use_density_head)
        self.assertIsNone(args.density_ot_weight)
        self.assertIsNone(args.density_count_weight)
        args = runner.parse_args(['--exp-id', 'x', '--out-dir', '/tmp/x',
                                  '--use-density-head', '--density-ot-weight', '0.1',
                                  '--density-count-weight', '0.25'])
        self.assertIs(args.use_density_head, True)
        self.assertEqual(args.density_ot_weight, 0.1)
        self.assertEqual(args.density_count_weight, 0.25)

    def test_train_smoke_density_updates_head_weights(self):
        import io
        from contextlib import redirect_stdout
        rec_pos = EmRelabelExp088aTests._positive_record()
        rec_neg = EmRelabelExp088aTests._positive_record(name='neg.mp4', gt=0)
        for loss_mode in ('legacy', 'clean4'):
            # Replicate the exact pre-train init: train() seeds torch first,
            # then constructs the studio model with these defaults.
            torch.manual_seed(42)
            init = v20.StudioMultiScaleGru(hidden=16, use_density_head=True)
            w0 = init.density_head.weight.detach().clone()
            b0 = init.density_head.bias.detach().clone()
            buf = io.StringIO()
            with redirect_stdout(buf):
                _, studio, _, _ = v20.train(
                    [rec_pos, rec_neg], epochs=1, batch_size=2, device='cpu',
                    val_records=[rec_pos, rec_neg], studio_only=True,
                    studio_hidden=16, warmup_epochs=0, use_ema=False,
                    loss_mode=loss_mode,
                    use_density_head=True, density_ot_weight=0.1,
                    density_count_weight=0.5)
            self.assertIsNotNone(studio)
            self.assertIn('[exp-089a] density OT loss ON', buf.getvalue())
            self.assertIn('density=', buf.getvalue())
            self.assertTrue(studio.use_density_head)
            self.assertIn('density_head.weight', studio.state_dict())
            # 1 epoch of OT loss must move the density head off its init.
            self.assertFalse(torch.allclose(studio.density_head.weight.detach(), w0))
            self.assertFalse(torch.allclose(studio.density_head.bias.detach(), b0))
            with torch.no_grad():
                logits, density = studio(
                    torch.randn(1, 32, v20.NUM_CHANNELS), return_density=True)
            self.assertEqual(tuple(logits.shape), (1, 32, 19))
            self.assertTrue(bool((density >= 0).all()))

    def test_train_density_weight_without_head_is_disabled_not_fatal(self):
        import io
        from contextlib import redirect_stdout
        rec_pos = EmRelabelExp088aTests._positive_record()
        buf = io.StringIO()
        with redirect_stdout(buf):
            _, studio, _, _ = v20.train(
                [rec_pos], epochs=1, batch_size=2, device='cpu',
                studio_only=True, studio_hidden=16, warmup_epochs=0,
                use_ema=False, density_ot_weight=0.1)  # head OFF (default)
        self.assertIn('density OT loss disabled', buf.getvalue())
        self.assertEqual([k for k in studio.state_dict() if 'density_head' in k], [])
        with self.assertRaisesRegex(ValueError, 'StudioMultiScaleGru'):
            v20.train([rec_pos], epochs=1, studio_only=True, studio_arch='v18',
                      use_density_head=True, density_ot_weight=0.1)


    def test_moderntcn_density_head_both_variants_default_off_and_forward(self):
        sig = inspect.signature(v20.StudioModernTcn.__init__).parameters
        self.assertIs(sig['use_density_head'].default, False)
        x = torch.randn(2, 24, v20.NUM_CHANNELS)
        for use_top_gru in (False, True):
            with self.subTest(use_top_gru=use_top_gru):
                torch.manual_seed(10 + int(use_top_gru))
                off = v20.StudioModernTcn(hidden=16, use_top_gru=use_top_gru).eval()
                on = v20.StudioModernTcn(
                    hidden=16, use_top_gru=use_top_gru, use_density_head=True).eval()
                off_keys, on_keys = set(off.state_dict()), set(on.state_dict())
                self.assertFalse(off.use_density_head)
                self.assertIsNone(off.density_head)
                self.assertEqual([k for k in off_keys if 'density_head' in k], [])
                self.assertEqual(on_keys - off_keys,
                                 {'density_head.weight', 'density_head.bias'})
                self.assertEqual(off_keys - on_keys, set())
                self.assertEqual(tuple(on.density_head.weight.shape), (1, 16))
                v20.StudioModernTcn(
                    hidden=16, use_top_gru=use_top_gru).load_state_dict(
                        off.state_dict(), strict=True)
                with self.assertRaises(RuntimeError):
                    v20.StudioModernTcn(
                        hidden=16, use_top_gru=use_top_gru).load_state_dict(
                            on.state_dict(), strict=True)
                with torch.no_grad():
                    logits = on(x)
                    logits2, density = on(x, return_density=True)
                    logits3, density3 = on.forward_with_aux(x)
                    self.assertIsInstance(logits, torch.Tensor)
                    self.assertEqual(tuple(logits.shape), (2, 24, 19))
                    self.assertTrue(torch.allclose(logits, logits2))
                    self.assertTrue(torch.allclose(logits, logits3))
                    self.assertEqual(tuple(density.shape), (2, 24, 1))
                    self.assertTrue(bool((density >= 0).all()))
                    self.assertTrue(torch.allclose(density, density3))
                    self.assertLess(float(density.mean()), 0.2)
                    self.assertEqual(len(on.forward_with_shuffle(x)), 2)
                    self.assertEqual(
                        len(on.forward_with_shuffle(x, return_density=True)), 3)
                    self.assertEqual(
                        len(on.forward_with_shuffle(x, return_embed=True)), 3)
                    self.assertEqual(len(on.forward_with_shuffle(
                        x, return_embed=True, return_density=True)), 4)
                with self.assertRaisesRegex(ValueError, 'use_density_head=False'):
                    off(x, return_density=True)
                with self.assertRaisesRegex(ValueError, 'use_density_head=False'):
                    off.forward_with_aux(x)

    def test_train_smoke_moderntcn_density_updates_head_both_arches(self):
        import io
        from contextlib import redirect_stdout
        rec_pos = EmRelabelExp088aTests._positive_record()
        rec_neg = EmRelabelExp088aTests._positive_record(name='neg.mp4', gt=0)
        for studio_arch in ('v22_moderntcn', 'v22_moderntcn_gru'):
            for loss_mode in ('legacy', 'clean4'):
                with self.subTest(studio_arch=studio_arch, loss_mode=loss_mode):
                    # train() seeds torch before constructing StudioModernTcn.
                    torch.manual_seed(42)
                    init = v20.StudioModernTcn(
                        hidden=16,
                        use_top_gru=(studio_arch == 'v22_moderntcn_gru'),
                        use_density_head=True,
                    )
                    w0 = init.density_head.weight.detach().clone()
                    b0 = init.density_head.bias.detach().clone()
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        _, studio, _, _ = v20.train(
                            [rec_pos, rec_neg], epochs=1, batch_size=2,
                            device='cpu', val_records=[rec_pos, rec_neg],
                            studio_only=True, studio_arch=studio_arch,
                            studio_hidden=16, warmup_epochs=0, use_ema=False,
                            loss_mode=loss_mode, use_density_head=True,
                            density_ot_weight=0.1, density_count_weight=0.5)
                    self.assertIsInstance(studio, v20.StudioModernTcn)
                    self.assertEqual(
                        studio.use_top_gru, studio_arch == 'v22_moderntcn_gru')
                    self.assertIn('[exp-089a] density OT loss ON', buf.getvalue())
                    self.assertIn('density=', buf.getvalue())
                    self.assertTrue(studio.use_density_head)
                    self.assertIn('density_head.weight', studio.state_dict())
                    self.assertFalse(torch.allclose(
                        studio.density_head.weight.detach(), w0))
                    self.assertFalse(torch.allclose(
                        studio.density_head.bias.detach(), b0))
                    with torch.no_grad():
                        logits, density = studio(
                            torch.randn(1, 32, v20.NUM_CHANNELS),
                            return_density=True)
                    self.assertEqual(tuple(logits.shape), (1, 32, 19))
                    self.assertTrue(bool((density >= 0).all()))


if __name__ == '__main__':
    unittest.main()

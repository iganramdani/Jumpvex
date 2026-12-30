use crate::*;
use crate::audio::REF3_SPEC_LEN;
use crate::mini_var::trick_argmax;
use pyo3::prelude::*;

#[pyfunction]
fn py_interpolate_peak_ms(
    y_prev: f32,
    y_curr: f32,
    y_next: f32,
    frame_timestamp_ms: f64,
    frame_step_ms: f64,
) -> f64 {
    interpolate_peak_ms(y_prev, y_curr, y_next, frame_timestamp_ms, frame_step_ms)
}

#[pyfunction]
fn py_one_euro_filter_series(
    values: Vec<f32>,
    dt_sec: f32,
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
) -> Vec<f32> {
    let mut filter = OneEuroFilter::new(min_cutoff, beta, d_cutoff);
    values.into_iter().map(|v| filter.filter(v, dt_sec)).collect()
}

#[pyfunction]
#[pyo3(signature = (impact_band, whoosh_band, hpss_window=11, coincidence_window=9, min_impact_perc=0.015, min_whoosh_perc=0.003))]
fn py_hpss_subband_isolate(
    impact_band: Vec<f32>,
    whoosh_band: Vec<f32>,
    hpss_window: usize,
    coincidence_window: usize,
    min_impact_perc: f32,
    min_whoosh_perc: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = impact_band.len().min(whoosh_band.len());
    let mut out_imp = vec![0.0f32; n];
    let mut out_who = vec![0.0f32; n];
    let mut out_gated = vec![0.0f32; n];
    hpss_subband_isolate_batch(
        &impact_band,
        &whoosh_band,
        hpss_window,
        coincidence_window,
        min_impact_perc,
        min_whoosh_perc,
        &mut out_imp,
        &mut out_who,
        &mut out_gated,
    );
    (out_imp, out_who, out_gated)
}

#[pyfunction]
#[pyo3(signature = (impact_band, whoosh_band, hpss_window=11, coincidence_window=9, min_impact_perc=0.015, min_whoosh_perc=0.003))]
fn py_hpss_subband_isolate_causal(
    impact_band: Vec<f32>,
    whoosh_band: Vec<f32>,
    hpss_window: usize,
    coincidence_window: usize,
    min_impact_perc: f32,
    min_whoosh_perc: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = impact_band.len().min(whoosh_band.len());
    let mut out_imp = vec![0.0f32; n];
    let mut out_who = vec![0.0f32; n];
    let mut out_gated = vec![0.0f32; n];
    hpss_subband_isolate_causal_batch(
        &impact_band,
        &whoosh_band,
        hpss_window,
        coincidence_window,
        min_impact_perc,
        min_whoosh_perc,
        &mut out_imp,
        &mut out_who,
        &mut out_gated,
    );
    (out_imp, out_who, out_gated)
}

#[pyfunction]
#[pyo3(signature = (samples, sample_rate=16000.0, cutoff_hz=80.0))]
fn py_highpass_wind_filter(samples: Vec<f32>, sample_rate: f32, cutoff_hz: f32) -> Vec<f32> {
    let mut out = samples;
    let mut z1 = 0.0f32;
    let mut z2 = 0.0f32;
    highpass_wind_filter_in_place(&mut out, sample_rate, cutoff_hz, &mut z1, &mut z2);
    out
}

#[pyfunction]
fn py_aggregate_chunk_gate_prob(weighted_sum: f64, weight_total: i64) -> Option<f32> {
    let v = aggregate_chunk_gate_prob(weighted_sum, weight_total);
    if v.is_finite() { Some(v) } else { None }
}

#[pyfunction]
#[pyo3(signature = (values, top_k_frac=0.35, min_k=2))]
fn py_top_k_mean_prob(values: Vec<f32>, top_k_frac: f32, min_k: usize) -> Option<f32> {
    let v = top_k_mean_prob(&values, top_k_frac, min_k);
    if v.is_finite() { Some(v) } else { None }
}

#[pyfunction]
fn py_trimmed_mean_prob(values: Vec<f32>) -> Option<f32> {
    let v = trimmed_mean_prob(&values);
    if v.is_finite() { Some(v) } else { None }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    pose_prob,
    handle_prob=None,
    eye_scale_conf=0.0,
    whip_prob=None,
    audio_conf=0.0,
    global_gate_prob=None,
    mini_var_enabled=true,
    ropeless_veto_threshold=0.18,
    min_eye_scale_confidence=0.35,
    max_ears_for_veto=0.35,
    strong_eyes_override_threshold=0.12,
    strong_eyes_override_min_scale=0.40,
    studio_global_gate_threshold=0.50,
    strong_eyes_positive_shield=0.85,
    strong_eyes_positive_shield_min_scale=0.50,
    strong_eyes_positive_shield_min_gate=0.30
))]
fn py_evaluate_mini_var_gate(
    pose_prob: f32,
    handle_prob: Option<f32>,
    eye_scale_conf: f32,
    whip_prob: Option<f32>,
    audio_conf: f32,
    global_gate_prob: Option<f32>,
    mini_var_enabled: bool,
    ropeless_veto_threshold: f32,
    min_eye_scale_confidence: f32,
    max_ears_for_veto: f32,
    strong_eyes_override_threshold: f32,
    strong_eyes_override_min_scale: f32,
    studio_global_gate_threshold: f32,
    strong_eyes_positive_shield: f32,
    strong_eyes_positive_shield_min_scale: f32,
    strong_eyes_positive_shield_min_gate: f32,
) -> (bool, bool, bool, f32, Option<f32>, i32, i32) {
    let inp = MiniVarGateInput {
        pose_prob,
        handle_prob: handle_prob.unwrap_or(f32::NAN),
        eye_scale_conf,
        whip_prob: whip_prob.unwrap_or(f32::NAN),
        audio_conf,
        global_gate_prob: global_gate_prob.unwrap_or(f32::NAN),
        mini_var_enabled,
        ropeless_veto_threshold,
        min_eye_scale_confidence,
        max_ears_for_veto,
        strong_eyes_override_threshold,
        strong_eyes_override_min_scale,
        studio_global_gate_threshold,
        strong_eyes_positive_shield,
        strong_eyes_positive_shield_min_scale,
        strong_eyes_positive_shield_min_gate,
    };
    let out = evaluate_mini_var_gate(&inp);
    let valid_gate = global_gate_prob
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0));
    (
        out.ropeless_veto,
        out.global_gate_veto,
        out.eyes_veto,
        out.fused_final,
        valid_gate,
        out.reason_code,
        out.active_refs,
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    curr_y,
    prev_y,
    prev2_y,
    bg_mask,
    w,
    h,
    learn_static_mask=false,
    use_3frame=true,
    luma_delta_hist=None,
    hist_head=0,
    hist_count=0,
    dt_ms=33.333
))]
fn py_evaluate_optical_roi_radon_3frame(
    curr_y: Vec<u8>,
    prev_y: Vec<u8>,
    prev2_y: Vec<u8>,
    bg_mask: Vec<u8>,
    w: usize,
    h: usize,
    learn_static_mask: bool,
    use_3frame: bool,
    luma_delta_hist: Option<Vec<f32>>,
    hist_head: usize,
    hist_count: usize,
    dt_ms: f32,
) -> (f32, f32, f32, f32, f32, bool, bool, i32, Vec<u8>, Vec<f32>, usize, usize) {
    let mut mask = bg_mask;
    let mut hist = [0.0f32; OPTICAL_FLICKER_HISTORY];
    if let Some(h_in) = luma_delta_hist {
        for (i, v) in h_in.iter().take(OPTICAL_FLICKER_HISTORY).enumerate() {
            hist[i] = *v;
        }
    }
    let mut head = hist_head % OPTICAL_FLICKER_HISTORY;
    let mut count = hist_count.min(OPTICAL_FLICKER_HISTORY);
    let r = evaluate_optical_roi_radon_3frame(
        &curr_y,
        &prev_y,
        &prev2_y,
        &mut mask,
        w,
        h,
        learn_static_mask,
        use_3frame,
        &mut hist,
        &mut head,
        &mut count,
        dt_ms,
    );
    (
        r.streak_energy,
        r.raw_diff_energy,
        r.mean_luma,
        r.edge_contrast,
        r.flicker_ratio,
        r.is_flicker_suppressed,
        r.is_broad_band,
        r.best_slope,
        mask,
        hist.to_vec(),
        head,
        count,
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    curr_y,
    prev_y,
    bg_mask,
    w,
    h,
    learn_static_mask=false,
    luma_delta_hist=None,
    hist_head=0,
    hist_count=0,
    dt_ms=33.333
))]
fn py_evaluate_optical_roi_diff(
    curr_y: Vec<u8>,
    prev_y: Vec<u8>,
    bg_mask: Vec<u8>,
    w: usize,
    h: usize,
    learn_static_mask: bool,
    luma_delta_hist: Option<Vec<f32>>,
    hist_head: usize,
    hist_count: usize,
    dt_ms: f32,
) -> (f32, f32, f32, f32, f32, bool, Vec<u8>, Vec<f32>, usize, usize) {
    let mut mask = bg_mask;
    let mut hist = [0.0f32; OPTICAL_FLICKER_HISTORY];
    if let Some(h_in) = luma_delta_hist {
        for (i, v) in h_in.iter().take(OPTICAL_FLICKER_HISTORY).enumerate() {
            hist[i] = *v;
        }
    }
    let mut head = hist_head % OPTICAL_FLICKER_HISTORY;
    let mut count = hist_count.min(OPTICAL_FLICKER_HISTORY);
    let r = evaluate_optical_roi_diff(
        &curr_y,
        &prev_y,
        &mut mask,
        w,
        h,
        learn_static_mask,
        &mut hist,
        &mut head,
        &mut count,
        dt_ms,
    );
    (
        r.streak_energy,
        r.raw_diff_energy,
        r.mean_luma,
        r.edge_contrast,
        r.flicker_ratio,
        r.is_flicker_suppressed,
        mask,
        hist.to_vec(),
        head,
        count,
    )
}

#[pyfunction]
fn py_fft_radix2_in_place(mut re: Vec<f32>, mut im: Vec<f32>) -> PyResult<(Vec<f32>, Vec<f32>)> {
    if !fft_radix2_in_place(&mut re, &mut im) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "fft_radix2_in_place requires matching power-of-two lengths in [2, 16384]",
        ));
    }
    Ok((re, im))
}

#[pyfunction]
fn py_compute_ref3_log_mel_2ch(
    pcm: Vec<f32>,
    apply_hpf: bool,
    pad_short_clips: bool,
) -> (Vec<f32>, f32) {
    let mut out = vec![0.0f32; REF3_SPEC_LEN];
    let perc = compute_ref3_log_mel_2ch(&pcm, apply_hpf, pad_short_clips, &mut out);
    (out, perc)
}

#[pyfunction]
fn py_compute_ref3_audio_confidence(rms_db: f32, percussive_ratio: f32) -> f32 {
    compute_ref3_audio_confidence(rms_db, percussive_ratio)
}

#[pyfunction]
fn py_map_upright_norm_to_raw_bitmap(
    norm_x: f32,
    norm_y: f32,
    raw_w: i32,
    raw_h: i32,
    rotation_degrees: i32,
) -> (f32, f32) {
    map_upright_norm_to_raw_bitmap(norm_x, norm_y, raw_w, raw_h, rotation_degrees)
}

#[pyfunction]
fn py_compute_eye_scale_confidence(torso_px: f32, frame_height_px: f32) -> f32 {
    compute_eye_scale_confidence(torso_px, frame_height_px)
}

#[pyfunction]
fn py_compute_resolution_aware_eye_scale_confidence(
    torso_px: f32,
    frame_height_px: f32,
    raw_bitmap_min_dim_px: i32,
    raw_crop_side_px: f32,
) -> f32 {
    compute_resolution_aware_eye_scale_confidence(
        torso_px,
        frame_height_px,
        raw_bitmap_min_dim_px,
        raw_crop_side_px,
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
fn py_decode_simcc_1d(
    simcc_x: Vec<f32>,
    simcc_y: Vec<f32>,
    num_keypoints: usize,
    num_bins_x: usize,
    num_bins_y: usize,
    split_ratio: f32,
    window_radius: i32,
    temperature: f32,
) -> PyResult<Vec<f32>> {
    if num_keypoints == 0
        || num_bins_x == 0
        || num_bins_y == 0
        || !split_ratio.is_finite()
        || split_ratio <= 0.0
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "decode_simcc_1d received invalid dimensions or split_ratio",
        ));
    }
    let Some(req_x) = num_keypoints.checked_mul(num_bins_x) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "decode_simcc_1d x dimension overflow",
        ));
    };
    let Some(req_y) = num_keypoints.checked_mul(num_bins_y) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "decode_simcc_1d y dimension overflow",
        ));
    };
    let Some(out_len) = num_keypoints.checked_mul(3) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "decode_simcc_1d output dimension overflow",
        ));
    };
    if simcc_x.len() < req_x || simcc_y.len() < req_y {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "decode_simcc_1d received buffer shorter than num_keypoints * num_bins",
        ));
    }
    let mut out = vec![0.0f32; out_len];
    if !decode_simcc_1d(
        &simcc_x,
        &simcc_y,
        num_keypoints,
        num_bins_x,
        num_bins_y,
        split_ratio,
        window_radius,
        temperature,
        &mut out,
    ) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "decode_simcc_1d received invalid dimensions or buffer lengths",
        ));
    }
    Ok(out)
}

#[pyfunction]
#[allow(clippy::useless_conversion)]
fn py_eval_catmull_rom_6ch_batch(in_packed: Vec<f32>, count: usize, u: f32) -> PyResult<Vec<f32>> {
    if count == 0 || !u.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eval_catmull_rom_6ch_batch requires count > 0 and finite u",
        ));
    }
    let Some(req_in) = count.checked_mul(24) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eval_catmull_rom_6ch_batch input dimension overflow",
        ));
    };
    let Some(req_out) = count.checked_mul(6) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eval_catmull_rom_6ch_batch output dimension overflow",
        ));
    };
    if in_packed.len() < req_in {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eval_catmull_rom_6ch_batch received buffer shorter than count * 24",
        ));
    }
    let mut out = vec![0.0f32; req_out];
    if !eval_catmull_rom_6ch_batch(&in_packed, count, u, &mut out) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eval_catmull_rom_6ch_batch received invalid count or buffer lengths",
        ));
    }
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_one_euro_pose_step(
    raw_x: Vec<f32>,
    raw_y: Vec<f32>,
    raw_z: Vec<f32>,
    raw_valid: Vec<u8>,
    prev_valid: Vec<u8>,
    dt_sec: f32,
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    hard_reset: bool,
    mut norm_x: Vec<f32>,
    mut norm_y: Vec<f32>,
    mut norm_z: Vec<f32>,
    mut dx_ema: Vec<f32>,
    mut dy_ema: Vec<f32>,
    mut out_valid: Vec<u8>,
) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<u8>)> {
    let count = raw_x.len();
    if !one_euro_pose_step(
        &raw_x,
        &raw_y,
        &raw_z,
        &raw_valid,
        &prev_valid,
        count,
        dt_sec,
        min_cutoff,
        beta,
        d_cutoff,
        hard_reset,
        &mut norm_x,
        &mut norm_y,
        &mut norm_z,
        &mut dx_ema,
        &mut dy_ema,
        &mut out_valid,
    ) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "one_euro_pose_step received mismatched buffer lengths",
        ));
    }
    Ok((norm_x, norm_y, norm_z, dx_ema, dy_ema, out_valid))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_rts_zero_phase_kalman_1d(
    meas: Vec<f32>,
    conf: Vec<f32>,
    has_meas: Vec<u8>,
    dt_arr: Vec<f32>,
    start_idx: usize,
    end_idx: usize,
    r_base: f32,
    q_accel: f32,
) -> PyResult<Vec<f32>> {
    let mut out = vec![0.0f32; meas.len()];
    if !rts_zero_phase_kalman_1d(
        &meas, &conf, &has_meas, &dt_arr, start_idx, end_idx, r_base, q_accel, &mut out,
    ) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "rts_zero_phase_kalman_1d received invalid indices or buffer lengths",
        ));
    }
    Ok(out)
}

#[pyfunction]
fn py_compute_percentile_f32(values: Vec<f32>, percentile: f32) -> f32 {
    compute_percentile_f32(&values, values.len(), percentile)
}

#[pyfunction]
fn py_compute_autocorrelation_sqi(samples: Vec<f32>, min_lag: usize, max_lag: usize) -> f32 {
    compute_autocorrelation_sqi(&samples, samples.len(), min_lag, max_lag)
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
fn py_decode_offline_viterbi_dp(
    timestamps_ms: Vec<i64>,
    p_jump: Vec<f32>,
    p_active: Vec<f32>,
    p_trip: Vec<f32>,
    lift_mm: Vec<f32>,
    distal_conf: Vec<f32>,
    flags: Vec<u8>,
    score_threshold: f32,
    active_weight: f32,
    min_refractory_ms: i64,
    min_kinematic_lift: f32,
    min_hip_lift: f32,
    min_distal_conf: f32,
    default_leg_height_mm: f32,
    offline_split_gap_ms: i64,
) -> PyResult<Vec<(i32, i64, f64, f32)>> {
    if offline_split_gap_ms <= 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_decode_offline_viterbi_dp requires offline_split_gap_ms > 0",
        ));
    }
    let n = timestamps_ms.len();
    if n > MAX_CONSENSUS_FRAMES {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_decode_offline_viterbi_dp exceeds MAX_CONSENSUS_FRAMES",
        ));
    }
    if p_jump.len() != n
        || p_active.len() != n
        || p_trip.len() != n
        || lift_mm.len() != n
        || distal_conf.len() != n
        || flags.len() != n
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_decode_offline_viterbi_dp requires all 7 input arrays to have equal length",
        ));
    }
    if n < 3 {
        return Ok(Vec::new());
    }
    let mut out_fi = vec![0i32; n];
    let mut out_ts = vec![0i64; n];
    let mut out_sub = vec![0.0f64; n];
    let mut out_sc = vec![0.0f32; n];
    let kept = decode_offline_viterbi_dp(
        &timestamps_ms,
        &p_jump,
        &p_active,
        &p_trip,
        &lift_mm,
        &distal_conf,
        &flags,
        score_threshold,
        active_weight,
        min_refractory_ms,
        min_kinematic_lift,
        min_hip_lift,
        min_distal_conf,
        default_leg_height_mm,
        offline_split_gap_ms,
        &mut out_fi,
        &mut out_ts,
        &mut out_sub,
        &mut out_sc,
    );
    Ok((0..kept)
        .map(|k| (out_fi[k], out_ts[k], out_sub[k], out_sc[k]))
        .collect())
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
#[pyo3(signature = (
    timestamps_ms,
    landmarks_xyzc_flat,
    eff_w,
    eff_h,
    has_world_3d=true,
    z_is_torso_normalized=false,
    audio_whip_flux=None,
    audio_local_mad_z=None,
    optical_knee_ankle_energy=None,
    present_masks=None
))]
fn py_extract_jvf8_sequence(
    timestamps_ms: Vec<i64>,
    landmarks_xyzc_flat: Vec<f32>,
    eff_w: i32,
    eff_h: i32,
    has_world_3d: bool,
    z_is_torso_normalized: bool,
    audio_whip_flux: Option<Vec<f32>>,
    audio_local_mad_z: Option<Vec<f32>>,
    optical_knee_ankle_energy: Option<Vec<f32>>,
    present_masks: Option<Vec<u32>>,
) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let t_len = timestamps_ms.len();
    let Some(req_lm) = t_len.checked_mul(JVF8_NUM_LANDMARKS * 4) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_extract_jvf8_sequence sequence length overflow",
        ));
    };
    if landmarks_xyzc_flat.len() != req_lm {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_extract_jvf8_sequence requires landmarks_xyzc_flat of length T * 68",
        ));
    }
    if let Some(ref w) = audio_whip_flux {
        if w.len() != t_len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_extract_jvf8_sequence audio_whip_flux length must match timestamps_ms",
            ));
        }
    }
    if let Some(ref m) = audio_local_mad_z {
        if m.len() != t_len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_extract_jvf8_sequence audio_local_mad_z length must match timestamps_ms",
            ));
        }
    }
    if let Some(ref o) = optical_knee_ankle_energy {
        if o.len() != t_len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_extract_jvf8_sequence optical_knee_ankle_energy length must match timestamps_ms",
            ));
        }
    }
    if let Some(ref pm) = present_masks {
        if pm.len() != t_len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_extract_jvf8_sequence present_masks length must match timestamps_ms",
            ));
        }
    }

    let mut extractor = Jvf8ExtractorState::new();
    let mut out_feats = vec![0.0f32; t_len * JVF8_NUM_CHANNELS];
    let mut out_aux = vec![0.0f32; t_len * 8];
    let all_present = (1u32 << JVF8_NUM_LANDMARKS) - 1;

    for (t, &ts_ms) in timestamps_ms.iter().enumerate() {
        let mut lms = [[0.0f32; 4]; JVF8_NUM_LANDMARKS];
        let base_lm = t * (JVF8_NUM_LANDMARKS * 4);
        for (k, slot) in lms.iter_mut().enumerate() {
            let off = base_lm + k * 4;
            slot[0] = landmarks_xyzc_flat[off];
            slot[1] = landmarks_xyzc_flat[off + 1];
            slot[2] = landmarks_xyzc_flat[off + 2];
            slot[3] = landmarks_xyzc_flat[off + 3];
        }
        let whip = audio_whip_flux.as_ref().map_or(0.0, |v| v[t]);
        let mad = audio_local_mad_z.as_ref().map_or(0.0, |v| v[t]);
        let opt = optical_knee_ankle_energy.as_ref().map_or(0.0, |v| v[t]);
        let pmask = present_masks.as_ref().map_or(all_present, |v| v[t]);

        let step_in = Jvf8StepInput {
            timestamp_ns: ts_ms.saturating_mul(1_000_000),
            image_width: eff_w,
            image_height: eff_h,
            has_world_3d,
            z_is_torso_normalized,
            audio_hpss_whip_flux: whip,
            audio_local_mad_z: mad,
            optical_knee_ankle_energy: opt,
            present_mask: pmask,
            landmarks_xyzc: lms,
        };
        let res = extractor.step(&step_in);
        let f_off = t * JVF8_NUM_CHANNELS;
        out_feats[f_off..f_off + JVF8_NUM_CHANNELS].copy_from_slice(&res.channels);

        let a_off = t * 8;
        out_aux[a_off] = res.torso_scale_px;
        out_aux[a_off + 1] = res.leg_scale_px;
        out_aux[a_off + 2] = res.ankle_jerk_norm_per_sec3;
        out_aux[a_off + 3] = res.landing_asymmetry_norm;
        out_aux[a_off + 4] = res.wrist_z_offset_norm;
        out_aux[a_off + 5] = if res.is_front_facing { 1.0 } else { 0.0 };
        out_aux[a_off + 6] = if res.is_trip_jerk_flag { 1.0 } else { 0.0 };
        out_aux[a_off + 7] = if res.is_walking_step_flag { 1.0 } else { 0.0 };
    }

    Ok((out_feats, out_aux))
}

#[pyfunction]
#[pyo3(signature = (
    flight_ms,
    jump_amplitude,
    rolling_jump_amp,
    multi_pass_evidence,
    neural_ready=false,
    neural_rope_idx=0,
    neural_rope_logit=0.0
))]
fn py_classify_multiplicity(
    flight_ms: i64,
    jump_amplitude: f32,
    rolling_jump_amp: f32,
    multi_pass_evidence: i32,
    neural_ready: bool,
    neural_rope_idx: i32,
    neural_rope_logit: f32,
) -> i32 {
    classify_multiplicity(
        flight_ms,
        jump_amplitude,
        rolling_jump_amp,
        multi_pass_evidence,
        neural_ready,
        neural_rope_idx,
        neural_rope_logit,
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_evaluate_eb_2d_geometry(
    yaw_or_front_ok: bool,
    allow_occlusion_fallback: bool,
    l_sh_x: f32,
    l_sh_y: f32,
    l_elb_x: f32,
    l_elb_y: f32,
    l_wr_x: f32,
    l_wr_y: f32,
    l_wr_conf: f32,
    r_sh_x: f32,
    r_sh_y: f32,
    r_elb_x: f32,
    r_elb_y: f32,
    r_wr_x: f32,
    r_wr_y: f32,
    r_wr_conf: f32,
    hip_mid_x: f32,
    hip_mid_y: f32,
    torso_scale: f32,
    wrist_span_norm: f32,
) -> bool {
    evaluate_eb_2d_geometry(
        yaw_or_front_ok,
        allow_occlusion_fallback,
        l_sh_x,
        l_sh_y,
        l_elb_x,
        l_elb_y,
        l_wr_x,
        l_wr_y,
        l_wr_conf,
        r_sh_x,
        r_sh_y,
        r_elb_x,
        r_elb_y,
        r_wr_x,
        r_wr_y,
        r_wr_conf,
        hip_mid_x,
        hip_mid_y,
        torso_scale,
        wrist_span_norm,
    )
}

#[pyfunction]
#[pyo3(signature = (
    fallback_move_ordinal,
    cycle_dt_ms=-1,
    is_degraded_fallback=false,
    rope_mult_logits=None,
    arm_logits=None,
    leg_logits=None
))]
fn py_resolve_studio_onnx_move(
    fallback_move_ordinal: i32,
    cycle_dt_ms: i64,
    is_degraded_fallback: bool,
    rope_mult_logits: Option<Vec<f32>>,
    arm_logits: Option<Vec<f32>>,
    leg_logits: Option<Vec<f32>>,
) -> i32 {
    let rope = rope_mult_logits.and_then(|v| {
        if v.len() >= 3 {
            Some([v[0], v[1], v[2]])
        } else {
            None
        }
    });
    let arm = arm_logits.and_then(|v| {
        if v.len() >= 4 {
            Some([v[0], v[1], v[2], v[3]])
        } else {
            None
        }
    });
    let leg = leg_logits.and_then(|v| {
        if v.len() >= 5 {
            Some([v[0], v[1], v[2], v[3], v[4]])
        } else {
            None
        }
    });
    resolve_studio_onnx_move(
        fallback_move_ordinal,
        cycle_dt_ms,
        is_degraded_fallback,
        rope,
        arm,
        leg,
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyo3(signature = (
    flight_ms,
    jump_gap_ms,
    jump_amplitude,
    rolling_jump_amp,
    audio_bursts_in_flight,
    visual_rope_passes_in_flight,
    had_cross=false,
    had_high_knee=false,
    had_toad=false,
    had_side_swing=false,
    had_heel_toe=false,
    had_boxer=false,
    had_skiers=false,
    had_eb_behind_back=false,
    had_mic_release=false,
    cadence_dropped_and_resumed=false,
    neural_ready=false,
    rope_mult_logits=None,
    arm_logits=None,
    leg_logits=None
))]
fn py_resolve_trick_factorized(
    flight_ms: i64,
    jump_gap_ms: i64,
    jump_amplitude: f32,
    rolling_jump_amp: f32,
    audio_bursts_in_flight: i32,
    visual_rope_passes_in_flight: i32,
    had_cross: bool,
    had_high_knee: bool,
    had_toad: bool,
    had_side_swing: bool,
    had_heel_toe: bool,
    had_boxer: bool,
    had_skiers: bool,
    had_eb_behind_back: bool,
    had_mic_release: bool,
    cadence_dropped_and_resumed: bool,
    neural_ready: bool,
    rope_mult_logits: Option<Vec<f32>>,
    arm_logits: Option<Vec<f32>>,
    leg_logits: Option<Vec<f32>>,
) -> (
    i32,
    f32,
    i32,
    f32,
    i32,
    i32,
    i32,
    i32,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
) {
    let (rope_opt, rope_idx, rope_logit) = match rope_mult_logits {
        Some(ref v) if !v.is_empty() => {
            let idx = trick_argmax(v);
            let logit = v[idx];
            let arr = if v.len() >= 3 {
                Some([v[0], v[1], v[2]])
            } else {
                None
            };
            (arr, idx as i32, logit)
        }
        _ => (None, 0, 0.0),
    };
    let arm_opt = arm_logits.and_then(|v| {
        if v.len() >= 4 {
            Some([v[0], v[1], v[2], v[3]])
        } else {
            None
        }
    });
    let leg_opt = leg_logits.and_then(|v| {
        if v.len() >= 5 {
            Some([v[0], v[1], v[2], v[3], v[4]])
        } else {
            None
        }
    });
    let inp = TrickFactorizedInput {
        flight_ms,
        jump_gap_ms,
        jump_amplitude,
        rolling_jump_amp,
        audio_bursts_in_flight,
        visual_rope_passes_in_flight,
        had_cross,
        had_high_knee,
        had_toad,
        had_side_swing,
        had_heel_toe,
        had_boxer,
        had_skiers,
        had_eb_behind_back,
        had_mic_release,
        cadence_dropped_and_resumed,
        neural_ready,
        rope_mult_logits: rope_opt,
        arm_logits: arm_opt,
        leg_logits: leg_opt,
        neural_rope_idx: rope_idx,
        neural_rope_logit: rope_logit,
    };
    let out = resolve_trick_factorized(&inp);
    (
        out.top1_move_ordinal,
        out.top1_confidence,
        out.top2_move_ordinal,
        out.top2_confidence,
        out.arm_factor_ordinal,
        out.leg_factor_ordinal,
        out.mult_factor_ordinal,
        out.release_factor_ordinal,
        out.arm_log_odds.to_vec(),
        out.leg_log_odds.to_vec(),
        out.mult_log_odds.to_vec(),
        out.release_log_odds.to_vec(),
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
#[pyo3(signature = (
    timestamps_ms,
    feat8_flat=None,
    max_gap_ms=1000,
    use_features=true,
    min_pose_conf=0.30,
    min_low_conf_frames=15,
    min_activity_delta=0.008,
    min_idle_frames=30
))]
fn py_session_consensus_split(
    timestamps_ms: Vec<i64>,
    feat8_flat: Option<Vec<f32>>,
    max_gap_ms: i64,
    use_features: bool,
    min_pose_conf: f64,
    min_low_conf_frames: i32,
    min_activity_delta: f64,
    min_idle_frames: i32,
) -> PyResult<Vec<(i32, i32)>> {
    if max_gap_ms <= 0 || min_low_conf_frames <= 0 || min_idle_frames <= 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_session_consensus_split requires positive max_gap_ms, min_low_conf_frames, and min_idle_frames",
        ));
    }
    if !min_pose_conf.is_finite() || !min_activity_delta.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_session_consensus_split requires finite min_pose_conf and min_activity_delta",
        ));
    }
    let n = timestamps_ms.len();
    if n > MAX_CONSENSUS_FRAMES {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_session_consensus_split exceeds MAX_CONSENSUS_FRAMES",
        ));
    }
    let Some(req_feat) = n.checked_mul(CONSENSUS_FEAT8_STRIDE) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_session_consensus_split feature dimension overflow",
        ));
    };
    let feat_slice: &[f32] = match feat8_flat.as_deref() {
        Some(f) => {
            if use_features && f.len() != req_feat {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "py_session_consensus_split requires feat8_flat of length T * 8 when use_features=True",
                ));
            }
            if !use_features && !f.is_empty() && f.len() != req_feat {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "py_session_consensus_split non-empty feat8_flat must have length T * 8",
                ));
            }
            f
        }
        None => {
            if use_features && n > 0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "py_session_consensus_split requires feat8_flat when use_features=True",
                ));
            }
            &[]
        }
    };
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![(0i32, 0i32); n];
    let Some(cnt) = session_consensus_split(
        &timestamps_ms,
        feat_slice,
        n,
        max_gap_ms,
        use_features,
        min_pose_conf,
        min_low_conf_frames as usize,
        min_activity_delta,
        min_idle_frames as usize,
        &mut out,
    ) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_session_consensus_split invalid configuration",
        ));
    };
    out.truncate(cnt);
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    feat8_flat,
    window_len,
    model_score=1.0,
    min_model_score=0.54,
    min_kinematic_lift=0.020,
    min_hip_lift=0.012,
    min_distal_conf=0.40,
    min_wrist_activity=0.0,
    allow_audio_bypass=false,
    kinematic_only=false
))]
fn py_session_consensus_eval_peak(
    feat8_flat: Vec<f32>,
    window_len: usize,
    model_score: f64,
    min_model_score: f64,
    min_kinematic_lift: f64,
    min_hip_lift: f64,
    min_distal_conf: f64,
    min_wrist_activity: f64,
    allow_audio_bypass: bool,
    kinematic_only: bool,
) -> bool {
    if kinematic_only {
        passes_kinematic_jump_gate_feat8(
            &feat8_flat,
            window_len,
            min_kinematic_lift,
            min_hip_lift,
            min_distal_conf,
        )
    } else {
        passes_peak_consensus_gate_feat8(
            &feat8_flat,
            window_len,
            model_score,
            min_model_score,
            min_kinematic_lift,
            min_hip_lift,
            min_distal_conf,
            min_wrist_activity,
            allow_audio_bypass,
        )
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity, clippy::useless_conversion)]
#[pyo3(signature = (
    timestamps_ms,
    hip_lift,
    curr_lift_mm,
    audio_z,
    p_jump,
    p_active,
    p_trip,
    flags
))]
fn py_mode_decoder_online_sequence(
    timestamps_ms: Vec<i64>,
    hip_lift: Vec<f32>,
    curr_lift_mm: Vec<f32>,
    audio_z: Vec<f32>,
    p_jump: Vec<f32>,
    p_active: Vec<f32>,
    p_trip: Vec<f32>,
    flags: Vec<u8>,
) -> PyResult<Vec<(i32, i32, i64, f64, i64, f32, f32)>> {
    let n = timestamps_ms.len();
    if n > MAX_CONSENSUS_FRAMES {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_mode_decoder_online_sequence exceeds MAX_CONSENSUS_FRAMES",
        ));
    }
    if hip_lift.len() != n
        || curr_lift_mm.len() != n
        || audio_z.len() != n
        || p_jump.len() != n
        || p_active.len() != n
        || p_trip.len() != n
        || flags.len() != n
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_mode_decoder_online_sequence requires equal-length input vectors",
        ));
    }
    let mut st = OnlineModeDecoderState::new();
    let mut events = Vec::new();
    for i in 0..n {
        let fl = flags[i];
        let inp = OnlineModeDecoderInput {
            timestamp_ms: timestamps_ms[i],
            hip_lift: hip_lift[i],
            curr_lift_mm: curr_lift_mm[i],
            audio_z: audio_z[i],
            p_jump: p_jump[i],
            p_active: p_active[i],
            p_trip: p_trip[i],
            is_trip_jerk_flag: (fl & 1) != 0,
            is_walking_step_flag: (fl & 2) != 0,
            is_degraded_fallback: (fl & 4) != 0,
        };
        let out = st.step(&inp);
        if out.event_kind != DECODER_EVENT_NONE {
            events.push((
                out.event_kind,
                out.source_code,
                out.timestamp_ms,
                out.sub_frame_timestamp_ms,
                out.flight_ms,
                out.confidence,
                out.jump_amplitude,
            ));
        }
    }
    Ok(events)
}

#[pyfunction]
#[allow(clippy::useless_conversion)]
#[pyo3(signature = (scores, timestamps_ms, threshold, max_gap_ms=40, min_refractory_ms=100))]
fn py_select_peak_indices(
    scores: Vec<f32>,
    timestamps_ms: Vec<i64>,
    threshold: f32,
    max_gap_ms: i64,
    min_refractory_ms: i64,
) -> PyResult<Vec<i32>> {
    if scores.len() != timestamps_ms.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_select_peak_indices requires equal-length scores and timestamps_ms",
        ));
    }
    if max_gap_ms <= 0 || min_refractory_ms < 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_select_peak_indices requires max_gap_ms > 0 and min_refractory_ms >= 0",
        ));
    }
    let n = scores.len();
    if n > MAX_CONSENSUS_FRAMES {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_select_peak_indices exceeds MAX_CONSENSUS_FRAMES",
        ));
    }
    if n < 3 {
        return Ok(Vec::new());
    }
    let mut out = vec![0i32; n];
    let kept = select_peak_indices(
        &scores,
        &timestamps_ms,
        threshold,
        max_gap_ms,
        min_refractory_ms,
        &mut out,
    );
    out.truncate(kept);
    Ok(out)
}

#[pyfunction]
#[allow(clippy::useless_conversion)]
#[pyo3(signature = (state_bytes, frame_w, frame_h, keypoints_xyc_flat=None))]
fn py_pose_roi_step(
    state_bytes: Vec<u8>,
    frame_w: usize,
    frame_h: usize,
    keypoints_xyc_flat: Option<Vec<f32>>,
) -> PyResult<(Vec<u8>, (f32, f32, f32, f32), bool)> {
    let mut tracker = if state_bytes.is_empty() {
        PoseRoiTrackerState::new()
    } else if state_bytes.len() >= POSE_ROI_STATE_BYTES {
        PoseRoiTrackerState::from_le_bytes(&state_bytes).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("invalid pose_roi state buffer")
        })?
    } else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_pose_roi_step state_bytes must be empty or >= 64 bytes",
        ));
    };

    let roi = if let Some(ref kpts) = keypoints_xyc_flat {
        if kpts.len() != POSE_ROI_KEYPOINTS_FLOATS {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_pose_roi_step keypoints_xyc_flat must have length 78 (26 * 3)",
            ));
        }
        tracker.update_from_keypoints(kpts, frame_w, frame_h)
    } else {
        tracker.current_roi(frame_w, frame_h, None)
    };

    let mut out_state = vec![0u8; POSE_ROI_STATE_BYTES];
    if !tracker.to_le_bytes(&mut out_state) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "failed to serialize pose_roi state",
        ));
    }
    Ok((out_state, (roi.x, roi.y, roi.w, roi.h), tracker.has_track))
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
#[pyo3(signature = (rgb_hwc_bytes, frame_w, frame_h, roi_x, roi_y, roi_w, roi_h, bgr_order=false))]
fn py_pose_roi_crop_normalize_rgb(
    rgb_hwc_bytes: Vec<u8>,
    frame_w: usize,
    frame_h: usize,
    roi_x: f32,
    roi_y: f32,
    roi_w: f32,
    roi_h: f32,
    bgr_order: bool,
) -> PyResult<Vec<f32>> {
    let roi = PoseRoiRect {
        x: roi_x,
        y: roi_y,
        w: roi_w,
        h: roi_h,
    };
    let mut out = vec![0.0f32; POSE_ROI_TENSOR_FLOATS];
    if !crop_normalize_rgb_u8_to_nchw_f32(&rgb_hwc_bytes, frame_w, frame_h, roi, bgr_order, &mut out) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_pose_roi_crop_normalize_rgb invalid frame/ROI bounds",
        ));
    }
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
#[pyo3(signature = (simcc_x, simcc_y, num_bins_x, num_bins_y, split_ratio, window_radius, temperature, roi_x, roi_y, roi_w, roi_h))]
fn py_decode_simcc_halpe26_unproject(
    simcc_x: Vec<f32>,
    simcc_y: Vec<f32>,
    num_bins_x: usize,
    num_bins_y: usize,
    split_ratio: f32,
    window_radius: i32,
    temperature: f32,
    roi_x: f32,
    roi_y: f32,
    roi_w: f32,
    roi_h: f32,
) -> PyResult<Vec<f32>> {
    let roi = PoseRoiRect {
        x: roi_x,
        y: roi_y,
        w: roi_w,
        h: roi_h,
    };
    let mut out = vec![0.0f32; POSE_ROI_KEYPOINTS_FLOATS];
    if !decode_simcc_halpe26_unproject(
        &simcc_x,
        &simcc_y,
        num_bins_x,
        num_bins_y,
        split_ratio,
        window_radius,
        temperature,
        roi,
        &mut out,
    ) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_decode_simcc_halpe26_unproject invalid SimCC/ROI inputs",
        ));
    }
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
#[pyo3(signature = (
    timestamps_ms,
    keypoints_xyc_flat,
    eff_w,
    eff_h,
    enable_ch12_wrist_orbit=false,
    audio_whip_flux=None,
    audio_local_mad_z=None,
    optical_knee_ankle_energy=None,
    present_masks=None
))]
fn py_extract_halpe26_sequence(
    timestamps_ms: Vec<i64>,
    keypoints_xyc_flat: Vec<f32>,
    eff_w: i32,
    eff_h: i32,
    enable_ch12_wrist_orbit: bool,
    audio_whip_flux: Option<Vec<f32>>,
    audio_local_mad_z: Option<Vec<f32>>,
    optical_knee_ankle_energy: Option<Vec<f32>>,
    present_masks: Option<Vec<u32>>,
) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let t_len = timestamps_ms.len();
    let Some(req_kpts) = t_len.checked_mul(POSE_ROI_KEYPOINTS_FLOATS) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_extract_halpe26_sequence sequence length overflow",
        ));
    };
    if keypoints_xyc_flat.len() != req_kpts {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "py_extract_halpe26_sequence requires keypoints_xyc_flat of length T * 78",
        ));
    }
    if let Some(ref w) = audio_whip_flux {
        if w.len() != t_len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_extract_halpe26_sequence audio_whip_flux length must match timestamps_ms",
            ));
        }
    }
    if let Some(ref m) = audio_local_mad_z {
        if m.len() != t_len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_extract_halpe26_sequence audio_local_mad_z length must match timestamps_ms",
            ));
        }
    }
    if let Some(ref o) = optical_knee_ankle_energy {
        if o.len() != t_len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_extract_halpe26_sequence optical_knee_ankle_energy length must match timestamps_ms",
            ));
        }
    }
    if let Some(ref pm) = present_masks {
        if pm.len() != t_len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "py_extract_halpe26_sequence present_masks length must match timestamps_ms",
            ));
        }
    }

    let mut extractor = Halpe26ExtractorState::new();
    let mut out_feats = vec![0.0f32; t_len * HALPE26_FEAT_NUM_CHANNELS];
    let mut out_aux = vec![0.0f32; t_len * 7];
    let all_present = (1u32 << HALPE26_NUM_KEYPOINTS) - 1;

    for (t, &ts_ms) in timestamps_ms.iter().enumerate() {
        let mut kpts = [[0.0f32; 3]; HALPE26_NUM_KEYPOINTS];
        let base_k = t * POSE_ROI_KEYPOINTS_FLOATS;
        for (k, slot) in kpts.iter_mut().enumerate() {
            let off = base_k + k * 3;
            slot[0] = keypoints_xyc_flat[off];
            slot[1] = keypoints_xyc_flat[off + 1];
            slot[2] = keypoints_xyc_flat[off + 2];
        }
        let whip = audio_whip_flux.as_ref().map_or(0.0, |v| v[t]);
        let mad = audio_local_mad_z.as_ref().map_or(0.0, |v| v[t]);
        let opt = optical_knee_ankle_energy.as_ref().map_or(0.0, |v| v[t]);
        let pmask = present_masks.as_ref().map_or(all_present, |v| v[t]);

        let step_in = Halpe26StepInput {
            timestamp_ns: ts_ms.saturating_mul(1_000_000),
            image_width: eff_w,
            image_height: eff_h,
            enable_ch12_wrist_orbit,
            audio_hpss_whip_flux: whip,
            audio_local_mad_z: mad,
            optical_knee_ankle_energy: opt,
            present_mask: pmask,
            keypoints_xyc: kpts,
        };
        let res = extractor.step(&step_in);
        let f_off = t * HALPE26_FEAT_NUM_CHANNELS;
        out_feats[f_off..f_off + HALPE26_FEAT_NUM_CHANNELS].copy_from_slice(&res.channels);

        let a_off = t * 7;
        out_aux[a_off] = res.torso_scale_px;
        out_aux[a_off + 1] = res.leg_scale_px;
        out_aux[a_off + 2] = res.ankle_jerk_norm_per_sec3;
        out_aux[a_off + 3] = res.landing_asymmetry_norm;
        out_aux[a_off + 4] = if res.is_front_facing { 1.0 } else { 0.0 };
        out_aux[a_off + 5] = if res.is_trip_jerk_flag { 1.0 } else { 0.0 };
        out_aux[a_off + 6] = if res.is_walking_step_flag { 1.0 } else { 0.0 };
    }
    Ok((out_feats, out_aux))
}

#[pymodule]
fn jumpvex_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_interpolate_peak_ms, m)?)?;
    m.add_function(wrap_pyfunction!(py_one_euro_filter_series, m)?)?;
    m.add_function(wrap_pyfunction!(py_hpss_subband_isolate, m)?)?;
    m.add_function(wrap_pyfunction!(py_hpss_subband_isolate_causal, m)?)?;
    m.add_function(wrap_pyfunction!(py_highpass_wind_filter, m)?)?;
    m.add_function(wrap_pyfunction!(py_aggregate_chunk_gate_prob, m)?)?;
    m.add_function(wrap_pyfunction!(py_top_k_mean_prob, m)?)?;
    m.add_function(wrap_pyfunction!(py_trimmed_mean_prob, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_mini_var_gate, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_optical_roi_radon_3frame, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_optical_roi_diff, m)?)?;
    m.add_function(wrap_pyfunction!(py_fft_radix2_in_place, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_ref3_log_mel_2ch, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_ref3_audio_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(py_map_upright_norm_to_raw_bitmap, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_eye_scale_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_resolution_aware_eye_scale_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_simcc_1d, m)?)?;
    m.add_function(wrap_pyfunction!(py_eval_catmull_rom_6ch_batch, m)?)?;
    m.add_function(wrap_pyfunction!(py_one_euro_pose_step, m)?)?;
    m.add_function(wrap_pyfunction!(py_rts_zero_phase_kalman_1d, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_percentile_f32, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_autocorrelation_sqi, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_offline_viterbi_dp, m)?)?;
    m.add_function(wrap_pyfunction!(py_extract_jvf8_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(py_classify_multiplicity, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_eb_2d_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(py_resolve_studio_onnx_move, m)?)?;
    m.add_function(wrap_pyfunction!(py_resolve_trick_factorized, m)?)?;
    m.add_function(wrap_pyfunction!(py_session_consensus_split, m)?)?;
    m.add_function(wrap_pyfunction!(py_session_consensus_eval_peak, m)?)?;
    m.add_function(wrap_pyfunction!(py_mode_decoder_online_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(py_select_peak_indices, m)?)?;
    m.add_function(wrap_pyfunction!(py_pose_roi_step, m)?)?;
    m.add_function(wrap_pyfunction!(py_pose_roi_crop_normalize_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_simcc_halpe26_unproject, m)?)?;
    m.add_function(wrap_pyfunction!(py_extract_halpe26_sequence, m)?)?;
    Ok(())
}

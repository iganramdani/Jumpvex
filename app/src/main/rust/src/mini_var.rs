use crate::dsp::{
    flush_denormal, interpolate_peak_ms, round_jvm_long, OFFLINE_MIN_CALIBRATED_LIFT_MM,
    OFFLINE_MIN_PHYSICAL_REFRACTORY_MS, OFFLINE_POST_TRIP_COOLDOWN_MS,
    OFFLINE_TRIP_PROB_THRESHOLD,
};


// ============================================================================
// [AI-PARITY] Single-Source Mini-VAR Pooling, Decision Gate & Studio Chunk Gate
// ============================================================================
pub const MINIVAR_BASE_W_POSE: f32 = 0.45;
pub const MINIVAR_BASE_W_EYES: f32 = 0.35;
pub const MINIVAR_BASE_W_EARS: f32 = 0.20;
pub const MINIVAR_MIN_EYES_FLOOR: f32 = 0.20;

pub const MINIVAR_STATUS_POSE_ONLY: i32 = 0;
pub const MINIVAR_STATUS_VERIFIED: i32 = 1;
pub const MINIVAR_STATUS_ROPELESS_VETO: i32 = 2;

pub const MINIVAR_REASON_NONE: i32 = 0;
pub const MINIVAR_REASON_DUAL_VETO: i32 = 1;
pub const MINIVAR_REASON_GLOBAL_GATE_VETO: i32 = 2;
pub const MINIVAR_REASON_EYES_STRONG_OVERRIDE: i32 = 3;
pub const MINIVAR_REASON_EYES_EARS_VETO: i32 = 4;
pub const MINIVAR_REASON_EYES_ONLY_VETO: i32 = 5;

pub const MINIVAR_GATE_PARAM_FLOATS: usize = 16;
pub const MINIVAR_GATE_OUT_FLOATS: usize = 16;
pub(crate) const MINIVAR_POOL_STACK_CAP: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct MiniVarGateInput {
    pub pose_prob: f32,
    pub handle_prob: f32,        // NaN when unavailable
    pub eye_scale_conf: f32,
    pub whip_prob: f32,          // NaN when unavailable
    pub audio_conf: f32,
    pub global_gate_prob: f32,   // NaN when unavailable
    pub mini_var_enabled: bool,
    pub ropeless_veto_threshold: f32,
    pub min_eye_scale_confidence: f32,
    pub max_ears_for_veto: f32,
    pub strong_eyes_override_threshold: f32,
    pub strong_eyes_override_min_scale: f32,
    pub studio_global_gate_threshold: f32,
    pub strong_eyes_positive_shield: f32,
    pub strong_eyes_positive_shield_min_scale: f32,
    pub strong_eyes_positive_shield_min_gate: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MiniVarGateOutput {
    pub status_code: i32,
    pub reason_code: i32,
    pub active_refs: i32,
    pub ropeless_veto: bool,
    pub global_gate_veto: bool,
    pub eyes_veto: bool,
    pub eyes_clear_ropeless: bool,
    pub ears_agree_or_unavail: bool,
    pub strong_eyes_override: bool,
    pub strong_eyes_positive_shield: bool,
    pub fused_raw: f32,
    pub fused_final: f32,
    pub w_pose: f32,
    pub w_eyes: f32,
    pub w_ears: f32,
    pub total_w: f32,
}

/// Frame-length weighted Studio chunk `clip_gate_prob` aggregator.
/// Returns `f32::NAN` when `weight_total <= 0` or the ratio is non-finite.
pub fn aggregate_chunk_gate_prob(weighted_sum: f64, weight_total: i64) -> f32 {
    if weight_total <= 0 || !weighted_sum.is_finite() {
        return f32::NAN;
    }
    let avg = (weighted_sum / (weight_total as f64)) as f32;
    if avg.is_finite() {
        avg.clamp(0.0, 1.0)
    } else {
        f32::NAN
    }
}

/// Top-K fractional mean pooling for Referee 2 Eyes crops (Zero-GC for `<= 256` crops).
/// Returns `f32::NAN` when no finite probabilities exist.
pub fn top_k_mean_prob(values: &[f32], top_k_frac: f32, min_k: usize) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    let frac = if top_k_frac.is_finite() {
        top_k_frac.clamp(0.01, 1.0)
    } else {
        0.35
    };
    let eff_min_k = min_k.max(1);

    if values.len() <= MINIVAR_POOL_STACK_CAP {
        let mut buf = [0.0f32; MINIVAR_POOL_STACK_CAP];
        let mut n = 0usize;
        for &v in values {
            if v.is_finite() {
                buf[n] = v.clamp(0.0, 1.0);
                n += 1;
            }
        }
        if n == 0 {
            return f32::NAN;
        }
        // Descending insertion sort (stack-only, Zero-GC, n <= 256)
        for i in 1..n {
            let key = buf[i];
            let mut j = i;
            while j > 0 && buf[j - 1] < key {
                buf[j] = buf[j - 1];
                j -= 1;
            }
            buf[j] = key;
        }
        let ceil_k = ((n as f64) * (frac as f64)).ceil() as usize;
        let k = ceil_k.max(eff_min_k).min(n).max(1);
        let mut sum = 0.0f64;
        for item in &buf[..k] {
            sum += *item as f64;
        }
        return ((sum / (k as f64)) as f32).clamp(0.0, 1.0);
    }

    let mut valid: Vec<f32> = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .collect();
    if valid.is_empty() {
        return f32::NAN;
    }
    valid.sort_by(|a, b| b.total_cmp(a));
    let n = valid.len();
    let ceil_k = ((n as f64) * (frac as f64)).ceil() as usize;
    let k = ceil_k.max(eff_min_k).min(n).max(1);
    let sum: f64 = valid[..k].iter().map(|&v| v as f64).sum();
    ((sum / (k as f64)) as f32).clamp(0.0, 1.0)
}

/// 1/6-trimmed mean pooling for Referee 3 Ears audio windows (Zero-GC for `<= 256` windows).
/// Returns `f32::NAN` when no finite probabilities exist.
pub fn trimmed_mean_prob(values: &[f32]) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    if values.len() <= MINIVAR_POOL_STACK_CAP {
        let mut buf = [0.0f32; MINIVAR_POOL_STACK_CAP];
        let mut n = 0usize;
        for &v in values {
            if v.is_finite() {
                buf[n] = v.clamp(0.0, 1.0);
                n += 1;
            }
        }
        if n == 0 {
            return f32::NAN;
        }
        // Ascending insertion sort (stack-only, Zero-GC, n <= 256)
        for i in 1..n {
            let key = buf[i];
            let mut j = i;
            while j > 0 && buf[j - 1] > key {
                buf[j] = buf[j - 1];
                j -= 1;
            }
            buf[j] = key;
        }
        let (start, end) = if n <= 3 {
            (0usize, n)
        } else {
            let trim = (n / 6).max(1);
            let e = (n - trim).max(trim + 1);
            (trim, e)
        };
        let mut sum = 0.0f64;
        for item in &buf[start..end] {
            sum += *item as f64;
        }
        return ((sum / ((end - start) as f64)) as f32).clamp(0.0, 1.0);
    }

    let mut valid: Vec<f32> = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .collect();
    if valid.is_empty() {
        return f32::NAN;
    }
    valid.sort_by(|a, b| a.total_cmp(b));
    let n = valid.len();
    let (start, end) = if n <= 3 {
        (0usize, n)
    } else {
        let trim = (n / 6).max(1);
        let e = (n - trim).max(trim + 1);
        (trim, e)
    };
    let sum: f64 = valid[start..end].iter().map(|&v| v as f64).sum();
    ((sum / ((end - start) as f64)) as f32).clamp(0.0, 1.0)
}

/// Canonical single-source Mini-VAR Dual-Veto Decision Gate shared across Android JNI & Python PyO3.
pub fn evaluate_mini_var_gate(input: &MiniVarGateInput) -> MiniVarGateOutput {
    let p_pose = if input.pose_prob.is_finite() {
        input.pose_prob.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let has_gate = input.global_gate_prob.is_finite();
    let valid_gate = if has_gate {
        input.global_gate_prob.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let safe_global_gate_thr = if input.studio_global_gate_threshold.is_finite() {
        input.studio_global_gate_threshold.clamp(0.0, 1.0)
    } else {
        0.50
    };
    let safe_ropeless_veto_thr = if input.ropeless_veto_threshold.is_finite() {
        input.ropeless_veto_threshold.clamp(0.0, 1.0)
    } else {
        0.18
    };
    let safe_min_eye_scale = if input.min_eye_scale_confidence.is_finite() {
        input.min_eye_scale_confidence.clamp(0.0, 1.0)
    } else {
        0.35
    };
    let safe_max_ears_veto = if input.max_ears_for_veto.is_finite() {
        input.max_ears_for_veto.clamp(0.0, 1.0)
    } else {
        0.35
    };
    let safe_strong_override_thr = if input.strong_eyes_override_threshold.is_finite() {
        input.strong_eyes_override_threshold.clamp(0.0, 1.0)
    } else {
        0.12
    };
    let safe_strong_override_scale = if input.strong_eyes_override_min_scale.is_finite() {
        input.strong_eyes_override_min_scale.clamp(0.0, 1.0)
    } else {
        0.40
    };
    let safe_shield_thr = if input.strong_eyes_positive_shield.is_finite() {
        input.strong_eyes_positive_shield.clamp(0.0, 1.01)
    } else {
        0.85
    };
    let safe_shield_scale = if input.strong_eyes_positive_shield_min_scale.is_finite() {
        input.strong_eyes_positive_shield_min_scale.clamp(0.0, 1.0)
    } else {
        0.50
    };
    let safe_shield_gate = if input.strong_eyes_positive_shield_min_gate.is_finite() {
        input.strong_eyes_positive_shield_min_gate.clamp(0.0, 1.0)
    } else {
        0.30
    };
    let global_gate_veto = has_gate && valid_gate < safe_global_gate_thr;
    let has_eyes = input.handle_prob.is_finite();
    let c_eyes = if input.eye_scale_conf.is_finite() {
        input.eye_scale_conf.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let c_ears = if input.audio_conf.is_finite() {
        input.audio_conf.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let has_audible_ears = input.whip_prob.is_finite() && c_ears > 0.05;
    let active_refs = 1 + (if has_eyes { 1 } else { 0 }) + (if has_audible_ears { 1 } else { 0 });

    if !input.mini_var_enabled || (!has_eyes && !has_audible_ears) {
        let early_status = if global_gate_veto {
            MINIVAR_STATUS_ROPELESS_VETO
        } else {
            MINIVAR_STATUS_POSE_ONLY
        };
        let early_fused = if global_gate_veto {
            p_pose.min(valid_gate)
        } else {
            p_pose
        };
        let early_reason = if global_gate_veto {
            MINIVAR_REASON_GLOBAL_GATE_VETO
        } else {
            MINIVAR_REASON_NONE
        };
        return MiniVarGateOutput {
            status_code: early_status,
            reason_code: early_reason,
            active_refs: 1,
            ropeless_veto: global_gate_veto,
            global_gate_veto,
            eyes_veto: false,
            eyes_clear_ropeless: false,
            ears_agree_or_unavail: true,
            strong_eyes_override: false,
            strong_eyes_positive_shield: false,
            fused_raw: p_pose,
            fused_final: early_fused,
            w_pose: MINIVAR_BASE_W_POSE,
            w_eyes: 0.0,
            w_ears: 0.0,
            total_w: MINIVAR_BASE_W_POSE,
        };
    }

    let p_eyes = if has_eyes {
        input.handle_prob.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let p_ears = if has_audible_ears {
        input.whip_prob.clamp(0.0, 1.0)
    } else {
        0.5
    };

    let w_pose = MINIVAR_BASE_W_POSE;
    let w_eyes = if has_eyes {
        MINIVAR_BASE_W_EYES * MINIVAR_MIN_EYES_FLOOR.max(c_eyes)
    } else {
        0.0
    };
    let w_ears = if has_audible_ears {
        MINIVAR_BASE_W_EARS * c_ears
    } else {
        0.0
    };
    let total_w = (w_pose + w_eyes + w_ears).max(1e-5);
    let fused = ((w_pose * p_pose + w_eyes * p_eyes + w_ears * p_ears) / total_w).clamp(0.0, 1.0);

    let eyes_clear_ropeless = has_eyes
        && p_eyes <= safe_ropeless_veto_thr
        && c_eyes >= safe_min_eye_scale;
    let ears_agree_or_unavail = !has_audible_ears || p_ears <= safe_max_ears_veto;
    let strong_eyes_override = has_eyes
        && p_eyes <= safe_strong_override_thr
        && c_eyes >= safe_strong_override_scale;
    let eyes_veto = eyes_clear_ropeless && (ears_agree_or_unavail || strong_eyes_override);
    let strong_eyes_positive_shield = has_eyes
        && p_eyes >= safe_shield_thr
        && c_eyes >= safe_shield_scale
        && has_gate
        && valid_gate >= safe_shield_gate;
    let effective_global_gate_veto = global_gate_veto && !strong_eyes_positive_shield;
    let trigger_veto = effective_global_gate_veto || eyes_veto;

    let status_code = if trigger_veto {
        MINIVAR_STATUS_ROPELESS_VETO
    } else {
        MINIVAR_STATUS_VERIFIED
    };
    let reason_code = if trigger_veto {
        if effective_global_gate_veto && eyes_veto {
            MINIVAR_REASON_DUAL_VETO
        } else if effective_global_gate_veto {
            MINIVAR_REASON_GLOBAL_GATE_VETO
        } else if has_audible_ears && !ears_agree_or_unavail && strong_eyes_override {
            MINIVAR_REASON_EYES_STRONG_OVERRIDE
        } else if has_audible_ears {
            MINIVAR_REASON_EYES_EARS_VETO
        } else {
            MINIVAR_REASON_EYES_ONLY_VETO
        }
    } else {
        MINIVAR_REASON_NONE
    };
    let fused_final = if effective_global_gate_veto {
        fused.min(valid_gate)
    } else {
        fused
    };

    MiniVarGateOutput {
        status_code,
        reason_code,
        active_refs,
        ropeless_veto: trigger_veto,
        global_gate_veto: effective_global_gate_veto,
        eyes_veto,
        eyes_clear_ropeless,
        ears_agree_or_unavail,
        strong_eyes_override,
        strong_eyes_positive_shield,
        fused_raw: fused,
        fused_final,
        w_pose,
        w_eyes,
        w_ears,
        total_w,
    }
}

// ============================================================================
// v10-M3 Priority 2: Trick Kinematic Gate SSoT (Live + Studio + Python)
// ============================================================================
pub const MOVE_REGULAR: i32 = 0;
pub const MOVE_BOXER_STEP: i32 = 1;
pub const MOVE_HEEL_TOE: i32 = 2;
pub const MOVE_CRISS_CROSS: i32 = 3;
pub const MOVE_DOUBLE_UNDER: i32 = 4;
pub const MOVE_TRIPLE_UNDER: i32 = 5;
pub const MOVE_HIGH_KNEES: i32 = 6;
pub const MOVE_SIDE_SWING: i32 = 7;
pub const MOVE_TOAD: i32 = 8;
pub const MOVE_BACKWARD_SKIP: i32 = 9;
pub const MOVE_DOUBLE_UNDER_CROSS: i32 = 10;
pub const MOVE_SKIERS: i32 = 11;
pub const MOVE_BELL_JUMP: i32 = 12;
pub const MOVE_SPIN_360: i32 = 13;
const MOVE_MAX_VALID_ORDINAL: i32 = 18;

pub const MULT_SINGLE_UNDER: i32 = 0;
pub const MULT_DOUBLE_UNDER: i32 = 1;
pub const MULT_TRIPLE_UNDER: i32 = 2;

pub const ARM_OPEN: usize = 0;
pub const ARM_CRISS_CROSS: usize = 1;
pub const ARM_EB_CROSS: usize = 2;
pub const ARM_SIDE_SWING: usize = 3;
pub const ARM_TOAD: usize = 4;

pub const LEG_NEUTRAL: usize = 0;
pub const LEG_BOXER_STEP: usize = 1;
pub const LEG_HIGH_KNEES: usize = 2;
pub const LEG_HEEL_TOE: usize = 3;
pub const LEG_SKIERS: usize = 4;

pub const REL_HELD: usize = 0;
pub const REL_MIC_RELEASE: usize = 1;

pub const EB2D_IN_BYTES: usize = 80;
pub const STUDIO_MOVE_IN_BYTES: usize = 72;
pub const TRICK_FACTOR_IN_BYTES: usize = 96;
pub const TRICK_FACTOR_OUT_BYTES: usize = 96;

const UNIFIED_DU_FLIGHT_MS_WITH_PASSES: i64 = 240;
const UNIFIED_DU_FLIGHT_MS_KINEMATIC: i64 = 310;
const UNIFIED_DU_AMP_RATIO_WITH_PASSES: f32 = 1.38;
const UNIFIED_DU_AMP_RATIO_KINEMATIC: f32 = 1.62;
const UNIFIED_DU_MIN_ABS_AMP: f32 = 0.10;

const UNIFIED_TU_FLIGHT_MS_WITH_PASSES: i64 = 460;
const UNIFIED_TU_FLIGHT_MS_KINEMATIC: i64 = 500;
const UNIFIED_TU_AMP_RATIO_WITH_PASSES: f32 = 1.85;
const UNIFIED_TU_AMP_RATIO_KINEMATIC: f32 = 2.05;
const UNIFIED_TU_MIN_ABS_AMP: f32 = 0.16;

const EB_2D_MAX_WRIST_SPAN_NORM: f32 = 0.56;
const EB_2D_MAX_WRIST_HIP_DY_NORM: f32 = 0.45;
const EB_2D_FORESHORTEN_RATIO_MAX: f32 = 0.78;

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn is_arm_tucked_behind_hip_2d(
    sh_x: f32,
    sh_y: f32,
    elb_x: f32,
    elb_y: f32,
    wr_x: f32,
    wr_y: f32,
    hip_mid_x: f32,
    torso_scale: f32,
) -> bool {
    if !sh_x.is_finite()
        || !sh_y.is_finite()
        || !elb_x.is_finite()
        || !elb_y.is_finite()
        || !wr_x.is_finite()
        || !wr_y.is_finite()
        || !hip_mid_x.is_finite()
        || !torso_scale.is_finite()
        || torso_scale <= 0.0
    {
        return false;
    }
    let upper_arm_len = ((elb_x - sh_x) as f64).hypot((elb_y - sh_y) as f64) as f32;
    let forearm_len = ((wr_x - elb_x) as f64).hypot((wr_y - elb_y) as f64) as f32;
    if upper_arm_len < torso_scale * 0.15 {
        return false;
    }
    let foreshortened = (forearm_len / upper_arm_len.max(1e-3)) <= EB_2D_FORESHORTEN_RATIO_MAX;
    let shoulder_side = sh_x - hip_mid_x;
    let wrist_side = wr_x - hip_mid_x;
    let crossed_behind_midline = (shoulder_side * wrist_side) < 0.0
        && wrist_side.abs() >= torso_scale * 0.12
        && wrist_side.abs() <= torso_scale * 0.65;
    let elbow_near_torso = (elb_x - hip_mid_x).abs() <= torso_scale * 0.55;
    foreshortened && crossed_behind_midline && elbow_near_torso
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_eb_2d_geometry(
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
    if !yaw_or_front_ok
        || !l_wr_x.is_finite()
        || !l_wr_y.is_finite()
        || !r_wr_x.is_finite()
        || !r_wr_y.is_finite()
        || !hip_mid_x.is_finite()
        || !hip_mid_y.is_finite()
        || !torso_scale.is_finite()
        || torso_scale <= 0.0
        || !wrist_span_norm.is_finite()
    {
        return false;
    }
    let both_same_side = (l_wr_x > hip_mid_x && r_wr_x > hip_mid_x)
        || (l_wr_x < hip_mid_x && r_wr_x < hip_mid_x);
    let narrow_wrist_x = wrist_span_norm < EB_2D_MAX_WRIST_SPAN_NORM;
    let both_near_hip_height = (l_wr_y - hip_mid_y).abs() <= torso_scale * EB_2D_MAX_WRIST_HIP_DY_NORM
        && (r_wr_y - hip_mid_y).abs() <= torso_scale * EB_2D_MAX_WRIST_HIP_DY_NORM;

    let left_behind = is_arm_tucked_behind_hip_2d(
        l_sh_x, l_sh_y, l_elb_x, l_elb_y, l_wr_x, l_wr_y, hip_mid_x, torso_scale,
    );
    let right_behind = is_arm_tucked_behind_hip_2d(
        r_sh_x, r_sh_y, r_elb_x, r_elb_y, r_wr_x, r_wr_y, hip_mid_x, torso_scale,
    );
    let one_wrist_low_conf_occluded = allow_occlusion_fallback
        && l_wr_conf.is_finite()
        && r_wr_conf.is_finite()
        && ((l_wr_conf < 0.65 && r_wr_conf >= 0.78) || (r_wr_conf < 0.65 && l_wr_conf >= 0.78));

    both_same_side
        && narrow_wrist_x
        && both_near_hip_height
        && (left_behind || right_behind || one_wrist_low_conf_occluded)
}

pub fn classify_multiplicity(
    flight_ms: i64,
    jump_amplitude: f32,
    rolling_jump_amp: f32,
    multi_pass_evidence: i32,
    neural_ready: bool,
    neural_rope_idx: i32,
    neural_rope_logit: f32,
) -> i32 {
    if flight_ms < 0 {
        return MULT_SINGLE_UNDER;
    }
    let safe_amp = if jump_amplitude.is_finite() && jump_amplitude > 0.0 {
        jump_amplitude
    } else {
        0.0
    };
    let safe_base = if rolling_jump_amp.is_finite() {
        rolling_jump_amp.max(0.06)
    } else {
        0.08
    };
    let raw_ratio = safe_amp / safe_base;
    let amp_ratio = if raw_ratio.is_finite() { raw_ratio } else { 0.0 };
    let safe_logit = if neural_rope_logit.is_finite() {
        neural_rope_logit
    } else {
        0.0
    };

    let is_triple_under = (flight_ms >= UNIFIED_TU_FLIGHT_MS_WITH_PASSES
        && multi_pass_evidence >= 3
        && safe_amp >= UNIFIED_TU_MIN_ABS_AMP
        && amp_ratio >= UNIFIED_TU_AMP_RATIO_WITH_PASSES)
        || (flight_ms >= UNIFIED_TU_FLIGHT_MS_KINEMATIC
            && safe_amp >= UNIFIED_TU_MIN_ABS_AMP.max(0.16)
            && amp_ratio >= UNIFIED_TU_AMP_RATIO_KINEMATIC)
        || (neural_ready
            && neural_rope_idx == 2
            && safe_logit > 1.2
            && flight_ms >= UNIFIED_TU_FLIGHT_MS_WITH_PASSES);

    if is_triple_under {
        return MULT_TRIPLE_UNDER;
    }

    let is_double_under = (flight_ms >= UNIFIED_DU_FLIGHT_MS_WITH_PASSES
        && multi_pass_evidence >= 2
        && safe_amp >= UNIFIED_DU_MIN_ABS_AMP
        && amp_ratio >= UNIFIED_DU_AMP_RATIO_WITH_PASSES)
        || (flight_ms >= UNIFIED_DU_FLIGHT_MS_KINEMATIC
            && (multi_pass_evidence >= 2
                || (safe_amp >= UNIFIED_DU_MIN_ABS_AMP
                    && amp_ratio >= UNIFIED_DU_AMP_RATIO_KINEMATIC)))
        || (neural_ready && neural_rope_idx == 1 && safe_logit > 1.0 && amp_ratio >= 1.35);

    if is_double_under {
        MULT_DOUBLE_UNDER
    } else {
        MULT_SINGLE_UNDER
    }
}

pub fn fill_multiplicity_log_odds(
    flight_ms: i64,
    jump_amplitude: f32,
    rolling_jump_amp: f32,
    multi_pass_evidence: i32,
    neural_ready: bool,
    rope_mult_logits: Option<[f32; 3]>,
) -> [f32; 3] {
    let safe_amp = if jump_amplitude.is_finite() && jump_amplitude > 0.0 {
        jump_amplitude
    } else {
        0.0
    };
    let safe_base = if rolling_jump_amp.is_finite() {
        rolling_jump_amp.max(0.06)
    } else {
        0.08
    };
    let raw_ratio = safe_amp / safe_base;
    let amp_ratio = if raw_ratio.is_finite() { raw_ratio } else { 0.0 };

    let mut lo_single = 0.4f32;
    let mut lo_double = -1.6f32;
    let mut lo_triple = -2.6f32;

    if flight_ms >= UNIFIED_DU_FLIGHT_MS_WITH_PASSES {
        let bonus = ((flight_ms.saturating_sub(UNIFIED_DU_FLIGHT_MS_WITH_PASSES)) as f32 / 90.0)
            .clamp(0.0, 1.8);
        lo_double += bonus;
    }
    if amp_ratio >= UNIFIED_DU_AMP_RATIO_WITH_PASSES {
        lo_double += ((amp_ratio - UNIFIED_DU_AMP_RATIO_WITH_PASSES) * 2.4).clamp(0.0, 1.8);
    }
    if multi_pass_evidence >= 2 {
        lo_double += 1.6;
        lo_single -= 0.8;
    }

    if flight_ms >= UNIFIED_TU_FLIGHT_MS_WITH_PASSES {
        let bonus = ((flight_ms.saturating_sub(UNIFIED_TU_FLIGHT_MS_WITH_PASSES)) as f32 / 80.0)
            .clamp(0.0, 2.2);
        lo_triple += bonus;
    }
    if amp_ratio >= UNIFIED_TU_AMP_RATIO_WITH_PASSES {
        lo_triple += ((amp_ratio - UNIFIED_TU_AMP_RATIO_WITH_PASSES) * 2.5).clamp(0.0, 2.0);
    }
    if multi_pass_evidence >= 3 {
        lo_triple += 2.2;
        lo_double -= 0.4;
    }

    if neural_ready {
        if let Some(logits) = rope_mult_logits {
            let n0 = if logits[0].is_finite() { logits[0].clamp(-4.0, 4.0) } else { 0.0 };
            let n1 = if logits[1].is_finite() { logits[1].clamp(-4.0, 4.0) } else { 0.0 };
            let n2 = if logits[2].is_finite() { logits[2].clamp(-4.0, 4.0) } else { 0.0 };
            lo_single += n0 * 0.45;
            lo_double += n1 * 0.65;
            lo_triple += n2 * 0.70;
        }
    }

    [lo_single, lo_double, lo_triple]
}

pub fn resolve_studio_onnx_move(
    fallback_move_ordinal: i32,
    cycle_dt_ms: i64,
    is_degraded_fallback: bool,
    rope_mult_logits: Option<[f32; 3]>,
    arm_logits: Option<[f32; 4]>,
    leg_logits: Option<[f32; 5]>,
) -> i32 {
    let raw_fb = if (0..=MOVE_MAX_VALID_ORDINAL).contains(&fallback_move_ordinal) {
        fallback_move_ordinal
    } else {
        MOVE_REGULAR
    };
    let too_short_multi = ((1..=579).contains(&cycle_dt_ms) && raw_fb == MOVE_TRIPLE_UNDER)
        || ((1..=489).contains(&cycle_dt_ms)
            && (raw_fb == MOVE_DOUBLE_UNDER || raw_fb == MOVE_DOUBLE_UNDER_CROSS));
    let safe_fallback = if too_short_multi { MOVE_REGULAR } else { raw_fb };

    if is_degraded_fallback {
        return safe_fallback;
    }

    let allow_tu = cycle_dt_ms >= 580;
    let allow_du = cycle_dt_ms >= 490;
    if let Some(rope) = rope_mult_logits {
        let r0 = if rope[0].is_finite() { rope[0] } else { 0.0 };
        let r1 = if rope[1].is_finite() { rope[1] } else { 0.0 };
        let r2 = if rope[2].is_finite() { rope[2] } else { 0.0 };
        if allow_tu && r2 > 1.2 && r2 >= r1 && r2 >= r0 {
            return MOVE_TRIPLE_UNDER;
        }
        if allow_du && r1 > 1.0 && r1 >= r0 {
            return MOVE_DOUBLE_UNDER;
        }
    }

    // [v10-M1] Zero-Regression Kinematic Gate:
    // Untrained ONNX trick logits cannot override REGULAR without physical kinematic confirmation.
    if safe_fallback == MOVE_REGULAR {
        return MOVE_REGULAR;
    }

    if let Some(arm) = arm_logits {
        let a0 = if arm[0].is_finite() { arm[0] } else { 0.0 };
        let a1 = if arm[1].is_finite() { arm[1] } else { 0.0 };
        let a2 = if arm[2].is_finite() { arm[2] } else { 0.0 };
        let a3 = if arm[3].is_finite() { arm[3] } else { 0.0 };
        let cross_logit = a1.max(a2);
        if cross_logit > 1.1 && cross_logit >= a0 && cross_logit >= a3 {
            if safe_fallback == MOVE_TOAD {
                return MOVE_TOAD;
            }
            if safe_fallback == MOVE_CRISS_CROSS || safe_fallback == MOVE_DOUBLE_UNDER_CROSS {
                return safe_fallback;
            }
        }
        if a3 > 1.1 && a3 >= a0 && safe_fallback == MOVE_SIDE_SWING {
            return MOVE_SIDE_SWING;
        }
    }

    if let Some(leg) = leg_logits {
        let l0 = if leg[0].is_finite() { leg[0] } else { 0.0 };
        let mut best_idx = 0usize;
        let mut best_val = l0;
        for (k, &raw_v) in leg.iter().enumerate().take(5).skip(1) {
            let v = if raw_v.is_finite() { raw_v } else { f32::NEG_INFINITY };
            if v > best_val {
                best_val = v;
                best_idx = k;
            }
        }
        if best_idx != 0 && best_val > 1.1 {
            let candidate = match best_idx {
                1 => MOVE_BOXER_STEP,
                2 => MOVE_HIGH_KNEES,
                3 => MOVE_HEEL_TOE,
                4 => MOVE_SKIERS,
                _ => MOVE_REGULAR,
            };
            if candidate == safe_fallback {
                return candidate;
            }
        }
    }

    safe_fallback
}

#[derive(Clone, Copy, Debug)]
pub struct TrickFactorizedInput {
    pub flight_ms: i64,
    pub jump_gap_ms: i64,
    pub jump_amplitude: f32,
    pub rolling_jump_amp: f32,
    pub audio_bursts_in_flight: i32,
    pub visual_rope_passes_in_flight: i32,
    pub had_cross: bool,
    pub had_high_knee: bool,
    pub had_toad: bool,
    pub had_side_swing: bool,
    pub had_heel_toe: bool,
    pub had_boxer: bool,
    pub had_skiers: bool,
    pub had_eb_behind_back: bool,
    pub had_mic_release: bool,
    pub cadence_dropped_and_resumed: bool,
    pub neural_ready: bool,
    pub rope_mult_logits: Option<[f32; 3]>,
    pub arm_logits: Option<[f32; 4]>,
    pub leg_logits: Option<[f32; 5]>,
    pub neural_rope_idx: i32,
    pub neural_rope_logit: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct TrickFactorizedOutput {
    pub top1_move_ordinal: i32,
    pub top1_confidence: f32,
    pub top2_move_ordinal: i32,
    pub top2_confidence: f32,
    pub arm_factor_ordinal: i32,
    pub leg_factor_ordinal: i32,
    pub mult_factor_ordinal: i32,
    pub release_factor_ordinal: i32,
    pub is_double_under: bool,
    pub is_triple_under: bool,
    pub is_mic_release: bool,
    pub arm_log_odds: [f32; 5],
    pub leg_log_odds: [f32; 5],
    pub mult_log_odds: [f32; 3],
    pub release_log_odds: [f32; 2],
}

#[inline]
fn trick_sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    let clamped = x.clamp(-12.0, 12.0);
    (1.0 / (1.0 + (-clamped as f64).exp())) as f32
}

#[inline]
fn trick_sanitize_logit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-5.0, 5.0)
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn trick_argmax(arr: &[f32]) -> usize {
    if arr.is_empty() {
        return 0;
    }
    let mut best = 0usize;
    let mut best_val = if arr[0].is_finite() {
        arr[0]
    } else {
        f32::NEG_INFINITY
    };
    for (i, &v) in arr.iter().enumerate().skip(1) {
        if v.is_finite() && v > best_val {
            best_val = v;
            best = i;
        }
    }
    best
}

pub fn resolve_trick_factorized(inp: &TrickFactorizedInput) -> TrickFactorizedOutput {
    let multi_pass_evidence = inp.audio_bursts_in_flight.max(inp.visual_rope_passes_in_flight);
    let mult_log_odds = fill_multiplicity_log_odds(
        inp.flight_ms,
        inp.jump_amplitude,
        inp.rolling_jump_amp,
        multi_pass_evidence,
        inp.neural_ready,
        inp.rope_mult_logits,
    );
    let mult_factor = classify_multiplicity(
        inp.flight_ms,
        inp.jump_amplitude,
        inp.rolling_jump_amp,
        multi_pass_evidence,
        inp.neural_ready,
        inp.neural_rope_idx,
        inp.neural_rope_logit,
    );
    let is_triple_under = mult_factor == MULT_TRIPLE_UNDER
        && (inp.jump_gap_ms <= 0 || inp.jump_gap_ms >= 580)
        && inp.flight_ms >= 420;
    let is_double_under = !is_triple_under
        && mult_factor == MULT_DOUBLE_UNDER
        && (inp.jump_gap_ms <= 0
            || inp.jump_gap_ms >= 490
            || (inp.flight_ms >= 300 && inp.jump_gap_ms >= 380));

    // Arm Factor log-odds
    let mut arm_log_odds = [0.25f32, -1.40, -1.60, -1.50, -1.80];
    if inp.had_cross {
        arm_log_odds[ARM_CRISS_CROSS] += 3.10;
    }
    if inp.had_eb_behind_back {
        arm_log_odds[ARM_EB_CROSS] += 3.50;
    }
    if inp.had_side_swing && !inp.had_eb_behind_back {
        arm_log_odds[ARM_SIDE_SWING] += 2.95;
    }
    if inp.had_toad {
        arm_log_odds[ARM_TOAD] += 3.80;
    }
    if inp.neural_ready {
        if let Some(arm) = inp.arm_logits {
            let n_open = trick_sanitize_logit(arm[0]);
            let n_cross = trick_sanitize_logit(arm[1]);
            let n_eb = trick_sanitize_logit(arm[2]);
            let n_side = trick_sanitize_logit(arm[3]);
            arm_log_odds[ARM_OPEN] += n_open * 0.40;
            // [v10-M1] Gate neural trick boosts behind physical kinematic evidence
            if inp.had_cross || inp.had_eb_behind_back {
                arm_log_odds[ARM_CRISS_CROSS] += n_cross.max(n_eb) * 1.35;
            }
            if inp.had_eb_behind_back {
                arm_log_odds[ARM_EB_CROSS] += n_eb * 1.15;
            }
            if inp.had_side_swing && !inp.had_eb_behind_back {
                arm_log_odds[ARM_SIDE_SWING] += n_side * 1.25;
            }
        }
    }
    let arm_factor = trick_argmax(&arm_log_odds) as i32;

    // Leg Factor log-odds
    let mut leg_log_odds = [0.25f32, -1.30, -1.40, -1.45, -1.45];
    if inp.had_boxer {
        leg_log_odds[LEG_BOXER_STEP] += 2.60;
    }
    if inp.had_high_knee {
        leg_log_odds[LEG_HIGH_KNEES] += 2.85;
    }
    if inp.had_heel_toe {
        leg_log_odds[LEG_HEEL_TOE] += 3.00;
    }
    if inp.had_skiers {
        leg_log_odds[LEG_SKIERS] += 2.75;
    }
    if inp.neural_ready {
        if let Some(leg) = inp.leg_logits {
            leg_log_odds[LEG_NEUTRAL] += trick_sanitize_logit(leg[0]) * 0.40;
            if inp.had_boxer {
                leg_log_odds[LEG_BOXER_STEP] += trick_sanitize_logit(leg[1]) * 1.25;
            }
            if inp.had_high_knee {
                leg_log_odds[LEG_HIGH_KNEES] += trick_sanitize_logit(leg[2]) * 1.30;
            }
            if inp.had_heel_toe {
                leg_log_odds[LEG_HEEL_TOE] += trick_sanitize_logit(leg[3]) * 1.35;
            }
            if inp.had_skiers {
                leg_log_odds[LEG_SKIERS] += trick_sanitize_logit(leg[4]) * 1.30;
            }
        }
    }
    let leg_factor = trick_argmax(&leg_log_odds) as i32;

    // Release Factor log-odds (Mic Release)
    let mut release_log_odds = [0.50f32, -1.80];
    if inp.had_mic_release {
        release_log_odds[REL_MIC_RELEASE] += 2.40;
        if inp.cadence_dropped_and_resumed || inp.audio_bursts_in_flight == 0 {
            release_log_odds[REL_MIC_RELEASE] += 1.20;
        }
    }
    let release_factor = trick_argmax(&release_log_odds) as i32;
    let is_mic_release = release_factor == REL_MIC_RELEASE as i32;

    // Factorized priority resolution across Tier-A moves
    let mut top1_move = MOVE_REGULAR;
    let mut top1_conf = 0.40f32;
    let mut top2_move = MOVE_REGULAR;
    let mut top2_conf = 0.40f32;

    let mut consider = |mv: i32, score: f32| {
        let s = if score.is_finite() {
            score.clamp(0.0, 0.99)
        } else {
            0.0
        };
        if s > top1_conf {
            top2_move = top1_move;
            top2_conf = top1_conf;
            top1_move = mv;
            top1_conf = s;
        } else if s > top2_conf || top2_move == top1_move {
            top2_move = mv;
            top2_conf = s;
        }
    };

    let any_cross = inp.had_eb_behind_back || inp.had_cross;
    if is_triple_under {
        consider(MOVE_TRIPLE_UNDER, 0.94f32.max(trick_sigmoid(mult_log_odds[2])));
    }
    let du_score = 0.90f32.max(trick_sigmoid(mult_log_odds[1]).min(0.98));
    if is_double_under && any_cross {
        consider(MOVE_DOUBLE_UNDER_CROSS, 0.92f32.max(du_score + 0.015));
    }
    if is_double_under {
        consider(MOVE_DOUBLE_UNDER, du_score);
    }
    if inp.had_toad {
        consider(MOVE_TOAD, 0.88f32.max(trick_sigmoid(arm_log_odds[ARM_TOAD])));
    }
    if inp.had_eb_behind_back {
        consider(MOVE_CRISS_CROSS, 0.88f32.max(trick_sigmoid(arm_log_odds[ARM_EB_CROSS])));
    } else if inp.had_cross {
        consider(MOVE_CRISS_CROSS, 0.86f32.max(trick_sigmoid(arm_log_odds[ARM_CRISS_CROSS])));
    }
    if inp.had_side_swing {
        consider(MOVE_SIDE_SWING, 0.82f32.max(trick_sigmoid(arm_log_odds[ARM_SIDE_SWING])));
    }
    if inp.had_heel_toe {
        consider(MOVE_HEEL_TOE, 0.80f32.max(trick_sigmoid(leg_log_odds[LEG_HEEL_TOE])));
    }
    if inp.had_high_knee {
        consider(MOVE_HIGH_KNEES, 0.78f32.max(trick_sigmoid(leg_log_odds[LEG_HIGH_KNEES])));
    }
    if inp.had_skiers {
        consider(MOVE_SKIERS, 0.76f32.max(trick_sigmoid(leg_log_odds[LEG_SKIERS])));
    }
    if inp.had_boxer {
        consider(MOVE_BOXER_STEP, 0.74f32.max(trick_sigmoid(leg_log_odds[LEG_BOXER_STEP])));
    }

    TrickFactorizedOutput {
        top1_move_ordinal: top1_move,
        top1_confidence: top1_conf,
        top2_move_ordinal: top2_move,
        top2_confidence: top2_conf,
        arm_factor_ordinal: arm_factor,
        leg_factor_ordinal: leg_factor,
        mult_factor_ordinal: mult_factor,
        release_factor_ordinal: release_factor,
        is_double_under,
        is_triple_under,
        is_mic_release,
        arm_log_odds,
        leg_log_odds,
        mult_log_odds,
        release_log_odds,
    }
}

pub fn decode_trick_factorized_input_le(buf: &[u8]) -> Option<TrickFactorizedInput> {
    if buf.len() < TRICK_FACTOR_IN_BYTES {
        return None;
    }
    let read_i32 = |off: usize| -> i32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        i32::from_le_bytes(b)
    };
    let read_u32 = |off: usize| -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        u32::from_le_bytes(b)
    };
    let read_i64 = |off: usize| -> i64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&buf[off..off + 8]);
        i64::from_le_bytes(b)
    };
    let read_f32 = |off: usize| -> f32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        f32::from_le_bytes(b)
    };

    let flags = read_u32(32);
    let rope_mult_logits = if (flags & (1 << 11)) != 0 {
        Some([read_f32(36), read_f32(40), read_f32(44)])
    } else {
        None
    };
    let arm_logits = if (flags & (1 << 12)) != 0 {
        Some([read_f32(48), read_f32(52), read_f32(56), read_f32(60)])
    } else {
        None
    };
    let leg_logits = if (flags & (1 << 13)) != 0 {
        Some([
            read_f32(64),
            read_f32(68),
            read_f32(72),
            read_f32(76),
            read_f32(80),
        ])
    } else {
        None
    };

    Some(TrickFactorizedInput {
        flight_ms: read_i64(0),
        jump_gap_ms: read_i64(8),
        jump_amplitude: read_f32(16),
        rolling_jump_amp: read_f32(20),
        audio_bursts_in_flight: read_i32(24),
        visual_rope_passes_in_flight: read_i32(28),
        had_cross: (flags & (1 << 0)) != 0,
        had_high_knee: (flags & (1 << 1)) != 0,
        had_toad: (flags & (1 << 2)) != 0,
        had_side_swing: (flags & (1 << 3)) != 0,
        had_heel_toe: (flags & (1 << 4)) != 0,
        had_boxer: (flags & (1 << 5)) != 0,
        had_skiers: (flags & (1 << 6)) != 0,
        had_eb_behind_back: (flags & (1 << 7)) != 0,
        had_mic_release: (flags & (1 << 8)) != 0,
        cadence_dropped_and_resumed: (flags & (1 << 9)) != 0,
        neural_ready: (flags & (1 << 10)) != 0,
        rope_mult_logits,
        arm_logits,
        leg_logits,
        neural_rope_idx: read_i32(84),
        neural_rope_logit: read_f32(88),
    })
}

pub fn encode_trick_factorized_output_le(out: &TrickFactorizedOutput, buf: &mut [u8]) -> bool {
    if buf.len() < TRICK_FACTOR_OUT_BYTES {
        return false;
    }
    let write_i32 = |b: &mut [u8], off: usize, v: i32| {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_f32 = |b: &mut [u8], off: usize, v: f32| {
        let sv = if v.is_finite() { flush_denormal(v) } else { 0.0 };
        b[off..off + 4].copy_from_slice(&sv.to_le_bytes());
    };
    write_i32(buf, 0, out.top1_move_ordinal);
    write_f32(buf, 4, out.top1_confidence);
    write_i32(buf, 8, out.top2_move_ordinal);
    write_f32(buf, 12, out.top2_confidence);
    write_i32(buf, 16, out.arm_factor_ordinal);
    write_i32(buf, 20, out.leg_factor_ordinal);
    write_i32(buf, 24, out.mult_factor_ordinal);
    write_i32(buf, 28, out.release_factor_ordinal);

    let mut flags = 0u32;
    if out.is_double_under { flags |= 1; }
    if out.is_triple_under { flags |= 2; }
    if out.is_mic_release { flags |= 4; }
    buf[32..36].copy_from_slice(&flags.to_le_bytes());

    for (i, &v) in out.arm_log_odds.iter().enumerate() {
        write_f32(buf, 36 + i * 4, v);
    }
    for (i, &v) in out.leg_log_odds.iter().enumerate() {
        write_f32(buf, 56 + i * 4, v);
    }
    for (i, &v) in out.mult_log_odds.iter().enumerate() {
        write_f32(buf, 76 + i * 4, v);
    }
    for (i, &v) in out.release_log_odds.iter().enumerate() {
        write_f32(buf, 88 + i * 4, v);
    }
    true
}

pub const MODE_DECODER_STATE_BYTES: usize = 96;
pub const MODE_DECODER_IN_BYTES: usize = 40;
pub const MODE_DECODER_OUT_BYTES: usize = 40;
const MODE_DECODER_STATE_MAGIC: u32 = 0x4D44_4543; // "MDEC"

pub const DECODER_EVENT_NONE: i32 = 0;
pub const DECODER_EVENT_JUMP: i32 = 1;
pub const DECODER_EVENT_TRIP: i32 = 2;

pub const DECODER_SOURCE_VISION: i32 = 0;
pub const DECODER_SOURCE_AUDIO: i32 = 1;
pub const DECODER_SOURCE_FUSED: i32 = 2;

pub const DECODER_MAX_CAPTURE_GAP_MS: i64 = 40;
pub const DECODER_LIVE_MAX_CAPTURE_GAP_MS: i64 = 150;
const DECODER_TRIP_COOLDOWN_DEDUP_MS: i64 = 450;
const DECODER_PROB_THRESHOLD_LIVE: f32 = 0.48;

#[derive(Clone, Copy, Debug)]
pub struct OnlineModeDecoderInput {
    pub timestamp_ms: i64,
    pub hip_lift: f32,
    pub curr_lift_mm: f32,
    pub audio_z: f32,
    pub p_jump: f32,
    pub p_active: f32,
    pub p_trip: f32,
    pub is_trip_jerk_flag: bool,
    pub is_walking_step_flag: bool,
    pub is_degraded_fallback: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct OnlineModeDecoderOutput {
    pub event_kind: i32,
    pub source_code: i32,
    pub timestamp_ms: i64,
    pub sub_frame_timestamp_ms: f64,
    pub flight_ms: i64,
    pub confidence: f32,
    pub jump_amplitude: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct OnlineModeDecoderState {
    pub last_jump_ms: i64,
    pub last_trip_ms: i64,
    pub prev_prob: f32,
    pub prev_prev_prob: f32,
    pub prev_ts: i64,
    pub prev_prev_ts: i64,
    pub prev_hip_lift: f32,
    pub prev_lift_mm: f32,
    pub prev_prev_lift_mm: f32,
    pub prev_blocked_by_trip_or_walk: bool,
    pub airborne_start_ms: i64,
    pub last_flight_ms: i64,
}

impl Default for OnlineModeDecoderState {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineModeDecoderState {
    pub const fn new() -> Self {
        Self {
            last_jump_ms: i64::MIN,
            last_trip_ms: i64::MIN,
            prev_prob: 0.0,
            prev_prev_prob: 0.0,
            prev_ts: i64::MIN,
            prev_prev_ts: i64::MIN,
            prev_hip_lift: 0.0,
            prev_lift_mm: 0.0,
            prev_prev_lift_mm: 0.0,
            prev_blocked_by_trip_or_walk: false,
            airborne_start_ms: -1,
            last_flight_ms: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn step(&mut self, inp: &OnlineModeDecoderInput) -> OnlineModeDecoderOutput {
        let ts = inp.timestamp_ms;
        let safe_hip_lift = if inp.hip_lift.is_finite() {
            flush_denormal(inp.hip_lift)
        } else {
            0.0
        };
        let safe_lift_mm = if inp.curr_lift_mm.is_finite() && inp.curr_lift_mm > 0.0 {
            flush_denormal(inp.curr_lift_mm)
        } else {
            0.0
        };
        let safe_audio_z = if inp.audio_z.is_finite() {
            flush_denormal(inp.audio_z)
        } else {
            0.0
        };

        if self.prev_ts != i64::MIN
            && (ts <= self.prev_ts
                || (self.prev_ts <= i64::MAX - DECODER_LIVE_MAX_CAPTURE_GAP_MS
                    && ts > self.prev_ts + DECODER_LIVE_MAX_CAPTURE_GAP_MS))
        {
            self.last_jump_ms = i64::MIN;
            self.last_trip_ms = i64::MIN;
            self.prev_prob = 0.0;
            self.prev_prev_prob = 0.0;
            self.prev_prev_ts = i64::MIN;
            self.prev_ts = i64::MIN;
            self.prev_hip_lift = 0.0;
            self.prev_prev_lift_mm = 0.0;
            self.prev_lift_mm = 0.0;
            self.prev_blocked_by_trip_or_walk = false;
            self.airborne_start_ms = -1;
        }

        let p_trip_triggered = (inp.p_trip.is_finite() && inp.p_trip >= OFFLINE_TRIP_PROB_THRESHOLD)
            || (inp.p_trip.is_infinite() && inp.p_trip.is_sign_positive());
        if inp.is_trip_jerk_flag || p_trip_triggered {
            let emit_trip = self.last_trip_ms == i64::MIN
                || ts.saturating_sub(self.last_trip_ms) > DECODER_TRIP_COOLDOWN_DEDUP_MS;
            self.last_trip_ms = ts;
            self.prev_prev_prob = 0.0;
            self.prev_prob = 0.0;
            self.prev_prev_ts = i64::MIN;
            self.prev_ts = ts;
            self.prev_hip_lift = safe_hip_lift;
            self.prev_prev_lift_mm = 0.0;
            self.prev_lift_mm = 0.0;
            self.prev_blocked_by_trip_or_walk = true;
            self.airborne_start_ms = -1;
            if emit_trip {
                let trip_conf = if inp.p_trip.is_finite() {
                    inp.p_trip.clamp(0.85, 1.0)
                } else if inp.p_trip.is_infinite() && inp.p_trip.is_sign_positive() {
                    1.0
                } else {
                    0.85
                };
                return OnlineModeDecoderOutput {
                    event_kind: DECODER_EVENT_TRIP,
                    source_code: DECODER_SOURCE_VISION,
                    timestamp_ms: ts,
                    sub_frame_timestamp_ms: ts as f64,
                    flight_ms: 0,
                    confidence: trip_conf,
                    jump_amplitude: 0.0,
                };
            }
            return OnlineModeDecoderOutput {
                event_kind: DECODER_EVENT_NONE,
                source_code: DECODER_SOURCE_VISION,
                timestamp_ms: 0,
                sub_frame_timestamp_ms: 0.0,
                flight_ms: 0,
                confidence: 0.0,
                jump_amplitude: 0.0,
            };
        }

        let is_airborne_now = safe_hip_lift > 0.08;
        if is_airborne_now && self.airborne_start_ms < 0 {
            self.airborne_start_ms = ts;
        } else if !is_airborne_now && self.airborne_start_ms >= 0 {
            self.last_flight_ms = ts.saturating_sub(self.airborne_start_ms).clamp(40, 900);
            self.airborne_start_ms = -1;
        }

        let p = if inp.is_degraded_fallback {
            if inp.p_jump.is_finite() {
                (inp.p_jump * 0.7 + if safe_audio_z > 1.5 { 0.3 } else { 0.0 }).clamp(0.0, 1.0)
            } else {
                f32::NAN
            }
        } else {
            inp.p_jump * (0.35 + 0.65 * inp.p_active)
        };

        if !p.is_finite() {
            self.prev_prev_prob = self.prev_prob;
            self.prev_prob = 0.0;
            self.prev_prev_ts = self.prev_ts;
            self.prev_ts = ts;
            self.prev_hip_lift = safe_hip_lift;
            self.prev_prev_lift_mm = self.prev_lift_mm;
            self.prev_lift_mm = safe_lift_mm;
            return OnlineModeDecoderOutput {
                event_kind: DECODER_EVENT_NONE,
                source_code: DECODER_SOURCE_VISION,
                timestamp_ms: 0,
                sub_frame_timestamp_ms: 0.0,
                flight_ms: 0,
                confidence: 0.0,
                jump_amplitude: 0.0,
            };
        }

        let mut out = OnlineModeDecoderOutput {
            event_kind: DECODER_EVENT_NONE,
            source_code: DECODER_SOURCE_VISION,
            timestamp_ms: 0,
            sub_frame_timestamp_ms: 0.0,
            flight_ms: 0,
            confidence: 0.0,
            jump_amplitude: 0.0,
        };

        let in_post_trip_cooldown = self.prev_ts != i64::MIN
            && self.last_trip_ms != i64::MIN
            && self.prev_ts.saturating_sub(self.last_trip_ms) <= OFFLINE_POST_TRIP_COOLDOWN_MS;
        let blocked =
            self.prev_blocked_by_trip_or_walk || inp.is_walking_step_flag || in_post_trip_cooldown;
        let has_calibrated_lift = self
            .prev_prev_lift_mm
            .max(self.prev_lift_mm)
            .max(safe_lift_mm)
            >= OFFLINE_MIN_CALIBRATED_LIFT_MM;
        let raw_refractory_ok = self.prev_ts != i64::MIN
            && (self.last_jump_ms == i64::MIN
                || self.prev_ts.saturating_sub(self.last_jump_ms)
                    >= OFFLINE_MIN_PHYSICAL_REFRACTORY_MS);

        if !blocked
            && has_calibrated_lift
            && self.prev_prob >= DECODER_PROB_THRESHOLD_LIVE
            && self.prev_prob >= self.prev_prev_prob
            && self.prev_prob > p
            && raw_refractory_ok
        {
            let step_ms = if self.prev_prev_ts != i64::MIN && self.prev_ts > self.prev_prev_ts {
                (self.prev_ts.saturating_sub(self.prev_prev_ts) as f64).clamp(5.0, 100.0)
            } else {
                33.3333
            };
            let refined_ms = interpolate_peak_ms(
                self.prev_prev_prob,
                self.prev_prob,
                p,
                self.prev_ts as f64,
                step_ms,
            );
            let safe_refined_ms = if refined_ms.is_finite() {
                refined_ms
            } else {
                self.prev_ts as f64
            };
            let rounded_ms = round_jvm_long(safe_refined_ms);
            if self.last_jump_ms == i64::MIN
                || rounded_ms.saturating_sub(self.last_jump_ms) >= OFFLINE_MIN_PHYSICAL_REFRACTORY_MS
            {
                self.last_jump_ms = rounded_ms;
                let src = if safe_audio_z > 1.4 && self.prev_hip_lift > 0.06 {
                    DECODER_SOURCE_FUSED
                } else if safe_audio_z > 1.6 {
                    DECODER_SOURCE_AUDIO
                } else {
                    DECODER_SOURCE_VISION
                };
                out = OnlineModeDecoderOutput {
                    event_kind: DECODER_EVENT_JUMP,
                    source_code: src,
                    timestamp_ms: rounded_ms,
                    sub_frame_timestamp_ms: safe_refined_ms,
                    flight_ms: self.last_flight_ms,
                    confidence: self.prev_prob,
                    jump_amplitude: self.prev_hip_lift.max(0.0),
                };
            }
        }

        self.prev_prev_prob = self.prev_prob;
        self.prev_prob = flush_denormal(p);
        self.prev_prev_ts = self.prev_ts;
        self.prev_ts = ts;
        self.prev_hip_lift = safe_hip_lift;
        self.prev_prev_lift_mm = self.prev_lift_mm;
        self.prev_lift_mm = safe_lift_mm;
        self.prev_blocked_by_trip_or_walk = inp.is_walking_step_flag;

        out
    }

    pub fn from_le_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() < MODE_DECODER_STATE_BYTES {
            return None;
        }
        let read_u32 = |off: usize| -> u32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[off..off + 4]);
            u32::from_le_bytes(b)
        };
        let read_i64 = |off: usize| -> i64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&buf[off..off + 8]);
            i64::from_le_bytes(b)
        };
        let read_f32 = |off: usize| -> f32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[off..off + 4]);
            let v = f32::from_le_bytes(b);
            if v.is_finite() { flush_denormal(v) } else { 0.0 }
        };

        if read_u32(0) != MODE_DECODER_STATE_MAGIC {
            return Some(Self::new());
        }
        let flags = read_u32(4);
        Some(Self {
            last_jump_ms: read_i64(8),
            last_trip_ms: read_i64(16),
            prev_ts: read_i64(24),
            prev_prev_ts: read_i64(32),
            airborne_start_ms: read_i64(40),
            last_flight_ms: read_i64(48).clamp(0, 900),
            prev_prob: read_f32(56),
            prev_prev_prob: read_f32(60),
            prev_hip_lift: read_f32(64),
            prev_lift_mm: read_f32(68),
            prev_prev_lift_mm: read_f32(72),
            prev_blocked_by_trip_or_walk: (flags & 1) != 0,
        })
    }

    pub fn to_le_bytes(&self, buf: &mut [u8]) -> bool {
        if buf.len() < MODE_DECODER_STATE_BYTES {
            return false;
        }
        let write_u32 = |b: &mut [u8], off: usize, v: u32| {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_i64 = |b: &mut [u8], off: usize, v: i64| {
            b[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let write_f32 = |b: &mut [u8], off: usize, v: f32| {
            let sv = if v.is_finite() { flush_denormal(v) } else { 0.0 };
            b[off..off + 4].copy_from_slice(&sv.to_le_bytes());
        };

        let flags = if self.prev_blocked_by_trip_or_walk { 1u32 } else { 0u32 };
        write_u32(buf, 0, MODE_DECODER_STATE_MAGIC);
        write_u32(buf, 4, flags);
        write_i64(buf, 8, self.last_jump_ms);
        write_i64(buf, 16, self.last_trip_ms);
        write_i64(buf, 24, self.prev_ts);
        write_i64(buf, 32, self.prev_prev_ts);
        write_i64(buf, 40, self.airborne_start_ms);
        write_i64(buf, 48, self.last_flight_ms);
        write_f32(buf, 56, self.prev_prob);
        write_f32(buf, 60, self.prev_prev_prob);
        write_f32(buf, 64, self.prev_hip_lift);
        write_f32(buf, 68, self.prev_lift_mm);
        write_f32(buf, 72, self.prev_prev_lift_mm);
        buf[76..MODE_DECODER_STATE_BYTES].fill(0);
        true
    }
}

pub fn decode_mode_decoder_input_le(buf: &[u8]) -> Option<OnlineModeDecoderInput> {
    if buf.len() < MODE_DECODER_IN_BYTES {
        return None;
    }
    let read_i64 = |off: usize| -> i64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&buf[off..off + 8]);
        i64::from_le_bytes(b)
    };
    let read_f32 = |off: usize| -> f32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        f32::from_le_bytes(b)
    };
    let read_u32 = |off: usize| -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        u32::from_le_bytes(b)
    };
    let flags = read_u32(32);
    Some(OnlineModeDecoderInput {
        timestamp_ms: read_i64(0),
        hip_lift: read_f32(8),
        curr_lift_mm: read_f32(12),
        audio_z: read_f32(16),
        p_jump: read_f32(20),
        p_active: read_f32(24),
        p_trip: read_f32(28),
        is_trip_jerk_flag: (flags & 1) != 0,
        is_walking_step_flag: (flags & 2) != 0,
        is_degraded_fallback: (flags & 4) != 0,
    })
}

pub fn encode_mode_decoder_output_le(out: &OnlineModeDecoderOutput, buf: &mut [u8]) -> bool {
    if buf.len() < MODE_DECODER_OUT_BYTES {
        return false;
    }
    buf[0..4].copy_from_slice(&out.event_kind.to_le_bytes());
    buf[4..8].copy_from_slice(&out.source_code.to_le_bytes());
    buf[8..16].copy_from_slice(&out.timestamp_ms.to_le_bytes());
    let sub_ms = if out.sub_frame_timestamp_ms.is_finite() {
        out.sub_frame_timestamp_ms
    } else {
        out.timestamp_ms as f64
    };
    buf[16..24].copy_from_slice(&sub_ms.to_le_bytes());
    buf[24..32].copy_from_slice(&out.flight_ms.to_le_bytes());
    let conf = if out.confidence.is_finite() { out.confidence } else { 0.0 };
    let amp = if out.jump_amplitude.is_finite() { out.jump_amplitude } else { 0.0 };
    buf[32..36].copy_from_slice(&conf.to_le_bytes());
    buf[36..40].copy_from_slice(&amp.to_le_bytes());
    true
}

pub fn decode_mode_decoder_output_le(buf: &[u8]) -> Option<OnlineModeDecoderOutput> {
    if buf.len() < MODE_DECODER_OUT_BYTES {
        return None;
    }
    let read_i32 = |off: usize| -> i32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        i32::from_le_bytes(b)
    };
    let read_i64 = |off: usize| -> i64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&buf[off..off + 8]);
        i64::from_le_bytes(b)
    };
    let read_f64 = |off: usize| -> f64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&buf[off..off + 8]);
        f64::from_le_bytes(b)
    };
    let read_f32 = |off: usize| -> f32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        f32::from_le_bytes(b)
    };
    Some(OnlineModeDecoderOutput {
        event_kind: read_i32(0),
        source_code: read_i32(4),
        timestamp_ms: read_i64(8),
        sub_frame_timestamp_ms: read_f64(16),
        flight_ms: read_i64(24),
        confidence: read_f32(32),
        jump_amplitude: read_f32(36),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;


    #[test]
    fn test_top_k_mean_prob_real_redmi_note9_traces() {
        let vid_pos_273 = [
            0.000f32, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.947,
            0.000, 0.000, 0.000, 0.006, 0.000, 0.000, 0.257, 0.000,
        ];
        let vid_pos_820 = [
            0.910f32, 1.000, 0.891, 0.991, 0.000, 1.000, 0.001, 0.982,
            1.000, 0.002, 0.001, 0.000, 0.022, 0.000, 0.000, 1.000,
        ];
        let bug_pos = [
            0.000f32, 0.144, 0.156, 0.001, 1.000, 0.001, 0.241, 0.015,
            0.004, 0.207, 0.000, 0.002, 0.000, 0.030, 0.000, 1.000,
        ];
        let vid_neg_406 = [
            0.000f32, 0.000, 0.000, 0.000, 0.000, 0.000, 0.001, 0.109,
            0.015, 0.000, 0.000, 0.012, 0.000, 0.110, 0.000, 0.000,
        ];
        assert!((top_k_mean_prob(&vid_pos_273, 0.35, 2) - 0.201667).abs() < 1e-4);
        assert!((top_k_mean_prob(&vid_pos_820, 0.35, 2) - 0.995500).abs() < 1e-4);
        assert!((top_k_mean_prob(&bug_pos, 0.35, 2) - 0.458000).abs() < 1e-4);
        assert!((top_k_mean_prob(&vid_neg_406, 0.35, 2) - 0.041167).abs() < 1e-4);
        assert!(top_k_mean_prob(&[f32::NAN, f32::INFINITY], 0.35, 2).is_nan());
    }


    #[test]
    fn test_trimmed_mean_prob_and_chunk_gate_prob() {
        let vals = [0.0f32, 0.1, 0.2, 0.3, 0.4, 1.0];
        let tm = trimmed_mean_prob(&vals);
        assert!((tm - 0.25).abs() < 1e-5);
        assert!(trimmed_mean_prob(&[]).is_nan());

        let g = aggregate_chunk_gate_prob(450.0, 500);
        assert!((g - 0.90).abs() < 1e-6);
        assert!(aggregate_chunk_gate_prob(10.0, 0).is_nan());
    }


    #[test]
    fn test_evaluate_mini_var_gate_strong_eyes_shield_and_dual_veto() {
        let shield_inp = MiniVarGateInput {
            pose_prob: 0.90,
            handle_prob: 0.9955,
            eye_scale_conf: 0.85,
            whip_prob: f32::NAN,
            audio_conf: 0.0,
            global_gate_prob: 0.40,
            mini_var_enabled: true,
            ropeless_veto_threshold: 0.18,
            min_eye_scale_confidence: 0.35,
            max_ears_for_veto: 0.35,
            strong_eyes_override_threshold: 0.12,
            strong_eyes_override_min_scale: 0.40,
            studio_global_gate_threshold: 0.50,
            strong_eyes_positive_shield: 0.85,
            strong_eyes_positive_shield_min_scale: 0.50,
            strong_eyes_positive_shield_min_gate: 0.30,
        };
        let shield_out = evaluate_mini_var_gate(&shield_inp);
        assert_eq!(shield_out.status_code, MINIVAR_STATUS_VERIFIED);
        assert!(!shield_out.ropeless_veto);
        assert!(shield_out.strong_eyes_positive_shield);

        let neg_inp = MiniVarGateInput {
            handle_prob: 0.041167,
            global_gate_prob: 0.10,
            ..shield_inp
        };
        let neg_out = evaluate_mini_var_gate(&neg_inp);
        assert_eq!(neg_out.status_code, MINIVAR_STATUS_ROPELESS_VETO);
        assert_eq!(neg_out.reason_code, MINIVAR_REASON_DUAL_VETO);
        assert!(neg_out.ropeless_veto);
        assert!(neg_out.global_gate_veto);
        assert!(neg_out.eyes_veto);

        // P2-04: 1.01 disable sentinel must NOT trigger shield even at p_eyes = 1.0, c_eyes = 1.0
        let disabled_shield_inp = MiniVarGateInput {
            handle_prob: 1.0,
            eye_scale_conf: 1.0,
            global_gate_prob: 0.40,
            strong_eyes_positive_shield: 1.01,
            ..shield_inp
        };
        let disabled_out = evaluate_mini_var_gate(&disabled_shield_inp);
        assert!(
            !disabled_out.strong_eyes_positive_shield,
            "1.01 sentinel must disable strong_eyes_positive_shield even when p_eyes=1.0, c_eyes=1.0"
        );
        assert!(disabled_out.ropeless_veto);
        assert_eq!(disabled_out.status_code, MINIVAR_STATUS_ROPELESS_VETO);
    }


    #[test]
    fn test_priority2_trick_kinematic_gate_v10m1_and_eb2d_and_multiplicity() {
        // v10-M1 invariant: high untrained armLogits[1] = 2.5f WITHOUT physical cross MUST resolve REGULAR
        let untrained_arm = Some([-0.4f32, 2.5, 2.1, -0.3]);
        let untrained_leg = Some([-0.2f32, 2.4, 1.9, 1.5, 1.2]);
        assert_eq!(
            resolve_studio_onnx_move(
                MOVE_REGULAR,
                380,
                false,
                Some([1.2, -0.5, -1.0]),
                untrained_arm,
                untrained_leg
            ),
            MOVE_REGULAR,
            "Studio ONNX must not emit false CRISS_CROSS when physical fallback is REGULAR"
        );
        // Genuine physical cross + neural support resolves CRISS_CROSS
        assert_eq!(
            resolve_studio_onnx_move(
                MOVE_CRISS_CROSS,
                380,
                false,
                Some([1.2, -0.5, -1.0]),
                untrained_arm,
                None
            ),
            MOVE_CRISS_CROSS
        );
        // Studio DU/TU cycle_dt_ms guard
        assert_eq!(
            resolve_studio_onnx_move(MOVE_DOUBLE_UNDER, 420, false, None, None, None),
            MOVE_REGULAR
        );
        assert_eq!(
            resolve_studio_onnx_move(MOVE_REGULAR, 520, false, Some([0.1, 1.8, -0.5]), None, None),
            MOVE_DOUBLE_UNDER
        );

        // Live TrickClassifier factorized resolution: high armLogits[1]=2.5 without had_cross -> MOVE_REGULAR
        let base_inp = TrickFactorizedInput {
            flight_ms: 190,
            jump_gap_ms: 360,
            jump_amplitude: 0.09,
            rolling_jump_amp: 0.08,
            audio_bursts_in_flight: 1,
            visual_rope_passes_in_flight: 1,
            had_cross: false,
            had_high_knee: false,
            had_toad: false,
            had_side_swing: false,
            had_heel_toe: false,
            had_boxer: false,
            had_skiers: false,
            had_eb_behind_back: false,
            had_mic_release: false,
            cadence_dropped_and_resumed: false,
            neural_ready: true,
            rope_mult_logits: Some([1.2, -0.8, -1.5]),
            arm_logits: untrained_arm,
            leg_logits: untrained_leg,
            neural_rope_idx: 0,
            neural_rope_logit: 1.2,
        };
        let out_reg = resolve_trick_factorized(&base_inp);
        assert_eq!(out_reg.top1_move_ordinal, MOVE_REGULAR);
        assert_eq!(out_reg.arm_factor_ordinal, ARM_OPEN as i32);
        assert_eq!(out_reg.leg_factor_ordinal, LEG_NEUTRAL as i32);

        // Genuine physical wrist crossing -> MOVE_CRISS_CROSS
        let mut cross_inp = base_inp;
        cross_inp.had_cross = true;
        let out_cross = resolve_trick_factorized(&cross_inp);
        assert_eq!(out_cross.top1_move_ordinal, MOVE_CRISS_CROSS);
        assert!(out_cross.top1_confidence >= 0.86);

        // TrickFactorized LE buffer encode/decode roundtrip + undersized rejection
        assert!(decode_trick_factorized_input_le(&[0u8; TRICK_FACTOR_IN_BYTES - 1]).is_none());
        let mut tf_out_buf = [0u8; TRICK_FACTOR_OUT_BYTES];
        assert!(encode_trick_factorized_output_le(&out_cross, &mut tf_out_buf));

        // 2D EB geometry: right arm tucked behind midline on left side + left wrist also on left side
        let eb_ok = evaluate_eb_2d_geometry(
            true,
            true,
            200.0,
            180.0,
            185.0,
            245.0,
            210.0,
            295.0,
            0.90,
            280.0,
            180.0,
            255.0,
            275.0,
            218.0,
            295.0,
            0.88,
            240.0,
            300.0,
            120.0,
            0.10,
        );
        assert!(eb_ok, "valid 2D behind-hip foreshortened EB posture must pass");
        let eb_open = evaluate_eb_2d_geometry(
            true,
            true,
            200.0,
            180.0,
            175.0,
            232.0,
            160.0,
            290.0,
            0.90,
            280.0,
            180.0,
            305.0,
            232.0,
            320.0,
            290.0,
            0.90,
            240.0,
            300.0,
            120.0,
            2.0,
        );
        assert!(!eb_open, "open regular posture must not pass 2D EB geometry");

        // T3-02 parity guard: sub-380ms inter-jump gap (e.g. 150ms double-trigger) must NEVER emit DU
        let mut short_gap_du_inp = base_inp;
        short_gap_du_inp.flight_ms = 320;
        short_gap_du_inp.jump_gap_ms = 150;
        short_gap_du_inp.audio_bursts_in_flight = 2;
        let out_short_gap = resolve_trick_factorized(&short_gap_du_inp);
        assert_ne!(
            out_short_gap.top1_move_ordinal, MOVE_DOUBLE_UNDER,
            "150ms inter-jump gap must not classify as DOUBLE_UNDER even with inflated flight_ms"
        );

        // classify_multiplicity edge cases: negative, 0, NaN, DU, TU
        assert_eq!(
            classify_multiplicity(-50, f32::NAN, f32::NAN, 3, true, 2, f32::INFINITY),
            MULT_SINGLE_UNDER
        );
        assert_eq!(
            classify_multiplicity(0, 0.0, 0.0, 0, false, 0, 0.0),
            MULT_SINGLE_UNDER
        );
        assert_eq!(
            classify_multiplicity(260, 0.14, 0.08, 2, false, 0, 0.0),
            MULT_DOUBLE_UNDER
        );
        assert_eq!(
            classify_multiplicity(480, 0.20, 0.08, 3, false, 0, 0.0),
            MULT_TRIPLE_UNDER
        );
    }


    #[test]
    fn test_priority3_online_mode_decoder_and_select_peak_indices() {
        // select_peak_indices golden cases
        let mut out_idx = [0i32; 16];
        let c1 = select_peak_indices(
            &[0.1, 0.8, 0.8, 0.1, 0.1, 0.9, 0.1],
            &[0, 33, 66, 99, 132, 166, 199],
            0.5,
            40,
            100,
            &mut out_idx,
        );
        assert_eq!(&out_idx[..c1], &[2, 5]);
        let c2 = select_peak_indices(
            &[0.1, f32::NAN, 0.1, 0.9, 0.1, f32::INFINITY, 0.1],
            &[0, 33, 66, 99, 132, 165, 198],
            0.5,
            40,
            100,
            &mut out_idx,
        );
        assert_eq!(&out_idx[..c2], &[3]);
        assert_eq!(
            select_peak_indices(&[0.1, 0.9, 0.1], &[0, 33, 66], f32::NAN, 40, 100, &mut out_idx),
            0
        );

        // OnlineModeDecoderState: zero-initialized buffer clean reset + trip NaN confidence guard
        let mut st_buf = [0u8; MODE_DECODER_STATE_BYTES];
        let Some(mut dec) = OnlineModeDecoderState::from_le_bytes(&st_buf) else {
            panic!("decoder state decode failed");
        };
        let trip_out = dec.step(&OnlineModeDecoderInput {
            timestamp_ms: 100,
            hip_lift: 0.0,
            curr_lift_mm: 0.0,
            audio_z: 0.0,
            p_jump: 0.9,
            p_active: 0.9,
            p_trip: f32::NAN,
            is_trip_jerk_flag: true,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(trip_out.event_kind, DECODER_EVENT_TRIP);
        assert!(
            trip_out.confidence.is_finite() && (trip_out.confidence - 0.85).abs() < 1e-6,
            "NaN p_trip on jerk trip must produce finite 0.85 confidence"
        );

        // Within 220ms post-trip cooldown -> jump peak suppressed
        let _ = dec.step(&OnlineModeDecoderInput {
            timestamp_ms: 133,
            hip_lift: 0.12,
            curr_lift_mm: 25.0,
            audio_z: 0.0,
            p_jump: 0.30,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        let _ = dec.step(&OnlineModeDecoderInput {
            timestamp_ms: 166,
            hip_lift: 0.14,
            curr_lift_mm: 28.0,
            audio_z: 0.0,
            p_jump: 0.92,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        let suppressed = dec.step(&OnlineModeDecoderInput {
            timestamp_ms: 199,
            hip_lift: 0.05,
            curr_lift_mm: 20.0,
            audio_z: 0.0,
            p_jump: 0.20,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(suppressed.event_kind, DECODER_EVENT_NONE);

        // > 150ms capture gap resets cooldown & history cleanly, allowing valid jump >= 15mm lift
        let _ = dec.step(&OnlineModeDecoderInput {
            timestamp_ms: 500,
            hip_lift: 0.02,
            curr_lift_mm: 18.0,
            audio_z: 0.0,
            p_jump: 0.20,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        let _ = dec.step(&OnlineModeDecoderInput {
            timestamp_ms: 533,
            hip_lift: 0.14,
            curr_lift_mm: 30.0,
            audio_z: 1.8,
            p_jump: 0.90,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        let jump_ev = dec.step(&OnlineModeDecoderInput {
            timestamp_ms: 566,
            hip_lift: 0.02,
            curr_lift_mm: 10.0,
            audio_z: 1.8,
            p_jump: 0.20,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(jump_ev.event_kind, DECODER_EVENT_JUMP);
        assert_eq!(jump_ev.source_code, DECODER_SOURCE_FUSED);
        assert!(jump_ev.flight_ms >= 40);
        assert!(dec.to_le_bytes(&mut st_buf));
        let Some(dec_rt) = OnlineModeDecoderState::from_le_bytes(&st_buf) else {
            panic!("decoder state roundtrip decode failed");
        };
        assert_eq!(dec_rt.last_jump_ms, dec.last_jump_ms);
        assert_eq!(dec_rt.last_trip_ms, dec.last_trip_ms);
        assert_eq!(dec_rt.prev_ts, dec.prev_ts);
        assert_eq!(dec_rt.prev_prev_ts, dec.prev_prev_ts);
        assert_eq!(dec_rt.airborne_start_ms, dec.airborne_start_ms);
        assert_eq!(dec_rt.last_flight_ms, dec.last_flight_ms);
        assert!((dec_rt.prev_prob - dec.prev_prob).abs() < 1e-6);
        assert!((dec_rt.prev_prev_prob - dec.prev_prev_prob).abs() < 1e-6);
        assert!((dec_rt.prev_hip_lift - dec.prev_hip_lift).abs() < 1e-6);
        assert!((dec_rt.prev_lift_mm - dec.prev_lift_mm).abs() < 1e-6);
        assert!((dec_rt.prev_prev_lift_mm - dec.prev_prev_lift_mm).abs() < 1e-6);
        assert_eq!(dec_rt.prev_blocked_by_trip_or_walk, dec.prev_blocked_by_trip_or_walk);

        let mut out_bytes = [0u8; MODE_DECODER_OUT_BYTES];
        assert!(encode_mode_decoder_output_le(&jump_ev, &mut out_bytes));
        let Some(out_rt) = decode_mode_decoder_output_le(&out_bytes) else {
            panic!("decoder output roundtrip decode failed");
        };
        assert_eq!(out_rt.event_kind, jump_ev.event_kind);
        assert_eq!(out_rt.source_code, jump_ev.source_code);
        assert_eq!(out_rt.timestamp_ms, jump_ev.timestamp_ms);
        assert!((out_rt.sub_frame_timestamp_ms - jump_ev.sub_frame_timestamp_ms).abs() < 1e-9);
        assert_eq!(out_rt.flight_ms, jump_ev.flight_ms);
        assert!((out_rt.confidence - jump_ev.confidence).abs() < 1e-6);
        assert!((out_rt.jump_amplitude - jump_ev.jump_amplitude).abs() < 1e-6);
    }


    #[test]
    fn test_checkpoint2_consensus_decoder_tricks_pyo3_bounds_and_hygiene() {
        // [F-02] Oversized frame_count > MAX_CONSENSUS_FRAMES is rejected cleanly
        let over_n = MAX_CONSENSUS_FRAMES + 1;
        let over_ts = vec![0i64; over_n];
        let mut over_ranges = vec![(0i32, 0i32); over_n];
        assert!(
            session_consensus_split(&over_ts, &[], over_n, 1000, false, 0.30, 15, 0.008, 30, &mut over_ranges)
                .is_none(),
            "F-02 oversized frame_count must return None"
        );

        // [P2R-06] Timestamp-only split (use_features=false) works with empty feat8_flat, while non-finite min_pose_conf fails when use_features=true
        let ts_only = [0i64, 33, 66, 2000, 2033];
        let mut ranges_small = [(0i32, 0i32); 5];
        let cnt_ts = session_consensus_split(
            &ts_only,
            &[],
            ts_only.len(),
            1000,
            false,
            0.30,
            15,
            0.008,
            30,
            &mut ranges_small,
        );
        assert_eq!(cnt_ts, Some(2));
        assert_eq!(&ranges_small[..2], &[(0, 3), (3, 5)]);
        assert!(
            session_consensus_split(
                &ts_only,
                &[0.5f32; 40],
                ts_only.len(),
                1000,
                true,
                f64::NAN,
                15,
                0.008,
                30,
                &mut ranges_small
            )
            .is_none()
        );

        // [F-07] Studio ONNX move resolution must preserve MOVE_DOUBLE_UNDER_CROSS when arm_logits confirms cross and rope_mult_logits is None
        let cross_arm = Some([-0.4f32, 2.2, 0.5, -0.3]);
        assert_eq!(
            resolve_studio_onnx_move(
                MOVE_DOUBLE_UNDER_CROSS,
                520,
                false,
                None,
                cross_arm,
                None
            ),
            MOVE_DOUBLE_UNDER_CROSS,
            "F-07 DOUBLE_UNDER_CROSS must not be downgraded to CRISS_CROSS"
        );
        assert_eq!(
            resolve_studio_onnx_move(MOVE_CRISS_CROSS, 520, false, None, cross_arm, None),
            MOVE_CRISS_CROSS
        );

        // [F-09] consensus_prominence_feat8 returns 0.0 whenever any value in [start, end) is non-finite
        let mut feat8_nan = [0.0f32; 5 * CONSENSUS_FEAT8_STRIDE];
        feat8_nan[1 * CONSENSUS_FEAT8_STRIDE] = 1.0;
        feat8_nan[2 * CONSENSUS_FEAT8_STRIDE] = f32::NAN;
        assert_eq!(
            consensus_prominence_feat8(&feat8_nan, 0, 4, 0),
            0.0,
            "F-09 NaN inside [start, end) must yield 0.0 prominence"
        );
        // NaN outside [start, end) at frame 4 does not poison valid [0, 3) window
        feat8_nan[2 * CONSENSUS_FEAT8_STRIDE] = 0.0;
        feat8_nan[4 * CONSENSUS_FEAT8_STRIDE] = f32::NAN;
        assert!((consensus_prominence_feat8(&feat8_nan, 0, 3, 0) - 1.0).abs() < 1e-6);

        // [F-11] round_jvm_long positive, negative, half-ties, NaN, i64::MIN/MAX
        assert_eq!(round_jvm_long(0.0), 0);
        assert_eq!(round_jvm_long(0.5), 1);
        assert_eq!(round_jvm_long(1.5), 2);
        assert_eq!(round_jvm_long(0.49999999999999994), 0);
        assert_eq!(round_jvm_long(-0.5), 0);
        assert_eq!(round_jvm_long(-1.5), -1);
        assert_eq!(round_jvm_long(-1.6), -2);
        assert_eq!(round_jvm_long(f64::NAN), 0);
        assert_eq!(round_jvm_long(i64::MIN as f64), i64::MIN);
        assert_eq!(round_jvm_long(i64::MAX as f64), i64::MAX);
        assert_eq!(round_jvm_long(-1.0e30), i64::MIN);
        assert_eq!(round_jvm_long(1.0e30), i64::MAX);

        // [F-12] saturating_sub on extreme prev_ts - prev_prev_ts never overflows
        let mut dec_ext = OnlineModeDecoderState::new();
        dec_ext.prev_prev_ts = i64::MIN + 1;
        dec_ext.prev_ts = 100;
        dec_ext.prev_prev_prob = 0.20;
        dec_ext.prev_prob = 0.90;
        dec_ext.prev_lift_mm = 30.0;
        dec_ext.prev_hip_lift = 0.12;
        let ev_ext = dec_ext.step(&OnlineModeDecoderInput {
            timestamp_ms: 133,
            hip_lift: 0.02,
            curr_lift_mm: 20.0,
            audio_z: 0.1,
            p_jump: 0.20,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(ev_ext.event_kind, DECODER_EVENT_JUMP);
        assert_eq!(ev_ext.source_code, DECODER_SOURCE_VISION);

        // [F-14] select_peak_indices: refractory suppression, gap-reset re-arm, out_indices truncation, negative ts
        let sc_ref = [0.1f32, 0.9, 0.1, 0.85, 0.1, 0.95, 0.1];
        let ts_ref = [-500i64, -467, -434, -410, -300, -267, -234]; // idx 3 within 100ms of idx 1 -> suppressed; gap -410 -> -300 (>40ms) resets refractory!
        let mut out_full = [0i32; 8];
        let kept_full = select_peak_indices(&sc_ref, &ts_ref, 0.5, 40, 100, &mut out_full);
        assert_eq!(&out_full[..kept_full], &[1, 5]);
        let mut out_trunc = [0i32; 1];
        let kept_trunc = select_peak_indices(&sc_ref, &ts_ref, 0.5, 40, 100, &mut out_trunc);
        assert_eq!(kept_trunc, 1);
        assert_eq!(out_trunc[0], 1);

        // [F-14] OnlineModeDecoderState::step: DECODER_SOURCE_AUDIO, walking step block, p_trip=+Inf vs -Inf, 450ms trip dedup
        let mut dec2 = OnlineModeDecoderState::new();
        // 1) DECODER_SOURCE_AUDIO (audio_z > 1.6 with prev_hip_lift <= 0.06)
        let _ = dec2.step(&OnlineModeDecoderInput {
            timestamp_ms: 0,
            hip_lift: 0.02,
            curr_lift_mm: 22.0,
            audio_z: 1.9,
            p_jump: 0.20,
            p_active: 1.0,
            p_trip: f32::NEG_INFINITY, // -Inf must NOT trigger trip
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        let _ = dec2.step(&OnlineModeDecoderInput {
            timestamp_ms: 33,
            hip_lift: 0.04, // <= 0.06 so not FUSED
            curr_lift_mm: 25.0,
            audio_z: 1.9,
            p_jump: 0.88,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        let ev_audio = dec2.step(&OnlineModeDecoderInput {
            timestamp_ms: 66,
            hip_lift: 0.01,
            curr_lift_mm: 18.0,
            audio_z: 1.9, // > 1.6 -> AUDIO
            p_jump: 0.20,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(ev_audio.event_kind, DECODER_EVENT_JUMP);
        assert_eq!(ev_audio.source_code, DECODER_SOURCE_AUDIO);

        // 2) Walking step flag blocks peak emission
        let _ = dec2.step(&OnlineModeDecoderInput {
            timestamp_ms: 200,
            hip_lift: 0.03,
            curr_lift_mm: 25.0,
            audio_z: 0.0,
            p_jump: 0.89,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: true,
            is_degraded_fallback: false,
        });
        let ev_walk_blocked = dec2.step(&OnlineModeDecoderInput {
            timestamp_ms: 233,
            hip_lift: 0.01,
            curr_lift_mm: 18.0,
            audio_z: 0.0,
            p_jump: 0.20,
            p_active: 1.0,
            p_trip: 0.0,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(ev_walk_blocked.event_kind, DECODER_EVENT_NONE);

        // 3) p_trip = +Inf triggers TRIP with confidence 1.0; second trip within <= 450ms is deduplicated; > 450ms emits
        let trip1 = dec2.step(&OnlineModeDecoderInput {
            timestamp_ms: 300,
            hip_lift: 0.0,
            curr_lift_mm: 0.0,
            audio_z: 0.0,
            p_jump: 0.1,
            p_active: 0.9,
            p_trip: f32::INFINITY,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(trip1.event_kind, DECODER_EVENT_TRIP);
        assert!((trip1.confidence - 1.0).abs() < 1e-6);

        // Step in <= 150ms increments so live capture gap reset (>150ms) does not wipe last_trip_ms
        for &idle_ts in &[400i64, 500, 600] {
            let _ = dec2.step(&OnlineModeDecoderInput {
                timestamp_ms: idle_ts,
                hip_lift: 0.0,
                curr_lift_mm: 0.0,
                audio_z: 0.0,
                p_jump: 0.05,
                p_active: 0.5,
                p_trip: 0.0,
                is_trip_jerk_flag: false,
                is_walking_step_flag: false,
                is_degraded_fallback: false,
            });
        }
        // At ts = 700 (700 - 300 = 400 <= 450ms) -> deduplicated
        let trip_dedup = dec2.step(&OnlineModeDecoderInput {
            timestamp_ms: 700,
            hip_lift: 0.0,
            curr_lift_mm: 0.0,
            audio_z: 0.0,
            p_jump: 0.1,
            p_active: 0.9,
            p_trip: 0.80,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(trip_dedup.event_kind, DECODER_EVENT_NONE);

        // Step past 450ms since last_trip_ms=700 (700 -> 820 -> 940 -> 1060 -> 1160: 1160 - 700 = 460 > 450ms)
        for &idle_ts in &[820i64, 940, 1060] {
            let _ = dec2.step(&OnlineModeDecoderInput {
                timestamp_ms: idle_ts,
                hip_lift: 0.0,
                curr_lift_mm: 0.0,
                audio_z: 0.0,
                p_jump: 0.05,
                p_active: 0.5,
                p_trip: 0.0,
                is_trip_jerk_flag: false,
                is_walking_step_flag: false,
                is_degraded_fallback: false,
            });
        }
        let trip2 = dec2.step(&OnlineModeDecoderInput {
            timestamp_ms: 1160,
            hip_lift: 0.0,
            curr_lift_mm: 0.0,
            audio_z: 0.0,
            p_jump: 0.1,
            p_active: 0.9,
            p_trip: 0.90,
            is_trip_jerk_flag: false,
            is_walking_step_flag: false,
            is_degraded_fallback: false,
        });
        assert_eq!(trip2.event_kind, DECODER_EVENT_TRIP);
        assert!((trip2.confidence - 0.90).abs() < 1e-6);

        // [P2R-25] map_upright_norm_to_raw_bitmap with i32::MIN dimensions never panics on raw_w - 1
        let (bx, by) = map_upright_norm_to_raw_bitmap(0.5, 0.25, i32::MIN, 0, 0);
        assert!((bx - 0.5).abs() < 1e-6 && (by - 0.25).abs() < 1e-6);

        // [P2R-26] decode_offline_viterbi_dp with negative/zero offline_split_gap_ms never overflows
        let ts_v = [0i64, 33, 66, 99];
        let pj_v = [0.1f32, 0.9, 0.1, 0.1];
        let pa_v = [0.9f32; 4];
        let pt_v = [0.0f32; 4];
        let lm_v = [20.0f32; 4];
        let dc_v = [0.9f32; 4];
        let fl_v = [0u8; 4];
        let mut o_fi = [0i32; 4];
        let mut o_ts = [0i64; 4];
        let mut o_sub = [0.0f64; 4];
        let mut o_sc = [0.0f32; 4];
        assert_eq!(
            decode_offline_viterbi_dp(
                &ts_v, &pj_v, &pa_v, &pt_v, &lm_v, &dc_v, &fl_v,
                0.5, 0.65, 100, 0.0, 0.0, 0.30, 875.0, i64::MIN,
                &mut o_fi, &mut o_ts, &mut o_sub, &mut o_sc
            ),
            0
        );
    }

}


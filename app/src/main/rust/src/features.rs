use std::f32::consts::PI;

use crate::dsp::{flush_denormal, OneEuroFilter};
use crate::pose_roi::{
    HALPE26_HIP_CENTER, HALPE26_LEFT_ANKLE, HALPE26_LEFT_BIG_TOE, HALPE26_LEFT_ELBOW,
    HALPE26_LEFT_HEEL, HALPE26_LEFT_HIP, HALPE26_LEFT_KNEE, HALPE26_LEFT_SHOULDER,
    HALPE26_LEFT_SMALL_TOE, HALPE26_LEFT_WRIST, HALPE26_NECK, HALPE26_NUM_KEYPOINTS,
    HALPE26_RIGHT_ANKLE, HALPE26_RIGHT_BIG_TOE, HALPE26_RIGHT_ELBOW, HALPE26_RIGHT_HEEL,
    HALPE26_RIGHT_HIP, HALPE26_RIGHT_KNEE, HALPE26_RIGHT_SHOULDER, HALPE26_RIGHT_SMALL_TOE,
    HALPE26_RIGHT_WRIST,
};


// ============================================================================
// v10-M3 Priority 1: Full 24-ch JVF8 Kinematic Signal Extractor SSoT
// ============================================================================
pub const JVF8_NUM_LANDMARKS: usize = 17;
pub const JVF8_NUM_CHANNELS: usize = 24;
pub const JVF8_STATE_BYTES: usize = 512;
pub const JVF8_IN_BYTES: usize = 312;
pub const JVF8_OUT_BYTES: usize = 160;
const JVF8_STATE_MAGIC: u32 = 0x4A56_4638; // "JVF8"

const JVF8_MIN_TORSO_PX: f32 = 24.0;
const JVF8_DISTAL_MIN_CONF: f32 = 0.40;
const JVF8_CORE_MIN_CONF: f32 = 0.35;
const JVF8_NOMINAL_DT_SEC: f32 = 1.0 / 30.0;
const JVF8_MAX_DERIVATIVE_DT_NS: i128 = 500_000_000;
const JVF8_BASELINE_RESET_DT_NS: i128 = 2_000_000_000;
const JVF8_ONE_EURO_MIN_CUTOFF: f32 = 1.2;
const JVF8_ONE_EURO_BETA: f32 = 0.05;
const JVF8_ONE_EURO_D_CUTOFF: f32 = 1.0;
const JVF8_SG_WINDOW: usize = 5;

const JVF8_MAX_JERK_ABS: f32 = 20_000.0;
const JVF8_TRIP_JERK_THRESHOLD: f32 = 4_500.0;
const JVF8_TRIP_ASYMMETRY_THRESHOLD: f32 = 0.35;
const JVF8_TRIP_CATASTROPHIC_JERK_THRESHOLD: f32 = 8_500.0;
const JVF8_TRIP_CATASTROPHIC_ACCEL_MAX: f32 = -160.0;
const JVF8_WALKING_ANKLE_ASYM_MIN: f32 = 0.20;
const JVF8_WALKING_MAX_HIP_LIFT: f32 = 0.045;
const JVF8_WALKING_MAX_HIP_VEL: f32 = 0.95;
const JVF8_WALKING_MAX_ANKLE_VEL: f32 = 2.4;
const JVF8_WALKING_PLANTED_ANKLE_MAX: f32 = 0.025;

const LM_LEFT_SHOULDER: usize = 1;
const LM_RIGHT_SHOULDER: usize = 2;
const LM_LEFT_ELBOW: usize = 3;
const LM_RIGHT_ELBOW: usize = 4;
const LM_LEFT_WRIST: usize = 5;
const LM_RIGHT_WRIST: usize = 6;
const LM_LEFT_HIP: usize = 7;
const LM_RIGHT_HIP: usize = 8;
const LM_LEFT_KNEE: usize = 9;
const LM_RIGHT_KNEE: usize = 10;
const LM_LEFT_ANKLE: usize = 11;
const LM_RIGHT_ANKLE: usize = 12;
const LM_LEFT_HEEL: usize = 13;
const LM_RIGHT_HEEL: usize = 14;
const LM_LEFT_FOOT_INDEX: usize = 15;
const LM_RIGHT_FOOT_INDEX: usize = 16;

#[derive(Clone, Copy, Debug)]
struct GatedLandmark {
    x: f32,
    y: f32,
    z: f32,
    z_valid: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Jvf8StepInput {
    pub timestamp_ns: i64,
    pub image_width: i32,
    pub image_height: i32,
    pub has_world_3d: bool,
    pub z_is_torso_normalized: bool,
    pub audio_hpss_whip_flux: f32,
    pub audio_local_mad_z: f32,
    pub optical_knee_ankle_energy: f32,
    pub present_mask: u32,
    pub landmarks_xyzc: [[f32; 4]; JVF8_NUM_LANDMARKS],
}

#[derive(Clone, Copy, Debug)]
pub struct Jvf8StepOutput {
    pub channels: [f32; JVF8_NUM_CHANNELS],
    pub torso_scale_px: f32,
    pub leg_scale_px: f32,
    pub mean_distal_conf: f32,
    pub last_dt_sec: f32,
    pub hip_velocity_norm_per_sec: f32,
    pub hip_accel_norm_per_sec2: f32,
    pub ankle_velocity_norm_per_sec: f32,
    pub ankle_accel_norm_per_sec2: f32,
    pub ankle_jerk_norm_per_sec3: f32,
    pub landing_asymmetry_norm: f32,
    pub wrist_z_offset_norm: f32,
    pub has_world_3d: bool,
    pub is_front_facing: bool,
    pub is_trip_jerk_flag: bool,
    pub is_walking_step_flag: bool,
}

#[derive(Clone, Debug)]
pub struct Jvf8ExtractorState {
    pub sm_torso: f32,
    pub sm_leg: f32,
    pub sm_hip_y: f32,
    pub sm_shoulder_y: f32,
    pub sm_ankle_y: f32,
    pub prev_ank_mid_y: f32,
    pub prev_hip_mid_x: f32,
    pub prev_hip_mid_y: f32,
    pub ema_hip_vx2: f32,
    pub ema_hip_vy2: f32,
    pub has_baseline: bool,
    pub has_last_timestamp: bool,
    pub has_prev_ank_mid_y: bool,
    pub has_prev_hip_mid: bool,
    pub last_timestamp_ns: i64,
    pub prev_hip_norm: f32,
    pub prev_ankle_norm: f32,
    pub prev_hip_vel: f32,
    pub prev_ankle_vel: f32,
    pub prev_left_ankle_norm: f32,
    pub prev_right_ankle_norm: f32,
    pub prev_left_ankle_vel: f32,
    pub prev_right_ankle_vel: f32,
    pub prev_ankle_accel: f32,
    pub derivative_frame_count: u32,
    pub sg_hip_hist: [f32; JVF8_SG_WINDOW],
    pub sg_ank_hist: [f32; JVF8_SG_WINDOW],
    pub sg_l_ank_hist: [f32; JVF8_SG_WINDOW],
    pub sg_r_ank_hist: [f32; JVF8_SG_WINDOW],
    pub sg_count: usize,
    pub last_dt_sec: f32,
    pub foot_filters: [OneEuroFilter; 4],
    pub last_valid_x: [f32; JVF8_NUM_LANDMARKS],
    pub last_valid_y: [f32; JVF8_NUM_LANDMARKS],
    pub last_valid_z: [f32; JVF8_NUM_LANDMARKS],
    pub last_valid_z_ok: [bool; JVF8_NUM_LANDMARKS],
    pub has_last_valid: [bool; JVF8_NUM_LANDMARKS],
    pub dropout_frames: [u32; JVF8_NUM_LANDMARKS],
}

impl Default for Jvf8ExtractorState {
    fn default() -> Self {
        Self::new()
    }
}

impl Jvf8ExtractorState {
    pub const fn new() -> Self {
        let f = OneEuroFilter::new(
            JVF8_ONE_EURO_MIN_CUTOFF,
            JVF8_ONE_EURO_BETA,
            JVF8_ONE_EURO_D_CUTOFF,
        );
        Self {
            sm_torso: 120.0,
            sm_leg: 140.0,
            sm_hip_y: 0.0,
            sm_shoulder_y: 0.0,
            sm_ankle_y: 0.0,
            prev_ank_mid_y: 0.0,
            prev_hip_mid_x: 0.0,
            prev_hip_mid_y: 0.0,
            ema_hip_vx2: 0.0,
            ema_hip_vy2: 0.0,
            has_baseline: false,
            has_last_timestamp: false,
            has_prev_ank_mid_y: false,
            has_prev_hip_mid: false,
            last_timestamp_ns: 0,
            prev_hip_norm: 0.0,
            prev_ankle_norm: 0.0,
            prev_hip_vel: 0.0,
            prev_ankle_vel: 0.0,
            prev_left_ankle_norm: 0.0,
            prev_right_ankle_norm: 0.0,
            prev_left_ankle_vel: 0.0,
            prev_right_ankle_vel: 0.0,
            prev_ankle_accel: 0.0,
            derivative_frame_count: 0,
            sg_hip_hist: [0.0; JVF8_SG_WINDOW],
            sg_ank_hist: [0.0; JVF8_SG_WINDOW],
            sg_l_ank_hist: [0.0; JVF8_SG_WINDOW],
            sg_r_ank_hist: [0.0; JVF8_SG_WINDOW],
            sg_count: 0,
            last_dt_sec: JVF8_NOMINAL_DT_SEC,
            foot_filters: [f, f, f, f],
            last_valid_x: [0.0; JVF8_NUM_LANDMARKS],
            last_valid_y: [0.0; JVF8_NUM_LANDMARKS],
            last_valid_z: [0.0; JVF8_NUM_LANDMARKS],
            last_valid_z_ok: [false; JVF8_NUM_LANDMARKS],
            has_last_valid: [false; JVF8_NUM_LANDMARKS],
            dropout_frames: [0; JVF8_NUM_LANDMARKS],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn sanitize_f32(v: f32, default_val: f32) -> f32 {
        if v.is_finite() {
            flush_denormal(v)
        } else {
            default_val
        }
    }

    #[inline]
    fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
        if v.is_finite() {
            flush_denormal(v.clamp(lo, hi))
        } else {
            fallback
        }
    }

    #[inline]
    fn avg2_opt(a: Option<f32>, b: Option<f32>, fallback: f32) -> f32 {
        match (a, b) {
            (Some(va), Some(vb)) => 0.5 * (va + vb),
            (Some(va), None) => va,
            (None, Some(vb)) => vb,
            (None, None) => fallback,
        }
    }

    #[inline]
    fn knee_flexion_rad(
        hip: Option<GatedLandmark>,
        knee: Option<GatedLandmark>,
        ankle: Option<GatedLandmark>,
    ) -> f32 {
        let (Some(h), Some(k), Some(a)) = (hip, knee, ankle) else {
            return 0.0;
        };
        let ax = (h.x - k.x) as f64;
        let ay = (h.y - k.y) as f64;
        let bx = (a.x - k.x) as f64;
        let by = (a.y - k.y) as f64;
        let mag = ax.hypot(ay) * bx.hypot(by);
        if !mag.is_finite() || mag < 1e-4 {
            return 0.0;
        }
        let cos_theta = ((ax * bx + ay * by) / mag).clamp(-1.0, 1.0);
        let inner_angle = cos_theta.acos() as f32;
        Self::clamp_finite(PI - inner_angle, 0.0, 2.6, 0.0)
    }

    #[inline]
    fn sg_velocity_5(hist: &[f32; JVF8_SG_WINDOW], dt_sec: f32) -> f32 {
        (26.0 * hist[0] - 27.0 * hist[1] - 40.0 * hist[2] - 13.0 * hist[3] + 54.0 * hist[4])
            / (70.0 * dt_sec)
    }

    fn push_sg_history(&mut self, hip_val: f32, ank_val: f32, l_ank_val: f32, r_ank_val: f32) {
        if self.sg_count < JVF8_SG_WINDOW {
            let idx = self.sg_count;
            self.sg_hip_hist[idx] = hip_val;
            self.sg_ank_hist[idx] = ank_val;
            self.sg_l_ank_hist[idx] = l_ank_val;
            self.sg_r_ank_hist[idx] = r_ank_val;
            self.sg_count += 1;
        } else {
            for i in 0..(JVF8_SG_WINDOW - 1) {
                self.sg_hip_hist[i] = self.sg_hip_hist[i + 1];
                self.sg_ank_hist[i] = self.sg_ank_hist[i + 1];
                self.sg_l_ank_hist[i] = self.sg_l_ank_hist[i + 1];
                self.sg_r_ank_hist[i] = self.sg_r_ank_hist[i + 1];
            }
            self.sg_hip_hist[JVF8_SG_WINDOW - 1] = hip_val;
            self.sg_ank_hist[JVF8_SG_WINDOW - 1] = ank_val;
            self.sg_l_ank_hist[JVF8_SG_WINDOW - 1] = l_ank_val;
            self.sg_r_ank_hist[JVF8_SG_WINDOW - 1] = r_ank_val;
        }
    }

    fn gated(&mut self, inp: &Jvf8StepInput, lm_idx: usize, min_conf: f32) -> Option<GatedLandmark> {
        let present = (inp.present_mask & (1u32 << lm_idx)) != 0;
        if present {
            let [x, y, z, conf] = inp.landmarks_xyzc[lm_idx];
            if conf >= min_conf && x.is_finite() && y.is_finite() {
                let z_valid = z.is_finite();
                let safe_x = flush_denormal(x);
                let safe_y = flush_denormal(y);
                let safe_z = if z_valid { flush_denormal(z) } else { 0.0 };
                self.last_valid_x[lm_idx] = safe_x;
                self.last_valid_y[lm_idx] = safe_y;
                self.last_valid_z[lm_idx] = safe_z;
                self.last_valid_z_ok[lm_idx] = z_valid;
                self.has_last_valid[lm_idx] = true;
                self.dropout_frames[lm_idx] = 0;
                return Some(GatedLandmark {
                    x: safe_x,
                    y: safe_y,
                    z: safe_z,
                    z_valid,
                });
            }
        }
        if self.has_last_valid[lm_idx] && self.dropout_frames[lm_idx] < 2 {
            self.dropout_frames[lm_idx] += 1;
            return Some(GatedLandmark {
                x: self.last_valid_x[lm_idx],
                y: self.last_valid_y[lm_idx],
                z: self.last_valid_z[lm_idx],
                z_valid: self.last_valid_z_ok[lm_idx],
            });
        }
        None
    }

    fn filter_foot_y(&mut self, slot: usize, raw_y: f32, dt_sec: f32) -> f32 {
        if !raw_y.is_finite() {
            return 0.0;
        }
        let safe_y = flush_denormal(raw_y);
        let safe_dt = if dt_sec.is_finite() && dt_sec > 1e-6 {
            dt_sec
        } else {
            JVF8_NOMINAL_DT_SEC
        };
        let filtered = self.foot_filters[slot].filter(safe_y, safe_dt);
        if filtered.is_finite() {
            flush_denormal(filtered)
        } else {
            safe_y
        }
    }

    pub fn step(&mut self, inp: &Jvf8StepInput) -> Jvf8StepOutput {
        let mut ch = [0.0f32; JVF8_NUM_CHANNELS];
        let eff_h = (inp.image_height.max(1)) as f32;
        let has_3d = inp.has_world_3d;

        let l_sh = self.gated(inp, LM_LEFT_SHOULDER, JVF8_CORE_MIN_CONF);
        let r_sh = self.gated(inp, LM_RIGHT_SHOULDER, JVF8_CORE_MIN_CONF);
        let l_hip = self.gated(inp, LM_LEFT_HIP, JVF8_CORE_MIN_CONF);
        let r_hip = self.gated(inp, LM_RIGHT_HIP, JVF8_CORE_MIN_CONF);
        let l_knee = self.gated(inp, LM_LEFT_KNEE, JVF8_DISTAL_MIN_CONF);
        let r_knee = self.gated(inp, LM_RIGHT_KNEE, JVF8_DISTAL_MIN_CONF);
        let l_ank = self.gated(inp, LM_LEFT_ANKLE, JVF8_DISTAL_MIN_CONF);
        let r_ank = self.gated(inp, LM_RIGHT_ANKLE, JVF8_DISTAL_MIN_CONF);
        let l_heel = self.gated(inp, LM_LEFT_HEEL, JVF8_DISTAL_MIN_CONF);
        let r_heel = self.gated(inp, LM_RIGHT_HEEL, JVF8_DISTAL_MIN_CONF);
        let l_toe = self.gated(inp, LM_LEFT_FOOT_INDEX, JVF8_DISTAL_MIN_CONF);
        let r_toe = self.gated(inp, LM_RIGHT_FOOT_INDEX, JVF8_DISTAL_MIN_CONF);
        let l_elbow = self.gated(inp, LM_LEFT_ELBOW, JVF8_DISTAL_MIN_CONF);
        let r_elbow = self.gated(inp, LM_RIGHT_ELBOW, JVF8_DISTAL_MIN_CONF);
        let l_wrist = self.gated(inp, LM_LEFT_WRIST, JVF8_DISTAL_MIN_CONF);
        let r_wrist = self.gated(inp, LM_RIGHT_WRIST, JVF8_DISTAL_MIN_CONF);

        // Drift (1), (2), (5): Gap detection (500ms derivative/OneEuro/ch18/ch22 reset, 2.0s baseline reset)
        let filter_dt_sec = if self.has_last_timestamp {
            let dt_ns = (inp.timestamp_ns as i128) - (self.last_timestamp_ns as i128);
            if dt_ns >= JVF8_MAX_DERIVATIVE_DT_NS || dt_ns <= 0 {
                for f in &mut self.foot_filters {
                    f.reset();
                }
                if dt_ns >= JVF8_BASELINE_RESET_DT_NS || dt_ns <= 0 {
                    self.has_baseline = false;
                }
                self.has_prev_ank_mid_y = false;
                self.prev_ank_mid_y = 0.0;
                self.has_prev_hip_mid = false;
                self.prev_hip_mid_x = 0.0;
                self.prev_hip_mid_y = 0.0;
                self.ema_hip_vx2 = 0.0;
                self.ema_hip_vy2 = 0.0;
            }
            if (1..JVF8_MAX_DERIVATIVE_DT_NS).contains(&dt_ns) {
                (dt_ns as f64 * 1e-9) as f32
            } else {
                JVF8_NOMINAL_DT_SEC
            }
        } else {
            JVF8_NOMINAL_DT_SEC
        };

        // Drift (2): O(1) causal stateful One-Euro Filter on 4 foot slots AFTER < 2-frame dropout hold
        let l_ank_y = l_ank.map(|p| self.filter_foot_y(0, p.y, filter_dt_sec));
        let r_ank_y = r_ank.map(|p| self.filter_foot_y(1, p.y, filter_dt_sec));
        let l_heel_y = l_heel.map(|p| self.filter_foot_y(2, p.y, filter_dt_sec));
        let r_heel_y = r_heel.map(|p| self.filter_foot_y(3, p.y, filter_dt_sec));

        let sh_mid_y = Self::avg2_opt(l_sh.map(|p| p.y), r_sh.map(|p| p.y), eff_h * 0.30);
        let hip_mid_y = Self::avg2_opt(l_hip.map(|p| p.y), r_hip.map(|p| p.y), sh_mid_y + eff_h * 0.22);
        let raw_torso = if (hip_mid_y - sh_mid_y).abs().is_finite() {
            (hip_mid_y - sh_mid_y).abs().max(JVF8_MIN_TORSO_PX)
        } else {
            JVF8_MIN_TORSO_PX
        };
        let ank_mid_y = Self::avg2_opt(l_ank_y, r_ank_y, hip_mid_y + raw_torso * 1.15);
        let raw_leg = if (ank_mid_y - hip_mid_y).abs().is_finite() {
            (ank_mid_y - hip_mid_y).abs().max(raw_torso * 0.85)
        } else {
            raw_torso * 0.85
        };

        // Drift (1): dt-invariant scale & baseline EMA
        if !self.has_baseline {
            self.sm_torso = raw_torso;
            self.sm_leg = raw_leg;
            self.sm_hip_y = hip_mid_y;
            self.sm_shoulder_y = sh_mid_y;
            self.sm_ankle_y = ank_mid_y;
            self.has_baseline = true;
        } else {
            let a_scale = ((1.0 - (-(filter_dt_sec as f64) / 0.40).exp()) as f32).clamp(0.02, 0.35);
            let a_base = ((1.0 - (-(filter_dt_sec as f64) / 0.80).exp()) as f32).clamp(0.01, 0.25);
            self.sm_torso = Self::sanitize_f32(
                self.sm_torso * (1.0 - a_scale) + raw_torso * a_scale,
                raw_torso,
            );
            self.sm_leg = Self::sanitize_f32(
                self.sm_leg * (1.0 - a_scale) + raw_leg * a_scale,
                raw_leg,
            );
            self.sm_hip_y = Self::sanitize_f32(
                self.sm_hip_y * (1.0 - a_base) + hip_mid_y * a_base,
                hip_mid_y,
            );
            self.sm_shoulder_y = Self::sanitize_f32(
                self.sm_shoulder_y * (1.0 - a_base) + sh_mid_y * a_base,
                sh_mid_y,
            );
            self.sm_ankle_y = Self::sanitize_f32(
                self.sm_ankle_y * (1.0 - a_base) + ank_mid_y * a_base,
                ank_mid_y,
            );
        }

        let scale = if self.sm_torso.is_finite() {
            self.sm_torso.max(JVF8_MIN_TORSO_PX)
        } else {
            120.0
        };
        let leg_scale = if self.sm_leg.is_finite() {
            self.sm_leg.max(JVF8_MIN_TORSO_PX)
        } else {
            140.0
        };

        ch[0] = Self::clamp_finite((self.sm_hip_y - hip_mid_y) / scale, -3.0, 3.0, 0.0);
        ch[1] = Self::clamp_finite((self.sm_shoulder_y - sh_mid_y) / scale, -3.0, 3.0, 0.0);
        ch[2] = match l_ank_y {
            Some(ly) => Self::clamp_finite((self.sm_ankle_y - ly) / leg_scale, -3.0, 3.0, 0.0),
            None => 0.0,
        };
        ch[3] = match r_ank_y {
            Some(ry) => Self::clamp_finite((self.sm_ankle_y - ry) / leg_scale, -3.0, 3.0, 0.0),
            None => 0.0,
        };
        ch[4] = match (l_ank_y, r_ank_y) {
            (Some(ly), Some(ry)) => Self::clamp_finite((ly - ry) / leg_scale, -2.5, 2.5, 0.0),
            _ => 0.0,
        };

        ch[5] = Self::knee_flexion_rad(l_hip, l_knee, l_ank);
        ch[6] = Self::knee_flexion_rad(r_hip, r_knee, r_ank);
        ch[7] = match (l_knee, r_knee) {
            (Some(lk), Some(rk)) => Self::clamp_finite((lk.y - rk.y) / leg_scale, -2.5, 2.5, 0.0),
            _ => 0.0,
        };

        ch[8] = match (l_heel_y, l_toe) {
            (Some(lhy), Some(lt)) => Self::clamp_finite((lt.y - lhy) / scale, -1.5, 1.5, 0.0),
            _ => 0.0,
        };
        ch[9] = match (r_heel_y, r_toe) {
            (Some(rhy), Some(rt)) => Self::clamp_finite((rt.y - rhy) / scale, -1.5, 1.5, 0.0),
            _ => 0.0,
        };

        let sh_span = match (l_sh, r_sh) {
            (Some(ls), Some(rs)) => {
                let d = (ls.x - rs.x).abs();
                if d.is_finite() {
                    d.max(scale * 0.25)
                } else {
                    scale * 0.65
                }
            }
            _ => scale * 0.65,
        };
        let sh_sign = match (l_sh, r_sh) {
            (Some(ls), Some(rs)) if ls.x < rs.x => 1.0f32,
            _ => -1.0f32,
        };
        ch[10] = match (l_wrist, r_wrist) {
            (Some(lw), Some(rw)) => {
                Self::clamp_finite((lw.x - rw.x).abs() / sh_span, 0.0, 3.5, 1.0)
            }
            _ => 1.0,
        };
        ch[11] = match (l_wrist, r_wrist) {
            (Some(lw), Some(rw)) => {
                Self::clamp_finite(((rw.x - lw.x) * sh_sign) / sh_span, -2.5, 2.5, 1.0)
            }
            _ => 1.0,
        };

        // Drift (3): Explicit z_is_torso_normalized flag for ch[12]
        ch[12] = match (has_3d, l_wrist, r_wrist) {
            (true, Some(lw), Some(rw)) if lw.z_valid && rw.z_valid => {
                let diff_z = if inp.z_is_torso_normalized {
                    lw.z - rw.z
                } else {
                    (lw.z - rw.z) / scale
                };
                Self::clamp_finite(diff_z, -2.5, 2.5, 0.0)
            }
            _ => 0.0,
        };

        let yaw_ratio = match (l_sh, r_sh) {
            (Some(ls), Some(rs)) => {
                Self::clamp_finite((ls.x - rs.x).abs() / scale, 0.0, 2.0, 0.5)
            }
            _ => 0.5,
        };
        ch[13] = yaw_ratio;
        ch[14] = Self::clamp_finite(scale / eff_h, 0.02, 1.0, 0.02);

        // Drift (4): Per-landmark [0, 1] clip BEFORE averaging on ch[15] (NaN/Inf -> 0.0)
        let distal_conf_at = |lm_idx: usize| -> f32 {
            if (inp.present_mask & (1u32 << lm_idx)) == 0 {
                return 0.0;
            }
            let c = inp.landmarks_xyzc[lm_idx][3];
            if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let c_la = distal_conf_at(LM_LEFT_ANKLE);
        let c_ra = distal_conf_at(LM_RIGHT_ANKLE);
        let c_lw = distal_conf_at(LM_LEFT_WRIST);
        let c_rw = distal_conf_at(LM_RIGHT_WRIST);
        let mean_distal = Self::clamp_finite((c_la + c_ra + c_lw + c_rw) * 0.25, 0.0, 1.0, 0.0);
        ch[15] = mean_distal;

        ch[16] = Self::clamp_finite(inp.audio_hpss_whip_flux, 0.0, 4.0, 0.0);
        ch[17] = Self::clamp_finite(inp.audio_local_mad_z, -2.0, 6.0, 0.0);

        let proxy_ch18 = if self.has_prev_ank_mid_y && self.prev_ank_mid_y.is_finite() && ank_mid_y.is_finite() {
            Self::clamp_finite(
                (ank_mid_y - self.prev_ank_mid_y).abs() / (leg_scale * 0.12),
                0.0,
                6.0,
                0.0,
            )
        } else {
            0.0
        };
        if ank_mid_y.is_finite() {
            self.prev_ank_mid_y = flush_denormal(ank_mid_y);
            self.has_prev_ank_mid_y = true;
        } else {
            self.has_prev_ank_mid_y = false;
        }
        ch[18] = if inp.optical_knee_ankle_energy.is_finite() && inp.optical_knee_ankle_energy > 0.0 {
            Self::clamp_finite(inp.optical_knee_ankle_energy, 0.0, 6.0, 0.0)
        } else {
            proxy_ch18
        };

        ch[19] = match (l_ank, r_ank) {
            (Some(la), Some(ra)) if scale > 1e-4 => {
                Self::clamp_finite((la.x - ra.x).abs() / scale, 0.0, 6.0, 0.0)
            }
            _ => 0.0,
        };

        match (l_wrist, r_wrist) {
            (Some(lw), Some(rw)) => {
                let mid_rel = (hip_mid_y - 0.5 * (lw.y + rw.y)) / scale;
                let diff_y = (lw.y - rw.y) / scale;
                ch[20] = Self::clamp_finite(mid_rel, -2.5, 3.0, 0.0);
                ch[21] = Self::clamp_finite(diff_y, -3.0, 3.0, 0.0);
            }
            (Some(w_single), None) | (None, Some(w_single)) => {
                let mid_rel = (hip_mid_y - w_single.y) / scale;
                ch[20] = Self::clamp_finite(mid_rel, -2.5, 3.0, 0.0);
                ch[21] = 0.0;
            }
            (None, None) => {
                ch[20] = 0.0;
                ch[21] = 0.0;
            }
        }

        // Drift (5) & (6): Gap-reset + dt-invariant ch[22] comVertKeRatio EMA (tau = 0.2498s -> 0.125 @ 30 FPS)
        let hip_mid_x = match (l_hip, r_hip) {
            (Some(lh), Some(rh)) => Some(0.5 * (lh.x + rh.x)),
            (Some(lh), None) => Some(lh.x),
            (None, Some(rh)) => Some(rh.x),
            (None, None) => None,
        };
        if let Some(hx) = hip_mid_x {
            if hx.is_finite()
                && hip_mid_y.is_finite()
                && self.has_prev_hip_mid
                && self.prev_hip_mid_x.is_finite()
                && self.prev_hip_mid_y.is_finite()
            {
                let dx_hip = (hx - self.prev_hip_mid_x) / scale;
                let dy_hip = (hip_mid_y - self.prev_hip_mid_y) / scale;
                if dx_hip.is_finite() && dy_hip.is_finite() {
                    let a_ke = ((1.0 - (-(filter_dt_sec as f64) / 0.2498).exp()) as f32)
                        .clamp(0.01, 0.90);
                    self.ema_hip_vx2 = Self::sanitize_f32(
                        self.ema_hip_vx2 * (1.0 - a_ke) + (dx_hip * dx_hip) * a_ke,
                        0.0,
                    );
                    self.ema_hip_vy2 = Self::sanitize_f32(
                        self.ema_hip_vy2 * (1.0 - a_ke) + (dy_hip * dy_hip) * a_ke,
                        0.0,
                    );
                    let ke_ratio = self.ema_hip_vy2 / (self.ema_hip_vy2 + self.ema_hip_vx2 + 1e-6);
                    ch[22] = Self::clamp_finite(ke_ratio, 0.0, 1.0, 0.0);
                } else {
                    ch[22] = 0.0;
                }
            } else {
                ch[22] = 0.0;
            }
            if hx.is_finite() && hip_mid_y.is_finite() {
                self.prev_hip_mid_x = flush_denormal(hx);
                self.prev_hip_mid_y = flush_denormal(hip_mid_y);
                self.has_prev_hip_mid = true;
            }
        } else {
            ch[22] = 0.0;
        }

        let d_elb_l = match (l_elbow, l_sh) {
            (Some(le), Some(ls)) => {
                let v = (le.y - ls.y) / scale;
                if v.is_finite() { Some(v) } else { None }
            }
            _ => None,
        };
        let d_elb_r = match (r_elbow, r_sh) {
            (Some(re), Some(rs)) => {
                let v = (re.y - rs.y) / scale;
                if v.is_finite() { Some(v) } else { None }
            }
            _ => None,
        };
        let elbow_rel_sh = Self::avg2_opt(d_elb_l, d_elb_r, 0.0);
        ch[23] = Self::clamp_finite(elbow_rel_sh, -2.0, 2.5, 0.0);

        // Drift (7): 5-point causal Savitzky-Golay velocity/accel/jerk, trip/walking flags, wrist_z_offset_norm
        let ank_mid_norm = 0.5 * (ch[2] + ch[3]);
        let ank_diff = (ch[2] - ch[3]).abs();
        let mut asym = Self::clamp_finite(ank_diff, 0.0, 5.0, 0.0);
        let mut hip_vel_out = 0.0f32;
        let mut hip_accel_out = 0.0f32;
        let mut ank_vel_out = 0.0f32;
        let mut ank_accel_out = 0.0f32;
        let mut ank_jerk_out = 0.0f32;
        let mut trip_flag = false;
        let mut walk_flag = false;

        if self.has_last_timestamp {
            let dt_ns = (inp.timestamp_ns as i128) - (self.last_timestamp_ns as i128);
            if (1..JVF8_MAX_DERIVATIVE_DT_NS).contains(&dt_ns) {
                let dt_sec = (dt_ns as f64 * 1e-9) as f32;
                self.push_sg_history(ch[0], ank_mid_norm, ch[2], ch[3]);
                let use_sg = self.sg_count >= JVF8_SG_WINDOW && (15_000_000..=80_000_000).contains(&dt_ns);
                let raw_hip_vel = if use_sg {
                    Self::sg_velocity_5(&self.sg_hip_hist, dt_sec)
                } else {
                    (ch[0] - self.prev_hip_norm) / dt_sec
                };
                let raw_ank_vel = if use_sg {
                    Self::sg_velocity_5(&self.sg_ank_hist, dt_sec)
                } else {
                    (ank_mid_norm - self.prev_ankle_norm) / dt_sec
                };
                let raw_l_ank_vel = if use_sg {
                    Self::sg_velocity_5(&self.sg_l_ank_hist, dt_sec)
                } else {
                    (ch[2] - self.prev_left_ankle_norm) / dt_sec
                };
                let raw_r_ank_vel = if use_sg {
                    Self::sg_velocity_5(&self.sg_r_ank_hist, dt_sec)
                } else {
                    (ch[3] - self.prev_right_ankle_norm) / dt_sec
                };

                let hip_vel = Self::sanitize_f32(raw_hip_vel, 0.0);
                let ank_vel = Self::sanitize_f32(raw_ank_vel, 0.0);
                let l_ank_vel = Self::sanitize_f32(raw_l_ank_vel, 0.0);
                let r_ank_vel = Self::sanitize_f32(raw_r_ank_vel, 0.0);

                let hip_accel = Self::sanitize_f32((hip_vel - self.prev_hip_vel) / dt_sec, 0.0);
                let ank_accel = Self::sanitize_f32((ank_vel - self.prev_ankle_vel) / dt_sec, 0.0);

                let raw_jerk = if self.derivative_frame_count >= 1 {
                    (ank_accel - self.prev_ankle_accel) / dt_sec
                } else {
                    0.0
                };
                let safe_jerk = Self::clamp_finite(
                    raw_jerk,
                    -JVF8_MAX_JERK_ABS,
                    JVF8_MAX_JERK_ABS,
                    0.0,
                );
                let raw_asym = ank_diff + (l_ank_vel - r_ank_vel).abs() * 0.05;
                asym = Self::clamp_finite(raw_asym, 0.0, 5.0, 0.0);

                hip_vel_out = hip_vel;
                ank_vel_out = ank_vel;
                hip_accel_out = hip_accel;
                ank_accel_out = ank_accel;
                ank_jerk_out = safe_jerk;

                trip_flag = (safe_jerk.abs() >= JVF8_TRIP_JERK_THRESHOLD
                    && asym >= JVF8_TRIP_ASYMMETRY_THRESHOLD)
                    || (safe_jerk.abs() >= JVF8_TRIP_CATASTROPHIC_JERK_THRESHOLD
                        && ank_accel <= JVF8_TRIP_CATASTROPHIC_ACCEL_MAX);

                walk_flag = !trip_flag
                    && ank_diff >= JVF8_WALKING_ANKLE_ASYM_MIN
                    && ch[0] < JVF8_WALKING_MAX_HIP_LIFT
                    && hip_vel.abs() < JVF8_WALKING_MAX_HIP_VEL
                    && ch[2].min(ch[3]) <= JVF8_WALKING_PLANTED_ANKLE_MAX
                    && ank_vel.abs() < JVF8_WALKING_MAX_ANKLE_VEL;

                self.prev_hip_vel = hip_vel;
                self.prev_ankle_vel = ank_vel;
                self.prev_left_ankle_vel = l_ank_vel;
                self.prev_right_ankle_vel = r_ank_vel;
                self.prev_ankle_accel = ank_accel;
                self.derivative_frame_count =
                    self.derivative_frame_count.saturating_add(1).min(i32::MAX as u32);
                self.last_dt_sec = dt_sec;
            } else {
                asym = 0.0;
                self.prev_hip_vel = 0.0;
                self.prev_ankle_vel = 0.0;
                self.prev_left_ankle_vel = 0.0;
                self.prev_right_ankle_vel = 0.0;
                self.prev_ankle_accel = 0.0;
                self.derivative_frame_count = 0;
                self.sg_count = 0;
                self.push_sg_history(ch[0], ank_mid_norm, ch[2], ch[3]);
            }
        } else {
            self.derivative_frame_count = 0;
            self.sg_count = 0;
            self.push_sg_history(ch[0], ank_mid_norm, ch[2], ch[3]);
        }

        let wrist_z_offset_norm = match (has_3d, l_wrist, r_wrist) {
            (true, Some(lw), Some(rw)) if lw.z_valid && rw.z_valid => {
                let hip_mid_z = Self::avg2_opt(
                    l_hip.filter(|p| p.z_valid).map(|p| p.z),
                    r_hip.filter(|p| p.z_valid).map(|p| p.z),
                    0.0,
                );
                let raw_behind = (lw.z - hip_mid_z).max(rw.z - hip_mid_z);
                let behind_norm = if inp.z_is_torso_normalized {
                    raw_behind
                } else {
                    raw_behind / scale
                };
                Self::clamp_finite(behind_norm, -2.5, 2.5, 0.0)
            }
            _ => 0.0,
        };

        self.last_timestamp_ns = inp.timestamp_ns;
        self.has_last_timestamp = true;
        self.prev_hip_norm = ch[0];
        self.prev_ankle_norm = ank_mid_norm;
        self.prev_left_ankle_norm = ch[2];
        self.prev_right_ankle_norm = ch[3];

        Jvf8StepOutput {
            channels: ch,
            torso_scale_px: scale,
            leg_scale_px: leg_scale,
            mean_distal_conf: mean_distal,
            last_dt_sec: self.last_dt_sec,
            hip_velocity_norm_per_sec: hip_vel_out,
            hip_accel_norm_per_sec2: hip_accel_out,
            ankle_velocity_norm_per_sec: ank_vel_out,
            ankle_accel_norm_per_sec2: ank_accel_out,
            ankle_jerk_norm_per_sec3: ank_jerk_out,
            landing_asymmetry_norm: asym,
            wrist_z_offset_norm,
            has_world_3d: has_3d,
            is_front_facing: yaw_ratio >= 0.34,
            is_trip_jerk_flag: trip_flag,
            is_walking_step_flag: walk_flag,
        }
    }

    pub fn from_le_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() < JVF8_STATE_BYTES {
            return None;
        }
        let read_u32 = |byte_off: usize| -> u32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[byte_off..byte_off + 4]);
            u32::from_le_bytes(b)
        };
        let read_i64 = |byte_off: usize| -> i64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&buf[byte_off..byte_off + 8]);
            i64::from_le_bytes(b)
        };
        let read_f32 = |byte_off: usize| -> f32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[byte_off..byte_off + 4]);
            let v = f32::from_le_bytes(b);
            if v.is_finite() { flush_denormal(v) } else { 0.0 }
        };

        let magic = read_u32(0);
        if magic != JVF8_STATE_MAGIC {
            // Zero-initialized buffer (or unrecognized version) -> clean reset
            return Some(Self::new());
        }

        let mut st = Self::new();
        let flags = read_u32(4);
        st.has_baseline = (flags & 1) != 0;
        st.has_last_timestamp = (flags & 2) != 0;
        st.has_prev_ank_mid_y = (flags & 4) != 0;
        st.has_prev_hip_mid = (flags & 8) != 0;
        st.last_timestamp_ns = read_i64(8);
        st.derivative_frame_count = read_u32(16).min(i32::MAX as u32);
        st.sg_count = (read_u32(20) as usize).min(JVF8_SG_WINDOW);
        let valid_mask = read_u32(24);
        let valid_z_mask = read_u32(28);

        let raw_sm_torso = read_f32(32);
        st.sm_torso = if raw_sm_torso >= JVF8_MIN_TORSO_PX { raw_sm_torso } else { 120.0 };
        let raw_sm_leg = read_f32(36);
        st.sm_leg = if raw_sm_leg >= JVF8_MIN_TORSO_PX * 0.85 { raw_sm_leg } else { 140.0 };
        st.sm_hip_y = read_f32(40);
        st.sm_shoulder_y = read_f32(44);
        st.sm_ankle_y = read_f32(48);
        st.prev_ank_mid_y = read_f32(52);
        st.prev_hip_mid_x = read_f32(56);
        st.prev_hip_mid_y = read_f32(60);
        st.ema_hip_vx2 = read_f32(64).max(0.0);
        st.ema_hip_vy2 = read_f32(68).max(0.0);
        st.prev_hip_norm = read_f32(72);
        st.prev_ankle_norm = read_f32(76);
        st.prev_hip_vel = read_f32(80);
        st.prev_ankle_vel = read_f32(84);
        st.prev_left_ankle_norm = read_f32(88);
        st.prev_right_ankle_norm = read_f32(92);
        st.prev_left_ankle_vel = read_f32(96);
        st.prev_right_ankle_vel = read_f32(100);
        st.prev_ankle_accel = read_f32(104);
        let raw_dt = read_f32(108);
        st.last_dt_sec = if raw_dt > 1e-6 { raw_dt } else { JVF8_NOMINAL_DT_SEC };

        for (slot, filt) in st.foot_filters.iter_mut().enumerate() {
            let base = 112 + slot * 8;
            filt.x_prev = read_f32(base);
            filt.dx_prev = read_f32(base + 4);
            filt.initialized = (flags & (1u32 << (4 + slot))) != 0;
        }
        for i in 0..JVF8_SG_WINDOW {
            st.sg_hip_hist[i] = read_f32(144 + i * 4);
            st.sg_ank_hist[i] = read_f32(164 + i * 4);
            st.sg_l_ank_hist[i] = read_f32(184 + i * 4);
            st.sg_r_ank_hist[i] = read_f32(204 + i * 4);
        }
        for i in 0..JVF8_NUM_LANDMARKS {
            st.has_last_valid[i] = (valid_mask & (1u32 << i)) != 0;
            st.last_valid_z_ok[i] = (valid_z_mask & (1u32 << i)) != 0;
            st.last_valid_x[i] = read_f32(224 + i * 4);
            st.last_valid_y[i] = read_f32(292 + i * 4);
            st.last_valid_z[i] = read_f32(360 + i * 4);
            st.dropout_frames[i] = read_u32(428 + i * 4).min(2);
        }
        Some(st)
    }

    pub fn to_le_bytes(&self, buf: &mut [u8]) -> bool {
        if buf.len() < JVF8_STATE_BYTES {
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

        let mut flags = 0u32;
        if self.has_baseline { flags |= 1; }
        if self.has_last_timestamp { flags |= 2; }
        if self.has_prev_ank_mid_y { flags |= 4; }
        if self.has_prev_hip_mid { flags |= 8; }
        for (slot, filt) in self.foot_filters.iter().enumerate() {
            if filt.initialized {
                flags |= 1u32 << (4 + slot);
            }
        }
        let mut valid_mask = 0u32;
        let mut valid_z_mask = 0u32;
        for i in 0..JVF8_NUM_LANDMARKS {
            if self.has_last_valid[i] {
                valid_mask |= 1u32 << i;
            }
            if self.last_valid_z_ok[i] {
                valid_z_mask |= 1u32 << i;
            }
        }

        write_u32(buf, 0, JVF8_STATE_MAGIC);
        write_u32(buf, 4, flags);
        write_i64(buf, 8, self.last_timestamp_ns);
        write_u32(buf, 16, self.derivative_frame_count.min(i32::MAX as u32));
        write_u32(buf, 20, self.sg_count as u32);
        write_u32(buf, 24, valid_mask);
        write_u32(buf, 28, valid_z_mask);

        write_f32(buf, 32, self.sm_torso);
        write_f32(buf, 36, self.sm_leg);
        write_f32(buf, 40, self.sm_hip_y);
        write_f32(buf, 44, self.sm_shoulder_y);
        write_f32(buf, 48, self.sm_ankle_y);
        write_f32(buf, 52, self.prev_ank_mid_y);
        write_f32(buf, 56, self.prev_hip_mid_x);
        write_f32(buf, 60, self.prev_hip_mid_y);
        write_f32(buf, 64, self.ema_hip_vx2);
        write_f32(buf, 68, self.ema_hip_vy2);
        write_f32(buf, 72, self.prev_hip_norm);
        write_f32(buf, 76, self.prev_ankle_norm);
        write_f32(buf, 80, self.prev_hip_vel);
        write_f32(buf, 84, self.prev_ankle_vel);
        write_f32(buf, 88, self.prev_left_ankle_norm);
        write_f32(buf, 92, self.prev_right_ankle_norm);
        write_f32(buf, 96, self.prev_left_ankle_vel);
        write_f32(buf, 100, self.prev_right_ankle_vel);
        write_f32(buf, 104, self.prev_ankle_accel);
        write_f32(buf, 108, self.last_dt_sec);

        for (slot, filt) in self.foot_filters.iter().enumerate() {
            let base = 112 + slot * 8;
            write_f32(buf, base, filt.x_prev);
            write_f32(buf, base + 4, filt.dx_prev);
        }
        for i in 0..JVF8_SG_WINDOW {
            write_f32(buf, 144 + i * 4, self.sg_hip_hist[i]);
            write_f32(buf, 164 + i * 4, self.sg_ank_hist[i]);
            write_f32(buf, 184 + i * 4, self.sg_l_ank_hist[i]);
            write_f32(buf, 204 + i * 4, self.sg_r_ank_hist[i]);
        }
        for i in 0..JVF8_NUM_LANDMARKS {
            write_f32(buf, 224 + i * 4, self.last_valid_x[i]);
            write_f32(buf, 292 + i * 4, self.last_valid_y[i]);
            write_f32(buf, 360 + i * 4, self.last_valid_z[i]);
            write_u32(buf, 428 + i * 4, self.dropout_frames[i]);
        }
        buf[496..JVF8_STATE_BYTES].fill(0);
        true
    }
}

pub fn decode_jvf8_input_le(buf: &[u8]) -> Option<Jvf8StepInput> {
    if buf.len() < JVF8_IN_BYTES {
        return None;
    }
    let read_u32 = |off: usize| -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        u32::from_le_bytes(b)
    };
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
    let read_f32 = |off: usize| -> f32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        f32::from_le_bytes(b)
    };

    let timestamp_ns = read_i64(0);
    let image_width = read_i32(8);
    let image_height = read_i32(12);
    let in_flags = read_u32(16);
    let audio_hpss_whip_flux = read_f32(20);
    let audio_local_mad_z = read_f32(24);
    let optical_knee_ankle_energy = read_f32(28);
    let present_mask = read_u32(32);

    let mut landmarks_xyzc = [[0.0f32; 4]; JVF8_NUM_LANDMARKS];
    for (i, slot) in landmarks_xyzc.iter_mut().enumerate() {
        let base = 40 + i * 16;
        slot[0] = read_f32(base);
        slot[1] = read_f32(base + 4);
        slot[2] = read_f32(base + 8);
        slot[3] = read_f32(base + 12);
    }

    Some(Jvf8StepInput {
        timestamp_ns,
        image_width,
        image_height,
        has_world_3d: (in_flags & 1) != 0,
        z_is_torso_normalized: (in_flags & 2) != 0,
        audio_hpss_whip_flux,
        audio_local_mad_z,
        optical_knee_ankle_energy,
        present_mask,
        landmarks_xyzc,
    })
}

pub fn encode_jvf8_output_le(out: &Jvf8StepOutput, buf: &mut [u8]) -> bool {
    if buf.len() < JVF8_OUT_BYTES {
        return false;
    }
    let write_f32 = |b: &mut [u8], off: usize, v: f32| {
        let sv = if v.is_finite() { flush_denormal(v) } else { 0.0 };
        b[off..off + 4].copy_from_slice(&sv.to_le_bytes());
    };
    for (i, &c) in out.channels.iter().enumerate() {
        write_f32(buf, i * 4, c);
    }
    write_f32(buf, 96, out.torso_scale_px);
    write_f32(buf, 100, out.leg_scale_px);
    write_f32(buf, 104, out.mean_distal_conf);
    write_f32(buf, 108, out.last_dt_sec);
    write_f32(buf, 112, out.hip_velocity_norm_per_sec);
    write_f32(buf, 116, out.hip_accel_norm_per_sec2);
    write_f32(buf, 120, out.ankle_velocity_norm_per_sec);
    write_f32(buf, 124, out.ankle_accel_norm_per_sec2);
    write_f32(buf, 128, out.ankle_jerk_norm_per_sec3);
    write_f32(buf, 132, out.landing_asymmetry_norm);
    write_f32(buf, 136, out.wrist_z_offset_norm);

    let mut out_flags = 0u32;
    if out.has_world_3d { out_flags |= 1; }
    if out.is_front_facing { out_flags |= 2; }
    if out.is_trip_jerk_flag { out_flags |= 4; }
    if out.is_walking_step_flag { out_flags |= 8; }
    buf[140..144].copy_from_slice(&out_flags.to_le_bytes());
    buf[144..JVF8_OUT_BYTES].fill(0);
    true
}

// ============================================================================
// Halpe26 24-ch Kinematic Signal Extractor SSoT (Zero-GC Flat ByteBuffer)
// ============================================================================
pub const HALPE26_FEAT_NUM_CHANNELS: usize = 24;
pub const HALPE26_STATE_BYTES: usize = 640;
pub const HALPE26_IN_BYTES: usize = 352;
pub const HALPE26_OUT_BYTES: usize = 160;
const HALPE26_STATE_MAGIC: u32 = 0x4832_3646; // "H26F"

const HALPE26_HIP_VEL_ONE_EURO_MIN_CUTOFF: f32 = 2.0;
const HALPE26_HIP_VEL_ONE_EURO_BETA: f32 = 0.05;
const HALPE26_HIP_VEL_ONE_EURO_D_CUTOFF: f32 = 1.0;

#[derive(Clone, Copy, Debug)]
struct Halpe26Point {
    x: f32,
    y: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Halpe26StepInput {
    pub timestamp_ns: i64,
    pub image_width: i32,
    pub image_height: i32,
    pub enable_ch12_wrist_orbit: bool,
    pub audio_hpss_whip_flux: f32,
    pub audio_local_mad_z: f32,
    pub optical_knee_ankle_energy: f32,
    pub present_mask: u32,
    pub keypoints_xyc: [[f32; 3]; HALPE26_NUM_KEYPOINTS],
}

#[derive(Clone, Copy, Debug)]
pub struct Halpe26StepOutput {
    pub channels: [f32; HALPE26_FEAT_NUM_CHANNELS],
    pub torso_scale_px: f32,
    pub leg_scale_px: f32,
    pub mean_distal_conf: f32,
    pub last_dt_sec: f32,
    pub hip_velocity_norm_per_sec: f32,
    pub hip_accel_norm_per_sec2: f32,
    pub ankle_velocity_norm_per_sec: f32,
    pub ankle_accel_norm_per_sec2: f32,
    pub ankle_jerk_norm_per_sec3: f32,
    pub landing_asymmetry_norm: f32,
    pub is_front_facing: bool,
    pub is_trip_jerk_flag: bool,
    pub is_walking_step_flag: bool,
}

#[derive(Clone, Debug)]
pub struct Halpe26ExtractorState {
    pub sm_torso: f32,
    pub sm_leg: f32,
    pub sm_hip_y: f32,
    pub sm_shoulder_y: f32,
    pub sm_ankle_y: f32,
    pub prev_ank_mid_y: f32,
    pub prev_hip_mid_x: f32,
    pub prev_hip_mid_y: f32,
    pub ema_hip_vx2: f32,
    pub ema_hip_vy2: f32,
    pub has_baseline: bool,
    pub has_last_timestamp: bool,
    pub has_prev_ank_mid_y: bool,
    pub has_prev_hip_mid: bool,
    pub last_timestamp_ns: i64,
    pub prev_hip_norm: f32,
    pub prev_ankle_norm: f32,
    pub prev_hip_vel: f32,
    pub prev_ankle_vel: f32,
    pub prev_left_ankle_norm: f32,
    pub prev_right_ankle_norm: f32,
    pub prev_left_ankle_vel: f32,
    pub prev_right_ankle_vel: f32,
    pub prev_ankle_accel: f32,
    pub derivative_frame_count: u32,
    pub sg_hip_hist: [f32; JVF8_SG_WINDOW],
    pub sg_ank_hist: [f32; JVF8_SG_WINDOW],
    pub sg_l_ank_hist: [f32; JVF8_SG_WINDOW],
    pub sg_r_ank_hist: [f32; JVF8_SG_WINDOW],
    pub sg_count: usize,
    pub last_dt_sec: f32,
    pub foot_filters: [OneEuroFilter; 4],
    pub hip_vx_filter: OneEuroFilter,
    pub hip_vy_filter: OneEuroFilter,
    pub prev_left_wrist_angle: f32,
    pub prev_right_wrist_angle: f32,
    pub has_prev_left_wrist_angle: bool,
    pub has_prev_right_wrist_angle: bool,
    pub last_valid_x: [f32; HALPE26_NUM_KEYPOINTS],
    pub last_valid_y: [f32; HALPE26_NUM_KEYPOINTS],
    pub has_last_valid: [bool; HALPE26_NUM_KEYPOINTS],
    pub dropout_frames: [u32; HALPE26_NUM_KEYPOINTS],
}

impl Default for Halpe26ExtractorState {
    fn default() -> Self {
        Self::new()
    }
}

impl Halpe26ExtractorState {
    pub const fn new() -> Self {
        let foot_f = OneEuroFilter::new(
            JVF8_ONE_EURO_MIN_CUTOFF,
            JVF8_ONE_EURO_BETA,
            JVF8_ONE_EURO_D_CUTOFF,
        );
        let hip_v_f = OneEuroFilter::new(
            HALPE26_HIP_VEL_ONE_EURO_MIN_CUTOFF,
            HALPE26_HIP_VEL_ONE_EURO_BETA,
            HALPE26_HIP_VEL_ONE_EURO_D_CUTOFF,
        );
        Self {
            sm_torso: 120.0,
            sm_leg: 140.0,
            sm_hip_y: 0.0,
            sm_shoulder_y: 0.0,
            sm_ankle_y: 0.0,
            prev_ank_mid_y: 0.0,
            prev_hip_mid_x: 0.0,
            prev_hip_mid_y: 0.0,
            ema_hip_vx2: 0.0,
            ema_hip_vy2: 0.0,
            has_baseline: false,
            has_last_timestamp: false,
            has_prev_ank_mid_y: false,
            has_prev_hip_mid: false,
            last_timestamp_ns: 0,
            prev_hip_norm: 0.0,
            prev_ankle_norm: 0.0,
            prev_hip_vel: 0.0,
            prev_ankle_vel: 0.0,
            prev_left_ankle_norm: 0.0,
            prev_right_ankle_norm: 0.0,
            prev_left_ankle_vel: 0.0,
            prev_right_ankle_vel: 0.0,
            prev_ankle_accel: 0.0,
            derivative_frame_count: 0,
            sg_hip_hist: [0.0; JVF8_SG_WINDOW],
            sg_ank_hist: [0.0; JVF8_SG_WINDOW],
            sg_l_ank_hist: [0.0; JVF8_SG_WINDOW],
            sg_r_ank_hist: [0.0; JVF8_SG_WINDOW],
            sg_count: 0,
            last_dt_sec: JVF8_NOMINAL_DT_SEC,
            foot_filters: [foot_f, foot_f, foot_f, foot_f],
            hip_vx_filter: hip_v_f,
            hip_vy_filter: hip_v_f,
            prev_left_wrist_angle: 0.0,
            prev_right_wrist_angle: 0.0,
            has_prev_left_wrist_angle: false,
            has_prev_right_wrist_angle: false,
            last_valid_x: [0.0; HALPE26_NUM_KEYPOINTS],
            last_valid_y: [0.0; HALPE26_NUM_KEYPOINTS],
            has_last_valid: [false; HALPE26_NUM_KEYPOINTS],
            dropout_frames: [0; HALPE26_NUM_KEYPOINTS],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn sanitize_f32(v: f32, default_val: f32) -> f32 {
        if v.is_finite() {
            flush_denormal(v)
        } else {
            default_val
        }
    }

    #[inline]
    fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
        if v.is_finite() {
            flush_denormal(v.clamp(lo, hi))
        } else {
            fallback
        }
    }

    #[inline]
    fn avg2_opt(a: Option<f32>, b: Option<f32>, fallback: f32) -> f32 {
        match (a, b) {
            (Some(va), Some(vb)) => 0.5 * (va + vb),
            (Some(va), None) => va,
            (None, Some(vb)) => vb,
            (None, None) => fallback,
        }
    }

    #[inline]
    fn wrap_pi(delta: f32) -> f32 {
        if !delta.is_finite() {
            return 0.0;
        }
        let tau = 2.0 * PI;
        let mut a = (delta + PI) % tau;
        if a < 0.0 {
            a += tau;
        }
        a - PI
    }

    #[inline]
    fn knee_flexion_rad(
        hip: Option<Halpe26Point>,
        knee: Option<Halpe26Point>,
        ankle: Option<Halpe26Point>,
    ) -> f32 {
        let (Some(h), Some(k), Some(a)) = (hip, knee, ankle) else {
            return 0.0;
        };
        let ax = (h.x - k.x) as f64;
        let ay = (h.y - k.y) as f64;
        let bx = (a.x - k.x) as f64;
        let by = (a.y - k.y) as f64;
        let mag = ax.hypot(ay) * bx.hypot(by);
        if !mag.is_finite() || mag < 1e-4 {
            return 0.0;
        }
        let cos_theta = ((ax * bx + ay * by) / mag).clamp(-1.0, 1.0);
        let inner_angle = cos_theta.acos() as f32;
        Self::clamp_finite(PI - inner_angle, 0.0, 2.6, 0.0)
    }

    #[inline]
    fn sg_velocity_5(hist: &[f32; JVF8_SG_WINDOW], dt_sec: f32) -> f32 {
        (26.0 * hist[0] - 27.0 * hist[1] - 40.0 * hist[2] - 13.0 * hist[3] + 54.0 * hist[4])
            / (70.0 * dt_sec)
    }

    fn push_sg_history(&mut self, hip_val: f32, ank_val: f32, l_ank_val: f32, r_ank_val: f32) {
        if self.sg_count < JVF8_SG_WINDOW {
            let idx = self.sg_count;
            self.sg_hip_hist[idx] = hip_val;
            self.sg_ank_hist[idx] = ank_val;
            self.sg_l_ank_hist[idx] = l_ank_val;
            self.sg_r_ank_hist[idx] = r_ank_val;
            self.sg_count += 1;
        } else {
            for i in 0..(JVF8_SG_WINDOW - 1) {
                self.sg_hip_hist[i] = self.sg_hip_hist[i + 1];
                self.sg_ank_hist[i] = self.sg_ank_hist[i + 1];
                self.sg_l_ank_hist[i] = self.sg_l_ank_hist[i + 1];
                self.sg_r_ank_hist[i] = self.sg_r_ank_hist[i + 1];
            }
            self.sg_hip_hist[JVF8_SG_WINDOW - 1] = hip_val;
            self.sg_ank_hist[JVF8_SG_WINDOW - 1] = ank_val;
            self.sg_l_ank_hist[JVF8_SG_WINDOW - 1] = l_ank_val;
            self.sg_r_ank_hist[JVF8_SG_WINDOW - 1] = r_ank_val;
        }
    }

    fn gated(&mut self, inp: &Halpe26StepInput, kpt_idx: usize, min_conf: f32) -> Option<Halpe26Point> {
        let present = (inp.present_mask & (1u32 << kpt_idx)) != 0;
        if present {
            let [x, y, conf] = inp.keypoints_xyc[kpt_idx];
            if conf.is_finite() && conf >= min_conf && x.is_finite() && y.is_finite() {
                let safe_x = flush_denormal(x);
                let safe_y = flush_denormal(y);
                self.last_valid_x[kpt_idx] = safe_x;
                self.last_valid_y[kpt_idx] = safe_y;
                self.has_last_valid[kpt_idx] = true;
                self.dropout_frames[kpt_idx] = 0;
                return Some(Halpe26Point { x: safe_x, y: safe_y });
            }
        }
        if self.has_last_valid[kpt_idx] && self.dropout_frames[kpt_idx] < 2 {
            self.dropout_frames[kpt_idx] += 1;
            return Some(Halpe26Point {
                x: self.last_valid_x[kpt_idx],
                y: self.last_valid_y[kpt_idx],
            });
        }
        None
    }

    fn filter_foot_y(&mut self, slot: usize, raw_y: f32, dt_sec: f32) -> f32 {
        if !raw_y.is_finite() {
            return 0.0;
        }
        let safe_y = flush_denormal(raw_y);
        let safe_dt = if dt_sec.is_finite() && dt_sec > 1e-6 {
            dt_sec
        } else {
            JVF8_NOMINAL_DT_SEC
        };
        let filtered = self.foot_filters[slot].filter(safe_y, safe_dt);
        if filtered.is_finite() {
            flush_denormal(filtered)
        } else {
            safe_y
        }
    }

    pub fn step(&mut self, inp: &Halpe26StepInput) -> Halpe26StepOutput {
        let mut ch = [0.0f32; HALPE26_FEAT_NUM_CHANNELS];
        let eff_h = (inp.image_height.max(1)) as f32;

        let l_sh = self.gated(inp, HALPE26_LEFT_SHOULDER, JVF8_CORE_MIN_CONF);
        let r_sh = self.gated(inp, HALPE26_RIGHT_SHOULDER, JVF8_CORE_MIN_CONF);
        let neck = self.gated(inp, HALPE26_NECK, JVF8_CORE_MIN_CONF);
        let l_hip = self.gated(inp, HALPE26_LEFT_HIP, JVF8_CORE_MIN_CONF);
        let r_hip = self.gated(inp, HALPE26_RIGHT_HIP, JVF8_CORE_MIN_CONF);
        let hip_center = self.gated(inp, HALPE26_HIP_CENTER, JVF8_CORE_MIN_CONF);
        let l_knee = self.gated(inp, HALPE26_LEFT_KNEE, JVF8_DISTAL_MIN_CONF);
        let r_knee = self.gated(inp, HALPE26_RIGHT_KNEE, JVF8_DISTAL_MIN_CONF);
        let l_ank = self.gated(inp, HALPE26_LEFT_ANKLE, JVF8_DISTAL_MIN_CONF);
        let r_ank = self.gated(inp, HALPE26_RIGHT_ANKLE, JVF8_DISTAL_MIN_CONF);
        let l_big_toe = self.gated(inp, HALPE26_LEFT_BIG_TOE, JVF8_DISTAL_MIN_CONF);
        let r_big_toe = self.gated(inp, HALPE26_RIGHT_BIG_TOE, JVF8_DISTAL_MIN_CONF);
        let l_small_toe = self.gated(inp, HALPE26_LEFT_SMALL_TOE, JVF8_DISTAL_MIN_CONF);
        let r_small_toe = self.gated(inp, HALPE26_RIGHT_SMALL_TOE, JVF8_DISTAL_MIN_CONF);
        let l_heel = self.gated(inp, HALPE26_LEFT_HEEL, JVF8_DISTAL_MIN_CONF);
        let r_heel = self.gated(inp, HALPE26_RIGHT_HEEL, JVF8_DISTAL_MIN_CONF);
        let l_elbow = self.gated(inp, HALPE26_LEFT_ELBOW, JVF8_DISTAL_MIN_CONF);
        let r_elbow = self.gated(inp, HALPE26_RIGHT_ELBOW, JVF8_DISTAL_MIN_CONF);
        let l_wrist = self.gated(inp, HALPE26_LEFT_WRIST, JVF8_DISTAL_MIN_CONF);
        let r_wrist = self.gated(inp, HALPE26_RIGHT_WRIST, JVF8_DISTAL_MIN_CONF);

        // Gap detection (500ms derivative/OneEuro/orbit/ch18/ch22 reset, 2.0s baseline reset)
        let filter_dt_sec = if self.has_last_timestamp {
            let dt_ns = (inp.timestamp_ns as i128) - (self.last_timestamp_ns as i128);
            if dt_ns >= JVF8_MAX_DERIVATIVE_DT_NS || dt_ns <= 0 {
                for f in &mut self.foot_filters {
                    f.reset();
                }
                self.hip_vx_filter.reset();
                self.hip_vy_filter.reset();
                if dt_ns >= JVF8_BASELINE_RESET_DT_NS || dt_ns <= 0 {
                    self.has_baseline = false;
                }
                self.has_prev_ank_mid_y = false;
                self.prev_ank_mid_y = 0.0;
                self.has_prev_hip_mid = false;
                self.prev_hip_mid_x = 0.0;
                self.prev_hip_mid_y = 0.0;
                self.ema_hip_vx2 = 0.0;
                self.ema_hip_vy2 = 0.0;
                self.has_prev_left_wrist_angle = false;
                self.has_prev_right_wrist_angle = false;
                self.prev_left_wrist_angle = 0.0;
                self.prev_right_wrist_angle = 0.0;
            }
            if (1..JVF8_MAX_DERIVATIVE_DT_NS).contains(&dt_ns) {
                (dt_ns as f64 * 1e-9) as f32
            } else {
                JVF8_NOMINAL_DT_SEC
            }
        } else {
            JVF8_NOMINAL_DT_SEC
        };

        let l_ank_y = l_ank.map(|p| self.filter_foot_y(0, p.y, filter_dt_sec));
        let r_ank_y = r_ank.map(|p| self.filter_foot_y(1, p.y, filter_dt_sec));
        let l_heel_y = l_heel.map(|p| self.filter_foot_y(2, p.y, filter_dt_sec));
        let r_heel_y = r_heel.map(|p| self.filter_foot_y(3, p.y, filter_dt_sec));

        // Native NECK (18) + HIP_CENTER (19) fallback for side-angle occlusion
        let sh_mid_y = match (l_sh, r_sh) {
            (Some(ls), Some(rs)) => 0.5 * (ls.y + rs.y),
            (Some(ls), None) => neck.map(|n| n.y).unwrap_or(ls.y),
            (None, Some(rs)) => neck.map(|n| n.y).unwrap_or(rs.y),
            (None, None) => neck.map(|n| n.y).unwrap_or(eff_h * 0.30),
        };
        let hip_mid_y = match (l_hip, r_hip) {
            (Some(lh), Some(rh)) => 0.5 * (lh.y + rh.y),
            (Some(lh), None) => hip_center.map(|hc| hc.y).unwrap_or(lh.y),
            (None, Some(rh)) => hip_center.map(|hc| hc.y).unwrap_or(rh.y),
            (None, None) => hip_center.map(|hc| hc.y).unwrap_or(sh_mid_y + eff_h * 0.22),
        };

        let raw_torso = if (hip_mid_y - sh_mid_y).abs().is_finite() {
            (hip_mid_y - sh_mid_y).abs().max(JVF8_MIN_TORSO_PX)
        } else {
            JVF8_MIN_TORSO_PX
        };
        let ank_mid_y = Self::avg2_opt(l_ank_y, r_ank_y, hip_mid_y + raw_torso * 1.15);
        let raw_leg = if (ank_mid_y - hip_mid_y).abs().is_finite() {
            (ank_mid_y - hip_mid_y).abs().max(raw_torso * 0.85)
        } else {
            raw_torso * 0.85
        };

        if !self.has_baseline {
            self.sm_torso = raw_torso;
            self.sm_leg = raw_leg;
            self.sm_hip_y = hip_mid_y;
            self.sm_shoulder_y = sh_mid_y;
            self.sm_ankle_y = ank_mid_y;
            self.has_baseline = true;
        } else {
            let a_scale = ((1.0 - (-(filter_dt_sec as f64) / 0.40).exp()) as f32).clamp(0.02, 0.35);
            let a_base = ((1.0 - (-(filter_dt_sec as f64) / 0.80).exp()) as f32).clamp(0.01, 0.25);
            self.sm_torso = Self::sanitize_f32(
                self.sm_torso * (1.0 - a_scale) + raw_torso * a_scale,
                raw_torso,
            );
            self.sm_leg = Self::sanitize_f32(
                self.sm_leg * (1.0 - a_scale) + raw_leg * a_scale,
                raw_leg,
            );
            self.sm_hip_y = Self::sanitize_f32(
                self.sm_hip_y * (1.0 - a_base) + hip_mid_y * a_base,
                hip_mid_y,
            );
            self.sm_shoulder_y = Self::sanitize_f32(
                self.sm_shoulder_y * (1.0 - a_base) + sh_mid_y * a_base,
                sh_mid_y,
            );
            self.sm_ankle_y = Self::sanitize_f32(
                self.sm_ankle_y * (1.0 - a_base) + ank_mid_y * a_base,
                ank_mid_y,
            );
        }

        let scale = if self.sm_torso.is_finite() {
            self.sm_torso.max(JVF8_MIN_TORSO_PX)
        } else {
            120.0
        };
        let leg_scale = if self.sm_leg.is_finite() {
            self.sm_leg.max(JVF8_MIN_TORSO_PX)
        } else {
            140.0
        };

        ch[0] = Self::clamp_finite((self.sm_hip_y - hip_mid_y) / scale, -3.0, 3.0, 0.0);
        ch[1] = Self::clamp_finite((self.sm_shoulder_y - sh_mid_y) / scale, -3.0, 3.0, 0.0);
        ch[2] = match l_ank_y {
            Some(ly) => Self::clamp_finite((self.sm_ankle_y - ly) / leg_scale, -3.0, 3.0, 0.0),
            None => 0.0,
        };
        ch[3] = match r_ank_y {
            Some(ry) => Self::clamp_finite((self.sm_ankle_y - ry) / leg_scale, -3.0, 3.0, 0.0),
            None => 0.0,
        };
        ch[4] = match (l_ank_y, r_ank_y) {
            (Some(ly), Some(ry)) => Self::clamp_finite((ly - ry) / leg_scale, -2.5, 2.5, 0.0),
            _ => 0.0,
        };

        ch[5] = Self::knee_flexion_rad(l_hip, l_knee, l_ank);
        ch[6] = Self::knee_flexion_rad(r_hip, r_knee, r_ank);
        ch[7] = match (l_knee, r_knee) {
            (Some(lk), Some(rk)) => Self::clamp_finite((lk.y - rk.y) / leg_scale, -2.5, 2.5, 0.0),
            _ => 0.0,
        };

        // ch08-ch09 (FootPitch): ((BigToe + SmallToe) / 2.0 - Heel) / scale with graceful fallback
        let l_toe_mid_y = match (l_big_toe, l_small_toe) {
            (Some(bt), Some(st)) => Some(0.5 * (bt.y + st.y)),
            (Some(bt), None) => Some(bt.y),
            (None, Some(st)) => Some(st.y),
            (None, None) => None,
        };
        let r_toe_mid_y = match (r_big_toe, r_small_toe) {
            (Some(bt), Some(st)) => Some(0.5 * (bt.y + st.y)),
            (Some(bt), None) => Some(bt.y),
            (None, Some(st)) => Some(st.y),
            (None, None) => None,
        };
        ch[8] = match (l_heel_y, l_toe_mid_y) {
            (Some(lhy), Some(lty)) => Self::clamp_finite((lty - lhy) / scale, -1.5, 1.5, 0.0),
            _ => 0.0,
        };
        ch[9] = match (r_heel_y, r_toe_mid_y) {
            (Some(rhy), Some(rty)) => Self::clamp_finite((rty - rhy) / scale, -1.5, 1.5, 0.0),
            _ => 0.0,
        };

        // shSpan with max(shSpan, 0.4 * scale) floor for ch10-ch11 side-angle stability
        let sh_span_floor = scale * 0.40;
        let sh_span = match (l_sh, r_sh) {
            (Some(ls), Some(rs)) => {
                let d = (ls.x - rs.x).abs();
                if d.is_finite() {
                    d.max(sh_span_floor)
                } else {
                    (scale * 0.65).max(sh_span_floor)
                }
            }
            _ => (scale * 0.65).max(sh_span_floor),
        };
        let sh_sign = match (l_sh, r_sh) {
            (Some(ls), Some(rs)) if ls.x < rs.x => 1.0f32,
            _ => -1.0f32,
        };
        ch[10] = match (l_wrist, r_wrist) {
            (Some(lw), Some(rw)) => {
                Self::clamp_finite((lw.x - rw.x).abs() / sh_span, 0.0, 3.5, 1.0)
            }
            _ => 1.0,
        };
        ch[11] = match (l_wrist, r_wrist) {
            (Some(lw), Some(rw)) => {
                Self::clamp_finite(((rw.x - lw.x) * sh_sign) / sh_span, -2.5, 2.5, 1.0)
            }
            _ => 1.0,
        };

        // ch12: A/B gated wristOrbitSpeed (angular velocity of Elbow -> Wrist per nominal frame)
        let dt_ratio = (filter_dt_sec / JVF8_NOMINAL_DT_SEC).clamp(0.1, 15.0);
        let l_orbit = match (l_elbow, l_wrist) {
            (Some(le), Some(lw)) => {
                let dx = lw.x - le.x;
                let dy = lw.y - le.y;
                if dx.hypot(dy) > 1e-3 {
                    let ang = dy.atan2(dx);
                    let speed = if self.has_prev_left_wrist_angle {
                        Some(Self::wrap_pi(ang - self.prev_left_wrist_angle).abs() / dt_ratio)
                    } else {
                        None
                    };
                    self.prev_left_wrist_angle = flush_denormal(ang);
                    self.has_prev_left_wrist_angle = true;
                    speed
                } else {
                    self.has_prev_left_wrist_angle = false;
                    None
                }
            }
            _ => {
                self.has_prev_left_wrist_angle = false;
                None
            }
        };
        let r_orbit = match (r_elbow, r_wrist) {
            (Some(re), Some(rw)) => {
                let dx = rw.x - re.x;
                let dy = rw.y - re.y;
                if dx.hypot(dy) > 1e-3 {
                    let ang = dy.atan2(dx);
                    let speed = if self.has_prev_right_wrist_angle {
                        Some(Self::wrap_pi(ang - self.prev_right_wrist_angle).abs() / dt_ratio)
                    } else {
                        None
                    };
                    self.prev_right_wrist_angle = flush_denormal(ang);
                    self.has_prev_right_wrist_angle = true;
                    speed
                } else {
                    self.has_prev_right_wrist_angle = false;
                    None
                }
            }
            _ => {
                self.has_prev_right_wrist_angle = false;
                None
            }
        };
        ch[12] = if inp.enable_ch12_wrist_orbit {
            Self::clamp_finite(Self::avg2_opt(l_orbit, r_orbit, 0.0), 0.0, 2.5, 0.0)
        } else {
            0.0
        };

        let yaw_ratio = match (l_sh, r_sh) {
            (Some(ls), Some(rs)) => {
                Self::clamp_finite((ls.x - rs.x).abs() / scale, 0.0, 2.0, 0.5)
            }
            _ => 0.5,
        };
        ch[13] = yaw_ratio;
        ch[14] = Self::clamp_finite(scale / eff_h, 0.02, 1.0, 0.02);

        // ch15: raw SimCC confidence (no MediaPipe/ML Kit calibration hack)
        let raw_conf_at = |kpt_idx: usize| -> f32 {
            if (inp.present_mask & (1u32 << kpt_idx)) == 0 {
                return 0.0;
            }
            let c = inp.keypoints_xyc[kpt_idx][2];
            if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let c_la = raw_conf_at(HALPE26_LEFT_ANKLE);
        let c_ra = raw_conf_at(HALPE26_RIGHT_ANKLE);
        let c_lw = raw_conf_at(HALPE26_LEFT_WRIST);
        let c_rw = raw_conf_at(HALPE26_RIGHT_WRIST);
        let mean_distal = Self::clamp_finite((c_la + c_ra + c_lw + c_rw) * 0.25, 0.0, 1.0, 0.0);
        ch[15] = mean_distal;

        // ch16-ch17: causal audio HPSS pass-through (same contract)
        ch[16] = Self::clamp_finite(inp.audio_hpss_whip_flux, 0.0, 4.0, 0.0);
        ch[17] = Self::clamp_finite(inp.audio_local_mad_z, -2.0, 6.0, 0.0);

        let proxy_ch18 = if self.has_prev_ank_mid_y
            && self.prev_ank_mid_y.is_finite()
            && ank_mid_y.is_finite()
        {
            Self::clamp_finite(
                (ank_mid_y - self.prev_ank_mid_y).abs() / (leg_scale * 0.12),
                0.0,
                6.0,
                0.0,
            )
        } else {
            0.0
        };
        if ank_mid_y.is_finite() {
            self.prev_ank_mid_y = flush_denormal(ank_mid_y);
            self.has_prev_ank_mid_y = true;
        } else {
            self.has_prev_ank_mid_y = false;
        }
        ch[18] = if inp.optical_knee_ankle_energy.is_finite() && inp.optical_knee_ankle_energy > 0.0 {
            Self::clamp_finite(inp.optical_knee_ankle_energy, 0.0, 6.0, 0.0)
        } else {
            proxy_ch18
        };

        ch[19] = match (l_ank, r_ank) {
            (Some(la), Some(ra)) if scale > 1e-4 => {
                Self::clamp_finite((la.x - ra.x).abs() / scale, 0.0, 6.0, 0.0)
            }
            _ => 0.0,
        };

        match (l_wrist, r_wrist) {
            (Some(lw), Some(rw)) => {
                let mid_rel = (hip_mid_y - 0.5 * (lw.y + rw.y)) / scale;
                let diff_y = (lw.y - rw.y) / scale;
                ch[20] = Self::clamp_finite(mid_rel, -2.5, 3.0, 0.0);
                ch[21] = Self::clamp_finite(diff_y, -3.0, 3.0, 0.0);
            }
            (Some(w_single), None) | (None, Some(w_single)) => {
                let mid_rel = (hip_mid_y - w_single.y) / scale;
                ch[20] = Self::clamp_finite(mid_rel, -2.5, 3.0, 0.0);
                ch[21] = 0.0;
            }
            (None, None) => {
                ch[20] = 0.0;
                ch[21] = 0.0;
            }
        }

        // ch22: light One-Euro smoothing on hip (vx, vy) before vy^2 / (vy^2 + vx^2)
        let hip_mid_x = match (l_hip, r_hip) {
            (Some(lh), Some(rh)) => Some(0.5 * (lh.x + rh.x)),
            (Some(lh), None) => Some(hip_center.map(|hc| hc.x).unwrap_or(lh.x)),
            (None, Some(rh)) => Some(hip_center.map(|hc| hc.x).unwrap_or(rh.x)),
            (None, None) => hip_center.map(|hc| hc.x),
        };
        if let Some(hx) = hip_mid_x {
            if hx.is_finite()
                && hip_mid_y.is_finite()
                && self.has_prev_hip_mid
                && self.prev_hip_mid_x.is_finite()
                && self.prev_hip_mid_y.is_finite()
            {
                let dx_hip = (hx - self.prev_hip_mid_x) / scale;
                let dy_hip = (hip_mid_y - self.prev_hip_mid_y) / scale;
                if dx_hip.is_finite() && dy_hip.is_finite() {
                    let sm_vx = Self::sanitize_f32(
                        self.hip_vx_filter.filter(dx_hip, filter_dt_sec),
                        0.0,
                    );
                    let sm_vy = Self::sanitize_f32(
                        self.hip_vy_filter.filter(dy_hip, filter_dt_sec),
                        0.0,
                    );
                    let a_ke = ((1.0 - (-(filter_dt_sec as f64) / 0.2498).exp()) as f32)
                        .clamp(0.01, 0.90);
                    self.ema_hip_vx2 = Self::sanitize_f32(
                        self.ema_hip_vx2 * (1.0 - a_ke) + (sm_vx * sm_vx) * a_ke,
                        0.0,
                    );
                    self.ema_hip_vy2 = Self::sanitize_f32(
                        self.ema_hip_vy2 * (1.0 - a_ke) + (sm_vy * sm_vy) * a_ke,
                        0.0,
                    );
                    let ke_ratio = self.ema_hip_vy2 / (self.ema_hip_vy2 + self.ema_hip_vx2 + 1e-6);
                    ch[22] = Self::clamp_finite(ke_ratio, 0.0, 1.0, 0.0);
                } else {
                    ch[22] = 0.0;
                }
            } else {
                ch[22] = 0.0;
            }
            if hx.is_finite() && hip_mid_y.is_finite() {
                self.prev_hip_mid_x = flush_denormal(hx);
                self.prev_hip_mid_y = flush_denormal(hip_mid_y);
                self.has_prev_hip_mid = true;
            }
        } else {
            ch[22] = 0.0;
        }

        let d_elb_l = match (l_elbow, l_sh) {
            (Some(le), Some(ls)) => {
                let v = (le.y - ls.y) / scale;
                if v.is_finite() { Some(v) } else { None }
            }
            _ => None,
        };
        let d_elb_r = match (r_elbow, r_sh) {
            (Some(re), Some(rs)) => {
                let v = (re.y - rs.y) / scale;
                if v.is_finite() { Some(v) } else { None }
            }
            _ => None,
        };
        let elbow_rel_sh = Self::avg2_opt(d_elb_l, d_elb_r, 0.0);
        ch[23] = Self::clamp_finite(elbow_rel_sh, -2.0, 2.5, 0.0);

        // 5-point causal Savitzky-Golay velocity/accel/jerk & trip/walking flags
        let ank_mid_norm = 0.5 * (ch[2] + ch[3]);
        let ank_diff = (ch[2] - ch[3]).abs();
        let mut asym = Self::clamp_finite(ank_diff, 0.0, 5.0, 0.0);
        let mut hip_vel_out = 0.0f32;
        let mut hip_accel_out = 0.0f32;
        let mut ank_vel_out = 0.0f32;
        let mut ank_accel_out = 0.0f32;
        let mut ank_jerk_out = 0.0f32;
        let mut trip_flag = false;
        let mut walk_flag = false;

        if self.has_last_timestamp {
            let dt_ns = (inp.timestamp_ns as i128) - (self.last_timestamp_ns as i128);
            if (1..JVF8_MAX_DERIVATIVE_DT_NS).contains(&dt_ns) {
                let dt_sec = (dt_ns as f64 * 1e-9) as f32;
                self.push_sg_history(ch[0], ank_mid_norm, ch[2], ch[3]);
                let use_sg =
                    self.sg_count >= JVF8_SG_WINDOW && (15_000_000..=80_000_000).contains(&dt_ns);
                let raw_hip_vel = if use_sg {
                    Self::sg_velocity_5(&self.sg_hip_hist, dt_sec)
                } else {
                    (ch[0] - self.prev_hip_norm) / dt_sec
                };
                let raw_ank_vel = if use_sg {
                    Self::sg_velocity_5(&self.sg_ank_hist, dt_sec)
                } else {
                    (ank_mid_norm - self.prev_ankle_norm) / dt_sec
                };
                let raw_l_ank_vel = if use_sg {
                    Self::sg_velocity_5(&self.sg_l_ank_hist, dt_sec)
                } else {
                    (ch[2] - self.prev_left_ankle_norm) / dt_sec
                };
                let raw_r_ank_vel = if use_sg {
                    Self::sg_velocity_5(&self.sg_r_ank_hist, dt_sec)
                } else {
                    (ch[3] - self.prev_right_ankle_norm) / dt_sec
                };

                let hip_vel = Self::sanitize_f32(raw_hip_vel, 0.0);
                let ank_vel = Self::sanitize_f32(raw_ank_vel, 0.0);
                let l_ank_vel = Self::sanitize_f32(raw_l_ank_vel, 0.0);
                let r_ank_vel = Self::sanitize_f32(raw_r_ank_vel, 0.0);

                let hip_accel = Self::sanitize_f32((hip_vel - self.prev_hip_vel) / dt_sec, 0.0);
                let ank_accel = Self::sanitize_f32((ank_vel - self.prev_ankle_vel) / dt_sec, 0.0);

                let raw_jerk = if self.derivative_frame_count >= 1 {
                    (ank_accel - self.prev_ankle_accel) / dt_sec
                } else {
                    0.0
                };
                let safe_jerk =
                    Self::clamp_finite(raw_jerk, -JVF8_MAX_JERK_ABS, JVF8_MAX_JERK_ABS, 0.0);
                let raw_asym = ank_diff + (l_ank_vel - r_ank_vel).abs() * 0.05;
                asym = Self::clamp_finite(raw_asym, 0.0, 5.0, 0.0);

                hip_vel_out = hip_vel;
                ank_vel_out = ank_vel;
                hip_accel_out = hip_accel;
                ank_accel_out = ank_accel;
                ank_jerk_out = safe_jerk;

                trip_flag = (safe_jerk.abs() >= JVF8_TRIP_JERK_THRESHOLD
                    && asym >= JVF8_TRIP_ASYMMETRY_THRESHOLD)
                    || (safe_jerk.abs() >= JVF8_TRIP_CATASTROPHIC_JERK_THRESHOLD
                        && ank_accel <= JVF8_TRIP_CATASTROPHIC_ACCEL_MAX);

                walk_flag = !trip_flag
                    && ank_diff >= JVF8_WALKING_ANKLE_ASYM_MIN
                    && ch[0] < JVF8_WALKING_MAX_HIP_LIFT
                    && hip_vel.abs() < JVF8_WALKING_MAX_HIP_VEL
                    && ch[2].min(ch[3]) <= JVF8_WALKING_PLANTED_ANKLE_MAX
                    && ank_vel.abs() < JVF8_WALKING_MAX_ANKLE_VEL;

                self.prev_hip_vel = hip_vel;
                self.prev_ankle_vel = ank_vel;
                self.prev_left_ankle_vel = l_ank_vel;
                self.prev_right_ankle_vel = r_ank_vel;
                self.prev_ankle_accel = ank_accel;
                self.derivative_frame_count =
                    self.derivative_frame_count.saturating_add(1).min(i32::MAX as u32);
                self.last_dt_sec = dt_sec;
            } else {
                asym = 0.0;
                self.prev_hip_vel = 0.0;
                self.prev_ankle_vel = 0.0;
                self.prev_left_ankle_vel = 0.0;
                self.prev_right_ankle_vel = 0.0;
                self.prev_ankle_accel = 0.0;
                self.derivative_frame_count = 0;
                self.sg_count = 0;
                self.push_sg_history(ch[0], ank_mid_norm, ch[2], ch[3]);
            }
        } else {
            self.derivative_frame_count = 0;
            self.sg_count = 0;
            self.push_sg_history(ch[0], ank_mid_norm, ch[2], ch[3]);
        }

        self.last_timestamp_ns = inp.timestamp_ns;
        self.has_last_timestamp = true;
        self.prev_hip_norm = ch[0];
        self.prev_ankle_norm = ank_mid_norm;
        self.prev_left_ankle_norm = ch[2];
        self.prev_right_ankle_norm = ch[3];

        Halpe26StepOutput {
            channels: ch,
            torso_scale_px: scale,
            leg_scale_px: leg_scale,
            mean_distal_conf: mean_distal,
            last_dt_sec: self.last_dt_sec,
            hip_velocity_norm_per_sec: hip_vel_out,
            hip_accel_norm_per_sec2: hip_accel_out,
            ankle_velocity_norm_per_sec: ank_vel_out,
            ankle_accel_norm_per_sec2: ank_accel_out,
            ankle_jerk_norm_per_sec3: ank_jerk_out,
            landing_asymmetry_norm: asym,
            is_front_facing: yaw_ratio >= 0.34,
            is_trip_jerk_flag: trip_flag,
            is_walking_step_flag: walk_flag,
        }
    }

    pub fn from_le_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() < HALPE26_STATE_BYTES {
            return None;
        }
        let read_u32 = |byte_off: usize| -> u32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[byte_off..byte_off + 4]);
            u32::from_le_bytes(b)
        };
        let read_i64 = |byte_off: usize| -> i64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&buf[byte_off..byte_off + 8]);
            i64::from_le_bytes(b)
        };
        let read_f32 = |byte_off: usize| -> f32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[byte_off..byte_off + 4]);
            let v = f32::from_le_bytes(b);
            if v.is_finite() { flush_denormal(v) } else { 0.0 }
        };

        if read_u32(0) != HALPE26_STATE_MAGIC {
            return Some(Self::new());
        }

        let mut st = Self::new();
        let flags = read_u32(4);
        st.has_baseline = (flags & 1) != 0;
        st.has_last_timestamp = (flags & 2) != 0;
        st.has_prev_ank_mid_y = (flags & 4) != 0;
        st.has_prev_hip_mid = (flags & 8) != 0;
        st.hip_vx_filter.initialized = (flags & (1u32 << 8)) != 0;
        st.hip_vy_filter.initialized = (flags & (1u32 << 9)) != 0;
        st.has_prev_left_wrist_angle = (flags & (1u32 << 10)) != 0;
        st.has_prev_right_wrist_angle = (flags & (1u32 << 11)) != 0;

        st.last_timestamp_ns = read_i64(8);
        st.derivative_frame_count = read_u32(16).min(i32::MAX as u32);
        st.sg_count = (read_u32(20) as usize).min(JVF8_SG_WINDOW);
        let valid_mask = read_u32(24);

        let raw_sm_torso = read_f32(32);
        st.sm_torso = if raw_sm_torso >= JVF8_MIN_TORSO_PX { raw_sm_torso } else { 120.0 };
        let raw_sm_leg = read_f32(36);
        st.sm_leg = if raw_sm_leg >= JVF8_MIN_TORSO_PX * 0.85 { raw_sm_leg } else { 140.0 };
        st.sm_hip_y = read_f32(40);
        st.sm_shoulder_y = read_f32(44);
        st.sm_ankle_y = read_f32(48);
        st.prev_ank_mid_y = read_f32(52);
        st.prev_hip_mid_x = read_f32(56);
        st.prev_hip_mid_y = read_f32(60);
        st.ema_hip_vx2 = read_f32(64).max(0.0);
        st.ema_hip_vy2 = read_f32(68).max(0.0);
        st.prev_hip_norm = read_f32(72);
        st.prev_ankle_norm = read_f32(76);
        st.prev_hip_vel = read_f32(80);
        st.prev_ankle_vel = read_f32(84);
        st.prev_left_ankle_norm = read_f32(88);
        st.prev_right_ankle_norm = read_f32(92);
        st.prev_left_ankle_vel = read_f32(96);
        st.prev_right_ankle_vel = read_f32(100);
        st.prev_ankle_accel = read_f32(104);
        let raw_dt = read_f32(108);
        st.last_dt_sec = if raw_dt > 1e-6 { raw_dt } else { JVF8_NOMINAL_DT_SEC };
        st.prev_left_wrist_angle = read_f32(112);
        st.prev_right_wrist_angle = read_f32(116);

        for (slot, filt) in st.foot_filters.iter_mut().enumerate() {
            let base = 120 + slot * 8;
            filt.x_prev = read_f32(base);
            filt.dx_prev = read_f32(base + 4);
            filt.initialized = (flags & (1u32 << (4 + slot))) != 0;
        }
        st.hip_vx_filter.x_prev = read_f32(152);
        st.hip_vx_filter.dx_prev = read_f32(156);
        st.hip_vy_filter.x_prev = read_f32(160);
        st.hip_vy_filter.dx_prev = read_f32(164);

        for i in 0..JVF8_SG_WINDOW {
            st.sg_hip_hist[i] = read_f32(168 + i * 4);
            st.sg_ank_hist[i] = read_f32(188 + i * 4);
            st.sg_l_ank_hist[i] = read_f32(208 + i * 4);
            st.sg_r_ank_hist[i] = read_f32(228 + i * 4);
        }
        for i in 0..HALPE26_NUM_KEYPOINTS {
            st.has_last_valid[i] = (valid_mask & (1u32 << i)) != 0;
            st.last_valid_x[i] = read_f32(248 + i * 4);
            st.last_valid_y[i] = read_f32(352 + i * 4);
            st.dropout_frames[i] = read_u32(456 + i * 4).min(2);
        }
        Some(st)
    }

    pub fn to_le_bytes(&self, buf: &mut [u8]) -> bool {
        if buf.len() < HALPE26_STATE_BYTES {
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

        let mut flags = 0u32;
        if self.has_baseline { flags |= 1; }
        if self.has_last_timestamp { flags |= 2; }
        if self.has_prev_ank_mid_y { flags |= 4; }
        if self.has_prev_hip_mid { flags |= 8; }
        for (slot, filt) in self.foot_filters.iter().enumerate() {
            if filt.initialized {
                flags |= 1u32 << (4 + slot);
            }
        }
        if self.hip_vx_filter.initialized { flags |= 1u32 << 8; }
        if self.hip_vy_filter.initialized { flags |= 1u32 << 9; }
        if self.has_prev_left_wrist_angle { flags |= 1u32 << 10; }
        if self.has_prev_right_wrist_angle { flags |= 1u32 << 11; }

        let mut valid_mask = 0u32;
        for (i, &valid) in self.has_last_valid.iter().enumerate() {
            if valid {
                valid_mask |= 1u32 << i;
            }
        }

        write_u32(buf, 0, HALPE26_STATE_MAGIC);
        write_u32(buf, 4, flags);
        write_i64(buf, 8, self.last_timestamp_ns);
        write_u32(buf, 16, self.derivative_frame_count.min(i32::MAX as u32));
        write_u32(buf, 20, self.sg_count as u32);
        write_u32(buf, 24, valid_mask);
        write_u32(buf, 28, 0);

        write_f32(buf, 32, self.sm_torso);
        write_f32(buf, 36, self.sm_leg);
        write_f32(buf, 40, self.sm_hip_y);
        write_f32(buf, 44, self.sm_shoulder_y);
        write_f32(buf, 48, self.sm_ankle_y);
        write_f32(buf, 52, self.prev_ank_mid_y);
        write_f32(buf, 56, self.prev_hip_mid_x);
        write_f32(buf, 60, self.prev_hip_mid_y);
        write_f32(buf, 64, self.ema_hip_vx2);
        write_f32(buf, 68, self.ema_hip_vy2);
        write_f32(buf, 72, self.prev_hip_norm);
        write_f32(buf, 76, self.prev_ankle_norm);
        write_f32(buf, 80, self.prev_hip_vel);
        write_f32(buf, 84, self.prev_ankle_vel);
        write_f32(buf, 88, self.prev_left_ankle_norm);
        write_f32(buf, 92, self.prev_right_ankle_norm);
        write_f32(buf, 96, self.prev_left_ankle_vel);
        write_f32(buf, 100, self.prev_right_ankle_vel);
        write_f32(buf, 104, self.prev_ankle_accel);
        write_f32(buf, 108, self.last_dt_sec);
        write_f32(buf, 112, self.prev_left_wrist_angle);
        write_f32(buf, 116, self.prev_right_wrist_angle);

        for (slot, filt) in self.foot_filters.iter().enumerate() {
            let base = 120 + slot * 8;
            write_f32(buf, base, filt.x_prev);
            write_f32(buf, base + 4, filt.dx_prev);
        }
        write_f32(buf, 152, self.hip_vx_filter.x_prev);
        write_f32(buf, 156, self.hip_vx_filter.dx_prev);
        write_f32(buf, 160, self.hip_vy_filter.x_prev);
        write_f32(buf, 164, self.hip_vy_filter.dx_prev);

        for i in 0..JVF8_SG_WINDOW {
            write_f32(buf, 168 + i * 4, self.sg_hip_hist[i]);
            write_f32(buf, 188 + i * 4, self.sg_ank_hist[i]);
            write_f32(buf, 208 + i * 4, self.sg_l_ank_hist[i]);
            write_f32(buf, 228 + i * 4, self.sg_r_ank_hist[i]);
        }
        for i in 0..HALPE26_NUM_KEYPOINTS {
            write_f32(buf, 248 + i * 4, self.last_valid_x[i]);
            write_f32(buf, 352 + i * 4, self.last_valid_y[i]);
            write_u32(buf, 456 + i * 4, self.dropout_frames[i]);
        }
        buf[560..HALPE26_STATE_BYTES].fill(0);
        true
    }
}

pub fn decode_halpe26_input_le(buf: &[u8]) -> Option<Halpe26StepInput> {
    if buf.len() < HALPE26_IN_BYTES {
        return None;
    }
    let read_u32 = |off: usize| -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        u32::from_le_bytes(b)
    };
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
    let read_f32 = |off: usize| -> f32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&buf[off..off + 4]);
        f32::from_le_bytes(b)
    };

    let timestamp_ns = read_i64(0);
    let image_width = read_i32(8);
    let image_height = read_i32(12);
    let in_flags = read_u32(16);
    let audio_hpss_whip_flux = read_f32(20);
    let audio_local_mad_z = read_f32(24);
    let optical_knee_ankle_energy = read_f32(28);
    let present_mask = read_u32(32);

    let mut keypoints_xyc = [[0.0f32; 3]; HALPE26_NUM_KEYPOINTS];
    for (i, slot) in keypoints_xyc.iter_mut().enumerate() {
        let base = 40 + i * 12;
        slot[0] = read_f32(base);
        slot[1] = read_f32(base + 4);
        slot[2] = read_f32(base + 8);
    }

    Some(Halpe26StepInput {
        timestamp_ns,
        image_width,
        image_height,
        enable_ch12_wrist_orbit: (in_flags & 1) != 0,
        audio_hpss_whip_flux,
        audio_local_mad_z,
        optical_knee_ankle_energy,
        present_mask,
        keypoints_xyc,
    })
}

pub fn encode_halpe26_output_le(out: &Halpe26StepOutput, buf: &mut [u8]) -> bool {
    if buf.len() < HALPE26_OUT_BYTES {
        return false;
    }
    let write_f32 = |b: &mut [u8], off: usize, v: f32| {
        let sv = if v.is_finite() { flush_denormal(v) } else { 0.0 };
        b[off..off + 4].copy_from_slice(&sv.to_le_bytes());
    };
    for (i, &c) in out.channels.iter().enumerate() {
        write_f32(buf, i * 4, c);
    }
    write_f32(buf, 96, out.torso_scale_px);
    write_f32(buf, 100, out.leg_scale_px);
    write_f32(buf, 104, out.mean_distal_conf);
    write_f32(buf, 108, out.last_dt_sec);
    write_f32(buf, 112, out.hip_velocity_norm_per_sec);
    write_f32(buf, 116, out.hip_accel_norm_per_sec2);
    write_f32(buf, 120, out.ankle_velocity_norm_per_sec);
    write_f32(buf, 124, out.ankle_accel_norm_per_sec2);
    write_f32(buf, 128, out.ankle_jerk_norm_per_sec3);
    write_f32(buf, 132, out.landing_asymmetry_norm);

    let mut out_flags = 0u32;
    if out.is_front_facing { out_flags |= 1; }
    if out.is_trip_jerk_flag { out_flags |= 2; }
    if out.is_walking_step_flag { out_flags |= 4; }
    buf[136..140].copy_from_slice(&out_flags.to_le_bytes());
    buf[140..HALPE26_OUT_BYTES].fill(0);
    true
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::*;


    pub(crate) fn parse_f32_token(tok: &str) -> f32 {
        match tok.trim() {
            "NaN" | "nan" => f32::NAN,
            "Infinity" | "inf" | "+Infinity" => f32::INFINITY,
            "-Infinity" | "-inf" => f32::NEG_INFINITY,
            other => other.parse::<f32>().unwrap_or(0.0),
        }
    }

    pub(crate) fn parse_f64_token(tok: &str) -> f64 {
        match tok.trim() {
            "NaN" | "nan" => f64::NAN,
            "Infinity" | "inf" | "+Infinity" => f64::INFINITY,
            "-Infinity" | "-inf" => f64::NEG_INFINITY,
            other => other.parse::<f64>().unwrap_or(0.0),
        }
    }

    fn lm_name_to_idx(name: &str) -> Option<usize> {
        match name {
            "NOSE" => Some(0),
            "LEFT_SHOULDER" => Some(1),
            "RIGHT_SHOULDER" => Some(2),
            "LEFT_ELBOW" => Some(3),
            "RIGHT_ELBOW" => Some(4),
            "LEFT_WRIST" => Some(5),
            "RIGHT_WRIST" => Some(6),
            "LEFT_HIP" => Some(7),
            "RIGHT_HIP" => Some(8),
            "LEFT_KNEE" => Some(9),
            "RIGHT_KNEE" => Some(10),
            "LEFT_ANKLE" => Some(11),
            "RIGHT_ANKLE" => Some(12),
            "LEFT_HEEL" => Some(13),
            "RIGHT_HEEL" => Some(14),
            "LEFT_FOOT_INDEX" => Some(15),
            "RIGHT_FOOT_INDEX" => Some(16),
            _ => None,
        }
    }

    fn make_standing_jvf8_input(ts_ns: i64, hip_y: f32, ank_y: f32) -> Jvf8StepInput {
        let mut lms = [[0.0f32; 4]; JVF8_NUM_LANDMARKS];
        lms[0] = [240.0, hip_y - 170.0, 0.0, 0.96];
        lms[LM_LEFT_SHOULDER] = [200.0, hip_y - 120.0, 0.0, 0.95];
        lms[LM_RIGHT_SHOULDER] = [280.0, hip_y - 120.0, 0.0, 0.95];
        lms[LM_LEFT_ELBOW] = [175.0, hip_y - 68.0, 0.0, 0.92];
        lms[LM_RIGHT_ELBOW] = [305.0, hip_y - 68.0, 0.0, 0.92];
        lms[LM_LEFT_WRIST] = [160.0, hip_y - 10.0, 0.0, 0.90];
        lms[LM_RIGHT_WRIST] = [320.0, hip_y - 10.0, 0.0, 0.90];
        lms[LM_LEFT_HIP] = [210.0, hip_y, 0.0, 0.95];
        lms[LM_RIGHT_HIP] = [270.0, hip_y, 0.0, 0.95];
        lms[LM_LEFT_KNEE] = [208.0, hip_y + 90.0, 0.0, 0.94];
        lms[LM_RIGHT_KNEE] = [272.0, hip_y + 90.0, 0.0, 0.94];
        lms[LM_LEFT_ANKLE] = [206.0, ank_y, 0.0, 0.93];
        lms[LM_RIGHT_ANKLE] = [274.0, ank_y, 0.0, 0.93];
        lms[LM_LEFT_HEEL] = [204.0, ank_y + 10.0, 0.0, 0.91];
        lms[LM_RIGHT_HEEL] = [276.0, ank_y + 10.0, 0.0, 0.91];
        lms[LM_LEFT_FOOT_INDEX] = [212.0, ank_y + 16.0, 0.0, 0.91];
        lms[LM_RIGHT_FOOT_INDEX] = [268.0, ank_y + 16.0, 0.0, 0.91];
        Jvf8StepInput {
            timestamp_ns: ts_ns,
            image_width: 480,
            image_height: 640,
            has_world_3d: true,
            z_is_torso_normalized: true,
            audio_hpss_whip_flux: 0.0,
            audio_local_mad_z: 0.0,
            optical_knee_ankle_energy: 0.0,
            present_mask: (1u32 << JVF8_NUM_LANDMARKS) - 1,
            landmarks_xyzc: lms,
        }
    }



    fn dummy_jvf8_out_for_test(st: &mut Jvf8ExtractorState, ts_ns: i64, hip_y: f32) -> Jvf8StepOutput {
        st.step(&make_standing_jvf8_input(ts_ns, hip_y, 480.0))
    }


    #[test]
    fn test_jvf8_golden_vectors_30_frames_and_state_roundtrip() {
        let tsv = include_str!("../../../test/resources/jvf8_golden_vectors.tsv");
        let mut st_raw_z = Jvf8ExtractorState::new();
        let mut st_buf = [0u8; JVF8_STATE_BYTES];
        let mut out_buf = [0u8; JVF8_OUT_BYTES];
        let mut frames = 0usize;
        let one_euro_chs = [2usize, 3, 4, 8, 9, 18];

        for line in tsv.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("ts_ms") {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            assert_eq!(cols.len(), 3);
            let ts_ms = cols[0].parse::<i64>().unwrap_or(0);
            let mut lms_raw = [[0.0f32; 4]; JVF8_NUM_LANDMARKS];
            let mut lms_norm_z = [[0.0f32; 4]; JVF8_NUM_LANDMARKS];
            let mut mask = 0u32;
            for tok in cols[1].split(';') {
                let kv: Vec<&str> = tok.split(':').collect();
                if kv.len() != 2 {
                    continue;
                }
                let Some(idx) = lm_name_to_idx(kv[0]) else {
                    continue;
                };
                let nums: Vec<f32> = kv[1].split(',').map(parse_f32_token).collect();
                if nums.len() >= 4 {
                    mask |= 1u32 << idx;
                    lms_raw[idx] = [nums[0], nums[1], nums[3], nums[2]];
                    lms_norm_z[idx] = [
                        nums[0],
                        nums[1],
                        (nums[3] / 120.0).clamp(-3.0, 3.0),
                        nums[2],
                    ];
                }
            }
            let expected: Vec<f32> = cols[2].split(',').map(parse_f32_token).collect();
            assert_eq!(expected.len(), JVF8_NUM_CHANNELS);

            let inp_raw = Jvf8StepInput {
                timestamp_ns: ts_ms * 1_000_000,
                image_width: 480,
                image_height: 640,
                has_world_3d: true,
                z_is_torso_normalized: false,
                audio_hpss_whip_flux: 0.0,
                audio_local_mad_z: 0.0,
                optical_knee_ankle_energy: 0.0,
                present_mask: mask,
                landmarks_xyzc: lms_raw,
            };
            let out_raw = st_raw_z.step(&inp_raw);

            // Roundtrip via serialized 512-byte state buffer (zero-init on frame 0 == clean reset)
            let Some(mut st_norm_z) = Jvf8ExtractorState::from_le_bytes(&st_buf) else {
                panic!("state decode failed");
            };
            let inp_norm = Jvf8StepInput {
                z_is_torso_normalized: true,
                landmarks_xyzc: lms_norm_z,
                ..inp_raw
            };
            let out_norm = st_norm_z.step(&inp_norm);
            assert!(st_norm_z.to_le_bytes(&mut st_buf));
            assert!(encode_jvf8_output_le(&out_norm, &mut out_buf));

            for ch in 0..JVF8_NUM_CHANNELS {
                assert!(out_raw.channels[ch].is_finite());
                assert!(out_norm.channels[ch].is_finite());
                assert!(
                    (out_raw.channels[ch] - out_norm.channels[ch]).abs() < 1e-4,
                    "frame {} ch[{}] z_is_torso_normalized mismatch: {} vs {}",
                    frames,
                    ch,
                    out_raw.channels[ch],
                    out_norm.channels[ch]
                );
                let tol = if one_euro_chs.contains(&ch) { 0.20 } else { 0.025 };
                let diff = (out_norm.channels[ch] - expected[ch]).abs();
                assert!(
                    diff <= tol,
                    "frame {} ch[{}] golden drift: got={} exp={} diff={} tol={}",
                    frames,
                    ch,
                    out_norm.channels[ch],
                    expected[ch],
                    diff,
                    tol
                );
            }
            frames += 1;
        }
        assert_eq!(frames, 30);
    }


    #[test]
    fn test_jvf8_all_7_forensic_drift_fixes_and_nan_guards() {
        // Buffer boundary rejections
        assert!(Jvf8ExtractorState::from_le_bytes(&[0u8; JVF8_STATE_BYTES - 1]).is_none());
        assert!(decode_jvf8_input_le(&[0u8; JVF8_IN_BYTES - 1]).is_none());
        let mut short_out = [0u8; JVF8_OUT_BYTES - 1];
        let dummy_out = Jvf8ExtractorState::new().step(&make_standing_jvf8_input(0, 300.0, 480.0));
        assert!(!encode_jvf8_output_le(&dummy_out, &mut short_out));

        // Drift (1) & (6): 30 FPS vs 60 FPS dt-invariant EMA convergence on sm_hip_y and ch[22]
        let mut st_30 = Jvf8ExtractorState::new();
        let mut st_60 = Jvf8ExtractorState::new();
        let _ = st_30.step(&make_standing_jvf8_input(0, 300.0, 480.0));
        let _ = st_60.step(&make_standing_jvf8_input(0, 300.0, 480.0));
        let mut out30_last = dummy_out;
        let mut out60_last = dummy_out;
        for i in 1..=30 {
            let mut inp = make_standing_jvf8_input(i * 33_333_333, 270.0, 450.0);
            inp.landmarks_xyzc[LM_LEFT_HIP][0] += (i as f32) * 0.5;
            inp.landmarks_xyzc[LM_RIGHT_HIP][0] += (i as f32) * 0.5;
            out30_last = st_30.step(&inp);
        }
        for i in 1..=60 {
            let mut inp = make_standing_jvf8_input(i * 16_666_667, 270.0, 450.0);
            inp.landmarks_xyzc[LM_LEFT_HIP][0] += (i as f32) * 0.25;
            inp.landmarks_xyzc[LM_RIGHT_HIP][0] += (i as f32) * 0.25;
            out60_last = st_60.step(&inp);
        }
        assert!(
            (st_30.sm_hip_y - st_60.sm_hip_y).abs() < 1.0,
            "dt-invariant baseline EMA must converge similarly at 30 vs 60 FPS: {} vs {}",
            st_30.sm_hip_y,
            st_60.sm_hip_y
        );
        assert!(out30_last.channels[22].is_finite() && out60_last.channels[22].is_finite());

        // Drift (1) & (5): 500ms gap resets ch[18] & ch[22]; 2.5s gap also resets baseline (ch[0] == 0)
        let after_500ms = st_30.step(&make_standing_jvf8_input(1_600_000_000, 260.0, 440.0));
        assert_eq!(after_500ms.channels[18], 0.0, "500ms gap must reset ch[18] prev_ank_mid_y");
        assert_eq!(after_500ms.channels[22], 0.0, "500ms gap must reset ch[22] hip KE EMA");
        let after_2500ms = st_30.step(&make_standing_jvf8_input(4_200_000_000, 220.0, 400.0));
        assert_eq!(after_2500ms.channels[0], 0.0, "2.5s gap must reset baseline sm_hip_y");

        // Drift (2): < 2-frame dropout hold feeds stateful One-Euro without discontinuity, 3rd drop clears
        let mut st_drop = Jvf8ExtractorState::new();
        let _ = st_drop.step(&make_standing_jvf8_input(0, 300.0, 480.0));
        let mut drop_in = make_standing_jvf8_input(33_000_000, 300.0, 460.0);
        drop_in.landmarks_xyzc[LM_LEFT_ANKLE][3] = 0.05; // drop 1 -> held
        let d1 = st_drop.step(&drop_in);
        drop_in.timestamp_ns = 66_000_000;
        let d2 = st_drop.step(&drop_in); // drop 2 -> held
        drop_in.timestamp_ns = 99_000_000;
        let d3 = st_drop.step(&drop_in); // drop 3 -> None -> ch[2] = 0.0
        assert!(d1.channels[2].is_finite() && d2.channels[2].is_finite());
        assert_eq!(d3.channels[2], 0.0, "3rd consecutive low-conf frame must release hold to 0.0");

        // Drift (3) & (4): w4a01 NaN Z + has_world_3d=false + w4a02 per-landmark [0, 1] clip
        let mut st_nan = Jvf8ExtractorState::new();
        let mut nan_in = make_standing_jvf8_input(0, 300.0, 480.0);
        nan_in.landmarks_xyzc[LM_LEFT_WRIST][2] = f32::NAN;
        nan_in.landmarks_xyzc[LM_RIGHT_WRIST][2] = 0.4;
        nan_in.landmarks_xyzc[LM_LEFT_ANKLE][3] = f32::NAN;
        nan_in.landmarks_xyzc[LM_RIGHT_ANKLE][3] = 0.92;
        nan_in.landmarks_xyzc[LM_LEFT_WRIST][3] = 0.88;
        nan_in.landmarks_xyzc[LM_RIGHT_WRIST][3] = f32::INFINITY;
        let nan_out = st_nan.step(&nan_in);
        assert_eq!(nan_out.channels[12], 0.0, "NaN wrist Z must zero ch[12]");
        assert_eq!(nan_out.wrist_z_offset_norm, 0.0, "NaN wrist Z must zero wrist_z_offset_norm");
        assert!((nan_out.channels[15] - 0.45).abs() < 1e-4, "w4a02 ch[15] must equal 0.45");

        let mut no3d_in = make_standing_jvf8_input(33_000_000, 300.0, 480.0);
        no3d_in.has_world_3d = false;
        no3d_in.landmarks_xyzc[LM_LEFT_WRIST][2] = 0.8;
        no3d_in.landmarks_xyzc[LM_RIGHT_WRIST][2] = -0.8;
        let no3d_out = st_nan.step(&no3d_in);
        assert_eq!(no3d_out.channels[12], 0.0, "has_world_3d=false must zero ch[12]");
        assert_eq!(no3d_out.wrist_z_offset_norm, 0.0);

        // Drift (7): 5-point SG walking step detection (planted foot + asymmetric lift + low hip lift)
        let mut st_walk = Jvf8ExtractorState::new();
        for f in 0..6 {
            let mut w_in = make_standing_jvf8_input((f as i64) * 33_000_000, 300.0, 480.0);
            if f >= 1 {
                w_in.landmarks_xyzc[LM_LEFT_ANKLE][1] = 430.0; // lifted > 0.20 leg_scale
                w_in.landmarks_xyzc[LM_RIGHT_ANKLE][1] = 480.0; // planted
            }
            let w_out = st_walk.step(&w_in);
            if f == 5 {
                assert!(w_out.is_walking_step_flag, "asymmetric planted foot step must set walking flag");
            }
        }
    }


    #[test]
    fn test_checkpoint1_jvf8_a01_f05_f06_f10_f13_p2r28() {
        // [A-01] torso = 24 px -> sm_leg = 20.4 px must survive state serialization roundtrip without 140 px reset
        let mut small0 = make_standing_jvf8_input(0, 300.0, 318.0);
        small0.landmarks_xyzc[LM_LEFT_SHOULDER][1] = 276.0;
        small0.landmarks_xyzc[LM_RIGHT_SHOULDER][1] = 276.0;
        let mut st_mem = Jvf8ExtractorState::new();
        let _ = st_mem.step(&small0);
        assert!((st_mem.sm_leg - 20.4).abs() < 1e-5);

        let mut st_buf = [0u8; JVF8_STATE_BYTES];
        assert!(st_mem.to_le_bytes(&mut st_buf));
        let Some(mut st_ser) = Jvf8ExtractorState::from_le_bytes(&st_buf) else {
            panic!("A-01 state reload failed");
        };
        assert!(
            (st_ser.sm_leg - 20.4).abs() < 1e-5,
            "sm_leg=20.4 must not reset to 140.0 on reload, got {}",
            st_ser.sm_leg
        );
        let mut small1 = small0;
        small1.timestamp_ns = 33_333_333;
        small1.landmarks_xyzc[LM_LEFT_ANKLE][1] = 290.0;
        small1.landmarks_xyzc[LM_RIGHT_ANKLE][1] = 290.0;
        let out_mem = st_mem.step(&small1);
        let out_ser = st_ser.step(&small1);
        assert!(
            (out_mem.channels[2] - out_ser.channels[2]).abs() < 1e-6 && out_ser.channels[2] > 0.50,
            "A-01 ch[2] collapsed after state reload: mem={} ser={}",
            out_mem.channels[2],
            out_ser.channels[2]
        );

        // [F-05] (i64::MIN, 0) timestamp delta must reset baseline cleanly and preserve positive nominal dt
        let mut st_ts = Jvf8ExtractorState::new();
        let _ = st_ts.step(&make_standing_jvf8_input(i64::MIN, 300.0, 480.0));
        let out_wrap = st_ts.step(&make_standing_jvf8_input(0, 260.0, 440.0));
        assert!(out_wrap.last_dt_sec > 0.0 && (out_wrap.last_dt_sec - JVF8_NOMINAL_DT_SEC).abs() < 1e-6);
        assert_eq!(out_wrap.channels[0], 0.0, "F-05 wrapping delta must reset baseline");

        // [F-06] Extreme finite hip swings (-1e22 -> +1e22, dx_hip ~ 1.6e20 -> dx^2 = +Inf) must not poison ema_hip_vx2/vy2
        let mut st_ke = Jvf8ExtractorState::new();
        let mut ke0 = make_standing_jvf8_input(0, 300.0, 480.0);
        ke0.landmarks_xyzc[LM_LEFT_HIP][0] = -1.0e22;
        ke0.landmarks_xyzc[LM_RIGHT_HIP][0] = -1.0e22;
        let _ = st_ke.step(&ke0);
        let mut ke1 = make_standing_jvf8_input(33_333_333, 300.0, 480.0);
        ke1.landmarks_xyzc[LM_LEFT_HIP][0] = 1.0e22;
        ke1.landmarks_xyzc[LM_RIGHT_HIP][0] = 1.0e22;
        let out_ke1 = st_ke.step(&ke1);
        assert!(st_ke.ema_hip_vx2.is_finite() && st_ke.ema_hip_vy2.is_finite());
        assert_eq!(out_ke1.channels[22], 0.0);
        // Normal frame resets prev_hip_mid to normal coordinates, next vertical jump frame must recover ch[22] > 0.5
        let _ = st_ke.step(&make_standing_jvf8_input(66_666_666, 300.0, 480.0));
        let out_ke_recover = st_ke.step(&make_standing_jvf8_input(100_000_000, 260.0, 440.0));
        assert!(
            out_ke_recover.channels[22] > 0.5,
            "F-06 ch[22] remained poisoned at {}",
            out_ke_recover.channels[22]
        );

        // [F-10] OneEuroFilter extreme swing where TAU * cutoff * dt overflows f32 to +Inf
        let mut oef = OneEuroFilter::new(1.2, 0.05, 1.0);
        let _ = oef.filter(-1.0e37, 100.0);
        let x_inf_r = oef.filter(1.0e37, 100.0);
        assert!(x_inf_r.is_finite() && (x_inf_r - 1.0e37).abs() < 1.0e31);

        // [F-13] u32::MAX in derivative_frame_count byte slot clamps to i32::MAX
        st_buf[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        let Some(st_u32) = Jvf8ExtractorState::from_le_bytes(&st_buf) else {
            panic!("F-13 decode failed");
        };
        assert_eq!(st_u32.derivative_frame_count, i32::MAX as u32);

        // [P2R-28] Exact dt_ns = 15_000_000 (15 ms) must activate 5-point Savitzky-Golay velocity
        let mut st_sg = Jvf8ExtractorState::new();
        let hip_ys = [300.0f32, 300.0, 300.0, 300.0, 252.0];
        let mut last_out = dummy_jvf8_out_for_test(&mut st_sg, 0, hip_ys[0]);
        for i in 1..5 {
            last_out = dummy_jvf8_out_for_test(&mut st_sg, (i as i64) * 15_000_000, hip_ys[i]);
        }
        let dt_15ms = (15_000_000f64 * 1e-9) as f32;
        let expected_sg = Jvf8ExtractorState::sg_velocity_5(&st_sg.sg_hip_hist, dt_15ms);
        let finite_diff = (st_sg.sg_hip_hist[4] - st_sg.sg_hip_hist[3]) / dt_15ms;
        assert!(
            (expected_sg - finite_diff).abs() > 1.0,
            "SG and finite-diff must differ on step trajectory"
        );
        assert!(
            (last_out.hip_velocity_norm_per_sec - expected_sg).abs() < 1e-4,
            "P2R-28 exact 15_000_000 ns failed to activate SG: got={} exp_sg={} fd={}",
            last_out.hip_velocity_norm_per_sec,
            expected_sg,
            finite_diff
        );
    }

    fn make_standing_halpe26_input(
        ts_ns: i64,
        hip_y: f32,
        ank_y: f32,
        enable_ch12: bool,
    ) -> Halpe26StepInput {
        let mut kpts = [[0.0f32; 3]; HALPE26_NUM_KEYPOINTS];
        kpts[0] = [240.0, hip_y - 170.0, 0.96];
        kpts[HALPE26_LEFT_SHOULDER] = [200.0, hip_y - 120.0, 0.95];
        kpts[HALPE26_RIGHT_SHOULDER] = [280.0, hip_y - 120.0, 0.95];
        kpts[HALPE26_LEFT_ELBOW] = [175.0, hip_y - 68.0, 0.92];
        kpts[HALPE26_RIGHT_ELBOW] = [305.0, hip_y - 68.0, 0.92];
        kpts[HALPE26_LEFT_WRIST] = [160.0, hip_y - 10.0, 0.90];
        kpts[HALPE26_RIGHT_WRIST] = [320.0, hip_y - 10.0, 0.90];
        kpts[HALPE26_LEFT_HIP] = [210.0, hip_y, 0.95];
        kpts[HALPE26_RIGHT_HIP] = [270.0, hip_y, 0.95];
        kpts[HALPE26_LEFT_KNEE] = [208.0, hip_y + 90.0, 0.94];
        kpts[HALPE26_RIGHT_KNEE] = [272.0, hip_y + 90.0, 0.94];
        kpts[HALPE26_LEFT_ANKLE] = [206.0, ank_y, 0.93];
        kpts[HALPE26_RIGHT_ANKLE] = [274.0, ank_y, 0.93];
        kpts[17] = [240.0, hip_y - 190.0, 0.95];
        kpts[HALPE26_NECK] = [240.0, hip_y - 120.0, 0.96];
        kpts[HALPE26_HIP_CENTER] = [240.0, hip_y, 0.96];
        kpts[HALPE26_LEFT_BIG_TOE] = [214.0, ank_y + 22.0, 0.90];
        kpts[HALPE26_RIGHT_BIG_TOE] = [266.0, ank_y + 22.0, 0.90];
        kpts[HALPE26_LEFT_SMALL_TOE] = [208.0, ank_y + 18.0, 0.90];
        kpts[HALPE26_RIGHT_SMALL_TOE] = [272.0, ank_y + 18.0, 0.90];
        kpts[HALPE26_LEFT_HEEL] = [204.0, ank_y + 8.0, 0.91];
        kpts[HALPE26_RIGHT_HEEL] = [276.0, ank_y + 8.0, 0.91];
        Halpe26StepInput {
            timestamp_ns: ts_ns,
            image_width: 480,
            image_height: 640,
            enable_ch12_wrist_orbit: enable_ch12,
            audio_hpss_whip_flux: 0.0,
            audio_local_mad_z: 0.0,
            optical_knee_ankle_energy: 0.0,
            present_mask: (1u32 << HALPE26_NUM_KEYPOINTS) - 1,
            keypoints_xyc: kpts,
        }
    }

    #[test]
    fn test_halpe26_foot_pitch_and_graceful_fallback() {
        let mut st = Halpe26ExtractorState::new();
        // scale = 120px; BigToe=502, SmallToe=498 -> avg=500; Heel=488 -> (500-488)/120 = 0.10
        let inp = make_standing_halpe26_input(0, 300.0, 480.0, false);
        let out = st.step(&inp);
        assert!((out.channels[8] - 0.10).abs() < 1e-4, "left FootPitch expected 0.10, got {}", out.channels[8]);
        assert!((out.channels[9] - 0.10).abs() < 1e-4, "right FootPitch expected 0.10, got {}", out.channels[9]);

        // Graceful fallback: drop SmallToe -> falls back to BigToe only (502-488)/120 = 0.11667
        let mut st_single = Halpe26ExtractorState::new();
        let mut inp_single = make_standing_halpe26_input(0, 300.0, 480.0, false);
        inp_single.keypoints_xyc[HALPE26_LEFT_SMALL_TOE][2] = 0.10;
        inp_single.keypoints_xyc[HALPE26_RIGHT_HEEL][2] = 0.10; // Heel missing -> 0.0
        let out_single = st_single.step(&inp_single);
        assert!((out_single.channels[8] - (14.0 / 120.0)).abs() < 1e-4);
        assert_eq!(out_single.channels[9], 0.0);
    }

    #[test]
    fn test_halpe26_ch12_wrist_orbit_ab_flag() {
        let mut st_off = Halpe26ExtractorState::new();
        let mut st_on = Halpe26ExtractorState::new();

        for i in 0..5 {
            let ts = (i as i64) * 33_333_333;
            let angle = (i as f32) * 0.4; // 0.4 rad/frame
            let mut inp_off = make_standing_halpe26_input(ts, 300.0, 480.0, false);
            let mut inp_on = make_standing_halpe26_input(ts, 300.0, 480.0, true);
            let wx_l = 175.0 + 50.0 * angle.cos();
            let wy_l = 232.0 + 50.0 * angle.sin();
            let wx_r = 305.0 + 50.0 * angle.cos();
            let wy_r = 232.0 + 50.0 * angle.sin();
            inp_off.keypoints_xyc[HALPE26_LEFT_WRIST] = [wx_l, wy_l, 0.92];
            inp_off.keypoints_xyc[HALPE26_RIGHT_WRIST] = [wx_r, wy_r, 0.92];
            inp_on.keypoints_xyc[HALPE26_LEFT_WRIST] = [wx_l, wy_l, 0.92];
            inp_on.keypoints_xyc[HALPE26_RIGHT_WRIST] = [wx_r, wy_r, 0.92];

            let out_off = st_off.step(&inp_off);
            let out_on = st_on.step(&inp_on);
            assert_eq!(out_off.channels[12], 0.0, "enable_ch12=false must force ch[12] = 0.0");
            if i >= 1 {
                assert!(
                    (out_on.channels[12] - 0.4).abs() < 1e-2,
                    "enable_ch12=true expected ~0.4 rad/frame, got {}",
                    out_on.channels[12]
                );
            }
        }
    }

    #[test]
    fn test_halpe26_neck_hip_center_fallback_shspan_floor_and_raw_ch15() {
        // Side-angle occlusion: both shoulders & hips occluded -> NECK (18) + HIP_CENTER (19) preserve exact 120px torso
        let mut st = Halpe26ExtractorState::new();
        let mut inp = make_standing_halpe26_input(0, 300.0, 480.0, false);
        inp.keypoints_xyc[HALPE26_LEFT_SHOULDER][2] = 0.05;
        inp.keypoints_xyc[HALPE26_RIGHT_SHOULDER][2] = 0.05;
        inp.keypoints_xyc[HALPE26_LEFT_HIP][2] = 0.05;
        inp.keypoints_xyc[HALPE26_RIGHT_HIP][2] = 0.05;
        inp.keypoints_xyc[HALPE26_LEFT_ANKLE][2] = 0.80;
        inp.keypoints_xyc[HALPE26_RIGHT_ANKLE][2] = 0.60;
        inp.keypoints_xyc[HALPE26_LEFT_WRIST][2] = 0.40;
        inp.keypoints_xyc[HALPE26_RIGHT_WRIST][2] = 0.20;
        inp.audio_hpss_whip_flux = 1.75;
        inp.audio_local_mad_z = 2.50;

        let out = st.step(&inp);
        assert!((out.torso_scale_px - 120.0).abs() < 1e-4, "NECK/HIP_CENTER fallback scale must be 120px");
        // Raw SimCC ch15 = (0.8 + 0.6 + 0.4 + 0.2) / 4 = 0.50 (no sqrt calibration hack)
        assert!((out.channels[15] - 0.50).abs() < 1e-5, "raw SimCC ch15 must be 0.50, got {}", out.channels[15]);
        assert!((out.channels[16] - 1.75).abs() < 1e-5);
        assert!((out.channels[17] - 2.50).abs() < 1e-5);

        // Side-angle collapsed shSpan (5px) must floor to 0.4 * scale = 48px
        let mut st_side = Halpe26ExtractorState::new();
        let mut inp_side = make_standing_halpe26_input(0, 300.0, 480.0, false);
        inp_side.keypoints_xyc[HALPE26_LEFT_SHOULDER][0] = 240.0;
        inp_side.keypoints_xyc[HALPE26_RIGHT_SHOULDER][0] = 245.0; // 5px < 0.4*120 = 48px
        inp_side.keypoints_xyc[HALPE26_LEFT_WRIST][0] = 200.0;
        inp_side.keypoints_xyc[HALPE26_RIGHT_WRIST][0] = 296.0; // 96px -> 96 / 48 = 2.0
        let out_side = st_side.step(&inp_side);
        assert!((out_side.channels[10] - 2.0).abs() < 1e-4, "ch10 must use 0.4*scale floor (expected 2.0), got {}", out_side.channels[10]);
        assert!((out_side.channels[11] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn test_halpe26_state_roundtrip_ch22_and_nan_safety() {
        assert!(Halpe26ExtractorState::from_le_bytes(&[0u8; HALPE26_STATE_BYTES - 1]).is_none());
        assert!(decode_halpe26_input_le(&[0u8; HALPE26_IN_BYTES - 1]).is_none());
        let mut short_out = [0u8; HALPE26_OUT_BYTES - 1];
        let dummy = Halpe26ExtractorState::new().step(&make_standing_halpe26_input(0, 300.0, 480.0, true));
        assert!(!encode_halpe26_output_le(&dummy, &mut short_out));

        // Vertical jump sequence via LE state serialization matches in-memory state bit-for-bit
        let mut st_mem = Halpe26ExtractorState::new();
        let mut st_buf = [0u8; HALPE26_STATE_BYTES];
        let mut out_buf = [0u8; HALPE26_OUT_BYTES];
        let mut last_ch22 = 0.0f32;
        for f in 0..8 {
            let hip_y = 300.0 - (f as f32) * 8.0;
            let inp = make_standing_halpe26_input((f as i64) * 33_333_333, hip_y, hip_y + 180.0, true);
            let out_mem = st_mem.step(&inp);

            let Some(mut st_ser) = Halpe26ExtractorState::from_le_bytes(&st_buf) else {
                panic!("Halpe26 state decode failed");
            };
            let out_ser = st_ser.step(&inp);
            assert!(st_ser.to_le_bytes(&mut st_buf));
            assert!(encode_halpe26_output_le(&out_ser, &mut out_buf));

            for c in 0..HALPE26_FEAT_NUM_CHANNELS {
                assert!(out_ser.channels[c].is_finite());
                assert!((out_mem.channels[c] - out_ser.channels[c]).abs() < 1e-6);
            }
            last_ch22 = out_ser.channels[22];
        }
        assert!(last_ch22 > 0.85, "pure vertical hip motion must yield high ch22 KE ratio, got {}", last_ch22);

        // NaN / Inf inputs never poison output
        let mut nan_in = make_standing_halpe26_input(300_000_000, f32::NAN, f32::INFINITY, true);
        nan_in.audio_hpss_whip_flux = f32::NAN;
        nan_in.audio_local_mad_z = f32::NEG_INFINITY;
        nan_in.optical_knee_ankle_energy = f32::INFINITY;
        let nan_out = st_mem.step(&nan_in);
        for &v in &nan_out.channels {
            assert!(v.is_finite(), "NaN/Inf leaked into Halpe26 output channel");
        }
    }

}



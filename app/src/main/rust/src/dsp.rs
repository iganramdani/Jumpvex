use std::f32::consts::{PI, TAU};


/// Anti-denormal float guard to prevent ARM Cortex subnormal micro-stalls.
#[inline]
pub(crate) fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-12 {
        0.0
    } else {
        x
    }
}

/// 3-point parabolic peak interpolation for sub-frame millisecond precision ([CAM-05]).
#[inline]
pub fn parabolic_peak_offset(y_prev: f32, y_curr: f32, y_next: f32) -> f32 {
    if !y_prev.is_finite() || !y_curr.is_finite() || !y_next.is_finite() {
        return 0.0;
    }
    let denom = y_prev - 2.0 * y_curr + y_next;
    if !denom.is_finite() || denom.abs() < 1e-6 {
        return 0.0;
    }
    let delta = 0.5 * (y_prev - y_next) / denom;
    if !delta.is_finite() {
        return 0.0;
    }
    delta.clamp(-0.5, 0.5)
}

#[inline]
pub fn interpolate_peak_ms(
    y_prev: f32,
    y_curr: f32,
    y_next: f32,
    frame_timestamp_ms: f64,
    frame_step_ms: f64,
) -> f64 {
    if !frame_timestamp_ms.is_finite() || !frame_step_ms.is_finite() {
        return if frame_timestamp_ms.is_finite() {
            frame_timestamp_ms
        } else {
            0.0
        };
    }
    let offset = parabolic_peak_offset(y_prev, y_curr, y_next) as f64;
    frame_timestamp_ms + (offset * frame_step_ms)
}

/// Zero-allocation adaptive One-Euro Filter for 30/60 FPS landmark jitter suppression ([SIG-01]).
#[derive(Clone, Copy, Debug)]
pub struct OneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    pub(crate) x_prev: f32,
    pub(crate) dx_prev: f32,
    pub(crate) initialized: bool,
}

impl OneEuroFilter {
    pub const fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        let safe_min_cutoff = if min_cutoff.is_finite() && min_cutoff > 1e-6 {
            min_cutoff
        } else {
            1.0
        };
        let safe_beta = if beta.is_finite() && beta >= 0.0 {
            beta
        } else {
            0.0
        };
        let safe_d_cutoff = if d_cutoff.is_finite() && d_cutoff > 1e-6 {
            d_cutoff
        } else {
            1.0
        };
        Self {
            min_cutoff: safe_min_cutoff,
            beta: safe_beta,
            d_cutoff: safe_d_cutoff,
            x_prev: 0.0,
            dx_prev: 0.0,
            initialized: false,
        }
    }

    #[inline]
    fn smoothing_factor(dt: f32, cutoff: f32) -> f32 {
        if !dt.is_finite() || !cutoff.is_finite() || dt <= 0.0 || cutoff <= 0.0 {
            return 0.0;
        }
        let r = TAU * cutoff * dt;
        if r == f32::INFINITY {
            return 1.0;
        }
        if !r.is_finite() || r <= 0.0 {
            return 0.0;
        }
        (r / (r + 1.0)).clamp(0.0, 1.0)
    }

    pub fn reset(&mut self) {
        self.x_prev = 0.0;
        self.dx_prev = 0.0;
        self.initialized = false;
    }

    pub fn filter(&mut self, x: f32, dt_sec: f32) -> f32 {
        if !x.is_finite() {
            return if self.initialized { self.x_prev } else { 0.0 };
        }
        if !self.initialized || !dt_sec.is_finite() || dt_sec <= 1e-6 {
            self.x_prev = flush_denormal(x);
            self.dx_prev = 0.0;
            self.initialized = true;
            return self.x_prev;
        }
        let a_d = Self::smoothing_factor(dt_sec, self.d_cutoff);
        let dx = (x as f64 - self.x_prev as f64) / dt_sec as f64;
        let dx = dx.clamp(-(f32::MAX as f64), f32::MAX as f64) as f32;
        let dx_hat = flush_denormal(a_d * dx + (1.0 - a_d) * self.dx_prev);

        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = Self::smoothing_factor(dt_sec, cutoff);
        let x_hat = flush_denormal((a as f64 * x as f64
            + (1.0 - a) as f64 * self.x_prev as f64) as f32);

        self.x_prev = x_hat;
        self.dx_prev = dx_hat;
        x_hat
    }
}

/// Physics-informed 2-state [phase_rad, angular_vel_rad_s] Kalman solver for 3D rope trajectory.
#[derive(Clone, Copy, Debug)]
pub struct RopePhaseKalmanSolver {
    pub theta: f32,
    pub omega: f32,
    p00: f32,
    p01: f32,
    p10: f32,
    p11: f32,
}

impl RopePhaseKalmanSolver {
    pub fn new(initial_rpm: f32) -> Self {
        let rpm = if initial_rpm.is_finite() && initial_rpm > 0.0 {
            initial_rpm
        } else {
            120.0
        };
        let omega_raw = TAU * (rpm / 60.0);
        let omega = if omega_raw.is_finite() {
            omega_raw.clamp(TAU * 0.5, TAU * 12.0)
        } else {
            TAU * 12.0
        };
        Self {
            theta: 0.0,
            omega,
            p00: 0.25,
            p01: 0.0,
            p10: 0.0,
            p11: 1.0,
        }
    }

    #[inline]
    fn wrap_pi(angle: f32) -> f32 {
        if !angle.is_finite() {
            return 0.0;
        }
        let mut a = (angle + PI) % TAU;
        if a < 0.0 {
            a += TAU;
        }
        a - PI
    }

    pub fn predict(&mut self, dt_sec: f32) {
        if !dt_sec.is_finite() || dt_sec <= 0.0 {
            return;
        }
        // Clamp extreme finite dt_sec so omega*dt_sec and dt_sec^2 cannot overflow to Inf/NaN.
        let dt = dt_sec.min(60.0);
        let theta_raw = self.theta + self.omega * dt;
        self.theta = if theta_raw.is_finite() {
            theta_raw.rem_euclid(TAU)
        } else {
            0.0
        };

        let q_theta = 0.02 * dt;
        let q_omega = 0.50 * dt;

        let p00_new = self.p00 + dt * (self.p10 + self.p01) + dt * dt * self.p11 + q_theta;
        let p01_new = self.p01 + dt * self.p11;
        let p10_new = self.p10 + dt * self.p11;
        let p11_new = self.p11 + q_omega;

        self.p00 = if p00_new.is_finite() { p00_new.clamp(1e-6, 1e6) } else { 0.25 };
        self.p01 = if p01_new.is_finite() { p01_new.clamp(-1e6, 1e6) } else { 0.0 };
        self.p10 = if p10_new.is_finite() { p10_new.clamp(-1e6, 1e6) } else { 0.0 };
        self.p11 = if p11_new.is_finite() { p11_new.clamp(1e-6, 1e6) } else { 1.0 };
    }

    /// Correct phase with an observed bottom-dead-center (theta = 0.0) optical/audio hit.
    pub fn update_bottom_hit(&mut self, measurement_noise_var: f32) {
        let r_var = if measurement_noise_var.is_finite() && measurement_noise_var >= 0.0 {
            measurement_noise_var.min(1e6)
        } else {
            0.05
        };
        let innovation = Self::wrap_pi(0.0 - self.theta);
        let s_raw = self.p00 + r_var;
        let s = if s_raw.is_finite() { s_raw.max(1e-5) } else { 1.0 };
        let k0 = if (self.p00 / s).is_finite() { (self.p00 / s).clamp(0.0, 1.0) } else { 0.0 };
        let k1 = if (self.p10 / s).is_finite() { (self.p10 / s).clamp(-1e3, 1e3) } else { 0.0 };

        let theta_next = self.theta + k0 * innovation;
        self.theta = if theta_next.is_finite() { theta_next.rem_euclid(TAU) } else { 0.0 };
        let omega_next = self.omega + k1 * innovation;
        self.omega = if omega_next.is_finite() {
            omega_next.clamp(TAU * 0.5, TAU * 12.0)
        } else {
            TAU * 2.0
        };

        let p00_old = self.p00;
        let p01_old = self.p01;
        let p00_upd = p00_old - k0 * p00_old;
        let p01_upd = p01_old - k0 * p01_old;
        let p10_upd = self.p10 - k1 * p00_old;
        let p11_upd = self.p11 - k1 * p01_old;
        self.p00 = if p00_upd.is_finite() { p00_upd.clamp(1e-6, 1e6) } else { 0.25 };
        self.p01 = if p01_upd.is_finite() { p01_upd.clamp(-1e6, 1e6) } else { 0.0 };
        self.p10 = if p10_upd.is_finite() { p10_upd.clamp(-1e6, 1e6) } else { 0.0 };
        self.p11 = if p11_upd.is_finite() { p11_upd.clamp(1e-6, 1e6) } else { 1.0 };
    }

    #[inline]
    pub fn current_rpm(&self) -> f32 {
        (self.omega / TAU) * 60.0
    }

    pub fn from_state(
        theta: f32,
        omega: f32,
        p00: f32,
        p01: f32,
        p10: f32,
        p11: f32,
    ) -> Self {
        Self {
            theta: if theta.is_finite() { theta.rem_euclid(TAU) } else { 0.0 },
            omega: if omega.is_finite() { omega.clamp(TAU * 0.5, TAU * 12.0) } else { TAU * 2.0 },
            p00: if p00.is_finite() && p00 >= 1e-6 { p00.clamp(1e-6, 1e6) } else { 0.25 },
            p01: if p01.is_finite() { p01.clamp(-1e6, 1e6) } else { 0.0 },
            p10: if p10.is_finite() { p10.clamp(-1e6, 1e6) } else { 0.0 },
            p11: if p11.is_finite() && p11 >= 1e-6 { p11.clamp(1e-6, 1e6) } else { 1.0 },
        }
    }

    #[inline]
    pub fn covariance(&self) -> (f32, f32, f32, f32) {
        (self.p00, self.p01, self.p10, self.p11)
    }
}


pub const KALMAN_STATE_FLOATS: usize = 8;


const CATMULL_CENTRIPETAL_DIST_EPS: f32 = 1e-4;
const ONE_EURO_DENORMAL_FLOOR: f32 = 1e-12;

/// Batch 6-channel Centripetal/Uniform Catmull-Rom interpolation (`alpha = 0.5`).
/// Input layout per landmark (24 floats): `[p0(6), p1(6), p2(6), p3(6)]` where
/// each 6-tuple is `[x, y, z, normX, normY, torsoZ]`.
/// Output layout per landmark (6 floats): `[x, y, z, normX, normY, torsoZ]`.
pub fn eval_catmull_rom_6ch_batch(
    in_packed: &[f32],
    count: usize,
    u: f32,
    out_packed: &mut [f32],
) -> bool {
    if count == 0 || !u.is_finite() {
        return false;
    }
    let req_in = match count.checked_mul(24) {
        Some(v) => v,
        None => return false,
    };
    let req_out = match count.checked_mul(6) {
        Some(v) => v,
        None => return false,
    };
    if in_packed.len() < req_in || out_packed.len() < req_out {
        return false;
    }
    let u_clamped = u.clamp(0.0, 1.0);
    let u2 = u_clamped * u_clamped;
    let u3 = u2 * u_clamped;

    for i in 0..count {
        let base = i * 24;
        let out_base = i * 6;
        let p0 = &in_packed[base..base + 6];
        let p1 = &in_packed[base + 6..base + 12];
        let p2 = &in_packed[base + 12..base + 18];
        let p3 = &in_packed[base + 18..base + 24];

        let all_finite = p0.iter().all(|v| v.is_finite())
            && p1.iter().all(|v| v.is_finite())
            && p2.iter().all(|v| v.is_finite())
            && p3.iter().all(|v| v.is_finite());
        if !all_finite {
            for c in 0..6 {
                let v1 = if p1[c].is_finite() { p1[c] } else { 0.0 };
                let v2 = if p2[c].is_finite() { p2[c] } else { v1 };
                out_packed[out_base + c] = v1 + (v2 - v1) * u_clamped;
            }
            continue;
        }

        let d01 = f64::from(p1[0] - p0[0]).hypot(f64::from(p1[1] - p0[1])) as f32;
        let d12 = f64::from(p2[0] - p1[0]).hypot(f64::from(p2[1] - p1[1])) as f32;
        let d23 = f64::from(p3[0] - p2[0]).hypot(f64::from(p3[1] - p2[1])) as f32;

        if !d01.is_finite()
            || !d12.is_finite()
            || !d23.is_finite()
            || d01 < CATMULL_CENTRIPETAL_DIST_EPS
            || d12 < CATMULL_CENTRIPETAL_DIST_EPS
            || d23 < CATMULL_CENTRIPETAL_DIST_EPS
        {
            for c in 0..6 {
                let v0 = p0[c];
                let v1 = p1[c];
                let v2 = p2[c];
                let v3 = p3[c];
                out_packed[out_base + c] = 0.5
                    * ((2.0 * v1)
                        + (-v0 + v2) * u_clamped
                        + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * u2
                        + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * u3);
            }
        } else {
            let k0 = 0.0f32;
            let k1 = k0 + d01.sqrt();
            let k2 = k1 + d12.sqrt();
            let k3 = k2 + d23.sqrt();
            let k = k1 + u_clamped * (k2 - k1);

            let d10 = (k1 - k0).max(1e-5);
            let d21 = (k2 - k1).max(1e-5);
            let d32 = (k3 - k2).max(1e-5);
            let d20 = (k2 - k0).max(1e-5);
            let d31 = (k3 - k1).max(1e-5);

            for c in 0..6 {
                let v0 = p0[c];
                let v1 = p1[c];
                let v2 = p2[c];
                let v3 = p3[c];
                let a1 = ((k1 - k) * v0 + (k - k0) * v1) / d10;
                let a2 = ((k2 - k) * v1 + (k - k1) * v2) / d21;
                let a3 = ((k3 - k) * v2 + (k - k2) * v3) / d32;
                let b1 = ((k2 - k) * a1 + (k - k0) * a2) / d20;
                let b2 = ((k3 - k) * a2 + (k - k1) * a3) / d31;
                out_packed[out_base + c] = ((k2 - k) * b1 + (k - k1) * b2) / d21;
            }
        }
    }
    true
}

#[inline]
fn pose_flush_denormal(v: f32) -> f32 {
    if !v.is_finite() || v.abs() < ONE_EURO_DENORMAL_FLOOR {
        0.0
    } else {
        v
    }
}

#[inline]
fn pose_one_euro_alpha(dt_sec: f32, cutoff_hz: f32) -> f32 {
    if !dt_sec.is_finite() || !cutoff_hz.is_finite() {
        return 1.0;
    }
    let safe_cutoff = cutoff_hz.max(0.05);
    let tau = (1.0 / (2.0 * std::f64::consts::PI * f64::from(safe_cutoff))) as f32;
    let denom = tau + dt_sec;
    if denom.is_finite() && denom > 1e-6 {
        (dt_sec / denom).clamp(0.02, 1.0)
    } else {
        1.0
    }
}

/// Zero-GC One-Euro 60 FPS render-space pose smoother step matching `PoseRenderSmoother.kt`.
#[allow(clippy::too_many_arguments)]
pub fn one_euro_pose_step(
    raw_x: &[f32],
    raw_y: &[f32],
    raw_z: &[f32],
    raw_valid: &[u8],
    prev_valid: &[u8],
    count: usize,
    dt_sec: f32,
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    hard_reset: bool,
    norm_x: &mut [f32],
    norm_y: &mut [f32],
    norm_z: &mut [f32],
    dx_ema: &mut [f32],
    dy_ema: &mut [f32],
    out_valid: &mut [u8],
) -> bool {
    if count == 0
        || raw_x.len() < count
        || raw_y.len() < count
        || raw_z.len() < count
        || raw_valid.len() < count
        || prev_valid.len() < count
        || norm_x.len() < count
        || norm_y.len() < count
        || norm_z.len() < count
        || dx_ema.len() < count
        || dy_ema.len() < count
        || out_valid.len() < count
    {
        return false;
    }

    let safe_dt = if dt_sec.is_finite() && dt_sec > 0.0 {
        dt_sec.clamp(0.008, 0.25)
    } else {
        1.0 / 30.0
    };
    let safe_min_cutoff = if min_cutoff.is_finite() {
        min_cutoff.max(0.05)
    } else {
        1.8
    };
    let safe_beta = if beta.is_finite() {
        beta.max(0.0)
    } else {
        14.0
    };
    let safe_d_cutoff = if d_cutoff.is_finite() {
        d_cutoff.max(0.05)
    } else {
        1.0
    };
    let d_alpha = pose_one_euro_alpha(safe_dt, safe_d_cutoff);

    for idx in 0..count {
        if raw_valid[idx] == 0 {
            continue;
        }
        let nx = raw_x[idx];
        let ny = raw_y[idx];
        let nz = raw_z[idx];
        if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
            continue;
        }
        if hard_reset
            || prev_valid[idx] == 0
            || !norm_x[idx].is_finite()
            || !norm_y[idx].is_finite()
            || !norm_z[idx].is_finite()
            || !dx_ema[idx].is_finite()
            || !dy_ema[idx].is_finite()
        {
            norm_x[idx] = nx;
            norm_y[idx] = ny;
            norm_z[idx] = nz;
            dx_ema[idx] = 0.0;
            dy_ema[idx] = 0.0;
        } else {
            let raw_vx = (nx - norm_x[idx]) / safe_dt;
            let raw_vy = (ny - norm_y[idx]) / safe_dt;
            let edx = pose_flush_denormal(dx_ema[idx] + d_alpha * (raw_vx - dx_ema[idx]));
            let edy = pose_flush_denormal(dy_ema[idx] + d_alpha * (raw_vy - dy_ema[idx]));
            dx_ema[idx] = edx;
            dy_ema[idx] = edy;
            let cutoff_x = safe_min_cutoff + safe_beta * edx.abs();
            let cutoff_y = safe_min_cutoff + safe_beta * edy.abs();
            let a_x = pose_one_euro_alpha(safe_dt, cutoff_x);
            let a_y = pose_one_euro_alpha(safe_dt, cutoff_y);
            norm_x[idx] = pose_flush_denormal(norm_x[idx] + a_x * (nx - norm_x[idx]));
            norm_y[idx] = pose_flush_denormal(norm_y[idx] + a_y * (ny - norm_y[idx]));
            norm_z[idx] = pose_flush_denormal(norm_z[idx] + 0.35 * (nz - norm_z[idx]));
        }
        out_valid[idx] = 1;
    }
    true
}

/// Confidence-weighted 1D 2-state [pos, vel] Rauch-Tung-Striebel (RTS) forward-backward
/// zero-phase Kalman smoother matching `ProBiomechanicalPoseLock.runRts1D`.
#[allow(clippy::too_many_arguments)]
pub fn rts_zero_phase_kalman_1d(
    meas: &[f32],
    conf: &[f32],
    has_meas: &[u8],
    dt_arr: &[f32],
    start_idx: usize,
    end_idx: usize,
    r_base: f32,
    q_accel: f32,
    out_pos: &mut [f32],
) -> bool {
    if start_idx > end_idx {
        return false;
    }
    let Some(need) = end_idx.checked_add(1) else {
        return false;
    };
    if meas.len() < need
        || conf.len() < need
        || has_meas.len() < need
        || dt_arr.len() < need
        || out_pos.len() < need
    {
        return false;
    }
    let safe_r_base = if r_base.is_finite() && r_base > 1e-6 {
        r_base.min(1e6)
    } else {
        0.35
    };
    let safe_q = if q_accel.is_finite() && q_accel > 1e-3 {
        q_accel.min(1e9)
    } else {
        18000.0
    };

    let Some(len) = (end_idx - start_idx).checked_add(1) else {
        return false;
    };
    let mut xf0 = vec![0.0f32; len];
    let mut xf1 = vec![0.0f32; len];
    let mut pf00 = vec![0.0f32; len];
    let mut pf01 = vec![0.0f32; len];
    let mut pf11 = vec![0.0f32; len];

    let mut xp0 = vec![0.0f32; len];
    let mut xp1 = vec![0.0f32; len];
    let mut pp00 = vec![0.0f32; len];
    let mut pp01 = vec![0.0f32; len];
    let mut pp11 = vec![0.0f32; len];

    xf0[0] = if meas[start_idx].is_finite() { meas[start_idx] } else { 0.0 };
    xf1[0] = 0.0;
    pf00[0] = safe_r_base;
    pf01[0] = 0.0;
    pf11[0] = 500.0;

    xp0[0] = xf0[0];
    xp1[0] = 0.0;
    pp00[0] = pf00[0];
    pp01[0] = 0.0;
    pp11[0] = pf11[0];

    for j in 1..len {
        let k = start_idx + j;
        let raw_dt = dt_arr[k];
        let dt = if raw_dt.is_finite() && raw_dt > 0.0 {
            raw_dt.min(10.0)
        } else {
            1.0 / 30.0
        };
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;

        let prev_x0 = xf0[j - 1];
        let prev_x1 = xf1[j - 1];
        let px0 = prev_x0 + dt * prev_x1;
        let px1 = prev_x1;

        let prev_p00 = pf00[j - 1];
        let prev_p01 = pf01[j - 1];
        let prev_p11 = pf11[j - 1];

        let q00 = safe_q * (dt3 / 3.0);
        let q01 = safe_q * (dt2 * 0.5);
        let q11 = safe_q * dt;

        let pred00 = (prev_p00 + 2.0 * dt * prev_p01 + dt2 * prev_p11 + q00).max(1e-6);
        let pred01 = prev_p01 + dt * prev_p11 + q01;
        let pred11 = (prev_p11 + q11).max(1e-6);

        xp0[j] = px0;
        xp1[j] = px1;
        pp00[j] = pred00;
        pp01[j] = pred01;
        pp11[j] = pred11;

        if has_meas[k] != 0 && meas[k].is_finite() {
            let raw_c = conf[k];
            let c = if raw_c.is_finite() {
                raw_c.clamp(0.05, 1.0)
            } else {
                0.05
            };
            let r = (safe_r_base / (c * c)).max(1e-5);
            let innov = meas[k] - px0;
            let s = (pred00 + r).max(1e-6);
            let k0 = pred00 / s;
            let k1 = pred01 / s;

            xf0[j] = px0 + k0 * innov;
            xf1[j] = px1 + k1 * innov;
            pf00[j] = ((1.0 - k0) * pred00).max(1e-6);
            pf01[j] = (1.0 - k0) * pred01;
            pf11[j] = (pred11 - k1 * pred01).max(1e-6);
        } else {
            xf0[j] = px0;
            xf1[j] = px1;
            pf00[j] = pred00;
            pf01[j] = pred01;
            pf11[j] = pred11;
        }
    }

    let mut xs0_next = xf0[len - 1];
    let mut xs1_next = xf1[len - 1];
    out_pos[end_idx] = xs0_next;

    for j in (0..(len - 1)).rev() {
        let k = start_idx + j;
        let raw_dt = dt_arr[k + 1];
        let dt = if raw_dt.is_finite() && raw_dt > 0.0 {
            raw_dt.min(10.0)
        } else {
            1.0 / 30.0
        };
        let a00 = pf00[j] + dt * pf01[j];
        let a01 = pf01[j];
        let a10 = pf01[j] + dt * pf11[j];
        let a11 = pf11[j];

        let b00 = pp00[j + 1];
        let b01 = pp01[j + 1];
        let b11 = pp11[j + 1];
        let det = b00 * b11 - b01 * b01;

        if det.is_finite() && det > 1e-8 {
            let inv_det = 1.0 / det;
            let inv00 = b11 * inv_det;
            let inv01 = -b01 * inv_det;
            let inv11 = b00 * inv_det;

            let c00 = a00 * inv00 + a01 * inv01;
            let c01 = a00 * inv01 + a01 * inv11;
            let c10 = a10 * inv00 + a11 * inv01;
            let c11 = a10 * inv01 + a11 * inv11;

            let dx0 = xs0_next - xp0[j + 1];
            let dx1 = xs1_next - xp1[j + 1];
            let s0 = xf0[j] + c00 * dx0 + c01 * dx1;
            let s1 = xf1[j] + c10 * dx0 + c11 * dx1;
            if s0.is_finite() && s1.is_finite() {
                xs0_next = s0;
                xs1_next = s1;
            } else {
                xs0_next = xf0[j];
                xs1_next = xf1[j];
            }
        } else {
            xs0_next = xf0[j];
            xs1_next = xf1[j];
        }
        out_pos[k] = xs0_next;
    }
    true
}

/// Linearly interpolated percentile over finite values in `values[..count]`.
/// Matches `ProBiomechanicalPoseLock.enforceGroundPlaneFloorLock`.
pub fn compute_percentile_f32(values: &[f32], count: usize, percentile: f32) -> f32 {
    if count == 0 || values.len() < count {
        return f32::NAN;
    }
    let mut sorted: Vec<f32> = values[..count]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if sorted.is_empty() {
        return f32::NAN;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let p = if percentile.is_finite() {
        percentile.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let pos = p * (n - 1) as f32;
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    if lo == hi {
        return sorted[lo];
    }
    let frac = (pos - lo as f32) as f64;
    ((sorted[lo] as f64) * (1.0 - frac) + (sorted[hi] as f64) * frac) as f32
}

/// Normalized autocorrelation Signal Quality Index (`sqi` in `[0.0, 1.0]`) over `[min_lag..=max_lag]`.
/// Matches `OpticalHeartRateScanner.computeAutocorrelationSqi` using f64 prefix sums.
pub fn compute_autocorrelation_sqi(
    samples: &[f32],
    n: usize,
    min_lag: usize,
    max_lag: usize,
) -> f32 {
    if n < 2 || samples.len() < n || min_lag == 0 || max_lag < min_lag || max_lag >= n {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut clean = vec![0.0f32; n];
    for i in 0..n {
        let v = samples[i];
        let c = if v.is_finite() { v } else { 0.0 };
        clean[i] = c;
        sum += c as f64;
    }
    let mean = (sum / n as f64) as f32;

    let mut sq_prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        let centered = clean[i] - mean;
        clean[i] = centered;
        let cd = centered as f64;
        sq_prefix[i + 1] = sq_prefix[i] + cd * cd;
    }
    if sq_prefix[n] < 1e-10 {
        return 0.0;
    }

    let mut max_corr = 0.0f64;
    for lag in min_lag..=max_lag {
        let len = n - lag;
        let energy_a = sq_prefix[len];
        let energy_b = sq_prefix[n] - sq_prefix[lag];
        let denom_sq = energy_a * energy_b;
        if denom_sq <= 1e-16 {
            continue;
        }
        let mut dot = 0.0f64;
        for i in 0..len {
            dot += (clean[i] as f64) * (clean[i + lag] as f64);
        }
        let r = dot / denom_sq.sqrt();
        if r.is_finite() && r > max_corr {
            max_corr = r;
        }
    }
    (max_corr as f32).clamp(0.0, 1.0)
}

#[cfg(any(feature = "android", test))]
#[inline]
#[cfg(any(test, feature = "android"))]
pub(crate) fn ranges_overlap_sizes(a: usize, len_a: usize, b: usize, len_b: usize) -> bool {
    a < b.saturating_add(len_b) && b < a.saturating_add(len_a)
}

// ============================================================================
// Offline Zero-GC 2-State Viterbi HMM Session Gate + Cadence-Aware Semi-Markov DP
// Single Source of Truth (Rust -> Kotlin JNI + Python PyO3)
// ============================================================================
pub const OFFLINE_FLAG_TRIP_JERK: u8 = 1 << 0;
pub const OFFLINE_FLAG_WALKING_STEP: u8 = 1 << 1;
pub const OFFLINE_FLAG_WRIST_BLOCKED: u8 = 1 << 2;

pub(crate) const OFFLINE_TRIP_PROB_THRESHOLD: f32 = 0.72;
pub(crate) const OFFLINE_POST_TRIP_COOLDOWN_MS: i64 = 220;
pub(crate) const OFFLINE_MIN_PHYSICAL_REFRACTORY_MS: i64 = 100;
pub(crate) const OFFLINE_MIN_CALIBRATED_LIFT_MM: f32 = 15.0;
const OFFLINE_HMM_LOG_STAY_IDLE: f32 = -0.05;
const OFFLINE_HMM_LOG_IDLE_TO_ACTIVE: f32 = -2.30;
const OFFLINE_HMM_LOG_STAY_ACTIVE: f32 = -0.08;
const OFFLINE_HMM_LOG_ACTIVE_TO_IDLE: f32 = -2.10;
const OFFLINE_HMM_MIN_BOUT_PEAKS: usize = 2;
const OFFLINE_HMM_BOUT_MAX_GAP_MS: i64 = 1600;
const OFFLINE_HMM_SHORT_CLIP_EXEMPT_MS: i64 = 1200;
const OFFLINE_DP_MAX_LOOKBACK_MS: i64 = 2500;
const OFFLINE_DP_ADAPTIVE_REFRACTORY_FRAC: f32 = 0.55;
const OFFLINE_DP_ADAPTIVE_REFRACTORY_CAP_MS: i64 = 260;
const OFFLINE_DP_CADENCE_BONUS_WEIGHT: f32 = 0.08;

#[allow(clippy::too_many_arguments)]
pub fn decode_offline_viterbi_dp(
    timestamps_ms: &[i64],
    p_jump: &[f32],
    p_active: &[f32],
    p_trip: &[f32],
    lift_mm: &[f32],
    distal_conf: &[f32],
    flags: &[u8],
    score_threshold: f32,
    active_weight: f32,
    min_refractory_ms: i64,
    min_kinematic_lift: f32,
    min_hip_lift: f32,
    min_distal_conf: f32,
    default_leg_height_mm: f32,
    offline_split_gap_ms: i64,
    out_frame_idx: &mut [i32],
    out_ts_ms: &mut [i64],
    out_sub_ms: &mut [f64],
    out_scores: &mut [f32],
) -> usize {
    let n = timestamps_ms
        .len()
        .min(p_jump.len())
        .min(p_active.len())
        .min(p_trip.len())
        .min(lift_mm.len())
        .min(distal_conf.len())
        .min(flags.len());
    let max_out = out_frame_idx
        .len()
        .min(out_ts_ms.len())
        .min(out_sub_ms.len())
        .min(out_scores.len());
    if n < 3
        || max_out == 0
        || offline_split_gap_ms <= 0
        || !score_threshold.is_finite()
        || !active_weight.is_finite()
    {
        return 0;
    }

    let base_weight = 1.0f32 - active_weight;
    let phys_floor_ms = OFFLINE_MIN_PHYSICAL_REFRACTORY_MS.max(min_refractory_ms);

    // Parity fix: when model_meta sets min_kinematic_lift == 0.0 and min_hip_lift == 0.0,
    // disable the vertical-lift gate completely (matching Python eval_holdout.py for Pure Freestyle).
    let max_lift_req = min_kinematic_lift.max(min_hip_lift);
    let eff_min_lift_mm = if !max_lift_req.is_finite() || max_lift_req <= 0.0 {
        0.0f32
    } else {
        (max_lift_req * default_leg_height_mm).clamp(5.0, OFFLINE_MIN_CALIBRATED_LIFT_MM)
    };
    // Pure Freestyle parity: disable legacy two-foot trip_jerk/walking_step heuristic vetoes
    // when vertical-lift gating is disabled, relying on neural p_trip + Global Gate + Mini-VAR.
    let enforce_kinematic_heuristics = eff_min_lift_mm > 0.0;

    let mut dp_idle = vec![0.0f32; n];
    let mut dp_active = vec![0.0f32; n];
    let mut back_idle = vec![0u8; n];
    let mut back_active = vec![0u8; n];
    let mut is_active_frame = vec![false; n];

    let mut cand_frame_idx = vec![0usize; n];
    let mut cand_ts_ms = vec![0i64; n];
    let mut cand_sub_ms = vec![0.0f64; n];
    let mut cand_scores = vec![0.0f32; n];
    let mut dp_score = vec![0.0f32; n];
    let mut dp_parent = vec![-1i32; n];
    let mut cadence_scratch = vec![0i64; n];
    let mut selected_buf = vec![0usize; n];

    let mut total_written = 0usize;
    let mut seg_start = 0usize;

    while seg_start < n {
        let mut seg_end = seg_start + 1;
        while seg_end < n {
            let prev_ts = timestamps_ms[seg_end - 1];
            let cur_ts = timestamps_ms[seg_end];
            let is_gap = cur_ts <= prev_ts
                || (offline_split_gap_ms > 0
                    && prev_ts <= i64::MAX - offline_split_gap_ms
                    && cur_ts > prev_ts + offline_split_gap_ms);
            if is_gap {
                break;
            }
            seg_end += 1;
        }

        let len = seg_end - seg_start;
        if len >= 3 {
            // 1. 2-State Viterbi HMM Session Gate (IDLE=0, ACTIVE=1)
            for offset in 0..len {
                let idx = seg_start + offset;
                let raw_active = if p_active[idx].is_finite() {
                    p_active[idx].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let raw_jump = if p_jump[idx].is_finite() {
                    p_jump[idx].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let combined = (raw_jump * (base_weight + active_weight * raw_active)).clamp(0.0, 1.0);
                let fl = flags[idx];
                let is_trip_or_walk = (enforce_kinematic_heuristics
                    && (fl & (OFFLINE_FLAG_TRIP_JERK | OFFLINE_FLAG_WALKING_STEP)) != 0)
                    || (p_trip[idx].is_finite() && p_trip[idx] >= OFFLINE_TRIP_PROB_THRESHOLD);
                let obs = if is_trip_or_walk {
                    0.02f32
                } else {
                    (0.65 * raw_active + 0.35 * combined).clamp(0.01, 0.99)
                };
                let emit_active = (obs as f64).ln() as f32;
                let emit_idle = ((1.0f32 - obs) as f64).ln() as f32;

                if offset == 0 {
                    dp_idle[0] = emit_idle;
                    dp_active[0] = OFFLINE_HMM_LOG_IDLE_TO_ACTIVE * 0.5 + emit_active;
                    back_idle[0] = 0;
                    back_active[0] = 1;
                } else {
                    let stay_idle = dp_idle[offset - 1] + OFFLINE_HMM_LOG_STAY_IDLE;
                    let active_to_idle = dp_active[offset - 1] + OFFLINE_HMM_LOG_ACTIVE_TO_IDLE;
                    if stay_idle >= active_to_idle {
                        dp_idle[offset] = stay_idle + emit_idle;
                        back_idle[offset] = 0;
                    } else {
                        dp_idle[offset] = active_to_idle + emit_idle;
                        back_idle[offset] = 1;
                    }

                    let stay_active = dp_active[offset - 1] + OFFLINE_HMM_LOG_STAY_ACTIVE;
                    let idle_to_active = dp_idle[offset - 1] + OFFLINE_HMM_LOG_IDLE_TO_ACTIVE;
                    if stay_active >= idle_to_active {
                        dp_active[offset] = stay_active + emit_active;
                        back_active[offset] = 1;
                    } else {
                        dp_active[offset] = idle_to_active + emit_active;
                        back_active[offset] = 0;
                    }
                }
            }

            let mut state = if dp_active[len - 1] > dp_idle[len - 1] { 1u8 } else { 0u8 };
            for offset in (0..len).rev() {
                is_active_frame[seg_start + offset] = state == 1;
                state = if state == 1 {
                    back_active[offset]
                } else {
                    back_idle[offset]
                };
            }

            // 2. Candidate Local Peak Extraction
            let mut cand_count = 0usize;
            let mut batch_last_trip_ms = i64::MIN;

            for i in (seg_start + 1)..(seg_end - 1) {
                let fl = flags[i];
                let ts = timestamps_ms[i];
                if (enforce_kinematic_heuristics && (fl & OFFLINE_FLAG_TRIP_JERK) != 0)
                    || (p_trip[i].is_finite() && p_trip[i] >= OFFLINE_TRIP_PROB_THRESHOLD)
                {
                    batch_last_trip_ms = ts;
                    continue;
                }
                if (enforce_kinematic_heuristics && (fl & OFFLINE_FLAG_WALKING_STEP) != 0)
                    || (batch_last_trip_ms != i64::MIN
                        && ts.saturating_sub(batch_last_trip_ms) <= OFFLINE_POST_TRIP_COOLDOWN_MS)
                {
                    continue;
                }
                if distal_conf[i].is_finite() && distal_conf[i] < min_distal_conf {
                    continue;
                }
                if eff_min_lift_mm > 0.0 {
                    let l_prev = if lift_mm[i - 1].is_finite() { lift_mm[i - 1] } else { 0.0 };
                    let l_cur = if lift_mm[i].is_finite() { lift_mm[i] } else { 0.0 };
                    let l_next = if lift_mm[i + 1].is_finite() { lift_mm[i + 1] } else { 0.0 };
                    if l_prev.max(l_cur).max(l_next) < eff_min_lift_mm {
                        continue;
                    }
                }
                if (fl & OFFLINE_FLAG_WRIST_BLOCKED) != 0 {
                    continue;
                }

                let p_prev = p_jump[i - 1] * (base_weight + active_weight * p_active[i - 1]);
                let p_cur = p_jump[i] * (base_weight + active_weight * p_active[i]);
                let p_next = p_jump[i + 1] * (base_weight + active_weight * p_active[i + 1]);
                if !p_prev.is_finite() || !p_cur.is_finite() || !p_next.is_finite() {
                    continue;
                }

                if p_cur >= score_threshold && p_cur >= p_prev && p_cur > p_next {
                    let step_ms = ((timestamps_ms[i + 1] - timestamps_ms[i - 1]) as f64 * 0.5)
                        .clamp(5.0, 100.0);
                    let refined_ms = interpolate_peak_ms(p_prev, p_cur, p_next, ts as f64, step_ms);
                    let safe_refined = if refined_ms.is_finite() {
                        refined_ms
                    } else {
                        ts as f64
                    };
                    cand_frame_idx[cand_count] = i;
                    cand_ts_ms[cand_count] = safe_refined.round() as i64;
                    cand_sub_ms[cand_count] = safe_refined;
                    cand_scores[cand_count] = p_cur;
                    cand_count += 1;
                }
            }

            if cand_count > 0 {
                // 3. Adaptive Cadence Refractory Estimation
                let mut strong_count = 0usize;
                let mut prev_strong_ts = i64::MIN;
                let strong_thr = (score_threshold + 0.08).min(0.95);
                for k in 0..cand_count {
                    if cand_scores[k] >= strong_thr {
                        let ts = cand_ts_ms[k];
                        if prev_strong_ts != i64::MIN {
                            let dt = ts - prev_strong_ts;
                            if dt >= phys_floor_ms && dt <= OFFLINE_HMM_BOUT_MAX_GAP_MS {
                                cadence_scratch[strong_count] = dt;
                                strong_count += 1;
                            }
                        }
                        prev_strong_ts = ts;
                    }
                }
                let median_cadence_ms = if strong_count >= 2 {
                    cadence_scratch[..strong_count].sort_unstable();
                    cadence_scratch[strong_count / 2]
                } else {
                    0i64
                };
                let adaptive_refractory_ms = if median_cadence_ms > 0 {
                    let scaled = (median_cadence_ms as f32 * OFFLINE_DP_ADAPTIVE_REFRACTORY_FRAC) as i64;
                    phys_floor_ms.max(scaled.min(OFFLINE_DP_ADAPTIVE_REFRACTORY_CAP_MS))
                } else {
                    phys_floor_ms
                };

                // 4. Semi-Markov DP Forward Pass
                let mut best_end = 0usize;
                let mut best_total = f32::NEG_INFINITY;
                let mut far_ptr = 0usize;
                let mut far_best_val = f32::NEG_INFINITY;
                let mut far_best_idx: i32 = -1;

                for k in 0..cand_count {
                    let ts_k = cand_ts_ms[k];
                    while far_ptr < k && ts_k - cand_ts_ms[far_ptr] > OFFLINE_DP_MAX_LOOKBACK_MS {
                        let fs = dp_score[far_ptr];
                        if fs > far_best_val {
                            far_best_val = fs;
                            far_best_idx = far_ptr as i32;
                        }
                        far_ptr += 1;
                    }

                    let base_score = cand_scores[k];
                    let mut best_val = base_score;
                    let mut best_prev: i32 = -1;

                    if far_best_idx >= 0 {
                        let total = far_best_val + base_score;
                        if total > best_val {
                            best_val = total;
                            best_prev = far_best_idx;
                        }
                    }

                    let mut j = k;
                    while j > far_ptr {
                        j -= 1;
                        let dt = ts_k - cand_ts_ms[j];
                        if dt > OFFLINE_DP_MAX_LOOKBACK_MS {
                            let total = dp_score[j] + base_score;
                            if total > best_val {
                                best_val = total;
                                best_prev = j as i32;
                            }
                        } else if dt >= adaptive_refractory_ms {
                            let cadence_bonus = if median_cadence_ms > 0 && dt <= OFFLINE_HMM_BOUT_MAX_GAP_MS {
                                let ratio = dt as f32 / median_cadence_ms as f32;
                                let diff = ratio - 1.0;
                                OFFLINE_DP_CADENCE_BONUS_WEIGHT * ((-(diff * diff) / 0.18f32) as f64).exp() as f32
                            } else {
                                0.0
                            };
                            let total = dp_score[j] + base_score + cadence_bonus;
                            if total > best_val {
                                best_val = total;
                                best_prev = j as i32;
                            }
                        }
                    }

                    dp_score[k] = best_val;
                    dp_parent[k] = best_prev;
                    if best_val > best_total {
                        best_total = best_val;
                        best_end = k;
                    }
                }

                // 5. Backtrack optimal peak chain
                let mut sel_count = 0usize;
                let mut cur = best_end as i32;
                while cur >= 0 {
                    selected_buf[sel_count] = cur as usize;
                    sel_count += 1;
                    cur = dp_parent[cur as usize];
                }
                selected_buf[..sel_count].reverse();

                // 6. Viterbi HMM Bout Confirmation Gate
                let session_dur_ms = (timestamps_ms[seg_end - 1] - timestamps_ms[seg_start]).max(0);
                let kept_count = if session_dur_ms < OFFLINE_HMM_SHORT_CLIP_EXEMPT_MS {
                    sel_count
                } else {
                    let mut write_idx = 0usize;
                    let mut bout_start = 0usize;
                    while bout_start < sel_count {
                        let mut bout_end = bout_start + 1;
                        while bout_end < sel_count {
                            let gap_ms = cand_ts_ms[selected_buf[bout_end]]
                                - cand_ts_ms[selected_buf[bout_end - 1]];
                            if gap_ms > OFFLINE_HMM_BOUT_MAX_GAP_MS {
                                break;
                            }
                            bout_end += 1;
                        }
                        let bout_len = bout_end - bout_start;
                        if bout_len >= OFFLINE_HMM_MIN_BOUT_PEAKS {
                            let mut active_hits = 0usize;
                            for b in bout_start..bout_end {
                                let f_idx = cand_frame_idx[selected_buf[b]];
                                if f_idx < is_active_frame.len() && is_active_frame[f_idx] {
                                    active_hits += 1;
                                }
                            }
                            if active_hits > 0 {
                                for b in bout_start..bout_end {
                                    selected_buf[write_idx] = selected_buf[b];
                                    write_idx += 1;
                                }
                            }
                        }
                        bout_start = bout_end;
                    }
                    write_idx
                };

                for &c_idx in selected_buf.iter().take(kept_count) {
                    if total_written >= max_out {
                        break;
                    }
                    out_frame_idx[total_written] = cand_frame_idx[c_idx] as i32;
                    out_ts_ms[total_written] = cand_ts_ms[c_idx];
                    out_sub_ms[total_written] = cand_sub_ms[c_idx];
                    out_scores[total_written] = cand_scores[c_idx];
                    total_written += 1;
                }
            }
        }
        seg_start = seg_end;
    }

    total_written
}

// ============================================================================
// v10-M3 Priority 3: SessionConsensusGate & Online ModeDecoder SSoT
// ============================================================================
pub const CONSENSUS_FEAT8_STRIDE: usize = 8; // [ch0, ch2, ch3, ch10, ch11, ch15, ch16, ch17]
pub const CONSENSUS_SPLIT_PARAMS_BYTES: usize = 40;
pub const CONSENSUS_PEAK_PARAMS_BYTES: usize = 56;
pub const CONSENSUS_DEFAULT_SPLIT_GAP_MS: i64 = 1000;

#[inline]
fn consensus_audio_support(feat8_row: &[f32]) -> bool {
    let ch16 = feat8_row[6];
    let ch17 = feat8_row[7];
    ch16.is_finite() && ch17.is_finite() && (ch16 as f64) >= 0.60 && (ch17 as f64) >= 1.50
}

#[inline]
fn consensus_delta(a: &[f32], b: &[f32]) -> f64 {
    let mut result = 0.0f64;
    for &slot in &[0usize, 1, 2] {
        // slots 0, 1, 2 in feat8 correspond to ch[0], ch[2], ch[3]
        if !a[slot].is_finite() || !b[slot].is_finite() {
            return 0.0;
        }
        let d = ((a[slot] as f64) - (b[slot] as f64)).abs();
        if d > result {
            result = d;
        }
    }
    result
}

#[inline]
fn consensus_idle(
    feat8_flat: &[f32],
    i: usize,
    start: usize,
    end: usize,
    threshold: f64,
) -> bool {
    let row_i = &feat8_flat[i * CONSENSUS_FEAT8_STRIDE..(i + 1) * CONSENSUS_FEAT8_STRIDE];
    if consensus_audio_support(row_i) {
        return false;
    }
    if end - start == 1 {
        return 0.0 < threshold;
    }
    let d = if i == start {
        let row_next =
            &feat8_flat[(i + 1) * CONSENSUS_FEAT8_STRIDE..(i + 2) * CONSENSUS_FEAT8_STRIDE];
        consensus_delta(row_i, row_next)
    } else if i == end - 1 {
        let row_prev = &feat8_flat[(i - 1) * CONSENSUS_FEAT8_STRIDE..i * CONSENSUS_FEAT8_STRIDE];
        consensus_delta(row_prev, row_i)
    } else {
        let row_prev = &feat8_flat[(i - 1) * CONSENSUS_FEAT8_STRIDE..i * CONSENSUS_FEAT8_STRIDE];
        let row_next =
            &feat8_flat[(i + 1) * CONSENSUS_FEAT8_STRIDE..(i + 2) * CONSENSUS_FEAT8_STRIDE];
        consensus_delta(row_prev, row_i).min(consensus_delta(row_i, row_next))
    };
    d < threshold
}

pub const MAX_CONSENSUS_FRAMES: usize = 200_000;

/// Both signs supported; strict `<` / `>` selects earliest tied extremum matching Python & Kotlin.
pub fn consensus_prominence_feat8(
    feat8_flat: &[f32],
    start: usize,
    end: usize,
    slot: usize,
) -> f64 {
    if start >= end || slot >= CONSENSUS_FEAT8_STRIDE {
        return 0.0;
    }
    let Some(req_len) = end.checked_mul(CONSENSUS_FEAT8_STRIDE) else {
        return 0.0;
    };
    if feat8_flat.len() < req_len {
        return 0.0;
    }
    let val_at = |idx: usize| -> f32 { feat8_flat[idx * CONSENSUS_FEAT8_STRIDE + slot] };
    for i in start..end {
        if !val_at(i).is_finite() {
            return 0.0;
        }
    }
    let mut min_index = start;
    let mut max_index = start;
    for i in (start + 1)..end {
        if val_at(i) < val_at(min_index) {
            min_index = i;
        }
        if val_at(i) > val_at(max_index) {
            max_index = i;
        }
    }
    let mut result = 0.0f64;
    for kind in 0..2 {
        let index = if kind == 0 { min_index } else { max_index };
        if index > start && index < end - 1 {
            let mut left = if kind == 0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            let mut right = left;
            for i in start..end {
                let v = val_at(i) as f64;
                if i < index {
                    left = if kind == 0 { left.max(v) } else { left.min(v) };
                } else if i > index {
                    right = if kind == 0 { right.max(v) } else { right.min(v) };
                }
            }
            let value = val_at(index) as f64;
            let p = if kind == 0 {
                (left - value).min(right - value)
            } else {
                (value - left).min(value - right)
            };
            if p > result {
                result = p;
            }
        }
    }
    if result.is_finite() { result } else { 0.0 }
}

#[allow(clippy::too_many_arguments)]
pub fn session_consensus_split(
    timestamps_ms: &[i64],
    feat8_flat: &[f32],
    frame_count: usize,
    max_gap_ms: i64,
    use_features: bool,
    min_pose_conf: f64,
    min_low_conf_frames: usize,
    min_activity_delta: f64,
    min_idle_frames: usize,
    out_ranges: &mut [(i32, i32)],
) -> Option<usize> {
    if max_gap_ms <= 0
        || min_low_conf_frames == 0
        || min_idle_frames == 0
        || frame_count > MAX_CONSENSUS_FRAMES
        || frame_count > timestamps_ms.len()
        || out_ranges.len() < frame_count
    {
        return None;
    }
    if use_features
        && (!min_pose_conf.is_finite()
            || !min_activity_delta.is_finite()
            || feat8_flat.len() < frame_count.checked_mul(CONSENSUS_FEAT8_STRIDE)?)
    {
        return None;
    }
    if frame_count == 0 {
        return Some(0);
    }

    let mut session_count = 0usize;
    let mut append = |s: usize, e: usize| {
        if s < e && session_count < out_ranges.len() {
            out_ranges[session_count] = (s as i32, e as i32);
            session_count += 1;
        }
    };

    let split_idle = |s: usize,
                      e: usize,
                      delta: f64,
                      min_run: usize,
                      append_fn: &mut dyn FnMut(usize, usize)| {
        if e - s < min_run {
            append_fn(s, e);
            return;
        }
        let mut current = s;
        let mut i = s;
        while i < e {
            if !consensus_idle(feat8_flat, i, s, e, delta) {
                i += 1;
                continue;
            }
            let run_start = i;
            i += 1;
            while i < e && consensus_idle(feat8_flat, i, s, e, delta) {
                i += 1;
            }
            if i - run_start >= min_run {
                append_fn(current, run_start);
                current = i;
            }
        }
        append_fn(current, e);
    };

    let split_conf = |s: usize,
                      e: usize,
                      append_fn: &mut dyn FnMut(usize, usize)| {
        let mut current = s;
        let mut i = s;
        while i < e {
            let conf = feat8_flat[i * CONSENSUS_FEAT8_STRIDE + 5]; // ch[15]
            if conf.is_finite() && (conf as f64) >= min_pose_conf {
                i += 1;
                continue;
            }
            let run_start = i;
            i += 1;
            while i < e {
                let c = feat8_flat[i * CONSENSUS_FEAT8_STRIDE + 5];
                if c.is_finite() && (c as f64) >= min_pose_conf {
                    break;
                }
                i += 1;
            }
            if i - run_start >= min_low_conf_frames {
                split_idle(current, run_start, min_activity_delta, min_idle_frames, append_fn);
                current = i;
            }
        }
        split_idle(current, e, min_activity_delta, min_idle_frames, append_fn);
    };

    let mut start = 0usize;
    let mut i = 1usize;
    while i <= frame_count {
        let mut boundary = i == frame_count;
        if !boundary {
            let previous = timestamps_ms[i - 1];
            let current = timestamps_ms[i];
            boundary = current <= previous
                || (previous <= i64::MAX - max_gap_ms && current > previous + max_gap_ms);
        }
        if boundary {
            if !use_features {
                append(start, i);
            } else {
                split_conf(start, i, &mut append);
            }
            start = i;
        }
        i += 1;
    }

    Some(session_count)
}

pub fn passes_kinematic_jump_gate_feat8(
    feat8_flat: &[f32],
    window_len: usize,
    min_kinematic_lift: f64,
    min_hip_lift: f64,
    min_distal_conf: f64,
) -> bool {
    if window_len < 3 {
        return false;
    }
    let Some(req) = window_len.checked_mul(CONSENSUS_FEAT8_STRIDE) else {
        return false;
    };
    if feat8_flat.len() < req
        || !min_kinematic_lift.is_finite()
        || !min_hip_lift.is_finite()
        || !min_distal_conf.is_finite()
    {
        return false;
    }
    let mut confidence = 0.0f64;
    for i in 0..window_len {
        let row = &feat8_flat[i * CONSENSUS_FEAT8_STRIDE..(i + 1) * CONSENSUS_FEAT8_STRIDE];
        // ch[0]=row[0], ch[2]=row[1], ch[3]=row[2], ch[15]=row[5]
        if !row[0].is_finite() || !row[1].is_finite() || !row[2].is_finite() || !row[5].is_finite() {
            return false;
        }
        confidence += row[5] as f64;
    }
    if confidence / (window_len as f64) < min_distal_conf {
        return false;
    }
    if consensus_prominence_feat8(feat8_flat, 0, window_len, 0) < min_hip_lift {
        return false;
    }
    let ank_prom = consensus_prominence_feat8(feat8_flat, 0, window_len, 1)
        .max(consensus_prominence_feat8(feat8_flat, 0, window_len, 2));
    ank_prom >= min_kinematic_lift
}

#[allow(clippy::too_many_arguments)]
pub fn passes_peak_consensus_gate_feat8(
    feat8_flat: &[f32],
    window_len: usize,
    model_score: f64,
    min_model_score: f64,
    min_kinematic_lift: f64,
    min_hip_lift: f64,
    min_distal_conf: f64,
    min_wrist_activity: f64,
    allow_audio_bypass: bool,
) -> bool {
    if !model_score.is_finite()
        || !min_model_score.is_finite()
        || !min_wrist_activity.is_finite()
        || model_score < min_model_score
        || window_len < 3
    {
        return false;
    }
    let Some(req) = window_len.checked_mul(CONSENSUS_FEAT8_STRIDE) else {
        return false;
    };
    if feat8_flat.len() < req {
        return false;
    }
    let mut audio = false;
    for i in 0..window_len {
        let row = &feat8_flat[i * CONSENSUS_FEAT8_STRIDE..(i + 1) * CONSENSUS_FEAT8_STRIDE];
        if !row[0].is_finite()
            || !row[1].is_finite()
            || !row[2].is_finite()
            || !row[5].is_finite()
            || !row[6].is_finite()
            || !row[7].is_finite()
        {
            return false;
        }
        if min_wrist_activity > 0.0 && (!row[3].is_finite() || !row[4].is_finite()) {
            return false;
        }
        if consensus_audio_support(row) {
            audio = true;
        }
    }
    if !passes_kinematic_jump_gate_feat8(
        feat8_flat,
        window_len,
        min_kinematic_lift,
        min_hip_lift,
        min_distal_conf,
    ) {
        return false;
    }
    if allow_audio_bypass && audio {
        return true;
    }
    let min_ank = consensus_prominence_feat8(feat8_flat, 0, window_len, 1)
        .min(consensus_prominence_feat8(feat8_flat, 0, window_len, 2));
    if min_ank < min_kinematic_lift * 0.55 {
        return false;
    }
    if min_wrist_activity > 0.0 {
        let max_wrist = consensus_prominence_feat8(feat8_flat, 0, window_len, 3)
            .max(consensus_prominence_feat8(feat8_flat, 0, window_len, 4));
        if max_wrist < min_wrist_activity {
            return false;
        }
    }
    true
}

pub fn select_peak_indices(
    scores: &[f32],
    timestamps_ms: &[i64],
    threshold: f32,
    max_gap_ms: i64,
    min_refractory_ms: i64,
    out_indices: &mut [i32],
) -> usize {
    let n = scores.len().min(timestamps_ms.len());
    if n < 3 || !threshold.is_finite() || out_indices.is_empty() {
        return 0;
    }
    let eff_gap = max_gap_ms.max(1);
    let eff_ref = min_refractory_ms.max(0);
    let mut count = 0usize;
    let mut has_last_ts = false;
    let mut last_ts = 0i64;
    for i in 1..(n - 1) {
        let ts = timestamps_ms[i];
        let prev_frame_ts = timestamps_ms[i - 1];
        if ts <= prev_frame_ts
            || (prev_frame_ts <= i64::MAX - eff_gap && ts > prev_frame_ts + eff_gap)
        {
            has_last_ts = false;
        }
        let prev = scores[i - 1];
        let cur = scores[i];
        let next = scores[i + 1];
        if prev.is_finite() && cur.is_finite() && next.is_finite() && cur >= threshold && cur >= prev && cur > next {
            let ref_ok = !has_last_ts || ts.saturating_sub(last_ts) >= eff_ref;
            if ref_ok {
                if count < out_indices.len() {
                    out_indices[count] = i as i32;
                    count += 1;
                }
                last_ts = ts;
                has_last_ts = true;
            }
        }
    }
    count
}

#[inline]
pub(crate) fn round_jvm_long(x: f64) -> i64 {
    if !x.is_finite() {
        return 0;
    }
    if x <= i64::MIN as f64 {
        return i64::MIN;
    }
    if x >= i64::MAX as f64 {
        return i64::MAX;
    }
    if x >= 0.0 {
        x.round() as i64
    } else {
        -((-x - 0.5).ceil() as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::tests::{parse_f32_token, parse_f64_token};


    #[test]
    fn test_parabolic_peak_symmetry_and_shift() {
        let center = interpolate_peak_ms(0.4, 0.9, 0.4, 1000.0, 33.3333);
        assert!((center - 1000.0).abs() < 1e-4);

        let shifted = interpolate_peak_ms(0.3, 0.9, 0.7, 1000.0, 33.3333);
        assert!(shifted > 1000.0 && shifted <= 1016.6667);
    }


    #[test]
    fn test_parabolic_peak_guards_nan_and_flat() {
        assert!((interpolate_peak_ms(f32::NAN, 0.9, 0.4, 1000.0, 33.3333) - 1000.0).abs() < 1e-6);
        assert!((interpolate_peak_ms(0.5, 0.5, 0.5, 1000.0, 33.3333) - 1000.0).abs() < 1e-6);
    }


    #[test]
    fn test_one_euro_filter_smooths_jitter() {
        let mut f = OneEuroFilter::new(1.0, 0.05, 1.0);
        let y0 = f.filter(0.50, 0.0333);
        let y1 = f.filter(0.52, 0.0333);
        assert!((y0 - 0.50).abs() < 1e-5);
        assert!(y1 > 0.50 && y1 < 0.52);
    }


    #[test]
    fn test_one_euro_filter_guards_nan_denormal_and_zero_dt() {
        let mut f = OneEuroFilter::new(1.0, 0.05, 1.0);
        assert_eq!(f.filter(1e-20, 0.0333), 0.0);
        let y1 = f.filter(0.75, 0.0333);
        assert!(y1.is_finite());
        // NaN should not poison filter state
        let y_nan = f.filter(f32::NAN, 0.0333);
        assert_eq!(y_nan, y1);
        // Zero dt resets derivative safely
        let y_zero_dt = f.filter(0.80, 0.0);
        assert!((y_zero_dt - 0.80).abs() < 1e-6);
    }


    #[test]
    fn test_one_euro_filter_extreme_finite_input_keeps_finite_state() {
        let mut f = OneEuroFilter::new(1.0, 0.05, 1.0);
        f.filter(-f32::MAX, 0.01);
        assert!(f.filter(f32::MAX, 1e-6_f32 * 2.0).is_finite());
        assert!(f.filter(0.5, 0.01).is_finite());
    }


    #[test]
    fn test_rope_kalman_phase_locks_to_bottom_hit() {
        let mut kf = RopePhaseKalmanSolver::new(180.0);
        kf.predict(0.30);
        kf.update_bottom_hit(0.02);
        assert!(kf.current_rpm() > 120.0 && kf.current_rpm() < 260.0);
        // NaN / negative noise variance guard
        kf.update_bottom_hit(f32::NAN);
        assert!(kf.theta.is_finite() && kf.omega.is_finite());
    }


    #[test]
    fn test_kalman_from_state_roundtrip_and_nan_resilience() {
        let mut kf = RopePhaseKalmanSolver::new(150.0);
        kf.predict(0.40);
        kf.update_bottom_hit(0.03);
        let (p00, p01, p10, p11) = kf.covariance();
        let restored = RopePhaseKalmanSolver::from_state(kf.theta, kf.omega, p00, p01, p10, p11);
        assert!((restored.theta - kf.theta).abs() < 1e-6);
        assert!((restored.omega - kf.omega).abs() < 1e-6);
        assert!((restored.current_rpm() - kf.current_rpm()).abs() < 1e-5);

        let sanitized = RopePhaseKalmanSolver::from_state(f32::NAN, f32::INFINITY, -1.0, f32::NAN, f32::NEG_INFINITY, 0.0);
        assert!(sanitized.theta.is_finite());
        assert!(sanitized.omega.is_finite());
        assert!(sanitized.current_rpm() > 25.0 && sanitized.current_rpm() < 750.0);
    }


    #[test]
    fn test_kalman_extreme_finite_dt_and_noise_remain_finite() {
        let mut kf = RopePhaseKalmanSolver::new(140.0);
        kf.predict(f32::MAX);
        assert!(kf.theta.is_finite() && kf.theta >= 0.0 && kf.theta < TAU);
        assert!(kf.omega.is_finite());
        let (p00, p01, p10, p11) = kf.covariance();
        assert!(p00.is_finite() && p01.is_finite() && p10.is_finite() && p11.is_finite());

        kf.update_bottom_hit(f32::MAX);
        assert!(kf.theta.is_finite() && kf.omega.is_finite() && kf.current_rpm().is_finite());
        let (q00, q01, q10, q11) = kf.covariance();
        assert!(q00.is_finite() && q01.is_finite() && q10.is_finite() && q11.is_finite());
    }


    #[test]
    fn test_kalman_new_sanitizes_non_finite_and_clamps_omega() {
        let default_omega = TAU * 2.0;
        let min_omega = TAU * 0.5;
        let max_omega = TAU * 12.0;

        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -45.0] {
            let kf = RopePhaseKalmanSolver::new(invalid);
            assert!(kf.omega.is_finite());
            assert!((kf.omega - default_omega).abs() < 1e-4);
        }

        let slow = RopePhaseKalmanSolver::new(5.0);
        assert!((slow.omega - min_omega).abs() < 1e-4);

        let fast = RopePhaseKalmanSolver::new(2000.0);
        assert!((fast.omega - max_omega).abs() < 1e-4);

        let extreme = RopePhaseKalmanSolver::new(f32::MAX);
        assert!(extreme.omega.is_finite());
        assert!((extreme.omega - max_omega).abs() < 1e-4);
    }


    #[test]
    fn test_filter_series_shifted_overlap_policy() {
        let bytes = 64usize;
        let reject_shifted = |in_addr: usize, out_addr: usize| {
            out_addr != in_addr && ranges_overlap_sizes(in_addr, bytes, out_addr, bytes)
        };
        // Exact in-place is safe and allowed.
        assert!(!reject_shifted(1024, 1024));
        // Disjoint buffers are allowed.
        assert!(!reject_shifted(1024, 1088));
        assert!(!reject_shifted(1088, 1024));
        // Forward and backward shifted overlaps are rejected.
        assert!(reject_shifted(1024, 1028));
        assert!(reject_shifted(1028, 1024));
        assert!(reject_shifted(1024, 1084));
        assert!(reject_shifted(1084, 1024));
    }


    #[test]
    fn test_kalman_from_state_clamps_upper_covariance_bounds() {
        let restored = RopePhaseKalmanSolver::from_state(1.0, TAU * 2.0, 1e38, 1e38, -1e38, 1e38);
        let (p00, p01, p10, p11) = restored.covariance();
        assert_eq!(p00, 1e6);
        assert_eq!(p01, 1e6);
        assert_eq!(p10, -1e6);
        assert_eq!(p11, 1e6);
    }


    #[test]
    fn test_eval_catmull_rom_6ch_batch_centripetal_and_uniform_fallback() {
        // Linear trajectory: (0,0) -> (10,20) -> (20,40) -> (30,60), midpoint u=0.5 -> (15,30)
        let inp: [f32; 24] = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            10.0, 20.0, 1.0, 0.1, 0.2, 0.3,
            20.0, 40.0, 2.0, 0.2, 0.4, 0.6,
            30.0, 60.0, 3.0, 0.3, 0.6, 0.9,
        ];
        let mut out = [0.0f32; 6];
        assert!(eval_catmull_rom_6ch_batch(&inp, 1, 0.5, &mut out));
        assert!((out[0] - 15.0).abs() < 1e-3);
        assert!((out[1] - 30.0).abs() < 1e-3);
        assert!((out[2] - 1.5).abs() < 1e-3);
        assert!((out[5] - 0.45).abs() < 1e-3);

        // Coincident knots trigger uniform fallback cleanly without NaN
        let flat = [5.0f32; 24];
        assert!(eval_catmull_rom_6ch_batch(&flat, 1, 0.5, &mut out));
        for v in out {
            assert!((v - 5.0).abs() < 1e-5);
        }
    }


    #[test]
    fn test_one_euro_pose_step_snap_and_smooth() {
        let raw_x = [0.5f32, 0.8f32];
        let raw_y = [0.2f32, 0.6f32];
        let raw_z = [-0.1f32, 0.4f32];
        let raw_valid = [1u8, 1u8];
        let prev_valid = [0u8, 1u8];
        let mut norm_x = [0.0f32, 0.4f32];
        let mut norm_y = [0.0f32, 0.4f32];
        let mut norm_z = [0.0f32, 0.0f32];
        let mut dx_ema = [0.0f32; 2];
        let mut dy_ema = [0.0f32; 2];
        let mut out_valid = [0u8; 2];
        assert!(one_euro_pose_step(
            &raw_x,
            &raw_y,
            &raw_z,
            &raw_valid,
            &prev_valid,
            2,
            1.0 / 30.0,
            1.8,
            14.0,
            1.0,
            false,
            &mut norm_x,
            &mut norm_y,
            &mut norm_z,
            &mut dx_ema,
            &mut dy_ema,
            &mut out_valid,
        ));
        // idx 0 had prev_valid=0 -> snaps immediately
        assert!((norm_x[0] - 0.5).abs() < 1e-6);
        assert!((norm_y[0] - 0.2).abs() < 1e-6);
        // idx 1 smoothed strictly between 0.4 and 0.8
        assert!(norm_x[1] > 0.4 && norm_x[1] < 0.8);
        assert!((norm_z[1] - 0.14).abs() < 1e-5);
        assert_eq!(out_valid, [1, 1]);
    }


    #[test]
    fn test_rts_zero_phase_kalman_1d_recovers_occlusion_zero_lag() {
        let n = 45usize;
        let mut meas = vec![0.0f32; n];
        let mut conf = vec![0.96f32; n];
        let mut has_meas = vec![1u8; n];
        let dt_arr = vec![1.0f32 / 30.0; n];
        let mut truth = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f32 / 30.0;
            let y = 300.0 - 45.0 * (2.0 * std::f32::consts::PI * 1.8 * t).sin();
            truth[i] = y;
            if (20..=22).contains(&i) {
                meas[i] = 460.0;
                conf[i] = 0.0;
                has_meas[i] = 0;
            } else {
                meas[i] = y;
            }
        }
        let mut out = vec![0.0f32; n];
        assert!(rts_zero_phase_kalman_1d(
            &meas,
            &conf,
            &has_meas,
            &dt_arr,
            0,
            n - 1,
            0.35,
            18000.0,
            &mut out
        ));
        for i in 2..=15 {
            assert!((out[i] - truth[i]).abs() < 2.0);
        }
        for i in 20..=22 {
            assert!((out[i] - truth[i]).abs() < 10.0);
        }
    }


    #[test]
    fn test_compute_percentile_f32_interpolates_and_filters_nan() {
        let vals = [10.0f32, f32::NAN, 40.0, 20.0, 30.0];
        let p50 = compute_percentile_f32(&vals, vals.len(), 0.5);
        assert!((p50 - 25.0).abs() < 1e-5);
        let p95 = compute_percentile_f32(&vals, vals.len(), 0.95);
        assert!((p95 - 38.5).abs() < 1e-4);
        assert!(compute_percentile_f32(&[], 0, 0.5).is_nan());
    }


    #[test]
    fn test_compute_autocorrelation_sqi_sinusoid_vs_noise() {
        let n = 180usize;
        let mut sine = vec![0.0f32; n];
        for i in 0..n {
            let t = (i as f32) * 0.033;
            sine[i] = (2.0 * std::f32::consts::PI * 1.25 * t).sin();
        }
        let sqi_clean = compute_autocorrelation_sqi(&sine, n, 9, 45);
        assert!(sqi_clean > 0.95, "expected >0.95 got {}", sqi_clean);

        // Deterministic pseudo-noise
        let mut noise = vec![0.0f32; n];
        let mut state: u32 = 1234567;
        for i in 0..n {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            noise[i] = ((state >> 16) as f32 / 32768.0) - 1.0;
        }
        let sqi_noise = compute_autocorrelation_sqi(&noise, n, 9, 45);
        assert!(sqi_noise < 0.45, "expected <0.45 got {}", sqi_noise);
    }


    #[test]
    fn test_decode_offline_viterbi_dp_zero_lift_parity_for_freestyle() {
        let n = 90usize;
        let ts: Vec<i64> = (0..n).map(|i| (i as i64) * 33).collect();
        let mut p_jump = vec![0.05f32; n];
        let p_active = vec![0.95f32; n];
        let p_trip = vec![0.0f32; n];
        let lift_mm = vec![2.0f32; n];
        let distal_conf = vec![0.9f32; n];
        let flags = vec![0u8; n];
        for &idx in &[10usize, 22, 34, 46, 58, 70] {
            p_jump[idx - 1] = 0.40;
            p_jump[idx] = 0.90;
            p_jump[idx + 1] = 0.40;
        }
        let mut out_fi = vec![0i32; n];
        let mut out_ts = vec![0i64; n];
        let mut out_sub = vec![0.0f64; n];
        let mut out_sc = vec![0.0f32; n];

        let kept_zero = decode_offline_viterbi_dp(
            &ts, &p_jump, &p_active, &p_trip, &lift_mm, &distal_conf, &flags,
            0.65, 0.65, 100, 0.0, 0.0, 0.30, 875.0, 1000,
            &mut out_fi, &mut out_ts, &mut out_sub, &mut out_sc,
        );
        assert_eq!(kept_zero, 6, "zero lift gate must accept low-lift freestyle jumps");

        let kept_nonzero = decode_offline_viterbi_dp(
            &ts, &p_jump, &p_active, &p_trip, &lift_mm, &distal_conf, &flags,
            0.65, 0.65, 100, 0.012, 0.012, 0.30, 875.0, 1000,
            &mut out_fi, &mut out_ts, &mut out_sub, &mut out_sc,
        );
        assert_eq!(kept_nonzero, 0, "positive lift gate must reject 2.0 mm lift");
    }

    #[test]
    fn test_decode_offline_viterbi_dp_pure_freestyle_ignores_heuristic_trip_walk_flags() {
        let n = 90usize;
        let ts: Vec<i64> = (0..n).map(|i| (i as i64) * 33).collect();
        let mut p_jump = vec![0.05f32; n];
        let p_active = vec![0.95f32; n];
        let mut p_trip = vec![0.0f32; n];
        let lift_mm = vec![40.0f32; n];
        let distal_conf = vec![0.9f32; n];
        let mut flags = vec![0u8; n];
        for &idx in &[10usize, 22, 34, 46, 58, 70] {
            p_jump[idx - 1] = 0.40;
            p_jump[idx] = 0.90;
            p_jump[idx + 1] = 0.40;
        }
        // Alternating freestyle triggers legacy trip_jerk & walking_step flags while neural p_trip stays 0
        flags[34] = OFFLINE_FLAG_TRIP_JERK;
        flags[46] = OFFLINE_FLAG_WALKING_STEP;

        let mut out_fi = vec![0i32; n];
        let mut out_ts = vec![0i64; n];
        let mut out_sub = vec![0.0f64; n];
        let mut out_sc = vec![0.0f32; n];

        let kept_freestyle = decode_offline_viterbi_dp(
            &ts, &p_jump, &p_active, &p_trip, &lift_mm, &distal_conf, &flags,
            0.65, 0.65, 100, 0.0, 0.0, 0.30, 875.0, 1000,
            &mut out_fi, &mut out_ts, &mut out_sub, &mut out_sc,
        );
        assert_eq!(kept_freestyle, 6, "Pure Freestyle offline decode must not drop alternating jumps on legacy trip/walk flags");

        let kept_legacy = decode_offline_viterbi_dp(
            &ts, &p_jump, &p_active, &p_trip, &lift_mm, &distal_conf, &flags,
            0.65, 0.65, 100, 0.012, 0.012, 0.30, 875.0, 1000,
            &mut out_fi, &mut out_ts, &mut out_sub, &mut out_sc,
        );
        assert_eq!(kept_legacy, 4, "legacy positive-lift mode must still enforce trip/walk flags");

        // Real neural p_trip >= 0.72 must still suppress that peak even in Pure Freestyle mode
        p_trip[46] = 0.85;
        let kept_with_neural_trip = decode_offline_viterbi_dp(
            &ts, &p_jump, &p_active, &p_trip, &lift_mm, &distal_conf, &flags,
            0.65, 0.65, 100, 0.0, 0.0, 0.30, 875.0, 1000,
            &mut out_fi, &mut out_ts, &mut out_sub, &mut out_sc,
        );
        assert_eq!(kept_with_neural_trip, 5, "neural p_trip >= 0.72 must still suppress real trips");
    }

    #[test]
    fn test_priority3_session_consensus_117_python_golden_vectors() {
        let tsv = include_str!("../../../test/resources/ai08/python_parity.tsv");
        let mut cases = 0usize;
        for line in tsv.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let p: Vec<&str> = line.split('\t').collect();
            let encoded = p.last().copied().unwrap_or("");
            let mut feat8 = Vec::<f32>::new();
            let mut win_len = 0usize;
            let mut valid_kin = true;
            if !encoded.is_empty() {
                for row_str in encoded.split(';') {
                    let ch20: Vec<f32> = row_str.split(',').map(parse_f32_token).collect();
                    if ch20.len() >= 18 {
                        if !ch20[0].is_finite()
                            || !ch20[2].is_finite()
                            || !ch20[3].is_finite()
                            || !ch20[15].is_finite()
                        {
                            valid_kin = false;
                        }
                        feat8.extend_from_slice(&[
                            ch20[0], ch20[2], ch20[3], ch20[10], ch20[11], ch20[15], ch20[16],
                            ch20[17],
                        ]);
                        win_len += 1;
                    }
                }
            }

            if p[0] == "peak" {
                let score = parse_f64_token(p[2]);
                let exp_kin = if valid_kin { p[3] == "true" } else { false };
                let exp_con = p[4] == "true";
                let got_kin =
                    passes_kinematic_jump_gate_feat8(&feat8, win_len, 0.020, 0.012, 0.40);
                let got_con = passes_peak_consensus_gate_feat8(
                    &feat8, win_len, score, 0.54, 0.020, 0.012, 0.40, 0.0, true,
                );
                assert_eq!(got_kin, exp_kin, "kinematic mismatch on case {}", p[1]);
                assert_eq!(got_con, exp_con, "consensus mismatch on case {}", p[1]);
            } else {
                let max_gap_ms = p[2].parse::<i64>().unwrap_or(1000);
                let use_features = p[3] == "true";
                let ts: Vec<i64> = if p[5].is_empty() {
                    Vec::new()
                } else {
                    p[5].split(',').map(|s| s.parse::<i64>().unwrap_or(0)).collect()
                };
                let mut out_ranges = vec![(0i32, 0i32); ts.len().max(1)];
                let cnt = session_consensus_split(
                    &ts,
                    &feat8,
                    ts.len(),
                    max_gap_ms,
                    use_features,
                    0.30,
                    15,
                    0.008,
                    30,
                    &mut out_ranges,
                )
                .unwrap_or(0);
                let actual = out_ranges[..cnt]
                    .iter()
                    .map(|(s, e)| format!("{}:{}", s, e))
                    .collect::<Vec<_>>()
                    .join(",");
                assert_eq!(actual, p[4], "session split mismatch on case {}", p[1]);
            }
            cases += 1;
        }
        assert_eq!(cases, 117);
    }


}


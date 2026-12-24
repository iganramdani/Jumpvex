#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::f32::consts::{PI, TAU};

/// Anti-denormal float guard to prevent ARM Cortex subnormal micro-stalls.
#[inline]
fn flush_denormal(x: f32) -> f32 {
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
    x_prev: f32,
    dx_prev: f32,
    initialized: bool,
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

// ============================================================================
// [AI-06] Zero-GC 9–11 Frame HPSS Sub-Band Audio Split (60–250 Hz vs 2.5–8 kHz)
// ============================================================================
pub const HPSS_MIN_WINDOW: usize = 9;
pub const HPSS_MAX_WINDOW: usize = 11;
pub const COINCIDENCE_MAX_WINDOW: usize = 9;
pub const SUBBAND_STATE_FLOATS: usize = 48;

#[inline]
fn sanitize_flux(x: f32) -> f32 {
    if x.is_finite() && x > 0.0 {
        flush_denormal(x)
    } else {
        0.0
    }
}

#[inline]
fn normalize_hpss_window(w: usize) -> usize {
    if w <= HPSS_MIN_WINDOW {
        HPSS_MIN_WINDOW
    } else {
        HPSS_MAX_WINDOW
    }
}

fn median_stack_11(buf: &mut [f32; HPSS_MAX_WINDOW], len: usize) -> f32 {
    let n = len.min(HPSS_MAX_WINDOW);
    if n == 0 {
        return 0.0;
    }
    for i in 1..n {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > key {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
    }
    let mid = n / 2;
    if (n & 1) == 1 {
        buf[mid]
    } else {
        0.5 * (buf[mid - 1] + buf[mid])
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SubBandHpssOutput {
    pub impact_perc: f32,
    pub whoosh_perc: f32,
    pub gated_energy: f32,
    pub coincident: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct SubBandHpssRing {
    impact_hist: [f32; HPSS_MAX_WINDOW],
    whoosh_hist: [f32; HPSS_MAX_WINDOW],
    impact_perc_ring: [f32; COINCIDENCE_MAX_WINDOW],
    whoosh_perc_ring: [f32; COINCIDENCE_MAX_WINDOW],
    hpss_head: usize,
    hpss_count: usize,
    coinc_head: usize,
    coinc_count: usize,
}

impl Default for SubBandHpssRing {
    fn default() -> Self {
        Self::new()
    }
}

impl SubBandHpssRing {
    pub const fn new() -> Self {
        Self {
            impact_hist: [0.0; HPSS_MAX_WINDOW],
            whoosh_hist: [0.0; HPSS_MAX_WINDOW],
            impact_perc_ring: [0.0; COINCIDENCE_MAX_WINDOW],
            whoosh_perc_ring: [0.0; COINCIDENCE_MAX_WINDOW],
            hpss_head: 0,
            hpss_count: 0,
            coinc_head: 0,
            coinc_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.impact_hist = [0.0; HPSS_MAX_WINDOW];
        self.whoosh_hist = [0.0; HPSS_MAX_WINDOW];
        self.impact_perc_ring = [0.0; COINCIDENCE_MAX_WINDOW];
        self.whoosh_perc_ring = [0.0; COINCIDENCE_MAX_WINDOW];
        self.hpss_head = 0;
        self.hpss_count = 0;
        self.coinc_head = 0;
        self.coinc_count = 0;
    }

    pub fn step(
        &mut self,
        impact_flux: f32,
        whoosh_flux: f32,
        hpss_window: usize,
        coincidence_window: usize,
        min_impact_perc: f32,
        min_whoosh_perc: f32,
    ) -> SubBandHpssOutput {
        let eff_hpss = normalize_hpss_window(hpss_window);
        let eff_coinc = coincidence_window.clamp(1, COINCIDENCE_MAX_WINDOW);
        let safe_min_imp = if min_impact_perc.is_finite() && min_impact_perc >= 0.0 {
            min_impact_perc
        } else {
            0.02
        };
        let safe_min_who = if min_whoosh_perc.is_finite() && min_whoosh_perc >= 0.0 {
            min_whoosh_perc
        } else {
            0.02
        };

        let imp = sanitize_flux(impact_flux);
        let who = sanitize_flux(whoosh_flux);

        self.hpss_head %= eff_hpss;
        self.impact_hist[self.hpss_head] = imp;
        self.whoosh_hist[self.hpss_head] = who;
        self.hpss_head = (self.hpss_head + 1) % eff_hpss;
        if self.hpss_count < eff_hpss {
            self.hpss_count += 1;
        }
        let active_hpss = self.hpss_count.min(eff_hpss);

        let mut imp_scratch = [0.0f32; HPSS_MAX_WINDOW];
        let mut who_scratch = [0.0f32; HPSS_MAX_WINDOW];
        imp_scratch[..active_hpss].copy_from_slice(&self.impact_hist[..active_hpss]);
        who_scratch[..active_hpss].copy_from_slice(&self.whoosh_hist[..active_hpss]);
        let imp_floor = median_stack_11(&mut imp_scratch, active_hpss);
        let who_floor = median_stack_11(&mut who_scratch, active_hpss);

        let impact_perc = flush_denormal((imp - imp_floor).max(0.0));
        let whoosh_perc = flush_denormal((who - who_floor).max(0.0));

        self.coinc_head %= eff_coinc;
        self.impact_perc_ring[self.coinc_head] = impact_perc;
        self.whoosh_perc_ring[self.coinc_head] = whoosh_perc;
        self.coinc_head = (self.coinc_head + 1) % eff_coinc;
        if self.coinc_count < eff_coinc {
            self.coinc_count += 1;
        }
        let active_coinc = self.coinc_count.min(eff_coinc);

        let mut recent_impact_max = 0.0f32;
        let mut recent_whoosh_max = 0.0f32;
        for k in 0..active_coinc {
            if self.impact_perc_ring[k] > recent_impact_max {
                recent_impact_max = self.impact_perc_ring[k];
            }
            if self.whoosh_perc_ring[k] > recent_whoosh_max {
                recent_whoosh_max = self.whoosh_perc_ring[k];
            }
        }

        let active_now = impact_perc >= safe_min_imp || whoosh_perc >= safe_min_who;
        let coincident = active_now
            && recent_impact_max >= safe_min_imp
            && recent_whoosh_max >= safe_min_who;
        let gated_energy = if coincident {
            flush_denormal(((recent_impact_max as f64) * (recent_whoosh_max as f64)).sqrt() as f32)
        } else {
            0.0
        };

        SubBandHpssOutput {
            impact_perc,
            whoosh_perc,
            gated_energy,
            coincident,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn hpss_subband_isolate_batch(
    impact_band: &[f32],
    whoosh_band: &[f32],
    hpss_window: usize,
    coincidence_window: usize,
    min_impact_perc: f32,
    min_whoosh_perc: f32,
    out_impact_perc: &mut [f32],
    out_whoosh_perc: &mut [f32],
    out_gated: &mut [f32],
) -> usize {
    let n = impact_band
        .len()
        .min(whoosh_band.len())
        .min(out_impact_perc.len())
        .min(out_whoosh_perc.len())
        .min(out_gated.len());
    if n == 0 {
        return 0;
    }

    let eff_hpss = normalize_hpss_window(hpss_window);
    let half_hpss = eff_hpss / 2;
    let eff_coinc = coincidence_window.clamp(1, COINCIDENCE_MAX_WINDOW);
    let safe_min_imp = if min_impact_perc.is_finite() && min_impact_perc >= 0.0 {
        min_impact_perc
    } else {
        0.02
    };
    let safe_min_who = if min_whoosh_perc.is_finite() && min_whoosh_perc >= 0.0 {
        min_whoosh_perc
    } else {
        0.02
    };

    let mut imp_scratch = [0.0f32; HPSS_MAX_WINDOW];
    let mut who_scratch = [0.0f32; HPSS_MAX_WINDOW];
    for i in 0..n {
        let w0 = i.saturating_sub(half_hpss);
        let w1 = i.saturating_add(half_hpss).min(n - 1);
        let mut cnt = 0usize;
        for k in w0..=w1 {
            if cnt < HPSS_MAX_WINDOW {
                imp_scratch[cnt] = sanitize_flux(impact_band[k]);
                who_scratch[cnt] = sanitize_flux(whoosh_band[k]);
                cnt += 1;
            }
        }
        let imp_floor = median_stack_11(&mut imp_scratch, cnt);
        let who_floor = median_stack_11(&mut who_scratch, cnt);
        let imp_cur = sanitize_flux(impact_band[i]);
        let who_cur = sanitize_flux(whoosh_band[i]);
        out_impact_perc[i] = flush_denormal((imp_cur - imp_floor).max(0.0));
        out_whoosh_perc[i] = flush_denormal((who_cur - who_floor).max(0.0));
    }

    for i in 0..n {
        let who_p = out_whoosh_perc[i];
        if who_p < safe_min_who {
            out_gated[i] = 0.0;
            continue;
        }
        let w0 = i.saturating_sub(eff_coinc);
        let w1 = i.saturating_add(eff_coinc).min(n - 1);
        let mut nearby_impact = 0.0f32;
        for &imp_v in &out_impact_perc[w0..=w1] {
            if imp_v > nearby_impact {
                nearby_impact = imp_v;
            }
        }
        if nearby_impact >= safe_min_imp {
            out_gated[i] = flush_denormal(((who_p as f64) * (nearby_impact as f64)).sqrt() as f32);
        } else {
            out_gated[i] = 0.0;
        }
    }
    n
}

/// [P2R-02] Strictly causal batch wrapper over `SubBandHpssState::step` (zero future lookahead),
/// matching Android Live `StftAudioEngine` bit-for-bit for Python training `ch16`/`ch17` parity.
#[allow(clippy::too_many_arguments)]
pub fn hpss_subband_isolate_causal_batch(
    impact_band: &[f32],
    whoosh_band: &[f32],
    hpss_window: usize,
    coincidence_window: usize,
    min_impact_perc: f32,
    min_whoosh_perc: f32,
    out_impact_perc: &mut [f32],
    out_whoosh_perc: &mut [f32],
    out_gated: &mut [f32],
) -> usize {
    let n = impact_band
        .len()
        .min(whoosh_band.len())
        .min(out_impact_perc.len())
        .min(out_whoosh_perc.len())
        .min(out_gated.len());
    if n == 0 {
        return 0;
    }
    let mut state = SubBandHpssState::default();
    for i in 0..n {
        let out = state.step(
            impact_band[i],
            whoosh_band[i],
            hpss_window,
            coincidence_window,
            min_impact_perc,
            min_whoosh_perc,
        );
        out_impact_perc[i] = out.impact_perc;
        out_whoosh_perc[i] = out.whoosh_perc;
        out_gated[i] = out.gated_energy;
    }
    n
}

// ============================================================================
// [CAM-01] Zero-GC NV21 Y-Plane Optical ROI Diff & 50/60 Hz AC Flicker Guard
// ============================================================================
pub const OPTICAL_ROI_MAX_W: usize = 120;
pub const OPTICAL_ROI_MAX_H: usize = 60;
pub const OPTICAL_ROI_MAX_BYTES: usize = OPTICAL_ROI_MAX_W * OPTICAL_ROI_MAX_H;
pub const OPTICAL_FLICKER_HISTORY: usize = 8;
pub const OPTICAL_STATE_FLOATS: usize = 32;

#[derive(Clone, Copy, Debug, Default)]
pub struct OpticalRoiEvalResult {
    pub streak_energy: f32,
    pub raw_diff_energy: f32,
    pub mean_luma: f32,
    pub edge_contrast: f32,
    pub flicker_ratio: f32,
    pub is_flicker_suppressed: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_optical_roi_diff(
    curr_y: &[u8],
    prev_y: &[u8],
    bg_mask: &mut [u8],
    w: usize,
    h: usize,
    learn_static_mask: bool,
    luma_delta_hist: &mut [f32; OPTICAL_FLICKER_HISTORY],
    hist_head: &mut usize,
    hist_count: &mut usize,
    dt_ms: f32,
) -> OpticalRoiEvalResult {
    if w == 0 || h == 0 || w > OPTICAL_ROI_MAX_W || h > OPTICAL_ROI_MAX_H {
        return OpticalRoiEvalResult::default();
    }
    let len = w * h;
    if curr_y.len() < len || prev_y.len() < len || bg_mask.len() < len {
        return OpticalRoiEvalResult::default();
    }

    let mut curr_sum = 0.0f32;
    let mut prev_sum = 0.0f32;
    let mut edge_sum = 0.0f32;

    for r in 0..h {
        let row_off = r * w;
        for c in 0..w {
            let p = row_off + c;
            let cur = curr_y[p] as i32;
            curr_sum += cur as f32;
            prev_sum += prev_y[p] as f32;
            let dx = if c > 0 { (cur - curr_y[p - 1] as i32).abs() } else { 0 };
            let dy = if r > 0 { (cur - curr_y[p - w] as i32).abs() } else { 0 };
            let edge = dx + dy;
            if r > 0 && c > 0 {
                edge_sum += edge as f32;
            }
            if learn_static_mask && edge >= 28 {
                let val = edge.min(255) as u8;
                bg_mask[p] = bg_mask[p].max(val);
                if c > 0 {
                    bg_mask[p - 1] = bg_mask[p - 1].max(val);
                }
                if c + 1 < w {
                    bg_mask[p + 1] = bg_mask[p + 1].max(val);
                }
                if r > 0 {
                    bg_mask[p - w] = bg_mask[p - w].max(val);
                }
                if r + 1 < h {
                    bg_mask[p + w] = bg_mask[p + w].max(val);
                }
            }
        }
    }

    let curr_mean = curr_sum / (len as f32);
    let prev_mean = prev_sum / (len as f32);
    let edge_denom = if w > 1 && h > 1 {
        ((w - 1) * (h - 1)) as f32
    } else {
        len as f32
    };
    let edge_contrast = flush_denormal(edge_sum / edge_denom);

    let mut row_signed = [0.0f32; OPTICAL_ROI_MAX_H];
    for (r, row_s) in row_signed.iter_mut().enumerate().take(h) {
        let row_off = r * w;
        let mut s_sum = 0i32;
        for c in 0..w {
            let p = row_off + c;
            s_sum += curr_y[p] as i32 - prev_y[p] as i32;
        }
        *row_s = s_sum as f32 / (w as f32);
    }
    let median_signed_delta = {
        let mut sort_buf = row_signed;
        for i in 1..h {
            let key = sort_buf[i];
            let mut j = i;
            while j > 0 && sort_buf[j - 1] > key {
                sort_buf[j] = sort_buf[j - 1];
                j -= 1;
            }
            sort_buf[j] = key;
        }
        let mid = h / 2;
        if (h & 1) == 1 {
            sort_buf[mid]
        } else {
            0.5 * (sort_buf[mid - 1] + sort_buf[mid])
        }
    };
    let median_delta_round = median_signed_delta.round() as i32;

    let global_delta = curr_mean - prev_mean;
    let h_idx = *hist_head % OPTICAL_FLICKER_HISTORY;
    luma_delta_hist[h_idx] = if global_delta.is_finite() { global_delta } else { 0.0 };
    *hist_head = (h_idx + 1) % OPTICAL_FLICKER_HISTORY;
    if *hist_count < OPTICAL_FLICKER_HISTORY {
        *hist_count += 1;
    }
    let active = (*hist_count).min(OPTICAL_FLICKER_HISTORY);

    let mut sign_flips = 0usize;
    if active >= 2 {
        let first_pos = (*hist_head + OPTICAL_FLICKER_HISTORY - active) % OPTICAL_FLICKER_HISTORY;
        let mut prev_d = luma_delta_hist[first_pos];
        for idx in 1..active {
            let pos = (*hist_head + OPTICAL_FLICKER_HISTORY - active + idx) % OPTICAL_FLICKER_HISTORY;
            let cur_d = luma_delta_hist[pos];
            if prev_d * cur_d < -16.0 {
                sign_flips += 1;
            }
            prev_d = cur_d;
        }
    }

    let mut row_avgs = [0.0f32; OPTICAL_ROI_MAX_H];
    let mut peak_row = 0.0f32;
    let mut second_row = 0.0f32;
    let mut mean_row = 0.0f32;
    let mut total_centered = 0.0f32;

    for (r, row_avg_slot) in row_avgs.iter_mut().enumerate().take(h) {
        let row_off = r * w;
        let mut row_acc = 0.0f32;
        for c in 0..w {
            let p = row_off + c;
            let d = (curr_y[p] as i32 - prev_y[p] as i32) - median_delta_round;
            let mut mag = d.abs() as f32;
            if bg_mask[p] >= 28 {
                mag *= 0.25;
            }
            row_acc += mag;
        }
        total_centered += row_acc;
        let r_avg = row_acc / (w as f32);
        *row_avg_slot = r_avg;
        mean_row += r_avg;
        if r_avg > peak_row {
            second_row = peak_row;
            peak_row = r_avg;
        } else if r_avg > second_row {
            second_row = r_avg;
        }
    }
    mean_row /= h as f32;
    let raw_diff_energy = flush_denormal(total_centered / (len as f32));

    let mut broad_rows = 0usize;
    if peak_row > 1.0 {
        let thresh = 0.45 * peak_row;
        for &r_avg in row_avgs.iter().take(h) {
            if r_avg >= thresh {
                broad_rows += 1;
            }
        }
    }
    let top2 = 0.65 * peak_row + 0.35 * second_row;
    let raw_streak = flush_denormal((top2 - mean_row * 0.38).max(0.0));
    let _safe_dt = if dt_ms.is_finite() && dt_ms > 0.0 { dt_ms } else { 33.333 };
    let flicker_ratio = flush_denormal(
        (global_delta.abs() / (global_delta.abs() + raw_streak + 1e-4)).clamp(0.0, 1.0),
    );

    let broad_band = peak_row > 1.0 && broad_rows * 3 > h;
    let is_ac_oscillation = sign_flips >= 3;
    let is_flicker_suppressed = (is_ac_oscillation && (broad_band || raw_streak < 12.0))
        || (global_delta.abs() >= 10.0 && raw_streak < 6.0);
    let streak_energy = if is_flicker_suppressed { 0.0 } else { raw_streak };

    OpticalRoiEvalResult {
        streak_energy,
        raw_diff_energy,
        mean_luma: flush_denormal(curr_mean),
        edge_contrast,
        flicker_ratio,
        is_flicker_suppressed,
    }
}

// ============================================================================
// [SIG-03] 80 Hz High-Pass Wind Filter + 2s Idle Adaptive Noise Floor Gate
// ============================================================================
pub const WIND_HPF_DEFAULT_CUTOFF_HZ: f32 = 80.0;

#[derive(Clone, Copy, Debug)]
pub struct WindHighPassBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    pub z1: f32,
    pub z2: f32,
}

impl WindHighPassBiquad {
    pub fn new(sample_rate: f32, cutoff_hz: f32) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate >= 1000.0 {
            sample_rate
        } else {
            16_000.0
        };
        let max_fc = 0.45 * sr;
        let fc = if cutoff_hz.is_finite() && cutoff_hz >= 1.0 {
            cutoff_hz.min(max_fc)
        } else {
            WIND_HPF_DEFAULT_CUTOFF_HZ.min(max_fc)
        };
        let w0 = TAU * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * std::f32::consts::FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = (-(1.0 + cos_w0)) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> f32 {
        if !self.z1.is_finite() || !self.z2.is_finite() {
            self.z1 = 0.0;
            self.z2 = 0.0;
        }
        let x = if sample.is_finite() { sample } else { 0.0 };
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal(self.b2 * x - self.a2 * y);
        if y.is_finite() {
            flush_denormal(y)
        } else {
            self.z1 = 0.0;
            self.z2 = 0.0;
            0.0
        }
    }
}

pub fn highpass_wind_filter_in_place(
    samples: &mut [f32],
    sample_rate: f32,
    cutoff_hz: f32,
    z1: &mut f32,
    z2: &mut f32,
) {
    let mut biquad = WindHighPassBiquad::new(sample_rate, cutoff_hz);
    biquad.z1 = if z1.is_finite() { flush_denormal(*z1) } else { 0.0 };
    biquad.z2 = if z2.is_finite() { flush_denormal(*z2) } else { 0.0 };
    for s in samples.iter_mut() {
        *s = biquad.process_sample(*s);
    }
    *z1 = biquad.z1;
    *z2 = biquad.z2;
}

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveNoiseFloorGate {
    calib_frames: usize,
    samples_seen: usize,
    mean: f32,
    dev_ema: f32,
}

impl AdaptiveNoiseFloorGate {
    pub const fn new(calib_frames: usize) -> Self {
        let safe_calib = if calib_frames > 0 { calib_frames } else { 200 };
        Self {
            calib_frames: safe_calib,
            samples_seen: 0,
            mean: 0.0,
            dev_ema: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.samples_seen = 0;
        self.mean = 0.0;
        self.dev_ema = 0.0;
    }

    #[inline]
    pub fn threshold(&self) -> f32 {
        if self.samples_seen == 0 {
            0.0
        } else {
            flush_denormal((self.mean + 3.0 * self.dev_ema).max(0.0))
        }
    }

    pub fn observe_and_gate(&mut self, energy: f32) -> f32 {
        let e = if energy.is_finite() && energy > 0.0 {
            flush_denormal(energy)
        } else {
            0.0
        };
        let cur_thresh = self.threshold();
        let is_transient_spike = self.samples_seen >= 25 && e > (cur_thresh * 2.5 + 0.05);
        if !is_transient_spike {
            if self.samples_seen < self.calib_frames {
                let n = (self.samples_seen + 1) as f32;
                let delta = e - self.mean;
                self.mean = flush_denormal(self.mean + delta / n);
                let dev = (e - self.mean).abs();
                self.dev_ema = flush_denormal(self.dev_ema + (dev - self.dev_ema) / n);
                self.samples_seen += 1;
            } else if e <= cur_thresh * 1.5 + 0.01 {
                self.mean = flush_denormal(self.mean + 0.02 * (e - self.mean));
                let dev = (e - self.mean).abs();
                self.dev_ema = flush_denormal(self.dev_ema + 0.02 * (dev - self.dev_ema));
            }
        }
        let gated = (e - self.threshold()).max(0.0);
        flush_denormal(gated)
    }
}

// ============================================================================
// [SIG-11] Multi-Angle 5-Slope Slant-Stack (Radon) Rope Detector + 3-Frame Diff
// ============================================================================
pub const RADON_SLOPES: [i32; 5] = [-2, -1, 0, 1, 2];
pub const RADON_SLOPE_DIVISOR: i32 = 8;
pub const KALMAN_STATE_FLOATS: usize = 8;
pub const SUPERFLUX_OUT_FLOATS: usize = 4;

#[derive(Clone, Copy, Debug, Default)]
pub struct OpticalRoiRadonResult {
    pub streak_energy: f32,
    pub raw_diff_energy: f32,
    pub mean_luma: f32,
    pub edge_contrast: f32,
    pub flicker_ratio: f32,
    pub is_flicker_suppressed: bool,
    pub is_broad_band: bool,
    pub best_slope: i32,
}

fn median_row_signed_delta(curr_y: &[u8], ref_y: &[u8], w: usize, h: usize) -> i32 {
    let mut sort_buf = [0.0f32; OPTICAL_ROI_MAX_H];
    for (r, slot) in sort_buf.iter_mut().enumerate().take(h) {
        let row_off = r * w;
        let mut s_sum = 0i32;
        for c in 0..w {
            let p = row_off + c;
            s_sum += curr_y[p] as i32 - ref_y[p] as i32;
        }
        *slot = s_sum as f32 / (w as f32);
    }
    for i in 1..h {
        let key = sort_buf[i];
        let mut j = i;
        while j > 0 && sort_buf[j - 1] > key {
            sort_buf[j] = sort_buf[j - 1];
            j -= 1;
        }
        sort_buf[j] = key;
    }
    let mid = h / 2;
    let med = if (h & 1) == 1 {
        sort_buf[mid]
    } else {
        0.5 * (sort_buf[mid - 1] + sort_buf[mid])
    };
    if med.is_finite() {
        med.round() as i32
    } else {
        0
    }
}

/// Zero-GC stack-allocated 5-slope Radon slant-stack (`m in {-2,-1,0,1,2}`) + optional 3-frame min-diff
/// for detecting angled Criss-Cross / EB / Side-Swing ropes while rejecting AC flicker & grout jitter.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_optical_roi_radon_3frame(
    curr_y: &[u8],
    prev_y: &[u8],
    prev2_y: &[u8],
    bg_mask: &mut [u8],
    w: usize,
    h: usize,
    learn_static_mask: bool,
    use_3frame: bool,
    luma_delta_hist: &mut [f32; OPTICAL_FLICKER_HISTORY],
    hist_head: &mut usize,
    hist_count: &mut usize,
    dt_ms: f32,
) -> OpticalRoiRadonResult {
    if w == 0 || h == 0 || w > OPTICAL_ROI_MAX_W || h > OPTICAL_ROI_MAX_H {
        return OpticalRoiRadonResult::default();
    }
    let len = w * h;
    if curr_y.len() < len || prev_y.len() < len || bg_mask.len() < len {
        return OpticalRoiRadonResult::default();
    }
    let eff_3frame = use_3frame && prev2_y.len() >= len;

    let mut curr_sum = 0.0f32;
    let mut prev_sum = 0.0f32;
    let mut edge_sum = 0.0f32;

    for r in 0..h {
        let row_off = r * w;
        for c in 0..w {
            let p = row_off + c;
            let cur = curr_y[p] as i32;
            curr_sum += cur as f32;
            prev_sum += prev_y[p] as f32;
            let dx = if c > 0 { (cur - curr_y[p - 1] as i32).abs() } else { 0 };
            let dy = if r > 0 { (cur - curr_y[p - w] as i32).abs() } else { 0 };
            let edge = dx + dy;
            if r > 0 && c > 0 {
                edge_sum += edge as f32;
            }
            if learn_static_mask && edge >= 28 {
                let val = edge.min(255) as u8;
                bg_mask[p] = bg_mask[p].max(val);
                if c > 0 {
                    bg_mask[p - 1] = bg_mask[p - 1].max(val);
                }
                if c + 1 < w {
                    bg_mask[p + 1] = bg_mask[p + 1].max(val);
                }
                if r > 0 {
                    bg_mask[p - w] = bg_mask[p - w].max(val);
                }
                if r + 1 < h {
                    bg_mask[p + w] = bg_mask[p + w].max(val);
                }
            }
        }
    }

    let curr_mean = curr_sum / (len as f32);
    let prev_mean = prev_sum / (len as f32);
    let edge_denom = if w > 1 && h > 1 {
        ((w - 1) * (h - 1)) as f32
    } else {
        len as f32
    };
    let edge_contrast = flush_denormal(edge_sum / edge_denom);

    let median_delta1_round = median_row_signed_delta(curr_y, prev_y, w, h);
    let median_delta2_round = if eff_3frame {
        median_row_signed_delta(curr_y, prev2_y, w, h)
    } else {
        0
    };

    let global_delta = curr_mean - prev_mean;
    let h_idx = *hist_head % OPTICAL_FLICKER_HISTORY;
    luma_delta_hist[h_idx] = if global_delta.is_finite() { global_delta } else { 0.0 };
    *hist_head = (h_idx + 1) % OPTICAL_FLICKER_HISTORY;
    if *hist_count < OPTICAL_FLICKER_HISTORY {
        *hist_count += 1;
    }
    let active = (*hist_count).min(OPTICAL_FLICKER_HISTORY);

    let mut sign_flips = 0usize;
    if active >= 2 {
        let first_pos = (*hist_head + OPTICAL_FLICKER_HISTORY - active) % OPTICAL_FLICKER_HISTORY;
        let mut prev_d = luma_delta_hist[first_pos];
        for idx in 1..active {
            let pos = (*hist_head + OPTICAL_FLICKER_HISTORY - active + idx) % OPTICAL_FLICKER_HISTORY;
            let cur_d = luma_delta_hist[pos];
            if prev_d * cur_d < -16.0 {
                sign_flips += 1;
            }
            prev_d = cur_d;
        }
    }

    let mut diff_map = [0.0f32; OPTICAL_ROI_MAX_BYTES];
    let mut total_centered = 0.0f32;
    for p in 0..len {
        let cur_i = curr_y[p] as i32;
        let d1 = ((cur_i - prev_y[p] as i32) - median_delta1_round).abs();
        let mut mag = if eff_3frame {
            let d2 = ((cur_i - prev2_y[p] as i32) - median_delta2_round).abs();
            d1.min(d2) as f32
        } else {
            d1 as f32
        };
        if bg_mask[p] >= 28 {
            mag *= 0.25;
        }
        diff_map[p] = mag;
        total_centered += mag;
    }
    let raw_diff_energy = flush_denormal(total_centered / (len as f32));

    let half_w = (w / 2) as i32;
    let min_valid_cols = (w / 2).max(1);
    let mut line_avgs = [0.0f32; OPTICAL_ROI_MAX_H];
    let mut best_raw_streak = 0.0f32;
    let mut best_slope = 0i32;
    let mut best_peak_line = 0.0f32;
    let mut best_broad_rows = 0usize;
    let mut best_valid_rows = 0usize;

    for &slope in &RADON_SLOPES {
        let mut peak_line = 0.0f32;
        let mut second_line = 0.0f32;
        let mut mean_line = 0.0f32;
        let mut valid_rows = 0usize;

        for r0 in 0..h {
            let mut line_sum = 0.0f32;
            let mut valid_cols = 0usize;
            for c in 0..w {
                let rr = r0 as i32 + (slope * (c as i32 - half_w)) / RADON_SLOPE_DIVISOR;
                if rr >= 0 && (rr as usize) < h {
                    line_sum += diff_map[(rr as usize) * w + c];
                    valid_cols += 1;
                }
            }
            if valid_cols >= min_valid_cols {
                let avg = line_sum / (valid_cols as f32);
                line_avgs[valid_rows] = avg;
                valid_rows += 1;
                mean_line += avg;
                if avg > peak_line {
                    second_line = peak_line;
                    peak_line = avg;
                } else if avg > second_line {
                    second_line = avg;
                }
            }
        }

        if valid_rows == 0 {
            continue;
        }
        mean_line /= valid_rows as f32;
        let top2 = 0.65 * peak_line + 0.35 * second_line;
        let slope_streak = flush_denormal((top2 - mean_line * 0.38).max(0.0));

        let mut broad_rows = 0usize;
        if peak_line > 1.0 {
            let thresh = 0.45 * peak_line;
            for &avg in line_avgs.iter().take(valid_rows) {
                if avg >= thresh {
                    broad_rows += 1;
                }
            }
        }

        if slope_streak > best_raw_streak || (best_valid_rows == 0 && slope == 0) {
            best_raw_streak = slope_streak;
            best_slope = if slope_streak > 0.0 { slope } else { 0 };
            best_peak_line = peak_line;
            best_broad_rows = broad_rows;
            best_valid_rows = valid_rows;
        }
    }

    let _safe_dt = if dt_ms.is_finite() && dt_ms > 0.0 { dt_ms } else { 33.333 };
    let flicker_ratio = flush_denormal(
        (global_delta.abs() / (global_delta.abs() + best_raw_streak + 1e-4)).clamp(0.0, 1.0),
    );
    let broad_band =
        best_peak_line > 1.0 && best_valid_rows > 0 && best_broad_rows * 100 > best_valid_rows * 45;
    let is_ac_oscillation = sign_flips >= 3;
    let is_flicker_suppressed = (is_ac_oscillation && (broad_band || best_raw_streak < 12.0))
        || (global_delta.abs() >= 10.0 && best_raw_streak < 6.0);
    let streak_energy = if is_flicker_suppressed {
        0.0
    } else if broad_band {
        flush_denormal(best_raw_streak * 0.15)
    } else {
        best_raw_streak
    };

    OpticalRoiRadonResult {
        streak_energy,
        raw_diff_energy,
        mean_luma: flush_denormal(curr_mean),
        edge_contrast,
        flicker_ratio,
        is_flicker_suppressed,
        is_broad_band: broad_band,
        best_slope: if is_flicker_suppressed { 0 } else { best_slope },
    }
}

// ============================================================================
// [CAM-06] Fast Single-Pass Fused YUV420 -> (Packed Y + ARGB8888) Converter
// ============================================================================
#[inline]
fn bt601_yuv_to_argb_pixel(y_u8: u8, r_chr: i32, g_chr: i32, b_chr: i32) -> u32 {
    let c = (y_u8 as i32 - 16).max(0);
    let c298 = 298 * c;
    let r = ((c298 + r_chr + 128) >> 8).clamp(0, 255) as u32;
    let g = ((c298 + g_chr + 128) >> 8).clamp(0, 255) as u32;
    let b = ((c298 + b_chr + 128) >> 8).clamp(0, 255) as u32;
    0xFF00_0000u32 | (r << 16) | (g << 8) | b
}

/// Fused single-pass YUV420_888 -> contiguous Y plane + ARGB8888 pixel buffer.
/// Processes 2 horizontal luma pixels per chroma lookup for ARM64 NEON auto-vectorization.
#[allow(clippy::too_many_arguments)]
pub fn yuv420_to_y_and_argb(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    y_row_stride: usize,
    uv_row_stride: usize,
    uv_pixel_stride: usize,
    width: usize,
    height: usize,
    out_y: &mut [u8],
    out_argb: &mut [u32],
) -> bool {
    if width == 0 || height == 0 || y_row_stride < width || uv_pixel_stride == 0 {
        return false;
    }
    let pixels = match width.checked_mul(height) {
        Some(v) => v,
        None => return false,
    };
    if out_y.len() < pixels || out_argb.len() < pixels {
        return false;
    }
    let max_y_idx = match (height - 1)
        .checked_mul(y_row_stride)
        .and_then(|v| v.checked_add(width - 1))
    {
        Some(v) => v,
        None => return false,
    };
    if max_y_idx >= y_plane.len() {
        return false;
    }
    let uv_rows = height / 2 + (height & 1);
    let uv_cols = width / 2 + (width & 1);
    let max_uv_idx = match (uv_rows - 1)
        .checked_mul(uv_row_stride)
        .and_then(|row_off| {
            (uv_cols - 1)
                .checked_mul(uv_pixel_stride)
                .and_then(|col_off| row_off.checked_add(col_off))
        }) {
        Some(v) => v,
        None => return false,
    };
    if max_uv_idx >= u_plane.len() || max_uv_idx >= v_plane.len() {
        return false;
    }

    for row in 0..height {
        let y_row_off = row * y_row_stride;
        let uv_row_off = (row >> 1) * uv_row_stride;
        let dst_row_off = row * width;

        let mut col = 0usize;
        while col + 1 < width {
            let uv_idx = uv_row_off + (col >> 1) * uv_pixel_stride;
            let d = u_plane[uv_idx] as i32 - 128;
            let e = v_plane[uv_idx] as i32 - 128;
            let r_chr = 409 * e;
            let g_chr = -100 * d - 208 * e;
            let b_chr = 516 * d;

            let y0 = y_plane[y_row_off + col];
            let y1 = y_plane[y_row_off + col + 1];
            out_y[dst_row_off + col] = y0;
            out_y[dst_row_off + col + 1] = y1;
            out_argb[dst_row_off + col] = bt601_yuv_to_argb_pixel(y0, r_chr, g_chr, b_chr);
            out_argb[dst_row_off + col + 1] = bt601_yuv_to_argb_pixel(y1, r_chr, g_chr, b_chr);
            col += 2;
        }
        if col < width {
            let uv_idx = uv_row_off + (col >> 1) * uv_pixel_stride;
            let d = u_plane[uv_idx] as i32 - 128;
            let e = v_plane[uv_idx] as i32 - 128;
            let r_chr = 409 * e;
            let g_chr = -100 * d - 208 * e;
            let b_chr = 516 * d;

            let y0 = y_plane[y_row_off + col];
            out_y[dst_row_off + col] = y0;
            out_argb[dst_row_off + col] = bt601_yuv_to_argb_pixel(y0, r_chr, g_chr, b_chr);
        }
    }
    true
}

// ============================================================================
// [SIG-12] Dual-Path SuperFlux + Spectral Flatness (SFM) Audio Helper
// ============================================================================
#[derive(Clone, Copy, Debug, Default)]
pub struct DualPathSuperFluxResult {
    pub impact_superflux: f32,
    pub whoosh_superflux: f32,
    pub whoosh_sfm: f32,
    pub sfm_gated_whoosh: f32,
}

/// Zero-GC Dual-Path SuperFlux (vibrato-resilient max-filtered spectral flux on impact & whoosh bands)
/// plus Wiener Spectral Flatness Measure (SFM) gating to reject tonal synth/vocals and pass broadband whip.
pub fn compute_dual_path_superflux_sfm(
    curr_mag: &[f32],
    prev_mag: &[f32],
    impact_start: usize,
    impact_end: usize,
    whoosh_start: usize,
    whoosh_end: usize,
    max_filter_radius: usize,
) -> DualPathSuperFluxResult {
    let n = curr_mag.len().min(prev_mag.len());
    if n == 0 {
        return DualPathSuperFluxResult::default();
    }
    let radius = max_filter_radius.min(8);

    let imp0 = impact_start.min(n);
    let imp1 = impact_end.min(n);
    let mut impact_sf = 0.0f32;
    if imp0 < imp1 {
        for (k, &cm) in curr_mag.iter().enumerate().take(imp1).skip(imp0) {
            let lo = k.saturating_sub(radius);
            let hi = k.saturating_add(radius).min(n - 1);
            let mut ref_max = 0.0f32;
            for &pv in &prev_mag[lo..=hi] {
                let s = sanitize_flux(pv);
                if s > ref_max {
                    ref_max = s;
                }
            }
            let cur = sanitize_flux(cm);
            let diff = cur - ref_max;
            if diff > 0.0 {
                impact_sf += diff;
            }
        }
    }

    let who0 = whoosh_start.min(n);
    let who1 = whoosh_end.min(n);
    let mut whoosh_sf = 0.0f32;
    let mut whoosh_sfm = 0.0f32;
    if who0 < who1 {
        let eps = 1e-10f64;
        let mut log_sum = 0.0f64;
        let mut pow_sum = 0.0f64;
        let count = (who1 - who0) as f64;
        for (k, &cm) in curr_mag.iter().enumerate().take(who1).skip(who0) {
            let lo = k.saturating_sub(radius);
            let hi = k.saturating_add(radius).min(n - 1);
            let mut ref_max = 0.0f32;
            for &pv in &prev_mag[lo..=hi] {
                let s = sanitize_flux(pv);
                if s > ref_max {
                    ref_max = s;
                }
            }
            let cur = sanitize_flux(cm);
            let diff = cur - ref_max;
            if diff > 0.0 {
                whoosh_sf += diff;
            }
            let pwr = (cur as f64) * (cur as f64);
            pow_sum += pwr;
            log_sum += (pwr + eps).ln();
        }
        let arith_mean = pow_sum / count;
        if arith_mean > 1e-12 {
            let geom_mean = (log_sum / count).exp();
            whoosh_sfm = ((geom_mean / (arith_mean + eps)) as f32).clamp(0.0, 1.0);
        }
    }

    let impact_superflux = if impact_sf.is_finite() {
        flush_denormal(impact_sf)
    } else if impact_sf.is_infinite() && impact_sf.is_sign_positive() {
        f32::MAX
    } else {
        0.0
    };
    let whoosh_superflux = if whoosh_sf.is_finite() {
        flush_denormal(whoosh_sf)
    } else if whoosh_sf.is_infinite() && whoosh_sf.is_sign_positive() {
        f32::MAX
    } else {
        0.0
    };
    let sfm_weight = ((whoosh_sfm - 0.08) / 0.22).clamp(0.0, 1.0);
    let gated_raw = whoosh_superflux * sfm_weight;
    let sfm_gated_whoosh = if gated_raw.is_finite() {
        flush_denormal(gated_raw)
    } else {
        0.0
    };

    DualPathSuperFluxResult {
        impact_superflux,
        whoosh_superflux,
        whoosh_sfm: flush_denormal(whoosh_sfm),
        sfm_gated_whoosh,
    }
}

// ============================================================================
// [UI-15] Zero-GC Sparse Lucas-Kanade 2D Optical Flow Point Tracker
// ============================================================================
pub const SPARSE_LK_DEFAULT_WIN_RADIUS: usize = 4;
pub const SPARSE_LK_DEFAULT_MAX_ITERS: usize = 5;
pub const SPARSE_LK_MAX_WIN_RADIUS: usize = 12;
pub const SPARSE_LK_MAX_ITERS: usize = 5;
pub const SPARSE_LK_CHUNK_POINTS: usize = 64;

#[inline]
fn sample_bilinear_u8(img: &[u8], width: usize, height: usize, x: f32, y: f32) -> f32 {
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);
    let x0 = (cx.floor() as usize).min(width - 1);
    let y0 = (cy.floor() as usize).min(height - 1);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = (cx - x0 as f32).clamp(0.0, 1.0);
    let fy = (cy - y0 as f32).clamp(0.0, 1.0);

    let r0 = y0 * width;
    let r1 = y1 * width;
    let i00 = img[r0 + x0] as f32;
    let i10 = img[r0 + x1] as f32;
    let i01 = img[r1 + x0] as f32;
    let i11 = img[r1 + x1] as f32;

    let top = i00 + fx * (i10 - i00);
    let bot = i01 + fx * (i11 - i01);
    top + fy * (bot - top)
}

/// Zero-GC sparse Lucas-Kanade optical flow point tracker using a 2x2 structure tensor
/// (central spatial gradients + temporal intensity difference, determinant and minimum
/// eigenvalue flat-patch rejection, and bounded Gauss-Newton iterations).
#[allow(clippy::too_many_arguments)]
pub fn sparse_lk_track_points(
    prev_y: &[u8],
    curr_y: &[u8],
    width: usize,
    height: usize,
    pts_xy: &[f32],
    out_xy: &mut [f32],
    out_status: &mut [f32],
    win_radius: usize,
    max_iters: usize,
) -> usize {
    if width < 3 || height < 3 {
        return 0;
    }
    let frame_len = match width.checked_mul(height) {
        Some(v) => v,
        None => return 0,
    };
    if prev_y.len() < frame_len || curr_y.len() < frame_len {
        return 0;
    }
    let num_pts = (pts_xy.len() / 2)
        .min(out_xy.len() / 2)
        .min(out_status.len());
    if num_pts == 0 {
        return 0;
    }

    let r = if win_radius == 0 {
        SPARSE_LK_DEFAULT_WIN_RADIUS
    } else {
        win_radius.min(SPARSE_LK_MAX_WIN_RADIUS)
    };
    let iters = if max_iters == 0 {
        SPARSE_LK_DEFAULT_MAX_ITERS
    } else {
        max_iters.min(SPARSE_LK_MAX_ITERS)
    };
    let margin = (r + 1) as f32;
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    if max_x <= 2.0 * margin || max_y <= 2.0 * margin {
        for p in 0..num_pts {
            let px = pts_xy[2 * p];
            let py = pts_xy[2 * p + 1];
            out_xy[2 * p] = if px.is_finite() { px } else { 0.0 };
            out_xy[2 * p + 1] = if py.is_finite() { py } else { 0.0 };
            out_status[p] = 0.0;
        }
        return 0;
    }

    let win_side = 2 * r + 1;
    let win_area = (win_side * win_side) as f32;
    let max_disp = (r as f32) * 3.0 + 4.0;
    let r_i = r as isize;
    let r_f = r as f32;
    let mut tracked = 0usize;

    for p in 0..num_pts {
        let px = pts_xy[2 * p];
        let py = pts_xy[2 * p + 1];
        out_xy[2 * p] = if px.is_finite() { px } else { 0.0 };
        out_xy[2 * p + 1] = if py.is_finite() { py } else { 0.0 };
        out_status[p] = 0.0;

        if !px.is_finite()
            || !py.is_finite()
            || px < margin
            || py < margin
            || px > max_x - margin
            || py > max_y - margin
        {
            continue;
        }

        let mut gxx = 0.0f32;
        let mut gxy = 0.0f32;
        let mut gyy = 0.0f32;
        for dy in -r_i..=r_i {
            let sy = py + dy as f32;
            for dx in -r_i..=r_i {
                let sx = px + dx as f32;
                let ix = 0.5
                    * (sample_bilinear_u8(prev_y, width, height, sx + 1.0, sy)
                        - sample_bilinear_u8(prev_y, width, height, sx - 1.0, sy));
                let iy = 0.5
                    * (sample_bilinear_u8(prev_y, width, height, sx, sy + 1.0)
                        - sample_bilinear_u8(prev_y, width, height, sx, sy - 1.0));
                gxx += ix * ix;
                gxy += ix * iy;
                gyy += iy * iy;
            }
        }

        let trace = gxx + gyy;
        let det = gxx * gyy - gxy * gxy;
        let diff_diag = gxx - gyy;
        let disc = (diff_diag * diff_diag + 4.0 * gxy * gxy).max(0.0).sqrt();
        let min_eig = 0.5 * (trace - disc);
        if !det.is_finite()
            || det < 1e-3
            || !min_eig.is_finite()
            || (min_eig / win_area) < 1.0
        {
            continue;
        }

        let mut vx = 0.0f32;
        let mut vy = 0.0f32;
        let mut valid = true;

        for _ in 0..iters {
            let cx = px + vx;
            let cy = py + vy;
            if cx < r_f || cy < r_f || cx > max_x - r_f || cy > max_y - r_f {
                valid = false;
                break;
            }
            let mut bx = 0.0f32;
            let mut by = 0.0f32;
            for dy in -r_i..=r_i {
                let sy = py + dy as f32;
                let cy_s = sy + vy;
                for dx in -r_i..=r_i {
                    let sx = px + dx as f32;
                    let i_prev = sample_bilinear_u8(prev_y, width, height, sx, sy);
                    let ix = 0.5
                        * (sample_bilinear_u8(prev_y, width, height, sx + 1.0, sy)
                            - sample_bilinear_u8(prev_y, width, height, sx - 1.0, sy));
                    let iy = 0.5
                        * (sample_bilinear_u8(prev_y, width, height, sx, sy + 1.0)
                            - sample_bilinear_u8(prev_y, width, height, sx, sy - 1.0));
                    let i_curr = sample_bilinear_u8(curr_y, width, height, sx + vx, cy_s);
                    let it = i_curr - i_prev;
                    bx += ix * it;
                    by += iy * it;
                }
            }
            let dvx = -(gyy * bx - gxy * by) / det;
            let dvy = -(-gxy * bx + gxx * by) / det;
            if !dvx.is_finite() || !dvy.is_finite() {
                valid = false;
                break;
            }
            vx += dvx;
            vy += dvy;
            if vx.abs() > max_disp || vy.abs() > max_disp {
                valid = false;
                break;
            }
            if dvx * dvx + dvy * dvy < 1e-4 {
                break;
            }
        }

        let nx = px + vx;
        let ny = py + vy;
        if valid
            && nx.is_finite()
            && ny.is_finite()
            && nx >= r_f
            && nx <= max_x - r_f
            && ny >= r_f
            && ny <= max_y - r_f
        {
            let mut sad = 0.0f32;
            for dy in -r_i..=r_i {
                let sy = py + dy as f32;
                let cy_s = ny + dy as f32;
                for dx in -r_i..=r_i {
                    let sx = px + dx as f32;
                    let cx_s = nx + dx as f32;
                    let i_prev = sample_bilinear_u8(prev_y, width, height, sx, sy);
                    let i_curr = sample_bilinear_u8(curr_y, width, height, cx_s, cy_s);
                    sad += (i_curr - i_prev).abs();
                }
            }
            if (sad / win_area) <= 45.0 {
                out_xy[2 * p] = flush_denormal(nx);
                out_xy[2 * p + 1] = flush_denormal(ny);
                out_status[p] = 1.0;
                tracked += 1;
            }
        }
    }
    tracked
}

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
const MINIVAR_POOL_STACK_CAP: usize = 256;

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
        input.strong_eyes_positive_shield.clamp(0.0, 1.0)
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
// Wave 2 Unification: Unified Radix-2 FFT, Ref3 Ears 64-Mel STFT & Ref2 Eyes
// ============================================================================

const REF3_AUDIO_SR: usize = 16000;
const REF3_N_FFT: usize = 512;
const REF3_HOP: usize = 256;
const REF3_N_MELS: usize = 64;
const REF3_SPEC_TIME_BINS: usize = 64;
const REF3_SPEC_LEN: usize = 2 * REF3_N_MELS * REF3_SPEC_TIME_BINS;
const REF3_MUTE_RMS_DB_FLOOR: f32 = -45.0;

// 2nd-order Butterworth 60 Hz high-pass filter at 16 kHz (matches scipy.signal.butter(2, 60/8000, 'highpass', output='sos'))
const REF3_HPF_B0: f32 = 0.9834772;
const REF3_HPF_B1: f32 = -1.9669544;
const REF3_HPF_B2: f32 = 0.9834772;
const REF3_HPF_A1: f32 = -1.9666814;
const REF3_HPF_A2: f32 = 0.9672274;

/// Iterative Cooley-Tukey Radix-2 FFT in-place (Zero-GC, power-of-two `n` in `[2, 16384]`).
/// Single source of truth replacing duplicate FFT implementations in `MiniVarPanel.kt` and `StftAudioEngine.kt`.
pub fn fft_radix2_in_place(re: &mut [f32], im: &mut [f32]) -> bool {
    let n = re.len();
    if !(2..=16384).contains(&n) || n != im.len() || (n & (n - 1)) != 0 {
        return false;
    }
    let mut j: usize = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len: usize = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / (len as f64);
        let w_len_re = ang.cos() as f32;
        let w_len_im = ang.sin() as f32;
        let half = len >> 1;
        let mut i: usize = 0;
        while i < n {
            let mut w_re: f32 = 1.0;
            let mut w_im: f32 = 0.0;
            for k in 0..half {
                let u_idx = i + k;
                let v_idx = u_idx + half;
                let u_re = re[u_idx];
                let u_im = im[u_idx];
                let v_re = re[v_idx] * w_re - im[v_idx] * w_im;
                let v_im = re[v_idx] * w_im + im[v_idx] * w_re;
                re[u_idx] = u_re + v_re;
                im[u_idx] = u_im + v_im;
                re[v_idx] = u_re - v_re;
                im[v_idx] = u_im - v_im;
                let next_w_re = w_re * w_len_re - w_im * w_len_im;
                w_im = w_re * w_len_im + w_im * w_len_re;
                w_re = next_w_re;
            }
            i += len;
        }
        len <<= 1;
    }
    true
}

fn sorted_percentile_linear(vals: &[f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut buf: Vec<f32> = vals
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    buf.sort_by(|a, b| a.total_cmp(b));
    let n = buf.len();
    if n == 1 {
        return buf[0];
    }
    let pos = (q.clamp(0.0, 1.0)) * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = (pos - lo as f64) as f32;
    buf[lo] * (1.0 - frac) + buf[hi] * frac
}

/// Computes Ref3 Ears dual-channel `[2, 64, 64]` (Log-Mel + Percussive Temporal Flux) spectrogram
/// and returns `percussive_ratio = p90(flux) / (median(log_mel) + 1e-4)`.
///
/// Exact cross-language parity between `MiniVarPanel.computeLogMel2Ch` (`apply_hpf=true, pad_short_clips=true`)
/// and `jgt_referee3_audio_whip._compute_dual_spec` (`apply_hpf=false, pad_short_clips=false`).
pub fn compute_ref3_log_mel_2ch(
    pcm: &[f32],
    apply_hpf: bool,
    pad_short_clips: bool,
    out_spec: &mut [f32],
) -> f32 {
    if out_spec.len() < REF3_SPEC_LEN {
        return 0.0;
    }
    for v in &mut out_spec[..REF3_SPEC_LEN] {
        *v = 0.0;
    }
    let safe_len = pcm.len();
    if safe_len == 0 {
        return 0.0;
    }

    // 1. Optional 2nd-order Butterworth 60 Hz HPF (Direct Form II Transposed)
    let mut sig = vec![0.0f32; safe_len];
    if apply_hpf {
        let mut z1 = 0.0f32;
        let mut z2 = 0.0f32;
        for i in 0..safe_len {
            let raw = pcm[i];
            let x = if raw.is_finite() { raw.clamp(-1.0, 1.0) } else { 0.0 };
            let y = REF3_HPF_B0 * x + z1;
            z1 = REF3_HPF_B1 * x - REF3_HPF_A1 * y + z2;
            z2 = REF3_HPF_B2 * x - REF3_HPF_A2 * y;
            sig[i] = y;
        }
    } else {
        for i in 0..safe_len {
            let raw = pcm[i];
            sig[i] = if raw.is_finite() { raw.clamp(-1.0, 1.0) } else { 0.0 };
        }
    }

    // 2. Deterministic Hann(512) window & cached 64-Mel triangular filterbank [64, 257]
    let n_bins = REF3_N_FFT / 2 + 1;
    static REF3_HANN: std::sync::OnceLock<[f32; REF3_N_FFT]> = std::sync::OnceLock::new();
    let hann = REF3_HANN.get_or_init(|| {
        let mut arr = [0.0f32; REF3_N_FFT];
        for (i, h) in arr.iter_mut().enumerate() {
            *h = (0.5 * (1.0 - (2.0 * std::f64::consts::PI * (i as f64) / ((REF3_N_FFT - 1) as f64)).cos())) as f32;
        }
        arr
    });
    static REF3_MEL_FB: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let mel_fb = REF3_MEL_FB.get_or_init(|| {
        let nyq = (REF3_AUDIO_SR as f64) * 0.5;
        let mel_low = 2595.0 * (1.0 + 60.0 / 700.0_f64).log10();
        let mel_high = 2595.0 * (1.0 + nyq / 700.0_f64).log10();
        let mut hz_pts = [0.0f64; REF3_N_MELS + 2];
        for (m, pt) in hz_pts.iter_mut().enumerate() {
            let mel = mel_low + (mel_high - mel_low) * (m as f64) / ((REF3_N_MELS + 1) as f64);
            *pt = 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0);
        }
        let mut fb = vec![0.0f32; REF3_N_MELS * n_bins];
        for m in 0..REF3_N_MELS {
            let f_l = hz_pts[m];
            let f_c = hz_pts[m + 1];
            let f_r = hz_pts[m + 2];
            let denom_l = (f_c - f_l).max(1e-6);
            let denom_r = (f_r - f_c).max(1e-6);
            let row_off = m * n_bins;
            for k in 0..n_bins {
                let freq = nyq * (k as f64) / ((n_bins - 1) as f64);
                let up = (freq - f_l) / denom_l;
                let down = (f_r - freq) / denom_r;
                fb[row_off + k] = up.min(down).max(0.0) as f32;
            }
        }
        fb
    });

    // 3. STFT power spectrum + Mel projection + log1p(1000 * mel)
    let raw_frames = if safe_len >= REF3_N_FFT {
        (safe_len - REF3_N_FFT) / REF3_HOP + 1
    } else {
        1
    };
    let mut raw_mel = vec![0.0f32; REF3_N_MELS * raw_frames];
    let mut re_buf = [0.0f32; REF3_N_FFT];
    let mut im_buf = [0.0f32; REF3_N_FFT];
    let mut power_spec = [0.0f32; REF3_N_FFT / 2 + 1];
    let inv_nfft = 1.0 / (REF3_N_FFT as f32);

    for t in 0..raw_frames {
        let base = t * REF3_HOP;
        for i in 0..REF3_N_FFT {
            let s = if base + i < safe_len { sig[base + i] } else { 0.0 };
            re_buf[i] = s * hann[i];
            im_buf[i] = 0.0;
        }
        fft_radix2_in_place(&mut re_buf, &mut im_buf);
        for k in 0..n_bins {
            let r = re_buf[k] * inv_nfft;
            let im = im_buf[k] * inv_nfft;
            power_spec[k] = r * r + im * im;
        }
        for m in 0..REF3_N_MELS {
            let fb_off = m * n_bins;
            let mut mel_power = 0.0f32;
            for k in 0..n_bins {
                let w = mel_fb[fb_off + k];
                if w > 0.0 {
                    mel_power += w * power_spec[k];
                }
            }
            raw_mel[m * raw_frames + t] = (1000.0 * mel_power.max(0.0)).ln_1p();
        }
    }

    // 4. Positive temporal flux on raw STFT grid
    let mut raw_flux = vec![0.0f32; REF3_N_MELS * raw_frames];
    for m in 0..REF3_N_MELS {
        let m_off = m * raw_frames;
        raw_flux[m_off] = 0.0;
        for t in 1..raw_frames {
            raw_flux[m_off + t] = (raw_mel[m_off + t] - raw_mel[m_off + t - 1]).max(0.0);
        }
    }

    // Percussive ratio before per-window standardization
    let flux_p90 = sorted_percentile_linear(&raw_flux, 0.90);
    let mel_med = sorted_percentile_linear(&raw_mel, 0.50) + 1e-4;
    let perc_ratio = if flux_p90.is_finite() && mel_med.is_finite() && mel_med > 0.0 {
        flux_p90 / mel_med
    } else {
        0.0
    };

    // 5. Time-axis resize to 64 columns (or trailing 0-padding for short clips when pad_short_clips=true)
    let do_resize = raw_frames > REF3_SPEC_TIME_BINS || (!pad_short_clips && raw_frames != REF3_SPEC_TIME_BINS);
    let active_time = if do_resize {
        REF3_SPEC_TIME_BINS
    } else {
        raw_frames.min(REF3_SPEC_TIME_BINS)
    };
    let active_count = REF3_N_MELS * active_time;
    let mut ch0 = vec![0.0f32; active_count];
    let mut ch1 = vec![0.0f32; active_count];

    if do_resize {
        let scale = if raw_frames > 1 {
            ((raw_frames - 1) as f32) / ((REF3_SPEC_TIME_BINS - 1) as f32)
        } else {
            0.0
        };
        for m in 0..REF3_N_MELS {
            let src_off = m * raw_frames;
            let dst_off = m * REF3_SPEC_TIME_BINS;
            for t in 0..REF3_SPEC_TIME_BINS {
                let pos = (t as f32) * scale;
                let lo = (pos.floor() as usize).min(raw_frames - 1);
                let hi = (lo + 1).min(raw_frames - 1);
                let frac = pos - (lo as f32);
                let inv_frac = 1.0 - frac;
                ch0[dst_off + t] = raw_mel[src_off + lo] * inv_frac + raw_mel[src_off + hi] * frac;
                ch1[dst_off + t] = raw_flux[src_off + lo] * inv_frac + raw_flux[src_off + hi] * frac;
            }
        }
    } else {
        for m in 0..REF3_N_MELS {
            let off = m * active_time;
            ch0[off..off + active_time].copy_from_slice(&raw_mel[off..off + active_time]);
            ch1[off..off + active_time].copy_from_slice(&raw_flux[off..off + active_time]);
        }
    }

    // 6. Per-window standardization `(ch - mean) / (std + 1e-5)`
    let mut sum0 = 0.0f64;
    let mut sum1 = 0.0f64;
    for i in 0..active_count {
        sum0 += ch0[i] as f64;
        sum1 += ch1[i] as f64;
    }
    let denom_n = (active_count.max(1)) as f64;
    let mean0 = (sum0 / denom_n) as f32;
    let mean1 = (sum1 / denom_n) as f32;
    let mut var0 = 0.0f64;
    let mut var1 = 0.0f64;
    for i in 0..active_count {
        let d0 = (ch0[i] - mean0) as f64;
        let d1 = (ch1[i] - mean1) as f64;
        var0 += d0 * d0;
        var1 += d1 * d1;
    }
    let denom0 = (var0 / denom_n).sqrt() as f32 + 1e-5;
    let denom1 = (var1 / denom_n).sqrt() as f32 + 1e-5;

    let plane = REF3_N_MELS * REF3_SPEC_TIME_BINS;
    for m in 0..REF3_N_MELS {
        let src_off = m * active_time;
        let dst_off = m * REF3_SPEC_TIME_BINS;
        for t in 0..active_time {
            let v0 = (ch0[src_off + t] - mean0) / denom0;
            let v1 = (ch1[src_off + t] - mean1) / denom1;
            out_spec[dst_off + t] = if v0.is_finite() { v0 } else { 0.0 };
            out_spec[plane + dst_off + t] = if v1.is_finite() { v1 } else { 0.0 };
        }
    }
    perc_ratio
}

/// Maps Ref3 audio loudness (`rms_db`) and transient contrast (`percussive_ratio`) to `[0.0, 1.0]`.
#[inline]
pub fn compute_ref3_audio_confidence(rms_db: f32, percussive_ratio: f32) -> f32 {
    if !rms_db.is_finite() || !percussive_ratio.is_finite() {
        return 0.0;
    }
    let loud_conf = ((rms_db - REF3_MUTE_RMS_DB_FLOOR) / 15.0).clamp(0.0, 1.0);
    let trans_conf = ((percussive_ratio - 0.15) / 0.45).clamp(0.25, 1.0);
    ((loud_conf * trans_conf) * 10000.0).round() / 10000.0
}

/// Maps upright normalized coordinates `(norm_x, norm_y)` to raw bitmap coordinates `(raw_x, raw_y)`.
#[inline]
pub fn map_upright_norm_to_raw_bitmap(
    norm_x: f32,
    norm_y: f32,
    raw_w: i32,
    raw_h: i32,
    rotation_degrees: i32,
) -> (f32, f32) {
    let rot = rotation_degrees.rem_euclid(360);
    let (rx, ry) = match rot {
        90 => (norm_y, 1.0 - norm_x),
        180 => (1.0 - norm_x, 1.0 - norm_y),
        270 => (1.0 - norm_y, norm_x),
        _ => (norm_x, norm_y),
    };
    let max_x = raw_w.saturating_sub(1).max(1) as f32;
    let max_y = raw_h.saturating_sub(1).max(1) as f32;
    (rx * max_x, ry * max_y)
}

/// Computes geometric Eye Scale Confidence relative to 720p calibration baseline.
#[inline]
pub fn compute_eye_scale_confidence(torso_px: f32, frame_height_px: f32) -> f32 {
    if !torso_px.is_finite() || !frame_height_px.is_finite() || frame_height_px <= 0.0 || torso_px <= 0.0 {
        return 0.0;
    }
    let ref_scale = (frame_height_px / 720.0).clamp(0.25, 3.0);
    let norm_torso_px = torso_px / ref_scale;
    ((norm_torso_px - 48.0) / 140.0).clamp(0.0, 1.0)
}

/// [AI-21] Resolution-aware Eye Scale Confidence capping low-res downsampled pose bitmaps (< 360p) at 0.36.
#[inline]
pub fn compute_resolution_aware_eye_scale_confidence(
    torso_px: f32,
    frame_height_px: f32,
    raw_bitmap_min_dim_px: i32,
    raw_crop_side_px: f32,
) -> f32 {
    let geom_conf = compute_eye_scale_confidence(torso_px, frame_height_px);
    if geom_conf <= 0.0 || !raw_crop_side_px.is_finite() || raw_bitmap_min_dim_px <= 0 {
        return 0.0;
    }
    let crop_clarity = (raw_crop_side_px / 64.0).clamp(0.35, 1.0);
    let scaled = (geom_conf * crop_clarity).clamp(0.0, 1.0);
    if raw_bitmap_min_dim_px < 360 {
        scaled.min(0.36)
    } else {
        scaled
    }
}

/// Bilinear rotation-aware ARGB ROI -> CHW `[3, out_size, out_size]` uint8 RGB patch extractor.
#[allow(clippy::too_many_arguments)]
pub fn crop_square_rgb_u8_from_argb(
    roi_pixels: &[u32],
    roi_w: i32,
    roi_h: i32,
    min_x: i32,
    min_y: i32,
    cx: f32,
    cy: f32,
    side_px: f32,
    out_size: i32,
    rotation_degrees: i32,
    out_chw: &mut [u8],
) -> bool {
    if !cx.is_finite() || !cy.is_finite() || !side_px.is_finite() || side_px <= 0.0 {
        return false;
    }
    if roi_w <= 0 || roi_h <= 0 || out_size <= 0 {
        return false;
    }
    let roi_len = (roi_w as usize).saturating_mul(roi_h as usize);
    let os = out_size as usize;
    let plane = os.saturating_mul(os);
    if roi_pixels.len() < roi_len || out_chw.len() < plane.saturating_mul(3) {
        return false;
    }

    let rot = rotation_degrees.rem_euclid(360);
    let max_roi_x = (roi_w - 1) as f32;
    let max_roi_y = (roi_h - 1) as f32;
    let inv_out = 1.0 / (out_size as f32);
    let rw = roi_w as usize;
    let rh = roi_h as usize;

    for oy in 0..os {
        let v = (((oy as f32) + 0.5) * inv_out - 0.5) * side_px;
        let dst_row = oy * os;
        for ox in 0..os {
            let u = (((ox as f32) + 0.5) * inv_out - 0.5) * side_px;
            let (raw_sample_x, raw_sample_y) = match rot {
                90 => (cx + v, cy - u),
                180 => (cx - u, cy - v),
                270 => (cx - v, cy + u),
                _ => (cx + u, cy + v),
            };
            let fx = (raw_sample_x - (min_x as f32)).clamp(0.0, max_roi_x);
            let fy = (raw_sample_y - (min_y as f32)).clamp(0.0, max_roi_y);
            let ix0 = (fx as usize).min(rw - 1);
            let iy0 = (fy as usize).min(rh - 1);
            let ix1 = (ix0 + 1).min(rw - 1);
            let iy1 = (iy0 + 1).min(rh - 1);
            let wx = fx - (ix0 as f32);
            let wy = fy - (iy0 as f32);
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            let row0 = iy0 * rw;
            let row1 = iy1 * rw;
            let p00 = roi_pixels[row0 + ix0];
            let p10 = roi_pixels[row0 + ix1];
            let p01 = roi_pixels[row1 + ix0];
            let p11 = roi_pixels[row1 + ix1];

            let r = ((((p00 >> 16) & 0xFF) as f32) * w00
                + (((p10 >> 16) & 0xFF) as f32) * w10
                + (((p01 >> 16) & 0xFF) as f32) * w01
                + (((p11 >> 16) & 0xFF) as f32) * w11)
                .round()
                .clamp(0.0, 255.0) as u8;
            let g = ((((p00 >> 8) & 0xFF) as f32) * w00
                + (((p10 >> 8) & 0xFF) as f32) * w10
                + (((p01 >> 8) & 0xFF) as f32) * w01
                + (((p11 >> 8) & 0xFF) as f32) * w11)
                .round()
                .clamp(0.0, 255.0) as u8;
            let b = (((p00 & 0xFF) as f32) * w00
                + ((p10 & 0xFF) as f32) * w10
                + ((p01 & 0xFF) as f32) * w01
                + ((p11 & 0xFF) as f32) * w11)
                .round()
                .clamp(0.0, 255.0) as u8;

            let idx = dst_row + ox;
            out_chw[idx] = r;
            out_chw[plane + idx] = g;
            out_chw[2 * plane + idx] = b;
        }
    }
    true
}

// ============================================================================
// Android JNI Bindings (Package: com.jumpropeai.nativebridge) — Zero-Panic
// ============================================================================
// ============================================================================
// Wave 3A: Android 30-60 FPS Hot-Loop Kernels (SimCC, Catmull-Rom 6ch, One-Euro Pose)
// ============================================================================

const SIMCC_DEFAULT_TEMP: f32 = 1.0;
const CATMULL_CENTRIPETAL_DIST_EPS: f32 = 1e-4;
const ONE_EURO_DENORMAL_FLOOR: f32 = 1e-12;

#[inline]
fn simcc_sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let clamped = f64::from(x.clamp(-20.0, 20.0));
    (1.0 / (1.0 + (-clamped).exp())) as f32
}

#[inline]
fn simcc_find_peak_1d(slice: &[f32]) -> (i32, f32, f32) {
    let mut best_idx: i32 = -1;
    let mut max_val = f32::NEG_INFINITY;
    let mut min_val = f32::INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if v > max_val {
            max_val = v;
            best_idx = i as i32;
        }
        if v < min_val {
            min_val = v;
        }
    }
    let span = if best_idx >= 0 && min_val.is_finite() {
        max_val - min_val
    } else {
        0.0
    };
    (best_idx, if best_idx >= 0 { max_val } else { 0.0 }, span)
}

#[inline]
fn simcc_local_soft_argmax_1d(
    slice: &[f32],
    peak_idx: usize,
    max_val: f32,
    radius: usize,
    temperature: f32,
) -> f32 {
    let len = slice.len();
    if len == 0 || peak_idx >= len {
        return 0.0;
    }
    let lo = peak_idx.saturating_sub(radius);
    let hi = peak_idx.saturating_add(radius).min(len - 1);
    let mut sum_w: f64 = 0.0;
    let mut sum_pos: f64 = 0.0;
    let inv_temp = 1.0 / f64::from(temperature);
    for (i, &v) in slice.iter().enumerate().take(hi + 1).skip(lo) {
        if !v.is_finite() {
            continue;
        }
        let scaled = (f64::from(v - max_val) * inv_temp).clamp(-40.0, 0.0);
        let w = scaled.exp();
        sum_w += w;
        sum_pos += w * (i as f64);
    }
    if sum_w > 1e-12 {
        (sum_pos / sum_w) as f32
    } else {
        peak_idx as f32
    }
}

/// Decodes 1D SimCC X and Y logit vectors (`[K, num_bins_x]`, `[K, num_bins_y]`)
/// into flat `[x0, y0, conf0, x1, y1, conf1, ...]` using temperature-scaled local soft-argmax.
#[allow(clippy::too_many_arguments)]
pub fn decode_simcc_1d(
    simcc_x: &[f32],
    simcc_y: &[f32],
    num_keypoints: usize,
    num_bins_x: usize,
    num_bins_y: usize,
    split_ratio: f32,
    window_radius: i32,
    temperature: f32,
    out_xyc: &mut [f32],
) -> bool {
    let out_req = match num_keypoints.checked_mul(3) {
        Some(v) => v,
        None => return false,
    };
    if out_xyc.len() < out_req {
        return false;
    }
    let req_x = match num_keypoints.checked_mul(num_bins_x) {
        Some(v) => v,
        None => return false,
    };
    let req_y = match num_keypoints.checked_mul(num_bins_y) {
        Some(v) => v,
        None => return false,
    };
    if num_keypoints == 0
        || num_bins_x == 0
        || num_bins_y == 0
        || !split_ratio.is_finite()
        || split_ratio <= 0.0
        || simcc_x.len() < req_x
        || simcc_y.len() < req_y
    {
        for slot in out_xyc.iter_mut().take(out_req) {
            *slot = 0.0;
        }
        return false;
    }

    let safe_temp = if temperature.is_finite() && temperature > 1e-4 {
        temperature
    } else {
        SIMCC_DEFAULT_TEMP
    };
    let safe_radius = window_radius.clamp(1, 16) as usize;
    let inv_split = 1.0f32 / split_ratio;

    for k in 0..num_keypoints {
        let x_off = k * num_bins_x;
        let y_off = k * num_bins_y;
        let x_slice = &simcc_x[x_off..x_off + num_bins_x];
        let y_slice = &simcc_y[y_off..y_off + num_bins_y];
        let (peak_x, max_x, span_x) = simcc_find_peak_1d(x_slice);
        let (peak_y, max_y, span_y) = simcc_find_peak_1d(y_slice);

        let o = k * 3;
        if peak_x < 0 || peak_y < 0 {
            out_xyc[o] = 0.0;
            out_xyc[o + 1] = 0.0;
            out_xyc[o + 2] = 0.0;
        } else {
            let sub_x =
                simcc_local_soft_argmax_1d(x_slice, peak_x as usize, max_x, safe_radius, safe_temp);
            let sub_y =
                simcc_local_soft_argmax_1d(y_slice, peak_y as usize, max_y, safe_radius, safe_temp);
            let x_px = sub_x * inv_split;
            let y_px = sub_y * inv_split;
            let conf = if span_x < 1e-5 || span_y < 1e-5 {
                0.0
            } else {
                (0.5 * (simcc_sigmoid(max_x) + simcc_sigmoid(max_y))).clamp(0.0, 1.0)
            };
            out_xyc[o] = if x_px.is_finite() { x_px } else { 0.0 };
            out_xyc[o + 1] = if y_px.is_finite() { y_px } else { 0.0 };
            out_xyc[o + 2] = if conf.is_finite() { conf } else { 0.0 };
        }
    }
    true
}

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
fn ranges_overlap_sizes(a: usize, len_a: usize, b: usize, len_b: usize) -> bool {
    a < b.saturating_add(len_b) && b < a.saturating_add(len_a)
}


// ============================================================================
// Offline Zero-GC 2-State Viterbi HMM Session Gate + Cadence-Aware Semi-Markov DP
// Single Source of Truth (Rust -> Kotlin JNI + Python PyO3)
// ============================================================================
pub const OFFLINE_FLAG_TRIP_JERK: u8 = 1 << 0;
pub const OFFLINE_FLAG_WALKING_STEP: u8 = 1 << 1;
pub const OFFLINE_FLAG_WRIST_BLOCKED: u8 = 1 << 2;

const OFFLINE_TRIP_PROB_THRESHOLD: f32 = 0.72;
const OFFLINE_POST_TRIP_COOLDOWN_MS: i64 = 220;
const OFFLINE_MIN_PHYSICAL_REFRACTORY_MS: i64 = 100;
const OFFLINE_MIN_CALIBRATED_LIFT_MM: f32 = 15.0;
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
                let is_trip_or_walk = (fl & (OFFLINE_FLAG_TRIP_JERK | OFFLINE_FLAG_WALKING_STEP)) != 0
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
                if (fl & OFFLINE_FLAG_TRIP_JERK) != 0
                    || (p_trip[i].is_finite() && p_trip[i] >= OFFLINE_TRIP_PROB_THRESHOLD)
                {
                    batch_last_trip_ms = ts;
                    continue;
                }
                if (fl & OFFLINE_FLAG_WALKING_STEP) != 0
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
fn trick_argmax(arr: &[f32]) -> usize {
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

// ============================================================================
// v10-M3 Priority 3: SessionConsensusGate & Online ModeDecoder SSoT
// ============================================================================
pub const CONSENSUS_FEAT8_STRIDE: usize = 8; // [ch0, ch2, ch3, ch10, ch11, ch15, ch16, ch17]
pub const CONSENSUS_SPLIT_PARAMS_BYTES: usize = 40;
pub const CONSENSUS_PEAK_PARAMS_BYTES: usize = 56;
pub const CONSENSUS_DEFAULT_SPLIT_GAP_MS: i64 = 1000;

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
fn round_jvm_long(x: f64) -> i64 {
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

#[cfg(feature = "android")]
mod android_jni {
    use super::*;
    use jni::objects::{JByteBuffer, JClass};
    use jni::sys::{jboolean, jdouble, jfloat, jint, jlong};
    use jni::JNIEnv;
    use std::panic::catch_unwind;

    #[inline]
    unsafe fn read_le_f32(ptr: *const u8, idx: usize) -> f32 {
        let mut bytes = [0u8; 4];
        std::ptr::copy_nonoverlapping(ptr.add(idx * 4), bytes.as_mut_ptr(), 4);
        f32::from_le_bytes(bytes)
    }

    #[inline]
    unsafe fn write_le_f32(ptr: *mut u8, idx: usize, val: f32) {
        let bytes = val.to_le_bytes();
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(idx * 4), 4);
    }

    #[inline]
    unsafe fn read_le_u32(ptr: *const u8, idx: usize) -> u32 {
        let mut bytes = [0u8; 4];
        std::ptr::copy_nonoverlapping(ptr.add(idx * 4), bytes.as_mut_ptr(), 4);
        u32::from_le_bytes(bytes)
    }

    #[inline]
    unsafe fn write_le_u32(ptr: *mut u8, idx: usize, val: u32) {
        let bytes = val.to_le_bytes();
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(idx * 4), 4);
    }

    #[inline]
    unsafe fn read_le_i64(ptr: *const u8, idx: usize) -> i64 {
        let mut bytes = [0u8; 8];
        std::ptr::copy_nonoverlapping(ptr.add(idx * 8), bytes.as_mut_ptr(), 8);
        i64::from_le_bytes(bytes)
    }

    #[inline]
    unsafe fn write_le_i64(ptr: *mut u8, idx: usize, val: i64) {
        let bytes = val.to_le_bytes();
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(idx * 8), 8);
    }

    #[inline]
    unsafe fn write_le_f64(ptr: *mut u8, idx: usize, val: f64) {
        let bytes = val.to_le_bytes();
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(idx * 8), 8);
    }

    #[inline]
    fn ranges_overlap(a: usize, b: usize, len: usize) -> bool {
        a < b.saturating_add(len) && b < a.saturating_add(len)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeInterpolatePeakMs(
        _env: JNIEnv,
        _class: JClass,
        y_prev: jfloat,
        y_curr: jfloat,
        y_next: jfloat,
        frame_timestamp_ms: jdouble,
        frame_step_ms: jdouble,
    ) -> jdouble {
        catch_unwind(|| interpolate_peak_ms(y_prev, y_curr, y_next, frame_timestamp_ms, frame_step_ms))
            .unwrap_or(frame_timestamp_ms)
    }

    /// Batch-filters a sequence of 1D samples in a DirectByteBuffer (little-endian f32) Zero-GC.
    /// Safe against unaligned pointers, aliased/overlapping input & output buffers, and panics.
    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeFilterSeriesDirect(
        env: JNIEnv,
        _class: JClass,
        input_buf: JByteBuffer,
        output_buf: JByteBuffer,
        count: jint,
        dt_sec: jfloat,
        min_cutoff: jfloat,
        beta: jfloat,
        d_cutoff: jfloat,
    ) -> jint {
        if count <= 0 {
            return 0;
        }
        let n = count as usize;
        let req_bytes = match n.checked_mul(std::mem::size_of::<f32>()) {
            Some(bytes) => bytes,
            None => return -3,
        };

        let in_ptr = match env.get_direct_buffer_address(&input_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let out_ptr = match env.get_direct_buffer_address(&output_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };

        let in_cap = env.get_direct_buffer_capacity(&input_buf).unwrap_or(0);
        let out_cap = env.get_direct_buffer_capacity(&output_buf).unwrap_or(0);
        if in_cap < req_bytes || out_cap < req_bytes {
            return -3;
        }

        let in_addr = in_ptr as usize;
        let out_addr = out_ptr as usize;
        let in_bytes = req_bytes;
        let out_bytes = req_bytes;
        if out_addr != in_addr && ranges_overlap_sizes(in_addr, in_bytes, out_addr, out_bytes) {
            return -5;
        }
        let res = catch_unwind(|| {
            let in_p = in_addr as *const u8;
            let out_p = out_addr as *mut u8;
            let mut filter = OneEuroFilter::new(min_cutoff, beta, d_cutoff);
            // Read/write 4-byte little-endian floats via raw byte pointers so both
            // unaligned addresses and aliased/in-place buffers are 100% UB-free.
            for i in 0..n {
                // Safety: validated non-null direct buffers and (i + 1) * 4 <= req_bytes <= cap.
                let x = unsafe { read_le_f32(in_p, i) };
                let y = filter.filter(x, dt_sec);
                unsafe { write_le_f32(out_p, i, y) };
            }
            n as jint
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC batch 9–11 frame HPSS sub-band split & coincidence guard across DirectByteBuffers.
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeHpssSubBandIsolateDirect(
        env: JNIEnv,
        _class: JClass,
        impact_buf: JByteBuffer,
        whoosh_buf: JByteBuffer,
        count: jint,
        hpss_window: jint,
        coincidence_window: jint,
        min_impact_perc: jfloat,
        min_whoosh_perc: jfloat,
        out_impact_buf: JByteBuffer,
        out_whoosh_buf: JByteBuffer,
        out_gated_buf: JByteBuffer,
    ) -> jint {
        if count <= 0 {
            return 0;
        }
        let n = count as usize;
        let req_bytes = match n.checked_mul(std::mem::size_of::<f32>()) {
            Some(bytes) => bytes,
            None => return -3,
        };

        let imp_ptr = match env.get_direct_buffer_address(&impact_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let who_ptr = match env.get_direct_buffer_address(&whoosh_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let out_imp_ptr = match env.get_direct_buffer_address(&out_impact_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };
        let out_who_ptr = match env.get_direct_buffer_address(&out_whoosh_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };
        let out_gated_ptr = match env.get_direct_buffer_address(&out_gated_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };

        let imp_cap = env.get_direct_buffer_capacity(&impact_buf).unwrap_or(0);
        let who_cap = env.get_direct_buffer_capacity(&whoosh_buf).unwrap_or(0);
        let out_imp_cap = env.get_direct_buffer_capacity(&out_impact_buf).unwrap_or(0);
        let out_who_cap = env.get_direct_buffer_capacity(&out_whoosh_buf).unwrap_or(0);
        let out_gated_cap = env.get_direct_buffer_capacity(&out_gated_buf).unwrap_or(0);
        if imp_cap < req_bytes
            || who_cap < req_bytes
            || out_imp_cap < req_bytes
            || out_who_cap < req_bytes
            || out_gated_cap < req_bytes
        {
            return -3;
        }

        let imp_addr = imp_ptr as usize;
        let who_addr = who_ptr as usize;
        let out_imp_addr = out_imp_ptr as usize;
        let out_who_addr = out_who_ptr as usize;
        let out_gated_addr = out_gated_ptr as usize;

        if ranges_overlap(out_imp_addr, imp_addr, req_bytes)
            || ranges_overlap(out_imp_addr, who_addr, req_bytes)
            || ranges_overlap(out_who_addr, imp_addr, req_bytes)
            || ranges_overlap(out_who_addr, who_addr, req_bytes)
            || ranges_overlap(out_gated_addr, imp_addr, req_bytes)
            || ranges_overlap(out_gated_addr, who_addr, req_bytes)
            || ranges_overlap(out_imp_addr, out_who_addr, req_bytes)
            || ranges_overlap(out_imp_addr, out_gated_addr, req_bytes)
            || ranges_overlap(out_who_addr, out_gated_addr, req_bytes)
        {
            return -5;
        }

        let eff_hpss = normalize_hpss_window(hpss_window.max(1) as usize);
        let half_hpss = eff_hpss / 2;
        let eff_coinc = (coincidence_window.max(1) as usize).clamp(1, COINCIDENCE_MAX_WINDOW);
        let safe_min_imp = if min_impact_perc.is_finite() && min_impact_perc >= 0.0 {
            min_impact_perc
        } else {
            0.02
        };
        let safe_min_who = if min_whoosh_perc.is_finite() && min_whoosh_perc >= 0.0 {
            min_whoosh_perc
        } else {
            0.02
        };

        let res = catch_unwind(|| {
            let imp_p = imp_addr as *const u8;
            let who_p = who_addr as *const u8;
            let out_imp_p = out_imp_addr as *mut u8;
            let out_who_p = out_who_addr as *mut u8;
            let out_gated_p = out_gated_addr as *mut u8;

            let mut imp_scratch = [0.0f32; HPSS_MAX_WINDOW];
            let mut who_scratch = [0.0f32; HPSS_MAX_WINDOW];
            for i in 0..n {
                let w0 = i.saturating_sub(half_hpss);
                let w1 = i.saturating_add(half_hpss).min(n - 1);
                let mut cnt = 0usize;
                for k in w0..=w1 {
                    if cnt < HPSS_MAX_WINDOW {
                        // Safety: verified distinct non-null direct buffers and k < n.
                        imp_scratch[cnt] = sanitize_flux(unsafe { read_le_f32(imp_p, k) });
                        who_scratch[cnt] = sanitize_flux(unsafe { read_le_f32(who_p, k) });
                        cnt += 1;
                    }
                }
                let imp_floor = median_stack_11(&mut imp_scratch, cnt);
                let who_floor = median_stack_11(&mut who_scratch, cnt);
                let imp_cur = sanitize_flux(unsafe { read_le_f32(imp_p, i) });
                let who_cur = sanitize_flux(unsafe { read_le_f32(who_p, i) });
                unsafe {
                    write_le_f32(out_imp_p, i, flush_denormal((imp_cur - imp_floor).max(0.0)));
                    write_le_f32(out_who_p, i, flush_denormal((who_cur - who_floor).max(0.0)));
                }
            }

            let out_imp_ro = out_imp_addr as *const u8;
            let out_who_ro = out_who_addr as *const u8;
            for i in 0..n {
                let who_p_val = unsafe { read_le_f32(out_who_ro, i) };
                if who_p_val < safe_min_who {
                    unsafe { write_le_f32(out_gated_p, i, 0.0) };
                    continue;
                }
                let w0 = i.saturating_sub(eff_coinc);
                let w1 = i.saturating_add(eff_coinc).min(n - 1);
                let mut nearby_impact = 0.0f32;
                for k in w0..=w1 {
                    let v = unsafe { read_le_f32(out_imp_ro, k) };
                    if v > nearby_impact {
                        nearby_impact = v;
                    }
                }
                let gated = if nearby_impact >= safe_min_imp {
                    flush_denormal(((who_p_val as f64) * (nearby_impact as f64)).sqrt() as f32)
                } else {
                    0.0
                };
                unsafe { write_le_f32(out_gated_p, i, gated) };
            }
            n as jint
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC causal streaming 9–11 frame HPSS sub-band step backed by a 192-byte DirectByteBuffer.
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeHpssSubBandStepDirect(
        env: JNIEnv,
        _class: JClass,
        state_buf: JByteBuffer,
        impact_flux: jfloat,
        whoosh_flux: jfloat,
        hpss_window: jint,
        coincidence_window: jint,
        min_impact_perc: jfloat,
        min_whoosh_perc: jfloat,
    ) -> jint {
        let req_bytes = SUBBAND_STATE_FLOATS * std::mem::size_of::<f32>();
        let state_ptr = match env.get_direct_buffer_address(&state_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -1,
        };
        let state_cap = env.get_direct_buffer_capacity(&state_buf).unwrap_or(0);
        if state_cap < req_bytes {
            return -3;
        }

        let state_addr = state_ptr as usize;
        let res = catch_unwind(|| {
            let ro = state_addr as *const u8;
            let rw = state_addr as *mut u8;
            let mut ring = SubBandHpssRing::new();
            for k in 0..HPSS_MAX_WINDOW {
                ring.impact_hist[k] = sanitize_flux(unsafe { read_le_f32(ro, k) });
                ring.whoosh_hist[k] = sanitize_flux(unsafe { read_le_f32(ro, HPSS_MAX_WINDOW + k) });
            }
            let coinc_base = HPSS_MAX_WINDOW * 2;
            for k in 0..COINCIDENCE_MAX_WINDOW {
                ring.impact_perc_ring[k] = sanitize_flux(unsafe { read_le_f32(ro, coinc_base + k) });
                ring.whoosh_perc_ring[k] =
                    sanitize_flux(unsafe { read_le_f32(ro, coinc_base + COINCIDENCE_MAX_WINDOW + k) });
            }
            ring.hpss_head = ((unsafe { read_le_u32(ro, 40) } & 0x7FFF_FFFF) as usize) % HPSS_MAX_WINDOW;
            ring.hpss_count = (unsafe { read_le_u32(ro, 41) } as usize).min(HPSS_MAX_WINDOW);
            ring.coinc_head = ((unsafe { read_le_u32(ro, 42) } & 0x7FFF_FFFF) as usize) % COINCIDENCE_MAX_WINDOW;
            ring.coinc_count = (unsafe { read_le_u32(ro, 43) } as usize).min(COINCIDENCE_MAX_WINDOW);

            let out = ring.step(
                impact_flux,
                whoosh_flux,
                hpss_window.max(1) as usize,
                coincidence_window.max(1) as usize,
                min_impact_perc,
                min_whoosh_perc,
            );

            for k in 0..HPSS_MAX_WINDOW {
                unsafe {
                    write_le_f32(rw, k, ring.impact_hist[k]);
                    write_le_f32(rw, HPSS_MAX_WINDOW + k, ring.whoosh_hist[k]);
                }
            }
            for k in 0..COINCIDENCE_MAX_WINDOW {
                unsafe {
                    write_le_f32(rw, coinc_base + k, ring.impact_perc_ring[k]);
                    write_le_f32(
                        rw,
                        coinc_base + COINCIDENCE_MAX_WINDOW + k,
                        ring.whoosh_perc_ring[k],
                    );
                }
            }
            unsafe {
                write_le_u32(rw, 40, ring.hpss_head as u32);
                write_le_u32(rw, 41, ring.hpss_count as u32);
                write_le_u32(rw, 42, ring.coinc_head as u32);
                write_le_u32(rw, 43, ring.coinc_count as u32);
                write_le_f32(rw, 44, out.impact_perc);
                write_le_f32(rw, 45, out.whoosh_perc);
                write_le_f32(rw, 46, out.gated_energy);
                write_le_f32(rw, 47, if out.coincident { 1.0 } else { 0.0 });
            }
            1
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC, Zero-Copy NV21 Y-plane ROI temporal diff & 50/60 Hz AC flicker guard ([CAM-01]).
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeEvalOpticalRoiDirect(
        env: JNIEnv,
        _class: JClass,
        curr_buf: JByteBuffer,
        prev_buf: JByteBuffer,
        bg_mask_buf: JByteBuffer,
        state_buf: JByteBuffer,
        width: jint,
        height: jint,
        learn_static_mask: jboolean,
        dt_ms: jfloat,
    ) -> jint {
        if width <= 0 || height <= 0 {
            return -3;
        }
        let w = width as usize;
        let h = height as usize;
        if w > OPTICAL_ROI_MAX_W || h > OPTICAL_ROI_MAX_H {
            return -3;
        }
        let len = match w.checked_mul(h) {
            Some(v) => v,
            None => return -3,
        };
        let state_bytes = OPTICAL_STATE_FLOATS * std::mem::size_of::<f32>();

        let curr_ptr = match env.get_direct_buffer_address(&curr_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let prev_ptr = match env.get_direct_buffer_address(&prev_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let bg_ptr = match env.get_direct_buffer_address(&bg_mask_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };
        let state_ptr = match env.get_direct_buffer_address(&state_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };

        let curr_cap = env.get_direct_buffer_capacity(&curr_buf).unwrap_or(0);
        let prev_cap = env.get_direct_buffer_capacity(&prev_buf).unwrap_or(0);
        let bg_cap = env.get_direct_buffer_capacity(&bg_mask_buf).unwrap_or(0);
        let state_cap = env.get_direct_buffer_capacity(&state_buf).unwrap_or(0);
        if curr_cap < len || prev_cap < len || bg_cap < len || state_cap < state_bytes {
            return -3;
        }

        let curr_addr = curr_ptr as usize;
        let prev_addr = prev_ptr as usize;
        let bg_addr = bg_ptr as usize;
        let state_addr = state_ptr as usize;
        if ranges_overlap_sizes(bg_addr, len, curr_addr, len)
            || ranges_overlap_sizes(bg_addr, len, prev_addr, len)
            || ranges_overlap_sizes(bg_addr, len, state_addr, state_bytes)
            || ranges_overlap_sizes(state_addr, state_bytes, curr_addr, len)
            || ranges_overlap_sizes(state_addr, state_bytes, prev_addr, len)
        {
            return -5;
        }

        let learn = learn_static_mask != 0;
        let res = catch_unwind(|| {
            let curr_slice = unsafe { std::slice::from_raw_parts(curr_addr as *const u8, len) };
            let prev_slice = unsafe { std::slice::from_raw_parts(prev_addr as *const u8, len) };
            let bg_slice = unsafe { std::slice::from_raw_parts_mut(bg_addr as *mut u8, len) };
            let state_ro = state_addr as *const u8;
            let state_rw = state_addr as *mut u8;

            let mut hist = [0.0f32; OPTICAL_FLICKER_HISTORY];
            for (k, slot) in hist.iter_mut().enumerate() {
                let v = unsafe { read_le_f32(state_ro, k) };
                *slot = if v.is_finite() { v } else { 0.0 };
            }
            let mut head = (unsafe { read_le_u32(state_ro, 8) } as usize) % OPTICAL_FLICKER_HISTORY;
            let mut count = (unsafe { read_le_u32(state_ro, 9) } as usize).min(OPTICAL_FLICKER_HISTORY);

            let out = evaluate_optical_roi_diff(
                curr_slice,
                prev_slice,
                bg_slice,
                w,
                h,
                learn,
                &mut hist,
                &mut head,
                &mut count,
                dt_ms,
            );

            for (k, &v) in hist.iter().enumerate() {
                unsafe { write_le_f32(state_rw, k, v) };
            }
            unsafe {
                write_le_u32(state_rw, 8, head as u32);
                write_le_u32(state_rw, 9, count as u32);
                write_le_f32(state_rw, 16, out.streak_energy);
                write_le_f32(state_rw, 17, out.raw_diff_energy);
                write_le_f32(state_rw, 18, out.mean_luma);
                write_le_f32(state_rw, 19, out.edge_contrast);
                write_le_f32(state_rw, 20, out.flicker_ratio);
                write_le_f32(state_rw, 21, if out.is_flicker_suppressed { 1.0 } else { 0.0 });
            }
            1
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC in-place 80 Hz Butterworth high-pass wind filter over DirectByteBuffers ([SIG-03]).
    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeHighPassWindFilterDirect(
        env: JNIEnv,
        _class: JClass,
        pcm_buf: JByteBuffer,
        state_buf: JByteBuffer,
        count: jint,
        sample_rate: jfloat,
        cutoff_hz: jfloat,
    ) -> jint {
        if count <= 0 {
            return 0;
        }
        let n = count as usize;
        let req_bytes = match n.checked_mul(std::mem::size_of::<f32>()) {
            Some(bytes) => bytes,
            None => return -3,
        };
        let state_bytes = 2 * std::mem::size_of::<f32>();

        let pcm_ptr = match env.get_direct_buffer_address(&pcm_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -1,
        };
        let state_ptr = match env.get_direct_buffer_address(&state_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };

        let pcm_cap = env.get_direct_buffer_capacity(&pcm_buf).unwrap_or(0);
        let state_cap = env.get_direct_buffer_capacity(&state_buf).unwrap_or(0);
        if pcm_cap < req_bytes || state_cap < state_bytes {
            return -3;
        }

        let pcm_addr = pcm_ptr as usize;
        let state_addr = state_ptr as usize;
        if ranges_overlap_sizes(pcm_addr, req_bytes, state_addr, state_bytes) {
            return -5;
        }

        let res = catch_unwind(|| {
            let pcm_ro = pcm_addr as *const u8;
            let pcm_rw = pcm_addr as *mut u8;
            let state_ro = state_addr as *const u8;
            let state_rw = state_addr as *mut u8;

            let mut biquad = WindHighPassBiquad::new(sample_rate, cutoff_hz);
            let z1_init = unsafe { read_le_f32(state_ro, 0) };
            let z2_init = unsafe { read_le_f32(state_ro, 1) };
            biquad.z1 = if z1_init.is_finite() { flush_denormal(z1_init) } else { 0.0 };
            biquad.z2 = if z2_init.is_finite() { flush_denormal(z2_init) } else { 0.0 };

            for i in 0..n {
                let x = unsafe { read_le_f32(pcm_ro, i) };
                let y = biquad.process_sample(x);
                unsafe { write_le_f32(pcm_rw, i, y) };
            }
            unsafe {
                write_le_f32(state_rw, 0, biquad.z1);
                write_le_f32(state_rw, 1, biquad.z2);
            }
            n as jint
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC 5-Slope Radon Slant-Stack + 3-Frame Min-Diff optical rope evaluator ([SIG-11]).
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeEvalOpticalRoiRadon3FrameDirect(
        env: JNIEnv,
        _class: JClass,
        curr_buf: JByteBuffer,
        prev_buf: JByteBuffer,
        prev2_buf: JByteBuffer,
        bg_mask_buf: JByteBuffer,
        state_buf: JByteBuffer,
        width: jint,
        height: jint,
        learn_static_mask: jboolean,
        use_3frame: jboolean,
        dt_ms: jfloat,
    ) -> jint {
        if width <= 0 || height <= 0 {
            return -3;
        }
        let w = width as usize;
        let h = height as usize;
        if w > OPTICAL_ROI_MAX_W || h > OPTICAL_ROI_MAX_H {
            return -3;
        }
        let len = match w.checked_mul(h) {
            Some(v) => v,
            None => return -3,
        };
        let state_bytes = OPTICAL_STATE_FLOATS * std::mem::size_of::<f32>();

        let curr_ptr = match env.get_direct_buffer_address(&curr_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let prev_ptr = match env.get_direct_buffer_address(&prev_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let prev2_ptr = match env.get_direct_buffer_address(&prev2_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let bg_ptr = match env.get_direct_buffer_address(&bg_mask_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };
        let state_ptr = match env.get_direct_buffer_address(&state_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };

        let curr_cap = env.get_direct_buffer_capacity(&curr_buf).unwrap_or(0);
        let prev_cap = env.get_direct_buffer_capacity(&prev_buf).unwrap_or(0);
        let prev2_cap = env.get_direct_buffer_capacity(&prev2_buf).unwrap_or(0);
        let bg_cap = env.get_direct_buffer_capacity(&bg_mask_buf).unwrap_or(0);
        let state_cap = env.get_direct_buffer_capacity(&state_buf).unwrap_or(0);
        if curr_cap < len || prev_cap < len || prev2_cap < len || bg_cap < len || state_cap < state_bytes {
            return -3;
        }

        let curr_addr = curr_ptr as usize;
        let prev_addr = prev_ptr as usize;
        let prev2_addr = prev2_ptr as usize;
        let bg_addr = bg_ptr as usize;
        let state_addr = state_ptr as usize;
        if ranges_overlap_sizes(bg_addr, len, curr_addr, len)
            || ranges_overlap_sizes(bg_addr, len, prev_addr, len)
            || ranges_overlap_sizes(bg_addr, len, prev2_addr, len)
            || ranges_overlap_sizes(bg_addr, len, state_addr, state_bytes)
            || ranges_overlap_sizes(state_addr, state_bytes, curr_addr, len)
            || ranges_overlap_sizes(state_addr, state_bytes, prev_addr, len)
            || ranges_overlap_sizes(state_addr, state_bytes, prev2_addr, len)
        {
            return -5;
        }

        let learn = learn_static_mask != 0;
        let eff_3frame = use_3frame != 0;
        let res = catch_unwind(|| {
            let curr_slice = unsafe { std::slice::from_raw_parts(curr_addr as *const u8, len) };
            let prev_slice = unsafe { std::slice::from_raw_parts(prev_addr as *const u8, len) };
            let prev2_slice = unsafe { std::slice::from_raw_parts(prev2_addr as *const u8, len) };
            let bg_slice = unsafe { std::slice::from_raw_parts_mut(bg_addr as *mut u8, len) };
            let state_ro = state_addr as *const u8;
            let state_rw = state_addr as *mut u8;

            let mut hist = [0.0f32; OPTICAL_FLICKER_HISTORY];
            for (k, slot) in hist.iter_mut().enumerate() {
                let v = unsafe { read_le_f32(state_ro, k) };
                *slot = if v.is_finite() { v } else { 0.0 };
            }
            let mut head = (unsafe { read_le_u32(state_ro, 8) } as usize) % OPTICAL_FLICKER_HISTORY;
            let mut count = (unsafe { read_le_u32(state_ro, 9) } as usize).min(OPTICAL_FLICKER_HISTORY);

            let out = evaluate_optical_roi_radon_3frame(
                curr_slice,
                prev_slice,
                prev2_slice,
                bg_slice,
                w,
                h,
                learn,
                eff_3frame,
                &mut hist,
                &mut head,
                &mut count,
                dt_ms,
            );

            for (k, &v) in hist.iter().enumerate() {
                unsafe { write_le_f32(state_rw, k, v) };
            }
            unsafe {
                write_le_u32(state_rw, 8, head as u32);
                write_le_u32(state_rw, 9, count as u32);
                write_le_f32(state_rw, 16, out.streak_energy);
                write_le_f32(state_rw, 17, out.raw_diff_energy);
                write_le_f32(state_rw, 18, out.mean_luma);
                write_le_f32(state_rw, 19, out.edge_contrast);
                write_le_f32(state_rw, 20, out.flicker_ratio);
                write_le_f32(state_rw, 21, if out.is_flicker_suppressed { 1.0 } else { 0.0 });
                write_le_f32(state_rw, 22, out.best_slope as f32);
            }
            1
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC JNI binding for 2-state RopePhaseKalmanSolver backed by a 32-byte DirectByteBuffer.
    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeRopePhaseKalmanStepDirect(
        env: JNIEnv,
        _class: JClass,
        state_buf: JByteBuffer,
        dt_sec: jfloat,
        has_bottom_hit: jboolean,
        measurement_noise_var: jfloat,
        initial_rpm: jfloat,
    ) -> jint {
        let state_bytes = KALMAN_STATE_FLOATS * std::mem::size_of::<f32>();
        let state_ptr = match env.get_direct_buffer_address(&state_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -1,
        };
        let state_cap = env.get_direct_buffer_capacity(&state_buf).unwrap_or(0);
        if state_cap < state_bytes {
            return -3;
        }

        let state_addr = state_ptr as usize;
        let hit = has_bottom_hit != 0;
        let res = catch_unwind(|| {
            let ro = state_addr as *const u8;
            let rw = state_addr as *mut u8;
            let initialized = unsafe { read_le_f32(ro, 7) };
            let mut kf = if initialized.is_finite() && initialized >= 0.5 {
                let theta = unsafe { read_le_f32(ro, 0) };
                let omega = unsafe { read_le_f32(ro, 1) };
                let p00 = unsafe { read_le_f32(ro, 2) };
                let p01 = unsafe { read_le_f32(ro, 3) };
                let p10 = unsafe { read_le_f32(ro, 4) };
                let p11 = unsafe { read_le_f32(ro, 5) };
                RopePhaseKalmanSolver::from_state(theta, omega, p00, p01, p10, p11)
            } else {
                RopePhaseKalmanSolver::new(initial_rpm)
            };

            kf.predict(dt_sec);
            if hit {
                kf.update_bottom_hit(measurement_noise_var);
            }

            let (p00, p01, p10, p11) = kf.covariance();
            unsafe {
                write_le_f32(rw, 0, kf.theta);
                write_le_f32(rw, 1, kf.omega);
                write_le_f32(rw, 2, p00);
                write_le_f32(rw, 3, p01);
                write_le_f32(rw, 4, p10);
                write_le_f32(rw, 5, p11);
                write_le_f32(rw, 6, kf.current_rpm());
                write_le_f32(rw, 7, 1.0);
            }
            1
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC single-pass fused YUV420 -> (Packed Y + ARGB8888) converter over DirectByteBuffers ([CAM-06]).
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeYuv420ToYAndArgbDirect(
        env: JNIEnv,
        _class: JClass,
        y_buf: JByteBuffer,
        u_buf: JByteBuffer,
        v_buf: JByteBuffer,
        y_row_stride: jint,
        uv_row_stride: jint,
        uv_pixel_stride: jint,
        width: jint,
        height: jint,
        out_y_buf: JByteBuffer,
        out_argb_buf: JByteBuffer,
    ) -> jint {
        if width <= 0 || height <= 0 || y_row_stride < width || uv_row_stride <= 0 || uv_pixel_stride <= 0 {
            return -3;
        }
        let w = width as usize;
        let h = height as usize;
        let y_stride = y_row_stride as usize;
        let uv_stride = uv_row_stride as usize;
        let uv_pix = uv_pixel_stride as usize;

        let pixels = match w.checked_mul(h) {
            Some(v) => v,
            None => return -3,
        };
        let argb_bytes = match pixels.checked_mul(std::mem::size_of::<u32>()) {
            Some(v) => v,
            None => return -3,
        };

        let y_ptr = match env.get_direct_buffer_address(&y_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let u_ptr = match env.get_direct_buffer_address(&u_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let v_ptr = match env.get_direct_buffer_address(&v_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let out_y_ptr = match env.get_direct_buffer_address(&out_y_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };
        let out_argb_ptr = match env.get_direct_buffer_address(&out_argb_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };

        let y_cap = env.get_direct_buffer_capacity(&y_buf).unwrap_or(0);
        let u_cap = env.get_direct_buffer_capacity(&u_buf).unwrap_or(0);
        let v_cap = env.get_direct_buffer_capacity(&v_buf).unwrap_or(0);
        let out_y_cap = env.get_direct_buffer_capacity(&out_y_buf).unwrap_or(0);
        let out_argb_cap = env.get_direct_buffer_capacity(&out_argb_buf).unwrap_or(0);
        if out_y_cap < pixels || out_argb_cap < argb_bytes {
            return -3;
        }

        let max_y_idx = match (h - 1).checked_mul(y_stride).and_then(|v| v.checked_add(w - 1)) {
            Some(v) => v,
            None => return -3,
        };
        let uv_rows = h / 2 + (h & 1);
        let uv_cols = w / 2 + (w & 1);
        let max_uv_idx = match (uv_rows - 1).checked_mul(uv_stride).and_then(|row_off| {
            (uv_cols - 1)
                .checked_mul(uv_pix)
                .and_then(|col_off| row_off.checked_add(col_off))
        }) {
            Some(v) => v,
            None => return -3,
        };
        if max_y_idx >= y_cap || max_uv_idx >= u_cap || max_uv_idx >= v_cap {
            return -3;
        }

        let y_addr = y_ptr as usize;
        let u_addr = u_ptr as usize;
        let v_addr = v_ptr as usize;
        let out_y_addr = out_y_ptr as usize;
        let out_argb_addr = out_argb_ptr as usize;
        if ranges_overlap_sizes(out_y_addr, pixels, y_addr, y_cap)
            || ranges_overlap_sizes(out_y_addr, pixels, u_addr, u_cap)
            || ranges_overlap_sizes(out_y_addr, pixels, v_addr, v_cap)
            || ranges_overlap_sizes(out_argb_addr, argb_bytes, y_addr, y_cap)
            || ranges_overlap_sizes(out_argb_addr, argb_bytes, u_addr, u_cap)
            || ranges_overlap_sizes(out_argb_addr, argb_bytes, v_addr, v_cap)
            || ranges_overlap_sizes(out_y_addr, pixels, out_argb_addr, argb_bytes)
        {
            return -5;
        }

        let res = catch_unwind(|| {
            let y_slice = unsafe { std::slice::from_raw_parts(y_addr as *const u8, y_cap) };
            let u_slice = unsafe { std::slice::from_raw_parts(u_addr as *const u8, u_cap) };
            let v_slice = unsafe { std::slice::from_raw_parts(v_addr as *const u8, v_cap) };
            let out_y_slice = unsafe { std::slice::from_raw_parts_mut(out_y_addr as *mut u8, pixels) };
            let out_argb_rw = out_argb_addr as *mut u8;

            for row in 0..h {
                let y_row_off = row * y_stride;
                let uv_row_off = (row >> 1) * uv_stride;
                let dst_row_off = row * w;

                let mut col = 0usize;
                while col + 1 < w {
                    let uv_idx = uv_row_off + (col >> 1) * uv_pix;
                    let d = u_slice[uv_idx] as i32 - 128;
                    let e = v_slice[uv_idx] as i32 - 128;
                    let r_chr = 409 * e;
                    let g_chr = -100 * d - 208 * e;
                    let b_chr = 516 * d;

                    let y0 = y_slice[y_row_off + col];
                    let y1 = y_slice[y_row_off + col + 1];
                    let idx0 = dst_row_off + col;
                    let idx1 = idx0 + 1;
                    out_y_slice[idx0] = y0;
                    out_y_slice[idx1] = y1;
                    let p0 = bt601_yuv_to_argb_pixel(y0, r_chr, g_chr, b_chr);
                    let p1 = bt601_yuv_to_argb_pixel(y1, r_chr, g_chr, b_chr);
                    unsafe {
                        write_le_u32(out_argb_rw, idx0, p0);
                        write_le_u32(out_argb_rw, idx1, p1);
                    }
                    col += 2;
                }
                if col < w {
                    let uv_idx = uv_row_off + (col >> 1) * uv_pix;
                    let d = u_slice[uv_idx] as i32 - 128;
                    let e = v_slice[uv_idx] as i32 - 128;
                    let r_chr = 409 * e;
                    let g_chr = -100 * d - 208 * e;
                    let b_chr = 516 * d;

                    let y0 = y_slice[y_row_off + col];
                    let idx0 = dst_row_off + col;
                    out_y_slice[idx0] = y0;
                    let p0 = bt601_yuv_to_argb_pixel(y0, r_chr, g_chr, b_chr);
                    unsafe {
                        write_le_u32(out_argb_rw, idx0, p0);
                    }
                }
            }
            pixels as jint
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC Dual-Path SuperFlux + Spectral Flatness (SFM) audio helper over DirectByteBuffers ([SIG-12]).
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeDualPathSuperFluxSfmDirect(
        env: JNIEnv,
        _class: JClass,
        curr_mag_buf: JByteBuffer,
        prev_mag_buf: JByteBuffer,
        num_bins: jint,
        impact_start: jint,
        impact_end: jint,
        whoosh_start: jint,
        whoosh_end: jint,
        max_filter_radius: jint,
        out_buf: JByteBuffer,
    ) -> jint {
        if num_bins <= 0 {
            return -3;
        }
        let n = num_bins as usize;
        let mag_bytes = match n.checked_mul(std::mem::size_of::<f32>()) {
            Some(v) => v,
            None => return -3,
        };
        let out_bytes = SUPERFLUX_OUT_FLOATS * std::mem::size_of::<f32>();

        let curr_ptr = match env.get_direct_buffer_address(&curr_mag_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let prev_ptr = match env.get_direct_buffer_address(&prev_mag_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let out_ptr = match env.get_direct_buffer_address(&out_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };

        let curr_cap = env.get_direct_buffer_capacity(&curr_mag_buf).unwrap_or(0);
        let prev_cap = env.get_direct_buffer_capacity(&prev_mag_buf).unwrap_or(0);
        let out_cap = env.get_direct_buffer_capacity(&out_buf).unwrap_or(0);
        if curr_cap < mag_bytes || prev_cap < mag_bytes || out_cap < out_bytes {
            return -3;
        }

        let curr_addr = curr_ptr as usize;
        let prev_addr = prev_ptr as usize;
        let out_addr = out_ptr as usize;
        if ranges_overlap_sizes(out_addr, out_bytes, curr_addr, mag_bytes)
            || ranges_overlap_sizes(out_addr, out_bytes, prev_addr, mag_bytes)
        {
            return -5;
        }

        let radius = max_filter_radius.clamp(0, 8) as usize;
        let imp0 = impact_start.max(0) as usize;
        let imp1 = impact_end.max(0) as usize;
        let who0 = whoosh_start.max(0) as usize;
        let who1 = whoosh_end.max(0) as usize;

        let res = catch_unwind(|| {
            let curr_ro = curr_addr as *const u8;
            let prev_ro = prev_addr as *const u8;
            let out_rw = out_addr as *mut u8;

            let mut impact_sf = 0.0f32;
            let c_imp0 = imp0.min(n);
            let c_imp1 = imp1.min(n);
            if c_imp0 < c_imp1 {
                for k in c_imp0..c_imp1 {
                    let lo = k.saturating_sub(radius);
                    let hi = k.saturating_add(radius).min(n - 1);
                    let mut ref_max = 0.0f32;
                    for j in lo..=hi {
                        let s = sanitize_flux(unsafe { read_le_f32(prev_ro, j) });
                        if s > ref_max {
                            ref_max = s;
                        }
                    }
                    let cur = sanitize_flux(unsafe { read_le_f32(curr_ro, k) });
                    let diff = cur - ref_max;
                    if diff > 0.0 {
                        impact_sf += diff;
                    }
                }
            }

            let mut whoosh_sf = 0.0f32;
            let mut whoosh_sfm = 0.0f32;
            let c_who0 = who0.min(n);
            let c_who1 = who1.min(n);
            if c_who0 < c_who1 {
                let eps = 1e-10f64;
                let mut log_sum = 0.0f64;
                let mut pow_sum = 0.0f64;
                let count = (c_who1 - c_who0) as f64;
                for k in c_who0..c_who1 {
                    let lo = k.saturating_sub(radius);
                    let hi = k.saturating_add(radius).min(n - 1);
                    let mut ref_max = 0.0f32;
                    for j in lo..=hi {
                        let s = sanitize_flux(unsafe { read_le_f32(prev_ro, j) });
                        if s > ref_max {
                            ref_max = s;
                        }
                    }
                    let cur = sanitize_flux(unsafe { read_le_f32(curr_ro, k) });
                    let diff = cur - ref_max;
                    if diff > 0.0 {
                        whoosh_sf += diff;
                    }
                    let pwr = (cur as f64) * (cur as f64);
                    pow_sum += pwr;
                    log_sum += (pwr + eps).ln();
                }
                let arith_mean = pow_sum / count;
                if arith_mean > 1e-12 {
                    let geom_mean = (log_sum / count).exp();
                    whoosh_sfm = ((geom_mean / (arith_mean + eps)) as f32).clamp(0.0, 1.0);
                }
            }

            let imp_out = if impact_sf.is_finite() {
                flush_denormal(impact_sf)
            } else if impact_sf.is_infinite() && impact_sf.is_sign_positive() {
                f32::MAX
            } else {
                0.0
            };
            let who_out = if whoosh_sf.is_finite() {
                flush_denormal(whoosh_sf)
            } else if whoosh_sf.is_infinite() && whoosh_sf.is_sign_positive() {
                f32::MAX
            } else {
                0.0
            };
            let sfm_weight = ((whoosh_sfm - 0.08) / 0.22).clamp(0.0, 1.0);
            let gated_raw = who_out * sfm_weight;
            let gated_who = if gated_raw.is_finite() {
                flush_denormal(gated_raw)
            } else {
                0.0
            };

            unsafe {
                write_le_f32(out_rw, 0, imp_out);
                write_le_f32(out_rw, 1, who_out);
                write_le_f32(out_rw, 2, flush_denormal(whoosh_sfm));
                write_le_f32(out_rw, 3, gated_who);
            }
            1
        });
        res.unwrap_or(-4)
    }

    /// Zero-GC Sparse Lucas-Kanade Optical Flow over DirectByteBuffers ([UI-15]).
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeSparseLkTrack(
        env: JNIEnv,
        _class: JClass,
        prev_y_buf: JByteBuffer,
        curr_y_buf: JByteBuffer,
        width: jint,
        height: jint,
        pts_xy_buf: JByteBuffer,
        out_xy_buf: JByteBuffer,
        out_status_buf: JByteBuffer,
        num_points: jint,
        win_radius: jint,
        max_iters: jint,
    ) -> jint {
        if width < 3 || height < 3 || num_points <= 0 {
            return -3;
        }
        let w = width as usize;
        let h = height as usize;
        let n_pts = num_points as usize;
        let frame_len = match w.checked_mul(h) {
            Some(v) => v,
            None => return -3,
        };
        let xy_bytes = match n_pts.checked_mul(2 * std::mem::size_of::<f32>()) {
            Some(v) => v,
            None => return -3,
        };
        let status_bytes = match n_pts.checked_mul(std::mem::size_of::<f32>()) {
            Some(v) => v,
            None => return -3,
        };

        let prev_ptr = match env.get_direct_buffer_address(&prev_y_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let curr_ptr = match env.get_direct_buffer_address(&curr_y_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let pts_ptr = match env.get_direct_buffer_address(&pts_xy_buf) {
            Ok(ptr) if !ptr.is_null() => ptr as *const u8,
            _ => return -1,
        };
        let out_xy_ptr = match env.get_direct_buffer_address(&out_xy_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };
        let out_status_ptr = match env.get_direct_buffer_address(&out_status_buf) {
            Ok(ptr) if !ptr.is_null() => ptr,
            _ => return -2,
        };

        let prev_cap = env.get_direct_buffer_capacity(&prev_y_buf).unwrap_or(0);
        let curr_cap = env.get_direct_buffer_capacity(&curr_y_buf).unwrap_or(0);
        let pts_cap = env.get_direct_buffer_capacity(&pts_xy_buf).unwrap_or(0);
        let out_xy_cap = env.get_direct_buffer_capacity(&out_xy_buf).unwrap_or(0);
        let out_status_cap = env.get_direct_buffer_capacity(&out_status_buf).unwrap_or(0);
        if prev_cap < frame_len
            || curr_cap < frame_len
            || pts_cap < xy_bytes
            || out_xy_cap < xy_bytes
            || out_status_cap < status_bytes
        {
            return -3;
        }

        let prev_addr = prev_ptr as usize;
        let curr_addr = curr_ptr as usize;
        let pts_addr = pts_ptr as usize;
        let out_xy_addr = out_xy_ptr as usize;
        let out_status_addr = out_status_ptr as usize;
        if ranges_overlap_sizes(out_xy_addr, xy_bytes, prev_addr, frame_len)
            || ranges_overlap_sizes(out_xy_addr, xy_bytes, curr_addr, frame_len)
            || (out_xy_addr != pts_addr && ranges_overlap_sizes(out_xy_addr, xy_bytes, pts_addr, xy_bytes))
            || ranges_overlap_sizes(out_xy_addr, xy_bytes, out_status_addr, status_bytes)
            || ranges_overlap_sizes(out_status_addr, status_bytes, prev_addr, frame_len)
            || ranges_overlap_sizes(out_status_addr, status_bytes, curr_addr, frame_len)
            || ranges_overlap_sizes(out_status_addr, status_bytes, pts_addr, xy_bytes)
        {
            return -5;
        }

        let eff_r = if win_radius <= 0 {
            SPARSE_LK_DEFAULT_WIN_RADIUS
        } else {
            (win_radius as usize).min(SPARSE_LK_MAX_WIN_RADIUS)
        };
        let eff_iters = if max_iters <= 0 {
            SPARSE_LK_DEFAULT_MAX_ITERS
        } else {
            (max_iters as usize).min(SPARSE_LK_MAX_ITERS)
        };

        let res = catch_unwind(|| {
            let prev_slice = unsafe { std::slice::from_raw_parts(prev_addr as *const u8, frame_len) };
            let curr_slice = unsafe { std::slice::from_raw_parts(curr_addr as *const u8, frame_len) };
            let pts_ro = pts_addr as *const u8;
            let out_xy_rw = out_xy_addr as *mut u8;
            let out_status_rw = out_status_addr as *mut u8;

            let mut in_chunk = [0.0f32; SPARSE_LK_CHUNK_POINTS * 2];
            let mut out_chunk = [0.0f32; SPARSE_LK_CHUNK_POINTS * 2];
            let mut status_chunk = [0.0f32; SPARSE_LK_CHUNK_POINTS];
            let mut total_tracked = 0usize;

            let mut offset = 0usize;
            while offset < n_pts {
                let count = (n_pts - offset).min(SPARSE_LK_CHUNK_POINTS);
                for i in 0..count {
                    let g = offset + i;
                    in_chunk[2 * i] = unsafe { read_le_f32(pts_ro, 2 * g) };
                    in_chunk[2 * i + 1] = unsafe { read_le_f32(pts_ro, 2 * g + 1) };
                }
                total_tracked += sparse_lk_track_points(
                    prev_slice,
                    curr_slice,
                    w,
                    h,
                    &in_chunk[..count * 2],
                    &mut out_chunk[..count * 2],
                    &mut status_chunk[..count],
                    eff_r,
                    eff_iters,
                );
                for i in 0..count {
                    let g = offset + i;
                    unsafe {
                        write_le_f32(out_xy_rw, 2 * g, out_chunk[2 * i]);
                        write_le_f32(out_xy_rw, 2 * g + 1, out_chunk[2 * i + 1]);
                        write_le_f32(out_status_rw, g, status_chunk[i]);
                    }
                }
                offset += count;
            }
            total_tracked as jint
        });
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeAggregateChunkGateProb(
        _env: JNIEnv,
        _class: JClass,
        weighted_sum: jdouble,
        weight_total: jlong,
    ) -> jfloat {
        catch_unwind(|| aggregate_chunk_gate_prob(weighted_sum, weight_total)).unwrap_or(f32::NAN)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeTopKMeanProbDirect(
        env: JNIEnv,
        _class: JClass,
        values_buf: JByteBuffer,
        count: jint,
        top_k_frac: jfloat,
        min_k: jint,
    ) -> jfloat {
        if count <= 0 {
            return f32::NAN;
        }
        let n = count as usize;
        let req_bytes = match n.checked_mul(std::mem::size_of::<f32>()) {
            Some(b) => b,
            None => return f32::NAN,
        };
        let ptr = match env.get_direct_buffer_address(&values_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return f32::NAN,
        };
        if env.get_direct_buffer_capacity(&values_buf).unwrap_or(0) < req_bytes {
            return f32::NAN;
        }
        let addr = ptr as usize;
        let safe_min_k = min_k.max(1) as usize;
        catch_unwind(|| {
            let p = addr as *const u8;
            if n <= MINIVAR_POOL_STACK_CAP {
                let mut tmp = [0.0f32; MINIVAR_POOL_STACK_CAP];
                for i in 0..n {
                    tmp[i] = unsafe { read_le_f32(p, i) };
                }
                top_k_mean_prob(&tmp[..n], top_k_frac, safe_min_k)
            } else {
                let mut tmp = Vec::with_capacity(n);
                for i in 0..n {
                    tmp.push(unsafe { read_le_f32(p, i) });
                }
                top_k_mean_prob(&tmp, top_k_frac, safe_min_k)
            }
        })
        .unwrap_or(f32::NAN)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeTrimmedMeanProbDirect(
        env: JNIEnv,
        _class: JClass,
        values_buf: JByteBuffer,
        count: jint,
    ) -> jfloat {
        if count <= 0 {
            return f32::NAN;
        }
        let n = count as usize;
        let req_bytes = match n.checked_mul(std::mem::size_of::<f32>()) {
            Some(b) => b,
            None => return f32::NAN,
        };
        let ptr = match env.get_direct_buffer_address(&values_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return f32::NAN,
        };
        if env.get_direct_buffer_capacity(&values_buf).unwrap_or(0) < req_bytes {
            return f32::NAN;
        }
        let addr = ptr as usize;
        catch_unwind(|| {
            let p = addr as *const u8;
            if n <= MINIVAR_POOL_STACK_CAP {
                let mut tmp = [0.0f32; MINIVAR_POOL_STACK_CAP];
                for i in 0..n {
                    tmp[i] = unsafe { read_le_f32(p, i) };
                }
                trimmed_mean_prob(&tmp[..n])
            } else {
                let mut tmp = Vec::with_capacity(n);
                for i in 0..n {
                    tmp.push(unsafe { read_le_f32(p, i) });
                }
                trimmed_mean_prob(&tmp)
            }
        })
        .unwrap_or(f32::NAN)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeEvaluateMiniVarGateDirect(
        env: JNIEnv,
        _class: JClass,
        params_buf: JByteBuffer,
        mini_var_enabled: jboolean,
        out_buf: JByteBuffer,
    ) -> jint {
        let req_in = MINIVAR_GATE_PARAM_FLOATS * std::mem::size_of::<f32>();
        let req_out = MINIVAR_GATE_OUT_FLOATS * std::mem::size_of::<f32>();
        let in_ptr = match env.get_direct_buffer_address(&params_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let out_ptr = match env.get_direct_buffer_address(&out_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        if env.get_direct_buffer_capacity(&params_buf).unwrap_or(0) < req_in
            || env.get_direct_buffer_capacity(&out_buf).unwrap_or(0) < req_out
        {
            return -3;
        }
        let in_addr = in_ptr as usize;
        let out_addr = out_ptr as usize;
        if ranges_overlap_sizes(in_addr, req_in, out_addr, req_out) {
            return -5;
        }
        let enabled = mini_var_enabled != 0;
        let res = catch_unwind(|| {
            let p = in_addr as *const u8;
            let o = out_addr as *mut u8;
            let inp = MiniVarGateInput {
                pose_prob: unsafe { read_le_f32(p, 0) },
                handle_prob: unsafe { read_le_f32(p, 1) },
                eye_scale_conf: unsafe { read_le_f32(p, 2) },
                whip_prob: unsafe { read_le_f32(p, 3) },
                audio_conf: unsafe { read_le_f32(p, 4) },
                global_gate_prob: unsafe { read_le_f32(p, 5) },
                mini_var_enabled: enabled,
                ropeless_veto_threshold: unsafe { read_le_f32(p, 6) },
                min_eye_scale_confidence: unsafe { read_le_f32(p, 7) },
                max_ears_for_veto: unsafe { read_le_f32(p, 8) },
                strong_eyes_override_threshold: unsafe { read_le_f32(p, 9) },
                strong_eyes_override_min_scale: unsafe { read_le_f32(p, 10) },
                studio_global_gate_threshold: unsafe { read_le_f32(p, 11) },
                strong_eyes_positive_shield: unsafe { read_le_f32(p, 12) },
                strong_eyes_positive_shield_min_scale: unsafe { read_le_f32(p, 13) },
                strong_eyes_positive_shield_min_gate: unsafe { read_le_f32(p, 14) },
            };
            let out = evaluate_mini_var_gate(&inp);
            unsafe {
                write_le_f32(o, 0, out.status_code as f32);
                write_le_f32(o, 1, out.reason_code as f32);
                write_le_f32(o, 2, out.active_refs as f32);
                write_le_f32(o, 3, if out.ropeless_veto { 1.0 } else { 0.0 });
                write_le_f32(o, 4, if out.global_gate_veto { 1.0 } else { 0.0 });
                write_le_f32(o, 5, if out.eyes_veto { 1.0 } else { 0.0 });
                write_le_f32(o, 6, if out.eyes_clear_ropeless { 1.0 } else { 0.0 });
                write_le_f32(o, 7, if out.ears_agree_or_unavail { 1.0 } else { 0.0 });
                write_le_f32(o, 8, if out.strong_eyes_override { 1.0 } else { 0.0 });
                write_le_f32(o, 9, if out.strong_eyes_positive_shield { 1.0 } else { 0.0 });
                write_le_f32(o, 10, out.fused_raw);
                write_le_f32(o, 11, out.fused_final);
                write_le_f32(o, 12, out.w_pose);
                write_le_f32(o, 13, out.w_eyes);
                write_le_f32(o, 14, out.w_ears);
                write_le_f32(o, 15, out.total_w);
            }
            out.status_code as jint
        });
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeFftRadix2InPlaceDirect(
        env: JNIEnv,
        _class: JClass,
        re_buf: JByteBuffer,
        im_buf: JByteBuffer,
        n: jint,
    ) -> jint {
        let res = catch_unwind(|| {
            if n < 2 || n > 16384 || (n & (n - 1)) != 0 {
                return -1;
            }
            let len = n as usize;
            let req_bytes = len.saturating_mul(4);
            let (re_ptr, re_cap) = match (
                env.get_direct_buffer_address(&re_buf),
                env.get_direct_buffer_capacity(&re_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_bytes => (p, c),
                _ => return -2,
            };
            let (im_ptr, im_cap) = match (
                env.get_direct_buffer_address(&im_buf),
                env.get_direct_buffer_capacity(&im_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_bytes => (p, c),
                _ => return -2,
            };
            let _ = (re_cap, im_cap);
            if ranges_overlap(re_ptr as usize, im_ptr as usize, req_bytes) {
                return -3;
            }
            if len <= 4096 {
                let mut re = [0.0f32; 4096];
                let mut im = [0.0f32; 4096];
                unsafe {
                    for i in 0..len {
                        re[i] = read_le_f32(re_ptr, i);
                        im[i] = read_le_f32(im_ptr, i);
                    }
                }
                if !fft_radix2_in_place(&mut re[..len], &mut im[..len]) {
                    return -1;
                }
                unsafe {
                    for i in 0..len {
                        write_le_f32(re_ptr, i, re[i]);
                        write_le_f32(im_ptr, i, im[i]);
                    }
                }
            } else {
                let mut re = vec![0.0f32; len];
                let mut im = vec![0.0f32; len];
                unsafe {
                    for i in 0..len {
                        re[i] = read_le_f32(re_ptr, i);
                        im[i] = read_le_f32(im_ptr, i);
                    }
                }
                if !fft_radix2_in_place(&mut re, &mut im) {
                    return -1;
                }
                unsafe {
                    for i in 0..len {
                        write_le_f32(re_ptr, i, re[i]);
                        write_le_f32(im_ptr, i, im[i]);
                    }
                }
            }
            len as jint
        });
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeComputeRef3LogMel2ChDirect(
        env: JNIEnv,
        _class: JClass,
        pcm_buf: JByteBuffer,
        length: jint,
        apply_hpf: jboolean,
        out_spec_buf: JByteBuffer,
    ) -> jfloat {
        let res = catch_unwind(|| {
            if length <= 0 || length > 262_144 {
                return -1.0f32;
            }
            let len = length as usize;
            let req_in = len.saturating_mul(4);
            let req_out = REF3_SPEC_LEN.saturating_mul(4);
            let pcm_ptr = match (
                env.get_direct_buffer_address(&pcm_buf),
                env.get_direct_buffer_capacity(&pcm_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_in => p,
                _ => return -1.0f32,
            };
            let out_ptr = match (
                env.get_direct_buffer_address(&out_spec_buf),
                env.get_direct_buffer_capacity(&out_spec_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_out => p,
                _ => return -1.0f32,
            };
            if ranges_overlap_sizes(pcm_ptr as usize, req_in, out_ptr as usize, req_out) {
                return -1.0f32;
            }
            let mut pcm = vec![0.0f32; len];
            unsafe {
                for (i, slot) in pcm.iter_mut().enumerate() {
                    *slot = read_le_f32(pcm_ptr, i);
                }
            }
            let mut out_spec = vec![0.0f32; REF3_SPEC_LEN];
            let perc = compute_ref3_log_mel_2ch(&pcm, apply_hpf != 0, true, &mut out_spec);
            unsafe {
                for (i, &val) in out_spec.iter().enumerate() {
                    write_le_f32(out_ptr, i, val);
                }
            }
            perc
        });
        res.unwrap_or(-1.0f32)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeComputeEyeScaleConfidence(
        _env: JNIEnv,
        _class: JClass,
        torso_px: jfloat,
        frame_height_px: jfloat,
        raw_bitmap_min_dim_px: jint,
        raw_crop_side_px: jfloat,
    ) -> jfloat {
        let res = catch_unwind(|| {
            if raw_bitmap_min_dim_px < 0 {
                compute_eye_scale_confidence(torso_px, frame_height_px)
            } else {
                compute_resolution_aware_eye_scale_confidence(
                    torso_px,
                    frame_height_px,
                    raw_bitmap_min_dim_px,
                    raw_crop_side_px,
                )
            }
        });
        res.unwrap_or(0.0)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeCropSquareRgbU8Direct(
        env: JNIEnv,
        _class: JClass,
        roi_pixels_buf: JByteBuffer,
        roi_w: jint,
        roi_h: jint,
        min_x: jint,
        min_y: jint,
        cx: jfloat,
        cy: jfloat,
        side_px: jfloat,
        out_size: jint,
        rotation_degrees: jint,
        out_rgb_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(|| {
            if roi_w <= 0 || roi_h <= 0 || out_size <= 0 || out_size > 512 {
                return -1;
            }
            let roi_count = match (roi_w as usize).checked_mul(roi_h as usize) {
                Some(v) if v <= 4_194_304 => v,
                _ => return -1,
            };
            let req_in = roi_count.saturating_mul(4);
            let out_bytes = (out_size as usize)
                .saturating_mul(out_size as usize)
                .saturating_mul(3);
            let roi_ptr = match (
                env.get_direct_buffer_address(&roi_pixels_buf),
                env.get_direct_buffer_capacity(&roi_pixels_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_in => p,
                _ => return -2,
            };
            let out_ptr = match (
                env.get_direct_buffer_address(&out_rgb_buf),
                env.get_direct_buffer_capacity(&out_rgb_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= out_bytes => p,
                _ => return -2,
            };
            if ranges_overlap_sizes(roi_ptr as usize, req_in, out_ptr as usize, out_bytes) {
                return -3;
            }
            let mut roi = vec![0u32; roi_count];
            unsafe {
                for (i, slot) in roi.iter_mut().enumerate() {
                    *slot = read_le_u32(roi_ptr, i);
                }
            }
            let mut out = vec![0u8; out_bytes];
            if !crop_square_rgb_u8_from_argb(
                &roi,
                roi_w,
                roi_h,
                min_x,
                min_y,
                cx,
                cy,
                side_px,
                out_size,
                rotation_degrees,
                &mut out,
            ) {
                return -1;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(out.as_ptr(), out_ptr, out_bytes);
            }
            out_bytes as jint
        });
        res.unwrap_or(-4)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeDecodeSimCcDirect(
        env: JNIEnv,
        _class: JClass,
        simcc_x_buf: JByteBuffer,
        simcc_y_buf: JByteBuffer,
        num_keypoints: jint,
        num_bins_x: jint,
        num_bins_y: jint,
        split_ratio: jfloat,
        window_radius: jint,
        temperature: jfloat,
        out_xyc_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(|| {
            if num_keypoints <= 0 || num_bins_x <= 0 || num_bins_y <= 0 || num_keypoints > 256 {
                return -1;
            }
            let k = num_keypoints as usize;
            let bx = num_bins_x as usize;
            let by = num_bins_y as usize;
            let count_x = match k.checked_mul(bx) {
                Some(v) if v <= 1_048_576 => v,
                _ => return -1,
            };
            let count_y = match k.checked_mul(by) {
                Some(v) if v <= 1_048_576 => v,
                _ => return -1,
            };
            let count_out = k * 3;
            let req_x = count_x * 4;
            let req_y = count_y * 4;
            let req_out = count_out * 4;

            let x_ptr = match (
                env.get_direct_buffer_address(&simcc_x_buf),
                env.get_direct_buffer_capacity(&simcc_x_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_x => p,
                _ => return -2,
            };
            let y_ptr = match (
                env.get_direct_buffer_address(&simcc_y_buf),
                env.get_direct_buffer_capacity(&simcc_y_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_y => p,
                _ => return -2,
            };
            let out_ptr = match (
                env.get_direct_buffer_address(&out_xyc_buf),
                env.get_direct_buffer_capacity(&out_xyc_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_out => p,
                _ => return -2,
            };
            if ranges_overlap_sizes(x_ptr as usize, req_x, out_ptr as usize, req_out)
                || ranges_overlap_sizes(y_ptr as usize, req_y, out_ptr as usize, req_out)
            {
                return -3;
            }
            let mut sx = vec![0.0f32; count_x];
            let mut sy = vec![0.0f32; count_y];
            unsafe {
                for (i, slot) in sx.iter_mut().enumerate() {
                    *slot = read_le_f32(x_ptr, i);
                }
                for (i, slot) in sy.iter_mut().enumerate() {
                    *slot = read_le_f32(y_ptr, i);
                }
            }
            let mut out = vec![0.0f32; count_out];
            if !decode_simcc_1d(
                &sx,
                &sy,
                k,
                bx,
                by,
                split_ratio,
                window_radius,
                temperature,
                &mut out,
            ) {
                return -1;
            }
            unsafe {
                for (i, &v) in out.iter().enumerate() {
                    write_le_f32(out_ptr, i, v);
                }
            }
            count_out as jint
        });
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeEvalCatmullRom6ChDirect(
        env: JNIEnv,
        _class: JClass,
        in_buf: JByteBuffer,
        count: jint,
        u: jfloat,
        out_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(|| {
            if count <= 0 || count > 256 {
                return -1;
            }
            let n = count as usize;
            let in_floats = n * 24;
            let out_floats = n * 6;
            let req_in = in_floats * 4;
            let req_out = out_floats * 4;
            let in_ptr = match (
                env.get_direct_buffer_address(&in_buf),
                env.get_direct_buffer_capacity(&in_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_in => p,
                _ => return -2,
            };
            let out_ptr = match (
                env.get_direct_buffer_address(&out_buf),
                env.get_direct_buffer_capacity(&out_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_out => p,
                _ => return -2,
            };
            if ranges_overlap_sizes(in_ptr as usize, req_in, out_ptr as usize, req_out) {
                return -3;
            }
            if n <= 64 {
                let mut inp = [0.0f32; 64 * 24];
                let mut out = [0.0f32; 64 * 6];
                unsafe {
                    for i in 0..in_floats {
                        inp[i] = read_le_f32(in_ptr, i);
                    }
                }
                if !eval_catmull_rom_6ch_batch(&inp[..in_floats], n, u, &mut out[..out_floats]) {
                    return -1;
                }
                unsafe {
                    for i in 0..out_floats {
                        write_le_f32(out_ptr, i, out[i]);
                    }
                }
            } else {
                let mut inp = vec![0.0f32; in_floats];
                unsafe {
                    for (i, slot) in inp.iter_mut().enumerate() {
                        *slot = read_le_f32(in_ptr, i);
                    }
                }
                let mut out = vec![0.0f32; out_floats];
                if !eval_catmull_rom_6ch_batch(&inp, n, u, &mut out) {
                    return -1;
                }
                unsafe {
                    for (i, &v) in out.iter().enumerate() {
                        write_le_f32(out_ptr, i, v);
                    }
                }
            }
            out_floats as jint
        });
        res.unwrap_or(-4)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeOneEuroPoseStepDirect(
        env: JNIEnv,
        _class: JClass,
        in_state_buf: JByteBuffer,
        flags_buf: JByteBuffer,
        count: jint,
        dt_sec: jfloat,
        min_cutoff: jfloat,
        beta: jfloat,
        d_cutoff: jfloat,
        hard_reset: jboolean,
        out_state_buf: JByteBuffer,
    ) -> jint {
        // in_state_buf floats: 8 * count -> [raw_x, raw_y, raw_z, norm_x, norm_y, norm_z, dx_ema, dy_ema]
        // flags_buf bytes: 3 * count -> [raw_valid, prev_valid, out_valid]
        // out_state_buf floats: 5 * count -> [norm_x, norm_y, norm_z, dx_ema, dy_ema]
        let res = catch_unwind(|| {
            if count <= 0 || count > 256 {
                return -1;
            }
            let n = count as usize;
            let req_in = n * 8 * 4;
            let req_flags = n * 3;
            let req_out = n * 5 * 4;

            let in_ptr = match (
                env.get_direct_buffer_address(&in_state_buf),
                env.get_direct_buffer_capacity(&in_state_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_in => p,
                _ => return -2,
            };
            let flags_ptr = match (
                env.get_direct_buffer_address(&flags_buf),
                env.get_direct_buffer_capacity(&flags_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_flags => p,
                _ => return -2,
            };
            let out_ptr = match (
                env.get_direct_buffer_address(&out_state_buf),
                env.get_direct_buffer_capacity(&out_state_buf),
            ) {
                (Ok(p), Ok(c)) if !p.is_null() && c >= req_out => p,
                _ => return -2,
            };
            if ranges_overlap_sizes(in_ptr as usize, req_in, out_ptr as usize, req_out)
                || ranges_overlap_sizes(flags_ptr as usize, req_flags, out_ptr as usize, req_out)
                || ranges_overlap_sizes(in_ptr as usize, req_in, flags_ptr as usize, req_flags)
            {
                return -3;
            }

            let mut raw_x = [0.0f32; 256];
            let mut raw_y = [0.0f32; 256];
            let mut raw_z = [0.0f32; 256];
            let mut norm_x = [0.0f32; 256];
            let mut norm_y = [0.0f32; 256];
            let mut norm_z = [0.0f32; 256];
            let mut dx_ema = [0.0f32; 256];
            let mut dy_ema = [0.0f32; 256];
            let mut raw_valid = [0u8; 256];
            let mut prev_valid = [0u8; 256];
            let mut out_valid = [0u8; 256];

            unsafe {
                for i in 0..n {
                    raw_x[i] = read_le_f32(in_ptr, i);
                    raw_y[i] = read_le_f32(in_ptr, n + i);
                    raw_z[i] = read_le_f32(in_ptr, 2 * n + i);
                    norm_x[i] = read_le_f32(in_ptr, 3 * n + i);
                    norm_y[i] = read_le_f32(in_ptr, 4 * n + i);
                    norm_z[i] = read_le_f32(in_ptr, 5 * n + i);
                    dx_ema[i] = read_le_f32(in_ptr, 6 * n + i);
                    dy_ema[i] = read_le_f32(in_ptr, 7 * n + i);
                    raw_valid[i] = *flags_ptr.add(i);
                    prev_valid[i] = *flags_ptr.add(n + i);
                    out_valid[i] = *flags_ptr.add(2 * n + i);
                }
            }

            if !one_euro_pose_step(
                &raw_x[..n],
                &raw_y[..n],
                &raw_z[..n],
                &raw_valid[..n],
                &prev_valid[..n],
                n,
                dt_sec,
                min_cutoff,
                beta,
                d_cutoff,
                hard_reset != 0,
                &mut norm_x[..n],
                &mut norm_y[..n],
                &mut norm_z[..n],
                &mut dx_ema[..n],
                &mut dy_ema[..n],
                &mut out_valid[..n],
            ) {
                return -1;
            }

            unsafe {
                for i in 0..n {
                    write_le_f32(out_ptr, i, norm_x[i]);
                    write_le_f32(out_ptr, n + i, norm_y[i]);
                    write_le_f32(out_ptr, 2 * n + i, norm_z[i]);
                    write_le_f32(out_ptr, 3 * n + i, dx_ema[i]);
                    write_le_f32(out_ptr, 4 * n + i, dy_ema[i]);
                    *flags_ptr.add(2 * n + i) = out_valid[i];
                }
            }
            n as jint
        });
        res.unwrap_or(-4)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeRtsZeroPhaseKalman1DDirect(
        env: JNIEnv,
        _class: JClass,
        meas_buf: JByteBuffer,
        conf_buf: JByteBuffer,
        has_meas_buf: JByteBuffer,
        dt_buf: JByteBuffer,
        count: jint,
        start_idx: jint,
        end_idx: jint,
        r_base: jfloat,
        q_accel: jfloat,
        out_pos_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            if count < 2 || start_idx < 0 || end_idx < start_idx || end_idx >= count {
                return -1;
            }
            let n = count as usize;
            let f_bytes = match n.checked_mul(4) {
                Some(v) => v,
                None => return -1,
            };
            let (meas_ptr, meas_cap) = match env.get_direct_buffer_address(&meas_buf) {
                Ok(p) => match env.get_direct_buffer_capacity(&meas_buf) {
                    Ok(c) => (p, c),
                    Err(_) => return -2,
                },
                Err(_) => return -2,
            };
            let (conf_ptr, conf_cap) = match env.get_direct_buffer_address(&conf_buf) {
                Ok(p) => match env.get_direct_buffer_capacity(&conf_buf) {
                    Ok(c) => (p, c),
                    Err(_) => return -2,
                },
                Err(_) => return -2,
            };
            let (has_ptr, has_cap) = match env.get_direct_buffer_address(&has_meas_buf) {
                Ok(p) => match env.get_direct_buffer_capacity(&has_meas_buf) {
                    Ok(c) => (p, c),
                    Err(_) => return -2,
                },
                Err(_) => return -2,
            };
            let (dt_ptr, dt_cap) = match env.get_direct_buffer_address(&dt_buf) {
                Ok(p) => match env.get_direct_buffer_capacity(&dt_buf) {
                    Ok(c) => (p, c),
                    Err(_) => return -2,
                },
                Err(_) => return -2,
            };
            let (out_ptr, out_cap) = match env.get_direct_buffer_address(&out_pos_buf) {
                Ok(p) => match env.get_direct_buffer_capacity(&out_pos_buf) {
                    Ok(c) => (p, c),
                    Err(_) => return -2,
                },
                Err(_) => return -2,
            };
            if meas_ptr.is_null()
                || conf_ptr.is_null()
                || has_ptr.is_null()
                || dt_ptr.is_null()
                || out_ptr.is_null()
                || meas_cap < f_bytes
                || conf_cap < f_bytes
                || has_cap < n
                || dt_cap < f_bytes
                || out_cap < f_bytes
            {
                return -2;
            }
            let out_addr = out_ptr as usize;
            if ranges_overlap_sizes(out_addr, f_bytes, meas_ptr as usize, f_bytes)
                || ranges_overlap_sizes(out_addr, f_bytes, conf_ptr as usize, f_bytes)
                || ranges_overlap_sizes(out_addr, f_bytes, has_ptr as usize, n)
                || ranges_overlap_sizes(out_addr, f_bytes, dt_ptr as usize, f_bytes)
            {
                return -3;
            }
            let mut meas = vec![0.0f32; n];
            let mut conf = vec![0.0f32; n];
            let mut has_meas = vec![0u8; n];
            let mut dt_arr = vec![0.0f32; n];
            let mut out_pos = vec![0.0f32; n];
            unsafe {
                for i in 0..n {
                    meas[i] = read_le_f32(meas_ptr, i);
                    conf[i] = read_le_f32(conf_ptr, i);
                    has_meas[i] = *has_ptr.add(i);
                    dt_arr[i] = read_le_f32(dt_ptr, i);
                }
            }
            if !rts_zero_phase_kalman_1d(
                &meas,
                &conf,
                &has_meas,
                &dt_arr,
                start_idx as usize,
                end_idx as usize,
                r_base,
                q_accel,
                &mut out_pos,
            ) {
                return -1;
            }
            unsafe {
                for i in (start_idx as usize)..=(end_idx as usize) {
                    write_le_f32(out_ptr, i, out_pos[i]);
                }
            }
            1
        }));
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeComputePercentileDirect(
        env: JNIEnv,
        _class: JClass,
        values_buf: JByteBuffer,
        count: jint,
        percentile: jfloat,
    ) -> jfloat {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jfloat {
            if count <= 0 {
                return f32::NAN;
            }
            let n = count as usize;
            let req_bytes = match n.checked_mul(4) {
                Some(v) => v,
                None => return f32::NAN,
            };
            let (ptr, cap) = match env.get_direct_buffer_address(&values_buf) {
                Ok(p) => match env.get_direct_buffer_capacity(&values_buf) {
                    Ok(c) => (p, c),
                    Err(_) => return f32::NAN,
                },
                Err(_) => return f32::NAN,
            };
            if ptr.is_null() || cap < req_bytes {
                return f32::NAN;
            }
            let mut values = vec![0.0f32; n];
            unsafe {
                for i in 0..n {
                    values[i] = read_le_f32(ptr, i);
                }
            }
            compute_percentile_f32(&values, n, percentile)
        }));
        res.unwrap_or(f32::NAN)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeComputeAutocorrelationSqiDirect(
        env: JNIEnv,
        _class: JClass,
        samples_buf: JByteBuffer,
        count: jint,
        min_lag: jint,
        max_lag: jint,
    ) -> jfloat {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jfloat {
            if count < 2 || min_lag <= 0 || max_lag < min_lag || max_lag >= count {
                return 0.0;
            }
            let n = count as usize;
            let req_bytes = match n.checked_mul(4) {
                Some(v) => v,
                None => return 0.0,
            };
            let (ptr, cap) = match env.get_direct_buffer_address(&samples_buf) {
                Ok(p) => match env.get_direct_buffer_capacity(&samples_buf) {
                    Ok(c) => (p, c),
                    Err(_) => return 0.0,
                },
                Err(_) => return 0.0,
            };
            if ptr.is_null() || cap < req_bytes {
                return 0.0;
            }
            let mut samples = vec![0.0f32; n];
            unsafe {
                for i in 0..n {
                    samples[i] = read_le_f32(ptr, i);
                }
            }
            compute_autocorrelation_sqi(&samples, n, min_lag as usize, max_lag as usize)
        }));
        res.unwrap_or(0.0)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeDecodeOfflineViterbiDpDirect(
        env: JNIEnv,
        _class: JClass,
        ts_ms_buf: JByteBuffer,
        p_jump_buf: JByteBuffer,
        p_active_buf: JByteBuffer,
        p_trip_buf: JByteBuffer,
        lift_mm_buf: JByteBuffer,
        distal_conf_buf: JByteBuffer,
        flags_buf: JByteBuffer,
        count: jint,
        score_threshold: jfloat,
        active_weight: jfloat,
        min_refractory_ms: jlong,
        min_kinematic_lift: jfloat,
        min_hip_lift: jfloat,
        min_distal_conf: jfloat,
        default_leg_height_mm: jfloat,
        offline_split_gap_ms: jlong,
        out_frame_idx_buf: JByteBuffer,
        out_ts_ms_buf: JByteBuffer,
        out_sub_ms_buf: JByteBuffer,
        out_scores_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            if count < 3 {
                return 0;
            }
            let n = count as usize;
            let req_f32 = match n.checked_mul(4) { Some(v) => v, None => return -1 };
            let req_i64 = match n.checked_mul(8) { Some(v) => v, None => return -1 };

            let get_buf = |buf: &JByteBuffer, req: usize| -> Option<*mut u8> {
                let p = env.get_direct_buffer_address(buf).ok()?;
                let c = env.get_direct_buffer_capacity(buf).ok()?;
                if p.is_null() || c < req { None } else { Some(p) }
            };

            let p_ts = match get_buf(&ts_ms_buf, req_i64) { Some(p) => p, None => return -1 };
            let p_j = match get_buf(&p_jump_buf, req_f32) { Some(p) => p, None => return -1 };
            let p_a = match get_buf(&p_active_buf, req_f32) { Some(p) => p, None => return -1 };
            let p_t = match get_buf(&p_trip_buf, req_f32) { Some(p) => p, None => return -1 };
            let p_l = match get_buf(&lift_mm_buf, req_f32) { Some(p) => p, None => return -1 };
            let p_d = match get_buf(&distal_conf_buf, req_f32) { Some(p) => p, None => return -1 };
            let p_fl = match get_buf(&flags_buf, n) { Some(p) => p, None => return -1 };
            let o_fi = match get_buf(&out_frame_idx_buf, req_f32) { Some(p) => p, None => return -1 };
            let o_ts = match get_buf(&out_ts_ms_buf, req_i64) { Some(p) => p, None => return -1 };
            let o_sub = match get_buf(&out_sub_ms_buf, req_i64) { Some(p) => p, None => return -1 };
            let o_sc = match get_buf(&out_scores_buf, req_f32) { Some(p) => p, None => return -1 };

            let mut ts_ms = vec![0i64; n];
            let mut pj = vec![0.0f32; n];
            let mut pa = vec![0.0f32; n];
            let mut pt = vec![0.0f32; n];
            let mut lm = vec![0.0f32; n];
            let mut dc = vec![0.0f32; n];
            let mut fl = vec![0u8; n];
            unsafe {
                for i in 0..n {
                    ts_ms[i] = read_le_i64(p_ts, i);
                    pj[i] = read_le_f32(p_j, i);
                    pa[i] = read_le_f32(p_a, i);
                    pt[i] = read_le_f32(p_t, i);
                    lm[i] = read_le_f32(p_l, i);
                    dc[i] = read_le_f32(p_d, i);
                    fl[i] = *p_fl.add(i);
                }
            }

            let mut out_fi = vec![0i32; n];
            let mut out_ts = vec![0i64; n];
            let mut out_sub = vec![0.0f64; n];
            let mut out_sc = vec![0.0f32; n];

            let kept = decode_offline_viterbi_dp(
                &ts_ms,
                &pj,
                &pa,
                &pt,
                &lm,
                &dc,
                &fl,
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

            unsafe {
                for k in 0..kept {
                    write_le_u32(o_fi, k, out_fi[k] as u32);
                    write_le_i64(o_ts, k, out_ts[k]);
                    write_le_f64(o_sub, k, out_sub[k]);
                    write_le_f32(o_sc, k, out_sc[k]);
                }
            }
            kept as jint
        }));
        res.unwrap_or(-1)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeExtractJvf8StepDirect(
        env: JNIEnv,
        _class: JClass,
        state_buf: JByteBuffer,
        in_frame_buf: JByteBuffer,
        out_frame_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            let get_buf = |buf: &JByteBuffer, req: usize| -> Result<*mut u8, jint> {
                let p = match env.get_direct_buffer_address(buf) {
                    Ok(ptr) if !ptr.is_null() => ptr,
                    _ => return Err(-1),
                };
                let c = env.get_direct_buffer_capacity(buf).unwrap_or(0);
                if c < req {
                    return Err(-3);
                }
                Ok(p)
            };
            let st_ptr = match get_buf(&state_buf, JVF8_STATE_BYTES) {
                Ok(p) => p,
                Err(-1) => return -2,
                Err(code) => return code,
            };
            let in_ptr = match get_buf(&in_frame_buf, JVF8_IN_BYTES) {
                Ok(p) => p,
                Err(code) => return code,
            };
            let out_ptr = match get_buf(&out_frame_buf, JVF8_OUT_BYTES) {
                Ok(p) => p,
                Err(-1) => return -2,
                Err(code) => return code,
            };

            let st_addr = st_ptr as usize;
            let in_addr = in_ptr as usize;
            let out_addr = out_ptr as usize;
            if ranges_overlap_sizes(st_addr, JVF8_STATE_BYTES, in_addr, JVF8_IN_BYTES)
                || ranges_overlap_sizes(st_addr, JVF8_STATE_BYTES, out_addr, JVF8_OUT_BYTES)
                || ranges_overlap_sizes(in_addr, JVF8_IN_BYTES, out_addr, JVF8_OUT_BYTES)
            {
                return -5;
            }

            let mut st_copy = [0u8; JVF8_STATE_BYTES];
            let mut in_copy = [0u8; JVF8_IN_BYTES];
            let mut out_copy = [0u8; JVF8_OUT_BYTES];
            unsafe {
                std::ptr::copy_nonoverlapping(st_ptr as *const u8, st_copy.as_mut_ptr(), JVF8_STATE_BYTES);
                std::ptr::copy_nonoverlapping(in_ptr as *const u8, in_copy.as_mut_ptr(), JVF8_IN_BYTES);
            }

            let Some(mut extractor) = Jvf8ExtractorState::from_le_bytes(&st_copy) else {
                return -3;
            };
            let Some(inp) = decode_jvf8_input_le(&in_copy) else {
                return -3;
            };
            let out = extractor.step(&inp);
            if !extractor.to_le_bytes(&mut st_copy) || !encode_jvf8_output_le(&out, &mut out_copy) {
                return -3;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(st_copy.as_ptr(), st_ptr, JVF8_STATE_BYTES);
                std::ptr::copy_nonoverlapping(out_copy.as_ptr(), out_ptr, JVF8_OUT_BYTES);
            }
            1
        }));
        res.unwrap_or(-4)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeClassifyMultiplicity(
        _env: JNIEnv,
        _class: JClass,
        flight_ms: jlong,
        jump_amplitude: jfloat,
        rolling_jump_amp: jfloat,
        multi_pass_evidence: jint,
        neural_ready: jboolean,
        neural_rope_idx: jint,
        neural_rope_logit: jfloat,
    ) -> jint {
        let res = catch_unwind(|| {
            classify_multiplicity(
                flight_ms,
                jump_amplitude,
                rolling_jump_amp,
                multi_pass_evidence,
                neural_ready != 0,
                neural_rope_idx,
                neural_rope_logit,
            )
        });
        res.unwrap_or(MULT_SINGLE_UNDER)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeEvaluateEb2dGeometryDirect(
        env: JNIEnv,
        _class: JClass,
        in_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            let ptr = match env.get_direct_buffer_address(&in_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            let cap = env.get_direct_buffer_capacity(&in_buf).unwrap_or(0);
            if cap < EB2D_IN_BYTES {
                return -3;
            }
            let flags = unsafe { read_le_u32(ptr, 0) };
            let ok = evaluate_eb_2d_geometry(
                (flags & 1) != 0,
                (flags & 2) != 0,
                unsafe { read_le_f32(ptr, 1) },
                unsafe { read_le_f32(ptr, 2) },
                unsafe { read_le_f32(ptr, 3) },
                unsafe { read_le_f32(ptr, 4) },
                unsafe { read_le_f32(ptr, 5) },
                unsafe { read_le_f32(ptr, 6) },
                unsafe { read_le_f32(ptr, 7) },
                unsafe { read_le_f32(ptr, 8) },
                unsafe { read_le_f32(ptr, 9) },
                unsafe { read_le_f32(ptr, 10) },
                unsafe { read_le_f32(ptr, 11) },
                unsafe { read_le_f32(ptr, 12) },
                unsafe { read_le_f32(ptr, 13) },
                unsafe { read_le_f32(ptr, 14) },
                unsafe { read_le_f32(ptr, 15) },
                unsafe { read_le_f32(ptr, 16) },
                unsafe { read_le_f32(ptr, 17) },
                unsafe { read_le_f32(ptr, 18) },
            );
            if ok { 1 } else { 0 }
        }));
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeResolveStudioOnnxMoveDirect(
        env: JNIEnv,
        _class: JClass,
        in_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            let ptr = match env.get_direct_buffer_address(&in_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            let cap = env.get_direct_buffer_capacity(&in_buf).unwrap_or(0);
            if cap < STUDIO_MOVE_IN_BYTES {
                return -3;
            }
            let mut raw = [0u8; STUDIO_MOVE_IN_BYTES];
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, raw.as_mut_ptr(), STUDIO_MOVE_IN_BYTES);
            }
            let read_i64_at = |off: usize| -> i64 {
                let mut b = [0u8; 8];
                b.copy_from_slice(&raw[off..off + 8]);
                i64::from_le_bytes(b)
            };
            let read_i32_at = |off: usize| -> i32 {
                let mut b = [0u8; 4];
                b.copy_from_slice(&raw[off..off + 4]);
                i32::from_le_bytes(b)
            };
            let read_u32_at = |off: usize| -> u32 {
                let mut b = [0u8; 4];
                b.copy_from_slice(&raw[off..off + 4]);
                u32::from_le_bytes(b)
            };
            let read_f32_at = |off: usize| -> f32 {
                let mut b = [0u8; 4];
                b.copy_from_slice(&raw[off..off + 4]);
                f32::from_le_bytes(b)
            };

            let cycle_dt_ms = read_i64_at(0);
            let fallback_move = read_i32_at(8);
            let flags = read_u32_at(12);
            let rope = if (flags & 2) != 0 {
                Some([read_f32_at(16), read_f32_at(20), read_f32_at(24)])
            } else {
                None
            };
            let arm = if (flags & 4) != 0 {
                Some([
                    read_f32_at(28),
                    read_f32_at(32),
                    read_f32_at(36),
                    read_f32_at(40),
                ])
            } else {
                None
            };
            let leg = if (flags & 8) != 0 {
                Some([
                    read_f32_at(44),
                    read_f32_at(48),
                    read_f32_at(52),
                    read_f32_at(56),
                    read_f32_at(60),
                ])
            } else {
                None
            };
            resolve_studio_onnx_move(
                fallback_move,
                cycle_dt_ms,
                (flags & 1) != 0,
                rope,
                arm,
                leg,
            )
        }));
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeResolveTrickFactorizedDirect(
        env: JNIEnv,
        _class: JClass,
        in_buf: JByteBuffer,
        out_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            let in_ptr = match env.get_direct_buffer_address(&in_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            let out_ptr = match env.get_direct_buffer_address(&out_buf) {
                Ok(p) if !p.is_null() => p,
                _ => return -2,
            };
            let in_cap = env.get_direct_buffer_capacity(&in_buf).unwrap_or(0);
            let out_cap = env.get_direct_buffer_capacity(&out_buf).unwrap_or(0);
            if in_cap < TRICK_FACTOR_IN_BYTES || out_cap < TRICK_FACTOR_OUT_BYTES {
                return -3;
            }
            if ranges_overlap_sizes(
                in_ptr as usize,
                TRICK_FACTOR_IN_BYTES,
                out_ptr as usize,
                TRICK_FACTOR_OUT_BYTES,
            ) {
                return -5;
            }
            let mut in_copy = [0u8; TRICK_FACTOR_IN_BYTES];
            let mut out_copy = [0u8; TRICK_FACTOR_OUT_BYTES];
            unsafe {
                std::ptr::copy_nonoverlapping(in_ptr, in_copy.as_mut_ptr(), TRICK_FACTOR_IN_BYTES);
            }
            let Some(inp) = decode_trick_factorized_input_le(&in_copy) else {
                return -3;
            };
            let out = resolve_trick_factorized(&inp);
            if !encode_trick_factorized_output_le(&out, &mut out_copy) {
                return -3;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(out_copy.as_ptr(), out_ptr, TRICK_FACTOR_OUT_BYTES);
            }
            1
        }));
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeSessionConsensusSplitDirect(
        env: JNIEnv,
        _class: JClass,
        ts_ms_buf: JByteBuffer,
        feat8_buf: JByteBuffer,
        frame_count: jint,
        params_buf: JByteBuffer,
        out_ranges_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            if frame_count < 0 || (frame_count as usize) > MAX_CONSENSUS_FRAMES {
                return -3;
            }
            let p_ptr = match env.get_direct_buffer_address(&params_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            if env.get_direct_buffer_capacity(&params_buf).unwrap_or(0) < CONSENSUS_SPLIT_PARAMS_BYTES {
                return -3;
            }
            let mut p_raw = [0u8; CONSENSUS_SPLIT_PARAMS_BYTES];
            unsafe {
                std::ptr::copy_nonoverlapping(p_ptr, p_raw.as_mut_ptr(), CONSENSUS_SPLIT_PARAMS_BYTES);
            }
            let read_i64_p = |off: usize| -> i64 {
                let mut b = [0u8; 8];
                b.copy_from_slice(&p_raw[off..off + 8]);
                i64::from_le_bytes(b)
            };
            let read_f64_p = |off: usize| -> f64 {
                let mut b = [0u8; 8];
                b.copy_from_slice(&p_raw[off..off + 8]);
                f64::from_le_bytes(b)
            };
            let read_i32_p = |off: usize| -> i32 {
                let mut b = [0u8; 4];
                b.copy_from_slice(&p_raw[off..off + 4]);
                i32::from_le_bytes(b)
            };
            let read_u32_p = |off: usize| -> u32 {
                let mut b = [0u8; 4];
                b.copy_from_slice(&p_raw[off..off + 4]);
                u32::from_le_bytes(b)
            };

            let max_gap_ms = read_i64_p(0);
            let min_pose_conf = read_f64_p(8);
            let min_activity_delta = read_f64_p(16);
            let min_low_conf_frames = read_i32_p(24);
            let min_idle_frames = read_i32_p(28);
            let flags = read_u32_p(32);
            let use_features = (flags & 1) != 0;
            if max_gap_ms <= 0 || min_low_conf_frames <= 0 || min_idle_frames <= 0 {
                return -3;
            }
            if use_features && (!min_pose_conf.is_finite() || !min_activity_delta.is_finite()) {
                return -3;
            }
            if frame_count == 0 {
                return 0;
            }

            let n = frame_count as usize;
            let Some(req_ts) = n.checked_mul(8) else { return -3 };
            let Some(req_feat) = n.checked_mul(CONSENSUS_FEAT8_STRIDE * 4) else { return -3 };
            let req_out = req_ts;

            let ts_ptr = match env.get_direct_buffer_address(&ts_ms_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            let feat_ptr = match env.get_direct_buffer_address(&feat8_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            let out_ptr = match env.get_direct_buffer_address(&out_ranges_buf) {
                Ok(p) if !p.is_null() => p,
                _ => return -2,
            };
            if env.get_direct_buffer_capacity(&ts_ms_buf).unwrap_or(0) < req_ts
                || env.get_direct_buffer_capacity(&feat8_buf).unwrap_or(0) < req_feat
                || env.get_direct_buffer_capacity(&out_ranges_buf).unwrap_or(0) < req_out
            {
                return -3;
            }
            if ranges_overlap_sizes(out_ptr as usize, req_out, ts_ptr as usize, req_ts)
                || ranges_overlap_sizes(out_ptr as usize, req_out, feat_ptr as usize, req_feat)
            {
                return -5;
            }

            let mut ts_vec = vec![0i64; n];
            let feat_len = if use_features { n * CONSENSUS_FEAT8_STRIDE } else { 0 };
            let mut feat_vec = vec![0.0f32; feat_len];
            let mut out_ranges = vec![(0i32, 0i32); n];
            unsafe {
                for (i, slot) in ts_vec.iter_mut().enumerate() {
                    *slot = read_le_i64(ts_ptr, i);
                }
                for (i, slot) in feat_vec.iter_mut().enumerate() {
                    *slot = read_le_f32(feat_ptr, i);
                }
            }
            let Some(cnt) = session_consensus_split(
                &ts_vec,
                &feat_vec,
                n,
                max_gap_ms,
                use_features,
                min_pose_conf,
                min_low_conf_frames as usize,
                min_activity_delta,
                min_idle_frames as usize,
                &mut out_ranges,
            ) else {
                return -3;
            };
            unsafe {
                for (k, &(s, e)) in out_ranges.iter().take(cnt).enumerate() {
                    write_le_u32(out_ptr, k * 2, s as u32);
                    write_le_u32(out_ptr, k * 2 + 1, e as u32);
                }
            }
            cnt as jint
        }));
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeSessionConsensusEvalPeakDirect(
        env: JNIEnv,
        _class: JClass,
        feat8_buf: JByteBuffer,
        window_len: jint,
        params_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            if window_len < 0 || (window_len as usize) > MAX_CONSENSUS_FRAMES {
                return -3;
            }
            let p_ptr = match env.get_direct_buffer_address(&params_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            if env.get_direct_buffer_capacity(&params_buf).unwrap_or(0) < CONSENSUS_PEAK_PARAMS_BYTES {
                return -3;
            }
            let mut p_raw = [0u8; CONSENSUS_PEAK_PARAMS_BYTES];
            unsafe {
                std::ptr::copy_nonoverlapping(p_ptr, p_raw.as_mut_ptr(), CONSENSUS_PEAK_PARAMS_BYTES);
            }
            let read_f64_p = |off: usize| -> f64 {
                let mut b = [0u8; 8];
                b.copy_from_slice(&p_raw[off..off + 8]);
                f64::from_le_bytes(b)
            };
            let read_u32_p = |off: usize| -> u32 {
                let mut b = [0u8; 4];
                b.copy_from_slice(&p_raw[off..off + 4]);
                u32::from_le_bytes(b)
            };

            let model_score = read_f64_p(0);
            let min_model_score = read_f64_p(8);
            let min_kinematic_lift = read_f64_p(16);
            let min_hip_lift = read_f64_p(24);
            let min_distal_conf = read_f64_p(32);
            let min_wrist_activity = read_f64_p(40);
            let flags = read_u32_p(48);

            let n = window_len as usize;
            if n < 3 {
                return 0;
            }
            let Some(req_feat) = n.checked_mul(CONSENSUS_FEAT8_STRIDE * 4) else {
                return -3;
            };
            let feat_ptr = match env.get_direct_buffer_address(&feat8_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            if env.get_direct_buffer_capacity(&feat8_buf).unwrap_or(0) < req_feat {
                return -3;
            }

            let eval_slice = |slice: &[f32]| -> bool {
                if (flags & 2) != 0 {
                    passes_kinematic_jump_gate_feat8(
                        slice,
                        n,
                        min_kinematic_lift,
                        min_hip_lift,
                        min_distal_conf,
                    )
                } else {
                    passes_peak_consensus_gate_feat8(
                        slice,
                        n,
                        model_score,
                        min_model_score,
                        min_kinematic_lift,
                        min_hip_lift,
                        min_distal_conf,
                        min_wrist_activity,
                        (flags & 1) != 0,
                    )
                }
            };

            let passed = if n <= 64 {
                let mut feat_stack = [0.0f32; 64 * CONSENSUS_FEAT8_STRIDE];
                let total_f32 = n * CONSENSUS_FEAT8_STRIDE;
                unsafe {
                    for (i, slot) in feat_stack.iter_mut().take(total_f32).enumerate() {
                        *slot = read_le_f32(feat_ptr, i);
                    }
                }
                eval_slice(&feat_stack[..total_f32])
            } else {
                let mut feat_vec = vec![0.0f32; n * CONSENSUS_FEAT8_STRIDE];
                unsafe {
                    for (i, slot) in feat_vec.iter_mut().enumerate() {
                        *slot = read_le_f32(feat_ptr, i);
                    }
                }
                eval_slice(&feat_vec)
            };
            if passed { 1 } else { 0 }
        }));
        res.unwrap_or(-4)
    }

    #[no_mangle]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeModeDecoderOnlineStepDirect(
        env: JNIEnv,
        _class: JClass,
        state_buf: JByteBuffer,
        in_buf: JByteBuffer,
        out_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            let st_ptr = match env.get_direct_buffer_address(&state_buf) {
                Ok(p) if !p.is_null() => p,
                _ => return -2,
            };
            let in_ptr = match env.get_direct_buffer_address(&in_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            let out_ptr = match env.get_direct_buffer_address(&out_buf) {
                Ok(p) if !p.is_null() => p,
                _ => return -2,
            };
            if env.get_direct_buffer_capacity(&state_buf).unwrap_or(0) < MODE_DECODER_STATE_BYTES
                || env.get_direct_buffer_capacity(&in_buf).unwrap_or(0) < MODE_DECODER_IN_BYTES
                || env.get_direct_buffer_capacity(&out_buf).unwrap_or(0) < MODE_DECODER_OUT_BYTES
            {
                return -3;
            }
            if ranges_overlap_sizes(
                st_ptr as usize,
                MODE_DECODER_STATE_BYTES,
                in_ptr as usize,
                MODE_DECODER_IN_BYTES,
            ) || ranges_overlap_sizes(
                st_ptr as usize,
                MODE_DECODER_STATE_BYTES,
                out_ptr as usize,
                MODE_DECODER_OUT_BYTES,
            ) || ranges_overlap_sizes(
                in_ptr as usize,
                MODE_DECODER_IN_BYTES,
                out_ptr as usize,
                MODE_DECODER_OUT_BYTES,
            ) {
                return -5;
            }

            let mut st_copy = [0u8; MODE_DECODER_STATE_BYTES];
            let mut in_copy = [0u8; MODE_DECODER_IN_BYTES];
            let mut out_copy = [0u8; MODE_DECODER_OUT_BYTES];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    st_ptr as *const u8,
                    st_copy.as_mut_ptr(),
                    MODE_DECODER_STATE_BYTES,
                );
                std::ptr::copy_nonoverlapping(in_ptr, in_copy.as_mut_ptr(), MODE_DECODER_IN_BYTES);
            }
            let Some(mut state) = OnlineModeDecoderState::from_le_bytes(&st_copy) else {
                return -3;
            };
            let Some(inp) = decode_mode_decoder_input_le(&in_copy) else {
                return -3;
            };
            let out = state.step(&inp);
            if !state.to_le_bytes(&mut st_copy) || !encode_mode_decoder_output_le(&out, &mut out_copy) {
                return -3;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(st_copy.as_ptr(), st_ptr, MODE_DECODER_STATE_BYTES);
                std::ptr::copy_nonoverlapping(out_copy.as_ptr(), out_ptr, MODE_DECODER_OUT_BYTES);
            }
            1
        }));
        res.unwrap_or(-4)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeSelectPeakIndicesDirect(
        env: JNIEnv,
        _class: JClass,
        scores_buf: JByteBuffer,
        ts_ms_buf: JByteBuffer,
        count: jint,
        threshold: jfloat,
        max_gap_ms: jlong,
        min_refractory_ms: jlong,
        out_idx_buf: JByteBuffer,
    ) -> jint {
        let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
            if count < 0 || (count as usize) > MAX_CONSENSUS_FRAMES {
                return -3;
            }
            if count < 3 || !threshold.is_finite() {
                return 0;
            }
            let n = count as usize;
            let Some(req_f32) = n.checked_mul(4) else { return -3 };
            let Some(req_i64) = n.checked_mul(8) else { return -3 };

            let sc_ptr = match env.get_direct_buffer_address(&scores_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            let ts_ptr = match env.get_direct_buffer_address(&ts_ms_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            let out_ptr = match env.get_direct_buffer_address(&out_idx_buf) {
                Ok(p) if !p.is_null() => p,
                _ => return -2,
            };
            if env.get_direct_buffer_capacity(&scores_buf).unwrap_or(0) < req_f32
                || env.get_direct_buffer_capacity(&ts_ms_buf).unwrap_or(0) < req_i64
                || env.get_direct_buffer_capacity(&out_idx_buf).unwrap_or(0) < req_f32
            {
                return -3;
            }
            if ranges_overlap_sizes(out_ptr as usize, req_f32, sc_ptr as usize, req_f32)
                || ranges_overlap_sizes(out_ptr as usize, req_f32, ts_ptr as usize, req_i64)
            {
                return -5;
            }

            let mut scores = vec![0.0f32; n];
            let mut ts_ms = vec![0i64; n];
            let mut out_idx = vec![0i32; n];
            unsafe {
                for (i, slot) in scores.iter_mut().enumerate() {
                    *slot = read_le_f32(sc_ptr, i);
                }
                for (i, slot) in ts_ms.iter_mut().enumerate() {
                    *slot = read_le_i64(ts_ptr, i);
                }
            }
            let kept = select_peak_indices(
                &scores,
                &ts_ms,
                threshold,
                max_gap_ms,
                min_refractory_ms,
                &mut out_idx,
            );
            unsafe {
                for (k, &idx_val) in out_idx.iter().take(kept).enumerate() {
                    write_le_u32(out_ptr, k, idx_val as u32);
                }
            }
            kept as jint
        }));
        res.unwrap_or(-4)
    }
}

// ============================================================================
// Python PyO3 Bindings (`import jumpvex_core`) — Single-Source Parity
// ============================================================================
#[cfg(feature = "python")]
mod python_bindings {
    use super::*;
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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn test_hpss_empty_and_truncated_buffers() {
        let mut empty = [];
        assert_eq!(hpss_subband_isolate_batch(&[], &[], 0, 0, f32::NAN,
            f32::INFINITY, &mut empty, &mut [], &mut []), 0);
        let mut impact = [0.0; 2];
        let mut whoosh = [0.0; 2];
        let mut gated = [0.0; 1];
        assert_eq!(hpss_subband_isolate_batch(&[f32::NAN, 1.0],
            &[f32::INFINITY, 1.0], 0, 0, f32::NAN, f32::INFINITY,
            &mut impact, &mut whoosh, &mut gated), 1);
        assert!(impact[0].is_finite() && whoosh[0].is_finite() && gated[0].is_finite());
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
    fn test_subband_hpss_rejects_pure_bass_and_pure_scream() {
        let n = 60usize;
        let mut bass_only_imp = [0.0f32; 60];
        let zero_who = [0.0f32; 60];
        let mut out_imp = [0.0f32; 60];
        let mut out_who = [0.0f32; 60];
        let mut out_gated = [0.0f32; 60];

        bass_only_imp[15] = 1.2;
        bass_only_imp[35] = 1.4;
        let processed = hpss_subband_isolate_batch(
            &bass_only_imp,
            &zero_who,
            11,
            9,
            0.02,
            0.02,
            &mut out_imp,
            &mut out_who,
            &mut out_gated,
        );
        assert_eq!(processed, n);
        assert!(out_imp[15] > 0.5);
        assert!(out_gated.iter().all(|&g| g == 0.0));

        // Pure 2.5-8 kHz screams/claps without 60-250 Hz shoe impact must yield 0.0 gated
        let mut scream_who = [0.0f32; 60];
        scream_who[20] = 1.5;
        scream_who[42] = 1.3;
        hpss_subband_isolate_batch(
            &zero_who,
            &scream_who,
            11,
            9,
            0.02,
            0.02,
            &mut out_imp,
            &mut out_who,
            &mut out_gated,
        );
        assert!(out_who[20] > 0.5);
        assert!(out_gated.iter().all(|&g| g == 0.0));

        // Sustained constant EDM bass + treble (>= 25 frames) stripped to 0 by 11-frame HPSS median
        let edm_imp = [0.85f32; 60];
        let edm_who = [0.75f32; 60];
        hpss_subband_isolate_batch(
            &edm_imp,
            &edm_who,
            11,
            9,
            0.02,
            0.02,
            &mut out_imp,
            &mut out_who,
            &mut out_gated,
        );
        assert!(out_imp.iter().all(|&v| v == 0.0));
        assert!(out_who.iter().all(|&v| v == 0.0));
        assert!(out_gated.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_subband_hpss_accepts_coincident_whip_and_landing_within_45ms() {
        let n = 128usize;
        let mut imp = [0.02f32; 128];
        let mut who = [0.01f32; 128];
        // Rope whoosh at frame 40, shoe landing 25ms (5 frames @ 200Hz) later at frame 45
        who[40] = 1.00;
        imp[45] = 1.20;
        // Unrelated bass thud at frame 100 with no whoosh within 9 frames (45ms)
        imp[100] = 1.50;

        let mut out_imp = [0.0f32; 128];
        let mut out_who = [0.0f32; 128];
        let mut out_gated = [0.0f32; 128];

        let processed = hpss_subband_isolate_batch(
            &imp,
            &who,
            11,
            9,
            0.02,
            0.02,
            &mut out_imp,
            &mut out_who,
            &mut out_gated,
        );
        assert_eq!(processed, n);
        assert!(out_gated[40] > 0.5, "Expected coincident peak > 0.5, got {}", out_gated[40]);
        assert_eq!(out_gated[100], 0.0);

        // Verify causal streaming SubBandHpssRing on same sequence
        let mut ring = SubBandHpssRing::new();
        let mut saw_coincident = false;
        let mut peak_stream_gated = 0.0f32;
        for i in 0..n {
            let step = ring.step(imp[i], who[i], 11, 9, 0.02, 0.02);
            if i == 45 && step.coincident {
                saw_coincident = true;
                peak_stream_gated = step.gated_energy;
            }
            if i >= 95 {
                assert_eq!(step.gated_energy, 0.0);
            }
        }
        assert!(saw_coincident);
        assert!(peak_stream_gated > 0.5);

        // NaN / Inf / denormal guard in causal ring
        let nan_out = ring.step(f32::NAN, f32::INFINITY, 11, 9, 0.02, 0.02);
        assert!(nan_out.impact_perc.is_finite());
        assert!(nan_out.whoosh_perc.is_finite());
        assert!(nan_out.gated_energy.is_finite());
        let denorm_out = ring.step(1e-20, 1e-20, 9, 9, 0.02, 0.02);
        assert_eq!(denorm_out.impact_perc, 0.0);
        assert_eq!(denorm_out.whoosh_perc, 0.0);
    }

    #[test]
    fn test_optical_roi_rejects_50_60hz_ac_flicker_and_static_tile_grout() {
        let w = 80usize;
        let h = 24usize;
        let mut bg_mask = [0u8; 1920];
        let mut hist = [0.0f32; OPTICAL_FLICKER_HISTORY];
        let mut head = 0usize;
        let mut count = 0usize;

        // 1. Static tile grout lines learned in initial calibration window
        let mut tile_a = [158u8; 1920];
        let mut tile_b = [158u8; 1920];
        for r in 0..h {
            for c in 0..w {
                if r % 10 == 0 || c % 16 == 0 {
                    tile_a[r * w + c] = 108;
                }
                if (r + 1) % 10 == 0 || (c + 1) % 16 == 0 {
                    tile_b[r * w + c] = 108;
                }
            }
        }
        evaluate_optical_roi_diff(
            &tile_a,
            &tile_a,
            &mut bg_mask,
            w,
            h,
            true,
            &mut hist,
            &mut head,
            &mut count,
            33.3,
        );
        let jitter_masked = evaluate_optical_roi_diff(
            &tile_b,
            &tile_a,
            &mut bg_mask,
            w,
            h,
            false,
            &mut hist,
            &mut head,
            &mut count,
            33.3,
        );
        assert!(jitter_masked.streak_energy < 13.5, "Grout jitter streak_energy too high: {}", jitter_masked.streak_energy);

        // 2. 50/60 Hz aliased AC illumination oscillation across frames
        let mut hist_ac = [0.0f32; OPTICAL_FLICKER_HISTORY];
        let mut head_ac = 0usize;
        let mut count_ac = 0usize;
        let mut mask_ac = [0u8; 1920];
        let mut frame_prev = [95u8; 1920];
        let mut frame_curr = [95u8; 1920];
        let mut last_out = OpticalRoiEvalResult::default();
        for i in 1..=10 {
            let bright = (i & 1) == 1;
            for r in 0..h {
                let v = if r < h / 2 {
                    if bright { 142 } else { 74 }
                } else if bright {
                    122
                } else {
                    82
                };
                for c in 0..w {
                    frame_curr[r * w + c] = v;
                }
            }
            last_out = evaluate_optical_roi_diff(
                &frame_curr,
                &frame_prev,
                &mut mask_ac,
                w,
                h,
                false,
                &mut hist_ac,
                &mut head_ac,
                &mut count_ac,
                33.3,
            );
            frame_prev = frame_curr;
        }
        assert!(last_out.is_flicker_suppressed);
        assert_eq!(last_out.streak_energy, 0.0);
    }

    #[test]
    fn test_optical_roi_detects_thin_cable_streak_under_ambient_shift() {
        let w = 80usize;
        let h = 24usize;
        let prev = [80u8; 1920];
        let mut curr = [92u8; 1920]; // +12 uniform ambient shift across entire ROI
        for r in 10..=12 {
            for c in 0..w {
                curr[r * w + c] = 225;
            }
        }
        let mut bg_mask = [0u8; 1920];
        let mut hist = [0.0f32; OPTICAL_FLICKER_HISTORY];
        let mut head = 0usize;
        let mut count = 0usize;
        let out = evaluate_optical_roi_diff(
            &curr,
            &prev,
            &mut bg_mask,
            w,
            h,
            false,
            &mut hist,
            &mut head,
            &mut count,
            33.3,
        );
        assert!(!out.is_flicker_suppressed);
        assert!(out.streak_energy > 90.0, "Expected strong cable streak, got {}", out.streak_energy);
        assert!(out.edge_contrast > 5.0);
    }

    #[test]
    fn test_wind_highpass_80hz_attenuates_25hz_and_preserves_120hz_and_4khz() {
        let sr = 16_000.0f32;
        let n = 16_000usize;
        let mut wind = vec![0.0f32; n];
        let mut imp = vec![0.0f32; n];
        let mut who = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f32 / sr;
            wind[i] = 0.8 * (TAU * 25.0 * t).sin();
            imp[i] = 0.7 * (TAU * 120.0 * t).sin();
            who[i] = 0.7 * (TAU * 4000.0 * t).sin();
        }
        let rms = |buf: &[f32]| -> f32 {
            let slice = &buf[n / 4..];
            let sum: f32 = slice.iter().map(|&v| v * v).sum();
            (sum / slice.len() as f32).sqrt()
        };
        let wind_in_rms = rms(&wind);
        let imp_in_rms = rms(&imp);
        let who_in_rms = rms(&who);

        let (mut z1, mut z2) = (0.0f32, 0.0f32);
        highpass_wind_filter_in_place(&mut wind, sr, 80.0, &mut z1, &mut z2);
        z1 = 0.0;
        z2 = 0.0;
        highpass_wind_filter_in_place(&mut imp, sr, 80.0, &mut z1, &mut z2);
        z1 = 0.0;
        z2 = 0.0;
        highpass_wind_filter_in_place(&mut who, sr, 80.0, &mut z1, &mut z2);

        assert!(rms(&wind) / wind_in_rms < 0.12);
        assert!(rms(&imp) / imp_in_rms > 0.85);
        assert!(rms(&who) / who_in_rms > 0.98);

        // NaN guard
        let mut dirty = [0.2f32, f32::NAN, f32::INFINITY, -0.1f32];
        highpass_wind_filter_in_place(&mut dirty, sr, 80.0, &mut z1, &mut z2);
        assert!(dirty.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_adaptive_noise_floor_gates_wind_gusts_after_2s_idle() {
        let mut gate = AdaptiveNoiseFloorGate::new(200);
        // 2 seconds (200 frames @ 100 Hz) of steady + fluctuating outdoor wind noise
        for i in 0..200 {
            let ambient = 0.020 + if (i & 1) == 0 { 0.004 } else { -0.004 };
            let out = gate.observe_and_gate(ambient);
            if i >= 20 {
                assert!(out < 0.015, "Idle wind at frame {} should be near 0, got {}", i, out);
            }
        }
        assert!(gate.threshold() > 0.025);
        // Moderate wind gust <= threshold gets gated to 0.0
        assert_eq!(gate.observe_and_gate(0.028), 0.0);
        // Real jump impact+whoosh burst clearly passes above noise floor
        let jump_out = gate.observe_and_gate(0.35);
        assert!(jump_out > 0.25, "Real jump must clear noise floor, got {}", jump_out);
    }

    #[test]
    fn test_radon_5_slope_detects_angled_crisscross_rope_and_kills_3frame_ghost() {
        let w = 80usize;
        let h = 24usize;
        let bg = [70u8; 1920];
        let mut angled_rope = [70u8; 1920];
        // Paint a diagonal Criss-Cross/EB rope with slope m = +2 (rr = 12 + (2 * (c - 40)) / 8)
        let half_w = (w / 2) as i32;
        for c in 0..w {
            let center_r = 12i32 + (2 * (c as i32 - half_w)) / RADON_SLOPE_DIVISOR;
            for dr in -1..=1 {
                let rr = center_r + dr;
                if rr >= 0 && (rr as usize) < h {
                    angled_rope[(rr as usize) * w + c] = 225;
                }
            }
        }

        let mut bg_mask = [0u8; 1920];
        let mut hist = [0.0f32; OPTICAL_FLICKER_HISTORY];
        let mut head = 0usize;
        let mut count = 0usize;

        let radon_out = evaluate_optical_roi_radon_3frame(
            &angled_rope,
            &bg,
            &bg,
            &mut bg_mask,
            w,
            h,
            false,
            true,
            &mut hist,
            &mut head,
            &mut count,
            33.3,
        );
        // Compare against horizontal-only evaluator on the exact same angled cable
        let mut h_mask = [0u8; 1920];
        let mut h_hist = [0.0f32; OPTICAL_FLICKER_HISTORY];
        let mut h_head = 0usize;
        let mut h_count = 0usize;
        let horiz_out = evaluate_optical_roi_diff(
            &angled_rope,
            &bg,
            &mut h_mask,
            w,
            h,
            false,
            &mut h_hist,
            &mut h_head,
            &mut h_count,
            33.3,
        );
        assert!(!radon_out.is_flicker_suppressed);
        assert_eq!(radon_out.best_slope, 2);
        assert!(
            radon_out.streak_energy > 90.0,
            "Expected strong Radon streak for m=+2 rope, got {}",
            radon_out.streak_energy
        );
        assert!(
            radon_out.streak_energy > horiz_out.streak_energy * 2.0,
            "Radon ({}) should beat horizontal-only ({}) by >2x on angled rope",
            radon_out.streak_energy,
            horiz_out.streak_energy
        );

        // Departure frame (bg after angled_rope, with prev2 = bg): 3-frame min-diff must suppress ghost to 0
        let ghost_out = evaluate_optical_roi_radon_3frame(
            &bg,
            &angled_rope,
            &bg,
            &mut bg_mask,
            w,
            h,
            false,
            true,
            &mut hist,
            &mut head,
            &mut count,
            33.3,
        );
        assert!(
            ghost_out.streak_energy < 1e-4,
            "3-frame min-diff must suppress departure ghost, got {}",
            ghost_out.streak_energy
        );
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
    fn test_yuv420_to_y_and_argb_single_pass_parity_and_bounds() {
        let w = 4usize;
        let h = 2usize;
        // Neutral gray (Y=128, U=128, V=128) in semi-planar (uv_pixel_stride = 2)
        let y_plane = [128u8, 235, 16, 128, 128, 235, 16, 128];
        let u_plane = [128u8, 0, 128, 0];
        let v_plane = [128u8, 0, 128, 0];
        let mut out_y = [0u8; 8];
        let mut out_argb = [0u32; 8];
        let ok = yuv420_to_y_and_argb(&y_plane, &u_plane, &v_plane, w, 4, 2, w, h, &mut out_y, &mut out_argb);
        assert!(ok);
        assert_eq!(out_y, y_plane);
        // Y=235, U=128, V=128 -> pure white 0xFFFFFFFF
        assert_eq!(out_argb[1], 0xFFFF_FFFF);
        // Y=16, U=128, V=128 -> pure black 0xFF000000
        assert_eq!(out_argb[2], 0xFF00_0000);
        // Bounds check: undersized output buffer rejected cleanly
        let mut tiny_y = [0u8; 2];
        assert!(!yuv420_to_y_and_argb(&y_plane, &u_plane, &v_plane, w, 4, 2, w, h, &mut tiny_y, &mut out_argb));
    }

    #[test]
    fn test_dual_path_superflux_sfm_rejects_vibrato_and_tonal_accepts_whoosh() {
        // 1. Vibrato 1-bin frequency shift must yield ~0 SuperFlux with max_filter_radius = 1
        let mut prev_vib = [0.0f32; 64];
        let mut curr_vib = [0.0f32; 64];
        prev_vib[30] = 2.0;
        curr_vib[31] = 2.0;
        let vib = compute_dual_path_superflux_sfm(&curr_vib, &prev_vib, 2, 10, 20, 50, 1);
        assert_eq!(vib.whoosh_superflux, 0.0);

        // 2. Pure tonal whistle/synth spike (single bin) -> very low SFM -> sfm_gated_whoosh == 0
        let prev_zero = [0.0f32; 64];
        let mut tonal = [0.0f32; 64];
        tonal[35] = 3.0;
        let tonal_out = compute_dual_path_superflux_sfm(&tonal, &prev_zero, 2, 10, 20, 50, 1);
        assert!(tonal_out.whoosh_superflux > 2.5);
        assert!(tonal_out.whoosh_sfm < 0.08, "Tonal spike SFM too high: {}", tonal_out.whoosh_sfm);
        assert_eq!(tonal_out.sfm_gated_whoosh, 0.0);

        // 3. Broadband air-cutting rope whoosh + shoe impact -> high SFM -> strong gated output
        let mut broadband = [0.0f32; 64];
        for k in 2..8 {
            broadband[k] = 0.9;
        }
        for k in 20..50 {
            broadband[k] = 0.5;
        }
        let bb_out = compute_dual_path_superflux_sfm(&broadband, &prev_zero, 2, 10, 20, 50, 1);
        assert!(bb_out.impact_superflux > 4.0);
        assert!(bb_out.whoosh_sfm > 0.95, "Broadband flat spectrum SFM should be ~1.0, got {}", bb_out.whoosh_sfm);
        assert!(bb_out.sfm_gated_whoosh > 10.0);
    }

    #[test]
    fn test_sparse_lk_tracks_synthetic_2d_translation_and_rejects_flat_patch() {
        let w = 48usize;
        let h = 48usize;
        let mut prev_y = vec![128u8; w * h];
        let mut curr_y = vec![128u8; w * h];

        let pattern = |x: f32, y: f32| -> u8 {
            // Smooth 2D multi-frequency texture with strong gradients in both X and Y
            let v = 128.0
                + 55.0 * (x * 0.35).sin() * (y * 0.35).cos()
                + 40.0 * ((x + y) * 0.28).cos();
            v.clamp(0.0, 255.0).round() as u8
        };

        // Right half (x >= 20) has rich 2D texture shifted by (+2px, -1px) in curr_y.
        // Left-top quadrant (x < 16, y < 16) remains completely flat at luma 128.
        for r in 0..h {
            for c in 0..w {
                if c >= 18 {
                    prev_y[r * w + c] = pattern(c as f32, r as f32);
                    curr_y[r * w + c] = pattern(c as f32 - 2.0, r as f32 + 1.0);
                }
            }
        }

        let pts_xy = [32.0f32, 24.0f32, 8.0f32, 8.0f32, f32::NAN, 10.0f32];
        let mut out_xy = [0.0f32; 6];
        let mut out_status = [0.0f32; 3];

        let tracked = sparse_lk_track_points(
            &prev_y,
            &curr_y,
            w,
            h,
            &pts_xy,
            &mut out_xy,
            &mut out_status,
            4,
            5,
        );
        assert_eq!(tracked, 1);
        assert_eq!(out_status[0], 1.0);
        assert!(
            (out_xy[0] - 34.0).abs() < 0.25,
            "Expected tracked X near 34.0 (+2px), got {}",
            out_xy[0]
        );
        assert!(
            (out_xy[1] - 23.0).abs() < 0.25,
            "Expected tracked Y near 23.0 (-1px), got {}",
            out_xy[1]
        );
        // Flat patch and NaN input must be rejected cleanly
        assert_eq!(out_status[1], 0.0);
        assert_eq!(out_status[2], 0.0);
        assert!(out_xy[4].is_finite() && out_xy[5].is_finite());
    }

    #[test]
    fn test_radon_3frame_broad_band_concentration_gate_attenuates_blob_and_passes_thin_rope() {
        let w = 80usize;
        let h = 24usize;
        let bg = [80u8; 1920];

        // 1. Thin 2-px horizontal rope streak (2/24 = 8.3% active rows <= 45%): passes unattenuated.
        let mut thin_rope = [80u8; 1920];
        for r in 11..=12 {
            for c in 0..w {
                thin_rope[r * w + c] = 200;
            }
        }
        let mut mask_thin = [0u8; 1920];
        let mut hist_thin = [0.0f32; OPTICAL_FLICKER_HISTORY];
        let mut head_thin = 0usize;
        let mut count_thin = 0usize;
        let thin_out = evaluate_optical_roi_radon_3frame(
            &thin_rope,
            &bg,
            &bg,
            &mut mask_thin,
            w,
            h,
            false,
            true,
            &mut hist_thin,
            &mut head_thin,
            &mut count_thin,
            33.3,
        );
        assert!(!thin_out.is_flicker_suppressed);
        assert!(
            thin_out.streak_energy > 100.0,
            "Thin 2-px rope streak must pass unattenuated (>100), got {}",
            thin_out.streak_energy
        );

        // 2. Broad moving shoe/leg blob spanning 11/24 rows (45.83% > 45%) across 60/80 cols
        //    (13/24 zero rows so median_row_signed_delta remains 0 and is_ac_oscillation is false):
        //    mean_line = 11/24 * 90 = 41.25 -> raw streak = 90 - 41.25*0.38 = 74.325 -> 0.15x = 11.14875.
        let mut broad_blob = [80u8; 1920];
        for r in 6..17 {
            for c in 10..70 {
                broad_blob[r * w + c] = 200;
            }
        }
        let mut mask_blob = [0u8; 1920];
        let mut hist_blob = [0.0f32; OPTICAL_FLICKER_HISTORY];
        let mut head_blob = 0usize;
        let mut count_blob = 0usize;
        let blob_out = evaluate_optical_roi_radon_3frame(
            &broad_blob,
            &bg,
            &bg,
            &mut mask_blob,
            w,
            h,
            false,
            true,
            &mut hist_blob,
            &mut head_blob,
            &mut count_blob,
            33.3,
        );
        assert!(!blob_out.is_flicker_suppressed);
        let expected_blob_streak = (90.0f32 - 41.25f32 * 0.38f32) * 0.15f32;
        assert!(
            (blob_out.streak_energy - expected_blob_streak).abs() < 0.25,
            "Broad non-flickering blob must be attenuated by 0.15x (expected ~{}, got {})",
            expected_blob_streak,
            blob_out.streak_energy
        );
        assert!(
            thin_out.streak_energy > blob_out.streak_energy * 8.0,
            "Thin rope ({}) must strongly dominate attenuated broad blob ({})",
            thin_out.streak_energy,
            blob_out.streak_energy
        );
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
    fn test_yuv420_and_audio_helpers_reject_extreme_usize_bounds_without_panic() {
        let y = [128u8; 4];
        let u = [128u8; 4];
        let v = [128u8; 4];
        let mut out_y = [0u8; 4];
        let mut out_argb = [0u32; 4];
        assert!(!yuv420_to_y_and_argb(
            &y,
            &u,
            &v,
            usize::MAX,
            1,
            1,
            usize::MAX,
            1,
            &mut out_y,
            &mut out_argb,
        ));
        assert!(!yuv420_to_y_and_argb(
            &y,
            &u,
            &v,
            1,
            1,
            1,
            1,
            usize::MAX,
            &mut out_y,
            &mut out_argb,
        ));

        let imp = [f32::NAN, f32::INFINITY, 1.0, -5.0];
        let who = [f32::NEG_INFINITY, 0.5, f32::NAN, 2.0];
        let mut out_imp = [0.0f32; 4];
        let mut out_who = [0.0f32; 4];
        let mut out_gated = [0.0f32; 4];
        hpss_subband_isolate_batch(
            &imp,
            &who,
            usize::MAX,
            usize::MAX,
            f32::NAN,
            f32::INFINITY,
            &mut out_imp,
            &mut out_who,
            &mut out_gated,
        );
        assert!(out_imp.iter().all(|v| v.is_finite()));
        assert!(out_who.iter().all(|v| v.is_finite()));
        assert!(out_gated.iter().all(|v| v.is_finite()));

        let sf = compute_dual_path_superflux_sfm(&imp, &who, 0, usize::MAX, 0, usize::MAX, usize::MAX);
        assert!(sf.impact_superflux.is_finite());
        assert!(sf.whoosh_superflux.is_finite());
        assert!(sf.whoosh_sfm.is_finite());
        assert!(sf.sfm_gated_whoosh.is_finite());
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
    fn test_superflux_sfm_overflow_guards_against_inf_times_zero_nan() {
        let prev = [0.0f32; 8];
        // Two f32::MAX bins overflow f32 sum to +Inf while zero bins keep SFM <= 0.08 (sfm_weight == 0.0).
        let curr = [f32::MAX, f32::MAX, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let sf = compute_dual_path_superflux_sfm(&curr, &prev, 0, 8, 0, 8, 1);
        assert!(sf.impact_superflux.is_finite());
        assert_eq!(sf.impact_superflux, f32::MAX);
        assert!(sf.whoosh_superflux.is_finite());
        assert_eq!(sf.whoosh_superflux, f32::MAX);
        assert!(sf.whoosh_sfm.is_finite());
        assert!(sf.sfm_gated_whoosh.is_finite());
        assert_eq!(sf.sfm_gated_whoosh, 0.0);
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
    fn test_hpss_extreme_finite_flux_never_overflows_to_inf() {
        let imp = [0.0f32, 0.0, 0.0, 1e20, 0.0, 0.0, 0.0, 0.0, 0.0];
        let who = [0.0f32, 0.0, 0.0, 1e20, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut out_imp = [0.0f32; 9];
        let mut out_who = [0.0f32; 9];
        let mut out_gated = [0.0f32; 9];
        let processed = hpss_subband_isolate_batch(
            &imp,
            &who,
            9,
            3,
            0.02,
            0.02,
            &mut out_imp,
            &mut out_who,
            &mut out_gated,
        );
        assert_eq!(processed, 9);
        assert!(out_gated[3].is_finite(), "Batch HPSS gated energy overflowed: {}", out_gated[3]);
        assert!(out_gated[3] > 1e19);

        let mut ring = SubBandHpssRing::new();
        let _ = ring.step(0.0, 0.0, 9, 3, 0.02, 0.02);
        let _ = ring.step(0.0, 0.0, 9, 3, 0.02, 0.02);
        let step = ring.step(1e20, 1e20, 9, 3, 0.02, 0.02);
        assert!(step.coincident);
        assert!(step.gated_energy.is_finite(), "Ring HPSS gated energy overflowed: {}", step.gated_energy);
        assert!(step.gated_energy > 1e19);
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
    }

    #[test]
    fn test_fft_radix2_impulse_and_sine_wave() {
        let mut re = [0.0f32; 512];
        let mut im = [0.0f32; 512];
        re[0] = 1.0;
        assert!(fft_radix2_in_place(&mut re, &mut im));
        for k in 0..512 {
            assert!((re[k] - 1.0).abs() < 1e-4);
            assert!(im[k].abs() < 1e-4);
        }
        // Pure cosine at bin 8
        for i in 0..512 {
            re[i] = (2.0 * PI * 8.0 * (i as f32) / 512.0).cos();
            im[i] = 0.0;
        }
        assert!(fft_radix2_in_place(&mut re, &mut im));
        let mag8 = (re[8] * re[8] + im[8] * im[8]).sqrt();
        assert!((mag8 - 256.0).abs() < 1e-2);
        // Reject non-power-of-two
        let mut bad_re = [0.0f32; 3];
        let mut bad_im = [0.0f32; 3];
        assert!(!fft_radix2_in_place(&mut bad_re, &mut bad_im));
    }

    #[test]
    fn test_compute_ref3_log_mel_2ch_full_and_short_clip() {
        // 2.0s synthetic 16 kHz whip transient burst
        let mut pcm = vec![0.0f32; 32000];
        for i in 0..pcm.len() {
            let t = (i as f32) / 16000.0;
            let env = if (i % 8000) < 400 { 0.8 } else { 0.02 };
            pcm[i] = env * (2.0 * PI * 3200.0 * t).sin();
        }
        let mut out = vec![0.0f32; REF3_SPEC_LEN];
        let perc = compute_ref3_log_mel_2ch(&pcm, true, true, &mut out);
        assert!(perc.is_finite() && perc > 0.0);
        assert!(out.iter().all(|v| v.is_finite()));

        // Short clip (< 1.0s) preserves neutral 0.0 trailing padding
        let short_pcm = &pcm[..4000];
        let mut short_out = vec![1.0f32; REF3_SPEC_LEN];
        let _ = compute_ref3_log_mel_2ch(short_pcm, true, true, &mut short_out);
        assert_eq!(short_out[63], 0.0);
        assert_eq!(short_out[4096 + 63], 0.0);
    }

    #[test]
    fn test_compute_ref3_audio_confidence_mute_bgm_clean() {
        assert_eq!(compute_ref3_audio_confidence(-60.0, 0.9), 0.0);
        let bgm = compute_ref3_audio_confidence(-20.0, 0.10);
        let clean = compute_ref3_audio_confidence(-20.0, 0.80);
        assert!((bgm - 0.25).abs() < 1e-4);
        assert!((clean - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_ref2_eyes_geometry_scale_and_crop_argb() {
        let (x0, y0) = map_upright_norm_to_raw_bitmap(0.25, 0.50, 101, 201, 0);
        assert!((x0 - 25.0).abs() < 1e-4 && (y0 - 100.0).abs() < 1e-4);
        let (x90, y90) = map_upright_norm_to_raw_bitmap(0.25, 0.50, 101, 201, 90);
        assert!((x90 - 50.0).abs() < 1e-4 && (y90 - 150.0).abs() < 1e-4);

        assert_eq!(compute_eye_scale_confidence(f32::NAN, 320.0), 0.0);
        let blurry = compute_resolution_aware_eye_scale_confidence(76.0, 320.0, 180, 32.0);
        assert!(blurry <= 0.36 + 1e-6);
        let hd = compute_resolution_aware_eye_scale_confidence(188.0, 720.0, 720, 96.0);
        assert!((hd - 1.0).abs() < 1e-4);

        // Solid RGB(10, 20, 30) 4x4 ARGB ROI -> 2x2 CHW output
        let px = 0xFF00_0000u32 | (10u32 << 16) | (20u32 << 8) | 30u32;
        let roi = [px; 16];
        let mut out = [0u8; 3 * 4];
        assert!(crop_square_rgb_u8_from_argb(&roi, 4, 4, 0, 0, 2.0, 2.0, 2.0, 2, 0, &mut out));
        assert_eq!(&out[0..4], &[10, 10, 10, 10]);
        assert_eq!(&out[4..8], &[20, 20, 20, 20]);
        assert_eq!(&out[8..12], &[30, 30, 30, 30]);
    }

    #[test]
    fn test_decode_simcc_1d_peak_soft_argmax_and_flat_span() {
        let mut sx = vec![-5.0f32; 2 * 16];
        let mut sy = vec![-5.0f32; 2 * 16];
        // Keypoint 0: sharp peak at bin 6 (X) and bin 10 (Y)
        sx[6] = 4.0;
        sy[10] = 4.0;
        // Keypoint 1: flat constant logits -> confidence must be 0.0
        for i in 16..32 {
            sx[i] = 1.0;
            sy[i] = 1.0;
        }
        let mut out = [0.0f32; 6];
        assert!(decode_simcc_1d(&sx, &sy, 2, 16, 16, 2.0, 2, 1.0, &mut out));
        assert!((out[0] - 3.0).abs() < 1e-2);
        assert!((out[1] - 5.0).abs() < 1e-2);
        assert!(out[2] > 0.95);
        assert_eq!(out[5], 0.0);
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

    fn parse_f32_token(tok: &str) -> f32 {
        match tok.trim() {
            "NaN" | "nan" => f32::NAN,
            "Infinity" | "inf" | "+Infinity" => f32::INFINITY,
            "-Infinity" | "-inf" => f32::NEG_INFINITY,
            other => other.parse::<f32>().unwrap_or(0.0),
        }
    }

    fn parse_f64_token(tok: &str) -> f64 {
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

    #[test]
    fn test_hpss_subband_isolate_causal_zero_future_leakage() {
        let n = 128usize;
        let mut imp_a = vec![0.02f32; n];
        let mut who_a = vec![0.01f32; n];
        imp_a[20] = 1.40; // pure bass kick
        who_a[50] = 1.10; // rope whoosh
        imp_a[55] = 1.30; // shoe landing 25ms later (within 9-frame causal window)

        let mut imp_b = imp_a.clone();
        let mut who_b = who_a.clone();
        for i in 61..n {
            imp_b[i] = 4.50;
            who_b[i] = 3.80;
        }

        let (mut oi_a, mut ow_a, mut og_a) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        let (mut oi_b, mut ow_b, mut og_b) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        assert_eq!(
            hpss_subband_isolate_causal_batch(&imp_a, &who_a, 11, 9, 0.02, 0.02, &mut oi_a, &mut ow_a, &mut og_a),
            n
        );
        assert_eq!(
            hpss_subband_isolate_causal_batch(&imp_b, &who_b, 11, 9, 0.02, 0.02, &mut oi_b, &mut ow_b, &mut og_b),
            n
        );
        // Zero future leakage: all frames <= 60 must be bit-for-bit identical
        for i in 0..=60 {
            assert_eq!(oi_a[i].to_bits(), oi_b[i].to_bits(), "imp drift at {i}");
            assert_eq!(ow_a[i].to_bits(), ow_b[i].to_bits(), "who drift at {i}");
            assert_eq!(og_a[i].to_bits(), og_b[i].to_bits(), "gated drift at {i}");
        }
        assert_eq!(og_a[20], 0.0, "pure bass kick must not trigger gated energy");
        assert!(og_a[55] > 0.5, "causal coincident whoosh+impact must trigger at landing frame 55");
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

    fn dummy_jvf8_out_for_test(st: &mut Jvf8ExtractorState, ts_ns: i64, hip_y: f32) -> Jvf8StepOutput {
        st.step(&make_standing_jvf8_input(ts_ns, hip_y, 480.0))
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

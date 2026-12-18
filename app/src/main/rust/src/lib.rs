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
        let r = TAU * cutoff * dt;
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
    for r in 0..h {
        let row_off = r * w;
        let mut s_sum = 0i32;
        for c in 0..w {
            let p = row_off + c;
            s_sum += curr_y[p] as i32 - prev_y[p] as i32;
        }
        row_signed[r] = s_sum as f32 / (w as f32);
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

    for r in 0..h {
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
        row_avgs[r] = r_avg;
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
    pub best_slope: i32,
}

fn median_row_signed_delta(curr_y: &[u8], ref_y: &[u8], w: usize, h: usize) -> i32 {
    let mut sort_buf = [0.0f32; OPTICAL_ROI_MAX_H];
    for r in 0..h {
        let row_off = r * w;
        let mut s_sum = 0i32;
        for c in 0..w {
            let p = row_off + c;
            s_sum += curr_y[p] as i32 - ref_y[p] as i32;
        }
        sort_buf[r] = s_sum as f32 / (w as f32);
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
        for k in imp0..imp1 {
            let lo = k.saturating_sub(radius);
            let hi = k.saturating_add(radius).min(n - 1);
            let mut ref_max = 0.0f32;
            for &pv in &prev_mag[lo..=hi] {
                let s = sanitize_flux(pv);
                if s > ref_max {
                    ref_max = s;
                }
            }
            let cur = sanitize_flux(curr_mag[k]);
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
        for k in who0..who1 {
            let lo = k.saturating_sub(radius);
            let hi = k.saturating_add(radius).min(n - 1);
            let mut ref_max = 0.0f32;
            for &pv in &prev_mag[lo..=hi] {
                let s = sanitize_flux(pv);
                if s > ref_max {
                    ref_max = s;
                }
            }
            let cur = sanitize_flux(curr_mag[k]);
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
// Android JNI Bindings (Package: com.jumpropeai.nativebridge) — Zero-Panic
// ============================================================================
#[cfg(any(feature = "android", test))]
#[inline]
fn ranges_overlap_sizes(a: usize, len_a: usize, b: usize, len_b: usize) -> bool {
    a < b.saturating_add(len_b) && b < a.saturating_add(len_a)
}

#[cfg(feature = "android")]
mod android_jni {
    use super::*;
    use jni::objects::{JByteBuffer, JClass};
    use jni::sys::{jboolean, jdouble, jfloat, jint};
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
            ring.hpss_head = (unsafe { read_le_u32(ro, 40) } as usize) % HPSS_MAX_WINDOW;
            ring.hpss_count = (unsafe { read_le_u32(ro, 41) } as usize).min(HPSS_MAX_WINDOW);
            ring.coinc_head = (unsafe { read_le_u32(ro, 42) } as usize) % COINCIDENCE_MAX_WINDOW;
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
    #[pyo3(signature = (impact_band, whoosh_band, hpss_window=11, coincidence_window=9, min_impact_perc=0.02, min_whoosh_perc=0.02))]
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
    #[pyo3(signature = (samples, sample_rate=16000.0, cutoff_hz=80.0))]
    fn py_highpass_wind_filter(samples: Vec<f32>, sample_rate: f32, cutoff_hz: f32) -> Vec<f32> {
        let mut out = samples;
        let mut z1 = 0.0f32;
        let mut z2 = 0.0f32;
        highpass_wind_filter_in_place(&mut out, sample_rate, cutoff_hz, &mut z1, &mut z2);
        out
    }

    #[pymodule]
    fn jumpvex_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(py_interpolate_peak_ms, m)?)?;
        m.add_function(wrap_pyfunction!(py_one_euro_filter_series, m)?)?;
        m.add_function(wrap_pyfunction!(py_hpss_subband_isolate, m)?)?;
        m.add_function(wrap_pyfunction!(py_highpass_wind_filter, m)?)?;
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
}

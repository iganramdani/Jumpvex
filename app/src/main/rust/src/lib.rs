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
    pub is_broad_band: bool,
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
    if n < 2 || n > 16384 || n != im.len() || (n & (n - 1)) != 0 {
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
    let rot = ((rotation_degrees % 360) + 360) % 360;
    let (rx, ry) = match rot {
        90 => (norm_y, 1.0 - norm_x),
        180 => (1.0 - norm_x, 1.0 - norm_y),
        270 => (1.0 - norm_y, norm_x),
        _ => (norm_x, norm_y),
    };
    let max_x = (raw_w - 1).max(1) as f32;
    let max_y = (raw_h - 1).max(1) as f32;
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

    let rot = ((rotation_degrees % 360) + 360) % 360;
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
    if n < 3 || max_out == 0 || !score_threshold.is_finite() || !active_weight.is_finite() {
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
                || (prev_ts <= i64::MAX - offline_split_gap_ms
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

                for k in 0..kept_count {
                    if total_written >= max_out {
                        break;
                    }
                    let c_idx = selected_buf[k];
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
    #[allow(clippy::too_many_arguments)]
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
        let mut out = vec![0.0f32; num_keypoints.saturating_mul(3)];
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
    fn py_eval_catmull_rom_6ch_batch(in_packed: Vec<f32>, count: usize, u: f32) -> PyResult<Vec<f32>> {
        let mut out = vec![0.0f32; count.saturating_mul(6)];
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
    #[allow(clippy::too_many_arguments)]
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
    ) -> Vec<(i32, i64, f64, f32)> {
        let n = timestamps_ms.len();
        if n < 3 {
            return Vec::new();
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
        (0..kept)
            .map(|k| (out_fi[k], out_ts[k], out_sub[k], out_sc[k]))
            .collect()
    }

    #[pymodule]
    fn jumpvex_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(py_interpolate_peak_ms, m)?)?;
        m.add_function(wrap_pyfunction!(py_one_euro_filter_series, m)?)?;
        m.add_function(wrap_pyfunction!(py_hpss_subband_isolate, m)?)?;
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
}

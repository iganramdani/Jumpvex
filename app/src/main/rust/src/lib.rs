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
    pub const fn new(initial_rpm: f32) -> Self {
        let rpm = if initial_rpm > 0.0 { initial_rpm } else { 120.0 };
        Self {
            theta: 0.0,
            omega: TAU * (rpm / 60.0),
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
        self.theta = (self.theta + self.omega * dt_sec).rem_euclid(TAU);

        let q_theta = 0.02 * dt_sec;
        let q_omega = 0.50 * dt_sec;

        let p00_new = self.p00 + dt_sec * (self.p10 + self.p01) + dt_sec * dt_sec * self.p11 + q_theta;
        let p01_new = self.p01 + dt_sec * self.p11;
        let p10_new = self.p10 + dt_sec * self.p11;
        let p11_new = self.p11 + q_omega;

        self.p00 = p00_new;
        self.p01 = p01_new;
        self.p10 = p10_new;
        self.p11 = p11_new;
    }

    /// Correct phase with an observed bottom-dead-center (theta = 0.0) optical/audio hit.
    pub fn update_bottom_hit(&mut self, measurement_noise_var: f32) {
        let r_var = if measurement_noise_var.is_finite() && measurement_noise_var >= 0.0 {
            measurement_noise_var
        } else {
            0.05
        };
        let innovation = Self::wrap_pi(0.0 - self.theta);
        let s = (self.p00 + r_var).max(1e-5);
        let k0 = self.p00 / s;
        let k1 = self.p10 / s;

        self.theta = (self.theta + k0 * innovation).rem_euclid(TAU);
        self.omega = (self.omega + k1 * innovation).clamp(TAU * 0.5, TAU * 12.0);

        let p00_old = self.p00;
        let p01_old = self.p01;
        self.p00 = (self.p00 - k0 * p00_old).max(1e-6);
        self.p01 -= k0 * p01_old;
        self.p10 -= k1 * p00_old;
        self.p11 = (self.p11 - k1 * p01_old).max(1e-6);
    }

    #[inline]
    pub fn current_rpm(&self) -> f32 {
        (self.omega / TAU) * 60.0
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
            flush_denormal((recent_impact_max * recent_whoosh_max).sqrt())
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
        let w1 = (i + half_hpss).min(n - 1);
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
        let w1 = (i + eff_coinc).min(n - 1);
        let mut nearby_impact = 0.0f32;
        for &imp_v in &out_impact_perc[w0..=w1] {
            if imp_v > nearby_impact {
                nearby_impact = imp_v;
            }
        }
        if nearby_impact >= safe_min_imp {
            out_gated[i] = flush_denormal((who_p * nearby_impact).sqrt());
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
// Android JNI Bindings (Package: com.jumpropeai.nativebridge) — Zero-Panic
// ============================================================================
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
                let w1 = (i + half_hpss).min(n - 1);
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
                let w1 = (i + eff_coinc).min(n - 1);
                let mut nearby_impact = 0.0f32;
                for k in w0..=w1 {
                    let v = unsafe { read_le_f32(out_imp_ro, k) };
                    if v > nearby_impact {
                        nearby_impact = v;
                    }
                }
                let gated = if nearby_impact >= safe_min_imp {
                    flush_denormal((who_p_val * nearby_impact).sqrt())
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
                ring.impact_hist[k] = unsafe { read_le_f32(ro, k) };
                ring.whoosh_hist[k] = unsafe { read_le_f32(ro, HPSS_MAX_WINDOW + k) };
            }
            let coinc_base = HPSS_MAX_WINDOW * 2;
            for k in 0..COINCIDENCE_MAX_WINDOW {
                ring.impact_perc_ring[k] = unsafe { read_le_f32(ro, coinc_base + k) };
                ring.whoosh_perc_ring[k] =
                    unsafe { read_le_f32(ro, coinc_base + COINCIDENCE_MAX_WINDOW + k) };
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

    #[inline]
    fn ranges_overlap_sizes(a: usize, len_a: usize, b: usize, len_b: usize) -> bool {
        a < b.saturating_add(len_b) && b < a.saturating_add(len_a)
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
                *slot = unsafe { read_le_f32(state_ro, k) };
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
}

use std::f32::consts::TAU;

use crate::dsp::flush_denormal;


// ============================================================================
// [AI-06] Zero-GC 9–11 Frame HPSS Sub-Band Audio Split (60–250 Hz vs 2.5–8 kHz)
// ============================================================================
pub const HPSS_MIN_WINDOW: usize = 9;
pub const HPSS_MAX_WINDOW: usize = 11;
pub const COINCIDENCE_MAX_WINDOW: usize = 9;
pub const SUBBAND_STATE_FLOATS: usize = 48;

#[inline]
pub(crate) fn sanitize_flux(x: f32) -> f32 {
    if x.is_finite() && x > 0.0 {
        flush_denormal(x)
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn normalize_hpss_window(w: usize) -> usize {
    if w <= HPSS_MIN_WINDOW {
        HPSS_MIN_WINDOW
    } else {
        HPSS_MAX_WINDOW
    }
}

pub(crate) fn median_stack_11(buf: &mut [f32; HPSS_MAX_WINDOW], len: usize) -> f32 {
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
    pub(crate) impact_hist: [f32; HPSS_MAX_WINDOW],
    pub(crate) whoosh_hist: [f32; HPSS_MAX_WINDOW],
    pub(crate) impact_perc_ring: [f32; COINCIDENCE_MAX_WINDOW],
    pub(crate) whoosh_perc_ring: [f32; COINCIDENCE_MAX_WINDOW],
    pub(crate) hpss_head: usize,
    pub(crate) hpss_count: usize,
    pub(crate) coinc_head: usize,
    pub(crate) coinc_count: usize,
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

/// [P2R-02] Strictly causal batch wrapper over `SubBandHpssRing::step` (zero future lookahead),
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
    let mut state = SubBandHpssRing::default();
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

pub const SUPERFLUX_OUT_FLOATS: usize = 4;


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
// Wave 2 Unification: Unified Radix-2 FFT, Ref3 Ears 64-Mel STFT & Ref2 Eyes
// ============================================================================

const REF3_AUDIO_SR: usize = 16000;
const REF3_N_FFT: usize = 512;
const REF3_HOP: usize = 256;
const REF3_N_MELS: usize = 64;
const REF3_SPEC_TIME_BINS: usize = 64;
pub(crate) const REF3_SPEC_LEN: usize = 2 * REF3_N_MELS * REF3_SPEC_TIME_BINS;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;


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


}


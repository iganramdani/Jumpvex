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
        let safe_min_cutoff = if min_cutoff > 1e-6 { min_cutoff } else { 1.0 };
        let safe_beta = if beta >= 0.0 { beta } else { 0.0 };
        let safe_d_cutoff = if d_cutoff > 1e-6 { d_cutoff } else { 1.0 };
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
        let dx = (x - self.x_prev) / dt_sec;
        let dx_hat = flush_denormal(a_d * dx + (1.0 - a_d) * self.dx_prev);

        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = Self::smoothing_factor(dt_sec, cutoff);
        let x_hat = flush_denormal(a * x + (1.0 - a) * self.x_prev);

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
// Android JNI Bindings (Package: com.jumpropeai.nativebridge) — Zero-Panic
// ============================================================================
#[cfg(feature = "android")]
mod android_jni {
    use super::*;
    use jni::objects::{JByteBuffer, JClass};
    use jni::sys::{jdouble, jfloat, jint};
    use jni::JNIEnv;
    use std::panic::catch_unwind;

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
            Ok(ptr) if !ptr.is_null() => ptr as *mut u8,
            _ => return -2,
        };

        let in_cap = env.get_direct_buffer_capacity(&input_buf).unwrap_or(0);
        let out_cap = env.get_direct_buffer_capacity(&output_buf).unwrap_or(0);
        if in_cap < req_bytes || out_cap < req_bytes {
            return -3;
        }

        let res = catch_unwind(|| {
            let mut filter = OneEuroFilter::new(min_cutoff, beta, d_cutoff);
            // Read/write 4-byte little-endian floats via raw byte pointers so both
            // unaligned addresses and aliased/in-place buffers are 100% UB-free.
            for i in 0..n {
                let byte_offset = i * 4;
                let mut in_bytes = [0u8; 4];
                // Safety: validated non-null direct buffers and byte_offset + 4 <= req_bytes <= cap.
                unsafe {
                    std::ptr::copy_nonoverlapping(in_ptr.add(byte_offset), in_bytes.as_mut_ptr(), 4);
                }
                let x = f32::from_le_bytes(in_bytes);
                let y = filter.filter(x, dt_sec);
                let out_bytes = y.to_le_bytes();
                unsafe {
                    std::ptr::copy_nonoverlapping(out_bytes.as_ptr(), out_ptr.add(byte_offset), 4);
                }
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

    #[pymodule]
    fn jumpvex_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(py_interpolate_peak_ms, m)?)?;
        m.add_function(wrap_pyfunction!(py_one_euro_filter_series, m)?)?;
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
    fn test_rope_kalman_phase_locks_to_bottom_hit() {
        let mut kf = RopePhaseKalmanSolver::new(180.0);
        kf.predict(0.30);
        kf.update_bottom_hit(0.02);
        assert!(kf.current_rpm() > 120.0 && kf.current_rpm() < 260.0);
        // NaN / negative noise variance guard
        kf.update_bottom_hit(f32::NAN);
        assert!(kf.theta.is_finite() && kf.omega.is_finite());
    }
}

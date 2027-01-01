use crate::*;
use crate::audio::{median_stack_11, normalize_hpss_window, sanitize_flux, REF3_SPEC_LEN};
use crate::dsp::ranges_overlap_sizes;
use crate::mini_var::MINIVAR_POOL_STACK_CAP;
use crate::vision::bt601_yuv_to_argb_pixel;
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
            for (i, slot) in tmp.iter_mut().enumerate().take(n) {
                *slot = unsafe { read_le_f32(p, i) };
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
            for (i, slot) in tmp.iter_mut().enumerate().take(n) {
                *slot = unsafe { read_le_f32(p, i) };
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
        if !(2..=16384).contains(&n) || (n & (n - 1)) != 0 {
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
                for (i, slot) in inp.iter_mut().enumerate().take(in_floats) {
                    *slot = read_le_f32(in_ptr, i);
                }
            }
            if !eval_catmull_rom_6ch_batch(&inp[..in_floats], n, u, &mut out[..out_floats]) {
                return -1;
            }
            unsafe {
                for (i, &val) in out.iter().enumerate().take(out_floats) {
                    write_le_f32(out_ptr, i, val);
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
            for (i, &val) in out_pos
                .iter()
                .enumerate()
                .take(end_idx as usize + 1)
                .skip(start_idx as usize)
            {
                write_le_f32(out_ptr, i, val);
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
            for (i, slot) in values.iter_mut().enumerate().take(n) {
                *slot = read_le_f32(ptr, i);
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
            for (i, slot) in samples.iter_mut().enumerate().take(n) {
                *slot = read_le_f32(ptr, i);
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

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativePoseRoiUpdateDirect(
    env: JNIEnv,
    _class: JClass,
    state_buf: JByteBuffer,
    keypoints_buf: JByteBuffer,
    has_keypoints: jboolean,
    frame_w: jint,
    frame_h: jint,
    out_roi_buf: JByteBuffer,
) -> jint {
    let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
        if frame_w <= 0 || frame_h <= 0 {
            return -3;
        }
        let st_ptr = match env.get_direct_buffer_address(&state_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        let out_ptr = match env.get_direct_buffer_address(&out_roi_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        if env.get_direct_buffer_capacity(&state_buf).unwrap_or(0) < POSE_ROI_STATE_BYTES
            || env.get_direct_buffer_capacity(&out_roi_buf).unwrap_or(0) < 16
        {
            return -3;
        }
        if ranges_overlap_sizes(st_ptr as usize, POSE_ROI_STATE_BYTES, out_ptr as usize, 16) {
            return -5;
        }

        let mut st_copy = [0u8; POSE_ROI_STATE_BYTES];
        unsafe {
            std::ptr::copy_nonoverlapping(st_ptr as *const u8, st_copy.as_mut_ptr(), POSE_ROI_STATE_BYTES);
        }
        let Some(mut tracker) = PoseRoiTrackerState::from_le_bytes(&st_copy) else {
            return -3;
        };

        let fw = frame_w as usize;
        let fh = frame_h as usize;
        let roi = if has_keypoints != 0 {
            let kpt_bytes = POSE_ROI_KEYPOINTS_FLOATS * 4;
            let kpt_ptr = match env.get_direct_buffer_address(&keypoints_buf) {
                Ok(p) if !p.is_null() => p as *const u8,
                _ => return -1,
            };
            if env.get_direct_buffer_capacity(&keypoints_buf).unwrap_or(0) < kpt_bytes {
                return -3;
            }
            if ranges_overlap_sizes(st_ptr as usize, POSE_ROI_STATE_BYTES, kpt_ptr as usize, kpt_bytes)
                || ranges_overlap_sizes(out_ptr as usize, 16, kpt_ptr as usize, kpt_bytes)
            {
                return -5;
            }
            let mut kpts = [0.0f32; POSE_ROI_KEYPOINTS_FLOATS];
            unsafe {
                for (i, slot) in kpts.iter_mut().enumerate() {
                    *slot = read_le_f32(kpt_ptr, i);
                }
            }
            tracker.update_from_keypoints(&kpts, fw, fh)
        } else {
            tracker.current_roi(fw, fh, None)
        };

        if !tracker.to_le_bytes(&mut st_copy) {
            return -3;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(st_copy.as_ptr(), st_ptr, POSE_ROI_STATE_BYTES);
            write_le_f32(out_ptr, 0, roi.x);
            write_le_f32(out_ptr, 1, roi.y);
            write_le_f32(out_ptr, 2, roi.w);
            write_le_f32(out_ptr, 3, roi.h);
        }
        if tracker.has_track { 1 } else { 0 }
    }));
    res.unwrap_or(-4)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativePoseRoiCropNormalizeArgbDirect(
    env: JNIEnv,
    _class: JClass,
    argb_buf: JByteBuffer,
    frame_w: jint,
    frame_h: jint,
    roi_x: jfloat,
    roi_y: jfloat,
    roi_w: jfloat,
    roi_h: jfloat,
    bgr_order: jboolean,
    out_nchw_buf: JByteBuffer,
) -> jint {
    let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
        if frame_w <= 0 || frame_h <= 0 {
            return -3;
        }
        let fw = frame_w as usize;
        let fh = frame_h as usize;
        let Some(argb_pixels) = fw.checked_mul(fh) else { return -3 };
        let Some(argb_bytes) = argb_pixels.checked_mul(4) else { return -3 };
        let out_bytes = POSE_ROI_TENSOR_FLOATS * 4;

        let argb_ptr = match env.get_direct_buffer_address(&argb_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let out_ptr = match env.get_direct_buffer_address(&out_nchw_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        if env.get_direct_buffer_capacity(&argb_buf).unwrap_or(0) < argb_bytes
            || env.get_direct_buffer_capacity(&out_nchw_buf).unwrap_or(0) < out_bytes
        {
            return -3;
        }
        if ranges_overlap_sizes(argb_ptr as usize, argb_bytes, out_ptr as usize, out_bytes) {
            return -5;
        }

        let roi = PoseRoiRect {
            x: roi_x,
            y: roi_y,
            w: roi_w,
            h: roi_h,
        };
        let argb_slice = unsafe { std::slice::from_raw_parts(argb_ptr, argb_bytes) };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_bytes) };
        if !crop_normalize_argb_le_bytes_to_nchw_le_bytes(
            argb_slice,
            fw,
            fh,
            roi,
            bgr_order != 0,
            out_slice,
        ) {
            return -3;
        }
        1
    }));
    res.unwrap_or(-4)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativePoseRoiCropNormalizeNv21Direct(
    env: JNIEnv,
    _class: JClass,
    nv21_buf: JByteBuffer,
    raw_w: jint,
    raw_h: jint,
    rotation_degrees: jint,
    roi_x: jfloat,
    roi_y: jfloat,
    roi_w: jfloat,
    roi_h: jfloat,
    bgr_order: jboolean,
    out_nchw_buf: JByteBuffer,
) -> jint {
    let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
        if raw_w <= 0 || raw_h <= 0 {
            return -3;
        }
        let rw = raw_w as usize;
        let rh = raw_h as usize;
        let Some(y_plane_size) = rw.checked_mul(rh) else { return -3 };
        let req_nv21 = y_plane_size.saturating_add(y_plane_size >> 1);
        let out_bytes = POSE_ROI_TENSOR_FLOATS * 4;

        let nv21_ptr = match env.get_direct_buffer_address(&nv21_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let out_ptr = match env.get_direct_buffer_address(&out_nchw_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        let nv21_cap = env.get_direct_buffer_capacity(&nv21_buf).unwrap_or(0);
        if nv21_cap < req_nv21
            || env.get_direct_buffer_capacity(&out_nchw_buf).unwrap_or(0) < out_bytes
        {
            return -3;
        }
        if ranges_overlap_sizes(nv21_ptr as usize, nv21_cap, out_ptr as usize, out_bytes) {
            return -5;
        }

        let roi = PoseRoiRect {
            x: roi_x,
            y: roi_y,
            w: roi_w,
            h: roi_h,
        };
        let nv21_slice = unsafe { std::slice::from_raw_parts(nv21_ptr, nv21_cap) };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_bytes) };
        if !crop_normalize_nv21_to_nchw_le_bytes(
            nv21_slice,
            rw,
            rh,
            rotation_degrees,
            roi,
            bgr_order != 0,
            out_slice,
        ) {
            return -3;
        }
        1
    }));
    res.unwrap_or(-4)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativePoseRoiCropNormalizeYuvDirect(
    env: JNIEnv,
    _class: JClass,
    y_buf: JByteBuffer,
    u_buf: JByteBuffer,
    v_buf: JByteBuffer,
    y_row_stride: jint,
    y_pixel_stride: jint,
    u_row_stride: jint,
    u_pixel_stride: jint,
    v_row_stride: jint,
    v_pixel_stride: jint,
    raw_w: jint,
    raw_h: jint,
    rotation_degrees: jint,
    roi_x: jfloat,
    roi_y: jfloat,
    roi_w: jfloat,
    roi_h: jfloat,
    bgr_order: jboolean,
    out_nchw_buf: JByteBuffer,
) -> jint {
    let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
        if raw_w <= 0
            || raw_h <= 0
            || y_row_stride <= 0
            || y_pixel_stride <= 0
            || u_row_stride <= 0
            || u_pixel_stride <= 0
            || v_row_stride <= 0
            || v_pixel_stride <= 0
        {
            return -3;
        }
        let out_bytes = POSE_ROI_TENSOR_FLOATS * 4;
        let y_ptr = match env.get_direct_buffer_address(&y_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let u_ptr = match env.get_direct_buffer_address(&u_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let v_ptr = match env.get_direct_buffer_address(&v_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let out_ptr = match env.get_direct_buffer_address(&out_nchw_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        let y_cap = env.get_direct_buffer_capacity(&y_buf).unwrap_or(0);
        let u_cap = env.get_direct_buffer_capacity(&u_buf).unwrap_or(0);
        let v_cap = env.get_direct_buffer_capacity(&v_buf).unwrap_or(0);
        if y_cap == 0
            || u_cap == 0
            || v_cap == 0
            || env.get_direct_buffer_capacity(&out_nchw_buf).unwrap_or(0) < out_bytes
        {
            return -3;
        }
        if ranges_overlap_sizes(y_ptr as usize, y_cap, out_ptr as usize, out_bytes)
            || ranges_overlap_sizes(u_ptr as usize, u_cap, out_ptr as usize, out_bytes)
            || ranges_overlap_sizes(v_ptr as usize, v_cap, out_ptr as usize, out_bytes)
        {
            return -5;
        }

        let roi = PoseRoiRect {
            x: roi_x,
            y: roi_y,
            w: roi_w,
            h: roi_h,
        };
        let y_slice = unsafe { std::slice::from_raw_parts(y_ptr, y_cap) };
        let u_slice = unsafe { std::slice::from_raw_parts(u_ptr, u_cap) };
        let v_slice = unsafe { std::slice::from_raw_parts(v_ptr, v_cap) };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_bytes) };
        if !crop_normalize_yuv420_to_nchw_le_bytes(
            y_slice,
            u_slice,
            v_slice,
            y_row_stride as usize,
            y_pixel_stride as usize,
            u_row_stride as usize,
            u_pixel_stride as usize,
            v_row_stride as usize,
            v_pixel_stride as usize,
            raw_w as usize,
            raw_h as usize,
            rotation_degrees,
            roi,
            bgr_order != 0,
            out_slice,
        ) {
            return -3;
        }
        1
    }));
    res.unwrap_or(-4)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeDecodeSimCcHalpe26UnprojectDirect(
    env: JNIEnv,
    _class: JClass,
    simcc_x_buf: JByteBuffer,
    simcc_y_buf: JByteBuffer,
    num_bins_x: jint,
    num_bins_y: jint,
    split_ratio: jfloat,
    window_radius: jint,
    temperature: jfloat,
    roi_x: jfloat,
    roi_y: jfloat,
    roi_w: jfloat,
    roi_h: jfloat,
    out_xyc_buf: JByteBuffer,
) -> jint {
    let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
        if num_bins_x <= 0 || num_bins_y <= 0 {
            return -3;
        }
        let bx = num_bins_x as usize;
        let by = num_bins_y as usize;
        let Some(len_x) = HALPE26_NUM_KEYPOINTS.checked_mul(bx) else { return -3 };
        let Some(len_y) = HALPE26_NUM_KEYPOINTS.checked_mul(by) else { return -3 };
        let Some(bytes_x) = len_x.checked_mul(4) else { return -3 };
        let Some(bytes_y) = len_y.checked_mul(4) else { return -3 };
        let out_bytes = POSE_ROI_KEYPOINTS_FLOATS * 4;

        let x_ptr = match env.get_direct_buffer_address(&simcc_x_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let y_ptr = match env.get_direct_buffer_address(&simcc_y_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let out_ptr = match env.get_direct_buffer_address(&out_xyc_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        if env.get_direct_buffer_capacity(&simcc_x_buf).unwrap_or(0) < bytes_x
            || env.get_direct_buffer_capacity(&simcc_y_buf).unwrap_or(0) < bytes_y
            || env.get_direct_buffer_capacity(&out_xyc_buf).unwrap_or(0) < out_bytes
        {
            return -3;
        }
        if ranges_overlap_sizes(out_ptr as usize, out_bytes, x_ptr as usize, bytes_x)
            || ranges_overlap_sizes(out_ptr as usize, out_bytes, y_ptr as usize, bytes_y)
        {
            return -5;
        }

        let sx_slice = unsafe { std::slice::from_raw_parts(x_ptr, bytes_x) };
        let sy_slice = unsafe { std::slice::from_raw_parts(y_ptr, bytes_y) };
        let mut out_xyc = [0.0f32; POSE_ROI_KEYPOINTS_FLOATS];
        let roi = PoseRoiRect {
            x: roi_x,
            y: roi_y,
            w: roi_w,
            h: roi_h,
        };
        if !decode_simcc_halpe26_unproject_le_bytes(
            sx_slice,
            sy_slice,
            bx,
            by,
            split_ratio,
            window_radius,
            temperature,
            roi,
            &mut out_xyc,
        ) {
            return -3;
        }
        unsafe {
            for (i, &val) in out_xyc.iter().enumerate() {
                write_le_f32(out_ptr, i, val);
            }
        }
        1
    }));
    res.unwrap_or(-4)
}

#[no_mangle]
pub extern "system" fn Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_nativeExtractHalpe26StepDirect(
    env: JNIEnv,
    _class: JClass,
    state_buf: JByteBuffer,
    in_frame_buf: JByteBuffer,
    out_frame_buf: JByteBuffer,
) -> jint {
    let res = catch_unwind(std::panic::AssertUnwindSafe(|| -> jint {
        let st_ptr = match env.get_direct_buffer_address(&state_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        let in_ptr = match env.get_direct_buffer_address(&in_frame_buf) {
            Ok(p) if !p.is_null() => p as *const u8,
            _ => return -1,
        };
        let out_ptr = match env.get_direct_buffer_address(&out_frame_buf) {
            Ok(p) if !p.is_null() => p,
            _ => return -2,
        };
        if env.get_direct_buffer_capacity(&state_buf).unwrap_or(0) < HALPE26_STATE_BYTES
            || env.get_direct_buffer_capacity(&in_frame_buf).unwrap_or(0) < HALPE26_IN_BYTES
            || env.get_direct_buffer_capacity(&out_frame_buf).unwrap_or(0) < HALPE26_OUT_BYTES
        {
            return -3;
        }
        if ranges_overlap_sizes(st_ptr as usize, HALPE26_STATE_BYTES, in_ptr as usize, HALPE26_IN_BYTES)
            || ranges_overlap_sizes(st_ptr as usize, HALPE26_STATE_BYTES, out_ptr as usize, HALPE26_OUT_BYTES)
            || ranges_overlap_sizes(in_ptr as usize, HALPE26_IN_BYTES, out_ptr as usize, HALPE26_OUT_BYTES)
        {
            return -5;
        }

        let mut st_copy = [0u8; HALPE26_STATE_BYTES];
        let mut in_copy = [0u8; HALPE26_IN_BYTES];
        let mut out_copy = [0u8; HALPE26_OUT_BYTES];
        unsafe {
            std::ptr::copy_nonoverlapping(st_ptr as *const u8, st_copy.as_mut_ptr(), HALPE26_STATE_BYTES);
            std::ptr::copy_nonoverlapping(in_ptr, in_copy.as_mut_ptr(), HALPE26_IN_BYTES);
        }
        let Some(mut extractor) = Halpe26ExtractorState::from_le_bytes(&st_copy) else {
            return -3;
        };
        let Some(inp) = decode_halpe26_input_le(&in_copy) else {
            return -3;
        };
        let out = extractor.step(&inp);
        if !extractor.to_le_bytes(&mut st_copy) || !encode_halpe26_output_le(&out, &mut out_copy) {
            return -3;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(st_copy.as_ptr(), st_ptr, HALPE26_STATE_BYTES);
            std::ptr::copy_nonoverlapping(out_copy.as_ptr(), out_ptr, HALPE26_OUT_BYTES);
        }
        1
    }));
    res.unwrap_or(-4)
}


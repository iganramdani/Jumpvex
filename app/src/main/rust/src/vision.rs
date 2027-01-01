use crate::dsp::flush_denormal;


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
// [SIG-11] Multi-Angle 5-Slope Slant-Stack (Radon) Rope Detector + 3-Frame Diff
// ============================================================================
pub const RADON_SLOPES: [i32; 5] = [-2, -1, 0, 1, 2];
pub const RADON_SLOPE_DIVISOR: i32 = 8;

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
pub(crate) fn bt601_yuv_to_argb_pixel(y_u8: u8, r_chr: i32, g_chr: i32, b_chr: i32) -> u32 {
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

/// [AI-21] Resolution-aware Eye Scale Confidence aligned with Python Ref 2 v4
/// (`jgt_referee2_wrist_handle.py:compute_scale_confidence`), capping low-res bitmaps (< 360px) at 0.36.
#[inline]
pub fn compute_resolution_aware_eye_scale_confidence(
    torso_px: f32,
    frame_height_px: f32,
    raw_bitmap_min_dim_px: i32,
    raw_crop_side_px: f32,
) -> f32 {
    if !torso_px.is_finite()
        || torso_px <= 0.0
        || !frame_height_px.is_finite()
        || frame_height_px <= 0.0
        || !raw_crop_side_px.is_finite()
        || raw_crop_side_px <= 0.0
        || raw_bitmap_min_dim_px <= 0
    {
        return 0.0;
    }
    let raw_conf = ((raw_crop_side_px - 16.0) / 24.0).clamp(0.0, 1.0);
    if raw_bitmap_min_dim_px < 360 {
        raw_conf.min(0.36)
    } else {
        raw_conf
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


const SIMCC_DEFAULT_TEMP: f32 = 1.0;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;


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
    fn test_compute_resolution_aware_eye_scale_confidence_python_parity() {
        // 1080p downsampled to 540x960 with torso = 140px, crop_side = 77px -> 1.0 (>= 0.99)
        let c_full = compute_resolution_aware_eye_scale_confidence(140.0, 960.0, 540, 77.0);
        assert!(c_full >= 0.99, "expected >= 0.99 for 77px crop on 540p, got {c_full}");

        // Medium-wide shot crop_side = 32px, min_dim = 540px -> (32-16)/24 = 0.6667 (> 0.50, shield_015 active)
        let c_mid = compute_resolution_aware_eye_scale_confidence(80.0, 960.0, 540, 32.0);
        assert!(
            (c_mid - (16.0 / 24.0)).abs() < 1e-4 && c_mid > 0.50,
            "expected ~0.6667 (> 0.50) for 32px crop on 540p, got {c_mid}"
        );

        // Low-res min_dim = 180px -> capped <= 0.36
        let c_low = compute_resolution_aware_eye_scale_confidence(80.0, 320.0, 180, 48.0);
        assert!(
            (c_low - 0.36).abs() < 1e-5,
            "expected low-res cap 0.36 for min_dim=180px, got {c_low}"
        );

        // NaN / <= 0 -> 0.0
        assert_eq!(compute_resolution_aware_eye_scale_confidence(f32::NAN, 960.0, 540, 48.0), 0.0);
        assert_eq!(compute_resolution_aware_eye_scale_confidence(140.0, f32::NAN, 540, 48.0), 0.0);
        assert_eq!(compute_resolution_aware_eye_scale_confidence(140.0, 960.0, 540, f32::NAN), 0.0);
        assert_eq!(compute_resolution_aware_eye_scale_confidence(0.0, 960.0, 540, 48.0), 0.0);
        assert_eq!(compute_resolution_aware_eye_scale_confidence(140.0, 0.0, 540, 48.0), 0.0);
        assert_eq!(compute_resolution_aware_eye_scale_confidence(140.0, 960.0, 0, 48.0), 0.0);
        assert_eq!(compute_resolution_aware_eye_scale_confidence(140.0, 960.0, 540, 0.0), 0.0);
        assert_eq!(compute_resolution_aware_eye_scale_confidence(140.0, 960.0, 540, -10.0), 0.0);
    }

}


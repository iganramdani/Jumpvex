use crate::dsp::flush_denormal;
use crate::vision::decode_simcc_1d;

// ============================================================================
// Halpe26 Canonical Keypoint Topology & Self-Bootstrap Pose ROI Tracker
// ============================================================================
pub const HALPE26_NUM_KEYPOINTS: usize = 26;
pub const HALPE26_NOSE: usize = 0;
pub const HALPE26_LEFT_EYE: usize = 1;
pub const HALPE26_RIGHT_EYE: usize = 2;
pub const HALPE26_LEFT_EAR: usize = 3;
pub const HALPE26_RIGHT_EAR: usize = 4;
pub const HALPE26_LEFT_SHOULDER: usize = 5;
pub const HALPE26_RIGHT_SHOULDER: usize = 6;
pub const HALPE26_LEFT_ELBOW: usize = 7;
pub const HALPE26_RIGHT_ELBOW: usize = 8;
pub const HALPE26_LEFT_WRIST: usize = 9;
pub const HALPE26_RIGHT_WRIST: usize = 10;
pub const HALPE26_LEFT_HIP: usize = 11;
pub const HALPE26_RIGHT_HIP: usize = 12;
pub const HALPE26_LEFT_KNEE: usize = 13;
pub const HALPE26_RIGHT_KNEE: usize = 14;
pub const HALPE26_LEFT_ANKLE: usize = 15;
pub const HALPE26_RIGHT_ANKLE: usize = 16;
pub const HALPE26_HEAD: usize = 17;
pub const HALPE26_NECK: usize = 18;
pub const HALPE26_HIP_CENTER: usize = 19;
pub const HALPE26_LEFT_BIG_TOE: usize = 20;
pub const HALPE26_RIGHT_BIG_TOE: usize = 21;
pub const HALPE26_LEFT_SMALL_TOE: usize = 22;
pub const HALPE26_RIGHT_SMALL_TOE: usize = 23;
pub const HALPE26_LEFT_HEEL: usize = 24;
pub const HALPE26_RIGHT_HEEL: usize = 25;

pub const POSE_ROI_INPUT_W: usize = 192;
pub const POSE_ROI_INPUT_H: usize = 256;
pub const POSE_ROI_PLANE_FLOATS: usize = POSE_ROI_INPUT_W * POSE_ROI_INPUT_H;
pub const POSE_ROI_TENSOR_FLOATS: usize = 3 * POSE_ROI_PLANE_FLOATS; // 147_456
pub const POSE_ROI_KEYPOINTS_FLOATS: usize = HALPE26_NUM_KEYPOINTS * 3; // 78 (312 B)
pub const POSE_ROI_ASPECT_RATIO: f32 = (POSE_ROI_INPUT_W as f32) / (POSE_ROI_INPUT_H as f32); // 0.75
pub const POSE_ROI_BBOX_PAD_SCALE: f32 = 1.25;
pub const POSE_ROI_VISIBLE_CONF_THRESH: f32 = 0.30;
pub const POSE_ROI_MIN_VISIBLE_KPTS: usize = 4;
pub const POSE_ROI_DEFAULT_SMOOTH_ALPHA: f32 = 0.35;
pub const POSE_ROI_DEFAULT_MAX_LOST_FRAMES: u32 = 3;
pub const POSE_ROI_STATE_BYTES: usize = 64;
const POSE_ROI_STATE_MAGIC: u32 = 0x5052_4F49; // "PROI"

pub const IMAGENET_MEAN_RGB: [f32; 3] = [123.675, 116.28, 103.53];
pub const IMAGENET_STD_RGB: [f32; 3] = [58.395, 57.12, 57.375];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseRoiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Default for PoseRoiRect {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: POSE_ROI_INPUT_W as f32,
            h: POSE_ROI_INPUT_H as f32,
        }
    }
}

/// Computes the full-frame 3:4 (`192x256`) letterbox ROI that inscribes the entire
/// `(frame_w, frame_h)` image without cropping any athlete limb on Frame 1 or lost track.
pub fn compute_full_frame_letterbox_roi(frame_w: usize, frame_h: usize) -> PoseRoiRect {
    let fw = (frame_w.max(1)) as f32;
    let fh = (frame_h.max(1)) as f32;
    let frame_aspect = fw / fh;
    let (roi_w, roi_h) = if frame_aspect >= POSE_ROI_ASPECT_RATIO {
        let w = fw;
        let h = w / POSE_ROI_ASPECT_RATIO;
        (w, h)
    } else {
        let h = fh;
        let w = h * POSE_ROI_ASPECT_RATIO;
        (w, h)
    };
    PoseRoiRect {
        x: flush_denormal(0.5 * (fw - roi_w)),
        y: flush_denormal(0.5 * (fh - roi_h)),
        w: flush_denormal(roi_w.max(1.0)),
        h: flush_denormal(roi_h.max(1.0)),
    }
}

/// Fits a raw box `[min_x, min_y, max_x, max_y]` with `pad_scale` expansion to exact 3:4
/// aspect ratio and clamps it to `(frame_w, frame_h)` bounds.
pub fn fit_padded_3x4_roi(
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    frame_w: usize,
    frame_h: usize,
    pad_scale: f32,
) -> PoseRoiRect {
    let full = compute_full_frame_letterbox_roi(frame_w, frame_h);
    if !min_x.is_finite()
        || !min_y.is_finite()
        || !max_x.is_finite()
        || !max_y.is_finite()
        || max_x < min_x
        || max_y < min_y
    {
        return full;
    }
    let fw = (frame_w.max(1)) as f32;
    let fh = (frame_h.max(1)) as f32;
    let safe_pad = if pad_scale.is_finite() && pad_scale >= 1.0 {
        pad_scale.min(3.0)
    } else {
        POSE_ROI_BBOX_PAD_SCALE
    };

    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let min_w = (fw * 0.08).max(16.0);
    let min_h = (fh * 0.12).max(24.0);
    let raw_w = (max_x - min_x).max(min_w);
    let raw_h = (max_y - min_y).max(min_h);

    let mut w = raw_w * safe_pad;
    let mut h = raw_h * safe_pad;

    if (w / h) > POSE_ROI_ASPECT_RATIO {
        h = w / POSE_ROI_ASPECT_RATIO;
    } else {
        w = h * POSE_ROI_ASPECT_RATIO;
    }

    if w > full.w || h > full.h {
        w = full.w;
        h = full.h;
    }

    let x = if w <= fw {
        (cx - 0.5 * w).clamp(0.0, fw - w)
    } else {
        0.5 * (fw - w)
    };
    let y = if h <= fh {
        (cy - 0.5 * h).clamp(0.0, fh - h)
    } else {
        0.5 * (fh - h)
    };

    PoseRoiRect {
        x: flush_denormal(x),
        y: flush_denormal(y),
        w: flush_denormal(w.max(1.0)),
        h: flush_denormal(h.max(1.0)),
    }
}

/// Optional `< 0.5 ms` strided luma motion-diff ROI fallback helper for Frame 1 / lost track.
/// Scans every 4th row/col of `(curr_y, prev_y)` and returns a 1.25x padded 3:4 ROI around
/// moving pixels, or `None` if motion is insufficient (caller falls back to full-frame letterbox).
pub fn estimate_motion_diff_roi_from_luma(
    curr_y: &[u8],
    prev_y: &[u8],
    frame_w: usize,
    frame_h: usize,
    diff_thresh: u8,
    min_active_samples: usize,
) -> Option<PoseRoiRect> {
    if frame_w == 0 || frame_h == 0 {
        return None;
    }
    let req = frame_w.checked_mul(frame_h)?;
    if curr_y.len() < req || prev_y.len() < req {
        return None;
    }

    let stride_x = (frame_w / 160).clamp(1, 8);
    let stride_y = (frame_h / 120).clamp(1, 8);
    let thresh_i = diff_thresh.max(1) as i32;
    let min_samples = min_active_samples.max(4);

    let mut min_x = frame_w;
    let mut min_y = frame_h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut active = 0usize;

    let mut r = 0usize;
    while r < frame_h {
        let row_off = r * frame_w;
        let mut c = 0usize;
        while c < frame_w {
            let idx = row_off + c;
            let d = (curr_y[idx] as i32 - prev_y[idx] as i32).abs();
            if d >= thresh_i {
                if c < min_x {
                    min_x = c;
                }
                if c > max_x {
                    max_x = c;
                }
                if r < min_y {
                    min_y = r;
                }
                if r > max_y {
                    max_y = r;
                }
                active += 1;
            }
            c += stride_x;
        }
        r += stride_y;
    }

    if active < min_samples || max_x <= min_x || max_y <= min_y {
        return None;
    }

    Some(fit_padded_3x4_roi(
        min_x as f32,
        min_y as f32,
        max_x as f32,
        max_y as f32,
        frame_w,
        frame_h,
        POSE_ROI_BBOX_PAD_SCALE,
    ))
}

/// Detector-Free Self-Bootstrap + Rust ROI Lock tracker state.
#[derive(Clone, Copy, Debug)]
pub struct PoseRoiTrackerState {
    pub roi: PoseRoiRect,
    pub has_track: bool,
    pub lost_frames: u32,
    pub smooth_alpha: f32,
    pub conf_thresh: f32,
    pub max_lost_frames: u32,
    pub frame_w: u32,
    pub frame_h: u32,
}

impl Default for PoseRoiTrackerState {
    fn default() -> Self {
        Self::new()
    }
}

impl PoseRoiTrackerState {
    pub const fn new() -> Self {
        Self {
            roi: PoseRoiRect {
                x: 0.0,
                y: 0.0,
                w: POSE_ROI_INPUT_W as f32,
                h: POSE_ROI_INPUT_H as f32,
            },
            has_track: false,
            lost_frames: 0,
            smooth_alpha: POSE_ROI_DEFAULT_SMOOTH_ALPHA,
            conf_thresh: POSE_ROI_VISIBLE_CONF_THRESH,
            max_lost_frames: POSE_ROI_DEFAULT_MAX_LOST_FRAMES,
            frame_w: 0,
            frame_h: 0,
        }
    }

    pub fn reset(&mut self) {
        self.has_track = false;
        self.lost_frames = 0;
        self.frame_w = 0;
        self.frame_h = 0;
        self.roi = PoseRoiRect::default();
    }

    /// Returns the active ROI for the current frame. On Frame 1, resolution change, or lost
    /// track, returns full-frame 3:4 letterbox ROI (or optional motion-diff ROI if provided).
    pub fn current_roi(
        &mut self,
        frame_w: usize,
        frame_h: usize,
        motion_fallback_roi: Option<PoseRoiRect>,
    ) -> PoseRoiRect {
        let fw = frame_w.max(1) as u32;
        let fh = frame_h.max(1) as u32;
        if self.frame_w != fw || self.frame_h != fh {
            self.frame_w = fw;
            self.frame_h = fh;
            self.has_track = false;
            self.lost_frames = 0;
        }
        if !self.has_track {
            let roi = motion_fallback_roi
                .unwrap_or_else(|| compute_full_frame_letterbox_roi(frame_w, frame_h));
            self.roi = roi;
        }
        self.roi
    }

    /// Updates the tracker using the decoded Halpe26 keypoints (`[26 * 3]` flat `[x, y, conf]`)
    /// in original frame pixel coordinates and returns the next frame's smoothed 3:4 ROI.
    pub fn update_from_keypoints(
        &mut self,
        keypoints_xyc: &[f32],
        frame_w: usize,
        frame_h: usize,
    ) -> PoseRoiRect {
        let fw = frame_w.max(1);
        let fh = frame_h.max(1);
        let fw_u32 = fw as u32;
        let fh_u32 = fh as u32;
        if self.frame_w != fw_u32 || self.frame_h != fh_u32 {
            self.frame_w = fw_u32;
            self.frame_h = fh_u32;
            self.has_track = false;
            self.lost_frames = 0;
        }

        let thresh = if self.conf_thresh.is_finite() {
            self.conf_thresh.clamp(0.05, 0.95)
        } else {
            POSE_ROI_VISIBLE_CONF_THRESH
        };
        let max_lost = self.max_lost_frames.clamp(1, 30);

        let num_kpts = (keypoints_xyc.len() / 3).min(HALPE26_NUM_KEYPOINTS);
        let fw_f = fw as f32;
        let fh_f = fh as f32;

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut visible = 0usize;

        for k in 0..num_kpts {
            let base = k * 3;
            let x = keypoints_xyc[base];
            let y = keypoints_xyc[base + 1];
            let c = keypoints_xyc[base + 2];
            if c.is_finite() && c >= thresh && x.is_finite() && y.is_finite() {
                let cx = x.clamp(0.0, fw_f);
                let cy = y.clamp(0.0, fh_f);
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }
                visible += 1;
            }
        }

        if visible < POSE_ROI_MIN_VISIBLE_KPTS || !min_x.is_finite() || !max_x.is_finite() {
            self.lost_frames = self.lost_frames.saturating_add(1);
            if !self.has_track || self.lost_frames >= max_lost {
                self.has_track = false;
                self.roi = compute_full_frame_letterbox_roi(fw, fh);
            }
            return self.roi;
        }

        let target = fit_padded_3x4_roi(
            min_x,
            min_y,
            max_x,
            max_y,
            fw,
            fh,
            POSE_ROI_BBOX_PAD_SCALE,
        );
        self.lost_frames = 0;

        if !self.has_track {
            self.roi = target;
            self.has_track = true;
            return self.roi;
        }

        let alpha = if self.smooth_alpha.is_finite() {
            self.smooth_alpha.clamp(0.05, 1.0)
        } else {
            POSE_ROI_DEFAULT_SMOOTH_ALPHA
        };
        let prev_cx = self.roi.x + 0.5 * self.roi.w;
        let prev_cy = self.roi.y + 0.5 * self.roi.h;
        let tgt_cx = target.x + 0.5 * target.w;
        let tgt_cy = target.y + 0.5 * target.h;

        let sm_cx = prev_cx + alpha * (tgt_cx - prev_cx);
        let sm_cy = prev_cy + alpha * (tgt_cy - prev_cy);
        let sm_w = self.roi.w + alpha * (target.w - self.roi.w);

        let full = compute_full_frame_letterbox_roi(fw, fh);
        let final_w = sm_w.clamp(1.0, full.w);
        let final_h = (final_w / POSE_ROI_ASPECT_RATIO).clamp(1.0, full.h);
        let final_x = if final_w <= fw_f {
            (sm_cx - 0.5 * final_w).clamp(0.0, fw_f - final_w)
        } else {
            0.5 * (fw_f - final_w)
        };
        let final_y = if final_h <= fh_f {
            (sm_cy - 0.5 * final_h).clamp(0.0, fh_f - final_h)
        } else {
            0.5 * (fh_f - final_h)
        };

        self.roi = PoseRoiRect {
            x: flush_denormal(final_x),
            y: flush_denormal(final_y),
            w: flush_denormal(final_w),
            h: flush_denormal(final_h),
        };
        self.roi
    }

    pub fn from_le_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() < POSE_ROI_STATE_BYTES {
            return None;
        }
        let read_u32 = |off: usize| -> u32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[off..off + 4]);
            u32::from_le_bytes(b)
        };
        let read_f32 = |off: usize| -> f32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[off..off + 4]);
            let v = f32::from_le_bytes(b);
            if v.is_finite() { flush_denormal(v) } else { 0.0 }
        };

        if read_u32(0) != POSE_ROI_STATE_MAGIC {
            return Some(Self::new());
        }
        let flags = read_u32(4);
        let lost_frames = read_u32(8);
        let max_lost_frames = read_u32(12).clamp(1, 30);
        let frame_w = read_u32(16);
        let frame_h = read_u32(20);
        let x = read_f32(24);
        let y = read_f32(28);
        let w = read_f32(32).max(1.0);
        let h = read_f32(36).max(1.0);
        let smooth_alpha = {
            let a = read_f32(40);
            if a > 0.0 { a.clamp(0.05, 1.0) } else { POSE_ROI_DEFAULT_SMOOTH_ALPHA }
        };
        let conf_thresh = {
            let c = read_f32(44);
            if c > 0.0 { c.clamp(0.05, 0.95) } else { POSE_ROI_VISIBLE_CONF_THRESH }
        };

        Some(Self {
            roi: PoseRoiRect { x, y, w, h },
            has_track: (flags & 1) != 0,
            lost_frames,
            smooth_alpha,
            conf_thresh,
            max_lost_frames,
            frame_w,
            frame_h,
        })
    }

    pub fn to_le_bytes(&self, buf: &mut [u8]) -> bool {
        if buf.len() < POSE_ROI_STATE_BYTES {
            return false;
        }
        let write_u32 = |b: &mut [u8], off: usize, v: u32| {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_f32 = |b: &mut [u8], off: usize, v: f32| {
            let sv = if v.is_finite() { flush_denormal(v) } else { 0.0 };
            b[off..off + 4].copy_from_slice(&sv.to_le_bytes());
        };
        let flags = if self.has_track { 1u32 } else { 0u32 };
        write_u32(buf, 0, POSE_ROI_STATE_MAGIC);
        write_u32(buf, 4, flags);
        write_u32(buf, 8, self.lost_frames);
        write_u32(buf, 12, self.max_lost_frames.clamp(1, 30));
        write_u32(buf, 16, self.frame_w);
        write_u32(buf, 20, self.frame_h);
        write_f32(buf, 24, self.roi.x);
        write_f32(buf, 28, self.roi.y);
        write_f32(buf, 32, self.roi.w);
        write_f32(buf, 36, self.roi.h);
        write_f32(buf, 40, self.smooth_alpha);
        write_f32(buf, 44, self.conf_thresh);
        buf[48..POSE_ROI_STATE_BYTES].fill(0);
        true
    }
}

#[inline]
fn imagenet_norm_params(bgr_order: bool) -> ([f32; 3], [f32; 3]) {
    if bgr_order {
        (
            [IMAGENET_MEAN_RGB[2], IMAGENET_MEAN_RGB[1], IMAGENET_MEAN_RGB[0]],
            [
                1.0 / IMAGENET_STD_RGB[2],
                1.0 / IMAGENET_STD_RGB[1],
                1.0 / IMAGENET_STD_RGB[0],
            ],
        )
    } else {
        (
            IMAGENET_MEAN_RGB,
            [
                1.0 / IMAGENET_STD_RGB[0],
                1.0 / IMAGENET_STD_RGB[1],
                1.0 / IMAGENET_STD_RGB[2],
            ],
        )
    }
}

/// Zero-GC bilinear crop + ImageNet normalize from packed ARGB8888 (`0xAARRGGBB`) frame
/// into caller-owned NCHW Float32 buffer `[1, 3, 256, 192]` (`147_456` floats).
/// Out-of-bounds letterbox pixels are zero-padded before ImageNet normalization (matching
/// MMPose/RTMPose `TopdownAffine` black-border convention).
pub fn crop_normalize_argb_to_nchw_f32(
    argb: &[u32],
    frame_w: usize,
    frame_h: usize,
    roi: PoseRoiRect,
    bgr_order: bool,
    out_nchw: &mut [f32],
) -> bool {
    if frame_w == 0
        || frame_h == 0
        || !roi.x.is_finite()
        || !roi.y.is_finite()
        || !roi.w.is_finite()
        || !roi.h.is_finite()
        || roi.w <= 0.0
        || roi.h <= 0.0
    {
        return false;
    }
    let Some(frame_pixels) = frame_w.checked_mul(frame_h) else {
        return false;
    };
    if argb.len() < frame_pixels || out_nchw.len() < POSE_ROI_TENSOR_FLOATS {
        return false;
    }

    let (mean, inv_std) = imagenet_norm_params(bgr_order);
    let pad0 = flush_denormal(-mean[0] * inv_std[0]);
    let pad1 = flush_denormal(-mean[1] * inv_std[1]);
    let pad2 = flush_denormal(-mean[2] * inv_std[2]);

    let scale_x = roi.w / (POSE_ROI_INPUT_W as f32);
    let scale_y = roi.h / (POSE_ROI_INPUT_H as f32);
    let max_x = (frame_w - 1) as f32;
    let max_y = (frame_h - 1) as f32;
    let plane = POSE_ROI_PLANE_FLOATS;

    for oy in 0..POSE_ROI_INPUT_H {
        let sy = roi.y + ((oy as f32) + 0.5) * scale_y - 0.5;
        let dst_row = oy * POSE_ROI_INPUT_W;
        let y_oob = sy < 0.0 || sy > max_y;
        if y_oob {
            for ox in 0..POSE_ROI_INPUT_W {
                let idx = dst_row + ox;
                out_nchw[idx] = pad0;
                out_nchw[plane + idx] = pad1;
                out_nchw[2 * plane + idx] = pad2;
            }
            continue;
        }
        let iy0 = (sy as usize).min(frame_h - 1);
        let iy1 = (iy0 + 1).min(frame_h - 1);
        let wy = sy - (iy0 as f32);
        let row0 = iy0 * frame_w;
        let row1 = iy1 * frame_w;

        for ox in 0..POSE_ROI_INPUT_W {
            let sx = roi.x + ((ox as f32) + 0.5) * scale_x - 0.5;
            let idx = dst_row + ox;
            if sx < 0.0 || sx > max_x {
                out_nchw[idx] = pad0;
                out_nchw[plane + idx] = pad1;
                out_nchw[2 * plane + idx] = pad2;
                continue;
            }
            let ix0 = (sx as usize).min(frame_w - 1);
            let ix1 = (ix0 + 1).min(frame_w - 1);
            let wx = sx - (ix0 as f32);
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            let p00 = argb[row0 + ix0];
            let p10 = argb[row0 + ix1];
            let p01 = argb[row1 + ix0];
            let p11 = argb[row1 + ix1];

            let r = (((p00 >> 16) & 0xFF) as f32) * w00
                + (((p10 >> 16) & 0xFF) as f32) * w10
                + (((p01 >> 16) & 0xFF) as f32) * w01
                + (((p11 >> 16) & 0xFF) as f32) * w11;
            let g = (((p00 >> 8) & 0xFF) as f32) * w00
                + (((p10 >> 8) & 0xFF) as f32) * w10
                + (((p01 >> 8) & 0xFF) as f32) * w01
                + (((p11 >> 8) & 0xFF) as f32) * w11;
            let b = ((p00 & 0xFF) as f32) * w00
                + ((p10 & 0xFF) as f32) * w10
                + ((p01 & 0xFF) as f32) * w01
                + ((p11 & 0xFF) as f32) * w11;

            let (c0, c1, c2) = if bgr_order { (b, g, r) } else { (r, g, b) };
            out_nchw[idx] = flush_denormal((c0 - mean[0]) * inv_std[0]);
            out_nchw[plane + idx] = flush_denormal((c1 - mean[1]) * inv_std[1]);
            out_nchw[2 * plane + idx] = flush_denormal((c2 - mean[2]) * inv_std[2]);
        }
    }
    true
}

/// Zero-GC bilinear crop + ImageNet normalize from HWC uint8 RGB frame (`[H, W, 3]`)
/// into caller-owned NCHW Float32 buffer `[1, 3, 256, 192]` (`147_456` floats).
pub fn crop_normalize_rgb_u8_to_nchw_f32(
    rgb_hwc: &[u8],
    frame_w: usize,
    frame_h: usize,
    roi: PoseRoiRect,
    bgr_order: bool,
    out_nchw: &mut [f32],
) -> bool {
    if frame_w == 0
        || frame_h == 0
        || !roi.x.is_finite()
        || !roi.y.is_finite()
        || !roi.w.is_finite()
        || !roi.h.is_finite()
        || roi.w <= 0.0
        || roi.h <= 0.0
    {
        return false;
    }
    let Some(frame_bytes) = frame_w.checked_mul(frame_h).and_then(|p| p.checked_mul(3)) else {
        return false;
    };
    if rgb_hwc.len() < frame_bytes || out_nchw.len() < POSE_ROI_TENSOR_FLOATS {
        return false;
    }

    let (mean, inv_std) = imagenet_norm_params(bgr_order);
    let pad0 = flush_denormal(-mean[0] * inv_std[0]);
    let pad1 = flush_denormal(-mean[1] * inv_std[1]);
    let pad2 = flush_denormal(-mean[2] * inv_std[2]);

    let scale_x = roi.w / (POSE_ROI_INPUT_W as f32);
    let scale_y = roi.h / (POSE_ROI_INPUT_H as f32);
    let max_x = (frame_w - 1) as f32;
    let max_y = (frame_h - 1) as f32;
    let plane = POSE_ROI_PLANE_FLOATS;
    let row_stride = frame_w * 3;

    for oy in 0..POSE_ROI_INPUT_H {
        let sy = roi.y + ((oy as f32) + 0.5) * scale_y - 0.5;
        let dst_row = oy * POSE_ROI_INPUT_W;
        if sy < 0.0 || sy > max_y {
            for ox in 0..POSE_ROI_INPUT_W {
                let idx = dst_row + ox;
                out_nchw[idx] = pad0;
                out_nchw[plane + idx] = pad1;
                out_nchw[2 * plane + idx] = pad2;
            }
            continue;
        }
        let iy0 = (sy as usize).min(frame_h - 1);
        let iy1 = (iy0 + 1).min(frame_h - 1);
        let wy = sy - (iy0 as f32);
        let row0 = iy0 * row_stride;
        let row1 = iy1 * row_stride;

        for ox in 0..POSE_ROI_INPUT_W {
            let sx = roi.x + ((ox as f32) + 0.5) * scale_x - 0.5;
            let idx = dst_row + ox;
            if sx < 0.0 || sx > max_x {
                out_nchw[idx] = pad0;
                out_nchw[plane + idx] = pad1;
                out_nchw[2 * plane + idx] = pad2;
                continue;
            }
            let ix0 = (sx as usize).min(frame_w - 1);
            let ix1 = (ix0 + 1).min(frame_w - 1);
            let wx = sx - (ix0 as f32);
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            let p00 = row0 + ix0 * 3;
            let p10 = row0 + ix1 * 3;
            let p01 = row1 + ix0 * 3;
            let p11 = row1 + ix1 * 3;

            let r = (rgb_hwc[p00] as f32) * w00
                + (rgb_hwc[p10] as f32) * w10
                + (rgb_hwc[p01] as f32) * w01
                + (rgb_hwc[p11] as f32) * w11;
            let g = (rgb_hwc[p00 + 1] as f32) * w00
                + (rgb_hwc[p10 + 1] as f32) * w10
                + (rgb_hwc[p01 + 1] as f32) * w01
                + (rgb_hwc[p11 + 1] as f32) * w11;
            let b = (rgb_hwc[p00 + 2] as f32) * w00
                + (rgb_hwc[p10 + 2] as f32) * w10
                + (rgb_hwc[p01 + 2] as f32) * w01
                + (rgb_hwc[p11 + 2] as f32) * w11;

            let (c0, c1, c2) = if bgr_order { (b, g, r) } else { (r, g, b) };
            out_nchw[idx] = flush_denormal((c0 - mean[0]) * inv_std[0]);
            out_nchw[plane + idx] = flush_denormal((c1 - mean[1]) * inv_std[1]);
            out_nchw[2 * plane + idx] = flush_denormal((c2 - mean[2]) * inv_std[2]);
        }
    }
    true
}

/// Decodes Halpe26 1D SimCC logits via `vision::decode_simcc_1d` and unprojects all 26
/// keypoints back into original frame pixel coordinates `[x_px, y_px, conf]` (`78` floats,
/// `312` B/frame) inside caller-owned `out_xyc`.
#[allow(clippy::too_many_arguments)]
pub fn decode_simcc_halpe26_unproject(
    simcc_x: &[f32],
    simcc_y: &[f32],
    num_bins_x: usize,
    num_bins_y: usize,
    split_ratio: f32,
    window_radius: i32,
    temperature: f32,
    roi: PoseRoiRect,
    out_xyc: &mut [f32],
) -> bool {
    if !roi.x.is_finite()
        || !roi.y.is_finite()
        || !roi.w.is_finite()
        || !roi.h.is_finite()
        || roi.w <= 0.0
        || roi.h <= 0.0
        || out_xyc.len() < POSE_ROI_KEYPOINTS_FLOATS
    {
        return false;
    }

    if !decode_simcc_1d(
        simcc_x,
        simcc_y,
        HALPE26_NUM_KEYPOINTS,
        num_bins_x,
        num_bins_y,
        split_ratio,
        window_radius,
        temperature,
        out_xyc,
    ) {
        return false;
    }

    let scale_x = roi.w / (POSE_ROI_INPUT_W as f32);
    let scale_y = roi.h / (POSE_ROI_INPUT_H as f32);

    for k in 0..HALPE26_NUM_KEYPOINTS {
        let o = k * 3;
        let conf = out_xyc[o + 2];
        if !conf.is_finite() || conf <= 0.0 {
            out_xyc[o] = 0.0;
            out_xyc[o + 1] = 0.0;
            out_xyc[o + 2] = 0.0;
            continue;
        }
        let crop_x = out_xyc[o];
        let crop_y = out_xyc[o + 1];
        let frame_x = roi.x + (crop_x + 0.5) * scale_x - 0.5;
        let frame_y = roi.y + (crop_y + 0.5) * scale_y - 0.5;
        out_xyc[o] = if frame_x.is_finite() { flush_denormal(frame_x) } else { 0.0 };
        out_xyc[o + 1] = if frame_y.is_finite() { flush_denormal(frame_y) } else { 0.0 };
        out_xyc[o + 2] = flush_denormal(conf.clamp(0.0, 1.0));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_halpe26_person_xyc(cx: f32, top_y: f32, height: f32, conf: f32) -> [f32; POSE_ROI_KEYPOINTS_FLOATS] {
        let mut xyc = [0.0f32; POSE_ROI_KEYPOINTS_FLOATS];
        let half_w = height * 0.22;
        let coords: [(f32, f32); HALPE26_NUM_KEYPOINTS] = [
            (cx, top_y + height * 0.06),                 // 0 Nose
            (cx - 8.0, top_y + height * 0.05),           // 1 LEye
            (cx + 8.0, top_y + height * 0.05),           // 2 REye
            (cx - 14.0, top_y + height * 0.06),          // 3 LEar
            (cx + 14.0, top_y + height * 0.06),          // 4 REar
            (cx - half_w, top_y + height * 0.18),        // 5 LShoulder
            (cx + half_w, top_y + height * 0.18),        // 6 RShoulder
            (cx - half_w * 1.15, top_y + height * 0.34), // 7 LElbow
            (cx + half_w * 1.15, top_y + height * 0.34), // 8 RElbow
            (cx - half_w * 1.25, top_y + height * 0.48), // 9 LWrist
            (cx + half_w * 1.25, top_y + height * 0.48), // 10 RWrist
            (cx - half_w * 0.65, top_y + height * 0.50), // 11 LHip
            (cx + half_w * 0.65, top_y + height * 0.50), // 12 RHip
            (cx - half_w * 0.65, top_y + height * 0.74), // 13 LKnee
            (cx + half_w * 0.65, top_y + height * 0.74), // 14 RKnee
            (cx - half_w * 0.65, top_y + height * 0.94), // 15 LAnkle
            (cx + half_w * 0.65, top_y + height * 0.94), // 16 RAnkle
            (cx, top_y),                                 // 17 Head
            (cx, top_y + height * 0.17),                 // 18 Neck
            (cx, top_y + height * 0.50),                 // 19 HipCenter
            (cx - half_w * 0.55, top_y + height * 0.99), // 20 LBigToe
            (cx + half_w * 0.55, top_y + height * 0.99), // 21 RBigToe
            (cx - half_w * 0.75, top_y + height * 0.98), // 22 LSmallToe
            (cx + half_w * 0.75, top_y + height * 0.98), // 23 RSmallToe
            (cx - half_w * 0.65, top_y + height),        // 24 LHeel
            (cx + half_w * 0.65, top_y + height),        // 25 RHeel
        ];
        for (k, &(x, y)) in coords.iter().enumerate() {
            xyc[k * 3] = x;
            xyc[k * 3 + 1] = y;
            xyc[k * 3 + 2] = conf;
        }
        xyc
    }

    #[test]
    fn test_frame1_bootstrap_3x4_letterbox_landscape_and_portrait() {
        let mut st = PoseRoiTrackerState::new();
        // Landscape 1280x720 -> full-frame 3:4 letterbox has w=1280, h=1280/0.75
        let roi_land = st.current_roi(1280, 720, None);
        assert!((roi_land.w - 1280.0).abs() < 1e-3);
        assert!(((roi_land.w / roi_land.h) - POSE_ROI_ASPECT_RATIO).abs() < 1e-5);
        assert!(roi_land.y < 0.0, "landscape letterbox must center vertically with top margin");

        // Portrait 720x1280 -> full-frame 3:4 letterbox has h=1280, w=1280*0.75=960
        let roi_port = st.current_roi(720, 1280, None);
        assert!((roi_port.h - 1280.0).abs() < 1e-3);
        assert!((roi_port.w - 960.0).abs() < 1e-3);
        assert!((roi_port.x + 120.0).abs() < 1e-3);
    }

    #[test]
    fn test_frame2_roi_lock_125x_padding_smoothing_and_lost_track_recovery() {
        let mut st = PoseRoiTrackerState::new();
        let _ = st.current_roi(1080, 1920, None);
        assert!(!st.has_track);

        // Frame 1 keypoints -> locks tightly around person (height=600 -> 1.25x = 750, w = 562.5)
        let kpts1 = make_halpe26_person_xyc(540.0, 600.0, 600.0, 0.90);
        let roi1 = st.update_from_keypoints(&kpts1, 1080, 1920);
        assert!(st.has_track);
        assert!((roi1.h - 750.0).abs() < 1.0, "expected 1.25x padded h=750, got {}", roi1.h);
        assert!(((roi1.w / roi1.h) - POSE_ROI_ASPECT_RATIO).abs() < 1e-4);
        assert!(roi1.x >= 0.0 && roi1.x + roi1.w <= 1080.0 + 1e-3);
        assert!(roi1.y >= 0.0 && roi1.y + roi1.h <= 1920.0 + 1e-3);

        // Frame 2 shifted right by 100px -> smoothed (does not jump instantaneously by 100px)
        let kpts2 = make_halpe26_person_xyc(640.0, 600.0, 600.0, 0.90);
        let roi2 = st.update_from_keypoints(&kpts2, 1080, 1920);
        let dx = (roi2.x + 0.5 * roi2.w) - (roi1.x + 0.5 * roi1.w);
        assert!(dx > 20.0 && dx < 60.0, "expected smoothed shift ~35px, got {}", dx);

        // State ByteBuffer roundtrip preserves track exactly
        let mut st_buf = [0u8; POSE_ROI_STATE_BYTES];
        assert!(st.to_le_bytes(&mut st_buf));
        let Some(mut st_rt) = PoseRoiTrackerState::from_le_bytes(&st_buf) else {
            panic!("PoseRoiTrackerState decode failed");
        };
        assert_eq!(st_rt.has_track, st.has_track);
        assert!((st_rt.roi.x - st.roi.x).abs() < 1e-5);

        // Lost track: 1-2 low-conf frames hold ROI; 3rd frame resets to full-frame 3:4 letterbox
        let low_conf = make_halpe26_person_xyc(640.0, 600.0, 600.0, 0.10);
        let hold1 = st_rt.update_from_keypoints(&low_conf, 1080, 1920);
        assert!(st_rt.has_track && (hold1.x - roi2.x).abs() < 1e-4);
        let _hold2 = st_rt.update_from_keypoints(&low_conf, 1080, 1920);
        assert!(st_rt.has_track);
        let reset3 = st_rt.update_from_keypoints(&low_conf, 1080, 1920);
        assert!(!st_rt.has_track);
        let full = compute_full_frame_letterbox_roi(1080, 1920);
        assert!((reset3.w - full.w).abs() < 1e-3 && (reset3.h - full.h).abs() < 1e-3);
    }

    #[test]
    fn test_motion_diff_roi_fallback_helper() {
        let w = 320usize;
        let h = 240usize;
        let prev = vec![100u8; w * h];
        let mut curr = vec![100u8; w * h];
        assert!(estimate_motion_diff_roi_from_luma(&curr, &prev, w, h, 20, 8).is_none());

        for r in 80..180 {
            for c in 120..180 {
                curr[r * w + c] = 180;
            }
        }
        let Some(roi) = estimate_motion_diff_roi_from_luma(&curr, &prev, w, h, 20, 8) else {
            panic!("expected motion ROI");
        };
        assert!(((roi.w / roi.h) - POSE_ROI_ASPECT_RATIO).abs() < 1e-4);
        assert!(roi.x <= 120.0 && roi.x + roi.w >= 180.0);
        assert!(roi.y <= 80.0 && roi.y + roi.h >= 180.0);
    }

    #[test]
    fn test_crop_normalize_rgb_vs_bgr_and_argb_parity() {
        let w = 192usize;
        let h = 256usize;
        let r_val = 200u8;
        let g_val = 100u8;
        let b_val = 50u8;
        let pixel_argb: u32 = 0xFF00_0000
            | ((r_val as u32) << 16)
            | ((g_val as u32) << 8)
            | (b_val as u32);
        let argb = vec![pixel_argb; w * h];
        let mut rgb_hwc = vec![0u8; w * h * 3];
        for i in 0..(w * h) {
            rgb_hwc[i * 3] = r_val;
            rgb_hwc[i * 3 + 1] = g_val;
            rgb_hwc[i * 3 + 2] = b_val;
        }
        let roi = PoseRoiRect {
            x: 0.0,
            y: 0.0,
            w: w as f32,
            h: h as f32,
        };

        let mut out_argb_rgb = vec![0.0f32; POSE_ROI_TENSOR_FLOATS];
        let mut out_hwc_rgb = vec![0.0f32; POSE_ROI_TENSOR_FLOATS];
        let mut out_argb_bgr = vec![0.0f32; POSE_ROI_TENSOR_FLOATS];
        let mut out_hwc_bgr = vec![0.0f32; POSE_ROI_TENSOR_FLOATS];

        assert!(crop_normalize_argb_to_nchw_f32(&argb, w, h, roi, false, &mut out_argb_rgb));
        assert!(crop_normalize_rgb_u8_to_nchw_f32(&rgb_hwc, w, h, roi, false, &mut out_hwc_rgb));
        assert!(crop_normalize_argb_to_nchw_f32(&argb, w, h, roi, true, &mut out_argb_bgr));
        assert!(crop_normalize_rgb_u8_to_nchw_f32(&rgb_hwc, w, h, roi, true, &mut out_hwc_bgr));

        let exp_r = (r_val as f32 - IMAGENET_MEAN_RGB[0]) / IMAGENET_STD_RGB[0];
        let exp_g = (g_val as f32 - IMAGENET_MEAN_RGB[1]) / IMAGENET_STD_RGB[1];
        let exp_b = (b_val as f32 - IMAGENET_MEAN_RGB[2]) / IMAGENET_STD_RGB[2];

        let p = POSE_ROI_PLANE_FLOATS;
        assert!((out_argb_rgb[0] - exp_r).abs() < 1e-5);
        assert!((out_argb_rgb[p] - exp_g).abs() < 1e-5);
        assert!((out_argb_rgb[2 * p] - exp_b).abs() < 1e-5);

        assert!((out_argb_bgr[0] - exp_b).abs() < 1e-5);
        assert!((out_argb_bgr[p] - exp_g).abs() < 1e-5);
        assert!((out_argb_bgr[2 * p] - exp_r).abs() < 1e-5);

        for i in 0..POSE_ROI_TENSOR_FLOATS {
            assert!((out_argb_rgb[i] - out_hwc_rgb[i]).abs() < 1e-6);
            assert!((out_argb_bgr[i] - out_hwc_bgr[i]).abs() < 1e-6);
        }

        // Invalid NaN ROI rejected safely
        let bad_roi = PoseRoiRect { x: f32::NAN, y: 0.0, w: 192.0, h: 256.0 };
        assert!(!crop_normalize_argb_to_nchw_f32(&argb, w, h, bad_roi, false, &mut out_argb_rgb));
    }

    #[test]
    fn test_simcc_halpe26_unproject_roundtrip() {
        let bins_x = POSE_ROI_INPUT_W * 2; // 384
        let bins_y = POSE_ROI_INPUT_H * 2; // 512
        let split_ratio = 2.0f32;
        let roi = PoseRoiRect {
            x: 120.0,
            y: 80.0,
            w: 384.0, // 2.0x scale
            h: 512.0, // 2.0x scale
        };
        let mut simcc_x = vec![-10.0f32; HALPE26_NUM_KEYPOINTS * bins_x];
        let mut simcc_y = vec![-10.0f32; HALPE26_NUM_KEYPOINTS * bins_y];

        for k in 0..HALPE26_NUM_KEYPOINTS {
            let cx = 20 + k * 6; // crop px in [20, 170]
            let cy = 16 + k * 9; // crop px in [16, 241]
            let bx = cx * 2;
            let by = cy * 2;
            simcc_x[k * bins_x + bx] = 6.0;
            simcc_y[k * bins_y + by] = 6.0;
        }

        let mut out_xyc = [0.0f32; POSE_ROI_KEYPOINTS_FLOATS];
        assert!(decode_simcc_halpe26_unproject(
            &simcc_x,
            &simcc_y,
            bins_x,
            bins_y,
            split_ratio,
            3,
            1.0,
            roi,
            &mut out_xyc,
        ));

        for k in 0..HALPE26_NUM_KEYPOINTS {
            let exp_crop_x = (20 + k * 6) as f32;
            let exp_crop_y = (16 + k * 9) as f32;
            let exp_frame_x = roi.x + (exp_crop_x + 0.5) * 2.0 - 0.5;
            let exp_frame_y = roi.y + (exp_crop_y + 0.5) * 2.0 - 0.5;
            assert!(
                (out_xyc[k * 3] - exp_frame_x).abs() < 1e-3,
                "k={} x mismatch: got={} exp={}",
                k,
                out_xyc[k * 3],
                exp_frame_x
            );
            assert!(
                (out_xyc[k * 3 + 1] - exp_frame_y).abs() < 1e-3,
                "k={} y mismatch: got={} exp={}",
                k,
                out_xyc[k * 3 + 1],
                exp_frame_y
            );
            assert!(out_xyc[k * 3 + 2] > 0.99);
        }
    }
}

package com.jumpropeai.ai.signal

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.tan

/**
 * [SIG-12] Zero-GC Rigid-Bone + Pinhole-Perspective Online Physical Scale Calibrator.
 *
 * - Compensates camera pitch from Android `TYPE_GRAVITY` `(gx, gy, gz)` with both legacy
 *   `1 / cos(theta)` factor and full pinhole-perspective scale transfer to the grounded heel plane.
 * - Combines rigid anthropometric bone lengths (torso 0.288H, femur 0.245H, tibia 0.246H)
 *   weighted by joint visibility/confidence to avoid head-to-ankle posture drift.
 * - Maintains a Zero-GC 31-sample grounded-only running median circular buffer updated only on
 *   low-velocity grounded stance frames, rejecting airborne distortion while adapting smoothly
 *   when the athlete moves closer or farther from the camera.
 * - Preserves 100% backward compatibility with legacy `observeStandingFrame` and `pixelsToMm`.
 */
class PhysicalScaleCalibrator {

    companion object {
        const val CALIBRATION_WINDOW_NS = 999_000_000L
        const val MIN_CALIBRATION_SAMPLES = 5
        const val DEFAULT_ATHLETE_HEIGHT_MM = 1700f
        const val HEAD_TO_ANKLE_HEIGHT_RATIO = 0.87f
        const val FRAMING_MIN_RATIO = 0.35f
        const val MAX_PITCH_RAD = (45.0 * PI / 180.0)
        const val MIN_HEAD_TO_ANKLE_PX = 24f
        const val FRAMING_WARNING_TEXT = "Move closer (2\u20133m) for best rope tracking"

        // [SIG-12] Drillis & Contini anthropometric segment-to-stature ratios
        const val TORSO_HEIGHT_RATIO = 0.288f
        const val FEMUR_HEIGHT_RATIO = 0.245f
        const val TIBIA_HEIGHT_RATIO = 0.246f

        // [SIG-12] Grounded-only running median & pinhole perspective constants
        const val MEDIAN_WINDOW_SIZE = 31
        const val DEFAULT_VERTICAL_FOV_RAD = (60.0 * PI / 180.0).toFloat()
        const val MIN_JOINT_VISIBILITY = 0.35f
        const val MIN_BONE_PX = 8f
        const val MAX_GROUNDED_VEL_HEIGHT_RATIO_PER_SEC = 0.10f
        private const val MIN_PERSPECTIVE_COS_FLOOR = 0.25f
        private const val MIN_MM_PER_PIXEL = 0.2f
        private const val MAX_MM_PER_PIXEL = 40.0f
        private const val MAX_VELOCITY_GAP_SEC = 0.5
        private const val MIN_VELOCITY_DT_SEC = 1e-4
    }

    var pitchRad: Float = 0f
        private set
    var pitchCompensationFactor: Float = 1.0f
        private set
    var mmPerPixel: Float = 3.5f
        private set
    var isLocked: Boolean = false
        private set
    var framingWarning: String? = null
        private set

    // [SIG-12] Online calibrator diagnostics (Zero-GC primitives)
    var heelPlaneMmPerPixel: Float = 3.5f
        private set
    var onlineSampleCount: Int = 0
        private set
    var rejectedAirborneFrames: Int = 0
        private set
    var lastAnkleVelocityPxPerSec: Float = 0f
        private set
    var lastPerspectiveCorrectionFactor: Float = 1.0f
        private set

    // Legacy 1-second standing calibration accumulator
    private var windowStartNs: Long = Long.MIN_VALUE
    private var sumHeadToAnklePx: Double = 0.0
    private var minHeadToAnklePx: Float = Float.POSITIVE_INFINITY
    private var maxHeadToAnklePx: Float = 0f
    private var sampleCount: Int = 0

    // [SIG-12] Zero-GC fixed circular buffer for grounded-only running median
    private val scaleRing = FloatArray(MEDIAN_WINDOW_SIZE)
    private val medianScratch = FloatArray(MEDIAN_WINDOW_SIZE)
    private var ringHead: Int = 0
    private var prevAnkleY: Float = Float.NaN
    private var prevAnkleNs: Long = Long.MIN_VALUE

    @Synchronized
    fun reset() {
        pitchRad = 0f
        pitchCompensationFactor = 1.0f
        mmPerPixel = 3.5f
        heelPlaneMmPerPixel = 3.5f
        isLocked = false
        framingWarning = null
        onlineSampleCount = 0
        rejectedAirborneFrames = 0
        lastAnkleVelocityPxPerSec = 0f
        lastPerspectiveCorrectionFactor = 1.0f

        windowStartNs = Long.MIN_VALUE
        sumHeadToAnklePx = 0.0
        minHeadToAnklePx = Float.POSITIVE_INFINITY
        maxHeadToAnklePx = 0f
        sampleCount = 0

        ringHead = 0
        prevAnkleY = Float.NaN
        prevAnkleNs = Long.MIN_VALUE
        for (i in 0 until MEDIAN_WINDOW_SIZE) {
            scaleRing[i] = 0f
            medianScratch[i] = 0f
        }
    }

    /**
     * Updates camera pitch from Android `Sensor.TYPE_GRAVITY` (m/s^2).
     * Assumes `gz` is perpendicular to the screen plane; upright phone has `gz ~= 0`.
     */
    @Synchronized
    fun updateGravity(gx: Float, gy: Float, gz: Float) {
        if (!gx.isFinite() || !gy.isFinite() || !gz.isFinite()) return
        val inPlane = hypot(gx.toDouble(), gy.toDouble())
        val rawPitch = if (inPlane < 1e-4 && abs(gz) < 1e-4f) {
            0.0
        } else {
            atan2(abs(gz.toDouble()), inPlane)
        }
        val clamped = min(rawPitch, MAX_PITCH_RAD)
        pitchRad = clamped.toFloat()
        pitchCompensationFactor = (1.0 / max(cos(clamped), 0.70710678)).toFloat()
    }

    /**
     * Computes the exact pinhole-perspective scale transfer factor from a vertical bone segment
     * spanning image rows `[yA, yB]` to the grounded heel plane at row `heelPlaneY`.
     *
     * For a camera pitched upward by `theta = pitchRad` with vertical focal length `fy`:
     *   `mmPerPixel(heel) = (L_phys / bonePx) * ((cos(theta) + vA * sin(theta)) * (cos(theta) + vB * sin(theta))) / (cos(theta) + vHeel * sin(theta))^2`
     * where `v = (y - imageHeightPx * 0.5) / fy`.
     *
     * At `theta = 0` (upright camera), this factor is identically `1.0f`.
     */
    fun computePinholeScaleTransfer(
        yA: Float,
        yB: Float,
        heelPlaneY: Float,
        imageHeightPx: Int,
        verticalFovRad: Float = DEFAULT_VERTICAL_FOV_RAD
    ): Float {
        if (!yA.isFinite() || !yB.isFinite() || !heelPlaneY.isFinite() ||
            !verticalFovRad.isFinite() || imageHeightPx <= 0
        ) {
            return 1.0f
        }
        val theta = pitchRad.toDouble()
        if (theta < 1e-5) return 1.0f

        val clampedFov = verticalFovRad.toDouble().coerceIn(0.35, 2.2)
        val halfHeight = imageHeightPx.toDouble() * 0.5
        val fy = halfHeight / max(tan(clampedFov * 0.5), 1e-3)
        if (!fy.isFinite() || fy <= 1.0) return 1.0f

        val cosT = cos(theta)
        val sinT = sin(theta)
        val vA = (yA.toDouble() - halfHeight) / fy
        val vB = (yB.toDouble() - halfHeight) / fy
        val vHeel = (heelPlaneY.toDouble() - halfHeight) / fy

        val termA = max(cosT + vA * sinT, MIN_PERSPECTIVE_COS_FLOOR.toDouble())
        val termB = max(cosT + vB * sinT, MIN_PERSPECTIVE_COS_FLOOR.toDouble())
        val termHeel = max(cosT + vHeel * sinT, MIN_PERSPECTIVE_COS_FLOOR.toDouble())

        val transfer = (termA * termB) / (termHeel * termHeel)
        return if (transfer.isFinite()) transfer.toFloat().coerceIn(0.25f, 4.0f) else 1.0f
    }

    /**
     * [SIG-12] Observes a pose frame using the rigid-bone anthropometric ensemble (torso, femur,
     * tibia weighted by joint visibility), transfers each bone scale via pinhole perspective to
     * the grounded heel plane, and updates the Zero-GC 31-sample running median ONLY during
     * low-velocity grounded stance frames.
     *
     * @return `true` if the frame was accepted as a valid grounded sample, `false` otherwise.
     */
    @Synchronized
    fun observeRigidBonesFrame(
        shoulderMidX: Float,
        shoulderMidY: Float,
        shoulderVis: Float,
        hipMidX: Float,
        hipMidY: Float,
        hipVis: Float,
        kneeMidX: Float,
        kneeMidY: Float,
        kneeVis: Float,
        ankleMidX: Float,
        ankleMidY: Float,
        ankleVis: Float,
        imageHeightPx: Int,
        timestampNs: Long,
        athleteHeightMm: Float = DEFAULT_ATHLETE_HEIGHT_MM,
        isGrounded: Boolean = true,
        verticalFovRad: Float = DEFAULT_VERTICAL_FOV_RAD
    ): Boolean {
        if (imageHeightPx <= 0 || !athleteHeightMm.isFinite()) return false
        if ((shoulderVis.isFinite() && shoulderVis >= MIN_JOINT_VISIBILITY && (!shoulderMidX.isFinite() || !shoulderMidY.isFinite())) ||
            (hipVis.isFinite() && hipVis >= MIN_JOINT_VISIBILITY && (!hipMidX.isFinite() || !hipMidY.isFinite())) ||
            (kneeVis.isFinite() && kneeVis >= MIN_JOINT_VISIBILITY && (!kneeMidX.isFinite() || !kneeMidY.isFinite())) ||
            (ankleVis.isFinite() && ankleVis >= MIN_JOINT_VISIBILITY && (!ankleMidX.isFinite() || !ankleMidY.isFinite())) ||
            shoulderMidX.isInfinite() || shoulderMidY.isInfinite() ||
            hipMidX.isInfinite() || hipMidY.isInfinite() ||
            kneeMidX.isInfinite() || kneeMidY.isInfinite() ||
            ankleMidX.isInfinite() || ankleMidY.isInfinite()
        ) return false

        val heightMm = max(athleteHeightMm, 500f)

        // Update framing warning from shoulder-to-ankle span when available (~0.80 of height)
        if (shoulderMidY.isFinite() && ankleMidY.isFinite() &&
            shoulderVis.isFinite() && ankleVis.isFinite() &&
            shoulderVis >= MIN_JOINT_VISIBILITY && ankleVis >= MIN_JOINT_VISIBILITY
        ) {
            val approxBodyPx = abs(ankleMidY - shoulderMidY) * (HEAD_TO_ANKLE_HEIGHT_RATIO / 0.80f)
            val bodyHeightRatio = approxBodyPx / imageHeightPx.toFloat()
            framingWarning = if (bodyHeightRatio < FRAMING_MIN_RATIO) FRAMING_WARNING_TEXT else null
        }

        // Grounded stance velocity gate (reject airborne frames before touching the median buffer)
        val hasValidAnkle = ankleMidY.isFinite() && ankleVis.isFinite() && ankleVis >= MIN_JOINT_VISIBILITY
        val heelPlaneY = when {
            hasValidAnkle -> ankleMidY
            kneeMidY.isFinite() && kneeVis.isFinite() && kneeVis >= MIN_JOINT_VISIBILITY -> kneeMidY
            else -> return false
        }

        var velPxPerSec = 0f
        var velocityGrounded = true
        if (prevAnkleNs != Long.MIN_VALUE && prevAnkleY.isFinite()) {
            val dtSec = (timestampNs - prevAnkleNs).toDouble() * 1e-9
            if (dtSec > MIN_VELOCITY_DT_SEC && dtSec <= MAX_VELOCITY_GAP_SEC) {
                velPxPerSec = (abs(heelPlaneY - prevAnkleY).toDouble() / dtSec).toFloat()
                val maxGroundedVel = imageHeightPx.toFloat() * MAX_GROUNDED_VEL_HEIGHT_RATIO_PER_SEC
                if (!velPxPerSec.isFinite() || velPxPerSec > maxGroundedVel) {
                    velocityGrounded = false
                }
            }
        }
        prevAnkleY = heelPlaneY
        prevAnkleNs = timestampNs
        lastAnkleVelocityPxPerSec = if (velPxPerSec.isFinite()) velPxPerSec else 0f

        if (!isGrounded || !velocityGrounded) {
            rejectedAirborneFrames++
            return false
        }

        // Visibility-weighted rigid-bone ensemble transferred to the grounded heel plane
        var weightedScaleSum = 0.0
        var weightedTransferSum = 0.0
        var totalWeight = 0.0

        // 1. Torso: shoulder-mid to hip-mid (0.288 * height)
        if (isBoneValid(shoulderMidX, shoulderMidY, shoulderVis, hipMidX, hipMidY, hipVis)) {
            val torsoPx = hypot((hipMidX - shoulderMidX).toDouble(), (hipMidY - shoulderMidY).toDouble())
            if (torsoPx >= MIN_BONE_PX) {
                val transfer = computePinholeScaleTransfer(
                    shoulderMidY, hipMidY, heelPlaneY, imageHeightPx, verticalFovRad
                ).toDouble()
                val localScale = (heightMm.toDouble() * TORSO_HEIGHT_RATIO.toDouble()) / torsoPx
                val heelScale = localScale * transfer
                val w = (shoulderVis.coerceIn(0f, 1f) * hipVis.coerceIn(0f, 1f)).toDouble()
                if (heelScale.isFinite() && w > 0.0) {
                    weightedScaleSum += heelScale * w
                    weightedTransferSum += transfer * w
                    totalWeight += w
                }
            }
        }

        // 2. Femur: hip-mid to knee-mid (0.245 * height)
        if (isBoneValid(hipMidX, hipMidY, hipVis, kneeMidX, kneeMidY, kneeVis)) {
            val femurPx = hypot((kneeMidX - hipMidX).toDouble(), (kneeMidY - hipMidY).toDouble())
            if (femurPx >= MIN_BONE_PX) {
                val transfer = computePinholeScaleTransfer(
                    hipMidY, kneeMidY, heelPlaneY, imageHeightPx, verticalFovRad
                ).toDouble()
                val localScale = (heightMm.toDouble() * FEMUR_HEIGHT_RATIO.toDouble()) / femurPx
                val heelScale = localScale * transfer
                val w = (hipVis.coerceIn(0f, 1f) * kneeVis.coerceIn(0f, 1f)).toDouble()
                if (heelScale.isFinite() && w > 0.0) {
                    weightedScaleSum += heelScale * w
                    weightedTransferSum += transfer * w
                    totalWeight += w
                }
            }
        }

        // 3. Tibia: knee-mid to ankle-mid (0.246 * height)
        if (isBoneValid(kneeMidX, kneeMidY, kneeVis, ankleMidX, ankleMidY, ankleVis)) {
            val tibiaPx = hypot((ankleMidX - kneeMidX).toDouble(), (ankleMidY - kneeMidY).toDouble())
            if (tibiaPx >= MIN_BONE_PX) {
                val transfer = computePinholeScaleTransfer(
                    kneeMidY, ankleMidY, heelPlaneY, imageHeightPx, verticalFovRad
                ).toDouble()
                val localScale = (heightMm.toDouble() * TIBIA_HEIGHT_RATIO.toDouble()) / tibiaPx
                val heelScale = localScale * transfer
                val w = (kneeVis.coerceIn(0f, 1f) * ankleVis.coerceIn(0f, 1f)).toDouble()
                if (heelScale.isFinite() && w > 0.0) {
                    weightedScaleSum += heelScale * w
                    weightedTransferSum += transfer * w
                    totalWeight += w
                }
            }
        }

        if (totalWeight <= 0.0) return false

        val ensembleScale = (weightedScaleSum / totalWeight).toFloat()
        if (!ensembleScale.isFinite()) return false
        val clampedScale = ensembleScale.coerceIn(MIN_MM_PER_PIXEL, MAX_MM_PER_PIXEL)

        val avgTransfer = (weightedTransferSum / totalWeight).toFloat()
        lastPerspectiveCorrectionFactor = if (avgTransfer.isFinite()) avgTransfer else 1.0f

        pushGroundedScaleSample(clampedScale)
        return true
    }

    private fun isBoneValid(
        xA: Float,
        yA: Float,
        visA: Float,
        xB: Float,
        yB: Float,
        visB: Float
    ): Boolean {
        return xA.isFinite() && yA.isFinite() && visA.isFinite() &&
            xB.isFinite() && yB.isFinite() && visB.isFinite() &&
            visA >= MIN_JOINT_VISIBILITY && visB >= MIN_JOINT_VISIBILITY
    }

    private fun pushGroundedScaleSample(scaleMmPerPx: Float) {
        scaleRing[ringHead] = scaleMmPerPx
        ringHead = (ringHead + 1) % MEDIAN_WINDOW_SIZE
        if (onlineSampleCount < MEDIAN_WINDOW_SIZE) {
            onlineSampleCount++
        }
        val median = computeRunningMedian()
        if (median.isFinite() && median > 0f) {
            heelPlaneMmPerPixel = median
            mmPerPixel = median
            if (onlineSampleCount >= MIN_CALIBRATION_SAMPLES) {
                isLocked = true
            }
        }
    }

    private fun computeRunningMedian(): Float {
        val count = onlineSampleCount
        if (count <= 0) return mmPerPixel
        for (i in 0 until count) {
            medianScratch[i] = scaleRing[i]
        }
        medianScratch.sort(0, count)
        val mid = count / 2
        return if (count % 2 == 1) {
            medianScratch[mid]
        } else {
            0.5f * (medianScratch[mid - 1] + medianScratch[mid])
        }
    }

    /**
     * Legacy standing-frame calibration API preserved for 100% backward compatibility.
     * Checks framing distance (`< 35%` warning) and locks pixel-to-mm scale after 1 second
     * of stable standing frames.
     */
    @Synchronized
    fun observeStandingFrame(
        noseY: Float,
        ankleMidY: Float,
        imageHeightPx: Int,
        timestampNs: Long,
        athleteHeightMm: Float = DEFAULT_ATHLETE_HEIGHT_MM
    ) {
        if (!noseY.isFinite() || !ankleMidY.isFinite() || !athleteHeightMm.isFinite() || imageHeightPx <= 0) return

        val headToAnklePx = abs(ankleMidY - noseY)
        val bodyHeightRatio = headToAnklePx / imageHeightPx.toFloat()

        framingWarning = if (bodyHeightRatio < FRAMING_MIN_RATIO) FRAMING_WARNING_TEXT else null

        if (isLocked || headToAnklePx < MIN_HEAD_TO_ANKLE_PX) return

        if (windowStartNs == Long.MIN_VALUE || timestampNs < windowStartNs) {
            windowStartNs = timestampNs
            sumHeadToAnklePx = 0.0
            minHeadToAnklePx = Float.MAX_VALUE
            maxHeadToAnklePx = 0f
            sampleCount = 0
        }
        sumHeadToAnklePx += headToAnklePx.toDouble()
        if (headToAnklePx < minHeadToAnklePx) minHeadToAnklePx = headToAnklePx
        if (headToAnklePx > maxHeadToAnklePx) maxHeadToAnklePx = headToAnklePx
        sampleCount++

        val elapsedNs = timestampNs - windowStartNs
        if (elapsedNs >= CALIBRATION_WINDOW_NS && sampleCount >= MIN_CALIBRATION_SAMPLES) {
            val meanPx = (sumHeadToAnklePx / sampleCount.toDouble()).toFloat()
            // Require stable standing posture (<= 15% span) before locking scale
            if (maxHeadToAnklePx - minHeadToAnklePx <= meanPx * 0.15f) {
                val physicalHeadToAnkleMm = max(athleteHeightMm, 500f) * HEAD_TO_ANKLE_HEIGHT_RATIO
                val rawComputed = (physicalHeadToAnkleMm / max(meanPx, MIN_HEAD_TO_ANKLE_PX)) * pitchCompensationFactor
                if (rawComputed.isFinite() && rawComputed > 0f) {
                    val computed = rawComputed.coerceIn(MIN_MM_PER_PIXEL, MAX_MM_PER_PIXEL)
                    mmPerPixel = computed
                    heelPlaneMmPerPixel = computed
                    isLocked = true
                }
            } else {
                windowStartNs = timestampNs
                sumHeadToAnklePx = headToAnklePx.toDouble()
                minHeadToAnklePx = headToAnklePx
                maxHeadToAnklePx = headToAnklePx
                sampleCount = 1
            }
        }
    }

    @Synchronized
    fun pixelsToMm(deltaPx: Float): Float {
        if (!deltaPx.isFinite() || !mmPerPixel.isFinite()) return 0f
        return deltaPx * mmPerPixel
    }
}
